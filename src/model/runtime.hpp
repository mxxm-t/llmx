#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <memory>
#include <functional>
#include <exception>
#include <cstdint>
#include <cstring>
#include <vector>
#include <utility>
#include <string>
#include <stdexcept>
#include <limits>
#include <optional>
#include <condition_variable>
#include <deque>
#include <map>
#include <mutex>
#include <thread>

#include "core/cpus.hpp"
#include "core/host_memory.hpp"
#include "core/job_threads.hpp"
#include "core/notes.hpp"
#include "format/gguf.hpp"
#include "backends/backend.hpp"
#include "backends/expert_ring.hpp"
#include "backends/expert_tier.hpp"
#include "backends/kv_storage.hpp"
#include "model/weights.hpp"
#include "model/architecture.hpp"
#include "model/kv_cache.hpp"
#include "model/layer_split.hpp"
#include "model/slicing.hpp"
#include "model/stage_clock.hpp"
#include "model/shard.hpp"
#include "backends/devices.hpp"

// The model runtime: sequences, passes over batches of them, stages over devices, the activation arena and the crossings between devices, running an architecture's plan and parts (model/architecture.hpp).
// The compute primitives are delegated to a backend::Backend, so the same code runs on every backend, and the math of each part to the architecture, so the runtime names none.

namespace infer {

// The plan of a model's weights: their tensors indexed once (a repeated name refused), the architecture's plan over them with its embedded drafter's when `drafter` asks (Architecture::plan_drafter), and each role's tensor by name or alias.
// The fit, the experts placement and the model all read it, and a plan whose slot 0 is not the residual's width, or with a role id past its row of weights, is the architecture's error.
inline ModelPlan plan_model(const ModelWeights& weights, bool drafter = false) {
    const TensorIndex tensors(weights.tensors);
    ModelPlan plan = weights.arch->plan(tensors);
    if (drafter) weights.arch->plan_drafter(tensors, plan);
    if (plan.slots.empty() || plan.slots[0] != plan.residual)
        throw std::logic_error("inference: a plan whose slot 0 is not the residual");
    for (size_t i = 0; i < plan.mixer_slots.size(); ++i)
        if (!plan.mixer_slots[i] || plan.mixer_slots[i] >= plan.slots.size() || (i && plan.mixer_slots[i] <= plan.mixer_slots[i - 1]))
            throw std::logic_error("inference: a plan's mixer slots past the residual, ascending and in the arena");
    for (size_t i = 0; i < plan.lookup_slots.size(); ++i)
        if ((i && plan.lookup_slots[i] <= plan.lookup_slots[i - 1]) || !std::binary_search(plan.mixer_slots.begin(), plan.mixer_slots.end(), plan.lookup_slots[i]))
            throw std::logic_error("inference: a plan's lookup slots ascending and each a mixer slot");
    for (size_t i = 0; i < plan.step_slots.size(); ++i)
        if (!plan.step_slots[i] || plan.step_slots[i] >= plan.slots.size() || (i && plan.step_slots[i] <= plan.step_slots[i - 1]) ||
            std::binary_search(plan.mixer_slots.begin(), plan.mixer_slots.end(), plan.step_slots[i]))
            throw std::logic_error("inference: a plan's step slots past the residual, ascending, in the arena and none a mixer slot");
    for (size_t i = 0; i < plan.ffn_slots.size(); ++i)
        if ((i && plan.ffn_slots[i] <= plan.ffn_slots[i - 1]) || !std::binary_search(plan.step_slots.begin(), plan.step_slots.end(), plan.ffn_slots[i]))
            throw std::logic_error("inference: a plan's feed-forward slots ascending and each a step slot");
    for (size_t i = 0; i < plan.head_slots.size(); ++i)
        if (!plan.head_slots[i] || plan.head_slots[i] >= plan.slots.size() || (i && plan.head_slots[i] <= plan.head_slots[i - 1]) ||
            std::binary_search(plan.mixer_slots.begin(), plan.mixer_slots.end(), plan.head_slots[i]) || std::binary_search(plan.step_slots.begin(), plan.step_slots.end(), plan.head_slots[i]))
            throw std::logic_error("inference: a plan's head slots past the residual, ascending, in the arena and none a mixer or step slot");
    auto resolve = [&](Role& role) {
        if (role.id >= plan.role_ids) throw std::logic_error("inference: a plan role's id past its row of weights " + role.name);
        role.tensor = tensors.find(role.name);
        if (!role.tensor && !role.alias.empty()) {
            role.tensor = tensors.find(role.alias);
            role.aliased = role.tensor.has_value();
        }
        if (role.tensor && weights.tensors[*role.tensor].same) role.tensor = weights.tensors[*role.tensor].same;
    };
    for (Role& role : plan.pass) resolve(role);
    const auto resolve_layer = [&](LayerPlan& layer) {
        const auto& pair = layer.expert_stacks;
        if (pair.picks && (pair.gate >= plan.role_ids || pair.up >= plan.role_ids || pair.down >= plan.role_ids ||
                           pair.gate == pair.up || pair.down == pair.gate || pair.down == pair.up))
            throw std::logic_error("inference: invalid expert pair in layer plan");
        for (Role& role : layer.roles) resolve(role);
    };
    for (LayerPlan& layer : plan.layers) resolve_layer(layer);
    if (plan.drafter) resolve_layer(*plan.drafter);
    return plan;
}

class Model;

// The least the host's expert tier leaves free of a host that had `free` bytes as the model was made: the fit's share, at most 4 GiB, since what a run takes between two readings does not grow with the machine.
inline size_t tier_reserve_for(size_t free) { return std::min(core::host_reserve(free), size_t(4) << 30); }

// Where each tensor role runs, as an index into the model's backends, with empty meaning everything on device 0.
// Per role rather than per layer, so a layer's mixer and its feed-forward block can sit on different devices, as expert offload places them (docs/EXECUTION.md).
struct Placement {
    std::vector<int> mixer_device, ffn_device;
    int embed_device = 0, output_device = 0;
    // Each stage of an embedded drafter's (LayerPlan::stages), on the device a split put it; empty where they run with the head.
    std::vector<int> draft_device;
    // A routed layer with its feed-forward block on a host and its mixer on a device runs a prompt of at least this many tokens on the device, its experts copied there for each pass.
    // It counts a prompt's whole length (BatchEntry::extent), so a prompt takes one path however it is sliced (row_class); zero keeps every run on the host, and 1 streams what 2 does, since an extent of 1 never streams.
    size_t stream_from = 0;
    // The least prompt length a streamed pass takes, two at the least.
    size_t stream_tokens() const { return std::max<size_t>(stream_from, 2); }
    // By layer, the experts such a layer keeps in slots on its mixer's device, which its steps read them through (backend::ExpertSlots); empty, or zero for a layer, keeps its experts on the host.
    std::vector<size_t> expert_slots;
    // The prompt rows a pass holds where some layer's slots hold fewer experts than it has, each layer's mixer run over them in parts of the ubatch and its feed-forward in steps of step_rows (Pass::part_rows); 0 keeps passes of the ubatch.
    size_t held_rows = 0;
    // The rows of replies and drafts a server's pass carries beside them (beside_rows), which lie in lent slots with the prompt's.
    size_t beside_rows = 0;
    // The rows of a held pass one feed-forward step takes, a ubatch or more and at most held_rows; the plan's step slots and the feed-forward scratch are sized for them (cached_slots).
    size_t step_rows = 0;
    // The rows of the replies' scratch set where a pipelined split's passes hold their rows, which a short prompt sent beside a held pass takes (join_bytes); 0 keeps the replies' own.
    size_t join_rows = 0;
    // By device, whether it keeps no memory for a held pass's rows: they lie in the last slots of its expert pool while the pass has them (lay_rows, Model::open_room); empty keeps them in every device's arena.
    std::vector<char> lends;
    // Per device, the bytes it keeps for its copies of what it guesses another device's layers from (cached_slots); the host guesses the layers whose copies pass them. Empty for no bound.
    std::vector<size_t> guess_room;
    // What the device that keeps the most for held passes beyond a ubatch's keeps from the load on, in bytes: their rows, the steps' rows and scratch, and their lookups' staging.
    size_t held_kept = 0;
    // The rows a handoff buffer holds where a held pass crosses a buffer at a time (crosses_in_chunks); 0 keeps a ubatch.
    size_t crossing_rows = 0;
    // The rows of the one further handoff buffer each sending device has beside those, which a prompt's pass of more than crossing_rows leaves through at its stage's end where the buffer is free (Model::take_wide); 0 makes none.
    size_t wide_rows = 0;
    // The most host memory the held rows' handoff buffers and index rows take beyond the ubatch's, where host-visible buffers are host memory (held_host).
    size_t held_host = 0;
    // What a server's passes take of the host once it reserves them, after the load: the split's part and held_host; 0 where the model reserves its own before (warm_tier).
    size_t passes_host = 0;
    // By layer, the experts its slots hold from the load (expert_homes, model/place_experts.hpp), most picked first by a routing profile, and the share of the profile's picks they hold, 0 without one.
    std::vector<std::vector<uint32_t>> homes;
    double home_picks = 0;
    // By layer, the share of the layer's own profile picks its homes hold; empty without a profile.
    std::vector<double> home_cover;
    std::string homes_file;   // that profile's file
    // Where those layers' other experts are read from their file: the host's tier keeps what it reads (plans_expert_tier), starting from `expert_seen`, by layer each expert's chance that a request picks it (PlacementRequest).
    // It leaves host_budget, a server's for evicted prefixes and the lookup tables' hot rows (--host-cache-bytes), beside its own reserve (tier_reserve_for) and holds at most tier_limit bytes (--expert-host).
    bool expert_tier = false;
    std::vector<std::vector<double>> expert_seen;
    size_t host_budget = 0, tier_limit = SIZE_MAX;
    // A tensor split (docs/TENSOR-SPLIT.md): each device named above is the first member of a group of `width` consecutive backends that run its roles together, each member its shard of every split role; 1 is one device a name.
    size_t width = 1;
    // Whether a handoff that orders by events (Handoff::by_events) serves crossings: one sequence alone takes them, and a server or a batched bench crosses through the host (docs/MULTI-DEVICE.md, Placement and balance).
    bool event_crossings = true;
};

// Whether every stage of `p` records on its own device alone: the embedding on the first layer's device, the head on the last's, and each feed-forward part beside its mixer or cached there, which `cached(l)` says.
template <class Cached>
inline bool stages_alone(const Placement& p, const Cached& cached) {
    bool alone = !p.mixer_device.empty() && p.embed_device == p.mixer_device.front() && p.output_device == p.mixer_device.back();
    for (size_t l = 0; alone && l < p.mixer_device.size(); ++l) alone = p.ffn_device[l] == p.mixer_device[l] || cached(l);
    return alone;
}

// Choices made once at construction, before the caches are allocated: how each cache side is stored (backend.hpp KVType, the CLI's --cache-type-k and --cache-type-v), the same on every backend or refused.
// The runtime's default cache type is set here and nowhere else: the CLI changes a side only when its flag is given.
struct ModelOptions {
    backend::KVType kv_k = backend::KVType::f16;
    backend::KVType kv_v = backend::KVType::f16;
    // Whether the CLI's flag gave each side; a side not given takes a model's declared native format (settle_cache).
    bool kv_k_given = false, kv_v_given = false;
    // Tokens the KV pool holds in total, shared by every sequence; zero means one model context, which is what one conversation needs and what a server divides among its requests unless told otherwise.
    size_t kv_tokens = 0;
    // Sequences that may hold a recurrent state at once, for a model whose layers keep one: each state storage holds this many slots from load on and never grows.
    size_t state_slots = 1;
    // States kept at a position beside those (Model::checkpoint), each a slot more in every state storage (docs/SPECULATIVE.md, section 2).
    size_t checkpoint_slots = 0;
    // Marks (Model::mark), each a slot more in every state storage and room for the recurrent inputs of `mark_rows` rows of every state layer, the most a pass after a mark may take.
    // A model whose entries rings hold fewer rows of headroom takes that many (Model::mark_rows).
    size_t mark_slots = 0, mark_rows = 0;
    // The most logits rows passes keep on the output device for plain argmax draws (BatchEntry::argmax), as infer::generate's and a server's do; zero where passes take no argmax, and the fit holds no room for them.
    size_t argmax_rows = 0;
    backend::Dtype dtype = backend::Dtype::f16;
    std::vector<backend::Dtype> device_dtypes; // empty applies dtype to every device
    bool copies = true;   // whether backends make the product copies their dtype reads (Backend::set_run_dtype); placement clears it where they do not fit
    std::vector<size_t> repack_budgets;   // per-device cap on extra repack/copy bytes beyond file rows (empty = unbounded)
    // The whole KV budget backed as the model is made rather than as passes write it, so no pass grows the cache (the budget every placement fits, fitted_kv in model/place.hpp).
    bool kv_backed = false;
    // A chat template that replaces the one the model file carries, which infer::load_model alone reads (chat::replace_template); empty keeps the file's.
    std::string chat_template;
    // What the host can still give, in place of core::host_memory_available, for tests of the host pool under pressure.
    std::function<std::optional<size_t>()> host_memory;
    // Called after every routed step with its picks (RouteHook), which a pass then waits to read back; a tool's, never a run's, and refused for tensor groups.
    RouteHook routes;
    std::shared_ptr<const RouteHeadFile> route_head;   // the route heads the source layers run, none without --route-head
    // Called before every layer's mixer with the residual entering it (StreamHook), which a pass then waits to read back; a tool's, never a run's, and on a tensor group the first member's.
    StreamHook streams;
};


// An image's rows in a history (docs/VISION.md, sections 4 and 5): its first row and its rows, the encoder's merged grid they fill row by row, its digest, and the encoder's rows, which a pass writes over their pad rows after the embedding.
// The rows, held until read and possibly only those from `from` on, and the digest, zero where no tier compares it, are what a fork, a host copy and the owner's giving it again are held to.
struct MediaRun {
    size_t first = 0, rows = 0;
    uint32_t grid_h = 0, grid_w = 0;
    std::array<uint8_t, 32> digest{};
    std::shared_ptr<const std::vector<float>> encoded{};
    size_t from = 0;
};

// One request's history in a model's cache, made by Model::make_sequence: the committed length of each stage, a block table per KV storage, and per device the ticket of the last pass that touched it (docs/EXECUTION.md).
// Movable, not copyable; from Model::begin_pass until its passes end it is in flight, when no reset or fork takes it and it must not move, and its prompt may continue in later passes (Model::begin_pass).
class Sequence {
public:
    Sequence() = default;
    // The first stage's committed length.
    // The stages can disagree while a pass is part way through them, and the model continues a history from the first stage's (Model::history).
    size_t length() const { return stage_length(0); }
    bool in_flight() const { return flights_ > 0; }
    // Whether its history is still the one a restore's parts copy into, `tag` the restore's (Model::StageItem::restore).
    bool restoring(const void* tag) const { return deferred_ && deferred_.get() == tag; }
    // Whether a restore's copies into its history are still landing on the stages' threads; such a history is neither forked from by another nor kept as a donor.
    bool landing() const {
        if (!deferred_ || !deferred_->restore) return false;
        std::lock_guard<std::mutex> lk(deferred_->m);
        return deferred_->left > 0;
    }
private:
    friend class Model;
    // Stage s's committed length, which has one owner: the stage's KV sequence where its layers keep KV, else its own count.
    size_t stage_length(size_t s) const {
        if (storage_of_.empty()) return 0;
        return storage_of_[s] >= 0 ? kv_[(size_t)storage_of_[s]].length() : length_[s];
    }
    std::vector<int> storage_of_;         // per stage, its KV storage, or -1 where its layers keep none
    std::vector<size_t> length_;          // per stage, the count of a stage without KV
    std::vector<KVSequence> kv_;          // per KV storage
    StateSlot state_;                     // its live slot in every state storage, from its first pass to its reset
    Checkpoint kept_;                     // its state kept at a position, which a fork or a retract continues from; one at most, a newer replacing it
    Checkpoint bound_;                    // the earlier state its last pass kept beside that one (BatchEntry::bound_rows), until a fork has taken it (Model::drop_boundary)
    static constexpr size_t kLive = SIZE_MAX;
    std::vector<size_t> from_;            // per stage, the slot its state is read from: the live slot (kLive) or a checkpoint's
    // A mark (Model::mark): its hold on a buffer and maybe a slot, the history at `pos`, whose state is read from `from` on each stage while one pass runs past it, and whether that pass has been planned.
    // `in_place` where the pass writes the live slot itself, every slot layer keeping entries, so a retract into it sets lengths alone.
    struct Mark {
        MarkHold hold;
        bool ran = false, in_place = false;
        size_t pos = 0;
        std::vector<size_t> from;
        bool held() const { return hold.held(); }
    };
    Mark mark_;
    std::vector<backend::Ticket> last_;
    size_t whole_ = 0;                    // the rows known to be whole (Model::whole), the thread's that begins passes
    // A pass that ended with no row of it read: its tickets and the end of its rows here, 0 for none (Model::prove_unread).
    std::vector<backend::Ticket> unread_;
    size_t unread_end_ = 0;
    // Its device work handed to the stages' threads (Model::retract with a Defer): the parts still to run, each device's ticket as its part submits, a part's failure, and the mark's hold, which goes back once every part has run.
    struct Deferred {
        std::mutex m;
        std::condition_variable cv;
        size_t left = 0;
        std::vector<backend::Ticket> last;
        std::string error;
        MarkHold hold;
        bool restore = false;   // copies into the history from host memory, which a fork of it shares (Model::restore_host with a Defer)
    };
    std::shared_ptr<Deferred> deferred_;
    const Model* owner_ = nullptr;
    size_t flights_ = 0;                   // its passes in flight
    std::shared_ptr<const backend::ExpertTier::Follow> follow_;  // its last pass under a host's tier, for the next one to go on from (Model::begin), or none
    // The token-history tail after the last pass formed of it and the history that pass ends at, which a pass formed before the token stage commits that one predicts its preceding ids from (Model::start_lookups).
    std::vector<uint32_t> formed_tail_;
    size_t formed_ = SIZE_MAX;
    // Its images in history order, each with its rows uploaded to every embedding device that has read them (Model::add_media).
    struct Media {
        MediaRun run;
        std::vector<backend::BufferPtr> on;
    };
    std::vector<Media> media_;
    backend::ExpertTier::Turn turn_;       // whose request's picks its rows add to under a host tier, from its first pass to its end (Model::end_turn)
};

class Model;

// A history's first `length` tokens copied to host memory (Model::save_host), restored and released only by the model that wrote it; per device it holds slabs with its KV blocks, the state slot if any, and the last copy's ticket.
// HostPending is a copy whose device parts run on the stages' threads (Model::save_host with a Defer): parts left, fresh slabs and tickets, and the first error, taken by Model::host_settle.
struct HostPending {
    std::mutex m;
    std::condition_variable cv;
    size_t left = 0;
    std::vector<size_t> wanted;                            // per device, the fresh slabs its part was to allocate
    std::vector<std::vector<backend::BufferPtr>> fresh;    // and those it did
    std::vector<backend::Ticket> tickets;
    std::string error;
};

// A copy whose parts are pending completes in place once they have run, which a reader holding it const may do (Model::host_settle), so its slabs, tickets and error are mutable.
struct HostHistory {
    const Model* owner = nullptr;
    size_t length = 0, bytes = 0, held = 0;
    std::vector<size_t> device_bytes;   // per device, the bytes of its runs, in the order its slabs hold them
    bool blocks = true;   // false for a state alone, at `length`, whose blocks a history on the devices holds (Model::fork with a state)
    size_t first = 0;     // the token its blocks begin at: past 0 for the blocks of a range alone (Model::save_host_blocks)
    bool state = true;    // false for blocks alone, with no state after them
    std::vector<MediaRun> media;   // the images below `length`, without their rows, which a restore carries
    mutable std::vector<std::vector<backend::BufferPtr>> slabs;
    mutable std::vector<backend::Ticket> tickets;
    mutable std::shared_ptr<HostPending> pending;
    mutable std::string error;    // a part that failed: the copy holds nothing a reader may take
};

// A history being restored from an image laid out as a whole host copy (Model::restore_into): its sequence, whose blocks and checkpoint slot are taken, and per device where each byte of that device's image goes, in the image's order.
// Its blocks hold rows from the start, so nothing reads or forks it until every copy into it has retired, which its caller holds to; Model::restored then gives its passes the copies' tickets.
struct RestoreInto {
    // `bytes` at `offset` of host memory, a fixed buffer, or a KV layer side resolved at each copy since growth replaces its buffers.
    struct Run {
        backend::Buffer* buffer = nullptr;
        const backend::BlockKVStorage* kv = nullptr;
        size_t layer = 0;
        unsigned side = 0;
        size_t offset = 0, bytes = 0;
        uint8_t* host = nullptr;
        backend::Buffer& target() const { return kv ? *(side == 0 ? kv->k_buffer(layer) : side == 1 ? kv->v_buffer(layer) : kv->auxiliary_buffer(layer)) : *buffer; }
    };
    Sequence seq;
    size_t length = 0;
    std::vector<std::vector<Run>> runs;
    std::vector<backend::Backend*> backends;   // per device, the backend its runs are copied on
    // Runs work on device d's stage's thread under its recording lock (Model::Recording); empty where the restore is not deferred, and the caller records on the devices itself.
    std::function<void(size_t, std::function<void()>)> defer;
};

// A stretch of a host history on one device: `bytes` at `offset` of that device's slabs taken end to end.
struct HostRange {
    size_t device = 0, offset = 0, bytes = 0;
};

// What one sequence contributes to a pass: `n` tokens appended to `seq`, and whether the logits after its last token are wanted.
// A prefill microbatch is one entry with many tokens and a decode batch many entries with one, mixing freely, and a sequence appears in a batch at most once.
struct BatchEntry {
    Sequence* seq;
    const uint32_t* ids;
    size_t n;
    bool want_logits;
    // The logits after every token of the entry rather than only its last, for scoring a text through the same batched passes a prompt takes; with want_logits.
    bool every_logits = false;
    // What a device chooses this entry's kernels by (backend::RowRun) and a streamed layer its path (Placement::stream_from): a prompt's rows the position one past its last token, generated tokens 1, zero the entry's own row count.
    // A prompt given its extent takes the same kernels and path whether it arrives in one pass or in slices, alone or beside other sequences, with or without a reused prefix.
    size_t extent = 0;
    // The rows its prompt runs in all, in this pass and others, a reused prefix not among them, by which a host's expert tier weighs each (backend::RowRun::prompt); zero the entry's own.
    size_t prompt = 0;
    // Keep the state after the entry's last token as its sequence's checkpoint (Model::checkpoint), at a position of whole blocks in every storage; the pass takes a checkpoint slot for it.
    bool keep = false;
    // With keep, the entry's rows after which that state is kept, 0 for all of them, and the fewer rows after which a second one is (Model::boundary), 0 for none.
    // A pass keeps a state before an entry's last row only where Model::keeps_inside.
    size_t keep_rows = 0, bound_rows = 0;
    // Its rows are read only as the id of their largest logit, as a greedy draw reads them (ExecContext::argmax_id): with want_logits.
    // A pass all of whose wanting entries say so keeps their logits on the output device and copies only the ids to the host.
    bool argmax = false;
    // The id its argmax passes over, as a draw under ignore_eos masks the end token (Backend::argmax_rows); UINT32_MAX for none.
    uint32_t skip = UINT32_MAX;
    // An embedded drafter computes the entry's context rows (Architecture::draft_rows); a prompt's slice that no later draft reads leaves them out, and a pass of such slices alone runs none (ModelPlan::draft_window).
    bool context = true;
    // A one-token entry whose id is the argmax of wanting row `fed_row` of the pass in flight in slot `fed_slot`, read on the device (Model::feeds), so the entry is recorded before that pass retires; `ids` holds a placeholder.
    size_t fed_slot = SIZE_MAX, fed_row = 0;
    // A verify entry whose ids, its last pick and the drafts after it, are those the chain draft_verify recorded for its sequence, read on the device (Model::feeds_drafts); `ids` holds placeholders.
    bool drafted = false;
    // The entry continues a reply, a generated token or a verify of drafts, as its dispatcher knows it: its rows count as decode's and its experts are read before a prompt's (backend::RowRun::reply).
    bool reply = false;
};

// A part of a pass, one of the two a group's stage cuts it into (Model::cut_row) or of a held pass's parts (Pass::part_rows): its rows from `base`, their entries' runs, and per member its slots, views, lookup ids and token histories.
struct PassPart {
    size_t base = 0, rows = 0;
    std::vector<backend::RowRun> runs;
    std::vector<std::vector<backend::Slice>> at;
    // The rows in one place that the part lies in, its row 0 at row `first` of the place's `placed`, and the place's slots by member (Step::pass_at).
    size_t first = 0, placed = 0;
    std::vector<const backend::Slice*> whole;
    const void* set = nullptr;   // the scratch set its slots are of (Model::place_part)
    std::vector<std::vector<backend::KVView>> views;
    std::vector<std::vector<backend::StateView>> states;
    std::vector<PreparedLookup> lookup;
    std::vector<uint32_t> previous;
    std::vector<size_t> groups;   // per entry of Pass::group_pos, the groups of that key the pass's rows before the part complete
};

// What a pass's stages read as they are recorded: its entries, its rows and their positions, the rows the head reads, and each storage's cache views once its stage has reserved them.
// A context keeps one per pass it has in flight: one for a pass run whole, one per stage while a prompt's chunks flow through the stages together, one per slot of a context reserved for passes (Model::reserve_passes).
struct Pass {
    std::vector<BatchEntry> entries;
    std::vector<size_t> start;                         // per entry, the history the pass found, which a failed pass returns to
    size_t begun = 0;                                  // its place among the passes begun in its context, which tells it from an earlier pass of its slot
    size_t rows = 0, want = 0;
    bool long_runs = false;                            // some entry takes its streamed layers on the device
    size_t cut = 0;                                    // the row every group stage cuts the pass at, which stage 0 decides (Model::cut_row), else 0
    size_t part_rows = 0;                              // a held pass's rows a mixer part takes, below `rows`, else 0 (Model::begin)
    std::vector<PassPart> parts;                       // a held pass's parts, or those cut at a kept state (stops), on the stage being recorded
    bool stops = false;                                // some entry keeps a state before its last row (BatchEntry::keep_rows), so every layer's mixer runs in parts cut there
    size_t step_rows = 0;                              // a held pass's rows a feed-forward step takes where they are below `rows`, else 0 (Model::begin)
    std::vector<PassPart> steps;                       // a held pass's feed-forward steps on the stage being recorded
    bool decodes = false;                              // every row is a decode row, extent 1
    uint64_t tier_pass = 0;                            // the pass's number under a host's tier, by which the tier follows it (MoeStep::pass), and a held pass's, else 0
    std::vector<uint32_t> ids, pos, pick;
    std::vector<FedRun> fed;                           // the rows whose ids an earlier pass's argmax gives on the device (BatchEntry::fed_slot), in runs
    bool argmax = false;                               // its logits rows stay on the output device and their ids come to the host (BatchEntry::argmax)
    std::vector<uint32_t> skips;                       // of an argmax pass, the id each wanting row's argmax passes over (BatchEntry::skip)
    bool image_rows = false;                           // some row is an image's, so each row holds the plan's three position streams (ModelPlan::image_streams)
    std::vector<uint32_t> image_marks;                 // under ModelPlan::text_position_images, per row 1 where it holds the image id, empty where no row does (Step::image_marks)
    std::vector<std::pair<std::pair<size_t, size_t>, std::vector<uint32_t>>> group_pos;   // where a history holds an image, per group size and first held position of a pooled layer, the positions of the groups each entry completes
    std::vector<uint32_t> previous_tokens;             // the token-history layer's preceding IDs, a fixed-width row per entry
    std::vector<std::vector<backend::KVView>> views;   // per storage, per entry
    std::vector<std::vector<backend::StateView>> states;   // per device, per entry, on a device whose layers keep a state
    std::vector<Checkpoint> bound;                     // per entry, the second state it keeps (BatchEntry::bound_rows)
    // The slot entry e's state is in once `n` of its rows ran: that of the first kept state at or past them, so rows up to it are read and written in one place, else `live`.
    size_t state_slot(size_t e, size_t n, size_t live) const {
        for (const Checkpoint* c : {&bound[e], &kept[e]})
            if (c->held() && c->pos() >= start[e] + n) return c->slot();
        return live;
    }
    std::vector<Checkpoint> kept;                      // per entry, the checkpoint a keep entry writes, its sequence's once the last stage commits it
    std::vector<backend::RowRun> runs, head_runs;      // the pass's rows and the head's, by entry
    // Whether a row of it continues a reply.
    bool replies() const { return std::any_of(runs.begin(), runs.end(), [](const backend::RowRun& r) { return r.reply; }); }
    size_t handoff = 0;                                // which of each device's handoff buffers its crossings use: a prompt chunk's parity, a reserved pass's slot
    size_t logits_base = 0;                            // the context's logits row its head writes first
    size_t at = 0;                                     // the device its residual left the last stage from
    bool holds = false;                                // its rows outgrow a handoff buffer, so from its first stage to its last one's commit it may keep a device's scratch set (Model::stage_held)
    std::atomic<bool>* wide = nullptr;                 // the flag of the wide handoff buffer its rows are crossing in (ExecContext::wide_held), until its next stage has taken them
    bool stays = false;                                // the residual is still in its scratch set there, which the pass holds until its next stage takes the rows a ubatch at a time (Model::take_chunks)
    backend::Ticket sent = 0;                          // the submission that copied it out, after the last stage the head's
    size_t sent_at = 0;                                // the device `sent` is on
    std::vector<backend::Ticket> before;               // per device, its last ticket before the last stage recorded, so busy_ms times that stage alone
    mutable double lookup_ms = 0, sum_ms = 0;          // the last stage recorded: the host's waits for its lookup rows and in its tensor-group sums
    double receive_ms = 0, write_ms = 0;               // the last stage recorded: the host's wait for the residual's sending submission and its write of the rows into this stage's device
    std::vector<backend::Ticket> sent_members;         // on a tensor split, after the last stage each member of the head's group's, whose copies of its logits rows the pass's logits wait for
    bool rows_met = false;                             // every ticket of it has retired with no row lost (Model::retired_pass)
    bool in_flight = false;                            // a slot's pass between begin_pass and end_pass or abort_pass
    std::vector<backend::Ticket> tickets;              // per device, its stage's submission there, which its histories take as their last
    bool carried = false;                              // whether the pass wrote its entries' carried rows (Model::draft_context)
    std::vector<backend::Ticket> draft_tickets;        // per device, a drafter's context rows' submission there, which the last stage's commit gives its histories
    size_t ran = 0;                                    // the stages run_pass_stage has recorded
    size_t scratch = 0;                                // the scratch set its parts run in: 0 the context's, 1 the replies' (ExecContext::replies), a replies' pass's so it records between another pass's groups
    bool open = false;                                 // a stage partly recorded, in layer groups (record_pass_stage)
    size_t turn = SIZE_MAX;                            // a prefill chunk's place in its stage's device's order (Model::run_chunks), SIZE_MAX for none
    int layer = 0;                                     // the next layer of that stage
    size_t step = 0;                                   // the next feed-forward step of that layer where a paced held pass left it between steps, its mixer recorded; 0 at a layer's start
    size_t cur = 0;                                    // the device its residual is on inside that stage
    std::vector<std::vector<backend::Ticket>> queued;  // per group of that stage still queued ahead on its devices, the tickets of its submissions, oldest first (pace_pass_stage)
    double group_ms = 0;                               // the device time of that stage's last group pace_pass_stage saw retire, 0 before one
    std::pair<backend::Ticket, backend::Ticket> let_in{0, 0};         // the device's tickets around the last pass recorded within this stage (Model::pass_between), equal before one
    const backend::WavePause* pause = nullptr;                        // while a stage of it is recorded that lets another pass in between two waves of a step
    std::vector<std::pair<backend::Ticket, backend::Ticket>> spans;   // per group of the last stage recorded, the sent device's last ticket before it and its submission, which busy_ms prices the stage by, interleaved passes left out
    size_t committed = 0;                              // the stages stage_commit has committed, on every path a pass runs
    // Per layer with an external lookup, the rows read for the pass from its formation (Model::start_lookups): its own scratch, so passes in flight never share one, and the ids it asked for.
    struct Lookup {
        std::unique_ptr<WeightRows::Scratch> host;
        std::vector<uint32_t> ids;
        bool started = false;
        mutable bool taken = false;                    // its rows are on the device (Model::finish_lookup)
    };
    std::vector<Lookup> lookups;
    bool again = false;                                // each stage's layers run once before it over the experts in slots alone, which names their picks (Model::record_again)
    size_t lookup_rows = 0;                            // the rows each lookup scratch holds
};

// Why the rows of the passes in flight are given up (Model::rows_lost); a lost sum outranks an expert that never came.
enum class Lost { none, expert, sum };
inline const char* lost_text(Lost why) {
    return why == Lost::sum ? "a tensor group's sum gave up waiting for its peers" : "an expert cache did not get an expert that a step picked";
}
[[noreturn]] inline void refuse_rows(Lost why) { throw std::runtime_error(std::string("inference: ") + lost_text(why) + ", so no row of the passes in flight is read"); }

// Each device of a model with the count of its faults (Backend::faults) whose rows are all given up.
struct DeviceFaults {
    std::vector<std::pair<backend::Backend*, uint64_t>> settled;
    bool any() const noexcept {
        return std::any_of(settled.begin(), settled.end(), [](const auto& d) { return d.first->faults() != d.second; });
    }
};

// Where a context's passes run, as plain data Model fills: an activation arena per device, host-visible handoff buffers on each device a crossing leaves, the logits rows on the output device, and the tickets of the submissions.
// A forward grows it to the largest pass seen, while Model::reserve_passes sizes it once for passes in flight, each slot with its own handoff buffers and logits rows, and replaces nothing after that.
struct ExecContext {
    // Row i of the logits the last forward produced, in entry order, valid until the next forward through this context.
    // The first read waits on the pass's ticket, so forward itself never blocks: a caller with two contexts submits the next pass before it reads this one.
    const float* logits(size_t i) {
        ready(i);
        if (argmax) {
            row.resize(width);
            argmax_row(i, row.data());
            return row.data();
        }
        const void* p = logits_host.data() ? logits_host.data() : logits_buf->host_ptr();
        if (!p) throw std::runtime_error("inference: logits are not host visible");
        return (const float*)p + i * width;
    }
    // The id of row i's largest logit, ties to the lowest, after a pass whose rows were wanted only so (BatchEntry::argmax).
    // It is `width` where the largest is not finite or the row holds a NaN, whose row logits(i) then reads.
    uint32_t argmax_id(size_t i) {
        ready(i);
        if (!argmax) throw std::logic_error("inference: argmax ids of a pass that kept its logits rows");
        uint32_t id;
        std::memcpy(&id, (const float*)argmax_ids->host_ptr() + i, sizeof(id));
        return id;
    }
    // Logits row r of an argmax pass read back from the device, whole on one device or each member's slice of it on a tensor group (argmax_slices).
    void argmax_row(size_t r, float* out) {
        if (argmax_slices.empty()) backend->read(*argmax_logits, r * width * sizeof(float), out, width * sizeof(float));
        for (const ArgmaxSlice& s : argmax_slices) s.backend->read(*s.logits, r * s.n * sizeof(float), out + s.first, s.n * sizeof(float));
    }
    void ready(size_t i) {
        if (!logits_buf || i >= n_logits)
            throw std::out_of_range("inference: no such logits row");
        if (pending) {
            backend->wait(ticket);
            for (const auto& [b, t] : member_waits) b->wait(t);
            backend->raise(ticket);
            for (const auto& [b, t] : member_waits) b->raise(t);
            if (const Lost why = rows_lost(); why != Lost::none) refuse_rows(why);
            pending = false;
        }
    }
    size_t n_logits = 0;
    size_t width = 0;
    backend::Ticket ticket = 0;
    backend::Backend* backend = nullptr;
    std::vector<std::pair<backend::Backend*, backend::Ticket>> member_waits;   // on a tensor split, the pass's submissions on every other device, behind which its rows are read and its sums asked for
    bool pending = false;
    // An argmax pass's logits rows on the output device and their ids in host-visible memory, argmax_rows of each.
    // Refused once the device could not hold them, after which every pass keeps its rows on the host.
    bool argmax = false, argmax_refused = false;
    backend::BufferPtr argmax_logits, argmax_ids;
    size_t argmax_rows = 0;
    // On a tensor group the head's members keep their own logits rows (member_logits) and each its copy of the ids, which the embedding of a fed pass reads on that member; member_ids[0] is argmax_ids.
    struct ArgmaxSlice {
        backend::Backend* backend;
        backend::Buffer* logits;
        size_t n, first;
    };
    std::vector<ArgmaxSlice> argmax_slices;
    std::vector<backend::BufferPtr> member_ids;
    std::vector<float> row;

    struct Scratch {
        struct LookupScratch {
            std::vector<uint32_t> ids;
            std::vector<uint32_t> local, order;   // a split table's ids into this member's share, and 0 to count - 1 (Model::group_lookup)
            std::vector<uint32_t> grid_rows;      // each staged row's grid row of an F8_E4M3 table (Model::finish_lookup)
            backend::BufferPtr data;
            PreparedLookup view;
        };
        backend::BufferPtr arena;
        size_t rows = 0;
        size_t steps = 0;                      // the rows the plan's step slots hold, `rows` but in a context sized for held passes (ModelPlan::step_slots)
        size_t parts = 0;                      // the rows the plan's mixer slots hold, `rows` but in a context sized for held passes (ModelPlan::mixer_slots)
        size_t heads = 0;                      // the rows the plan's head slots hold, `rows` but in a context sized for held passes, where they are a part's rows or the logits rows, the more of the two (ModelPlan::head_slots)
        size_t held = 0;                       // the rows the plan's other slots hold, `rows` but where a held pass keeps its rows in lent expert slots (Model::open_room)
        std::vector<backend::Slice> at;        // per slot of the plan, its rows in the arena
        // The rows of the held pass that records in this set where they lie in lent expert slots, in order; empty while the arena holds them.
        struct Piece {
            size_t base = 0, rows = 0;
            std::vector<backend::Slice> at;    // as the set's `at`, from the piece's first row on
        };
        std::vector<Piece> pieces;
        std::vector<size_t> saved_offset;      // bytes, per slot when a marked single-entry state layer writes directly into Device::saved
        std::vector<backend::RowRun> entry_runs;   // the run list a part on this device may rebuild (Step::scratch): a device's own, since stages are recorded on a thread each
        std::vector<uint32_t> indices;            // host lookup scratch sized with the arena, consumed synchronously by backend gather calls
        std::vector<LookupScratch> lookups;
    };
    std::vector<Scratch> scratch;              // per device
    std::vector<Scratch> replies;              // per device, a second set for reply_rows rows, which a replies' pass takes (Pass::scratch) so its stage records between the groups of a chunk's in the first; empty where none was reserved
    size_t reply_rows = 0;
    // On a tensor split, the logits rows in host memory every member of the head's group imports (logits_buf the first member's view of them, member_rows each member's), into which each copies its vocabulary slice of each row.
    // Declared before every buffer that wraps them, so the views go first: a device keeps imported memory for as long as its buffer lives.
    core::HostPages logits_host;
    backend::BufferPtr logits_buf;
    size_t logit_rows = 0;
    std::vector<std::vector<backend::BufferPtr>> handoff;   // per device
    std::vector<std::vector<std::unique_ptr<backend::Handoff>>> links;   // per device, a Handoff for each of its handoff buffers where its backend serves a reader (Device::served)
    size_t handoff_rows = 0;
    size_t wide_rows = 0;                      // Placement::wide_rows where each sender's last handoff buffer is that one, else 0
    std::vector<std::unique_ptr<std::atomic<bool>>> wide_held;   // per device, whether a pass's rows are in that buffer
    std::function<void()> freed;               // called on a stage's thread once it has given a kept scratch set back in the middle of its stage (Model::take_chunks), so the stage that waits for the set starts then
    std::vector<Pass> passes;
    size_t slots = 0, pass_rows = 0;           // what reserve_passes froze it for: its pass slots and the rows a pass may take; zero slots while it grows
    size_t begun = 0;   // passes begun in it (Pass::begun)
    std::vector<backend::RowRun> part_runs;    // a streamed layer's group of entries, rebased
    std::vector<backend::Ticket> tickets;      // per device
    std::vector<backend::CSlice> carry;        // per entry, the row an embedded drafter's first context row reads (DraftRowsStep::carry)
    std::vector<backend::KVView> draft_views;       // per entry, a drafter's context views where they start past the history's first position (ModelPlan::draft_first)
    std::vector<backend::StateView> draft_states;   // per entry, a drafter's stage apart's views over its device's storage (Model::draft_context)
    // On a tensor split (Placement::width): per device, a group's collective on its first member, for the rows the arenas hold, and each member of the head's group its slice of the logits rows, which the first member gathers into logits_buf.
    std::vector<std::unique_ptr<backend::Collective>> collectives;
    // The sums that gave up in this context (Collective::gave_up): those of collectives since replaced, and the count whose rows are all given up (Model::settle_rows).
    uint64_t gave_up_before = 0, gave_up_settled = 0;
    const DeviceFaults* faults = nullptr;   // the model's, set as a forward finishes
    bool sums_lost() const noexcept {
        uint64_t n = gave_up_before;
        for (const auto& c : collectives) n += c && c->gave_up();
        return n != gave_up_settled;
    }
    Lost rows_lost() const noexcept { return sums_lost() ? Lost::sum : faults && faults->any() ? Lost::expert : Lost::none; }
    size_t collective_rows = 0;
    // Per device of a group that runs routed experts, a row of zeros its routed step clears a member's partial rows from (Step::zero).
    std::vector<backend::BufferPtr> zeros;
    std::vector<backend::BufferPtr> member_logits;
    std::vector<backend::BufferPtr> member_rows;   // each member's view of logits_host
};

// Prompt tokens a pass takes by default (Model::set_ubatch), and so the prompt rows a placement is fitted for.
inline constexpr int kDefaultUbatch = 512;
// The chunk a placement with a device expert cache prefers: a pass copies each layer's picked experts to the device once, so a wider pass copies fewer a token (docs/src/model-runtime.md).
inline constexpr int kCachedUbatch = 2048;
// How many times the busiest device's layers a split must hold before passes in flight gain more than they pull again, where slots miss experts (docs/MOE-OFFLOAD.md, Expert homes).
inline constexpr double kCachedOverlap = 1.5;
// The prompt tokens a pass takes: `ubatch` where given, else the default.
inline int pass_ubatch(int ubatch) { return ubatch > 0 ? ubatch : kDefaultUbatch; }

// The positions a model's caches are budgeted for: the options' tokens, else the whole context.
inline size_t kv_tokens(const ModelPlan& plan, const ModelOptions& options) {
    return options.kv_tokens ? options.kv_tokens : plan.context_length;
}

// The bytes one layer of `shape` keeps per position: K and V at the requested types, with any auxiliary row kept in F32.
inline size_t kv_bytes_per_position(backend::KVShape shape, const ModelOptions& options, size_t auxiliary = 0) {
    return backend::size_add(backend::size_mul(backend::size_mul(shape.heads, shape.dim),
                             backend::kv_elem_bytes(options.kv_k) + backend::kv_elem_bytes(options.kv_v)),
                             backend::size_mul(auxiliary, sizeof(float)));
}
inline size_t kv_bytes_per_position(const ModelPlan& plan, const ModelOptions& options, size_t auxiliary = 0) {
    return kv_bytes_per_position(backend::KVShape{plan.kv_heads, plan.head_dim}, options, auxiliary);
}

// A plan's cache type settled once for the fit and the model: one declaring a native format (LayerPlan::native) takes it unless a flag gives f32, refusing f16 and two types; one declaring none refuses native.
// Settling swaps each declaring layer's widths with its declared ones where the type changes, so settling a settled plan again leaves it as it is.
inline void settle_cache(ModelPlan& plan, ModelOptions& options) {
    using backend::KVType;
    const bool declares = std::any_of(plan.layers.begin(), plan.layers.end(), [](const LayerPlan& l) { return l.native.has_value(); });
    if (!declares) {
        if (options.kv_k == KVType::native) throw std::runtime_error("--cache-type-k: this model declares no native cache format");
        if (options.kv_v == KVType::native) throw std::runtime_error("--cache-type-v: this model declares no native cache format");
        return;
    }
    const auto side = [](KVType& t, bool given, const char* flag) {
        if (!given) t = KVType::native;
        else if (t == KVType::f16) throw std::runtime_error(std::string(flag) + ": this model keeps its cache in native or f32, not f16");
    };
    side(options.kv_k, options.kv_k_given, "--cache-type-k");
    side(options.kv_v, options.kv_v_given, "--cache-type-v");
    if (options.kv_k != options.kv_v)
        throw std::runtime_error(std::string("--cache-type-k and --cache-type-v: this model keeps one cache type for both sides, not ") +
                                 backend::kv_type_name(options.kv_k) + " and " + backend::kv_type_name(options.kv_v));
    if ((options.kv_k == KVType::native) == plan.native) return;
    // An embedded drafter that declares a format keeps its cache in the plan's type, as the layers do.
    const auto swap = [](LayerPlan& layer) {
        if (!layer.native) return;
        std::swap(layer.kv_pool_width, layer.native->pool_width);
        std::swap(layer.state_tail, layer.native->state_tail);
    };
    for (LayerPlan& layer : plan.layers) swap(layer);
    if (plan.drafter) swap(*plan.drafter);
    plan.native = !plan.native;
}

// The type a storage keeps K and V rows in: native ones as F32, since a plan that declares a format keeps them for no layer but an embedded drafter.
inline backend::KVType stored_kv(backend::KVType t) { return t == backend::KVType::native ? backend::KVType::f32 : t; }

class Model {
public:
    // The realized device topology, captured once after placement validation. Indices refer to this model's backend vector; tensor groups are consecutive members.
    struct Topology {
        enum class Mode { single, layer, tensor, staged_tensor };
        struct Device { size_t index = 0, member = 0; bool used = false; };
        struct Stage { size_t index = 0; int first_layer = 0, end_layer = 0; std::vector<size_t> members; };
        struct Lookup {
            size_t layer = 0, rows = 0, row_bytes = 0, bytes = 0;
            uint32_t type = 0;
            LookupStorage storage = LookupStorage::device;
            std::vector<size_t> members;
        };
        struct Layer {
            size_t index = 0;
            std::vector<size_t> mixer_members, ffn_members, stream_members;
            bool routed = false;
            size_t stream_min_prompt_tokens = 0;
        };
        Mode mode = Mode::single;
        bool mixed_roles = false;
        size_t tensor_width = 1;
        std::vector<Device> devices;
        std::vector<Stage> stages;
        std::vector<size_t> embedding_members, head_members;
        std::vector<Layer> layers;
        std::vector<Lookup> lookups;
    };

    // Where a routed model's experts are and what its passes did with them since the load (docs/SERVER.md, Protocol); nothing for a model without routed layers.
    struct Experts {
        // device: every expert on its layer's devices; host: some layers' experts computed on the CPU; cache and homes: those read through device slots, filled at the load without a routing profile or by one.
        enum class Mode { device, host, cache, homes };
        // One device's routed layers: their experts, those of layers whole on it, and its expert slots with the memory they take.
        // A device's copy link over a kind of pass (ExpertSlots::RingCounts): its waves, the reader's time waiting for them and filling them, and of the filling the time on each link, the waves of both and what their copies waited for their reads.
        struct Link {
            uint64_t waves = 0, idle_ns = 0, fill_ns = 0, copy_ns = 0, disk_ns = 0, mixed = 0, held_ns = 0;
            uint64_t pull_ns = 0, empty_ns = 0, after_ns = 0, rest_pulled = 0;   // the reader's time behind pulls that copied, behind none and after its reads, and the experts copied in none of these (RingCounts)
        };
        struct Device {
            size_t index = 0, experts = 0, resident = 0, slots = 0, slots_bytes = 0;
            Link prompt{}, decode{};
        };
        // Picks, a token times its experts a layer; those computed on the CPU; and the experts copied to a device, one copy serving a pass's every pick of it.
        struct Work { uint64_t picks = 0, on_cpu = 0, pulled = 0; };
        Mode mode = Mode::device;
        size_t routed_layers = 0, experts_per_layer = 0, picks_per_token = 0;
        size_t host_layers = 0, host_bytes = 0;   // the layers whose experts the host keeps, and those experts' bytes in its memory
        std::string homes_file;
        double home_picks = 0;
        std::vector<Device> devices;
        Work prompt, decode;
        uint64_t read_bytes = 0, read_ns = 0, cpu_ns = 0;   // the bytes copied to devices, the time reading those for slots, and the CPU's on host layers
        uint64_t disk_ns = 0, disk_sum_ns = 0, disk_reads = 0, disk_peak = 0;   // the disk link of the host's tier (ExpertTier::Counts): the time any expert was read from a file, the reads' own times summed, those reads and the most at once
    };

    // Construct from a model's weights on one backend (the CPU by default) or over several with a placement of every role, each weight put on its host backend by `adopt`, planned here or given the plan plan_model made.
    // The views are not kept; the bytes a backend adopted in place must outlive the Model (Backend::adopt).
    explicit Model(const ModelWeights& weights,
                   backend::BackendPtr backend = backend::make_cpu_backend(),
                   ModelOptions options = ModelOptions{})
        : Model(weights, std::vector<backend::BackendPtr>{std::move(backend)}, Placement{}, options) {}
    Model(const ModelWeights& weights, std::vector<backend::BackendPtr> backends,
          Placement placement, ModelOptions options = ModelOptions{}, const AdoptWeight& adopt = {})
        : Model(weights, plan_model(weights), std::move(backends), std::move(placement), options, adopt) {}
    Model(const ModelWeights& weights, ModelPlan plan, std::vector<backend::BackendPtr> backends,
          Placement placement, ModelOptions options = ModelOptions{}, const AdoptWeight& adopt = {})
        : place_(std::move(placement)), options_(options), arch_(weights.arch), plan_(std::move(plan)) {
        if (backends.empty()) throw std::runtime_error("inference: missing backend");
        settle_cache(plan_, options_);
        // The reserve the host pool leaves the host is fixed here, from what the host has before this model takes its buffers, as the fit's is, and does not shrink as memory falls.
        const size_t host = host_available().value_or(0);
        host_reserve_ = core::host_reserve(host), tier_reserve_ = tier_reserve_for(host);
        for (const auto& b : backends)
            if (!b) throw std::runtime_error("inference: missing backend");
        if (!options_.device_dtypes.empty() && options_.device_dtypes.size() != backends.size())
            throw std::runtime_error("inference: dtype policy does not cover every device");
        for (size_t i = 0; i < backends.size(); ++i) {
            backends[i]->set_run_dtype(options_.device_dtypes.empty() ? options_.dtype : options_.device_dtypes[i], options_.copies);
            backends[i]->set_repack_budget(i < options_.repack_budgets.size() ? options_.repack_budgets[i] : SIZE_MAX);
        }
        const size_t n_layer = plan_.layers.size();
        for (const LayerPlan& layer : plan_.layers) {
            if (layer.lookup) {
                const auto role = std::find_if(layer.roles.begin(), layer.roles.end(), [&](const Role& r) { return r.id == layer.lookup->role; });
                if (!layer.lookup->rows || role == layer.roles.end() || role->id >= plan_.role_ids ||
                    role->kind != RoleKind::gather || role->part != Part::mixer)
                    throw std::logic_error("inference: lookup needs a mixer gather role and rows");
            }
            if (layer.kv_aux && layer.cache != Cache::kv)
                throw std::logic_error("inference: auxiliary KV rows need a KV layer");
            if (layer.kv_pool && !keeps_kv(layer)) throw std::logic_error("inference: pooled KV rows need a KV or entries layer");
            if (layer.cache == Cache::entries && !layer.headroom) throw std::logic_error("inference: an entries layer needs headroom for a pass after a mark");
            if (layer.entry_source >= 0) {
                const size_t s = (size_t)layer.entry_source, l = (size_t)(&layer - plan_.layers.data());
                if (s >= l || layer.cache != Cache::entries || layer.kv_pool || plan_.layers[s].cache != Cache::entries || !plan_.layers[s].kv_pool)
                    throw std::logic_error("inference: an entries layer reads the pooled rows of an earlier entries layer and keeps none of its own");
            }
            entries_ = entries_ || layer.cache == Cache::entries;
            if (layer.cache == Cache::entries) entries_headroom_ = entries_headroom_ ? std::min(entries_headroom_, layer.headroom) : layer.headroom;
            kv_aux_ = backend::size_add(kv_aux_, backend::size_mul(layer.kv_aux_floats(), sizeof(float)));
            if (!layer.token_history) continue;
            // Several layers may read the history, one tail a sequence, so they agree on its width and padding (docs/DEEPSEEK4.md, section 4.3).
            if ((token_width_ && (layer.token_history != token_width_ || layer.token_padding != token_padding_)) || !keeps_slot(layer) ||
                layer.token_padding >= plan_.vocab)
                throw std::logic_error("inference: token history needs recurrent layers of one width and padding, a padding ID in the vocabulary");
            token_width_ = layer.token_history;
            token_padding_ = layer.token_padding;
        }
        if (plan_.drafter)
            kv_aux_ = backend::size_add(kv_aux_, backend::size_mul(backend::size_mul(plan_.drafter->kv_aux_floats(), sizeof(float)), plan_.draft_kv_layers));
        for (size_t i = 0; i < plan_.carried.size(); ++i)
            if (!plan_.carried[i].slot || plan_.carried[i].slot >= plan_.slots.size() || (i && plan_.carried[i].slot <= plan_.carried[i - 1].slot) ||
                plan_.carried[i].from < 0 || plan_.carried[i].from > (int)plan_.layers.size())
                throw std::logic_error("inference: carried slots must be ascending arena slots past the residual");
        // One storage gives every layer of a device the same heads, so entries, which keep none, and K and V do not share a model.
        if (entries_ && std::any_of(plan_.layers.begin(), plan_.layers.end(), [](const LayerPlan& l) { return l.cache == Cache::kv; }))
            throw std::logic_error("inference: a plan keeps KV layers or entries layers, not both");
        // An entries layer keeps no saved inputs: a retract inside a mark sets lengths alone, so a pass after a mark takes at most every ring's headroom, and a longer draft is verified in several passes.
        if (entries_ && options_.mark_slots && options_.mark_rows > entries_headroom_) {
            if (entries_headroom_ < 2)
                throw std::runtime_error("inference: a mark of " + std::to_string(options_.mark_rows) + " rows needs an entries layer's rings to hold 2 rows beyond what its rows read, and one holds " +
                                         std::to_string(entries_headroom_));
            options_.mark_rows = entries_headroom_;
        }
        if (std::any_of(plan_.layers.begin(), plan_.layers.end(), [](const LayerPlan& l) { return l.cache == Cache::state; })) entries_headroom_ = 0;
        if (entries_ && std::any_of(plan_.layers.begin(), plan_.layers.end(), [](const LayerPlan& l) { return l.cache == Cache::entries && !l.native; }))
            throw std::logic_error("inference: an entries layer declares no native cache format");

        if (place_.mixer_device.empty() && place_.ffn_device.empty()) {
            place_.mixer_device.assign(n_layer, 0);
            place_.ffn_device.assign(n_layer, 0);
        }
        if (place_.mixer_device.size() != n_layer ||
            place_.ffn_device.size() != n_layer)
            throw std::runtime_error("inference: placement does not cover every layer");
        // A tensor group is named by its first member, its other members the backends after it (Placement::width).
        width_ = place_.width;
        if (!width_ || backends.size() % width_)
            throw std::runtime_error("inference: a tensor width of " + std::to_string(width_) + " needs whole groups of devices, and " + std::to_string(backends.size()) + " were given");
        auto device_index = [&](int d) {
            if (d < 0 || (size_t)d >= backends.size())
                throw std::runtime_error("inference: placement names a device the model does not have");
            if ((size_t)d % width_) throw std::runtime_error("inference: placement names a device that is not the first of its tensor group");
            return (size_t)d;
        };
        device_index(place_.embed_device);
        device_index(place_.output_device);
        if (width_ > 1) {
            shard::check_plan(plan_, weights.tensors, width_);
            if (place_.stream_from) throw std::logic_error("inference: a tensor group streams no layer");
            // A group's members are one kind of device, whose weight types and ops its first member's checks below stand for, with a collective among them.
            for (size_t g = 0; g < backends.size(); g += width_) {
                std::vector<backend::Backend*> members;
                for (size_t m = g; m < g + width_; ++m) {
                    if (backends[m]->is_cpu() != backends[g]->is_cpu()) throw std::runtime_error("inference: a tensor group's devices are of one kind");
                    members.push_back(backends[m].get());
                }
                if (!backends[g]->join(members, 1, 1)) throw std::runtime_error("inference: the backends of a tensor group have no cross-device sum");
            }
        }
        std::vector<bool> used(weights.tensors.size(), false);
        auto type_name = [](uint32_t id) {
            const quant::StorageType* type = quant::storage_type(id);
            return type ? std::string(type->name) + " (" + std::to_string(id) + ")" : std::to_string(id);
        };
        // A source is read on the host to fill a table, never by a backend.
        auto accepts = [&](const Role& role, size_t device) {
            return !role.tensor || role.kind == RoleKind::source || backends[device]->supports_type(weights.tensors[*role.tensor].type);
        };
        auto require_type = [&](const Role& role, size_t device, const std::string& part, bool lookup = false) {
            if (role.tensor && weights.tensors[*role.tensor].row_source && !lookup)
                throw std::runtime_error("inference: external row source needs a declared lookup " + role.name);
            if (role.tensor) {
                used[*role.tensor] = true;
                if (weight_scale_count(weights, *role.tensor)) used[*weights.tensors[*role.tensor].scale] = true;
            }
            if (!accepts(role, device)) {
                const TensorView& t = weights.tensors[*role.tensor];
                throw std::runtime_error("inference: " + part + " needs tensor " + t.name + " of type " + type_name(t.type) +
                                         ", which the backend of device " + std::to_string(device) + " does not support");
            }
        };
        for (const Role& role : plan_.pass)
            require_type(role, device_of(role.part, 0), role.part == Part::embed ? "embedding" : "head");
        for (const OpUse& u : plan_.pass_ops) {
            if (u.part != Part::embed && u.part != Part::head)
                throw std::runtime_error("inference: a pass op must belong to the embedding or head");
            if (!backends[device_of(u.part, 0)]->implements(u.op))
                throw std::runtime_error(std::string("inference: the ") + (u.part == Part::embed ? "embedding" : "head") +
                                         " needs " + backend::op_name(u.op) + ", which the backend of its device does not implement");
        }
        // An embedded drafter runs beside the head but for its stages, each on the device the split put it (Placement::draft_device), and every op of it on each device it runs on.
        if (plan_.drafter) {
            if (!place_.draft_device.empty() && place_.draft_device.size() != plan_.drafter->stages.size())
                throw std::runtime_error("inference: placement does not place every stage of the embedded drafter");
            for (int d : place_.draft_device) device_index(d);
            for (size_t st = 0; st < std::max<size_t>(1, draft_route_size()); ++st)
                if (std::find(draft_devices_.begin(), draft_devices_.end(), draft_route(st)) == draft_devices_.end()) draft_devices_.push_back(draft_route(st));
            draft_apart_ = draft_devices_.size() > 1 || draft_devices_[0] != (size_t)place_.output_device;
            for (const Role& role : plan_.drafter->roles) require_type(role, drafter_device(role), "embedded drafter");
            for (const OpUse& u : plan_.drafter->ops)
                for (size_t d : draft_devices_)
                    for (size_t at : {d, (size_t)place_.output_device, draft_table_device()})
                        if (!backends[at]->implements(u.op))
                            throw std::runtime_error(std::string("inference: the embedded drafter needs ") + backend::op_name(u.op) +
                                                     ", which the backend of its device does not implement");
        }
        // Home weights must run on their assigned device before anything is adopted; a stream destination that lacks a weight type leaves the whole layer at home.
        stream_device_.assign(n_layer, -1);
        // The layers eligible to stream that stay at home, by what their device lacks, for the note a load prints (stream_note).
        std::vector<std::pair<std::string, std::string>> home;
        for (size_t l = 0; l < n_layer; ++l) {
            const LayerPlan& layer = plan_.layers[l];
            const size_t a = device_index(place_.mixer_device[l]), f = device_index(place_.ffn_device[l]);
            if (layer.ffn_reads_state && a != f) throw std::logic_error("inference: a feed-forward part that reads its layer's state slot runs on its mixer's device");
            // Experts read in place on the host beside a mixer on a device that copies its weights.
            bool streamed = layer.routed && (place_.stream_from || !place_.expert_slots.empty()) && a != f && !backends[a]->reads_in_place() && backends[f]->reads_in_place();
            std::string lacks;
            for (const Role& role : layer.roles) {
                if (role.tensor && weights.tensors[*role.tensor].row_source) {
                    const TensorView& t = weights.tensors[*role.tensor];
                    if (!layer.lookup || layer.lookup->role != role.id || !layer.lookup->rows ||
                        role.kind != RoleKind::gather || role.part != Part::mixer || role.stream != Stream::none ||
                        role.shard.axis != Axis::none || role.in != t.row_source->columns() || role.out != t.row_source->rows() ||
                        t.type != t.row_source->type() || t.bytes != t.row_source->bytes())
                        throw std::runtime_error("inference: incompatible external row source " + t.name);
                }
                require_type(role, device_of(role.part, l), "layer " + std::to_string(l) + "'s " +
                             (role.part == Part::mixer ? "mixer" : "feed-forward part"), layer.lookup && layer.lookup->role == role.id);
                if (streamed && role.stream != Stream::none && !accepts(role, a)) {
                    streamed = false;
                    lacks = std::string("type ") + type_name(weights.tensors[*role.tensor].type);
                }
            }
            // Every op a part issues beyond the common set runs on its device; a stream destination without one of the feed-forward part's leaves the layer at home, as a type does.
            for (const OpUse& u : layer.ops) {
                if (u.part == Part::mixer) {
                    if (!backends[a]->implements(u.op)) refuse_op(l, u);
                    continue;
                }
                if (!backends[f]->implements(u.op)) refuse_op(l, u);
                if (streamed && !backends[a]->implements(u.op)) {
                    streamed = false;
                    lacks = backend::op_name(u.op);
                }
            }
            if (streamed) stream_device_[l] = (int)a;
            else if (!lacks.empty()) {
                const auto at = std::find_if(home.begin(), home.end(), [&](const auto& h) { return h.first == lacks; });
                if (at == home.end()) home.push_back({lacks, std::to_string(l)});
                else at->second += ", " + std::to_string(l);
            }
        }
        for (const auto& h : home)
            stream_note_ += "streamed experts: the device lacks " + h.first + ", so these layers run their experts on the host: " + h.second + "\n";
        // Metadata-only file access admits known storage layouts; model construction still refuses an unreadable unused tensor.
        for (size_t i = 0; i < weights.tensors.size(); ++i) {
            const TensorView& t = weights.tensors[i];
            if (!used[i] && std::none_of(backends.begin(), backends.end(), [&](const backend::BackendPtr& b) { return b->supports_type(t.type); }))
                throw std::runtime_error("inference: unused tensor " + t.name + " of type " + type_name(t.type) + " is not supported by any model backend");
        }
        devices_.reserve(backends.size());
        for (auto& b : backends) {
            devices_.push_back(std::make_unique<Device>());
            devices_.back()->b = std::move(b);
            faults_.settled.push_back({devices_.back()->b.get(), devices_.back()->b->faults()});
            devices_.back()->kv_local.assign(n_layer, -1);
            devices_.back()->state_local.assign(n_layer, -1);
        }
        appends_.assign(n_layer, false);
        devices_[(size_t)place_.embed_device]->used = true;
        devices_[(size_t)place_.output_device]->used = true;
        for (int l = 0; l < (int)n_layer; ++l) {
            Device& a = *devices_[device_index(place_.mixer_device[(size_t)l])];
            ++a.mixer_layers;
            if (keeps_kv(plan_.layers[(size_t)l])) {
                a.kv_local[(size_t)l] = a.kv_layers++;
                ++kv_layers_;
            }
            // A reader takes its source's storage layer, which on a device the source does not run on is a replica the first reader there makes and fills.
            if (const int s = plan_.layers[(size_t)l].entry_source; s >= 0) {
                if (a.kv_local[(size_t)s] < 0) {
                    a.kv_local[(size_t)s] = a.kv_layers++;
                    appends_[(size_t)l] = true;
                    kv_aux_ = backend::size_add(kv_aux_, backend::size_mul(plan_.layers[(size_t)s].kv_aux_floats(), sizeof(float)));
                }
                a.kv_local[(size_t)l] = a.kv_local[(size_t)s];
            }
            if (keeps_slot(plan_.layers[(size_t)l])) {
                a.state_local[(size_t)l] = a.state_layers++;
                ++state_layers_;
            }
            a.used = true;
            devices_[device_index(place_.ffn_device[(size_t)l])]->used = true;
        }
        // A stage is a run of consecutive layers whose mixers sit on one device, and a device may run several (stage rounds, docs/MULTI-DEVICE.md).
        // A device's storage is reserved and committed once a pass, by its first stage, and its later stages write through that pass's views.
        for (int l = 0; l < (int)n_layer; ++l) {
            const size_t a = (size_t)place_.mixer_device[(size_t)l];
            if (!stages_.empty() && stages_.back().device == a) { stages_.back().end = l + 1; continue; }
            Stage st{a, l, l + 1, {}};
            st.round = devices_[a]->rounds++;
            if (!st.round) ++stage_devices_;
            stages_.push_back(std::move(st));
        }
        clock_.reserve(stages_.size());
        {
            std::vector<size_t> device;
            for (const Stage& st : stages_) device.push_back(st.device);
            periods_.set_devices(std::move(device));
            periods_.set_streamed(streams_experts());
        }
        // The drafter's cache is one more layer of the head's device's storage, KV the last stage reserves and commits with its own, or a state layer of each device holding a stage; the head sits on the last stage's device.
        if (plan_.drafter) {
            if ((size_t)place_.output_device != stages_.back().device)
                throw std::runtime_error("inference: an embedded drafter runs on the last stage's device, where the head must be");
            const bool paired = !plan_.draft_pairs.empty();
            if (paired ? plan_.drafter->cache != Cache::none : plan_.drafter->cache != Cache::kv && plan_.drafter->cache != Cache::entries)
                throw std::logic_error("inference: an embedded drafter keeps KV or entries, a paired one none");
            // A paired drafter's stage reads its target layer's views on that layer's device, where the split put the stage, and the correction reads the last one's on the head's.
            if (paired) {
                const size_t pairs = plan_.draft_pairs.size();
                if (plan_.draft_sums % pairs || (draft_apart_ && pairs != draft_route_size()))
                    throw std::runtime_error("inference: a paired drafter runs a stage a target layer, as many parts a stage");
                for (size_t st = 0; st <= pairs; ++st) {
                    const size_t l = plan_.draft_pairs[std::min(st, pairs - 1)];
                    const Device& at = *devices_[st < pairs ? draft_stage_device(st) : (size_t)place_.output_device];
                    const bool kv = l < plan_.layers.size() && keeps_kv(plan_.layers[l]), state = l < plan_.layers.size() && keeps_slot(plan_.layers[l]);
                    if ((!kv && !state) || (kv && at.kv_local[l] < 0) || (state && at.state_local[l] < 0))
                        throw std::runtime_error("inference: a paired drafter's target layer " + std::to_string(l) + " is not on the device of the stage reading it");
                }
            }
            if (carries_row(plan_) && !state_layers_ && !keeps_slot(*plan_.drafter))
                throw std::logic_error("inference: an embedded drafter carries its row in a state slot, which this model has none of");
            if (plan_.draft_picks && (!carries_row(plan_) || !plan_.draft_picks_slot || plan_.slots.at(plan_.draft_picks_slot) != plan_.draft_picks))
                throw std::logic_error("inference: an embedded drafter's carried picks ride its carried row, from a slot as wide as they are");
            if (draft_apart_) {
                // Stages apart keep their state where they run, a layer of every device that holds one, and a draft's rows cross through the handoff buffers (docs/SPECULATIVE.md, section 9).
                size_t carried = plan_.residual;
                for (const ModelPlan::Carried& c : plan_.draft_carried) carried = backend::size_add(carried, plan_.slots.at(c.slot));
                if (keeps_kv(*plan_.drafter) || (carries_row(plan_) && !paired) || plan_.draft_sums % draft_route_size() || !plan_.draft_ids || !plan_.draft_rows_x ||
                    carried > handoff_width(plan_) || plan_.slots.at(plan_.draft_rows_x) > handoff_width(plan_) || plan_.slots.at(plan_.draft_ids) > handoff_width(plan_))
                    throw std::logic_error("inference: a drafter whose stages run apart keeps a state slot, as many parts a stage and rows a handoff holds");
                for (size_t d : draft_devices_)
                    if (!devices_[d]->mixer_layers) throw std::runtime_error("inference: an embedded drafter's stage runs on a device that holds no layers");
            }
            carry_undo_ = carries_row(plan_) && !paired && entries_headroom_ && !draft_apart_;
            if (keeps_kv(*plan_.drafter)) {
                if (!plan_.draft_kv_layers) throw std::logic_error("inference: a KV drafter keeps no KV layer");
                Device& head = *devices_[(size_t)place_.output_device];
                drafter_kv_ = (size_t)head.kv_layers;
                head.kv_layers += (int)plan_.draft_kv_layers;
                // Each member of a group keeps a drafter of its own shape whole.
                kv_drafter_ = backend::size_mul(backend::size_mul(plan_.draft_kv_layers, kv_bytes_per_position(draft_kv_shape(plan_), options_)), plan_.draft_kv.heads ? width_ : 1);
            }
            drafter_state_.assign(devices_.size(), SIZE_MAX);
            for (size_t d : draft_devices_) {
                if (!keeps_slot(*plan_.drafter)) break;
                drafter_state_[d] = (size_t)devices_[d]->state_layers++;
                ++state_layers_;
            }
        }
        for (size_t s = 0; s < stages_.size(); ++s) {
            Stage& st = stages_[s];
            auto touch = [&](size_t d) {
                if (std::find(st.touches.begin(), st.touches.end(), d) == st.touches.end()) st.touches.push_back(d);
            };
            touch(st.device);
            for (int l = st.first; l < st.end; ++l) touch(layer_cached((size_t)l) ? st.device : (size_t)place_.ffn_device[(size_t)l]);
            if (s == 0) touch((size_t)place_.embed_device);
            if (s + 1 == stages_.size()) touch((size_t)place_.output_device);
        }
        // A prompt's chunks flow through the stages together when nothing crosses inside a stage: the embedding on the first stage's device, the head on the last's, every feed-forward block beside its mixer or cached on its device.
        const bool whole = stages_alone(place_, [&](size_t l) { return layer_cached(l); });
        pipelined_ = whole && stages_.size() > 1;
        one_whole_ = whole && stages_.size() == 1;
        // A stage's thread then records on its own device alone, which the drafter's parts there wait for (Recording).
        // A stage that is not pipelined may also record on a device that runs no mixer, head or drafter table, as on the CPU holding --cpu-moe's experts.
        bool alone = draft_apart_ && stages_.size() > 1;
        for (const Stage& st : stages_)
            for (size_t d : st.touches)
                alone = alone && (d == st.device || (!devices_[d]->mixer_layers && d != (size_t)place_.output_device && d != draft_table_device()));
        if (draft_apart_ && !pipelined_ && !alone) throw std::runtime_error("inference: an embedded drafter's stages run apart from the head on a layer split whose stages each run on one device");
        if (draft_apart_) {
            draft_step_slots_ = {{0, 0}};
            draft_step_slots_.insert(draft_step_slots_.end(), plan_.draft_carried.begin(), plan_.draft_carried.end());
            draft_id_slots_ = {{plan_.draft_ids, 0}};
            draft_rows_slots_ = {{plan_.draft_rows_x, 0}};
        }
        // The residual leaves a device wherever the next role on its path (the embedding, each layer's mixer and feed-forward block, the head) sits on another.
        // A feed-forward block away from its mixer sends too, since a streamed layer's host rows cross back from it to the mixer's device.
        size_t at = (size_t)place_.embed_device;
        for (int l = 0; l < (int)n_layer; ++l) {
            const size_t a = (size_t)place_.mixer_device[(size_t)l], f = layer_cached((size_t)l) ? a : (size_t)place_.ffn_device[(size_t)l];
            if (a != at) devices_[at]->sends = true;
            if (f != a) devices_[a]->sends = devices_[f]->sends = true;
            at = f;
        }
        if ((size_t)place_.output_device != at) devices_[at]->sends = true;
        // A drafter whose stages run apart sends from the head to each stage's device and along its route back to the head, and from the head to the table's device and on to stage 0's where they differ (Model::readers).
        for (size_t i = 0; draft_apart_ && i < draft_route_size(); ++i)
            if (draft_route(i) != draft_route(i + 1)) devices_[draft_route(i)]->sends = devices_[(size_t)place_.output_device]->sends = true;
        if (draft_apart_ && draft_table_device() != draft_stage_device(0)) devices_[draft_table_device()]->sends = devices_[(size_t)place_.output_device]->sends = true;
        // Which of each sender's readers its backend orders on the devices, asked once; every pass's Handoffs answer the same.
        for (size_t d = 0; d < devices_.size(); ++d) {
            Device& dev = *devices_[d];
            if (!dev.sends) continue;
            dev.readers = readers(d);
            std::vector<backend::Backend*> to;
            for (size_t r : dev.readers) to.push_back(devices_[r]->b.get());
            const auto h = dev.b->handoff(to);
            dev.served.assign(dev.readers.size(), 0);
            for (size_t r = 0; h && r < dev.readers.size(); ++r) dev.served[r] = h->serves(r) && (place_.event_crossings || !h->by_events());
        }
        // A held pass crosses a ubatch at a time where every crossing is a stage boundary a Handoff orders (crosses_in_chunks, place_experts.hpp).
        chunked_ = pipelined_;
        for (const auto& dev : devices_) chunked_ = chunked_ && (!dev->sends || std::find(dev->served.begin(), dev->served.end(), 0) == dev->served.end());
        // A tensor group's other members hold the layers and caches its first member does and run what it runs, each on its shards; the residual leaves the group from its first member.
        if (width_ > 1) {
            bool beside = place_.embed_device == (int)stages_.front().device && place_.output_device == (int)stages_.back().device;
            for (size_t l = 0; l < n_layer; ++l) beside = beside && place_.ffn_device[l] == place_.mixer_device[l];
            if (!beside) throw std::runtime_error("inference: a tensor split runs the embedding on the first stage's group, the head on the last's and each feed-forward block beside its mixer");
            for (size_t d = 0; d < devices_.size(); ++d) {
                Device& m = *devices_[d];
                const Device& first = *devices_[d - d % width_];
                m.member = d % width_;
                if (!m.member) continue;
                m.used = first.used;
                m.mixer_layers = first.mixer_layers;
                m.kv_layers = first.kv_layers;
                m.state_layers = first.state_layers;
                m.kv_local = first.kv_local;
                m.state_local = first.state_local;
            }
        }
        try {
            resolve_tensors(weights, adopt);
            topology_ = make_topology();
            experts_ = place_experts();

            // Each device whose mixer layers keep KV gets a storage for exactly those layers, with its own block size and pool.
            // Budget: the option's tokens, else the whole context; storage is backed on demand, so a short chat does not allocate it, unless the options back it whole.
            const size_t budget = kv_tokens(plan_, options_);
            for (auto& dp : devices_) {
                Device& d = *dp;
                if (!d.kv_layers) continue;
                // A shared prefix ends on a whole block of the largest size (kv_block_tokens), which is whole in every storage only when the sizes nest.
                for (const Device* other : storages_) {
                    const size_t a = d.b->kv_layout().block_tokens, b = other->b->kv_layout().block_tokens;
                    if (std::max(a, b) % std::min(a, b))
                        throw std::runtime_error("inference: cache blocks of " + std::to_string(a) + " and " + std::to_string(b) +
                                                 " tokens in one model; a split needs one size to divide the other");
                }
                // A tensor group's members each keep their KV heads, in blocks of the one pool its first member holds, so one block table serves them all.
                std::vector<size_t> auxiliary((size_t)d.kv_layers, 0);
                std::vector<backend::AuxiliaryPool> pools((size_t)d.kv_layers);
                for (size_t l = 0; l < plan_.layers.size(); ++l)
                    if (d.kv_local[l] >= 0 && plan_.layers[l].entry_source < 0) {
                        auxiliary[(size_t)d.kv_local[l]] = plan_.layers[l].kv_aux;
                        pools[(size_t)d.kv_local[l]] = {plan_.layers[l].kv_pool, shard::pool_width(plan_.layers[l], width_)};
                    }
                if (plan_.drafter && keeps_kv(*plan_.drafter) && (size_t)(&dp - devices_.data()) / width_ == (size_t)place_.output_device / width_) {
                    for (size_t k = drafter_kv_; k < drafter_kv_ + plan_.draft_kv_layers; ++k) {
                        auxiliary[k] = plan_.drafter->kv_aux;
                        pools[k] = {plan_.drafter->kv_pool, shard::pool_width(*plan_.drafter, width_)};
                    }
                }
                // A drafter whose KV layers have a shape of their own, or one that runs whole on a group's first member, gives each layer of the head's storage its shape, on every member of the head's group where it does not run whole.
                std::vector<backend::KVShape> shapes;
                const size_t at = (size_t)(&dp - devices_.data());
                if ((plan_.draft_kv.heads || (width_ > 1 && drafts_whole(plan_))) && plan_.drafter && keeps_kv(*plan_.drafter) &&
                    (drafts_whole(plan_) ? at == (size_t)place_.output_device : at / width_ == (size_t)place_.output_device / width_)) {
                    shapes.assign((size_t)d.kv_layers, backend::KVShape{shard::kv_heads(plan_, width_), plan_.head_dim});
                    std::fill(shapes.begin() + (std::ptrdiff_t)drafter_kv_, shapes.begin() + (std::ptrdiff_t)(drafter_kv_ + plan_.draft_kv_layers), draft_kv_shape(plan_));
                }
                d.storage = d.b->kv_alloc((size_t)d.kv_layers, shard::kv_heads(plan_, width_), plan_.head_dim,
                                          budget, stored_kv(options_.kv_k), stored_kv(options_.kv_v), auxiliary, pools, shapes);
                if (options_.kv_backed) d.storage->back_all();
                if (d.member) {
                    d.storage_index = devices_[(size_t)(&dp - devices_.data()) - d.member]->storage_index;
                    continue;
                }
                d.pool.configure(d.storage->max_blocks());
                d.storage_index = (int)storages_.size();
                storages_.push_back(&d);
            }
            // Each device whose mixer layers keep a state holds every slot of theirs from now on, zeroed, so no pass allocates state.
            // A tensor group's members each keep the state of their K and V heads and save a mark's inputs at their share of each width, under the slot ids the group shares.
            if (state_layers_) {
                const size_t slots = backend::size_add(backend::size_add(options_.state_slots, options_.checkpoint_slots), options_.mark_slots);
                if (token_width_) {
                    // The first stage with a history layer owns the tails: it snapshots a pass's preceding ids and its commit advances them, and later history layers read the pass's snapshot.
                    for (size_t s = stages_.size(); s-- > 0;)
                        for (int l = stages_[s].first; l < stages_[s].end; ++l)
                            if (plan_.layers[(size_t)l].token_history) token_stage_ = s;
                    token_tails_.resize(backend::size_mul(slots, token_width_));
                    marked_tokens_.resize(backend::size_mul(options_.mark_slots, options_.mark_rows));
                }
                for (size_t di = 0; di < devices_.size(); ++di) {
                    Device& d = *devices_[di];
                    if (!d.state_layers) continue;
                    std::vector<size_t> tails((size_t)d.state_layers, 0);
                    for (size_t l = 0; l < n_layer; ++l)
                        if (place_.mixer_device[l] == (int)(di - d.member) && keeps_slot(plan_.layers[l]))
                            tails[(size_t)d.state_local[l]] = plan_.layers[l].state_tail;
                    if (plan_.drafter && keeps_slot(*plan_.drafter) && drafter_state_[di - d.member] != SIZE_MAX) tails[drafter_state_[di - d.member]] = plan_.drafter->state_tail;
                    d.states = d.b->state_alloc((size_t)d.state_layers, slots, shard::state(plan_, width_), tails);
                    // Each mark's room for the recurrent inputs of its rows, per state layer of the device.
                    if (!options_.mark_slots) continue;
                    for (size_t l = 0; l < n_layer; ++l)
                        if (place_.mixer_device[l] == (int)(di - d.member) && plan_.layers[l].cache == Cache::state)
                            d.saved_floats = std::max(d.saved_floats, shard::saved_floats(plan_.layers[l], width_));
                    // A device of entries layers alone saves nothing for a mark.
                    if (!d.saved_floats) {
                        for (size_t l = 0; l < n_layer; ++l)
                            if (place_.mixer_device[l] == (int)(di - d.member) && plan_.layers[l].cache == Cache::state)
                                throw std::logic_error("inference: a state layer that saves no inputs for a mark");
                        continue;
                    }
                    // After every mark's inputs, each state layer's room for the slots its update writes, mark_rows rows of each, so a rerun reads the inputs where they were saved and runs the layers unordered.
                    d.rerun_base = backend::size_mul(backend::size_mul(options_.mark_slots, (size_t)d.state_layers), backend::size_mul(options_.mark_rows, d.saved_floats));
                    for (size_t l = 0; l < n_layer; ++l)
                        if (place_.mixer_device[l] == (int)(di - d.member) && plan_.layers[l].cache == Cache::state)
                            d.rerun_floats = std::max(d.rerun_floats, recur_floats(plan_, plan_.layers[l]));
                    d.saved = d.b->alloc(backend::size_mul(backend::size_add(d.rerun_base, backend::size_mul(backend::size_mul((size_t)d.state_layers, options_.mark_rows), d.rerun_floats)),
                                                           sizeof(float)));
                }
                slots_.configure(options_.state_slots, options_.checkpoint_slots, options_.mark_slots);
            }
            // The drafter's carried row, one a state slot on the head's device, a zero row a history of length 0 reads, and each mark's room for the normed rows of the pass after it.
            // Each member of the head's tensor group holds them, the rows being the same on every member.
            for (size_t m = 0; carries_row(plan_) && m < width_; ++m) {
                Device& o = *devices_[(size_t)place_.output_device + m];
                const size_t slots = backend::size_add(backend::size_add(options_.state_slots, options_.checkpoint_slots), options_.mark_slots);
                const size_t row = carry_bytes(plan_);
                o.carry = o.b->alloc(backend::size_mul(slots, row));
                // A pass undone by length puts the record back (rewind_by_length), only beside entries layers with the drafter on the head's device.
                if (carry_undo_) o.carry_before = o.b->alloc(backend::size_mul(slots, row));
                o.zero = o.b->alloc(row);
                if (options_.mark_slots) o.saved_h = o.b->alloc(backend::size_mul(backend::size_mul(options_.mark_slots, options_.mark_rows), row));
            }
            // The tables and position slots cover every position a sequence can reach: the context's, at most the pool's tokens.
            positions_ = storages_.empty() ? plan_.context_length : covered_positions(plan_, kv_tokens_total());
            cover_positions(plan_, positions_);
            seq_ = make_sequence();

            // The architecture's tables can be read by any part, so every used device adopts them; CPU buffers borrow the shared host vectors for the model's lifetime.
            tables_.resize(plan_.tables.size());
            for (size_t t = 0; t < tables_.size(); ++t) tables_[t].assign(table_floats(plan_, t, positions_), 0.0f);
            // The source roles' host views, in plan order, read only while the tables are filled.
            std::vector<TensorView> sources;
            for (const LayerPlan& layer : plan_.layers)
                for (const Role& role : layer.roles)
                    if (role.kind == RoleKind::source) {
                        sources.push_back(weights.tensors[*role.tensor]);
                        if (!sources.back().data) throw std::runtime_error("inference: no bytes for the source tensor " + sources.back().name);
                    }
            arch_->fill_tables(tables_, sources);
            for (auto& d : devices_)
                if (d->used)
                    for (const std::vector<float>& t : tables_) d->tables.push_back(d->b->adopt(t.data(), t.size() * sizeof(float)));
            // Each device of a placement over several waits while the others run their parts, which a device that waits on the host spends at an idle clock; a model made asks, and gives its request back when it goes.
            if (std::count_if(devices_.begin(), devices_.end(), [](const auto& d) { return d->used; }) > 1)
                for (auto& d : devices_) {
                    if (!d->used) continue;
                    d->b->hold_between_submissions(true);
                    d->holding = true;
                }
        } catch (...) {
            // Constructor members still exist here, so pending uploads retire before unwinding releases them.
            release_holds();
            retire();
            throw;
        }
    }

    ~Model() {
        // No pull waits for the reader to count a wave that took nothing, so the counts are whole only once every device's reader has ended.
        retire();
        expert_cache_report();
        card_time_report();
        release_holds();
        retire();
    }

    // The experts of one host stack that a cached layer's slots hold from the load (Placement::homes, or all of a whole layer): their runs of the stack's bytes, and the device storage that takes them.
    struct HomeStack {
        size_t tensor = 0;              // the stack's tensor
        const uint8_t* host = nullptr;  // its first byte in host memory
        backend::Backend* backend = nullptr;
        backend::BufferPtr slots;
        std::vector<shard::Run> runs;   // in the stack's order
    };
    std::vector<HomeStack> home_stacks() {
        warm_tier();
        std::vector<HomeStack> stacks;
        for (size_t l = 0; l < caches_.size(); ++l) {
            const ExpertCache& c = caches_[l];
            const std::vector<uint32_t> homes = homes_of(l);
            if (c.row.empty() || (!c.whole && homes.empty())) continue;
            const backend::ExpertShape shape = c.slots.shape();
            for (size_t i = 0; i < shape.stacks; ++i) {
                const size_t stride = shape.stride[i];
                HomeStack h{c.tensor[i], c.slots.stack[i].host, devices_[(size_t)stream_device_[l]]->b.get(), c.keep[i], {}};
                if (c.whole) h.runs.push_back({0, c.slots.n_expert * stride, 0});
                for (size_t s = 0; s < homes.size(); ++s) shape.runs(i, 0, stride, [&](size_t from, size_t held, size_t n) { h.runs.push_back({homes[s] * shape.part[i].whole + from, n, c.slots.home(s) * stride + held}); });
                std::sort(h.runs.begin(), h.runs.end(), [](const shard::Run& a, const shard::Run& b) { return a.from < b.from; });
                stacks.push_back(std::move(h));
            }
        }
        // The experts the tier keeps from the load (make_tier): each stack's bytes into its part of their frames.
        if (!tier_counts().warmed) return stacks;
        for (size_t l = 0; l < caches_.size(); ++l) {
            const ExpertCache& c = caches_[l];
            if (!c.slots.tier) continue;
            backend::Backend* host = devices_[(size_t)place_.ffn_device[l]]->b.get();
            const backend::BufferPtr frames = host->wrap_host(tier_->data(), tier_->size());
            const backend::ExpertShape shape = c.slots.shape();
            for (size_t i = 0; i < shape.stacks; ++i) {
                HomeStack k{c.tensor[i], c.slots.stack[i].host, host, frames, {}};
                for (uint32_t e = 0; e < c.slots.n_expert; ++e)
                    if (const uint8_t* f = tier_->holds(c.slots.tier_layer, e))
                        shape.runs(i, 0, shape.stride[i], [&](size_t from, size_t held, size_t n) { k.runs.push_back({e * shape.part[i].whole + from, n, size_t(f - tier_->data()) + shape.at[i] + held}); });
                if (!k.runs.empty()) stacks.push_back(std::move(k));
            }
        }
        return stacks;
    }

    // The host's tier for the partial layers whose every stack is read from its file (Placement::expert_tier): a frame the widest expert, room for every such expert up to the tier's limit, the cards starting with their homes.
    // The load fills every expert without a home where the budget holds them all, and then the cards' own in the room left, else the routing profile's most picked up to the budget (home_stacks, ExpertTier::warm_ranked).
    void make_tier() {
        size_t frame = 0, frames = 0, others = 0, bytes = 0, layers = 0, phased = 0;
        const auto tiered = [&](const ExpertCache& c) { return !c.row.empty() && !c.whole && c.slots.from_file(); };
        for (size_t l = 0; l < caches_.size(); ++l)
            if (tiered(caches_[l])) {
                const ExpertCache& c = caches_[l];
                const backend::ExpertShape shape = c.slots.shape();
                frame = std::max(frame, shape.end), frames += c.slots.n_expert;
                bytes += c.slots.n_expert * shape.bytes;
                others += c.slots.n_expert - homes_of(l).size();
                ++layers;
                for (size_t i = 0; i < shape.stacks; ++i)
                    if (shape.stride[i] && !c.slots.one_phase(i)) {
                        ++phased;
                        break;
                    }
            }
        if (!frames) return;
        if (phased) core::note("expert tier: the experts of %zu of %zu layers lie at several page phases in their files, so their direct reads go through a copy", phased, layers);
        frames = std::min(frames, place_.tier_limit / backend::ExpertTier::whole_pages(frame));
        // Half the mappings stay for the rest of the process, whose threads and device runtime fail without one.
        if (const size_t most = core::mappings_allowed() / (2 * backend::ExpertTier::kFrameMappings); frames > most) {
            core::note("expert tier: at most %zu of %zu experts' frames, half of the memory mappings the system allows the process (vm.max_map_count)", most, frames);
            frames = most;
        }
        // Experts the host's memory can hold stay in its file cache, from which a miss is read again; more than that would only pass through it.
        reads_ = std::make_unique<format::ReadQueue>(format::ReadQueue::kDemand, format::ReadQueue::kPrompt, format::ReadQueue::kPiece, format::reads_around(bytes, core::host_memory_available()));
        over_lookup_tables([&](const WeightRows& t) { return t.give_way(reads_->demanded()), size_t(0); });
        // A server's passes are left of the host's room until they exist (reserve_passes), so the tier never fills it only to give it back; to the lookup rows' stores, which fill a few MiB at a time, it gives frames back as they grow.
        tier_ = std::make_unique<backend::ExpertTier>(frame, frames, tier_reserve_, [this] { return tier_room(); }, *reads_);
        for (size_t l = 0; l < caches_.size(); ++l) {
            ExpertCache& c = caches_[l];
            if (!tiered(c)) continue;
            c.slots.tier_layer = tier_->add_layer(c.slots.n_expert, c.slots.usable(), c.slots.shape(), homes_of(l), l < place_.expert_seen.size() ? place_.expert_seen[l] : std::vector<double>{}, c.pool, c.slots.dealt, plan_.widths.routed);
            c.slots.tier = tier_.get();
            backend::Backend& b = *devices_[(size_t)stream_device_[l]]->b;
            const size_t words = backend::ExpertSlots::turn_words(c.slots.n_expert);
            const backend::BufferPtr picks = b.alloc(words * sizeof(uint32_t), backend::Memory::host_coherent);
            uint32_t* const heard = (uint32_t*)const_cast<void*>(picks->host_ptr());
            std::fill(heard, heard + words, 0u);
            c.keep.push_back(picks);
            c.slots.picks = {picks.get(), 0};
            tier_->heard_from(c.slots.tier_layer, heard);
            const format::FileReader* file[backend::ExpertShape::kMost]{};
            uint64_t file_at[backend::ExpertShape::kMost]{};
            for (size_t i = 0; i < backend::ExpertShape::kMost; ++i) file[i] = c.slots.stack[i].file, file_at[i] = c.slots.stack[i].file_at;
            tier_->source(c.slots.tier_layer, file, file_at);
            // Where a decode step leaves its router's input rows for the tier's forecast.
            c.ahead = devices_[(size_t)stream_device_[l]]->b->alloc(backend::ExpertTier::kAheadRows * plan_.residual * sizeof(float), backend::Memory::host_coherent);
            c.slots.ahead = c.ahead.get();
        }
        tier_others_ = backend::size_mul(others, backend::ExpertTier::whole_pages(frame));
    }

    // The host's tier's counts, all 0 without one.
    backend::ExpertTier::Counts tier_counts() const { return tier_ ? tier_->counts() : backend::ExpertTier::Counts{}; }
    // Gives the load the tier's frames to fill (home_stacks): the room is read here, with the rings and the passes' own buffers made or still counted, so no expert is read that the tier would have to give back.
    void warm_tier() {
        if (!tier_ || tier_warm_) return;
        tier_warm_ = true;
        for (size_t l = 0; l < caches_.size(); ++l)
            if (caches_[l].slots.tier) devices_[(size_t)stream_device_[l]]->b->ready_frames(caches_[l].slots);
        passes_host_pending_ = place_.passes_host;
        tier_->refresh(true);
        tier_->warm_ranked(tier_others_ <= tier_->counts().budget);
    }

    // Where a tiered layer's device can guess the experts of a coming tiered layer, it gets what that takes, copied there from the other's device where they differ, and the host's planner makes no guess for that layer.
    void foresee_experts() {
        if (width_ != 1) return;
        const auto tiered = [&](size_t l) { return l < caches_.size() && caches_[l].slots.tier; };
        std::map<std::pair<int, size_t>, backend::ExpertAhead> brought;  // by device and layer, what several layers of a device guess it from
        std::vector<size_t> copied(devices_.size(), 0);   // what each device's copies take
        std::vector<char> noted(devices_.size(), 0);
        // Whether layer `from`'s device takes the guess of layer `to`, appended to `into`.
        const auto make = [&](size_t from, size_t to, std::vector<backend::ExpertAhead>& into) {
            if (!tiered(from) || !tiered(to)) return false;
            const auto &here = devices_[(size_t)stream_device_[from]], &there = devices_[(size_t)stream_device_[to]];
            const std::optional<backend::GuessShape>& shape = plan_.layers[to].guess;
            if (!shape) return false;
            backend::ExpertAhead ahead, *const a = &ahead;
            a->experts = shape->experts, a->streams = shape->streams;
            arch_->foresee((int)to, caches_[to].row.data(), there->tables, *a);
            const size_t nin = shape->nin;
            // The planner has every router a forecast may need before the first pass, as a prompt's is the one most of a run's reads are for.
            if (tier_->wants_router(caches_[to].slots.tier_layer)) {
                backend::RouteRule rule{};
                rule.score = a->score, rule.bias = a->bias;
                give_router(*tier_, caches_[to].slots.tier_layer, *there->b, a->router, nin, a->experts, rule, a->norm, a->guesses);
            }
            if (!here->b->takes_guess(*a, nin)) return false;
            // Only the next layer's experts are copied ahead, and by landing alone.
            if (to != from + 1 || !here->b->lands()) a->guesses = 0;
            const std::pair<int, size_t> key{stream_device_[from], to};
            if (const auto had = brought.find(key); had != brought.end()) {
                const size_t guesses = a->guesses;
                ahead = had->second, a->guesses = guesses;
            } else if (here != there) {
                const std::array<size_t, 6> bytes = shape->copies();
                const size_t d = (size_t)stream_device_[from];
                size_t taken = copied[d];
                for (const size_t n : bytes)
                    if (n) taken = backend::size_add(taken, here->b->allocation_bytes(n));
                if (d < place_.guess_room.size() && taken > place_.guess_room[d]) {
                    if (!noted[d]) core::note("expert guesses: device %zu has no room beside its slots for the routers of later devices' layers, so the host guesses those layers", d);
                    noted[d] = 1;
                    return false;
                }
                copied[d] = taken;
                const auto bring = [&](backend::CSlice& s, size_t bytes) {
                    if (!bytes) return;
                    std::vector<uint8_t> host(bytes);
                    there->b->read(*s.buffer, s.offset * sizeof(float), host.data(), bytes);
                    a->keep.push_back(here->b->alloc(bytes, backend::Memory::device));
                    here->b->write(*a->keep.back(), 0, host.data(), bytes);
                    s = {a->keep.back().get(), 0};
                };
                size_t part = 0;
                for (backend::CSlice* s : {&a->router.data, &a->norm, &a->bias, &a->fn, &a->base, &a->scale}) bring(*s, bytes[part++]);
                brought.emplace(key, ahead);
            }
            a->layer = caches_[to].slots.tier_layer;
            a->line = here->b->alloc(backend::ExpertRecord::kBytes, backend::Memory::host_coherent);
            std::memset(const_cast<void*>(a->line->host_ptr()), 0, backend::ExpertRecord::kBytes);
            if (a->guesses) tier_->guessed_by_device(a->layer);
            into.push_back(std::move(ahead));
            return true;
        };
        for (size_t l = 0; l < caches_.size(); ++l) {
            ExpertCache& c = caches_[l];
            if (!tiered(l)) continue;
            // The tier forecasts from a device's records where it guesses every layer a forecast of this one covers, the next tiered ones, past any whose experts are all on a card.
            bool all = true;
            for (const size_t to : backend::ExpertTier::covered(l, caches_.size(), tiered)) all = make(l, to, c.next) && all;
            c.slots.next = c.next.data(), c.slots.coming = c.next.size();
            c.slots.foretells = all;
        }
    }
    // Each source layer's route head on the layer's device, where the layer it forecasts reads its experts through the tier; the heads of a device share their scratch, since its steps run in order.
    void make_route_heads(const RouteHeadFile& f) {
        std::map<int, std::pair<backend::BufferPtr, backend::BufferPtr>> scratch;
        for (const RouteHeadLayer& r : f.layers) {
            const int d = stream_device_.at(r.source);
            if (d < 0 || caches_.at(r.source).row.empty() || r.target >= caches_.size() || !caches_[r.target].slots.tier) continue;
            backend::Backend& b = *devices_[(size_t)d]->b;
            auto& [h, out] = scratch[d];
            if (!h) h = b.alloc(RouteAhead::kRows * f.hidden * sizeof(float)), out = b.alloc((RouteAhead::kRows + 1) * f.experts * sizeof(float));
            auto a = std::make_unique<RouteAhead>();
            const auto put = [&](const void* p, size_t bytes) {
                a->keep.push_back(b.alloc(bytes));
                b.write(*a->keep.back(), 0, p, bytes);
                return backend::Slice{a->keep.back().get(), 0};
            };
            const auto matrix = [&](const uint16_t* p, size_t n) { return backend::WeightView{quant::GGML_TYPE_F16, put(p, n * sizeof(uint16_t))}; };
            a->head.hidden = matrix(r.hidden, f.hidden * f.width);
            a->head.direct = matrix(r.direct, f.experts * f.width);
            a->head.mix = matrix(r.mix, f.experts * f.hidden);
            a->head.bias = put(r.bias.data(), r.bias.size() * sizeof(float));
            a->head.out_bias = put(r.out_bias.data(), r.out_bias.size() * sizeof(float));
            a->head.width = f.width, a->head.hidden_rows = f.hidden, a->head.experts = f.experts;
            a->head.h = {h.get(), 0}, a->out = {out.get(), 0}, a->any = {out.get(), RouteAhead::kRows * f.experts};
            a->keep.push_back(h), a->keep.push_back(out);
            a->keep.push_back(b.alloc(f.experts * sizeof(float))), a->sum = {a->keep.back().get(), 0};
            a->host = b.alloc(2 * f.experts * sizeof(float), backend::Memory::host_coherent);
            a->tier = tier_.get(), a->target = caches_[r.target].slots.tier_layer;
            caches_[r.source].head = std::move(a);
        }
    }

    // The file's end net on each device whose cache steps ask it, for the layers a tier serves; a layer whole on its card keeps every expert and needs none.
    void make_end_net(const RouteHeadEnd& f, size_t experts) {
        size_t without = 0;
        const size_t words = backend::ExpertNet::words(experts, f.hidden);
        for (const RouteHeadEnd::Layer& r : f.layers) {
            if (r.layer >= caches_.size() || !caches_[r.layer].slots.tier || caches_[r.layer].whole) continue;
            ExpertCache& c = caches_[r.layer];
            backend::Backend& b = *devices_[(size_t)stream_device_[r.layer]]->b;
            if (!b.asks_net()) {
                ++without;
                continue;
            }
            const auto hold = [&](size_t bytes) { return c.keep.push_back(b.alloc(bytes)), backend::Slice{c.keep.back().get(), 0}; };
            c.net = std::make_unique<backend::ExpertNet>();
            backend::ExpertNet& n = *c.net;
            const std::vector<uint8_t> packed = f.pack(r, experts);
            n.hidden = f.hidden, n.weight = f.weight, n.seen = hold(words * sizeof(uint32_t));
            const backend::Slice net = hold(packed.size());
            b.write(*net.buffer, 0, packed.data(), packed.size());
            n.net = net;
            c.slots.net = c.net.get();
            end_net_ = true, net_turns_ = f.turns;
        }
        if (without) core::note("route head: the devices of %zu layers have no kernels for the end net, so their experts stay by the picks alone", without);
    }

    // Puts each cached layer's homes in its first slots and names them in its state, and a whole layer's every expert in the slot of its number.
    // The loader calls it before any pass and after its reads, with the stacks those did not put in the slots, whose bytes come from the host; without it the slots start empty, and a whole layer refuses its passes.
    void fill_homes(const std::vector<HomeStack>& from_host) {
        for (const HomeStack& h : from_host)
            for (const shard::Run& r : h.runs) h.backend->write(*h.slots, r.to, h.host + r.from, r.bytes);
        for (size_t l = 0; l < caches_.size(); ++l) {
            ExpertCache& c = caches_[l];
            if (c.row.empty()) continue;
            c.filled = c.whole;
            const size_t homes = homes_of(l).size();
            if (!homes) continue;
            c.slots.full = homes == c.slots.usable();
            write_state(l, home_words(l));
        }
        if (tier_) foresee_experts(), again_off_ = plan_again();
        // The file's matrices stay mapped until the devices hold them.
        if (tier_ && options_.route_head) make_route_heads(*options_.route_head), make_end_net(options_.route_head->end, options_.route_head->experts);
        options_.route_head.reset();
        // Each request's own picks rank the experts where a routing profile or an end net says what they are to be weighed with, and all requests' together elsewhere.
        if (tier_ && !end_net_ && place_.expert_seen.empty()) tier_->count_together();
    }

    // The experts' placement and counts, read from the host's own counters, so no call waits for a pass or a device.
    std::optional<Experts> experts() const {
        if (!experts_.routed_layers) return std::nullopt;
        Experts e = experts_;
        for (const size_t kind : {kPromptRows, kDecodeRows}) {
            Experts::Work& w = kind == kDecodeRows ? e.decode : e.prompt;
            w.on_cpu = expert_work_.on_cpu[kind].load(std::memory_order_relaxed);
            w.picks = expert_work_.on_device[kind].load(std::memory_order_relaxed) + w.on_cpu;
            for (const ExpertCache& c : caches_)
                if (c.counts) w.pulled += (*c.counts)[kind].pulled.load(std::memory_order_relaxed);
        }
        e.prompt.pulled += expert_work_.streamed.load(std::memory_order_relaxed);
        e.read_bytes = expert_work_.streamed_bytes.load(std::memory_order_relaxed);
        for (const ExpertCache& c : caches_)
            for (size_t kind = 0; c.counts && kind < c.counts->size(); ++kind) {
                e.read_bytes += (*c.counts)[kind].bytes.load(std::memory_order_relaxed);
                e.read_ns += (*c.counts)[kind].read_ns.load(std::memory_order_relaxed);
            }
        e.cpu_ns = expert_work_.cpu_ns.load(std::memory_order_relaxed);
        for (size_t l = 0; l < caches_.size(); ++l) {
            const auto d = std::find_if(e.devices.begin(), e.devices.end(), [&](const Experts::Device& x) { return (int)x.index == stream_device_[l]; });
            if (!caches_[l].counts || d == e.devices.end()) continue;
            for (const size_t kind : {kPromptRows, kDecodeRows}) {
                const backend::ExpertSlots::RingCounts& r = (*caches_[l].counts)[kind];
                Experts::Link& k = kind == kDecodeRows ? d->decode : d->prompt;
                constexpr auto relaxed = std::memory_order_relaxed;
                k.waves += r.waves.load(relaxed), k.idle_ns += r.wait_ns.load(relaxed), k.fill_ns += r.read_ns.load(relaxed), k.copy_ns += r.copy_ns.load(relaxed);
                k.disk_ns += r.disk_ns.load(relaxed), k.mixed += r.mixed.load(relaxed), k.held_ns += r.held_ns.load(relaxed);
                k.pull_ns += r.pull_wait_ns.load(relaxed), k.empty_ns += r.empty_wait_ns.load(relaxed), k.after_ns += r.after_ns.load(relaxed), k.rest_pulled += r.rest_pulled.load(relaxed);
            }
        }
        if (tier_) {
            const core::LinkClock& disk = reads_->link();
            e.disk_ns = disk.busy_ns(), e.disk_sum_ns = disk.sum_ns(), e.disk_reads = disk.uses(), e.disk_peak = disk.peak();
        }
        return e;
    }

    // Zeroes the counts experts(), pacing() and lookup_reads() give, which then count from here: a server forgets its start's warm-up (docs/SERVER.md, Warm-up).
    void forget_counts() {
        constexpr auto relaxed = std::memory_order_relaxed;
        for (size_t kind = 0; kind < 2; ++kind) expert_work_.on_device[kind].store(0, relaxed), expert_work_.on_cpu[kind].store(0, relaxed);
        for (auto* c : {&expert_work_.streamed, &expert_work_.streamed_bytes, &expert_work_.cpu_ns}) c->store(0, relaxed);
        for (ExpertCache& c : caches_) {
            for (size_t kind = 0; c.counts && kind < c.counts->size(); ++kind) (*c.counts)[kind].clear();
            c.pulls_read = {};
        }
        for (auto* c : {&lookups_kept_, &lookups_restarted_, &lookups_late_}) c->store(0, relaxed);
        clock_.forget();
        if (reads_) reads_->link().clear();
    }

    // The phases a command times on its cards (time_cards): the prompt, the passes after it, or none, which only starts the clock.
    enum class Phase : uint8_t { prompt, reply, none };
    // Ends a phase on every device the model uses: its wall time and each device's busy time (Backend::device_ms) since the last call, which waits for work still queued, so it is called between phases alone.
    void time_cards(Phase phase) {
        const auto now = std::chrono::steady_clock::now();
        card_ms_[0].resize(devices_.size(), 0.0), card_ms_[1].resize(devices_.size(), 0.0);
        for (size_t d = 0; d < devices_.size(); ++d) {
            const double ms = devices_[d]->used ? devices_[d]->b->device_ms() : -1.0;
            if (phase != Phase::none) card_ms_[size_t(phase)][d] = ms < 0 ? -1.0 : card_ms_[size_t(phase)][d] + ms;
        }
        const uint64_t looked = lookup_wait_us_.exchange(0, std::memory_order_relaxed);
        if (phase != Phase::none) phase_ms_[size_t(phase)] += std::chrono::duration<double, std::milli>(now - phase_from_).count(), phase_lookup_ms_[size_t(phase)] += double(looked) * 1e-3;
        phase_from_ = std::chrono::steady_clock::now();
    }
    // The phases time_cards ended on stderr, a line a device and phase: the device's busy time, of it what the expert ring's reader saw it wait for or copy, and the time it had no work (docs/src/model-runtime.md, Card time).
    void card_time_report() noexcept {
        try {
            const std::optional<Experts> e = experts();
            for (size_t phase = 0; phase < 2; ++phase) {
                if (phase_lookup_ms_[phase] > 0) core::note("card time: %s: the host waited %.1f ms for lookup rows", phase ? "reply" : "prompt", phase_lookup_ms_[phase]);
                for (size_t d = 0; phase_ms_[phase] > 0 && d < card_ms_[phase].size(); ++d) {
                    const double busy = card_ms_[phase][d], ms = 1e-6;
                    if (busy < 0 || !devices_[d]->used) continue;
                    Experts::Link k;
                    if (e)
                        for (const Experts::Device& x : e->devices)
                            if (x.index == d) k = phase ? x.decode : x.prompt;
                    const double fill = double(k.fill_ns) * ms, pull = double(k.pull_ns) * ms, empty = double(k.empty_ns) * ms, after = double(k.after_ns) * ms;
                    core::note("card time: device %zu %s: %.1f ms, busy %.1f: filling %.1f, copying %.1f, empty waves %.1f, after fills %.1f, the rest at least %.1f with the copies of %llu experts; elsewhere %.1f", d, phase ? "reply" : "prompt", phase_ms_[phase],
                               busy, fill, pull, empty, after, busy - fill - pull - empty - after, (unsigned long long)k.rest_pulled, phase_ms_[phase] - busy);
                }
            }
        } catch (...) {
        }
    }

    // The device expert caches' counts since the load or forget_counts on stderr (Placement::expert_slots), a line a layer and one for all: picked experts a step found in slots, which the device counts, and experts its waves pulled.
    // Beside them the ring's counts (ExpertSlots::RingCounts): waves, the reader's wait and reads, then one-row steps' pulls, those the tier served and reads a step, and the lookup's steps.
    void expert_cache_report() noexcept {
        try {
            struct Sum {
                uint64_t hits = 0, misses = 0, waves = 0, wait = 0, read = 0, bytes = 0, steps = 0, pulled = 0, one_kept = 0, held = 0, look = 0, back = 0, kept = 0;
                uint64_t in_frame = 0, no_frame = 0, late = 0, unpinned = 0, no_place = 0, landed = 0, no_engine = 0, order = 0, leavers = 0, refused = 0, early = 0;
            } all;
            // Guesses copied ahead over all layers, in the order the line gives them.
            uint64_t ahead[8] = {};
            size_t slots = 0, whole = 0;
            uint64_t queued = 0, sent = 0, asked = 0, judged = 0;
            uint64_t ends[4]{};  // the first one-row steps' pulls and those the tier served, then the last ones' (RingCounts::add_ends)
            const auto line = [](const std::string& what, size_t slots, const Sum& s, uint64_t steps) {
                core::note("expert cache%s: %zu slots, %llu picked experts in slots, %llu pulled, hit rate %.1f%%, %llu waves, %.1f ms waiting for waves, %.1f ms reading %.1f MiB, "
                             "%llu one-row steps, %.2f pulled a step, %.2f of them from the host, %.1f ms reading for them, %.3f ms a step, %llu steps the lookup found in slots, %llu it gave back, %llu pulled from the experts the host keeps, "
                             "%llu read in place from a frame, %llu with no frame, %llu from a frame not pinned yet, %llu from a frame the device refused, %llu from a frame on a device that reads none in place, %llu copied from a frame beside the device's work, %llu stacks before their wave's last read; read in place instead: %llu for want of a copy engine, %llu whose slots products still read, %llu beside copies back, %llu refused",
                             what.c_str(), slots, (unsigned long long)s.hits, (unsigned long long)s.misses, s.hits + s.misses ? 100.0 * double(s.hits) / double(s.hits + s.misses) : 0.0,
                             (unsigned long long)s.waves, double(s.wait) * 1e-6, double(s.read) * 1e-6, double(s.bytes) / double(1 << 20), (unsigned long long)steps,
                             steps ? double(s.pulled) / double(steps) : 0.0, steps ? double(s.one_kept) / double(steps) : 0.0, double(s.held) * 1e-6, steps ? double(s.held) * 1e-6 / double(steps) : 0.0, (unsigned long long)s.look, (unsigned long long)s.back,
                             (unsigned long long)s.kept, (unsigned long long)s.in_frame, (unsigned long long)s.no_frame, (unsigned long long)s.late, (unsigned long long)s.unpinned, (unsigned long long)s.no_place,
                             (unsigned long long)s.landed, (unsigned long long)s.early, (unsigned long long)s.no_engine, (unsigned long long)s.order, (unsigned long long)s.leavers, (unsigned long long)s.refused);
            };
            for (size_t l = 0; l < caches_.size(); ++l) {
                if (caches_[l].row.empty()) continue;
                if (caches_[l].whole) { ++whole; continue; }
                const backend::ExpertSlots& c = caches_[l].slots;
                uint32_t hits = 0;
                devices_[(size_t)stream_device_[l]]->b->read(*c.state.buffer, (c.state.offset + c.counts_at()) * sizeof(uint32_t), &hits, sizeof(hits));
                Sum s;
                s.hits = hits;
                for (const backend::ExpertSlots::RingCounts& r : *caches_[l].counts) {
                    s.kept += r.kept.load(), s.misses += r.pulled.load(), s.waves += r.waves.load(), s.wait += r.wait_ns.load(), s.read += r.read_ns.load(), s.bytes += r.bytes.load();
                    s.steps += r.one_steps.load(), s.pulled += r.one_pulled.load(), s.one_kept += r.one_kept.load(), s.held += r.one_read_ns.load();
                    s.look += r.look_steps.load(), s.back += r.look_back.load();
                    size_t i = 0;
                    for (const auto* n : {&r.ahead, &r.ahead_whole, &r.ahead_part, &r.ahead_wrong, &r.ahead_refused, &r.ahead_used, &r.ahead_unused, &r.ahead_late}) ahead[i++] += n->load();
                    queued += r.land_queued.load(), sent += r.land_ahead.load(), asked += r.asked.load(), judged += r.judged.load();
                    ends[0] += r.first_pulled.load(), ends[1] += r.first_kept.load();
                    for (size_t i = 0; i < r.kEnds; ++i)
                        if (const uint64_t at = r.at[i].load(); at && at + r.kEnds > r.one_steps.load()) ends[2] += r.last_pulled[i].load(), ends[3] += r.last_kept[i].load();
                    s.in_frame += r.in_frame.load(), s.no_frame += r.no_frame.load(), s.late += r.late.load(), s.unpinned += r.unpinned.load(), s.no_place += r.no_place.load();
                    s.landed += r.landed.load(), s.no_engine += r.land_engine.load(), s.order += r.land_order.load(), s.leavers += r.land_back.load(), s.refused += r.land_refused.load(), s.early += r.land_early.load();
                }
                if (s.hits + s.misses) line(" layer " + std::to_string(l), c.usable(), s, s.steps);
                slots += c.usable();
                all.hits += s.hits, all.misses += s.misses, all.waves += s.waves, all.wait += s.wait, all.read += s.read, all.bytes += s.bytes;
                all.steps = std::max(all.steps, s.steps), all.pulled += s.pulled, all.one_kept += s.one_kept, all.held += s.held, all.look += s.look, all.back += s.back, all.kept += s.kept;
                all.in_frame += s.in_frame, all.no_frame += s.no_frame, all.late += s.late, all.unpinned += s.unpinned, all.no_place += s.no_place;
                all.landed += s.landed, all.no_engine += s.no_engine, all.order += s.order, all.leavers += s.leavers, all.refused += s.refused, all.early += s.early;
            }
            // For all layers a one-row step is a token: the most steps any layer took.
            if (all.hits + all.misses) line("", slots, all, all.steps);
            if (all.steps) {
                const double n = double(std::min<uint64_t>(all.steps, backend::ExpertSlots::RingCounts::kEnds));
                core::note("expert cache: %.2f experts pulled a token over the first %.0f one-row steps, %.2f of them past the tier; %.2f and %.2f over the last %.0f", double(ends[0]) / n, n, double(ends[0] - ends[1]) / n, double(ends[2]) / n, double(ends[2] - ends[3]) / n, n);
            }
            if (queued) core::note("expert cache: %.1f MiB queued to slots while the wave before still read, %.1f MiB of it sent before the card waited", double(queued) / 1048576.0, double(sent) / 1048576.0);
            if (whole) core::note("expert cache: %zu layers whole in slots ran as layers on their device", whole);
            if (end_net_)
                core::note("expert cache: the route head's end net was asked at %llu layers' prompt ends, %llu of them weighed by the prompt's second half, and %llu prompts ran without it, every request's row taken", (unsigned long long)asked, (unsigned long long)judged, (unsigned long long)net_without_.load());
            if (tier_) {
                const backend::ExpertTier::Counts t = tier_counts();
                const double tokens = double(std::max<uint64_t>(1, all.steps));
                core::note("expert tier: %zu experts (%zu also on a card) in %.2f GiB of host memory, a budget of %.2f GiB, %llu filled at the load, %llu pulls served from it, %llu met their frame still filling, %llu kept as read, %llu read past it, %llu let go for another, %llu of %llu that left a card kept, %llu needed less than every frame's, %llu of no need, %llu whose frames waves held, %llu let go by the prompt rule, %llu with no registered frame, %llu copies back lost, %llu host waits for copies back, %llu that threw, %llu frames given back, %llu frames pinned for devices to read in place, %llu refused, %llu steps of a device of another kind refused, %llu steps whose registrar did not start, %.1f ms registering them and %.1f ms giving frames back, %.2f GiB of the frames in large pages",
                           t.used, t.seated, double(t.held * t.frame) / double(size_t(1) << 30), double(t.budget) / double(size_t(1) << 30), (unsigned long long)t.warmed, (unsigned long long)t.hits, (unsigned long long)t.met_filling, (unsigned long long)t.fills,
                           (unsigned long long)t.passed, (unsigned long long)t.evicted, (unsigned long long)t.kept, (unsigned long long)t.left, (unsigned long long)t.outranked, (unsigned long long)t.unneeded, (unsigned long long)t.busy, (unsigned long long)t.ruled, (unsigned long long)t.unregistered,
                           (unsigned long long)t.lost, (unsigned long long)t.back_syncs, (unsigned long long)t.stranded, (unsigned long long)t.dropped, (unsigned long long)t.pinned, (unsigned long long)t.refused, (unsigned long long)t.other_kind, (unsigned long long)t.unstarted, t.registering_ms, t.giving_back_ms, double(tier_->large_page_bytes().value_or(0)) / double(size_t(1) << 30));
                core::note("expert tier's room: %.2f GiB left to the host, whose other uses take and return %.0f MiB of it; the lookup rows kept take %.2f GiB, at most %.2f", double(t.reserve) / double(size_t(1) << 30),
                           double(t.swing) / 1048576.0, double(over_lookup_tables([](const WeightRows& r) { return r.store_taken(); })) / double(size_t(1) << 30), double(lookup_store_bytes()) / double(size_t(1) << 30));
                if (t.turns) core::note("expert requests: %llu ranked the host's experts, %llu of them without a row of picks of their own and %llu from their conversation's last ones", (unsigned long long)t.turns, (unsigned long long)t.turns_shared, (unsigned long long)t.turns_on);
                if (const std::optional<Experts> e = experts()) {
                    const format::ReadQueue::Counts read = reads_->counts();
                    core::note("expert links: disk busy %.1f ms in %llu reads, at most %zu at once, %.2f on average; %.1f MiB read around the file cache, %.1f MiB of it copied", double(e->disk_ns) * 1e-6, (unsigned long long)e->disk_reads, (size_t)e->disk_peak, e->disk_ns ? double(e->disk_sum_ns) / double(e->disk_ns) : 0.0,
                               double(read.direct) / 1048576.0, double(read.copied) / 1048576.0);
                    for (size_t c = 0; c < format::ReadQueue::kClasses; ++c)
                        if (read.started[c])
                            core::note("expert links: disk %s: %llu reads, %.1f MiB, a read waiting %.2f ms for its first piece, at most %.1f ms, and ended after %.2f ms", format::ReadQueue::kNames[c], (unsigned long long)read.started[c], double(read.bytes[c]) / 1048576.0,
                                       double(read.waited_ns[c]) * 1e-6 / double(read.started[c]), double(read.waited_max[c]) * 1e-6, double(read.took_ns[c]) * 1e-6 / double(std::max<uint64_t>(1, read.ended[c])));
                    for (const Experts::Device& d : e->devices)
                        for (const Experts::Link* k : {&d.prompt, &d.decode})
                            if (k->waves)
                                core::note("expert links: device %zu %s: %llu waves, %.1f ms waiting for them, %.1f ms filling them, of it %.1f ms copying and %.1f ms reading files; %llu waves of both, whose copies waited %.1f ms for their reads%s",
                                           d.index, k == &d.decode ? "decode" : "prompt", (unsigned long long)k->waves, double(k->idle_ns) * 1e-6, double(k->fill_ns) * 1e-6, double(k->copy_ns) * 1e-6, double(k->disk_ns) * 1e-6,
                                           (unsigned long long)k->mixed, double(k->held_ns) * 1e-6,
                                           k == &d.decode ? (", a token " + std::to_string(double(k->fill_ns) * 1e-6 / tokens) + " ms filling, " + std::to_string(double(k->copy_ns) * 1e-6 / tokens) + " copying, " + std::to_string(double(k->disk_ns) * 1e-6 / tokens) + " reading").c_str() : "");
                }
                if (t.opens || t.rooms || t.failed_opens || t.short_lends || lost_returns_.load()) {
                    std::string by;
                    for (size_t l = 0; l < t.moved_by_layer.size(); ++l)
                        if (t.moved_by_layer[l]) by += " " + std::to_string(l) + ":" + std::to_string(t.moved_by_layer[l]);
                    const uint64_t calls = lend_calls_.load();
                    core::note("expert close: %llu experts moved to a slot their layer keeps, %llu over an expert copied back first (%.2f GiB), %llu over one let go without a copy, %llu into a slot a later lend had taken", (unsigned long long)t.stayed, (unsigned long long)t.stayed_backs, double(t.stayed_bytes) / double(1ull << 30), (unsigned long long)t.stayed_dropped, (unsigned long long)t.stayed_moved);
                    core::note("expert lend: %llu layers opened over %llu slots, %llu given back, %llu short of what they asked, %llu taken back before the device recorded them; %llu lends at %.1f us of host time each; %llu open layers of failed passes kept their slots; %llu pulls named a moved slot%s%s; %llu passes' rows in %llu slots, which took %llu experts off their cards, %llu of them needed more than a slot left there",
                               (unsigned long long)t.opens, (unsigned long long)t.lent, (unsigned long long)t.returned, (unsigned long long)t.short_lends, (unsigned long long)t.failed_opens, (unsigned long long)calls,
                               calls ? double(lend_ns_.load()) * 1e-3 / double(calls) : 0.0, (unsigned long long)lost_returns_.load(), (unsigned long long)t.moved_pulls, by.empty() ? "" : ", by layer", by.c_str(), (unsigned long long)t.rooms, (unsigned long long)t.room_slots, (unsigned long long)t.room_experts, (unsigned long long)t.room_hot);
                }
                if (t.guesses)
                    core::note("expert guesses: %llu made and %llu begun; %llu used whole, %llu in part, %llu wrong, %llu refused; %.1f MiB used, %.1f MiB wrong, %.1f MiB too late; none for %llu on the card, %llu without a frame, %llu being read, %llu not pinned, %llu late, %llu steps passed over, %llu failed",
                               (unsigned long long)t.guesses, (unsigned long long)ahead[0], (unsigned long long)ahead[1], (unsigned long long)ahead[2], (unsigned long long)ahead[3], (unsigned long long)ahead[4],
                               double(ahead[5]) / 1048576.0, double(ahead[6]) / 1048576.0, double(ahead[7]) / 1048576.0, (unsigned long long)t.guess_resident, (unsigned long long)t.guess_absent, (unsigned long long)t.guess_filling,
                               (unsigned long long)t.guess_unpinned, (unsigned long long)t.guess_late, (unsigned long long)t.guess_passed, (unsigned long long)t.guess_failed);
                if (t.told_lines + t.told_wrong + t.told_unread)
                    core::note("expert records: %llu read, %llu of them naming the expert of the guess before, %llu refused, %llu not there in time", (unsigned long long)t.told_lines, (unsigned long long)t.told_kept, (unsigned long long)t.told_wrong,
                               (unsigned long long)t.told_unread);
                if (again_off_) core::note("expert second runs: none, %s", again_off_);
                else if (std::any_of(again_skipped_.begin(), again_skipped_.end(), [](const auto& n) { return n.load() != 0; }) || !again_runs_.load()) {
                    std::string by;
                    for (size_t i = 0; i < kAgainSkips.size(); ++i)
                        if (const uint64_t n = again_skipped_[i].load()) by += (by.empty() ? ": " : ", ") + std::to_string(n) + " " + kAgainSkips[i];
                    core::note("expert second runs: generated rows' passes without one%s", by.empty() ? ": none" : by.c_str());
                }
                if (const uint64_t n = again_runs_.load())
                    core::note("expert second runs: %llu of a token's layers before it, %.2f ms of host time each, %llu lookup layers without their rows; %llu steps' picks taken, of the first and second picks named the pass picked %.2f and %.2f; %llu of %llu came in time, of those in a file alone %llu of %llu", (unsigned long long)n,
                               double(again_us_.load()) * 1e-3 / double(n), (unsigned long long)lookup_reads().again_without, (unsigned long long)t.again_lines, t.again_picked[0], t.again_picked[1],
                               (unsigned long long)t.timely[backend::ExpertTier::kAgain].in_time, (unsigned long long)t.timely[backend::ExpertTier::kAgain].named, (unsigned long long)t.timely[backend::ExpertTier::kAgain].absent_in_time,
                               (unsigned long long)t.timely[backend::ExpertTier::kAgain].absent);
                if (t.held_reads + t.held_hits + t.held_late)
                    core::note("expert held: %llu experts read from their files under held layers, %llu of them without a frame; %llu pulls served from kept frames; %llu waves of ended passes; layers held for %.1f ms, the disk busy for %.1f ms of it", (unsigned long long)t.held_reads, (unsigned long long)t.held_passed, (unsigned long long)t.held_hits, (unsigned long long)t.held_late,
                               double(t.held_ns) * 1e-6, double(t.held_disk_ns) * 1e-6);
                if (t.stream_reads)
                    core::note("expert stream: %llu experts read ahead of held layers, %llu used by them, %llu of these joined while read; %llu unused at their layer's end, %llu let go before use, %llu cancelled or failed; %llu reads under held layers and by the stream of an expert let go before its layer",
                               (unsigned long long)t.stream_reads, (unsigned long long)t.stream_used, (unsigned long long)t.stream_joined, (unsigned long long)t.stream_unused, (unsigned long long)t.stream_taken, (unsigned long long)t.stream_dropped, (unsigned long long)t.held_again);
                if (t.head_forecasts) {
                    const auto n = [](uint64_t v) { return (unsigned long long)v; };
                    core::note("route head: %llu forecasts, %llu after their step, %llu passed over while their logits were in use, %llu ordered a prompt's stream; %llu experts read ahead, %.2f a token, %.2f of them used",
                               n(t.head_forecasts), n(t.head_late), n(t.head_busy), n(t.head_streamed), n(t.head_reads), double(t.head_reads) / tokens, double(t.head_used) / double(std::max<uint64_t>(t.head_reads, 1)));
                    for (size_t p = 0; p < 2; ++p)
                        core::note("route head: of the experts it named in files alone, pulls of %s found %llu in host memory, joined %llu being read and read %llu from the file; %llu pulls read an expert it had not named",
                                   p ? "prompts" : "replies", n(t.head_served[p][0]), n(t.head_served[p][1]), n(t.head_served[p][2]), n(t.head_served[p][3]));
                }
                if (t.unserved) core::note("expert forecast: none at %llu steps, since every expert they cover was on a card or in host memory", (unsigned long long)t.unserved);
                if (t.forecasts || t.ahead_reads) {
                    const auto n = [](uint64_t v) { return (unsigned long long)v; };
                    core::note("expert forecast: %llu steps forecast, %llu dropped unread, %llu passed over while their rows were in use, %llu experts named and %llu too late, %llu named no more by a nearer forecast and %llu of these picked; %llu of the named already on a card or in host memory, %llu whose read would save no time, %llu for want of a frame",
                               n(t.forecasts), n(t.stale), n(t.lent_busy), n(t.told), n(t.told_late), n(t.unsaid), n(t.unsaid_picked), n(t.ahead_there), n(t.ahead_vain), n(t.ahead_full));
                    core::note("expert reads ahead: %llu begun, %.2f GiB landed, %llu used by a pull, %llu of these joined while read, %llu cancelled and %llu of them begun again, %llu picked at the same token after all, %.2f GiB read in vain by those given up, %llu failed, %llu let go unused, %llu of them for a likelier one; %llu pulls read past host memory while an unused one held a frame, %llu read again what an unused one pushed out",
                               n(t.ahead_reads), double(t.ahead_bytes) / double(size_t(1) << 30), n(t.ahead_used), n(t.ahead_joined), n(t.ahead_cut + t.ahead_again), n(t.ahead_again), n(t.cut_picked), double(t.landed_vain + reads_->counts().vain) / double(size_t(1) << 30), n(t.ahead_failed), n(t.ahead_wasted), n(t.ahead_outbid), n(t.ahead_blocked), n(t.ahead_regret));
                    core::note("expert forecast: a token names %.1f experts, begins %.2f reads, uses %.2f and cancels %.2f; of %llu pulls of replies %llu were named at the last token; named experts picked 1 to 4 layers ahead %.2f %.2f %.2f %.2f, at the next token %.2f",
                               double(t.told) / tokens, double(t.ahead_reads) / tokens, double(t.ahead_used) / tokens, double(t.ahead_cut) / tokens, n(t.misses), n(t.foretold), t.picked[0], t.picked[1], t.picked[2], t.picked[3], t.next_share);
                    const auto& w = t.timely;
                    core::note("expert names in time: 1 to 4 layers ahead %llu of %llu, %llu of %llu, %llu of %llu and %llu of %llu, for the next token %llu of %llu; of those only a file held %llu of %llu, %llu of %llu, %llu of %llu and %llu of %llu, for the next token %llu of %llu",
                               n(w[1].in_time), n(w[1].named), n(w[2].in_time), n(w[2].named), n(w[3].in_time), n(w[3].named), n(w[4].in_time), n(w[4].named), n(w[0].in_time), n(w[0].named),
                               n(w[1].absent_in_time), n(w[1].absent), n(w[2].absent_in_time), n(w[2].absent), n(w[3].absent_in_time), n(w[3].absent), n(w[4].absent_in_time), n(w[4].absent), n(w[0].absent_in_time), n(w[0].absent));
                    core::note("expert planner: %llu jobs, %.3f ms each, %.3f of it in router products; %llu of them from a card's records, %llu records not there or not sound",
                               n(t.plans), double(t.plan_ns) / 1e6 / double(std::max<uint64_t>(t.plans, 1)), double(t.product_ns) / 1e6 / double(std::max<uint64_t>(t.plans, 1)), n(t.told_plans), n(t.told_lost));
                    std::string rows;
                    for (size_t i = 0; i < backend::ExpertTier::kPlaces; ++i)
                        if (const auto& x = t.by_rows[i]; x.named >= 1) rows += (rows.empty() ? "" : ", ") + std::to_string(i + 1) + " rows " + std::to_string(int(100 * x.picked / x.named + 0.5)) + "% of " + std::to_string((unsigned long long)x.named);
                    if (!rows.empty()) core::note("expert forecast: of a prompt's step, experts on no card named by so many of the rows read, and those any row then picked: %s", rows.c_str());
                }
            }
        } catch (...) {
        }
    }

    // Sequences hold the pools' addresses, so a Model is neither copied nor moved.
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    // CPU worker counts, applied to every backend; a device backend ignores them.
    void set_threads(int n) { for (auto& d : devices_) d->b->set_threads(n); }

    // The cache pools a scheduler admits against, one per device whose mixer layers keep KV, each counted in its own blocks (docs/SERVER.md, docs/MULTI-DEVICE.md).
    size_t kv_pools() const { return storages_.size(); }
    size_t kv_pool_block_tokens(size_t s) const { return storages_.at(s)->b->kv_layout().block_tokens; }
    size_t kv_pool_blocks(size_t s) const { return storages_.at(s)->pool.max_blocks(); }
    // The blocks free in each pool now, and those sequence `q` holds there, shared ones and a pass's prepared ones included.
    std::vector<size_t> kv_free() const;
    std::vector<size_t> kv_held(const Sequence& q) const;
    // What dropping every sequence of `set` together frees, the one truth of sharing (docs/CACHE-PLAN.md, section 4): per pool the blocks no other sequence references, and the checkpoint slots none other holds.
    // `kept`, a fork still to be made of `kept_len` tokens of one of them, keeps the blocks it would share and its checkpoint.
    struct Freed {
        std::vector<size_t> blocks;
        size_t slots = 0;
    };
    Freed freed(const std::vector<const Sequence*>& set, const Sequence* kept = nullptr, size_t kept_len = 0) const;
    // Tokens every pool can hold.
    size_t kv_tokens_total() const {
        size_t least = std::numeric_limits<size_t>::max();
        for (size_t s = 0; s < storages_.size(); ++s) least = std::min(least, kv_pool_blocks(s) * kv_pool_block_tokens(s));
        return storages_.empty() ? 0 : least;
    }
    // The largest block of any pool: a reusable prefix ends on a whole one, which is whole in every pool because the sizes nest.
    size_t kv_block_tokens() const {
        size_t largest = 1;
        for (const Device* d : storages_) largest = std::max(largest, d->b->kv_layout().block_tokens);
        return largest;
    }
    // `tokens` rounded down to whole blocks of kv_block_tokens, where a kept state or a reusable prefix ends.
    size_t block_floor(size_t tokens) const {
        const size_t bt = kv_block_tokens();
        return tokens / bt * bt;
    }
    size_t n_vocab() const { return plan_.vocab; }
    // Physical prompt microbatch size, used to bound matrix width and scratch storage.
    int ubatch() const { return ubatch_; }
    // The most rows a prompt slice takes: the ubatch, or the rows a pass holds where a cached layer's slots hold fewer experts than it has (held_rows).
    size_t prefill_batch() const { return std::max((size_t)ubatch_, held_rows()); }
    // The most rows a prompt's next pass takes (prefill_batch): beside running replies whole ubatches whose rows lie in expert slots the replies do not need, one ubatch where they need every slot.
    size_t pass_rows() const {
        size_t rows = prefill_batch();
        for (size_t d = 0; d < devices_.size(); ++d) {
            const Room& r = devices_[d]->room;
            if (!r.lends || !tier_ || rows <= (size_t)ubatch_) continue;
            const size_t spare = tier_->spare_slots(caches_[r.layer].slots.tier_layer);
            while (rows > (size_t)ubatch_ && row_layout(d, rows).slots > spare) rows = (rows - 1) / (size_t)ubatch_ * (size_t)ubatch_;
        }
        return rows;
    }
    // The host's count wherever it sits among the devices; a device backend reports 0.
    int threads_available() const {
        int n = 0;
        for (const auto& d : devices_) n = std::max(n, d->b->threads_available());
        return n;
    }
    // 0 keeps the default.
    // Sets how a prompt is chunked, and settles what each device lends, since the held rows are laid out by the ubatch.
    void set_ubatch(int n) {
        if (n > 0) ubatch_ = n;
        for (size_t d = 0; d < devices_.size() && d < place_.lends.size(); ++d)
            if (place_.lends[d]) settle_room(d);
    }

    int n_tokens() const { return (int)seq_.length(); }
    int context_length() const { return (int)plan_.context_length; }
    // The positions the tables cover, past which a pass is refused.
    size_t positions() const { return positions_; }
    const rope::Policy& rope_policy() const { return arch_->rope_policy(); }
    // The host bytes the lookup tables hold of their hot rows (WeightRows::store_bytes), each table once.
    size_t lookup_store_bytes() const {
        return over_lookup_tables([](const WeightRows& t) { return t.store_bytes(); });
    }
    // The sum of `of` over the lookup tables read from their files, each once.
    template <class Bytes>
    size_t over_lookup_tables(const Bytes& of) const {
        std::vector<const WeightRows*> seen;
        size_t bytes = 0;
        for (size_t l = 0; l < plan_.layers.size(); ++l) {
            if (!plan_.layers[l].lookup) continue;
            const WeightRows* source = home_[l][plan_.layers[l].lookup->role].row_source.get();
            if (!source || std::find(seen.begin(), seen.end(), source) != seen.end()) continue;
            seen.push_back(source);
            bytes = backend::size_add(bytes, of(*source));
        }
        return bytes;
    }

    // Defined in model/history.hpp, the owner of a sequence's history (docs/SPECULATIVE.md, section 1).
    Sequence fork(const Sequence& src, size_t length);

    // A fresh history over this model's cache: a table per KV storage, and a count for each stage without one.
    Sequence make_sequence() {
        Sequence s;
        for (const Stage& st : stages_) s.storage_of_.push_back(st.round ? -1 : devices_[st.device]->storage_index);
        s.length_.assign(stages_.size(), 0);
        s.kv_.reserve(storages_.size());
        for (Device* d : storages_)
            s.kv_.emplace_back(&d->pool, d->b->kv_layout().block_tokens);
        s.last_.assign(devices_.size(), 0);
        s.from_.assign(stages_.size(), Sequence::kLive);
        s.owner_ = this;
        return s;
    }

    // Defined in model/passes.hpp, the owner of a pass and its stages.
    void forward(ExecContext& ctx, const BatchEntry* entries, size_t n_entries, const BatchEntry* ahead = nullptr);

    // Passes in flight: a caller keeps several passes of different sequences in one context and runs their stages itself, so on a pipelined split every stage works while the host samples another (docs/MULTI-DEVICE.md, passes in flight).
    // Each pass's stages run in order, and passes interleave as the caller likes: each device runs the stages recorded on it in that order, and a pass keeps its own handoff buffer, logits rows and ticket.
    size_t stage_count() const { return stages_.size(); }
    // The devices the stages record on, fewer than the stages where a device runs several in turn.
    size_t stage_devices() const { return stage_devices_; }
    // Whether passes may be in flight together: several stages, the embedding on the first stage's device, the head on the last's and every feed-forward block beside its mixer.
    bool pipelined() const { return pipelined_; }
    // Whether the one stage of a single device takes a second pass, the replies' between the waves of a prompt's held one (Between), so replies go on while a prompt's experts are read.
    bool lets_in() const { return one_whole_ && held_rows() > 0; }
    // Whether some layer's routed experts stream to its mixer's device, which a pass reads again in every prompt slice it takes (docs/src/model-slicing.md).
    bool streams_experts() const { return std::any_of(stream_device_.begin(), stream_device_.end(), [](int d) { return d >= 0; }); }
    // The passes a server keeps in flight where none is asked for: one more than the devices of a pipelined split or of one that lets a pass in, so a prompt continues beside replies (docs/SERVER.md, The service rule), else one.
    // Where slots miss experts, passes in flight evict each other's, which only devices with near even layers win back (kCachedOverlap).
    size_t default_passes() const {
        if (!pipelined_) return lets_in() ? 2 : 1;
        std::vector<int> layers(devices_.size());
        for (const Stage& st : stages_) layers[st.device] += st.end - st.first;
        const int busiest = *std::max_element(layers.begin(), layers.end());
        return partial_cache_ && stages_.back().end < kCachedOverlap * busiest ? 1 : stage_devices_ + 1;
    }
    // Whether stage s runs on the host, whose backend computes as its work is recorded, so recording it holds the calling thread for the stage's whole time.
    bool stage_on_host(size_t s) const { return devices_[stages_.at(s).device]->b->is_cpu(); }
    // Whether stage s builds its kernels on first use; a tensor group's devices are of one kind.
    bool stage_builds_on_first_use(size_t s) const { return devices_[stages_.at(s).device]->b->builds_on_first_use(); }
    // Whether stage s is a tensor group's, whose members wait on each other at every sum on the devices, not on the host.
    bool stage_grouped(size_t s) const { return stages_.at(s).device < devices_.size() && width_ > 1; }
    // Whether stage s of the pass in `slot` would wait for another pass: one that keeps the scratch set on the stage's device until its own next stage has taken its rows (take_chunks).
    // A caller that keeps passes in flight records such a stage in a later round, so its thread never waits for a stage it has yet to start.
    bool stage_held(ExecContext& ctx, size_t slot, size_t s) const {
        if (!chunked()) return false;
        const Pass& p = ctx.passes.at(slot);
        // Stage rounds close the devices into a ring, so one device stays free of kept rows for the oldest pass to move on to.
        if (s == 0 && stages_.size() > stage_devices_ && (size_t)std::count_if(ctx.passes.begin(), ctx.passes.end(), [](const Pass& o) { return o.holds; }) + 1 >= stage_devices_) return true;
        return set_kept(p.scratch, s, &p);
    }
    // Whether a new pass outside the replies' scratch set would wait at its first stage for a pass that keeps the set there (stage_held).
    bool first_stage_kept() const { return chunked() && set_kept(0, 0, nullptr); }
    // Whether recording stage s waits on its devices: a tensor group's stage, and a device's on a pipelined split that receives the stage before it through the host, not served on the devices (Device::served).
    // A caller that keeps passes in flight may record such a stage on a thread of that stage's (prepare_pass_stage, record_pass_stage, commit_pass_stage).
    bool stage_waits(size_t s) const {
        return stage_grouped(s) || (s > 0 && stages_.at(s).device < devices_.size() && pipelined_ && !stage_on_host(s) && !served(stages_[s - 1].device, stages_[s].device));
    }
    // External row preparation runs outside a caller's scheduler lock even with one pass on one device.
    bool stage_reads(size_t s) const {
        const Stage& stage = stages_.at(s);
        for (int l = stage.first; l < stage.end; ++l) {
            const auto& lookup = plan_.layers[size_t(l)].lookup;
            if (lookup && home_[size_t(l)][lookup->role].row_source) return true;
        }
        return false;
    }
    // The backend stage s runs on, which a caller timing the stages reads its host and device times from.
    backend::Backend& stage_backend(size_t s) { return *devices_[stages_.at(s).device]->b; }
    // Where the devices' backends held the host, summed once a device however many stages it runs (Backend::host_times).
    backend::Backend::HostTimes host_times() const {
        backend::Backend::HostTimes t;
        for (const auto& d : devices_) {
            const backend::Backend::HostTimes b = d->b->host_times();
            t.ticket_ms += b.ticket_ms, t.slot_ms += b.slot_ms, t.staging_ms += b.staging_ms, t.write_ms += b.write_ms, t.launch_ms += b.launch_ms;
        }
        return t;
    }

    // One stack of an expert in a device slot, for a check of its bytes against the model's file; `landed` where the load gave the slot another expert or none.
    struct SlotStack {
        backend::Backend* device;
        backend::Buffer* buffer;
        size_t offset, bytes, layer, slot, expert, stack;
        bool landed;
        std::function<void(uint8_t*)> from_file;   // reads the same bytes from the file
        const backend::ExpertRing::Source* source; // the layer's shape, files and tier, during the call
    };
    size_t slot_devices() const { return devices_.size(); }
    // Calls `each` for every stack in the slots of device `d` whose experts are read from the file, with no pass under way; a layer with a slot for every expert is left out.
    template <class F> void each_slot_stack(size_t d, F&& each) const {
        backend::Backend& b = *devices_[d]->b;
        for (size_t l = 0; l < caches_.size(); ++l) {
            const backend::ExpertSlots& c = caches_[l].slots;
            if (caches_[l].row.empty() || caches_[l].whole || (size_t)stream_device_[l] != d || !c.from_file()) continue;
            b.sync();
            std::vector<uint32_t> owner(c.slots);
            b.read(*c.state.buffer, (c.state.offset + c.owner_at()) * sizeof(uint32_t), owner.data(), owner.size() * sizeof(uint32_t));
            const std::vector<uint32_t> home = home_words(l);
            const backend::ExpertRing::Source source = backend::ExpertRing::layer(c);
            for (size_t s = 0; s < c.slots; ++s) {
                if (!(owner[s] & 0xffffu) || owner[s] >> 16 != c.tag) continue;
                const size_t e = (owner[s] & 0xffffu) - 1;
                for (size_t i = 0; i < source.shape.stacks; ++i) {
                    const size_t n = source.shape.stride[i];
                    each(SlotStack{&b, c.stack[i].dst, s * n, n, l, s, e, i, owner[s] != home[c.owner_at() + s], [&source, i, e, n](uint8_t* to) { backend::ExpertRing::copy_expert(source, i, e, 0, to, n); }, &source});
                }
            }
        }
    }

    // Consume this model's completed matrix-path evidence, expert hosts included, in placement order.
    std::vector<std::vector<std::string>> take_matrix_paths() {
        std::vector<std::vector<std::string>> paths;
        for (auto& device : devices_) paths.push_back(device->matrix_paths.take());
        return paths;
    }
    // Consume each device's kernel plan record in placement order; the record is the backend's, so it counts a drafter's work on the same device too.
    std::vector<backend::KernelPaths> take_kernel_paths() {
        std::vector<backend::KernelPaths> paths;
        for (auto& device : devices_) paths.push_back(device->b->take_kernel_paths());
        // Each device's expert cache pulls since the last reading, by the path the device read them on, from the counts of the layers it streams.
        static const char* const kPaths[6] = {"in_frame", "no_frame", "late", "unpinned", "no_place", "landed"};
        for (size_t l = 0; l < caches_.size(); ++l) {
            ExpertCache& c = caches_[l];
            if (!c.counts) continue;
            std::array<uint64_t, 6> now{};
            for (const backend::ExpertSlots::RingCounts& k : *c.counts) now[0] += k.in_frame.load(), now[1] += k.no_frame.load(), now[2] += k.late.load(), now[3] += k.unpinned.load(), now[4] += k.no_place.load(), now[5] += k.landed.load();
            std::map<std::string, size_t>& pulls = paths[(size_t)stream_device_[l]].pulls;
            for (size_t i = 0; i < 6; ++i) pulls[kPaths[i]] += size_t(now[i] >= c.pulls_read[i] ? now[i] - c.pulls_read[i] : now[i]);
            c.pulls_read = now;
        }
        return paths;
    }

    // Why rows not yet proved whole are given up, or none: a sum gave up or a device's expert cache faulted since the last settle_rows, whichever pass or request met it first.
    // Rows whose tickets retired before that answer is none are whole; it only reads, so any device may be recording.
    Lost rows_lost(const ExecContext& ctx) const noexcept { return sums_lost(ctx) ? Lost::sum : faults_.any() ? Lost::expert : Lost::none; }
    // Whether every row of `s` was behind a pass whose rows were found whole (retired_pass), so it goes on when others are given up.
    // A fork takes its source's proof with the rows, and one with a state of its own from host memory counts from its next pass read; a drafter's own rows are not in the answer, which cost acceptance and no id.
    bool whole(const Sequence& s) const { return s.length() <= s.whole_; }
    // The rows of `s` found whole, the length a holder retracts it to when the rest is given up.
    size_t proved(const Sequence& s) const { return std::min(s.length(), s.whole_); }
    // A holder found every row of `s` whole: the tickets behind them (written) had retired with none lost.
    void vouch(Sequence& s) const { s.whole_ = s.length(); }
    bool sums_lost(const ExecContext& ctx) const noexcept { return ctx.sums_lost() || ctx_.sums_lost() || ahead_ctx_.sums_lost() || again_ctx_.sums_lost(); }
    // Each device's ticket behind the last pass that wrote rows of `s`, for a holder that keeps them before a row was read: they are whole once all have retired (copies_retired) with none lost (rows_lost).
    std::vector<backend::Ticket> written(const Sequence& s) const { return s.last_; }
    // With nothing in flight and every row not yet proved whole given up, each faulted expert cache is emptied and later reads count from here.
    // It returns what was lost, and rows_lost stays set where a cache could not be emptied; with `anew` a group whose sum gave up joins its members again, so its sums are fast once more.
    Lost settle_rows(ExecContext& ctx, bool anew);
    void join_groups(ExecContext& ctx, size_t rows);
    // Each tensor group's count of sums by route (Collective::report), for --verbose.
    std::vector<std::string> sum_reports() const {
        std::vector<std::string> r;
        for (const ExecContext* c : {&ctx_, &ahead_ctx_})
            for (const auto& s : c->collectives)
                if (s && !s->report().empty()) r.push_back(s->report());
        return r;
    }

    // Defined in model/passes.hpp, the owner of a pass and its stages.
    void reserve_passes(ExecContext& ctx, size_t slots, size_t rows, size_t logit_rows, size_t reply_rows = 0);
    void begin_pass(ExecContext& ctx, size_t slot, const BatchEntry* entries, size_t n_entries, size_t logits_base, bool replies = false);
    void prefetch_lookups(const uint32_t* tokens, size_t count, const uint32_t* prev = nullptr, size_t prev_count = 0) const;
    void cancel_lookup_prefetch() const;
    // The first of `count` tokens whose rows of every lookup table one prefetch_lookups reads.
    size_t lookups_ahead(size_t count) const;
    void run_pass_stage(ExecContext& ctx, size_t slot, size_t s, const std::function<void()>& before_undo = {});
    void prepare_pass_stage(ExecContext& ctx, size_t slot, size_t s);
    // What a caller lets in while it records a paced stage: another pass whose next stage is this one, in the replies' scratch set.
    struct Between {
        std::function<bool()> expected;   // whether such a pass may come while the stage is recorded; where none can, the stage is recorded with no wait for one
        std::function<size_t()> waiting;  // the slot of a pass that may be recorded now (pass_interleaves), SIZE_MAX for none
        std::function<void()> run;        // records its stage on the calling thread
        double share;                     // of the device's time, what such passes take at most within the stage while one always waits
        std::function<bool()> stop = {};  // whether the stage ends here with PassStopped, asked before each call's layers
    };
    // A stage ended between two layers because its caller asked: nothing failed, and abort_pass undoes the pass, whose sequences may run again.
    struct PassStopped : std::runtime_error {
        PassStopped() : std::runtime_error("inference: a pass stopped between two layers") {}
    };
    // With `between` a held pass's feed-forward steps let the waiting pass in between two waves of experts, too.
    bool record_pass_stage(ExecContext& ctx, size_t slot, size_t s, size_t layers = 0, const Between* between = nullptr);
    // The waiting pass recorded between two groups of the stage open in `slot`: at once in a chunk's stage, which is short, and in a held pass's where it has had its share since the last one.
    void pass_between(ExecContext& ctx, size_t slot, const Between& between);
    void pace_pass_stage(ExecContext& ctx, size_t slot, double wait_ms);
    using Pacing = StageClock::Pacing;
    Pacing pacing() const { return clock_.pacing(); }
    // The host's own time recording a replies' stage s whole, without its waits for the residual, lookup rows and sums (pace_pass_stage, docs/SERVER.md, The service rule).
    double reply_host_ms(size_t s) const { return clock_.reply_ms(s); }
    bool pass_apart(ExecContext& ctx, size_t slot) const { return in_flight(ctx, slot).scratch != 0; }
    // Whether a prompt's passes may hold their rows here (Placement::held_rows).
    bool holds_rows() const { return held_rows() > 0; }
    // Whether a pass of `rows` rows in a context reserved for held passes is one (Model::begin).
    bool holds(size_t rows) const { return holds_rows() && rows > (size_t)ubatch_; }
    // Whether the pass in `slot` reads prompt rows, however few, through a partial expert cache in the context's own scratch set, so passes apart go between its waves.
    // Then the most rows a pass apart takes, 0 without a second scratch set.
    bool pass_held(const ExecContext& ctx, size_t slot) const {
        const Pass& p = ctx.passes.at(slot);
        return p.in_flight && holds_rows() && !p.scratch && !p.decodes;
    }
    size_t apart_rows(const ExecContext& ctx) const { return ctx.reply_rows; }
    // The share of a routed layer's experts `rows` rows are expected to pick where each expert is as likely; 0 for a model that routes none.
    double experts_picked(size_t rows) const {
        const double n = double(experts_.experts_per_layer);
        return n > 0 ? 1 - std::pow(1 - std::min(1.0, double(experts_.picks_per_token) / n), double(rows)) : 0;
    }
    bool pass_interleaves(ExecContext& ctx, size_t slot) const;
    // The layers of the stage open in `slot` still to be recorded, the one it stands in between two steps included.
    size_t open_layers(ExecContext& ctx, size_t slot) const {
        const Pass& p = in_flight(ctx, slot);
        return size_t(std::max(1, stages_.at(p.ran).end - p.layer));
    }
    size_t stage_layers(size_t s) const { return (size_t)std::max(1, stages_.at(s).end - stages_.at(s).first); }
    // That submission, its device's backend and the device's last ticket before the stage, which a caller timing the stage reads (docs/SERVER.md, The price table).
    struct StageSent {
        backend::Backend* backend;
        backend::Ticket first, sent;
    };
    StageSent stage_sent(ExecContext& ctx, size_t slot) {
        const Pass& p = in_flight(ctx, slot);
        return {devices_[p.sent_at]->b.get(), p.before[p.sent_at], p.sent};
    }
    // Lookup layers' row reads since the model was made or its counts forgotten, as each layer's stage began (start_lookup): the read begun at the pass's formation kept, begun again for other ids, or begun only there.
    struct LookupReads {
        size_t kept = 0, restarted = 0, late = 0;
        size_t again_without = 0;   // the lookup layers second runs ran before their rows were read (record_again)
    };
    LookupReads lookup_reads() const {
        return {lookups_kept_.load(std::memory_order_relaxed), lookups_restarted_.load(std::memory_order_relaxed), lookups_late_.load(std::memory_order_relaxed), again_without_.load(std::memory_order_relaxed)};
    }
    // The last stage recorded of that pass by group, each group's ticket before it and its submission on the sent device (Pass::spans).
    const std::vector<std::pair<backend::Ticket, backend::Ticket>>& stage_spans(ExecContext& ctx, size_t slot) const { return in_flight(ctx, slot).spans; }
    // The last stage recorded of that pass: the milliseconds its recording waited for lookup rows and spent in tensor-group sums.
    std::pair<double, double> stage_host_waits(ExecContext& ctx, size_t slot) {
        const Pass& p = in_flight(ctx, slot);
        return {p.lookup_ms, p.sum_ms};
    }
    using StageTime = StageClock::Time;
    // Starts or stops keeping each recorded stage's times; stage_times hands over those kept since the last call.
    void trace_stages(bool on) { clock_.trace(on); }
    std::vector<StageTime> stage_times() { return clock_.take(); }
    void commit_pass_stage(ExecContext& ctx, size_t slot);
    const float* pass_logits(ExecContext& ctx, size_t slot, size_t i);
    // Whether the pass in flight in the slot keeps its logits rows on the output device, all its wanting entries asking only their argmax (BatchEntry::argmax), so pass_argmax_id gives its rows' ids.
    bool argmax_pass(ExecContext& ctx, size_t slot) const { return in_flight(ctx, slot).argmax; }
    // Whether a pass may take entries fed by an earlier pass's argmax ids on the device (BatchEntry::fed_slot).
    // It needs one stage, the embedding on the output device and whole on each member of a tensor group, rings a fed pass's abort undoes by length, and nothing else reading the pass's ids on the host.
    bool feeds() const;
    uint32_t pass_argmax_id(ExecContext& ctx, size_t slot, size_t i);
    void end_pass(ExecContext& ctx, size_t slot);
    // Finds a pass's rows whole: it waits for the pass on every device and throws where rows were lost, once a pass.
    // A read of a row asks it (retired_pass), and so does a caller that must know it of a pass it reads no row of.
    void prove_pass(ExecContext& ctx, size_t slot);
    // The same for a pass that ends unread, asked without a wait as its histories' next such pass ends (end_pass).
    void prove_unread(const ExecContext& ctx, const Pass& p);
    std::vector<size_t> abort_pass(ExecContext& ctx, size_t slot);
    bool undoes_whole(ExecContext& ctx, size_t slot) const;

    // Defined in model/history.hpp, the owner of a sequence's history (docs/SPECULATIVE.md, section 1).
    void reset(Sequence& s);
    // The same for a request that goes on and reads its history again: it keeps its place in the ranking of the host's experts.
    void reread(Sequence& s);
    // The history is kept and runs no pass for now, so nothing the host's tier forecast for its next token is waited for.
    static void rest(Sequence& s) { s.follow_.reset(); }
    // The request `s` runs has ended, its history kept: its picks stop ranking the host's experts as a live request's (ExpertTier::Turn).
    void end_turn(Sequence& s) { s.turn_.end(); }
    // The request's place in the ranking apart from its history, for a caller whose request outlives the sequence it runs on or goes on with another's conversation: taken out of `s`, and given to a sequence before its pass.
    static backend::ExpertTier::Turn take_turn(Sequence& s) { return std::move(s.turn_); }
    static backend::ExpertTier::Turn past_turn(const Sequence& s) { return s.turn_.past(); }
    static void give_turn(Sequence& s, backend::ExpertTier::Turn turn) { s.turn_ = std::move(turn); }
    // Whether requests have picks of their own, which a conversation's next request can start from.
    bool keeps_turns() const { return tier_ != nullptr; }
    size_t retract(Sequence& s, size_t length);
    // One device's part of a history's work outside a pass, run by the caller on the thread that records that stage's passes; it throws as the work did, the history settling either way.
    // `restore`, where given, is the history a part copies into: its failure is reported with it, so its caller finds every holder of that history (Sequence::restoring).
    struct StageItem {
        size_t stage;
        std::function<void()> run;
        std::shared_ptr<const void> restore = {};
    };
    using Defer = std::function<void(StageItem)>;
    // Called with true before this thread waits for a deferred part on a stage's thread and with false after, so the caller lets that thread report without its own lock (the server's quiet).
    void on_stage_wait(std::function<void(bool)> f) { stage_wait_ = std::move(f); }
    // Puts each partial cache back as fill_homes left it, called with nothing in flight: a slot holding another expert than its home takes the home's bytes again from where the ring reads them, and the state takes the load's words.
    // A server's start calls it once its warm-up ends, so the first request finds the slots a fresh load gives (docs/SERVER.md, Warm-up).
    void restore_homes(const Defer& defer) {
        for (size_t l = 0; l < caches_.size(); ++l) {
            if (caches_[l].row.empty() || caches_[l].whole) continue;
            const size_t dev = (size_t)stream_device_[l];
            defer({stage_of_device(dev), [this, l, dev] {
                ExpertCache& c = caches_[l];
                backend::Backend& b = *devices_[dev]->b;
                const std::vector<uint32_t> words = home_words(l);
                const size_t own = c.slots.owner_at();
                std::vector<uint32_t> owner(c.slots.slots);
                b.read(*c.slots.state.buffer, (c.slots.state.offset + own) * sizeof(uint32_t), owner.data(), owner.size() * sizeof(uint32_t));
                const backend::ExpertRing::Source source = backend::ExpertRing::layer(c.slots);
                std::vector<uint8_t> bytes;
                for (size_t h = 0; h < c.slots.usable(); ++h) {
                    const size_t s = c.slots.home(h);
                    const uint32_t home = words[own + s];
                    if (!home || owner[s] == home) continue;
                    for (size_t i = 0; i < source.shape.stacks; ++i) {
                        const size_t stride = source.shape.stride[i];
                        bytes.resize(stride);
                        backend::ExpertRing::copy_expert(source, i, (home & 0xffffu) - 1, 0, bytes.data(), stride);
                        b.write(*c.keep[i], s * stride, bytes.data(), stride);
                    }
                }
                write_state(l, words);
                if (c.slots.tier) c.slots.tier->reseat(c.slots.tier_layer, homes_of(l));
            }});
        }
    }
    size_t retract(Sequence& s, size_t length, const Defer& defer);
    bool mark(Sequence& s);
    bool can_draft(const Sequence& s) const;
    // The most drafts one chain of the embedded drafter gives (ModelPlan::draft_block), SIZE_MAX where only the pass bounds it.
    size_t draft_block() const { return plan_.draft_block ? plan_.draft_block : SIZE_MAX; }
    bool keep(Sequence& s);
    std::optional<size_t> checkpoint(const Sequence& s) const;
    // The position of the second state its last pass kept (BatchEntry::bound_rows), which a fork takes and drop_boundary gives back.
    std::optional<size_t> boundary(const Sequence& s) const;
    void drop_boundary(Sequence& s) const { s.bound_.release(); }
    // Whether a pass keeps a state after any of its rows (BatchEntry::keep_rows), each layer's mixer cut there: one device a stage, no embedded drafter and no feed-forward part that reads the state, and in the pass no image and no mark.
    bool keeps_inside() const {
        return state_layers_ && width_ == 1 && !plan_.drafter && std::none_of(plan_.layers.begin(), plan_.layers.end(), [](const LayerPlan& l) { return l.ffn_reads_state; });
    }
    size_t host_bytes(size_t length, bool blocks = true, size_t first = 0, bool state = true) const;
    std::string host_identity() const;
    void alloc_host(size_t length, HostHistory& out, size_t limit, bool blocks = true, size_t first = 0, bool state = true, std::vector<size_t>* deferred = nullptr,
                    const Defer* defer = nullptr);
    size_t host_fresh(size_t length) const;
    enum class HostFit { fits, limit, memory };
    HostFit host_copy_fits(size_t length, size_t limit, const std::vector<size_t>& freed) const;
    void save_host(Sequence& s, size_t length, HostHistory& out, size_t limit, bool blocks = true, const Defer& defer = {}, bool beside = false);
    void save_host_blocks(Sequence& s, size_t first, size_t length, HostHistory& out, size_t limit, const Defer& defer = {});
    bool host_settle(const HostHistory& h, bool wait) noexcept;
    bool release_settled(Sequence& s) noexcept;
    void wait_ticket(size_t device, backend::Ticket t) const noexcept;
    // Slabs for a copy as alloc_host takes them, with `defer` the fresh ones allocated on their devices' stages' threads and waited for, so the host can use them on return (the disk tier's reads).
    void take_host(size_t length, HostHistory& out, size_t limit, bool blocks, size_t first, bool state, const Defer& defer) {
        if (!defer) return alloc_host(length, out, limit, blocks, first, state);
        std::vector<size_t> fresh;
        alloc_host(length, out, limit, blocks, first, state, &fresh, &defer);
        try {
            grow_slabs(out, fresh, defer);
        } catch (...) {
            release_host(out);
            throw;
        }
        wait_host(out);
        if (!out.error.empty()) {
            const std::string error = out.error;
            release_host(out);
            throw std::runtime_error("inference: host memory for the copy was not allocated (" + error + ")");
        }
    }
    // The fresh slabs alloc_host counted in `fresh` for `h`, allocated on their devices' stages' threads with nothing copied, as the idle growth takes them.
    void grow_slabs(HostHistory& h, const std::vector<size_t>& fresh, const Defer& defer) {
        copy_out(h, fresh, std::vector<std::vector<int32_t>>(devices_.size()), {}, 0, 0, false, defer);
    }
    std::vector<HostRange> host_ranges(const HostHistory& h, size_t first, size_t length) const;
    std::vector<HostRange> host_state_ranges(const HostHistory& h) const;
    size_t host_allocated() const;
    // What the host can still give the experts' tier beside tier_reserve_, without what a server's passes have yet to take and what its host budget has left.
    // Where the lookup rows' stores may take more than tier_reserve_ at once, that much stays free as well, so their index grows beside a full tier on a host of any size.
    std::optional<size_t> tier_room() const {
        // Read before the free memory, so what is taken between the two is not counted twice.
        size_t kept = 0;
        if (place_.host_budget) kept = place_.host_budget - std::min(place_.host_budget, backend::size_add(host_made_ * kHostSlab, over_lookup_tables([](const WeightRows& t) { return t.store_taken(); })));
        const size_t step = over_lookup_tables([](const WeightRows& t) { return t.store_step(); });
        kept = backend::size_add(std::max(kept, step - std::min(step, tier_reserve_)), passes_host_pending_.load());
        const std::optional<size_t> free = host_available();
        return free ? std::optional<size_t>(*free - std::min(*free, kept)) : free;
    }
    bool caches_on_devices() const;
    Sequence restore_host(HostHistory& h, const Defer& defer = {});
    Sequence fork(const Sequence& src, size_t length, HostHistory& state, const Defer& defer = {});
    RestoreInto restore_into(size_t length, const Defer& defer = {});
    HostHistory host_layout(size_t length) const;
    void restored(RestoreInto& r, const std::vector<backend::Ticket>& last);
    void release_host(HostHistory& h) noexcept;
    bool copies_retired(const std::vector<backend::Ticket>& tickets) const noexcept;
    bool copies_retired(const HostPending& p) const noexcept;
    void trim_host(size_t limit) noexcept;
    void trim_host(size_t limit, const Defer& defer);
    bool host_admits(size_t bytes, bool optional = false) const;
    bool host_short() const;
    size_t host_yield(const Defer& defer = {});
    void wait_host(const HostHistory& h) noexcept;
    // The bytes of each slab of a host history (HostHistory::slabs).
    static constexpr size_t host_slab_bytes() { return kHostSlab; }
    // One sequence's draft in a batch of drafts (draft).
    struct DraftAsk {
        Sequence* seq;
        uint32_t last;
        size_t k;
        std::vector<uint32_t>* out;
    };
    void draft(DraftAsk* asks, size_t n);
    // A batch of drafts in three parts, so a server records the chain on the head stage's thread (docs/src/model-history.md): begun and ended on the thread that owns the histories, recorded on the head's devices between.
    // Its sequences are in flight from draft_begin to draft_end, and its drafts are in its asks' `out` once it has ended recorded.
    struct Chain {
        std::vector<DraftAsk> asks;
        std::vector<size_t> order;             // the asks that draft, longest chain first
        size_t steps = 0, block = 1;           // the drafter's calls, each giving up to `block` drafts a sequence
        size_t drafts = 0;                     // the longest chain's drafts
        size_t call_rows = 1;                  // and running that many rows a sequence (draft_call_rows)
        std::vector<uint32_t> last, carried;   // each row's last pick and the slot of the row its history carries
        std::vector<size_t> rows;              // each step's rows
        std::vector<uint32_t> pos;             // step m's positions from m * R * call_rows, a sequence's rows together
        std::vector<uint32_t> group_pos;       // where a history holds an image, the positions of the pooled groups step m's rows complete, from group_at[m]
        std::vector<size_t> group_at;
        std::vector<backend::KVView> views;    // step m's views on member g from (m * W + g) * R, a KV drafter's
        std::vector<backend::StateView> states; // the same, a state drafter's
        std::vector<KVSequence*> kv;
        size_t prepared = 0;                   // the KV sequences whose drafted rows are taken
        std::vector<backend::Ticket> sent;
        std::vector<uint32_t> ids;             // every member's drafted ids, read back as the chain is recorded
        bool recorded = false;
        bool read = false;                     // its ids are in `ids`
        bool released = false;                 // its drafted rows given back and its sequences out of flight (draft_release)
    };
    std::unique_ptr<Chain> draft_begin(const DraftAsk* asks, size_t n, bool behind = false);
    // With `read` false the chain is left in flight on the devices, and draft_end waits on it and reads its ids.
    void draft_record(Chain& c, bool read = true);
    void draft_end(Chain& c);
    // The chain's drafted rows given back and its sequences out of flight, so a verify may follow it on the devices before its ids are read; draft_end does it where nothing has.
    void draft_release(Chain& c);
    // Room for every mark's rerun and for a chain of every mark's sequence at the most drafts a mark holds, taken now, so neither allocates while a stage's thread records (Scheduler).
    void reserve_drafting();
    // The model's own context's arena for a prompt pass of up to `rows` rows, made as the model is built (build_fitted), so its first pass makes no arena.
    void reserve_prompt(size_t rows);
    // The draft rows a chain of k drafts takes, k rounded up to whole calls of the drafter's block, each with its anchor rows (draft_call_rows), or for DSpine, which cuts its block to the chain, k and its anchor rows.
    size_t draft_span(size_t k) const {
        return plan_.draft_anchor && plan_.draft_causal && k < std::max<size_t>(plan_.draft_block, 1) ? k + plan_.draft_anchor : draft_calls(plan_, k) * draft_call_rows(plan_);
    }
    // The most drafts up to k whose chain fits in `left` positions after a history, 0 where none does.
    size_t draft_fit(size_t k, size_t left) const {
        while (k && draft_span(k) > left) --k;
        return k;
    }
    void draft(Sequence& s, uint32_t last, size_t k, std::vector<uint32_t>& out) {
        DraftAsk a{&s, last, k, &out};
        draft(&a, 1);
    }
    // The generated tokens every stage's products read each weight once for (Backend::decode_columns), what a pass's drafts ride on.
    size_t decode_columns() const {
        size_t n = SIZE_MAX;
        for (const auto& d : devices_) n = std::min(n, d->b->decode_columns());
        return n;
    }
    // The rows a pass after a mark may take (ModelOptions::mark_rows), the most one verify of drafts feeds.
    size_t mark_rows() const { return options_.mark_rows; }
    // The logits of draft row i of the last draft's sequence `r`, in the order it was asked for, read from the members' vocabulary rows, valid until the next draft or another row is read.
    const float* draft_logits(size_t i, size_t r = 0) const {
        if (draft_logits_.empty() || r >= draft_order_.size() || i >= draft_k_[r]) throw std::out_of_range("inference: no such draft row");
        const size_t row = i * draft_width_ + draft_order_[r];
        if (draft_read_ == row) return draft_row_.data();
        draft_row_.resize(plan_.vocab);
        for (size_t m = 0, at = 0; m < draft_members(); ++m) {
            const size_t n = draft_head_rows(m);
            devices_[(size_t)place_.output_device + m]->b->read(*draft_logits_[m], row * n * sizeof(float), draft_row_.data() + at, n * sizeof(float));
            at += n;
        }
        draft_read_ = row;
        return draft_row_.data();
    }
    // Checkpoint slots in all, and those a keep can still take.
    size_t checkpoint_slots() const { return state_layers_ ? options_.checkpoint_slots : 0; }
    // The marks sequences may hold at once; a model that keeps no state marks any number.
    size_t mark_slots() const { return state_layers_ ? options_.mark_slots : SIZE_MAX; }
    size_t checkpoints_free() const { return state_layers_ ? slots_.kept_available() : 0; }

    // Defined in model/history.hpp: an image given to a sequence, one it carries given again or one after every image it holds, its rows read when passes reach them.
    void add_media(Sequence& s, MediaRun run);
    // How many of s's images, from its first, need nothing given again: each read whole, or holding the rows the history has yet to read.
    // A pass undone may leave fewer than were given (rewind).
    size_t media_held(const Sequence& s) const {
        size_t n = 0;
        while (n < s.media_.size() && (s.media_[n].run.encoded || s.media_[n].run.first + s.media_[n].run.rows <= s.length())) ++n;
        return n;
    }
    // The same for the CLI's own sequence.
    void add_media(MediaRun run) { add_media(seq_, std::move(run)); }
    // The lines a load prints where layers eligible to stream their experts stay on the host, naming what the device lacks; empty otherwise.
    const std::string& stream_note() const { return stream_note_; }
    // Whether the model takes image rows: its architecture places them (ModelPlan::image_streams, ModelPlan::text_position_images).
    bool takes_images() const { return !plan_.image_streams.empty() || plan_.text_position_images; }
    bool text_position_images() const { return plan_.image_streams.empty() && plan_.text_position_images; }
    // The join of a message's parts and the id whose text stands for an image in it, where the architecture declares them (ModelPlan::parts_join).
    std::optional<std::pair<std::string, uint32_t>> parts_join() const {
        if (!plan_.parts_join || !text_position_images()) return std::nullopt;
        return std::pair<std::string, uint32_t>{*plan_.parts_join, *plan_.text_position_images};
    }
    // The control texts an assistant's own text keeps, where the architecture reads a request's control-token text as plain text (ModelPlan::literal_text).
    const std::optional<std::vector<std::string>>& literal_text() const { return plan_.literal_text; }
    // The rows of a sequence's images, [first, end) in order, which a drafter does not draft from; the CLI's own sequence without one.
    std::vector<std::pair<size_t, size_t>> image_rows(const Sequence& s) const {
        std::vector<std::pair<size_t, size_t>> rows;
        for (const Sequence::Media& m : s.media_) rows.push_back({m.run.first, m.run.first + m.run.rows});
        return rows;
    }
    std::vector<std::pair<size_t, size_t>> image_rows() const { return image_rows(seq_); }
    // The width of an embedding row, which an encoder's rows must have.
    size_t embedding_width() const { return infer::embedding_width(plan_); }
    // The backend the embedding runs on, where an image is encoded.
    backend::Backend& embedding_backend() const { return *devices_[(size_t)place_.embed_device]->b; }

    // The entry points the CLI uses, in the one context owned here: on the one sequence owned here, or for a bench's batched decode on its own sequences.

    // Run one token through the model (prefill or continue).
    // Returns logits over the full vocabulary, read in place and valid until the next pass.
    const float* step(int token_id) {
        const uint32_t id = (uint32_t)token_id;
        BatchEntry entry{&seq_, &id, 1, true};
        entry.reply = true;
        forward(ctx_, &entry, 1);
        return ctx_.logits(0);
    }

    // One pass of `n` entries in the model's own context, as a bench runs batched decode; the logits of the wanting rows, read in place and valid until the next pass.
    const float* step(const BatchEntry* entries, size_t n) {
        forward(ctx_, entries, n);
        return ctx_.logits(0);
    }

    // The logits after each of `n` tokens fed in one pass as generated tokens, as a verify of drafts feeds them (docs/SPECULATIVE.md, section 3): `n` rows of the vocabulary, each the bits single steps give, valid until the next pass.
    // With `argmax`, for draws that are plain argmax (infer::plain_argmax), the rows stay on the output device where it can hold them: it returns null, argmax_id gives each row's id and logits a row read back.
    const float* step(const uint32_t* ids, size_t n, bool argmax = false) {
        BatchEntry entry{&seq_, ids, n, true};
        entry.every_logits = true;
        entry.extent = 1, entry.reply = true;
        entry.argmax = argmax;
        forward(ctx_, &entry, 1);
        return ctx_.argmax ? nullptr : ctx_.logits(0);
    }
    // Begin a decode pass in `to_slot` fed on the device from `from_slot`'s argmax (`Model::feeds`), shared by `step_ahead` and `server::Scheduler::form_fed`.
    void fed_pass(ExecContext& ctx, size_t from_slot, size_t to_slot, BatchEntry* entries, size_t n, size_t base, bool replies = false);

    // A plain argmax decode one pass ahead (Model::feeds): the id after `y`, fed here unless the pass ahead fed it, with the pass after it already recorded and fed that id on the device.
    // `skip` is the id the argmax passes over (BatchEntry::skip); where the device gives no id, the vocabulary size, `row` gets the row and no pass is ahead, as without `more`, which ends the chain on this id.
    uint32_t step_ahead(uint32_t y, uint32_t skip, const float** row, bool more = true);
    // Whether a pass step_ahead recorded is ahead, to be taken by the next step_ahead or end_ahead.
    bool has_ahead() const { return ahead_ != SIZE_MAX; }
    // The pass ahead, if any, is abandoned and its row undone, since the token a reply ends on is never fed. False where no pass was ahead.
    bool end_ahead();
    // The passes step_ahead recorded ahead since the model was made, and those of them abandoned (generate --verbose's ahead line).
    struct Ahead {
        size_t recorded = 0, abandoned = 0;
    };
    Ahead ahead_passes() const { return ahead_count_; }
    // Row i's argmax after step(ids, n, true), ties to the lowest id, or the vocabulary size where its largest logit is not finite, its row holds a NaN or the rows stayed on the host.
    uint32_t argmax_id(size_t i) { return ctx_.argmax ? ctx_.argmax_id(i) : (uint32_t)plan_.vocab; }
    // Row i of the last pass, read in place or, after an argmax pass, read back and valid until the next call.
    const float* logits(size_t i) { return ctx_.logits(i); }
    bool mark() { return mark(seq_); }
    void draft(uint32_t last, size_t k, std::vector<uint32_t>& out) { draft(seq_, last, k, out); }
    // Whether a verify may take the drafter's chain on the device (draft_verify): one device of width 1 holds the chain, the embedding and the head, and nothing reads the pass's ids on the host while it is recorded.
    bool feeds_drafts() const;
    // Run a device-fed draft chain and queue its verify pass reading the chain's ids on the device (`Model::feeds_drafts`), shared by `draft_verify` and `server::Scheduler`.
    bool draft_round(ExecContext& ctx, size_t slot, const DraftAsk& ask, BatchEntry* entries, size_t n_entries, size_t verify_idx,
                     size_t logits_base = 0, bool replies = false, const std::function<void()>& before_undo = {});

    // A draft of up to `k` tokens after `last` on the model's own sequence and, with a mark, the verify of `last` and those `k` rows, recorded behind the chain and fed its ids on the device, as step(ids, k + 1, argmax) would be fed them.
    // The drafts, up to the first outside the vocabulary, are in `out` once it returns; false where no mark was free, with no verify run.
    bool draft_verify(uint32_t last, size_t k, std::vector<uint32_t>& out, bool argmax);

    // Process a whole prompt with matrix-matrix matmuls instead of one token at a time, so each weight row is reused across the batch and only the last pass asks for the final token's logits.
    // A `keep_at` inside the prompt keeps the state there as the sequence's checkpoint; `media` are the prompt's images, counted from its first token.
    std::vector<float> prefill(const std::vector<uint32_t>& ids, size_t keep_at = 0, const std::vector<MediaRun>& media = {}) { return prefill(seq_, ids, keep_at, media); }
    // The same on sequence `s`, in the model's own context, as a bench feeds each of its batched sequences its prompt.
    std::vector<float> prefill(Sequence& s, const std::vector<uint32_t>& ids, size_t keep_at = 0, const std::vector<MediaRun>& media = {}) {
        if (ids.empty()) throw std::runtime_error("inference: empty prompt");
        // The prompt is one transaction across its microbatches: a failure in any of them restores the history from before the call.
        const size_t start = s.length();
        end_turn(s);   // a prompt is a request of its own
        auto work = [&] {
            for (MediaRun run : media) {
                run.first += start;
                add_media(s, std::move(run));
            }
            // Where any cached layer holds fewer slots than experts, a slice holds up to the placement's held rows, so each layer's slots pull each expert once for them (Pass::part_rows).
            const size_t cap = prefill_batch();
            // Sized to the largest chunk this prompt will use, inside the scope, so a short prompt does not allocate scratch for a full ubatch.
            // Sized before any chunk runs, so nothing in flight loses its storage.
            const size_t most = std::min(cap, ids.size());
            ensure(ctx_, most, 1, handoffs(1), 0, most > (size_t)ubatch() ? (size_t)ubatch() : 0, most > (size_t)ubatch() ? step_rows() : 0);
            // Slices of at most the cap, on a pipelined split cut at each stage's own measured prices (SlicePeriods), one cut short to end at `keep_at` where a pass cannot keep a state inside it.
            // Where any cached layer holds fewer slots than experts, keep minimal full slices so extra cuts do not re-pull evicted experts, still pipelining them across stages.
            const size_t cut = keep_at > start ? keep_at - start : 0;
            std::vector<double> finish;
            const auto parts = slice_cut(start, ids.size(), cap, keeps_inside() && (s.media_.empty() || s.media_.back().run.first + s.media_.back().run.rows <= start) ? 0 : cut, finish);
            const size_t chunks = parts.size();
            prefill_slices_ = chunks;
            auto chunk = [&](size_t c) {
                const size_t i = parts[c].first, n = parts[c].second;
                BatchEntry entry{&s, ids.data() + i, n, i + n == ids.size()};
                entry.extent = start + ids.size(), entry.prompt = ids.size();
                entry.keep = cut > i && cut <= i + n;
                entry.keep_rows = entry.keep ? cut - i : 0;
                // Under a window-reading drafter, only slices reaching the last draft_window positions before the end or the kept state carry its context rows.
                const size_t W = plan_.draft_window, end = ids.size();
                entry.context = !W || i + n + W > end || (cut && i < cut && i + n + W > cut);
                return entry;
            };
            if (!pipelined_) {
                for (size_t c = 0; c < chunks; ++c) {
                    const BatchEntry entry = chunk(c);
                    const BatchEntry next = c + 1 < chunks ? chunk(c + 1) : BatchEntry{};
                    forward(ctx_, &entry, 1, c + 1 < chunks ? &next : nullptr);
                }
                return;
            }
            // Each stage's device time a slice prices the next prefills, and the wall time beyond the predicted finish calibrates them (SlicePeriods::observe).
            const auto began = std::chrono::steady_clock::now();
            std::vector<std::vector<double>> busy;
            const auto done = run_chunks(ctx_, chunks, chunk, busy);
            std::vector<std::pair<size_t, size_t>> slices(chunks);
            for (size_t c = 0; c < chunks; ++c) slices[c] = {start + parts[c].first, parts[c].second};
            if (!partial_cache_) { std::lock_guard<std::mutex> lk(periods_m_); periods_.observe(slices, busy, std::chrono::duration<double, std::milli>(done.back() - began).count(), finish); }
        };
        try {
            scoped(0, work);
        } catch (...) {
            cancel_lookup_prefetch();
            retire();
            rewind(s, start);
            throw;
        }
        return row(ctx_, 0);
    }

    // The slices the last prefill cut its prompt into, which its own measured prices choose on a pipelined split (prompt_slice), so a timing says which slicing it ran.
    size_t prefill_slices() const { return prefill_slices_; }
    // The one slice price record's stage lines, whole-prompt cut and observation hook (SlicePeriods), shared by Model::prefill and server::Scheduler (docs/src/model-slicing.md).
    std::vector<StageLine> slice_lines(size_t band) const {
        if (!pipelined_ || stages_.size() < 2) return {};
        std::lock_guard<std::mutex> lk(periods_m_);
        return periods_.lines(band, stages_.size());
    }
    std::vector<std::pair<size_t, size_t>> slice_cut(size_t start, size_t rows, size_t cap, size_t stop, std::vector<double>& finish) const {
        const size_t S = pipelined_ && !partial_cache_ ? stages_.size() : 1;
        std::lock_guard<std::mutex> lk(periods_m_);
        return periods_.cut(start, rows, S, cap, stop, finish);
    }
    size_t begin_slice_run() {
        std::lock_guard<std::mutex> lk(periods_m_);
        return periods_.begin_prefill();
    }
    bool observe_slice(size_t start, size_t rows, const std::vector<double>& busy, size_t prefill) {
        if (!pipelined_ || partial_cache_ || stages_.size() < 2) return false;
        std::lock_guard<std::mutex> lk(periods_m_);
        return periods_.observe_slice(start, rows, busy, prefill);
    }
    void calibrate_slices(const std::vector<std::pair<size_t, size_t>>& slices, double wall_ms, const std::vector<double>& finish) {
        if (!pipelined_ || partial_cache_ || stages_.size() < 2) return;
        std::lock_guard<std::mutex> lk(periods_m_);
        periods_.calibrate_prefill(slices, wall_ms, finish);
    }

    // Every position's logits for a text from an empty history, through the batched passes prefill takes, handed to `each` as (position, logits) a microbatch at a time.
    // Scoring through this rather than step exercises the prompt path, whose kernels differ from the decode path's on a device (inference/perplexity.hpp).
    void score(const std::vector<uint32_t>& ids, const std::function<void(size_t, const float*)>& each, const std::vector<MediaRun>& media = {}) {
        if (ids.empty()) throw std::runtime_error("inference: empty text");
        reset();
        auto work = [&] {
            for (const MediaRun& run : media) add_media(seq_, run);
            ensure(ctx_, std::min((size_t)ubatch(), ids.size()), std::min((size_t)ubatch(), ids.size()), handoffs(1));
            for (size_t i = 0; i < ids.size();) {
                const size_t B = std::min((size_t)ubatch(), ids.size() - i);
                BatchEntry entry{&seq_, ids.data() + i, B, true};
                entry.every_logits = true;
                entry.extent = entry.prompt = ids.size();
                forward(ctx_, &entry, 1);
                for (size_t j = 0; j < B; ++j) each(i + j, ctx_.logits(j));
                i += B;
            }
        };
        try {
            scoped(0, work);
        } catch (...) {
            retire();
            reset();
            throw;
        }
    }

    void reset() { reset(seq_); }
    size_t retract(size_t length) { return retract(seq_, length); }
    bool keep() { return keep(seq_); }

    // The K and V cache types the model settled from the options (settle_cache).
    std::pair<backend::KVType, backend::KVType> cache_types() const { return {options_.kv_k, options_.kv_v}; }
    // Allocated is what the backends back, every member of a tensor group its share; used is the committed history.
    // The gap is the paging cost in memory (docs/KV-CACHE.md).
    size_t kv_allocated_bytes() const {
        size_t n = 0;
        for (const auto& d : devices_)
            if (d->storage) n += d->storage->allocated_bytes();
        return n;
    }
    size_t kv_peak_bytes() const {
        size_t n = 0;
        for (const auto& d : devices_)
            if (d->storage) n += d->storage->peak_bytes();
        return n;
    }
    // The recurrent state every device holds, all its slots, in F32 (backend::StateStorage).
    size_t state_bytes() const {
        size_t n = 0;
        for (const auto& d : devices_)
            if (d->states)
                for (size_t l = 0; l < d->states->layers(); ++l) n += d->states->slots() * d->states->slot_bytes(l);
        return n;
    }
    size_t kv_used_bytes() const {
        return seq_.length() * (kv_layers_ * kv_bytes_per_position(plan_, options_) + kv_drafter_ + kv_aux_);
    }

    // Whether some layer keeps a recurrent state, which exists only at the end of what it has read: such a model forks and retracts only at a checkpoint, and a failed pass returns its entries to theirs.
    bool keeps_state() const { return state_layers_ > 0; }
    // Whether a device runs copies beside its passes (Backend::runs_beside), so a caller holds what such a copy reads until its ticket retires.
    bool runs_beside() const {
        return std::any_of(devices_.begin(), devices_.end(), [](const std::unique_ptr<Device>& d) { return d->b->runs_beside(); });
    }
    // The sequences that may hold a recurrent state at once (ModelOptions::state_slots), zero for a model whose layers keep none.
    size_t state_slots() const { return state_layers_ ? options_.state_slots : 0; }

    // The class of rows of this extent over the placement: each used device's (Backend::row_class) and whether they take a streamed layer on the device.
    // Rows of two extents of one class give the same bits, so a history may continue from rows computed at another extent only where the classes are equal (docs/SPECULATIVE.md, section 1).
    std::vector<size_t> row_class(size_t extent) const {
        std::vector<size_t> c;
        for (const auto& d : devices_)
            if (d->used) c.push_back(d->b->row_class(extent));
        c.push_back(streams(extent) ? 1 : 0);
        return c;
    }

    const Topology& topology() const { return topology_; }

private:
    std::vector<size_t> group_members(int first) const {
        std::vector<size_t> members;
        for (size_t m = 0; m < width_; ++m) members.push_back((size_t)first + m);
        return members;
    }

    Topology make_topology() const {
        Topology t;
        t.tensor_width = width_;
        t.mode = width_ > 1 ? (stages_.size() > 1 ? Topology::Mode::staged_tensor : Topology::Mode::tensor)
                            : (stages_.size() > 1 ? Topology::Mode::layer : Topology::Mode::single);
        t.devices.reserve(devices_.size());
        for (size_t d = 0; d < devices_.size(); ++d)
            t.devices.push_back(Topology::Device{d, d % width_, devices_[d]->used});
        t.embedding_members = group_members(place_.embed_device);
        t.head_members = group_members(place_.output_device);
        t.stages.reserve(stages_.size());
        for (size_t s = 0; s < stages_.size(); ++s) {
            const Stage& stage = stages_[s];
            t.stages.push_back(Topology::Stage{s, stage.first, stage.end, group_members((int)stage.device)});
        }
        t.layers.reserve(plan_.layers.size());
        for (size_t l = 0; l < plan_.layers.size(); ++l) {
            Topology::Layer layer;
            layer.index = l;
            layer.mixer_members = group_members(place_.mixer_device[l]);
            layer.ffn_members = group_members(place_.ffn_device[l]);
            layer.routed = plan_.layers[l].routed;
            if (place_.mixer_device[l] != place_.ffn_device[l]) t.mixed_roles = true;
            if (stream_device_[l] >= 0) {
                layer.stream_members = group_members(stream_device_[l]);
                layer.stream_min_prompt_tokens = place_.stream_tokens();
            }
            if (plan_.layers[l].lookup) {
                const Weight& weight = home_[l][plan_.layers[l].lookup->role];
                const size_t rows = weight.row_source ? weight.row_source->rows() : weight.nout;
                const size_t row_bytes = weight.row_source ? weight.row_source->row_bytes() : quant::row_bytes(weight.type, weight.nin);
                const size_t bytes = weight.row_source ? weight.row_source->bytes() : backend::size_mul(rows, row_bytes);
                const LookupStorage storage = !weight.row_source ? LookupStorage::device
                    : (weight.row_source->holds_all() ? LookupStorage::host : LookupStorage::file);
                t.lookups.push_back(Topology::Lookup{l, rows, row_bytes, bytes, weight.type, storage, layer.mixer_members});
            }
            t.layers.push_back(std::move(layer));
        }
        if (!stages_.empty()) {
            t.mixed_roles = t.mixed_roles || place_.embed_device != (int)stages_.front().device ||
                            place_.output_device != (int)stages_.back().device;
        }
        return t;
    }

    // Whether a routed layer's experts are the host's, its mixer on a device: computed there, streamed or read through slots.
    bool host_layer(size_t l) const {
        return plan_.layers[l].routed && place_.ffn_device[l] != place_.mixer_device[l] && devices_[(size_t)place_.ffn_device[l]]->b->reads_in_place();
    }

    // The placement's part of experts(), and each stage's routed layers, once the weights and the slots are in place.
    Experts place_experts() {
        Experts e;
        e.picks_per_token = plan_.widths.routed;
        for (size_t d = 0; d < devices_.size(); ++d) e.devices.push_back(Experts::Device{d});
        bool slots = false;
        for (Stage& st : stages_)
            for (size_t l = (size_t)st.first; l < (size_t)st.end; ++l) {
                if (!plan_.layers[l].routed) continue;
                size_t n = 0, held = 0;
                for (const Role& role : plan_.layers[l].roles) {
                    if (role.kind != RoleKind::experts) continue;
                    n = role.experts;
                    const Weight& w = home_[l][role.id];
                    if (host_layer(l) && w.data && !w.data->file()) held += w.data->size();
                }
                ++e.routed_layers;
                ++st.routed;
                e.experts_per_layer = std::max(e.experts_per_layer, n);
                const bool host = host_layer(l), cached = !caches_[l].row.empty();
                e.host_layers += host;
                e.host_bytes += held;
                st.on_cpu += host && !cached;
                st.stay += host && !cached && stream_device_[l] < 0;
                slots = slots || cached;
                for (size_t m = 0; m < width_; ++m) {
                    Experts::Device& d = e.devices[(size_t)place_.mixer_device[l] + m];
                    d.experts += n;
                    if (!host) d.resident += n;
                    if (!cached) continue;
                    d.slots += caches_[l].slots.usable();
                    for (const auto& stack : caches_[l].slots.stack) d.slots_bytes += caches_[l].slots.usable() * stack.stride;
                }
            }
        e.devices.erase(std::remove_if(e.devices.begin(), e.devices.end(), [](const Experts::Device& d) { return !d.experts; }), e.devices.end());
        const bool homes = slots && !place_.home_cover.empty();
        if (homes) e.homes_file = place_.homes_file, e.home_picks = place_.home_picks;
        e.mode = homes ? Experts::Mode::homes : slots ? Experts::Mode::cache : e.host_layers ? Experts::Mode::host : Experts::Mode::device;
        return e;
    }

    // The kind of a pass whose pulls serve all its rows at once: decode's where every run continues a reply (BatchEntry::reply).
    static size_t pass_kind(const Pass& p) {
        return std::all_of(p.runs.begin(), p.runs.end(), [](const backend::RowRun& r) { return r.reply; }) ? kDecodeRows : kPromptRows;
    }
    // Adds the picks of stage s, recorded, to expert_work_, by its rows' kinds and where each entry's ran, once a stage of a pass.
    void count_picks(const Pass& p, size_t s) {
        const auto& st = stages_[s];
        if (!st.routed) return;
        uint64_t device[2] = {}, cpu[2] = {};
        size_t base = 0;
        for (size_t e = 0; e < p.runs.size(); ++e) {
            const size_t rows = p.runs[e].end - base, kind = p.runs[e].reply ? kDecodeRows : kPromptRows;
            const size_t on_cpu = streams(p, e) ? st.stay : st.on_cpu;
            device[kind] += rows * (st.routed - on_cpu);
            cpu[kind] += rows * on_cpu;
            base = p.runs[e].end;
        }
        for (const size_t kind : {kPromptRows, kDecodeRows}) {
            if (device[kind]) expert_work_.on_device[kind].fetch_add(device[kind] * experts_.picks_per_token, std::memory_order_relaxed);
            if (cpu[kind]) expert_work_.on_cpu[kind].fetch_add(cpu[kind] * experts_.picks_per_token, std::memory_order_relaxed);
        }
    }
    // Runs a host layer's feed-forward part, `ffn`, its time added to the CPU's where its experts are the host's.
    template <class Ffn>
    void host_ffn(size_t l, Ffn&& ffn) {
        if (!host_layer(l)) return ffn();
        const auto from = std::chrono::steady_clock::now();
        ffn();
        expert_work_.cpu_ns.fetch_add((uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - from).count(), std::memory_order_relaxed);
    }

    // A device's expert pool of the most slots to lend (room_pool), and whether a held pass's rows lie there (settle_room).
    struct Room : RoomPool {
        bool lends = false;
    };
    // One backend and what the placement put on it.
    // A pool is not movable, because sequences hold its address, so devices live behind pointers.
    struct Device {
        backend::BackendPtr b;
        backend::MatrixPaths matrix_paths;
        bool used = false;
        bool holding = false;                    // this model asked the backend to hold between submissions
        bool sends = false;                      // the residual leaves it, so it keeps handoff buffers
        std::vector<size_t> readers;             // the devices its crossings go to (Model::readers)
        std::vector<char> served;                // per reader, whether its backend's Handoff orders the crossing on the devices
        Room room;
        size_t member = 0;                       // its place in its tensor group, 0 for the first member, which a placement names
        int mixer_layers = 0;
        int kv_layers = 0;                       // its mixer layers that keep rows in the KV blocks
        int state_layers = 0;                    // and those that keep a state slot
        int storage_index = -1;
        std::vector<int> kv_local, state_local;  // model layer -> layer in the KV storage, and in the state storage, or -1; a reader's is its source's, and a source another device runs has its replica's here
        std::unique_ptr<backend::BlockKVStorage> storage;
        BlockPool pool;
        std::unique_ptr<backend::StateStorage> states;
        backend::BufferPtr saved;                // every mark's saved recurrent inputs, per mark, state layer, saved item and row
        size_t saved_floats = 0;                 // a row's saved inputs in one state layer
        size_t rerun_base = 0;                   // where the rerun's rooms start in `saved`, in floats
        size_t rerun_floats = 0;                 // a row of one state layer's room (recur_floats)
        backend::BufferPtr carry, zero, saved_h; // on the head's device with an embedded drafter: its carried record (carry_bytes) a state slot, a zero record, and per mark and row the normed rows of the pass after it, then their picks
        backend::BufferPtr carry_before;         // per state slot the carried record before the last pass wrote it, which a pass undone by length puts back, where one may be
        std::mutex recording;                    // held while recording on it where a drafter's stages sit apart from the head or it runs several stages (Model::Recording)
        size_t rounds = 0;                       // the stages that record on it
        // Where it runs several stages, the pass whose stage holds each scratch set (Pass::scratch) from its first group to its last, and the wake of a stage waiting for its turn.
        // Under `turns` and never `recording`, which a step holds while it waits for its experts, so a round or another stage reading them does not wait for the step.
        std::mutex turns;
        std::array<const void*, 2> holder{};
        std::array<bool, 2> kept{};              // per scratch set, its holder keeps it past its stage until the next stage has taken its rows (Model::keep_scratch)
        std::condition_variable turn;
        // A prefill's order on it, oldest chunk first (Model::run_chunks): the turns given out, those taken and given back, and the pass holding the current one.
        size_t queued = 0, turned = 0;
        const void* turn_holder = nullptr;
        std::vector<backend::BufferPtr> tables;  // the position tables, on a device that runs a mixer
    };

    // Consecutive layers whose mixer runs on one device, and every device a stage records work on, which it submits.
    struct Stage {
        size_t device;
        int first, end;
        std::vector<size_t> touches;
        size_t round = 0;   // the stages on its device before it; round 0 owns the device's storage in a pass
        size_t routed = 0, on_cpu = 0, stay = 0;   // its routed layers, those whose experts the CPU computes, and of these the ones it computes for a streamed prompt too (Model::count_picks)
    };

    Placement place_;
    Topology topology_;
    std::vector<std::unique_ptr<Device>> devices_;
    std::vector<Device*> storages_;              // the devices whose mixer layers keep KV
    size_t kv_layers_ = 0;                       // the model's layers that keep KV
    size_t kv_drafter_ = 0;                      // K and V bytes per position over the drafter's KV layers, in their shape (draft_kv_shape)
    std::vector<bool> appends_;                  // each layer: whether it fills its device's replica of its source (Step::appends)
    size_t kv_aux_ = 0;                          // auxiliary bytes per position over those layers
    size_t state_layers_ = 0;                    // and those that keep a state slot
    bool entries_ = false;                       // some layer keeps entries
    size_t entries_headroom_ = 0;                // the fewest rows past a history every ring holds beyond what its rows read, where every layer keeping a slot keeps entries; 0 otherwise
    // Host-visible memory for copies of histories (Model::save_host), in slabs a released copy leaves per device for the next, since allocating and pinning host memory costs far more than copying into it.
    static constexpr size_t kHostSlab = size_t(64) << 20;
    std::vector<size_t> host_copy_bytes(size_t length, bool blocks, size_t first, bool state) const;
    void drain_recorded(const HostHistory& h, size_t submitted, size_t recorded) noexcept;
    template<class F> void hand_out(const Sequence& s, HostHistory& h, HostHistory& out, bool here, const F& copies);
    void copy_out(HostHistory& h, const std::vector<size_t>& fresh, std::vector<std::vector<int32_t>> ids, std::vector<uint32_t> tail, size_t tail_at, size_t slot, bool state,
                  const Defer& defer, bool beside = false);
    void free_slabs(std::vector<std::vector<backend::BufferPtr>> slabs, const Defer& defer);
    template <class Lost> static void hand_over(std::vector<StageItem> parts, const Defer& defer, const Lost& lost);
    template <class Pending> static void part_lost(Pending& p, bool read = false);
    void copy_in(HostHistory& h, Sequence& s, std::vector<std::vector<int32_t>> ids, size_t slot, const Defer& defer);
    void read_tail(const HostHistory& h, size_t slot);
    void settled_whole(const HostHistory& h);
    std::optional<size_t> host_available() const { return options_.host_memory ? options_.host_memory() : core::host_memory_available(); }
    size_t tier_reserve_ = 0;                                   // what the host's expert tier leaves free, fixed then too
    size_t host_reserve_ = 0;                                   // host memory the pool's fresh slabs leave free, fixed as the model is made
    // Growth nothing waits for keeps twice the reserve, so slabs given back at the reserve are not taken again while the host stays that short.
    static constexpr size_t kHostOptional = 2;
    std::vector<std::vector<backend::BufferPtr>> host_slabs_;   // per device, the idle slabs, each vector's capacity reserved for every slab of its device so a release does not allocate
    size_t host_allocated_ = 0;                                 // the slabs alive on every device, idle, in a copy or still to be made by a stage's thread
    std::atomic<size_t> host_made_{0};                          // of them, those made, which the ring's reader reads for the experts' tier (tier_room)
    SlotPool slots_;
    size_t token_width_ = 0, token_stage_ = SIZE_MAX;
    std::atomic<size_t> lookups_kept_{0}, lookups_restarted_{0}, lookups_late_{0};   // Model::lookup_reads
    uint32_t token_padding_ = 0;
    std::vector<uint32_t> token_tails_, marked_tokens_; // host IDs indexed by the existing state slot and mark buffer IDs
    std::vector<Stage> stages_;
    bool pipelined_ = false;                     // a prompt's chunks flow through the stages together (prefill)
    bool one_whole_ = false;                     // one stage inside which nothing crosses devices
    bool chunked_ = false;                       // the split's crossings are stage boundaries a Handoff orders
    // Whether a pass of more rows than a handoff buffer holds crosses a stage boundary a buffer at a time (take_chunks): on such a split, where passes hold rows.
    bool chunked() const { return chunked_ && held_rows() > 0; }
    bool partial_cache_ = false;                 // some cached layer holds fewer device slots than experts
    mutable std::mutex periods_m_;               // guards periods_ between the scheduler's slicing, prefill and ServiceRecord's thread
    SlicePeriods periods_;                       // the pipelined prefill's measured slice times, which Model::prefill and server::Scheduler share
    size_t prefill_slices_ = 0;                  // the slices the last prefill ran
    StageClock clock_;   // the stages' recording times, pacing waits and trace
    std::atomic<bool> cut_said_{false};   // whether a cut pass has said so on stderr (cut_record), once a model
    int ubatch_ = kDefaultUbatch;
    ModelOptions options_;
    std::shared_ptr<const Architecture> arch_;
    ModelPlan plan_;
    std::vector<Weight> pass_;                  // the pass's roles by role id, on the embedding's and the head's devices
    std::vector<std::vector<Weight>> home_;     // per layer, its roles by role id, each on the device of its part
    // A tensor group's other members' rows (Placement::width): per member past the first, the pass's and per layer the layer's, each weight that member's shard, and the packed copies of the shards the model adopted without a hook, which it keeps.
    size_t width_ = 1;
    std::vector<std::vector<Weight>> member_pass_, member_drafter_;
    std::vector<std::vector<std::vector<Weight>>> member_home_;
    std::vector<std::vector<uint8_t>> packed_;
    // A routed layer run beside its mixer for a long prompt (Placement::stream_from): the device it runs on, or -1, and home_'s row with its copy roles adopted on that device and its window roles in that device's windows.
    std::vector<int> stream_device_;
    std::string stream_note_;
    std::vector<std::vector<Weight>> stream_;
    std::vector<std::vector<backend::BufferPtr>> windows_;   // per device, a buffer per window role in role order, sized to the largest streamed layer's
    // A streamed layer's device expert cache (Placement::expert_slots): its row with slot stacks for the window roles, the buffers it holds and the backend's view; an empty row where it has none.
    struct ExpertCache {
        std::vector<Weight> row;
        std::vector<backend::BufferPtr> keep;
        size_t tensor[3]{};                                         // the tensor of each slot stack
        backend::ExpertSlots slots{};
        size_t pool = 0;                                            // its pool's number among the model's, which the tier keys a slot's owner by
        backend::BufferPtr ahead;                                   // the slots' forecast rows (ExpertSlots::ahead)
        std::unique_ptr<RouteAhead> head;                           // the layer's route head (--route-head)
        backend::BufferPtr again;                                   // the record of a second run's picks at the layer (MoeStep::again)
        std::unique_ptr<backend::ExpertNet> net;                    // the layer's end net (ExpertSlots::net)
        std::vector<backend::ExpertAhead> next;                     // the coming layers the layer's device guesses for (ExpertSlots::next)
        std::shared_ptr<std::array<backend::ExpertSlots::RingCounts, 2>> counts;   // the ring reader's counts by kind of pass, made with the slots
        std::array<uint64_t, 6> pulls_read{};                       // the counts' in_frame, no_frame, late, unpinned, no_place and landed at the last kernel record (take_kernel_paths)
        bool whole = false;                                         // a slot for every expert, each in the slot of its number: no state, no ring
        bool filled = false;                                        // a whole layer's slots hold its experts (fill_homes)
    };
    std::vector<ExpertCache> caches_;
    bool end_net_ = false;                        // whether a layer has an end net
    std::atomic<uint64_t> net_without_{0};        // the prompts that ran without it, on the row requests share
    std::vector<uint32_t> net_turns_;             // RouteHeadEnd::turns
    std::unique_ptr<format::ReadQueue> reads_;    // the one queue of the reads of the model's files beside its passes, made with the tier and outliving it
    std::atomic<size_t> passes_host_pending_{0};    // Placement::passes_host from the tier's fill until reserve_passes has made them, which the tier's readers see
    size_t tier_others_ = 0;                        // the bytes of the tiered layers' experts without a home
    bool tier_warm_ = false;                        // the load has the tier's frames (warm_tier)
    std::atomic<uint64_t> tier_passes_{0};        // the passes numbered so far (Pass::tier_pass)
    std::unique_ptr<backend::ExpertTier> tier_;   // the host's tier of experts read from their files, which the rings' readers fill (make_tier)
    std::atomic<uint64_t> lend_calls_{0}, lend_ns_{0};  // the lend_layer calls that moved slots, and their host time
    std::vector<double> card_ms_[2];   // by phase, each device's busy time (time_cards), -1 for one that keeps none
    double phase_ms_[2] = {}, phase_lookup_ms_[2] = {};   // by phase, its wall time and the host's waits for lookup rows in it
    std::atomic<uint64_t> lookup_wait_us_{0};             // those waits since the last time_cards (finish_lookup)
    std::chrono::steady_clock::time_point phase_from_{};
    std::atomic<uint64_t> lost_returns_{0};  // the times a device refused slots a failed pass had lent (take_back)
    // Held pass `pass` opens cached layer `l` before its first step, or leaves it after its last, on `b`, the queue its steps run on (docs/src/backends-expert_tier.md, Open layers).
    // With `keep`, the pass's own close, the last pass there leaves the layer's most needed experts in the slots it keeps and the others in those it returns; a failed pass's return moves none, since its pulls may not have landed.
    void lend_layer(backend::Backend& b, size_t l, uint64_t pass, bool open, bool keep = false) {
        const ExpertCache& c = caches_[l];
        if (!tier_ || c.whole || c.row.empty() || !c.slots.tier) return;
        const size_t want = c.slots.n_expert - std::min(c.slots.n_expert, c.slots.usable());
        move_slots(b, l, pass, open, false, [&] { return tier_->lend_to(pass, c.slots.tier_layer, want, plan_.widths.routed); }, keep);
    }
    // Held pass `pass` takes the last `n` slots of cached layer `l`'s pool for its rows, or gives them back, on the queue `b`; whether they moved.
    // A slot leaves its layer behind every wave recorded before, so rows written after this lie over no expert a step still reads.
    bool lend_room(backend::Backend& b, size_t l, uint64_t pass, bool open, size_t n = 0) {
        const ExpertCache& c = caches_[l];
        return move_slots(b, l, pass, open, true, [&] { return tier_->lend_room(pass, c.slots.tier_layer, n, plan_.widths.routed); });
    }
    // Moves slots of cached layer `l`'s pool as the tier chooses them, by `lend` or as pass `pass` gives the layer's or, with `room`, the pool's room back; whether any moved.
    // One expert_lend behind their last consumers on that queue writes them, and every touched layer's view follows on the host.
    template <class Lend>
    bool move_slots(backend::Backend& b, size_t l, uint64_t pass, bool open, bool room, const Lend& lend, bool keep = false) {
        const ExpertCache& c = caches_[l];
        const auto t0 = std::chrono::steady_clock::now();
        const uint64_t serial = tier_->serial(c.slots.tier_layer);
        std::vector<backend::ExpertTier::Lend> moved = open ? lend() : tier_->give_back(pass, c.slots.tier_layer, room, keep);
        if (moved.empty()) return false;
        backend::ExpertLend d;
        struct Touched {
            size_t layer, view;
        };
        std::vector<Touched> touched;
        // From the tier's move on, anything that throws before the device records it takes the move back and puts each touched view back as it was, keeping the tier's lists the device's.
        try {
            const auto touch = [&](size_t o) { touched.push_back({o, caches_[o].slots.view}); };
            if (!room) touch(l);
            for (const backend::ExpertTier::Lend& m : moved) {
                d.slots.push_back(m.slot);
                for (size_t o = 0; o < caches_.size(); ++o)
                    if (caches_[o].slots.tier == c.slots.tier && caches_[o].pool == c.pool && caches_[o].slots.tier_layer == m.layer && !caches_[o].whole &&
                        std::none_of(touched.begin(), touched.end(), [o](const Touched& t) { return t.layer == o; })) touch(o);
            }
            for (const Touched& o : touched) {
                backend::ExpertSlots& t = caches_[o.layer].slots;
                std::vector<uint32_t> list = tier_->list(t.tier_layer);
                t.view = list.size();
                d.lists.push_back({t.tag, std::move(list)});
            }
            if (keep) d.need = tier_->needs(c.slots.tier_layer), d.serial = serial;
            b.expert_lend(c.slots, d);
        } catch (...) {
            if (open) tier_->undo_lend(pass, c.slots.tier_layer, room);
            else tier_->restore(pass, c.slots.tier_layer, std::move(moved), room);
            for (const Touched& o : touched) caches_[o.layer].slots.view = o.view;
            throw;
        }
        lend_calls_.fetch_add(1, std::memory_order_relaxed);
        lend_ns_.fetch_add(uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count()), std::memory_order_relaxed);
        return true;
    }
    // The experts layer `l`'s partial cache holds from the load, by slot; empty where it names none.
    std::vector<uint32_t> homes_of(size_t l) const {
        const ExpertCache& c = caches_[l];
        if (c.row.empty() || c.whole || l >= place_.homes.size()) return {};
        std::vector<uint32_t> homes(place_.homes[l].begin(), place_.homes[l].begin() + (ptrdiff_t)std::min<size_t>(place_.homes[l].size(), c.slots.usable()));
        std::vector<char> named(c.slots.n_expert, 0);
        for (const uint32_t e : homes) {
            if (e >= c.slots.n_expert || named[e]) throw std::runtime_error("expert homes: layer " + std::to_string(l) + " names an expert twice or one it has not");
            named[e] = 1;
        }
        return homes;
    }
    // Layer `l`'s state words as fill_homes writes them, from its state to its pool's end: each home named in its slot, the clock, ages, counts and flags 0.
    std::vector<uint32_t> home_words(size_t l) const {
        const backend::ExpertSlots& c = caches_[l].slots;
        const std::vector<uint32_t> homes = homes_of(l);
        std::vector<uint32_t> words = c.fresh();
        for (size_t s = 0; s < homes.size(); ++s) {
            words[1 + homes[s]] = uint32_t(c.home(s)) + 1;
            words[c.owner_at() + c.home(s)] = c.tag << 16 | (homes[s] + 1);
        }
        return words;
    }
    // Writes of layer `l`'s state `words` (home_words), with nothing in flight, its own and its own slots' owners and ages, which leaves its pool's other layers as they are.
    void write_state(size_t l, const std::vector<uint32_t>& words) {
        const backend::ExpertSlots& c = caches_[l].slots;
        backend::Backend& b = *devices_[(size_t)stream_device_[l]]->b;
        const size_t at = c.state.offset;
        b.write(*c.state.buffer, at * sizeof(uint32_t), words.data(), c.picks_at() * sizeof(uint32_t));
        // The owners and the ages lie one after the other, the layer's own among its pool's, so they are read, changed and written as one range.
        const size_t from = c.owner_at();
        std::vector<uint32_t> pool(2 * c.slots);
        b.read(*c.state.buffer, (at + from) * sizeof(uint32_t), pool.data(), pool.size() * sizeof(uint32_t));
        for (size_t h = 0; h < c.usable(); ++h)
            for (const size_t w : {c.home(h), c.slots + c.home(h)}) pool[w] = words[from + w];
        b.write(*c.state.buffer, (at + from) * sizeof(uint32_t), pool.data(), pool.size() * sizeof(uint32_t));
    }
    Experts experts_;   // the placement's part of experts(), fixed at the load
    // Rows of extent 1 are generated tokens' (BatchEntry::extent) and every other a prompt's; a pass with any of a prompt's is a prompt's.
    static constexpr size_t kPromptRows = 0, kDecodeRows = 1;
    // What the passes did with the experts beside the slots' own counts: picks by kind of row and where they ran, the experts and bytes whole layers streamed, and the CPU's time on host layers.
    struct ExpertWork {
        std::atomic<uint64_t> on_device[2]{}, on_cpu[2]{}, streamed{0}, streamed_bytes{0}, cpu_ns{0};
    };
    ExpertWork expert_work_;
    std::vector<Weight> drafter_;                // an embedded drafter's roles by role id, each on its device (drafter_device)
    size_t drafter_kv_ = 0;                      // its first KV layer in the head's device's storage (ModelPlan::draft_kv_layers)
    std::vector<size_t> drafter_state_;          // per group's first device, its state layer in that device's storage, SIZE_MAX where it holds none
    std::vector<size_t> draft_devices_;          // the devices its stages run on in stage order, each once, the head's where they run with it
    bool draft_apart_ = false;                   // some stage runs on a device other than the head's
    bool carry_undo_ = false;                    // an unpaired carried row beside entries layers on the head's device: a mark writes in place and a failed pass puts the row back (docs/src/model-history.md, mark)
    DeviceFaults faults_;
    size_t stage_devices_ = 0;                   // the devices stages record on, fewer than the stages where a device runs several
    // The last draft's ids per member of the head's group, the last picks first, host visible, and each member's logits of its own vocabulary rows for every row of every step, on its device.
    std::vector<backend::BufferPtr> draft_ids_, draft_logits_;
    const Chain* verifying_ = nullptr;   // the chain whose ids a drafted entry reads, within draft_verify
    void read_chain(Chain& c);
    size_t draft_id_rows_ = 0, draft_rows_ = 0;   // the ids and the logits rows they hold
    mutable std::vector<float> draft_row_;        // the draft row draft_logits read last, draft_read_, none after a draft
    mutable size_t draft_read_ = SIZE_MAX;
    std::vector<size_t> draft_order_, draft_k_;     // the last draft's sequences' places in its steps' rows and their chains' lengths, in the order they were asked for
    size_t draft_width_ = 0;                        // the last draft's sequences with a chain, the rows of its first step
    void draft_buffers(size_t seqs, size_t steps);
    std::vector<std::vector<float>> tables_;
    size_t positions_ = 0;
    Sequence seq_;
    ExecContext ctx_;
    ExecContext ahead_ctx_;          // step_ahead's two slots, reserved at its first call
    ExecContext again_ctx_;          // the second runs' (record_again): a row, one pass at a time, made with the slots' forecasts
    Pass again_;
    int again_last_ = -1;            // the last layer a second run comes to, -1 where the placement takes none
    const char* again_off_ = nullptr;   // why it takes none, null where it does
    static constexpr std::array<const char*, 4> kAgainSkips{"with every expert in memory", "beside other rows or passes", "fed on the device", "behind a mark or a kept state"};
    std::array<std::atomic<uint64_t>, kAgainSkips.size()> again_skipped_{};   // generated rows' passes without a second run, by reason
    uint64_t again_of_ = 0;          // the pass that has one, by its number under the tier, 0 for none in flight
    std::atomic<uint64_t> again_runs_{0}, again_us_{0}, again_without_{0};   // second runs begun, the host's time recording them, and lookup layers they ran without rows
    size_t ahead_ = SIZE_MAX;        // the slot of the pass recorded ahead, SIZE_MAX for none
    Ahead ahead_count_;

    // The weights member m of the group a part runs on reads: the pass's, and layer l's.
    const Weight* pass_row(size_t m) const { return m ? member_pass_[m - 1].data() : pass_.data(); }
    const Weight* home_row(size_t m, size_t l) const { return m ? member_home_[m - 1][l].data() : home_[l].data(); }
    // The members a draft runs over: the group's, or the first alone for a drafter that runs whole there.
    size_t draft_members() const { return drafts_whole(plan_) ? 1 : width_; }
    const Weight* drafter_row(size_t m) const { return m ? member_drafter_[m - 1].data() : drafter_.data(); }
    // The vocabulary rows member m computes of the drafter's head, the drafter's matrix of the vocabulary's rows (blocks::draft_head).
    size_t draft_head_rows(size_t m) const {
        for (const Role& role : plan_.drafter->roles)
            if (role.kind == RoleKind::matrix && role.out == plan_.vocab) return drafter_row(m)[role.id].nout;
        throw std::logic_error("inference: a drafter without a head");
    }
    // The vocabulary rows member m of the head's group computes, its share of the head's matrix.
    size_t head_rows(size_t m) const {
        for (const Role& role : plan_.pass)
            if (role.part == Part::head && role.kind == RoleKind::matrix) return pass_row(m)[role.id].nout;
        throw std::logic_error("inference: a plan without a head");
    }

    // Stage st of the embedded drafter's device (Placement::draft_device), the head's where they run with it.
    size_t draft_stage_device(size_t st) const { return place_.draft_device.empty() ? (size_t)place_.output_device : (size_t)place_.draft_device.at(st); }
    // A draft step's route: its stages' devices in order, then the head's at draft_route_size().
    size_t draft_route_size() const { return plan_.drafter->stages.size(); }
    size_t draft_route(size_t i) const { return i < draft_route_size() ? draft_stage_device(i) : (size_t)place_.output_device; }
    // The device that gathers stage 0's rows from the pass's embedding table: stage 0's, but for a stage 0 apart from the head where the embedding's device holds the whole table, which gathers them for stage 0 (Model::draft_record).
    // The fit charges the same (split_layers), so a stage 0 between the embedding's device and the head's keeps no copy of the table.
    size_t draft_table_device() const {
        const size_t first = draft_stage_device(0);
        if (!plan_.draft_pairs.empty()) return (size_t)place_.output_device;   // a paired drafter's fusion reads the carried rows, which the head keeps
        return first != (size_t)place_.output_device && (width_ == 1 || !embedding_split(plan_)) ? (size_t)place_.embed_device : first;
    }
    // The device a drafter role runs on: a stage's on its stage's, the gather of the pass's embedding table on draft_table_device, and every other with the head.
    size_t drafter_device(const Role& role) const {
        const auto& stages = plan_.drafter->stages;
        for (size_t st = 0; st < stages.size(); ++st)
            if (role.id >= stages[st].first && role.id < stages[st].second) return draft_stage_device(st);
        if (!stages.empty() && role.kind == RoleKind::gather && role.tensor == embedding_role(plan_).tensor) return draft_table_device();
        return (size_t)place_.output_device;
    }
    // The device part `phase` of a draft step runs on (DraftStep): a stage's sublayers on its stage's, the head's part and the picks on the head's.
    size_t draft_part_device(size_t phase) const {
        return phase < plan_.draft_sums ? draft_stage_device(phase / (plan_.draft_sums / draft_route_size())) : (size_t)place_.output_device;
    }
    // While stages sit apart from the head or a device runs several stages, the recording locks of `n` devices from `first`, in device order: the threads that record on a device take turns there.
    // Taken after context_m_ where both are, around a span that records and submits, and held across no wait for another thread.
    bool locks_recording() const { return draft_apart_ || chunked() || stages_.size() > stage_devices_; }
    // Scratch set `set` of the `n` devices from `d` taken for `who` (a pass whose stage records in groups) until give_scratch, so another stage of those devices does not record into it meanwhile.
    // A prefill chunk's stage with a `turn` also waits for its turn on device d, so a device running several stages takes its oldest chunk first (Model::run_chunks).
    void take_scratch(const void* who, size_t set, size_t d, size_t n, size_t turn = SIZE_MAX) const {
        for (size_t m = d; m < d + n; ++m) {
            Device& dev = *devices_[m];
            if (dev.rounds < 2 && !chunked()) continue;
            const bool ordered = m == d && turn != SIZE_MAX;
            std::unique_lock<std::mutex> lk(dev.turns);
            dev.turn.wait(lk, [&] { return (!dev.holder[set] || dev.holder[set] == who) && (!ordered || dev.turned == turn); });
            dev.holder[set] = who;
            if (ordered) dev.turn_holder = who;
        }
    }
    // Every scratch set and turn `who` holds given back, or those on device `only`.
    void give_scratch(const void* who, size_t only = SIZE_MAX) const noexcept {
        for (size_t d = 0; d < devices_.size(); ++d) {
            const auto& dev = devices_[d];
            if ((dev->rounds < 2 && !chunked()) || (only != SIZE_MAX && only != d)) continue;
            {
                std::lock_guard<std::mutex> lk(dev->turns);
                for (size_t set = 0; set < dev->holder.size(); ++set)
                    if (dev->holder[set] == who) dev->holder[set] = nullptr, dev->kept[set] = false;
                if (dev->turn_holder == who) dev->turn_holder = nullptr, ++dev->turned;
            }
            dev->turn.notify_all();
        }
    }
    // `who` keeps scratch set `set` of device d past its stage, until its next stage has taken the rows (take_chunks).
    void keep_scratch(const void* who, size_t set, size_t d) const {
        Device& dev = *devices_[d];
        std::lock_guard<std::mutex> lk(dev.turns);
        if (dev.holder[set] != who) throw std::logic_error("inference: a pass keeps a scratch set it does not hold");
        dev.kept[set] = true;
    }
    // Whether another pass than `who` keeps scratch set `set` of stage s's device past its stage there (keep_scratch).
    bool set_kept(size_t set, size_t s, const void* who) const {
        Device& dev = *devices_[stages_.at(s).device];
        std::lock_guard<std::mutex> lk(dev.turns);
        return dev.kept[set] && dev.holder[set] != who;
    }
    // Pass p's place in device d's order for its next stage there, oldest chunk first.
    void queue_turn(Pass& p, size_t d) const {
        Device& dev = *devices_[d];
        if (dev.rounds < 2) return;
        std::lock_guard<std::mutex> lk(dev.turns);
        p.turn = dev.queued++;
    }
    class Recording {
    public:
        Recording(const Model& m, size_t first, size_t n) : m_(m), first_(first), n_(m.locks_recording() ? n : 0) {
            lock();
        }
        ~Recording() { unlock(); }
        void lock() const {
            for (size_t d = first_; d < first_ + n_; ++d) m_.devices_[d]->recording.lock();
        }
        void unlock() const {
            for (size_t d = first_ + n_; d-- > first_;) m_.devices_[d]->recording.unlock();
        }
        Recording(const Recording&) = delete;
        Recording& operator=(const Recording&) = delete;
    private:
        const Model& m_;
        size_t first_, n_;
    };
    // A stage item that records on device `d` takes its lock there (Recording); it records copies and frees in no scratch set, so it takes no set's turn.
    void locked(StageItem& item, size_t d) const {
        if (!locks_recording()) return;
        item.run = [this, d, run = std::move(item.run)] {
            Recording held(*this, d, 1);
            run();
        };
    }

    size_t device_of(Part part, size_t l) const {
        if (part == Part::embed) return (size_t)place_.embed_device;
        if (part == Part::head) return (size_t)place_.output_device;
        return (size_t)(part == Part::mixer ? place_.mixer_device[l] : place_.ffn_device[l]);
    }

    // Resolve every role of the plan to a Weight, in plan order: the pass's roles, then each layer's followed by a streamed layer's copies.
    // Each role reads the tensor plan_model set (a role without one is refused) and is put on its part's backend by the caller's hook when given, once per device for a tensor two roles take, as a tied head beside the embedding.
    void resolve_tensors(const ModelWeights& weights, const AdoptWeight& adopt) {
        const size_t n_devices = devices_.size();
        std::vector<backend::BufferPtr> taken(weights.tensors.size() * n_devices);
        // Each copy of part of a tensor made for a device, kept by tensor and device so roles of several layers that read the same part share one buffer, as take shares a whole tensor.
        struct Kept {
            shard::Held held;
            backend::BufferPtr data, scales;
            size_t scale_count = 0;
        };
        std::map<std::pair<size_t, size_t>, std::vector<Kept>> kept;
        // Each device's matrices offered for repacking, including expert pairs, and those accepted, for the load's repack line.
        std::map<size_t, std::pair<size_t, size_t>> repacked;
        struct RepackAsk {
            backend::WeightView op;
            size_t nin, nout, extra;
            backend::MatrixReader reader;
        };
        std::vector<std::vector<RepackAsk>> repack_asks(n_devices);
        // A failed later adoption must drain while this local cache still owns earlier scale uploads.
        struct Pending {
            Model& model;
            int exceptions = std::uncaught_exceptions();
            ~Pending() { if (std::uncaught_exceptions() > exceptions) model.retire(); }
        } pending{*this};
        auto take = [&](size_t tensor, size_t device) {
            backend::BufferPtr& buffer = taken[tensor * n_devices + device];
            if (!buffer) {
                const TensorView& t = weights.tensors[tensor];
                backend::Backend& b = *devices_[device]->b;
                buffer = adopt ? adopt(tensor, b, nullptr) : b.adopt(t.data, t.bytes);
            }
            return buffer;
        };
        auto resolve = [&](const Role& role, size_t device, size_t member = 0) -> Weight {
            if (!role.tensor) throw TensorIndex::missing(role.alias.empty() ? role.name : role.alias);
            const size_t i = *role.tensor;
            const TensorView& t = weights.tensors[i];
            if (!role_fits(role, t.shape, t.type)) throw std::runtime_error("inference: incompatible tensor layout " + t.name);
            Weight weight{t.type, {}, size_t(role.in), size_t(role.out), t.row_source};
            if (role.kind == RoleKind::source) {
                if (t.row_source || t.scale) throw std::runtime_error("inference: incompatible tensor layout " + t.name);
                return weight;
            }
            weight.scale_count = weight_scale_count(weights, i);
            weight.scale_shift = weight_scale_shift(weights, i);
            if (weight.scale_count) weight.scales = take(*t.scale, device + member);
            if (t.row_source) return weight;
            backend::Backend& b = *devices_[device + member]->b;
            // A member of a tensor group takes its shard of a split role, a buffer of its own even where another role reads the whole tensor there, as a tied head beside the embedding does.
            // A stack's run of rows reads its whole tensor through the projection's window.
            const bool stack_run = role.tensor_rows && role.kind == RoleKind::experts;
            if (stack_run) weight.first = size_t(role.first_row), weight.pitch = size_t(role.tensor_rows);
            if ((role.tensor_rows && !stack_run) || (width_ > 1 && role.shard.axis != Axis::none)) {
                // A member's copy of tensor `k`'s bytes that `h` holds: adopted by the hook, in place, or packed.
                const auto hold = [&](size_t k, const shard::Held& h) {
                    const TensorView& v = weights.tensors[k];
                    if (adopt) return adopt(k, b, &h);
                    if (h.parts.size() == 1 && h.parts[0].own.begin == h.parts[0].cover.begin && h.parts[0].own.count == h.parts[0].cover.count)
                        return b.adopt(v.data + h.parts[0].cover.begin * h.row, h.bytes);
                    packed_.emplace_back(h.bytes);
                    shard::pack(h, v.data, packed_.back().data());
                    return b.adopt(packed_.back().data(), packed_.back().size());
                };
                const shard::Held held = shard::held(role, t, width_, member);
                std::vector<Kept>& copies = kept[{i, device + member}];
                auto copy = std::find_if(copies.begin(), copies.end(), [&](const Kept& k) { return shard::same(k.held, held); });
                if (copy == copies.end()) {
                    Kept made{held, hold(i, held), weight.scales, weight.scale_count};
                    // An F8_E4M3 shard takes the part of its grid over the rows and inputs it holds (shard::grid).
                    if (weight.scale_count && t.type == quant::GGML_TYPE_F8_E4M3) {
                        const shard::Held grid = shard::grid(held, t, weight.scale_shift);
                        made.scales = hold(*t.scale, grid);
                        made.scale_count = grid.bytes / sizeof(float);
                    }
                    copy = copies.insert(copies.end(), std::move(made));
                }
                const size_t n = (size_t)shard::share(role, width_, member);
                // A run of rows whole on every member is split by rows as far as its widths go.
                const bool rows = role.shard.axis != Axis::columns;
                weight.data = copy->data;
                weight.scales = copy->scales;
                weight.scale_count = copy->scale_count;
                weight.nin = rows ? size_t(role.in) : n;
                weight.nout = rows ? n : size_t(role.out);
                // A member's copy of a stack's run holds its rows of each expert one after another.
                if (stack_run) weight.first = 0, weight.pitch = 0;
            } else {
                weight.data = take(i, device + member);
            }
            if (role.kind == RoleKind::matrix) b.prepare_matrix(weight.operand(), weight.nin, weight.nout);
            if (role.kind == RoleKind::matrix && role.repack) {
                const backend::WeightView op = weight.operand();
                const size_t raw = op.data.buffer ? b.allocation_bytes(op.data.buffer->size()) : 0;
                const size_t res = op.data.buffer ? b.resident_bytes(op.type, weight.nin, weight.nout, op.data.buffer->size(), true, role.reader) : 0;
                repack_asks[device + member].push_back({op, weight.nin, weight.nout, res > raw ? res - raw : 0, role.reader});
            }
            return weight;
        };
        // A resident layer and a single-stage drafter each own their expert stacks on one device.
        const auto offer_stacks = [&](const LayerPlan::ExpertStacks& pair, const std::vector<Weight>& row, size_t d) {
            if (!pair.picks || width_ != 1) return;
            const Weight& gate = row[pair.gate];
            const Weight& up = row[pair.up];
            if (!gate.data || !up.data || gate.pitch || up.pitch || gate.first || up.first ||
                gate.nin != up.nin || gate.nout != up.nout) return;
            auto& count = repacked[d];
            count.first += 2;
            if (devices_[d]->b->repack_experts(gate.operand(), up.operand(), gate.nin, gate.nout, pair.experts, pair.picks))
                count.second += 2;
            const Weight& down = row[pair.down];
            if (down.data && !down.first && !down.pitch && down.nin == gate.nout && down.nout == gate.nin) {
                ++count.first;
                count.second += devices_[d]->b->repack_experts(down.operand(), {}, down.nin, down.nout, pair.experts, pair.picks);
            }
        };
        pass_.assign(plan_.role_ids, Weight{});
        for (const Role& role : plan_.pass) pass_[role.id] = resolve(role, device_of(role.part, 0));
        if (plan_.drafter) {
            drafter_.assign(plan_.role_ids, Weight{});
            for (const Role& role : plan_.drafter->roles) drafter_[role.id] = resolve(role, drafter_device(role));
            if (plan_.drafter->stages.empty()) offer_stacks(plan_.drafter->expert_stacks, drafter_, (size_t)place_.output_device);
        }
        const size_t n_layer = plan_.layers.size();
        home_.assign(n_layer, {});
        stream_.assign(n_layer, {});
        for (size_t l = 0; l < n_layer; ++l) {
            const LayerPlan& layer = plan_.layers[l];
            std::vector<Weight>& row = home_[l];
            row.assign(plan_.role_ids, Weight{});
            for (const Role& role : layer.roles) row[role.id] = resolve(role, device_of(role.part, l));
            if (stream_device_[l] < 0) offer_stacks(layer.expert_stacks, row, device_of(Part::ffn, l));
            if (stream_device_[l] < 0) continue;
            const size_t a = (size_t)stream_device_[l];
            stream_[l] = row;
            for (const Role& role : layer.roles)
                if (role.stream == Stream::copy) stream_[l][role.id] = resolve(role, a);
        }
        // Each other member of a tensor group gets its own rows, in the same order.
        member_pass_.assign(width_ - 1, std::vector<Weight>(plan_.role_ids));
        member_home_.assign(width_ - 1, std::vector<std::vector<Weight>>(n_layer, std::vector<Weight>(plan_.role_ids)));
        member_drafter_.assign(plan_.drafter ? draft_members() - 1 : 0, std::vector<Weight>(plan_.role_ids));
        for (size_t m = 1; m < width_; ++m) {
            for (const Role& role : plan_.pass) member_pass_[m - 1][role.id] = resolve(role, device_of(role.part, 0), m);
            for (size_t k = 0; plan_.drafter && m < draft_members() && k < plan_.drafter->roles.size(); ++k)
                member_drafter_[m - 1][plan_.drafter->roles[k].id] = resolve(plan_.drafter->roles[k], drafter_device(plan_.drafter->roles[k]), m);
            for (size_t l = 0; l < n_layer; ++l)
                for (const Role& role : plan_.layers[l].roles) member_home_[m - 1][l][role.id] = resolve(role, device_of(role.part, l), m);
        }
        // A resident layer's stacks that a role offers alone, on each member of its group; a streamed layer's slots take other experts, so it offers none.
        const auto offer_alone = [&](const Role& role, const Weight& weight, size_t d) {
            if (role.kind != RoleKind::experts || !role.repack || !weight.data || weight.first || weight.pitch) return;
            ++repacked[d].first;
            repacked[d].second += devices_[d]->b->repack_experts(weight.operand(), {}, weight.nin, weight.nout, size_t(role.experts), 0);
        };
        for (size_t m = 0; m < width_; ++m)
            for (size_t l = 0; l < n_layer; ++l)
                for (const Role& role : plan_.layers[l].roles)
                    if (stream_device_[l] < 0) offer_alone(role, (m ? member_home_[m - 1][l] : home_[l])[role.id], device_of(role.part, l) + m);
        for (size_t m = 0; plan_.drafter && m < draft_members(); ++m)
            for (const Role& role : plan_.drafter->roles) offer_alone(role, (m ? member_drafter_[m - 1] : drafter_)[role.id], (size_t)drafter_device(role) + m);
        for (size_t d = 0; d < n_devices; ++d) {
            auto& asks = repack_asks[d];
            std::stable_sort(asks.begin(), asks.end(), [](const RepackAsk& a, const RepackAsk& b) { return a.extra < b.extra; });
            for (const RepackAsk& a : asks) {
                std::pair<size_t, size_t>& n = repacked[d];
                ++n.first;
                n.second += devices_[d]->b->repack_matrix(a.op, a.nin, a.nout, a.reader);
            }
        }
        // The windows are allocated with the weights, so a pass never fails for want of one.
        std::vector<std::vector<size_t>> sizes(n_devices);
        for (size_t l = 0; l < n_layer; ++l) {
            if (stream_device_[l] < 0 || !place_.stream_from) continue;
            std::vector<size_t>& s = sizes[(size_t)stream_device_[l]];
            size_t k = 0;
            for (const Role& role : plan_.layers[l].roles) {
                if (role.stream != Stream::window) continue;
                if (k == s.size()) s.push_back(0);
                s[k] = std::max(s[k], home_[l][role.id].data->size());
                ++k;
            }
        }
        windows_.assign(n_devices, {});
        for (size_t d = 0; d < n_devices; ++d)
            for (size_t bytes : sizes[d]) windows_[d].push_back(devices_[d]->b->alloc(bytes));
        for (size_t l = 0; l < n_layer; ++l) {
            if (stream_device_[l] < 0 || !place_.stream_from) continue;
            size_t k = 0;
            for (const Role& role : plan_.layers[l].roles) {
                if (role.stream != Stream::window) continue;
                Weight& weight = stream_[l][role.id];
                const size_t device = size_t(stream_device_[l]);
                weight.data = windows_[device][k++];
                if (weight.scale_count) weight.scales = take(*weights.tensors[*role.tensor].scale, device);
            }
        }
        // The device expert caches (Placement::expert_slots): each streamed layer's window roles as slot stacks on its mixer's device, whose ring copies misses from the host stacks.
        // The partial layers of a device with one expert count and stride each share a pool: one slot buffer a stack and one state buffer, the layers' states in layer order, then the pool's owner and age words (ExpertSlots).
        caches_ = std::vector<ExpertCache>(n_layer);
        partial_cache_ = false;
        std::vector<std::vector<size_t>> pools;   // the partial layers of each pool, in layer order (backend::pool_layers)
        std::vector<std::vector<backend::PoolLayer>> partial(devices_.size());
        std::vector<std::array<size_t, 3>> stack_role(n_layer);   // by layer, the role of each slot stack
        for (size_t l = 0; l < n_layer && l < place_.expert_slots.size(); ++l) {
            if (stream_device_[l] < 0 || !place_.expert_slots[l]) continue;
            ExpertCache& c = caches_[l];
            const size_t slots = place_.expert_slots[l];
            c.row = stream_[l];
            size_t k = 0, n_expert = 0;
            for (const Role& role : plan_.layers[l].roles) {
                if (role.stream != Stream::window) continue;
                const Weight& host = home_[l][role.id];
                if (k == 3 || role.kind != RoleKind::experts || host.scale_count)
                    throw std::runtime_error("--expert-cache: layer " + std::to_string(l) + " has a stack the cache does not hold");
                n_expert = role.experts;
                const size_t stride = host.data->size() / n_expert;
                if (host.data->size() % n_expert || !host.data->host_ptr())
                    throw std::runtime_error("--expert-cache: layer " + std::to_string(l) + " has a stack the host does not hold whole experts of");
                c.tensor[k] = *role.tensor;
                stack_role[l][k] = role.id;
                c.slots.stack[k] = {nullptr, (const uint8_t*)host.data->host_ptr(), stride, host.data->file(), host.data->file_offset(), {}};
                ++k;
            }
            if (k != 3) throw std::runtime_error("--expert-cache: layer " + std::to_string(l) + " has not three expert stacks");
            c.slots.n_expert = n_expert;
            // A layer with a slot for every expert has each in the slot of its number (fill_homes), so its steps run as a layer on the device.
            c.whole = slots >= n_expert;
            c.slots.slots = c.slots.view = slots;
            if (c.whole) {
                backend::Backend& b = *devices_[(size_t)stream_device_[l]]->b;
                for (size_t i = 0; i < 3; ++i) {
                    backend::BufferPtr dst = b.alloc(backend::size_mul(slots, c.slots.stack[i].stride));
                    c.slots.stack[i].dst = dst.get();
                    c.keep.push_back(dst);
                }
                continue;
            }
            partial_cache_ = true;
            partial[(size_t)stream_device_[l]].push_back({l, slots, n_expert, {c.slots.stack[0].stride, c.slots.stack[1].stride, c.slots.stack[2].stride}});
            c.counts = std::make_shared<std::array<backend::ExpertSlots::RingCounts, 2>>();
            c.slots.counts = c.counts->data();
            const size_t homes = l < place_.homes.size() ? std::min(place_.homes[l].size(), slots) : 0;
            c.slots.cover = l < place_.home_cover.size() && homes ? place_.home_cover[l] : double(slots) / double(n_expert);
        }
        for (size_t d = 0; d < devices_.size(); ++d) {
            const std::vector<std::vector<size_t>> own = backend::pool_layers(partial[d], devices_[d]->b->slot_stack_limit());
            static_cast<RoomPool&>(devices_[d]->room) = room_pool(partial[d], own, plan_.widths.routed);
            for (const std::vector<size_t>& pool : own) {
                pools.emplace_back();
                for (const size_t j : pool) pools.back().push_back(partial[d][j].layer);
            }
        }
        for (const std::vector<size_t>& pool : pools) {
            backend::Backend& b = *devices_[(size_t)stream_device_[pool[0]]]->b;
            size_t slots = 0;
            std::vector<size_t> counts;
            for (const size_t l : pool) counts.push_back(caches_[l].slots.view), slots += counts.back();
            std::vector<std::vector<uint32_t>> dealt = backend::deal_slots(counts, plan_.widths.routed);
            for (size_t j = 0; j < pool.size(); ++j) caches_[pool[j]].slots.dealt = std::move(dealt[j]), caches_[pool[j]].pool = size_t(&pool - pools.data());
            const size_t n_expert = caches_[pool[0]].slots.n_expert, layer = backend::ExpertSlots::layer_words(n_expert);
            backend::BufferPtr dst[3];
            for (size_t i = 0; i < 3; ++i) dst[i] = b.alloc(backend::size_mul(slots, caches_[pool[0]].slots.stack[i].stride));
            // Every slot starts empty, each layer's own listed; fill_homes gives the layers their homes once the host holds their bytes.
            backend::ExpertSlots first;
            first.slots = slots, first.n_expert = n_expert, first.pool_at = pool.size() * layer;
            std::vector<uint32_t> words(first.words(), 0);
            backend::BufferPtr state = b.alloc(words.size() * sizeof(uint32_t));
            for (size_t j = 0; j < pool.size(); ++j) {
                ExpertCache& c = caches_[pool[j]];
                c.slots.slots = slots;
                c.slots.tag = uint32_t(j);
                c.slots.pool_at = (pool.size() - j) * layer;
                c.slots.state = {state.get(), j * layer};
                c.slots.state_owner = state;
                const std::vector<uint32_t> fresh = c.slots.fresh();
                std::copy(fresh.begin(), fresh.begin() + (std::ptrdiff_t)layer, words.begin() + (std::ptrdiff_t)(j * layer));
                for (size_t i = 0; i < 3; ++i) {
                    c.slots.stack[i].dst = dst[i].get();
                    c.keep.push_back(dst[i]);
                }
                c.keep.push_back(state);
            }
            b.write(*state, 0, words.data(), words.size() * sizeof(uint32_t));
        }
        for (size_t l = 0; l < n_layer; ++l)
            for (size_t i = 0; i < 3 && !caches_[l].row.empty(); ++i) caches_[l].row[stack_role[l][i]].data = caches_[l].keep[i];
        if (place_.expert_tier) make_tier();
        for (const auto& [device, n] : repacked)
            if (n.second) core::note("device %zu: %zu of %zu marked matrices repacked in place", device, n.second, n.first);
    }

    // Device d lends its expert pool's last slots to held passes, as its placement counted by the same condition (lends_rows); a placement whose slots the model cannot lend is refused, since no memory was left for the rows.
    void settle_room(size_t d) {
        Room& r = devices_[d]->room;
        r.lends = held_rows() && lends_rows(plan_, r, held_rows(), place_.beside_rows, (size_t)ubatch_, step_rows(), r.slots && caches_[r.layer].slots.tier, stages_alone(place_, [&](size_t l) { return layer_cached(l); }));
        if (!r.lends) throw std::logic_error("inference: the placement keeps the rows of long prompts in expert slots of device " + std::to_string(d) + ", which the model cannot lend at a ubatch of " + std::to_string(ubatch_));
    }
    // Where `rows` rows of a held pass lie in the last slots of device d's expert pool; no slots where the device lends none or they do not fit.
    RowLayout row_layout(size_t d, size_t rows) const {
        const Room& r = devices_[d]->room;
        return r.lends ? lay_rows(plan_, rows, (size_t)ubatch_, r.stride, r.slots, r.lendable) : RowLayout{};
    }

    // The prompt rows a pass holds (Placement::held_rows) where some cached layer's slots hold fewer experts than it has, else 0.
    size_t held_rows() const { return partial_cache_ && width_ == 1 ? place_.held_rows : 0; }
    // The rows a held pass's feed-forward step takes: the placement's, or the ubatch where it names none.
    size_t step_rows() const { return std::max(place_.step_rows, (size_t)ubatch_); }

    [[noreturn]] static void refuse_op(size_t l, const OpUse& u) {
        throw std::runtime_error("inference: layer " + std::to_string(l) + "'s " + (u.part == Part::mixer ? "mixer" : "feed-forward part") +
                                 " needs " + backend::op_name(u.op) + ", which the backend of its device does not implement");
    }

    bool undone_by_length(const Sequence& s, size_t length, size_t rows) const noexcept;
    // The history a pass continues: the first stage's committed length, which a pipelined prompt's chunk commits first; outside a prompt every stage agrees.
    size_t history(const Sequence& s) const { return s.stage_length(0); }

    // Defined in model/history.hpp, the owner of a sequence's history (docs/SPECULATIVE.md, section 1).
    void settle(Sequence& s, const char* what);
    size_t rewind(Sequence& s, size_t length, const Defer* defer = nullptr) noexcept;
    bool rewind_by_length(Sequence& s, size_t length, size_t rows, const uint32_t* tail, bool carried) noexcept;
    size_t saved_at(const Device& d, const LayerPlan& lp, size_t buffer, size_t layer, size_t item) const;
    bool direct_save(const Pass& p, const LayerPlan& lp) const noexcept;
    void bind_saved(Step& s, ExecContext& ctx, const Pass& p, size_t dev, int l) const;
    void save(ExecContext& ctx, const Pass& p, size_t dev, int l);
    void save_h(ExecContext& ctx, const Pass& p);
    // Where a mark's room holds its rows' picks (ModelPlan::draft_picks), in words past the start of `saved_h`: after every mark's normed rows.
    size_t saved_picks() const { return options_.mark_slots * options_.mark_rows * plan_.residual; }
    void rerun(Sequence& s, size_t rows, const Defer& defer = {});
    // A rerun's inputs: the rows to run, the mark's position, the slot each stage reads at the mark, the live slot written and the mark's buffer of saved inputs.
    struct Rerun {
        size_t rows, pos;
        std::vector<size_t> from;
        size_t live, buffer;
    };
    bool reruns_on(size_t dev) const;
    size_t stage_of_device(size_t dev) const;
    void rerun_on(size_t dev, const Rerun& a);
    std::function<void(bool)> stage_wait_;
    // Work outside a pass on the stages' threads (a deferred rerun's parts, a drafter's chain) takes the model's context one at a time.
    // It is the last lock taken: no other is taken and no other thread waited for while it is held.
    std::mutex context_m_;
    void restore_mark(Sequence& s) noexcept;
    void drop_mark(Sequence& s) noexcept;

    // Defined in model/passes.hpp, the owner of a pass and its stages.
    void begin(ExecContext& ctx, Pass& p, const BatchEntry* entries, size_t n_entries, size_t logits_base = 0, bool continues = false);
    void at_stage(const Pass& p, size_t s) const;
    void run_stage(ExecContext& ctx, Pass& p, size_t s);
    void prepare_stage(ExecContext& ctx, Pass& p, size_t s);
    void record_stage(ExecContext& ctx, Pass& p, size_t s, size_t layers = 0, const Between* between = nullptr);
    void record_between(Pass& p, const Between& between);
    bool share_met(const Pass& p, double share, backend::Ticket ran, double queued_ms) const;
    std::vector<std::chrono::steady_clock::time_point> run_chunks(ExecContext& ctx, size_t chunks, const std::function<BatchEntry(size_t)>& chunk,
                                                                  std::vector<std::vector<double>>& stage_ms);
    void single_prepare(Pass& p, size_t s);
    void start_lookups(Pass& p, size_t rows);
    void prefetch_draft_seeds(const DraftAsk* asks, const std::vector<size_t>& order) const;
    void lookup_ids_into(size_t l, size_t rows, std::vector<uint32_t>& ids, const backend::StateView* views, size_t n_views, const uint32_t* tokens, const uint32_t* previous) const;
    const WeightRows* ahead_source(size_t l) const;
    bool reads_ahead() const;
    void prefetch_rows(size_t count, const backend::StateView* views, size_t n_views, const uint32_t* tokens, const uint32_t* previous) const;
    void start_lookup(ExecContext& ctx, Pass& p, size_t group, int l);
    void finish_lookup(ExecContext& ctx, const Pass& p, size_t group, size_t width, int l);
    const Role* split_lookup(size_t l) const;
    void group_lookup(ExecContext& ctx, Pass& p, size_t g, backend::Collective& sum, int l);
    void single_record(ExecContext& ctx, Pass& p, size_t s, size_t layers);
    const char* plan_again();
    bool repeats(const ExecContext& ctx, const Pass& p);
    void record_again(ExecContext& ctx, const Pass& p, size_t s);
    void group_prepare(Pass& p, size_t s);
    void group_record(ExecContext& ctx, Pass& p, size_t s, size_t layers);
    template <class Weights>
    void group_sum(ExecContext& ctx, size_t g, const std::vector<backend::Slice>& x, size_t rows, backend::RowRuns runs, const LayerPlan& of, const Weights& w, size_t set = 0, const Pass* p = nullptr,
                   int layer = -1, Part joins = Part::ffn, const backend::MixShape* next = nullptr);
    // The mix part `part` of a layer of these weights opens with on group g's members, none where their dtypes differ (Architecture::entry_mix).
    std::optional<backend::MixShape> entry_mix(size_t g, const Weight* w, uint8_t kind, Part part) const;
    // The fewest rows of a prompt pass a tensor group cuts in two parts (cut_row), measured on a 2x2 group (docs/STATUS.md, perf/ts-copy-queue).
    static constexpr size_t kCutRows = 128;
    // The most rows the smaller part of a routed model's cut may hold where the pass is recorded whole, since each part reads every expert it hits again (docs/TENSOR-SPLIT.md, section 4.3).
    static constexpr size_t kRoutedWholeRows = 384;
    size_t cut_row(ExecContext& ctx, const Pass& p) const;
    void cut_parts(ExecContext& ctx, const Pass& p, size_t g, const std::vector<size_t>& bases, std::vector<PassPart>& parts) const;
    static std::vector<FedRun> fed_runs(const Pass& p, size_t base, size_t rows);
    Step narrow(const Pass& p, Step s, PassPart& q, size_t m, int l) const;
    void cut_record(ExecContext& ctx, Pass& p, size_t s, size_t cut, int end);
    template <class Weights>
    void group_sum(ExecContext& ctx, const Pass& p, size_t g, const std::vector<backend::Slice>& x, size_t rows, backend::RowRuns runs, const LayerPlan& of, const Weights& w, int layer = -1,
                   Part joins = Part::ffn, const backend::MixShape* next = nullptr) {
        group_sum(ctx, g, x, rows, runs, of, w, p.scratch, &p, layer, joins, next);
    }
    void stage_submit(ExecContext& ctx, Pass& p, size_t s, size_t cur);
    void stage_commit(Pass& p, size_t s);
    void prepare_tokens(Pass& p, size_t s) const;
    void advance_tokens(uint32_t* dst, const uint32_t* previous, size_t history, const uint32_t* ids, size_t n) const noexcept;
    void place_part(PassPart& q, size_t m, const ExecContext::Scratch& sc, size_t rows) const;
    void open_room(ExecContext& ctx, const Pass& p, size_t d);
    void close_room(ExecContext& ctx, const Pass& p, size_t d);
    void draft_context(ExecContext& ctx, Pass& p, size_t s);
    void finish(ExecContext& ctx, const Pass& p);
    void end_lends(Pass& p) noexcept;
    void take_back(size_t d) noexcept;
    void roll_back(Pass& p, const size_t* ends = nullptr) noexcept;
    void ensure(ExecContext& ctx, size_t rows, size_t want, size_t buffers, size_t reply_rows = 0, size_t parts = 0, size_t steps = 0);
    bool argmax_buffers(ExecContext& ctx, size_t end);
    bool argmax_devices() const;
    const Pass& retired_pass(ExecContext& ctx, size_t slot, size_t i);
    void send(ExecContext& ctx, size_t set, size_t from, size_t handoff, size_t base, size_t rows, int before, const std::vector<ModelPlan::Carried>* slots = nullptr, size_t at = SIZE_MAX);
    void take_chunks(ExecContext& ctx, Pass& p, size_t s);
    std::pair<double, double> receive(ExecContext& ctx, size_t set, size_t from, size_t handoff, backend::Ticket sent, size_t to, size_t base, size_t rows, int before,
                                      const std::vector<ModelPlan::Carried>* slots = nullptr, size_t at = SIZE_MAX);
    // The slots a crossing carries: `slots` where given, else the residual and the pass's carried slots (ModelPlan::carried).
    size_t crossed(const std::vector<ModelPlan::Carried>* slots) const { return slots ? slots->size() : plan_.carried.size() + 1; }
    ModelPlan::Carried crossed(const std::vector<ModelPlan::Carried>* slots, size_t i) const {
        return slots ? (*slots)[i] : i ? plan_.carried[i - 1] : ModelPlan::Carried{0, 0};
    }
    // With a drafter's stages apart, what its crossings carry: a draft step's rows (the residual and ModelPlan::draft_carried), its input ids, and a context call's rows.
    std::vector<ModelPlan::Carried> draft_step_slots_, draft_id_slots_, draft_rows_slots_;
    void cross(ExecContext& ctx, size_t set, size_t from, size_t to, size_t base, size_t rows, int before);
    void send(ExecContext& ctx, const Pass& p, size_t from, size_t handoff, size_t base, size_t rows, int before, const std::vector<ModelPlan::Carried>* slots = nullptr) {
        send(ctx, p.scratch, from, handoff, base, rows, before, slots);
    }
    std::pair<double, double> receive(ExecContext& ctx, const Pass& p, size_t from, size_t handoff, backend::Ticket sent, size_t to, size_t base, size_t rows, int before,
                                      const std::vector<ModelPlan::Carried>* slots = nullptr) {
        return receive(ctx, p.scratch, from, handoff, sent, to, base, rows, before, slots);
    }
    void cross(ExecContext& ctx, const Pass& p, size_t from, size_t to, size_t base, size_t rows, int before) { cross(ctx, p.scratch, from, to, base, rows, before); }
    // The handoff buffer stage s's crossing out leaves device `from` through: one per pass handoff and round of the device, so a device's stages never share one.
    size_t handoff_buffer(const ExecContext& ctx, const Pass& p, size_t s, size_t from) const {
        const Stage& st = stages_[s];
        if (p.wide) return ctx.handoff[from].size() - 1;
        return p.handoff * std::max<size_t>(1, devices_[from]->rounds) + (from == st.device ? st.round : 0);
    }
    // The rows handoff buffer `handoff` of device `from` holds, which are its regions' stride.
    static size_t buffer_rows(const ExecContext& ctx, size_t from, size_t handoff) { return ctx.wide_rows && handoff + 1 == ctx.handoff[from].size() ? ctx.wide_rows : ctx.handoff_rows; }
    bool take_wide(ExecContext& ctx, Pass& p, size_t from) const;
    static void give_wide(Pass& p) noexcept {
        if (p.wide) p.wide->store(false, std::memory_order_release);
        p.wide = nullptr;
    }
    std::vector<size_t> readers(size_t from) const;
    bool served(size_t from, size_t to) const;
    void ffn_split(ExecContext& ctx, const Pass& p, size_t dev, int l);
    // A part in scratch set `set` (Pass::scratch), the context's where no pass runs it: a saved history's rerun and the drafters' chain.
    Step part(ExecContext& ctx, size_t dev, const Weight* w, uint8_t kind, size_t base, size_t rows, backend::RowRuns runs, int layer = -1, size_t set = 0) const;
    Step part(ExecContext& ctx, const Pass& p, size_t dev, const Weight* w, uint8_t kind, size_t base, size_t rows, backend::RowRuns runs, int layer = -1) const {
        Step s = part(ctx, dev, w, kind, base, rows, runs, layer, p.scratch);
        if (!p.image_marks.empty()) s.image_marks = p.image_marks.data() + base;
        return s;
    }
    Step mixer_part(ExecContext& ctx, const Pass& p, size_t dev, int l) const;
    void state_views(Step& s, const Pass& p, size_t dev, int l) const;
    void stream_rows(const Step& s) const;
    void positions(const Sequence& s, size_t first, size_t n, bool streams, uint32_t* out) const;
    void group_positions(const Sequence& s, size_t first, size_t n, size_t c, size_t skip, std::vector<uint32_t>& out) const;
    std::vector<Sequence::Media> carried(const Sequence& s, size_t length) const;
    void drop_media(Sequence& s, size_t length, const Defer* defer = nullptr) noexcept;
    void release_media(Sequence& s);
    // Images' device rows dropped once read, each with the device and the submission that last read it, freed once that submission has retired.
    struct Retiring {
        size_t device;
        backend::Ticket ticket;
        backend::BufferPtr rows;
    };
    std::vector<Retiring> retiring_;
    void write_media(ExecContext& ctx, const Pass& p, size_t dev);
    void group_embed(ExecContext& ctx, Pass& p, size_t g, backend::Collective& sum, const std::vector<backend::Slice>& x);

    // Whether `pos` is whole blocks in every KV storage, as a fork and a checkpoint need.
    bool whole_blocks(size_t pos) const {
        for (const Device* d : storages_)
            if (pos % d->b->kv_layout().block_tokens) return false;
        return true;
    }

    // The pass in a reserved context's slot, which must be in flight.
    static Pass& in_flight(ExecContext& ctx, size_t slot) {
        if (slot >= ctx.slots || !ctx.passes[slot].in_flight) throw std::logic_error("inference: no pass in flight in that slot");
        return ctx.passes[slot];
    }

    // A slot's pass leaves flight, and its sequences with it.
    static void release(Pass& p) noexcept {
        for (const BatchEntry& en : p.entries) --en.seq->flights_;
        p.in_flight = false;
    }

    // Handoff buffers on each device a crossing leaves (Device::sends) for `slots` passes in flight, by the rule the fit counts them with.
    size_t handoffs(size_t slots) const { return handoff_buffers(slots, pipelined_); }

    // The CPU prefill scope is per backend, so a prompt enters one on every device it runs on, nested.
    // A device backend's scope is the default and just runs the body.
    void scoped(size_t d, const std::function<void()>& work) {
        while (d < devices_.size() && !devices_[d]->used) ++d;
        if (d >= devices_.size()) { work(); return; }
        devices_[d]->b->run_prefill([&] { scoped(d + 1, work); });
    }

    static backend::Slice slot(const ExecContext& ctx, size_t device, size_t i) {
        return ctx.scratch[device].at[i];
    }
    // A pass's scratch on a device, the set it chose (Pass::scratch), through which every part, crossing, save and lookup of the pass reads and writes.
    static ExecContext::Scratch& scratch(ExecContext& ctx, size_t set, size_t device) { return (set ? ctx.replies : ctx.scratch)[device]; }
    static ExecContext::Scratch& scratch(ExecContext& ctx, const Pass& p, size_t device) { return scratch(ctx, p.scratch, device); }
    static backend::Slice slot(const ExecContext& ctx, size_t set, size_t device, size_t i) {
        return (set ? ctx.replies : ctx.scratch)[device].at[i];
    }
    // Calls fn(at, row, off, n) for each run of a set's rows [base, base + rows) in one place: its slots, the run's first row there, that row's distance from `base` and the run's rows.
    template <class F>
    static void row_runs(const ExecContext::Scratch& sc, size_t base, size_t rows, const F& fn) {
        if (sc.pieces.empty()) return fn(sc.at.data(), base, size_t(0), rows);
        for (const ExecContext::Scratch::Piece& q : sc.pieces) {
            const size_t from = std::max(base, q.base), to = std::min(base + rows, q.base + q.rows);
            if (from < to) fn(q.at.data(), from - q.base, from - base, to - from);
        }
    }
    static backend::Slice slot(const ExecContext& ctx, const Pass& p, size_t device, size_t i) { return slot(ctx, p.scratch, device, i); }

    static std::vector<float> row(ExecContext& ctx, size_t i) {
        const float* p = ctx.logits(i);
        return std::vector<float>(p, p + ctx.width);
    }

    // Whether layer l counts as its mixer's device's, so a split pipelines through it: its expert cache holds every expert, or the load filled its slots (Placement::homes).
    // Slots a caller left empty keep the host's place, since their misses read from the host in every pass; Placement::stream_from crosses too.
    bool layer_cached(size_t l) const {
        if (place_.stream_from || stream_device_[l] < 0 || l >= place_.expert_slots.size() || !place_.expert_slots[l]) return false;
        if (l < place_.homes.size() && !place_.homes[l].empty()) return true;
        for (const Role& role : plan_.layers[l].roles)
            if (role.stream == Stream::window && role.kind == RoleKind::experts) return place_.expert_slots[l] >= (size_t)role.experts;
        return false;
    }
    // Whether rows of this extent take a streamed layer on the device (Placement::stream_from): a prompt long enough, two tokens at the least, never a generated token.
    bool streams(size_t extent) const { return place_.stream_from && extent >= place_.stream_tokens(); }
    bool streams(const Pass& p, size_t e) const { return streams(p.runs[e].extent); }

    // A block returns to the pool only once the backend has retired every submission that touched it (docs/KV-CACHE.md).
    // Construction failures, failed passes and model teardown drain every used device with sync(), including work behind no ticket; reset() waits on tickets instead.
    void retire() noexcept {
        for (auto& d : devices_) if (d->used) d->b->sync();
    }
    void release_holds() noexcept {
        for (auto& d : devices_)
            if (d->holding) {
                d->b->hold_between_submissions(false);
                d->holding = false;
            }
    }
};

} // namespace infer

#include "model/history.hpp"
#include "model/passes.hpp"
