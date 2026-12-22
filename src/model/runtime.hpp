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
    // By layer, the experts its slots hold from the load (expert_homes, model/place.hpp), most picked first by a routing profile, and the share of the profile's picks they hold, 0 without one.
    std::vector<std::vector<uint32_t>> homes;
    double home_picks = 0;
    // By layer, the share of the layer's own profile picks its homes hold; empty without a profile.
    std::vector<double> home_cover;
    std::string homes_file;   // that profile's file
    // Where those layers' other experts are read from their file: the host's tier keeps what it reads (plans_expert_tier), starting from each expert's share of its layer's profile picks, by layer.
    // It leaves tier_reserve bytes of what the host may still take and holds at most tier_limit bytes (--expert-host).
    bool expert_tier = false;
    std::vector<std::vector<double>> expert_share;
    size_t tier_reserve = 0, tier_limit = SIZE_MAX;
    // A tensor split (docs/TENSOR-SPLIT.md): each device named above is the first member of a group of `width` consecutive backends that run its roles together, each member its shard of every split role; 1 is one device a name.
    size_t width = 1;
    // Whether a handoff that orders by events (Handoff::by_events) serves crossings: one sequence alone takes them, and a server or a batched bench crosses through the host (docs/MULTI-DEVICE.md, Placement and balance).
    bool event_crossings = true;
};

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
    // Called before every layer's mixer with the residual entering it (StreamHook), which a pass then waits to read back; a tool's, never a run's, and on a tensor group the first member's.
    StreamHook streams;
};


// An image's rows in a history (docs/VISION.md, sections 4 and 5): its first row and its rows, the encoder's merged grid they fill row by row, its digest, and the encoder's rows, which a pass writes over their pad rows after the embedding.
// The rows, held until read and possibly only those from `from` on, and the digest, zero where no tier compares it, are what a fork, a host copy and the owner's giving it again are held to.
struct MediaRun {
    size_t first = 0, rows = 0;
    uint32_t grid_h = 0, grid_w = 0;
    std::array<uint8_t, 32> digest{};
    std::shared_ptr<const std::vector<float>> encoded;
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
    // The token-history tail after the last pass formed of it and the history that pass ends at, which a pass formed before the token stage commits that one predicts its preceding ids from (Model::start_lookups).
    std::vector<uint32_t> formed_tail_;
    size_t formed_ = SIZE_MAX;
    // Its images in history order, each with its rows uploaded to every embedding device that has read them (Model::add_media).
    struct Media {
        MediaRun run;
        std::vector<backend::BufferPtr> on;
    };
    std::vector<Media> media_;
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
    // Keep the state after the entry's last token as its sequence's checkpoint (Model::checkpoint), at a position of whole blocks in every storage; the pass takes a checkpoint slot for it.
    bool keep = false;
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
};

// What a pass's stages read as they are recorded: its entries, its rows and their positions, the rows the head reads, and each storage's cache views once its stage has reserved them.
// A context keeps one per pass it has in flight: one for a pass run whole, one per stage while a prompt's chunks flow through the stages together, one per slot of a context reserved for passes (Model::reserve_passes).
struct Pass {
    std::vector<BatchEntry> entries;
    std::vector<size_t> start;                         // per entry, the history the pass found, which a failed pass returns to
    size_t rows = 0, want = 0;
    bool long_runs = false;                            // some entry takes its streamed layers on the device
    size_t cut = 0;                                    // the row every group stage cuts the pass at, which stage 0 decides (Model::cut_row), else 0
    std::vector<uint32_t> ids, pos, pick;
    std::vector<FedRun> fed;                           // the rows whose ids an earlier pass's argmax gives on the device (BatchEntry::fed_slot), in runs
    bool argmax = false;                               // its logits rows stay on the output device and their ids come to the host (BatchEntry::argmax)
    std::vector<uint32_t> skips;                       // of an argmax pass, the id each wanting row's argmax passes over (BatchEntry::skip)
    bool image_rows = false;                           // some row is an image's, so each row holds the plan's three position streams (ModelPlan::image_streams)
    std::vector<uint32_t> image_marks;                 // under ModelPlan::text_position_images, per row 1 where it holds the image id, empty where no row does (Step::image_marks)
    std::vector<std::pair<size_t, size_t>> image_runs; // the runs of those rows, (first, count)
    std::vector<std::pair<std::pair<size_t, size_t>, std::vector<uint32_t>>> group_pos;   // where a history holds an image, per group size and first held position of a pooled layer, the positions of the groups each entry completes
    std::vector<uint32_t> previous_tokens;             // the token-history layer's preceding IDs, a fixed-width row per entry
    std::vector<std::vector<backend::KVView>> views;   // per storage, per entry
    std::vector<std::vector<backend::StateView>> states;   // per device, per entry, on a device whose layers keep a state
    std::vector<Checkpoint> kept;                      // per entry, the checkpoint a keep entry writes, its sequence's once the last stage commits it
    std::vector<backend::RowRun> runs, head_runs;      // the pass's rows and the head's, by entry
    size_t handoff = 0;                                // which of each device's handoff buffers its crossings use: a prompt chunk's parity, a reserved pass's slot
    size_t logits_base = 0;                            // the context's logits row its head writes first
    size_t at = 0;                                     // the device its residual left the last stage from
    backend::Ticket sent = 0;                          // the submission that copied it out, after the last stage the head's
    size_t sent_at = 0;                                // the device `sent` is on
    std::vector<backend::Ticket> before;               // per device, its last ticket before the last stage recorded, so busy_ms times that stage alone
    mutable double lookup_ms = 0, sum_ms = 0;          // the last stage recorded: the host's waits for its lookup rows and in its tensor-group sums
    double receive_ms = 0, write_ms = 0;               // the last stage recorded: the host's wait for the residual's sending submission and its write of the rows into this stage's device
    std::vector<backend::Ticket> sent_members;         // on a tensor split, after the last stage each member of the head's group's, whose copies of its logits rows the pass's logits wait for
    bool in_flight = false;                            // a slot's pass between begin_pass and end_pass or abort_pass
    std::vector<backend::Ticket> tickets;              // per device, its stage's submission there, which its histories take as their last
    bool carried = false;                              // whether the pass wrote its entries' carried rows (Model::draft_context)
    std::vector<backend::Ticket> draft_tickets;        // per device, a drafter's context rows' submission there, which the last stage's commit gives its histories
    size_t ran = 0;                                    // the stages run_pass_stage has recorded
    size_t scratch = 0;                                // the scratch set its parts run in: 0 the context's, 1 the replies' (ExecContext::replies), a replies' pass's so it records between another pass's groups
    bool open = false;                                 // a stage partly recorded, in layer groups (record_pass_stage)
    size_t turn = SIZE_MAX;                            // a prefill chunk's place in its stage's device's order (Model::run_chunks), SIZE_MAX for none
    int layer = 0;                                     // the next layer of that stage
    size_t cur = 0;                                    // the device its residual is on inside that stage
    std::vector<std::vector<backend::Ticket>> queued;  // per group of that stage still queued ahead on its devices, the tickets of its submissions, oldest first (pace_pass_stage)
    double group_ms = 0;                               // the device time of that stage's last group pace_pass_stage saw retire, 0 before one
    std::vector<std::pair<backend::Ticket, backend::Ticket>> spans;   // per group of the last stage recorded, the sent device's last ticket before it and its submission, which busy_ms prices the stage by, interleaved passes left out
    size_t committed = 0;                              // the stages stage_commit has committed, on every path a pass runs
    // Per layer with an external lookup, the rows read for the pass from its formation (Model::start_lookups): its own scratch, so passes in flight never share one, and the ids it asked for.
    struct Lookup {
        std::unique_ptr<WeightRows::Scratch> host;
        std::vector<uint32_t> ids;
        bool started = false;
    };
    std::vector<Lookup> lookups;
    size_t lookup_rows = 0;                            // the rows each lookup scratch holds
};

// One of the two parts a group's stage cuts a pass into (Model::cut_row): its rows from `base`, the runs of the entries they hold at those entries' extents, and per member its slots, the entries' views, lookup ids and token histories.
struct PassPart {
    size_t base = 0, rows = 0;
    std::vector<backend::RowRun> runs;
    std::vector<std::vector<size_t>> offsets;
    std::vector<std::vector<backend::KVView>> views;
    std::vector<std::vector<backend::StateView>> states;
    std::vector<PreparedLookup> lookup;
    std::vector<uint32_t> previous;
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
            pending = false;
        }
    }
    size_t n_logits = 0;
    size_t width = 0;
    backend::Ticket ticket = 0;
    backend::Backend* backend = nullptr;
    std::vector<std::pair<backend::Backend*, backend::Ticket>> member_waits;   // on a tensor split, the head group's other members' submissions the logits also wait for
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
        std::vector<size_t> offset;            // bytes, per slot of the plan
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
    std::vector<Pass> passes;
    size_t slots = 0, pass_rows = 0;           // what reserve_passes froze it for: its pass slots and the rows a pass may take; zero slots while it grows
    std::vector<backend::RowRun> part_runs;    // a streamed layer's group of entries, rebased
    std::vector<backend::Ticket> tickets;      // per device
    std::vector<backend::CSlice> carry;        // per entry, the row an embedded drafter's first context row reads (DraftRowsStep::carry)
    std::vector<backend::KVView> draft_views;       // per entry, a drafter's context views where they start past the history's first position (ModelPlan::draft_first)
    std::vector<backend::StateView> draft_states;   // per entry, a drafter's stage apart's views over its device's storage (Model::draft_context)
    // On a tensor split (Placement::width): per device, a group's collective on its first member, for the rows the arenas hold, and each member of the head's group its slice of the logits rows, which the first member gathers into logits_buf.
    std::vector<std::unique_ptr<backend::Collective>> collectives;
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
        struct Device { size_t index = 0, experts = 0, resident = 0, slots = 0, slots_bytes = 0; };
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
        host_reserve_ = core::host_reserve(host_available().value_or(0));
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
        pipelined_ = stages_.size() > 1 && place_.embed_device == (int)stages_.front().device &&
                     place_.output_device == (int)stages_.back().device;
        for (size_t s = 0; pipelined_ && s < stages_.size(); ++s) {
            for (int l = stages_[s].first; l < stages_[s].end; ++l)
                pipelined_ = pipelined_ && (layer_cached((size_t)l) || place_.ffn_device[(size_t)l] == (int)stages_[s].device);
        }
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
        expert_cache_report();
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
    std::vector<HomeStack> home_stacks() const {
        std::vector<HomeStack> stacks;
        for (size_t l = 0; l < caches_.size(); ++l) {
            const ExpertCache& c = caches_[l];
            const std::vector<uint32_t> homes = homes_of(l);
            if (c.row.empty() || (!c.whole && homes.empty())) continue;
            for (size_t i = 0; i < 3; ++i) {
                const size_t stride = c.slots.stack[i].stride;
                HomeStack h{c.tensor[i], c.slots.stack[i].host, devices_[(size_t)stream_device_[l]]->b.get(), c.keep[i], {}};
                if (c.whole) h.runs.push_back({0, c.slots.n_expert * stride, 0});
                for (size_t s = 0; s < homes.size(); ++s) h.runs.push_back({homes[s] * stride, stride, s * stride});
                std::sort(h.runs.begin(), h.runs.end(), [](const shard::Run& a, const shard::Run& b) { return a.from < b.from; });
                stacks.push_back(std::move(h));
            }
        }
        // The experts the tier keeps from the load (make_tier): each stack's bytes into its part of their frames.
        if (!tier_ || !tier_->counts().warmed) return stacks;
        for (size_t l = 0; l < caches_.size(); ++l) {
            const ExpertCache& c = caches_[l];
            if (!c.slots.tier) continue;
            backend::Backend* host = devices_[(size_t)place_.ffn_device[l]]->b.get();
            const backend::BufferPtr frames = host->wrap_host(tier_->data(), tier_->size());
            size_t off = 0;
            for (size_t i = 0; i < 3; ++i) {
                const size_t stride = c.slots.stack[i].stride;
                HomeStack k{c.tensor[i], c.slots.stack[i].host, host, frames, {}};
                for (uint32_t e = 0; e < c.slots.n_expert; ++e)
                    if (const uint8_t* f = tier_->holds(c.slots.tier_layer, e)) k.runs.push_back({e * stride, stride, size_t(f - tier_->data()) + off});
                off += stride;
                if (!k.runs.empty()) stacks.push_back(std::move(k));
            }
        }
        return stacks;
    }

    // The host's tier for the partial layers whose every stack is read from its file (Placement::expert_tier): a frame the widest expert, room for every such expert up to the tier's limit, the cards starting with their homes.
    // The load fills every expert without a home where the budget holds them all, and then the cards' own in the room left, else the routing profile's most picked up to the budget (home_stacks, ExpertTier::warm_ranked).
    void make_tier() {
        size_t frame = 0, frames = 0, others = 0;
        const auto tiered = [&](const ExpertCache& c) { return !c.row.empty() && !c.whole && c.slots.stack[0].file && c.slots.stack[1].file && c.slots.stack[2].file; };
        for (size_t l = 0; l < caches_.size(); ++l)
            if (tiered(caches_[l])) {
                const ExpertCache& c = caches_[l];
                frame = std::max(frame, c.slots.stack[0].stride + c.slots.stack[1].stride + c.slots.stack[2].stride), frames += c.slots.n_expert;
                others += c.slots.n_expert - homes_of(l).size();
            }
        if (!frames) return;
        frames = std::min(frames, place_.tier_limit / backend::ExpertTier::whole_pages(frame));
        tier_ = std::make_unique<backend::ExpertTier>(frame, frames, place_.tier_reserve, [] { return core::host_memory_available(); });
        for (size_t l = 0; l < caches_.size(); ++l) {
            ExpertCache& c = caches_[l];
            if (!tiered(c)) continue;
            const size_t stride[3] = {c.slots.stack[0].stride, c.slots.stack[1].stride, c.slots.stack[2].stride};
            c.slots.tier_layer = tier_->add_layer(c.slots.n_expert, c.slots.slots, stride, homes_of(l), l < place_.expert_share.size() ? place_.expert_share[l] : std::vector<double>{});
            c.slots.tier = tier_.get();
        }
        tier_->warm_ranked(backend::size_mul(others, backend::ExpertTier::whole_pages(frame)) <= tier_->counts().budget);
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
            c.slots.full = homes == c.slots.slots;
            const std::vector<uint32_t> words = home_words(l);
            devices_[(size_t)stream_device_[l]]->b->write(*c.keep.back(), 0, words.data(), words.size() * sizeof(uint32_t));
        }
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
        return e;
    }

    // Zeroes the counts experts(), pacing() and lookup_reads() give, which then count from here: a server forgets its start's warm-up (docs/SERVER.md, Warm-up).
    void forget_counts() {
        constexpr auto relaxed = std::memory_order_relaxed;
        for (size_t kind = 0; kind < 2; ++kind) expert_work_.on_device[kind].store(0, relaxed), expert_work_.on_cpu[kind].store(0, relaxed);
        for (auto* c : {&expert_work_.streamed, &expert_work_.streamed_bytes, &expert_work_.cpu_ns}) c->store(0, relaxed);
        for (ExpertCache& c : caches_)
            for (size_t kind = 0; c.counts && kind < c.counts->size(); ++kind) (*c.counts)[kind].clear();
        for (auto* c : {&lookups_kept_, &lookups_restarted_, &lookups_late_}) c->store(0, relaxed);
        clock_.forget();
    }

    // The device expert caches' counts since the load or forget_counts on stderr (Placement::expert_slots), a line a layer and one for all: picked experts a step found in slots, which the device counts, and experts its waves pulled.
    // Beside them the ring's counts (ExpertSlots::RingCounts): waves, the reader's wait and reads, then one-row steps' pulls, those the tier served and reads a step, and the lookup's steps.
    void expert_cache_report() noexcept {
        try {
            struct Sum {
                uint64_t hits = 0, misses = 0, waves = 0, wait = 0, read = 0, bytes = 0, steps = 0, pulled = 0, one_kept = 0, held = 0, look = 0, back = 0, kept = 0;
            } all;
            size_t slots = 0, whole = 0;
            const auto line = [](const std::string& what, size_t slots, const Sum& s, uint64_t steps) {
                core::note("expert cache%s: %zu slots, %llu picked experts in slots, %llu pulled, hit rate %.1f%%, %llu waves, %.1f ms waiting for waves, %.1f ms reading %.1f MiB, "
                             "%llu one-row steps, %.2f pulled a step, %.2f of them from the host, %.1f ms reading for them, %.3f ms a step, %llu steps the lookup found in slots, %llu it gave back, %llu pulled from the experts the host keeps",
                             what.c_str(), slots, (unsigned long long)s.hits, (unsigned long long)s.misses, s.hits + s.misses ? 100.0 * double(s.hits) / double(s.hits + s.misses) : 0.0,
                             (unsigned long long)s.waves, double(s.wait) * 1e-6, double(s.read) * 1e-6, double(s.bytes) / double(1 << 20), (unsigned long long)steps,
                             steps ? double(s.pulled) / double(steps) : 0.0, steps ? double(s.one_kept) / double(steps) : 0.0, double(s.held) * 1e-6, steps ? double(s.held) * 1e-6 / double(steps) : 0.0, (unsigned long long)s.look, (unsigned long long)s.back,
                             (unsigned long long)s.kept);
            };
            for (size_t l = 0; l < caches_.size(); ++l) {
                if (caches_[l].row.empty()) continue;
                if (caches_[l].whole) { ++whole; continue; }
                const backend::ExpertSlots& c = caches_[l].slots;
                uint32_t hits = 0;
                devices_[(size_t)stream_device_[l]]->b->read(*c.state.buffer, c.counts_at() * sizeof(uint32_t), &hits, sizeof(hits));
                Sum s;
                s.hits = hits;
                for (const backend::ExpertSlots::RingCounts& r : *caches_[l].counts) {
                    s.kept += r.kept.load(), s.misses += r.pulled.load(), s.waves += r.waves.load(), s.wait += r.wait_ns.load(), s.read += r.read_ns.load(), s.bytes += r.bytes.load();
                    s.steps += r.one_steps.load(), s.pulled += r.one_pulled.load(), s.one_kept += r.one_kept.load(), s.held += r.one_read_ns.load();
                    s.look += r.look_steps.load(), s.back += r.look_back.load();
                }
                if (s.hits + s.misses) line(" layer " + std::to_string(l), c.slots, s, s.steps);
                slots += c.slots;
                all.hits += s.hits, all.misses += s.misses, all.waves += s.waves, all.wait += s.wait, all.read += s.read, all.bytes += s.bytes;
                all.steps = std::max(all.steps, s.steps), all.pulled += s.pulled, all.one_kept += s.one_kept, all.held += s.held, all.look += s.look, all.back += s.back, all.kept += s.kept;
            }
            // For all layers a one-row step is a token: the most steps any layer took.
            if (all.hits + all.misses) line("", slots, all, all.steps);
            if (whole) core::note("expert cache: %zu layers whole in slots ran as layers on their device", whole);
            if (tier_) {
                const backend::ExpertTier::Counts t = tier_->counts();
                core::note("expert tier: %zu experts in %.2f GiB of host memory, a budget of %.2f GiB, %llu filled at the load, %llu pulls served from it, %llu kept as read, %llu read past it, %llu let go for another, %llu frames given back",
                           t.used, double(t.held * t.frame) / double(size_t(1) << 30), double(t.budget) / double(size_t(1) << 30), (unsigned long long)t.warmed, (unsigned long long)t.hits, (unsigned long long)t.fills,
                           (unsigned long long)t.passed, (unsigned long long)t.evicted, (unsigned long long)t.dropped);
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
    size_t prefill_batch() const { return (size_t)ubatch_; }
    // The host's count wherever it sits among the devices; a device backend reports 0.
    int threads_available() const {
        int n = 0;
        for (const auto& d : devices_) n = std::max(n, d->b->threads_available());
        return n;
    }
    // 0 keeps the default.
    // Sets how a prompt is chunked; storage follows the passes actually run.
    void set_ubatch(int n) { if (n > 0) ubatch_ = n; }

    int n_tokens() const { return (int)seq_.length(); }
    int context_length() const { return (int)plan_.context_length; }
    // The positions the tables cover, past which a pass is refused.
    size_t positions() const { return positions_; }
    const rope::Policy& rope_policy() const { return arch_->rope_policy(); }
    // The host bytes the lookup tables hold of their hot rows (WeightRows::store_bytes), each table once.
    size_t lookup_store_bytes() const {
        std::vector<const WeightRows*> seen;
        size_t bytes = 0;
        for (size_t l = 0; l < plan_.layers.size(); ++l) {
            if (!plan_.layers[l].lookup) continue;
            const WeightRows* source = home_[l][plan_.layers[l].lookup->role].row_source.get();
            if (!source || std::find(seen.begin(), seen.end(), source) != seen.end()) continue;
            seen.push_back(source);
            bytes = backend::size_add(bytes, source->store_bytes());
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
    // Whether some layer's routed experts stream to its mixer's device, which a pass reads again in every prompt slice it takes (docs/src/model-slicing.md).
    bool streams_experts() const { return std::any_of(stream_device_.begin(), stream_device_.end(), [](int d) { return d >= 0; }); }
    // The passes a server keeps in flight where none is asked for: one more than the stages' devices on a pipelined split, so a prompt's next chunk continues beside replies (docs/SERVER.md, The service rule), else one.
    // Where slots miss experts, passes in flight evict each other's, which only devices with near even layers win back (kCachedOverlap).
    size_t default_passes() const {
        if (!pipelined_) return 1;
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
        return paths;
    }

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
    void run_pass_stage(ExecContext& ctx, size_t slot, size_t s, const std::function<void()>& before_undo = {});
    void prepare_pass_stage(ExecContext& ctx, size_t slot, size_t s);
    bool record_pass_stage(ExecContext& ctx, size_t slot, size_t s, size_t layers = 0);
    void pace_pass_stage(ExecContext& ctx, size_t slot, double wait_ms);
    using Pacing = StageClock::Pacing;
    Pacing pacing() const { return clock_.pacing(); }
    // The host's own time recording a replies' stage s whole, without its waits for the residual, lookup rows and sums (pace_pass_stage, docs/SERVER.md, The service rule).
    double reply_host_ms(size_t s) const { return clock_.reply_ms(s); }
    bool pass_apart(ExecContext& ctx, size_t slot) const { return in_flight(ctx, slot).scratch != 0; }
    bool pass_interleaves(ExecContext& ctx, size_t slot) const;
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
    };
    LookupReads lookup_reads() const {
        return {lookups_kept_.load(std::memory_order_relaxed), lookups_restarted_.load(std::memory_order_relaxed), lookups_late_.load(std::memory_order_relaxed)};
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
    std::vector<size_t> abort_pass(ExecContext& ctx, size_t slot);

    // Defined in model/history.hpp, the owner of a sequence's history (docs/SPECULATIVE.md, section 1).
    void reset(Sequence& s);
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
                std::vector<uint32_t> owner(c.slots.slots);
                b.read(*c.keep.back(), c.slots.owner_at() * sizeof(uint32_t), owner.data(), owner.size() * sizeof(uint32_t));
                const backend::ExpertRing::Source source = backend::ExpertRing::source(c.slots, 0);
                std::vector<uint8_t> bytes;
                for (size_t s = 0; s < owner.size(); ++s) {
                    const uint32_t home = words[c.slots.owner_at() + s];
                    if (!home || owner[s] == home) continue;
                    for (int i = 0; i < 3; ++i) {
                        const size_t stride = c.slots.stack[i].stride;
                        bytes.resize(stride);
                        backend::ExpertRing::copy_expert(source, i, home - 1, 0, bytes.data(), stride);
                        b.write(*c.keep[(size_t)i], s * stride, bytes.data(), stride);
                    }
                }
                b.write(*c.keep.back(), 0, words.data(), words.size() * sizeof(uint32_t));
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
        grow_slabs(out, fresh, defer);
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
    size_t embedding_width() const { return plan_.embed_width ? plan_.embed_width : plan_.residual / plan_.embed_copies; }
    // The backend the embedding runs on, where an image is encoded.
    backend::Backend& embedding_backend() const { return *devices_[(size_t)place_.embed_device]->b; }

    // The entry points the CLI uses, in the one context owned here: on the one sequence owned here, or for a bench's batched decode on its own sequences.

    // Run one token through the model (prefill or continue).
    // Returns logits over the full vocabulary, read in place and valid until the next pass.
    const float* step(int token_id) {
        const uint32_t id = (uint32_t)token_id;
        const BatchEntry entry{&seq_, &id, 1, true};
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
        entry.extent = 1;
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
    // A `keep_at` inside the prompt keeps the state there as the sequence's checkpoint, the chunk before it cut to end there; `media` are the prompt's images, counted from its first token.
    std::vector<float> prefill(const std::vector<uint32_t>& ids, size_t keep_at = 0, const std::vector<MediaRun>& media = {}) { return prefill(seq_, ids, keep_at, media); }
    // The same on sequence `s`, in the model's own context, as a bench feeds each of its batched sequences its prompt.
    std::vector<float> prefill(Sequence& s, const std::vector<uint32_t>& ids, size_t keep_at = 0, const std::vector<MediaRun>& media = {}) {
        if (ids.empty()) throw std::runtime_error("inference: empty prompt");
        // The prompt is one transaction across its microbatches: a failure in any of them restores the history from before the call.
        const size_t start = s.length();
        auto work = [&] {
            for (MediaRun run : media) {
                run.first += start;
                add_media(s, std::move(run));
            }
            // Sized to the largest chunk this prompt will use, inside the scope, so a short prompt does not allocate scratch for a full ubatch.
            // Sized before any chunk runs, so nothing in flight loses its storage.
            ensure(ctx_, std::min((size_t)ubatch(), ids.size()), 1, handoffs(1));
            // Slices of at most the ubatch, on a pipelined split cut at each stage's own measured prices (SlicePeriods), one cut short to end at `keep_at`.
            // Where any cached layer holds fewer slots than experts, keep minimal full-ubatch slices so extra cuts do not re-pull evicted experts, still pipelining them across stages.
            const size_t cut = keep_at > start ? keep_at - start : 0;
            std::vector<double> finish;
            const auto parts = slice_cut(start, ids.size(), (size_t)ubatch(), cut, finish);
            const size_t chunks = parts.size();
            prefill_slices_ = chunks;
            auto chunk = [&](size_t c) {
                const size_t i = parts[c].first, n = parts[c].second;
                BatchEntry entry{&s, ids.data() + i, n, i + n == ids.size()};
                entry.extent = start + ids.size();
                entry.keep = cut && i + n == cut;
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
                entry.extent = ids.size();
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
                    d.slots += caches_[l].slots.slots;
                    for (const auto& stack : caches_[l].slots.stack) d.slots_bytes += stack.dst->size();
                }
            }
        e.devices.erase(std::remove_if(e.devices.begin(), e.devices.end(), [](const Experts::Device& d) { return !d.experts; }), e.devices.end());
        const bool homes = slots && !place_.home_cover.empty();
        if (homes) e.homes_file = place_.homes_file, e.home_picks = place_.home_picks;
        e.mode = homes ? Experts::Mode::homes : slots ? Experts::Mode::cache : e.host_layers ? Experts::Mode::host : Experts::Mode::device;
        return e;
    }

    // The kind of a pass whose pulls serve all its rows at once.
    static size_t pass_kind(const Pass& p) {
        return std::all_of(p.runs.begin(), p.runs.end(), [](const backend::RowRun& r) { return r.extent == 1; }) ? kDecodeRows : kPromptRows;
    }
    // Adds the picks of stage s, recorded, to expert_work_, by its rows' kinds and where each entry's ran, once a stage of a pass.
    void count_picks(const Pass& p, size_t s) {
        const auto& st = stages_[s];
        if (!st.routed) return;
        uint64_t device[2] = {}, cpu[2] = {};
        size_t base = 0;
        for (size_t e = 0; e < p.runs.size(); ++e) {
            const size_t rows = p.runs[e].end - base, kind = p.runs[e].extent == 1 ? kDecodeRows : kPromptRows;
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
        // Where it runs several stages, the pass whose stage holds each scratch set (Pass::scratch) from its first group to its last, under `recording`, and the wake of a stage waiting for its turn.
        std::array<const void*, 2> holder{};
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
    void copy_out(HostHistory& h, const std::vector<size_t>& fresh, std::vector<std::vector<int32_t>> ids, std::vector<uint32_t> tail, size_t tail_at, size_t slot, bool state,
                  const Defer& defer, bool beside = false);
    void free_slabs(std::vector<std::vector<backend::BufferPtr>> slabs, const Defer& defer);
    template <class Drop> static void hand_over(std::vector<StageItem> parts, const Defer& defer, const Drop& drop);
    void copy_in(HostHistory& h, Sequence& s, std::vector<std::vector<int32_t>> ids, size_t slot, const Defer& defer);
    void read_tail(const HostHistory& h, size_t slot);
    void settled_whole(const HostHistory& h);
    std::optional<size_t> host_available() const { return options_.host_memory ? options_.host_memory() : core::host_memory_available(); }
    size_t host_reserve_ = 0;                                   // host memory the pool's fresh slabs leave free, fixed as the model is made
    // Growth nothing waits for keeps twice the reserve, so slabs given back at the reserve are not taken again while the host stays that short.
    static constexpr size_t kHostOptional = 2;
    std::vector<std::vector<backend::BufferPtr>> host_slabs_;   // per device, the idle slabs, each vector's capacity reserved for every slab of its device so a release does not allocate
    std::vector<size_t> host_allocated_;                        // per device, its slabs alive, idle or in a copy
    SlotPool slots_;
    size_t token_width_ = 0, token_stage_ = SIZE_MAX;
    std::atomic<size_t> lookups_kept_{0}, lookups_restarted_{0}, lookups_late_{0};   // Model::lookup_reads
    uint32_t token_padding_ = 0;
    std::vector<uint32_t> token_tails_, marked_tokens_; // host IDs indexed by the existing state slot and mark buffer IDs
    std::vector<Stage> stages_;
    bool pipelined_ = false;                     // a prompt's chunks flow through the stages together (prefill)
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
        std::shared_ptr<std::array<backend::ExpertSlots::RingCounts, 2>> counts;   // the ring reader's counts by kind of pass, made with the slots
        bool whole = false;                                         // a slot for every expert, each in the slot of its number: no state, no ring
        bool filled = false;                                        // a whole layer's slots hold its experts (fill_homes)
    };
    std::vector<ExpertCache> caches_;
    std::unique_ptr<backend::ExpertTier> tier_;   // the host's tier of experts read from their files, which the rings' readers fill (make_tier)
    // The experts layer `l`'s partial cache holds from the load, by slot; empty where it names none.
    std::vector<uint32_t> homes_of(size_t l) const {
        const ExpertCache& c = caches_[l];
        if (c.row.empty() || c.whole || l >= place_.homes.size()) return {};
        std::vector<uint32_t> homes(place_.homes[l].begin(), place_.homes[l].begin() + (ptrdiff_t)std::min<size_t>(place_.homes[l].size(), c.slots.slots));
        std::vector<char> named(c.slots.n_expert, 0);
        for (const uint32_t e : homes) {
            if (e >= c.slots.n_expert || named[e]) throw std::runtime_error("expert homes: layer " + std::to_string(l) + " names an expert twice or one it has not");
            named[e] = 1;
        }
        return homes;
    }
    // Layer `l`'s state words as fill_homes writes them: each home named in its slot, the clock, ages, counts and flags 0.
    std::vector<uint32_t> home_words(size_t l) const {
        const backend::ExpertSlots& c = caches_[l].slots;
        const std::vector<uint32_t> homes = homes_of(l);
        std::vector<uint32_t> words(c.words(), 0);
        for (size_t s = 0; s < homes.size(); ++s) {
            words[1 + homes[s]] = (uint32_t)s + 1;
            words[c.owner_at() + s] = homes[s] + 1;
        }
        return words;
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
    bool locks_recording() const { return draft_apart_ || stages_.size() > stage_devices_; }
    // Scratch set `set` of the `n` devices from `d` taken for `who` (a pass whose stage records in groups) until give_turn, so another stage of those devices does not record into it meanwhile.
    // A prefill chunk's stage with a `turn` also waits for its turn on device d, so a device running several stages takes its oldest chunk first (Model::run_chunks).
    void take_turn(const void* who, size_t set, size_t d, size_t n, size_t turn = SIZE_MAX) const {
        for (size_t m = d; m < d + n; ++m) {
            Device& dev = *devices_[m];
            if (dev.rounds < 2) continue;
            const bool ordered = m == d && turn != SIZE_MAX;
            std::unique_lock<std::mutex> lk(dev.recording);
            dev.turn.wait(lk, [&] { return (!dev.holder[set] || dev.holder[set] == who) && (!ordered || dev.turned == turn); });
            dev.holder[set] = who;
            if (ordered) dev.turn_holder = who;
        }
    }
    void give_turn(const void* who) const noexcept {
        for (const auto& dev : devices_) {
            if (dev->rounds < 2) continue;
            {
                std::lock_guard<std::mutex> lk(dev->recording);
                for (const void*& h : dev->holder)
                    if (h == who) h = nullptr;
                if (dev->turn_holder == who) dev->turn_holder = nullptr, ++dev->turned;
            }
            dev->turn.notify_all();
        }
    }
    // Pass p's place in device d's order for its next stage there, oldest chunk first.
    void queue_turn(Pass& p, size_t d) const {
        Device& dev = *devices_[d];
        if (dev.rounds < 2) return;
        std::lock_guard<std::mutex> lk(dev.recording);
        p.turn = dev.queued++;
    }
    class Recording {
    public:
        Recording(const Model& m, size_t first, size_t n) : m_(m), first_(first), n_(m.locks_recording() ? n : 0) {
            for (size_t d = first_; d < first_ + n_; ++d) m_.devices_[d]->recording.lock();
        }
        ~Recording() {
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
                const size_t res = op.data.buffer ? b.resident_bytes(op.type, weight.nin, weight.nout, op.data.buffer->size(), true) : 0;
                repack_asks[device + member].push_back({op, weight.nin, weight.nout, res > raw ? res - raw : 0});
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
        for (size_t d = 0; d < n_devices; ++d) {
            auto& asks = repack_asks[d];
            std::stable_sort(asks.begin(), asks.end(), [](const RepackAsk& a, const RepackAsk& b) { return a.extra < b.extra; });
            for (const RepackAsk& a : asks) {
                std::pair<size_t, size_t>& n = repacked[d];
                ++n.first;
                n.second += devices_[d]->b->repack_matrix(a.op, a.nin, a.nout);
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
        caches_.assign(n_layer, {});
        partial_cache_ = false;
        for (size_t l = 0; l < n_layer && l < place_.expert_slots.size(); ++l) {
            if (stream_device_[l] < 0 || !place_.expert_slots[l]) continue;
            backend::Backend& b = *devices_[(size_t)stream_device_[l]]->b;
            ExpertCache& c = caches_[l];
            const size_t slots = place_.expert_slots[l];
            c.row = stream_[l];
            c.slots.slots = slots;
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
                backend::BufferPtr dst = b.alloc(backend::size_mul(slots, stride));
                c.row[role.id].data = dst;
                c.tensor[k] = *role.tensor;
                c.slots.stack[k] = {dst.get(), (const uint8_t*)host.data->host_ptr(), stride, host.data->file(), host.data->file_offset()};
                ++k;
                c.keep.push_back(dst);
            }
            if (k != 3) throw std::runtime_error("--expert-cache: layer " + std::to_string(l) + " has not three expert stacks");
            c.slots.n_expert = n_expert;
            // A layer with a slot for every expert has each in the slot of its number (fill_homes), so its steps run as a layer on the device.
            c.whole = slots >= n_expert;
            if (c.whole) continue;
            partial_cache_ = true;
            c.counts = std::make_shared<std::array<backend::ExpertSlots::RingCounts, 2>>();
            c.slots.counts = c.counts->data();
            const size_t homes = l < place_.homes.size() ? std::min(place_.homes[l].size(), slots) : 0;
            c.slots.cover = l < place_.home_cover.size() && homes ? place_.home_cover[l] : double(slots) / double(n_expert);
            // Every slot starts empty; fill_homes gives the layer its homes once the host holds their bytes.
            const std::vector<uint32_t> words(c.slots.words(), 0);
            backend::BufferPtr state = b.alloc(words.size() * sizeof(uint32_t));
            b.write(*state, 0, words.data(), words.size() * sizeof(uint32_t));
            c.slots.state = {state.get(), 0};
            c.slots.state_owner = state;
            c.keep.push_back(state);
        }
        if (place_.expert_tier) make_tier();
        for (const auto& [device, n] : repacked)
            if (n.second) core::note("device %zu: %zu of %zu marked matrices repacked in place", device, n.second, n.first);
    }

    // Physical prompt microbatch size, used to bound matrix width and scratch storage.
    int ubatch() const { return ubatch_; }

    [[noreturn]] static void refuse_op(size_t l, const OpUse& u) {
        throw std::runtime_error("inference: layer " + std::to_string(l) + "'s " + (u.part == Part::mixer ? "mixer" : "feed-forward part") +
                                 " needs " + backend::op_name(u.op) + ", which the backend of its device does not implement");
    }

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
    void prepare_stage(Pass& p, size_t s);
    void record_stage(ExecContext& ctx, Pass& p, size_t s, size_t layers = 0);
    std::vector<std::chrono::steady_clock::time_point> run_chunks(ExecContext& ctx, size_t chunks, const std::function<BatchEntry(size_t)>& chunk,
                                                                  std::vector<std::vector<double>>& stage_ms);
    void single_prepare(Pass& p, size_t s);
    void start_lookups(ExecContext& ctx, Pass& p, size_t rows);
    void prefetch_draft_seeds(const DraftAsk* asks, const std::vector<size_t>& order) const;
    void lookup_ids_into(Step& step, size_t l, std::vector<uint32_t>& ids, const backend::StateView* views, size_t n_views, const uint32_t* tokens, const uint32_t* previous) const;
    const WeightRows* ahead_source(size_t l) const;
    bool reads_ahead() const;
    void prefetch_rows(size_t count, const backend::StateView* views, size_t n_views, const uint32_t* tokens, const uint32_t* previous) const;
    void start_lookup(ExecContext& ctx, Pass& p, size_t group, int l);
    void finish_lookup(ExecContext& ctx, const Pass& p, size_t group, size_t width, int l);
    const Role* split_lookup(size_t l) const;
    void group_lookup(ExecContext& ctx, Pass& p, size_t g, backend::Collective& sum, int l);
    void single_record(ExecContext& ctx, Pass& p, size_t s, size_t layers);
    void group_prepare(Pass& p, size_t s);
    void group_record(ExecContext& ctx, Pass& p, size_t s, size_t layers);
    template <class Weights>
    void group_sum(ExecContext& ctx, size_t g, const std::vector<backend::Slice>& x, size_t rows, backend::RowRuns runs, uint8_t kind, const Weights& w, size_t set = 0, const Pass* p = nullptr,
                   int layer = -1, Part joins = Part::ffn);
    // The fewest rows of a prompt pass a tensor group cuts in two parts (cut_row), measured on a 2x2 group (docs/STATUS.md, perf/ts-copy-queue).
    static constexpr size_t kCutRows = 128;
    // The most rows the smaller part of a routed model's cut may hold where the pass is recorded whole, since each part reads every expert it hits again (docs/TENSOR-SPLIT.md, section 4.3).
    static constexpr size_t kRoutedWholeRows = 384;
    size_t cut_row(ExecContext& ctx, const Pass& p) const;
    void cut_parts(ExecContext& ctx, const Pass& p, size_t g, size_t cut, PassPart* parts) const;
    Step narrow(Step s, PassPart& q, size_t m, int l) const;
    void cut_record(ExecContext& ctx, Pass& p, size_t s, size_t cut, int end);
    template <class Weights>
    void group_sum(ExecContext& ctx, const Pass& p, size_t g, const std::vector<backend::Slice>& x, size_t rows, backend::RowRuns runs, uint8_t kind, const Weights& w, int layer = -1,
                   Part joins = Part::ffn) {
        group_sum(ctx, g, x, rows, runs, kind, w, p.scratch, &p, layer, joins);
    }
    void stage_submit(ExecContext& ctx, Pass& p, size_t s, size_t cur);
    void stage_commit(Pass& p, size_t s);
    void prepare_tokens(Pass& p, size_t s) const;
    void advance_tokens(uint32_t* dst, const uint32_t* previous, size_t history, const uint32_t* ids, size_t n) const noexcept;
    void draft_context(ExecContext& ctx, Pass& p, size_t s);
    void finish(ExecContext& ctx, const Pass& p);
    void roll_back(Pass& p, const size_t* ends = nullptr) noexcept;
    backend::BufferPtr alloc_arena(backend::Backend& b, const std::vector<size_t>& counts, std::vector<size_t>& offsets) const;
    void ensure(ExecContext& ctx, size_t rows, size_t want, size_t buffers, size_t reply_rows = 0);
    bool argmax_buffers(ExecContext& ctx, size_t end);
    bool argmax_devices() const;
    const Pass& retired_pass(ExecContext& ctx, size_t slot, size_t i);
    void send(ExecContext& ctx, size_t set, size_t from, size_t handoff, size_t base, size_t rows, int before, const std::vector<ModelPlan::Carried>* slots = nullptr);
    std::pair<double, double> receive(ExecContext& ctx, size_t set, size_t from, size_t handoff, backend::Ticket sent, size_t to, size_t base, size_t rows, int before,
                                      const std::vector<ModelPlan::Carried>* slots = nullptr);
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
    size_t handoff_buffer(const Pass& p, size_t s, size_t from) const {
        const Stage& st = stages_[s];
        return p.handoff * std::max<size_t>(1, devices_[from]->rounds) + (from == st.device ? st.round : 0);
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
        const ExecContext::Scratch& sc = ctx.scratch[device];
        return {sc.arena.get(), sc.offset[i] / sizeof(float)};
    }
    // A pass's scratch on a device, the set it chose (Pass::scratch), through which every part, crossing, save and lookup of the pass reads and writes.
    static ExecContext::Scratch& scratch(ExecContext& ctx, size_t set, size_t device) { return (set ? ctx.replies : ctx.scratch)[device]; }
    static ExecContext::Scratch& scratch(ExecContext& ctx, const Pass& p, size_t device) { return scratch(ctx, p.scratch, device); }
    static backend::Slice slot(const ExecContext& ctx, size_t set, size_t device, size_t i) {
        const ExecContext::Scratch& sc = (set ? ctx.replies : ctx.scratch)[device];
        return {sc.arena.get(), sc.offset[i] / sizeof(float)};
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
