#pragma once
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "backends/backend.hpp"
#include "backends/expert_ring.hpp"
#include "backends/devices.hpp"
#include "core/host_memory.hpp"
#include "core/notes.hpp"
#include "model/weights.hpp"
#include "model/architecture.hpp"
#include "model/route_head.hpp"
#include "model/runtime.hpp"
#include "model/layer_split.hpp"
#include "model/shard.hpp"

// Where a model runs: what it asks of each device's memory, counted from its plan, and the one place a model is placed over the backends its caller made.

#include "model/place_request.hpp"
#include "model/place_experts.hpp"

namespace infer {

// How long a fit the devices' free memory falls short of waits for that memory to settle: a read every settle_wait, until kSettleQuiet reads in a row find it no higher or kSettleReads reads have passed.
// An MI50 gave back an ended 27B server's memory over three seconds in steps, holding it level for more than two seconds between them, so the quiet reads span five seconds and the bound thirty.
inline std::chrono::milliseconds settle_wait{250};   // a test whose fake devices change by the read sets it to zero before its first fit
inline constexpr int kSettleQuiet = 20;
inline constexpr int kSettleReads = 120;

// Whether a backend of the fit is a device that reports its free memory with other processes' counted, the memory an ended process gives back over seconds; host memory comes back at once.
// A reading that leaves other processes out (Backend::memory_counts_others) never shows theirs coming back, so no fit waits for it.
inline bool reports_device_memory(const std::vector<backend::BackendPtr>& backends) {
    return std::any_of(backends.begin(), backends.end(), [](const backend::BackendPtr& b) { return b && !b->is_cpu() && b->memory_counts_others() && b->memory_available(); });
}

// Whether a fit of `request` over `backends` waits for their free memory to stay level before reading it: several backends, one reporting free memory, whose layers or automatic KV budget follow it (no shares given, or kv_auto).
// A fit that holds there does not show a card has given back an ended process's memory, another taking the layers it would hold.
inline bool level_first(const std::vector<backend::BackendPtr>& backends, const PlacementRequest& request) {
    return backends.size() >= 2 && (request.shares.empty() || request.kv_auto) && reports_device_memory(backends);
}

// An ended process gives a device its memory back over seconds, so a fit `settled` refuses is retried while reported device memory rises (reports_device_memory), until kSettleQuiet reads find it no higher or kSettleReads have passed.
// `level` (level_first) asks `settled` of the last reading alone, `budgets` holds that reading, and nothing waits again where no device has more than at `quiet`, the reading an earlier wait of the load ended at.
template <class Settled>
inline void settle(std::vector<DeviceBudget>& budgets, const std::vector<backend::BackendPtr>& backends, const std::vector<std::string>& names, Settled settled,
                   bool level = false, std::vector<DeviceBudget>* quiet = nullptr) {
    if (!level && settled()) return;
    if (!reports_device_memory(backends)) {
        if (level) settled();
        return;
    }
    const auto risen = [](const std::vector<DeviceBudget>& now, const std::vector<DeviceBudget>& before) {
        for (size_t d = 0; d < now.size(); ++d)
            if (now[d].bytes.value_or(0) > before[d].bytes.value_or(0)) return true;
        return false;
    };
    int steady = quiet && quiet->size() == budgets.size() && !risen(budgets, *quiet) ? kSettleQuiet : 0;
    for (int read = 0; read < kSettleReads && steady < kSettleQuiet; ++read) {
        std::this_thread::sleep_for(settle_wait);
        std::vector<DeviceBudget> again = budgets_for(backends, names);
        const bool rose = risen(again, budgets);
        budgets = std::move(again);
        steady = rose ? 0 : steady + 1;
        if (!level && rose && settled()) return;
    }
    if (quiet && steady >= kSettleQuiet) *quiet = budgets;
    if (level) settled();
}

// `at` with every device's whole memory free (Backend::memory_total), the most a wait could find; a device that states no total has no bound, and the host keeps its reading, since its memory comes back at once.
inline std::vector<DeviceBudget> emptied(std::vector<DeviceBudget> at, const std::vector<backend::BackendPtr>& backends) {
    for (size_t d = 0; d < at.size(); ++d) {
        if (!backends[d] || backends[d]->is_cpu()) continue;
        const std::optional<size_t> total = backends[d]->memory_total();
        at[d].bytes = total && at[d].bytes ? std::optional<size_t>(std::max(*total, *at[d].bytes)) : std::nullopt;
    }
    return at;
}

// What `choose` gives at the reading `budgets` without the level wait, where devices with all their memory free give the same: memory coming back only adds options that fit, so no later reading changes it.
// Otherwise at the reading the wait ends at, which `budgets` then holds; `choose` gives an empty optional where nothing fits, and `same` compares two.
template <class Choose, class Same>
inline auto choose_deferred(std::vector<DeviceBudget>& budgets, const std::vector<backend::BackendPtr>& backends, const std::vector<std::string>& names, std::vector<DeviceBudget>* quiet,
                            Choose choose, Same same) {
    std::vector<DeviceBudget> level = budgets;
    const auto open = choose(emptied(level, backends));
    auto now = choose(level);
    if (!open || !now || !same(*open, *now)) {
        settle(level, backends, names, [] { return true; }, true, quiet);
        now = choose(level);
    }
    budgets = std::move(level);
    return now;
}

// The automatic budget's search bound (PlacementRequest::kv_auto): the larger of the context and the whole blocks `free` bytes hold at `per_token` bytes a token, as many as an int32 id names at most.
// The context alone where the free memory is unknown or a token costs no KV bytes (a plan of states alone); never a number whose product with a layer's bytes a position passes what free memory states.
inline size_t kv_search_bound(size_t context, std::optional<size_t> free, size_t per_token, size_t block) {
    if (!free || !per_token || !block) return context;
    const size_t blocks = std::min({*free / per_token / block, (size_t)std::numeric_limits<int32_t>::max(), SIZE_MAX / block});
    return std::max(context, blocks * block);
}

// The system commit a fitted split takes: the host's need and budget, and on each device of a stage its weights, but those it reads in place, its cache and other bytes with what the driver charges past them (core::device_commit).
// Without `host`, the devices' share alone: a device that reads its weights in place takes its bytes from the host's memory, not from the hold.
inline size_t split_commit(const LayerSplit& split, const std::vector<DeviceBudget>& groups, const PlacementRequest& request, bool host = true) {
    size_t need = host ? backend::size_add(split.host, request.host_budget.value_or(0)) : 0;
    for (size_t s = 0; s < split.stages.size() && s < groups.size(); ++s) {
        if (!host && groups[s].host) continue;
        const LayerSplit::Stage& st = split.stages[s];
        const size_t own = backend::size_add(groups[s].host ? 0 : st.weights, backend::size_add(st.cache, st.other));
        need = backend::size_add(need, backend::size_mul(groups[s].host ? own : core::device_commit(own), request.width));
    }
    return need;
}

// The commit room a placement is given: what the system states now, and how it is asked for more, which gives the room then; without `grow` the room is all there is.
struct CommitRoom {
    std::optional<size_t> now;
    std::function<size_t(size_t)> grow;
    CommitRoom(std::optional<size_t> room, std::function<size_t(size_t)> ask = {}) : now(room), grow(std::move(ask)) {}
};

// The system's: its page file grows for what this process holds (core::CommitHold), which counts as room since the load takes it from there.
inline CommitRoom system_commit_room() {
    std::optional<size_t> room = core::commit_room();
    if (room) *room = backend::size_add(*room, core::commit_hold().held());
    return {room, [](size_t bytes) { return core::commit_hold().hold(bytes); }};
}

// The devices' share of the commit with its margin, to which this cuts the hold: the host allocates its own part of the fit from the room.
inline size_t keep_device_commit(const PlannedModel& planned) {
    const size_t share = planned.commit_devices ? core::commit_for(planned.commit_devices) : 0;
    if (const size_t held = core::commit_hold().held(); held > share) core::commit_hold().give(held - share);
    return share;
}

// The system commit a KV fit goes by where the system states a room (Windows), and what it says of it (docs/src/model-place.md, the commit room).
struct CommitFit {
    std::optional<size_t> room;   // CommitRoom::now, raised by what `grow` gave
    std::function<size_t(size_t)> grow = {};
    size_t devices = 0;           // the commit the load's device memory takes
    size_t taken = 0;             // that and the host's part
    size_t floor = 0;             // the tokens an automatic budget keeps whatever they commit, 0 for the model's context
    bool refused = false;         // that the system gave less than the last ask
    bool cut = false;             // that the room held an automatic budget down, which the note then says
    std::string note = {};        // that the room held an automatic budget down, or that the load takes more than the room; empty otherwise
};

// Asks the system for the room a load takes where it states less, so that its page file grows before a device is filled.
inline void ask_commit(CommitFit& commit) {
    const size_t need = core::commit_for(commit.taken);
    if (!commit.grow || need <= *commit.room) return;
    commit.room = std::max(*commit.room, commit.grow(need));
    commit.refused = *commit.room < need;
}

inline std::string commit_gib(size_t bytes) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.1f GiB", double(bytes) / double(size_t(1) << 30));
    return text;
}

// What a load that takes more than the room is told, with what `avoids` it, or one whose room grew past the `before` bytes first read; empty otherwise.
inline std::string commit_says(const CommitFit& commit, size_t before, const char* avoids) {
    if (commit.taken > core::commit_usable(*commit.room))
        return "the load takes about " + commit_gib(commit.taken) + " of the memory Windows can commit, device memory included, and " + commit_gib(*commit.room) +
               " are left, so Windows has to grow its page file while the devices are filled and a start can fail; " + avoids + " avoids it";
    if (commit.taken > core::commit_usable(before))
        return "Windows grows its page file by about " + commit_gib(*commit.room - before) + " for this load, since it charges device memory to the memory it can commit and " +
               commit_gib(before) + " were left";
    return {};
}

// The prompt rows the backends prefer a pass to take, and the most KV tokens at which such a pass holds the whole request, which fitted_kv sets where the budget narrows it: 0 where the request needs more.
struct PreferredPass {
    size_t rows = 0;
    std::optional<size_t> tokens;
};

// What a load is told whose KV budget leaves its prompt passes `rows` rows, fewer than the backends prefer, and which budget leaves them those; empty otherwise.
inline std::string narrow_pass_says(size_t rows, const PreferredPass& preferred, std::optional<size_t> budget) {
    if (rows >= preferred.rows) return {};
    const std::string wide = std::to_string(preferred.rows);
    return "placement: a prompt pass takes " + std::to_string(rows) + " rows, not the " + wide + " the devices prefer, which do not fit beside " +
           (budget ? "a KV budget of " + std::to_string(*budget) + " tokens" : "the automatic KV budget") +
           (!preferred.tokens ? "; a smaller --kv-tokens may leave them room" :
            *preferred.tokens ? "; --kv-tokens " + std::to_string(*preferred.tokens) + " or fewer leaves them room" : "; no smaller budget holds the request beside them");
}

// The options with the KV budget fitted, as every placement fits it: the most whole blocks of the largest size, at most the options' budget, at which the fit of model/layer_split.hpp places the model, refused when not one block fits.
// Drafting never lowers a given budget the devices hold whole: the drafter, the marks (fit_marks) and the checkpoint slots (fit_checkpoints, `given_up`, `read`) go beside it, and a cut budget is cut with them (docs/SPECULATIVE.md, section 3).
inline ModelOptions fitted_kv(const ModelWeights& weights, const ModelPlan& plan, const std::vector<backend::BackendPtr>& backends,
                              const PlacementRequest& request, ModelOptions options, size_t* given_up = nullptr,
                              std::vector<DeviceBudget>* read = nullptr, std::string* kept_context = nullptr,
                              size_t host_bytes = 0, const ModelWeights* resident = nullptr, std::optional<size_t> host_room = core::host_memory_available(), int* chunk = nullptr,
                              bool* deferred = nullptr, const std::vector<int>& narrower = {}, std::vector<DeviceBudget>* quiet = nullptr, CommitFit* commit = nullptr,
                              PreferredPass* pass = nullptr) {
    size_t block = 1;
    for (const auto& b : backends) {
        if (!b) throw std::runtime_error("inference: missing backend");
        block = std::max(block, b->kv_layout().block_tokens);
    }
    // What the devices hold of a plan beside experts on the CPU (device_held_plan).
    const auto held_of = [&](const ModelPlan& p) { return adds_host_for_experts(backends, request) ? device_held_plan(p, request) : p; };
    // The no-drafter fit reads the plan without the embedded drafter, whose roles, cache and arena slots only drafting takes.
    ModelPlan undrafted = plan.drafter ? plan_model(weights) : ModelPlan{};
    if (plan.drafter) settle_cache(undrafted, options);
    const ModelPlan held = held_of(plan), bare_plan = plan.drafter ? held_of(undrafted) : held;
    const ModelPlan* fitting = &bare_plan;
    // A request over one device may leave it unnamed; a split names every device (budgets_for).
    std::vector<std::string> names = request.names;
    if (names.empty() && backends.size() == 1) names.push_back("device");
    std::vector<DeviceBudget> budgets = budgets_for(backends, names);
    size_t rows = fitted_rows(request);
    // A preferred chunk (`chunk`) gives way to each of `narrower` in falling order, then to the default, where the whole request does not fit at it.
    const size_t chunk_rows = rows, default_rows = chunk && *chunk > kDefaultUbatch ? rows - size_t(*chunk) + kDefaultUbatch : rows;
    const size_t other_rows = chunk ? rows - size_t(*chunk) : rows;
    const auto rows_at = [&](int narrow) { return other_rows + size_t(narrow); };
    const std::vector<int> none;
    const std::vector<int>& steps = default_rows < chunk_rows ? narrower : none;
    const std::optional<size_t> logits = request.logit_rows ? std::optional<size_t>(request.logit_rows) : std::nullopt;
    std::string why;
    size_t kept = options.checkpoint_slots;
    // A cache of no slot is refused here by name rather than as a fit that does not hold (reserve_slot).
    // A cached layer's, raised for an automatic budget below.
    size_t expert_slots_kept = request.expert_cache && request.cpu_moe ? least_slots(plan, request, expert_slots(weights, plan, request)) : 1;
    // The most system commit an automatic budget's split may take, set once its floor is known, and whether the bound refused one; CommitFit::taken is what the last split that fits the devices takes.
    std::optional<size_t> commit_most;
    bool commit_short = false;
    const std::optional<size_t> commit_before = commit ? commit->room : std::nullopt;
    const auto fits = [&](size_t tokens) {
        ModelOptions o = options;
        o.kv_tokens = tokens;
        o.checkpoint_slots = kept;
        const auto holds = [&](const ModelWeights& source) {
            try {
                Footprint fp = fit_footprint(source, *fitting, o, request);
                fp.host_state = backend::size_add(fp.host_state, host_bytes);
                reserve_slot(fp, weights, plan, request, expert_slots_kept);
                // A cache buffer past a device's largest allocation fails however much memory is free, and any device may hold the layer, so each one stating a limit holds every buffer to it.
                for (const DeviceBudget& device : budgets)
                    for (const auto& buffers : fp.cache_buffers)
                        for (size_t n : buffers)
                            if (device.allocation_limit && (device.allocated ? device.allocated(n) : n) > *device.allocation_limit)
                                throw std::runtime_error("a KV buffer of " + std::to_string(n) + " bytes passes " + device.name + "'s largest allocation of " +
                                                         std::to_string(*device.allocation_limit) + " bytes");
                const std::vector<DeviceBudget> groups = group_budgets(budgets, request.width, sum_width(plan));
                const LayerSplit split = split_layers(fp, groups, rows, request.shares, host_room, std::max<size_t>(1, request.slots), logits, reply_rows(request), request.rounds, one_sequence(request));
                if (!commit || !commit->room) return true;
                commit->taken = split_commit(split, groups, request);
                commit->devices = split_commit(split, groups, request, false);
                if (!commit_most || commit->taken <= *commit_most) return true;
                commit_short = true;
                why = "the split takes " + std::to_string(commit->taken) + " bytes of system commit, of " + std::to_string(*commit_most);
                return false;
            } catch (const std::runtime_error& e) {
                why = e.what();
                return false;
            }
        };
        return holds(weights) || (resident && holds(*resident));
    };
    size_t want = kv_tokens(plan, options);
    // The most whole blocks of the options' budget that `holds` takes, by bisection, since each more block only adds to what the devices hold; 0 when none does.
    const auto most_blocks = [&](const auto& holds) {
        size_t lo = 0, hi = want / block;
        while (lo < hi) {
            const size_t mid = lo + (hi - lo + 1) / 2;
            if (holds(mid * block)) lo = mid;
            else hi = mid - 1;
        }
        return lo * block;
    };
    // The options' budget where it fits, else the most whole blocks that fit.
    const auto most = [&] { return fits(want) ? want : most_blocks(fits); };
    // The budget without checkpoint slots first, on a reading taken once the devices' free memory has settled, since a card still taking back an ended process's memory would leave room for none.
    const bool keeps_state = std::any_of(plan.layers.begin(), plan.layers.end(), [](const LayerPlan& l) { return keeps_slot(l); });
    const bool choose = request.fit_checkpoints && kept && keeps_state;
    const size_t most_marks = options.mark_slots;
    const bool marks = request.fit_marks && most_marks > 1 && keeps_state;
    // The no-drafter fit: neither the embedded drafter nor a mark, which only drafting takes, so drafting never lowers the budget (docs/SPECULATIVE.md, section 3); only automatic checkpoint slots give way to it, below.
    const bool drafter = plan.drafter.has_value();
    options.mark_slots = 0;
    const size_t most_kept = kept;
    if (choose) kept = 0;
    // The automatic budget reads the devices' free memory, and keeps the model's context where one's is the host's (Backend::memory_is_host), which the host tier shares.
    const bool host_memory = std::any_of(backends.begin(), backends.end(), [](const backend::BackendPtr& b) { return b->memory_is_host(); });
    const bool unknown = std::any_of(budgets.begin(), budgets.end(), [](const DeviceBudget& b) { return !b.bytes; });
    const bool fills = request.kv_auto && !host_memory && !unknown;
    if (request.kv_auto && !fills && kept_context) *kept_context = host_memory ? "a device's free memory is the host's, which the host tier shares" : "a device reports no free memory";
    // An automatic budget's least tokens beside experts in host memory, a third more where checkpoints then take up to a quarter; beside slots nobody asked for also a request of the whole context.
    const auto least_pool = [&] {
        size_t least = std::max(kPoolTokens, backend::size_mul(std::max<size_t>(1, request.decode_rows), std::min(plan.context_length, kPoolRequestTokens)));
        if (request.expert_leftover) least = std::max(least, plan.context_length);
        if (choose) least += (least + 2) / 3;
        return std::min(want, (least + block - 1) / block * block);
    };
    // Whether the devices hold the whole request: the options' budget beside every checkpoint and mark asked for and the embedded drafter.
    // Only then is there nothing a later reading could add, so a reading short of it waits for the free memory to settle, as a card giving back an ended process's memory may hold the budget alone and not what goes beside it.
    const auto whole_at = [&](size_t at, bool floor = false, std::optional<size_t> budget = std::nullopt) {
        // An automatic budget over devices asks for more than they hold, so its reading always waits for their free memory to stay level; `floor` asks for its least pool.
        if (fills && !floor) return false;
        const ModelPlan* was = fitting;
        const size_t was_kept = kept, was_marks = options.mark_slots, was_rows = rows;
        fitting = &held;
        if (!fills) kept = most_kept;
        options.mark_slots = fills && marks ? 1 : most_marks;
        rows = at;
        const bool ok = fits(budget ? *budget : fills ? least_pool() : want);
        fitting = was;
        kept = was_kept;
        options.mark_slots = was_marks;
        rows = was_rows;
        return ok;
    };
    const auto whole = [&] {
        if (whole_at(chunk_rows)) return true;
        for (const int narrow : steps)
            if (whole_at(rows_at(narrow))) return true;
        return default_rows < chunk_rows && whole_at(default_rows);
    };
    // With `deferred` plan_placement checks its split against devices whose whole memory is free, so a reading that holds the whole request at the preferred chunk is taken without the level wait: more memory leaves that budget as it is.
    const bool level = level_first(backends, request), defer = deferred && level && !fills && whole_at(chunk_rows);
    if (deferred) *deferred = defer;
    if (!defer) settle(budgets, backends, names, whole, level, quiet);
    // Under an expert cache an automatic budget keeps the widest chunk its least pool fits beside, since each pass copies the picked experts once.
    const bool floor = request.expert_cache != 0;
    if (default_rows < chunk_rows && !whole_at(chunk_rows, floor)) {
        const auto fitting_step = std::find_if(steps.begin(), steps.end(), [&](int narrow) { return whole_at(rows_at(narrow), floor); });
        rows = fitting_step != steps.end() ? rows_at(*fitting_step) : default_rows;
        *chunk = fitting_step != steps.end() ? *fitting_step : 0;
        // The first fit's figure stands, since it is the one without repacks, whose rows the next load at that budget takes.
        // The search leaves only `why` and the commit's `taken` and `devices` behind, which the fits of `most` set anew.
        if (pass && !pass->tokens && rows < rows_at(int(pass->rows))) {
            const size_t tokens = most_blocks([&](size_t budget) { return whole_at(rows_at(int(pass->rows)), false, budget); });
            pass->tokens = tokens < history_need(request, plan.context_length, block) ? 0 : tokens;
        }
    }
    // The automatic budget: searched up to what the settled free memory holds at a token's KV bytes, with the drafter and its first mark in the fit (docs/CACHE-PLAN.md, section 7), so it never leaves the drafter no room.
    if (fills) {
        if (drafter || most_marks) {
            fitting = &held;
            options.mark_slots = marks ? 1 : most_marks;
        }
        const auto kv_bytes = [&](size_t tokens) {
            ModelOptions o = options;
            o.kv_tokens = tokens;
            o.checkpoint_slots = kept;
            const Footprint fp = footprint(weights, *fitting, o, request.width);
            size_t bytes = backend::size_add(fp.drafter_cache, backend::size_mul(fp.drafter_stages.size(), fp.drafter_stage_cache));
            for (size_t c : fp.cache) bytes = backend::size_add(bytes, c);
            return bytes;
        };
        std::optional<size_t> free = size_t(0);
        for (const DeviceBudget& b : budgets) free = free && b.bytes ? std::optional<size_t>(*free > SIZE_MAX - *b.bytes ? SIZE_MAX : *free + *b.bytes) : std::nullopt;
        const size_t per_token = (kv_bytes(2 * block) - kv_bytes(block) + block - 1) / block;
        want = kv_search_bound(plan.context_length, free, per_token, block);
        if (kept_context && !per_token) *kept_context = "the model keeps no KV that grows with the pool";
        // Beside experts in host memory the pool is sized by need: the slots take the most a layer, up to the cap and the held rows' share beside it, at which its least tokens still fit, and the pool grows past those only once every layer has that.
        if (request.expert_cache && request.cpu_moe && per_token) {
            const size_t least = least_pool(), cap = slots_beside_held(plan, request, expert_slots(weights, plan, request));
            size_t hi = cap;
            while (expert_slots_kept < hi) {
                const size_t lo = expert_slots_kept;
                expert_slots_kept = lo + (hi - lo + 1) / 2;
                if (!fits(least)) hi = expert_slots_kept - 1, expert_slots_kept = lo;
            }
            if (expert_slots_kept < cap) want = least;
        }
        // On a system that states a commit room the budget grows only inside it, but never below its floor: the model's context, or as much of it as the devices hold.
        if (commit && commit->room) {
            const size_t all = want;
            want = std::min(all, ((commit->floor ? commit->floor : plan.context_length) + block - 1) / block * block);
            const size_t floor = most();
            want = all;
            if (floor && fits(floor)) {
                const size_t least = commit->taken;
                if (const size_t whole = most(); whole && fits(whole)) ask_commit(*commit);
                commit_most = std::max(core::commit_usable(*commit->room), least);
            }
        }
    } else if ((drafter || most_marks) && !fits(want)) {
        // A budget the devices do not hold whole even without drafting is cut to their memory, so it is cut with the drafter and its first mark in the fit, as the automatic budget is; one they hold whole keeps the rule above.
        fitting = &held;
        options.mark_slots = marks ? 1 : most_marks;
    }
    size_t tokens = most();
    // Where not one block fits beside the hot rows of tables read from their files, those tables hold none and read every row from the file, as the lookup choice in place_model would leave them.
    if (!tokens) {
        bool held_rows = false;
        for (const TensorView& t : weights.tensors)
            if (t.row_source && t.row_source->store_bytes()) {
                t.row_source->hold(0);
                held_rows = true;
            }
        if (held_rows) tokens = most();
    }
    // Then the checkpoint slots, by bisection, since each more slot only adds to what a device holds: the most at which the placement holds three quarters of the blocks it holds without them, none where even one does not fit.
    size_t bare = 0;
    const auto share_checkpoints = [&] {
        bare = tokens;
        if (!choose || !tokens) return;
        const size_t blocks = tokens / block, target = std::max<size_t>(1, blocks - blocks / 4) * block;
        size_t lo = 0, hi = most_kept;
        while (lo < hi) {
            kept = lo + (hi - lo) / 2 + (hi - lo) % 2;
            if (fits(target)) lo = kept;
            else hi = kept - 1;
        }
        kept = lo;
        if (kept) tokens = most();
    };
    share_checkpoints();
    // Then the drafter and a mark (or every mark asked for where marks are not fitted) beside that budget: automatic checkpoint slots give way, then a budget nobody gave is cut, and a given one is refused with what took the room.
    if (tokens && (drafter || most_marks)) {
        fitting = &held;
        options.mark_slots = marks ? 1 : most_marks;
        if (!fits(tokens) && choose) {
            size_t lo = 0, hi = kept;
            while (lo < hi) {
                kept = lo + (hi - lo + 1) / 2;
                if (fits(tokens)) lo = kept;
                else hi = kept - 1;
            }
            kept = lo;
        }
        if (!fits(tokens)) {
            // Where drafting does not fit beside even one block, no budget leaves it room, and the refusal says so rather than asking for a smaller one.
            if (!fits(block))
                throw std::runtime_error("placement: drafting does not fit beside the model and " + std::to_string(kept) + " state checkpoints even at one KV block of " +
                                         std::to_string(block) + " tokens (" + why + ")");
            if (options.kv_tokens)
                throw std::runtime_error("placement: drafting needs room beyond the KV budget of " + std::to_string(tokens) + " tokens and " + std::to_string(kept) +
                                         " state checkpoints, which leave none for it (" + why + "); a smaller budget (--kv-tokens) or fewer checkpoints leaves the room");
            // The checkpoints given up saved nothing then, so they take their share of the cut budget as of any other.
            tokens = most();
            share_checkpoints();
        }
    }
    if (given_up) *given_up = bare - tokens;
    // Then the marks past the first, by bisection, the most at which the budget and the checkpoint slots still fit; the automatic budget gives up to an eighth of its blocks for them, since a request without a mark drafts nothing.
    if (marks && tokens) {
        const size_t blocks = tokens / block, target = fills ? std::max<size_t>(1, blocks - blocks / 8) * block : tokens;
        size_t lo = 1, hi = most_marks;
        while (lo < hi) {
            options.mark_slots = lo + (hi - lo) / 2 + (hi - lo) % 2;
            if (fits(target)) lo = options.mark_slots;
            else hi = options.mark_slots - 1;
        }
        options.mark_slots = lo;
        if (fills) tokens = most();
    }
    if (read) *read = budgets;
    if (!tokens) {
        // A fit that failed with the drafter in it says so where the model alone fits.
        if (fitting == &held && drafter && !fits(1)) {
            const std::string drafted = why;
            fitting = &bare_plan;
            options.mark_slots = 0;
            if (fits(1)) throw std::runtime_error("placement: drafting does not fit beside the model even at one KV token (" + drafted + ")");
        }
        if (!fits(1))
            throw std::runtime_error(std::string("placement: the model does not fit the devices' free memory even without its KV") +
                                     (reports_device_memory(backends) ? ", which stayed level for five seconds (" : " (") + why + ")" +
                                     backend::shared_devices(backends, names));
        fits(block);
        throw std::runtime_error("placement: no room for one KV block of " + std::to_string(block) +
                                 " tokens beside the weights, the activations and the recurrent states (" + why + ")" + backend::shared_devices(backends, names));
    }
    // A budget below what the request's histories take is refused with both counts rather than cut silently.
    const size_t need = history_need(request, plan.context_length, block);
    if (tokens < need)
        throw std::runtime_error("placement: the devices hold " + std::to_string(tokens) + " KV tokens beside the model, fewer than the " + std::to_string(need) +
                                 " the request needs (" + why + ")" + backend::shared_devices(backends, names));
    if (commit && commit->room && fits(tokens)) {
        ask_commit(*commit);
        commit->cut = commit_short && commit->taken <= core::commit_usable(*commit->room);
        if (commit->cut)
            commit->note = "the KV pool stays at " + std::to_string(tokens) + " tokens, since Windows charges device memory to the memory it can commit and " + commit_gib(*commit->room) +
                           " are left; a larger page file or --kv-tokens gives more";
        else
            commit->note = commit_says(*commit, *commit_before, "a larger page file or a smaller --kv-tokens");
    }
    options.kv_tokens = tokens;
    options.kv_backed = true;
    options.checkpoint_slots = kept;
    return options;
}

// The feed-forward bytes of the routed layers the host holds, or of every routed layer, in whole pages, each tensor counted once.
inline size_t routed_ffn_bytes(const ModelWeights& weights, const ModelPlan& plan, const PlacementRequest& request, bool host_only) {
    std::vector<size_t> counted;
    size_t bytes = 0;
    for (size_t l = 0; l < plan.layers.size(); ++l)
        if (host_only ? ffn_on_host(request, plan.layers, l) : plan.layers[l].routed)
            for (const Role& role : plan.layers[l].roles)
                if (role.part == Part::ffn && role.tensor && std::find(counted.begin(), counted.end(), *role.tensor) == counted.end()) {
                    counted.push_back(*role.tensor);
                    bytes = backend::size_add(bytes, weights.tensors[*role.tensor].bytes);
                    bytes = backend::size_add(bytes, backend::size_mul(weight_scale_count(weights, *role.tensor), sizeof(float)));
                }
    return backend::size_mul(backend::blocks_for(bytes, core::page_size()), core::page_size());
}

// Gives each table read from its file its share of the rows' budget (host_shares) by its bytes a token, at most the rows of kRowStoreTokens tokens and every row the table has.
// `tiered` is the bytes of experts a host tier may take, 0 without one: an automatic budget's stores take no more than those leave free, but the rows of kRowStoreTokensBesideExperts tokens at least.
inline void hold_rows(const ModelPlan& plan, const std::vector<LookupCandidate>& candidates, std::optional<size_t> given, std::optional<size_t> host_room, size_t tiered = 0) {
    std::vector<size_t> per_token(candidates.size(), 0), cap(candidates.size(), 0);
    long double weight = 0;
    for (size_t i = 0; i < candidates.size(); ++i) {
        for (const LayerPlan& layer : plan.layers)
            if (layer.lookup)
                for (const Role& role : layer.roles)
                    if (role.id == layer.lookup->role && role.tensor == candidates[i].tensor) per_token[i] += layer.lookup->rows;
        weight += (long double)per_token[i] * (long double)candidates[i].file->row_bytes();
    }
    const auto capped_at = [&](size_t tokens) {
        size_t caps = 0;
        for (size_t i = 0; i < candidates.size(); ++i) {
            const WeightRows& t = *candidates[i].file;
            cap[i] = WeightRows::store_bytes_for(std::min(t.rows(), backend::size_mul(per_token[i], tokens)), t.row_bytes());
            caps = backend::size_add(caps, cap[i]);
        }
        return host_shares(given, host_room, caps).rows;
    };
    const size_t least = capped_at(kRowStoreTokensBesideExperts);
    size_t left = capped_at(kRowStoreTokens);
    if (tiered && !given && host_room) left = std::min(left, std::max(least, *host_room - std::min(*host_room, tiered)));
    // A table whose part reaches its cap takes the cap, and what it leaves goes to the others by their bytes a token.
    std::vector<size_t> give(candidates.size(), 0);
    std::vector<char> capped(candidates.size(), 0);
    for (bool again = true; again && weight > 0;) {
        again = false;
        for (size_t i = 0; i < candidates.size(); ++i) {
            if (capped[i]) continue;
            give[i] = size_t((long double)left * (long double)per_token[i] * (long double)candidates[i].file->row_bytes() / weight);
            if (give[i] < cap[i]) continue;
            give[i] = cap[i];
            capped[i] = 1;
            left -= cap[i];
            weight -= (long double)per_token[i] * (long double)candidates[i].file->row_bytes();
            again = true;
            break;
        }
    }
    for (size_t i = 0; i < candidates.size(); ++i) candidates[i].file->hold(give[i]);
}

// Whether every layer whose experts `request` keeps on the host holds all of them in `planned`'s device slots.
inline bool whole_caches(const PlannedModel& planned, const ModelWeights& weights, const PlacementRequest& request) {
    const ModelPlan plan = plan_model(weights, request.drafter);
    const std::vector<size_t>& slots = planned.placement.expert_slots;
    for (size_t l = 0; l < plan.layers.size(); ++l) {
        if (!ffn_on_host(request, plan.layers, l)) continue;
        size_t experts = 0;
        for (const Role& role : plan.layers[l].roles)
            if (role.kind == RoleKind::experts) experts = std::max(experts, size_t(role.experts));
        if (l >= slots.size() || slots[l] < experts) return false;
    }
    return true;
}

// `request` with its experts on the host and no device slots for them.
inline PlacementRequest without_cache(PlacementRequest request) {
    request.expert_auto = false;
    if (request.cached_slots) request.slots = 1;
    return request;
}

// `planned` with its experts line saying why the experts on the CPU took no device slots by default (default_slots_refusal, or the fit's choice in plan_placement).
// A route head of the `request` is refused there with the same reason, since it forecasts for slots.
inline PlannedModel without_slots(PlannedModel planned, const PlacementRequest& request, const std::string& why) {
    if (request.head) throw std::runtime_error("route head " + request.route_head + ": the experts it forecasts took no device slots (" + why + "); --expert-cache asks for them");
    const size_t at = planned.plan.find(host_experts_line(planned.placement));
    if (at != std::string::npos) planned.plan.insert(planned.plan.find('\n', at), ", no device slots: " + why);
    return planned;
}

// The placement over one backend or split by layers over several, with the first `cpu_moe` routed layers' experts on a CPU beside them, before model buffers exist.
// The CPU is device 0 of an experts placement, so the thread count the model reports is the host's; the mixers, the dense blocks, the embedding and the head stay on the devices.
inline PlannedModel plan_placement(const ModelWeights& weights, std::vector<backend::BackendPtr> backends, PlacementRequest request,
                                   ModelOptions options, const std::vector<LookupCandidate>& candidates = {}, bool experts_mapped = false,
                                   std::optional<size_t> host_room = core::host_memory_available(), CommitRoom commit_room = system_commit_room(),
                                   std::vector<DeviceBudget>* quiet = nullptr) {
    // Every plan of one load, this one's own fits and those with and without slots, hands on the reading its wait for free memory ended at (settle).
    std::vector<DeviceBudget> first_quiet;
    if (!quiet) quiet = &first_quiet;
    // A tensor group runs the experts on the CPU through slots on every member, each member its shard of every slotted expert, so it has no plan without them and refuses by name what would need one.
    const bool group_experts = request.width > 1 && request.cpu_moe;
    const std::string needs_slots = std::string(request.cpu_moe < 0 ? "--cpu-moe" : "--n-cpu-moe") + ": a tensor group runs the experts it leaves on the CPU through device slots, and ";
    if (group_experts) {
        if (std::any_of(backends.begin(), backends.end(), [](const backend::BackendPtr& b) { return !b || !b->caches_experts(); }))
            throw std::runtime_error(needs_slots + "its devices keep no expert cache");
        if (request.stream_from) throw std::runtime_error("--moe-stream-from: not with a tensor split; a tensor group runs the experts on the CPU through device slots");
        if (!request.expert_cache && !request.expert_auto) throw std::runtime_error(needs_slots + "--expert-cache 0 leaves them none");
    }
    const std::optional<std::string> no_slots = default_slots_refusal(weights, backends, request);
    if (no_slots && !no_slots->empty()) {
        if (group_experts) throw std::runtime_error(needs_slots + *no_slots);
        request = without_cache(std::move(request));
        return without_slots(plan_placement(weights, std::move(backends), request, options, candidates, experts_mapped, host_room, commit_room, quiet), request, *no_slots);
    }
    if (no_slots) {
        PlacementRequest slots = request, whole = request;
        slots.expert_cache = SIZE_MAX, slots.expert_leftover = true, whole = without_cache(std::move(whole));
        // The slots take only what the KV budget leaves, so where it is short of what was asked, or of the context for an automatic one, a plan without them that holds more is taken.
        // Where the host does not hold the experts, the slots read them from the file.
        const auto pool = [](const PlannedModel& p) { return kv_tokens(p.architecture, p.options); };
        std::optional<PlannedModel> cached;
        std::exception_ptr refused;
        std::string why;
        try {
            cached = plan_placement(weights, backends, slots, options, candidates, experts_mapped, host_room, commit_room, quiet);
        } catch (const std::runtime_error& e) {
            refused = std::current_exception();
            why = std::string("the slots do not fit: ") + e.what();
        }
        // A device that takes no partial cache by default (Backend::partial_expert_caches) leaves a fit that is not whole to the plan without slots.
        for (size_t d = 0; cached && d < backends.size(); ++d)
            if (!backends[d]->partial_expert_caches() && !whole_caches(*cached, weights, slots)) {
                why = device_name(request.names, d) + " takes whole expert caches only (issue 2129)";
                if (group_experts) throw std::runtime_error(needs_slots + why);
                refused = std::make_exception_ptr(std::runtime_error(why));
                cached.reset();
            }
        if (group_experts && !cached) {
            // A named size asks for a slot a layer at least and not for a token's picks, so the refusal names it where that much fits.
            PlacementRequest named = slots;
            named.expert_leftover = false;
            try {
                plan_placement(weights, backends, named, options, candidates, experts_mapped, host_room, commit_room, quiet);
            } catch (const std::runtime_error&) {
                std::rethrow_exception(refused);
            }
            throw std::runtime_error(needs_slots + why + "; --expert-cache with a size takes fewer slots a layer");
        }
        if (cached && (group_experts || (!cached->kv_cut && (!request.kv_auto || pool(*cached) >= cached->architecture.context_length)))) return std::move(*cached);
        std::optional<PlannedModel> on_host;
        try {
            on_host = plan_placement(weights, backends, whole, options, candidates, false, host_room, commit_room, quiet);
            if (cached) why = "the slots leave " + std::to_string(pool(*cached)) + " KV tokens, fewer than the " + std::to_string(pool(*on_host)) + " without them";
        } catch (const std::runtime_error&) {
            if (!cached) std::rethrow_exception(refused);
        }
        if (on_host && (!cached || pool(*on_host) > pool(*cached))) return without_slots(std::move(*on_host), request, why);
        return plan_placement(weights, std::move(backends), slots, options, candidates, experts_mapped, host_room, commit_room, quiet);
    }
    if (backends.empty()) throw std::runtime_error("placement: no device");
    if (!request.width || backends.size() % request.width)
        throw std::runtime_error("placement: a tensor width of " + std::to_string(request.width) + " needs whole groups of devices, and " + std::to_string(backends.size()) + " were given");
    if (request.stream_from && !request.cpu_moe)
        throw std::runtime_error("--moe-stream-from: only experts on the CPU are streamed; give --n-cpu-moe or --cpu-moe");
    if (request.expert_cache && !request.cpu_moe) throw std::runtime_error("--expert-cache: only experts on the CPU are cached; give --n-cpu-moe or --cpu-moe");
    if (request.expert_cache && std::any_of(backends.begin(), backends.end(), [](const backend::BackendPtr& b) { return b && b->is_cpu(); }))
        throw std::runtime_error("--expert-cache: not with the CPU as a device; the cache holds experts on a Vulkan, ROCm or CUDA device");
    if (request.expert_cache && request.stream_from) throw std::runtime_error("--expert-cache: not with --moe-stream-from; the cache already runs a prompt's experts on the device");
    ModelPlan plan = plan_model(weights, request.drafter);
    settle_cache(plan, options);
    // A tensor group's lookup tables start split by rows, each member a share; the lookup choice below keeps a whole copy on each member where that fits.
    if (request.width > 1)
        for (LayerPlan& layer : plan.layers)
            for (Role& role : layer.roles)
                if (layer.lookup && role.id == layer.lookup->role && role.shard.axis == Axis::none) {
                    ShardSection rows{role.out, 1, 1, "lookup rows"};
                    rows.uneven = true;
                    role.shard = {Axis::rows, {rows}};
                }
    std::optional<ModelWeights> bounded;
    if (!candidates.empty()) {
        bounded = weights;
    }
    for (size_t i = 0; i < candidates.size(); ++i) {
        const LookupCandidate& candidate = candidates[i];
        if (candidate.tensor >= weights.tensors.size() || !candidate.file)
            throw std::runtime_error("placement: invalid lookup source");
        for (size_t j = 0; j < i; ++j)
            if (candidates[j].tensor == candidate.tensor) throw std::runtime_error("placement: repeated lookup candidate");
        const TensorView& tensor = weights.tensors[candidate.tensor];
        bool declared = false;
        for (const LayerPlan& layer : plan.layers)
            for (const Role& role : layer.roles)
                if (role.tensor == candidate.tensor) {
                    if (!layer.lookup || !layer.lookup->rows || layer.lookup->role != role.id || role.kind != RoleKind::gather || role.part != Part::mixer ||
                        role.stream != Stream::none || (role.shard.axis != Axis::none && role.shard.axis != Axis::rows) || role.in != candidate.file->columns() || role.out != candidate.file->rows())
                        throw std::runtime_error("placement: candidate is not a declared lookup tensor: " + tensor.name);
                    declared = true;
                }
        for (const Role& role : plan.pass)
            if (role.tensor == candidate.tensor) throw std::runtime_error("placement: lookup candidate also has a pass role: " + tensor.name);
        if (plan.drafter)
            for (const Role& role : plan.drafter->roles)
                if (role.tensor == candidate.tensor) throw std::runtime_error("placement: lookup candidate also has a drafter role: " + tensor.name);
        if (!declared || tensor.shape.size() != 2 || tensor.shape[0] != candidate.file->columns() || tensor.shape[1] != candidate.file->rows() ||
            tensor.type != candidate.file->type() || tensor.bytes != candidate.file->bytes())
            throw std::runtime_error("placement: lookup source does not match tensor: " + tensor.name);
        bounded->tensors[candidate.tensor].row_source = candidate.file;
    }
    // A table the request puts on the devices reads nothing from its file and one in host memory holds all its rows whatever the host budget, so only the others hold hot rows.
    const auto hold_tables = [&] {
        if (request.lookup_storage == LookupStorage::host)
            for (const LookupCandidate& c : candidates) c.file->hold_all();
        else if (request.lookup_storage != LookupStorage::device)
            hold_rows(plan, candidates, request.host_budget, host_room, experts_mapped ? std::min(routed_ffn_bytes(weights, plan, request, true), request.expert_host.value_or(SIZE_MAX)) : 0);
    };
    hold_tables();
    // A width the model's shards cannot take is refused by its name here, before the fit reads a member's shards, and so is a malformed split.
    shard::check_plan(plan, weights.tensors, request.width);
    check_split(backends.size() / request.width, request.shares);
    // A caller other than a server that names no chunk takes the widest pass every backend reads faster (Backend::prompt_rows_most, else Backend::prompt_rows) above the default.
    // `narrower` holds its halves down to the smallest chunk they prefer, in falling order, and fitted_kv keeps the first at which the whole request fits (docs/src/model-place.md, the prompt chunk).
    int preferred = 0;
    std::vector<int> narrower;
    PreferredPass pass;
    if (request.ubatch <= 0 && !request.slots) {
        size_t rows = SIZE_MAX, alone = SIZE_MAX, most = SIZE_MAX;
        const size_t stages = std::max<size_t>(1, backends.size() / std::max<size_t>(1, request.width));
        for (const auto& b : backends) {
            rows = std::min(rows, b ? b->prompt_rows(request.width, stages) : 0);
            alone = std::min(alone, b ? b->prompt_rows(1, stages) : 0);
            most = std::min(most, b ? b->prompt_rows_most(request.width, stages) : 0);
        }
        if (rows > kDefaultUbatch && rows <= size_t(std::numeric_limits<int32_t>::max())) preferred = int(rows), pass.rows = rows;
        // Not beside an expert cache, whose slots take what the split leaves a device (cached_slots): a wider pass would take their room.
        if (preferred && !request.expert_cache && most > rows && most <= size_t(std::numeric_limits<int32_t>::max())) {
            for (size_t half = most / 2; half > rows; half /= 2) narrower.push_back(int(half));
            narrower.push_back(preferred);
            preferred = int(most);
        }
        if (preferred && alone > kDefaultUbatch && alone < rows) narrower.push_back(int(alone));
    }
    // An expert cache prefers a wide chunk whatever its devices prefer, a server's included, and tries half of it before the default, so a chunk nobody named never refuses a model.
    if (request.ubatch <= 0 && request.expert_cache) {
        if (!preferred) preferred = kCachedUbatch;
        pass.rows = size_t(preferred);
        if (narrower.empty() && preferred / 2 > kDefaultUbatch) narrower.push_back(preferred / 2);
    }
    const bool prefers = preferred != 0;
    if (prefers) request.ubatch = preferred;
    order_members(backends, request, sum_width(plan));
    // A model without routed layers has no experts to put on the CPU, so every placement refuses the flags, on the CPU as beside a device.
    const std::string experts_flag = request.cpu_moe < 0 ? "--cpu-moe" : "--n-cpu-moe";
    if (request.cpu_moe && std::none_of(plan.layers.begin(), plan.layers.end(), [](const LayerPlan& l) { return l.routed; }))
        throw std::runtime_error(experts_flag + ": the model has no expert layers");
    if (request.cpu_moe && std::any_of(plan.layers.begin(), plan.layers.end(), [](const LayerPlan& l) { return l.ffn_reads_state; }))
        throw std::runtime_error(experts_flag + ": the model's feed-forward parts read their layers' state slots, so they run beside their mixers");
    // The CPU alone already runs every expert, so the flags would move none.
    if (request.cpu_moe && backends.size() == 1 && backends[0] && backends[0]->is_cpu() && request.shares.empty())
        throw std::runtime_error(experts_flag + ": the experts already run on the CPU, the only device; list a Vulkan, ROCm or CUDA device");
    // A storage policy places the tables an architecture declares, so a model without any refuses one rather than ignoring it.
    if (request.lookup_storage != LookupStorage::automatic && std::none_of(plan.layers.begin(), plan.layers.end(), [](const LayerPlan& l) { return l.lookup.has_value(); }))
        throw std::runtime_error(std::string("--lookup-storage ") + lookup_storage_name(request.lookup_storage) + ": the model has no lookup tables");
    // A storage has the blocks the budget fills at its backend's block size and each history takes whole ones, so the request's histories are counted in each backend's blocks.
    // The budget becomes what they take in the largest blocks where none is given or any storage would fall short of it, and no history counts beyond the model's context.
    if (request.histories) {
        const size_t budget = kv_tokens(plan, options), tokens = std::min(request.history_tokens, plan.context_length);
        size_t held = 0;
        bool short_of = false;
        for (const auto& b : backends) {
            if (!b) throw std::runtime_error("inference: missing backend");
            const size_t bt = b->kv_layout().block_tokens;
            const size_t blocks = backend::size_mul(request.histories, backend::blocks_for(tokens, bt));
            short_of = short_of || blocks > backend::blocks_for(budget, bt);
            held = std::max(held, backend::size_mul(blocks, bt));
        }
        if (short_of || !options.kv_tokens) options.kv_tokens = held;
    }
    PlannedModel placed;
    placed.architecture = plan;
    placed.expert_cache = request.expert_cache;
    placed.expert_leftover = request.expert_leftover;
    placed.lookups.assign(candidates.size(), LookupStorage::file);
    if (request.lookup_storage == LookupStorage::device || request.lookup_storage == LookupStorage::host)
        for (size_t i = 0; i < candidates.size(); ++i) {
            store_lookup(bounded->tensors[candidates[i].tensor], request.lookup_storage, candidates[i].file);
            placed.lookups[i] = request.lookup_storage;
        }
    std::optional<ModelWeights> resident;
    if (!candidates.empty() && request.lookup_storage == LookupStorage::automatic) {
        resident = weights;
        for (const LookupCandidate& candidate : candidates) resident->tensors[candidate.tensor].row_source.reset();
    }
    // A lookup's host admission counts the expert payload the host holds beside the device as well; experts read from their file under the expert cache count nothing.
    size_t host_experts = 0;
    if (adds_host_for_experts(backends, request) && !experts_mapped) {
        host_experts = routed_ffn_bytes(weights, plan, request, true);
        // The host's experts and the expert cache's rings stay in host memory for the model's life, so a host without room for both is refused before any split is tried.
        const size_t rings = expert_rings(weights, plan, request, backends.size());
        if (host_room && backend::size_add(host_experts, rings) > *host_room)
            throw std::runtime_error(experts_flag + ": the host holds " + std::to_string(host_experts) + " of the model's " + std::to_string(routed_ffn_bytes(weights, plan, request, false)) +
                                     " expert bytes and " + std::to_string(rings) + " bytes of expert-cache rings, but has " + std::to_string(*host_room) +
                                     " bytes free; give the CPU fewer layers or add devices");
    }
    backend::BackendPtr host;
    std::vector<backend::BackendPtr> all = backends;
    // The names of `backends`, which every reading of their memory takes, and of `all`.
    const std::vector<std::string>& names = request.names;
    std::vector<std::string> all_names = names;
    if (adds_host_for_experts(backends, request)) {
        host = backend::make_cpu_backend();
        all.insert(all.begin(), host);
        all_names.insert(all_names.begin(), "cpu");
    }
    DtypePlan dtype = resolve_dtype(weights.declared_dtype, all, all_names, request.dtype);
    options.dtype = dtype.effective;
    options.device_dtypes.clear();
    for (const auto& d : dtype.devices) options.device_dtypes.push_back(d.effective);
    // Each device knows its dtype before the fit prices its matrices, and whether it may make repacks or copies (Backend::set_run_dtype).
    const auto tell = [&](bool copies) {
        bool any = false;
        for (size_t i = 0; i < all.size(); ++i) {
            all[i]->set_repack_budget(SIZE_MAX);
            any = all[i]->set_run_dtype(dtype.devices[i].effective, copies) || any;
        }
        return any;
    };
    // Collect tensors that at least one role marks for repack, so unmarked loads never probe resident_bytes for a repack.
    std::vector<std::pair<size_t, backend::MatrixReader>> marked_tensors;
    {
        std::vector<bool> seen(weights.tensors.size(), false);
        const auto add_roles = [&](const std::vector<Role>& rs) {
            for (const Role& r : rs)
                if (r.kind == RoleKind::matrix && r.repack && r.tensor && *r.tensor < seen.size() && !seen[*r.tensor]) {
                    seen[*r.tensor] = true;
                    marked_tensors.push_back({*r.tensor, r.reader});
                }
        };
        add_roles(plan.pass);
        for (const LayerPlan& l : plan.layers) add_roles(l.roles);
        if (plan.drafter) add_roles(plan.drafter->roles);
    }
    // Detect whether any device prices any marked matrix above what it keeps without a repack when repacks/copies are enabled.
    bool has_repack_cost = false;
    if (options.copies && !marked_tensors.empty()) {
        tell(true);
        for (const auto& [ti, reader] : marked_tensors) {
            const TensorView& t = weights.tensors[ti];
            if (t.shape.size() < 2) continue;
            size_t rows = 1;
            for (size_t d = 1; d < t.shape.size(); ++d) rows *= size_t(t.shape[d]);
            for (const backend::BackendPtr& b : all)
                if (b && b->resident_bytes(t.type, size_t(t.shape[0]), rows, t.bytes, true, true, reader) != b->resident_bytes(t.type, size_t(t.shape[0]), rows, t.bytes, true)) {
                    has_repack_cost = true;
                    break;
                }
            if (has_repack_cost) break;
        }
    }
    if (!options.copies) tell(false);
    // The fitted budget's reading of the devices is the one the split places its layers by, so both see the same settled memory.
    std::vector<DeviceBudget> budgets;
    const size_t asked = kv_tokens(plan, options);
    // A split defers the fit's wait for level memory to its own check below, made with the lookup tables' storage and the expert slots where it has any.
    bool deferred = true;
    const bool defers = deferred;
    const int unfitted_chunk = preferred;
    const ModelOptions unfitted = options;
    CommitFit commit{commit_room.now, commit_room.grow};
    const auto fit_kv = [&](const PlacementRequest& r, const ModelOptions& o) {
        commit = CommitFit{commit_room.now, commit_room.grow};
        return fitted_kv(bounded ? *bounded : weights, plan, backends, r, o, &placed.checkpoint_kv_tokens, &budgets, &placed.kv_kept_context, host_experts,
                         resident ? &*resident : nullptr, host_room, preferred ? &preferred : nullptr, deferred ? &deferred : nullptr, narrower, quiet, &commit, request.kv_auto ? nullptr : &pass);
    };
    // An automatic budget would fill the memory a table on the devices takes, so the tables are chosen first beside a budget of the floor, and the budget then fills what they leave (below).
    bool tables_first = false;
    const auto fit_for = [&](const ModelOptions& base) {
        deferred = defers, preferred = unfitted_chunk;
        tables_first = request.kv_auto && !candidates.empty() && request.lookup_storage != LookupStorage::file;
        if (tables_first) {
            PlacementRequest floor_request = request;
            floor_request.kv_auto = false;
            ModelOptions at_floor = base;
            at_floor.kv_tokens = std::max(at_floor.kv_tokens, std::min(plan.context_length, kLookupKvFloor));
            // A floor that refuses, as drafting beside it may where the automatic budget would only take fewer tokens, leaves the tables to the budget's remainder as before.
            try {
                return fit_kv(floor_request, at_floor);
            } catch (const std::runtime_error&) {
                tables_first = false;
                placed.kv_kept_context.clear();
                preferred = unfitted_chunk;
            }
        }
        return fit_kv(request, base);
    };
    // Generic rule: size pass rows, activations, KV, checkpoints and marks with the generic layout first so no repack or side copy can ever shrink them.
    // Whole-model repacks/copies are kept when they preserve every generic fit metric; otherwise the generic fit stands and leftover room per device bounds them per tensor.
    bool partial_copies = false;
    std::optional<ModelOptions> fitted;
    if (!has_repack_cost) {
        fitted = fit_for(unfitted);
    } else {
        tell(false);
        ModelOptions bare_opt = unfitted;
        bare_opt.copies = false;
        const ModelOptions bare = fit_for(bare_opt);
        const size_t bare_kv = kv_tokens(plan, bare);
        const size_t bare_checkpoint = placed.checkpoint_kv_tokens;
        const std::vector<DeviceBudget> bare_budgets = budgets;
        const std::string bare_context = placed.kv_kept_context;
        const CommitFit bare_commit = commit;
        const int bare_chunk = preferred;
        const bool bare_deferred = deferred, bare_tables = tables_first;
        tell(true);
        hold_tables();
        std::optional<ModelOptions> with;
        try {
            with = fit_for(unfitted);
        } catch (const std::runtime_error&) {
        }
        const bool intact = with && kv_tokens(plan, *with) >= bare_kv && preferred >= bare_chunk &&
                            with->checkpoint_slots >= bare.checkpoint_slots && with->mark_slots >= bare.mark_slots;
        if (intact) {
            fitted = with;
            fitted->copies = true;
        } else {
            tell(false);
            fitted = bare;
            fitted->copies = false;
            placed.checkpoint_kv_tokens = bare_checkpoint, budgets = bare_budgets, placed.kv_kept_context = bare_context, commit = bare_commit;
            preferred = bare_chunk, deferred = bare_deferred, tables_first = bare_tables;
            // The copies take what the split leaves free, to the byte, so this fit stands on settled memory too, read again since `bare_budgets` came before the wait of the fit above.
            if (deferred) {
                budgets = budgets_for(backends, names);
                settle(budgets, backends, names, [] { return true; }, true, quiet);
                deferred = false;
            }
            hold_tables();
            partial_copies = true;
        }
    }
    options = *fitted;
    if (prefers) request.ubatch = preferred;
    placed.ubatch = request.ubatch;
    const bool narrowed = prefers && size_t(pass_ubatch(placed.ubatch)) < pass.rows;
    placed.kv_cut = kv_tokens(plan, options) < asked;
    // A device expert cache's rings take host memory beside every split; its slots take what the split leaves each device (cached_slots).
    const size_t rings = adds_host_for_experts(backends, request) ? expert_rings(weights, plan, request, backends.size()) : 0;
    const auto split_room = [&] { return host_room ? std::optional<size_t>(*host_room > rings ? *host_room - rings : 0) : std::nullopt; };
    // The commit of the split that stands, and the device memory placed after the fit asked for it: slots past one a cached layer, held rows, the copies that guess layers, and product copies.
    const auto count_commit = [&](const LayerSplit& split, const std::vector<DeviceBudget>& devices) {
        commit.devices = split_commit(split, devices, request, false);
        commit.taken = split_commit(split, devices, request);
    };
    size_t placed_late = 0;
    // The slots, their homes and the rows a pass holds, the held rows' host memory inside what the split leaves the host (held_host).
    // Where a held pass crosses a buffer at a time, the split's handoff buffers, counted at the fitted rows, go down to the rows a crossing takes (Placement::crossing_rows).
    const auto cache_slots = [&](Placement& place, LayerSplit& split, const std::vector<DeviceBudget>& devices) {
        std::vector<size_t> used;
        for (size_t d = 0; d < split.stages.size(); ++d)
            if (!split.stages[d].runs.empty()) used.push_back(d);
        const bool chunks = passes_hold(plan, request) && crosses_in_chunks(request, split, devices, used);
        const size_t fitted = fitted_rows(request), row = backend::size_mul(handoff_width(plan), sizeof(float));
        const Crossing whole{(size_t)pass_ubatch(request.ubatch), 0};
        // Bytes the buffers of `c` take less than the fitted ones.
        const auto spare = [&](const Crossing& c) {
            const size_t taken = backend::size_add(backend::size_mul(split.handoff_row, std::min(fitted, c.rows)), backend::size_mul(split.handoff_row / handoff_buffers(request.slots, true), c.wide)), all = backend::size_mul(split.handoff_row, fitted);
            return all - std::min(all, taken);
        };
        // With several passes in flight a prompt's pass past a small buffer crosses in a wide one, so none waits for the next stage; where that saves nothing the buffers stay a ubatch's.
        const auto crossing = [&](size_t replies) {
            Crossing c{crossing_rows(request.crossing_bytes, row, whole.rows, std::max(reply_rows(request), replies)), 0};
            if (request.slots > 1 && c.rows < whole.rows) c.wide = fitted;
            return spare(c) > spare(whole) ? c : whole;
        };
        std::optional<size_t> room = split_room();
        if (room && chunks) *room = backend::size_add(*room, spare(crossing(reply_rows(request) ? kJoinRows : 0)));
        ExpertPlaces at = place_experts(weights, plan, request, split, devices, kv_tokens(plan, options), experts_mapped, room ? std::optional<size_t>(*room > split.host ? *room - split.host : 0) : std::nullopt);
        place.expert_slots = std::move(at.slots), place.homes = std::move(at.homes), place.home_picks = at.share, place.home_cover = std::move(at.cover);
        place.held_rows = at.held, place.step_rows = at.step, place.join_rows = at.join, place.held_kept = at.kept, place.beside_rows = beside_rows(request);
        // The CPU of the experts is device 0 of the placement, before the split's.
        place.lends.assign(1, 0);
        place.lends.insert(place.lends.end(), at.lends.begin(), at.lends.end());
        place.guess_room.assign(1, SIZE_MAX);
        place.guess_room.insert(place.guess_room.end(), at.guess_room.begin(), at.guess_room.end());
        if (experts_mapped) plans_expert_tier(request, place);
        place.held_host = held_host(plan, request, split, devices, place.held_rows, (size_t)pass_ubatch(request.ubatch));
        if (chunks && place.held_rows) {
            const Crossing c = crossing(place.join_rows);
            place.crossing_rows = c.rows, place.wide_rows = c.wide;
            const size_t less = spare(c);
            split.host -= less, split.host_passes -= less;
        }
        place.passes_host = request.slots ? backend::size_add(split.host_passes, place.held_host) : 0;
        if (!commit.room) return;
        // The split holds one slot a cached layer (reserve_slot), and the count is of this call alone, since slots_at tries slots before the ones that stand.
        count_commit(split, devices);
        placed_late = 0;
        size_t expert = 0;
        expert_slots(weights, plan, request, &expert);
        for (const size_t d : used) {
            // The bytes of one member, which every member of a tensor group takes.
            const auto late = [&](size_t bytes) { placed_late = backend::size_add(placed_late, backend::size_mul(bytes, request.width)); };
            const auto bytes = [&](size_t n) { return layer_slots_bytes(weights, plan, request, devices[d], expert, n); };
            for (const auto& [f, c] : split.stages[d].runs)
                for (size_t l = size_t(f); l < size_t(f + c); ++l)
                    if (const size_t n = place.expert_slots[l]) late(bytes(n) - bytes(1));
            late(place.held_kept);
            if (place.join_rows) late(join_bytes(plan, split.stages[d], devices[d], place.join_rows, reply_rows(request)));
            if (place.guess_room[d + 1] != SIZE_MAX) late(place.guess_room[d + 1]);
        }
    };
    // The expert slots of `split` at `reading` with what a pass holds beside them, for a choice to compare; empty without slots, and it throws where the fewest do not fit.
    const bool slotted = adds_host_for_experts(backends, request) && request.expert_cache;
    if (slotted)
        for (const backend::BackendPtr& b : backends) require_expert_cache(*b);
    const auto slots_at = [&](LayerSplit split, const std::vector<DeviceBudget>& reading) {
        Placement p;
        if (slotted) cache_slots(p, split, group_budgets(reading, request.width, sum_width(plan)));
        return p;
    };
    const auto same_slots = [](const Placement& a, const Placement& b) {
        const auto of = [](const Placement& p) { return std::tie(p.expert_slots, p.homes, p.held_rows, p.step_rows, p.join_rows, p.lends, p.guess_room, p.crossing_rows, p.wide_rows, p.held_host); };
        return of(a) == of(b);
    };
    // All choices use the baseline fit's KV budget and the same reading of free memory; a table read from its file costs only its row staging.
    std::optional<LayerSplit> selected;
    if (!candidates.empty()) {
        ModelPlan held = adds_host_for_experts(backends, request) ? device_held_plan(plan, request) : plan;
        // A group's table on the devices is a whole copy on each member where that fits, else split by rows (Model::group_lookup).
        const auto split_rows = [&](size_t i, bool split) {
            for (ModelPlan* each : {&plan, &held, &placed.architecture})
                for (LayerPlan& layer : each->layers)
                    for (Role& role : layer.roles)
                        if (layer.lookup && role.id == layer.lookup->role && role.tensor == candidates[i].tensor) {
                            ShardSection rows{role.out, 1, 1, "lookup rows"};
                            rows.uneven = true;
                            role.shard = split ? Shard{Axis::rows, {rows}} : Shard{};
                        }
        };
        const auto lookup_footprint = [&] {
            ModelWeights choice = *bounded;
            for (size_t i = 0; i < candidates.size(); ++i) store_lookup(choice.tensors[candidates[i].tensor], placed.lookups[i], candidates[i].file);
            Footprint fp = fit_footprint(choice, held, options, request);
            if (adds_host_for_experts(backends, request)) reserve_slot(fp, choice, plan, request);
            fp.host_state = backend::size_add(fp.host_state, host_experts);
            return fp;
        };
        std::string why;
        const auto fits = [&] {
            try {
                selected = split_layers(lookup_footprint(), group_budgets(budgets, request.width, sum_width(plan)), fitted_rows(request), request.shares,
                                        split_room(), std::max<size_t>(1, request.slots), request.logit_rows ? std::optional<size_t>(request.logit_rows) : std::nullopt,
                                        reply_rows(request), request.rounds, one_sequence(request));
                return true;
            } catch (const std::runtime_error& e) {
                selected.reset();
                why = e.what();
                return false;
            }
        };
        // A table in host memory takes the host's free memory beside the given host budget, which a server keeps for evicted prefixes, and beside what the host keeps free (host_kept); a host that states no free memory holds none.
        const auto host_fits = [&](const std::function<bool()>& probe) {
            const size_t budget = request.host_budget.value_or(0);
            if (!host_room || budget >= *host_room) return false;
            const std::optional<size_t> room = host_room;
            const size_t left = *host_room - budget, kept = host_kept(*host_room);
            host_room = left > kept ? left - kept : 0;
            const bool ok = probe();
            host_room = room;
            return ok;
        };
        // Where the system states a commit room (Windows), every allocation of the fitted split takes it, a GPU device's too (docs/CLI.md, Bounded lookup tables), beside the host budget.
        // A table goes to host memory or the devices only where that room holds the split with it; its file takes none.
        std::vector<LayerSplit> refused_splits;   // the splits it refused
        const auto commits = [&] {
            if (!commit_room.now || !selected) return true;
            const size_t need = split_commit(*selected, group_budgets(budgets, request.width, sum_width(plan)), request);
            size_t room = *commit_room.now;
            if (need > core::commit_usable(room) && commit_room.grow) room = std::max(room, commit_room.grow(core::commit_for(need)));
            if (need <= core::commit_usable(room)) return true;
            why = "the split takes " + std::to_string(need) + " bytes of system commit, a device's memory included, and the system can commit " + std::to_string(room);
            refused_splits.push_back(*selected);
            return false;
        };
        // Why host memory did not hold the last table `in_host` tried.
        std::string host_short;
        const auto in_host = [&](size_t i) {
            const size_t store = candidates[i].file->store_bytes();
            const size_t budget = request.host_budget.value_or(0);
            placed.lookups[i] = LookupStorage::host;
            candidates[i].file->hold_all();
            const bool held = host_fits(fits);
            if (held && commits()) return true;
            host_short = held ? why
                         : !host_room ? std::string("the host states no free memory")
                         : budget >= *host_room ? "a host budget of " + std::to_string(budget) + " bytes takes its " + std::to_string(*host_room) + " free bytes"
                                                : why + ", where " + std::to_string(host_kept(*host_room)) + " bytes of the host's free memory stay free";
            placed.lookups[i] = LookupStorage::file;
            candidates[i].file->hold(store);
            return false;
        };
        const auto on_devices = [&](size_t i) {
            if (request.width > 1) {
                split_rows(i, false);
                if (fits()) return true;
                split_rows(i, true);
            }
            return fits();
        };
        // A host whose budget has no room for the tables' hot rows reads every row from the file, holding none; where the fit fails without them too, they were not why, and the tables keep them.
        const auto without_rows = [&] {
            std::vector<size_t> held(candidates.size());
            bool any = false;
            for (size_t i = 0; i < candidates.size(); ++i) {
                held[i] = candidates[i].file->store_bytes();
                any = any || held[i];
            }
            if (!any) return false;
            for (size_t i = 0; i < candidates.size(); ++i) candidates[i].file->hold(0);
            if (fits()) return true;
            for (size_t i = 0; i < candidates.size(); ++i) candidates[i].file->hold(held[i]);
            return false;
        };
        // With experts in slots a table on the devices takes slots from them, so it goes to its file where its rows are fewer bytes a generated token than the experts that lose theirs; both are read from the model file.
        const auto from_file = [&](size_t i) {
            if (!request.expert_cache || !adds_host_for_experts(backends, request)) return false;
            const auto missed = [&] {
                return missed_bytes(weights, plan, request, *selected, group_budgets(budgets, request.width, sum_width(plan)), pass_widths(lookup_footprint(), 1, 1, false, 0).routed,
                                    kv_tokens(plan, options), experts_mapped);
            };
            const double beside = missed();
            std::vector<size_t> held;
            for (const LookupCandidate& c : candidates) held.push_back(c.file->store_bytes());
            split_rows(i, false);
            placed.lookups[i] = LookupStorage::file;
            if (fits() || without_rows()) {
                size_t rows = 0;
                for (const LayerPlan& layer : plan.layers)
                    if (layer.lookup)
                        for (const Role& role : layer.roles)
                            if (role.id == layer.lookup->role && role.tensor == candidates[i].tensor) rows += layer.lookup->rows;
                const double read = double(rows) * double(candidates[i].file->row_bytes());
                const double left = missed();
                if (left + read < beside) {
                    placed.lookup_why[i] = "on the devices it leaves " + std::to_string(size_t(beside)) + " bytes of experts a generated token without a slot, and from its file " +
                                           std::to_string(size_t(left)) + " beside " + std::to_string(size_t(read)) + " of its rows";
                    return true;
                }
            }
            for (size_t c = 0; c < candidates.size(); ++c) candidates[c].file->hold(held[c]);
            placed.lookups[i] = LookupStorage::device;
            if (!on_devices(i)) throw std::logic_error("placement: an unchanged device lookup fit failed");
            return false;
        };
        // Host staging can be the limiting budget even where the resident table costs more device memory.
        const auto initial_fit = [&] {
            if (fits()) return true;
            if (request.lookup_storage == LookupStorage::automatic) {
                const auto previous = placed.lookups;
                placed.lookups.assign(candidates.size(), LookupStorage::device);
                if (fits()) return true;
                placed.lookups = previous;
            }
            return without_rows();
        };
        const auto choose = [&] {
            initial_fit();
            if (!selected)
                throw std::runtime_error("placement: lookup storage " + std::string(lookup_storage_name(request.lookup_storage)) +
                                         " does not fit beside the KV budget of " + std::to_string(kv_tokens(plan, options)) + " tokens (" + why + ")");
            // `automatic` takes host memory first where a device has memory of its own, leaving the devices their memory (docs/CLI.md, Bounded lookup tables), then the devices, then the file.
            // Where every device's memory is the host's, a table on them is already in host memory and read in place, so the devices come first and host memory second.
            const bool host_first = std::any_of(backends.begin(), backends.end(), [](const backend::BackendPtr& b) { return b && !b->is_cpu() && !b->memory_is_host(); });
            if (request.lookup_storage == LookupStorage::automatic) {
                placed.lookup_why.assign(candidates.size(), {});
                const std::string in_host_why = "the host's free memory less a host budget of " + std::to_string(request.host_budget.value_or(0)) + " bytes holds it";
                for (size_t i = 0; i < candidates.size(); ++i) {
                    split_rows(i, false);
                    if (host_first && in_host(i)) {
                        placed.lookup_why[i] = in_host_why;
                        continue;
                    }
                    const std::string not_host = host_first ? "host memory does not hold it: " + host_short + "; " : "";
                    placed.lookups[i] = LookupStorage::device;
                    if (on_devices(i) && commits()) {
                        if (from_file(i)) placed.lookup_why[i] = not_host + placed.lookup_why[i];
                        else if (host_first) placed.lookup_why[i] = "host memory does not hold it: " + host_short;
                        continue;
                    }
                    // A preferred chunk gives way to each narrower one and then the default before a table goes to its file, since the device read outruns the larger chunk.
                    if (prefers && request.ubatch > int(kDefaultUbatch)) {
                        const int preferred_chunk = request.ubatch;
                        const std::string at_preferred = why;
                        std::vector<int> steps = narrower;
                        steps.push_back(0);
                        bool held = false;
                        for (size_t at = 0; at < steps.size() && !held; ++at) {
                            if (steps[at] >= preferred_chunk) continue;
                            request.ubatch = steps[at];
                            held = on_devices(i) && commits();
                        }
                        if (held) {
                            placed.ubatch = request.ubatch;
                            placed.lookup_why[i] = not_host + (request.ubatch ? "at a chunk of " + std::to_string(request.ubatch) : "at the default chunk of " + std::to_string(kDefaultUbatch)) + " rows, not " +
                                                   std::to_string(preferred_chunk) + ": " + at_preferred;
                            continue;
                        }
                        request.ubatch = preferred_chunk;
                    }
                    const std::string short_of = "no device holds it " + std::string(tables_first ? "beside the automatic KV floor" : "beside the KV budget") + " of " +
                                                 std::to_string(kv_tokens(plan, options)) + " tokens: " + why;
                    split_rows(i, false);
                    if (!host_first && in_host(i)) {
                        placed.lookup_why[i] = in_host_why + ", and " + short_of;
                        continue;
                    }
                    placed.lookup_why[i] = not_host + short_of;
                    placed.lookups[i] = LookupStorage::file;
                    if (!fits()) throw std::logic_error("placement: an unchanged bounded lookup fit failed");
                }
            } else {
                placed.lookups.assign(candidates.size(), request.lookup_storage);
                bool held_all = true;
                if (request.lookup_storage == LookupStorage::device)
                    for (size_t i = 0; i < candidates.size(); ++i) held_all = on_devices(i) && held_all;
                if (!held_all || (!fits() && !without_rows()))
                    throw std::runtime_error("placement: lookup storage " + std::string(lookup_storage_name(request.lookup_storage)) +
                                             " does not fit beside the KV budget of " + std::to_string(kv_tokens(plan, options)) + " tokens (" + why + ")");
            }
            // A table on the devices reads nothing from its file, so it holds no rows in host memory; one in host memory holds them all.
            // Neither a host nor a file table is split by rows over a tensor group: each member copies its rows through the table's WeightRows.
            for (size_t i = 0; i < candidates.size(); ++i) {
                if (placed.lookups[i] == LookupStorage::device) {
                    candidates[i].file->hold(0);
                    continue;
                }
                if (placed.lookups[i] == LookupStorage::host) candidates[i].file->hold_all();
                split_rows(i, false);
            }
        };
        if (!deferred) {
            choose();
        } else {
            // What a split commits follows its layers, so an option the commit room refused has to be refused at the same split.
            const ModelPlan plan_before = plan, held_before = held, architecture_before = placed.architecture;
            const std::vector<LookupStorage> lookups_before = placed.lookups;
            const std::vector<std::string> why_before = placed.lookup_why;
            const int ubatch_before = request.ubatch, placed_ubatch_before = placed.ubatch;
            const auto choose_at = [&](const std::vector<DeviceBudget>& at) {
                budgets = at, plan = plan_before, held = held_before, placed.architecture = architecture_before;
                placed.lookups = lookups_before, placed.lookup_why = why_before, request.ubatch = ubatch_before, placed.ubatch = placed_ubatch_before;
                hold_tables();
                refused_splits.clear();
                choose();
            };
            struct Choice {
                std::vector<LookupStorage> lookups;
                std::vector<Axis> axes;
                std::vector<size_t> held;
                int ubatch;
                LayerSplit split;
                std::vector<LayerSplit> refused_splits;
                Placement slots;
            };
            const auto same = [&](const Choice& a, const Choice& b) {
                return a.lookups == b.lookups && a.axes == b.axes && a.held == b.held && a.ubatch == b.ubatch && a.split == b.split && a.refused_splits == b.refused_splits && same_slots(a.slots, b.slots);
            };
            std::exception_ptr refused;
            const auto chosen_at = [&](const std::vector<DeviceBudget>& at) -> std::optional<Choice> {
                Placement slots;
                try {
                    choose_at(at);
                    slots = slots_at(*selected, at);
                } catch (const std::runtime_error&) {
                    refused = std::current_exception();
                    return std::nullopt;
                }
                Choice c{placed.lookups, {}, {}, request.ubatch, *selected, refused_splits, std::move(slots)};
                for (const LayerPlan& layer : plan.layers)
                    for (const Role& role : layer.roles)
                        if (layer.lookup && role.id == layer.lookup->role) c.axes.push_back(role.shard.axis);
                for (const LookupCandidate& l : candidates) c.held.push_back(l.file->store_bytes());
                return c;
            };
            std::vector<DeviceBudget> level = budgets;
            if (!choose_deferred(level, backends, names, quiet, chosen_at, same)) std::rethrow_exception(refused);
            deferred = false;
        }
        // The automatic budget then fills what the chosen tables leave; the floor stands where it cannot be fitted again.
        const auto fill = [&] {
            ModelWeights chosen = *bounded;
            for (size_t i = 0; i < candidates.size(); ++i) store_lookup(chosen.tensors[candidates[i].tensor], placed.lookups[i], candidates[i].file);
            const ModelOptions floored = options;
            const std::vector<DeviceBudget> floor_read = budgets;
            const size_t floor_checkpoints = placed.checkpoint_kv_tokens;
            const std::string floor_context = placed.kv_kept_context;
            const int floor_chunk = preferred;
            // Where the split at the floor fits the commit room, the filled budget keeps to it from that floor, and else from the model's context.
            const CommitFit floor_commit = commit;
            commit = CommitFit{commit_room.now, commit_room.grow, 0, commits() ? kv_tokens(plan, floored) : 0};
            try {
                options = fitted_kv(chosen, plan, backends, request, unfitted, &placed.checkpoint_kv_tokens, &budgets, &placed.kv_kept_context, host_experts,
                                    nullptr, host_room, preferred ? &preferred : nullptr, nullptr, narrower, quiet, &commit);
                // The fit reads the options as given before the fallback, so the resolved dtypes and the copies choice carry over.
                options.dtype = floored.dtype;
                options.device_dtypes = floored.device_dtypes;
                options.copies = floored.copies;
                if (kv_tokens(plan, options) < kv_tokens(plan, floored) || !fits()) throw std::runtime_error("the filled budget does not hold the chosen tables");
            } catch (const std::runtime_error&) {
                options = floored;
                budgets = floor_read;
                placed.checkpoint_kv_tokens = floor_checkpoints;
                placed.kv_kept_context = floor_context;
                commit = floor_commit;
                preferred = floor_chunk;
                if (!fits()) throw std::logic_error("placement: an unchanged lookup fit at the KV floor failed");
            }
            placed.kv_cut = kv_tokens(plan, options) < asked;
            if (placed.lookup_why.size() != candidates.size()) placed.lookup_why.assign(candidates.size(), {});
            for (size_t i = 0; i < candidates.size(); ++i)
                if (placed.lookups[i] == LookupStorage::device)
                    placed.lookup_why[i] += (placed.lookup_why[i].empty() ? "" : "; ") + std::string("placed before the automatic KV budget, beside a floor of ") +
                                            std::to_string(kv_tokens(plan, floored)) + " tokens";
        };
        if (tables_first) fill();
        // A table a named `device` keeps on the devices is probed in host memory, and where its stage then runs more layers than the pace band of the split with it there, the load line gives both splits (docs/MULTI-DEVICE.md, Placement and balance).
        // `automatic` puts a table on devices with memory of their own only where host memory does not hold it, and moving one off the host's own memory frees none, so it has nothing to probe.
        bool probed = false;
        for (size_t i = 0; i < candidates.size() && request.lookup_storage == LookupStorage::device; ++i) {
            probed = true;
            if (!fits()) throw std::logic_error("placement: an unchanged device lookup fit failed");
            const LayerSplit with = *selected;
            placed.lookups[i] = LookupStorage::host;
            split_rows(i, false);
            candidates[i].file->hold_all();
            if (host_fits(fits) && with.busiest() > pace_cap(selected->busiest())) {
                if (placed.lookup_why.size() != candidates.size()) placed.lookup_why.assign(candidates.size(), {});
                placed.lookup_why[i] = "as --lookup-storage device names, at a layer split of " + with.counts() + " with it on the devices and " + selected->counts() +
                                       " with it in host memory";
            }
            placed.lookups[i] = LookupStorage::device;
            candidates[i].file->hold(0);
            if (!on_devices(i)) throw std::logic_error("placement: an unchanged device lookup fit failed");
        }
        if (probed && !fits()) throw std::logic_error("placement: the chosen lookup storage does not fit");
        // The KV fit counted the tables as read from their files, and the hold is cut to the devices' share, so that share is taken again from the split that stands.
        if (commit_room.now && selected) count_commit(*selected, group_budgets(budgets, request.width, sum_width(plan)));
    }
    const bool experts_host = adds_host_for_experts(backends, request);
    if (backends.size() > 1 || !request.shares.empty()) {
        // The experts go to a CPU placed before the devices, so a CPU listed among them would hold layers of its own beside them.
        if (request.cpu_moe && !experts_host)
            throw std::runtime_error(experts_flag + ": not with the CPU as a device of a split; list the devices without the CPU");
        const size_t rows = fitted_rows(request);
        Footprint fp = fit_footprint(weights, experts_host ? device_held_plan(plan, request) : plan, options, request);
        if (experts_host) reserve_slot(fp, weights, plan, request);
        fp.host_state = backend::size_add(fp.host_state, host_experts);
        std::optional<LayerSplit> split;
        std::exception_ptr refused;
        const auto split_at = [&](const std::vector<DeviceBudget>& reading) {
            const std::vector<DeviceBudget> at = group_budgets(reading, request.width, sum_width(plan));
            return split_layers(fp, at, rows, request.shares, split_room(), request.slots, request.logit_rows ? std::optional<size_t>(request.logit_rows) : std::nullopt,
                                reply_rows(request), request.rounds, one_sequence(request));
        };
        struct Fit {
            LayerSplit split;
            Placement slots;
        };
        const auto fit = [&](const std::vector<DeviceBudget>& reading) -> std::optional<Fit> {
            try {
                LayerSplit at = split_at(reading);
                Placement slots = deferred ? slots_at(at, reading) : Placement{};
                return Fit{std::move(at), std::move(slots)};
            } catch (const std::runtime_error&) {
                refused = std::current_exception();
                return std::nullopt;
            }
        };
        // A split chosen with the lookup tables stands; the KV budget a deferred one was given already holds the whole request.
        if (selected) {
            split = selected;
        } else {
            const auto same = [&](const Fit& a, const Fit& b) { return a.split == b.split && same_slots(a.slots, b.slots); };
            std::optional<Fit> at = deferred ? choose_deferred(budgets, backends, names, quiet, fit, same) : fit(budgets);
            if (!at) std::rethrow_exception(refused);
            split = std::move(at->split);
        }
        selected = split;
        placed.placement = placement_for(*split, request.width);
        placed.placement.event_crossings = one_sequence(request);
        // Beside the CPU added at index 0 every device moves up one, and the first `cpu_moe` routed layers' feed-forward blocks go to the CPU.
        if (experts_host) {
            Placement& place = placed.placement;
            for (int& d : place.mixer_device) ++d;
            for (int& d : place.draft_device) ++d;
            for (size_t l = 0; l < place.ffn_device.size(); ++l) place.ffn_device[l] = ffn_on_host(request, plan.layers, l) ? 0 : place.ffn_device[l] + 1;
            ++place.embed_device;
            ++place.output_device;
            place.stream_from = request.stream_from;
            if (request.expert_cache) cache_slots(place, *split, group_budgets(budgets, request.width, sum_width(plan)));
        }
        placed.plan = split->describe(group_budgets(budgets, request.width, sum_width(plan)), request.width);
    } else if (!experts_host) {
        placed.placement = Placement{};
    } else {
        const size_t n_layer = plan.layers.size();
        Placement place;
        place.mixer_device.assign(n_layer, 1);
        place.ffn_device.assign(n_layer, 1);
        place.embed_device = place.output_device = 1;
        place.stream_from = request.stream_from;
        for (size_t l = 0; l < n_layer; ++l)
            if (ffn_on_host(request, plan.layers, l)) place.ffn_device[l] = 0;
        if (request.expert_cache) {
            // The device's room is what the split of its one stage leaves: the split the lookup tables' storage was chosen at, so a table in host memory or read from its file takes none of it.
            const ModelPlan held = device_held_plan(plan, request);
            const std::vector<DeviceBudget> one = group_budgets(budgets, request.width, sum_width(plan));
            Footprint fp = footprint(weights, held, options, request.width);
            reserve_slot(fp, weights, plan, request);
            fp.host_state = backend::size_add(fp.host_state, host_experts);
            LayerSplit split = selected ? *selected
                                              : split_layers(fp, one, fitted_rows(request), request.shares, split_room(), request.slots,
                                                             request.logit_rows ? std::optional<size_t>(request.logit_rows) : std::nullopt, reply_rows(request),
                                                             request.rounds, one_sequence(request));
            cache_slots(place, split, one);
        }
        placed.placement = std::move(place);
    }
    if (experts_host) {
        if (!placed.placement.homes.empty()) placed.placement.homes_file = std::filesystem::u8path(request.expert_profile).filename().u8string();
        placed.plan += host_experts_line(placed.placement);
    }
    // When whole-model repacks/copies did not fit beside the generic pass rows and KV, grant each device only its leftover headroom after the final generic split.
    if (partial_copies) {
        const size_t width = std::max<size_t>(1, request.width);
        const size_t dev_off = experts_host ? 1 : 0;
        std::vector<size_t> spare(all.size(), 0);
        const auto fill_spare = [&](const LayerSplit& sp, const std::vector<DeviceBudget>& gb) {
            for (size_t st = 0; st < sp.stages.size() && st < gb.size(); ++st) {
                if (!gb[st].bytes) continue;
                const size_t used = backend::size_add(backend::size_add(sp.stages[st].weights, sp.stages[st].cache), sp.stages[st].other);
                const size_t left = *gb[st].bytes > used ? *gb[st].bytes - used : 0;
                for (size_t m = 0; m < width && dev_off + st * width + m < spare.size(); ++m) spare[dev_off + st * width + m] = left;
            }
        };
        if (!(experts_host && request.expert_cache)) {
            const std::vector<DeviceBudget> gb = group_budgets(budgets, width, sum_width(plan));
            if (selected) {
                fill_spare(*selected, gb);
            } else {
                const ModelPlan held = experts_host ? device_held_plan(plan, request) : plan;
                Footprint gfp = fit_footprint(weights, held, options, request);
                if (experts_host) reserve_slot(gfp, weights, plan, request);
                gfp.host_state = backend::size_add(gfp.host_state, host_experts);
                try {
                    const LayerSplit sp = split_layers(gfp, gb, fitted_rows(request), request.shares, split_room(), request.slots,
                                                       request.logit_rows ? std::optional<size_t>(request.logit_rows) : std::nullopt,
                                                       reply_rows(request), request.rounds, one_sequence(request));
                    fill_spare(sp, gb);
                } catch (const std::runtime_error&) {
                }
            }
        }
        tell(true);
        // The parts each marked matrix a device reads is split into, 0 for one it does not read, and what the copies of those it reads add.
        std::vector<std::vector<size_t>> parts(all.size(), std::vector<size_t>(weights.tensors.size(), 0));
        const Placement& on = placed.placement;
        const auto reads = [&](const std::vector<Role>& roles, const auto& device) {
            for (const Role& r : roles)
                for (size_t m = 0, d = size_t(device(r)); r.tensor && *r.tensor < weights.tensors.size() && m < width && d + m < all.size(); ++m)
                    parts[d + m][*r.tensor] = r.shard.axis == Axis::none ? 1 : width;
        };
        for (const int d : {on.embed_device, on.output_device}) reads(plan.pass, [&](const Role&) { return d; });
        for (size_t l = 0; l < plan.layers.size(); ++l)
            reads(plan.layers[l].roles, [&](const Role& r) { return on.mixer_device.empty() ? 0 : r.part == Part::ffn ? on.ffn_device[l] : on.mixer_device[l]; });
        if (plan.drafter) {
            reads(plan.drafter->roles, [&](const Role&) { return on.output_device; });
            for (const int d : on.draft_device) reads(plan.drafter->roles, [&](const Role&) { return d; });
        }
        std::vector<size_t> min_extra(all.size(), SIZE_MAX), extra(all.size(), 0);
        for (size_t i = 0; i < all.size(); ++i) {
            if (!all[i] || !spare[i]) continue;
            for (const auto& [ti, reader] : marked_tensors) {
                const TensorView& t = weights.tensors[ti];
                if (t.shape.size() < 2) continue;
                size_t rows = 1;
                for (size_t d = 1; d < t.shape.size(); ++d) rows *= size_t(t.shape[d]);
                const size_t raw = all[i]->resident_bytes(t.type, size_t(t.shape[0]), rows, t.bytes, true);
                const size_t res = all[i]->resident_bytes(t.type, size_t(t.shape[0]), rows, t.bytes, true, true, reader);
                if (res <= raw) continue;
                min_extra[i] = std::min(min_extra[i], res - raw);
                if (parts[i][ti]) extra[i] = backend::size_add(extra[i], (res - raw) / parts[i][ti]);
            }
        }
        bool any_fits = false;
        std::vector<size_t> rbud(all.size(), 0);
        for (size_t i = 0; i < all.size(); ++i) {
            if (min_extra[i] != SIZE_MAX && spare[i] >= min_extra[i]) {
                rbud[i] = spare[i];
                placed_late = backend::size_add(placed_late, std::min(spare[i], extra[i]));
                any_fits = true;
            }
        }
        if (any_fits) {
            options.copies = true;
            options.repack_budgets = std::move(rbud);
            for (size_t i = 0; i < all.size(); ++i) all[i]->set_repack_budget(options.repack_budgets[i]);
            core::note("placement: repacks and copies take only the leftover memory after the generic fit, keeping its pass rows and KV");
        } else {
            options.copies = false;
            tell(false);
            core::note("placement: the model, its pass rows and its KV fit only without the devices' product copies, so its products read the matrices themselves");
        }
    }
    // The fit asked for its split alone, so the system is asked for the whole load here, before a device is filled, unless it refused that split already.
    // What is not granted stays out of the devices' share, whose hold would take the host's part of the room (keep_device_commit); only the note tells of it.
    if (commit.room && (placed_late || placed.placement.held_host)) {
        const size_t late = core::device_commit(placed_late);
        commit.taken = backend::size_add(commit.taken, backend::size_add(late, placed.placement.held_host));
        if (!commit.refused) ask_commit(commit);
        if (commit.taken <= core::commit_usable(*commit.room)) commit.devices = backend::size_add(commit.devices, late);
        if (const std::string says = commit_says(commit, *commit_room.now, "a larger page file"); !says.empty()) commit.note = commit.cut ? commit.note + "; " + says : says;
    }
    placed.backends = std::move(all);
    placed.options = options;
    placed.commit_note = std::move(commit.note);
    placed.commit_devices = commit.devices;
    if (narrowed) placed.pass_note = narrow_pass_says(size_t(pass_ubatch(placed.ubatch)), pass, request.kv_auto ? std::nullopt : std::optional<size_t>(asked));
    for (const DtypePlan::Device& d : dtype.devices) placed.placement.names.push_back(d.name);
    placed.dtype = std::move(dtype);
    return placed;
}

inline PlacedModel construct_model(const ModelWeights& weights, PlannedModel planned, int ubatch, const AdoptWeight& adopt = {}) {
    PlacedModel placed;
    placed.model = std::make_unique<Model>(weights, std::move(planned.architecture), std::move(planned.backends), planned.placement, planned.options, adopt);
    placed.model->set_ubatch(ubatch);
    placed.plan = std::move(planned.plan);
    placed.dtype = std::move(planned.dtype);
    placed.checkpoint_kv_tokens = planned.checkpoint_kv_tokens;
    placed.kv_kept_context = std::move(planned.kv_kept_context);
    placed.commit_note = std::move(planned.commit_note);
    return placed;
}

// Each device that runs a role makes its scratch at the widths its fit priced, and those of a held pass's feed-forward calls, before the first pass (Backend::reserve_scratch).
// Returns the activation arenas the fit priced on each such device (arena_bytes), which the passes' contexts make (Model::ensure).
inline std::vector<size_t> reserve_scratch(const ModelWeights& weights, const PlannedModel& planned, const PlacementRequest& request) {
    const Placement& pl = planned.placement;
    const size_t width = std::max<size_t>(1, pl.width), rows = fitted_rows(request);
    Footprint fp = footprint(weights, planned.architecture, planned.options, width);
    reserve_slot(fp, weights, planned.architecture, request);
    std::vector<bool> used(planned.backends.size(), false);
    const auto use = [&](int first) {
        for (size_t m = 0; m < width && size_t(first) + m < used.size(); ++m) used[size_t(first) + m] = true;
    };
    for (int d : pl.mixer_device) use(d);
    for (int d : pl.ffn_device) use(d);
    use(pl.embed_device);
    use(pl.output_device);
    const size_t head = size_t(pl.output_device);
    std::vector<size_t> arenas(planned.backends.size(), 0);
    for (size_t d = 0; d < planned.backends.size(); ++d) {
        const backend::BackendPtr& b = planned.backends[d];
        if (!used[d] || !b) continue;
        // A held pass's feed-forward calls grow no buffer in flight, where the old one would wait in the graves beside it (held_bytes).
        if (pl.held_rows) b->reserve_scratch(held_widths(planned.architecture, pl.step_rows, pl.join_rows));
        backend::PassWidths w = pass_widths(fp, rows, request.logit_rows ? request.logit_rows : rows, d >= head && d < head + width, reply_rows(request));
        // A drafter that scores candidates runs whole on the head group's first member (Model::draft_members).
        if (d != head) w.dot_ids = 0;
        b->reserve_scratch(w);
        if (d >= size_t(pl.embed_device) && d < size_t(pl.embed_device) + width)
            for (const backend::PassWidths& w : request.encoder.widths) b->reserve_scratch(w);
        arenas[d] = arena_bytes(fp, rows, std::max(reply_rows(request), pl.join_rows), b->slice_alignment(), [&b](size_t n) { return b->allocation_bytes(n); });
    }
    return arenas;
}

// How many times build_fitted builds again with fewer KV tokens after a build ran a device short of what its reading stated.
inline constexpr int kShortRebuilds = 2;

// The KV bytes one block of `block` tokens takes on each of `planned`'s backends: each layer's on its mixer's device, every member of a tensor group, and the drafter's where the head runs.
inline std::vector<size_t> kv_block_bytes(const ModelWeights& weights, const PlannedModel& planned, size_t block) {
    const size_t width = std::max<size_t>(1, planned.placement.width);
    ModelOptions one = planned.options, two = planned.options;
    one.kv_tokens = block;
    two.kv_tokens = 2 * block;
    const Footprint a = footprint(weights, planned.architecture, one, width), b = footprint(weights, planned.architecture, two, width);
    std::vector<size_t> bytes(planned.backends.size(), 0);
    const auto add = [&](int first, size_t n) {
        for (size_t m = 0; m < width && size_t(first) + m < bytes.size(); ++m) bytes[size_t(first) + m] = backend::size_add(bytes[size_t(first) + m], n);
    };
    const std::vector<int>& mixers = planned.placement.mixer_device;
    for (size_t l = 0; l < a.cache.size() && l < b.cache.size(); ++l) add(l < mixers.size() ? mixers[l] : 0, b.cache[l] - a.cache[l]);
    add(planned.placement.output_device, b.drafter_cache - a.drafter_cache);
    std::vector<int> stage_devices = planned.placement.draft_device;
    stage_devices.erase(std::unique(stage_devices.begin(), stage_devices.end()), stage_devices.end());
    for (int d : stage_devices) add(d, b.drafter_stage_cache - a.drafter_stage_cache);
    return bytes;
}

// The model `planned` built, `allocating` running before the first build and as each build is given up, so the readings after it see none of what it recorded.
// A build that leaves a device short is built again with fewer default slots (cut_slots), then, with an automatic or fit-cut budget, fewer KV tokens; a caller without passes of its own gets its prompt arena here (docs/src/model-place.md).
inline PlacedModel build_fitted(const ModelWeights& weights, PlannedModel planned, PlacementRequest request, const AdoptWeight& adopt = {},
                                const std::function<void()>& allocating = {}, const std::function<CommitRoom()>& commit_room = system_commit_room) {
    // The chunk and the slots the fit chose, which the model, its scratch and its prompt arena take.
    request.ubatch = planned.ubatch;
    request.expert_cache = planned.expert_cache;
    request.expert_leftover = planned.expert_leftover;
    const std::vector<backend::BackendPtr> backends = planned.backends;
    const auto device = [](const backend::BackendPtr& b) { return b && !b->is_cpu() && !b->memory_is_host(); };
    size_t block = 1;
    for (const backend::BackendPtr& b : backends)
        if (b) block = std::max(block, b->kv_layout().block_tokens);
    bool recut = request.kv_auto || planned.kv_cut;
    // The request's histories take whole blocks each (place_model), and no cut leaves fewer.
    const size_t asked = request.histories ? history_need(request, planned.architecture.context_length, block) / block : 1;
    // A budget that fits whole by the devices' readings is cut only once an allocation is refused, and only where the request needs less.
    const bool spare = !recut && kv_tokens(planned.architecture, planned.options) / block > asked;
    const std::vector<size_t> per_block = recut || spare || planned.expert_leftover ? kv_block_bytes(weights, planned, block) : std::vector<size_t>{};
    // Whether the slots slots_by_default gave can still lose some, and on which devices: a short build cuts them before the KV budget, and one they cannot help is kept as without them.
    const auto slots_above = [&](const std::vector<size_t>& on) {
        if (!planned.expert_leftover) return false;
        PlannedModel probe = planned;
        return cut_slots(weights, probe, request, on);
    };
    if (allocating) allocating();
    // Only the KV budget's rebuilds are bounded, since each cut of the slots leaves strictly fewer and stops at least_slots.
    for (int rebuilds = 0;;) {
        const bool kv_again = recut && rebuilds < kShortRebuilds, again = kv_again || slots_above({});
        bool refusal_cuts = false;   // whether a refused allocation starts the cuts of a budget the fit left whole: some device holds KV
        for (size_t d = 0; spare && !recut && d < backends.size(); ++d) refusal_cuts = refusal_cuts || (device(backends[d]) && per_block[d]);
        std::vector<std::optional<size_t>> before(backends.size());
        for (size_t d = 0; (again || refusal_cuts) && d < backends.size(); ++d)
            if (device(backends[d])) before[d] = backends[d]->memory_available();
        // What each device holding KV or default slots, the two a build can give up, was short by: its arenas and what it keeps free (Backend::memory_kept) beside a built model with its scratch.
        std::vector<size_t> short_by(backends.size(), 0);
        const size_t width = std::max<size_t>(1, planned.placement.width);
        std::vector<char> gives(backends.size(), 0);
        for (size_t d = 0; d < backends.size(); ++d) gives[d] = again && device(backends[d]) && per_block[d];
        for (size_t l = 0; again && planned.expert_leftover && l < planned.placement.expert_slots.size(); ++l)
            for (size_t m = 0, d = size_t(planned.placement.mixer_device[l]); m < width && d + m < backends.size(); ++m)
                if (planned.placement.expert_slots[l] && device(backends[d + m])) gives[d + m] = 1;
        // Whether fewer KV tokens would free anything on a device that was short.
        const auto kv_helps = [&] {
            for (size_t d = 0; kv_again && d < backends.size(); ++d)
                if (short_by[d] && per_block[d]) return true;
            return false;
        };
        std::exception_ptr failed;
        std::string refusal;   // what the failed allocation said
        try {
            // The devices' share stays held, which each allocation takes its bytes from, and the margin past it until the load ends, since a start fails where Windows grows its page file meanwhile (docs/src/core-host_memory.md).
            // The room counts what is held, so a system that refused the fit is not asked for the part the hold left to other programs.
            const size_t share = keep_device_commit(planned);
            if (const CommitRoom room = commit_room(); room.now && room.grow && planned.commit_devices > core::commit_usable(*room.now)) room.grow(share);
            PlacedModel placed = construct_model(weights, planned, pass_ubatch(request.ubatch), adopt);
            const size_t embed = size_t(planned.placement.embed_device);
            // What each device lacks of what it keeps free beside `arenas`, the passes' arenas still to be made; whether none lacks any.
            const auto covered = [&](const std::vector<size_t>& arenas) {
                for (size_t d = 0; d < backends.size(); ++d) {
                    if (!gives[d]) continue;
                    const std::optional<size_t> free = backends[d]->memory_available();
                    size_t need = backend::size_add(backends[d]->memory_kept(free.value_or(0)), arenas[d]);
                    // The embedding's device keeps room for the encoder's weights and buffers, which the caller makes once the model is placed.
                    if (d >= embed && d < embed + width) {
                        const backend::Backend& b = *backends[d];
                        for (const Matrix& m : request.encoder.weights) need = backend::size_add(need, b.resident_bytes(m.type, m.nin, m.rows, m.bytes, m.product, m.repack, m.reader));
                        for (size_t n : request.encoder.buffers) need = backend::size_add(need, b.allocation_bytes(n));
                    }
                    if (free && *free < need) short_by[d] = need - *free;
                }
                return std::all_of(short_by.begin(), short_by.end(), [](size_t n) { return n == 0; });
            };
            bool whole = covered(reserve_scratch(weights, planned, request));
            // The passes' own memory is read too: a generate request's prompt arena, which stays, or a server's passes, made once and dropped, since their caller makes them later.
            if (again && whole) {
                ExecContext passes;
                if (!request.slots) {
                    placed.model->reserve_prompt(fitted_rows(request));
                } else {
                    const size_t slots = placed.model->pipelined() ? request.slots : std::min(request.slots, placed.model->default_passes());
                    // A server's passes take a prompt slice of the rows a pass holds (Model::prefill_batch) beside its decoding and draft rows.
                    const size_t rows = placed.model->prefill_batch() + request.decode_rows + request.draft_rows;
                    placed.model->reserve_passes(passes, slots, rows, request.logit_rows ? request.logit_rows : rows, slots > 1 ? reply_rows(request) : 0);
                }
                whole = covered(std::vector<size_t>(backends.size(), 0));
            }
            if (whole || (!slots_above(short_by) && !kv_helps())) {
                if (!request.slots) placed.model->reserve_prompt(fitted_rows(request));
                if (!planned.pass_note.empty()) core::note("%s", planned.pass_note.c_str());
                return placed;
            }
        } catch (const std::bad_alloc& e) {
            // Fewer KV tokens or slots give the host nothing back, so no budget is cut for a refusal of its memory, and one the fit left whole only for a refusal that names the device's.
            const auto* refused = dynamic_cast<const backend::AllocationRefused*>(&e);
            if (refused && !refused->on_device()) throw;
            refusal_cuts = refusal_cuts && refused;
            if (!again && !refusal_cuts) throw;
            failed = std::current_exception();
            refusal = e.what();
        }
        if (allocating) allocating();
        for (const backend::BackendPtr& b : backends) b->sync();
        std::vector<size_t> lacks(backends.size(), 0);
        size_t cut = 0;
        for (size_t d = 0; d < backends.size(); ++d) {
            if (!device(backends[d]) || !before[d]) continue;
            const std::optional<size_t> after = backends[d]->memory_available();
            const size_t fell = after && *after < *before[d] ? *before[d] - *after : 0;
            lacks[d] = std::max(fell, short_by[d]);
            if (lacks[d] && per_block[d]) cut = std::max(cut, backend::blocks_for(lacks[d], per_block[d]));
        }
        const auto held = [&] { return std::accumulate(planned.placement.expert_slots.begin(), planned.placement.expert_slots.end(), size_t(0)); };
        const size_t had = held(), most = *std::max_element(lacks.begin(), lacks.end());
        if (cut_slots(weights, planned, request, lacks)) {
            core::note("expert cache: a build ran a device %zu bytes short, so the %zu slots its free memory gave go to %zu", most, had, held());
            continue;
        }
        // Without a KV budget to cut only a failed allocation comes here, since a build short by its readings that neither the slots nor the budget can help is returned above.
        if (!kv_again && !refusal_cuts) std::rethrow_exception(failed);
        recut = true;
        ++rebuilds;
        const size_t tokens = kv_tokens(planned.architecture, planned.options) / block;
        // A strictly smaller budget: less the blocks the readings name, or half where they name none or all, since a failed allocation takes nothing a reading shows, and then not below the request's least.
        size_t next = cut && cut < tokens ? tokens - cut : tokens / 2;
        if (!(cut && cut < tokens) && next < asked) next = tokens > asked ? asked : 0;
        if (next < asked) {
            if (failed && !cut) std::rethrow_exception(failed);
            throw std::runtime_error("inference: the KV budget of " + std::to_string(tokens * block) + " tokens ran a device short once built, and the " +
                                     std::to_string(cut < tokens ? (tokens - cut) * block : 0) + " tokens that fit are fewer than " +
                                     (request.histories ? "the " + std::to_string(asked * block) + " the request needs" : "one block of " + std::to_string(block)));
        }
        // A device whose reading leaves other programs out shows a card they fill by this refusal alone.
        if (failed) core::note("KV cache: a build was refused memory, so its %zu tokens go to %zu: %s", tokens * block, next * block, refusal.c_str());
        else core::note("KV cache: a build ran a device %zu bytes short, so its %zu tokens go to %zu", most, tokens * block, next * block);
        planned.options.kv_tokens = next * block;
    }
}

// The model fitted (plan_placement) and built (build_fitted); `fitted` runs before the first build and as each build is given up, dropping what it recorded.
// `experts_from_file` says the CPU's experts stay the file's pages, read from the file, so the fit leaves them out of the host's room.
inline PlacedModel place_model(const ModelWeights& weights, std::vector<backend::BackendPtr> backends, const PlacementRequest& request,
                               ModelOptions options, const AdoptWeight& adopt = {}, const std::function<void()>& fitted = {}, bool experts_from_file = false,
                               std::optional<size_t> host_room = core::host_memory_available()) {
    return build_fitted(weights, plan_placement(weights, std::move(backends), request, options, {}, experts_from_file, host_room), request, adopt, fitted);
}

} // namespace infer
