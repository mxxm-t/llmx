// Placement across backends (docs/EXECUTION.md step 6): a model split over two, three or four CPU backends must produce the bytes of the same model on one, because per-role arithmetic is unchanged and only the residual stream crosses.
// Crossings are counted so they happen exactly where the placement changes and nowhere on a single device; bad placements are refused at load.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <thread>
#include <vector>
#include "cut_passes.hpp"
#include "placed_file.hpp"
#include "model/runtime.hpp"
#include "model/place.hpp"
#include "model/arch/registry.hpp"
#include "model/layer_split.hpp"
#include "inference/route_profile.hpp"
#include "core/host_memory.hpp"
#include "core/notes.hpp"
#include "backends/device_profile.hpp"
#include "backends/rocm/kfd.hpp"
#include "tiny_qwen.hpp"
#include "tiny_qwen35.hpp"
#if defined(_WIN32)
#include <windows.h>
#else
#include <sys/mman.h>
#endif
#if defined(__linux__)
#include <csignal>
#include <fcntl.h>
#include <poll.h>
#include <sys/file.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

// Two layers, so a layer boundary and a within-layer boundary can both be placed, and a context of two CPU blocks so a prompt can cross one.
gguf::GGUFModel fixture() { return tiny_qwen(2, 2 * 128, true); }

// A routing profile of four layers whose first experts are picked most, by most texts too.
void take_profile(infer::PlacementRequest& req) {
    req.expert_picks.assign(4, {5, 4, 3, 2});
    req.expert_seen.assign(4, {1.0, 0.8, 0.6, 0.4});
}

// A reader of `path` that removes the file as it goes, so a failed check leaves none and a stopped run only those it was reading.
// Windows removes no file that a second reader has open, so each reader of a file is made here and the last one to go removes it.
std::shared_ptr<const format::FileReader> owning_reader(const std::filesystem::path& path, bool direct = false) {
    return {new format::FileReader(path.u8string(), direct), [path](const format::FileReader* reader) {
        delete reader;
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
    }};
}

// A lookup table's source over `bytes` written to a file of its own, told in `at`, which goes with the source's reader; main checks that none is left.
std::vector<std::filesystem::path> table_files;
std::mutex table_files_lock;
std::shared_ptr<const infer::WeightRows> table_source(uint32_t type, size_t columns, size_t rows, const uint8_t* bytes, size_t size, std::filesystem::path* at = nullptr) {
    std::unique_lock<std::mutex> lock(table_files_lock);
    const auto path = std::filesystem::temp_directory_path() /
        ("llmx-placement-table-" + std::to_string(std::random_device{}()) + "-" + std::to_string(table_files.size()) + ".bin");
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(bytes), std::streamsize(size));
        out.close();
        if (!out) {
            std::error_code left;
            std::filesystem::remove(path, left);
            throw std::runtime_error("cannot write " + path.string());
        }
    }
    table_files.push_back(path);
    if (at) *at = path;
    return std::make_shared<const infer::WeightRows>(type, columns, rows, std::vector<infer::WeightRows::Part>{{owning_reader(path), 0, size}});
}

struct CountingCpu : backend::CpuBackend {
    int copies = 0, writes = 0, submits = 0;
    void copy(backend::Buffer& dst, size_t dst_off, const backend::Buffer& src, size_t src_off, size_t bytes) override {
        ++copies;
        backend::CpuBackend::copy(dst, dst_off, src, src_off, bytes);
    }
    void write(backend::Buffer& dst, size_t off, const void* src, size_t bytes) override {
        ++writes;
        backend::CpuBackend::write(dst, off, src, bytes);
    }
    backend::Ticket submit() override { ++submits; return backend::CpuBackend::submit(); }
    int holds = 0, hold_calls = 0;
    void hold_between_submissions(bool on) override {
        holds += on ? 1 : -1;
        ++hold_calls;
    }
};

// A device that reads host memory in place, as one sharing the host's memory would, and is not the CPU.
struct HostMemoryDevice : CountingCpu {
    bool is_cpu() const override { return false; }
};

void exact(const std::vector<float>& a, const std::vector<float>& b, const char* what) {
    require(a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * sizeof(float)), what);
    for (float v : a) require(std::isfinite(v), "nonfinite logits");
}

std::atomic<size_t> checked{0};

// Embedding and layer 0's attention on A, layer 0's feed-forward and layer 1's attention on B, layer 1's feed-forward and the head on A: two crossings per pass, both inside a layer, none at the layer boundary.
void split_matches_single() {
    const auto weights = fixture();
    auto one = std::make_shared<CountingCpu>();
    auto a = std::make_shared<CountingCpu>(), b = std::make_shared<CountingCpu>();
    for (auto& c : {one, a, b}) c->set_threads(1);
    infer::Model single(infer::gguf_weights(weights), one);
    infer::Placement p;
    p.mixer_device = {0, 1};
    p.ffn_device = {1, 0};
    p.embed_device = 0;
    p.output_device = 0;
    infer::Model split(infer::gguf_weights(weights), {a, b}, p);
    single.set_ubatch(2);
    split.set_ubatch(2);

    const std::vector<uint32_t> prompt{3, 1, 4, 1, 5};
    exact(single.prefill(prompt), split.prefill(prompt), "split prefill differs from one device");
    // Three passes for five tokens at ubatch 2, two crossings each, one in each direction, each a copy out of the source and a write into the destination; the residual ends layer 0 on B, so the stage boundary crosses nothing.
    // Each stage submits the devices it records on, both here, and a crossing its source: three submissions a pass on A and on B, one on the single device.
    require(a->copies == 3 && b->writes == 3 && b->copies == 3 && a->writes == 3,
            "crossings are not where the placement changes");
    require(a->submits == 9 && b->submits == 9 && one->submits == 3, "submissions are not one per stage and crossing");
    require(one->copies == 0 && one->writes == 0, "a single device crossed");
    // Each device of the split waits while the other runs its part, so the model asks both to hold between submissions, and the single device not.
    require(a->holds == 1 && b->holds == 1 && one->holds == 0, "holds not asked of exactly a split's devices");
    for (int t : {9, 2, 6}) exact(step_row(single, t), step_row(split, t), "split step differs from one device");
    require(split.n_tokens() == 8 && split.kv_used_bytes() == single.kv_used_bytes(),
            "split history differs");
    // Storage is per device and only for the layers it runs: two storages of one layer each back the same bytes as one storage of two.
    require(split.kv_allocated_bytes() == single.kv_allocated_bytes(),
            "split storage differs from one device");
    checked += 4;

    // A history crossing a block boundary and a reset on both storages.
    std::vector<uint32_t> fill(130);
    for (size_t i = 0; i < fill.size(); ++i) fill[i] = (uint32_t)(1 + i % 15);
    exact(single.prefill(fill), split.prefill(fill), "long prefill differs across a block edge");
    single.reset();
    split.reset();
    require(split.n_tokens() == 0, "reset left tokens");
    exact(step_row(single, 7), step_row(split, 7), "step after reset differs");
    checked += 2;

    // Two sequences in one pass across the split, against the same two on one device.
    // The budget is two blocks, so the default sequences give theirs back first.
    single.reset();
    split.reset();
    infer::Sequence s1 = split.make_sequence(), s2 = split.make_sequence();
    infer::Sequence t1 = single.make_sequence(), t2 = single.make_sequence();
    infer::ExecContext cs, ct;
    const uint32_t x1[2] = {5, 6}, x2[1] = {8};
    const infer::BatchEntry es[2] = {{&s1, x1, 2, true}, {&s2, x2, 1, true}};
    const infer::BatchEntry et[2] = {{&t1, x1, 2, true}, {&t2, x2, 1, true}};
    split.forward(cs, es, 2);
    single.forward(ct, et, 2);
    for (size_t r = 0; r < 2; ++r)
        for (size_t i = 0; i < 16; ++i)
            require(cs.logits(r)[i] == ct.logits(r)[i], "batched pass differs across the split");
    require(s1.length() == 2 && s2.length() == 1, "batched pass did not commit");
    checked += 1;

    // The embedding alone on A and the rest on B: the residual leaves A only, so A keeps the one handoff buffer of a placement that is not pipelined and B keeps none.
    infer::Placement embed_apart;
    embed_apart.mixer_device = embed_apart.ffn_device = {1, 1};
    embed_apart.embed_device = 0;
    embed_apart.output_device = 1;
    infer::Model apart(infer::gguf_weights(weights), {a, b}, embed_apart);
    infer::Sequence sa = apart.make_sequence();
    infer::ExecContext ca;
    const infer::BatchEntry ea{&sa, x1, 2, true};
    apart.forward(ca, &ea, 1);
    require(!std::memcmp(ca.logits(0), ct.logits(0), single.n_vocab() * sizeof(float)), "the embedding apart differs from one device");
    require(ca.handoff.size() == 2 && ca.handoff[0].size() == 1 && ca.handoff[1].empty(),
            "handoff buffers not on exactly the devices a crossing leaves");
    checked += 2;

    // Two models over the same backends each ask, so the backends hold while either is alive.
    require(a->holds == 2 && b->holds == 2, "a second model over the split did not ask for holds");

    // A model gives its request back when it goes; one using one of its two devices, and one whose construction fails, ask nothing.
    auto c = std::make_shared<CountingCpu>(), d = std::make_shared<CountingCpu>();
    for (auto& x : {c, d}) x->set_threads(1);
    {
        infer::Model held(infer::gguf_weights(weights), {c, d}, p);
        require(c->holds == 1 && d->holds == 1, "a split did not ask for holds");
    }
    require(c->holds == 0 && d->holds == 0 && c->hold_calls == 2 && d->hold_calls == 2, "a model gone kept its holds");
    infer::Placement all_on_one;
    all_on_one.mixer_device = all_on_one.ffn_device = {1, 1};
    all_on_one.embed_device = all_on_one.output_device = 1;
    infer::Model alone(infer::gguf_weights(weights), {c, d}, all_on_one);
    require(c->hold_calls == 2 && d->hold_calls == 2, "a placement on one of its devices asked for holds");
    const auto three = tiny_qwen(3, 2 * 128, true);
    infer::Placement past;
    past.mixer_device = past.ffn_device = {0, 1, 2};
    bool refused = false;
    try { infer::Model broken(infer::gguf_weights(three), {c, d}, past); }
    catch (const std::runtime_error&) { refused = true; }
    require(refused && c->hold_calls == 2 && d->hold_calls == 2, "a model refused during construction asked for holds");
    checked += 3;
}

// Host scratch constrains the fit even though the host borrows its weights and position tables.
void host_scratch_fits() {
    const size_t MiB = size_t(1) << 20;
    infer::Footprint fp;
    fp.layers.resize(1);
    fp.cache = {7 * MiB};
    fp.tables = 4096;
    fp.activations_per_row = 4096;
    fp.logits_per_row = 4096;
    infer::DeviceBudget host;
    host.name = "cpu";
    host.host = true;
    host.bytes = 8 * MiB;
    host.scratch = 2 * MiB;
    bool refused = false;
    try { infer::split_layers(fp, {host}, 1); } catch (const std::runtime_error&) { refused = true; }
    require(refused, "a host fit consumed the backend's scratch reserve");
    host.bytes = 10 * MiB;
    const auto one = infer::split_layers(fp, {host}, 1);
    require(one.stages[0].other == host.scratch + 3 * 4096,
            "a host's scratch, tables, arena and logits were not each counted once");
    fp.layers.resize(2);
    fp.cache = {3 * MiB, 3 * MiB};
    host.bytes = 6 * MiB;
    const auto two = infer::split_layers(fp, {host, host}, 1);
    require(two.stages[0].count == 1 && two.stages[1].count == 1,
            "host scratch did not constrain the automatic layer placement");
    checked += 3;
}

// A head may own auxiliary projections as well as its canonical logits matrix and norm.
void head_aux_footprint_fits() {
    const gguf::GGUFModel file = fixture();
    infer::ModelWeights weights = infer::gguf_weights(file);
    infer::ModelPlan plan = infer::plan_model(weights);
    const infer::ModelOptions options;
    const infer::Footprint base = infer::footprint(weights, plan, options);

    auto add_head_weight = [&](const char* name, std::vector<uint64_t> shape, size_t bytes, uint64_t in, uint64_t out,
                               bool split_rows) {
        const size_t index = weights.tensors.size();
        weights.tensors.push_back(infer::TensorView{name, std::move(shape), quant::GGML_TYPE_F32, nullptr, bytes});
        infer::Role role{static_cast<uint16_t>(plan.role_ids++), infer::Part::head, infer::RoleKind::matrix,
                         name, "", in, out};
        role.tensor = index;
        if (split_rows) {
            role.shard.axis = infer::Axis::rows;
            role.shard.sections.push_back(infer::ShardSection{out, 1, 1, "head auxiliary rows"});
        }
        plan.pass.push_back(std::move(role));
    };
    add_head_weight("output_hc_down.weight", {4, 3}, 48, 4, 3, false);
    add_head_weight("output_hc_up.weight", {4, 4}, 64, 4, 4, true);

    const infer::Footprint with_aux = infer::footprint(weights, plan, options);
    require(with_aux.tied && with_aux.head_aux.size() == 2 && with_aux.head_aux[0].bytes == 48 &&
                with_aux.head_aux[0].product && with_aux.head_aux[1].bytes == 64 && with_aux.head_aux[1].product,
            "additional head projections were not captured by the footprint");

    auto budget = [](const char* name) {
        infer::DeviceBudget d;
        d.name = name;
        d.bytes = size_t(1) << 30;
        return d;
    };
    const auto base_one = infer::split_layers(base, {budget("one")}, 1);
    const auto aux_one = infer::split_layers(with_aux, {budget("one")}, 1);
    require(aux_one.stages[0].weights == base_one.stages[0].weights + 48 + 64,
            "a tied first-and-last stage did not count its auxiliary head weights");

    const auto base_split = infer::split_layers(base, {budget("first"), budget("last")}, 1, {1, 1});
    const auto aux_split = infer::split_layers(with_aux, {budget("first"), budget("last")}, 1, {1, 1});
    require(base_split.stages[0].count == 1 && aux_split.stages[0].count == 1 &&
                aux_split.stages[0].weights == base_split.stages[0].weights &&
                aux_split.stages[1].weights == base_split.stages[1].weights + 48 + 64,
            "auxiliary head weights were not charged only to the separate last stage");

    const infer::Footprint member0 = infer::footprint(weights, plan, options, 2, 0);
    const infer::Footprint member1 = infer::footprint(weights, plan, options, 2, 1);
    const infer::Footprint group = infer::footprint(weights, plan, options, 2);
    require(member0.head_aux.size() == 2 && member1.head_aux.size() == 2 && group.head_aux.size() == 2 &&
                member0.head_aux[0].bytes == 48 && member1.head_aux[0].bytes == 48 &&
                member0.head_aux[1].bytes == 32 && member1.head_aux[1].bytes == 32 &&
                group.head_aux[0].bytes == 48 && group.head_aux[1].bytes == 32,
            "a tensor group did not combine each member's auxiliary head weights");
    checked += 4;
}

void lookup_scratch_fits() {
    const gguf::GGUFModel file = fixture();
    const infer::ModelWeights weights = infer::gguf_weights(file);
    infer::ModelPlan plan = infer::plan_model(weights);
    const infer::ModelOptions options;
    const auto original = infer::footprint(weights, plan, options);
    plan.index_width = 7;
    const auto indexed = infer::footprint(weights, plan, options);
    infer::DeviceBudget device;
    device.bytes = size_t(1) << 30;
    const size_t rows = 11;
    for (size_t count : {size_t(1), size_t(2)}) {
        const std::vector<infer::DeviceBudget> devices(count, device);
        const std::vector<int> shares(count, 1);
        const auto base = infer::split_layers(original, devices, rows, shares);
        const auto with_indices = infer::split_layers(indexed, devices, rows, shares);
        require(with_indices.host == base.host + count * rows * 7 * sizeof(uint32_t),
                "lookup scratch is not charged to the host once per used stage");
    }
    const auto grouped = infer::footprint(weights, plan, options, 2);
    require(grouped.host_scratch_per_row == 2 * indexed.host_scratch_per_row,
            "lookup scratch is not counted for every tensor-group member");
    checked += 3;
}

void heterogeneous_saved_fits() {
    const gguf::GGUFModel file = fixture();
    const infer::ModelWeights weights = infer::gguf_weights(file);
    infer::ModelPlan plan = infer::plan_model(weights);
    plan.state = {2, 2, 4, 4};
    plan.slots = {8, 6};
    for (auto& layer : plan.layers) {
        layer.cache = infer::Cache::state;
        layer.state_tail = 0;
    }
    plan.layers[0].saved = {{0, 8, 0, true}, {1, 6}};
    plan.layers[0].recur_writes = {0, 1};
    plan.layers[1].saved = {{1, 6}};
    plan.layers[1].recur_writes = {1};
    infer::ModelOptions options;
    options.mark_slots = 2;
    options.mark_rows = 3;
    for (size_t width : {size_t(1), size_t(2)}) {
        const infer::Footprint fp = infer::footprint(weights, plan, options, width);
        const size_t saved = 8 + 6 / width;
        const size_t rerun = 8 + 6;
        const size_t slots = options.state_slots + options.checkpoint_slots + options.mark_slots;
        const size_t state = infer::shard::state(plan, width).slot_floats();
        const size_t expected = (slots * state + options.mark_slots * options.mark_rows * saved + options.mark_rows * rerun) * sizeof(float);
        require(fp.cache.size() == 2 && fp.cache[0] == expected && fp.cache[1] == expected,
                "heterogeneous saved and rerun rows were not conservatively fitted per state layer");
        ++checked;
    }
}

// An error's text, or empty where `f` returns.
std::string refusal(const std::function<void()>& f) {
    try { f(); } catch (const std::exception& e) { return e.what(); }
    return {};
}

// A plan whose layers all keep entries (docs/DEEPSEEK4.md, section 4.3): no K or V, a state slot of its tail each, and pooled rows of groups of 2 and of 1 on two layers and none on the third.
// The fit, the storage made whole and its blocks must hold exactly those, and the plans, marks and cache types the kind refuses are refused by their texts.
void entries_kept() {
    const gguf::GGUFModel file = tiny_qwen(3, 2 * 128, true);
    const infer::ModelWeights weights = infer::gguf_weights(file);
    infer::ModelPlan plan = infer::plan_model(weights);
    plan.kv_heads = 0;
    const size_t tails[3] = {100, 36, 52}, pools[3] = {2, 1, 0}, widths[3] = {16, 8, 0};
    for (size_t l = 0; l < 3; ++l) {
        infer::LayerPlan& layer = plan.layers[l];
        layer.cache = infer::Cache::entries;
        layer.state_tail = tails[l];
        layer.kv_pool = pools[l];
        layer.kv_pool_width = widths[l];
        layer.native = infer::LayerPlan::Widths{widths[l], tails[l]};
        layer.headroom = 128;
    }
    require(infer::keeps_kv(plan.layers[0]) && infer::keeps_kv(plan.layers[1]) && !infer::keeps_kv(plan.layers[2]) && infer::keeps_slot(plan.layers[2]),
            "an entries layer keeps a slot, and rows in the KV blocks only with a pool");
    infer::ModelOptions options;
    options.state_slots = 2;
    options.checkpoint_slots = 1;
    options.kv_backed = true;
    const size_t slots = 3, tokens = plan.context_length;
    const infer::Footprint fp = infer::footprint(weights, plan, options);
    for (size_t l = 0; l < 3; ++l) {
        const size_t pooled = pools[l] ? tokens * ((widths[l] + pools[l] - 1) / pools[l]) : 0;
        require(fp.cache.at(l) == (pooled + slots * tails[l]) * sizeof(float), "an entries layer's fit is not its slots and its pooled rows");
    }
    backend::BackendPtr cpu = backend::make_cpu_backend();
    const size_t bt = cpu->kv_layout().block_tokens;
    {
        infer::Model model(weights, plan, {cpu}, infer::Placement{}, options);
        const size_t blocks = backend::blocks_for(tokens, bt);
        require(model.keeps_state() && model.state_slots() == 2, "an entries plan keeps state slots");
        require(model.kv_allocated_bytes() == blocks * (bt / 2 * 16 + bt * 8) * sizeof(float), "a storage of no heads does not hold its pooled rows alone");
    }
    // A pass after a mark stays within the headroom: a mark asked past it takes the headroom's rows, and one that leaves no draft is refused.
    options.mark_slots = 1;
    options.mark_rows = 128;
    { infer::Model model(weights, plan, {cpu}, infer::Placement{}, options); require(model.mark_rows() == 128, "a mark within the headroom changed"); }
    options.mark_rows = 129;
    { infer::Model model(weights, plan, {cpu}, infer::Placement{}, options); require(model.mark_rows() == 128, "a mark past an entries layer's headroom kept its rows"); }
    infer::ModelPlan narrow = plan;
    for (infer::LayerPlan& layer : narrow.layers)
        if (layer.cache == infer::Cache::entries) layer.headroom = 1;
    options.mark_rows = 2;
    require(refusal([&] { infer::Model model(weights, narrow, {cpu}, infer::Placement{}, options); }) ==
                "inference: a mark of 2 rows needs an entries layer's rings to hold 2 rows beyond what its rows read, and one holds 1",
            "a mark that leaves no draft accepted");
    options.mark_slots = options.mark_rows = 0;
    // An entries plan takes native unless an f32 cache is given, and an f16 cache given is refused by its flag.
    options.kv_k = options.kv_v = backend::KVType::f32;
    options.kv_k_given = options.kv_v_given = true;
    { infer::Model model(weights, plan, {cpu}, infer::Placement{}, options); }
    options.kv_k = backend::KVType::f16;
    require(refusal([&] { infer::Model model(weights, plan, {cpu}, infer::Placement{}, options); }) == "--cache-type-k: this model keeps its cache in native or f32, not f16",
            "an f16 key cache given for entries accepted");
    options.kv_k = backend::KVType::f32;
    options.kv_v = backend::KVType::f16;
    require(refusal([&] { infer::Model model(weights, plan, {cpu}, infer::Placement{}, options); }) == "--cache-type-v: this model keeps its cache in native or f32, not f16",
            "an f16 value cache given for entries accepted");
    options.kv_k_given = options.kv_v_given = false;
    options.kv_k = options.kv_v = backend::KVType::f16;
    { infer::Model model(weights, plan, {cpu}, infer::Placement{}, options); }
    // The plans the kind refuses.
    infer::ModelPlan bad = plan;
    bad.layers[2].headroom = 0;
    require(refusal([&] { infer::Model model(weights, bad, {cpu}, infer::Placement{}, options); }) == "inference: an entries layer needs headroom for a pass after a mark",
            "an entries layer without headroom accepted");
    bad = plan;
    bad.layers[2].cache = infer::Cache::kv;
    bad.kv_heads = 1;
    require(refusal([&] { infer::Model model(weights, bad, {cpu}, infer::Placement{}, options); }) == "inference: a plan keeps KV layers or entries layers, not both",
            "KV and entries layers in one plan accepted");
    bad = plan;
    bad.layers[2].cache = infer::Cache::state;
    bad.layers[2].kv_pool = 2;
    bad.layers[2].kv_pool_width = 4;
    require(refusal([&] { infer::Model model(weights, bad, {cpu}, infer::Placement{}, options); }) == "inference: pooled KV rows need a KV or entries layer",
            "pooled rows on a state layer accepted");
    bad = plan;
    bad.layers[0].kv_pool_width = 0;
    bad.layers[0].native->pool_width = 0;
    require(refusal([&] { infer::Model model(weights, bad, {cpu}, infer::Placement{}, options); }) == "backend: an auxiliary pool needs rows of some width and a block of whole groups",
            "a pool of no width accepted");
    checked += 11;
}

// Qwen3 with one arena slot more, the residual's width, which layer 0's mixer fills with its residual rows and layer 1's mixer adds to its residual, carried from layer `from` unless it is negative (ModelPlan::carried).
struct Carrying final : infer::Architecture {
    Carrying(std::shared_ptr<const infer::Architecture> base, int from) : base(std::move(base)), from(from) {}
    infer::ModelPlan plan(const infer::TensorIndex& t) const override {
        infer::ModelPlan p = base->plan(t);
        slot = p.slots.size();
        p.slots.push_back(p.residual);
        residual = p.residual;
        if (from >= 0) p.carried = {{slot, from}};
        p.layers.at(1).kind |= 0x80;
        return p;
    }
    void fill_tables(std::vector<std::vector<float>>& t, const std::vector<infer::TensorView>& sources) const override { base->fill_tables(t, sources); }
    const infer::rope::Policy& rope_policy() const override { return base->rope_policy(); }
    void embed(const infer::Step& s, const uint32_t* ids) const override { base->embed(s, ids); }
    void mixer(const infer::Step& s) const override {
        infer::Step own = s;
        own.kind &= 0x7f;
        const size_t R = s.rows * residual;
        if (s.kind & 0x80) s.b.add(s.x, s.slot(slot), R);
        base->mixer(own);
        if (!(s.kind & 0x80)) s.b.copy(*s.at[slot].buffer, s.at[slot].offset * sizeof(float), *s.x.buffer, s.x.offset * sizeof(float), R * sizeof(float));
    }
    void ffn(const infer::Step& s) const override {
        infer::Step own = s;
        own.kind &= 0x7f;
        base->ffn(own);
    }
    void head(const infer::HeadStep& s) const override { base->head(s); }
    std::shared_ptr<const infer::Architecture> base;
    int from;
    mutable size_t slot = 0, residual = 0;
};

// Two layers on two CPU stages, layer 1 reading the slot layer 0 filled: carried from layer 0 or 1, the split gives one CPU's bytes and its handoff rows hold the slot's rows beside the residual's.
// Not carried, or carried from layer 2, past the crossing before layer 1, the second stage reads its own arena and differs, and a carried slot that is the residual's or past the arena is refused.
void carried_rows() {
    const gguf::GGUFModel file = fixture();
    for (int from : {0, 1, 2, -1}) {
        const bool carry = from >= 0 && from <= 1;
        infer::ModelWeights w = infer::gguf_weights(file);
        w.arch = std::make_shared<const Carrying>(w.arch, from);
        const infer::ModelPlan plan = infer::plan_model(w);
        require(infer::footprint(w, plan, infer::ModelOptions{}).handoff_per_row == (from >= 0 ? 2 : 1) * plan.residual * sizeof(float),
                "a handoff row is not the residual's and the carried slot's");
        backend::BackendPtr one = backend::make_cpu_backend(), a = backend::make_cpu_backend(), b = backend::make_cpu_backend();
        for (auto* c : {&one, &a, &b}) (*c)->set_threads(1);
        infer::Model single(w, one);
        infer::Placement p;
        p.mixer_device = {0, 1};
        p.ffn_device = {0, 1};
        p.embed_device = 0;
        p.output_device = 1;
        infer::Model split(w, {a, b}, p);
        single.set_ubatch(2);
        split.set_ubatch(2);
        const std::vector<uint32_t> prompt{3, 1, 4, 1, 5};
        const std::vector<float> x = single.prefill(prompt), y = split.prefill(prompt);
        if (carry) {
            exact(x, y, "a split with a carried slot differs from one device");
            for (int t : {9, 2, 6}) exact(step_row(single, t), step_row(split, t), "a split's step with a carried slot differs from one device");
        } else {
            require(x != y, "a slot that is not carried before layer 1 reached the second stage");
        }
        checked += 2;
    }
    infer::ModelWeights w = infer::gguf_weights(file);
    w.arch = std::make_shared<const Carrying>(w.arch, 0);
    for (bool past : {false, true}) {
        infer::ModelPlan plan = infer::plan_model(w);
        const size_t bad = past ? plan.slots.size() : 0;
        plan.carried = {{bad}};
        require(refusal([&] { infer::Model model(w, plan, {backend::make_cpu_backend()}, infer::Placement{}); }) ==
                    "inference: carried slots must be ascending arena slots past the residual",
                ("a carried slot " + std::to_string(bad) + " accepted").c_str());
    }
    checked += 2;
}

// Three entries layers, layer 0 pooling rows of groups of 2 and layers 1 and 2 reading them (LayerPlan::entry_source); each mixer records the storage layer and Step::appends it is given, and the rest is qwen3's.
struct Reading final : infer::Architecture {
    explicit Reading(std::shared_ptr<const infer::Architecture> base) : base(std::move(base)) {}
    infer::ModelPlan plan(const infer::TensorIndex& t) const override {
        infer::ModelPlan p = base->plan(t);
        p.kv_heads = 0;
        for (size_t l = 0; l < p.layers.size(); ++l) {
            infer::LayerPlan& layer = p.layers[l];
            layer.cache = infer::Cache::entries;
            layer.state_tail = 8;
            layer.native = infer::LayerPlan::Widths{l ? size_t(0) : size_t(16), 8};
            layer.headroom = 128;
            layer.kind = uint8_t(layer.kind | (l << 4));
            if (l) layer.entry_source = 0;
            else {
                layer.kv_pool = 2;
                layer.kv_pool_width = 16;
            }
        }
        return p;
    }
    void fill_tables(std::vector<std::vector<float>>& t, const std::vector<infer::TensorView>& sources) const override { base->fill_tables(t, sources); }
    const infer::rope::Policy& rope_policy() const override { return base->rope_policy(); }
    void embed(const infer::Step& s, const uint32_t* ids) const override { base->embed(s, ids); }
    void mixer(const infer::Step& s) const override { seen.push_back({s.kind >> 4, s.kv_layer, s.appends}); }
    void ffn(const infer::Step& s) const override {
        infer::Step own = s;
        own.kind &= 0x0f;
        base->ffn(own);
    }
    void head(const infer::HeadStep& s) const override { base->head(s); }
    struct Seen {
        int layer;
        size_t kv_layer;
        bool appends;
    };
    std::shared_ptr<const infer::Architecture> base;
    mutable std::vector<Seen> seen;
};

// A reader on its source's device takes the source's storage layer; on another device the first reader there makes a replica of the source's pooled rows and fills it, and a later reader there shares it.
// The fit charges a stage each source before it that its layers read, once.
void entry_replicas() {
    const gguf::GGUFModel file = tiny_qwen(3, 2 * 128, true);
    infer::ModelWeights w = infer::gguf_weights(file);
    const auto arch = std::make_shared<const Reading>(w.arch);
    w.arch = arch;
    infer::ModelOptions options;
    options.state_slots = 1;
    options.kv_backed = true;
    const infer::ModelPlan plan = infer::plan_model(w);
    const infer::Footprint fp = infer::footprint(w, plan, options);
    const size_t pooled = plan.context_length / 2 * 16 * sizeof(float);
    require(fp.reads == std::vector<int>{-1, 0, 0} && fp.pooled == std::vector<size_t>{pooled, 0, 0}, "the fit does not hold the readers' source and its pooled rows");
    infer::DeviceBudget d;
    d.name = "cpu";
    d.bytes = size_t(1) << 30;
    const infer::LayerSplit split = infer::split_layers(fp, {d, d}, 4, {1, 2});
    require(split.stages.at(0).cache == fp.cache[0] && split.stages.at(1).cache == fp.cache[1] + fp.cache[2] + pooled,
            "a stage reading an earlier stage's source is not charged its replica once");
    struct Case {
        std::vector<int> mixer;
        std::vector<bool> appends;
        size_t copies;
    };
    const Case cases[] = {{{0, 0, 0}, {false, false, false}, 1}, {{0, 1, 1}, {false, true, false}, 2}, {{0, 0, 1}, {false, false, true}, 2}, {{0, 1, 2}, {false, true, true}, 3}};
    for (const Case& c : cases) {
        std::vector<backend::BackendPtr> cpus;
        for (int i = 0; i <= c.mixer.back(); ++i) cpus.push_back(backend::make_cpu_backend());
        infer::Placement p;
        p.mixer_device = p.ffn_device = c.mixer;
        p.embed_device = 0;
        p.output_device = c.mixer.back();
        infer::Model model(w, cpus, p, options);
        require(model.kv_allocated_bytes() == c.copies * pooled, "a split does not hold its source's pooled rows once a device");
        arch->seen.clear();
        model.prefill({1, 2, 3});
        require(arch->seen.size() == 3, "a pass did not run each layer's mixer once");
        for (const Reading::Seen& seen : arch->seen)
            require(seen.kv_layer == 0 && seen.appends == c.appends.at(size_t(seen.layer)), ("layer " + std::to_string(seen.layer) + " given another storage layer or fill").c_str());
        checked += 2;
    }
    infer::ModelPlan bad = plan;
    bad.layers[1].entry_source = 2;
    require(refusal([&] { infer::Model model(w, bad, {backend::make_cpu_backend()}, infer::Placement{}, options); }) ==
                "inference: an entries layer reads the pooled rows of an earlier entries layer and keeps none of its own",
            "a reader of a later layer accepted");
    checked += 2;
}

void external_lookup_fits() {
    const auto file = fixture();
    infer::ModelWeights weights = infer::gguf_weights(file);
    infer::ModelPlan plan = infer::plan_model(weights);
    const uint32_t type = quant::GGML_TYPE_Q8_0;
    const size_t columns = 32, rows_in_table = 8;
    const size_t row_bytes = quant::row_bytes(type, columns);
    std::vector<uint8_t> table(row_bytes * rows_in_table);
    const size_t tensor = weights.tensors.size();
    weights.tensors.push_back(infer::TensorView{"external.lookup", {columns, rows_in_table}, type, table.data(), table.size()});
    infer::Role role{static_cast<uint16_t>(plan.role_ids++), infer::Part::mixer, infer::RoleKind::gather,
                     "external.lookup", "", columns, rows_in_table};
    role.tensor = tensor;
    plan.layers[0].roles.push_back(role);
    plan.layers[0].lookup = infer::Lookup{role.id, 2};

    const infer::ModelOptions options;
    const infer::Footprint mapped = infer::footprint(weights, plan, options);
    std::filesystem::path table_path;
    weights.tensors[tensor].row_source = table_source(type, columns, rows_in_table, table.data(), table.size(), &table_path);
    const infer::Footprint external = infer::footprint(weights, plan, options);
    size_t mapped_layer_bytes = 0, external_layer_bytes = 0;
    for (const auto& matrix : mapped.layers[0]) mapped_layer_bytes += matrix.bytes;
    for (const auto& matrix : external.layers[0]) external_layer_bytes += matrix.bytes;
    require(mapped.lookups[0].rows_per_token == 0 && external.lookups[0].rows_per_token == 2 &&
                external.lookups[0].row_bytes == row_bytes && external.lookups[0].io_bytes == 0 &&
                mapped_layer_bytes == external_layer_bytes + table.size(),
            "an external lookup was not separated from its full-table weight cost");
    const infer::Footprint group = infer::footprint(weights, plan, options, 2);
    require(group.lookups[0].rows_per_token == 2 && group.lookups[0].row_bytes == row_bytes,
            "a tensor group did not retain its external lookup footprint");

    // Two direct tables on one set of threads: each counts its own windows and one of them the shared threads'.
    try {
        const auto direct = owning_reader(table_path, true);
        infer::Role second = role;
        second.id = static_cast<uint16_t>(plan.role_ids++);
        plan.layers[1].roles.push_back(second);
        plan.layers[1].lookup = infer::Lookup{second.id, 2};
        weights.tensors.push_back(weights.tensors[tensor]);
        plan.layers[1].roles.back().tensor = tensor + 1;
        const auto io = [&](std::shared_ptr<infer::WeightRows::Threads> one, std::shared_ptr<infer::WeightRows::Threads> two) {
            weights.tensors[tensor].row_source = std::make_shared<const infer::WeightRows>(type, columns, rows_in_table, std::vector<infer::WeightRows::Part>{{direct, 0, table.size()}}, one);
            weights.tensors[tensor + 1].row_source = std::make_shared<const infer::WeightRows>(type, columns, rows_in_table, std::vector<infer::WeightRows::Part>{{direct, 0, table.size()}}, two);
            const infer::Footprint f = infer::footprint(weights, plan, options);
            return f.lookups[0].io_bytes + f.lookups[1].io_bytes;
        };
        const size_t granule = direct->granule(), own = infer::WeightRows::kOwnThreads, pool = infer::WeightRows::kMostReadThreads - 1;
        const auto shared = std::make_shared<infer::WeightRows::Threads>();
        require(granule && io(shared, shared) == (2 * own + pool) * granule, "two tables on one set of threads did not count its windows once");
        require(io(nullptr, nullptr) == 2 * (own + pool) * granule, "two tables on threads of their own did not count the windows of each");
        // Any thread may read either table, so the set's windows are the largest granule's whichever table comes first.
        for (const bool wide_first : {false, true}) {
            infer::WeightRows::Threads mixed;
            mixed.join(wide_first ? 65536 : 0);
            mixed.join(4096);
            mixed.join(wide_first ? 0 : 65536);
            require(mixed.window_bytes() == (3 * own + pool) * 65536, "tables of several granules did not count their threads' windows at the largest");
        }
    } catch (const format::DirectUnavailable&) {
        std::cout << "placement: SKIP direct lookup windows, the file system has no direct reads\n";
    }

    infer::Footprint fit;
    fit.layers.resize(2);
    fit.cache = {0, 0};
    fit.lookups.resize(2);
    const size_t page = core::page_size();
    fit.lookups[0] = {2, row_bytes, page + 1};
    const size_t normal_rows = 3, rows = 5;
    const size_t device_capacity = rows * 2 * row_bytes;
    const auto rounded = [page](size_t bytes) { return (bytes + page - 1) / page * page; };
    const auto host_capacity = [&](size_t token_rows) {
        if (!token_rows) return size_t(0);
        const size_t count = token_rows * 2;
        // A row's key, remap, unique id, held flag and span in the scratch (WeightRows::Scratch).
        return rounded(count * row_bytes) + count * (sizeof(uint64_t) + sizeof(size_t) + sizeof(uint32_t) + 1 + (sizeof(uint64_t) + sizeof(uint8_t*) + sizeof(size_t)));
    };
    // The table's own host bytes and the context's ids are counted once (WeightRows::host_bytes), and a pass's rows and their ids once for each of the two stages' passes in flight (Pass::lookups).
    const size_t windows = rounded(page + 1);
    const auto host_total = [&](size_t token_rows) { return 2 * (host_capacity(token_rows) + token_rows * 2 * sizeof(uint32_t)) + token_rows * 2 * sizeof(uint32_t) + windows; };
    const size_t host_capacity_total = host_total(rows);
    auto device = [](size_t bytes) {
        infer::DeviceBudget d;
        d.name = "device";
        d.bytes = bytes;
        return d;
    };
    const auto normal_only = infer::split_layers(fit, {device(normal_rows * 2 * row_bytes), device(size_t(1) << 20)}, normal_rows,
                                                 {1, 1}, host_total(normal_rows), 1, size_t(0));
    require(normal_only.stages[0].other == normal_rows * 2 * row_bytes && normal_only.host == host_total(normal_rows),
            "a normal-only lookup did not fit its rows and the table's rounded read windows");
    const auto split = infer::split_layers(fit, {device(device_capacity), device(size_t(1) << 20)}, rows, {1, 1},
                                           host_capacity_total, 1, size_t(0));
    require(split.stages[0].other == device_capacity && split.stages[1].other == 0 && split.host == host_capacity_total,
            "external lookup memory was not charged to its layer device, host rows for each pass in flight and the table's windows once");
    bool device_short = false;
    try {
        infer::split_layers(fit, {device(device_capacity - 1), device(size_t(1) << 20)}, rows, {1, 1},
                            host_capacity_total, 1, size_t(0));
    } catch (const std::runtime_error&) { device_short = true; }
    require(device_short, "a device one byte short of packed lookup capacity was accepted");
    bool host_short = false;
    try {
        infer::split_layers(fit, {device(device_capacity), device(size_t(1) << 20)}, rows, {1, 1},
                            host_capacity_total - 1, 1, size_t(0));
    } catch (const std::runtime_error&) { host_short = true; }
    require(host_short, "host lookup pages and index vectors were not fitted exactly");
    // A server's replies' arena (Model::reserve_passes) keeps its own activations and lookup rows beside a pass's arena on every device.
    infer::Footprint replied = fit;
    replied.activations_per_row = 16;
    const size_t replies = rows - normal_rows, held = device_capacity + rows * 16;
    const auto with_replies = infer::split_layers(replied, {device(held), device(size_t(1) << 20)}, normal_rows, {1, 1}, size_t(1) << 30, 2, size_t(0), replies);
    require(with_replies.stages[0].other == held, "a server's replies' arena was not charged beside its passes' rows");
    bool replies_short = false;
    try {
        infer::split_layers(replied, {device(held - 1), device(size_t(1) << 20)}, normal_rows, {1, 1}, size_t(1) << 30, 2, size_t(0), replies);
    } catch (const std::runtime_error&) { replies_short = true; }
    require(replies_short, "a device one byte short of a server's replies' arena was accepted");
    checked += 8;
}

// An embedded drafter's stages placed by the split on numbers alone, a unit of 1 MiB a layer and a stage: whole beside the head where it fits, else on as few other devices as the fit needs, after the busiest device's layer count.
// Layers move to make room, shares fix the layers and leave the stages to the split, a byte short is refused, the drafter's embedding goes with stage 0, and an MTP block is the one-stage case.
void drafter_stages_fit() {
    const size_t MiB = size_t(1) << 20;
    auto model = [&](size_t layers, size_t stages, size_t stage) {
        infer::Footprint fp;
        for (size_t l = 0; l < layers; ++l) fp.layers.push_back({infer::Matrix{0, 1, 1, MiB, true}});
        fp.embedding = fp.output = infer::Matrix{0, 1, 1, MiB / 4, true};
        fp.drafter = {infer::Matrix{0, 1, 1, MiB / 8, true}};
        fp.drafter_embedding = infer::Matrix{0, 1, 1, MiB / 16, false};
        fp.drafter_stages.assign(stages, {infer::Matrix{0, 1, 1, stage, true}});
        fp.drafter_stage_cache = MiB / 32;
        return fp;
    };
    auto device = [](const char* name, size_t bytes) {
        infer::DeviceBudget d;
        d.name = name;
        d.bytes = bytes;
        return d;
    };
    // Room for `units` layers or stages beside the ends a device holds: the first the embedding, the last the head, its drafter part and the stages' cache.
    auto room = [&](double units, bool first, bool last) {
        return size_t(units * double(MiB)) + (first ? MiB / 4 : 0) + (last ? MiB / 4 + MiB / 8 : 0) + MiB / 32;
    };
    auto apart = [](const infer::LayerSplit& s) {
        std::vector<int> d = s.draft_device;
        d.erase(std::unique(d.begin(), d.end()), d.end());
        return size_t(std::count_if(d.begin(), d.end(), [&](int x) { return x != s.output_device; }));
    };
    auto counts = [](const infer::LayerSplit& s) {
        std::vector<int> c;
        for (const auto& st : s.stages) c.push_back(st.count);
        return c;
    };
    const infer::Footprint three = model(4, 3, MiB);
    // Whole beside the head: the head's device holds 2 layers and all 3 stages.
    auto whole = infer::split_layers(three, {device("a", room(2, true, false)), device("b", room(5, false, true) + MiB / 16)}, 1);
    require(counts(whole) == std::vector<int>{2, 2} && whole.draft_device == std::vector<int>{1, 1, 1} && apart(whole) == 0, "a drafter that fits beside the head is not placed there whole");
    require(whole.describe({device("a", 0), device("b", 0)}).find("layers 2-3 and drafter stages 0,1,2") != std::string::npos, "describe does not name the head's drafter stages");
    // The weights figure is the fit's estimate of the device memory they take, each tensor as the device allocates it, and the line names it so.
    infer::LayerSplit charged;
    charged.stages.resize(1);
    charged.stages[0].count = 2;
    charged.stages[0].runs = {{0, 2}};
    charged.stages[0].weights = 3 * (size_t(1) << 29);
    const std::string line = charged.describe({device("a", 0)});
    require(line.find("a: layers 0-1, weight memory 1.50 GiB estimated, ") != std::string::npos && line.find("per member") == std::string::npos,
            ("describe does not name its weights figure an estimate of device memory: " + line).c_str());
    // The head holds one stage beside its two layers: the other two go to the first device, whose table the drafter's embedding reads.
    auto spread = infer::split_layers(three, {device("a", room(4, true, false)), device("b", room(3, false, true))}, 1);
    require(counts(spread) == std::vector<int>{2, 2} && spread.draft_device == std::vector<int>{0, 0, 1}, "stages that do not fit beside the head are not spread in device order");
    require(spread.stages[0].weights == 4 * MiB + MiB / 4 && spread.stages[1].weights == 3 * MiB + MiB / 4 + MiB / 8, "the stages' weights are not counted where they sit");
    require(spread.stages[0].cache == MiB / 32 && spread.stages[1].cache == MiB / 32, "each device holding a stage does not keep the drafter's cache once");
    // A tensor group that splits the embedding keeps a member's rows of it, so stage 0 beside the first layers keeps the drafter's whole table too.
    infer::Footprint rows_split = three;
    rows_split.drafter_embedding_held = false;
    auto split_table = infer::split_layers(rows_split, {device("a", room(4, true, false) + MiB / 16), device("b", room(3, false, true))}, 1);
    require(split_table.draft_device == std::vector<int>{0, 0, 1} && split_table.stages[0].weights == 4 * MiB + MiB / 4 + MiB / 16,
            "stage 0 beside a split embedding does not keep the drafter's whole table");
    bool table_short = false;
    try {
        const auto short_split = infer::split_layers(rows_split, {device("a", room(4, true, false) + MiB / 16 - 1), device("b", room(3, false, true))}, 1);
        table_short = short_split.draft_device != std::vector<int>{0, 0, 1};
    } catch (const std::runtime_error&) { table_short = true; }
    require(table_short, "a device a byte short of the drafter's whole table took stage 0 beside a split embedding");
    // Six layers over three devices, the head holding no stage beside its two: the fit takes one device apart, not two, and the first device keeps the drafter's embedding nowhere.
    const infer::Footprint six = model(6, 3, MiB);
    auto fewest = infer::split_layers(six, {device("a", room(5, true, false)), device("b", room(5, false, false)), device("c", room(2, false, true))}, 1);
    require(counts(fewest) == std::vector<int>{2, 2, 2} && apart(fewest) == 1 && fewest.draft_device.front() == fewest.draft_device.back(), "the fit takes more devices apart from the head than it needs");
    // Stage 0 apart from the head reads the first device's whole table, so its device keeps no copy, and a byte less than its layers and stages moves them.
    auto middle = infer::split_layers(six, {device("a", room(2, true, false)), device("b", room(5, false, false)), device("c", room(2, false, true))}, 1);
    require(middle.draft_device == std::vector<int>{1, 1, 1} && middle.stages[1].weights == 5 * MiB, "stage 0 apart from the head keeps a copy of the drafter's embedding");
    bool middle_short = false;
    try {
        middle_short = infer::split_layers(six, {device("a", room(2, true, false)), device("b", room(5, false, false) - 1), device("c", room(2, false, true))}, 1).draft_device != std::vector<int>{1, 1, 1};
    } catch (const std::runtime_error&) { middle_short = true; }
    require(middle_short, "a device a byte short of its layers and stages took every stage");
    // Ten devices of four layers each at DeepSeek-V4.1-Flash's proportions, a unit of 1/100 GiB: the first and last devices hold no stage beside the table and the head, a middle one no stage beside a table copy.
    // Stage 0's device keeps its layers and its stage alone; with the copy no device holds stage 0, and the base refuses these budgets.
    {
        const size_t u = MiB * 1024 / 100;
        infer::Footprint ds;
        for (size_t l = 0; l < 40; ++l) ds.layers.push_back({infer::Matrix{0, 1, 1, 690 * u, true}});
        ds.embedding = infer::Matrix{0, 1, 1, 141 * u, true};
        ds.output = infer::Matrix{0, 1, 1, 103 * u, true};
        ds.drafter = {infer::Matrix{0, 1, 1, 21 * u, true}};
        ds.drafter_embedding = infer::Matrix{0, 1, 1, 141 * u, false};
        ds.drafter_stages.assign(3, {infer::Matrix{0, 1, 1, 240 * u, true}});
        ds.drafter_stage_cache = 5 * u;
        std::vector<infer::DeviceBudget> ten;
        for (int d = 0; d < 10; ++d) ten.push_back(device(("rocm:" + std::to_string(d)).c_str(), 3140 * u));
        const auto plan = infer::split_layers(ds, ten, 1);
        require(counts(plan) == std::vector<int>(10, 4), "a ten-device plan of 40 layers is not four layers a device");
        // The head's device has room for one stage beside the head, so the fit keeps the last stage there and takes two middle devices apart.
        require(plan.draft_device == std::vector<int>{7, 8, 9}, "the ten-device plan does not put stages 0 and 1 on middle devices and stage 2 beside the head");
        require(plan.stages[(size_t)plan.draft_device[0]].weights == 2760 * u + 240 * u, "stage 0's device does not keep its layers and its stage alone");
        // A group that splits the table: five groups of a member's half of eight layers keep stage 0's copy where it runs, as before.
        infer::Footprint half;
        for (size_t l = 0; l < 40; ++l) half.layers.push_back({infer::Matrix{0, 1, 1, 345 * u, true}});
        half.embedding = infer::Matrix{0, 1, 1, 71 * u, true};
        half.output = infer::Matrix{0, 1, 1, 52 * u, true};
        half.drafter = {infer::Matrix{0, 1, 1, 11 * u, true}};
        half.drafter_embedding = infer::Matrix{0, 1, 1, 141 * u, false};
        half.drafter_embedding_held = false;
        half.drafter_stages.assign(3, {infer::Matrix{0, 1, 1, 120 * u, true}});
        half.drafter_stage_cache = 5 * u;
        const auto groups = infer::split_layers(half, std::vector<infer::DeviceBudget>(ten.begin(), ten.begin() + 5), 1);
        require(counts(groups) == std::vector<int>(5, 8), "a five-group plan of 40 layers is not eight layers a group");
        const size_t s0 = (size_t)groups.draft_device.front();
        require(groups.stages[s0].weights >= 141 * u + 120 * u + 2760 * u, "stage 0 beside a split table does not keep the drafter's whole table");
    }
    // One device holds the model and the drafter to the byte, which reads the table it holds, and refuses one byte less naming the stages.
    const infer::Footprint two = model(2, 3, MiB);
    require(infer::split_layers(two, {device("a", room(5, true, true))}, 1).draft_device == std::vector<int>{0, 0, 0}, "one device does not hold the drafter to the byte");
    bool short_byte = false;
    try { infer::split_layers(two, {device("a", room(5, true, true) - 1)}, 1); }
    catch (const std::runtime_error& e) { short_byte = std::string(e.what()).find("3 drafter stages") != std::string::npos; }
    require(short_byte, "a placement a byte short of the stages is not refused naming them");
    // The busiest device's layers come before the devices apart: 2 and 2 with a stage apart, not 3 and 1 with every stage beside the head, and the least bytes on the busiest device among those.
    auto paced = infer::split_layers(three, {device("a", room(5, true, false)), device("b", room(4, false, true) + MiB / 16)}, 1);
    require(counts(paced) == std::vector<int>{2, 2} && paced.draft_device == std::vector<int>{0, 0, 1}, "the fit puts the head's pace behind keeping the drafter whole");
    // Layers move to make room: with stages of 1.5 layers the first device takes 3 so the head keeps 1 beside every stage.
    const infer::Footprint wide = model(4, 3, 3 * MiB / 2);
    auto moved = infer::split_layers(wide, {device("a", room(3, true, false)), device("b", room(5.5, false, true) + MiB / 16)}, 1);
    require(counts(moved) == std::vector<int>{3, 1} && moved.draft_device == std::vector<int>{1, 1, 1}, "layers do not move to make room for the drafter");
    // Shares fix the layers and the split places the stages.
    auto shared = infer::split_layers(three, {device("a", room(5, true, false)), device("b", room(5, false, true) + MiB / 16)}, 1, {1, 1});
    require(counts(shared) == std::vector<int>{2, 2} && shared.draft_device == std::vector<int>{1, 1, 1}, "shares move the drafter's stages");
    auto shared_apart = infer::split_layers(three, {device("a", room(5, true, false)), device("b", room(2, false, true))}, 1, {1, 1});
    require(shared_apart.draft_device == std::vector<int>{0, 0, 0}, "shares keep the stages beside a head with no room for them");
    // An MTP block is one stage: beside the head where it fits, else apart.
    const infer::Footprint mtp = model(2, 1, MiB);
    auto mtp_head = infer::split_layers(mtp, {device("a", room(1, true, false)), device("b", room(2, false, true) + MiB / 16)}, 1);
    auto mtp_apart = infer::split_layers(mtp, {device("a", room(2, true, false)), device("b", room(1, false, true))}, 1);
    require(mtp_head.draft_device == std::vector<int>{1} && mtp_apart.draft_device == std::vector<int>{0}, "a one-stage drafter is not placed as the others");
    // A group's stage devices are its first members'.
    require(infer::placement_for(spread, 2).draft_device == std::vector<int>{0, 0, 2}, "a group's drafter stages are not its first members'");
    // A paired drafter reads one target layer a stage, so a footprint with another count of stages is refused rather than read past its stages.
    infer::Footprint unpaired = three;
    unpaired.drafter_pairs = {0, 1, 2, 3};
    bool unpaired_refused = false;
    try { (void)infer::split_layers(unpaired, {device("a", room(5, true, false)), device("b", room(5, false, true) + MiB / 16)}, 1); }
    catch (const std::logic_error& e) { unpaired_refused = std::string(e.what()).find("not one stage a target layer") != std::string::npos; }
    require(unpaired_refused, "a paired drafter whose pairs and stages differ in count is not refused");
    checked += 16;
}

// The layer split fitted to device budgets (model/layer_split.hpp): even shares where room allows, a device without room left out, a host given only what the others cannot hold, tied weights counted once, and the fit exact against one device.
void layer_split_fits() {
    const auto weights = fixture();
    const infer::ModelOptions options;
    const size_t GiB = size_t(1) << 30, MiB = size_t(1) << 20;
    const infer::ModelWeights views = infer::gguf_weights(weights);
    const infer::Footprint fp = infer::footprint(views, infer::plan_model(views), options);
    // The fixture's two layers of equal shape, and no output.weight, so the head reads the embedding.
    size_t layer0 = 0, layer1 = 0;
    for (const auto& m : fp.layers.at(0)) layer0 += m.bytes;
    for (const auto& m : fp.layers.at(1)) layer1 += m.bytes;
    require(fp.layers.size() == 2 && layer0 == layer1 && layer0 > 0 && fp.tied && fp.output.bytes == fp.embedding.bytes &&
                fp.output_norm.bytes == 8 * sizeof(float) && fp.cache.size() == 2 && fp.cache[0] > 0 && fp.cache[1] == fp.cache[0],
            "footprint does not describe the model");
    ++checked;
    // A device that copies weights keeps back what it keeps free beside its scratch (Backend::memory_kept); a host keeps none.
    auto budget = [](const char* name, std::optional<size_t> bytes, bool host = false) {
        infer::DeviceBudget d;
        d.name = name;
        d.bytes = bytes;
        d.host = host;
        d.scratch = host ? 0 : ((size_t)256 << 20) + bytes.value_or(0) / 20;
        return d;
    };
    auto split = [&](std::vector<infer::DeviceBudget> d, std::vector<int> shares = {}) {
        return infer::split_layers(fp, d, 2, shares);
    };
    auto fails = [&](std::vector<infer::DeviceBudget> d, std::vector<int> shares, const char* what) {
        bool caught = false;
        try { split(d, shares); } catch (const std::runtime_error&) { caught = true; }
        require(caught, what);
        ++checked;
    };

    auto even = split({budget("a", GiB), budget("b", GiB)});
    require(even.stages[0].count == 1 && even.stages[1].count == 1, "two devices with room do not share the layers");
    require(even.embed_device == 0 && even.output_device == 1, "embedding and head not on the first and last stages");
    const infer::Placement placed = infer::placement_for(even);
    require(placed.mixer_device == std::vector<int>({0, 1}) && placed.ffn_device == std::vector<int>({0, 1}) &&
                placed.embed_device == 0 && placed.output_device == 1,
            "a layer's attention and feed-forward block on different devices");
    ++checked;

    // 100 MiB is below a device's reserve, so it takes nothing and the other carries the embedding and head too.
    auto one = split({budget("small", GiB / 10), budget("b", GiB)});
    require(one.stages[0].count == 0 && one.stages[1].count == 2 && one.embed_device == 1 && one.output_device == 1,
            "a device without room was given layers");
    ++checked;

    auto host = split({budget("cpu", GiB, true), budget("gpu", GiB)});
    require(host.stages[0].count == 0 && host.stages[1].count == 2, "a host device took layers another device could hold");
    // No reading is a device that cannot tell, which is not checked; a reading of zero is a full device.
    auto unknown = split({budget("a", std::nullopt), budget("b", std::nullopt)});
    require(unknown.stages[0].count == 1 && unknown.stages[1].count == 1, "devices of unknown room not shared evenly");
    checked += 2;
    fails({budget("a", 0), budget("b", 0)}, {}, "devices reporting no free memory were given layers");

    // Two 100 MiB layers, an untied 300 MiB embedding and head, 1 MiB of cache a layer, a CPU and a device of 1 GiB each.
    // With every layer on the device, the embedding joins the head there and one layer no longer fits; the CPU takes it back as its first stage.
    infer::Footprint heavy;
    heavy.layers.assign(2, {infer::Matrix{8, 4096, 1, 100 * MiB}});
    heavy.embedding = infer::Matrix{8, 4096, 1, 300 * MiB};
    heavy.output = infer::Matrix{8, 4096, 1, 300 * MiB};
    heavy.output_norm = infer::Matrix{0, 4096, 1, 16384};
    heavy.cache.assign(2, MiB);
    auto back = infer::split_layers(heavy, {budget("cpu", GiB, true), budget("gpu", GiB)}, 1);
    require(back.stages[0].count == 1 && back.stages[1].count == 1 && back.embed_device == 0 && back.output_device == 1,
            "a host device dropped from the fit did not take the layer the device could not hold");
    // A tied head on the embedding's device is kept once, and its norm is still counted.
    heavy.tied = true;
    heavy.output = heavy.embedding;
    auto tied = infer::split_layers(heavy, {budget("gpu", 4 * GiB)}, 1);
    require(tied.stages[0].weights == 2 * 100 * MiB + 300 * MiB + 16384, "tied embedding and head not counted as one buffer and a norm");
    // What a backend keeps beside a matrix counts: with a copy of every weight, 600 MiB holds one layer where it held both.
    infer::DeviceBudget copying = budget("gpu", 600 * MiB);
    copying.resident = [](const infer::Matrix& m) { return 2 * m.bytes; };
    heavy.tied = false;
    heavy.embedding.bytes = heavy.output.bytes = MiB;
    auto plain = infer::split_layers(heavy, {budget("gpu", 600 * MiB), budget("cpu", GiB, true)}, 1);
    auto doubled = infer::split_layers(heavy, {copying, budget("cpu", GiB, true)}, 1);
    require(plain.stages[0].count == 2 && doubled.stages[0].count < 2 && doubled.stages[1].count > 0,
            "a backend's resident copies were not counted");
    checked += 3;

    // Layers of unequal size are placed by their own sizes: a 400 MiB layer and three of 10 MiB fit devices of 800 and 500 MiB, the large one alone on the first.
    infer::Footprint uneven;
    for (size_t mib : {400, 10, 10, 10}) uneven.layers.push_back({infer::Matrix{8, 4096, 1, mib * MiB, true}});
    uneven.embedding = uneven.output = infer::Matrix{8, 4096, 1, MiB, true};
    uneven.cache.assign(4, MiB);
    auto sized = infer::split_layers(uneven, {budget("a", 800 * MiB), budget("b", 500 * MiB)}, 1);
    require(sized.stages[0].count >= 1 && sized.stages[0].count + sized.stages[1].count == 4, "layers of unequal size did not fit by their sizes");
    // Three equal devices share three equal layers one each.
    infer::Footprint three;
    three.layers.assign(3, {infer::Matrix{8, 4096, 1, 10 * MiB, true}});
    three.embedding = three.output = infer::Matrix{8, 4096, 1, MiB, true};
    auto thirds = infer::split_layers(three, {budget("a", GiB), budget("b", GiB), budget("c", GiB)}, 1);
    require(thirds.stages[0].count == 1 && thirds.stages[1].count == 1 && thirds.stages[2].count == 1,
            "three equal devices did not share three equal layers");
    // Every layer costs the same, so the busiest device runs as few as fit: six 10 MiB layers beside a 40 MiB embedding and a 40 MiB head go two a device, where balancing bytes would give the middle device four.
    infer::Footprint ends;
    ends.layers.assign(6, {infer::Matrix{8, 4096, 1, 10 * MiB, true}});
    ends.embedding = ends.output = infer::Matrix{8, 4096, 1, 40 * MiB, true};
    auto counted = infer::split_layers(ends, {budget("a", GiB), budget("b", GiB), budget("c", GiB)}, 1);
    require(counted.stages[0].count == 2 && counted.stages[1].count == 2 && counted.stages[2].count == 2,
            "the fit balanced bytes rather than layers");
    checked += 3;

    // Each layer's cache is its own, as a model whose layers keep KV and states has them: four 10 MiB layers, the last keeping 500 MiB of cache and the others none.
    // A device with room for 400 MiB cannot run that last layer, which its suffix of layers always holds, so it takes none, where caches spread evenly would give it two.
    const std::vector<infer::DeviceBudget> roomy{infer::DeviceBudget{"a", 2 * GiB, false, {}, 0, 0}, infer::DeviceBudget{"b", 400 * MiB, false, {}, 0, 0}};
    infer::Footprint caches;
    caches.layers.assign(4, {infer::Matrix{8, 4096, 1, 10 * MiB, true}});
    caches.embedding = caches.output = infer::Matrix{8, 4096, 1, MiB, true};
    caches.cache = {0, 0, 0, 500 * MiB};
    auto last_heavy = infer::split_layers(caches, roomy, 1);
    require(last_heavy.stages[0].count == 4 && last_heavy.stages[1].count == 0 && last_heavy.stages[0].cache == 500 * MiB,
            "a layer's own cache was not counted where it sits");
    // With the cache on the first layer the same devices share the layers two each, and each stage counts the cache of its own layers.
    caches.cache = {500 * MiB, 0, 0, 0};
    auto first_heavy = infer::split_layers(caches, roomy, 1);
    require(first_heavy.stages[0].count == 2 && first_heavy.stages[1].count == 2 && first_heavy.stages[0].cache == 500 * MiB &&
                first_heavy.stages[1].cache == 0,
            "a stage's cache is not the sum of its own layers' caches");
    // A cache for some layers and not others is the caller's error.
    caches.cache = {MiB, MiB, MiB};
    bool partial = false;
    try { infer::split_layers(caches, roomy, 1); } catch (const std::logic_error&) { partial = true; }
    require(partial, "a cache for three of four layers was accepted");
    checked += 3;

    // A tied head on the embedding's device is charged as the head keeps it: a backend's copy of a product matrix counts once, beside the shared buffer.
    infer::Footprint tied_f32;
    tied_f32.layers.assign(2, {infer::Matrix{0, 4096, 1, 10 * MiB, true}});
    tied_f32.embedding = infer::Matrix{0, 4096, 1000, 16 * MiB, false};
    tied_f32.output = tied_f32.embedding;
    tied_f32.output.product = true;
    tied_f32.tied = true;
    infer::DeviceBudget padding = budget("gpu", 4 * GiB);
    padding.resident = [](const infer::Matrix& m) { return m.product ? 2 * m.bytes : m.bytes; };
    auto tied_padded = infer::split_layers(tied_f32, {padding}, 1);
    require(tied_padded.stages[0].weights == 2 * 2 * 10 * MiB + 2 * 16 * MiB, "a tied head's copy on the embedding's device not counted");
    // The host's logits and staging fit the host: refused beside GPUs alone when the host has too little, carried by a CPU that runs layers.
    infer::Footprint logits = three;
    logits.logits_per_row = 64 * MiB;
    bool refused = false;
    try { infer::split_layers(logits, {budget("a", GiB), budget("b", GiB)}, 4, {}, 128 * MiB); } catch (const std::runtime_error&) { refused = true; }
    auto carried = infer::split_layers(logits, {budget("cpu", 2 * GiB, true), budget("a", GiB)}, 4, {1, 2}, 128 * MiB);
    require(refused && carried.host == 4 * 64 * MiB && carried.stages[0].other >= carried.host, "the host's logits not fitted to the host");
    // A caller that keeps its own count of logits rows, as a server does for its passes in flight, is fitted for that count, fewer or more than a pass's rows.
    auto fewer = infer::split_layers(logits, {budget("cpu", 2 * GiB, true), budget("a", GiB)}, 4, {1, 2}, 128 * MiB, 2, 2);
    auto more = infer::split_layers(logits, {budget("cpu", 2 * GiB, true), budget("a", GiB)}, 4, {1, 2}, 128 * MiB, 2, 8);
    require(fewer.host == 2 * 64 * MiB && more.host == 8 * 64 * MiB, "the logits rows the caller keeps not the ones fitted");
    checked += 3;
    // A head's device that keeps argmax passes' logits rows (Model::argmax_buffers) is fitted for as many as a verify takes, at most the logits rows the caller keeps, and a device without them is not.
    infer::Footprint argmax = three;
    argmax.argmax_per_row = 64 * MiB + 4;
    argmax.argmax_rows = 3;
    // No reserve, which would follow the budget's bytes.
    auto keeper = [&](size_t bytes, bool keeps = true) {
        infer::DeviceBudget d = budget("a", bytes);
        d.scratch = 0;
        d.argmax = keeps;
        return d;
    };
    const auto open = infer::split_layers(argmax, {keeper(4 * GiB, false)}, 4, {}, std::nullopt, 1, 2);
    const size_t held = open.stages[0].weights + open.stages[0].cache + open.stages[0].other;
    bool short_rows = false;
    try { infer::split_layers(argmax, {keeper(held + 2 * argmax.argmax_per_row - 1)}, 4, {}, std::nullopt, 1, 2); } catch (const std::runtime_error&) { short_rows = true; }
    infer::split_layers(argmax, {keeper(held + 2 * argmax.argmax_per_row)}, 4, {}, std::nullopt, 1, 2);
    infer::split_layers(argmax, {keeper(held, false)}, 4, {}, std::nullopt, 1, 2);
    bool short_verify = false;
    try { infer::split_layers(argmax, {keeper(held + 3 * argmax.argmax_per_row - 1)}, 4, {}, std::nullopt, 1, 8); } catch (const std::runtime_error&) { short_verify = true; }
    infer::split_layers(argmax, {keeper(held + 3 * argmax.argmax_per_row)}, 4, {}, std::nullopt, 1, 8);
    require(short_rows && short_verify, "a head's device fitted without the argmax passes' logits rows it keeps");
    require(!infer::budgets_for({std::make_shared<backend::CpuBackend>()}, {"cpu"})[0].argmax, "the CPU fitted for argmax rows it keeps on the host");
    checked += 7;
    // Only passes that take argmax, as generate's do, are charged for its rows: a server's mark of a verify's rows charges none.
    {
        const gguf::GGUFModel file = fixture();
        const infer::ModelWeights w = infer::gguf_weights(file);
        const infer::ModelPlan plan = infer::plan_model(w);
        infer::ModelOptions served;
        served.mark_slots = 1;
        served.mark_rows = 64;
        infer::ModelOptions verifying = served, stepping;
        verifying.argmax_rows = 64;
        stepping.argmax_rows = 1;
        require(infer::footprint(w, plan, served).argmax_rows == 0 && infer::footprint(w, plan, verifying).argmax_rows == 64 &&
                    infer::footprint(w, plan, stepping).argmax_rows == 1,
                "argmax rows charged to passes that take none, or not to those that take them");
        checked += 1;
    }
    // The host keeps the position tables, two handoff buffers on each used device but the last, which sends nothing, and each used backend's staging, never an unused one's.
    // Two devices staging 68 MiB each beside 64 MiB of tables need 202 MiB of the host: with 140 MiB free one device runs every layer, and with 100 MiB none can.
    infer::Footprint staged = three;
    staged.tables = 64 * MiB;
    staged.handoff_per_row = MiB;
    auto device = [&](const char* name) {
        infer::DeviceBudget d = budget(name, GiB);
        d.host_side = 68 * MiB;
        return d;
    };
    auto alone = infer::split_layers(staged, {device("a"), device("b")}, 1, {}, 140 * MiB);
    require(alone.stages[0].count + alone.stages[1].count == 3 && (alone.stages[0].count == 0 || alone.stages[1].count == 0) &&
                alone.host == 64 * MiB + 68 * MiB,
            "a device was used whose staging the host cannot hold");
    bool short_host = false;
    try { infer::split_layers(staged, {device("a"), device("b")}, 1, {}, 100 * MiB); } catch (const std::runtime_error&) { short_host = true; }
    auto both = infer::split_layers(staged, {device("a"), device("b")}, 1, {}, GiB);
    require(short_host && both.stages[0].count && both.stages[1].count && both.host == 64 * MiB + 2 * 68 * MiB + 2 * MiB,
            "the host's tables, handoff and staging not counted, or the last stage's handoff counted");
    // A handoff buffer per pass slot on each device that sends, two at least: four slots over two devices hold four rows, one slot two, and over three devices eight.
    auto four_slots = infer::split_layers(staged, {device("a"), device("b")}, 1, {}, GiB, 4);
    auto one_slot = infer::split_layers(staged, {device("a"), device("b")}, 1, {}, GiB, 1);
    auto three_four = infer::split_layers(staged, {device("a"), device("b"), device("c")}, 1, {}, GiB, 4);
    require(four_slots.host == 64 * MiB + 2 * 68 * MiB + 4 * MiB && one_slot.host == both.host &&
                three_four.host == 64 * MiB + 3 * 68 * MiB + 8 * MiB,
            "the handoff buffers of the pass slots not counted on the sending devices alone");
    // Shares that leave a device out do not charge its staging.
    auto first_only = infer::split_layers(staged, {device("a"), device("b")}, 1, {1, 0}, 140 * MiB);
    require(first_only.stages[0].count == 3 && first_only.host == 64 * MiB + 68 * MiB, "an unused device's staging charged to the host");
    // A CPU that runs layers reads the host's tables in place: counted once, in the host's needs it carries, not again as its own.
    auto on_cpu = infer::split_layers(staged, {budget("cpu", 2 * GiB, true), device("a")}, 1, {1, 2});
    require(on_cpu.host == 64 * MiB + 68 * MiB + 2 * MiB && on_cpu.stages[0].other == staged.activations_per_row + on_cpu.host,
            "the CPU's alias of the host's tables counted twice");
    checked += 5;

    // A projection with a trailing singleton axis is the same product weight: the footprint follows the tensor's role, not its rank.
    auto singleton = weights;
    for (auto& t : singleton.tensors)
        if (t.name.compare(0, 4, "blk.") == 0 && t.ne.size() == 2) t.ne.push_back(1);
    const infer::ModelWeights singleton_views = infer::gguf_weights(singleton);
    const infer::Footprint fs = infer::footprint(singleton_views, infer::plan_model(singleton_views), options);
    size_t products = 0, singleton_products = 0;
    for (size_t l = 0; l < fp.layers.size(); ++l)
        for (size_t i = 0; i < fp.layers[l].size(); ++i) {
            products += fp.layers[l][i].product;
            singleton_products += fs.layers[l][i].product && fs.layers[l][i].rows == fp.layers[l][i].rows;
        }
    require(products == 2 * 7 && singleton_products == products, "projection roles not recognized with a singleton axis");
    ++checked;

    auto shared = split({budget("a", GiB), budget("b", GiB)}, {2, 0});
    require(shared.stages[0].count == 2 && shared.output_device == 0, "layer shares not honored");
    ++checked;
    fails({budget("a", GiB), budget("b", GiB)}, {1}, "a share per device not required");
    fails({budget("a", GiB), budget("b", GiB)}, {0, 0}, "shares that are all zero accepted");
    // Shares are proportions: 5:3 of two layers rounds to one each, 1:0 gives both to the first.
    auto ratio = split({budget("a", GiB), budget("b", GiB)}, {5, 3});
    auto whole = split({budget("a", GiB), budget("b", GiB)}, {1, 0});
    require(ratio.stages[0].count == 1 && ratio.stages[1].count == 1 && whole.stages[0].count == 2 && whole.stages[1].count == 0,
            "layer shares not taken as proportions");
    ++checked;
    fails({budget("a", GiB / 10), budget("b", GiB / 10)}, {}, "a model with no room accepted");
    fails({budget("a", GiB / 10), budget("b", GiB)}, {1, 1}, "shares past a device's room accepted");

    auto one_cpu = std::make_shared<backend::CpuBackend>();
    auto a = std::make_shared<backend::CpuBackend>(), b = std::make_shared<backend::CpuBackend>();
    for (auto& c : {one_cpu, a, b}) c->set_threads(1);
    infer::Model single(infer::gguf_weights(weights), one_cpu);
    infer::Model fitted(infer::gguf_weights(weights), {a, b}, placed);
    const std::vector<uint32_t> prompt{2, 7, 1, 8, 2, 8};
    exact(single.prefill(prompt), fitted.prefill(prompt), "fitted split prefill differs from one device");
    for (int t : {3, 14, 1}) exact(step_row(single, t), step_row(fitted, t), "fitted split step differs from one device");
    ++checked;

    // The one placement entry (infer::place_model): budgets asked of the backends, a split by shares exact against one device, the request's ubatch applied, and the refusals of experts on the CPU and of a stream point without them.
    auto cpus = [] {
        std::vector<backend::BackendPtr> v{std::make_shared<backend::CpuBackend>(), std::make_shared<backend::CpuBackend>()};
        for (auto& c : v) c->set_threads(1);
        return v;
    };
    // What place_model refuses the request with, or nothing when it places the model.
    auto refusal = [&](const gguf::GGUFModel& m, std::vector<backend::BackendPtr> backends, const infer::PlacementRequest& r) {
        try { infer::place_model(infer::gguf_weights(m), std::move(backends), r, options); }
        catch (const std::runtime_error& e) { return std::string(e.what()); }
        return std::string();
    };
    const auto asked = infer::budgets_for(cpus(), {"cpu", "cpu"});
    require(asked.size() == 2 && asked[0].host && asked[0].scratch == asked[0].bytes.value_or(0) / 20 && asked[0].resident,
            "a CPU's budget and scratch reserve not asked of the backend");
    infer::PlacementRequest request;
    request.names = {"cpu", "cpu"};
    request.shares = {1, 1};
    request.ubatch = 3;
    infer::PlacedModel placed_split = infer::place_model(infer::gguf_weights(weights), cpus(), request, options);
    single.reset();
    exact(single.prefill(prompt), placed_split.model->prefill(prompt), "place_model split prefill differs from one device");
    require(placed_split.model->prefill_batch() == 3 && !placed_split.plan.empty(), "place_model did not apply the ubatch or describe the split");
    // The experts go to a CPU placed beside the devices, so a routed model refuses them where the CPU is listed among several, by the name of the flag given.
    const auto moe = tiny_qwen_moe(2, 2 * 128, true);
    for (const int cpu_moe : {1, -1}) {
        request.cpu_moe = cpu_moe;
        const std::string flag = cpu_moe < 0 ? "--cpu-moe" : "--n-cpu-moe";
        require(refusal(moe, cpus(), request).rfind(flag + ": not with the CPU as a device of a split", 0) == 0,
                "experts on the CPU accepted with the CPU among several devices, or refused by another flag's name");
    }
    // The request's pass slots reach the fit: two CPUs reporting 1 GiB free hold two slots' handoff buffers and not 2^30 slots'.
    struct SmallCpu : backend::CpuBackend {
        std::optional<size_t> memory_available() const override { return size_t(1) << 30; }
    };
    auto small = [] {
        std::vector<backend::BackendPtr> v{std::make_shared<SmallCpu>(), std::make_shared<SmallCpu>()};
        for (auto& c : v) c->set_threads(1);
        return v;
    };
    request.cpu_moe = 0;
    request.slots = 2;
    require(infer::place_model(infer::gguf_weights(weights), small(), request, options).model->pipelined(), "two pass slots do not fit two CPUs");
    request.slots = size_t(1) << 30;
    bool slots_refused = false;
    try { infer::place_model(infer::gguf_weights(weights), small(), request, options); } catch (const std::runtime_error&) { slots_refused = true; }
    require(slots_refused, "the handoff buffers of the request's pass slots not counted by place_model");
    // A stream point has nothing to stream without experts on the CPU, so place_model refuses it for every caller, whatever the caller checked first.
    infer::PlacementRequest stream_alone;
    stream_alone.names = {"cpu"};
    stream_alone.stream_from = 1;
    require(!refusal(weights, {std::make_shared<backend::CpuBackend>()}, stream_alone).empty(), "a stream point accepted without experts on the CPU");
    // A model without routed layers has no experts to put on the CPU, so the CPU and a device that reads host memory in place refuse the flags alike, by the name of the flag given.
    for (const int cpu_moe : {1, -1}) {
        infer::PlacementRequest dense;
        dense.names = {"cpu"};
        dense.cpu_moe = cpu_moe;
        const std::string expected = std::string(cpu_moe < 0 ? "--cpu-moe" : "--n-cpu-moe") + ": the model has no expert layers";
        require(refusal(weights, {std::make_shared<backend::CpuBackend>()}, dense) == expected,
                "experts on the CPU accepted on a model without routed layers on the CPU, or refused by another flag's name");
        require(refusal(weights, {std::make_shared<HostMemoryDevice>()}, dense) == expected,
                "experts on the CPU accepted on a model without routed layers beside a device, or refused by another flag's name");
    }
    // The CPU alone runs the experts where they are, so the flags would move none and are refused by the name given.
    auto cpu_plain = std::make_shared<CountingCpu>();
    cpu_plain->set_threads(1);
    infer::PlacementRequest experts_on_cpu;
    experts_on_cpu.names = {"cpu"};
    for (const int cpu_moe : {1, -1}) {
        experts_on_cpu.cpu_moe = cpu_moe;
        require(refusal(moe, {std::make_shared<backend::CpuBackend>()}, experts_on_cpu) ==
                    std::string(cpu_moe < 0 ? "--cpu-moe" : "--n-cpu-moe") + ": the experts already run on the CPU, the only device; list a Vulkan, ROCm or CUDA device",
                "experts on the CPU accepted with the CPU alone, or refused by another flag's name");
    }
    const std::vector<float> routed = infer::Model(infer::gguf_weights(moe), cpu_plain).prefill(prompt);
    // Reading weights in place does not make a backend the CPU: experts on the CPU beside such a device run on a CPU placed beside it, the residual crossing each way, with the same logits.
    auto host_device = std::make_shared<HostMemoryDevice>();
    host_device->set_threads(1);
    const infer::PlacedModel experts_beside = infer::place_model(infer::gguf_weights(moe), {host_device}, experts_on_cpu, options);
    exact(routed, experts_beside.model->prefill(prompt), "experts on a CPU beside a device differ from the model on one CPU");
    require(host_device->copies > 0 && host_device->writes > 0, "experts on the CPU stayed on a device that reads in place");
    checked += 9;
}

// Three layers placed by place_model over two CPU backends at shares 1:2 and over three at 1:1:1, prompts chunked at ubatch 3.
// A 13-token prompt is five chunks, more than the stages, so the pipelined prefill reuses its pass slots and both handoff buffers of every stage but the last.
struct PipelinedSplit {
    std::vector<int> shares;
    int last_layers;   // the layers the last stage runs
};
const PipelinedSplit kPipelined[] = {{{1, 2}, 2}, {{1, 1, 1}, 1}};
const std::vector<uint32_t> kPrompt{3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9};

infer::PlacedModel pipelined(const gguf::GGUFModel& weights, std::vector<backend::BackendPtr> backends, const std::vector<int>& shares) {
    infer::PlacementRequest request;
    request.names.assign(backends.size(), "cpu");
    request.shares = shares;
    request.ubatch = 3;
    for (auto& b : backends) b->set_threads(1);
    return infer::place_model(infer::gguf_weights(weights), std::move(backends), request, infer::ModelOptions{});
}

// The prompt, decode steps after it, a second prompt continuing that history, every row score() hands out, and a pass of a decoding sequence beside a fresh prompt, each exact against one backend.
// With backends playing devices every stage past the first waits on its devices, so the prompt records it on a thread of its own (Model::run_chunks), and those stages must have submitted from no thread but theirs.
void pipelined_matches_single(bool devices) {
    for (bool tied : {true, false}) {
        const auto weights = tiny_qwen(3, 2 * 128, tied);
        for (const PipelinedSplit& ps : kPipelined) {
            auto one = std::make_shared<backend::CpuBackend>();
            one->set_threads(1);
            infer::Model single(infer::gguf_weights(weights), one);
            single.set_ubatch(3);
            std::vector<std::shared_ptr<FailingCpu>> stages;
            std::vector<backend::BackendPtr> cpus;
            for (size_t i = 0; i < ps.shares.size(); ++i) {
                stages.push_back(std::make_shared<FailingCpu>());
                stages.back()->plays_device = devices;
                cpus.push_back(stages.back());
            }
            infer::PlacedModel placed = pipelined(weights, cpus, ps.shares);
            infer::Model& split = *placed.model;
            const size_t V = single.n_vocab();

            for (auto& s : stages) s->submitters.clear();
            exact(single.prefill(kPrompt), split.prefill(kPrompt), "pipelined prefill differs from one device");
            for (size_t i = 1; i < stages.size(); ++i)
                require(!stages[i]->submitters.empty() && (stages[i]->submitters.count(std::this_thread::get_id()) == 0) == devices,
                        devices ? "a stage that waits on its devices was recorded on the prompt's thread" : "a stage on the host was recorded on another thread");
            for (int t : {7, 9, 3}) exact(step_row(single, t), step_row(split, t), "step after a pipelined prefill differs from one device");
            const std::vector<uint32_t> more{2, 7, 1, 8, 2, 8, 1};
            exact(single.prefill(more), split.prefill(more), "a pipelined prompt continuing a history differs from one device");
            require(split.n_tokens() == 23 && single.n_tokens() == 23 && split.kv_used_bytes() == single.kv_used_bytes(),
                    "pipelined history differs from one device");
            checked += 3;

            std::vector<float> scored;
            single.score(kPrompt, [&](size_t, const float* logits) { scored.insert(scored.end(), logits, logits + V); });
            size_t rows = 0;
            bool same = scored.size() == kPrompt.size() * V;
            split.score(kPrompt, [&](size_t pos, const float* logits) {
                same = same && pos == rows && rows < kPrompt.size() && !std::memcmp(logits, &scored[pos * V], V * sizeof(float));
                ++rows;
            });
            require(same && rows == kPrompt.size(), "a scored row differs from one device");
            ++checked;

            // The budget is two blocks, so the default sequences give theirs back first.
            single.reset();
            split.reset();
            infer::Sequence a = split.make_sequence(), b = split.make_sequence();
            infer::Sequence c = single.make_sequence(), d = single.make_sequence();
            infer::ExecContext xs, xc;
            const infer::BatchEntry history_split{&a, kPrompt.data(), 4, false}, history_single{&c, kPrompt.data(), 4, false};
            split.forward(xs, &history_split, 1);
            single.forward(xc, &history_single, 1);
            const uint32_t next = 6;
            const infer::BatchEntry es[2] = {{&a, &next, 1, true}, {&b, more.data(), more.size(), true}};
            const infer::BatchEntry ec[2] = {{&c, &next, 1, true}, {&d, more.data(), more.size(), true}};
            split.forward(xs, es, 2);
            single.forward(xc, ec, 2);
            for (size_t r = 0; r < 2; ++r)
                require(!std::memcmp(xs.logits(r), xc.logits(r), V * sizeof(float)), "a two-sequence pass differs from one device");
            // Every stage but the last sends, through two handoff buffers; the last sends nothing and keeps none.
            bool handoffs = xs.handoff.size() == ps.shares.size();
            for (size_t dev = 0; handoffs && dev < ps.shares.size(); ++dev) handoffs = xs.handoff[dev].size() == (dev + 1 < ps.shares.size() ? 2u : 0u);
            require(handoffs, "handoff buffers of a pipelined split not two on each stage that sends and none on the last");
            require(a.length() == 5 && b.length() == more.size(), "a two-sequence pass did not commit both");
            ++checked;
        }
    }
}

// A prompt cut into other slices gives the same bits: on each split, with backends playing devices, the prompt at ubatch 3 to 13 and again at 3, each from an empty history, and the step after it, against one backend reading it whole.
// Later prefills take the slices their measured periods price (infer::SlicePeriods), and a fresh split's first the cut without prices, its second slice halved, so two slicings are checked on any machine.
void pipelined_slicings_match() {
    const auto weights = tiny_qwen(3, 2 * 128, true);
    auto one = std::make_shared<backend::CpuBackend>();
    one->set_threads(1);
    infer::Model single(infer::gguf_weights(weights), one);
    single.set_ubatch((int)kPrompt.size());
    const std::vector<float> whole = single.prefill(kPrompt), after = step_row(single, 7);
    require(single.prefill_slices() == 1, "one backend did not read the prompt in one slice");
    for (const PipelinedSplit& ps : kPipelined) {
        const auto place = [&] {
            std::vector<backend::BackendPtr> cpus;
            for (size_t i = 0; i < ps.shares.size(); ++i) {
                auto b = std::make_shared<FailingCpu>();
                b->plays_device = true;
                cpus.push_back(b);
            }
            return pipelined(weights, cpus, ps.shares);
        };
        const auto read = [&](infer::Model& split, int ub, bool fresh) {
            split.reset();
            split.set_ubatch(ub);
            exact(whole, split.prefill(kPrompt), "a pipelined prompt cut into other slices differs from one backend");
            exact(after, step_row(split, 7), "a step after a pipelined prompt cut into other slices differs from one backend");
            const size_t n = split.prefill_slices(), least = (kPrompt.size() + (size_t)ub - 1) / (size_t)ub;
            require(n >= least && n <= kPrompt.size(), "a pipelined prompt's slices passed the ubatch");
            std::vector<double> unpriced;
            require(!fresh || n == infer::SlicePeriods{}.cut(0, kPrompt.size(), ps.shares.size(), (size_t)ub, 0, unpriced).size(), "a fresh split's first prompt did not take the cut without prices");
            checked += 2;
        };
        infer::PlacedModel placed = place(), other = place();
        read(*other.model, 5, true);
        bool fresh = true;
        for (int ub : {3, 4, 5, 6, 8, 13, 3}) {
            read(*placed.model, ub, fresh);
            fresh = false;
        }
    }
}

// A stage playing a device: each submission spins `line`'s time for its widest matmul, and busy_ms reports `reported`'s, as device timestamps would, so host load moves no price; `cut` collects those rows.
struct TimedCpu : FailingCpu {
    infer::StageLine line, reported;
    size_t rows = 0;
    std::vector<size_t> cut;
    std::mutex busy_mutex;
    std::vector<double> busy{0.0};   // by ticket, the reported time of every submission up to it
    TimedCpu(infer::StageLine l, infer::StageLine r) : line(l), reported(r) { plays_device = true; }
    explicit TimedCpu(infer::StageLine l) : TimedCpu(l, l) {}
    void matmul(backend::WeightView weight, backend::CSlice x, backend::Slice y,
                size_t nin, size_t nout, size_t nbatch, backend::RowRuns runs = {}, backend::Dtype dtype = backend::Dtype::f16) override {
        rows = std::max(rows, nbatch);
        FailingCpu::matmul(weight, x, y, nin, nout, nbatch, runs, dtype);
    }
    backend::Ticket submit() override {
        double ms = 0;
        if (rows) {
            cut.push_back(rows);
            ms = reported.at(rows);
            const auto until = std::chrono::steady_clock::now() + std::chrono::duration<double, std::milli>(line.at(std::exchange(rows, 0)));
            while (std::chrono::steady_clock::now() < until) std::this_thread::yield();
        }
        {
            std::lock_guard<std::mutex> lk(busy_mutex);
            busy.push_back(busy.back() + ms);
        }
        const backend::Ticket t = FailingCpu::submit();
        require(t + 1 == busy.size(), "a timed stage's tickets were not one a submission");
        return t;
    }
    double busy_ms(backend::Ticket a, backend::Ticket b) override {
        std::lock_guard<std::mutex> lk(busy_mutex);
        return a <= b && b < busy.size() ? busy[b] - busy[a] : -1.0;
    }
};

// A heavy first stage and a lighter last one, each its own line: after a few prefills a 240-row prompt's cut at a 48-row ubatch finishes within 2% of the best cut found of a first slice and a ratio between slices, priced by those lines.
// One line copied to both stages (`reported`, the lines the stages are timed at) prices them as one flow shop of equal stages, whose equal cut leaves the light stage a long drain and must miss the bound.
bool pipelined_cut_within(const std::vector<infer::StageLine>& truth, const std::vector<infer::StageLine>& reported) {
    const auto weights = tiny_qwen(3, 2 * 128, true);
    auto first = std::make_shared<TimedCpu>(truth[0], reported[0]);
    infer::PlacedModel placed = pipelined(weights, {first, std::make_shared<TimedCpu>(truth[1], reported[1])}, {1, 2});
    infer::Model& split = *placed.model;
    const size_t cap = 48;
    std::vector<uint32_t> prompt(240);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = uint32_t(1 + i % 13);
    split.set_ubatch((int)cap);
    for (int k = 0; k < 6; ++k) {
        split.reset();
        first->cut.clear();
        split.prefill(prompt);
    }
    const auto finish = [&](const std::vector<size_t>& cut) {
        std::vector<double> f(truth.size(), 0.0);
        for (size_t r : cut) infer::pipeline_add(f, truth, r);
        return f.back();
    };
    double best = std::numeric_limits<double>::infinity();
    for (size_t r0 = 1; r0 <= cap; ++r0)
        for (double q = 0.5; q < 1.51; q += 0.05) {
            std::vector<size_t> cut;
            double next = (double)r0;
            for (size_t at = 0; at < prompt.size(); next *= q) {
                cut.push_back(std::min({prompt.size() - at, cap, std::max<size_t>(1, (size_t)next)}));
                at += cut.back();
            }
            best = std::min(best, finish(cut));
        }
    require(first->cut.size() == split.prefill_slices(), "a pipelined prompt's slices were not the cut its first stage ran");
    return finish(first->cut) <= 1.02 * best;
}

void pipelined_cut_follows_stage_lines() {
    const std::vector<infer::StageLine> truth{{4, 1.0}, {4, 0.5}};
    require(pipelined_cut_within(truth, truth), "a pipelined prompt's cut did not follow its stages' own lines");
    require(!pipelined_cut_within(truth, {truth[1], truth[1]}), "a cut priced at one line for both stages met the bound, so the check cannot tell the lines apart");
    checked += 2;
}

// A backend on the last stage fails while the first stage is chunks ahead, on top of a history: at its first attention on chunk 2 of 5, and at the head on the last chunk, the unpriced cut being 3, 1, 3, 3 and 3 rows.
// Every storage must be back at the history and the same prompt again exact; with backends playing devices the last stage fails on its own thread, the first stage then at the failing chunk at least.
void pipelined_failure_rolls_back(bool devices) {
    const auto weights = tiny_qwen(3, 2 * 128, true);
    for (const PipelinedSplit& ps : kPipelined)
        // Each failure on fresh models, so the prompt is read in the slices of the ubatch before any prefill has measured its periods.
        for (bool at_head : {false, true}) {
            auto plain = std::make_shared<backend::CpuBackend>();
            plain->set_threads(1);
            infer::Model control(infer::gguf_weights(weights), plain);
            control.set_ubatch(3);
            std::vector<std::shared_ptr<FailingCpu>> stages;
            for (size_t i = 0; i < ps.shares.size(); ++i) {
                stages.push_back(std::make_shared<FailingCpu>());
                stages.back()->plays_device = devices;
            }
            infer::PlacedModel placed = pipelined(weights, std::vector<backend::BackendPtr>(stages.begin(), stages.end()), ps.shares);
            infer::Model& split = *placed.model;
            FailingCpu& first = *stages.front();
            FailingCpu& last = *stages.back();
            const std::vector<uint32_t> history{2, 7, 1, 8};
            exact(control.prefill(history), split.prefill(history), "history before a failure differs from one device");

            const size_t before = (size_t)split.n_tokens(), used = split.kv_used_bytes();
            for (auto& s : stages) s->histories.clear();
            if (at_head)
                last.fail_output = true;
            else
                last.fail_attention = 2 * ps.last_layers + 1;
            bool failed = false;
            try { split.prefill(kPrompt); } catch (const std::runtime_error&) { failed = true; }
            require(failed && !last.fail_output && !last.fail_attention, "the injected failure did not fire");
            // Chunk 2 starts 4 tokens past the history and the last chunk 10; the first stage had begun chunk 3 at least.
            require(last.histories.back() == before + (at_head ? 10 : 4) && first.histories.back() >= before + (devices ? (at_head ? 10 : 4) : 7),
                    "the failure was not on the last stage with the first chunks ahead");
            require((size_t)split.n_tokens() == before && split.kv_used_bytes() == used, "a failed pipelined prompt changed the history");

            for (auto& s : stages) s->histories.clear();
            exact(control.prefill(kPrompt), split.prefill(kPrompt), "a pipelined prompt after a failure differs from one device");
            for (auto& s : stages)
                require(!s->histories.empty() && s->histories.front() == before, "a storage kept tokens of a failed pipelined prompt");
            exact(step_row(control, 5), step_row(split, 5), "a step after the retried prompt differs from one device");
            checked += 3;
        }
}

// A request's histories (PlacementRequest::histories) set the cache budget where no budget is given, each in whole blocks up to the context: the fixture's context is two CPU blocks.
void histories_fit_the_pool() {
    const auto weights = fixture();
    const infer::ModelOptions options;
    auto place = [&](size_t histories, size_t tokens, size_t devices) {
        infer::PlacementRequest request;
        std::vector<backend::BackendPtr> backends;
        for (size_t d = 0; d < devices; ++d) {
            auto cpu = std::make_shared<backend::CpuBackend>();
            cpu->set_threads(1);
            backends.push_back(cpu);
            request.names.push_back("cpu");
        }
        if (devices > 1) request.shares.assign(devices, 1);
        request.histories = histories;
        request.history_tokens = tokens;
        return infer::place_model(infer::gguf_weights(weights), std::move(backends), request, options).model;
    };
    // No histories leave the context's two blocks; one history of one block takes that block alone, so a run is not budgeted for a context it never reaches.
    require(place(0, 0, 1)->kv_tokens_total() == 256 && place(1, 100, 1)->kv_tokens_total() == 128 &&
                place(2, 128, 1)->kv_tokens_total() == 256,
            "a budget was not what the histories take");
    require(place(3, 100, 1)->kv_tokens_total() == 384 && place(2, 129, 1)->kv_tokens_total() == 512,
            "a budget short of whole blocks for each history did not grow");
    ++checked;
    // A history is counted up to the context: one of 1000 tokens takes the context's two blocks, and three take six.
    require(place(1, 1000, 1)->kv_tokens_total() == 256 && place(3, 1000, 1)->kv_tokens_total() == 768,
            "a history past the context was counted past it");
    ++checked;
    // Three histories of 100 tokens in one pass, which the context's two blocks cannot hold, on one device and over a split.
    for (size_t devices : {1, 2}) {
        auto model = place(3, 100, devices);
        std::vector<infer::Sequence> s;
        for (int i = 0; i < 3; ++i) s.push_back(model->make_sequence());
        const std::vector<uint32_t> ids(100, 5);
        std::vector<infer::BatchEntry> batch;
        for (auto& q : s) batch.push_back(infer::BatchEntry{&q, ids.data(), ids.size(), true});
        infer::ExecContext ctx;
        model->forward(ctx, batch.data(), batch.size());
        for (const auto& q : s) require(q.length() == 100, "a history the grown pool holds was not committed");
        ++checked;
    }
}

// A device reporting `room` bytes free, which is not the CPU; with `copying` it keeps copies of the weights it adopts, so the fit counts them.
// With `rise_after`, it reports one byte free for that many reads before `room`, as a device does while it reclaims the memory of a process that has just ended; with `kept` it keeps that free beside a fit (Backend::memory_kept).
struct SizedDevice : HostMemoryDevice {
    size_t room = 0, early = 1;
    std::optional<size_t> kept, whole;   // the memory it keeps free, and the memory it states in all
    bool copying = false, unknown = false, counts_others = true;
    mutable int rise_after = 0, reads = 0;
    bool memory_is_host() const override { return false; }
    bool memory_counts_others() const override { return counts_others; }
    std::optional<size_t> memory_available() const override {
        if (unknown) return std::nullopt;
        ++reads;
        return rise_after-- > 0 ? early : room;
    }
    std::optional<size_t> memory_total() const override { return whole; }
    bool reads_in_place() const override { return !copying; }
    size_t memory_kept(size_t free) const override { return kept ? *kept : HostMemoryDevice::memory_kept(free); }
};

// A second wait of one load is skipped where no device has more free memory than the first ended at, and waits anew where one has.
void settles_once() {
    auto device = std::make_shared<SizedDevice>();
    device->room = 1000;
    const std::vector<backend::BackendPtr> on{device};
    const std::vector<std::string> names{"d0"};
    std::vector<infer::DeviceBudget> quiet;
    const auto reads = [&] {
        std::vector<infer::DeviceBudget> budgets = infer::budgets_for(on, names);
        device->reads = 0;
        bool asked = false;
        infer::settle(budgets, on, names, [&] { return asked = true; }, true, &quiet);
        require(asked && budgets[0].bytes == quiet[0].bytes, "a wait did not ask its fit of the reading it handed on");
        return device->reads;
    };
    require(reads() >= infer::kSettleQuiet, "the first fit did not wait for the memory to settle");
    device->room = 900;
    require(reads() < infer::kSettleQuiet, "a second fit waited again for settled memory");
    device->room = 1100;
    require(reads() >= infer::kSettleQuiet, "memory given back between two fits was read without a wait");
    ++checked;
}

// A device whose free memory leaves other processes out (Backend::memory_counts_others) shows none of what an ended one gives back, so no fit waits on it alone, and one beside a device that counts them waits as before.
void blind_readings_do_not_wait() {
    const auto reads = [](bool first, bool second, bool level) {
        auto a = std::make_shared<SizedDevice>(), b = std::make_shared<SizedDevice>();
        a->room = b->room = 1000;
        a->counts_others = first, b->counts_others = second;
        const std::vector<backend::BackendPtr> on{a, b};
        const std::vector<std::string> names{"d0", "d1"};
        std::vector<infer::DeviceBudget> budgets = infer::budgets_for(on, names);
        infer::PlacementRequest request;
        a->reads = 0;
        bool asked = false;
        infer::settle(budgets, on, names, [&] { return asked = true, false; }, level && infer::level_first(on, request));
        require(asked, "a fit was not asked of its reading");
        return a->reads;
    };
    for (const bool level : {true, false}) {
        require(reads(false, false, level) < infer::kSettleQuiet, "a fit waited for memory its devices' readings cannot show coming back");
        require(reads(true, false, level) >= infer::kSettleQuiet, "a fit over a device that counts other processes' memory did not wait for it to settle");
    }
    ++checked;
}

// A normal tiny architecture with an additional declared table, used to exercise storage planning without recording a graph.
struct LookupArchitecture : infer::Architecture {
    std::shared_ptr<const infer::Architecture> base;
    bool repack = false;   // marks every product role but layer 0's first for an in-place repack (Role::repack)
    explicit LookupArchitecture(std::shared_ptr<const infer::Architecture> b) : base(std::move(b)) {}
    infer::ModelPlan plan(const infer::TensorIndex& tensors) const override {
        infer::ModelPlan p = base->plan(tensors);
        bool first = true;
        for (infer::LayerPlan& l : p.layers)
            for (infer::Role& r : l.roles)
                if (repack && r.kind == infer::RoleKind::matrix) r.repack = !first, first = false;
        const size_t tensor = tensors.at("placement.lookup");
        const auto& t = tensors.view(tensor);
        infer::Role role{static_cast<uint16_t>(p.role_ids++), infer::Part::mixer, infer::RoleKind::gather,
                         t.name, "", t.shape[0], t.shape[1]};
        role.tensor = tensor;
        p.layers[0].roles.push_back(role);
        p.layers[0].lookup = infer::Lookup{role.id, 2};
        return p;
    }
    void fill_tables(std::vector<std::vector<float>>& tables, const std::vector<infer::TensorView>& sources) const override { base->fill_tables(tables, sources); }
    const infer::rope::Policy& rope_policy() const override { return base->rope_policy(); }
    void embed(const infer::Step& s, const uint32_t* ids) const override { base->embed(s, ids); }
    void pass_values(const infer::Step& s) const override { base->pass_values(s); }
    void mixer(const infer::Step& s) const override { base->mixer(s); }
    void ffn(const infer::Step& s) const override { base->ffn(s); }
    void head(const infer::HeadStep& s) const override { base->head(s); }
};

void lookup_storage_planned() {
    // Host memory that holds the hot rows of a file table but not the whole table, so automatic storage, which tries host memory first, weighs only the devices and the file.
    constexpr size_t kShortHost = size_t(12) << 20;
    const auto file = fixture();
    infer::ModelWeights weights = infer::gguf_weights(file);
    weights.arch = std::make_shared<LookupArchitecture>(weights.arch);
    const size_t columns = 16, rows = size_t(1) << 18;
    std::vector<float> table(columns * rows);
    const size_t tensor = weights.tensors.size();
    weights.tensors.push_back({"placement.lookup", {columns, rows}, quant::GGML_TYPE_F32,
                              reinterpret_cast<const uint8_t*>(table.data()), table.size() * sizeof(float)});
    const auto source = table_source(quant::GGML_TYPE_F32, columns, rows, weights.tensors[tensor].data, weights.tensors[tensor].bytes);
    const std::vector<infer::LookupCandidate> candidates{{tensor, source}};
    struct PlanningDevice : SizedDevice {
        size_t allocations = 0, adoptions = 0;
        size_t memory_kept(size_t) const override { return 0; }
        backend::BufferPtr alloc(size_t bytes, backend::Memory where = backend::Memory::device) override {
            ++allocations;
            return SizedDevice::alloc(bytes, where);
        }
        backend::BufferPtr adopt(const void* data, size_t bytes) override {
            ++adoptions;
            return SizedDevice::adopt(data, bytes);
        }
    };
    auto device = std::make_shared<PlanningDevice>();
    device->room = size_t(64) << 20;
    device->copying = true;
    device->set_threads(1);
    infer::PlacementRequest request;
    request.names = {"device"};
    request.ubatch = 2;
    infer::ModelOptions options;
    const auto resident = infer::plan_placement(weights, {device}, request, options, candidates, false, kShortHost);
    require(resident.lookups == std::vector<infer::LookupStorage>{infer::LookupStorage::device} &&
                !weights.tensors[tensor].row_source && device->allocations == 0 && device->adoptions == 0 && device->writes == 0,
            "lookup planning allocated model buffers, mutated its input or failed to preserve device residency");
    const int reads = device->rise_after;
    require(reads == -1, "lookup candidates did not share one device budget reading");
    // Where the system states a commit room (Windows), a device's allocations take it as host memory does, so `auto` keeps a table in host memory or on the devices only where the room holds the split with it.
    {
        const size_t roomy = size_t(1) << 30, table_bytes = weights.tensors[tensor].bytes;
        const auto with = [&](std::optional<size_t> commit) { return infer::plan_placement(weights, {device}, request, options, candidates, false, roomy, commit); };
        require(with(std::nullopt).lookups[0] == infer::LookupStorage::host && with(roomy).lookups[0] == infer::LookupStorage::host,
                "a host with room and commit for a lookup table did not hold it");
        const auto short_commit = with(table_bytes);
        require(short_commit.lookups[0] == infer::LookupStorage::file && short_commit.lookup_why[0].find("commit") != std::string::npos,
                ("a lookup table took host or device memory the system cannot commit beside the devices' allocations: " +
                 std::string(infer::lookup_storage_name(short_commit.lookups[0])) + ", " + (short_commit.lookup_why.empty() ? "" : short_commit.lookup_why[0])).c_str());
    }

    // The automatic budget fills what the tables leave only as far as a stated commit room holds it: at the least room that keeps the table in host memory beside the KV floor, the fill stops at the floor.
    // Every plan here waits for the fixture device's memory to settle (kSettleQuiet reads), so the edge rooms are read from the table's line at a room no split fits, then checked on both sides.
    {
        infer::PlacementRequest served = request;
        served.slots = 3;
        served.kv_auto = true;
        const auto with = [&](std::optional<size_t> commit, size_t host = size_t(1) << 30) { return infer::plan_placement(weights, {device}, served, options, candidates, false, host, commit); };
        // The least room of which a load may take `need` bytes.
        const auto least_room = [](size_t need) {
            size_t room = need;
            while (core::commit_usable(room) < need) room += need - core::commit_usable(room);
            while (core::commit_usable(room - 1) >= need) --room;
            return room;
        };
        const auto free = with(std::nullopt);
        const size_t floor = std::min(free.architecture.context_length, infer::kLookupKvFloor);
        require(free.lookups[0] == infer::LookupStorage::host && free.options.kv_tokens > floor && free.commit_note.empty(), "the commit fill fixture's automatic budget did not grow past the floor");
        // At one byte of room the table goes to its file, and its line gives the commit the split at the floor takes with the table in host memory, then on the device, where the driver's share comes on top of it.
        const auto none = with(1);
        const std::string mark = "the split takes ";
        std::vector<size_t> takes;
        for (size_t at = none.lookup_why.empty() ? std::string::npos : none.lookup_why[0].find(mark); at != std::string::npos; at = none.lookup_why[0].find(mark, at + 1))
            takes.push_back(size_t(std::stoull(none.lookup_why[0].substr(at + mark.size()))));
        require(none.lookups[0] == infer::LookupStorage::file && none.options.kv_tokens == floor && takes.size() == 2 && takes[1] > takes[0] && none.commit_note.find("page file") != std::string::npos,
                ("the commit fill fixture at one byte of room did not keep the floor, name the host's and the device's commit and say the load takes more: " +
                 std::string(infer::lookup_storage_name(none.lookups[0])) + (none.lookup_why.empty() ? std::string() : ", " + none.lookup_why[0]) + ", " + none.commit_note).c_str());
        const size_t hi = least_room(takes[0]), fhi = least_room(takes[1]);
        const auto least = with(hi);
        require(least.lookups[0] == infer::LookupStorage::host && least.options.kv_tokens == floor && least.commit_note.find("stays at " + std::to_string(floor) + " tokens") != std::string::npos,
                ("the automatic KV budget filled past a commit room that holds the table only beside the floor: " + std::string(infer::lookup_storage_name(least.lookups[0])) + ", " +
                 std::to_string(least.options.kv_tokens) + " tokens of " + std::to_string(free.options.kv_tokens) + ", floor " + std::to_string(floor) + ", " + least.commit_note).c_str());
        // A room that holds the filled split gives the budget the free one has, and one that holds half of what the fill adds gives a budget between the two.
        const size_t added = (free.options.kv_tokens - floor) * infer::kv_bytes_per_position(free.architecture, free.options) * free.architecture.layers.size();
        const auto filled = with(least_room(takes[0] + core::device_commit(added) + 1));
        require(filled.lookups[0] == infer::LookupStorage::host && filled.options.kv_tokens == free.options.kv_tokens && filled.commit_note.empty(),
                ("a commit room that holds the filled split kept the automatic KV budget short: " + std::to_string(filled.options.kv_tokens) + " tokens of " +
                 std::to_string(free.options.kv_tokens) + ", " + filled.commit_note).c_str());
        const auto half = with(least_room(takes[0] + core::device_commit(added / 2)));
        require(half.lookups[0] == infer::LookupStorage::host && half.options.kv_tokens > floor && half.options.kv_tokens < free.options.kv_tokens && !half.commit_note.empty(),
                "a commit room that holds half of the fill did not give a budget between the floor and the whole");
        // One byte below the least room for the table in host memory it is read from its file, since the device's copy commits more.
        const auto below = with(hi - 1);
        require(below.lookups[0] == infer::LookupStorage::file && below.options.kv_tokens >= floor, "a table took host or device memory one byte below the least commit room that holds it");
        // Where the system grows its page file when asked, the table keeps host memory there and the budget is whole.
        const auto grown = infer::plan_placement(weights, {device}, served, options, candidates, false, size_t(1) << 30, infer::CommitRoom(hi - 1, [](size_t bytes) { return bytes; }));
        require(grown.lookups[0] == infer::LookupStorage::host && grown.options.kv_tokens == free.options.kv_tokens && grown.commit_note.find("grows its page file") != std::string::npos,
                ("a page file that grows did not keep the table in host memory with the whole budget: " + std::string(infer::lookup_storage_name(grown.lookups[0])) + ", " +
                 std::to_string(grown.options.kv_tokens) + " tokens, " + grown.commit_note).c_str());
        // On a host without memory for the table the device takes it, from the least room that holds the split there, and the budget stays at the floor.
        const auto on_device = with(fhi, kShortHost), off_device = with(fhi - 1, kShortHost);
        require(on_device.lookups[0] == infer::LookupStorage::device && on_device.options.kv_tokens == floor && !on_device.commit_note.empty(),
                ("a table on the device did not keep the automatic KV budget at the floor at the least commit room that holds the split: " + std::string(infer::lookup_storage_name(on_device.lookups[0])) + ", " +
                 std::to_string(on_device.options.kv_tokens) + " tokens, floor " + std::to_string(floor) + ", " + on_device.commit_note).c_str());
        require(off_device.lookups[0] == infer::LookupStorage::file, "a table took the device one byte below the least commit room that holds the split there");
    }

    device->room = size_t(8) << 20;
    const auto hosted = infer::plan_placement(weights, {device}, request, options, candidates, false, kShortHost);
    require(hosted.lookups == std::vector<infer::LookupStorage>{infer::LookupStorage::file} && hosted.options.kv_tokens == resident.architecture.context_length,
            "automatic lookup storage cut KV rather than reading a table that does not fit from its file");
    // Over two devices the table's storage is chosen at the first reading where devices with all their memory free give the same choice and split, and the memory is waited for only where they do not.
    {
        const auto over_two = [&](size_t early, size_t room, std::optional<size_t> whole, int& reads, infer::CommitRoom commit = infer::CommitRoom(std::nullopt), size_t early_last = 0) {
            std::vector<backend::BackendPtr> two;
            for (int i = 0; i < 2; ++i) {
                auto d = std::make_shared<PlanningDevice>();
                d->room = room, d->early = i && early_last ? early_last : early, d->rise_after = early ? 2 : 0, d->whole = whole, d->copying = true;
                d->set_threads(1);
                two.push_back(d);
            }
            infer::PlacementRequest split = request;
            split.names = {"device 0", "device 1"};
            const auto placed = infer::plan_placement(weights, two, split, options, candidates, false, kShortHost, commit);
            reads = static_cast<const PlanningDevice&>(*two[0]).reads;
            return placed;
        };
        const size_t roomy = size_t(64) << 20, small = size_t(8) << 20;
        int idle_reads = 0, full_reads = 0, late_reads = 0, silent_reads = 0;
        const auto idle = over_two(0, roomy, roomy, idle_reads);
        require(idle.lookups[0] == infer::LookupStorage::device, "two roomy devices did not hold the lookup table");
        require(idle_reads < infer::kSettleQuiet, ("two idle devices were read " + std::to_string(idle_reads) + " times before a lookup table was placed, as if their memory had to settle").c_str());
        const auto full = over_two(0, small, small, full_reads);
        require(full.lookups[0] == infer::LookupStorage::file && full_reads < infer::kSettleQuiet, "two idle devices too small for the lookup table were waited for, or held it");
        const auto late = over_two(small, roomy, roomy, late_reads);
        require(late.lookups[0] == infer::LookupStorage::device && late_reads > infer::kSettleQuiet, "a lookup table went to its file without a wait for the memory an ended process gives back");
        const auto silent = over_two(0, small, std::nullopt, silent_reads);
        require(silent.lookups[0] == infer::LookupStorage::file && silent_reads > infer::kSettleQuiet, "devices that state no memory in all were taken for idle");
        // A commit room that refuses the table is no reason to wait on idle devices, and is one where the split it refused may still change.
        int refused_reads = 0, moving_reads = 0;
        const std::optional<size_t> commit = weights.tensors[tensor].bytes;
        const auto refused = over_two(0, roomy, roomy, refused_reads, commit);
        require(refused.lookups[0] == infer::LookupStorage::file && refused_reads < infer::kSettleQuiet, "two idle devices were waited for over a lookup table the system cannot commit");
        const auto moving = over_two(small, roomy, roomy, moving_reads, commit, roomy);
        require(moving.lookups[0] == infer::LookupStorage::file && moving_reads > infer::kSettleQuiet,
                ("a split the commit room refused at the first reading was taken for the one it refuses once an ended process's memory is back, after " + std::to_string(moving_reads) + " reads").c_str());
        // Where the system grows that room when asked, the deferred choice asks for no more than the split with the table takes, and nothing is waited for.
        const std::string mark = "the split takes ";
        const size_t said = refused.lookup_why[0].rfind(mark);
        require(said != std::string::npos, "the refused table's line does not give the commit its split takes");
        const size_t ask = core::commit_for(size_t(std::stoull(refused.lookup_why[0].substr(said + mark.size()))));
        std::vector<size_t> asks;
        int grown_reads = 0, again_reads = 0, refusals = 0;
        const auto grown = over_two(0, roomy, roomy, grown_reads, infer::CommitRoom(commit, [&](size_t bytes) { return asks.push_back(bytes), bytes; }));
        require(grown.lookups[0] == infer::LookupStorage::device && grown_reads < infer::kSettleQuiet,
                ("a commit room that grows as asked did not put the lookup table on two idle devices without a wait: " + std::string(infer::lookup_storage_name(grown.lookups[0])) + " after " +
                 std::to_string(grown_reads) + " reads").c_str());
        const size_t most = asks.empty() ? 0 : *std::max_element(asks.begin(), asks.end());
        require(most == ask, ("the deferred choice asked the system for " + std::to_string(most) + " bytes of commit where the split it takes needs a room of " + std::to_string(ask)).c_str());
        require(grown.commit_devices >= *commit, ("the hold kept for the devices, " + std::to_string(grown.commit_devices) + " bytes, leaves out the lookup table on them").c_str());
        // A system that refuses the table's first ask and grants the next makes the two choices differ, so the memory is waited for and the same split taken.
        const auto again = over_two(0, roomy, roomy, again_reads, infer::CommitRoom(commit, [&](size_t bytes) { return bytes == ask && !refusals++ ? size_t(0) : bytes; }));
        require(refusals > 1 && again.lookups[0] == infer::LookupStorage::device && again_reads > infer::kSettleQuiet,
                ("a lookup table whose first ask for commit was refused and the next granted was not placed on the devices after a wait: " + std::string(infer::lookup_storage_name(again.lookups[0])) +
                 " after " + std::to_string(again_reads) + " reads").c_str());
        require(again.placement.mixer_device == grown.placement.mixer_device && again.placement.ffn_device == grown.placement.ffn_device && again.commit_devices == grown.commit_devices,
                "a refused first ask for commit changed the split");
    }
    // A tensor group whose members cannot each hold the table but can each hold a share keeps it on the devices, split by rows (Model::group_lookup).
    {
        device->room = size_t(14) << 20;
        const auto alone = infer::plan_placement(weights, {device}, request, options, candidates, false, kShortHost);
        require(alone.lookups == std::vector<infer::LookupStorage>{infer::LookupStorage::file}, "a device short of the whole lookup table kept it");
        std::vector<backend::BackendPtr> members;
        for (int i = 0; i < 2; ++i) {
            auto member = std::make_shared<PlanningDevice>();
            member->room = size_t(14) << 20;
            member->copying = true;
            member->set_threads(1);
            members.push_back(member);
        }
        infer::PlacementRequest group = request;
        group.names = {"a", "b"};
        group.width = 2;
        const auto split = infer::plan_placement(weights, members, group, options, candidates, false, kShortHost);
        bool rows = false;
        for (const infer::Role& role : split.architecture.layers[0].roles) rows = rows || (role.tensor == tensor && role.shard.axis == infer::Axis::rows);
        require(split.lookups == std::vector<infer::LookupStorage>{infer::LookupStorage::device} && rows,
                "a tensor group whose members each hold a share of a lookup table did not keep it on the devices split by rows");
        // Members that each hold the whole table keep a copy each, which reads its rows with no sum.
        std::vector<backend::BackendPtr> roomy;
        for (int i = 0; i < 2; ++i) {
            auto member = std::make_shared<PlanningDevice>();
            member->room = size_t(64) << 20;
            member->copying = true;
            member->set_threads(1);
            roomy.push_back(member);
        }
        const auto whole = infer::plan_placement(weights, roomy, group, options, candidates, false, kShortHost);
        bool copied = false;
        for (const infer::Role& role : whole.architecture.layers[0].roles) copied = copied || (role.tensor == tensor && role.shard.axis == infer::Axis::none);
        require(whole.lookups == std::vector<infer::LookupStorage>{infer::LookupStorage::device} && copied,
                "a tensor group whose members each hold a whole lookup table did not keep a copy on each");
        device->room = size_t(8) << 20;
    }
    // A server's automatic KV budget is sized after the tables are placed, so it never fills the memory a table on the devices would take, and a request keeps at least the KV floor.
    {
        infer::PlacementRequest served = request;
        served.slots = 1;
        served.kv_auto = true;
        device->room = size_t(64) << 20;
        const auto alone = infer::plan_placement(weights, {device}, served, options, candidates, false, kShortHost);
        require(alone.lookups == std::vector<infer::LookupStorage>{infer::LookupStorage::device} && alone.options.kv_tokens >= alone.architecture.context_length,
                ("a server's automatic KV budget took the room of a lookup table the device holds, " + std::to_string(alone.options.kv_tokens) + " tokens").c_str());
        require(alone.options.dtype == alone.dtype.effective && alone.options.device_dtypes.size() == alone.dtype.devices.size(),
                "a server's automatic KV budget sized after the lookup tables dropped the resolved dtypes");
        std::vector<backend::BackendPtr> members;
        for (int i = 0; i < 2; ++i) {
            auto member = std::make_shared<PlanningDevice>();
            member->room = size_t(14) << 20;
            member->copying = true;
            member->set_threads(1);
            members.push_back(member);
        }
        served.names = {"a", "b"};
        served.width = 2;
        const auto split = infer::plan_placement(weights, members, served, options, candidates, false, kShortHost);
        bool rows = false;
        for (const infer::Role& role : split.architecture.layers[0].roles) rows = rows || (role.tensor == tensor && role.shard.axis == infer::Axis::rows);
        require(split.lookups == std::vector<infer::LookupStorage>{infer::LookupStorage::device} && rows && split.options.kv_tokens >= split.architecture.context_length,
                ("a server's automatic KV budget took the room of a lookup table a tensor group holds split by rows, " + std::to_string(split.options.kv_tokens) + " tokens").c_str());
        device->room = size_t(8) << 20;
    }
    request.lookup_storage = infer::LookupStorage::file;
    auto from_file = infer::plan_placement(weights, {device}, request, options, candidates);
    require(from_file.lookups == std::vector<infer::LookupStorage>{infer::LookupStorage::file} &&
                from_file.options.kv_tokens == hosted.options.kv_tokens,
            "explicit file lookup storage changed the fitted KV budget");
    request.lookup_storage = infer::LookupStorage::device;
    bool device_short = false;
    try { infer::plan_placement(weights, {device}, request, options, candidates); }
    catch (const std::runtime_error& e) { device_short = std::string(e.what()).find("does not fit the devices' free memory even without its KV") != std::string::npos; }
    require(device_short && device->allocations == 0 && device->adoptions == 0,
            "explicit device lookup storage on a device it does not fit was not refused by the fit before allocation");
    // A table in host memory takes no device memory, so a device short of it still places it there; it holds the whole table and no store, and a tensor group copies its rows as a file table's.
    request.lookup_storage = infer::LookupStorage::host;
    const auto in_host = infer::plan_placement(weights, {device}, request, options, candidates);
    require(in_host.lookups == std::vector<infer::LookupStorage>{infer::LookupStorage::host} && source->store_bytes() == 0 &&
                source->host_bytes() >= source->bytes() && device->allocations == 0 && device->adoptions == 0,
            "explicit host lookup storage on a device short of the table was refused, held a store instead of the table or allocated while planning");
    {
        std::vector<backend::BackendPtr> members;
        for (int i = 0; i < 2; ++i) {
            auto member = std::make_shared<PlanningDevice>();
            member->room = size_t(8) << 20;
            member->copying = true;
            member->set_threads(1);
            members.push_back(member);
        }
        infer::PlacementRequest group = request;
        group.names = {"a", "b"};
        group.width = 2;
        const auto split = infer::plan_placement(weights, members, group, options, candidates);
        bool rows = false;
        for (const infer::Role& role : split.architecture.layers[0].roles) rows = rows || (role.tensor == tensor && role.shard.axis == infer::Axis::rows);
        require(split.lookups == std::vector<infer::LookupStorage>{infer::LookupStorage::host} && !rows,
                "a tensor group split a host lookup table by rows");
    }

    // Beside an unused host device, automatic storage still reads a table that fits no device from its file.
    auto host = std::make_shared<SizedDevice>();
    host->room = size_t(1) << 20;
    host->set_threads(1);
    request.names = {"host", "device"};
    request.shares = {0, 1};
    request.lookup_storage = infer::LookupStorage::automatic;
    const auto bounded = infer::plan_placement(weights, {host, device}, request, options, candidates, false, kShortHost);
    require(bounded.lookups == std::vector<infer::LookupStorage>{infer::LookupStorage::file},
            "automatic lookup storage kept a table on a device it exceeds");
    ++checked;
    // That host device's budget has no room for the table's hot rows beside the rest, so the table holds none and reads every row from the file.
    require(source->store_bytes() == 0, "a host without room for the hot rows kept them");

    request.names = {"device"};
    request.shares.clear();
    const auto refused = [&](const std::vector<infer::LookupCandidate>& bad) {
        try { infer::plan_placement(weights, {device}, request, options, bad); }
        catch (const std::runtime_error&) { return true; }
        return false;
    };
    require(refused({{tensor, source}, {tensor, source}}) && refused({{tensor + 1, source}}) && refused({{tensor, {}}}),
            "invalid lookup candidates reached a placement probe");
    const auto wrong = table_source(quant::GGML_TYPE_F32, columns / 2, rows * 2, weights.tensors[tensor].data, weights.tensors[tensor].bytes);
    require(refused({{tensor, wrong}}), "a lookup source with another row geometry reached a placement probe");
    for (infer::LookupStorage storage : {infer::LookupStorage::automatic, infer::LookupStorage::device, infer::LookupStorage::file, infer::LookupStorage::host})
        require(infer::lookup_storage_of(infer::lookup_storage_name(storage)) == storage, "lookup storage policy names do not round trip");

    // A one-row table fits where a large pass's packed row capacity does not, so residency must be considered before requiring that capacity.
    infer::ModelWeights tiny = weights;
    tiny.tensors[tensor].shape[1] = 1;
    tiny.tensors[tensor].bytes = columns * sizeof(float);
    const auto tiny_source = table_source(quant::GGML_TYPE_F32, columns, 1, tiny.tensors[tensor].data, tiny.tensors[tensor].bytes);
    const std::vector<infer::LookupCandidate> tiny_candidate{{tensor, tiny_source}};
    const auto tiny_plan = infer::plan_model(tiny);
    request.ubatch = 1024;
    infer::DeviceBudget generous;
    generous.name = "device";
    generous.bytes = size_t(64) << 20;
    generous.argmax = true;   // as budgets_for gives the device, which is not the CPU
    const infer::Footprint tiny_fp = infer::footprint(tiny, tiny_plan, options);
    const auto exact_fit = infer::split_layers(tiny_fp, {generous}, request.ubatch);
    // The stage's bytes and the argmax passes' rows the head's device keeps beside them.
    device->room = exact_fit.stages[0].weights + exact_fit.stages[0].cache + exact_fit.stages[0].other + tiny_fp.argmax_rows * tiny_fp.argmax_per_row;
    generous.bytes = device->room;
    tiny.tensors[tensor].row_source = tiny_source;
    bool packed_short = false;
    try { infer::split_layers(infer::footprint(tiny, tiny_plan, options), {generous}, request.ubatch); }
    catch (const std::runtime_error&) { packed_short = true; }
    tiny.tensors[tensor].row_source.reset();
    require(packed_short, "the tiny-table fixture did not exceed its resident budget with bounded row staging");
    request.lookup_storage = infer::LookupStorage::automatic;
    const auto tiny_auto = infer::plan_placement(tiny, {device}, request, options, tiny_candidate, false, std::nullopt);
    require(tiny_auto.lookups == std::vector<infer::LookupStorage>{infer::LookupStorage::device},
            "automatic lookup planning required packed staging for a smaller resident table");
    request.lookup_storage = infer::LookupStorage::device;
    const auto tiny_device = infer::plan_placement(tiny, {device}, request, options, tiny_candidate);
    require(tiny_device.lookups == std::vector<infer::LookupStorage>{infer::LookupStorage::device} &&
                tiny_device.options.kv_tokens == tiny_plan.context_length && device->allocations == 0 && device->adoptions == 0,
            "explicit device lookup fitting used nonexistent row staging or allocated before construction");

    // A larger resident table can also be the only fit when the host has no room for packed row staging.
    request.names = {"host", "device"};
    request.shares = {0, 1};
    request.ubatch = 2;
    request.lookup_storage = infer::LookupStorage::automatic;
    device->room = size_t(64) << 20;
    host->room = size_t(1) << 20;
    const auto full_plan = infer::plan_model(weights);
    const auto host_fit = infer::split_layers(infer::footprint(weights, full_plan, options), infer::budgets_for({host, device}, request.names),
                                              request.ubatch, request.shares, core::host_memory_available());
    host->room = host_fit.host;
    const auto no_staging = infer::plan_placement(weights, {host, device}, request, options, candidates, false, kShortHost);
    require(no_staging.lookups == std::vector<infer::LookupStorage>{infer::LookupStorage::device} && no_staging.options.kv_tokens == full_plan.context_length,
            "automatic lookup fitting rejected residency when only bounded host staging exceeded its budget, or cut the KV budget");

    // A table read from its file holds its hot rows, its share of the one host budget (infer::host_shares) by its bytes a token: every row where the share holds them, at most the share otherwise, and none for 0 or on the devices.
    {
        const size_t row_bytes = columns * sizeof(float);
        const size_t whole = infer::WeightRows::store_bytes_for(rows, row_bytes);
        request.names = {"device"};
        request.shares.clear();
        request.lookup_storage = infer::LookupStorage::file;
        request.host_budget = 4 * whole;
        infer::plan_placement(weights, {device}, request, options, candidates);
        weights.tensors[tensor].row_source = source;
        const infer::Footprint held = infer::footprint(weights, infer::plan_model(weights), options);
        weights.tensors[tensor].row_source.reset();
        require(source->store_bytes() == whole && source->host_bytes() == whole && held.lookups[0].io_bytes == whole,
                "a table the rows' share holds was not held whole, or not counted once by the fit");
        request.host_budget = whole;
        infer::plan_placement(weights, {device}, request, options, candidates);
        require(source->store_bytes() == infer::WeightRows::store_bytes_for(infer::WeightRows::store_slots_within(whole / 2, row_bytes), row_bytes),
                "a table's store took other than half the host budget");
        request.host_budget = 0;
        infer::plan_placement(weights, {device}, request, options, candidates);
        require(source->store_bytes() == 0, "a host budget of 0 kept lookup rows");
        request.host_budget = 4 * whole;
        request.lookup_storage = infer::LookupStorage::device;
        device->room = size_t(64) << 20;
        infer::plan_placement(weights, {device}, request, options, candidates);
        require(source->store_bytes() == 0, "a table on the devices kept lookup rows in host memory");
        checked += 4;
    }

    // The loader attaches the selected source after planning, then construction consumes that same plan once.
    weights.tensors[tensor].row_source = source;
    auto constructed = infer::construct_model(weights, std::move(from_file), 2);
    require(constructed.model && constructed.model->kv_tokens_total() == hosted.options.kv_tokens && device->allocations > 0,
            "a planned external lookup model was not constructed with its fitted budget");
    checked += 20;
}

// The base architecture with a table at each of its two layers, of 2 and 3 rows a token, for the rows' budget split between tables.
struct TwoLookups : infer::Architecture {
    std::shared_ptr<const infer::Architecture> base;
    explicit TwoLookups(std::shared_ptr<const infer::Architecture> b) : base(std::move(b)) {}
    infer::ModelPlan plan(const infer::TensorIndex& tensors) const override {
        infer::ModelPlan p = base->plan(tensors);
        const char* names[] = {"placement.lookup", "placement.lookup2"};
        for (size_t l = 0; l < 2; ++l) {
            const size_t tensor = tensors.at(names[l]);
            const auto& t = tensors.view(tensor);
            infer::Role role{static_cast<uint16_t>(p.role_ids++), infer::Part::mixer, infer::RoleKind::gather, t.name, "", t.shape[0], t.shape[1]};
            role.tensor = tensor;
            p.layers[l].roles.push_back(role);
            p.layers[l].lookup = infer::Lookup{role.id, l + 2};
        }
        return p;
    }
    void fill_tables(std::vector<std::vector<float>>& tables, const std::vector<infer::TensorView>& sources) const override { base->fill_tables(tables, sources); }
    const infer::rope::Policy& rope_policy() const override { return base->rope_policy(); }
    void embed(const infer::Step& s, const uint32_t* ids) const override { base->embed(s, ids); }
    void pass_values(const infer::Step& s) const override { base->pass_values(s); }
    void mixer(const infer::Step& s) const override { base->mixer(s); }
    void ffn(const infer::Step& s) const override { base->ffn(s); }
    void head(const infer::HeadStep& s) const override { base->head(s); }
};

// Two tables read from their files share the rows' budget by their bytes a token, each within its own cap, the two within half the budget; a budget past both caps holds both whole.
// A device whose products read a copy of each matrix `copy_bytes` long, made only where placement tells it it may (Backend::set_run_dtype).
struct CopyPricingDevice : SizedDevice {
    size_t copy_bytes = 0;
    bool may_copy = false;
    bool set_run_dtype(backend::Dtype, bool copies) override {
        may_copy = copies;
        return copies && copy_bytes;
    }
    size_t resident_bytes(uint32_t, size_t, size_t, size_t bytes, bool, bool repack, backend::MatrixReader) const override { return bytes + (may_copy && repack ? copy_bytes : 0); }
};

// A device that prices a repacked matrix at its record layout's bytes, 148 for each 144 of the file's, and counts the matrices it priced either way.
struct RepackPricingDevice : SizedDevice {
    mutable size_t repacked = 0, kept = 0;
    size_t resident_bytes(uint32_t, size_t, size_t, size_t bytes, bool, bool repack, backend::MatrixReader) const override {
        ++(repack ? repacked : kept);
        return repack ? bytes / 144 * 148 + bytes % 144 : bytes;
    }
};

// A device that keeps a copy of `copy_bytes` beside each matrix products read, whether or not a load repacks it, as Vulkan keeps an F32 matrix's padded rows.
struct ProductCopyDevice : SizedDevice {
    size_t copy_bytes = 0;
    size_t resident_bytes(uint32_t, size_t, size_t, size_t bytes, bool product, bool, backend::MatrixReader) const override { return bytes + (product ? copy_bytes : 0); }
};

// The copies a device keeps beside its product matrices cost the KV budget their bytes with and without marked roles and with repacks allowed or refused, and the gathered tables add none.
void product_copies_priced() {
    const auto file = tiny_qwen(2, 2 * 128, false);
    const std::vector<float> table(16 * 4);
    const size_t copy = size_t(64) << 10, room = size_t(8) << 20, products = 2 * 7 + 1;   // seven matrices a layer and the head
    const auto tokens = [&](size_t bytes, size_t copy_bytes, bool marked, bool copies) {
        infer::ModelWeights weights = infer::gguf_weights(file);
        auto arch = std::make_shared<LookupArchitecture>(weights.arch);
        arch->repack = marked;
        weights.arch = arch;
        weights.tensors.push_back({"placement.lookup", {16, 4}, quant::GGML_TYPE_F32, reinterpret_cast<const uint8_t*>(table.data()), table.size() * sizeof(float)});
        auto device = std::make_shared<ProductCopyDevice>();
        device->room = bytes;
        device->kept = 0;
        device->copying = true;
        device->copy_bytes = copy_bytes;
        device->set_threads(1);
        infer::PlacementRequest request;
        request.names = {"device"};
        request.ubatch = 2;
        infer::ModelOptions options;
        options.kv_tokens = size_t(1) << 20;
        options.copies = copies;
        return infer::plan_placement(weights, {device}, request, options).options.kv_tokens;
    };
    const size_t without = tokens(room, 0, false, true), smaller = tokens(room - products * copy, 0, false, true);
    require(smaller > 0 && smaller < without, "a device smaller by the copies' bytes did not cut the KV budget");
    std::string wrong;
    for (const bool marked : {false, true})
        for (const bool copies : {true, false}) {
            const size_t with = tokens(room, copy, marked, copies);
            if (with != smaller) wrong += std::string(wrong.empty() ? "" : ", ") + (marked ? "marked" : "unmarked") + (copies ? " with repacks " : " without repacks ") + std::to_string(with);
        }
    require(wrong.empty(), ("the copies beside product matrices were not priced: " + wrong + " tokens, " + std::to_string(smaller) + " on a device smaller by their bytes and " + std::to_string(without) + " without them").c_str());
    checked += 5;
}

// A load with its lookup table on the device fits with its marked matrices priced at the layout's bytes and the unmarked ones (ssm_beta, ple_key) at the file's; no mark prices none repacked.
void repacked_matrices_priced() {
    const auto file = fixture();
    const auto plan = [&](bool marked) {
        infer::ModelWeights weights = infer::gguf_weights(file);
        auto arch = std::make_shared<LookupArchitecture>(weights.arch);
        arch->repack = marked;
        weights.arch = arch;
        const size_t columns = 16, rows = size_t(1) << 18;
        std::vector<float> table(columns * rows);
        const size_t tensor = weights.tensors.size();
        weights.tensors.push_back({"placement.lookup", {columns, rows}, quant::GGML_TYPE_F32,
                                  reinterpret_cast<const uint8_t*>(table.data()), table.size() * sizeof(float)});
        const auto source = table_source(quant::GGML_TYPE_F32, columns, rows, weights.tensors[tensor].data, weights.tensors[tensor].bytes);
        const std::vector<infer::LookupCandidate> candidates{{tensor, source}};
        auto device = std::make_shared<RepackPricingDevice>();
        device->room = size_t(64) << 20;
        device->copying = true;
        device->set_threads(1);
        infer::PlacementRequest request;
        request.names = {"device"};
        request.ubatch = 2;
        request.lookup_storage = infer::LookupStorage::device;
        infer::ModelOptions options;
        const auto planned = infer::plan_placement(weights, {device}, request, options, candidates);
        require(planned.options.kv_tokens > 0, "a load with its lookup table on the device did not fit");
        return std::make_pair(device->repacked, device->kept);
    };
    const auto marked = plan(true), bare = plan(false);
    require(marked.first > 0 && marked.second > 0, "the fit did not price the marked matrices repacked and the unmarked one at the file's bytes");
    require(bare.first == 0, "a load with no marked role priced a matrix repacked");
    checked += 3;
}

// Under `auto` a table goes to host memory where the host holds it, so a table on layer 0 that would leave its device too few layers leaves the split even, and stays on the devices only where the host does not hold it.
// A named `device` keeps it, and its load line names both splits where the one with it on the devices is outside pace_cap of the other.
void lookup_keeps_pace() {
    const size_t columns = 16, rows = size_t(1) << 18;   // a 16 MiB F32 table
    std::vector<float> table(columns * rows);
    // At 2 MiB of KV a layer, a first device of 22.5 MiB holds the table and 1 of 8 layers, and one of 27 MiB the table and 3.
    const auto placed = [&](size_t first_room, infer::LookupStorage storage, std::optional<size_t> host_room) {
        const auto file = tiny_qwen(8, uint64_t(1) << 17, true);
        infer::ModelWeights weights = infer::gguf_weights(file);
        weights.arch = std::make_shared<LookupArchitecture>(weights.arch);
        const size_t tensor = weights.tensors.size();
        weights.tensors.push_back({"placement.lookup", {columns, rows}, quant::GGML_TYPE_F32, reinterpret_cast<const uint8_t*>(table.data()), table.size() * sizeof(float)});
        const std::vector<infer::LookupCandidate> candidates{{tensor, table_source(quant::GGML_TYPE_F32, columns, rows, weights.tensors[tensor].data, weights.tensors[tensor].bytes)}};
        std::vector<backend::BackendPtr> devices;
        for (size_t room : {first_room, size_t(256) << 20}) {
            auto device = std::make_shared<SizedDevice>();
            device->room = room;
            device->copying = true;
            device->set_threads(1);
            devices.push_back(device);
        }
        infer::PlacementRequest request;
        request.names = {"a", "b"};
        request.ubatch = 2;
        request.lookup_storage = storage;
        auto planned = infer::plan_placement(weights, devices, request, infer::ModelOptions{}, candidates, false, host_room);
        std::vector<int> layers(2);
        for (int d : planned.placement.mixer_device) ++layers.at(size_t(d));
        return std::make_pair(std::move(planned), layers);
    };
    const size_t uneven = size_t(45) << 19, even = size_t(27) << 20;
    const std::optional<size_t> roomy = size_t(1) << 32;
    const auto [moved, moved_layers] = placed(uneven, infer::LookupStorage::automatic, roomy);
    require(moved.lookups == std::vector<infer::LookupStorage>{infer::LookupStorage::host} && moved_layers == std::vector<int>{4, 4},
            ("auto kept a lookup table the host holds on the devices: " + std::to_string(moved_layers[0]) + "/" + std::to_string(moved_layers[1])).c_str());
    require(moved.lookup_why.size() == 1 && moved.lookup_why[0].find("host's free memory") != std::string::npos,
            "the load line of a table in host memory does not say the host's free memory holds it");
    const auto [short_host, short_layers] = placed(uneven, infer::LookupStorage::automatic, size_t(12) << 20);
    require(short_host.lookups == std::vector<infer::LookupStorage>{infer::LookupStorage::device} && short_layers == std::vector<int>{1, 7},
            "auto did not keep a table the host cannot hold on the devices");
    require(short_host.lookup_why.size() == 1 && short_host.lookup_why[0].find("host memory does not hold it") != std::string::npos,
            "the load line of a table on the devices does not say host memory does not hold it");
    const auto [named, named_layers] = placed(uneven, infer::LookupStorage::device, roomy);
    require(named.lookups == std::vector<infer::LookupStorage>{infer::LookupStorage::device} && named_layers == std::vector<int>{1, 7} &&
                named.lookup_why.size() == 1 && named.lookup_why[0].find("--lookup-storage device") != std::string::npos,
            "a named device lookup storage was not obeyed, or its load line does not say why the split is uneven");
    const auto [kept, kept_layers] = placed(even, infer::LookupStorage::device, roomy);
    require(kept.lookups == std::vector<infer::LookupStorage>{infer::LookupStorage::device} && kept_layers == std::vector<int>{3, 5} &&
                (kept.lookup_why.empty() || kept.lookup_why[0].find("layer split") == std::string::npos),
            ("a named device lookup storage at a split inside the pace band was moved or named both splits: " + std::to_string(kept_layers[0]) + "/" +
             std::to_string(kept_layers[1])).c_str());
}

// Automatic storage holds a table in host memory where the host's free memory holds it beside the given host budget, else on the devices where they hold it, and in its file otherwise.
void lookup_storage_auto_host() {
    const auto file = fixture();
    infer::ModelWeights weights = infer::gguf_weights(file);
    weights.arch = std::make_shared<LookupArchitecture>(weights.arch);
    const size_t columns = 16, rows = size_t(1) << 18;
    std::vector<float> table(columns * rows);
    const size_t tensor = weights.tensors.size();
    weights.tensors.push_back({"placement.lookup", {columns, rows}, quant::GGML_TYPE_F32,
                              reinterpret_cast<const uint8_t*>(table.data()), table.size() * sizeof(float)});
    const auto source = table_source(quant::GGML_TYPE_F32, columns, rows, weights.tensors[tensor].data, weights.tensors[tensor].bytes);
    const std::vector<infer::LookupCandidate> candidates{{tensor, source}};
    auto device = std::make_shared<SizedDevice>();
    device->room = size_t(8) << 20;
    device->copying = true;
    device->set_threads(1);
    infer::PlacementRequest request;
    request.names = {"device"};
    request.ubatch = 2;
    infer::ModelOptions options;
    const size_t roomy = size_t(256) << 20, short_host = size_t(12) << 20;
    using S = infer::LookupStorage;
    const auto in_host = infer::plan_placement(weights, {device}, request, options, candidates, false, roomy);
    require(in_host.lookups == std::vector<S>{S::host} && source->host_bytes() >= source->bytes() && source->store_bytes() == 0 &&
                in_host.options.kv_tokens == in_host.architecture.context_length && in_host.lookup_why.size() == 1 && !in_host.lookup_why[0].empty(),
            "automatic lookup storage read a table no device holds from its file where host memory holds it, cut KV or gave no reason");
    const auto short_of = infer::plan_placement(weights, {device}, request, options, candidates, false, short_host);
    require(short_of.lookups == std::vector<S>{S::file}, "automatic lookup storage held a table in host memory that does not hold it");
    // The server's host budget for evicted prefixes stays beside the table, so a host holding the table only in that budget's room reads it from the file.
    request.host_budget = roomy - (size_t(8) << 20);
    const auto budgeted = infer::plan_placement(weights, {device}, request, options, candidates, false, roomy);
    require(budgeted.lookups == std::vector<S>{S::file}, "automatic lookup storage held a table in the room of the host budget");
    // A host budget short of twice the table, which a file table's hot rows could never hold whole beside the prefixes (infer::host_shares), leaves the table host memory.
    request.host_budget = size_t(1) << 20;
    const auto small_budget = infer::plan_placement(weights, {device}, request, options, candidates, false, roomy);
    require(small_budget.lookups == std::vector<S>{S::host} && source->host_bytes() >= source->bytes(),
            "automatic lookup storage weighed host memory for a table by the host budget rather than by the host's free memory");
    // An explicit host table holds the whole table whatever the host budget, even one as large as the host's free memory.
    request.lookup_storage = S::host;
    for (const size_t budget : {size_t(0), size_t(1) << 20, roomy}) {
        request.host_budget = budget;
        const auto asked = infer::plan_placement(weights, {device}, request, options, candidates, false, roomy);
        require(asked.lookups == std::vector<S>{S::host} && source->host_bytes() >= source->bytes() && source->store_bytes() == 0,
                ("--lookup-storage host depended on a host budget of " + std::to_string(budget) + " bytes").c_str());
    }
    request.lookup_storage = S::automatic;
    request.host_budget.reset();
    // Free host memory nobody states is not room for the table.
    const auto unknown = infer::plan_placement(weights, {device}, request, options, candidates, false, std::nullopt);
    require(unknown.lookups == std::vector<S>{S::file}, "automatic lookup storage held a table in host memory of unknown size");
    // A device that holds the table still leaves it to host memory where that holds it, and keeps it only where host memory does not, naming why.
    device->room = size_t(64) << 20;
    const auto roomy_device = infer::plan_placement(weights, {device}, request, options, candidates, false, roomy);
    require(roomy_device.lookups == std::vector<S>{S::host}, "automatic lookup storage put a table on a device before host memory that holds it");
    const auto device_only = infer::plan_placement(weights, {device}, request, options, candidates, false, short_host);
    require(device_only.lookups == std::vector<S>{S::device} && device_only.lookup_why.size() == 1 &&
                device_only.lookup_why[0].find("host memory does not hold it") != std::string::npos,
            "automatic lookup storage did not keep a table host memory does not hold on the device that holds it, or did not say why");
    // A server's host budget for evicted prefixes stays beside the table there too, so a host holding it only in that room leaves it to the device.
    request.host_budget = roomy - (size_t(8) << 20);
    const auto budget_device = infer::plan_placement(weights, {device}, request, options, candidates, false, roomy);
    require(budget_device.lookups == std::vector<S>{S::device}, "automatic lookup storage held a table in the room of the host budget beside a device that holds it");
    request.host_budget.reset();
    // A server takes host memory before a device that holds the table, keeping the automatic KV budget whole, as Qwen4's table on two MI50s.
    infer::PlacementRequest served = request;
    served.slots = 1;
    served.kv_auto = true;
    const auto served_host = infer::plan_placement(weights, {device}, served, options, candidates, false, roomy);
    require(served_host.lookups == std::vector<S>{S::host} && served_host.options.kv_tokens >= served_host.architecture.context_length &&
                served_host.lookup_why.size() == 1 && served_host.lookup_why[0].find("host's free memory") != std::string::npos,
            "a server's automatic lookup storage did not take host memory first, cut KV or did not name the choice");
    // Where host memory does not hold it, the device does, beside the automatic KV floor, and the file where neither does.
    const auto served_device = infer::plan_placement(weights, {device}, served, options, candidates, false, short_host);
    require(served_device.lookups == std::vector<S>{S::device} && served_device.options.kv_tokens >= served_device.architecture.context_length,
            "a server's automatic lookup storage did not keep a table host memory does not hold on the device that holds it");
    device->room = size_t(8) << 20;
    const auto served_file = infer::plan_placement(weights, {device}, served, options, candidates, false, short_host);
    require(served_file.lookups == std::vector<S>{S::file} && served_file.lookup_why.size() == 1 &&
                served_file.lookup_why[0].find("host memory does not hold it") != std::string::npos && served_file.lookup_why[0].find("KV") != std::string::npos,
            "a server's automatic lookup storage held a table neither host memory nor the device holds, or did not name both and the KV budget");
    checked += 14;
}

// A device holding the table with 113 MiB to spare, as each R9700 of a tensor group did for Qwen4-35B-A3B at 20480 KV tokens, is short of what the R9700 row of the device profile keeps for its driver.
// Where host memory is short of the table too, automatic storage then reads it from the file.
void lookup_storage_auto_driver_kept() {
    const auto file = fixture();
    infer::ModelWeights weights = infer::gguf_weights(file);
    weights.arch = std::make_shared<LookupArchitecture>(weights.arch);
    const size_t columns = 160, rows = size_t(1) << 18;   // 160 MiB, more than the driver's memory past the spare, so the device still holds the rest
    std::vector<float> table(columns * rows);
    const size_t tensor = weights.tensors.size();
    weights.tensors.push_back({"placement.lookup", {columns, rows}, quant::GGML_TYPE_F32,
                              reinterpret_cast<const uint8_t*>(table.data()), table.size() * sizeof(float)});
    const auto source = table_source(quant::GGML_TYPE_F32, columns, rows, weights.tensors[tensor].data, weights.tensors[tensor].bytes);
    const std::vector<infer::LookupCandidate> candidates{{tensor, source}};
    auto device = std::make_shared<SizedDevice>();
    device->copying = true;
    device->kept = 0;
    device->set_threads(1);
    infer::PlacementRequest request;
    request.names = {"device"};
    request.ubatch = 2;
    infer::ModelOptions options;
    const size_t short_host = size_t(64) << 20;
    using S = infer::LookupStorage;
    const auto on_device = [&](size_t room) {
        device->room = room;
        const auto p = infer::plan_placement(weights, {device}, request, options, candidates, false, short_host);
        return p.lookups == std::vector<S>{S::device} && p.options.kv_tokens == p.architecture.context_length;
    };
    // The least room that holds the table and the whole context with nothing kept.
    size_t lo = size_t(8) << 20, hi = size_t(2) << 30;
    require(!on_device(lo) && on_device(hi), "automatic lookup storage did not move a table onto a device that holds it");
    while (hi - lo > 4096) {
        const size_t mid = lo + (hi - lo) / 2;
        (on_device(mid) ? hi : lo) = mid;
    }
    const size_t spare = size_t(113) << 20;
    backend::DeviceCaps r9700;
    r9700.device = "AMD Radeon AI PRO R9700";
    r9700.driver = "AMD proprietary driver";
    device->kept = backend::DeviceProfile{}.driver_memory_kept;
    require(on_device(hi + spare), "a device with room beside what it keeps did not hold the table");
    device->kept = backend::profile_for(r9700).driver_memory_kept;
    require(!on_device(hi + spare), "automatic lookup storage left a table on a device short of what its GPU driver takes beside the fit");
    device->room = hi + spare;
    const auto moved = infer::plan_placement(weights, {device}, request, options, candidates, false, short_host);
    require(moved.lookups == std::vector<S>{S::file} && moved.options.kv_tokens == moved.architecture.context_length,
            "automatic lookup storage short of the driver's memory and of host memory did not read the table from the file with KV kept");
    checked += 4;
}

// Copies that do not fit are given up for the fit without them, with its KV and its file-read table's hot rows; copies that fit are kept; a run asked for none is never told it may make them.
void product_copies_fitted() {
    const auto file = fixture();
    infer::ModelWeights weights = infer::gguf_weights(file);
    {
        auto arch = std::make_shared<LookupArchitecture>(weights.arch);
        arch->repack = true;
        weights.arch = arch;
    }
    const size_t columns = 16, rows = size_t(1) << 18;
    std::vector<float> table(columns * rows);
    const size_t tensor = weights.tensors.size();
    weights.tensors.push_back({"placement.lookup", {columns, rows}, quant::GGML_TYPE_F32,
                              reinterpret_cast<const uint8_t*>(table.data()), table.size() * sizeof(float)});
    struct Planned {
        bool copies, told;
        size_t kv, rows;
    };
    const auto plan = [&](size_t copy_bytes, bool copies) {
        const auto source = table_source(quant::GGML_TYPE_F32, columns, rows, weights.tensors[tensor].data, weights.tensors[tensor].bytes);
        const std::vector<infer::LookupCandidate> candidates{{tensor, source}};
        auto device = std::make_shared<CopyPricingDevice>();
        device->room = size_t(64) << 20;
        device->copying = true;
        device->copy_bytes = copy_bytes;
        device->set_threads(1);
        infer::PlacementRequest request;
        request.names = {"device"};
        request.ubatch = 2;
        request.lookup_storage = infer::LookupStorage::file;
        // The rows' budget is given, so the table holds the same rows whatever memory the host has free.
        request.host_budget = 4 * weights.tensors[tensor].bytes;
        infer::ModelOptions options;
        options.copies = copies;
        const auto planned = infer::plan_placement(weights, {device}, request, options, candidates);
        return Planned{planned.options.copies, device->may_copy, planned.options.kv_tokens, source->store_bytes()};
    };
    const Planned bare = plan(0, true), fallback = plan(size_t(1) << 30, true), kept = plan(1, true), refused = plan(1, false);
    require(bare.rows > 0, "a file-read table held no hot rows");
    require(!fallback.copies && !fallback.told && fallback.kv == bare.kv, "copies that do not fit were not given up for the fit without them and its KV");
    require(fallback.rows == bare.rows, "the fit without copies lost its file-read table's hot rows");
    require(kept.copies && kept.told && kept.kv == bare.kv && kept.rows == bare.rows, "copies that fit were not kept");
    require(!refused.copies && !refused.told, "a run asked for no copies was told it may make them");
    checked += 5;
}

// An architecture whose layers mark every matrix for a repack (Role::repack).
struct MarkedArch final : infer::Architecture {
    std::shared_ptr<const infer::Architecture> base;
    explicit MarkedArch(std::shared_ptr<const infer::Architecture> b) : base(std::move(b)) {}
    infer::ModelPlan plan(const infer::TensorIndex& w) const override {
        infer::ModelPlan p = base->plan(w);
        for (infer::LayerPlan& l : p.layers)
            for (infer::Role& r : l.roles)
                if (r.kind == infer::RoleKind::matrix) r.repack = true;
        return p;
    }
    void fill_tables(std::vector<std::vector<float>>& t, const std::vector<infer::TensorView>& s) const override { base->fill_tables(t, s); }
    const infer::rope::Policy& rope_policy() const override { return base->rope_policy(); }
    void embed(const infer::Step& s, const uint32_t* ids) const override { base->embed(s, ids); }
    void pass_values(const infer::Step& s) const override { base->pass_values(s); }
    void mixer(const infer::Step& s) const override { base->mixer(s); }
    void ffn(const infer::Step& s) const override { base->ffn(s); }
    void head(const infer::HeadStep& s) const override { base->head(s); }
};

// No load-time repack or side copy may shrink pass rows or auto KV relative to the generic layout; when whole-model repacks do not fit beside it, only the leftover room per device is granted.
void repack_never_shrinks_pass_or_cache() {
    struct RepackChunkDevice : SizedDevice {
        size_t copy_bytes = 0, budget = SIZE_MAX, used = 0, packed = 0;
        size_t between = 0;   // the memory free for a few readings before `room`, once a wait has ended at `early` and the copies are off again
        bool may_copy = false;
        size_t prompt_rows(size_t, size_t) const override { return 2048; }
        size_t prompt_rows_most(size_t, size_t) const override { return 8192; }
        bool set_run_dtype(backend::Dtype, bool copies) override {
            may_copy = copies;
            if (between && !copies && reads >= infer::kSettleQuiet) early = std::exchange(between, 0), rise_after = 6;
            return copies && copy_bytes;
        }
        void set_repack_budget(size_t bytes) override { budget = bytes, used = 0; }
        size_t resident_bytes(uint32_t, size_t, size_t, size_t bytes, bool, bool repack, backend::MatrixReader) const override { return bytes + (may_copy && repack ? copy_bytes : 0); }
        bool repack_matrix(backend::WeightView, size_t, size_t, backend::MatrixReader) override {
            if (!may_copy || !copy_bytes) return false;
            if (budget != SIZE_MAX && used + copy_bytes > budget) return false;
            used += copy_bytes;
            ++packed;
            return true;
        }
    };
    const gguf::GGUFModel file = infer::synthetic_model({2, 64, 128, 4, 2, 16, 64, 11u});
    const gguf::GGUFModel moe = tiny_qwen_moe(2, 2 * 128, true);
    infer::ModelWeights weights = infer::gguf_weights(file);
    weights.arch = std::make_shared<MarkedArch>(weights.arch);
    const auto place_at = [&](size_t room, size_t copy_bytes, bool copies, bool kv_auto, infer::CommitRoom commit = infer::system_commit_room()) {
        auto dev = std::make_shared<RepackChunkDevice>();
        dev->room = room;
        dev->copying = true;
        dev->copy_bytes = copy_bytes;
        dev->set_threads(1);
        infer::PlacementRequest req;
        req.names = {"device"};
        req.shares = {1};
        req.kv_auto = kv_auto;
        infer::ModelOptions opt;
        opt.copies = copies;
        opt.kv_tokens = kv_auto ? 0 : 64;
        return std::make_pair(infer::plan_placement(weights, {dev}, req, opt, {}, false, core::host_memory_available(), commit), dev);
    };
    // Bisect the exact room where bare fits at 8192 pass rows, then add 2 MiB of leftover headroom.
    auto fits_8192 = [&](size_t r) {
        try {
            return place_at(r, 0, false, false).first.ubatch == 8192;
        } catch (const std::runtime_error&) {
            return false;
        }
    };
    size_t lo = 1 << 20, hi = size_t(1) << 30;
    require(fits_8192(hi), "roomy device did not take 8192-row generic fit");
    while (hi - lo > (64 << 10)) {
        const size_t mid = lo + (hi - lo) / 2;
        (fits_8192(mid) ? hi : lo) = mid;
    }
    const size_t tight_room = hi + (2 << 20);   // ~2 MiB leftover headroom above bare 8192 fit
    const auto [bare, bare_dev] = place_at(tight_room, 0, false, false);
    const size_t per_tensor = size_t(1) << 20;   // 1 MiB/matrix: all matrices together exceed ~2 MiB spare, while individual matrices fit
    const auto [kept, kept_dev] = place_at(tight_room, per_tensor, true, false);
    require(kept.ubatch == bare.ubatch && kept.ubatch == 8192, "repack/copy reduced pass rows below generic fit");
    require(kept.options.kv_tokens == bare.options.kv_tokens, "repack/copy reduced KV below generic fit");
    require(kept.options.copies && !kept.options.repack_budgets.empty() && kept.options.repack_budgets[0] >= per_tensor,
            "leftover fit headroom did not grant per-tensor repack budget");
    // Where the system states a commit room (Windows), the copies that fill the device are counted beside the split.
    const size_t copied = place_at(tight_room, per_tensor, true, false, {size_t(1) << 40}).first.commit_devices, uncopied = place_at(tight_room, 0, false, false, {size_t(1) << 40}).first.commit_devices;
    require(uncopied && copied >= uncopied + core::device_commit(kept.options.repack_budgets[0]),
            ("the commit of the devices leaves out the copies that fill them: " + std::to_string(copied) + " bytes, " + std::to_string(uncopied) + " without copies, which take " +
             std::to_string(kept.options.repack_budgets[0])).c_str());
    ++checked;
    // Over two devices still taking back an ended process's memory the copies get the headroom of the settled memory, as over idle ones.
    const auto over_two = [&](size_t room, size_t early) {
        std::vector<backend::BackendPtr> two;
        for (int i = 0; i < 2; ++i) {
            auto dev = std::make_shared<RepackChunkDevice>();
            dev->room = room, dev->early = early, dev->rise_after = early ? 8 : 0, dev->copying = true, dev->copy_bytes = per_tensor;
            dev->set_threads(1);
            two.push_back(dev);
        }
        infer::PlacementRequest req;
        req.names = {"device 0", "device 1"};
        infer::ModelOptions opt;
        opt.copies = true, opt.kv_tokens = 64;
        return infer::plan_placement(weights, two, req, opt);
    };
    const auto idle = over_two(tight_room + (2 << 20), 0), late = over_two(tight_room + (2 << 20), tight_room);
    require(idle.options.copies && !idle.options.repack_budgets.empty(), "two devices with headroom for some copies were given none, or room for all");
    require(late.ubatch == idle.ubatch && late.options.repack_budgets == idle.options.repack_budgets,
            "the copies were sized by the memory free before an ended process's came back");
    // The same with the experts on the host, each device's room holding two copies but not those of a layer's four attention matrices: the copies' own wait reads the devices alone, not the host beside them.
    infer::ModelWeights routed = infer::gguf_weights(moe);
    routed.arch = std::make_shared<MarkedArch>(routed.arch);
    const size_t room = size_t(1) << 28, one_copy = room / 3;
    const auto experts_on_host = [&](size_t early, size_t between, int& reads) {
        std::vector<backend::BackendPtr> two;
        for (int i = 0; i < 2; ++i) {
            auto dev = std::make_shared<RepackChunkDevice>();
            dev->room = room, dev->early = early, dev->between = between, dev->rise_after = between ? std::numeric_limits<int>::max() : early ? 8 : 0;
            dev->copying = true, dev->copy_bytes = one_copy;
            dev->set_threads(1);
            two.push_back(dev);
        }
        infer::PlacementRequest req;
        req.names = {"device 0", "device 1"};
        req.cpu_moe = -1;
        infer::ModelOptions opt;
        opt.copies = true, opt.kv_tokens = 64;
        const infer::PlannedModel m = infer::plan_placement(routed, two, req, opt);
        reads = static_cast<const SizedDevice&>(*two[0]).reads;
        return m;
    };
    int still_reads = 0, back_reads = 0, later_reads = 0;
    const infer::PlannedModel still = experts_on_host(0, 0, still_reads), back = experts_on_host(room / 2, 0, back_reads), later = experts_on_host(room / 2, room / 8 * 5, later_reads);
    require(still.placement.names == std::vector<std::string>{"cpu", "device 0", "device 1"} && infer::device_name(still.placement.names, 1) == "device 0" && infer::device_name({}, 1) == "device 1",
            "a placement with the experts' CPU before its devices does not give each device the name it was asked for under");
    require(still.options.copies && !still.options.repack_budgets.empty(), "two devices with headroom for some copies beside experts on the host were given none, or room for all");
    require(still_reads >= infer::kSettleQuiet && back_reads > infer::kSettleQuiet && back.options.repack_budgets == still.options.repack_budgets,
            "the copies beside experts on the host were sized by the memory free before an ended process's came back");
    // Memory that comes back in steps after the whole copies' wait ended: the first reading that shows it holds one copy a device, the settled one two.
    require(still.options.repack_budgets.back() / one_copy == 2 && later_reads > 2 * infer::kSettleQuiet && later.options.repack_budgets == still.options.repack_budgets,
            "the copies beside experts on the host were sized while memory was still coming back after the first wait");
    checked += 3;
    // Auto-KV fit must also keep identical KV tokens and pass rows when repacks exceed spare headroom.
    const auto [bare_auto, da0] = place_at(tight_room, 0, false, true);
    const auto [kept_auto, da1] = place_at(tight_room, size_t(16) << 20, true, true);
    require(kept_auto.options.kv_tokens == bare_auto.options.kv_tokens && kept_auto.ubatch == bare_auto.ubatch,
            "repack/copy reduced automatic KV or pass rows below generic fit");
    checked += 7;
}

void two_tables_share() {
    const auto file = fixture();
    infer::ModelWeights weights = infer::gguf_weights(file);
    weights.arch = std::make_shared<TwoLookups>(weights.arch);
    const size_t c1 = 16, r1 = size_t(1) << 18, c2 = 32, r2 = size_t(1) << 17;
    std::vector<float> t1(c1 * r1), t2(c2 * r2);
    const size_t i1 = weights.tensors.size();
    weights.tensors.push_back({"placement.lookup", {c1, r1}, quant::GGML_TYPE_F32, reinterpret_cast<const uint8_t*>(t1.data()), t1.size() * sizeof(float)});
    weights.tensors.push_back({"placement.lookup2", {c2, r2}, quant::GGML_TYPE_F32, reinterpret_cast<const uint8_t*>(t2.data()), t2.size() * sizeof(float)});
    const auto s1 = table_source(quant::GGML_TYPE_F32, c1, r1, weights.tensors[i1].data, weights.tensors[i1].bytes);
    const auto s2 = table_source(quant::GGML_TYPE_F32, c2, r2, weights.tensors[i1 + 1].data, weights.tensors[i1 + 1].bytes);
    const std::vector<infer::LookupCandidate> candidates{{i1, s1}, {i1 + 1, s2}};
    auto device = std::make_shared<SizedDevice>();
    device->room = size_t(64) << 20;
    device->copying = true;
    device->set_threads(1);
    infer::PlacementRequest request;
    request.names = {"device"};
    request.ubatch = 2;
    request.lookup_storage = infer::LookupStorage::file;
    const infer::ModelOptions options;
    const size_t MiB = size_t(1) << 20, b1 = c1 * sizeof(float), b2 = c2 * sizeof(float);
    const size_t cap1 = infer::WeightRows::store_bytes_for(r1, b1), cap2 = infer::WeightRows::store_bytes_for(r2, b2);
    // 16 MiB gives the rows 8 MiB, split by 2 x 64 against 3 x 128 bytes a token: 2 MiB and 6 MiB.
    request.host_budget = 16 * MiB;
    infer::plan_placement(weights, {device}, request, options, candidates);
    const auto within = [](size_t share, size_t row_bytes) { return infer::WeightRows::store_bytes_for(infer::WeightRows::store_slots_within(share, row_bytes), row_bytes); };
    require(s1->store_bytes() == within(2 * MiB, b1) && s2->store_bytes() == within(6 * MiB, b2) && s1->store_bytes() + s2->store_bytes() <= 8 * MiB,
            "two tables did not share the rows' budget by their bytes a token");
    request.host_budget = 4 * (cap1 + cap2);
    infer::plan_placement(weights, {device}, request, options, candidates);
    require(s1->store_bytes() == cap1 && s2->store_bytes() == cap2, "two tables a budget holds were not each held whole within their caps");
    checked += 2;
}

// Experts on the CPU beside a model with a lookup table: held in the host's own memory they count against what the host can take, read in place from the file's mapping they are page cache and count nothing.
// The expert stacks claim a GiB each against a host that can take 512 MiB, so only the mapped load places the model.
void mapped_experts_fit() {
    const auto file = tiny_qwen_moe(2, 2 * 128, true);
    infer::ModelWeights weights = infer::gguf_weights(file);
    weights.arch = std::make_shared<LookupArchitecture>(weights.arch);
    const size_t columns = 16, rows = 64, GiB = size_t(1) << 30;
    std::vector<float> table(columns * rows);
    const size_t tensor = weights.tensors.size();
    weights.tensors.push_back({"placement.lookup", {columns, rows}, quant::GGML_TYPE_F32, reinterpret_cast<const uint8_t*>(table.data()), table.size() * sizeof(float)});
    const auto source = table_source(quant::GGML_TYPE_F32, columns, rows, weights.tensors[tensor].data, weights.tensors[tensor].bytes);
    size_t stacks = 0;
    for (infer::TensorView& t : weights.tensors)
        if (t.name.find("_exps") != std::string::npos) {
            t.bytes = GiB;
            ++stacks;
        }
    require(stacks > 0, "the routed fixture has no expert stacks");
    auto device = std::make_shared<SizedDevice>();
    device->room = size_t(64) << 20;
    device->copying = true;
    device->set_threads(1);
    infer::PlacementRequest request;
    request.names = {"device"};
    request.ubatch = 2;
    request.cpu_moe = -1;
    request.lookup_storage = infer::LookupStorage::file;
    const infer::ModelOptions options;
    const std::optional<size_t> room = GiB / 2;
    std::string refused;
    try { infer::plan_placement(weights, {device}, request, options, {{tensor, source}}, false, room); }
    catch (const std::runtime_error& e) { refused = e.what(); }
    unsigned long long held = 0, total = 0, rings = 0, left = 0;
    require(std::sscanf(refused.c_str(), "--cpu-moe: the host holds %llu of the model's %llu expert bytes and %llu bytes of expert-cache rings, but has %llu bytes free",
                        &held, &total, &rings, &left) == 4 && held >= stacks * GiB && left == *room,
            ("experts in the host's own memory past what it can take were not refused by the flag's name: " + refused).c_str());
    // A host with room for exactly its experts and rings has none for the table's staging and the rest of its state, which the lookup fit refuses by the host's budget.
    std::string beside;
    try { infer::plan_placement(weights, {device}, request, options, {{tensor, source}}, false, size_t(held + rings)); }
    catch (const std::runtime_error& e) { beside = e.what(); }
    require(beside.rfind("--cpu-moe: the host holds ", 0) != 0 && beside.find("the host's") != std::string::npos,
            ("the lookup fit did not count the host's experts beside its other state: " + beside).c_str());
    std::string mapped;
    try { infer::plan_placement(weights, {device}, request, options, {{tensor, source}}, true, room); }
    catch (const std::runtime_error& e) { mapped = e.what(); }
    require(mapped.empty(), ("experts read in place from the mapping were counted as the host's own memory: " + mapped).c_str());
    checked += 3;
}

// A table's hot rows stop at fewer tokens' rows where the longer store would take the room of experts read from their files, and nowhere else.
void rows_leave_room_for_experts() {
    const auto file = tiny_qwen_moe(2, 2 * 128, true);
    infer::ModelWeights weights = infer::gguf_weights(file);
    weights.arch = std::make_shared<LookupArchitecture>(weights.arch);
    const size_t columns = 4, rows = size_t(1) << 19, row_bytes = columns * sizeof(float), GiB = size_t(1) << 30;   // 2 rows a token
    std::vector<float> table(columns * rows);
    const size_t tensor = weights.tensors.size();
    weights.tensors.push_back({"placement.lookup", {columns, rows}, quant::GGML_TYPE_F32, reinterpret_cast<const uint8_t*>(table.data()), table.size() * sizeof(float)});
    const auto source = table_source(quant::GGML_TYPE_F32, columns, rows, weights.tensors[tensor].data, weights.tensors[tensor].bytes);
    size_t experts = 0;
    for (infer::TensorView& t : weights.tensors)
        if (t.name.find("_exps") != std::string::npos) experts += t.bytes = GiB;
        else if (t.name.find(".ffn_gate_inp") != std::string::npos) experts += t.bytes;
    experts = (experts + core::page_size() - 1) / core::page_size() * core::page_size();
    auto device = std::make_shared<SizedDevice>();
    device->room = size_t(64) << 20;
    device->copying = true;
    device->set_threads(1);
    infer::PlacementRequest request;
    request.names = {"device"};
    request.ubatch = 2;
    request.cpu_moe = -1;
    request.lookup_storage = infer::LookupStorage::file;
    const auto store = [&](bool mapped, size_t room) {
        infer::plan_placement(weights, {device}, request, infer::ModelOptions{}, {{tensor, source}}, mapped, room);
        return source->store_bytes();
    };
    const size_t every = infer::WeightRows::store_bytes_for(rows, row_bytes), fewer = infer::WeightRows::store_bytes_for(2 * 150000, row_bytes);
    require(experts && fewer < every && store(true, GiB) == fewer && store(true, experts) == fewer, "a table's hot rows took the room of experts read from their files");
    // Between the two the stores take what the experts leave, so a host a few bytes short of both gives up a few rows and not most of them.
    const size_t between = fewer + (every - fewer) / 2, short_by_a_page = every - core::page_size();
    for (const size_t left : {fewer, between, short_by_a_page, every}) {
        const size_t took = store(true, experts + left);
        const size_t rows_in = infer::WeightRows::store_slots_within(left, row_bytes);
        require(took <= left && took == infer::WeightRows::store_bytes_for(rows_in, row_bytes) && (left == fewer || took > fewer), "a table's hot rows did not take the room the experts leave");
    }
    require(store(true, experts + GiB) == every && store(false, experts + GiB) == every, "a table's hot rows were cut on a host that holds the experts beside them");
    // Rows given up are frames only where the tier can take them: not past --expert-host, and not from a budget given by number, which the evicted prefixes would take.
    request.expert_host = GiB / 4;
    require(store(true, GiB) == every, "a table's hot rows were cut beside a tier that may take no more memory");
    request.expert_host.reset();
    request.host_budget = GiB;
    require(store(true, GiB) == every, "a table's hot rows were cut under a host budget given by number");
    checked += 5;
}

// Gives a tiny routed model `experts` experts a layer, their stacks and routers zeros at the file's end.
void set_experts(gguf::GGUFModel& file, size_t experts) {
    for (auto& [key, value] : file.kv)
        if (key == "qwen3moe.expert_count") value.u = experts;
    for (size_t i = 0; i < file.tensors.size(); ++i) {
        auto& t = file.tensors[i];
        if (t.name.find("_exps") == std::string::npos && t.name.find("ffn_gate_inp") == std::string::npos) continue;
        t.ne.back() = experts;
        size_t count = 1;
        for (uint64_t d : t.ne) count *= size_t(d);
        file.offsets[i] = file.blob.size();
        file.blob.resize(file.blob.size() + count * sizeof(float));
    }
}

// A server's automatic KV budget beside experts in host memory is sized by its requests' need and the slots take the rest, whatever a routing profile says; only a slot for every expert leaves the pool more.
// Four routed layers of 64 experts of 96 KiB, 16 of which hold 99.4% of a layer's picks; a KV token takes 64 bytes over the layers at f16.
void kv_auto_pool_by_need() {
    const size_t layers = 4, experts = 64, hot = 16, context = size_t(1) << 17, MiB = size_t(1) << 20, stack = experts * (size_t(32) << 10);
    gguf::GGUFModel file = tiny_qwen_moe((int)layers, context, true);
    set_experts(file, experts);
    infer::ModelWeights weights = infer::gguf_weights(file);
    for (infer::TensorView& t : weights.tensors)
        if (t.name.find("_exps") != std::string::npos) t.bytes = stack;
    struct CacheDevice : SizedDevice {
        bool caches_experts() override { return true; }
    };
    struct Took {
        size_t tokens = 0, slots = 0, held = 0;
        double share = 0;
        bool said = false;
    };
    const auto place = [&](size_t room, size_t devices, bool automatic, size_t cache, bool profile, size_t requests) {
        std::vector<backend::BackendPtr> on;
        infer::PlacementRequest request;
        for (size_t d = 0; d < devices; ++d) {
            auto device = std::make_shared<CacheDevice>();
            device->room = room;
            device->copying = true;
            device->set_threads(1);
            on.push_back(device);
            request.names.push_back("device" + std::to_string(d));
        }
        request.ubatch = 2;
        request.cpu_moe = -1;
        request.expert_cache = cache;
        request.kv_auto = automatic;
        request.slots = 2;
        request.decode_rows = requests;
        if (profile)
            for (size_t l = 0; l < layers; ++l) {
                request.expert_picks.emplace_back(experts, 2);
                for (size_t e = 0; e < hot; ++e) request.expert_picks[l][(e * 3 + l) % experts] = 1000;
            }
        infer::ModelOptions options;
        if (!automatic) options.kv_tokens = 4096;
        const infer::PlannedModel p = infer::plan_placement(weights, on, request, options, {}, true, size_t(1) << 40);
        Took t{infer::kv_tokens(p.architecture, p.options), 0, p.placement.held_rows, p.placement.home_picks};
        t.said = infer::host_experts_line(p.placement).find("held rows: a prompt slice holds up to " + std::to_string(t.held) + " rows,") != std::string::npos;
        for (size_t s : p.placement.expert_slots) t.slots += s;
        return t;
    };
    const auto text = [](const Took& t) {
        return std::to_string(t.tokens) + " tokens, " + std::to_string(t.slots) + " slots, " + std::to_string(t.held) + " held rows, " + std::to_string(t.share) + " of the picks";
    };
    // Every automatic budget waits for its memory to stay level, so the placements wait together.
    const auto later = [&](auto... args) { return std::async(std::launch::async, place, args...); };
    const size_t expert = 3 * stack / experts, four = 4 * layers * expert;
    std::future<Took> roomy_on[2] = {later(20 * MiB, size_t(1), true, size_t(SIZE_MAX), true, size_t(4)), later(10 * MiB, size_t(2), true, size_t(SIZE_MAX), true, size_t(4))};
    std::future<Took> tight_on[2] = {later(8 * MiB, size_t(1), true, size_t(SIZE_MAX), true, size_t(4)), later(15 * MiB / 4, size_t(2), true, size_t(SIZE_MAX), true, size_t(4))};
    std::future<Took> many_on = later(9 * MiB, size_t(1), true, size_t(SIZE_MAX), true, size_t(8)), one_on = later(8 * MiB, size_t(1), true, size_t(SIZE_MAX), true, size_t(1));
    std::future<Took> short_on = later(9 * MiB / 4, size_t(1), true, size_t(SIZE_MAX), true, size_t(4));
    std::future<Took> capped_on = later(20 * MiB, size_t(1), true, four, true, size_t(4)), plain_on = later(20 * MiB, size_t(1), true, four, false, size_t(4));
    std::future<Took> unprofiled_on = later(20 * MiB, size_t(1), true, size_t(SIZE_MAX), false, size_t(4)), every_on = later(40 * MiB, size_t(1), true, size_t(SIZE_MAX), true, size_t(4));
    const Took full = roomy_on[0].get();
    for (size_t d = 0; d < 2; ++d) {
        const std::string on = " on " + std::to_string(d + 1) + " devices: ";
        // Room for the hot experts and more but not for every expert: the pool keeps 8192 tokens for each of four requests, and the slots take the rest, far past the hot ones.
        const Took roomy = d ? roomy_on[d].get() : full, tight = tight_on[d].get();
        require(roomy.share >= 0.99 && roomy.slots >= 2 * layers * hot && roomy.slots < layers * experts,
                ("an automatic budget did not leave the experts the room past its requests' tokens" + on + text(roomy)).c_str());
        require(roomy.tokens >= 32768 && roomy.tokens < 32768 + 8192, ("an automatic budget took more than its requests' tokens beside experts without slots" + on + text(roomy)).c_str());
        // Its prompt passes hold their rows as a budget given by number does, in a share of the room the slots leave them.
        require(roomy.held > 2, ("an automatic budget held no prompt rows beside its slots" + on + text(roomy)).c_str());
        require(roomy.said, ("the plan does not give the rows a prompt slice holds" + on + text(roomy)).c_str());
        // Room for some of them: the pool keeps 8192 tokens for each of four requests, and the experts take the rest.
        require(tight.tokens >= 32768 && tight.tokens < 32768 + 8192 && tight.slots > 2 * layers && tight.slots < layers * hot,
                ("an automatic budget in tight room did not keep its requests' tokens and leave the experts the rest" + on + text(tight)).c_str());
    }
    // Twice the requests keep twice the tokens, and one request keeps 32768.
    const Took many = many_on.get(), one = one_on.get();
    require(many.tokens >= 65536 && one.tokens >= 32768 && one.tokens < 32768 + 8192, ("an automatic budget's floor did not follow its requests: " + text(many) + " and " + text(one)).c_str());
    // Room short of the requests' tokens goes to the pool beside a slot a layer, as before.
    const Took short_of = short_on.get();
    require(short_of.tokens > 0 && short_of.tokens < 32768 && short_of.slots >= layers, ("an automatic budget short of its requests' tokens was not cut to the room: " + text(short_of)).c_str());
    // No profile share decides the split: without a profile the same room gives the same pool and slots.
    const Took unprofiled = unprofiled_on.get();
    require(unprofiled.tokens == full.tokens && unprofiled.slots == full.slots, ("a routing profile changed the automatic split: " + text(full) + " against " + text(unprofiled)).c_str());
    // Room for every expert: each has a slot, and only then does the pool take what they leave.
    const Took every = every_on.get();
    require(every.slots == layers * experts && every.tokens >= 65536, ("an automatic budget with room for every expert did not give each a slot and the pool the rest: " + text(every)).c_str());
    // A size given with --expert-cache caps the slots the pool leaves, with a profile and without one, and a budget asked for by number stays as it is.
    const Took capped = capped_on.get(), plain = plain_on.get();
    require(capped.slots == 4 * layers && plain.slots == 4 * layers && capped.tokens > full.tokens,
            ("an automatic budget did not leave the slots --expert-cache names: " + text(capped) + " and " + text(plain)).c_str());
    require(place(20 * MiB, 1, false, SIZE_MAX, true, 4).tokens == 4096, "a budget asked for by number changed beside a routing profile");
    // Slots nobody asked for take only what a request of the whole context leaves, and where the devices do not hold that the pool takes all of it, as without slots.
    std::future<Took> beside_on = later(24 * MiB, size_t(1), true, size_t(0), false, size_t(4)), crowded_on = later(8 * MiB, size_t(1), true, size_t(0), false, size_t(4));
    const Took beside = beside_on.get(), crowded = crowded_on.get();
    require(beside.tokens >= context && beside.slots > 0 && beside.slots < layers * experts, ("slots nobody asked for cut the pool below the context: " + text(beside)).c_str());
    require(!crowded.slots && crowded.tokens > 32768 + 8192 && crowded.tokens < context, ("slots nobody asked for took the pool's room: " + text(crowded)).c_str());
    checked += 17;
}

// One host budget for the lookup tables' hot rows and a server's evicted prefixes (infer::host_shares): the rows first, at most half the budget and at most their cap, the prefixes the rest;
// without --host-cache-bytes the budget is half the host memory available, none where that is unknown, and 0 keeps neither.
void host_budget_shared() {
    const size_t GiB = size_t(1) << 30, MiB = size_t(1) << 20;
    // Qwen3.8-Flash-Next's table: 16 rows of 90 bytes a token, at most the rows of infer::kRowStoreTokens tokens.
    const size_t cap = infer::WeightRows::store_bytes_for(16 * infer::kRowStoreTokens, 90);
    require(cap > 2300 * MiB && cap < 2500 * MiB, "Flash's hot rows do not take about 2.4 GiB in all");
    const auto is = [](infer::HostShares s, size_t rows, size_t donors) { return s.rows == rows && s.donors == donors; };
    require(is(infer::host_shares(4 * GiB, std::nullopt, cap), 2 * GiB, 2 * GiB) && is(infer::host_shares(6656 * MiB, std::nullopt, cap), cap, 6656 * MiB - cap) &&
                is(infer::host_shares(0, 30 * GiB, cap), 0, 0) && is(infer::host_shares(std::nullopt, 30 * GiB, cap), cap, 15 * GiB - cap) &&
                is(infer::host_shares(std::nullopt, 4 * GiB, cap), GiB, GiB) && is(infer::host_shares(std::nullopt, std::nullopt, cap), 0, 0) &&
                is(infer::host_shares(4 * GiB, std::nullopt, 0), 0, 4 * GiB),
            "the host budget is not split rows first, at most half, the prefixes taking the rest");
    checked += 2;
}

// A model placed on one SizedDevice of `room` bytes free with a KV budget of `budget` tokens, as fitted_kv fits it.
// Beside experts on the CPU the device is not charged for those layers' feed-forward weights, and `history`, where given, is the tokens of the one history the request holds.
std::unique_ptr<infer::Model> place_sized(size_t room, size_t budget, const gguf::GGUFModel& m, int cpu_moe = 0, bool copying = false, int rise_after = 0, size_t history = 0) {
        auto device = std::make_shared<SizedDevice>();
        device->room = room;
        device->copying = copying;
        device->rise_after = rise_after;
        device->set_threads(1);
        infer::PlacementRequest request;
        request.names = {"device"};
        request.cpu_moe = cpu_moe;
        request.histories = history ? 1 : 0;
        request.history_tokens = history;
        infer::ModelOptions options;
        options.kv_tokens = budget;
        return infer::place_model(infer::gguf_weights(m), {device}, request, options).model;
}

void kv_fitted() {
    const auto weights = fixture();
    const size_t roomy = size_t(1) << 30;
    auto kept = place_sized(roomy, 0, weights);
    const size_t backed = kept->kv_allocated_bytes();
    kept->prefill(std::vector<uint32_t>(256, 3));
    require(kept->kv_tokens_total() == 256 && backed > 0 && kept->kv_allocated_bytes() == backed,
            "a fitted budget that fits was cut, or not backed whole as the model was made");
    // A budget of 2^20 tokens on a device with 8 MiB free is cut to whole blocks, which fit, and one more block does not.
    const size_t cut = place_sized(8 << 20, size_t(1) << 20, weights)->kv_tokens_total();
    require(cut > 0 && cut < (size_t(1) << 20) && cut % 128 == 0, "a budget past the device's memory was not cut to whole blocks");
    require(place_sized(8 << 20, cut, weights)->kv_tokens_total() == cut && place_sized(8 << 20, cut + 128, weights)->kv_tokens_total() == cut,
            "the cut budget is not the most whole blocks that fit");
    // A request naming only its device, as every command's is, gets the same cut budget, backed whole before a pass.
    {
        auto device = std::make_shared<SizedDevice>();
        device->room = 8 << 20;
        device->set_threads(1);
        infer::PlacementRequest request;
        request.names = {"device"};
        infer::ModelOptions options;
        options.kv_tokens = size_t(1) << 20;
        auto model = infer::place_model(infer::gguf_weights(weights), {device}, request, options).model;
        require(model->kv_tokens_total() == cut && model->kv_allocated_bytes() > 0 &&
                    model->kv_allocated_bytes() == place_sized(8 << 20, cut, weights)->kv_allocated_bytes(),
                "a command's budget past the device was not fitted to whole blocks and backed whole as a server's is");
        ++checked;
    }
    // Free memory that rises while the fit reads it, as a device reclaims an ended process's memory, is read again until it settles, so the load takes what the device holds once it has.
    require(place_sized(8 << 20, cut, weights, 0, false, 2)->kv_tokens_total() == cut, "a fit did not wait for a device's free memory to settle");
    // A device may hold an ended process's memory for a while between frees: free memory that stays level for four seconds and then rises is waited for too.
    require(place_sized(8 << 20, cut, weights, 0, false, 16)->kv_tokens_total() == cut, "a fit gave up before a device began to give memory back");
    // A split's placement, which every command fits, waits for it the same way: two devices reporting a byte free for two reads each are placed once their memory has come back.
    {
        std::vector<backend::BackendPtr> two;
        for (int d = 0; d < 2; ++d) {
            auto device = std::make_shared<SizedDevice>();
            device->room = 8 << 20;
            device->rise_after = 2;
            device->set_threads(1);
            two.push_back(device);
        }
        infer::PlacementRequest request;
        request.names = {"device 0", "device 1"};
        request.shares = {1, 1};
        require(infer::place_model(infer::gguf_weights(weights), two, request, infer::ModelOptions{}).model->stage_count() == 2,
                "a split did not wait for its devices' free memory to settle");
    }
    checked += 3;
}

// A device that prefers a prompt chunk above the default (Backend::prompt_rows).
struct ChunkDevice : SizedDevice {
    size_t prompt_rows(size_t, size_t) const override { return 2048; }
};

// A device that prefers a wider prompt chunk as a member of a tensor group than alone, and where `staged` a narrower one as a stage of a split of several (DeviceProfile::prompt_rows_staged).
struct WideChunkDevice : SizedDevice {
    bool staged = false;
    size_t prompt_rows(size_t width, size_t stages) const override { return staged && stages > 1 ? 1024 : width > 1 ? 2560 : 2048; }
};

// A request naming no chunk takes the backends' preferred one only where the whole request fits at it, so it never costs KV; a named chunk, a server's request and a listing with a backend preferring none keep theirs.
void preferred_chunk_fitted() {
    const auto weights = fixture();
    const auto chunked = [](size_t room) {
        auto device = std::make_shared<ChunkDevice>();
        device->room = room;
        device->set_threads(1);
        return device;
    };
    const auto place = [&](std::vector<backend::BackendPtr> backends, size_t budget, int ubatch, size_t slots = 0) {
        infer::PlacementRequest request;
        for (size_t i = 0; i < backends.size(); ++i) request.names.push_back("device " + std::to_string(i));
        if (backends.size() > 1) request.shares.assign(backends.size(), 1);
        request.ubatch = ubatch;
        request.slots = slots;
        infer::ModelOptions options;
        options.kv_tokens = budget;
        return infer::plan_placement(infer::gguf_weights(weights), std::move(backends), request, options);
    };
    const size_t roomy = size_t(1) << 30;
    {
        auto device = chunked(roomy);
        infer::PlacementRequest request;
        request.names = {"device"};
        auto model = infer::place_model(infer::gguf_weights(weights), {device}, request, infer::ModelOptions{}).model;
        require(model->prefill_batch() == 2048 && model->kv_tokens_total() == 256, "a device with room did not take its preferred chunk beside the whole budget");
    }
    require(place({chunked(roomy)}, 0, 512).ubatch == 512, "a named chunk gave way to the device's");
    require(place({chunked(roomy)}, 0, 0, 2).ubatch == 0, "a server's request took the device's chunk");
    auto plain = std::make_shared<SizedDevice>();
    plain->room = roomy;
    plain->set_threads(1);
    require(place({chunked(roomy), plain}, 0, 0).ubatch == 0, "a listing with a backend preferring no chunk took one");
    // At the most whole blocks 8 MiB holds beside the default chunk, the preferred chunk would cut the budget, so the default is kept with the budget whole.
    const size_t cut = place_sized(8 << 20, size_t(1) << 20, weights)->kv_tokens_total();
    require(infer::kv_tokens(place({chunked(8 << 20)}, cut, 2048).architecture, place({chunked(8 << 20)}, cut, 2048).options) < cut,
            "the fixture's 2048-row chunk fits beside the budget the default chunk leaves, so the case below proves nothing");
    const infer::PlannedModel tight = place({chunked(8 << 20)}, cut, 0);
    require(tight.ubatch == 0 && infer::kv_tokens(tight.architecture, tight.options) == cut, "a preferred chunk was kept at the cost of KV tokens");
    const infer::PlannedModel over = place({chunked(8 << 20)}, size_t(1) << 20, 0);
    require(over.ubatch == 0 && infer::kv_tokens(over.architecture, over.options) == cut, "a budget the devices cut took the preferred chunk, or another budget");
    // A load whose budget narrows its passes says so once, with the rows it takes and the most tokens at which the next load takes the preferred chunk; any other load says nothing of it.
    struct Told {
        size_t rows, tokens;
        std::vector<std::string> lines;
    };
    const auto told = [&](size_t room, size_t budget, int ubatch, size_t slots = 0, size_t histories = 0) {
        infer::PlacementRequest request;
        request.names = {"device"};
        request.ubatch = ubatch;
        request.slots = slots;
        request.histories = histories;
        request.history_tokens = 1;
        infer::ModelOptions options;
        options.kv_tokens = budget;
        Told t{};
        core::LiveLine before = core::hold_live_line([&](const std::string& line) {
            if (line.find("a prompt pass takes") != std::string::npos) t.lines.push_back(line);
        });
        try {
            const auto model = infer::place_model(infer::gguf_weights(weights), {chunked(room)}, request, options).model;
            t.rows = model->prefill_batch(), t.tokens = model->kv_tokens_total();
        } catch (...) {
            core::hold_live_line(std::move(before));
            throw;
        }
        core::hold_live_line(std::move(before));
        return t;
    };
    const size_t block = chunked(roomy)->kv_layout().block_tokens;
    size_t most = 0;
    for (const size_t budget : {cut, size_t(1) << 20}) {
        const Told narrow = told(8 << 20, budget, 0);
        require(narrow.rows == 512 && narrow.tokens == cut && narrow.lines.size() == 1, "a budget that narrows the prompt passes was not told once");
        const std::string& line = narrow.lines[0];
        const std::string flag = "; --kv-tokens ";
        require(line.find("takes 512 rows, not the 2048") != std::string::npos && line.find("budget of " + std::to_string(budget) + " tokens") != std::string::npos &&
                    line.find(flag) != std::string::npos, ("the line lacks the rows, the budget or the way back: " + line).c_str());
        most = std::stoull(line.substr(line.find(flag) + flag.size()));
        const Told wide = told(8 << 20, most, 0), past = told(8 << 20, most + block, 0);
        require(wide.rows == 2048 && wide.tokens == most && wide.lines.empty(), "the budget the line names does not give the preferred chunk");
        require(past.rows == 512 && past.lines.size() == 1, "a block more than the budget the line names gives the preferred chunk too");
    }
    require(told(roomy, 0, 0).lines.empty() && told(8 << 20, cut, 512).lines.empty() && told(8 << 20, cut, 2048).lines.empty() && told(8 << 20, cut, 0, 2).lines.empty(),
            "a load told of a narrower pass where the chunk fits, is named, or is a server's");
    // A request whose histories, a block each, need just the budget the line names is told it, and one that needs a block more is told that no smaller budget helps.
    const Told enough = told(8 << 20, cut, 0, 0, most / block), needs = told(8 << 20, cut, 0, 0, most / block + 1);
    require(enough.rows == 512 && enough.tokens == cut && enough.lines.size() == 1 && enough.lines[0].find("; --kv-tokens " + std::to_string(most) + " or fewer") != std::string::npos,
            "a request that fits beside the preferred chunk at a smaller budget was not told that budget");
    require(needs.rows == 512 && needs.tokens == cut && needs.lines.size() == 1 && needs.lines[0].find("no smaller budget holds the request") != std::string::npos &&
                needs.lines[0].find("--kv-tokens") == std::string::npos,
            "a request that needs more than the preferred chunk leaves room for was not told that no smaller budget helps");
    // A split fitted to free memory keeps the preferred chunk whether its first reading stands (idle cards) or is waited past, as one that holds the budget only at the default chunk is, so the start without the level wait never fixes the default.
    // The first reading is a room per device whose budget at the default chunk the preferred chunk would cut; shares keep the search free of the level wait.
    size_t early = 0, cut2 = 0;
    for (size_t r = 2 << 20; r <= (32 << 20) && !early; r += 64 << 10) {
        const size_t tokens = infer::kv_tokens(place({chunked(r), chunked(r)}, size_t(1) << 20, 512).architecture, place({chunked(r), chunked(r)}, size_t(1) << 20, 512).options);
        const infer::PlannedModel wide = place({chunked(r), chunked(r)}, tokens, 2048);
        if (tokens && infer::kv_tokens(wide.architecture, wide.options) < tokens) early = r, cut2 = tokens;
    }
    require(early != 0, "no room of two devices holds a budget at the default chunk that the preferred chunk cuts, so the case below proves nothing");
    const auto fitted_chunk = [&](size_t first, int& reads) {
        std::vector<backend::BackendPtr> two;
        for (int i = 0; i < 2; ++i) {
            auto device = chunked(roomy);
            device->early = first;
            device->rise_after = first ? 2 : 0;
            two.push_back(device);
        }
        infer::PlacementRequest request;
        request.names = {"device 0", "device 1"};
        infer::ModelOptions options;
        options.kv_tokens = cut2;
        auto model = infer::place_model(infer::gguf_weights(weights), two, request, options).model;
        reads = static_cast<const ChunkDevice&>(*two[0]).reads;
        require(model->kv_tokens_total() == cut2, "a split fitted to free memory did not keep the budget it was asked for");
        return model->prefill_batch();
    };
    int idle_reads = 0, late_reads = 0;
    require(fitted_chunk(0, idle_reads) == 2048 && idle_reads < infer::kSettleQuiet, "idle devices fitted to their free memory gave up their preferred chunk or waited for it to settle");
    require(fitted_chunk(early, late_reads) == 2048 && late_reads > infer::kSettleQuiet,
            "a split whose first reading held the budget only at the default chunk kept the default, or did not wait for its memory");
    checked += 12;
}

// A device that caches experts in slots (--expert-cache, a routing profile) and where `wide` prefers a prompt chunk above the default.
struct CachingDevice : SizedDevice {
    bool wide = false;
    bool caches_experts() override { return true; }
    size_t prompt_rows(size_t, size_t) const override { return wide ? 2048 : 0; }
};

// A short prompt's rows beside a held pass are priced with what a cached step sets aside for them, beyond the reply rows the fit counts.
void join_rows_priced() {
    const infer::ModelPlan plan{};
    const infer::LayerSplit::Stage stage{};
    infer::DeviceBudget device{};
    const size_t bare = infer::join_bytes(plan, stage, device, 256, 8);
    device.priced = [](const backend::PassWidths& w) { return 1000 + 100 * w.apart_rows; };
    require(infer::join_bytes(plan, stage, device, 256, 8) == bare + 248 * 100 && infer::join_bytes(plan, stage, device, 4, 8) == infer::join_bytes(plan, stage, infer::DeviceBudget{}, 4, 8),
            "a joining prompt's rows are not priced where a cached step sets its round aside");
}

// Rows count as decode's by BatchEntry::reply, never by extent: a one-token prompt after a reply and a resume's tokens recomputed at extent 1 are a prompt's, with their bits, and a mixed pass counts the same in either order.
void reply_rows_counted() {
    const auto file = tiny_qwen_moe(2, 1024, false);
    auto cpu = std::make_shared<CountingCpu>();
    cpu->set_threads(1);
    infer::Model model(infer::gguf_weights(file), cpu);
    const size_t vocab = model.n_vocab();
    uint64_t prompt = 0, decode = 0;
    // The picks a pass added to each kind since the last look.
    const auto added = [&] {
        const infer::Model::Experts e = model.experts().value();
        const std::pair<uint64_t, uint64_t> d{e.prompt.picks - prompt, e.decode.picks - decode};
        prompt = e.prompt.picks, decode = e.decode.picks;
        return d;
    };
    const auto run = [&](std::vector<infer::BatchEntry> entries) {
        const float* row = model.step(entries.data(), entries.size());
        return std::vector<float>(row, row + vocab);
    };
    const std::vector<uint32_t> text{3, 1, 4, 1, 5};
    infer::Sequence a = model.make_sequence(), b = model.make_sequence(), c = model.make_sequence(), d = model.make_sequence();
    for (infer::Sequence* s : {&a, &b, &c, &d}) model.prefill(*s, text);
    const std::pair<uint64_t, uint64_t> read = added();
    const uint64_t row = read.first / (4 * text.size());
    require(row > 0 && read == std::pair<uint64_t, uint64_t>{4 * text.size() * row, 0}, "a prompt's picks are not counted as a prompt's");
    const uint32_t token = 2, next = 6, ids[2] = {token, next}, more[3] = {7, 0, 2};
    infer::BatchEntry reply{&a, &token, 1, true};
    reply.reply = true;
    run({reply});
    require(added() == std::pair<uint64_t, uint64_t>{0, row}, "a generated token is not counted as decode's");
    const std::vector<float> one = run({infer::BatchEntry{&a, &next, 1, true}});
    require(added() == std::pair<uint64_t, uint64_t>{row, 0}, "a one-token prompt after a reply is counted as decode's");
    infer::BatchEntry again{&b, ids, 2, true};
    again.extent = 1;
    exact(run({again}), one, "a resume's tokens recomputed at extent 1 differ from their first pass");
    require(added() == std::pair<uint64_t, uint64_t>{2 * row, 0}, "a resume's recomputed tokens are counted as decode's");
    std::vector<float> first;
    for (const bool switched : {false, true}) {
        infer::BatchEntry dec{switched ? &b : &a, &token, 1, true}, pro{switched ? &d : &c, more, 3, false};
        dec.reply = true;
        const std::vector<float> got = run(switched ? std::vector<infer::BatchEntry>{dec, pro} : std::vector<infer::BatchEntry>{pro, dec});
        require(added() == std::pair<uint64_t, uint64_t>{3 * row, row}, switched ? "a mixed pass with its reply first counts its rows by another kind" : "a mixed pass with its prompt first counts its rows by another kind");
        if (switched) exact(got, first, "a mixed pass's reply row differs with the run order");
        first = got;
    }
}

// A CPU whose group cuts its prompt passes (BesideCpu, tests/cut_passes.hpp), counting the MoE steps it is given and those whose runs hold a reply row.
struct ReplyRunsCpu : BesideCpu {
    size_t steps = 0, replies = 0;
    void moe_step(const backend::MoeStep& m, backend::Slice h, backend::Slice y, size_t nin, size_t rows, backend::RowRuns runs, backend::Dtype dtype) override {
        ++steps;
        bool reply = false;
        for (size_t i = 0; i < runs.n; ++i) reply = reply || runs.runs[i].reply;
        replies += reply;
        BesideCpu::moe_step(m, h, y, nin, rows, runs, dtype);
    }
};

// A tensor group's pass cut in two parts (Model::cut_row) keeps each run's reply flag in its parts, so the part holding the reply rows gives its MoE steps a reply run and the other part none.
void reply_runs_cut() {
    const auto file = tiny_qwen_moe(2, 2048, true);
    std::vector<std::shared_ptr<ReplyRunsCpu>> members;
    std::vector<backend::BackendPtr> backends;
    for (int i = 0; i < 2; ++i) {
        members.push_back(std::make_shared<ReplyRunsCpu>());
        members.back()->set_threads(1);
        backends.push_back(members.back());
    }
    infer::Placement place;
    place.width = 2;
    infer::Model model(infer::gguf_weights(file), backends, place);
    model.set_ubatch(1024);
    infer::Sequence a = model.make_sequence(), c = model.make_sequence();
    model.prefill(a, std::vector<uint32_t>{3, 1, 4, 1, 5});
    // A verify of 4 rows keeps the cut on the 4-row grid cut_row takes, at row 452 of 1024.
    std::vector<uint32_t> text(1020);
    for (size_t i = 0; i < text.size(); ++i) text[i] = uint32_t(i * 7 % 11);
    const uint32_t verify[4] = {2, 6, 1, 8};
    infer::BatchEntry dec{&a, verify, 4, true, true}, pro{&c, text.data(), text.size(), false};
    dec.extent = 1, dec.reply = true;
    const size_t sends = *members[0]->sends;
    for (auto& m : members) m->steps = m->replies = 0;
    const infer::BatchEntry entries[2] = {dec, pro};
    infer::ExecContext x;
    model.forward(x, entries, 2);
    require(*members[0]->sends > sends, "a mixed pass of 1024 rows on a group whose sums copy beside was not cut");
    for (const auto& m : members)
        require(m->steps == 4 && m->replies == 2, ("a cut pass's MoE steps lost or gained a reply run: " + std::to_string(m->replies) + " of " + std::to_string(m->steps)).c_str());
    ++checked;
}

// With no --expert-host the host's tier has no limit of its own: it takes what the host can spare, leaving its reserve and --host-budget, and --expert-host caps it.
void expert_host_default() {
    infer::PlacementRequest request;
    infer::Placement place;
    infer::plans_expert_tier(request, place);
    require(place.expert_tier && place.tier_limit == SIZE_MAX && place.host_budget == 0, "a tier without --expert-host is limited, or leaves another reserve than its own");
    request.host_budget = size_t(3) << 30;
    infer::plans_expert_tier(request, place);
    require(place.tier_limit == SIZE_MAX && place.host_budget == (size_t(3) << 30), "a tier does not leave --host-budget beside its reserve");
    request.expert_host = size_t(40) << 30;
    infer::plans_expert_tier(request, place);
    require(place.tier_limit == size_t(40) << 30 && place.host_budget == (size_t(3) << 30), "--expert-host does not cap the tier");
}

// Under an expert cache a request naming no chunk takes the widest of 2048, 1024 and 512 rows its devices hold, a server's with an automatic budget too, and is placed wherever a named 512 is.
void cached_chunk_fitted() {
    const auto moe = tiny_qwen_moe(2, 2 * 128, true);
    const infer::ModelWeights views = infer::gguf_weights(moe);
    const infer::ModelPlan plan = infer::plan_model(views);
    infer::PlacementRequest request;
    request.names = {"device"};
    request.cpu_moe = -1;
    request.expert_cache = size_t(1) << 28;
    const auto devices = [](size_t room, bool wide) {
        auto device = std::make_shared<CachingDevice>();
        device->room = room;
        device->wide = wide;
        device->copying = true;   // a card: its slots are allocated beside the weights it copies
        device->set_threads(1);
        return std::vector<backend::BackendPtr>{device};
    };
    const auto place = [&](size_t room, bool wide, int ubatch, bool server) {
        infer::PlacementRequest r = request;
        r.ubatch = ubatch;
        if (server) r.slots = 2, r.decode_rows = 2, r.kv_auto = true;
        return infer::plan_placement(views, devices(room, wide), r, infer::ModelOptions{}, {}, false, std::nullopt);
    };
    // The least room the split holds the whole budget in at a chunk, each cached layer's first slot beside it.
    const auto least = [&](int ubatch) {
        infer::PlacementRequest r = request;
        r.ubatch = ubatch;
        infer::Footprint fp = infer::fit_footprint(views, infer::device_held_plan(plan, r), infer::ModelOptions{}, r);
        infer::reserve_slot(fp, views, plan, r);
        size_t lo = 1, hi = size_t(1) << 34;
        while (hi - lo > 1) {
            const size_t mid = lo + (hi - lo) / 2;
            bool holds = true;
            try {
                infer::split_layers(fp, infer::budgets_for(devices(mid, false), request.names), infer::fitted_rows(r));
            } catch (const std::runtime_error&) {
                holds = false;
            }
            (holds ? hi : lo) = mid;
        }
        return hi;
    };
    const size_t at512 = least(512), at1024 = least(1024), at2048 = least(2048);
    require(at512 < at1024 && at1024 < at2048, "the fixture's chunks take the same room, so the cases below prove nothing");
    const struct { int rows; size_t room; } cases[] = {{512, at512 + (at1024 - at512) / 2}, {1024, at1024 + (at2048 - at1024) / 2}, {2048, at2048 + (at2048 - at1024) / 2}};
    const auto chunk = [](const infer::PlannedModel& placed) { return placed.ubatch > 0 ? placed.ubatch : infer::kDefaultUbatch; };
    for (const auto& c : cases)
        for (const bool wide : {false, true}) {
            const std::string at = "an expert cache in room for " + std::to_string(c.rows) + " rows a pass, its device preferring " + (wide ? "2048" : "none");
            const infer::PlannedModel named = place(c.room, wide, c.rows, false), chosen = place(c.room, wide, 0, false);
            require(infer::kv_tokens(named.architecture, named.options) == 256, (at + ": the named chunk does not hold the whole budget, so the case proves nothing").c_str());
            require(chunk(chosen) == c.rows, (at + ", takes " + std::to_string(chunk(chosen))).c_str());
            require(infer::kv_tokens(chosen.architecture, chosen.options) == 256, (at + ": the chosen chunk cost KV tokens").c_str());
        }
    require(chunk(place(size_t(1) << 30, false, 0, true)) == 2048, "a server's expert cache with room did not take its wide chunk");
    const infer::PlannedModel pooled = place(at512 + (at1024 - at512) / 2, false, 0, true);
    require(chunk(pooled) == 512, "a server's expert cache without room for a wider chunk did not take the default");
    require(pooled.pass_note.find("takes 512 rows, not the 2048 the devices prefer, which do not fit beside the automatic KV budget; a smaller --kv-tokens may") != std::string::npos,
            ("an automatic budget that narrows the passes was not told: " + pooled.pass_note).c_str());
    ++checked;
}

// A group takes the chunk its members prefer at its width and a layer split the one they prefer alone, or as a stage where they prefer one there.
// A group that holds its budget at the narrower chunk but not the wider keeps the narrower, not the default.
void group_chunk_fitted() {
    const gguf::GGUFModel weights = infer::synthetic_model({2, 64, 128, 4, 2, 16, 64, 11u});
    const auto place = [&](size_t room, size_t width, size_t budget, int ubatch, bool staged = false) {
        std::vector<backend::BackendPtr> two;
        for (int i = 0; i < 2; ++i) {
            auto device = std::make_shared<WideChunkDevice>();
            device->staged = staged;
            device->room = room;
            device->set_threads(1);
            two.push_back(device);
        }
        infer::PlacementRequest request;
        request.names = {"device 0", "device 1"};
        request.width = width;
        // A share per stage keeps every fit here free of the level wait (level_first).
        request.shares.assign(2 / width, 1);
        request.ubatch = ubatch;
        infer::ModelOptions options;
        options.kv_tokens = budget;
        return infer::plan_placement(infer::gguf_weights(weights), std::move(two), request, options);
    };
    const size_t roomy = size_t(1) << 30;
    require(place(roomy, 2, 0, 0).ubatch == 2560, "a group did not take the chunk its members prefer at its width");
    require(place(roomy, 1, 0, 0).ubatch == 2048, "a layer split took the chunk its devices prefer in a group");
    require(place(roomy, 1, 0, 0, true).ubatch == 1024, "a layer split did not take the chunk its devices prefer as a stage");
    require(place(roomy, 2, 0, 0, true).ubatch == 2560, "a group of one stage took the chunk its members prefer as a stage");
    // The room per device whose budget at the narrower chunk the wider one would cut; a room that holds no model is refused and passed over.
    // Every probe falls short of the budget asked and so waits for its memory to settle (kSettleQuiet reads), so the rooms double rather than step.
    size_t room = 0, budget = 0;
    for (size_t r = 2 << 20; r <= (64 << 20) && !room; r *= 2) {
        try {
            const infer::PlannedModel narrow = place(r, 2, size_t(1) << 20, 2048);
            const size_t tokens = infer::kv_tokens(narrow.architecture, narrow.options);
            const infer::PlannedModel wide = place(r, 2, tokens, 2560);
            if (tokens && infer::kv_tokens(wide.architecture, wide.options) < tokens) room = r, budget = tokens;
        } catch (const std::runtime_error&) {
        }
    }
    require(room != 0, "no room of a group holds a budget at the narrower chunk that the wider one cuts, so the case below proves nothing");
    const infer::PlannedModel kept = place(room, 2, budget, 0);
    require(kept.ubatch == 2048 && infer::kv_tokens(kept.architecture, kept.options) == budget,
            "a group holding its budget only at the narrower chunk fell to the default or cut the budget");
    checked += 6;
}

// A device whose prompts read faster up to 8192 rows a pass (Backend::prompt_rows_most), where `plain` only up to its preferred 2048, and as a stage of a split at the preferred chunk alone.
struct WidestChunkDevice : SizedDevice {
    bool plain = false, caches = false;
    bool caches_experts() override { return caches; }
    size_t prompt_rows(size_t, size_t) const override { return 2048; }
    size_t prompt_rows_most(size_t, size_t stages) const override { return plain || stages > 1 ? 0 : 8192; }
};

// A request naming no chunk takes the widest chunk its devices read faster where the whole request fits at it, else the widest half of it down to the preferred chunk that holds the budget, and never cuts the budget for it.
void widest_chunk_fitted() {
    const gguf::GGUFModel weights = infer::synthetic_model({2, 64, 128, 4, 2, 16, 64, 11u});
    const auto place = [&](size_t room, size_t width, size_t budget, int ubatch, size_t slots = 0, bool plain = false) {
        std::vector<backend::BackendPtr> two;
        for (int i = 0; i < 2; ++i) {
            auto device = std::make_shared<WidestChunkDevice>();
            device->plain = plain && i == 1;
            device->room = room;
            device->set_threads(1);
            two.push_back(device);
        }
        infer::PlacementRequest request;
        request.names = {"device 0", "device 1"};
        request.width = width;
        request.shares.assign(2 / width, 1);
        request.ubatch = ubatch;
        request.slots = slots;
        infer::ModelOptions options;
        options.kv_tokens = budget;
        return infer::plan_placement(infer::gguf_weights(weights), std::move(two), request, options);
    };
    const size_t roomy = size_t(1) << 30;
    require(place(roomy, 2, 0, 0).ubatch == 8192, "a group with room did not take the widest chunk its members read faster");
    require(place(roomy, 2, 0, 1024).ubatch == 1024, "a named chunk gave way to the widest");
    require(place(roomy, 2, 0, 0, 2).ubatch == 0, "a server's request took the widest chunk");
    require(place(roomy, 1, 0, 0).ubatch == 2048, "a layer split took the widest chunk its stages do not read faster");
    require(place(roomy, 2, 0, 0, 0, true).ubatch == 2048, "a group took a chunk wider than one member reads faster");
    // For each step down, the room per device whose budget at the narrower chunk the next wider one would cut.
    size_t cases = 0;
    for (const int narrow : {4096, 2048}) {
        size_t room = 0, budget = 0;
        for (size_t r = 2 << 20; r <= (256 << 20) && !room; r *= 2) {
            try {
                const infer::PlannedModel at = place(r, 2, size_t(1) << 20, narrow);
                const size_t tokens = infer::kv_tokens(at.architecture, at.options);
                const infer::PlannedModel wide = place(r, 2, tokens, 2 * narrow);
                if (tokens && infer::kv_tokens(wide.architecture, wide.options) < tokens) room = r, budget = tokens;
            } catch (const std::runtime_error&) {
            }
        }
        require(room != 0, "no room of a group holds a budget at half a chunk that the chunk cuts, so the case below proves nothing");
        const infer::PlannedModel kept = place(room, 2, budget, 0);
        require(kept.ubatch == narrow && infer::kv_tokens(kept.architecture, kept.options) == budget,
                "a group holding its budget only at half a wider chunk took another chunk or cut the budget");
        cases += 2;
    }
    // Beside an expert cache the chunk stays the devices' own: the cache's slots take what the split leaves, which a wider pass would take from them.
    {
        const auto moe = tiny_qwen_moe(2, 2 * 128, true);
        auto device = std::make_shared<WidestChunkDevice>();
        device->caches = device->copying = true;
        device->room = roomy;
        device->set_threads(1);
        infer::PlacementRequest request;
        request.names = {"device"};
        request.cpu_moe = -1;
        request.expert_cache = size_t(1) << 28;
        require(infer::plan_placement(infer::gguf_weights(moe), {device}, request, infer::ModelOptions{}, {}, false, std::nullopt).ubatch == 2048,
                "a request with an expert cache took the widest chunk");
    }
    // A lookup table host memory does not hold stays on the device at the widest narrower chunk that leaves it room, before the default chunk and before its file.
    {
        const auto file = fixture();
        infer::ModelWeights views = infer::gguf_weights(file);
        views.arch = std::make_shared<LookupArchitecture>(views.arch);
        const size_t columns = 16, rows = size_t(1) << 18;
        std::vector<float> table(columns * rows);
        const size_t tensor = views.tensors.size();
        views.tensors.push_back({"placement.lookup", {columns, rows}, quant::GGML_TYPE_F32, reinterpret_cast<const uint8_t*>(table.data()), table.size() * sizeof(float)});
        const auto source = table_source(quant::GGML_TYPE_F32, columns, rows, views.tensors[tensor].data, views.tensors[tensor].bytes);
        const std::vector<infer::LookupCandidate> candidates{{tensor, source}};
        using S = infer::LookupStorage;
        const auto place_table = [&](size_t room, int ubatch) {
            auto device = std::make_shared<WidestChunkDevice>();
            device->copying = true;
            device->room = room;
            device->set_threads(1);
            infer::PlacementRequest request;
            request.names = {"device"};
            request.ubatch = ubatch;
            return infer::plan_placement(views, {device}, request, infer::ModelOptions{}, candidates, false, size_t(12) << 20);
        };
        const auto on_device = [&](size_t room, int ubatch) {
            try {
                return place_table(room, ubatch).lookups == std::vector<S>{S::device};
            } catch (const std::runtime_error&) {
                return false;
            }
        };
        // The least room that holds the table beside a chunk of 4096 rows, by bisection, since more room only adds to what the device holds.
        size_t lo = size_t(1) << 20, room = size_t(1) << 30;
        while (room - lo > (size_t(1) << 16)) {
            const size_t mid = lo + (room - lo) / 2;
            (on_device(mid, 4096) ? room : lo) = mid;
        }
        require(on_device(room, 4096) && !on_device(room, 8192), "no room holds a lookup table beside a chunk of 4096 rows and not beside one of 8192, so the case below proves nothing");
        const infer::PlannedModel stepped = place_table(room, 0);
        require(stepped.lookups == std::vector<S>{S::device} && stepped.ubatch == 4096 && stepped.lookup_why.size() == 1 &&
                    stepped.lookup_why[0].find("at a chunk of 4096 rows, not 8192") != std::string::npos,
                "a lookup table the widest chunk leaves no room went to the default chunk or its file before a narrower chunk, or did not say so");
        cases += 2;
    }
    checked += 6 + cases;
}

// A load that cannot hold the model, or one KV block beside it, is refused as such, and experts on the CPU leave their bytes off the device.
void kv_refused() {
    const auto weights = fixture();
    // A budget the device holds is taken at once, while one it cuts waits for its free memory to settle, so a load meant to succeed asks only for what it holds.
    const auto refusal_of = [&](size_t room, size_t budget = 0, size_t history = 0) {
        try {
            place_sized(room, budget, weights, 0, false, 0, history);
        } catch (const std::runtime_error& e) {
            return std::string(e.what());
        }
        return std::string();
    };
    require(refusal_of(1).find("does not fit the devices' free memory even without its KV") != std::string::npos,
            "a device that cannot hold the model was not refused as such");
    // The least room that holds one block beside the model, found through the fit's own terms without placing a model, since every refused load waits for the memory to settle; a byte less holds the model without a whole block of KV.
    const auto holds_block = [&](size_t room) {
        auto device = std::make_shared<SizedDevice>();
        device->room = room;
        infer::ModelOptions options;
        options.kv_tokens = 128;
        try {
            infer::split_layers(infer::footprint(infer::gguf_weights(weights), infer::plan_model(infer::gguf_weights(weights)), options),
                                infer::budgets_for({device}, {"device"}), infer::kDefaultUbatch, {}, core::host_memory_available());
            return true;
        } catch (const std::runtime_error&) {
            return false;
        }
    };
    size_t lo = 1, hi = 8 << 20;
    while (hi - lo > 1) {
        const size_t mid = lo + (hi - lo) / 2;
        (holds_block(mid) ? hi : lo) = mid;
    }
    require(refusal_of(hi, 128).empty(), "the least room that holds a block of KV beside the model did not load");
    require(refusal_of(lo).find("no room for one KV block") != std::string::npos, "a device with no room for one KV block was not refused as such");
    // A history of 200 tokens takes the context's two blocks, so the device that holds one is refused with both counts rather than given a budget the history outgrows; one of 100 tokens loads there.
    const std::string short_history = refusal_of(hi, 0, 200);
    require(short_history.find("hold 128 KV tokens beside the model, fewer than the 256 the request needs") != std::string::npos,
            ("a fit below the request's history was not refused with both counts: " + short_history).c_str());
    require(refusal_of(hi, 0, 100).empty(), "a history the device holds was refused");
    // Beside experts on the CPU a copying device holds every layer's attention and not the routed feed-forward blocks, which take more than a block, so it fits more KV than it does holding them.
    const auto moe = tiny_qwen_moe(2, 2 * 128, true);
    const size_t with_experts = place_sized(8 << 20, size_t(1) << 20, moe, 0, true)->kv_tokens_total();
    const size_t without = place_sized(8 << 20, size_t(1) << 20, moe, -1, true)->kv_tokens_total();
    require(without > with_experts, "a device beside experts on the CPU was charged for their weights");
    checked += 4;
}

// A block drafter's candidate rows are priced for the sequences with a mark, so a KV budget the user gave stays whole and fewer sequences draft at once where the device is short, and a model without a drafter pays nothing.
// On a tensor group the member that drafts makes them and the others do not.
void drafted_sequences_fitted() {
    struct Scoring : SizedDevice {
        size_t made = 0;   // the most sequences reserve_scratch made candidate rows for
        size_t memory_kept(size_t) const override { return 0; }
        size_t scratch_bytes(const backend::PassWidths& w) const override { return w.dot_ids ? w.dot_groups << 23 : 0; }
        void reserve_scratch(const backend::PassWidths& w) override {
            if (w.dot_ids) made = std::max(made, w.dot_groups);
        }
    };
    auto file = tiny35::tiny_dspine();
    // Two K heads of half the width keep every row of the linear attention, and a group of two splits them.
    tiny35::set(file, "ssm.group_count", 2);
    tiny35::set(file, "ssm.state_size", tiny35::DK / 2);
    const infer::ModelWeights weights = infer::gguf_weights(file);
    infer::PlacementRequest request;
    request.names = {"a"};
    request.ubatch = 4;
    request.decode_rows = 8;
    request.fit_marks = true;
    infer::ModelOptions options;
    options.kv_tokens = 1024;
    options.state_slots = options.mark_slots = options.mark_rows = 8;
    const auto fitted = [&](size_t room, bool drafter) {
        auto device = std::make_shared<Scoring>();
        device->room = room;
        device->copying = true;
        const infer::ModelOptions got = infer::fitted_kv(weights, infer::plan_model(weights, drafter), {device}, request, options);
        return std::pair<size_t, size_t>{got.kv_tokens, got.mark_slots};
    };
    const size_t roomy = size_t(1) << 30, three = size_t(28) << 20;   // three sequences' rows of 8 MiB and half of one, which holds the tiny model
    const std::pair<size_t, size_t> all{1024, 8}, few{1024, 3};
    require(fitted(roomy, true) == all, "a device with room did not hold the given KV budget beside every sequence's candidate rows");
    require(fitted(three, true) == few, "a given KV budget did not stay whole beside the three sequences' candidate rows the device holds");
    require(fitted(three, false) == all, "a model without a drafter was charged for candidate rows");
    infer::PlannedModel planned;
    planned.architecture = infer::plan_model(weights, true);
    planned.options = options;
    const auto drafting = std::make_shared<Scoring>(), other = std::make_shared<Scoring>();
    planned.backends = {drafting, other};
    planned.placement.mixer_device.assign(planned.architecture.layers.size(), 0);
    planned.placement.ffn_device = planned.placement.mixer_device;
    planned.placement.embed_device = planned.placement.output_device = 0;
    planned.placement.width = request.width = 2;
    infer::reserve_scratch(weights, planned, request);
    require(drafting->made == 8 && !other->made, "a tensor group's candidate rows were not made on the member that drafts alone");
    checked += 4;
}

// A lookup table never costs a server its KV budget or marks: host memory with room holds it, and without that room it is read from its file where the device holds it only beside fewer marks and checkpoint slots.
void lookup_storage_keeps_budget() {
    const auto file = tiny35::tiny();
    infer::ModelWeights weights = infer::gguf_weights(file);
    weights.arch = std::make_shared<LookupArchitecture>(weights.arch);
    const size_t columns = 16, rows = size_t(1) << 18, tensor = weights.tensors.size(), roomy = size_t(1) << 30, short_host = size_t(12) << 20;
    std::vector<float> table(columns * rows);
    weights.tensors.push_back({"placement.lookup", {columns, rows}, quant::GGML_TYPE_F32, reinterpret_cast<const uint8_t*>(table.data()), table.size() * sizeof(float)});
    const std::vector<infer::LookupCandidate> candidates{{tensor, table_source(quant::GGML_TYPE_F32, columns, rows, weights.tensors[tensor].data, weights.tensors[tensor].bytes)}};
    auto device = std::make_shared<SizedDevice>();
    device->copying = true;
    device->set_threads(1);
    // A level reading above every room below, so no plan waits for the device's memory to settle.
    device->room = roomy;
    const std::vector<infer::DeviceBudget> level = infer::budgets_for({device}, {"device"});
    infer::PlacementRequest request;
    request.names = {"device"};
    request.slots = 1;
    request.decode_rows = 32;
    infer::ModelOptions least;
    least.state_slots = 32, least.mark_slots = 1, least.mark_rows = 8;
    infer::ModelOptions asked = least;
    asked.checkpoint_slots = asked.mark_slots = 32;
    const size_t floor = std::min(infer::plan_model(weights).context_length, infer::kLookupKvFloor);
    const auto planned = [&](const infer::PlacementRequest& r, const infer::ModelOptions& o, size_t room, size_t host) {
        device->room = room;
        std::vector<infer::DeviceBudget> quiet = level;
        return infer::plan_placement(weights, {device}, r, o, candidates, false, host, infer::CommitRoom(std::nullopt), &quiet);
    };
    infer::PlacementRequest named = request;
    named.lookup_storage = infer::LookupStorage::device;
    infer::ModelOptions at_floor = least;
    at_floor.kv_tokens = floor;
    // The least room that holds the table on the device beside the floor and one mark, to a page.
    const auto holds = [&](size_t room) {
        try {
            const auto p = planned(named, at_floor, room, short_host);
            return p.options.kv_tokens >= floor && p.options.mark_slots == 1;
        } catch (const std::runtime_error&) {
            return false;
        }
    };
    const size_t page = 4096, whole = size_t(64) << 20;
    size_t lo = 0, hi = whole / page;
    require(holds(whole), "the marks fixture's largest room does not hold the lookup table on the device");
    while (hi - lo > 1) {
        const size_t mid = (lo + hi) / 2;
        (holds(mid * page) ? hi : lo) = mid;
    }
    request.kv_auto = request.fit_marks = request.fit_checkpoints = true;
    infer::PlacementRequest from_file = request;
    from_file.lookup_storage = infer::LookupStorage::file;
    const auto kept = planned(request, asked, hi * page, short_host), file_plan = planned(from_file, asked, hi * page, short_host);
    require(file_plan.options.kv_tokens > floor, "the budget fixture's least room gives no KV budget above the floor with the table in its file");
    require(kept.lookups[0] == infer::LookupStorage::file && kept.options.kv_tokens == file_plan.options.kv_tokens && kept.options.mark_slots == file_plan.options.mark_slots,
            ("a server's lookup table took its place from the KV budget: " + std::to_string(kept.options.kv_tokens) + " tokens and " + std::to_string(kept.options.mark_slots) + " marks, against " +
             std::to_string(file_plan.options.kv_tokens) + " and " + std::to_string(file_plan.options.mark_slots) + " with the table in its file").c_str());
    // The same server on a host with room for the table holds it there, and gives up neither tokens nor marks for it.
    const auto hosted = planned(request, asked, hi * page, roomy);
    require(hosted.lookups[0] == infer::LookupStorage::host && hosted.options.kv_tokens >= file_plan.options.kv_tokens && hosted.options.mark_slots >= file_plan.options.mark_slots,
            ("a server's lookup table did not take the host memory that holds it: " + std::string(infer::lookup_storage_name(hosted.lookups[0])) + ", " + std::to_string(hosted.options.kv_tokens) + " tokens and " +
             std::to_string(hosted.options.mark_slots) + " marks").c_str());
    const auto wide = planned(request, asked, whole, short_host);
    require(wide.lookups[0] == infer::LookupStorage::device && wide.options.mark_slots == 32 && wide.options.checkpoint_slots == 32,
            "a device with room for its lookup table beside every mark and checkpoint slot did not keep all of them");
    ++checked;
}

// The search leaves out sets of devices and runs of layers that cannot win (split_layers): over a table of devices and models it must take the plan of the whole search and price few runs.
void split_search_cut() {
    const size_t MiB = size_t(1) << 20;
    const auto taken = [&](const infer::Footprint& fp, const std::vector<infer::DeviceBudget>& devices, infer::SplitSearch& how) -> std::string {
        try {
            const infer::LayerSplit s = infer::split_layers(fp, devices, 2, {}, std::nullopt, 1, std::nullopt, 0, 0, true, &how);
            std::string text = s.counts() + " rounds " + std::to_string(s.rounds) + " host " + std::to_string(s.host) + " drafts";
            for (int d : s.draft_device) text += " " + std::to_string(d);
            for (const auto& st : s.stages) text += " | " + std::to_string(st.weights) + " " + std::to_string(st.cache) + " " + std::to_string(st.other);
            return text;
        } catch (const std::runtime_error&) {
            return "none";
        }
    };
    const auto model = [&](size_t layers, size_t stages) {
        infer::Footprint fp;
        for (size_t l = 0; l < layers; ++l) fp.layers.push_back({infer::Matrix{0, 1, 1, MiB, true}});
        fp.embedding = fp.output = infer::Matrix{0, 1, 1, MiB / 4, true};
        fp.drafter = {infer::Matrix{0, 1, 1, MiB / 2, true}};
        fp.drafter_stages.assign(stages, {infer::Matrix{0, 1, 1, MiB, true}});
        return fp;
    };
    std::mt19937 draw(20261228);
    size_t placed = 0, refused = 0, fewer = 0, mixed = 0;
    // The last four cases of each count mix a host device, drafter stages, experts on the host and layers no split point falls between.
    for (size_t n = 2; n <= 8; ++n)
        for (int c = 0; c < 52; ++c) {
            const size_t layers = std::array<size_t, 3>{5, 12, 24}[draw() % 3], stages = c % 4 == 1 || c >= 50 ? 3 : 0;
            infer::Footprint fp = model(layers, stages);
            if (c % 3 == 1)
                for (auto& layer : fp.layers) layer[0].bytes = MiB / 2 + draw() % 4 * MiB / 4;
            if (c % 8 == 3)
                for (size_t l = 0; l < layers; ++l) fp.joined.push_back(l % 3 == 1 ? "a shared tensor" : "");
            if (c % 6 == 2 || c == 48 || c == 51)
                for (size_t l = 0; l < layers; ++l) fp.off_card.push_back(char(l < layers / 2 || draw() % 8 == 0));
            // Rooms from a tenth under the layers' bytes in all to more than one device needs, alike or up to four times apart, and in some cases a device of the host's.
            const size_t share = (layers + stages) * MiB * std::array<size_t, 6>{9, 11, 13, 16, 30, 100}[draw() % 6] / 10 / n;
            std::vector<infer::DeviceBudget> devices(n);
            for (size_t d = 0; d < n; ++d) {
                devices[d].name = "d" + std::to_string(d);
                devices[d].bytes = MiB / 2 + (c % 2 ? share * (1 + draw() % 4) / 2 : share);
            }
            const bool host = c % 8 == 7 || c == 48 || c == 49 || c == 51;
            if (host) devices[draw() % n].host = true;
            infer::SplitSearch whole, cut;
            whole.whole = true;
            const std::string want = taken(fp, devices, whole), got = taken(fp, devices, cut);
            const std::string where = std::to_string(n) + " devices, case " + std::to_string(c) + ": ";
            require(got == want, ("the shorter split search took another plan over " + where + got + ", against " + want).c_str());
            require(cut.priced <= whole.priced, ("the shorter split search priced more over " + where + std::to_string(cut.priced)).c_str());
            fewer += cut.priced < whole.priced;
            ++(want == "none" ? refused : placed);
            mixed += c >= 48 && want != "none";
        }
    require(placed > 100 && refused > 10 && fewer > 100 && mixed > 7, ("the split search's table is one-sided: " + std::to_string(placed) + " placed, " + std::to_string(refused) + " refused, " +
                                                                       std::to_string(fewer) + " shortened, " + std::to_string(mixed) + " mixed").c_str());
    // 80 layers over eight devices with room for all: the set of eight is searched and no smaller one.
    const infer::Footprint deep = model(80, 0);
    std::vector<infer::DeviceBudget> eight(8);
    for (auto& d : eight) d.name = "d", d.bytes = 200 * MiB;
    infer::SplitSearch whole, cut;
    whole.whole = true;
    const std::string want = taken(deep, eight, whole);
    require(taken(deep, eight, cut) == want, "the shorter split search took another plan of 80 layers over eight devices");
    require(cut.priced * 20 < whole.priced, ("the split search over eight devices priced " + std::to_string(cut.priced) + " runs, and " + std::to_string(whole.priced) + " whole").c_str());
    // Eight layers whose heaviest pairs lie apart: four devices at two layers each are as good as five, so the set of four must not be left out, and its runs of three layers and more must be.
    infer::Footprint pairs = model(8, 0);
    const size_t halves[] = {1, 1, 2, 6, 6, 2, 1, 1};
    for (size_t l = 0; l < 8; ++l) pairs.layers[l][0].bytes = halves[l] * MiB / 2;
    eight.resize(5);
    infer::SplitSearch every, some;
    every.whole = true;
    const std::string even = taken(pairs, eight, every), kept = taken(pairs, eight, some);
    require(even.rfind("2/2/2/2/0 ", 0) == 0, ("four devices are not as good as five for eight layers in pairs: " + even).c_str());
    require(kept == even, ("the shorter split search took another plan of eight layers in pairs: " + kept + ", against " + even).c_str());
    require(some.priced * 4 < every.priced, ("the split search over five devices priced " + std::to_string(some.priced) + " runs, and " + std::to_string(every.priced) + " whole").c_str());
    ++checked;
}

// Where devices keep a cache's values in one buffer of their own (DeviceBudget::value_room), a run's bytes are no sum over its layers: the shorter search must still take the whole one's plan, and no split tried one by one may be fitter.
void split_search_values_apart() {
    const size_t MiB = size_t(1) << 20;
    std::mt19937 draw(20261229);
    size_t placed = 0, refused = 0, fewer = 0, moved = 0;
    for (size_t n = 2; n <= 4; ++n)
        for (int c = 0; c < 40; ++c) {
            const size_t layers = 5 + draw() % 4;
            infer::Footprint fp;
            size_t bytes = 0;
            for (size_t l = 0; l < layers; ++l) {
                const size_t weight = MiB / 2 + draw() % 4 * MiB / 4, plane = draw() % 5 * MiB / 4 + (draw() % 2 ? MiB / 16 : 0);
                fp.layers.push_back({infer::Matrix{0, 1, 1, weight, true}});
                fp.cache.push_back(2 * plane);
                fp.cache_buffers.push_back({plane, plane});
                fp.cache_values.push_back(plane);
                bytes += weight + 2 * plane;
            }
            const bool experts = c % 4 == 3;
            if (experts)
                for (size_t l = 0; l < layers; ++l) fp.off_card.push_back(char(l < layers / 2));
            std::vector<infer::DeviceBudget> devices(n);
            const size_t share = bytes * std::array<size_t, 5>{8, 11, 13, 16, 30}[draw() % 5] / 10 / n;
            for (size_t d = 0; d < n; ++d) {
                devices[d].name = "d" + std::to_string(d);
                devices[d].bytes = MiB + share * (2 + draw() % 3) / 3;
                devices[d].allocated = [=](size_t b) { return (b + MiB - 1) / MiB * MiB; };
                devices[d].value_room = d || c % 2 ? MiB / 8 : 0;
            }
            // The layers a device of the split that `shares` or the search gives, none where nothing fits.
            const auto plan = [&](const std::vector<infer::DeviceBudget>& on, const std::vector<int>& shares, infer::SplitSearch* how) {
                std::vector<int> counts;
                try {
                    const infer::LayerSplit s = infer::split_layers(fp, on, 2, shares, std::nullopt, 1, std::nullopt, 0, 1, true, how);
                    for (const auto& st : s.stages) counts.push_back(st.count);
                } catch (const std::runtime_error&) {
                }
                return counts;
            };
            const auto text = [](const std::vector<int>& counts) {
                std::string t = counts.empty() ? "none" : "";
                for (int k : counts) t += std::to_string(k) + " ";
                return t;
            };
            infer::SplitSearch whole, cut;
            whole.whole = true;
            const std::vector<int> want = plan(devices, {}, &whole), got = plan(devices, {}, &cut);
            const std::string where = std::to_string(n) + " devices, case " + std::to_string(c) + ": ";
            require(got == want && cut.priced <= whole.priced, ("values apart: the shorter split search took another plan over " + where + text(got) + ", against " + text(want)).c_str());
            fewer += cut.priced < whole.priced;
            std::vector<infer::DeviceBudget> beside = devices;
            for (auto& d : beside) d.value_room = 0;
            moved += plan(beside, {}, nullptr) != got;
            ++(got.empty() ? refused : placed);
            if (experts) continue;
            // Every split by its shares, which the search does not choose: the fewest layers on the busiest device among those that fit.
            int least = 0;
            std::vector<int> shares(n, 0);
            const std::function<void(size_t, int)> each = [&](size_t d, int left) {
                if (d + 1 == n) {
                    shares[d] = left;
                    if (const std::vector<int> fits = plan(devices, shares, nullptr); !fits.empty()) {
                        const int busiest = *std::max_element(fits.begin(), fits.end());
                        least = least ? std::min(least, busiest) : busiest;
                    }
                    return;
                }
                for (int k = 0; k <= left; ++k) shares[d] = k, each(d + 1, left - k);
            };
            each(0, int(layers));
            require((got.empty() ? 0 : *std::max_element(got.begin(), got.end())) == least,
                    ("values apart: the split search is not the best of every split over " + where + text(got) + ", against " + std::to_string(least) + " layers on the busiest").c_str());
        }
    require(placed > 40 && refused > 5 && fewer > 20 && moved > 3, ("values apart: the split search's table is one-sided: " + std::to_string(placed) + " placed, " + std::to_string(refused) + " refused, " +
                                                                    std::to_string(fewer) + " shortened, " + std::to_string(moved) + " moved by the shared buffer").c_str());
    ++checked;
}

void kv_auto_fitted() {
    const auto weights = fixture();
    // The automatic budget (PlacementRequest::kv_auto): every whole block the device's free memory holds, past the context of 256, the blocks an explicit budget past it is cut to.
    // The model has no embedded drafter, so nothing is reserved for one; a device of unknown free memory keeps the context.
    const auto automatic = [&](size_t room, bool unknown) {
        auto device = std::make_shared<SizedDevice>();
        device->room = room;
        device->unknown = unknown;
        device->set_threads(1);
        infer::PlacementRequest request;
        request.names = {"device"};
        request.kv_auto = true;
        return infer::place_model(infer::gguf_weights(weights), {device}, request, infer::ModelOptions{}).model->kv_tokens_total();
    };
    const size_t cut = place_sized(8 << 20, size_t(1) << 20, weights)->kv_tokens_total(), filled = automatic(8 << 20, false);
    require(filled == cut && filled > 256, ("the automatic budget on 8 MiB took " + std::to_string(filled) + " tokens, against the " + std::to_string(cut) + " an explicit budget past the device is cut to").c_str());
    require(automatic(8 << 20, true) == 256, "the automatic budget on a device of unknown free memory was not the model's context");
    {
        // The CPU's free memory is the host's (Backend::memory_is_host), shared with the host tier and the rest of the host, so on the CPU, and on a split with a CPU stage, the automatic budget keeps the context and says why.
        auto cpu = std::make_shared<backend::CpuBackend>();
        cpu->set_threads(1);
        infer::PlacementRequest request;
        request.names = {"cpu"};
        request.kv_auto = true;
        const infer::PlacedModel on_cpu = infer::place_model(infer::gguf_weights(weights), {cpu}, request, infer::ModelOptions{});
        require(on_cpu.model->kv_tokens_total() == 256 && on_cpu.kv_kept_context.find("the host's") != std::string::npos,
                "the automatic budget on the CPU took the host's memory past the model's context, or did not say why it kept the context");
        // Over a split the stage whose free memory is the host's is a device reporting a steady figure, as the CPU's host memory, which moves between reads, would keep the split's level reading waiting.
        struct HostLike : SizedDevice {
            bool memory_is_host() const override { return true; }
        };
        auto device = std::make_shared<SizedDevice>();
        device->room = 8 << 20;
        device->set_threads(1);
        auto other = std::make_shared<HostLike>();
        other->room = 8 << 20;
        other->set_threads(1);
        infer::PlacementRequest split = request;
        split.names = {"device", "host"};
        split.shares = {1, 1};
        const infer::PlacedModel beside = infer::place_model(infer::gguf_weights(weights), {device, other}, split, infer::ModelOptions{});
        require(beside.model->kv_tokens_total() == 256 && !beside.kv_kept_context.empty(), "the automatic budget over a device and a CPU stage did not keep the model's context");
        const infer::PlacedModel unknown = [&] {
            auto d = std::make_shared<SizedDevice>();
            d->unknown = true;
            d->set_threads(1);
            return infer::place_model(infer::gguf_weights(weights), {d}, request, infer::ModelOptions{});
        }();
        require(unknown.kv_kept_context.find("no free memory") != std::string::npos, "the automatic budget on a device of unknown memory did not say why it kept the context");
    }
    // Its search bound: the context where the memory is unknown, a token costs no KV bytes (states alone) or the memory holds less, else the whole blocks the memory holds.
    // At the edge of a size_t it is never a number whose product with a token's bytes passes the free memory, nor more blocks than an int32 block id names.
    require(infer::kv_search_bound(256, std::nullopt, 100, 128) == 256 && infer::kv_search_bound(256, size_t(1) << 20, 0, 128) == 256 &&
                infer::kv_search_bound(256, 1000, 100, 128) == 256 && infer::kv_search_bound(256, size_t(1) << 20, 64, 128) == 16384,
            "the automatic budget's search bound was not the context or the whole blocks the memory holds");
    const size_t per = SIZE_MAX / (size_t(1) << 30), edge = infer::kv_search_bound(256, SIZE_MAX, per, 128);
    require(edge % 128 == 0 && edge <= SIZE_MAX / per && edge + 128 > SIZE_MAX / per, "the search bound at the edge of a size_t was not the most whole blocks whose bytes it states");
    require(infer::kv_search_bound(256, SIZE_MAX, 1, 128) == size_t(std::numeric_limits<int32_t>::max()) * 128, "the search bound passed the blocks an int32 block id names");
    checked += 3;
}

// Where the system states a commit room, which every card's memory is charged to (Windows, issue 2956), an automatic budget grows only inside it, never below the model's context, and a budget the user gave stays with a note.
void kv_auto_commit() {
    const auto weights = fixture();
    const auto planned = [&](size_t cards, bool automatic, infer::CommitRoom commit) {
        infer::PlacementRequest request;
        std::vector<backend::BackendPtr> devices;
        for (size_t d = 0; d < cards; ++d) {
            auto device = std::make_shared<SizedDevice>();
            device->room = size_t(8) << 20;
            device->copying = true;
            device->set_threads(1);
            devices.push_back(device);
            request.names.push_back("device" + std::to_string(d));
        }
        request.kv_auto = automatic;
        infer::ModelOptions options;
        if (!automatic) options.kv_tokens = 512;
        return infer::plan_placement(infer::gguf_weights(weights), devices, request, options, {}, false, size_t(1) << 30, commit);
    };
    for (const size_t cards : {size_t(1), size_t(2)}) {
        const std::string on = " on " + std::to_string(cards) + " devices";
        const auto free = planned(cards, true, {std::nullopt}), wide = planned(cards, true, {size_t(1) << 30});
        const size_t whole = free.options.kv_tokens;
        require(whole > 1024 && wide.options.kv_tokens == whole && free.commit_note.empty() && wide.commit_note.empty(), ("a commit room that holds every device changed the automatic budget" + on).c_str());
        // Half of what the devices hold: the budget is cut to it, and a wider room gives more.
        const size_t room = cards * (size_t(4) << 20);
        const auto half = planned(cards, true, {room}), more = planned(cards, true, {room + room / 4});
        const size_t per_token = infer::kv_bytes_per_position(half.architecture, half.options) * half.architecture.layers.size();
        require(half.options.kv_tokens > 256 && half.options.kv_tokens < whole && half.options.kv_tokens * per_token <= room && more.options.kv_tokens > half.options.kv_tokens &&
                    half.commit_note.find("stays at " + std::to_string(half.options.kv_tokens) + " tokens") != std::string::npos,
                ("an automatic budget passed the commit the system has left, or did not say it kept to it" + on + ": " + std::to_string(half.options.kv_tokens) + " tokens of " + std::to_string(whole) + ", " + half.commit_note).c_str());
        // A room that holds nothing refuses nothing: the model's context stays, and a given budget is not cut; both say that the page file has to grow.
        const auto none = planned(cards, true, {size_t(1)}), given = planned(cards, false, {size_t(1)});
        require(none.options.kv_tokens == 256 && none.commit_note.find("page file") != std::string::npos, ("an automatic budget did not keep the model's context where the system can commit nothing" + on).c_str());
        require(given.options.kv_tokens == 512 && given.commit_note.find("page file") != std::string::npos, ("a KV budget the user gave was cut for the commit room" + on).c_str());
        // A system that grows its page file when asked gives the whole budget and says so, and one that grows it by a part gives a budget between.
        size_t asked = 0;
        const auto grown = planned(cards, true, {room, [&](size_t bytes) { return asked = bytes; }});
        require(asked > room && grown.options.kv_tokens == whole && grown.commit_note.find("grows its page file") != std::string::npos && grown.commit_devices > room && grown.commit_devices <= asked,
                ("a page file that grows did not give the whole automatic budget" + on + ": " + std::to_string(grown.options.kv_tokens) + " tokens of " + std::to_string(whole) + ", " + grown.commit_note).c_str());
        const auto part = planned(cards, true, {room, [&](size_t) { return room + room / 4; }});
        require(part.options.kv_tokens == more.options.kv_tokens && part.commit_note.find("stays at") != std::string::npos, ("a page file that grows by a part did not give the budget of that room" + on).c_str());
        checked += 5;
    }
}

// The expert slots that fill a device beside a given KV budget count in the commit the load asks for and holds (issue 3718), and a room short of them changes no slot and is told.
void slots_commit() {
    const size_t layers = 4, experts = 64, stack = experts * (size_t(32) << 10), expert = 3 * stack / experts, card = size_t(20) << 20;
    gguf::GGUFModel file = tiny_qwen_moe((int)layers, size_t(1) << 17, true);
    set_experts(file, experts);
    infer::ModelWeights weights = infer::gguf_weights(file);
    for (infer::TensorView& t : weights.tensors)
        if (t.name.find("_exps") != std::string::npos) t.bytes = stack;
    struct CacheDevice : SizedDevice {
        bool caches_experts() override { return true; }
    };
    const auto planned = [&](size_t cache, infer::CommitRoom commit, size_t host = 0, size_t cards = 1, size_t width = 1) {
        std::vector<backend::BackendPtr> on;
        infer::PlacementRequest request;
        for (size_t i = 0; i < cards; ++i) {
            auto device = std::make_shared<CacheDevice>();
            device->room = card;
            device->copying = true;
            device->set_threads(1);
            on.push_back(device);
            request.names.push_back("device " + std::to_string(i));
        }
        request.ubatch = 2;
        request.cpu_moe = -1;
        request.expert_cache = cache;
        request.width = width;
        request.slots = 2;
        request.decode_rows = 4;
        request.host_budget = host;
        infer::ModelOptions options;
        options.kv_tokens = 4096;
        return infer::plan_placement(weights, on, request, options, {}, true, size_t(1) << 40, commit);
    };
    const auto slots = [](const infer::PlannedModel& p) { return std::accumulate(p.placement.expert_slots.begin(), p.placement.expert_slots.end(), size_t(0)); };
    const auto free = planned(SIZE_MAX, {size_t(1) << 40});
    const std::string what = ": " + std::to_string(free.commit_devices) + " bytes for " + std::to_string(slots(free)) + " slots of " + std::to_string(expert);
    require(slots(free) > 8 * layers && free.commit_note.empty(), ("the slots fixture does not fill its device" + what).c_str());
    require(free.commit_devices >= core::device_commit(slots(free) * expert), ("the commit of the devices leaves out the expert slots that fill them" + what).c_str());
    require(free.commit_devices <= core::device_commit(card), ("the commit of the devices is more than they hold" + what).c_str());
    // Over two devices the slots are tried before they are placed, and only the placed ones count.
    const auto two = planned(SIZE_MAX, {size_t(1) << 40}, 0, 2);
    require(slots(two) > slots(free) && two.commit_devices >= core::device_commit(slots(two) * expert) && two.commit_devices <= core::device_commit(2 * card),
            ("the commit of two devices is not that of the slots placed on them: " + std::to_string(two.commit_devices) + " bytes for " + std::to_string(slots(two)) + " slots of " + std::to_string(expert)).c_str());
    // Each member of a tensor group holds its part of every slot, so a group's further slots take their experts' whole bytes.
    // Both counts leave experts without a slot, so both loads hold the same rows, and the slots alone tell them apart.
    const auto group = planned(SIZE_MAX, {size_t(1) << 40}, 0, 2, 2), few = planned(8 * layers * expert, {size_t(1) << 40}, 0, 2, 2), many = planned(32 * layers * expert, {size_t(1) << 40}, 0, 2, 2);
    require(slots(few) == 8 * layers && slots(many) == 32 * layers && few.placement.held_rows && few.placement.held_kept == many.placement.held_kept && few.placement.join_rows == many.placement.join_rows &&
                few.placement.guess_room == many.placement.guess_room,
            ("the group fixture's two loads differ in more than their slots: " + std::to_string(slots(few)) + " and " + std::to_string(slots(many)) + " slots, " + std::to_string(few.placement.held_kept) + " and " +
             std::to_string(many.placement.held_kept) + " bytes for held rows, " + std::to_string(few.placement.join_rows) + " and " + std::to_string(many.placement.join_rows) + " rows beside them").c_str());
    const size_t more = slots(many) - slots(few), held = many.commit_devices > few.commit_devices ? many.commit_devices - few.commit_devices : 0;
    require(held >= more * expert, ("the commit of a tensor group leaves out a member's part of its slots: " + std::to_string(held) + " bytes more for " + std::to_string(more) + " more slots of " + std::to_string(expert)).c_str());
    require(slots(group) > slots(many) && group.commit_devices <= core::device_commit(2 * card),
            ("the commit of a tensor group is more than its devices hold: " + std::to_string(group.commit_devices) + " bytes for " + std::to_string(slots(group)) + " slots").c_str());
    // The room a load of one slot a layer asks for holds that load, and is short for the slots that fill the device.
    size_t asked = 0;
    const auto grows = [&](size_t bytes) { return asked = bytes; };
    planned(layers * expert, {size_t(1), grows});
    const size_t room = asked;
    const auto one = planned(layers * expert, {room}), tight = planned(SIZE_MAX, {room});
    require(slots(one) == layers && one.commit_note.empty(), ("a room that holds the load was called short: " + one.commit_note).c_str());
    require(slots(tight) == slots(free) && tight.options.kv_tokens == 4096 && tight.commit_note.find("a start can fail") != std::string::npos,
            ("a room short of the slots changed the load or was not told" + what + ", now " + std::to_string(slots(tight)) + ", " + tight.commit_note).c_str());
    const auto grown = planned(SIZE_MAX, {room, grows});
    require(slots(grown) == slots(free) && asked >= core::commit_for(grown.commit_devices) && grown.commit_note.find("grows its page file") != std::string::npos,
            ("the system was not asked for the slots' commit" + what + ", asked " + std::to_string(asked) + ", " + grown.commit_note).c_str());
    // A room that is not granted holds the split's share alone, as without the slots, so what the hold is cut to leaves the host its part.
    const size_t split = planned(layers * expert, {size_t(1)}).commit_devices, host = size_t(8) << 20;
    require(split && tight.commit_devices == split,
            ("a refused ask left the slots in the devices' share: " + std::to_string(tight.commit_devices) + " bytes, " + std::to_string(split) + " for the split").c_str());
    size_t first = 0, asks = 0;
    planned(layers * expert, {size_t(1), [&](size_t bytes) { return first = first ? first : bytes; }}, host);
    const auto beside = planned(SIZE_MAX, {first, [&](size_t) { return ++asks, first; }}, host);
    require(first >= core::commit_for(beside.commit_devices) + host,
            ("a refused ask left the host less than its part: " + std::to_string(first) + " bytes of room, " + std::to_string(core::commit_for(beside.commit_devices)) + " held for the devices, " +
             std::to_string(host) + " for the host").c_str());
    require(asks && slots(beside) == slots(free) && beside.commit_note.find("a start can fail") != std::string::npos, ("a refused ask changed the slots or was not told: " + beside.commit_note).c_str());
    checked += 10;
}

// After the fit the hold is the devices' share, so the loader's own host bytes find the room the fit counted for them; only Windows holds any.
void kv_commit_host_part() {
    infer::PlannedModel planned;
    planned.commit_devices = size_t(16) << 20;
    core::CommitHold& hold = core::commit_hold();
    const size_t held = hold.hold(size_t(64) << 20), share = infer::keep_device_commit(planned);
    require(share == core::commit_for(planned.commit_devices), "the devices' share of the commit lacks its margin");
    require(held ? hold.held() >= share - (size_t(64) << 10) && hold.held() <= share : !hold.held(), "the hold kept the host's part of the commit after the fit");
    planned.commit_devices = 0;
    infer::keep_device_commit(planned);
    require(!hold.held(), "a split without device memory kept a commit hold");
    checked += 3;
}

// A device that reads its weights in place, the CPU, takes its cache from the host's memory and nothing from the hold, so the fit asks for its bytes and the devices' share leaves them out.
void kv_commit_in_place() {
    const auto weights = fixture();
    const auto planned = [&](std::vector<bool> copies, size_t& asked) {
        infer::PlacementRequest request;
        std::vector<backend::BackendPtr> devices;
        for (const bool copying : copies) {
            auto device = std::make_shared<SizedDevice>();
            device->room = size_t(8) << 20;
            device->copying = copying;
            device->set_threads(1);
            devices.push_back(device);
            request.names.push_back("device" + std::to_string(devices.size()));
        }
        if (copies.size() > 1) request.shares.assign(copies.size(), 1);
        infer::ModelOptions options;
        options.kv_tokens = 512;
        const infer::CommitRoom room{size_t(1), [&asked](size_t bytes) { return asked = bytes; }};
        return infer::plan_placement(infer::gguf_weights(weights), devices, request, options, {}, false, size_t(1) << 30, room).commit_devices;
    };
    size_t alone = 0, beside = 0, both = 0;
    const size_t host = planned({false}, alone), mixed = planned({false, true}, beside), cards = planned({true, true}, both);
    const std::string what = ": " + std::to_string(host) + " of " + std::to_string(alone) + " bytes asked alone, " + std::to_string(mixed) + " of " + std::to_string(beside) + " beside a card, " +
                             std::to_string(cards) + " of " + std::to_string(both) + " on two cards";
    require(alone && !host, ("the devices' share of the commit counts a cache in the host's memory" + what).c_str());
    require(beside > mixed && mixed && mixed < cards, ("the devices' share of the commit beside the CPU is not the card's" + what).c_str());
    checked += 2;
}

// What a build asks of the system's commit once the fit has asked (build_fitted): nothing where a refused hold covers the devices.
// The host's part is small there, so the devices' share with its margin passes the hold.
void kv_commit_kept() {
    // A system that grants what it has left and refuses more, held as core::CommitHold holds it.
    struct System {
        size_t left, held = 0;
        std::vector<size_t> asks = {};
        infer::CommitRoom room() {
            return {left + held, [this](size_t bytes) {
                asks.push_back(bytes);
                if (bytes <= held) return held;
                const size_t all = left + held;
                held = bytes <= all ? bytes : core::commit_usable(all);
                left = all - held;
                return std::max(all, held);
            }};
        }
    };
    const auto weights = fixture();
    for (const bool automatic : {true, false}) {
        auto device = std::make_shared<SizedDevice>();
        device->room = size_t(8) << 20;
        device->copying = true;
        device->set_threads(1);
        infer::PlacementRequest request;
        request.names = {"device"};
        request.kv_auto = automatic;
        infer::ModelOptions options;
        if (!automatic) options.kv_tokens = 512;
        const size_t whole = automatic ? size_t(4) << 20 : size_t(64) << 10;
        System system{whole};
        auto planned = infer::plan_placement(infer::gguf_weights(weights), {device}, request, options, {}, false, size_t(1) << 30, system.room());
        const size_t asked = system.asks.size(), share = core::commit_for(planned.commit_devices), held = system.held;
        const std::string what = ": " + std::to_string(planned.commit_devices) + " bytes on the device, " + std::to_string(held) + " of " + std::to_string(whole) + " held, asks";
        require(asked && held == core::commit_usable(whole) && (automatic ? planned.commit_devices <= held && share > held : planned.commit_devices > whole),
                ("the refused commit fixture is not the case it stands for" + what + " " + std::to_string(asked)).c_str());
        const infer::PlacedModel placed = infer::build_fitted(infer::gguf_weights(weights), std::move(planned), request, {}, {}, [&] { return system.room(); });
        std::string asks = what;
        for (const size_t a : system.asks) asks += " " + std::to_string(a);
        require(placed.model && system.left >= core::host_reserve(whole), ("a build took the commit that a refused hold left to other programs" + asks).c_str());
        require(automatic ? system.asks.size() == asked : system.asks.size() > asked && system.asks.back() == share, ("a build asked for commit the hold has, or not for a share past the room" + asks).c_str());
        checked += 3;
    }
}

// A media encoder opened beside the model (PlacementRequest::encoder, docs/VISION.md, section 3) is charged on the embedding's device before the KV is sized.
// A budget past the device, explicit or automatic, is cut to what a device smaller by the encoder's weights, buffers and priced scratch holds, and the device makes that scratch with the model's.
void encoder_charged() {
    const auto weights = fixture();
    // A copying device that keeps nothing free beside its fit, so the fit's terms alone tell the two devices apart, and that prices a pass at 64 bytes a row.
    struct Priced : SizedDevice {
        mutable std::mutex m;
        size_t reserved_rows = 0;
        size_t memory_kept(size_t) const override { return 0; }
        size_t scratch_bytes(const backend::PassWidths& w) const override { return w.rows * 64; }
        void reserve_scratch(const backend::PassWidths& w) override {
            std::lock_guard<std::mutex> lock(m);
            reserved_rows = std::max(reserved_rows, w.rows);
        }
    };
    infer::EncoderMemory encoder;
    encoder.weights.push_back(infer::Matrix{quant::GGML_TYPE_F32, 256, 1024, size_t(1) << 20, true});
    encoder.weights.push_back(infer::Matrix{quant::GGML_TYPE_F32, 256, 1, 1024, false});
    encoder.buffers = {size_t(1) << 20, size_t(512) << 10};
    backend::PassWidths products, attention;
    products.rows = 4096;
    attention.rows = 1024;
    encoder.widths = {products, attention};
    const size_t charged = (size_t(1) << 20) + 1024 + (size_t(1) << 20) + (size_t(512) << 10) + 4096 * 64 + 1024 * 64, room = size_t(8) << 20;
    const auto place = [&](size_t bytes, const infer::EncoderMemory& e, bool automatic, size_t* reserved = nullptr) {
        auto device = std::make_shared<Priced>();
        device->room = bytes;
        device->copying = true;
        device->set_threads(1);
        infer::PlacementRequest request;
        request.names = {"device"};
        request.kv_auto = automatic;
        request.encoder = e;
        infer::ModelOptions options;
        if (!automatic) options.kv_tokens = size_t(1) << 20;
        const size_t tokens = infer::place_model(infer::gguf_weights(weights), {device}, request, options).model->kv_tokens_total();
        if (reserved) *reserved = device->reserved_rows;
        return tokens;
    };
    for (const bool automatic : {false, true}) {
        size_t reserved = 0;
        const size_t without = place(room, {}, automatic), with = place(room, encoder, automatic, &reserved), smaller = place(room - charged, {}, automatic);
        require(with < without && with == smaller,
                ("an encoder beside the model was not charged before the " + std::string(automatic ? "automatic" : "explicit") + " KV budget: " + std::to_string(with) +
                 " tokens with it, " + std::to_string(without) + " without and " + std::to_string(smaller) + " on a device smaller by its bytes").c_str());
        require(reserved == 4096, "the embedding's device did not make the encoder's scratch with the model's");
    }
    checked += 2;
}

// A device that says another process computes on it for its first `busy` readings, every one below 0, and nothing of others where `silent`.
struct UsedDevice : SizedDevice {
    mutable int busy = 0, asked = 0;
    bool silent = false;
    backend::DeviceUse use{1, "llmx pid 4711", size_t(3) << 30};
    std::optional<backend::DeviceUse> other_use() const override {
        if (silent) return std::nullopt;
        ++asked;
        return busy && busy-- ? use : backend::DeviceUse{};
    }
};

// A directory of files that stand for devices, by which processes claim them.
struct ClaimFiles {
    std::filesystem::path root = std::filesystem::temp_directory_path() / ("llmx-claim-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    ClaimFiles() { std::filesystem::create_directories(root); }
    ~ClaimFiles() {
        std::error_code e;
        std::filesystem::remove_all(root, e);
    }
    std::string file(const std::string& name) const {
        std::ofstream(root / name, std::ios::app) << "0x1002\n";
        return (root / name).string();
    }
};

// A start on devices another process computes on: a tensor group is refused before it opens one, once the use lasts, any other list is warned in one line, and a device that cannot tell refuses nothing.
void shared_devices_told() {
    const ClaimFiles files;
    std::vector<std::string> said;
    auto live = core::hold_live_line([&](const std::string& line) { said.push_back(line); });
    size_t opened = 0;
    int asked = 0, run = 0;
    // Devices whose readings before they are opened are the letters of `seen`, '1' in use and the last one for good, and which say as `devices` do after it.
    const auto start = [&](std::vector<std::string> seen, std::vector<std::shared_ptr<UsedDevice>> devices, size_t width) {
        said.clear(), opened = 0, asked = 0, ++run;
        std::vector<backend::ClosedDevice> closed;
        std::vector<std::string> names;
        std::vector<size_t> read(devices.size());
        for (size_t i = 0; i < devices.size(); ++i) {
            names.push_back("rocm:" + std::to_string(i));
            closed.push_back({files.file(std::to_string(run) + "-" + std::to_string(i)), [&, i](bool) {
                                  ++asked;
                                  return seen[i][std::min(read[i]++, seen[i].size() - 1)] == '1' ? devices[i]->use : backend::DeviceUse{};
                              }});
        }
        names.push_back("cpu");
        closed.push_back({});
        try {
            (void)backend::open_devices(closed, names, width, [&](const std::string& name) -> backend::BackendPtr {
                ++opened;
                if (name == "cpu") return backend::make_cpu_backend();
                return devices[(size_t)(name.back() - '0')];
            }, std::chrono::milliseconds(0));
        } catch (const std::runtime_error& e) {
            return std::string(e.what());
        }
        return std::string();
    };
    const auto device = [](int busy = 0, bool silent = false) {
        auto d = std::make_shared<UsedDevice>();
        d->busy = busy, d->silent = silent;
        return d;
    };
    const auto has = [](const std::string& text, const char* part) { return text.find(part) != std::string::npos; };
    const std::string refused = start({"0", "1"}, {device(), device(-1)}, 2);
    require(has(refused, "--tensor-width 2: rocm:1 is shared with another process (llmx pid 4711, 3.00 GiB)") && has(refused, "use --tensor-width 1"),
            "a tensor group beside another process was not refused with the device, the process and the ways out");
    require(!opened, "a tensor group beside another process opened a device before it was refused");
    const int waited = asked;
    require(said.size() == 1 && has(said[0], "note: rocm:1 is shared with another process (llmx pid 4711, 3.00 GiB): waiting up to 10 s"), "a tensor group waited for a process to end without one line that says so");
    // A device free at its first reading and taken while another is waited for.
    require(has(start({"01", "110"}, {device(), device()}, 2), "3.00 GiB), and a tensor group needs") && !opened, "a device's reading from before the wait for another still counted as free");
    require(waited == 2 * (1 + backend::kEndedReads), "a tensor group beside another process did not wait its full time");
    require(start({"1110", "0"}, {device(), device()}, 2).empty() && said.size() == 1 && opened == 3, "a tensor group did not wait for a process that was ending");
    const int looks = asked;
    const std::string in_use(25, '1');
    require(!start({in_use + "0", in_use + "0"}, {device(), device()}, 2).empty() && !opened && asked == 25 + 2 * (1 + backend::kEndedReads - 25), "two devices in use were waited for longer than one");
    // A device taken after the last look at the list, or while the one before it is opened.
    require(has(start({"01", "0"}, {device(), device()}, 2), "rocm:0 is shared with another process") && !opened, "a device taken after the last look at the list was opened");
    require(has(start({"0", "01"}, {device(), device()}, 2), "rocm:1 is shared with another process (llmx pid 4711, 3.00 GiB), which came to it while this start was opening its devices") && opened == 1,
            "a device taken while the one before it was opened was opened too, or the refusal did not say so");
    // Three looks that end at the first device, one over both, and one at each right before its opening.
    require(looks == 7, "a tensor group that waited read its devices more or less often than its looks need");
    // A process the early look did not show, such as one that started at the same moment where neither sees the other's claim.
    auto late = device(-1);
    require(has(start({"0", "0"}, {device(), late}, 2), "rocm:1 is shared with another process (llmx pid 4711, 3.00 GiB), which came to it") && late->asked == 1 && said.empty(), "a tensor group beside a process that came later was not refused at once");
    auto warned = device(-1);
    require(start({"1", "0"}, {warned, device()}, 1).empty() && said.size() == 1 && has(said[0], "warning: rocm:0 is shared with another process (llmx pid 4711, 3.00 GiB)") && warned->asked == 1 && !asked,
            "a layer split beside another process was refused, held up or not warned in one line");
    auto unnamed = device(-1);
    unnamed->use = {2, {}, 0};
    require(start({"0"}, {unnamed}, 1).empty() && said.size() == 1 && has(said[0], "rocm:0 is shared with 2 other processes: "), "processes the system does not name were not counted in the warning");
    require(start({"0", "0"}, {device(0, true), device(0, true)}, 2).empty() && said.size() == 1 && has(said[0], "whether another process uses rocm:0,rocm:1 cannot be told"),
            "a tensor group on devices that cannot tell was refused or not told so");
    require(start({"0"}, {device(0, true)}, 1).empty() && said.empty() && start({"0", "0"}, {device(), device()}, 2).empty() && said.empty(), "a start with nothing to say said something");
    core::hold_live_line(std::move(live));
    ++checked;
}

#if defined(__linux__)
// Claims between processes: a group's keeps every other off, a single device's keeps groups off alone, a process shares its own, and none outlives its process.
void devices_claimed() {
    const ClaimFiles files;
    const auto ms = std::chrono::milliseconds(1);
    std::vector<std::string> said;
    auto live = core::hold_live_line([&](const std::string& line) { said.push_back(line); });
    const std::string one = files.file("one");
    // Another open file holds a lock as another process does.
    const int other = ::open(one.c_str(), O_RDONLY | O_CLOEXEC);
    require(other >= 0 && !::flock(other, LOCK_SH | LOCK_NB), "a lock was not taken");
    require(backend::DeviceClaim::take(one, false) && !backend::DeviceClaim::take(one, true), "beside a claim on a single device another was refused or a group's was given");
    {
        const auto mine = backend::DeviceClaim::take(one, false);
        require(mine && !backend::DeviceClaim::take(one, true) && ::flock(other, LOCK_EX | LOCK_NB), "a claim that could not be made exclusive was lost");
        require(!::flock(other, LOCK_UN) && backend::DeviceClaim::take(one, true) == mine && ::flock(other, LOCK_SH | LOCK_NB), "a process's own claim was not made exclusive");
    }
    require(!::flock(other, LOCK_EX | LOCK_NB) && !backend::DeviceClaim::take(one, false), "a claim outlived its holder, or a group's let another in");
    ::close(other);
    const auto open = [&](const std::string& name, const std::function<std::optional<backend::DeviceUse>(bool)>& use) {
        return backend::open_devices({{name, use}}, {"rocm:0"}, 2, [](const std::string&) -> backend::BackendPtr { return std::make_shared<UsedDevice>(); }, ms);
    };
    const auto free = [](bool) { return backend::DeviceUse{}; };
    // A device whose file cannot be locked, as in a container under Docker's AppArmor profile, still has the driver's list.
    require(open(files.root.string() + "/none", free).size() == 1 && said.empty(), "a group whose device cannot be locked was refused, or was told that nobody can tell though the driver's list shows it free");
    std::string refused;
    try { (void)open(files.root.string() + "/none", [](bool) { return backend::DeviceUse{1, {}, 0}; }); } catch (const std::exception& e) { refused = e.what(); }
    require(refused.find("rocm:0 is shared with another process") != std::string::npos, "a group whose device cannot be locked was let in beside a process on the driver's list");
    said.clear();
    // The device's use is asked for as by one that has opened it from its first opening on, also once that backend is gone.
    std::string asked;
    const auto listed = [&](bool opened) { return asked += opened ? 'o' : 'n', backend::DeviceUse{}; };
    (void)open(files.file("again"), listed);
    (void)open(files.file("again"), listed);
    require(asked == "nnoo", "a process that opens a device again did not say that it had opened it");
    // A backend that was not made does not count as opened: a queue it left refuses a later group in a container, and lets no other process through.
    asked.clear();
    bool failed = false;
    try {
        (void)backend::open_devices({{files.file("broken"), listed}}, {"rocm:0"}, 2, [](const std::string&) -> backend::BackendPtr { throw std::runtime_error("no memory"); }, ms);
    } catch (const std::runtime_error&) {
        failed = true;
    }
    (void)open(files.file("broken"), listed);
    require(failed && asked == "nnnn", "a process whose opening of a device failed said that it had opened it");
    // A single device beside another process's group is refused before it is opened, once the group lasts, and starts where the group ends within the wait or is none.
    const std::string grouped = files.file("grouped");
    const int group = ::open(grouped.c_str(), O_RDONLY | O_CLOEXEC);
    size_t opened = 0;
    const auto beside = [&](int lock, int ends) {
        said.clear(), opened = 0;
        require(group >= 0 && !::flock(group, lock | LOCK_NB), "a lock was not taken");
        const auto use = [&, ends](bool) mutable {
            if (ends && !--ends) (void)::flock(group, LOCK_UN);
            return backend::DeviceUse{1, "llmx pid 4711", size_t(3) << 30};
        };
        try {
            (void)backend::open_devices({{grouped, use}}, {"rocm:0"}, 1, [&](const std::string&) -> backend::BackendPtr { return ++opened, std::make_shared<UsedDevice>(); }, ms);
        } catch (const std::runtime_error& e) {
            return std::string(e.what());
        }
        return std::string();
    };
    require(beside(LOCK_EX, 0) == "rocm:0 is shared with another process (llmx pid 4711, 3.00 GiB), whose tensor group needs the device alone; stop that process or choose another device" && !opened,
            "a single device beside another process's tensor group was opened, or not refused with the device and the way out");
    require(said.size() == 1 && said[0].find("note: rocm:0 is shared with another process (llmx pid 4711, 3.00 GiB): waiting up to 10 s") != std::string::npos, "a single device waited for a group to end without one line that says so");
    require(beside(LOCK_EX, 3).empty() && opened == 1 && said.size() == 1, "a single device did not wait for a group that was ending");
    require(beside(LOCK_SH, 0).empty() && opened == 1 && said.empty(), "two single devices kept each other off");
    ::close(group);
    // Two groups that start at once, each naming the devices in the other's order: one opens both and the other none.
    struct Child {
        pid_t pid = -1;
        int told = -1;
    };
    for (int round = 0; round < 20; ++round) {
        const std::string a = files.file("a" + std::to_string(round)), b = files.file("b" + std::to_string(round));
        int go[2];
        require(!::pipe(go), "no pipe");
        const auto start = [&](std::vector<std::string> claimed) {
            int told[2];
            require(!::pipe(told), "no pipe");
            const pid_t pid = ::fork();
            if (!pid) {
                char out[2] = {'r', '0'}, wait;
                ::close(go[1]);
                (void)!::read(go[0], &wait, 1);
                std::vector<backend::BackendPtr> kept;
                try {
                    const auto none = [](bool) { return backend::DeviceUse{}; };
                    kept = backend::open_devices({{claimed[0], none}, {claimed[1], none}}, {"rocm:0", "rocm:1"}, 2, [&](const std::string&) -> backend::BackendPtr {
                        ++out[1];
                        return std::make_shared<UsedDevice>();
                    }, ms);
                    out[0] = 'o';
                } catch (const std::exception&) {
                }
                (void)!::write(told[1], out, 2);
                ::pause();
                ::_exit(0);
            }
            ::close(told[1]);
            return Child{pid, told[0]};
        };
        const Child children[2] = {start({a, b}), start({b, a})};
        ::close(go[0]), ::close(go[1]);
        std::string answers;
        for (const Child& c : children) {
            char out[2] = {'-', '-'};
            pollfd ready{c.told, POLLIN, 0};
            if (c.pid > 0 && ::poll(&ready, 1, 30000) == 1) (void)!::read(c.told, out, 2);
            answers.append(out, 2);
        }
        const bool held = !backend::DeviceClaim::take(a, true) && !backend::DeviceClaim::take(b, false);
        for (const Child& c : children) {
            if (c.pid > 0) ::kill(c.pid, SIGKILL), ::waitpid(c.pid, nullptr, 0);
            ::close(c.told);
        }
        require(answers == "o2r0" || answers == "r0o2", "of two tensor groups started at once on the same devices not exactly one opened them");
        require(held, "a running group's devices were given to another process");
        require(backend::DeviceClaim::take(a, true) && backend::DeviceClaim::take(b, true), "a killed process left its claim behind");
    }
    core::hold_live_line(std::move(live));
    ++checked;
}
#endif

// The kernel driver's list of processes on a device, from a planted tree: this process and others, named on the host and counted in a container, queues on another device, and no tree.
void kfd_lists_processes() {
    namespace fs = std::filesystem;
    const fs::path root = fs::temp_directory_path() / ("llmx-kfd-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    const auto put = [&](const std::string& path, const std::string& text) {
        fs::create_directories((root / path).parent_path());
        std::ofstream(root / path) << text;
    };
    const auto use = [&](long gpu, long long self) { return backend::kfd_use(gpu, true, self, root.string()); };
    const auto before = [&](long gpu, long long self) { return backend::kfd_use(gpu, false, self, root.string()); };
    require(!use(45663, 100) && !before(45663, 100), "a system without the kernel driver's list said who uses a device");
    put("topology/nodes/0/properties", "cpu_cores_count 32\nlocation_id 0\ndomain 0\n");
    put("topology/nodes/0/gpu_id", "0");
    put("topology/nodes/1/properties", "simd_count 240\nlocation_id 49920\ndomain 0\nunique_id 18446744073709551615\n");
    put("topology/nodes/1/gpu_id", "45663");
    require(backend::kfd_gpu_id(0, 0xc3, 0, 0, root.string()) == 45663 && backend::kfd_gpu_id(0, 0xc6, 0, 0, root.string()) == -1, "a device was not found by its PCI address");
    // The driver writes the numbers without a line end.
    put("proc/100/queues/0/gpuid", "45663");
    put("proc/100/queues/1/gpuid", "777");
    put("proc/100/vram_45663", "4096");
    const auto alone = [&](long gpu, long long self) { const auto u = use(gpu, self); return u && !u->processes && u->names.empty() && !u->bytes; };
    require(alone(45663, 100) && alone(45663, 0) && alone(777, 100), "a process that holds a device alone was told of others");
    fs::create_directories(root / "proc/999999999/queues");
    put("proc/999999999/vram_45663", "1073741824");
    require(alone(45663, 100) && alone(45663, 0), "a process without a queue on the device counts as computing on it");
    put("proc/999999999/queues/0/gpuid", "45663");
    put("proc/999999999/queues/1/gpuid", "45663");
    const auto named = use(45663, 100), counted = use(45663, 0);
    require(named && named->processes == 1 && named->names == "pid 999999999" && named->bytes == size_t(1) << 30, "another process on the device was not named with its memory");
    require(counted && counted->processes == 1 && counted->names.empty() && !counted->bytes, "in a container another process on the device was not counted, or was named");
    require(alone(777, 100) && alone(777, 0), "a process on another device counts as computing on this one");
    require(!use(888, 100) && !use(888, 0), "a list that shows no process on a device the reader holds was taken for a free device");
    require(!use(45663, 101), "a list that does not show the reader was taken for a whole one");
    const auto seen = before(45663, 101), hidden = before(45663, 0), again = before(45663, 100);
    require(seen && seen->processes == 2 && seen->names.find("pid 999999999") != std::string::npos && hidden && hidden->processes == 2 && hidden->names.empty(),
            "a process that has not opened the device took one of the others for itself");
    require(again && again->processes == 1 && before(888, 101) && !before(888, 101)->processes && !before(-1, 101), "the processes seen before a device is opened are not those on it");
    require(!use(-1, 100), "a device the driver does not list was said to be free");
    fs::remove_all(root);
    ++checked;
}

// A load refused for memory names the process that holds the device's.
void shared_memory_named() {
    const auto weights = fixture();
    auto device = std::make_shared<UsedDevice>();
    device->room = 1, device->busy = -1;
    infer::PlacementRequest request;
    request.names = {"rocm:0"};
    std::string refused;
    try {
        infer::place_model(infer::gguf_weights(weights), {device}, request, infer::ModelOptions{});
    } catch (const std::runtime_error& e) {
        refused = e.what();
    }
    require(refused.find("does not fit the devices' free memory") != std::string::npos && refused.find("; rocm:0 is shared with another process (llmx pid 4711, 3.00 GiB)") != std::string::npos,
            "a model refused for memory did not name the process that holds it");
    ++checked;
}

void kv_auto_overstated() {
    // A device whose reading overstates its room by `drop` until the bytes it holds reach its real ceiling, then states that ceiling, as a driver whose budget hides other processes' memory does (docs/src/backends-vulkan.md, memory_available).
    // With `fails` an allocation past the ceiling throws; without, it succeeds and the device is left below its kernels' reserve.
    struct Overstating : SizedDevice {
        size_t drop = 0;
        bool fails = true;
        mutable bool dropped = false;
        std::vector<std::pair<std::weak_ptr<backend::Buffer>, size_t>> live;
        size_t held() const {
            size_t n = 0;
            for (const auto& [buffer, bytes] : live) n += buffer.expired() ? 0 : bytes;
            return n;
        }
        std::optional<size_t> memory_available() const override {
            const size_t ceiling = dropped ? room - drop : room, h = held();
            return ceiling > h ? ceiling - h : 0;
        }
        size_t memory_kept(size_t) const override { return size_t(64) << 10; }
        backend::BufferPtr alloc(size_t bytes, backend::Memory where) override {
            if (held() + bytes > room - drop) {
                dropped = true;
                if (fails) throw std::bad_alloc();
            }
            backend::BufferPtr b = SizedDevice::alloc(bytes, where);
            live.emplace_back(b, bytes);
            return b;
        }
    };
    // Weights of 3 MiB, as many bytes as the reading overstates, so a reading taken while they are still held cuts the budget by twice the overstatement.
    const auto heavy = tiny_qwen_shaped(2, 2 * 128, true, 2, 1, 16384, 16);
    for (const bool fails : {true, false}) {
        auto device = std::make_shared<Overstating>();
        device->room = 16 << 20;
        device->drop = 3 << 20;
        device->fails = fails;
        device->copying = true;
        device->set_threads(1);
        infer::PlacementRequest request;
        request.names = {"device"};
        request.kv_auto = true;
        request.ubatch = 8;
        // The adopt hook gives each weight its own storage and keeps it until `fitted` drops it, as the streamed load modes' records do (inference/load.hpp, planning_adopt).
        std::vector<backend::BufferPtr> uploads;
        const infer::ModelWeights model = infer::gguf_weights(heavy);
        const infer::AdoptWeight adopt = [&](size_t tensor, backend::Backend& b, const infer::shard::Held*) {
            return uploads.emplace_back(b.alloc(model.tensors[tensor].bytes));
        };
        infer::PlacedModel placed;
        try {
            placed = infer::place_model(model, {device}, request, infer::ModelOptions{}, adopt, [&] { uploads.clear(); });
        } catch (const std::bad_alloc&) {
            require(false, "an automatic budget over a device whose reading overstated its room failed to build rather than fitting again");
        }
        const size_t tokens = placed.model ? placed.model->kv_tokens_total() : 0, left = device->memory_available().value_or(0);
        require(tokens > 256 && left >= device->memory_kept(left) && left < device->drop,
                ("an automatic budget over a device whose reading overstated its room by 3 MiB took " + std::to_string(tokens) + " tokens and left " +
                 std::to_string(left) + " bytes, not cut to the stated room beside its kernels' reserve and by no more than the overstatement").c_str());
    }
    checked += 2;
    // A cut that leaves fewer tokens than the request's histories take is refused rather than built: one block more than the cut leaves is asked for.
    size_t left_after = 0;
    for (const size_t need : {size_t(0), size_t(1)}) {
        auto device = std::make_shared<Overstating>();
        device->room = 16 << 20;
        device->drop = 3 << 20;
        device->copying = true;
        device->set_threads(1);
        infer::PlacementRequest request;
        request.names = {"device"};
        request.kv_auto = true;
        request.ubatch = 8;
        if (need) {
            request.histories = left_after / 128 + 1;
            request.history_tokens = 128;
        }
        std::vector<backend::BufferPtr> uploads;
        const infer::ModelWeights model = infer::gguf_weights(heavy);
        const infer::AdoptWeight adopt = [&](size_t tensor, backend::Backend& b, const infer::shard::Held*) {
            return uploads.emplace_back(b.alloc(model.tensors[tensor].bytes));
        };
        std::string why;
        try {
            infer::PlacedModel placed = infer::place_model(model, {device}, request, infer::ModelOptions{}, adopt, [&] { uploads.clear(); });
            left_after = placed.model->kv_tokens_total();
            if (need)
                why = "built with " + std::to_string(left_after) + " tokens";
        } catch (const std::runtime_error& e) { why = e.what(); }
        if (need)
            require(why.find("fewer than the " + std::to_string(request.histories * 128) + " the request needs") != std::string::npos,
                    ("a KV budget cut below the request's histories was not refused: " + why).c_str());
    }
    ++checked;
}

// A device that takes each allocation in whole units of `unit` bytes, as hipMalloc takes pages, and `hidden` bytes more at its first of a mebibyte or more, as a runtime maps a heap, and fails one past its room.
// With `priced` it states its rounding to the fit (Backend::allocation_bytes); the hidden bytes it never states.
struct PagedDevice : SizedDevice {
    size_t unit = 1, hidden = 0;
    bool priced = false;
    bool late = false;   // the hidden bytes come at the first host-visible allocation, the logits rows a caller's passes take, rather than at the first mebibyte
    mutable bool started = false;
    std::vector<std::pair<std::weak_ptr<backend::Buffer>, size_t>> live;
    size_t taken(size_t bytes) const { return (bytes + unit - 1) / unit * unit; }
    size_t held() const {
        size_t n = started ? hidden : 0;
        for (const auto& [buffer, bytes] : live) n += buffer.expired() ? 0 : bytes;
        return n;
    }
    std::optional<size_t> memory_available() const override {
        const size_t h = held();
        return room > h ? room - h : 0;
    }
    size_t allocation_bytes(size_t bytes) const override { return priced ? taken(bytes) : bytes; }
    size_t resident_bytes(uint32_t, size_t, size_t, size_t bytes, bool, bool, backend::MatrixReader) const override { return allocation_bytes(bytes); }
    // Room for the CPU's sum scratch, which its first product with an add takes (CpuBackend::matmul_add).
    size_t memory_kept(size_t) const override { return taken(size_t(64) << 10); }
    backend::BufferPtr alloc(size_t bytes, backend::Memory where) override {
        started = started || (late ? where == backend::Memory::host_visible : bytes >= (size_t(1) << 20));
        // Coherent memory is the host's, as on a GPU.
        if (where == backend::Memory::host_coherent) return SizedDevice::alloc(bytes, where);
        if (held() + taken(bytes) > room) throw std::bad_alloc();
        backend::BufferPtr b = SizedDevice::alloc(bytes, where);
        live.emplace_back(b, taken(bytes));
        return b;
    }
};

// The scratch a fit prices for split tile calls holds the parts of every integer tile call of one to three projections within its widths, by the height and split rules the call follows (VulkanBackend::matmul_group_impl).
// On two R9700s Qwen4-35B-A3B's calls of 512 rows by 2048 and 2304 outputs outgrew it in the first pass (issue 2406).
void split_parts_priced() {
    enum { block16, block8, matrix, mxfp4 };
    const char* const kinds[] = {"16-bit", "8-bit", "matrix", "MXFP4"};
    std::string first;
    size_t outgrown = 0, calls = 0;
    for (const char* name : {"R9700", "an untuned device"})
        for (const int kind : {block16, block8, matrix, mxfp4})
            for (const size_t projections : {1, 3}) {
                backend::DeviceCaps caps;
                caps.device = name, caps.driver = "AMD proprietary", caps.compute_units = 64, caps.subgroup_size = 64, caps.integer_dot = true, caps.matrix_f16 = true;
                const backend::DeviceProfile p = backend::profile_for(caps);
                if (kind == matrix && !p.prefer_matrix) continue;
                for (const size_t rows : {64, 256, 512, 2048})
                    for (const size_t nin : {1024, 2048, 4096, 8192})
                        for (size_t nout = 64; nout <= 8192; nout += 64) {
                            // The matrix tile takes 128 columns a workgroup and has no 32-row height.
                            const size_t tiles = backend::split_tiles_of(rows), columns = kind == matrix ? (tiles + 1) / 2 : tiles, blocks = nin / 32;
                            size_t height = backend::tile_rows_for(caps, p, 32, 64, 128, nout, columns, nin, kind == block8 ? p.qtile_tall_from_8bit : p.qtile_tall_from, kind == block8);
                            if (kind == matrix) height = std::max<size_t>(height, 64);
                            // Three projections as a query takes half of the outputs and a key and a value a quarter each.
                            const size_t half = projections == 3 ? nout / 2 : nout, quarter = (nout - half) / 2;
                            const size_t workgroups = (half + height - 1) / height + 2 * ((quarter + height - 1) / height);
                            const size_t taken = backend::split_blocks(p, caps, workgroups * columns, blocks), parts = (blocks + taken - 1) / taken;
                            ++calls;
                            const size_t bytes = parts > 1 ? parts * rows * nout * (kind == mxfp4 ? sizeof(double) : sizeof(float)) : 0;
                            const size_t priced = backend::split_scratch_bytes(p, caps, rows, nin, nout, kind == mxfp4);
                            if (bytes <= priced) continue;
                            if (!outgrown++)
                                first = std::string(name) + ", " + kinds[kind] + " tile, " + std::to_string(projections) + " projections, " + std::to_string(rows) + " rows of " + std::to_string(nin) + " by " +
                                        std::to_string(nout) + " outputs keep " + std::to_string(bytes) + " bytes of parts, " + std::to_string(priced) + " priced";
                        }
            }
    require(!outgrown, (std::to_string(outgrown) + " of " + std::to_string(calls) + " split tile calls outgrow the scratch the fit prices for them, the first: " + first).c_str());
    ++checked;
}

// A fit tells its devices of MXFP4 products wherever the model holds one, in a layer, a drafter, an extra head's matrices or the head, and of no other matrix (PassWidths::mxfp4).
void mxfp4_widths() {
    const auto widths = [](uint32_t type, bool product, int place) {
        infer::Footprint fp;
        const infer::Matrix m{type, 64, 64, 4096, product};
        if (place == 0) fp.layers = {{m}};
        if (place == 1) fp.drafter_stages = {{m}};
        if (place == 2) fp.drafter = {m};
        if (place == 3) fp.head_aux = {m};
        if (place == 4) fp.output = m;
        return infer::pass_widths(fp, 64, 1, true, 0).mxfp4;
    };
    for (int place = 0; place < 5; ++place) {
        require(widths(quant::GGML_TYPE_MXFP4, true, place), "a fit does not price an MXFP4 product's parts at 8 bytes");
        require(!widths(quant::GGML_TYPE_Q8_0, true, place), "a fit prices a Q8_0 product's parts as an MXFP4 one's");
        require(!widths(quant::GGML_TYPE_MXFP4, false, place), "a fit takes an MXFP4 table for a product");
    }
    ++checked;
}

// A budget the fit cut to the device's memory runs its first prompt pass from the arena made with the model, rather than failing on memory the fit gave the KV cache.
// A device that states how it rounds its buffers is fitted right at the first build, and one whose runtime takes memory it never states is built again with fewer KV tokens (build_fitted).
void fit_cut_first_pass() {
    // Wide feed-forward rows give the 64-row arena megabytes, and a context of 2^20 tokens asks for more KV than the device holds, so the fit cuts the budget.
    const auto wide = tiny_qwen_shaped(2, uint64_t(1) << 20, true, 2, 1, 16384, 16);
    for (const bool priced : {false, true}) {
        auto device = std::make_shared<PagedDevice>();
        device->room = 24 << 20;
        if (priced) device->unit = 256 << 10;
        else device->hidden = 3 << 20;
        device->priced = priced;
        device->copying = true;
        device->set_threads(1);
        infer::PlacementRequest request;
        request.names = {"device"};
        request.ubatch = 64;
        std::vector<backend::BufferPtr> uploads;
        const infer::ModelWeights model = infer::gguf_weights(wide);
        const infer::AdoptWeight adopt = [&](size_t tensor, backend::Backend& b, const infer::shard::Held*) {
            return uploads.emplace_back(b.alloc(model.tensors[tensor].bytes));
        };
        std::string failed;
        size_t tokens = 0, builds = 0, prompt = 0;
        try {
            infer::PlacedModel placed = infer::place_model(model, {device}, request, infer::ModelOptions{}, adopt, [&] { uploads.clear(); ++builds; });
            tokens = placed.model->kv_tokens_total();
            const size_t before = device->held();
            std::vector<uint32_t> ids(64);
            for (size_t i = 0; i < ids.size(); ++i) ids[i] = uint32_t(i % 16);
            placed.model->prefill(ids);
            prompt = device->held() - before;
        } catch (const std::bad_alloc&) {
            failed = "out of memory";
        } catch (const std::runtime_error& e) {
            failed = e.what();
        }
        const std::string what = priced ? "a device that states its pages" : "a device whose runtime takes 3 MiB unstated";
        require(failed.empty() && tokens && tokens < (size_t(1) << 20) && builds == (priced ? 1u : 2u) && prompt <= device->memory_kept(0),
                ("a budget the fit cut to " + what + " (" + std::to_string(tokens) + " tokens, " + std::to_string(builds) + " builds, " + std::to_string(prompt) +
                 " bytes taken by the first pass) did not run its first 64-row prompt pass from the arena made with the model: " + failed).c_str());
        ++checked;
    }
}

// A device that fails any one allocation past `limit` bytes however much room it has, as RADV fails a buffer past its largest allocation, and records the largest it made.
// With `stated` it states the limit (Backend::allocation_limit), as Vulkan states maxMemoryAllocationSize.
struct LimitedDevice : SizedDevice {
    size_t limit = SIZE_MAX;
    bool stated = false;
    size_t largest = 0;
    std::optional<size_t> allocation_limit() const override { return stated ? std::optional<size_t>(limit) : std::nullopt; }
    backend::BufferPtr alloc(size_t bytes, backend::Memory where) override {
        if (bytes > limit) throw std::bad_alloc();
        largest = std::max(largest, bytes);
        return SizedDevice::alloc(bytes, where);
    }
};

// A budget nobody gave that fits whole by the device's reading is cut once the device refuses an allocation of the build, with one note a rebuild.
// One given by number is cut to the same tokens, as the fit cuts it where the reading shows what the device holds; where host memory was refused every budget fails.
void kv_default_refused() {
    struct Refusal final : backend::AllocationRefused {
        explicit Refusal(bool on_device) : AllocationRefused(on_device) {}
        const char* what() const noexcept override { return "the device is full"; }
    };
    enum class Lacks { device, host, unsaid };   // whose memory a refusal names
    // A device that states `hidden` bytes more than it gives until it first refuses an allocation, and whose runtime then takes `unstated` bytes beside whatever it holds.
    struct Refusing : SizedDevice {
        size_t hidden = 0, unstated = 0;
        Lacks lacks{};
        mutable bool refused = false;
        std::vector<std::pair<std::weak_ptr<backend::Buffer>, size_t>> live;
        size_t held() const {
            size_t n = 0;
            for (const auto& [buffer, bytes] : live) n += buffer.expired() ? 0 : bytes;
            return n;
        }
        std::optional<size_t> memory_available() const override {
            const size_t most = refused ? room - hidden : room, h = held(), taken = h + (refused && h ? unstated : 0);
            return most > taken ? most - taken : 0;
        }
        backend::BufferPtr alloc(size_t bytes, backend::Memory where) override {
            if (held() + bytes > room - hidden) {
                refused = true;
                if (lacks == Lacks::unsaid) throw std::bad_alloc();
                throw Refusal(lacks == Lacks::device);
            }
            backend::BufferPtr b = SizedDevice::alloc(bytes, where);
            live.emplace_back(b, bytes);
            return b;
        }
    };
    const auto file = tiny_qwen_shaped(2, uint64_t(1) << 18, true, 2, 1, 16384, 16);
    const infer::ModelWeights model = infer::gguf_weights(file);
    size_t builds = 0;
    size_t unstated = 0, kept = 0;
    const auto build = [&](size_t room, size_t hidden, size_t kv_tokens, std::shared_ptr<Refusing>& device, Lacks lacks = Lacks::device, bool automatic = false) {
        builds = 0;
        device = std::make_shared<Refusing>();
        device->room = room, device->hidden = hidden, device->unstated = unstated, device->lacks = lacks, device->copying = true, device->kept = kept;
        device->set_threads(1);
        infer::PlacementRequest request;
        request.names = {"device"};
        request.ubatch = 8;
        request.kv_auto = automatic;
        infer::ModelOptions options;
        options.kv_tokens = kv_tokens;
        return infer::place_model(model, {device}, request, options, [&](size_t tensor, backend::Backend& b, const infer::shard::Held*) { return b.alloc(model.tensors[tensor].bytes); }, [&] { ++builds; });
    };
    std::shared_ptr<Refusing> device;
    size_t whole = 0, held = 0, cache = 0;
    {
        const infer::PlacedModel roomy = build(size_t(64) << 20, 0, 0, device);
        whole = roomy.model->kv_tokens_total(), held = device->held(), cache = roomy.model->kv_allocated_bytes();
    }
    // Room for the whole context with what the fit keeps beside it by the reading, and an eighth of the cache too little in truth.
    const size_t slack = cache / 8 * 7, room = held + slack, hidden = slack + cache / 8;
    size_t tokens = 0;
    std::vector<std::string> notes;
    const auto load_default = [&](size_t asked = 0) {
        tokens = 0;
        notes.clear();
        core::LiveLine live = core::hold_live_line([&](const std::string& line) { if (line.rfind("KV cache: ", 0) == 0) notes.push_back(line); });
        try {
            tokens = build(room, hidden, asked, device).model->kv_tokens_total();
        } catch (const std::bad_alloc&) {
        }
        core::hold_live_line(std::move(live));
    };
    load_default();
    require(tokens, "a default KV budget was not cut after the device refused an allocation of the build");
    require(builds > 1 && notes.size() == builds - 1 && notes[0].find("the device is full") != std::string::npos &&
                notes[0].find(" its " + std::to_string(whole) + " tokens") != std::string::npos && notes.back().find("go to " + std::to_string(tokens) + ":") != std::string::npos,
            ("a load given up " + std::to_string(builds - 1) + " times for a refused allocation wrote " + std::to_string(notes.size()) +
             " notes with the refusal's text and the tokens before and after" + (notes.empty() ? "" : ", the first: " + notes[0])).c_str());
    require(device->refused && tokens && tokens < whole, ("a default KV budget of " + std::to_string(whole) + " tokens over a device that refused an allocation came to " + std::to_string(tokens)).c_str());
    const size_t cut = tokens;
    load_default(whole);
    require(device->refused && tokens == cut && notes.size() == builds - 1,
            ("a KV budget of " + std::to_string(whole) + " tokens given by number over a device that refused an allocation came to " + std::to_string(tokens) + ", not the " + std::to_string(cut) + " of a default one").c_str());
    // The build after the refusal has its allocations but leaves the device below what it keeps free, so its rebuild has no refusal to quote.
    unstated = cache / 8 * 3, kept = cache / 8;
    load_default();
    require(tokens && builds == 3 && notes.size() == 2 && notes[0].find("the device is full") != std::string::npos && notes[1].find(" bytes short, ") != std::string::npos &&
                notes[1].find("go to " + std::to_string(tokens)) != std::string::npos,
            ("a load refused memory once and then short by its reading was built " + std::to_string(builds) + " times with " + std::to_string(notes.size()) +
             " notes, not a second one with the bytes short and the " + std::to_string(tokens) + " tokens left").c_str());
    unstated = 0, kept = 0;
    bool failed = false;
    // A default budget, one given that fits by the reading, an automatic one and one the fit cuts; a refusal that does not say whose memory it lacked still cuts the last two.
    struct { const char* name; size_t kv_tokens; bool automatic; Lacks lacks; } const hosts[] = {
        {"a default", 0, false, Lacks::unsaid}, {"a default", 0, false, Lacks::host}, {"a given", whole, false, Lacks::host}, {"an automatic", 0, true, Lacks::host}, {"a fit-cut", whole * 8, false, Lacks::host}};
    for (const auto& c : hosts) {
        failed = false;
        try {
            build(room, hidden, c.kv_tokens, device, c.lacks, c.automatic);
        } catch (const std::bad_alloc&) {
            failed = true;
        }
        require(failed && device->refused && builds == 1,
                ("a load with " + std::string(c.name) + " KV budget that was refused host memory was built " + std::to_string(builds) + " times rather than failing at once").c_str());
    }
    checked += 9;
}

// An automatic budget over a device whose largest allocation is far below its room: one the device states is fitted to it at the first build, and one it does not state is built again with a strictly smaller budget rather than given up.
// One whose every allocation fails keeps the allocation's own error after its bounded rebuilds.
void kv_auto_allocation_limit() {
    const auto weights = fixture();
    const auto automatic = [&](size_t limit, size_t* largest, bool stated = false) {
        auto device = std::make_shared<LimitedDevice>();
        device->room = 8 << 20;
        device->limit = limit;
        device->stated = stated;
        device->set_threads(1);
        infer::PlacementRequest request;
        request.names = {"device"};
        request.kv_auto = true;
        const size_t tokens = infer::place_model(infer::gguf_weights(weights), {device}, request, infer::ModelOptions{}).model->kv_tokens_total();
        *largest = device->largest;
        return tokens;
    };
    size_t free_largest = 0, limited_largest = 0;
    const size_t filled = automatic(SIZE_MAX, &free_largest);
    std::string why;
    size_t tokens = 0;
    try {
        tokens = automatic(free_largest / 3, &limited_largest);
    } catch (const std::bad_alloc&) { why = "the allocation failed"; } catch (const std::runtime_error& e) { why = e.what(); }
    require(why.empty() && tokens > 0 && tokens < filled && limited_largest <= free_largest / 3,
            ("an automatic budget of " + std::to_string(filled) + " tokens whose largest buffer of " + std::to_string(free_largest) +
             " bytes passes the device's largest allocation was not built again smaller: " + (why.empty() ? std::to_string(tokens) + " tokens" : why)).c_str());
    // Stated, the budget is the most whole blocks whose largest buffer the limit holds, more than the halving of an unstated limit leaves.
    size_t stated_largest = 0;
    const size_t fitted = automatic(free_largest / 3, &stated_largest, true);
    require(fitted > tokens && stated_largest <= free_largest / 3 && fitted <= filled / 3,
            ("an automatic budget over a device stating a largest allocation of " + std::to_string(free_largest / 3) + " bytes took " + std::to_string(fitted) +
             " tokens, not the most of the " + std::to_string(filled) + " it fills unlimited that the limit holds").c_str());
    bool kept = false;
    try {
        automatic(64, &limited_largest);
    } catch (const std::bad_alloc&) { kept = true; } catch (const std::runtime_error&) {}
    require(kept, "a device whose every allocation fails did not keep the allocation's own error");
    checked += 3;
}

// A server's passes reserved after the fit (Model::reserve_passes, as the Scheduler does) on a device whose runtime takes 3 MiB unstated once they are made.
// The fit makes them inside its build, so a short device is built again with fewer KV tokens rather than failing once the model is served (build_fitted).
void fit_cut_server_passes() {
    const auto wide = tiny_qwen_shaped(2, uint64_t(1) << 20, true, 2, 1, 16384, 16);
    auto device = std::make_shared<PagedDevice>();
    device->room = 24 << 20;
    device->hidden = 3 << 20;
    device->late = true;
    device->copying = true;
    device->set_threads(1);
    infer::PlacementRequest request;
    request.names = {"device"};
    request.ubatch = 64;
    request.decode_rows = 16;
    request.slots = 1;
    request.logit_rows = 16;
    std::vector<backend::BufferPtr> uploads;
    const infer::ModelWeights model = infer::gguf_weights(wide);
    const infer::AdoptWeight adopt = [&](size_t tensor, backend::Backend& b, const infer::shard::Held*) {
        return uploads.emplace_back(b.alloc(model.tensors[tensor].bytes));
    };
    std::string failed;
    size_t tokens = 0, builds = 0, left = 0;
    try {
        infer::PlacedModel placed = infer::place_model(model, {device}, request, infer::ModelOptions{}, adopt, [&] { uploads.clear(); ++builds; });
        tokens = placed.model->kv_tokens_total();
        infer::ExecContext ctx;
        placed.model->reserve_passes(ctx, request.slots, infer::fitted_rows(request), request.logit_rows);
        left = device->memory_available().value_or(0);
    } catch (const std::bad_alloc&) {
        failed = "out of memory";
    } catch (const std::runtime_error& e) {
        failed = e.what();
    }
    require(failed.empty() && tokens && tokens < (size_t(1) << 20) && builds == 2 && left >= device->memory_kept(0),
            ("a budget the fit cut beside a server's passes on a device whose runtime takes 3 MiB unstated (" + std::to_string(tokens) + " tokens, " +
             std::to_string(builds) + " builds, " + std::to_string(left) + " bytes left) did not leave the passes their room: " + failed).c_str());
    ++checked;
}

// A history recomputed in the classes that first computed it, over two CPU stages, as a paused request's resume does (docs/SERVER.md, pausing): a 40-token prompt in slices of 16, then 199 greedy tokens as entries of extent 1 of up to 64 rows.
// The synthetic Q8_0 model's decode rows take the 8-bit dots, so the replay, whole and from a fork at the first block, must give the logits one backend gives after the prompt and 199 single decode steps.
void replay_over_stages() {
    const gguf::GGUFModel weights = infer::synthetic_model({2, 64, 128, 4, 2, 16, 64, 11u});
    auto one = std::make_shared<backend::CpuBackend>();
    one->set_threads(1);
    infer::Model single(infer::gguf_weights(weights), one);
    std::vector<backend::BackendPtr> two{std::make_shared<backend::CpuBackend>(), std::make_shared<backend::CpuBackend>()};
    infer::PlacementRequest request;
    request.names = {"cpu", "cpu"};
    request.shares = {1, 1};
    for (auto& b : two) b->set_threads(1);
    infer::PlacedModel placed = infer::place_model(infer::gguf_weights(weights), two, request, infer::ModelOptions{});
    infer::Model& split = *placed.model;
    const size_t prompt = 40, steps = 199, V = single.n_vocab(), bt = one->kv_layout().block_tokens;
    std::vector<uint32_t> ids(prompt);
    for (size_t i = 0; i < prompt; ++i) ids[i] = (uint32_t)((i * 11 + 3) % V);
    std::vector<float> want = single.prefill(ids);
    for (size_t s = 0; s < steps; ++s) {
        uint32_t next = 0;
        for (uint32_t v = 1; v < V; ++v)
            if (want[v] > want[next]) next = v;
        ids.push_back(next);
        want = step_row(single, (int)next);
    }
    single.reset();
    auto replay = [&](infer::Model& m, infer::Sequence& seq) {
        infer::ExecContext ctx;
        std::vector<float> got;
        while (seq.length() < ids.size()) {
            const size_t at = seq.length();
            const bool generated = at >= prompt;
            const size_t n = generated ? std::min<size_t>(64, ids.size() - at) : std::min<size_t>(16, prompt - at);
            infer::BatchEntry e{&seq, ids.data() + at, n, at + n == ids.size()};
            e.extent = generated ? 1 : prompt;
            m.forward(ctx, &e, 1);
            if (e.want_logits) got.assign(ctx.logits(0), ctx.logits(0) + V);
        }
        return got;
    };
    infer::Sequence whole = split.make_sequence();
    exact(replay(split, whole), want, "a history replayed by class over two stages differs from its decode on one backend");
    infer::Sequence forked = split.fork(whole, bt);
    split.reset(whole);
    exact(replay(split, forked), want, "a fork at a block replaying the rest by class over two stages differs from the decode");
    split.reset(forked);
    checked += 2;
}

// A CPU backend whose pick (Backend::member_order) of four devices in groups of two crosses the groups, c+a and d+b, and that counts the picks it gives and the collectives it leads.
struct Crossing final : backend::CpuBackend {
    std::vector<size_t> member_order(const std::vector<backend::Backend*>& devices, size_t width, size_t rows, size_t summed) override {
        (void)rows, (void)summed;
        ++asked;
        require(devices.size() == 4 && width == 2, "placement did not ask for a pick of the whole listing");
        return {2, 0, 3, 1};
    }
    std::unique_ptr<backend::Collective> join(const std::vector<backend::Backend*>& members, size_t rows, size_t width, bool conv_reads = false) override {
        ++joins;
        return CpuBackend::join(members, rows, width, conv_reads);
    }
    size_t asked = 0, joins = 0;
};

// Two groups of two picked across the listed ones: the listing's first is asked once, each picked group's first joins, the plan names the groups picked, and the bytes are the listing's.
void member_order_followed() {
    const gguf::GGUFModel weights = infer::synthetic_model({2, 64, 128, 4, 2, 16, 64, 11u});
    infer::PlacementRequest request;
    request.names = {"a", "b", "c", "d"};
    request.shares = {1, 1};
    request.width = 2;
    std::vector<backend::BackendPtr> plain;
    for (int i = 0; i < 4; ++i) plain.push_back(std::make_shared<backend::CpuBackend>());
    for (auto& b : plain) b->set_threads(1);
    infer::PlacedModel listed = infer::place_model(infer::gguf_weights(weights), plain, request, infer::ModelOptions{});
    std::vector<std::shared_ptr<Crossing>> rev;
    std::vector<backend::BackendPtr> backends;
    for (int i = 0; i < 4; ++i) {
        rev.push_back(std::make_shared<Crossing>());
        rev.back()->set_threads(1);
        backends.push_back(rev.back());
    }
    infer::PlacedModel reordered = infer::place_model(infer::gguf_weights(weights), backends, request, infer::ModelOptions{});
    const std::vector<uint32_t> prompt{2, 7, 1, 8, 2, 8, 1, 8, 2, 8};
    exact(listed.model->prefill(prompt), reordered.model->prefill(prompt), "a reordered group's prefill differs from its listed order's");
    for (int t : {3, 14, 1}) exact(step_row(*listed.model, t), step_row(*reordered.model, t), "a reordered group's step differs from its listed order's");
    require(rev[0]->asked == 1 && !rev[1]->asked && !rev[2]->asked && !rev[3]->asked, "placement did not ask the listing's first backend once for its pick");
    require(rev[2]->joins && rev[3]->joins && !rev[0]->joins && !rev[1]->joins, "a picked group was not joined by its first member in that order");
    require(reordered.plan.find("c+a: ") != std::string::npos && reordered.plan.find("d+b: ") != std::string::npos, "the plan does not name the groups picked");
    ++checked;
}

// Stage rounds (docs/MULTI-DEVICE.md): the rule gives a pair served on the devices by counters max(1, least layers / kRunLayers) rounds and a pair crossing by events or through the host one, and an asked count overrides it.
// Placed at 3 and 4 rounds on two CPUs, recording on the caller's thread and, playing devices, on the stages' own, every prompt and decode row is one device's to the bit.
void stage_rounds() {
    const int K = infer::kRunLayers;
    const auto many = tiny_qwen(4 * K, 2 * 128, true);
    const infer::ModelOptions options;
    const infer::ModelWeights views = infer::gguf_weights(many);
    const infer::Footprint fp = infer::footprint(views, infer::plan_model(views), options);
    const auto pair = [](bool served) {
        std::vector<infer::DeviceBudget> d(2);
        d[0].name = "a", d[1].name = "b";
        d[0].serves = {0, served}, d[1].serves = {served, 0};
        return d;
    };
    const infer::LayerSplit on_devices = infer::split_layers(fp, pair(true), 2), on_host = infer::split_layers(fp, pair(false), 2);
    const infer::LayerSplit asked = infer::split_layers(fp, pair(false), 2, {}, std::nullopt, 1, std::nullopt, 0, 3);
    auto evented = pair(true);
    evented[1].events = true;
    const infer::LayerSplit by_events = infer::split_layers(fp, evented, 2), asked_events = infer::split_layers(fp, evented, 2, {}, std::nullopt, 1, std::nullopt, 0, 3);
    require(on_devices.rounds == 2 && on_host.rounds == 1 && asked.rounds == 3 && by_events.rounds == 1 && asked_events.rounds == 3,
            "the stage rounds rule: a pair served by counters of 2 * kRunLayers layers each not in two rounds, a host pair or one device's events not in one, or an asked count not taken");
    // A split that does not run one sequence alone (a server, a batched bench) takes one round; one sequence keeps the rule (server_rounds holds which requests are which).
    auto groups = pair(true);
    for (auto& g : groups) g.collective_per_row = 64;
    const infer::LayerSplit served = infer::split_layers(fp, pair(true), 2, {}, std::nullopt, 3, std::nullopt, 0, 0, false), grouped = infer::split_layers(fp, groups, 2),
                           grouped_served = infer::split_layers(fp, groups, 2, {}, std::nullopt, 3, std::nullopt, 0, 0, false);
    const auto deep = tiny_qwen(16 * K, 2 * 128, true);
    const infer::ModelWeights deep_views = infer::gguf_weights(deep);
    const infer::Footprint deep_fp = infer::footprint(deep_views, infer::plan_model(deep_views), options);
    std::vector<infer::DeviceBudget> four(4);
    for (size_t d = 0; d < 4; ++d) {
        four[d].name = std::string(1, (char)('a' + d));
        four[d].serves = {1, 1, 1, 1};
        four[d].serves[d] = 0;
    }
    const infer::LayerSplit single4 = infer::split_layers(deep_fp, four, 2), served4 = infer::split_layers(deep_fp, four, 2, {}, std::nullopt, 5, std::nullopt, 0, 0, false);
    require(served.rounds == 1 && grouped.rounds == 2 && grouped_served.rounds == 1 && single4.rounds == 4 && served4.rounds == 1,
            "the stage rounds rule: a split that does not run one sequence alone not in one round, or one sequence's split on devices or tensor groups not by kRunLayers");
    require(on_devices.stages[0].runs == std::vector<std::pair<int, int>>{{0, K}, {2 * K, K}} && on_devices.stages[1].runs == std::vector<std::pair<int, int>>{{K, K}, {3 * K, K}},
            "two rounds of a served pair do not interleave the devices' runs");
    // Every device sends a residual in every round, the last device's first round too, a pass's two buffers each (Model::ensure).
    require(on_devices.host - on_host.host == (2 * 2 - 1) * infer::handoff_buffers(1, true) * 2 * fp.handoff_per_row, "two rounds do not count the handoff buffers Model::ensure makes");
    ++checked;
    for (size_t R : {size_t(3), size_t(4)})
        for (bool devices : {false, true}) {
            const auto weights = tiny_qwen(2 * (int)R, 2 * 128, true);
            std::vector<backend::BackendPtr> two;
            for (int i = 0; i < 2; ++i) {
                auto b = std::make_shared<FailingCpu>();
                b->plays_device = devices;
                two.push_back(b);
            }
            infer::PlacementRequest request;
            request.names = {"cpu", "cpu"};
            request.shares = {1, 1};
            request.rounds = R;
            request.ubatch = 3;
            infer::PlacedModel placed = infer::place_model(infer::gguf_weights(weights), std::move(two), request, options);
            infer::Model one(infer::gguf_weights(weights), std::make_shared<backend::CpuBackend>());
            one.set_ubatch(3);
            const std::string at = std::to_string(R) + " rounds" + (devices ? " playing devices" : "");
            require(placed.model->stage_count() == 2 * R && placed.model->stage_devices() == 2, (at + " on two CPUs do not make two stages a round").c_str());
            exact(one.prefill(kPrompt), placed.model->prefill(kPrompt), (at + " on two CPUs differ from one device on a prompt").c_str());
            exact(step_row(one, 7), step_row(*placed.model, 7), (at + " on two CPUs differ from one device on a decode step").c_str());
            ++checked;
        }
}

// Only one sequence with no passes in flight and no experts on the host takes the rule's stage rounds (docs/MULTI-DEVICE.md, Placement and balance): any server, a batched bench and a split beside host experts take one round a device.
// Host-offloaded layers (--n-cpu-moe) do not count toward the busiest device's layer pace: device 0 absorbs them so the binding devices drop on-card expert layers and gain KV room (docs/TESTS.md, placement).
void host_ffn_balances_on_card() {
    const auto moe = tiny_qwen_moe(16, 2 * 128, true);
    const infer::ModelWeights views = infer::gguf_weights(moe);
    const auto counts_of = [&](int cpu_moe) {
        std::vector<backend::BackendPtr> four;
        for (int i = 0; i < 4; ++i) {
            auto d = std::make_shared<SizedDevice>();
            d->copying = true;
            d->room = size_t(1) << 30;
            d->set_threads(1);
            four.push_back(std::move(d));
        }
        infer::PlacementRequest req;
        req.names = {"a", "b", "c", "d"};
        req.cpu_moe = cpu_moe;
        req.ubatch = 4;
        const infer::PlannedModel planned = infer::plan_placement(views, std::move(four), req, infer::ModelOptions{}, {}, false, std::nullopt);
        // Backend 0 is the host CPU added for experts; the four devices are indices 1..4.
        std::array<int, 4> c{};
        for (int d : planned.placement.mixer_device) {
            require(d >= 1 && d <= 4, "host_ffn_balances_on_card: mixer placed outside the four devices");
            ++c[(size_t)(d - 1)];
        }
        return c;
    };
    // 16 layers with --n-cpu-moe 4: 12 on-card expert layers balance 3 each as 7/3/3/3 rather than 4/4/4/4.
    const auto partial = counts_of(4);
    const std::string pmsg = "host_ffn_balances_on_card: expected 7/3/3/3, got " +
                             std::to_string(partial[0]) + "/" + std::to_string(partial[1]) + "/" + std::to_string(partial[2]) + "/" + std::to_string(partial[3]);
    require(partial == std::array<int, 4>{7, 3, 3, 3}, pmsg.c_str());
    // Under --cpu-moe (all 16 layers on host), bytes still balance across all four devices evenly as 4/4/4/4.
    const auto all_host = counts_of(-1);
    const std::string amsg = "host_ffn_balances_on_card: --cpu-moe expected 4/4/4/4, got " +
                             std::to_string(all_host[0]) + "/" + std::to_string(all_host[1]) + "/" + std::to_string(all_host[2]) + "/" + std::to_string(all_host[3]);
    require(all_host == std::array<int, 4>{4, 4, 4, 4}, amsg.c_str());
    // Direct LayerSplit check: busiest() reports 3 on-card layers for 7/3/3/3 with host_ffn on [0..3], and 4 when all 16 layers run on host.
    const infer::ModelPlan plan = infer::plan_model(views, false);
    infer::PlacementRequest req4;
    req4.cpu_moe = 4;
    const infer::Footprint fp4 = infer::fit_footprint(views, plan, infer::ModelOptions{}, req4);
    std::vector<infer::DeviceBudget> budgets(4);
    for (int i = 0; i < 4; ++i) {
        budgets[(size_t)i].name = "d" + std::to_string(i);
        budgets[(size_t)i].bytes = size_t(1) << 30;
    }
    const infer::LayerSplit sp4 = infer::split_layers(fp4, budgets, 4);
    const std::string s4msg = "host_ffn_balances_on_card: split_layers expected 7/3/3/3 busiest 3, got " + sp4.counts() + " busiest " + std::to_string(sp4.busiest());
    require(sp4.counts() == "7/3/3/3" && sp4.busiest() == 3, s4msg.c_str());
    infer::PlacementRequest req_all;
    req_all.cpu_moe = -1;
    const infer::Footprint fp_all = infer::fit_footprint(views, plan, infer::ModelOptions{}, req_all);
    const infer::LayerSplit sp_all = infer::split_layers(fp_all, budgets, 4);
    const std::string sam = "host_ffn_balances_on_card: split_layers --cpu-moe expected 4/4/4/4 busiest 4, got " + sp_all.counts() + " busiest " + std::to_string(sp_all.busiest());
    require(sp_all.counts() == "4/4/4/4" && sp_all.busiest() == 4, sam.c_str());
    // The most on-card expert layers of a device come first and then the most layers, each its own maximum, with a drafter of four layers' bytes beside the head and with dense layers in front, whose blocks are no experts.
    struct Uneven {
        int layers, dense, cpu_moe;
        bool drafter;
        int experts, most;   // the most on-card expert layers and the most layers of one device
    };
    std::string uneven_splits;
    for (const Uneven& u : {Uneven{16, 0, -1, false, 0, 4}, Uneven{16, 0, -1, true, 0, 4}, Uneven{16, 3, -1, false, 0, 4}, Uneven{16, 3, -1, true, 0, 4}, Uneven{16, 3, 10, false, 1, 7}, Uneven{7, 0, 2, false, 2, 2}}) {
        const auto file = tiny_qwen_moe(u.layers, 2 * 128, true);
        const infer::ModelWeights weights = infer::gguf_weights(file);
        infer::ModelPlan lead = infer::plan_model(weights, false);
        for (int l = 0; l < u.dense; ++l) lead.layers[(size_t)l].routed = false;
        infer::PlacementRequest request;
        request.cpu_moe = u.cpu_moe;
        infer::Footprint fp = infer::fit_footprint(weights, lead, infer::ModelOptions{}, request);
        size_t layer = 0;
        for (const infer::Matrix& m : fp.layers.back()) layer += m.bytes;
        if (u.drafter) fp.drafter = {infer::Matrix{0, 1, 1, 4 * layer, true}};
        const infer::LayerSplit split = infer::split_layers(fp, budgets, 4);
        int experts = 0, most = 0;
        for (const infer::LayerSplit::Stage& st : split.stages) experts = std::max(experts, st.on_card), most = std::max(most, st.count);
        if (experts != u.experts || most != u.most)
            uneven_splits += "; " + std::to_string(u.layers) + " layers, " + std::to_string(u.dense) + " dense, --n-cpu-moe " + std::to_string(u.cpu_moe) + (u.drafter ? ", a drafter" : "") + " got " + split.counts() + ", not at most " + std::to_string(u.most) + " layers and " + std::to_string(u.experts) + " expert layers a device";
    }
    require(uneven_splits.empty(), ("host_ffn_balances_on_card: uneven splits" + uneven_splits).c_str());
    // Experts in device slots (--expert-cache, a routing profile) run on their layer's device, so every layer counts, however many bytes the last device holds beside its layers: less memory, or a drafter of four layers' bytes beside the head.
    for (const int cpu_moe : {-1, 4})
        for (const bool drafter : {false, true}) {
            infer::PlacementRequest cached;
            cached.cpu_moe = cpu_moe;
            cached.expert_cache = size_t(1) << 28;
            infer::Footprint fp = infer::fit_footprint(views, plan, infer::ModelOptions{}, cached);
            std::vector<infer::DeviceBudget> uneven = budgets;
            if (drafter) {
                size_t layer = 0;
                for (const infer::Matrix& m : fp.layers[0]) layer += m.bytes;
                fp.drafter = {infer::Matrix{0, 1, 1, 4 * layer, true}};
            } else {
                uneven[3].bytes = size_t(1) << 29;
            }
            const infer::LayerSplit split = infer::split_layers(fp, uneven, 4);
            const std::string msg = "host_ffn_balances_on_card: cached experts with --cpu-moe " + std::to_string(cpu_moe) + (drafter ? " and a drafter" : "") + " expected 4/4/4/4 busiest 4, got " + split.counts() + " busiest " + std::to_string(split.busiest());
            require(split.counts() == "4/4/4/4" && split.busiest() == 4, msg.c_str());
        }
    ++checked;
}

void server_rounds() {
    struct Served : backend::Handoff {
        bool events = false;
        explicit Served(bool e) : events(e) {}
        bool serves(size_t) const override { return true; }
        bool by_events() const override { return events; }
        void begin() override {}
        bool clear() const override { return true; }
        void sent() override {}
        void take(size_t, backend::Buffer&, size_t, const backend::Buffer&, size_t, size_t) override {}
        void taken(size_t) override {}
    };
    struct ServedDevice : SizedDevice {
        bool events = false;
        std::unique_ptr<backend::Handoff> handoff(const std::vector<backend::Backend*>&) override { return std::make_unique<Served>(events); }
        bool caches_experts() override { return true; }
    };
    const auto weights = tiny_qwen(4 * infer::kRunLayers, 2 * 128, true), moe = tiny_qwen_moe(4 * infer::kRunLayers, 2 * 128, true);
    const infer::ModelWeights views = infer::gguf_weights(weights), moe_views = infer::gguf_weights(moe);
    bool event_crossings = false;
    const auto rounds = [&](size_t slots, size_t sequences, size_t asked, int cpu_moe = 0, size_t expert_cache = 0, bool events = false) {
        std::vector<backend::BackendPtr> two;
        for (int i = 0; i < 2; ++i) {
            auto d = std::make_shared<ServedDevice>();
            d->events = events;
            d->room = size_t(1) << 30;
            d->set_threads(1);
            two.push_back(d);
        }
        infer::PlacementRequest request;
        request.names = {"a", "b"};
        request.shares = {1, 1};
        request.slots = slots;
        request.decode_rows = sequences;
        request.rounds = asked;
        request.cpu_moe = cpu_moe;
        request.expert_cache = expert_cache;
        request.expert_auto = false;
        const infer::PlannedModel planned = infer::plan_placement(cpu_moe ? moe_views : views, std::move(two), request, infer::ModelOptions{}, {}, false, std::nullopt);
        event_crossings = planned.placement.event_crossings;
        const std::vector<int>& at = planned.placement.mixer_device;
        size_t runs = at.empty() ? 0 : 1;
        for (size_t l = 1; l < at.size(); ++l) runs += at[l] != at[l - 1];
        return runs / 2;
    };
    require(rounds(0, 0, 0) == 2 && rounds(0, 1, 0) == 2, "one sequence over two served devices of 2 * kRunLayers layers each not in the rule's two rounds");
    require(rounds(0, 4, 0) == 1, "a bench of four sequences a pass placed in more than one round a device");
    require(rounds(3, 1, 0) == 1 && rounds(1, 1, 0) == 1, "a server of --max-seqs 1 with passes in flight placed in more than one round a device");
    require(rounds(3, 16, 0) == 1, "a server of 16 requests placed in more than one round a device");
    require(rounds(3, 1, 2) == 2, "an asked count of rounds not taken beside a server's passes in flight");
    // Devices whose handoffs order by events give one sequence one round and its crossings by events, and a server or a batched bench its crossings through the host.
    require(rounds(0, 1, 0, 0, 0, true) == 1 && event_crossings, "one sequence over devices whose handoffs order by events not in one round with its crossings by events");
    require(rounds(3, 4, 0, 0, 0, true) == 1 && !event_crossings && rounds(0, 4, 0, 0, 0, true) == 1 && !event_crossings, "a server's or a batched bench's crossings taken by events");
    // A layer whose experts run on the host crosses through it inside the layer, so one sequence takes one round there as a server does, and an asked count is still taken.
    require(rounds(0, 0, 0, 1) == 1 && rounds(0, 1, 0, -1) == 1, "one sequence whose layers' experts run on the host placed in more than one round a device");
    require(rounds(0, 0, 2, 1) == 2, "an asked count of rounds not taken beside experts on the host");
    // A layer whose experts are in device slots runs on its device, so it takes the rounds of a split without experts on the host, with fewer slots than experts too (docs/MOE-OFFLOAD.md).
    size_t experts = 0;
    for (const auto& t : moe_views.tensors)
        if (t.name.rfind("blk.0.", 0) == 0 && t.name.find("_exps") != std::string::npos) experts += t.bytes;
    const size_t all = 4 * infer::kRunLayers * experts;
    require(rounds(0, 0, 0, -1, all) == 2 && rounds(0, 1, 0, 1, all) == 2, "one sequence whose offloaded layers have a slot for every expert not in the rule's two rounds");
    require(rounds(0, 0, 0, -1, all - 1) == 2, "one sequence whose offloaded layers have fewer slots than experts not in the rule's two rounds");
    require(rounds(3, 1, 0, -1, all) == 1, "a server whose offloaded layers have a slot for every expert placed in more than one round a device");
    ++checked;
}

void bad_placements_refused() {
    const auto weights = fixture();
    auto a = std::make_shared<backend::CpuBackend>(), b = std::make_shared<backend::CpuBackend>();
    auto rejects = [&](infer::Placement p, const char* what) {
        bool caught = false;
        try { infer::Model m(infer::gguf_weights(weights), {a, b}, p); } catch (const std::runtime_error&) { caught = true; }
        require(caught, what);
        ++checked;
    };
    infer::Placement p;
    p.mixer_device = {0};
    p.ffn_device = {0, 0};
    rejects(p, "placement short of a layer accepted");
    p.mixer_device = {0, 2};
    rejects(p, "placement naming a missing device accepted");
    p.mixer_device = {0, 0};
    p.output_device = -1;
    rejects(p, "negative device accepted");
    // A device whose attention layers come back after another's runs them as a second stage, its storage written by both, with the bytes of one device (stage rounds).
    const auto three = tiny_qwen(3, 2 * 128, true);
    infer::Placement split;
    split.mixer_device = split.ffn_device = {0, 1, 0};
    {
        infer::Model m(infer::gguf_weights(three), {a, b}, split), one(infer::gguf_weights(three), a);
        m.set_ubatch(3);
        one.set_ubatch(3);
        exact(one.prefill(kPrompt), m.prefill(kPrompt), "a device's attention layers in two runs differ from one device on a prompt");
        exact(step_row(one, 7), step_row(m, 7), "a device's attention layers in two runs differ from one device on a decode step");
    }
    ++checked;
    bool caught = false;
    try { infer::Model m(infer::gguf_weights(weights), {a, nullptr}, infer::Placement{}); }
    catch (const std::runtime_error&) { caught = true; }
    require(caught, "null backend accepted");
    ++checked;
    // A sequence of another model, even one of the same shape, is refused by forward and by reset: its block ids belong to the other pool.
    infer::Model m1(infer::gguf_weights(weights), a), m2(infer::gguf_weights(weights), b);
    infer::Sequence s = m1.make_sequence();
    infer::ExecContext ctx;
    const uint32_t id = 1;
    const infer::BatchEntry e{&s, &id, 1, true};
    caught = false;
    try { m2.forward(ctx, &e, 1); } catch (const std::runtime_error&) { caught = true; }
    require(caught && s.length() == 0, "a sequence of another model was accepted");
    caught = false;
    try { m2.reset(s); } catch (const std::runtime_error&) { caught = true; }
    require(caught, "reset accepted a sequence of another model");
    m1.forward(ctx, &e, 1);
    require(s.length() == 1, "the owning model refused its sequence");
    ++checked;
}

// Passes in flight through the pass API (Model::reserve_passes and the calls after it): five requests, the second a fork of the first's first block, each prompt sliced at random and each generated token given.
// Passes of random groups of ready requests are formed, advanced a stage and retired in random order, so they queue between stages, hand off through their own buffers and take logits rows anywhere in the reserved range.
struct PassRequest {
    std::vector<uint32_t> prompt;            // the tokens it prefills after the prefix it forks
    std::vector<uint32_t> gen;               // the tokens it is given after its prompt, one a pass
    size_t prefix = 0;                       // the first request's tokens it forks
    infer::Sequence seq;
    bool made = false;
    size_t done = 0;                         // its own tokens committed
    std::vector<std::vector<float>> alone;   // its rows run alone: after its prompt, then after each generated token
    size_t seen = 0;                         // rows checked
    bool finished() const { return done == prompt.size() + gen.size(); }
};

struct FormedPass {
    std::vector<size_t> reqs, tokens;   // per entry
    std::vector<char> wants;
    size_t base = 0, want = 0, ran = 0;
    bool live = false;
};

constexpr size_t kPassUbatch = 16, kPassSeqs = 5, kPassLogitRows = 2 * kPassSeqs;

// One run over S stages of W CPU backends with P pass slots, in which every logits row must be the bytes of its request run alone through prefill and step on one stage.
// At width 1, once in the run, a backend fails a pass of several sequences at its next stage: its histories go back to where it found them, the other passes go on, and its requests, formed again, still give their rows alone.
void passes_run(const gguf::GGUFModel& weights, size_t S, size_t P, uint32_t seed, size_t W = 1) {
    std::mt19937 rng(seed);
    auto below = [&](size_t n) { return (size_t)(rng() % (uint32_t)n); };
    auto tokens = [&](size_t n) {
        std::vector<uint32_t> v(n);
        for (auto& t : v) t = (uint32_t)below(16);
        return v;
    };
    infer::ModelOptions options;
    options.kv_tokens = 16 * 128;
    std::vector<std::shared_ptr<FailingCpu>> devices;
    for (size_t d = 0; d < S * W; ++d) {
        devices.push_back(std::make_shared<FailingCpu>());
        devices.back()->set_threads(1);
    }
    // A stage's backend a failure is injected into.
    auto stages = [&](size_t s) { return devices[s * W]; };
    infer::PlacementRequest request;
    request.names.assign(S * W, "cpu");
    request.shares.assign(S, 1);
    request.ubatch = (int)kPassUbatch;
    request.slots = P;
    request.width = W;
    infer::PlacedModel placed = infer::place_model(infer::gguf_weights(weights), std::vector<backend::BackendPtr>(devices.begin(), devices.end()), request, options);
    infer::Model& split = *placed.model;
    require(split.pipelined() && split.stage_count() == S, "the passes' split is not pipelined over every device");
    infer::ExecContext ctx;
    split.reserve_passes(ctx, P, kPassUbatch + kPassSeqs, kPassLogitRows);
    bool handoffs = ctx.handoff.size() == S * W;
    for (size_t d = 0; handoffs && d < S * W; ++d) handoffs = ctx.handoff[d].size() == (d % W == 0 && d / W + 1 < S ? std::max<size_t>(2, P) : 0);
    require(handoffs, "reserved handoff buffers not one a slot, two at least, on each stage that sends, from a group's first member, and none on the last");

    // Declared after the model, so their sequences return their blocks before it goes.
    std::vector<PassRequest> reqs(kPassSeqs);
    reqs[0].prompt = tokens(129 + below(40));
    reqs[1].prefix = 128;
    reqs[1].prompt = tokens(2 + below(30));
    for (size_t r = 2; r < kPassSeqs; ++r) reqs[r].prompt = tokens(2 + below(60));
    for (auto& q : reqs) q.gen = tokens(1 + below(6));
    std::vector<backend::BackendPtr> group;
    for (size_t m = 0; m < W; ++m) {
        group.push_back(std::make_shared<backend::CpuBackend>());
        group.back()->set_threads(1);
    }
    infer::PlacementRequest alone;
    alone.names.assign(W, "cpu");
    alone.ubatch = (int)kPassUbatch;
    alone.width = W;
    infer::PlacedModel placed_alone = infer::place_model(infer::gguf_weights(weights), group, alone, options);
    infer::Model& single = *placed_alone.model;
    for (auto& q : reqs) {
        std::vector<uint32_t> all(reqs[0].prompt.begin(), reqs[0].prompt.begin() + (std::ptrdiff_t)q.prefix);
        all.insert(all.end(), q.prompt.begin(), q.prompt.end());
        single.reset();
        q.alone.push_back(single.prefill(all));
        for (uint32_t t : q.gen) q.alone.push_back(step_row(single, (int)t));
    }
    const size_t V = single.n_vocab();
    for (auto& q : reqs)
        if (!q.prefix) {
            q.seq = split.make_sequence();
            q.made = true;
        }

    std::vector<FormedPass> slots(P);
    std::vector<char> rows_used(kPassLogitRows, 0), flying(kPassSeqs, 0);
    std::vector<infer::BatchEntry> entries;
    const size_t fail_after = below(4);
    size_t formed = 0, most_between = 0;
    bool failed = false;
    // A request not in flight with tokens left; the fork once the first request has committed its prefix.
    auto ready = [&](size_t r) {
        const PassRequest& q = reqs[r];
        return !flying[r] && !q.finished() && (q.made || (!flying[0] && reqs[0].done >= q.prefix));
    };
    auto free_rows = [&](const FormedPass& f) {
        for (size_t i = f.base; i < f.base + f.want; ++i) rows_used[i] = 0;
    };

    // Every ready request or a random group of them, each a prompt slice within the ubatch or its next generated token, in random order, at a free run of logits rows.
    auto form = [&](size_t k) {
        std::vector<size_t> pick;
        const bool all = below(2);
        for (size_t r = 0; r < kPassSeqs; ++r)
            if (ready(r) && (all || below(2))) pick.push_back(r);
        if (pick.empty()) {
            std::vector<size_t> any;
            for (size_t r = 0; r < kPassSeqs; ++r)
                if (ready(r)) any.push_back(r);
            pick.push_back(any[below(any.size())]);
        }
        for (size_t i = pick.size(); i > 1; --i) std::swap(pick[i - 1], pick[below(i)]);
        FormedPass f;
        entries.clear();
        size_t budget = kPassUbatch;
        for (size_t r : pick) {
            PassRequest& q = reqs[r];
            if (!ready(r)) continue;
            const bool prompt = q.done < q.prompt.size();
            if (prompt && !budget) continue;
            if (!q.made) {
                q.seq = split.fork(reqs[0].seq, q.prefix);
                q.made = true;
            }
            infer::BatchEntry e{&q.seq, q.gen.data() + (prompt ? 0 : q.done - q.prompt.size()), 1, true};
            if (prompt) {
                e.n = 1 + below(std::min(budget, q.prompt.size() - q.done));
                e.ids = q.prompt.data() + q.done;
                e.want_logits = q.done + e.n == q.prompt.size();
                e.extent = q.prefix + q.prompt.size();
                budget -= e.n;
            }
            entries.push_back(e);
            f.reqs.push_back(r);
            f.tokens.push_back(e.n);
            f.wants.push_back(e.want_logits);
            f.want += e.want_logits;
        }
        std::vector<size_t> starts;
        for (size_t b = 0; b + f.want <= kPassLogitRows; ++b) {
            bool open = true;
            for (size_t i = b; i < b + f.want; ++i) open = open && !rows_used[i];
            if (open) starts.push_back(b);
        }
        if (entries.empty() || starts.empty()) return;
        f.base = starts[below(starts.size())];
        split.begin_pass(ctx, k, entries.data(), entries.size(), f.base);
        for (size_t i = f.base; i < f.base + f.want; ++i) rows_used[i] = 1;
        for (size_t r : f.reqs) {
            require(reqs[r].seq.in_flight(), "begin_pass did not put a sequence in flight");
            flying[r] = 1;
        }
        f.live = true;
        slots[k] = f;
        ++formed;
    };

    // The pass's next stage; once in the run, on a pass of several sequences, its backend fails first.
    auto advance = [&](size_t k) {
        FormedPass& f = slots[k];
        const size_t s = f.ran;
        const bool arm = W == 1 && !failed && formed > fail_after && f.reqs.size() > 1;
        if (arm) {
            if (s + 1 == S && f.want && below(2)) stages(s)->fail_output = true;
            else stages(s)->fail_attention = 1;
        }
        try {
            split.run_pass_stage(ctx, k, s);
        } catch (const std::runtime_error& e) {
            require(arm && !std::strcmp(e.what(), "injected") && !stages(s)->fail_output && !stages(s)->fail_attention,
                    "a pass failed where no failure was injected");
            for (size_t r : f.reqs) {
                require(!reqs[r].seq.in_flight() && reqs[r].seq.length() == reqs[r].prefix + reqs[r].done,
                        "a failed pass left a sequence in flight or changed its history");
                flying[r] = 0;
            }
            free_rows(f);
            f.live = false;
            failed = true;
            ++checked;
            return;
        }
        require(!arm, "the injected failure did not fire");
        ++f.ran;
    };

    // Every wanting row against the request's row alone, then the pass ends and its tokens count.
    auto retire = [&](size_t k) {
        FormedPass& f = slots[k];
        for (size_t e = 0, row = 0; e < f.reqs.size(); ++e) {
            if (!f.wants[e]) continue;
            PassRequest& q = reqs[f.reqs[e]];
            const size_t expect = q.done < q.prompt.size() ? 0 : q.done - q.prompt.size() + 1;
            require(q.seen == expect && expect < q.alone.size(), "a request's rows out of order");
            require(!std::memcmp(split.pass_logits(ctx, k, row++), q.alone[expect].data(), V * sizeof(float)),
                    "a row of a pass in flight differs from its sequence run alone");
            ++q.seen;
            ++checked;
        }
        split.end_pass(ctx, k);
        for (size_t e = 0; e < f.reqs.size(); ++e) {
            PassRequest& q = reqs[f.reqs[e]];
            q.done += f.tokens[e];
            flying[f.reqs[e]] = 0;
            require(!q.seq.in_flight() && q.seq.length() == q.prefix + q.done, "end_pass left a sequence in flight or short of its tokens");
        }
        free_rows(f);
        f.live = false;
    };

    for (size_t step = 0;; ++step) {
        require(step < 100000, "the passes did not finish");
        bool any_ready = false;
        for (size_t r = 0; r < kPassSeqs; ++r) any_ready = any_ready || ready(r);
        // A kind of action first, forming, advancing or retiring, then a slot it can take, so free slots do not crowd out the passes in flight.
        std::vector<size_t> can[3];
        size_t between = 0;
        for (size_t k = 0; k < P; ++k) {
            if (!slots[k].live) {
                if (any_ready) can[0].push_back(k);
                continue;
            }
            can[slots[k].ran < S ? 1 : 2].push_back(k);
            between += slots[k].ran > 0 && slots[k].ran < S;
        }
        most_between = std::max(most_between, between);
        std::vector<int> kinds;
        for (int i = 0; i < 3; ++i)
            if (!can[i].empty()) kinds.push_back(i);
        if (kinds.empty()) break;
        const int kind = kinds[below(kinds.size())];
        const size_t k = can[kind][below(can[kind].size())];
        if (kind == 0) form(k);
        else if (kind == 1) advance(k);
        else retire(k);
    }
    require(failed || W > 1, "the failure was never injected");
    require(most_between >= 2, "no two passes waited between stages at once");
    for (const auto& q : reqs)
        require(q.finished() && q.seen == q.alone.size() && !q.seq.in_flight() && q.seq.length() == q.prefix + q.done,
                "a request did not run to its end");
    checked += 2;
}

// Over 2, 3 and 4 stages of a four-layer model, tied and untied, at P = S, S + 1 and 2S.
void passes_match_alone() {
    for (bool tied : {true, false}) {
        const auto weights = tiny_qwen(4, 2 * 128, tied);
        for (size_t S : {2, 3, 4})
            for (size_t P : {S, S + 1, 2 * S}) passes_run(weights, S, P, (uint32_t)(1000 * tied + 100 * S + P));
    }
}

// A CPU backend whose allocations above `limit` bytes fail, as a device's do when its memory runs out.
struct TightCpu : backend::CpuBackend {
    size_t limit = SIZE_MAX;
    backend::BufferPtr alloc(size_t bytes, backend::Memory where) override {
        if (bytes > limit) throw std::runtime_error("out of memory");
        return backend::CpuBackend::alloc(bytes, where);
    }
};

// What the pass API refuses, each before any work and with nothing changed: contexts not reserved or reserved twice, slots beyond or in use, too many rows, a sequence listed twice or in flight, and stages or logits out of order.
// A reservation the devices cannot hold fails with their error and leaves the context fresh, so a smaller one succeeds, and ended, aborted and rerun passes leave the histories and rows of the sequences run alone.
void passes_refused() {
    const auto weights = tiny_qwen(4, 2 * 128, true);
    std::vector<std::shared_ptr<TightCpu>> tight{std::make_shared<TightCpu>(), std::make_shared<TightCpu>()};
    auto cpus = [&] {
        std::vector<backend::BackendPtr> v(tight.begin(), tight.end());
        for (auto& c : v) c->set_threads(1);
        return v;
    };
    infer::PlacementRequest request;
    request.names = {"cpu", "cpu"};
    request.shares = {1, 1};
    request.ubatch = 4;
    infer::ModelOptions options;
    options.kv_tokens = 8 * 128;
    infer::PlacedModel placed = infer::place_model(infer::gguf_weights(weights), cpus(), request, options);
    infer::Model& m = *placed.model;
    auto cpu = std::make_shared<backend::CpuBackend>();
    cpu->set_threads(1);
    infer::Model single(infer::gguf_weights(weights), cpu);
    single.set_ubatch(4);
    const size_t V = single.n_vocab();
    auto refused = [&](const std::function<void()>& call, const char* what) {
        bool caught = false;
        try { call(); } catch (const std::logic_error&) { caught = true; }
        require(caught, what);
        ++checked;
    };

    infer::Sequence a = m.make_sequence(), b = m.make_sequence();
    const std::vector<uint32_t> ids{3, 1, 4, 1, 5};
    const infer::BatchEntry ea{&a, ids.data(), 3, true}, eb{&b, ids.data(), 1, true}, five{&a, ids.data(), 5, true};
    infer::ExecContext ctx;
    refused([&] { m.begin_pass(ctx, 0, &ea, 1, 0); }, "a pass began in a context not reserved for passes");
    auto own = std::make_shared<backend::CpuBackend>();
    own->set_threads(1);
    infer::Model alone(infer::gguf_weights(weights), own);
    infer::ExecContext one;
    refused([&] { alone.reserve_passes(one, 2, 4, 2); }, "two passes in flight reserved on one device");
    refused([&] { m.reserve_passes(ctx, 0, 4, 2); }, "a reservation without a slot");
    infer::ExecContext used;
    infer::Sequence c = m.make_sequence();
    const infer::BatchEntry ec{&c, ids.data(), 1, true};
    m.forward(used, &ec, 1);
    refused([&] { m.reserve_passes(used, 2, 4, 2); }, "a context a forward used reserved for passes");
    // The replies' set (reserve_passes's reply rows): a replies' pass within them runs apart, in the second scratch set with its own arena and lookup scratch on every device, while a chunk's pass and a replies' pass past them run in the first.
    infer::ExecContext apart;
    m.reserve_passes(apart, 2, 4, 2, 1);
    require(apart.reply_rows == 1 && apart.replies.size() == apart.scratch.size(), "the replies' set was not reserved on every device");
    for (size_t d = 0; d < apart.scratch.size(); ++d)
        require(apart.replies[d].arena.get() != apart.scratch[d].arena.get() && apart.replies[d].lookups.size() == apart.scratch[d].lookups.size(),
                "the replies' set shared an arena with the context's set or lacked its lookup scratch");
    infer::Sequence chunk = m.make_sequence(), reply = m.make_sequence(), wide = m.make_sequence();
    const infer::BatchEntry e_chunk{&chunk, ids.data(), 3, true}, e_reply{&reply, ids.data(), 1, true}, e_wide{&wide, ids.data(), 2, true};
    m.begin_pass(apart, 0, &e_chunk, 1, 0);
    m.begin_pass(apart, 1, &e_reply, 1, 1, true);
    require(apart.passes[0].scratch == 0 && !m.pass_apart(apart, 0) && apart.passes[1].scratch == 1 && m.pass_apart(apart, 1), "a replies' pass within the reply rows did not run apart, or a chunk's pass did");
    m.abort_pass(apart, 1);
    m.begin_pass(apart, 1, &e_wide, 1, 1, true);
    require(apart.passes[1].scratch == 0 && !m.pass_apart(apart, 1), "a replies' pass past the reply rows ran apart");
    m.abort_pass(apart, 1);
    m.abort_pass(apart, 0);
    for (auto& t : tight) t->limit = size_t(1) << 20;
    bool short_memory = false;
    try { m.reserve_passes(ctx, 2, size_t(1) << 16, 2); } catch (const std::runtime_error&) { short_memory = true; }
    for (auto& t : tight) t->limit = SIZE_MAX;
    require(short_memory && !ctx.slots && ctx.scratch.empty() && ctx.handoff.empty() && !ctx.logits_buf && ctx.passes.empty(),
            "a reservation the devices cannot hold did not fail, or left the context changed");
    ++checked;
    m.reserve_passes(ctx, 2, 4, 2);
    refused([&] { m.reserve_passes(ctx, 2, 4, 2); }, "a context reserved twice");
    refused([&] { m.forward(ctx, &ea, 1); }, "forward through a context reserved for passes");
    refused([&] { m.begin_pass(ctx, 2, &ea, 1, 0); }, "a pass beyond the reserved slots");
    refused([&] { m.begin_pass(ctx, 0, &five, 1, 0); }, "a pass of more rows than reserved");
    refused([&] { m.begin_pass(ctx, 0, &ea, 1, 2); }, "a pass's logits rows beyond the reservation");
    const infer::BatchEntry twice[2] = {ea, ea};
    refused([&] { m.begin_pass(ctx, 0, twice, 2, 0); }, "a sequence listed twice in a pass");
    // A token id past the embedding's rows is refused as the pass is formed, since the gather would read it as a zero row.
    const std::vector<uint32_t> past{3, uint32_t(V)};
    const infer::BatchEntry outside{&a, past.data(), 2, true};
    for (const auto& run : {std::function<void()>([&] { m.begin_pass(ctx, 0, &outside, 1, 0); }),
                            std::function<void()>([&] { infer::ExecContext own_ctx; m.forward(own_ctx, &outside, 1); })}) {
        std::string message;
        try { run(); } catch (const std::runtime_error& e) { message = e.what(); }
        require(message == "inference: token id " + std::to_string(V) + " is outside the embedding's rows", "a token id past the embedding's rows was not refused by the pass");
        ++checked;
    }
    require(!a.in_flight() && a.length() == 0, "a refused pass left its sequence in flight or changed");
    refused([&] { m.run_pass_stage(ctx, 0, 0); }, "a stage ran in a slot a refused pass left");

    m.begin_pass(ctx, 0, &ea, 1, 1);
    require(a.in_flight() && !b.in_flight(), "begin_pass did not put exactly its sequence in flight");
    refused([&] { m.begin_pass(ctx, 0, &eb, 1, 0); }, "a slot in flight took a second pass");
    const infer::BatchEntry both[2] = {eb, ea};
    refused([&] { m.begin_pass(ctx, 1, both, 2, 0); }, "a sequence in flight joined a second pass");
    require(!b.in_flight(), "a refused pass left a sequence in flight");
    refused([&] { m.reset(a); }, "a sequence in flight reset");
    refused([&] { m.fork(a, 0); }, "a sequence in flight forked");
    infer::ExecContext other;
    refused([&] { m.forward(other, &ea, 1); }, "forward took a sequence in flight");
    refused([&] { m.run_pass_stage(ctx, 0, 1); }, "a pass's second stage ran before its first");
    refused([&] { m.run_pass_stage(ctx, 1, 0); }, "a stage ran in a slot with no pass");
    refused([&] { m.pass_logits(ctx, 0, 0); }, "logits read before a pass's last stage");
    refused([&] { m.end_pass(ctx, 0); }, "a pass ended before its last stage");
    require(a.in_flight(), "a refused call took its sequence out of flight");

    // A second pass's first stage between the first pass's two, through the other slot's handoff buffers.
    m.run_pass_stage(ctx, 0, 0);
    m.begin_pass(ctx, 1, &eb, 1, 0);
    m.run_pass_stage(ctx, 1, 0);
    m.run_pass_stage(ctx, 0, 1);
    refused([&] { m.run_pass_stage(ctx, 0, 1); }, "a stage ran twice");
    bool beyond = false;
    try { m.pass_logits(ctx, 0, 1); } catch (const std::out_of_range&) { beyond = true; }
    require(beyond, "a logits row beyond the pass was served");
    const std::vector<float> first = single.prefill({3, 1, 4});
    require(!std::memcmp(m.pass_logits(ctx, 0, 0), first.data(), V * sizeof(float)), "a pass's row differs from its sequence alone");
    m.end_pass(ctx, 0);
    require(!a.in_flight() && a.length() == 3, "end_pass left its sequence in flight or short of its tokens");
    refused([&] { m.end_pass(ctx, 0); }, "a pass ended twice");

    // The second pass aborted after its first stage: its sequence out of flight and back at an empty history in both storages, then run again whole.
    m.abort_pass(ctx, 1);
    require(!b.in_flight() && b.length() == 0, "abort_pass left its sequence in flight or its history changed");
    refused([&] { m.abort_pass(ctx, 1); }, "a pass aborted twice");
    m.begin_pass(ctx, 1, &eb, 1, 0);
    m.run_pass_stage(ctx, 1, 0);
    m.run_pass_stage(ctx, 1, 1);
    single.reset();
    const std::vector<float> retried = step_row(single, 3);
    require(!std::memcmp(m.pass_logits(ctx, 1, 0), retried.data(), V * sizeof(float)), "an aborted pass run again differs from its sequence alone");
    m.end_pass(ctx, 1);
    require(b.length() == 1, "the pass run again did not commit");
    m.reset(a);
    m.reset(b);
    checked += 6;
}
}

// A prompt in consecutive passes at consecutive stages against prefill on one device, bit for bit, over 2, 3 and 4 stages (docs/MULTI-DEVICE.md, phase 4).
// Each refusal changes nothing, and abandoning a slice, or a failure at its last stage, leaves the history where the first slice found it.
void passes_continue() {
    const auto weights = tiny_qwen(4, 2 * 128, true);
    const std::vector<std::vector<int>> splits{{1, 1}, {1, 1, 2}, {1, 1, 1, 1}};
    for (const std::vector<int>& shares : splits) {
        const size_t S = shares.size();
        int total = 0;
        for (int sh : shares) total += sh;
        const int last_layers = 4 * shares.back() / total;   // the layers the last stage runs, an attention each a slice
        auto one = std::make_shared<backend::CpuBackend>();
        one->set_threads(1);
        infer::Model single(infer::gguf_weights(weights), one);
        single.set_ubatch(3);
        std::vector<std::shared_ptr<FailingCpu>> stages;
        for (size_t i = 0; i < S; ++i) stages.push_back(std::make_shared<FailingCpu>());
        infer::PlacedModel placed = pipelined(weights, std::vector<backend::BackendPtr>(stages.begin(), stages.end()), shares);
        infer::Model& m = *placed.model;
        const size_t V = single.n_vocab();
        infer::ExecContext ctx;
        m.reserve_passes(ctx, S, 3, 1);
        infer::Sequence q = m.make_sequence(), other = m.make_sequence();
        const std::vector<uint32_t>& ids = kPrompt;
        std::vector<infer::BatchEntry> chunk;
        for (size_t i = 0; i < ids.size(); i += 3) {
            const size_t n = std::min<size_t>(3, ids.size() - i);
            infer::BatchEntry e{&q, ids.data() + i, n, i + n == ids.size()};
            e.extent = ids.size();
            chunk.push_back(e);
        }
        const size_t C = chunk.size();
        auto refused = [&](const std::function<void()>& call, const char* what) {
            bool caught = false;
            try { call(); } catch (const std::logic_error&) { caught = true; }
            require(caught, what);
            ++checked;
        };
        // Stage s of chunk t - s at step t, the first stage first, as prefill runs them; a chunk is begun as its first stage runs and ended after its last.
        const auto run = [&](size_t until) {
            std::vector<float> logits;
            for (size_t t = 0; t + 1 < C + S && t < until; ++t)
                for (size_t st = 0; st < S; ++st) {
                    if (t < st || t - st >= C) continue;
                    const size_t c = t - st, slot = c % S;
                    if (st == 0) m.begin_pass(ctx, slot, &chunk[c], 1, 0);
                    m.run_pass_stage(ctx, slot, st);
                    if (st + 1 < S) continue;
                    if (chunk[c].want_logits) logits.assign(m.pass_logits(ctx, slot, 0), m.pass_logits(ctx, slot, 0) + V);
                    m.end_pass(ctx, slot);
                }
            return logits;
        };
        exact(single.prefill(ids), run(SIZE_MAX), "a prompt in consecutive passes differs from prefill on one device");
        require(!q.in_flight() && q.length() == ids.size(), "a prompt in consecutive passes left its sequence in flight or short");
        const uint32_t next = 7;
        const infer::BatchEntry step{&q, &next, 1, true};
        m.begin_pass(ctx, 0, &step, 1, 0);
        for (size_t st = 0; st < S; ++st) m.run_pass_stage(ctx, 0, st);
        require(!std::memcmp(m.pass_logits(ctx, 0, 0), step_row(single, next).data(), V * sizeof(float)), "a step after a prompt in consecutive passes differs from one device");
        m.end_pass(ctx, 0);
        checked += 2;

        // Refusals, each leaving the history and the passes in flight as they were.
        m.reset(q);
        single.reset();
        m.begin_pass(ctx, 0, &chunk[0], 1, 0);
        refused([&] { m.begin_pass(ctx, 1, &chunk[1], 1, 0); }, "a slice begun before the one before it ran its first stage");
        m.run_pass_stage(ctx, 0, 0);
        const uint32_t lone = 5;
        const infer::BatchEntry beside[2] = {chunk[1], {&other, &lone, 1, true}};
        refused([&] { m.begin_pass(ctx, 1, beside, 2, 0); }, "a continued sequence beside another in its pass");
        require(!other.in_flight() && q.length() == 3, "a refused continuation changed a sequence");
        m.begin_pass(ctx, 1, &chunk[1], 1, 0);
        m.run_pass_stage(ctx, 1, 0);
        refused([&] { m.run_pass_stage(ctx, 1, 1); }, "a slice's stage run before the slice before it ran that stage");
        require(q.in_flight() && q.length() == 6, "a refused stage changed the history or took its pass out of flight");
        // Abandoning the first slice takes the second with it: both slots free, the history empty.
        const std::vector<size_t> later = m.abort_pass(ctx, 0);
        require(later == std::vector<size_t>{1} && !q.in_flight() && q.length() == 0, "abandoning a slice did not take the later one with it or left a history");
        refused([&] { m.abort_pass(ctx, 1); }, "a slice abandoned with an earlier one was still in flight");
        exact(single.prefill(ids), run(SIZE_MAX), "a prompt after its slices were abandoned differs from one device");
        checked += 3;

        // A slice that wants its logits takes no continuation.
        m.reset(q);
        single.reset();
        infer::BatchEntry wanting = chunk[0];
        wanting.want_logits = true;
        m.begin_pass(ctx, 0, &wanting, 1, 0);
        m.run_pass_stage(ctx, 0, 0);
        refused([&] { m.begin_pass(ctx, 1, &chunk[1], 1, 0); }, "a continuation beside a pass that wants the sequence's logits");
        m.abort_pass(ctx, 0);

        // A slice whose pass holds another sequence, as a prompt's rows ride a reply's, takes one under the same rules.
        // Abandoning the later slice leaves the shared pass in flight, and abandoning that one takes the later slice with it.
        infer::BatchEntry head{&q, ids.data(), 2, false}, after{&q, ids.data() + 2, 2, false};
        head.extent = after.extent = ids.size();
        infer::BatchEntry shared[2] = {head, {&other, &lone, 1, false}};
        m.begin_pass(ctx, 0, shared, 2, 0);
        refused([&] { m.begin_pass(ctx, 1, &after, 1, 0); }, "a slice begun before the shared pass before it ran its first stage");
        m.run_pass_stage(ctx, 0, 0);
        m.begin_pass(ctx, 1, &after, 1, 0);
        m.run_pass_stage(ctx, 1, 0);
        refused([&] { m.run_pass_stage(ctx, 1, 1); }, "a slice's stage run before the shared pass before it ran that stage");
        require(m.abort_pass(ctx, 1).empty() && ctx.passes[0].in_flight && q.in_flight() && other.in_flight() && q.length() == 2 && other.length() == 1, "abandoning a slice behind a shared pass changed that pass");
        m.begin_pass(ctx, 1, &after, 1, 0);
        m.run_pass_stage(ctx, 1, 0);
        require(m.abort_pass(ctx, 0) == std::vector<size_t>{1} && !q.in_flight() && !other.in_flight() && !q.length() && !other.length(), "abandoning a shared pass did not take the slice behind it along or left a history");
        shared[0].want_logits = true;
        m.begin_pass(ctx, 0, shared, 2, 0);
        m.run_pass_stage(ctx, 0, 0);
        refused([&] { m.begin_pass(ctx, 1, &after, 1, 0); }, "a continuation beside a shared pass that wants the sequence's logits");
        require(!ctx.passes[1].in_flight && q.length() == 2 && other.length() == 1, "a refused continuation changed a sequence or took a slot");
        m.abort_pass(ctx, 0);
        ++checked;

        // A failure at the last stage on the second slice: that slice gone, the later ones refused at their next stage and abandoned, the history back where the first found it.
        m.reset(q);
        single.reset();
        stages.back()->fail_attention = last_layers + 1;
        bool failed = false;
        try { run(SIZE_MAX); } catch (const std::runtime_error&) { failed = true; }
        require(failed && !stages.back()->fail_attention, "the injected failure did not fire");
        std::vector<size_t> live;
        for (size_t slot = 0; slot < S; ++slot)
            if (ctx.passes[slot].in_flight) live.push_back(slot);
        require(!live.empty(), "no later slice was in flight at the failure");
        std::sort(live.begin(), live.end(), [&](size_t a, size_t b) { return ctx.passes[a].start[0] < ctx.passes[b].start[0]; });
        refused([&] { m.run_pass_stage(ctx, live.front(), ctx.passes[live.front()].ran); }, "a slice after a failed one took its next stage");
        const std::vector<size_t> rest = m.abort_pass(ctx, live.front());
        require(rest.size() + 1 == live.size() && !q.in_flight(), "abandoning the slice after a failed one did not take the rest");
        require(q.length() == 3, "a failed slice did not leave the history where it found it");
        m.reset(q);
        exact(single.prefill(ids), run(SIZE_MAX), "a prompt after a failed slice differs from one device");
        checked += 4;
    }
}

// A tensor split (docs/TENSOR-SPLIT.md, step 2) at width W on a tiny model it divides: one stage of the width against two, bit for bit, through prompts, decode steps, scored rows, a two-sequence pass and a recompute by class.
// Against one device the prompt and the steps hold an F32 bound.
void tensor_groups(size_t W, uint64_t heads, uint64_t kv_heads, uint64_t ff, uint64_t vocab) {
    auto grouped = [W](const gguf::GGUFModel& weights, size_t devices, const std::vector<int>& shares, int ubatch) {
        std::vector<backend::BackendPtr> cpus;
        for (size_t i = 0; i < devices; ++i) {
            cpus.push_back(std::make_shared<backend::CpuBackend>());
            cpus.back()->set_threads(1);
        }
        infer::PlacementRequest request;
        request.names.assign(devices, "cpu");
        request.shares = shares;
        request.ubatch = ubatch;
        request.width = W;
        return infer::place_model(infer::gguf_weights(weights), std::move(cpus), request, infer::ModelOptions{});
    };
    for (bool tied : {true, false}) {
        const auto weights = tiny_qwen_shaped(3, 2 * 128, tied, heads, kv_heads, ff, vocab);
        infer::PlacedModel one_stage = grouped(weights, W, {}, 3), two_stages = grouped(weights, 2 * W, {1, 2}, 3), whole = grouped(weights, W, {}, 13);
        infer::Model& a = *one_stage.model;
        infer::Model& b = *two_stages.model;
        // A group's line gives what each member holds.
        require(one_stage.plan.find(", per member: weight memory ") != std::string::npos && two_stages.plan.find(", per member: weight memory ") != std::string::npos,
                ("a group's placement line does not say its figures are each member's: " + one_stage.plan).c_str());
        auto cpu = std::make_shared<backend::CpuBackend>();
        cpu->set_threads(1);
        infer::Model single(infer::gguf_weights(weights), cpu);
        single.set_ubatch(3);
        const size_t V = a.n_vocab();
        require(b.stage_count() == 2 && b.pipelined() && a.stage_count() == 1, "the groups did not form the stages asked for");
        auto close = [](const std::vector<float>& x, const std::vector<float>& y) {
            bool ok = x.size() == y.size();
            for (size_t i = 0; ok && i < x.size(); ++i) ok = std::fabs(x[i] - y[i]) <= 1e-4f * (1.0f + std::fabs(y[i]));
            return ok;
        };
        const std::vector<float> first = a.prefill(kPrompt);
        exact(first, b.prefill(kPrompt), "two stages of a group differ from one stage on a prompt");
        exact(first, whole.model->prefill(kPrompt), "a prompt in slices of the ubatch differs from the prompt in one pass on a group");
        require(close(first, single.prefill(kPrompt)), "a group's prompt is not one device's within the F32 bound");
        // A group's KV bytes count every member's share, a head replicated on each member that holds it, as its used bytes count the whole history (the kv line of --verbose).
        // One device placed through place_model is the reference, since a bare Model backs its KV blocks otherwise.
        auto lone_cpu = std::make_shared<backend::CpuBackend>();
        lone_cpu->set_threads(1);
        std::vector<backend::BackendPtr> lone{lone_cpu};
        infer::PlacementRequest alone;
        alone.names.assign(1, "cpu");
        alone.ubatch = 3;
        infer::PlacedModel placed = infer::place_model(infer::gguf_weights(weights), std::move(lone), alone, infer::ModelOptions{});
        placed.model->prefill(kPrompt);
        const infer::Model& one = *placed.model;
        const size_t held = W * (kv_heads >= W ? kv_heads / W : 1);
        require(a.kv_allocated_bytes() * kv_heads == one.kv_allocated_bytes() * held && a.kv_peak_bytes() * kv_heads == one.kv_peak_bytes() * held &&
                    a.kv_used_bytes() == one.kv_used_bytes(),
                ("a group's KV bytes are not its members' heads of one device's for the same history: allocated " + std::to_string(a.kv_allocated_bytes()) + " against " +
                    std::to_string(one.kv_allocated_bytes()) + ", " + std::to_string(held) + " of " + std::to_string(kv_heads) + " heads held").c_str());
        for (int t : {7, 9, 3}) {
            const std::vector<float> x = step_row(a, t);
            exact(x, step_row(b, t), "a decode step differs between one and two stages of a group");
            require(close(x, step_row(single, t)), "a group's decode step is not one device's within the F32 bound");
        }
        const std::vector<uint32_t> more{2, 7, 1, 8, 2, 8, 1};
        exact(a.prefill(more), b.prefill(more), "a prompt continuing a history differs between one and two stages of a group");
        std::vector<float> scored;
        a.score(kPrompt, [&](size_t, const float* logits) { scored.insert(scored.end(), logits, logits + V); });
        bool same = true;
        b.score(kPrompt, [&](size_t pos, const float* logits) { same = same && !std::memcmp(logits, &scored[pos * V], V * sizeof(float)); });
        require(same, "a scored row differs between one and two stages of a group");
        a.reset();
        b.reset();
        {
            infer::Sequence sa = a.make_sequence(), ta = a.make_sequence(), sb = b.make_sequence(), tb = b.make_sequence();
            infer::ExecContext xa, xb;
            const infer::BatchEntry ha{&sa, kPrompt.data(), 4, false}, hb{&sb, kPrompt.data(), 4, false};
            a.forward(xa, &ha, 1);
            b.forward(xb, &hb, 1);
            const uint32_t next = 6;
            const infer::BatchEntry ea[2] = {{&sa, &next, 1, true}, {&ta, more.data(), more.size(), true}};
            const infer::BatchEntry eb[2] = {{&sb, &next, 1, true}, {&tb, more.data(), more.size(), true}};
            a.forward(xa, ea, 2);
            b.forward(xb, eb, 2);
            for (size_t r = 0; r < 2; ++r) require(!std::memcmp(xa.logits(r), xb.logits(r), V * sizeof(float)), "a two-sequence pass differs between one and two stages of a group");
            // A pass the group cuts in two parts gives the whole pass's bits, the sums added to each member's residual (tests/cut_passes.hpp).
            const auto longer = tiny_qwen_shaped(3, 512, tied, heads, kv_heads, ff, vocab);
            std::vector<std::shared_ptr<BesideCpu>> beside;
            std::vector<backend::BackendPtr> members;
            for (size_t m = 0; m < W; ++m) {
                beside.push_back(std::make_shared<BesideCpu>());
                members.push_back(beside.back());
            }
            infer::Placement place;
            place.width = W;
            infer::Model cutting(infer::gguf_weights(longer), members, place);
            check_cut_passes(cutting, beside[0]->below);
            require(*beside[0]->sends > 0, "a group whose sums copy beside its work cut no pass");
            // A pass is cut only where its larger part's sum copies beside: the 256-row pass's 128 rows of 8 floats cut just below the bound, and no pass at it.
            for (const size_t below : {size_t(128 * 8), size_t(128 * 8 + 1)}) {
                *beside[0]->below = below;
                *beside[0]->sends = 0;
                check_cut_passes(cutting, beside[0]->below);
                require((*beside[0]->sends > 0) == (below > 128 * 8), below > 128 * 8 ? "a pass whose larger part's sum copies beside was not cut" : "a pass whose larger part's sum does not copy beside was cut");
            }
            // The sums fused with the next entry norm, of the 3 layers' 6 sums all but the last, which gathers; then a cut pass checked with them taken where the pass is whole.
            for (const size_t rows : {size_t(64), size_t(256)}) check_striped_passes(cutting, *beside[0], rows, 5);
            beside[0]->striping->from = 1;
            check_cut_passes(cutting, beside[0]->below);
            *beside[0]->striping = Striping{};
            checked += 9;
        }

        // A history recomputed by class, as a paused request's resume does: a 40-token prompt in slices of 16 and 150 greedy tokens as entries of extent 1 of up to 64 rows.
        // Whole and from a fork at the first block, on one and two stages, it must give the group's own decode.
        a.reset();
        const size_t prompt = 40, steps = 150, bt = cpu->kv_layout().block_tokens;
        std::vector<uint32_t> ids(prompt);
        for (size_t i = 0; i < prompt; ++i) ids[i] = (uint32_t)((i * 11 + 3) % V);
        std::vector<float> want = a.prefill(ids);
        for (size_t t = 0; t < steps; ++t) {
            uint32_t pick = 0;
            for (uint32_t v = 1; v < V; ++v)
                if (want[v] > want[pick]) pick = v;
            ids.push_back(pick);
            want = step_row(a, (int)pick);
        }
        a.reset();
        auto replay = [&](infer::Model& m, infer::Sequence& seq) {
            infer::ExecContext ctx;
            std::vector<float> got;
            while (seq.length() < ids.size()) {
                const size_t at = seq.length();
                const bool generated = at >= prompt;
                const size_t n = generated ? std::min<size_t>(64, ids.size() - at) : std::min<size_t>(16, prompt - at);
                infer::BatchEntry e{&seq, ids.data() + at, n, at + n == ids.size()};
                e.extent = generated ? 1 : prompt;
                m.forward(ctx, &e, 1);
                if (e.want_logits) got.assign(ctx.logits(0), ctx.logits(0) + V);
            }
            return got;
        };
        for (infer::Model* m : {&a, &b}) {
            infer::Sequence full = m->make_sequence();
            exact(replay(*m, full), want, "a history replayed by class on a group differs from its decode");
            infer::Sequence forked = m->fork(full, bt);
            m->reset(full);
            exact(replay(*m, forked), want, "a fork at a block replaying the rest by class on a group differs from its decode");
            m->reset(forked);
            checked += 2;
        }
    }
    // Passes in flight over two stages of the group at P = S, S + 1 and 2S, every row the bytes of one group's.
    const auto weights = tiny_qwen_shaped(4, 2 * 128, W % 2 == 0, heads, kv_heads, ff, vocab);
    for (size_t P : {2, 3, 4}) passes_run(weights, 2, P, (uint32_t)(10000 + 100 * W + P), W);
}

// Qwen3 with each pass_values and mixer call noted by the backend it runs on, 'p' and 'm' in call order.
struct PassValuesCounting final : infer::Architecture {
    explicit PassValuesCounting(std::shared_ptr<const infer::Architecture> b) : base(std::move(b)) {}
    infer::ModelPlan plan(const infer::TensorIndex& t) const override { return base->plan(t); }
    void fill_tables(std::vector<std::vector<float>>& t, const std::vector<infer::TensorView>& sources) const override { base->fill_tables(t, sources); }
    const infer::rope::Policy& rope_policy() const override { return base->rope_policy(); }
    void embed(const infer::Step& s, const uint32_t* ids) const override { base->embed(s, ids); }
    void pass_values(const infer::Step& s) const override {
        note(s, 'p');
        base->pass_values(s);
    }
    void mixer(const infer::Step& s) const override {
        note(s, 'm');
        base->mixer(s);
    }
    void ffn(const infer::Step& s) const override { base->ffn(s); }
    void head(const infer::HeadStep& s) const override { base->head(s); }
    void note(const infer::Step& s, char c) const {
        std::lock_guard<std::mutex> lock(mutex);
        calls[&s.b].push_back(c);
    }
    std::shared_ptr<const infer::Architecture> base;
    mutable std::mutex mutex;
    mutable std::map<const backend::Backend*, std::string> calls;
};

// Every member of every stage takes one pass_values call a pass, before that stage's first mixer, at a layer split of 2 alone and in groups of 2.
void pass_values_once_a_stage() {
    const auto weights = tiny_qwen(3, 2 * 128, true);
    for (size_t W : {size_t(1), size_t(2)}) {
        infer::ModelWeights w = infer::gguf_weights(weights);
        const auto arch = std::make_shared<const PassValuesCounting>(w.arch);
        w.arch = arch;
        std::vector<backend::BackendPtr> cpus;
        for (size_t i = 0; i < 2 * W; ++i) {
            cpus.push_back(std::make_shared<backend::CpuBackend>());
            cpus.back()->set_threads(1);
        }
        infer::PlacementRequest request;
        request.names.assign(2 * W, "cpu");
        request.shares = {1, 2};
        request.ubatch = 3;
        request.width = W;
        infer::PlacedModel placed = infer::place_model(std::move(w), std::move(cpus), request, infer::ModelOptions{});
        require(placed.model->stage_count() == 2, "the counted split did not form two stages");
        placed.model->prefill(kPrompt);
        step_row(*placed.model, 7);
        step_row(*placed.model, 9);
        // Layer 0 runs on the first stage and layers 1 and 2 on the second, so a member's calls repeat "pm" or "pmm" once a pass.
        const auto repeats = [](const std::string& calls, const std::string& unit) {
            if (calls.empty() || calls.size() % unit.size()) return size_t(0);
            for (size_t i = 0; i < calls.size(); ++i)
                if (calls[i] != unit[i % unit.size()]) return size_t(0);
            return calls.size() / unit.size();
        };
        const size_t passes = (kPrompt.size() + 2) / 3 + 2;
        size_t firsts = 0, seconds = 0;
        for (const auto& member : arch->calls) {
            firsts += repeats(member.second, "pm") == passes;
            seconds += repeats(member.second, "pmm") == passes;
        }
        require(arch->calls.size() == 2 * W && firsts == W && seconds == W,
                "pass_values is not called once a pass on every member of a stage before its first mixer");
        ++checked;
    }
}

// Qwen3 with every layer role whole on each member, as an architecture that declares no shards plans its layers.
struct Unsplit final : infer::Architecture {
    explicit Unsplit(std::shared_ptr<const infer::Architecture> b) : base(std::move(b)) {}
    infer::ModelPlan plan(const infer::TensorIndex& t) const override {
        infer::ModelPlan p = base->plan(t);
        for (infer::LayerPlan& layer : p.layers)
            for (infer::Role& role : layer.roles) role.shard = {};
        return p;
    }
    void fill_tables(std::vector<std::vector<float>>& t, const std::vector<infer::TensorView>& sources) const override { base->fill_tables(t, sources); }
    const infer::rope::Policy& rope_policy() const override { return base->rope_policy(); }
    void embed(const infer::Step& s, const uint32_t* ids) const override { base->embed(s, ids); }
    void mixer(const infer::Step& s) const override { base->mixer(s); }
    void ffn(const infer::Step& s) const override { base->ffn(s); }
    void head(const infer::HeadStep& s) const override { base->head(s); }
    std::shared_ptr<const infer::Architecture> base;
};

// Layers that split no role run on no tensor group: the fit and the model refuse a width of 2 by its text, and a width of 1 runs.
void unsplit_layers_refused() {
    const auto weights = tiny_qwen(3, 2 * 128, true);
    const auto unsplit = [&] {
        infer::ModelWeights w = infer::gguf_weights(weights);
        w.arch = std::make_shared<const Unsplit>(w.arch);
        return w;
    };
    const auto cpus = [](size_t n) {
        std::vector<backend::BackendPtr> b;
        for (size_t i = 0; i < n; ++i) {
            b.push_back(std::make_shared<backend::CpuBackend>());
            b.back()->set_threads(1);
        }
        return b;
    };
    const std::string text = "inference: a tensor width of 2 needs layers that split a role over the group, and this model's split none";
    infer::PlacementRequest request;
    request.names.assign(2, "cpu");
    request.width = 2;
    require(refusal([&] { infer::place_model(unsplit(), cpus(2), request, infer::ModelOptions{}); }) == text, "the fit placed unsplit layers on a tensor group");
    infer::Placement placement;
    placement.mixer_device = placement.ffn_device = {0, 0, 0};
    placement.width = 2;
    require(refusal([&] { infer::Model model(unsplit(), cpus(2), placement); }) == text, "a model ran unsplit layers on a tensor group");
    infer::Model alone(unsplit(), cpus(1).front());
    require(alone.prefill(kPrompt).size() == alone.n_vocab(), "unsplit layers did not run on one device");
    checked += 3;
}

// A group cuts a routed model's prompt pass only where its smaller part holds more than 384 rows (Model::kRoutedWholeRows): a pass of 768 rows, cut at 384, is recorded whole and one of 896, cut at 448, is cut.
void routed_cut_floor() {
    const auto moe = tiny_qwen_moe(2, 2048, true);
    std::vector<std::shared_ptr<BesideCpu>> beside;
    std::vector<backend::BackendPtr> members;
    for (size_t m = 0; m < 2; ++m) {
        beside.push_back(std::make_shared<BesideCpu>());
        beside.back()->set_threads(1);
        members.push_back(beside.back());
    }
    infer::Placement place;
    place.width = 2;
    infer::Model model(infer::gguf_weights(moe), members, place);
    for (const size_t rows : {size_t(768), size_t(896)}) {
        std::vector<uint32_t> ids(rows);
        for (size_t i = 0; i < rows; ++i) ids[i] = uint32_t((i * 7 + 3) % 16);
        infer::Sequence seq = model.make_sequence();
        infer::ExecContext ctx;
        const infer::BatchEntry e{&seq, ids.data(), rows, false};
        *beside[0]->sends = 0;
        model.forward(ctx, &e, 1);
        require((*beside[0]->sends > 0) == (rows == 896),
                (std::string("a routed pass of ") + std::to_string(rows) + (rows == 896 ? " rows was recorded whole" : " rows was cut at 384 rows")).c_str());
    }
    checked += 2;
}

// Widths 2, 5, 8 and 16, each on a model whose query heads, KV heads (or their replicas), hidden rows and vocabulary it divides: at 16 each of the 4 KV heads is held by 4 members.
void tensor_widths() {
    tensor_groups(2, 2, 1, 12, 16);
    tensor_groups(5, 10, 5, 20, 20);
    tensor_groups(8, 16, 8, 16, 16);
    tensor_groups(backend::kMaxTensorWidth, 16, 4, 32, 16);
}

// Whether the page at `p` is still the process's to read.
bool mapped(const void* p) {
#if defined(_WIN32)
    MEMORY_BASIC_INFORMATION info{};
    return VirtualQuery(p, &info, sizeof info) && info.State == MEM_COMMIT;
#else
    return msync(const_cast<void*>(p), 1, MS_ASYNC) == 0;
#endif
}

// A tensor group's logits rows are host pages each member imports, and a device keeps imported memory while its buffer lives, so a context must drop every view before the pages.
// A buffer that looks, as it goes, whether its pages are still mapped stands for a member's view.
void context_keeps_logits_pages() {
    struct View : backend::Buffer {
        const void* pages;
        bool* intact;
        View(const void* p, bool* ok) : pages(p), intact(ok) {}
        ~View() override { *intact = *intact && mapped(pages); }
        size_t size() const override { return 4096; }
        const void* host_ptr() const override { return pages; }
    };
    bool intact = true;
    {
        infer::ExecContext ctx;
        ctx.logits_host = core::HostPages(4096);
        ctx.logits_buf = std::make_shared<View>(ctx.logits_host.data(), &intact);
        ctx.member_rows.push_back(ctx.logits_buf);
        ctx.member_rows.push_back(std::make_shared<View>(ctx.logits_host.data(), &intact));
        require(mapped(ctx.logits_host.data()), "the context's logits pages are not mapped while it lives");
    }
    require(intact, "a context freed the host pages of its logits rows before the last buffer that imports them");
    ++checked;
}

// The rows of a pass the fit counts hold a verify's draft rows beside a ubatch and the decode rows.
void fitted_rows_counted() {
    infer::PlacementRequest drafting;
    drafting.ubatch = 512;
    drafting.decode_rows = 16;
    drafting.draft_rows = 64;
    require(infer::fitted_rows(drafting) == 512 + 16 + 64,
            "the fit's rows of a pass do not hold a verify's draft rows");
    drafting.draft_rows = 0;
    drafting.ubatch = 0;
    require(infer::fitted_rows(drafting) == (size_t)infer::kDefaultUbatch + 16, "the fit's rows of a pass without drafts are not a ubatch and the decode rows");
    ++checked;
}

// The fit of a tensor group counts what a member keeps beside its layers: its collective's rows (Backend::collective_bytes_per_row) and, on the head's group, its slice of every logits row, while the host's rows hold the whole vocabulary.
void group_fits() {
    const auto weights = tiny_qwen(3, 2 * 128, true);
    const infer::ModelWeights views = infer::gguf_weights(weights);
    const infer::ModelPlan plan = infer::plan_model(views);
    const infer::ModelOptions options;
    const infer::Footprint whole = infer::footprint(views, plan, options), member = infer::footprint(views, plan, options, 2, 0);
    require(whole.logits_per_row == plan.vocab * sizeof(float) && whole.head_slice_per_row == 0 && member.logits_per_row == whole.logits_per_row &&
                member.head_slice_per_row == plan.vocab / 2 * sizeof(float),
            "a member's footprint does not count its slice of the logits rows beside the host's whole rows");
    auto cpu = std::make_shared<backend::CpuBackend>();
    require(cpu->collective_bytes_per_row(2, plan.residual) == plan.residual * sizeof(float), "the CPU's collective keeps other than its partial rows");
    ++checked;
    const size_t rows = 5, logits = 3;
    auto device = [&](size_t per_member) {
        infer::DeviceBudget d;
        d.name = "d";
        d.collective = [per_member](size_t members, size_t width) { return members * width * per_member; };
        return d;
    };
    const std::vector<infer::DeviceBudget> devices{device(4), device(7)};
    const std::vector<infer::DeviceBudget> group = infer::group_budgets(devices, 2, plan.residual);
    require(group.size() == 1 && group[0].collective_per_row == 2 * plan.residual * 7, "a group's budget does not take its members' largest collective rows");
    const infer::LayerSplit roomy = infer::split_layers(member, group, rows, {}, std::nullopt, 1, logits);
    const infer::LayerSplit::Stage& st = roomy.stages.at(0);
    const size_t without = rows * member.activations_per_row + 64 * member.activation_slots + member.tables + group[0].scratch;
    require(st.other == without + rows * group[0].collective_per_row, "a member's collective rows are not counted beside its activations");
    infer::DeviceBudget lone = group[0];
    lone.collective_per_row = 0;
    require(infer::held_bytes(plan, group[0], 64, 32, 16, 1) == infer::held_bytes(plan, lone, 64, 32, 16, 1) + 16 * group[0].collective_per_row,
            "a held pass of a group is not priced its collective's rows for a step past the ubatch");
    const size_t need = st.weights + st.cache + st.other + logits * member.head_slice_per_row;
    auto fits = [&](size_t bytes) {
        std::vector<infer::DeviceBudget> b = group;
        b[0].bytes = bytes;
        try {
            infer::split_layers(member, b, rows, {}, std::nullopt, 1, logits);
            return true;
        } catch (const std::runtime_error&) {
            return false;
        }
    };
    require(fits(need) && !fits(need - 1), "a group's member is not fitted to its layers, its collective rows and its slice of the logits rows exactly");
    ++checked;
    // The order that keeps every group under one PCI root: given only where a group spans roots and each root holds whole groups.
    using Order = std::vector<size_t>;
    require(infer::one_root_order({"a", "b", "a", "b"}, 2) == Order({0, 2, 1, 3}) && infer::one_root_order({"a", "a", "b", "b"}, 2).empty() &&
                infer::one_root_order({"a", "b", "b", "b"}, 2).empty() && infer::one_root_order({"a", "", "a", "b"}, 2).empty() &&
                infer::one_root_order({"b", "a", "c", "a", "b", "c", "a", "b"}, 4).empty() && infer::one_root_order({"b", "a", "a", "b", "b", "a", "a", "b"}, 4) == Order({0, 3, 4, 7, 1, 2, 5, 6}) &&
                infer::one_root_order({"a", "b"}, 1).empty(),
            "the order that keeps every group under one root is not the roots' devices together, or is given where none helps");
    ++checked;
}

// A server's replies' arena (Model::reserve_passes above one pass in flight) is fitted beside the KV budget, and a reservation that fails gives back what it took.
// Two devices with a budget each, whose allocations past `cap` throw, stand for devices the automatic KV budget fills.
void replies_arena_fitted() {
    struct RoomCpu : SizedDevice {
        size_t cap = SIZE_MAX;
        std::shared_ptr<size_t> live = std::make_shared<size_t>(0);
        int syncs = 0;
        backend::BufferPtr alloc(size_t bytes, backend::Memory where) override {
            if (*live + bytes > cap) throw std::runtime_error("test: allocation past the device's cap");
            backend::BufferPtr b = SizedDevice::alloc(bytes, where);
            *live += bytes;
            auto held = live;
            return backend::BufferPtr(b.get(), [b, held, bytes](backend::Buffer*) mutable { *held -= bytes; b.reset(); });
        }
        void sync() noexcept override { ++syncs; }
    };
    const auto weights = fixture();
    const size_t decode = 512;
    auto place = [&](size_t slots, size_t decode_rows, std::vector<std::shared_ptr<RoomCpu>>* kept = nullptr) {
        std::vector<backend::BackendPtr> two;
        for (int d = 0; d < 2; ++d) {
            auto c = std::make_shared<RoomCpu>();
            c->room = size_t(16) << 20;
            c->set_threads(1);
            if (kept) kept->push_back(c);
            two.push_back(c);
        }
        infer::PlacementRequest request;
        request.names = {"a", "b"};
        request.shares = {1, 1};
        request.ubatch = 4;
        request.slots = slots;
        request.decode_rows = decode_rows;
        request.kv_auto = true;
        return infer::place_model(infer::gguf_weights(weights), two, request, infer::ModelOptions()).model;
    };
    // One slot and two keep the same handoff buffers, so only the replies' arena tells their budgets apart.
    std::vector<std::shared_ptr<RoomCpu>> devs;
    auto model = place(2, decode, &devs);
    require(model->kv_tokens_total() < place(1, decode)->kv_tokens_total(), "the KV budget filled the devices with no room for a server's replies' arena");
    ++checked;
    const size_t rows = model->prefill_batch() + decode;
    std::vector<size_t> base, took;
    for (auto& d : devs) base.push_back(*d->live);
    {
        infer::ExecContext ok;
        model->reserve_passes(ok, 2, rows, rows, decode);
        for (size_t d = 0; d < devs.size(); ++d) took.push_back(*devs[d]->live - base[d]);
    }
    for (size_t d = 0; d < devs.size(); ++d) {
        require(took[d] > 0 && *devs[d]->live == base[d], "a reservation of passes took nothing on a device, or kept it past its context");
        devs[d]->cap = base[d] + took[d] / 2;
        devs[d]->syncs = 0;
    }
    bool refused = false;
    try {
        infer::ExecContext ctx;
        model->reserve_passes(ctx, 2, rows, rows, decode);
    } catch (const std::runtime_error&) { refused = true; }
    require(refused, "a reservation of passes past the devices' memory did not fail");
    for (size_t d = 0; d < devs.size(); ++d)
        require(devs[d]->syncs > 0 && *devs[d]->live == base[d], "a failed reservation of passes kept memory or did not sync a device it used");
    ++checked;
}

// A device that takes each buffer in whole units of 256 KiB, as a GPU allocator takes whole pages.
// The fit must price every buffer as the device takes it, the caches' and a pass's arena among them, or a fit to the room runs the device short.
void rounded_buffers_fit() {
    struct PagedDevice : SizedDevice {
        std::shared_ptr<size_t> live = std::make_shared<size_t>(0);
        static size_t taken(size_t bytes) { return (bytes + (size_t(1) << 18) - 1) >> 18 << 18; }
        std::optional<size_t> memory_available() const override { return room > *live ? room - *live : 0; }
        // The CPU's own product scratch, which a pass takes, is under one unit here.
        size_t memory_kept(size_t) const override { return size_t(1) << 18; }
        size_t allocation_bytes(size_t bytes) const override { return taken(bytes); }
        size_t resident_bytes(uint32_t, size_t, size_t, size_t bytes, bool, bool, backend::MatrixReader) const override { return taken(bytes); }
        backend::BufferPtr charge(backend::BufferPtr b, size_t bytes) {
            const size_t t = taken(bytes);
            if (*live + t > room) throw std::bad_alloc();
            *live += t;
            auto held = live;
            return backend::BufferPtr(b.get(), [b, held, t](backend::Buffer*) mutable { *held -= t; b.reset(); });
        }
        backend::BufferPtr alloc(size_t bytes, backend::Memory where) override {
            backend::BufferPtr b = SizedDevice::alloc(bytes, where);
            return where == backend::Memory::device ? charge(std::move(b), bytes) : b;
        }
        backend::BufferPtr adopt(const void* src, size_t bytes) override { return charge(SizedDevice::adopt(src, bytes), bytes); }
    };
    // 16 KV heads of 4 make a whole context's KV 16 MiB, most of the device, beside weights of a few units.
    const auto weights = tiny_qwen_shaped(2, 32768, true, 16, 16, 64, 16);
    const std::vector<uint32_t> prompt{2, 7, 1, 8};
    // Rooms from one that holds the whole context down, in steps out of phase with the unit; each fit short of its request waits for free memory to settle, so the rooms run at once.
    // A room holding no block beside the rest is refused, and counts for nothing; the check is that no fitted room runs short.
    std::vector<std::future<std::string>> runs;
    for (size_t room = size_t(24) << 20; room > (size_t(2) << 20); room -= (size_t(3) << 18) + (size_t(1) << 12))
        runs.push_back(std::async(std::launch::async, [&weights, &prompt, room]() -> std::string {
            auto device = std::make_shared<PagedDevice>();
            device->room = room;
            device->copying = true;
            device->set_threads(1);
            infer::PlacementRequest request;
            request.names = {"device"};
            infer::PlacedModel placed;
            try {
                placed = infer::place_model(infer::gguf_weights(weights), {device}, request, infer::ModelOptions{});
            } catch (const std::runtime_error&) {
                return "refused";
            } catch (const std::bad_alloc&) {
                return "a fit to a device of " + std::to_string(room) + " bytes that takes whole units ran it short while building";
            }
            try {
                (void)placed.model->prefill(prompt);
            } catch (const std::exception& e) {
                return "a fit to a device of " + std::to_string(room) + " bytes that takes whole units left a prompt's pass no room: " + e.what();
            }
            return placed.model->kv_tokens_total() < 32768 ? "cut" : "whole";
        }));
    size_t fitted = 0;
    for (auto& run : runs) {
        const std::string r = run.get();
        require(r == "refused" || r == "cut" || r == "whole", r.c_str());
        fitted += r == "cut";
    }
    require(fitted > 8, "too few rooms cut the KV budget for the rounding check to mean anything");
    ++checked;
}

// One device that caches experts beside a lookup table kept in host memory: the table takes none of the device's room, so the slots are the ones a layer split over that one device gives.
// On either path the slots fit beside what the split counts for the device.
void cached_slots_beside_lookup() {
    const auto moe = tiny_qwen_moe(4, 2 * 128, true);
    infer::ModelWeights weights = infer::gguf_weights(moe);
    weights.arch = std::make_shared<LookupArchitecture>(weights.arch);
    const size_t columns = 16, table_rows = size_t(1) << 16;
    std::vector<float> table(columns * table_rows);
    const size_t tensor = weights.tensors.size();
    weights.tensors.push_back({"placement.lookup", {columns, table_rows}, quant::GGML_TYPE_F32, reinterpret_cast<const uint8_t*>(table.data()), table.size() * sizeof(float)});
    const auto source = table_source(quant::GGML_TYPE_F32, columns, table_rows, weights.tensors[tensor].data, weights.tensors[tensor].bytes);
    const std::vector<infer::LookupCandidate> candidates{{tensor, source}};
    struct CachingDevice : SizedDevice {
        bool caches_experts() override { return true; }
        size_t memory_kept(size_t) const override { return 0; }
    };
    const auto device = [](size_t room) {
        auto d = std::make_shared<CachingDevice>();
        d->room = room, d->copying = true;
        d->set_threads(1);
        return std::vector<backend::BackendPtr>{d};
    };
    const infer::ModelPlan p = infer::plan_model(weights);
    std::vector<size_t> strides;
    size_t layers = 0, n_expert = 0, expert = 0;
    for (const infer::LayerPlan& layer : p.layers) {
        bool routed = false;
        for (const infer::Role& role : layer.roles)
            if (role.stream == infer::Stream::window && role.tensor) {
                if (!layers) strides.push_back(weights.tensors[*role.tensor].bytes / role.experts), expert += strides.back();
                n_expert = role.experts;
                routed = true;
            }
        layers += routed;
    }
    require(layers == 4 && strides.size() == 3 && n_expert > 1, "the fixture has not four routed layers of three stacks");
    const auto layer_bytes = [&](size_t n) {
        backend::ExpertSlots state;
        state.slots = n, state.n_expert = n_expert;
        return state.words() * sizeof(uint32_t) + n * expert;
    };
    const infer::ModelOptions options;
    const size_t host_room = size_t(1) << 30;
    infer::PlacementRequest request;
    request.names = {"device"};
    request.ubatch = 2;
    request.cpu_moe = -1;
    request.expert_cache = SIZE_MAX;
    request.expert_picks.assign(p.layers.size(), std::vector<uint32_t>(n_expert, 1));
    request.lookup_storage = infer::LookupStorage::host;
    const auto plan_at = [&](size_t room, bool shared) {
        infer::PlacementRequest r = request;
        if (shared) r.shares = {1};
        return infer::plan_placement(weights, device(room), r, options, candidates, false, host_room);
    };
    // What the device holds beside the slots: the plan without the routed stacks, the table in host memory, at the KV budget the placement settled.
    const auto used_of = [&](const infer::PlannedModel& planned, size_t room) {
        infer::ModelWeights stored = weights;
        stored.tensors[tensor].row_source = source;
        infer::store_lookup(stored.tensors[tensor], infer::LookupStorage::host, source);
        const infer::LayerSplit split = infer::split_layers(infer::fit_footprint(stored, infer::device_held_plan(planned.architecture, request), planned.options, request),
                                                            infer::budgets_for(device(room), {"device"}), infer::fitted_rows(request), {}, host_room, request.slots, std::nullopt, 0);
        return split.stages[0].weights + split.stages[0].cache + split.stages[0].other;
    };
    // The room the device takes with its whole KV budget and the one slot a layer its footprint reserves; a search for it by refused plans would wait for the memory to settle at each.
    const size_t wide = size_t(1) << 30, least = used_of(plan_at(wide, true), wide) + layers * layer_bytes(1);
    require(least + n_expert * layers * expert < weights.tensors[tensor].bytes, "the fixture's table is not larger than the device's room");
    for (size_t k = 0; k < n_expert; ++k) {
        const size_t room = least + k * layers * expert + layers * expert / 2;
        std::vector<size_t> slots[2];
        for (const bool shared : {true, false}) {
            std::optional<infer::PlannedModel> planned;
            try {
                planned = plan_at(room, shared);
            } catch (const std::runtime_error& e) {
                require(false, (std::string(shared ? "a split of one device" : "one device") + " with a lookup table in host memory refused its expert slots: " + e.what()).c_str());
            }
            require(planned->lookups == std::vector<infer::LookupStorage>{infer::LookupStorage::host}, "the lookup table did not stay in host memory");
            slots[shared] = planned->placement.expert_slots;
            const size_t used = used_of(*planned, room);
            size_t taken = 0, n = 0;
            for (size_t s : slots[shared]) taken += s ? layer_bytes(s) : 0, n += s;
            require(n >= layers, "a cached layer has no slot");
            require(used + taken <= room, ("the expert slots take more than the device has beside its split: " + std::to_string(n) + " slots in " + std::to_string(room - std::min(room, used)) + " bytes").c_str());
            require(n == layers * n_expert || used + taken + layer_bytes(1) - layer_bytes(0) > room, ("the expert slots leave room for another expert: " + std::to_string(n) + " slots").c_str());
            ++checked;
        }
        require(slots[0] == slots[1], "one device gave other expert slots than a layer split over it");
    }
    // Over two devices a table that stays in host memory at every reading does not stand for the slots, which wait for the memory an ended process gives back.
    const auto two = [&](size_t early, int rise, size_t room) {
        std::vector<backend::BackendPtr> on;
        for (int i = 0; i < 2; ++i) {
            auto d = std::make_shared<CachingDevice>();
            d->room = room, d->early = early, d->rise_after = rise, d->whole = wide, d->copying = true;
            d->set_threads(1);
            on.push_back(d);
        }
        return on;
    };
    infer::PlacementRequest split_request = request;
    split_request.names = {"device 0", "device 1"};
    const auto over_two = [&](size_t early, int rise, size_t room, int& reads) {
        const std::vector<backend::BackendPtr> on = two(early, rise, room);
        const infer::PlannedModel m = infer::plan_placement(weights, on, split_request, options, candidates, false, host_room);
        reads = static_cast<const SizedDevice&>(*on[0]).reads;
        return m;
    };
    int idle_reads = 0, late_reads = 0, short_reads = 0;
    const infer::PlannedModel idle = over_two(0, 0, wide, idle_reads);
    require(idle_reads < infer::kSettleQuiet, ("two idle devices were read " + std::to_string(idle_reads) + " times before expert slots beside a lookup table were placed").c_str());
    // Room for the whole KV budget and one slot a layer fewer than every expert, with less than one expert to spare, on the device that holds the most, so the slots alone depend on the memory that comes back.
    size_t short_room = 0;
    {
        infer::ModelWeights stored = weights;
        stored.tensors[tensor].row_source = source;
        infer::store_lookup(stored.tensors[tensor], infer::LookupStorage::host, source);
        const infer::LayerSplit split = infer::split_layers(infer::fit_footprint(stored, infer::device_held_plan(idle.architecture, split_request), idle.options, split_request),
                                                            infer::budgets_for(two(0, 0, wide), split_request.names), infer::fitted_rows(split_request), {}, host_room, split_request.slots, std::nullopt, 0);
        for (const auto& st : split.stages) short_room = std::max(short_room, st.weights + st.cache + st.other + size_t(st.count) * layer_bytes(n_expert - 1) + expert / 2);
    }
    const auto slots_of = [](const infer::PlannedModel& m) { return std::accumulate(m.placement.expert_slots.begin(), m.placement.expert_slots.end(), size_t(0)); };
    const infer::PlannedModel cut = over_two(0, 0, short_room, short_reads);
    require(cut.options.kv_tokens == idle.options.kv_tokens && cut.lookups == idle.lookups && slots_of(cut) >= layers && slots_of(cut) < slots_of(idle),
            ("the tight devices hold " + std::to_string(slots_of(cut)) + " slots against " + std::to_string(slots_of(idle)) + " or cut the KV budget, so they do not show a wait for the slots alone").c_str());
    require(short_reads >= infer::kSettleQuiet, "expert slots beside a lookup table short of every expert were placed without a wait");
    const infer::PlannedModel late = over_two(short_room, 8, wide, late_reads);
    require(late_reads > infer::kSettleQuiet, ("expert slots beside a lookup table were placed after " + std::to_string(late_reads) + " readings, before an ended process's memory was back").c_str());
    require(late.placement.expert_slots == idle.placement.expert_slots && late.lookups == idle.lookups && late.options.kv_tokens == idle.options.kv_tokens, "expert slots beside a lookup table are not the idle devices' once an ended process's memory is back");
    checked += 4;
    // `auto` without room for the table in host memory takes the storage that leaves less to read for a generated token, the experts without a slot or the table's rows.
    request.lookup_storage = infer::LookupStorage::automatic;
    const size_t table_bytes = weights.tensors[tensor].bytes, every = layers * n_expert * expert;
    const auto chosen = [&](size_t room, size_t host) { return infer::plan_placement(weights, device(room), request, options, candidates, false, host); };
    const auto count = [](const infer::PlannedModel& m) { return std::accumulate(m.placement.expert_slots.begin(), m.placement.expert_slots.end(), size_t(0)); };
    // The room holds the table and one slot a layer, so most experts would be read again.
    const size_t tight = least + table_bytes + layers * expert / 2;
    const auto read_from_file = [&] {
        const infer::PlannedModel beside = chosen(tight, table_bytes / 2);
        require(beside.lookups == std::vector<infer::LookupStorage>{infer::LookupStorage::file}, "a lookup table took the device's room from the expert slots, which leaves more to read a token than its rows");
        require(count(beside) == layers * n_expert, "a lookup table read from its file left an expert without a slot");
        ++checked;
    };
    read_from_file();
    require(source->store_bytes() > 0, "a lookup table read from its file holds no hot rows where the host has room for them");
    // A host budget past the host's free memory gives the hot rows more than it holds, so they give way and every row is read from the file.
    request.host_budget = 4 * table_bytes;
    read_from_file();
    require(source->store_bytes() == 0, "a lookup table read from its file keeps hot rows the host has no room for");
    request.host_budget.reset();
    const infer::PlannedModel roomy = chosen(least + table_bytes + every + (size_t(1) << 20), table_bytes / 2);
    require(roomy.lookups == std::vector<infer::LookupStorage>{infer::LookupStorage::device} && count(roomy) == layers * n_expert, "a device with room for a lookup table and every expert did not hold both");
    // A table `auto` keeps in host memory leaves a tenth of the host's free memory free: the least host memory that holds it is the split's need and that share, where a named `host` takes the need alone.
    const auto left = [](size_t host) { return host - 2 * (host / 20); };
    const auto in_host = [&](size_t host) { return chosen(least + every, host).lookups[0] == infer::LookupStorage::host; };
    size_t under = table_bytes, over = host_room;
    while (over - under > 1) {
        const size_t mid = under + (over - under) / 2;
        (in_host(mid) ? over : under) = mid;
    }
    request.lookup_storage = infer::LookupStorage::host;
    require(chosen(least + every, left(over)).lookups[0] == infer::LookupStorage::host, "a named host storage did not take the host memory that `auto` leaves beside its share");
    require(left(over) < table_bytes + table_bytes / 4, "a lookup table `auto` could keep in host memory went elsewhere with a quarter more than its bytes free");
    checked += 2;
}

// Experts on the host over two devices are placed at the first reading where devices with all their memory free give the same slots, homes and rows held, and the memory is waited for where they do not.
void expert_slots_start_at_once() {
    constexpr size_t L = 12, E = 12;
    gguf::GGUFModel file = tiny_qwen_moe((int)L, 2 * 128, true);
    set_experts(file, E);
    const infer::ModelWeights weights = infer::gguf_weights(file);
    size_t expert = 0;
    for (const infer::TensorView& t : weights.tensors)
        if (t.name.rfind("blk.0.", 0) == 0 && t.name.find("_exps") != std::string::npos) expert += t.bytes / E;
    struct CacheDevice : SizedDevice {
        bool caches_experts() override { return true; }
        size_t memory_kept(size_t) const override { return 0; }
    };
    const size_t roomy = size_t(1) << 28;
    // Six slots a layer on average.
    infer::PlacementRequest request;
    request.names = {"a", "b"};
    request.ubatch = 2;
    request.cpu_moe = -1;
    request.expert_cache = 6 * L * expert;
    // Two devices of `whole` bytes in all that hold `early` free for `rise` reads and `room` after.
    const auto devices = [](size_t early, int rise, size_t room, size_t whole) {
        std::vector<backend::BackendPtr> on;
        for (int d = 0; d < 2; ++d) {
            auto device = std::make_shared<CacheDevice>();
            device->early = early, device->rise_after = rise, device->room = room, device->whole = whole, device->copying = true;
            device->set_threads(1);
            on.push_back(device);
        }
        return on;
    };
    const auto place = [&](size_t early, int rise, size_t room, size_t whole, int& reads) {
        const std::vector<backend::BackendPtr> on = devices(early, rise, room, whole);
        const infer::PlannedModel p = infer::plan_placement(weights, on, request, {}, {}, true, size_t(1) << 40);
        reads = static_cast<const SizedDevice&>(*on[0]).reads;
        return p;
    };
    const auto same = [](const infer::PlannedModel& x, const infer::PlannedModel& y) {
        const infer::Placement &a = x.placement, &b = y.placement;
        return a.mixer_device == b.mixer_device && a.expert_slots == b.expert_slots && a.homes == b.homes && a.held_rows == b.held_rows && a.step_rows == b.step_rows && a.lends == b.lends;
    };
    const auto slots = [](const infer::PlannedModel& m) { return std::accumulate(m.placement.expert_slots.begin(), m.placement.expert_slots.end(), size_t(0)); };
    int idle_reads = 0, held_reads = 0, late_reads = 0, short_reads = 0;
    const infer::PlannedModel idle = place(0, 0, roomy, roomy, idle_reads);
    require(slots(idle) == 6 * L, "two roomy devices did not take the expert slots asked for");
    require(idle_reads < infer::kSettleQuiet, ("two idle devices were read " + std::to_string(idle_reads) + " times before their expert slots were placed, as if their memory had to settle").c_str());
    // Memory another process keeps changes nothing where the slots asked for fit beside it.
    for (const size_t part : {size_t(4), size_t(2)}) {
        const infer::PlannedModel held = place(0, 0, roomy - roomy / part, roomy, held_reads);
        require(same(held, idle) && held_reads < infer::kSettleQuiet, "free memory that stands still and holds the slots asked for was waited for, or changed them");
    }
    // Room for the whole KV budget and four slots a layer, two fewer than asked for, so memory coming back adds slots: it is waited for, and the placement is the idle devices'.
    const infer::LayerSplit split = infer::split_layers(infer::fit_footprint(weights, infer::device_held_plan(idle.architecture, request), idle.options, request),
                                                        infer::budgets_for(devices(0, 0, roomy, roomy), request.names), infer::fitted_rows(request), {}, size_t(1) << 40, request.slots, std::nullopt, 0);
    backend::ExpertSlots state;
    state.slots = 4, state.n_expert = E;
    size_t tight = 0, less = 0, bare = 0;
    for (const auto& st : split.stages) {
        const size_t base = st.weights + st.cache + st.other, words = state.words() * sizeof(uint32_t);
        tight = std::max(tight, base + size_t(st.count) * (words + 4 * expert)), less = std::max(less, base + size_t(st.count) * (words + 2 * expert)), bare += base / 2;
    }
    const infer::PlannedModel late = place(tight, 8, roomy, roomy, late_reads);
    require(same(late, idle) && late_reads > infer::kSettleQuiet, "expert slots were placed before an ended process's memory was back");
    const infer::PlannedModel cut = place(0, 0, tight, roomy, short_reads);
    require(cut.options.kv_tokens == idle.options.kv_tokens && slots(cut) >= L && slots(cut) < 6 * L,
            ("the tight devices cut the KV budget or hold " + std::to_string(slots(cut)) + " slots, so they do not show a wait for the slots alone").c_str());
    require(short_reads >= infer::kSettleQuiet, "expert slots short of those asked for were placed without a wait");
    // Memory another process takes while the wait runs: the slots are those of the room left, and a room of no expert a layer is refused.
    int fallen_reads = 0, left_reads = 0;
    const infer::PlannedModel fallen = place(tight, 8, less, roomy, fallen_reads), left = place(0, 0, less, roomy, left_reads);
    require(fallen_reads > infer::kSettleQuiet && same(fallen, left) && slots(fallen) < slots(cut),
            ("memory that fell during the wait left " + std::to_string(slots(fallen)) + " slots, against " + std::to_string(slots(left)) + " in the room it fell to and " + std::to_string(slots(cut)) + " before").c_str());
    const std::vector<backend::BackendPtr> taken = devices(tight, 8, bare, roomy);
    std::string why;
    try {
        const infer::PlannedModel p = infer::plan_placement(weights, taken, request, {}, {}, true, size_t(1) << 40);
        why = "placed " + std::to_string(slots(p)) + " slots and " + std::to_string(p.options.kv_tokens) + " KV tokens";
    } catch (const std::runtime_error&) {
    }
    require(why.empty() && static_cast<const SizedDevice&>(*taken[0]).reads > infer::kSettleQuiet, ("memory that fell during the wait to less than an expert a layer was not refused after it: " + why).c_str());
    checked += 8;
}

// The experts a load puts in the slots (expert_homes): a device's missing experts go to as few of its layers as keep two thirds of theirs, every other layer is whole, and where they cannot the slots spread over every layer.
void whole_layers_first() {
    constexpr size_t L = 12, E = 12;
    gguf::GGUFModel file = tiny_qwen_moe((int)L, 2 * 128, true);
    set_experts(file, E);
    const infer::ModelWeights weights = infer::gguf_weights(file);
    size_t expert = 0;
    for (const infer::TensorView& t : weights.tensors)
        if (t.name.rfind("blk.0.", 0) == 0 && t.name.find("_exps") != std::string::npos) expert += t.bytes / E;
    struct CacheDevice : SizedDevice {
        bool caches_experts() override { return true; }
    };
    // Two devices of six layers each, or one of twelve, whose slots --expert-cache caps at `slots` a layer on average.
    const auto place = [&](size_t slots, const std::vector<std::vector<uint32_t>>& picks, size_t devices = 2) {
        std::vector<backend::BackendPtr> on;
        for (size_t d = 0; d < devices; ++d) {
            auto device = std::make_shared<CacheDevice>();
            device->room = size_t(1) << 28;
            device->copying = true;
            device->set_threads(1);
            on.push_back(device);
        }
        infer::PlacementRequest request;
        request.names = devices == 2 ? std::vector<std::string>{"a", "b"} : std::vector<std::string>{"a"};
        if (devices == 2) request.shares = {1, 1};
        request.ubatch = 2;
        request.cpu_moe = -1;
        request.expert_cache = slots * L * expert;
        request.expert_picks = picks;
        const infer::Placement p = infer::plan_placement(weights, on, request, {}, {}, true, size_t(1) << 40).placement;
        require(p.homes.size() == L && p.home_cover.size() == (picks.empty() ? 0 : L), "the load leaves the slots of cached layers empty");
        size_t sum[2] = {0, 0}, layers[2] = {0, 0};
        for (size_t l = 0; l < L; ++l) {
            std::vector<char> seen(E, 0);
            for (uint32_t e : p.homes[l]) require(e < E && !seen[e]++, "a layer's homes name an expert twice or one it has not");
            require(p.homes[l].size() == p.expert_slots[l], "a layer's homes do not fill its slots");
            const int d = p.mixer_device[l] - 1;
            sum[d] += p.expert_slots[l], ++layers[d];
        }
        require(layers[0] == L / devices && sum[0] == slots * layers[0] && sum[1] == slots * layers[1], "a device's slots changed in number as its layers took them");
        return p;
    };
    const auto text = [](const std::vector<size_t>& slots) {
        std::string s;
        for (size_t n : slots) s += " " + std::to_string(n);
        return s;
    };
    // The slots a layer where each device's last `k` layers hold `n` and the others every expert.
    const auto last = [&](const infer::Placement& p, size_t k, size_t n) {
        std::vector<size_t> want(L, E);
        size_t left[2] = {k, k};
        for (size_t l = L; l-- > 0;)
            if (left[p.mixer_device[l] - 1]) want[l] = n, --left[p.mixer_device[l] - 1];
        return want;
    };
    // Six experts short on a device: its last two layers give three each. Twelve short: three give four each, a third of theirs.
    infer::Placement p = place(11, {});
    require(p.expert_slots == last(p, 2, 9), ("without a profile the missing experts did not go to each device's last layers:" + text(p.expert_slots)).c_str());
    p = place(10, {});
    require(p.expert_slots == last(p, 3, 8), ("a layer gave more than a third of its experts:" + text(p.expert_slots)).c_str());
    // More short than a third of every layer: the slots stay spread evenly.
    p = place(7, {});
    require(p.expert_slots == std::vector<size_t>(L, 7), ("slots for less than two thirds of the experts were not spread over every layer:" + text(p.expert_slots)).c_str());
    p = place(12, {});
    require(p.expert_slots == std::vector<size_t>(L, E), "slots for every expert left a layer short");
    // With a profile the layers whose least picked experts count the fewest give way, here each device's first two, and of their experts the least picked.
    std::vector<std::vector<uint32_t>> picks(L, std::vector<uint32_t>(E, 100));
    std::vector<size_t> low, want(L, E), found(2, 0);
    for (size_t l = 0; l < L; ++l)
        if (found[p.mixer_device[l] - 1]++ < 2) low.push_back(l), want[l] = 9;
    for (size_t l : low)
        for (uint32_t e = 0; e < 4; ++e) picks[l][2 * e + 1] = e + 1;
    p = place(11, picks);
    require(p.expert_slots == want, ("a profile's least picked experts did not give way:" + text(p.expert_slots)).c_str());
    for (size_t l : low)
        for (uint32_t e : {1u, 3u, 5u}) require(std::find(p.homes[l].begin(), p.homes[l].end(), e) == p.homes[l].end(), "a layer gave up another expert than its least picked");
    const double all = 8 * 1200 + 4 * (800 + 10);
    require(std::abs(p.home_picks - (all - 4 * 6) / all) < 1e-12, "the share of the picks the homes hold is not the profile's");
    // Where no layer can be whole, the most picked experts take the slots, a slot a layer at the least.
    picks.assign(L, std::vector<uint32_t>(E, 1));
    picks[low[0]].assign(E, 50);
    p = place(6, picks);
    require(p.expert_slots[low[0]] == E && std::all_of(p.expert_slots.begin(), p.expert_slots.end(), [](size_t n) { return n > 0; }),
            ("in tight room the most picked experts did not take the slots:" + text(p.expert_slots)).c_str());
    // One device with a profile keeps the most picked experts of every layer, so each layer goes without its one least picked; without a profile its whole layers come first as on a split.
    picks.assign(L, std::vector<uint32_t>(E, 100));
    for (size_t l = 0; l < L; ++l) picks[l][l] = 1;
    p = place(11, picks, 1);
    require(p.expert_slots == std::vector<size_t>(L, 11), ("one device with a profile did not keep the most picked experts of every layer:" + text(p.expert_slots)).c_str());
    for (size_t l = 0; l < L; ++l)
        require(std::find(p.homes[l].begin(), p.homes[l].end(), (uint32_t)l) == p.homes[l].end(), "one device with a profile kept a layer's least picked expert");
    p = place(11, {}, 1);
    require(p.expert_slots == last(p, 3, 8), ("one device without a profile did not put whole layers first:" + text(p.expert_slots)).c_str());
    checked += 9;
}

// Experts kept on the CPU take the devices' free room as slots with no --expert-cache named, on an even split beside a drafter; they stay on the CPU where a device caches none, has room for few, or shares the host's memory.
void slots_without_a_size() {
    constexpr size_t L = 16, E = 12;
    gguf::GGUFModel file = tiny_qwen_moe((int)L, 2 * 128, true);
    set_experts(file, E);
    const infer::ModelWeights weights = infer::gguf_weights(file);
    size_t expert = 0;
    for (const infer::TensorView& t : weights.tensors)
        if (t.name.rfind("blk.0.", 0) == 0 && t.name.find("_exps") != std::string::npos) expert += t.bytes / E;
    std::string late;   // why the devices' probe could not tell
    struct CacheDevice : SizedDevice {
        std::string late;
        bool caches = true, shared = false, whole = false;
        bool caches_experts() override { return caches; }
        std::string cache_undecided() const override { return late; }
        bool partial_expert_caches() const override { return !whole; }
        bool memory_is_host() const override { return shared; }
        size_t memory_kept(size_t) const override { return 0; }
    };
    bool whole_only = false, second = false;
    size_t passes = 0;
    std::shared_ptr<const infer::RouteHeadFile> head;
    const auto planned = [&](size_t devices, size_t room, bool caches, bool shared, int cpu_moe, size_t cache, std::shared_ptr<CacheDevice>* first = nullptr) {
        std::vector<backend::BackendPtr> on;
        infer::PlacementRequest request;
        for (size_t d = 0; d < devices; ++d) {
            auto device = std::make_shared<CacheDevice>();
            device->room = room, device->copying = true, device->caches = caches, device->shared = shared, device->whole = whole_only, device->late = late;
            if (first && !d) *first = device;
            device->set_threads(1);
            on.push_back(device);
            request.names.push_back("d" + std::to_string(d));
        }
        request.ubatch = 2;
        request.cpu_moe = cpu_moe;
        request.expert_cache = cache;
        request.head = head;
        request.slots = passes, request.cached_slots = second, request.decode_rows = passes ? 256 : 0, request.kv_auto = passes > 0;
        return infer::plan_placement(weights, on, request, {}, {}, true, size_t(1) << 40);
    };
    const auto place = [&](size_t devices, size_t room, bool caches, bool shared, int cpu_moe, size_t cache) { return planned(devices, room, caches, shared, cpu_moe, cache).placement; };
    // The plan's experts line, which says why default slots were not taken.
    const auto why = [&](size_t devices, size_t room, bool caches, bool shared, int cpu_moe, size_t cache) {
        const std::string plan = planned(devices, room, caches, shared, cpu_moe, cache).plan;
        const size_t at = plan.find("experts: ");
        return at == std::string::npos ? std::string() : plan.substr(at, plan.find('\n', at) - at);
    };
    const auto held = [](const infer::Placement& p) { return std::accumulate(p.expert_slots.begin(), p.expert_slots.end(), size_t(0)); };
    const size_t roomy = size_t(1) << 28;
    // A server's second pass on one device is planned where the experts take slots there, and not where they stay on the host: its replies' own arena comes out of the automatic KV budget.
    const auto budget = [&](size_t n, bool by_cache, bool caches) {
        passes = n, second = by_cache;
        const infer::PlannedModel p = planned(1, size_t(1) << 22, caches, false, -1, 0);
        passes = 0, second = false;
        return p.options.kv_tokens;
    };
    for (const bool caches : {false, true}) {
        const size_t one = budget(1, false, caches), two = budget(2, false, caches), by = budget(2, true, caches);
        const std::string kv = " (KV tokens beside one pass " + std::to_string(one) + ", two " + std::to_string(two) + ", by the slots " + std::to_string(by) + ")";
        require(two < one, ("a second pass takes no memory of this device, so the check sees nothing" + kv).c_str());
        require(by == (caches ? two : one), ((caches ? "a device with an expert cache was not planned its second pass" : "a device without an expert cache was planned a second pass by default") + kv).c_str());
    }
    const auto taken_or_said = [&](size_t devices, int cpu_moe) {
        const infer::Placement p = place(devices, roomy, true, false, cpu_moe, 0);
        const size_t cached = cpu_moe < 0 ? L : 4;
        require(held(p) == cached * E, ("experts on the CPU took no slots from free device memory: " + std::to_string(held(p)) + " of " + std::to_string(cached * E)).c_str());
        std::vector<size_t> layers(devices, 0);
        for (int d : p.mixer_device) ++layers[(size_t)d - 1];
        for (size_t n : layers) require(n == L / devices, "slots taken by default left the split uneven");
        require(place(devices, roomy, false, false, cpu_moe, 0).expert_slots.empty(), "a device without an expert cache was given slots");
        require(place(devices, roomy, true, true, cpu_moe, 0).expert_slots.empty(), "a device in the host's memory was given slots");
        const std::string taken = why(devices, roomy, true, false, cpu_moe, 0), none = why(devices, roomy, false, false, cpu_moe, 0);
        const std::string shared = why(devices, roomy, true, true, cpu_moe, 0), zero = why(devices, roomy, true, false, cpu_moe, size_t(1) << 20);
        require(!taken.empty() && taken.find("no device slots") == std::string::npos, ("slots taken by default were reported as none: " + taken).c_str());
        require(none.find(", no device slots: d0 caches no experts") != std::string::npos, ("a device without an expert cache did not say why it took no slots: " + none).c_str());
        require(shared.find(", no device slots: d0 shares the host's memory") != std::string::npos, ("a device in the host's memory did not say why it took no slots: " + shared).c_str());
        require(zero.find("no device slots") == std::string::npos, ("a named size was reported as default slots not taken: " + zero).c_str());
    };
    std::vector<std::future<void>> pairs;
    for (const size_t devices : {size_t(1), size_t(4)})
        for (const int cpu_moe : {-1, 4}) pairs.push_back(std::async(std::launch::async, taken_or_said, devices, cpu_moe));
    // A device whose probe could not tell says so, by default in the plan and under a named size in its refusal, not that it has no expert cache.
    for (auto& pair : pairs) pair.get();
    pairs.clear();
    late = "it could not be told";
    for (const size_t devices : {size_t(1), size_t(4)}) {
        const std::string said = why(devices, roomy, false, false, -1, 0);
        require(said.find(", no device slots: d0: it could not be told") != std::string::npos, ("an open probe was not named in the plan: " + said).c_str());
        std::string refused;
        try { place(devices, roomy, false, false, -1, L * expert); }
        catch (const std::runtime_error& e) { refused = e.what(); }
        require(refused == "--expert-cache: it could not be told", ("an open probe was not named in the refusal: " + refused).c_str());
    }
    late.clear();
    // The room a named size of one expert a layer takes, and up to every expert's beside it: few slots leave the experts on the CPU, and most of them do not.
    const size_t least = least_room(roomy, [&](size_t room) {
        place(1, room, true, false, -1, L * expert);
        return true;
    });
    require(place(1, least + L * expert / 2, true, false, -1, 0).expert_slots.empty(), "room for one expert a layer took the experts from the CPU");
    const std::string few = why(1, least + L * expert / 2, true, false, -1, 0);
    require(few.find(", no device slots: the slots leave ") != std::string::npos, ("too few slots left the experts on the CPU without saying why: " + few).c_str());
    const infer::Placement most = place(1, least + L * E * expert / 2, true, false, -1, 0);
    require(held(most) >= L * E / 3 && held(most) < L * E, ("room for half of the experts gave them " + std::to_string(held(most)) + " slots").c_str());
    for (auto& pair : pairs) pair.get();
    // A device of whole caches only leaves that partial fit on the CPU and says why; a whole fit and a named size still take slots.
    whole_only = true;
    const size_t half = least + L * E * expert / 2;
    require(place(1, half, true, false, -1, 0).expert_slots.empty(), "a device of whole caches only took a partial cache by default");
    const std::string part = why(1, half, true, false, -1, 0);
    require(part.find(", no device slots: d0 takes whole expert caches only") != std::string::npos, ("a partial fit passed over did not say why: " + part).c_str());
    // The plan with slots and the one that takes its place wait once between them for two devices' memory to settle (issue 2187).
    std::shared_ptr<CacheDevice> read;
    const infer::Placement passed = planned(2, least / 2 + L * E * expert / 8, true, false, -1, 0, &read).placement;
    require(passed.expert_slots.empty(), "a partial fit over two devices of whole caches only was taken by default");
    require(read->reads >= infer::kSettleQuiet && read->reads < 2 * infer::kSettleQuiet, ("a load that planned twice read a device's free memory " + std::to_string(read->reads) + " times").c_str());
    require(held(place(1, roomy, true, false, -1, 0)) == L * E, "a device of whole caches only took no whole cache by default");
    require(held(place(1, half, true, false, -1, L * E * expert / 2)) > 0, "a named partial cache was refused on a device of whole caches only");
    // A route head changes no slot, and is refused with the reason where its experts take none by default.
    whole_only = false;
    head = std::make_shared<infer::RouteHeadFile>();
    require(place(1, half, true, false, -1, 0).expert_slots == most.expert_slots, "a route head changed the slots taken by default");
    std::string said;
    try {
        planned(1, least + L * expert / 2, true, false, -1, 0);
    } catch (const std::runtime_error& e) {
        said = e.what();
    }
    require(said.find("route head") != std::string::npos && said.find("the slots leave ") != std::string::npos, ("a route head whose experts took no slots was not refused with the reason: " + said).c_str());
    ++checked;
}

// A cut of the slots takes from a short device alone, one by one down to a token's picks a layer: the other device keeps every slot, also those the division gave some of its layers and not others (cut_slots).
void slots_cut_on_the_short_device() {
    constexpr size_t L = 8, E = 12;
    gguf::GGUFModel file = tiny_qwen_moe((int)L, 256, true);
    set_experts(file, E);
    const infer::ModelWeights weights = infer::gguf_weights(file);
    struct CachingDevice : SizedDevice {
        bool caches_experts() override { return true; }
    };
    infer::PlacementRequest request;
    request.names = {"a", "b"};
    request.ubatch = 2;
    request.cpu_moe = -1;
    const auto plan = [&](size_t room) {
        std::vector<backend::BackendPtr> devices;
        for (int d = 0; d < 2; ++d) {
            auto device = std::make_shared<CachingDevice>();
            device->room = room, device->kept = 0, device->copying = true;
            device->set_threads(1);
            devices.push_back(device);
        }
        return infer::plan_placement(weights, devices, request, {}, {}, true, size_t(1) << 40);
    };
    // The slots of the layers of device d, 1 or 2 beside the CPU, and how many layers those are.
    const auto held = [](const infer::PlannedModel& p, int d) {
        std::pair<size_t, size_t> n{0, 0};
        for (size_t l = 0; l < p.placement.expert_slots.size(); ++l)
            if (p.placement.mixer_device[l] == d) n.first += p.placement.expert_slots[l], ++n.second;
        return n;
    };
    const auto odd = [&](const infer::PlannedModel& p) {
        const auto b = held(p, 2);
        return b.second > 1 && b.first >= b.second * E / 2 + 1;
    };
    infer::PlannedModel planned = plan(least_room(size_t(1) << 28, [&](size_t n) { return odd(plan(n)); }));
    const auto a = held(planned, 1), b = held(planned, 2);
    require(planned.expert_leftover && a.second && b.first % b.second, "no plan gave some layers of the second device a slot more than others");
    const std::vector<size_t> before = planned.placement.expert_slots;
    infer::PlacementRequest asked = request;
    asked.expert_cache = planned.expert_cache, asked.expert_leftover = planned.expert_leftover;
    const size_t least = infer::least_slots(planned.architecture, asked, infer::expert_slots(weights, planned.architecture, asked));
    size_t left = a.first;
    while (infer::cut_slots(weights, planned, asked, {0, 1, 0})) {
        require(held(planned, 1).first == --left, "a device short of a byte gave up more than a slot");
        for (size_t l = 0; l < before.size(); ++l)
            require(planned.placement.mixer_device[l] != 2 || planned.placement.expert_slots[l] == before[l], "a device that lacked nothing lost slots to another's cut");
    }
    require(left == least * a.second, "the cut stopped above a token's picks a layer, or went below them");
    ++checked;
}

// Slots taken by default hold a token's picks on every layer also where a routing profile ranks the experts (expert_homes), however uneven its layers are, and after each cut of a short device (cut_slots).
// A named size keeps a slot a layer at the least, and its spread must go below a token's picks here, or the profile would show nothing.
void slots_by_default_keep_a_tokens_picks() {
    constexpr size_t L = 4, E = 8, K = 4;
    gguf::GGUFModel file = tiny_qwen_moe((int)L, 256, true);
    set_experts(file, E);
    for (auto& [key, value] : file.kv)
        if (key == "qwen3moe.expert_used_count") value.u = K;
    const infer::ModelWeights weights = infer::gguf_weights(file);
    struct CachingDevice : SizedDevice {
        bool caches_experts() override { return true; }
        size_t memory_kept(size_t) const override { return 0; }
    };
    infer::PlacementRequest request;
    request.names = {"a"};
    request.ubatch = 2;
    request.cpu_moe = -1;
    // Any expert of an earlier layer is likelier than all of a later one, so the ranks alone would fill the layers in order.
    for (size_t l = 0; l < L; ++l) {
        request.expert_picks.emplace_back(E, uint32_t(100 * (L - l)));
        request.expert_seen.emplace_back(E, 0.9 - 0.1 * double(l));
    }
    const auto least = [](const std::vector<size_t>& slots) { return slots.empty() ? size_t(0) : *std::min_element(slots.begin(), slots.end()); };
    size_t partial = 0, cuts = 0, below = 0;
    for (size_t room = size_t(1) << 14; room < size_t(1) << 22; room += room / 32) {
        auto device = std::make_shared<CachingDevice>();
        device->room = room, device->copying = true;
        device->set_threads(1);
        infer::PlannedModel planned;
        try {
            planned = infer::plan_placement(weights, {device}, request, {}, {}, true, size_t(1) << 40);
        } catch (const std::runtime_error&) {
            continue;   // too little memory for the model itself
        }
        const std::vector<size_t>& slots = planned.placement.expert_slots;
        const size_t total = std::accumulate(slots.begin(), slots.end(), size_t(0));
        if (!total || total == L * E) continue;
        ++partial;
        infer::PlacementRequest asked = request;
        asked.expert_cache = planned.expert_cache, asked.expert_leftover = planned.expert_leftover;
        do {
            require(least(slots) >= K, ("a layer holds " + std::to_string(least(slots)) + " slots taken by default beside a profile, fewer than a token's " + std::to_string(K) + " picks").c_str());
            ++cuts;
        } while (infer::cut_slots(weights, planned, asked, {0, 1}));
        infer::PlacementRequest named = request;
        named.expert_cache = SIZE_MAX;
        below += least(infer::plan_placement(weights, {device}, named, {}, {}, true, size_t(1) << 40).placement.expert_slots) < K;
    }
    require(partial && cuts > partial && below, ("the default's slots beside a profile were partial " + std::to_string(partial) + " times, cut " + std::to_string(cuts - partial) + " times, and a named size's below a token's picks " + std::to_string(below) + " times").c_str());
    ++checked;
}

// A slot frees a member of a tensor group its share of the expert alone, so a cut takes the slots the member that lacks most needs, at once and no more where both lack as much (cut_slots).
void slots_cut_for_a_group_member() {
    constexpr size_t L = 8, E = 64;
    gguf::GGUFModel file = tiny_qwen_moe((int)L, 256, true);
    set_experts(file, E);
    const infer::ModelWeights weights = infer::gguf_weights(file);
    struct CachingDevice : SizedDevice {
        bool caches_experts() override { return true; }
    };
    infer::PlacementRequest request;
    request.names = {"a", "b"};
    request.width = 2;
    request.ubatch = 2;
    request.cpu_moe = -1;
    std::vector<backend::BackendPtr> members;
    for (int d = 0; d < 2; ++d) {
        auto device = std::make_shared<CachingDevice>();
        device->room = size_t(1) << 28, device->kept = 0, device->copying = true;
        device->set_threads(1);
        members.push_back(device);
    }
    const infer::PlannedModel planned = infer::plan_placement(weights, members, request, {}, {}, true, size_t(1) << 40);
    infer::PlacementRequest asked = request;
    asked.expert_cache = planned.expert_cache, asked.expert_leftover = planned.expert_leftover;
    size_t expert = 0;
    infer::expert_slots(weights, planned.architecture, asked, &expert);
    const auto held = [](const infer::PlannedModel& p) { return std::accumulate(p.placement.expert_slots.begin(), p.placement.expert_slots.end(), size_t(0)); };
    require(planned.expert_leftover && expert && expert % 2 == 0 && planned.placement.width == 2 && held(planned) == L * E, "a tensor group with room for every expert did not take them all by default");
    // The slots a cut takes where the two members, 1 and 2 beside the CPU, lack so many shares of an expert.
    const auto gone = [&](size_t first, size_t second) {
        infer::PlannedModel cut = planned;
        const bool some = infer::cut_slots(weights, cut, asked, {0, first * expert / 2, second * expert / 2});
        return some ? held(planned) - held(cut) : size_t(0);
    };
    const size_t one = gone(6, 0), other = gone(0, 6), both = gone(6, 6), uneven = gone(2, 6);
    require(one == 6 && other == 6 && both == 6 && uneven == 6,
            ("a cut for a member short of 6 slots' shares took " + std::to_string(one) + " and " + std::to_string(other) + " slots for one member, " + std::to_string(both) + " for both and " +
             std::to_string(uneven) + " beside one short of 2, not 6 each").c_str());
    checked += 4;
}

// A device whose layers keep recurrent state and no KV gives slots up as any other: a built model whose prompt arena leaves it a byte below its reserve is built again with fewer.
// At a token's picks a layer the build is kept as it is, since a smaller KV budget would free nothing there.
void slots_cut_without_kv() {
    // Experts of 3072 bytes: a layer cut below all its experts takes a state, 1732 bytes at three slots, which a slot has to outweigh as in any real model.
    const gguf::GGUFModel file = tiny35::routed(tiny35::tiny(), 32);
    const infer::ModelWeights weights = infer::gguf_weights(file);
    size_t expert = 0;
    for (const infer::TensorView& t : weights.tensors)
        if (t.name.rfind("blk.0.", 0) == 0 && t.name.find("_exps") != std::string::npos) expert += t.bytes / tiny35::X;
    struct CachingDevice : PagedDevice {
        bool caches_experts() override { return true; }
    };
    struct Built {
        size_t slots, kv, left;
    };
    // The first device takes layer 0 alone, a recurrent one, and its runtime takes `hidden` bytes that no reading showed the fit.
    const auto build = [&](size_t hidden) {
        std::vector<std::shared_ptr<CachingDevice>> devices;
        for (int d = 0; d < 2; ++d) {
            devices.push_back(std::make_shared<CachingDevice>());
            devices.back()->room = size_t(1) << 24, devices.back()->copying = true;
            devices.back()->set_threads(1);
        }
        infer::PlacementRequest request;
        request.names = {"a", "b"};
        request.shares = {1, 3};
        request.ubatch = 2;
        request.cpu_moe = -1;
        request.kv_auto = true;
        infer::PlannedModel planned = infer::plan_placement(weights, {devices[0], devices[1]}, request, {}, {}, false, size_t(1) << 40);
        require(planned.expert_leftover && planned.placement.mixer_device == std::vector<int>({1, 2, 2, 2}) && infer::kv_block_bytes(weights, planned, 64)[1] == 0,
                "the first device does not hold a recurrent layer with slots and no KV");
        devices[0]->hidden = hidden, devices[0]->started = true;
        std::vector<backend::BufferPtr> uploads;
        const infer::AdoptWeight adopt = [&](size_t tensor, backend::Backend& b, const infer::shard::Held*) { return uploads.emplace_back(b.alloc(weights.tensors[tensor].bytes)); };
        infer::PlacedModel placed = infer::build_fitted(weights, std::move(planned), request, adopt, [&] { uploads.clear(); });
        const size_t at = placed.plan.find("expert homes: ");
        return Built{at == std::string::npos ? 0 : std::stoul(placed.plan.substr(at + 14)), placed.model->kv_tokens_total(), *devices[0]->memory_available()};
    };
    const Built whole = build(0);
    const size_t kept = size_t(64) << 10, over = whole.left - kept;
    require(whole.slots == 4 * tiny35::X && whole.left > kept, "the devices do not hold every expert without what their runtimes take");
    const Built cut = build(over + 1), floor = build(over + (tiny35::X - tiny35::K) * expert + kept / 2);
    require(cut.slots < whole.slots && cut.left >= kept && cut.kv == whole.kv,
            ("a recurrent layer's device a byte short kept " + std::to_string(cut.slots) + " of " + std::to_string(whole.slots) + " slots, " + std::to_string(cut.left) + " bytes free and " +
             std::to_string(cut.kv) + " of " + std::to_string(whole.kv) + " KV tokens").c_str());
    require(floor.slots == whole.slots - (tiny35::X - tiny35::K) && floor.left < kept && floor.kv == whole.kv,
            ("a recurrent layer's device short at its fewest slots kept " + std::to_string(floor.slots) + " slots and " + std::to_string(floor.kv) + " of " + std::to_string(whole.kv) + " KV tokens").c_str());
    checked += 2;
}

// A build that a runtime runs short beside slots nobody asked for cuts them to no fewer than a token's picks a layer, keeps the fit's KV budget and builds again, for a generate request and an automatic budget alike.
// Experts read from their file leave a held pass's rows in the slots, so a cut that leaves too few slots halves the rows too (fit_held_rows); experts in host memory leave the rows an arena, which the build counts.
void slots_cut_when_short() {
    constexpr size_t L = 8, E = 12;
    gguf::GGUFModel file = tiny_qwen_moe((int)L, 256, true);
    set_experts(file, E);
    const infer::ModelWeights weights = infer::gguf_weights(file);
    size_t expert = 0;
    for (const infer::TensorView& t : weights.tensors)
        if (t.name.rfind("blk.0.", 0) == 0 && t.name.find("_exps") != std::string::npos) expert += t.bytes / E;
    struct ShortDevice : PagedDevice {
        bool caches_experts() override { return true; }
    };
    const auto held = [](const infer::Placement& p) { return std::accumulate(p.expert_slots.begin(), p.expert_slots.end(), size_t(0)); };
    const auto make = [](size_t room) {
        auto device = std::make_shared<ShortDevice>();
        device->room = room, device->copying = true;
        device->set_threads(1);
        return device;
    };
    const WeightsFile file_of(weights, "slots-cut");
    std::atomic<size_t> halved{0};
    const auto cut = [&](bool automatic, bool from_file) {
        infer::PlacementRequest request;
        request.names = {"device"};
        request.ubatch = 2;
        request.cpu_moe = -1;
        request.kv_auto = automatic;
        const auto plan = [&](size_t room) { return infer::plan_placement(weights, {make(room)}, request, {}, {}, from_file, size_t(1) << 40); };
        // The least room whose slots hold half of the experts.
        const size_t room = least_room(size_t(1) << 28, [&](size_t n) { return held(plan(n).placement) >= L * E / 2; });
        for (const size_t unstated : {size_t(3), size_t(6)}) {
            auto device = make(room);
            infer::PlannedModel planned = infer::plan_placement(weights, {device}, request, {}, {}, from_file, size_t(1) << 40);
            const size_t planned_slots = held(planned.placement), tokens = planned.options.kv_tokens, planned_rows = planned.placement.held_rows;
            // From here the runtime holds slots that no reading showed the fit.
            device->hidden = unstated * L * expert, device->started = true;
            std::vector<backend::BufferPtr> uploads;
            const infer::AdoptWeight adopt = [&](size_t tensor, backend::Backend& b, const infer::shard::Held*) {
                return from_file && &b != device.get() ? file_of.adopt(weights, tensor, b) : uploads.emplace_back(b.alloc(weights.tensors[tensor].bytes));
            };
            std::string failed;
            size_t kv = 0, slots = 0, left = 0;
            try {
                infer::PlacedModel placed = infer::build_fitted(weights, std::move(planned), request, adopt, [&] { uploads.clear(); });
                // Every slot holds a home from the load, as the plan's line counts them.
                const size_t at = placed.plan.find("expert homes: ");
                slots = at == std::string::npos ? 0 : std::stoul(placed.plan.substr(at + 14));
                kv = placed.model->kv_tokens_total();
                left = device->memory_available().value_or(0);
                halved += from_file && placed.model->prefill_batch() < planned_rows;
            } catch (const std::bad_alloc&) {
                failed = "out of memory";
            } catch (const std::runtime_error& e) {
                failed = e.what();
            }
            const std::string what = std::string(automatic ? "an automatic budget" : "a generate request") + " beside " + std::to_string(unstated) + " unstated slots a layer, its experts " + (from_file ? "read from their file" : "in host memory");
            require(failed.empty(), ("slots nobody asked for failed the build of " + what + " on a device short of them: " + failed).c_str());
            require(slots < planned_slots && slots >= L && kv == tokens && left >= device->memory_kept(0),
                    ("a short build of " + what + " kept " + std::to_string(slots) + " of " + std::to_string(planned_slots) + " slots and " + std::to_string(kv) + " of " +
                     std::to_string(tokens) + " KV tokens, " + std::to_string(left) + " bytes free").c_str());
            checked += 2;
        }
    };
    std::vector<std::future<void>> cuts;
    for (const bool automatic : {false, true})
        for (const bool from_file : {false, true}) cuts.push_back(std::async(std::launch::async, cut, automatic, from_file));
    for (std::future<void>& c : cuts) c.get();
    require(halved > 0, "no cut of the slots took rows from a pass that lies in them");
}

// A device that caches experts and runs a slotted step over the host's copies of every expert, recording each step's rows by the layer's slot stack.
struct CachedDevice : SizedDevice {
    std::mutex m_;
    std::map<std::pair<const void*, size_t>, std::vector<size_t>> steps;   // by a layer's first slot stack and its place in that pool, the rows of each slotted step
    bool every = false;                                 // a slotted step ran with a slot for every expert
    size_t per_row = 0;                                 // scratch bytes a routed pass row takes
    size_t scratch_bytes(const backend::PassWidths& w) const override { return w.routed ? w.rows * per_row : 0; }
    CachedDevice() {
        copying = true;
        room = size_t(1) << 28;
    }
    bool caches_experts() override { return true; }
    // A group of these sums on CPUs standing in for its members, since the CPU's collective joins only backends that are the CPU; every buffer here is host memory.
    std::unique_ptr<backend::Collective> join(const std::vector<backend::Backend*>& members, size_t rows, size_t width, bool conv_reads = false) override {
        struct OnCpus final : backend::Collective {
            std::vector<std::shared_ptr<backend::CpuBackend>> cpus;
            std::unique_ptr<backend::Collective> inner;
            backend::Slice partial(size_t member) override { return inner->partial(member); }
            void sum_into(const std::vector<backend::Slice>& residual, size_t rows, size_t width) override { inner->sum_into(residual, rows, width); }
            void sum_in_place(size_t rows, size_t width, const backend::MixShape* next) override { inner->sum_in_place(rows, width, next); }
            void send(size_t lane, size_t base, size_t rows, size_t width, const std::vector<backend::Slice>* residual) override { inner->send(lane, base, rows, width, residual); }
            void finish(size_t lane, size_t base, size_t rows, size_t width) override { inner->finish(lane, base, rows, width); }
            bool copies_beside(size_t floats) const override { return inner->copies_beside(floats); }
            bool sum_norm(const std::vector<backend::Slice>& residual, size_t rows, size_t width, const backend::EntryNorm& e) override { return inner->sum_norm(residual, rows, width, e); }
            void drop() noexcept override { inner->drop(); }
            void wait(size_t back) noexcept override { inner->wait(back); }
        };
        if (members.empty() || members[0] != this) throw std::logic_error("CachedDevice: a collective is joined by its first member");
        auto c = std::make_unique<OnCpus>();
        std::vector<backend::Backend*> stand;
        for (size_t i = 0; i < members.size(); ++i) {
            c->cpus.push_back(std::make_shared<backend::CpuBackend>());
            c->cpus.back()->set_threads(1);
            stand.push_back(c->cpus.back().get());
        }
        c->inner = c->cpus[0]->join(stand, rows, width, conv_reads);
        return c;
    }
    void moe_step(const backend::MoeStep& m, backend::Slice h, backend::Slice y, size_t nin, size_t rows, backend::RowRuns runs, backend::Dtype dtype) override {
        if (!m.slots) return SizedDevice::moe_step(m, h, y, nin, rows, runs, dtype);
        const backend::ExpertSlots& c = *m.slots;
        {
            std::lock_guard<std::mutex> lock(m_);
            steps[{c.stack[0].dst, c.tag}].push_back(rows);
            every = every || c.usable() >= c.n_expert;
        }
        backend::BufferPtr host[3];
        // A group member's stack holds whole experts on the host, of which its entries take their part, here packed one entry an expert as its slots hold them.
        std::vector<uint8_t> packed[3];
        const backend::ExpertShape shape = c.shape();
        for (size_t i = 0; i < 3; ++i) {
            const backend::ExpertSlots::Stack& st = c.stack[i];
            if (st.part.whole) {
                packed[i].resize(c.n_expert * st.stride);
                for (size_t e = 0; e < c.n_expert; ++e)
                    shape.runs(i, 0, st.stride, [&](size_t from, size_t held, size_t n) { std::memcpy(packed[i].data() + e * st.stride + held, st.host + e * shape.part[i].whole + from, n); });
            }
            host[i] = packed[i].empty() ? adopt(st.host, c.n_expert * st.stride) : adopt(packed[i].data(), packed[i].size());
        }
        auto swap = [&](backend::CSlice& s) {
            for (int i = 0; i < 3; ++i)
                if (s.buffer == c.stack[i].dst) {
                    s.buffer = host[i].get();
                    return;
                }
            throw std::runtime_error("CachedDevice: stack buffer not found in ExpertSlots");
        };
        backend::MoeStep u = m;
        u.slots = nullptr;
        swap(u.gate.weight.data);
        swap(u.up.weight.data);
        swap(u.down.data);
        backend::Backend::moe_step(u, h, y, nin, rows, runs, dtype);
    }
    size_t device_allocs = 0;   // device buffers made since the count was cleared
    backend::BufferPtr alloc(size_t bytes, backend::Memory where) override {
        if (where == backend::Memory::device) {
            std::lock_guard<std::mutex> lock(m_);
            ++device_allocs;
        }
        return SizedDevice::alloc(bytes, where);
    }
};

// A split pipelines through offloaded routed layers whose experts the load puts in device slots, every one or part of them, and not through the other offloaded ones, with the bits of one CPU either way.
void cached_experts_pipeline() {
    const auto moe = tiny_qwen_moe(4, 2 * 128, true);
    const infer::ModelOptions options;
    const std::vector<uint32_t> prompt{2, 7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 5, 9};
    auto plain = std::make_shared<backend::CpuBackend>();
    plain->set_threads(1);
    infer::Model single(infer::gguf_weights(moe), plain);
    const std::vector<float> want = single.prefill(prompt);
    const int tokens[] = {3, 14, 1};
    std::vector<std::vector<float>> steps;
    for (int t : tokens) steps.push_back(step_row(single, t));
    auto make_devices = [] {
        std::vector<backend::BackendPtr> v{std::make_shared<CachedDevice>(), std::make_shared<CachedDevice>()};
        for (auto& d : v) d->set_threads(1);
        return v;
    };
    size_t expert_bytes = 0;
    for (const auto& t : infer::gguf_weights(moe).tensors)
        if (t.name.rfind("blk.0.", 0) == 0 && t.name.find("_exps") != std::string::npos) expert_bytes += t.bytes / 4;
    require(expert_bytes > 0, "tiny_qwen_moe has no routed experts");
    // Controls: uncached offloaded layers and --moe-stream-from still cross to the host, so they stay unpipelined.
    {
        infer::PlacementRequest req;
        req.names = {"a", "b"};
        req.shares = {1, 1};
        req.ubatch = 3;
        req.cpu_moe = 2;
        req.expert_auto = false;
        infer::PlacedModel uncached = infer::place_model(infer::gguf_weights(moe), make_devices(), req, options);
        require(!uncached.model->pipelined(), "uncached offloaded layers should not pipeline");
        req.stream_from = 4;
        infer::PlacedModel streamed = infer::place_model(infer::gguf_weights(moe), make_devices(), req, options);
        require(!streamed.model->pipelined(), "streamed offloaded layers should not pipeline");
    }
    // Slots for every expert, over two layers and over all.
    for (const int cpu_moe : {2, -1}) {
        infer::PlacementRequest req;
        req.names = {"a", "b"};
        req.shares = {1, 1};
        req.ubatch = 3;
        req.cpu_moe = cpu_moe;
        req.expert_cache = size_t(1) << 24;
        infer::PlacedModel placed = infer::place_model(infer::gguf_weights(moe), make_devices(), req, options);
        require(placed.model->stage_count() == 2, "cached split did not form two stages");
        require(placed.model->pipelined(), "a layer split whose offloaded layers are cached is not pipelined");
        // The loader fills the slots once the host holds the experts, and until then no pass reads them.
        bool refused = false;
        try { infer::place_model(infer::gguf_weights(moe), make_devices(), req, options).model->prefill(prompt); } catch (const std::logic_error&) { refused = true; }
        require(refused, "a pass read a layer's slots before the load filled them");
        placed.model->fill_homes(placed.model->home_stacks());
        exact(want, placed.model->prefill(prompt), "pipelined prefill with cached experts differs from one CPU");
        require(placed.model->prefill_slices() >= 2, "pipelined prefill with cached experts did not run multiple slices");
        for (size_t i = 0; i < steps.size(); ++i)
            exact(steps[i], step_row(*placed.model, tokens[i]), "step after pipelined prefill with cached experts differs from one CPU");
        infer::ExecContext ctx;
        placed.model->reserve_passes(ctx, 2, 3, 2);
        ++checked;
    }
    // Partial cache (2 of 4 experts a layer), with a routing profile and without: the prompt runs as one held pass, so no cut pulls an evicted expert again.
    for (const bool profiled : {false, true}) {
        infer::PlacementRequest req;
        req.names = {"a", "b"};
        req.shares = {1, 1};
        req.ubatch = 5;
        req.cpu_moe = -1;
        req.expert_cache = 4 * 2 * expert_bytes;
        if (profiled) take_profile(req);
        infer::PlacedModel placed = infer::place_model(infer::gguf_weights(moe), make_devices(), req, options);
        require(placed.model->pipelined(), profiled ? "a partial cache a routing profile fills is not pipelined" : "a partial cache filled without a routing profile is not pipelined");
        placed.model->fill_homes(placed.model->home_stacks());
        exact(want, placed.model->prefill(prompt), "prefill with a partial expert cache differs from one CPU");
        require(placed.model->prefill_slices() == 1,
                    ("partial-slot cached split cut a prompt it holds into " + std::to_string(placed.model->prefill_slices()) + " slices").c_str());
        ++checked;
    }
    // A server's passes in flight when none is asked for: passes evict each other's experts where slots are missing, so an uneven split takes one there, and every other pipelined split one more than its devices.
    struct Split { std::vector<int> shares; bool partial; size_t passes; };
    for (const Split& c : {Split{{1, 1}, true, 3}, Split{{1, 3}, true, 1}, Split{{3, 1}, true, 1}, Split{{1, 3}, false, 3}}) {
        infer::PlacementRequest req;
        req.names = {"a", "b"};
        req.shares.assign(c.shares.begin(), c.shares.end());
        req.ubatch = 5;
        req.cpu_moe = -1;
        req.expert_cache = c.partial ? 4 * 2 * expert_bytes : size_t(1) << 24;
        if (c.partial) take_profile(req);
        const infer::PlacedModel placed = infer::place_model(infer::gguf_weights(moe), make_devices(), req, options);
        require(placed.model->pipelined(), "a cached split for the default passes is not pipelined");
        require(placed.model->default_passes() == c.passes,
                ("a " + std::to_string(c.shares[0]) + "/" + std::to_string(c.shares[1]) + " split " + (c.partial ? "missing experts" : "holding every expert") + " keeps " +
                 std::to_string(placed.model->default_passes()) + " passes in flight, not " + std::to_string(c.passes)).c_str());
        ++checked;
    }
}

// The host's tier is sized as the load starts to fill it, with the rings made: what the host lost since the model was placed is left out, so no expert is read only to be given back.
void tier_sized_as_filled() {
    const auto moe = tiny_qwen_moe(4, 2 * 128, true);
    const infer::ModelWeights weights = infer::gguf_weights(moe);
    const WeightsFile file(weights, "tier-sized");
    size_t expert = 0;
    for (const auto& t : weights.tensors)
        if (t.name.rfind("blk.0.", 0) == 0 && t.name.find("_exps") != std::string::npos) expert += t.bytes / 4;
    struct RingDevice final : CachedDevice {
        std::function<void()> made;
        void ready_frames(const backend::ExpertSlots&) override {
            if (made) made(), made = nullptr;
        }
    };
    const size_t gib = size_t(1) << 30, page = core::page_size();
    size_t room = 8 * gib;
    infer::ModelOptions options;
    options.host_memory = [&] { return std::optional<size_t>(room); };
    infer::PlacementRequest req;
    req.names = {"a"};
    req.ubatch = 5;
    req.cpu_moe = -1;
    req.expert_cache = 4 * 2 * expert;
    take_profile(req);
    auto device = std::make_shared<RingDevice>();
    device->set_threads(1);
    infer::PlacedModel placed = infer::place_model(weights, {device}, req, options, [&](size_t i, backend::Backend& b, const infer::shard::Held*) { return file.adopt(weights, i, b); }, {}, true);
    const size_t frame = (placed.model->tier_counts().frame + page - 1) / page * page, reserve = infer::tier_reserve_for(size_t(8) << 30);
    require(frame && placed.model->tier_counts().warmed == 0, "the tier took frames before the load filled it");
    room = reserve + 5 * frame;
    device->made = [&] { room -= 3 * frame; };   // the ring's own host memory
    placed.model->fill_homes(placed.model->home_stacks());
    const auto c = placed.model->tier_counts();
    require(c.warmed == 2 && c.dropped == 0, ("the load filled " + std::to_string(c.warmed) + " experts of a tier with room for 2").c_str());
    ++checked;
}

// The host's tier beside a file table's store of hot rows takes every frame the host has free while the store is empty, and gives frames back as rows fill it, also in passes that pull no expert, so the two never take the reserve.
// Rows within a server's `budget`, which the tier leaves whole, cost it no frame; on a `host` whose reserve is less than the store may take at once, the tier leaves that step free instead.
void tier_beside_growing_store(size_t budget, size_t host = size_t(8) << 30) {
    const auto moe = tiny_qwen_moe(4, 2 * 128, true);
    infer::ModelWeights weights = infer::gguf_weights(moe);
    struct ReadingArchitecture final : LookupArchitecture {
        using LookupArchitecture::LookupArchitecture;
        void lookup_ids(const infer::Step& s) const override { std::fill_n(s.indices, s.rows * 2, 0u); }
    };
    weights.arch = std::make_shared<ReadingArchitecture>(weights.arch);
    size_t expert = 0;
    std::vector<uint8_t> bytes;
    std::vector<uint64_t> at;
    for (const auto& t : weights.tensors) {
        at.push_back(bytes.size());
        bytes.insert(bytes.end(), t.data, t.data + t.bytes);
        if (t.name.rfind("blk.0.", 0) == 0 && t.name.find("_exps") != std::string::npos) expert += t.bytes / 4;
    }
    const std::filesystem::path path = std::filesystem::temp_directory_path() / ("llmx-tier-store-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".bin");
    std::ofstream(path, std::ios::binary | std::ios::trunc).write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
    {
        std::lock_guard<std::mutex> lock(table_files_lock);
        table_files.push_back(path);
    }
    const auto file = owning_reader(path);
    // The store takes about three experts' bytes once it holds every row.
    const size_t page = core::page_size(), columns = 64, table_rows = host < (size_t(8) << 30) ? size_t(1) << 14 : 3 * ((expert + page - 1) / page * page) / (columns * sizeof(float));
    std::vector<float> table(columns * table_rows, 1.0f);
    const size_t tensor = weights.tensors.size();
    weights.tensors.push_back({"placement.lookup", {columns, table_rows}, quant::GGML_TYPE_F32, reinterpret_cast<const uint8_t*>(table.data()), table.size() * sizeof(float)});
    const auto source = table_source(quant::GGML_TYPE_F32, columns, table_rows, weights.tensors[tensor].data, weights.tensors[tensor].bytes);
    weights.tensors[tensor].row_source = source;
    source->hold(2 * infer::WeightRows::store_bytes_for(table_rows, source->row_bytes()));

    const size_t step = source->store_step(), reserve = std::max(infer::tier_reserve_for(host), step) + budget;
    require((step > infer::tier_reserve_for(host)) == (host < (size_t(8) << 30)), "the row store's step is on the wrong side of the tier's reserve");
    size_t total = host;
    const infer::Model* model = nullptr;
    const auto held = [&] {
        const auto c = model->tier_counts();
        return c.held * ((c.frame + page - 1) / page * page);
    };
    infer::ModelOptions options;
    options.host_memory = [&] { return std::optional<size_t>(total - (model ? held() + source->store_taken() : 0)); };
    infer::PlacementRequest req;
    req.names = {"a"};
    req.ubatch = 5;
    req.cpu_moe = -1;
    req.expert_cache = 4 * 2 * expert;
    take_profile(req);
    if (budget) req.host_budget = budget;
    auto device = std::make_shared<CachedDevice>();
    device->set_threads(1);
    infer::PlacedModel placed = infer::place_model(weights, {device}, req, options, [&](size_t i, backend::Backend& b, const infer::shard::Held*) {
        const auto& t = weights.tensors[i];
        return i == tensor ? nullptr : b.adopt_file(t.data, t.bytes, file, at[i]);
    }, {}, true);
    model = placed.model.get();
    const size_t frame = (model->tier_counts().frame + page - 1) / page * page, frames = 6;
    const auto read = [&](size_t rows) {
        std::vector<uint32_t> ids(rows);
        std::iota(ids.begin(), ids.end(), 0u);
        infer::WeightRows::Scratch scratch(*source, rows);
        source->start(ids.data(), rows, scratch);
        source->finish(scratch);
    };
    if (budget) read(table_rows / 2);
    total = reserve + (budget ? 0 : source->store_taken()) + frames * frame;
    placed.model->fill_homes(placed.model->home_stacks());
    const auto full = model->tier_counts();
    require(full.warmed == frames && full.dropped == 0, ("the load filled " + std::to_string(full.warmed) + " experts of a tier with room for 6 beside a row store of " + std::to_string(source->store_taken()) + " bytes").c_str());

    if (step > infer::tier_reserve_for(host)) {
        ++checked;
        return;
    }
    const size_t before = source->store_taken();
    read(table_rows);
    require(source->store_taken() - before >= (budget ? 1 : 2) * frame, "the row store did not grow by whole frames");
    std::this_thread::sleep_for(std::chrono::milliseconds(1100));   // the tier reads the room once a second
    placed.model->prefill({1, 2, 3});
    if (budget) {
        require(source->store_taken() <= budget && model->tier_counts().dropped == 0, ("rows within the server's host budget cost the tier " + std::to_string(model->tier_counts().dropped) + " experts").c_str());
        ++checked;
        return;
    }
    require(model->tier_counts().dropped >= 2 && model->tier_counts().held > 0 && *options.host_memory() >= reserve,
            ("a tier beside a grown row store leaves " + std::to_string(*options.host_memory()) + " bytes free, under its reserve, after giving back " + std::to_string(model->tier_counts().dropped) + " frames").c_str());
    ++checked;
}

// A prompt of four ubatches over slots that miss experts runs one slotted step a layer over all its rows, so each layer pulls each expert at most once, on one device and over a layer split, and its logits equal those of every expert resident.
// Where the device prices the rows of a step, the pass still holds the prompt and each layer runs its rows in steps.
void prompt_moe_step_per_layer() {
    const auto moe = tiny_qwen_moe(4, 2 * 128, true);
    const infer::ModelOptions options;
    const size_t ubatch = 5;
    std::vector<uint32_t> prompt;
    for (size_t i = 0; i < 4 * ubatch; ++i) prompt.push_back(uint32_t((i * 7 + 2) % 16));
    size_t expert_bytes = 0;
    for (const auto& t : infer::gguf_weights(moe).tensors)
        if (t.name.rfind("blk.0.", 0) == 0 && t.name.find("_exps") != std::string::npos) expert_bytes += t.bytes / 4;
    for (const std::vector<int>& shares : {std::vector<int>{1}, std::vector<int>{1, 1}}) {
        const auto place = [&](size_t cache, std::vector<std::shared_ptr<CachedDevice>>& held, size_t per_row = 0) {
            std::vector<backend::BackendPtr> v;
            held.clear();
            for (size_t i = 0; i < shares.size(); ++i) {
                held.push_back(std::make_shared<CachedDevice>());
                held.back()->per_row = per_row;
                held.back()->set_threads(1);
                v.push_back(held.back());
            }
            infer::PlacementRequest req;
            req.names = shares.size() == 1 ? std::vector<std::string>{"a"} : std::vector<std::string>{"a", "b"};
            req.shares = shares;
            req.ubatch = (int)ubatch;
            req.cpu_moe = -1;
            req.expert_cache = cache;
            take_profile(req);
            infer::PlacedModel placed = infer::place_model(infer::gguf_weights(moe), v, req, options);
            placed.model->fill_homes(placed.model->home_stacks());
            for (auto& d : held) d->steps.clear(), d->device_allocs = 0;
            return placed;
        };
        const std::string where = shares.size() == 1 ? "one device" : "a layer split";
        const auto one_step = [&](const std::vector<std::shared_ptr<CachedDevice>>& devices, const std::string& how) {
            size_t layers = 0;
            bool every = false;
            for (const auto& d : devices) {
                every = every || d->every;
                for (const auto& [stack, rows] : d->steps) {
                    ++layers;
                    require(rows.size() == 1 && rows[0] == prompt.size(), ("a layer on " + where + how + " ran " + std::to_string(rows.size()) +
                                                                           " slotted steps for a prompt of four ubatches, not one over its " + std::to_string(prompt.size()) + " rows").c_str());
                }
            }
            require(!every && layers == 4, ("the prompt on " + where + how + " did not run every layer's slots with fewer slots than experts").c_str());
        };
        std::vector<std::shared_ptr<CachedDevice>> resident_devices, devices, served_devices, first_devices;
        infer::PlacedModel resident = place(size_t(1) << 24, resident_devices);
        const std::vector<float> want = resident.model->prefill(prompt);
        infer::PlacedModel placed = place(4 * 2 * expert_bytes, devices);
        const std::vector<float> got = placed.model->prefill(prompt);
        exact(want, got, ("a prompt over slots that miss experts differs from every expert resident on " + where).c_str());
        one_step(devices, "");
        // The held arena is made at the load, so the held prompt makes no more device buffers than a first pass of one ubatch, which holds nothing.
        infer::PlacedModel first = place(4 * 2 * expert_bytes, first_devices);
        first.model->prefill(std::vector<uint32_t>(prompt.begin(), prompt.begin() + ubatch));
        for (size_t d = 0; d < devices.size(); ++d)
            require(devices[d]->device_allocs <= first_devices[d]->device_allocs, ("a held prompt on " + where + " made " + std::to_string(devices[d]->device_allocs) +
                                                                                   " device buffers in flight, more than a ubatch's " + std::to_string(first_devices[d]->device_allocs)).c_str());
        // Nor does a prompt within the ubatch make the held arena a second time beside the first, nor a scored text, whose every row wants its logits.
        for (const size_t n : {size_t(2), ubatch}) {
            for (const bool scored : {false, true}) {
                std::vector<std::shared_ptr<CachedDevice>> brief_devices;
                infer::PlacedModel brief = place(4 * 2 * expert_bytes, brief_devices);
                const std::vector<uint32_t> ids(prompt.begin(), prompt.begin() + n);
                if (scored) brief.model->score(ids, [](size_t, const float*) {});
                else brief.model->prefill(ids);
                for (size_t d = 0; d < devices.size(); ++d)
                    require(brief_devices[d]->device_allocs <= devices[d]->device_allocs, ((scored ? "a scored text of " : "a prompt of ") + std::to_string(n) + " tokens within the ubatch on " + where + " made " +
                                                                                           std::to_string(brief_devices[d]->device_allocs) + " device buffers beside the held arena, a held prompt " + std::to_string(devices[d]->device_allocs)).c_str());
            }
        }
        // A server's context reserved for the rows a pass holds (Model::prefill_batch) runs the prompt as one held pass, with the same logits.
        infer::PlacedModel served = place(4 * 2 * expert_bytes, served_devices);
        infer::Model& model = *served.model;
        require(model.prefill_batch() >= prompt.size(), ("a server's prompt slice on " + where + " holds " + std::to_string(model.prefill_batch()) + " rows, fewer than the prompt's").c_str());
        infer::Sequence seq = model.make_sequence();
        infer::ExecContext ctx;
        infer::BatchEntry entry{&seq, prompt.data(), prompt.size(), true};
        model.reserve_passes(ctx, 1, model.prefill_batch(), 1);
        model.begin_pass(ctx, 0, &entry, 1, 0);
        for (size_t stage = 0; stage < shares.size(); ++stage) {
            model.prepare_pass_stage(ctx, 0, stage);
            while (!model.record_pass_stage(ctx, 0, stage)) {}
            model.commit_pass_stage(ctx, 0);
        }
        const float* row = model.pass_logits(ctx, 0, 0);
        exact(want, std::vector<float>(row, row + want.size()), ("a server's held pass differs from every expert resident on " + where).c_str());
        model.end_pass(ctx, 0);
        one_step(served_devices, " in a server's pass");
        // A device that prices a routed row's scratch at a tenth of the held rows' share still holds the prompt as one pass and takes each layer's feed-forward in steps of whole ubatches, with the same logits.
        std::vector<std::shared_ptr<CachedDevice>> stepped_devices;
        infer::PlacedModel stepped = place(4 * 2 * expert_bytes, stepped_devices, (size_t(1) << 28) / infer::kHeldShare / (2 * ubatch));
        require(stepped.model->prefill_batch() >= prompt.size(), ("a prompt slice with priced scratch on " + where + " holds " + std::to_string(stepped.model->prefill_batch()) + " rows, fewer than the prompt's").c_str());
        exact(want, stepped.model->prefill(prompt), ("a held pass in feed-forward steps differs from every expert resident on " + where).c_str());
        require(stepped.model->prefill_slices() == 1, ("a held pass in feed-forward steps on " + where + " cut its prompt into " + std::to_string(stepped.model->prefill_slices()) + " slices").c_str());
        size_t stepped_layers = 0;
        for (const auto& d : stepped_devices)
            for (const auto& [stack, rows] : d->steps) {
                ++stepped_layers;
                const size_t step = rows[0];
                bool even = rows.size() >= 2 && step % ubatch == 0 && rows.size() == (prompt.size() + step - 1) / step;
                for (size_t i = 0; even && i < rows.size(); ++i) even = rows[i] == std::min(step, prompt.size() - i * step);
                require(even, ("a layer on " + where + " with priced scratch ran " + std::to_string(rows.size()) + " slotted steps, the first of " + std::to_string(step) + " rows, not its " +
                               std::to_string(prompt.size()) + " rows in two or more steps of whole ubatches").c_str());
            }
        require(stepped_layers == 4, ("the stepped prompt on " + where + " ran the slots of " + std::to_string(stepped_layers) + " layers, not 4").c_str());
        ++checked;
    }
}

// A device that prices a routed row's scratch holds fewer prompt rows, whose scratch growth past the ubatch fits its share of the room, and makes that scratch at the load.
void held_rows_take_priced_scratch() {
    const auto moe = tiny_qwen_moe(4, 2 * 128, true);
    infer::ModelOptions options;
    options.kv_tokens = 64;
    size_t expert_bytes = 0;
    for (const auto& t : infer::gguf_weights(moe).tensors)
        if (t.name.rfind("blk.0.", 0) == 0 && t.name.find("_exps") != std::string::npos) expert_bytes += t.bytes / 4;
    struct PricedDevice final : SizedDevice {
        size_t per_row = 0;   // scratch bytes a routed pass row takes
        PricedDevice() {
            copying = true;
            room = size_t(1) << 26;
        }
        bool caches_experts() override { return true; }
        size_t reserved = 0;   // the most routed rows reserve_scratch made scratch for
        size_t scratch_bytes(const backend::PassWidths& w) const override { return w.routed ? w.rows * per_row : 0; }
        void reserve_scratch(const backend::PassWidths& w) override {
            if (w.routed) reserved = std::max(reserved, w.rows);
        }
    };
    const auto held_rows = [&](size_t per_row) {
        auto d = std::make_shared<PricedDevice>();
        d->per_row = per_row;
        d->set_threads(1);
        infer::PlacementRequest req;
        req.names = {"a"};
        req.ubatch = 2;
        req.cpu_moe = -1;
        req.expert_cache = 4 * 2 * expert_bytes;
        take_profile(req);
        const infer::PlannedModel planned = infer::plan_placement(infer::gguf_weights(moe), std::vector<backend::BackendPtr>{d}, req, options);
        infer::reserve_scratch(infer::gguf_weights(moe), planned, req);
        const size_t step = planned.placement.step_rows;
        require(step >= 2 && step <= planned.placement.held_rows && d->reserved >= step,
                ("the device made scratch for " + std::to_string(d->reserved) + " routed rows at the load against feed-forward steps of " + std::to_string(step) + " rows in a pass of " +
                 std::to_string(planned.placement.held_rows)).c_str());
        return std::pair<size_t, size_t>{planned.placement.held_rows, step};
    };
    const size_t plain = held_rows(0).first, share = (size_t(1) << 26) / infer::kHeldShare, per_row = share / 16;
    require(plain > 32, ("a device that prices no scratch held " + std::to_string(plain) + " prompt rows, not more than 32").c_str());
    // The priced scratch bounds a feed-forward step's rows and no longer the rows a pass holds.
    const auto [priced, step] = held_rows(per_row);
    require(priced == plain && step < priced && (step - 2) * per_row <= share,
            ("a device that prices " + std::to_string(per_row) + " scratch bytes a routed row held " + std::to_string(priced) + " prompt rows in steps of " + std::to_string(step) + " against " +
             std::to_string(plain) + " unpriced and a share of " + std::to_string(share) + " bytes")
                .c_str());
    ++checked;
}

// A held pass's rows lie in the last slots of a pool in runs that never overlap or leave those slots, each on 64 bytes and holding its piece's rows, over the fewest slots that take them.
void rows_lie_in_lent_slots() {
    const auto file = tiny_qwen_moe(4, 2 * 128, true);
    const infer::ModelPlan plan = infer::plan_model(infer::gguf_weights(file), {});
    size_t slots = 0;
    for (size_t s = 0; s < plan.slots.size(); ++s) slots += plan.slots[s] && infer::row_slot(plan, s);
    require(slots > 0, "the routed fixture's plan has no slot that holds a pass's rows");
    size_t cut = 0;
    for (const std::vector<size_t>& strides : {std::vector<size_t>{4096, 4096, 4096}, std::vector<size_t>{3000, 5000, 1100}, std::vector<size_t>{70000, 20000, 20000}})
        for (size_t ubatch : {size_t(1), size_t(4)})
            for (size_t rows = ubatch + 1; rows <= 40; ++rows) {
                const size_t pool = 400, whole = (rows + ubatch - 1) / ubatch * ubatch;
                const infer::RowLayout at = infer::lay_rows(plan, rows, ubatch, strides, pool, pool);
                const std::string what = std::to_string(rows) + " rows in ubatches of " + std::to_string(ubatch);
                require(at.slots && at.slots <= pool, (what + " have no room in 400 slots").c_str());
                std::vector<std::array<size_t, 3>> runs;
                size_t next = 0, bytes = 0, laid = 0;
                for (const auto& piece : at.pieces) {
                    require(piece.base == next && piece.rows == ubatch, (what + " are not cut in order at each ubatch").c_str());
                    next += piece.rows;
                    for (size_t s = 0; s < piece.at.size(); ++s) {
                        if (piece.at[s].first == infer::RowLayout::kArena) continue;
                        require(infer::row_slot(plan, s), (what + ": an arena slot that holds no pass's rows lies in lent slots").c_str());
                        const size_t n = piece.rows * plan.slots[s] * sizeof(float);
                        runs.push_back({piece.at[s].first, piece.at[s].second, piece.at[s].second + n}), bytes += n, ++laid;
                    }
                }
                require(next == whole && laid == slots * (at.pieces.size() - 1), (what + ": the first piece lies in slots, or a later one leaves rows to the arena").c_str());
                cut = std::max(cut, at.pieces.size());
                std::sort(runs.begin(), runs.end());
                for (size_t i = 0; i < runs.size(); ++i) {
                    const auto& [stack, from, to] = runs[i];
                    require(from % 64 == 0 && from >= (pool - at.slots) * strides[stack] && to <= pool * strides[stack], (what + ": a run leaves the lent slots").c_str());
                    require(!i || runs[i - 1][0] != stack || runs[i - 1][2] <= from, (what + ": two runs overlap").c_str());
                }
                require(bytes <= at.slots * (strides[0] + strides[1] + strides[2]), (what + " fit fewer bytes than they take").c_str());
                require(infer::lay_rows(plan, rows, ubatch, strides, pool, at.slots).slots == at.slots && !infer::lay_rows(plan, rows, ubatch, strides, pool, at.slots - 1).slots,
                        (what + " do not take the fewest slots, or take more than may be lent").c_str());
            }
    require(cut > 2, "no rows were cut into three pieces");
    ++checked;
}

// A device whose experts are read from their file keeps no memory for a held pass's rows, and the slots of its cached layers rise by the bytes those rows would have taken; one whose experts lie in host memory lends none.
void lent_rows_leave_slots() {
    // Eight experts a layer, since a layer of two that is not whole has one slot, and a pass's own step keeps that.
    const size_t layers = 8, experts = 8, cap = 6, expert = 3 * 2048;
    auto file = tiny_qwen_moe(int(layers), 2 * 128, true);
    for (auto& [key, value] : file.kv)
        if (key == "qwen3moe.expert_count") value.u = experts;
    for (size_t t = 0; t < file.tensors.size(); ++t) {
        auto& shape = file.tensors[t].ne;
        if (file.tensors[t].name.find("_exps") == std::string::npos && file.tensors[t].name.find("ffn_gate_inp") == std::string::npos) continue;
        shape.back() = experts;
        file.offsets[t] = file.blob.size();
        file.blob.resize(file.blob.size() + std::accumulate(shape.begin(), shape.end(), sizeof(float), [](size_t n, uint64_t d) { return n * size_t(d); }));
    }
    infer::ModelWeights w = infer::gguf_weights(file);
    for (infer::TensorView& t : w.tensors)
        if (t.name.find("_exps") != std::string::npos) t.bytes = experts * expert / 3;
    infer::ModelOptions options;
    options.kv_tokens = 64;
    size_t lends = 0, most = 0;
    struct LendingDevice final : SizedDevice {
        bool caches_experts() override { return true; }
    };
    for (size_t room = size_t(64) << 10; room <= size_t(640) << 10; room += expert) {
        const auto place = [&](bool mapped) -> std::optional<infer::Placement> {
            auto d = std::make_shared<LendingDevice>();
            d->copying = true, d->room = room, d->kept = 0;
            d->set_threads(1);
            infer::PlacementRequest req;
            req.names = {"a"};
            req.ubatch = 2;
            req.cpu_moe = -1;
            req.expert_cache = layers * cap * expert;
            try {
                return infer::plan_placement(w, {d}, req, options, {}, mapped).placement;
            } catch (const std::runtime_error&) {
                return std::nullopt;
            }
        };
        const auto lent = place(true), kept = place(false);
        if (!lent || !kept) continue;
        const auto slots = [](const infer::Placement& p) { return std::accumulate(p.expert_slots.begin(), p.expert_slots.end(), size_t(0)); };
        const size_t a = slots(*lent), b = slots(*kept);
        const std::string what = "in " + std::to_string(room) + " bytes, " + std::to_string(a) + " slots with the rows lent and " + std::to_string(b) + " with them kept: ";
        require(std::count(kept->lends.begin(), kept->lends.end(), 1) == 0, (what + "a device whose experts lie in host memory lends").c_str());
        require(lent->held_rows == kept->held_rows && a >= b, (what + "the rows a pass holds turn on what lends, or lending costs slots").c_str());
        if (!lent->lends.back()) continue;
        require(lent->step_rows == 2, (what + "a step of a lending device is not one ubatch").c_str());
        ++lends, most = std::max(most, a - b);
        const size_t freed = kept->held_kept - lent->held_kept;
        require(a == layers * cap || (a - b + 1) * expert > freed, (what + "the slots do not rise by the " + std::to_string(freed) + " bytes the rows leave").c_str());
    }
    require(lends > 0 && most > 1, "no device lent its slots to a held pass's rows, or none gained more than one");
    ++checked;
}

// A device whose host-visible buffers are host memory (Backend::visible_on_host) holds more prompt rows in the same room, since a held row's handoff and index rows take none of it, and the plan says what they take of the host.
void held_rows_leave_host_buffers() {
    const auto moe = tiny_qwen_moe(4, 2 * 128, true);
    infer::ModelOptions options;
    options.kv_tokens = size_t(1) << 16;
    size_t expert_bytes = 0;
    for (const auto& t : infer::gguf_weights(moe).tensors)
        if (t.name.rfind("blk.0.", 0) == 0 && t.name.find("_exps") != std::string::npos) expert_bytes += t.bytes / 4;
    struct Card final : SizedDevice {
        bool pinned = false, linked = false;
        // A handoff that serves every reader by counts, as a GPU core's does.
        struct Link final : backend::Handoff {
            bool serves(size_t) const override { return true; }
            bool by_events() const override { return false; }
            void begin() override {}
            bool clear() const override { return true; }
            void sent() override {}
            void take(size_t, backend::Buffer&, size_t, const backend::Buffer&, size_t, size_t) override {}
            void taken(size_t) override {}
        };
        std::unique_ptr<backend::Handoff> handoff(const std::vector<backend::Backend*>& readers) override {
            if (linked) return std::make_unique<Link>();
            return SizedDevice::handoff(readers);
        }
        Card() {
            copying = true;
            room = size_t(1) << 26;
        }
        bool caches_experts() override { return true; }
        bool visible_on_host() const override { return pinned; }
    };
    const auto planned = [&](bool pinned, bool linked, size_t rounds, infer::CommitRoom commit) {
        std::vector<backend::BackendPtr> devices;
        for (int i = 0; i < 2; ++i) {
            auto d = std::make_shared<Card>();
            d->pinned = pinned;
            d->linked = linked;
            d->set_threads(1);
            devices.push_back(d);
        }
        infer::PlacementRequest req;
        req.names = {"a", "b"};
        req.shares = {1, 1};
        req.ubatch = 2;
        req.rounds = rounds;
        req.cpu_moe = -1;
        req.expert_cache = 4 * 2 * expert_bytes;
        take_profile(req);
        return infer::plan_placement(infer::gguf_weights(moe), devices, req, options, {}, false, size_t(1) << 40, commit);
    };
    const auto place = [&](bool pinned, bool linked = false, size_t rounds = 1) { return planned(pinned, linked, rounds, {std::nullopt}).placement; };
    const infer::Placement card = place(false), pinned = place(true);
    require(card.held_rows > 2 && card.held_rows < options.kv_tokens, ("devices that keep host-visible buffers held " + std::to_string(card.held_rows) + " prompt rows, not some short of the context").c_str());
    require(pinned.held_rows > card.held_rows, ("devices whose host-visible buffers are host memory held " + std::to_string(pinned.held_rows) + " prompt rows against " + std::to_string(card.held_rows) +
                                                " where the handoff and index rows take the device's room")
                                                   .c_str());
    require(infer::host_experts_line(card).find("of host memory") == std::string::npos && infer::host_experts_line(pinned).find("of host memory") != std::string::npos,
            "the plan names the held rows' host memory where the handoff and index rows leave the devices, and only there");
    // Where a Handoff orders every crossing, a held pass crosses a ubatch at a time, so the handoff buffers stay at the ubatch and the held rows take the host their index rows alone.
    const infer::Placement linked = place(true, true);
    require(linked.held_rows >= pinned.held_rows && linked.held_host < pinned.held_host,
            ("devices whose handoffs order every crossing hold " + std::to_string(linked.held_rows) + " rows with " + std::to_string(linked.held_host) + " bytes of host memory, against " +
             std::to_string(pinned.held_rows) + " rows with " + std::to_string(pinned.held_host) + " where the handoff buffers hold the held rows")
                .c_str());
    // Two stage rounds cross the same way, each device's further buffers a ubatch too.
    const infer::Placement host_rounds = place(true, false, 2), rounds = place(true, true, 2);
    require(rounds.held_rows >= host_rounds.held_rows && rounds.held_host < host_rounds.held_host,
            ("two stage rounds whose handoffs order every crossing hold " + std::to_string(rounds.held_rows) + " rows with " + std::to_string(rounds.held_host) + " bytes of host memory, against " +
             std::to_string(host_rounds.held_rows) + " rows with " + std::to_string(host_rounds.held_host) + " where the handoff buffers hold the held rows")
                .c_str());
    // The commit a load asks for holds that host memory once, as bytes of the host (issue 4171): beside the devices' share it is the split's host part, which is the same with the buffers on the cards, and those bytes.
    for (const size_t n : {size_t(1), size_t(2)}) {
        const auto host_part = [&](bool on_host, infer::PlannedModel& plan) {
            size_t asked = 0;
            plan = planned(on_host, false, n, {size_t(1), [&](size_t bytes) { return asked = bytes; }});
            return core::commit_usable(asked) - plan.commit_devices;
        };
        infer::PlannedModel on_cards, in_host;
        const size_t split = host_part(false, on_cards), with = host_part(true, in_host), held = in_host.placement.held_host;
        // One of two cards sends in one round, through two buffers of F32 rows.
        const size_t past = in_host.placement.held_rows - 2, sent = 2 * past * infer::handoff_width(in_host.architecture) * sizeof(float);
        const std::string what = std::to_string(n) + " rounds with " + std::to_string(past) + " held rows past the ubatch: ";
        require(!on_cards.placement.held_host && (n > 1 ? held > sent : held == sent), (what + std::to_string(held) + " bytes of host memory, against " + std::to_string(sent) + " of one card's two buffers").c_str());
        require(with == split + held, (what + "the commit asked for has " + std::to_string(with) + " bytes for the host, not the split's " + std::to_string(split) + " and the held rows' " + std::to_string(held)).c_str());
        // The devices' share is the split's too, but for what each card keeps for its held rows; a twentieth of the sum may round one byte past that of its parts.
        require(on_cards.placement.expert_slots == in_host.placement.expert_slots, (what + "the two placements differ in their expert slots, so their commits do not compare").c_str());
        const auto beside_rows = [](const infer::PlannedModel& p) { return p.commit_devices - core::device_commit(2 * p.placement.held_kept); };
        const size_t cards = beside_rows(on_cards), hosted = beside_rows(in_host);
        require(std::max(cards, hosted) - std::min(cards, hosted) <= 1,
                (what + "the devices' share has " + std::to_string(hosted) + " bytes beside the rows the cards keep, not the " + std::to_string(cards) + " of the split whose buffers lie on them").c_str());
    }
    // A server's passes are charged the buffers as they are made: of the rows a crossing takes and one wide one a sender, where those are less than the ubatch's.
    size_t width = 0, fitted = 0;
    const auto served = [&](size_t slots, size_t crossing) {
        std::vector<backend::BackendPtr> devices;
        for (int i = 0; i < 2; ++i) {
            auto d = std::make_shared<Card>();
            d->pinned = d->linked = true;
            d->set_threads(1);
            devices.push_back(d);
        }
        infer::PlacementRequest req;
        req.names = {"a", "b"};
        req.shares = {1, 1};
        req.ubatch = 2;
        req.slots = slots;
        req.cpu_moe = -1;
        req.expert_cache = 4 * 2 * expert_bytes;
        take_profile(req);
        fitted = infer::fitted_rows(req);
        if (crossing) req.crossing_bytes = crossing * width * sizeof(float);
        const infer::PlannedModel planned = infer::plan_placement(infer::gguf_weights(moe), devices, req, options);
        width = infer::handoff_width(planned.architecture);
        return planned.placement;
    };
    const infer::Placement whole = served(8, 0), small = served(8, 1), pair = served(2, 1);
    require(whole.held_rows > 2 && whole.crossing_rows == 2 && !whole.wide_rows && small.crossing_rows == 1 && small.wide_rows == fitted,
            "a server's held pass crosses a ubatch at a time, or the one row its buffer holds, a prompt's pass past it in the wide one");
    require(pair.crossing_rows == 2 && !pair.wide_rows, "two passes in flight keep their buffers of a ubatch where small ones and a wide one take no less");
    require(whole.passes_host - small.passes_host == (8 - fitted) * width * sizeof(float),
            ("eight buffers of one row less and a wide one take " + std::to_string(whole.passes_host - small.passes_host) + " bytes less, not " + std::to_string((8 - fitted) * width * sizeof(float))).c_str());
    ++checked;
}

// A held pass stages its lookup rows over every row it holds (Model::ensure), so the held rows past the ubatch are charged the lookup rows and ids a pass keeps on the host.
void held_rows_price_lookups() {
    const size_t row_bytes = 4096, ubatch = 3, past = 100;
    infer::Footprint fit;
    fit.layers.resize(2);
    fit.cache = {0, 0};
    fit.lookups.resize(2);
    fit.lookups[0] = {2, row_bytes, 0};
    auto device = [](size_t bytes) {
        infer::DeviceBudget d;
        d.name = "device";
        d.bytes = bytes;
        return d;
    };
    const std::vector<infer::DeviceBudget> devices{device(size_t(1) << 24), device(size_t(1) << 24)};
    const infer::LayerSplit split = infer::split_layers(fit, devices, ubatch, {1, 1}, size_t(1) << 30, 1, size_t(0));
    const infer::ModelPlan plan{};
    const infer::PlacementRequest request;
    const size_t host = infer::held_host(plan, request, split, devices, ubatch + past, ubatch);
    require(host >= past * 2 * row_bytes, ("a held pass of " + std::to_string(past) + " rows past the ubatch over a layer of 2 lookup rows a token is charged " + std::to_string(host) +
                                           " bytes of host memory, under the " + std::to_string(past * 2 * row_bytes) + " of the rows it stages")
                                              .c_str());
    require(split.stages[0].lookup_rows == std::vector<size_t>{2 * row_bytes} && split.stages[1].lookup_rows.empty(),
            ("the stage that runs the lookup layer stages " + std::to_string(split.stages[0].lookup_rows.size()) + " layers' rows and the other " + std::to_string(split.stages[1].lookup_rows.size())).c_str());
    ++checked;
}

// A held pass's lookup scratch is charged as WeightRows::Scratch and the device allocate it, at rows that fill no page: whole pages of rows, every array a row, and a buffer as the device rounds it.
void held_lookups_priced_as_allocated() {
    const size_t row_bytes = 1024, ubatch = 3, rows = 6, page = core::page_size(), unit = 4096;
    infer::Footprint fit;
    fit.layers.resize(2);
    fit.cache = {0, 0};
    fit.lookups.resize(2);
    fit.lookups[0] = {1, row_bytes, 0};
    auto device = [&](size_t bytes) {
        infer::DeviceBudget d;
        d.name = "device";
        d.bytes = bytes;
        d.allocated = [=](size_t n) { return (n + unit - 1) / unit * unit; };
        return d;
    };
    const std::vector<infer::DeviceBudget> devices{device(size_t(1) << 24), device(size_t(1) << 24)};
    const infer::LayerSplit split = infer::split_layers(fit, devices, ubatch, {1, 1}, size_t(1) << 30, 1, size_t(0));
    const infer::ModelPlan plan{};
    const infer::PlacementRequest request;
    const auto pages = [&](size_t n) { return (n + page - 1) / page * page; };
    // A row's keys, remap, unique id, held flag and span in the scratch, then its id in the pass.
    const size_t arrays = sizeof(uint64_t) + sizeof(size_t) + sizeof(uint32_t) + 1 + (sizeof(uint64_t) + sizeof(uint8_t*) + sizeof(size_t)) + sizeof(uint32_t);
    // Two stages run layers, so two passes are in flight.
    const size_t want = 2 * (pages(rows * row_bytes) - pages(ubatch * row_bytes) + (rows - ubatch) * arrays);
    const size_t host = infer::held_host(plan, request, split, devices, rows, ubatch);
    require(host == want, ("a held pass of " + std::to_string(rows) + " rows at a ubatch of " + std::to_string(ubatch) + " over a layer of one " + std::to_string(row_bytes) + "-byte lookup row a token is charged " + std::to_string(host) +
                           " bytes of host memory, and its two passes' scratch takes " + std::to_string(want) + " more than the fitted rows'")
                              .c_str());
    const size_t grown = devices[0].allocated(rows * row_bytes) - devices[0].allocated(ubatch * row_bytes), charged = infer::held_lookups(split.stages[0], devices[0], rows, ubatch);
    require(charged == grown, ("the stage that runs the lookup layer is charged " + std::to_string(charged) + " bytes for the held rows' staging, and the device's buffer grows by " + std::to_string(grown)).c_str());
    infer::LayerSplit other = split;
    other.lookups.at(0).row_bytes += 1;
    require(!(other == split), "two splits that differ in the host's lookup bytes a row compare equal");
    other = split;
    other.stages[0].lookup_rows.at(0) += 1;
    require(!(other == split), "two splits that differ in a stage's lookup bytes a row compare equal");
    ++checked;
}

// A device that keeps every layer's values in one buffer, apart from their keys, is charged that buffer with a room a layer, as it allocates it; one that does not, a buffer a layer.
void values_apart_priced_as_allocated() {
    const size_t unit = size_t(2) << 20, room = size_t(128) << 10;
    for (const auto& [values, apart_units] : {std::pair(unit, size_t(4)), std::pair(unit - room, size_t(3)), std::pair(unit - room + 4, size_t(4)), std::pair(unit / 2, size_t(2))}) {
        infer::Footprint fit;
        fit.layers.resize(4);
        fit.cache = {2 * values, 2 * values, 0, 2 * values};
        fit.cache_buffers = {{values, values}, {values, values}, {}, {values, values}};
        fit.cache_values = {values, values, 0, values};
        for (const bool apart : {false, true}) {
            infer::DeviceBudget d;
            d.name = "device";
            d.bytes = size_t(1) << 30;
            d.allocated = [=](size_t n) { return (n + unit - 1) / unit * unit; };
            d.value_room = apart ? room : 0;
            const size_t cache = infer::split_layers(fit, {d}, 1, {1}, size_t(1) << 30, 1, size_t(0)).stages[0].cache, want = (3 + (apart ? apart_units : 3)) * unit;
            require(cache == want, ("three layers of " + std::to_string(values) + " bytes of values " + (apart ? "placed apart" : "in buffers of their own") + " are charged " + std::to_string(cache) + " bytes with their keys, not " + std::to_string(want)).c_str());
        }
    }
    ++checked;
}

// A reading whose bytes no allocation unit gives leaves the small one at the 2 MiB of a failed reading, here beside large pages of 64 KiB.
// Held rows' lookup staging grown past a mebibyte is still priced as growth, and no size is priced under a smaller one.
void disturbed_units_price_held_rows() {
    using Units = backend::AllocationUnits;
    Units units;
    const std::string moved = units.probe([](size_t bytes, size_t) { return bytes <= Units::kLargeFrom ? size_t(4096 + 64) : Units::kLargeFrom + (size_t(64) << 10); });
    require(moved.find("4 bytes took 4160,") != std::string::npos, "a reading that gave no unit is not told");
    require(Units().probe([](size_t bytes, size_t) { return bytes <= Units::kLargeFrom ? size_t(4096) : Units::kLargeFrom + (size_t(64) << 10); }).empty(), "two readings that gave their units are told");
    const size_t row_bytes = 1024, ubatch = 512, rows = 3 * ubatch;
    infer::DeviceBudget device;
    device.allocated = [&](size_t bytes) { return units.rounded(bytes); };
    infer::LayerSplit::Stage stage;
    stage.lookup_rows = {row_bytes, row_bytes};
    const size_t charged = infer::held_lookups(stage, device, rows, ubatch), grown = 2 * (rows - ubatch) * row_bytes;
    require(charged == grown, ("two lookup layers' staging grows by " + std::to_string(grown) + " bytes for the held rows and is charged " + std::to_string(charged)).c_str());
    for (size_t bytes = 1, last = 0; bytes < size_t(8) << 20; bytes += 4093) {
        const size_t taken = units.rounded(bytes);
        require(taken >= last && taken >= bytes, ("a buffer of " + std::to_string(bytes) + " bytes is priced at " + std::to_string(taken) + ", and a smaller one at " + std::to_string(last)).c_str());
        last = taken;
    }
    ++checked;
}

// A tensor group with experts on the CPU runs them through slots on every member, each member its shard of every slotted expert, with the bits of the group holding every expert (docs/TENSOR-SPLIT.md, section 4.6).
// Two slots a layer of four, with a routing profile and without, and no --expert-cache, which gives the slots what fits; devices that keep no expert cache are refused by the flag's name.
void group_expert_slots() {
    const auto moe = tiny_qwen_moe(4, 2 * 128, true);
    const infer::ModelOptions options;
    const std::vector<uint32_t> prompt{2, 7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 5, 9};
    const auto members = [] {
        std::vector<backend::BackendPtr> v{std::make_shared<CachedDevice>(), std::make_shared<CachedDevice>()};
        for (auto& d : v) d->set_threads(1);
        return v;
    };
    infer::PlacementRequest resident;
    resident.names = {"a", "b"};
    resident.width = 2;
    resident.ubatch = 5;
    // --expert-cache counts whole experts of the largest cached layer, the stacks' last dimension (expert_slots); one slot a layer of the two experts misses, and none given holds both.
    std::map<std::string, size_t> layer_bytes;
    for (const auto& t : infer::gguf_weights(moe).tensors)
        if (t.name.rfind("blk.", 0) == 0 && t.name.find("_exps") != std::string::npos) layer_bytes[t.name.substr(0, t.name.find('.', 4))] += t.bytes / t.shape.back();
    size_t expert_bytes = 0;
    for (const auto& [name, bytes] : layer_bytes) expert_bytes = std::max(expert_bytes, bytes);
    struct Case { size_t cache; bool profiled; size_t slots; };
    const Case cases[] = {{4 * expert_bytes, false, 1}, {4 * expert_bytes, true, 1}, {0, false, 2}};
    const auto request = [&](const Case& c) {
        infer::PlacementRequest req = resident;
        req.cpu_moe = -1;
        req.expert_cache = c.cache;
        if (c.profiled) req.expert_picks.assign(4, {5, 4, 3, 2});
        return req;
    };
    // The placement first, so a refusal of the group names itself before any model is made.
    for (const Case& c : cases) {
        infer::Placement p;
        try {
            p = infer::plan_placement(infer::gguf_weights(moe), members(), request(c), options).placement;
        } catch (const std::runtime_error& e) {
            require(false, (std::string("a tensor group refused experts on the CPU through device slots: ") + e.what()).c_str());
        }
        std::string kept;
        for (size_t n : p.expert_slots) kept += " " + std::to_string(n);
        require(p.width == 2 && p.expert_slots == std::vector<size_t>(4, c.slots),
                ("a tensor group with experts on the CPU did not keep " + std::to_string(c.slots) + " slots a layer on its members, width " + std::to_string(p.width) + ", slots" + kept).c_str());
        ++checked;
    }
    infer::PlacedModel whole = infer::place_model(infer::gguf_weights(moe), members(), resident, options);
    const std::vector<float> want = whole.model->prefill(prompt);
    const int tokens[] = {3, 14, 1};
    std::vector<std::vector<float>> steps;
    for (int t : tokens) steps.push_back(step_row(*whole.model, t));
    for (const Case& c : cases) {
        infer::PlacedModel placed = infer::place_model(infer::gguf_weights(moe), members(), request(c), options);
        placed.model->fill_homes(placed.model->home_stacks());
        exact(want, placed.model->prefill(prompt), "a tensor group's prefill through expert slots differs from the group holding every expert");
        for (size_t i = 0; i < steps.size(); ++i)
            exact(steps[i], step_row(*placed.model, tokens[i]), "a tensor group's step through expert slots differs from the group holding every expert");
        ++checked;
    }
    // Each member offers its own copies of the marked matrices for a repack, the router of a layer whose experts lie on the host among them.
    struct OfferedDevice : CachedDevice {
        std::vector<std::pair<size_t, size_t>> offered;   // inputs and rows
        bool repack_matrix(backend::WeightView, size_t nin, size_t nout, backend::MatrixReader) override { return offered.emplace_back(nin, nout), true; }
    };
    const auto first = std::make_shared<OfferedDevice>(), second = std::make_shared<OfferedDevice>();
    for (const auto& d : {first, second}) d->set_threads(1);
    infer::ModelWeights marked = infer::gguf_weights(moe);
    marked.arch = std::make_shared<MarkedArch>(marked.arch);
    std::pair<size_t, size_t> router;
    for (const infer::TensorView& t : marked.tensors)
        if (t.name == "blk.0.ffn_gate_inp.weight") router = {size_t(t.shape[0]), size_t(t.shape[1])};
    const infer::PlacedModel offering = infer::place_model(marked, {first, second}, request(cases[0]), options);
    const auto routers = [&](const OfferedDevice& d) { return (size_t)std::count(d.offered.begin(), d.offered.end(), router); };
    require(routers(*first) >= 4 && routers(*second) == routers(*first) && second->offered.size() == first->offered.size(),
            ("a tensor group's members do not offer the same matrices for a repack: " + std::to_string(first->offered.size()) + " with " + std::to_string(routers(*first)) + " routers, then " +
             std::to_string(second->offered.size()) + " with " + std::to_string(routers(*second))).c_str());
    ++checked;
    for (const int cpu_moe : {1, -1}) {
        const std::string flag = cpu_moe < 0 ? "--cpu-moe" : "--n-cpu-moe";
        infer::PlacementRequest req = resident;
        req.cpu_moe = cpu_moe;
        std::string why;
        try { infer::plan_placement(infer::gguf_weights(moe), {std::make_shared<HostMemoryDevice>(), std::make_shared<HostMemoryDevice>()}, req, options); }
        catch (const std::runtime_error& e) { why = e.what(); }
        require(why == flag + ": a tensor group runs the experts it leaves on the CPU through device slots, and its devices keep no expert cache",
                ("a tensor group whose devices keep no expert cache was not refused by the flag's name: " + why).c_str());
        ++checked;
    }
}

// A tensor group's experts on the CPU have one default plan, the one through slots that hold a token's picks, also where those slots cut a named KV budget; what would need a plan without slots is refused by name.
void group_slots_by_default() {
    constexpr size_t L = 8, E = 64, picks = 32, tokens = 8192;
    gguf::GGUFModel file = tiny_qwen_moe((int)L, tokens, true);
    set_experts(file, E);
    for (auto& [key, value] : file.kv)
        if (key == "qwen3moe.expert_used_count") value.u = picks;
    const infer::ModelWeights weights = infer::gguf_weights(file);
    struct GroupDevice : SizedDevice {
        bool partial = true, shared = false;
        bool caches_experts() override { return true; }
        bool partial_expert_caches() const override { return partial; }
        bool memory_is_host() const override { return shared; }
    };
    infer::PlacementRequest request;
    request.names = {"a", "b"};
    request.width = 2;
    request.ubatch = 2;
    request.cpu_moe = -1;
    infer::ModelOptions options;
    options.kv_tokens = tokens;
    const auto plan = [&](size_t room, const infer::PlacementRequest& req, bool partial = true, bool shared = false) {
        std::vector<backend::BackendPtr> members;
        for (int d = 0; d < 2; ++d) {
            auto device = std::make_shared<GroupDevice>();
            device->room = room, device->kept = 0, device->copying = true, device->partial = partial, device->shared = shared;
            device->set_threads(1);
            members.push_back(device);
        }
        return infer::plan_placement(weights, members, req, options, {}, true, size_t(1) << 40);
    };
    const auto kv = [](const infer::PlannedModel& p) { return infer::kv_tokens(p.architecture, p.options); };
    infer::PlacementRequest slotted = request, single = request;
    slotted.expert_cache = single.expert_cache = SIZE_MAX, slotted.expert_leftover = true;
    // The least room the picks' slots fit in cuts the KV budget, and a slot a layer there leaves more of it.
    const size_t roomy = size_t(1) << 28, room = least_room(roomy, [&](size_t n) { return plan(n, slotted), true; });
    const infer::PlannedModel want = plan(room, slotted), more = plan(room, single);
    require(want.kv_cut && kv(more) > kv(want) && want.placement.expert_slots.size() == L && *std::min_element(want.placement.expert_slots.begin(), want.placement.expert_slots.end()) >= picks,
            ("the picks' slots do not cut the KV budget below what a slot a layer leaves: " + std::to_string(kv(want)) + " and " + std::to_string(kv(more)) + " tokens").c_str());
    // Every arm is asked before one is judged, so a failure names all that are wrong.
    std::string wrong;
    const infer::PlannedModel got = plan(room, request);
    if (got.placement.expert_slots != want.placement.expert_slots || kv(got) != kv(want) || !got.expert_leftover || got.plan.find("no device slots") != std::string::npos)
        wrong += "; a named KV budget the picks' slots cut: " + std::to_string(kv(got)) + " tokens, not " + std::to_string(kv(want)) + ", " + infer::host_experts_line(got.placement) +
                 (got.plan.find("no device slots") == std::string::npos ? "" : ", said to have no device slots");
    const std::string needs = "--cpu-moe: a tensor group runs the experts it leaves on the CPU through device slots, and ";
    const auto refused = [&](const char* arm, size_t at, const infer::PlacementRequest& req, bool partial, bool shared, const std::string& why) {
        std::string said = "it was planned";
        try {
            plan(at, req, partial, shared);
        } catch (const std::runtime_error& e) {
            said = e.what();
        }
        if (said != needs + why) wrong += std::string("; ") + arm + ": " + said;
    };
    infer::PlacementRequest none = request;
    none.expert_auto = false;
    refused("devices of whole caches only", room, request, false, false, "a takes whole expert caches only (issue 2129)");
    refused("--expert-cache 0", roomy, none, true, false, "--expert-cache 0 leaves them none");
    refused("devices in the host's memory", roomy, request, true, true, "a shares the host's memory");
    require(wrong.empty(), ("a tensor group's default plan" + wrong).c_str());
    // Whole caches and a named size still run on devices that take no partial cache by default.
    require(plan(roomy, request, false).placement.expert_slots == std::vector<size_t>(L, E), "a tensor group of whole caches only took no whole cache by default");
    require(plan(room, single, false).placement.expert_slots.size() == L, "a named partial cache was refused on a tensor group of whole caches only");
    // A byte less has no room for a token's picks and still for a slot a layer, which only a named size asks for.
    std::string said = "it was planned";
    try {
        plan(room - 1, request);
    } catch (const std::runtime_error& e) {
        said = e.what();
    }
    require(plan(room - 1, single).placement.expert_slots.size() == L, "a named size has no room where a token's picks just miss it");
    require(said.rfind(needs + "the slots do not fit: ", 0) == 0 && said.find("; --expert-cache with a size takes fewer slots a layer") != std::string::npos,
            ("a tensor group without room for a token's picks was not told of a named size: " + said).c_str());
    checked += 9;
}

// Experts on the CPU beside a layer split: the first N routed layers' feed-forward blocks run on a CPU added before the devices, with the logits of the model on one CPU, and the fit leaves their bytes off the devices.
void experts_beside_split() {
    const auto moe = tiny_qwen_moe(4, 2 * 128, true);
    const infer::ModelOptions options;
    const std::vector<uint32_t> prompt{2, 7, 1, 8, 2, 8};
    auto plain = std::make_shared<backend::CpuBackend>();
    plain->set_threads(1);
    infer::Model single(infer::gguf_weights(moe), plain);
    const std::vector<float> want = single.prefill(prompt);
    const int tokens[] = {3, 14, 1};
    std::vector<std::vector<float>> steps;
    for (int t : tokens) steps.push_back(step_row(single, t));
    for (const int cpu_moe : {1, 3, -1}) {
        auto devices = [] {
            std::vector<backend::BackendPtr> v{std::make_shared<HostMemoryDevice>(), std::make_shared<HostMemoryDevice>()};
            for (auto& d : v) d->set_threads(1);
            return v;
        };
        infer::PlacementRequest request;
        request.names = {"a", "b"};
        request.shares = {1, 1};
        request.cpu_moe = cpu_moe;
        const infer::PlannedModel planned = infer::plan_placement(infer::gguf_weights(moe), devices(), request, options);
        const infer::Placement& pl = planned.placement;
        require(planned.backends.size() == 3 && planned.backends[0]->is_cpu(), "experts on the CPU beside a split added no CPU before the devices");
        bool second = false;
        for (size_t l = 0; l < pl.ffn_device.size(); ++l) {
            const bool host = cpu_moe < 0 || l < (size_t)cpu_moe;
            require(pl.mixer_device[l] == 1 || pl.mixer_device[l] == 2, "a mixer of a split beside the CPU's experts placed off the devices");
            require(pl.ffn_device[l] == (host ? 0 : pl.mixer_device[l]), "the first N routed layers' experts not on the CPU beside a split, or another layer's away from its mixer");
            second = second || pl.mixer_device[l] == 2;
        }
        require(second && pl.embed_device == 1 && pl.output_device == 2 && pl.width == 1, "experts on the CPU beside a split did not split the layers over both devices");
        std::vector<backend::BackendPtr> held = devices();
        auto* a = static_cast<HostMemoryDevice*>(held[0].get());
        infer::PlacedModel placed = infer::place_model(infer::gguf_weights(moe), held, request, options);
        exact(want, placed.model->prefill(prompt), "experts on the CPU beside a split differ from the model on one CPU");
        for (size_t i = 0; i < steps.size(); ++i)
            exact(steps[i], step_row(*placed.model, tokens[i]), "a step with experts on the CPU beside a split differs from one CPU");
        require(a->copies > 0 && a->writes > 0, "experts on the CPU beside a split did not cross from the first device");
        ++checked;
    }
    // The fit leaves the experts on the CPU off devices that copy their weights: a room just short of the least that holds the KV budget with every expert on the devices holds it with them on the CPU.
    // A fit short of room waits seconds for free memory to settle, as every fit without shares does, so the room is found given shares, in steps of half a layer's experts, and the fit setting stage boundaries by free memory is held to it.
    size_t step = 0, room = size_t(1) << 18;
    for (const auto& t : infer::gguf_weights(moe).tensors)
        if (t.name.rfind("blk.0.", 0) == 0 && t.name.find("_exps") != std::string::npos) step += t.bytes / 2;
    for (const bool shares : {true, false}) {
        auto place = [&](size_t room, int cpu_moe) -> std::optional<infer::Placement> {
            std::vector<backend::BackendPtr> v{std::make_shared<SizedDevice>(), std::make_shared<SizedDevice>()};
            for (auto& d : v) {
                static_cast<SizedDevice*>(d.get())->room = room;
                static_cast<SizedDevice*>(d.get())->copying = true;
                d->set_threads(1);
            }
            infer::PlacementRequest request;
            request.names = {"a", "b"};
            if (shares) request.shares = {1, 1};
            request.cpu_moe = cpu_moe;
            infer::ModelOptions o;
            o.kv_tokens = 128;
            try {
                const infer::PlannedModel planned = infer::plan_placement(infer::gguf_weights(moe), v, request, o);
                if (planned.options.kv_tokens == 128) return planned.placement;
            } catch (const std::runtime_error&) {}
            return std::nullopt;
        };
        if (shares) {
            require(step > 0 && place(room, -1) && place(room, 0), "a roomy split refused");
            while (place(room - step, 0)) room -= step;
            room -= step;
        } else {
            require(!place(room, 0), "a split fitted to free memory held every expert on the devices in less room than given shares");
        }
        const std::optional<infer::Placement> fitted = place(room, -1);
        require(fitted.has_value(), "the fit of a split counted the experts on the CPU against the devices");
        const infer::Placement& pl = *fitted;
        bool first = false, second = false;
        for (size_t l = 0; l < pl.ffn_device.size(); ++l) {
            require(pl.ffn_device[l] == 0, "a routed layer's experts off the CPU under --cpu-moe beside a fitted split");
            first = first || pl.mixer_device[l] == 1;
            second = second || pl.mixer_device[l] == 2;
        }
        require(first && second && pl.embed_device == 1 && pl.output_device == 2, "the least room for a split with every expert on the CPU left a device without layers");
        ++checked;
    }
    // The host's experts count against the host's room with no lookup table beside them: a room one byte short of the experts and rings is refused by the flag's name, and one with the rest of the host's state beside them fits.
    {
        size_t exps = 0;
        for (const auto& t : infer::gguf_weights(moe).tensors)
            if (t.name.find("_exps") != std::string::npos) exps += t.bytes;
        auto host_fit = [&](size_t host_room, bool from_file = false) -> std::string {
            std::vector<backend::BackendPtr> v{std::make_shared<SizedDevice>(), std::make_shared<SizedDevice>()};
            for (auto& d : v) {
                static_cast<SizedDevice*>(d.get())->room = size_t(1) << 30;
                d->set_threads(1);
            }
            infer::PlacementRequest request;
            request.names = {"a", "b"};
            request.shares = {1, 1};
            request.cpu_moe = -1;
            infer::ModelOptions o;
            o.kv_tokens = 128;
            try {
                infer::plan_placement(infer::gguf_weights(moe), v, request, o, {}, from_file, host_room);
                return "";
            } catch (const std::runtime_error& e) {
                return e.what();
            }
        };
        unsigned long long held = 0, total = 0, rings = 0, room = 0;
        const std::string first = host_fit(1);
        require(std::sscanf(first.c_str(), "--cpu-moe: the host holds %llu of the model's %llu expert bytes and %llu bytes of expert-cache rings, but has %llu bytes free",
                            &held, &total, &rings, &room) == 4 && room == 1,
                ("a host without room for its experts was not refused by the flag's name: " + first).c_str());
        require(held >= exps && held == total, "the host's expert bytes under --cpu-moe left out a routed tensor");
        const std::string short_by_one = host_fit(size_t(held + rings - 1));
        require(short_by_one.rfind("--cpu-moe: the host holds ", 0) == 0, ("a host one byte short of its experts was not refused by the flag's name: " + short_by_one).c_str());
        require(host_fit(1, true).rfind("--cpu-moe: the host holds ", 0) != 0, "experts read from their file under the expert cache were counted against the host's room");
        require(host_fit(size_t(held + rings)).rfind("--cpu-moe: the host holds ", 0) != 0, "a host with room for exactly its experts and rings was refused for them");
        require(host_fit(size_t(held + rings) + (size_t(64) << 20)).empty(), "a host with room for its experts and its other state refused the split");
        ++checked;
    }
    // A CPU listed among several devices is refused by the flag's name, the device reporting no free memory so the fit does not wait for it to settle; a tensor group's refusal is group_expert_slots'.
    auto silent = std::make_shared<SizedDevice>();
    silent->unknown = true;
    for (const int cpu_moe : {1, -1}) {
        const std::string flag = cpu_moe < 0 ? "--cpu-moe" : "--n-cpu-moe";
        infer::PlacementRequest request;
        request.cpu_moe = cpu_moe;
        request.names = {"a", "b"};
        std::string why;
        try { infer::plan_placement(infer::gguf_weights(moe), {std::make_shared<backend::CpuBackend>(), silent}, request, options); }
        catch (const std::runtime_error& e) { why = e.what(); }
        require(why.rfind(flag + ": not with the CPU as a device of a split", 0) == 0, "experts on the CPU accepted with the CPU listed among several devices");
        ++checked;
    }
}

// Layer 3 reads layer 1's tensors, as a looped model's execution layers read their physical layer's: the fit counts them once, never cuts between the two, and a tensor group holds each member's shard of them once.
void shared_tensors_fit() {
    const auto file = tiny_qwen(6, 2 * 128, true);
    const infer::ModelWeights weights = infer::gguf_weights(file);
    const infer::ModelPlan plain = infer::plan_model(weights);
    infer::ModelPlan shared = plain;
    for (infer::Role& role : shared.layers[3].roles)
        for (const infer::Role& source : shared.layers[1].roles)
            if (source.id == role.id) role.tensor = source.tensor;
    const infer::ModelOptions options;
    const auto bytes = [](const std::vector<infer::Matrix>& layer) {
        size_t n = 0;
        for (const infer::Matrix& m : layer) n += m.bytes;
        return n;
    };
    for (size_t width : {size_t(1), size_t(2)}) {
        const infer::Footprint a = infer::footprint(weights, plain, options, width), b = infer::footprint(weights, shared, options, width);
        require(bytes(b.layers[3]) == 0 && bytes(b.layers[1]) == bytes(a.layers[1]) && bytes(b.layers[2]) == bytes(a.layers[2]),
                "a tensor two layers share was not counted once, by the first layer that reads it");
        ++checked;
    }
    const infer::Footprint fp = infer::footprint(weights, shared, options);
    std::vector<infer::DeviceBudget> pair(2);
    pair[0].name = "a", pair[1].name = "b";
    pair[0].serves = {0, 1}, pair[1].serves = {1, 0};
    const infer::LayerSplit fitted = infer::split_layers(fp, pair, 1);
    require(fitted.stages[0].count == 4 && fitted.stages[1].count == 2, "the fit cut between two layers that share a tensor");
    const infer::LayerSplit asked = infer::split_layers(fp, pair, 1, {}, std::nullopt, 1, std::nullopt, 0, 2);
    require(asked.rounds == 1 && asked.stages[0].runs == std::vector<std::pair<int, int>>{{0, 4}},
            "stage rounds cut between two layers that share a tensor");
    require(refusal([&] { infer::split_layers(fp, pair, 1, {1, 1}); }).find("share") != std::string::npos,
            "layer shares that cut between two layers sharing a tensor were not refused");
    checked += 3;
    const auto cpus = [](size_t n) {
        std::vector<backend::BackendPtr> b;
        for (size_t i = 0; i < n; ++i) {
            b.push_back(std::make_shared<backend::CpuBackend>());
            b.back()->set_threads(1);
        }
        return b;
    };
    infer::Model one(weights, shared, cpus(1), infer::Placement{});
    const std::vector<float> want = one.prefill(kPrompt);
    infer::Placement split = infer::placement_for(fitted);
    infer::Model layered(weights, shared, cpus(2), split);
    exact(want, layered.prefill(kPrompt), "a layer split of a model whose layers share a tensor differs from one device");
    // Each member adopts its shard of a tensor once, however many layers read it.
    std::vector<size_t> loop;
    for (const infer::Role& role : shared.layers[1].roles)
        if (role.tensor) loop.push_back(*role.tensor);
    std::map<std::pair<size_t, const backend::Backend*>, int> shards;
    std::vector<std::vector<uint8_t>> copies;
    const infer::AdoptWeight adopt = [&](size_t tensor, backend::Backend& b, const infer::shard::Held* held) {
        const infer::TensorView& t = weights.tensors[tensor];
        if (!held) return b.adopt(t.data, t.bytes);
        if (std::find(loop.begin(), loop.end(), tensor) != loop.end()) ++shards[{tensor, &b}];
        copies.emplace_back(held->bytes);
        infer::shard::pack(*held, t.data, copies.back().data());
        return b.adopt(copies.back().data(), copies.back().size());
    };
    infer::Placement group;
    group.mixer_device = group.ffn_device = std::vector<int>(6, 0);
    group.width = 2;
    infer::Model grouped(weights, shared, cpus(2), group, options, adopt);
    // A group sums its members' partial products, so against one device it holds the F32 bound, as the other group checks do.
    const std::vector<float> got = grouped.prefill(kPrompt);
    bool agree = got.size() == want.size();
    for (size_t i = 0; agree && i < got.size(); ++i) agree = std::fabs(got[i] - want[i]) <= 1e-4f * (1.0f + std::fabs(want[i]));
    require(agree, "a tensor group of a model whose layers share a tensor is not one device's within the F32 bound");
    bool once = !shards.empty();
    for (const auto& [key, n] : shards) once = once && n == 1;
    require(once, "a tensor group member adopted its shard of a shared tensor once a layer");
    checked += 3;
}

// An expert cache's schedule (ExpertRing::plan and run) over random picks and slots: every picked expert runs in one round from a slot, a wave brings at most its experts and evicts none a round still needs.
// Slots full from the load, a wave given land and a step that leaves its slots to a reply keep their own rules (docs/TESTS.md, expert_schedule).
void expert_schedule() {
    using Ring = backend::ExpertRing;
    const size_t half = Ring::kHalf;
    std::mt19937 rng(20261213);
    for (int trial = 0; trial < 4000; ++trial) {
        const size_t experts = 2 + rng() % 300, slots = 1 + rng() % (experts - 1), entries = 1 + rng() % (3 * experts);
        const bool full = trial % 2 == 0, leaves = trial % 4 >= 2;
        std::vector<char> done(experts, 0), unread(experts, 0);
        std::vector<size_t> picked(experts, 0);
        for (size_t i = 0; i < entries; ++i) ++picked[std::min(rng() % experts, rng() % experts)];
        std::vector<size_t> order(experts), slot(slots, experts);
        std::iota(order.begin(), order.end(), size_t(0));
        std::shuffle(order.begin(), order.end(), rng);
        for (size_t s = 0; s < (full ? slots : rng() % slots); ++s) slot[s] = order[s];
        const auto in_slot = [&](size_t e) { return std::find(slot.begin(), slot.end(), e) != slot.end(); };
        const auto wanted = [&](size_t e) { return picked[e] && !done[e]; };
        const Ring::Plan p = Ring::plan(entries, experts, slots, half, full, leaves), other = Ring::plan(entries, experts, slots, half, false, leaves);
        // A third of the trials lets another pass in at random waves and a third wherever the step asks, which puts up to `taken` experts over slots of the view, a needed one's among them.
        const int pauses = trial / 2 % 3;
        const size_t taken = 1 + rng() % slots;
        size_t rounds = 0, waves = 0, pulls = 0, first_products = SIZE_MAX, ran = 0, unlanded = 0, paused = 0, borders = 0, lasts = 0;
        bool closed = false, ended = false;   // the step's last wave recorded, and a round run since the last wave
        std::vector<size_t> bring;
        Ring::run(
            p,
            [&](bool land, bool last) {
                require(!closed, "expert schedule: a wave after the step's last");
                require(waves < 3 * p.rounds * p.waves, "expert schedule: passes that always wait keep a step from its end");
                closed = last, lasts += last, ended = false;
                // llmx_expert_wave's choice: the wanted experts outside the slots in id order, each over a slot whose expert no round still needs; with `leaves` both by their entries, the fewest first.
                size_t brought = 0;
                unlanded += !land;
                std::vector<size_t> wants;
                for (size_t e = 0; e < experts; ++e)
                    if (wanted(e) && !in_slot(e)) wants.push_back(e);
                if (leaves) std::stable_sort(wants.begin(), wants.end(), [&](size_t a, size_t b) { return picked[a] < picked[b]; });
                for (size_t i = 0; i < wants.size() && brought < half; ++i) {
                    const size_t e = wants[i];
                    const auto key = [&](size_t held) { return held == experts ? size_t(0) : wanted(held) ? SIZE_MAX : leaves ? 1 + picked[held] : size_t(1); };
                    const auto s = std::min_element(slot.begin(), slot.end(), [&](size_t a, size_t b) { return key(a) < key(b); });
                    if (key(*s) == SIZE_MAX) break;
                    require(!land || *s == experts || !unread[*s], "expert schedule: a wave given land took a slot whose expert a round's products still read");
                    *s = e, ++brought;
                }
                bring.push_back(brought);
                return uint64_t(++waves);
            },
            [&](uint64_t seq) {
                require(seq == ++pulls && seq <= waves, "expert schedule: a pull out of its wave's order");
            },
            [&](size_t, bool) {
                ++rounds, ended = true;
                for (size_t e = 0; e < experts; ++e)
                    if (wanted(e) && in_slot(e)) done[e] = 1, unread[e] = 1, ++ran;
            },
            [&] {
                if (first_products == SIZE_MAX) first_products = pulls;
                std::fill(unread.begin(), unread.end(), char(0));
            },
            [&] { return pauses == 2 || (pauses && rng() % 2); },
            [&] {
                require(pulls == waves, "expert schedule: a pause with a wave outstanding");
                ++paused, borders += ended;
                for (size_t i = 0; i < taken; ++i) {
                    const size_t e = rng() % experts;
                    if (!in_slot(e)) slot[rng() % slots] = e;
                }
                return (taken + half - 1) / half;
            });
        require(closed && lasts == 1, "expert schedule: the step's last wave was not named as its last");
        require(unlanded + borders == p.rounds - 1 + p.held && (pauses != 2 || borders == p.rounds - 1 + p.held), "expert schedule: a wave the plan does not fix before a round's products was given no land, one it fixes was given land, or a waiting pass was not let in between two rounds");
        require(pulls == waves && ran == experts - (size_t)std::count(picked.begin(), picked.end(), size_t(0)), "expert schedule: a picked expert outside every round, or a wave without its pull");
        const size_t need = (std::min(entries, experts) + slots - 1) / slots;   // the rounds that give every pick a slot
        require(rounds == p.rounds + p.held && rounds <= need + (leaves && need > 1) && p.rounds <= other.rounds && (paused || (waves == p.rounds * p.waves && waves <= other.rounds * other.waves + (leaves ? p.rounds - 1 : 0))), "expert schedule: more rounds or waves than without full slots");
        require(p.held == (first_products == 0), "expert schedule: the held picks' products wait for a pull");
        if (full && !leaves && entries >= experts) require(p.held == (slots < experts) && p.rounds == (experts - slots + slots - 1) / slots, "expert schedule: full slots do not run first");
        require(full || !p.held, "expert schedule: slots that started empty ran first");
        if (leaves && !paused && slots > p.waves * half) {
            std::vector<size_t> most = picked;
            std::sort(most.begin(), most.end(), std::greater<size_t>());
            for (size_t e = 0; e < experts; ++e) require(in_slot(e) || picked[e] <= most[slots - p.waves * half - 1], "expert schedule: a step that leaves its slots to a reply gave away one of its most picked experts");
        }
    }
}

// Where a routing profile's texts end, and the chance it gives that a request picks an expert: the share of its texts that did, or without texts what the picks a token come to over a reply of the usual length.
void routing_texts() {
    std::vector<uint32_t> ids(3000, 1);
    ids[9] = 2;
    const auto ends = [&](size_t n, size_t window) { return infer::route_texts(std::vector<uint32_t>(ids.begin(), ids.begin() + (std::ptrdiff_t)n), window, [](uint32_t id) { return id == 2; }); };
    using Ends = std::vector<uint64_t>;
    require(ends(3000, 4096) == Ends{10, 1034, 2058, 3000}, "routing texts: an end token or the most tokens of a text do not end one");
    require(ends(1034, 4096) == Ends{10, 1034} && ends(10, 4096) == Ends{10} && ends(0, 4096).empty(), "routing texts: the last token gives an empty text or ends none");
    require(ends(1200, 500) == Ends{10, 500, 1000, 1200} && ends(20, 10) == Ends{10, 20}, "routing texts: a window's end does not end a text once");
    infer::RouteProfile p;
    p.experts = 3, p.picks = 1, p.tokens = 300, p.texts = 4, p.counts = {{0, 2, 298}}, p.seen = {{0, 1, 4}};
    infer::RouteShape shape;
    shape.layers = {1}, shape.experts = 3;
    const auto with = infer::route_chances(p, shape, 2);
    require(with.size() == 2 && with[0].empty() && with[1] == std::vector<double>{0.0, 0.25, 1.0}, "routing texts: a chance is not the share of the texts");
    p.texts = 0, p.seen.clear();
    const auto without = infer::route_chances(p, shape, 2)[1];
    require(without[0] == 0.0 && std::abs(without[1] - (1 - std::exp(-1.0))) < 1e-12 && without[2] > without[1] && without[2] <= 1.0, "routing texts: a chance without texts is not that of the picks a token over a reply's rows");
}

int main() {
    try {
        // A fit short of its devices' free memory reads it 20 times over five seconds (model/place.hpp, settle); the devices here change by the read, so nothing waits between two reads.
        infer::settle_wait = std::chrono::milliseconds(0);
        // Before the threads below, whose notes would come between: this case holds the one live line.
        kv_default_refused();
        shared_devices_told();
#if defined(__linux__)
        devices_claimed();
#endif
        kfd_lists_processes();
        // It holds the process's one commit hold, which every build on the threads below cuts to its own share.
        kv_commit_host_part();
        kv_commit_in_place();
        // The rest runs beside the cases whose fits come out short, each on a thread of its own.
        std::vector<std::future<void>> waiting;
        split_parts_priced();
        mxfp4_widths();
        for (void (*settling)() : {kv_fitted, preferred_chunk_fitted, group_chunk_fitted, widest_chunk_fitted, cached_chunk_fitted, kv_refused, lookup_storage_keeps_budget, shared_memory_named, kv_auto_fitted, kv_auto_commit, slots_commit, kv_commit_kept, kv_auto_pool_by_need, kv_auto_overstated, kv_auto_allocation_limit, encoder_charged, fit_cut_first_pass, settles_once, blind_readings_do_not_wait, fit_cut_server_passes, experts_beside_split, replies_arena_fitted, lookup_storage_planned, lookup_storage_auto_host, lookup_storage_auto_driver_kept, lookup_keeps_pace, product_copies_fitted, repack_never_shrinks_pass_or_cache, repacked_matrices_priced, product_copies_priced, layer_split_fits, rounded_buffers_fit, slots_without_a_size, slots_cut_when_short, slots_cut_on_the_short_device, slots_by_default_keep_a_tokens_picks, slots_cut_for_a_group_member, slots_cut_without_kv})
            waiting.push_back(std::async(std::launch::async, settling));
        tensor_widths();
        expert_host_default();
        reply_rows_counted();
        drafted_sequences_fitted();
        join_rows_priced();
        reply_runs_cut();
        expert_schedule();
        routed_cut_floor();
        pass_values_once_a_stage();
        unsplit_layers_refused();
        shared_tensors_fit();
        group_fits();
        context_keeps_logits_pages();
        fitted_rows_counted();
        host_scratch_fits();
        head_aux_footprint_fits();
        lookup_scratch_fits();
        heterogeneous_saved_fits();
        entries_kept();
        carried_rows();
        entry_replicas();
        external_lookup_fits();
        host_budget_shared();
        two_tables_share();
        mapped_experts_fit();
    rows_leave_room_for_experts();
        split_matches_single();
        drafter_stages_fit();
        histories_fit_the_pool();
        bad_placements_refused();
        stage_rounds();
        server_rounds();
        host_ffn_balances_on_card();
        split_search_cut();
        split_search_values_apart();
        for (bool devices : {false, true}) {
            pipelined_matches_single(devices);
            pipelined_failure_rolls_back(devices);
        }
        pipelined_slicings_match();
        pipelined_cut_follows_stage_lines();
        replay_over_stages();
        member_order_followed();
        passes_refused();
        passes_continue();
        passes_match_alone();
        cached_slots_beside_lookup();
        whole_layers_first();
        expert_slots_start_at_once();
        cached_experts_pipeline();
        tier_sized_as_filled();
        tier_beside_growing_store(0), tier_beside_growing_store(size_t(1) << 20), tier_beside_growing_store(0, size_t(64) << 20);
        prompt_moe_step_per_layer();
        held_rows_take_priced_scratch();
        rows_lie_in_lent_slots();
        lent_rows_leave_slots();
        routing_texts();
        held_rows_leave_host_buffers();
        held_rows_price_lookups();
        held_lookups_priced_as_allocated();
        values_apart_priced_as_allocated();
        disturbed_units_price_held_rows();
        group_expert_slots();
        group_slots_by_default();
        for (auto& settling : waiting) settling.get();
        for (const auto& path : table_files) require(!std::filesystem::exists(path), "a file of the test's own outlived its reader");
        std::cout << "placement: " << checked << " checks across two, three and four CPU backends\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
