// What the commands that run a model share: their options, how each opens its model, its prompt pass and the records it prints.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "backends/devices.hpp"
#include "cli/console.hpp"
#include "cli/progress.hpp"
#include "core/json.hpp"
#include "core/list.hpp"
#include "inference/drafts.hpp"
#include "inference/load.hpp"
#include "inference/media.hpp"
#include "model/runtime.hpp"

namespace cli {

// The execution flags, the "Execution options" of a model command's help, and --verbose: where the model runs, its workers, its prompt batch and its caches.
// exec_flag fills them, and a flag the command line does not give keeps the default here, which the help prints.
struct ExecOptions {
    std::string device = "cpu";   // cpu, or vulkan:N, rocm:N or cuda:N when built with them; several, comma separated, split the model by layers over them
    std::optional<backend::Dtype> dtype; // empty selects auto
    std::optional<float> yarn;           // --yarn: the rope is YaRN at this factor (model/rope.hpp); empty keeps the file's rope
    std::optional<size_t> yarn_original; // --yarn-original-ctx: the trained length --yarn scales from; empty takes the file's
    std::string layer_shares;     // with several devices, their proportions of the layers, comma separated; empty fits them to the devices' free memory
    int tensor_width = 1;         // devices each layer is split across: the listed devices form groups of this many, the stages of the layer split (docs/TENSOR-SPLIT.md)
    int threads = 0;              // CPU workers, decode's where a command tells the phases apart; 0 selects automatically
    int threads_batch = 0;        // CPU workers for a prompt's batched passes; 0 takes the decode count
    int ubatch = 0;               // prompt tokens a pass takes; 0 lets the placement choose (infer::plan_placement)
    std::string cache_type_k;     // each cache side's type as its flag gives it; empty keeps the model's default (ModelOptions)
    std::string cache_type_v;
    int kv_tokens = 0;            // the KV pool's total token budget, --kv-tokens; 0 is the model context, or for serve what the devices hold
    int cpu_moe = 0;              // routed layers whose experts run on the CPU beside a device: the first N, -1 all
    int moe_stream_from = 0;      // prompt length from which those experts are copied to the device for a pass; 0 never
    std::optional<uint64_t> expert_cache;   // the most device bytes for slots of those experts, which every step reads them through; none for what the devices have left, 0 for no slots
    std::string expert_profile;   // the routing profile whose most picked experts those slots hold from the load; empty takes the model's own `.routes` where it has one
    std::string route_head;       // the route head file that forecasts the experts the tier reads ahead (docs/MOE-OFFLOAD.md, The route head); empty for none
    std::optional<uint64_t> expert_host;  // the most host memory for the tier of those experts read from the file; none takes what the host may still take less a reserve
    infer::RouteHook routes;      // route-profile's counter, which no flag sets
    infer::LoadMode load_mode{};  // how weights are read; the default is the loader's first mode
    bool generic_kernels = false; // --kernels generic: the generic kernels on every device in place of the kernel plan's faster kernels
    bool relaxed_numerics = false; // --numerics relaxed: permit reordered prompt tiles with their own frozen HF budget
    infer::LookupStorage lookup_storage = infer::LookupStorage::automatic; // bounded lookup table storage policy
    bool verbose = false;         // the prompt token count, the thread counts, a split's plan, progress, generate's KV line and perplexity's per-window lines
    std::string chat_template_file; // --chat-template-file of the commands that render a chat template, whose text replaces the model's (ModelOptions::chat_template)
};

// A command line the command cannot take: main prints the command's page on stderr and exits with status 2.
struct UsageError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

template <class T>
std::string range_text(T lo, T hi) {
    std::ostringstream s;
    if (hi == std::numeric_limits<T>::max()) s << "of at least " << lo;
    else s << "from " << lo << " to " << hi;
    return s.str();
}

// A decimal whole number from `lo` to `hi`, digits and nothing else: no space, sign, base prefix or fraction.
template <class T>
T whole_number(const std::string& text, const std::string& what, T lo, T hi) {
    T v{};
    const char* end = text.data() + text.size();
    const bool digits = !text.empty() && text.find_first_not_of("0123456789") == std::string::npos;
    const auto parsed = std::from_chars(text.data(), end, v);
    if (!digits || parsed.ec != std::errc() || parsed.ptr != end || v < lo || v > hi)
        throw UsageError(what + ": '" + text + "' is not a whole number " + range_text(lo, hi));
    return v;
}

// The bytes of a text file as they are; `command` names the refusal.
inline std::string read_text_file(const std::string& path, const std::string& command) {
    std::ifstream input(std::filesystem::u8path(path), std::ios::binary);
    if (!input) throw std::runtime_error(command + ": cannot open file: " + path);
    std::string text;
    char buffer[8192];
    while (input.read(buffer, sizeof(buffer)) || input.gcount())
        text.append(buffer, (size_t)input.gcount());
    if (!input.eof()) throw std::runtime_error(command + ": cannot read file: " + path);
    return text;
}

inline infer::ModelOptions model_options(const ExecOptions& exec) {
    infer::ModelOptions o;
    if (!exec.cache_type_k.empty()) o.kv_k = backend::kv_type_of(exec.cache_type_k), o.kv_k_given = true;
    if (!exec.cache_type_v.empty()) o.kv_v = backend::kv_type_of(exec.cache_type_v), o.kv_v_given = true;
    o.kv_tokens = exec.kv_tokens > 0 ? (size_t)exec.kv_tokens : 0;
    o.routes = exec.routes;
    return o;
}

// The loading progress on stderr: the share of the weights read, then the "Preparing model" line once it is complete, while the rest of the load runs.
// A second report of completion prints nothing, and the other phases print nothing.
inline infer::LoadReport progress_bar() {
    return [previous = -1, finished = false](const infer::LoadStep& step) mutable {
        if (std::string_view(step.phase) != "weights") return;
        const size_t completed = step.completed, total = step.total;
        const int percent = total ? int(100.0 * double(completed) / double(total)) : 100;
        if (percent != previous) {
            previous = percent;
            std::cerr << "\rLoading tensor data: " << percent << "%" << std::flush;
        }
        if (completed == total && !finished) {
            finished = true;
            std::cerr << "\nPreparing model...\n";
        }
    };
}

// --layer-shares: one whole-number proportion per listed device.
inline std::vector<int> layer_shares(const std::string& value) {
    std::vector<int> shares;
    if (value.empty()) return shares;
    for (const auto& item : core::comma_list(value)) shares.push_back(whole_number(item, "--layer-shares", 0, 999999));
    return shares;
}

// Each group's devices with their PCI roots on stderr, and infer::one_root_order's order where it finds one and no backend times its groups (docs/TENSOR-SPLIT.md, section 4.5).
inline void report_groups(const std::vector<std::string>& specs, const std::vector<backend::BackendPtr>& backends, size_t w) {
    std::vector<std::string> roots;
    for (const auto& b : backends) roots.push_back(b->pci_root());
    for (size_t g = 0; g < backends.size(); g += w) {
        std::string names, under;
        for (size_t m = g; m < g + w; ++m) {
            names += (m > g ? "+" : "") + specs[m];
            const std::string root = roots[m].empty() ? "an unknown root" : roots[m];
            if (under.find(root) == std::string::npos) under += (under.empty() ? "" : " and ") + root;
        }
        std::fprintf(stderr, "tensor group %s under %s\n", names.c_str(), under.c_str());
    }
    if (backends[0]->times_groups()) return;
    std::string order;
    for (size_t d : infer::one_root_order(roots, w)) order += (order.empty() ? "" : ",") + specs[d];
    if (!order.empty()) std::fprintf(stderr, "tensor groups: --device %s puts every group under one root\n", order.c_str());
}

// A load's timing line, printed with a split's plan: the mode, where a streamed load read from, and where its time went.
inline std::string load_timing(const infer::LoadTimes& t) {
    char line[400];
    if (t.files || t.direct_files) {
        const std::string from = (t.files ? std::to_string(t.files) + (t.files == 1 ? " file" : " files") + " buffered" : std::string()) +
                                 (t.files && t.direct_files ? " and " : "") +
                                 (t.direct_files ? std::to_string(t.direct_files) + (t.direct_files == 1 ? " file" : " files") + " direct" : std::string());
        char copied[64] = "";
        if (t.copied) std::snprintf(copied, sizeof copied, " (%.2f GiB copied from the reads)", double(t.copied) / double(size_t(1) << 30));
        std::snprintf(line, sizeof line, "load: %s, %.2f GiB read from %s; construct %.2f s, read %.2f s, upload %.2f s%s, waiting for reads %.2f s\n",
                      infer::load_mode_name(t.mode), double(t.streamed) / double(size_t(1) << 30), from.c_str(), t.construct, t.read, t.upload, copied, t.wait);
    } else {
        std::snprintf(line, sizeof line, "load: %s; construct %.2f s\n", infer::load_mode_name(t.mode), t.construct);
    }
    std::string text = line;
    if (t.table_bytes) {
        std::snprintf(line, sizeof line, "load: %.2f GiB of lookup tables read into host memory in %.2f s\n", double(t.table_bytes) / double(size_t(1) << 30), t.tables);
        text += line;
    }
    if (t.read_at) {
        std::snprintf(line, sizeof line, "load: %.2f GiB of experts on the CPU read from their files as they are routed to\n", double(t.read_at) / double(size_t(1) << 30));
        text += line;
    }
    return text;
}

// The device specs the flags name, after the refusals the flags alone decide, which every model command meets before a file is read or a server listens.
inline std::vector<std::string> exec_specs(const ExecOptions& exec) {
    // Only experts on the CPU are streamed, and the flags alone say whether there are any.
    if (exec.moe_stream_from && !exec.cpu_moe) throw UsageError("--moe-stream-from streams the experts on the CPU; give --n-cpu-moe or --cpu-moe");
    if (exec.yarn_original && !exec.yarn) throw UsageError("--yarn-original-ctx is the length --yarn scales from; give --yarn");
    if (exec.expert_cache.value_or(0) && !exec.cpu_moe) throw UsageError("--expert-cache caches the experts on the CPU; give --n-cpu-moe or --cpu-moe");
    if (exec.expert_host && (!exec.cpu_moe || exec.expert_cache.value_or(1) == 0)) throw UsageError("--expert-host sizes the host's tier of the experts in device slots; give --n-cpu-moe or --cpu-moe, without --expert-cache 0");
    const auto specs = backend::device_specs(exec.device);
    const std::string refusal = infer::tensor_group_refusal((size_t)exec.tensor_width, specs, layer_shares(exec.layer_shares).size());
    if (!refusal.empty()) throw UsageError(refusal);
    return specs;
}

// A positive --threads or --threads-batch where no backend has CPU workers changes nothing, which is said once rather than left silent (docs/CLI.md, Device selection).
inline void note_unused_threads(int threads, int threads_batch, int available) {
    if ((threads > 0 || threads_batch > 0) && available == 0)
        std::cerr << "note: --threads and --threads-batch set the CPU's workers, and this placement runs nothing on the CPU, so they change nothing\n";
}

// How a model command opens its model beside its flags and the load's shape (docs/src/cli-main.md, open_model).
struct Open {
    bool progress = false;   // the load's progress line and summary fields on stderr
    int threads = 0;         // the decode workers set once the model is open, 0 to keep the model's
    bool show_plan = false;  // the split's plan, the backends' queues and the load's timing on stderr
    std::vector<backend::Backend*>* profiled = nullptr;   // where the backends --profile times go, made for timing
    bool timed = false;      // backends made for timing without --profile, a server's --timing
    std::vector<backend::BackendPtr> shared;   // the model's backends, which a draft model opened beside it shares and is shown as
    infer::LoadReport watch;   // the caller's own view of each load step
    std::string mmproj;        // a vision encoder opened once the model is placed
    std::optional<uint64_t> image_max_tokens;
};

// Open a model file as the flags ask, on the devices they name, made, switched and reported before the file is read, through infer::load_shaped, for what `shape` asks the load to hold.
inline std::unique_ptr<infer::LoadedModel> open_model(const std::string& path, const ExecOptions& exec, const Open& open, const infer::LoadShape& shape) {
    const auto specs = exec_specs(exec);
    core::verbose_notes(exec.verbose);
    if (open.watch) open.watch({"devices"});
    auto backends = open.shared.empty() ? backend::make_backends(specs, open.profiled != nullptr || open.timed, (size_t)exec.tensor_width) : open.shared;
    for (auto& b : backends) b->generic_kernels(exec.generic_kernels);
    for (auto& b : backends) b->relaxed_numerics(exec.relaxed_numerics);
    // Beside the placement a command prints, so a quiet command stays quiet; the roots of listed groups that a backend times and may regroup are a detail.
    if (exec.tensor_width > 1 && (open.show_plan || (open.progress && !backends[0]->times_groups()))) report_groups(specs, backends, (size_t)exec.tensor_width);
    if (open.show_plan)
        for (size_t i = 0; i < backends.size(); ++i)
            if (const std::string q = backends[i]->queue_report(); !q.empty()) std::cerr << "queue: " << (i < specs.size() ? specs[i] : std::to_string(i)) << " " << q << "\n";
    if (open.profiled)
        for (const auto& b : backends) open.profiled->push_back(b.get());
    infer::PlacementRequest request;
    request.names = specs;
    request.dtype = exec.dtype;
    request.rope = {exec.yarn, exec.yarn_original};
    request.shares = layer_shares(exec.layer_shares);
    request.width = (size_t)exec.tensor_width;
    request.cpu_moe = exec.cpu_moe;
    request.stream_from = (size_t)exec.moe_stream_from;
    request.expert_cache = (size_t)exec.expert_cache.value_or(0);
    request.expert_auto = !exec.expert_cache;
    request.expert_profile = exec.expert_profile;
    request.route_head = exec.route_head;
    request.expert_host = exec.expert_host;
    request.lookup_storage = exec.lookup_storage;
    request.ubatch = exec.ubatch;
    // The vision encoder opened once the model is placed, charged beside its embedding before the KV takes the room.
    if (!open.mmproj.empty()) request.encoder = infer::vision_memory(open.mmproj, backends, open.image_max_tokens);
    infer::ModelOptions options = model_options(exec);
    if (!exec.chat_template_file.empty()) {
        options.chat_template = read_text_file(exec.chat_template_file, "--chat-template-file");
        if (options.chat_template.empty()) throw std::runtime_error("--chat-template-file: the file is empty: " + exec.chat_template_file);
    }
    infer::LoadReport shown;
    const int columns = open.progress ? cli::terminal_columns(stderr) : 0;
    cli::Console console(std::cerr, columns);
    cli::TransferLine line(std::cerr, columns);
    if (open.progress) {
        if (console) {
            console.field(open.shared.empty() ? "Model" : "Draft model", std::filesystem::u8path(path).filename().u8string());
            shown = [&](const infer::LoadStep& step) {
                const std::string_view phase = step.phase;
                if (phase == "metadata") line.stage("Reading model metadata");
                else if (phase == "fit") line.stage("Fitting model");
                else if (phase == "allocate") line.stage("Allocating model");
                else if (phase == "weights") line.weights(step.completed, step.total);
            };
        } else {
            std::cerr << "Reading model metadata...\n";
            shown = progress_bar();
        }
    }
    // The bar and the caller's watch, where it has one, see each step.
    const infer::LoadReport report = !open.watch ? shown : [&](const infer::LoadStep& step) {
        if (shown) shown(step);
        open.watch(step);
    };
    auto loaded = infer::load_shaped(path, std::move(backends), request, options, shape, report, exec.load_mode);
    if (console) {
        line.finish_weights();
        const auto& dtype = loaded->dtype;
        const bool native = std::all_of(dtype.devices.begin(), dtype.devices.end(), [](const auto& device) { return device.how == "native"; });
        console.field("Precision", std::string(dtype.requested_name()) + " -> " + backend::dtype_name(dtype.effective) +
                                  " (model " + backend::dtype_name(dtype.declared) + ")");
        for (const auto& device : dtype.devices) {
            if (!native) {
                std::string detail = device.name + " " + device.how + " (" + backend::dtype_name(device.effective) + ")";
                if (!exec.verbose) detail += ": " + device.paths;
                console.field(device.how == "native" ? "Precision" : "Precision warning", detail);
            }
            if (exec.verbose) console.field("Kernels", device.name + ": " + device.paths);
        }
    } else std::cerr << loaded->dtype.describe();
    std::cerr << loaded->model->rope_policy().describe() << loaded->model->stream_note();
    // A budget the devices do not hold is said; one nobody gave is reported or refused by a server and the commands that count their histories.
    const size_t held = loaded->model->kv_tokens_total();
    if (open.shared.empty() && held > 0 && held < (size_t)exec.kv_tokens)
        std::cerr << "KV cache: " << held << " of the " << exec.kv_tokens << " tokens --kv-tokens asks for, as many as fit on the devices beside what else the load keeps there\n";
    else if (!exec.kv_tokens && !shape.slots && !shape.history && open.shared.empty() && held > 0 && held < (size_t)loaded->model->context_length())
        std::cerr << "KV cache: " << held << " of the model's " << loaded->model->context_length() << " tokens, as many as fit on the devices beside what else the load keeps there (--kv-tokens)\n";
    if (loaded->replaced_template) std::cerr << "chat template: " << exec.chat_template_file << " replaces the template the model carries\n";
    if (open.show_plan) {
        std::cerr << loaded->plan;
        if (!console || exec.verbose) std::cerr << load_timing(loaded->times);
    }
    if (open.threads > 0) loaded->model->set_threads(open.threads);
    const int workers = loaded->model->threads_available();
    // The server reports these in its startup summary. Batched bench also uses slots.
    if (console && !exec.verbose && !open.watch) {
        console.field("Device", exec.device);
        if (workers) console.field("CPU workers", workers);
        console.field("Load mode", infer::load_mode_name(loaded->times.mode));
    }
    if (open.shared.empty()) note_unused_threads(open.threads, exec.threads_batch, workers);
    return loaded;
}

// One turn's prompt, before its reply is generated: prefill `ids` on the prompt's worker count (--threads-batch, else `decode_threads`), then set `decode_threads` back, returning the logits after the last prompt token.
// `prefilled`, called before the decode lines are shown, gets the prompt's time in milliseconds including the reset of the count, and a `keep_at` inside the turn keeps the model's state there as its checkpoint (infer::Model::prefill).
inline std::vector<float> prefill_turn(infer::Model& model, const ExecOptions& exec, const std::vector<uint32_t>& ids, int decode_threads, bool progress,
                                const std::function<void(double)>& prefilled = {}, size_t keep_at = 0, const std::vector<infer::MediaRun>& media = {}) {
    model.set_threads(exec.threads_batch > 0 ? exec.threads_batch : decode_threads);
    if (exec.verbose) std::cerr << "threads: prefill " << model.threads_available() << "\n";
    cli::Console console(std::cerr, progress ? cli::terminal_columns(stderr) : 0);
    if (console) console.field("Prompt", std::to_string(ids.size()) + " tokens");
    else if (progress) std::cerr << "Processing " << ids.size() << " prompt tokens...\n";
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<float> logits = model.prefill(ids, keep_at, media);
    model.set_threads(decode_threads);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (prefilled) prefilled(ms);
    if (exec.verbose) std::cerr << "prefill: " << model.prefill_slices() << " slices\n";
    if (exec.verbose) std::cerr << "threads: decode " << model.threads_available() << "\n";
    if (console) console.field("Decoding", "streaming reply");
    else if (progress) std::cerr << "Generating...\n";
    return logits;
}

// What `--drafter` and `--draft-max` ask of generate, chat and serve, which the flags fill.
using Drafts = infer::spec::Drafts;

// The drafting over the loaded model (Drafts::attach), a draft model opened on the same devices once the model has taken its room.
// The draft model renders no template and may have no lookup tables, so the model's --chat-template-file and lookup storage stay the model's.
inline void attach_drafts(Drafts& drafts, const infer::LoadedModel& loaded, const ExecOptions& exec, bool progress, bool server = false) {
    drafts.attach(loaded, server, [&](const infer::LoadShape& shape) {
        ExecOptions own = exec;
        own.chat_template_file.clear();
        own.lookup_storage = infer::LookupStorage::automatic;
        Open open;
        open.progress = progress;
        open.threads = exec.threads;
        open.shared = loaded.backends;
        return open_model(drafts.file, own, open, shape);
    });
}

// Completed diagnostic work, for the HF checker: the selected policy and paths actually dispatched, never the capability catalog, the types K and V are kept in, and each device's kernel plan record (docs/CLI.md, matrix-paths).
inline void matrix_record(infer::LoadedModel& loaded) {
    const auto devices = loaded.model->take_matrix_paths();
    const auto kernels = loaded.model->take_kernel_paths();
    std::cerr << "matrix-paths: {\"dtype\":\"" << backend::dtype_name(loaded.dtype.effective) << "\",\"devices\":[";
    for (size_t i = 0; i < devices.size(); ++i) {
        std::cerr << (i ? "," : "") << "[";
        for (size_t j = 0; j < devices[i].size(); ++j) std::cerr << (j ? "," : "") << jmini::quote(devices[i][j]);
        std::cerr << "]";
    }
    const auto [kv_k, kv_v] = loaded.model->cache_types();
    std::cerr << "],\"cache\":{\"k\":\"" << backend::kv_type_name(kv_k) << "\",\"v\":\"" << backend::kv_type_name(kv_v) << "\"}";
    const auto counts = [](const std::map<std::string, size_t>& m) {
        std::string o = "{";
        for (const auto& [k, n] : m) o += (o.size() > 1 ? "," : "") + jmini::quote(k) + ":" + std::to_string(n);
        return o + "}";
    };
    std::cerr << ",\"kernels\":[";
    for (size_t i = 0; i < kernels.size(); ++i) {
        std::cerr << (i ? "," : "") << "{\"live\":[";
        for (size_t j = 0; j < kernels[i].live.size(); ++j) std::cerr << (j ? "," : "") << jmini::quote(kernels[i].live[j]);
        std::cerr << "],\"took\":" << counts(kernels[i].took) << ",\"launches\":" << counts(kernels[i].launches) << ",\"fallbacks\":" << counts(kernels[i].fallbacks) << ",\"pulls\":" << counts(kernels[i].pulls) << ",\"lands\":" << counts(kernels[i].lands) << ",\"unplanned\":" << counts(kernels[i].unplanned) << "}";
    }
    std::cerr << "]}\n";
}

// Names each bounded lookup table's resolved storage from the model's topology.
inline void show_lookup_storage(const infer::Model& model, const char* prefix = "") {
    const auto& lookups = model.topology().lookups;
    if (lookups.empty()) return;
    printf("%slookup storage:", prefix);
    for (size_t i = 0; i < lookups.size(); ++i)
        printf("%s layer %zu=%s", i ? "," : "", lookups[i].layer, infer::lookup_storage_name(lookups[i].storage));
    printf("\n");
}

// generate's --verbose tail after a reply: the cache's bytes, the lookup reads and passes run ahead since `reads` and `ahead`, the reply's ids and, with drafts, those its verifies kept.
inline void show_reply(const infer::Model& model, const std::vector<uint32_t>& gen, const infer::spec::Drafting* drafting, const infer::Model::LookupReads& reads = {},
                const infer::Model::Ahead& ahead = {}) {
    printf("kv: allocated %zu bytes, peak %zu bytes, used %zu bytes", model.kv_allocated_bytes(), model.kv_peak_bytes(), model.kv_used_bytes());
    if (model.keeps_state()) printf(", recurrent state %zu bytes f32", model.state_bytes());
    printf("\n");
    show_lookup_storage(model);
    const infer::Model::LookupReads r = model.lookup_reads();
    const size_t kept = r.kept - reads.kept, restarted = r.restarted - reads.restarted, late = r.late - reads.late;
    if (kept + restarted + late) printf("lookup reads: kept %zu, restarted %zu, late %zu\n", kept, restarted, late);
    for (const std::string& s : model.sum_reports()) printf("group sums: %s\n", s.c_str());
    const infer::Model::Ahead a = model.ahead_passes();
    printf("ahead: %zu passes recorded ahead, %zu abandoned\n", a.recorded - ahead.recorded, a.abandoned - ahead.abandoned);
    // The generated ids, which `logits --then-ids` reads back as the tokens they were, where their text could tokenize otherwise (tools/long_context_check.py).
    printf("ids:");
    for (size_t i = 0; i < gen.size(); ++i) printf("%s%u", i ? "," : " ", gen[i]);
    printf("\n");
    if (!drafting) return;
    // By draft position, the proposer's drafts the verifies kept of those they fed, then those the reply's own history gave ahead of it, where it gave any.
    std::vector<size_t> fed, held;
    for (infer::spec::Source s : {infer::spec::Source::proposer, infer::spec::Source::lookup}) {
        drafting->record.tally(s, fed, held);
        if (s == infer::spec::Source::lookup && fed.empty()) continue;
        printf(s == infer::spec::Source::lookup ? "own drafts kept:" : "drafts kept:");
        for (size_t i = 0; i < fed.size(); ++i) printf(" %zu/%zu", held[i], fed[i]);
        printf("\n");
    }
    if (drafting->proposer->feeds_verify()) printf("verifies fed on the device: %zu\n", drafting->device_fed);
}

} // namespace cli
