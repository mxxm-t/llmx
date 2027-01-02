#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <iostream>
#include <fstream>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <algorithm>
#include <chrono>
#include <functional>
#include <limits>
#include <memory>
#include <optional>

#if defined(_WIN32)
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <io.h>
#else
#include <csignal>
#include <fcntl.h>
#include <unistd.h>
#endif

#include "core/build_id.hpp"
#include "core/args.hpp"
#include "core/list.hpp"
#include "cli/bench.hpp"
#include "cli/console.hpp"
#include "cli/model_command.hpp"
#include "backends/devices.hpp"
#include "cli/progress.hpp"
#include "format/file_digest.hpp"
#include "format/gguf.hpp"
#include "format/raw_convert.hpp"
#include "quant/quant.hpp"
#include "tokenizer/tokenizer.hpp"
#include "inference/sampler.hpp"
#include "inference/generate.hpp"
#include "inference/logprobs.hpp"
#include "inference/perplexity.hpp"
#include "inference/chat.hpp"
#include "inference/load.hpp"
#include "inference/media.hpp"
#include "inference/drafts.hpp"
#include "model/runtime.hpp"
#include "server/api.hpp"

// CLI argument parsing and dispatch; format, quantization, inference and model logic stay in their own layers.

#include "cli/flags.hpp"

namespace {
using namespace cli;

void emit_text(const std::string& text) {
    std::cout << text << std::flush;
}

// ---------------------------------------------------------------------------
// commands
// ---------------------------------------------------------------------------

// File type names come from storage metadata, including types whose kernels are not implemented.
const char* type_name(uint32_t t) {
    const quant::StorageType* qt = quant::storage_type(t);
    return qt ? qt->name : "?";
}

// An unknown type name is a usage error, refused before any file is opened.
int cmd_quantize(const std::string& json_path, const std::string& bin_path,
                 const std::string& out_path, const std::string& type_arg) {
    const std::optional<uint32_t> type = format::quant_type_of(type_arg);
    if (!type) throw UsageError("unknown quant type: " + type_arg + " (expected q8_0 or q4_0)");
    const size_t tensors = format::quantize_raw(json_path, bin_path, out_path, *type);
    cli::Console out(std::cout, cli::terminal_columns(stdout));
    if (out) {
        out.title("quantize");
        out.field("Output", out_path);
        out.field("Tensors", tensors);
        out.field("Quantization", type_name(*type));
    } else std::cout << "wrote " << out_path << " (" << tensors << " tensors, " << type_arg << ")\n";
    return 0;
}

int cmd_dequantize(const std::string& in_path, const std::string& out_json,
                   const std::string& out_bin) {
    format::dequantize_to_raw(in_path, out_json, out_bin);
    cli::Console out(std::cout, cli::terminal_columns(stdout));
    if (out) {
        out.title("dequantize");
        out.field("Metadata", out_json);
        out.field("Tensor data", out_bin);
    } else std::cout << "wrote " << out_json << " and " << out_bin << "\n";
    return 0;
}

void dump_value(const gguf::MetaValue& v) {
    switch (v.vtype) {
        case gguf::V_UINT8:  std::cout << v.u; break;
        case gguf::V_INT8:   std::cout << v.i; break;
        case gguf::V_UINT16: std::cout << v.u; break;
        case gguf::V_INT16:  std::cout << v.i; break;
        case gguf::V_UINT32: std::cout << v.u; break;
        case gguf::V_INT32:  std::cout << v.i; break;
        case gguf::V_FLOAT32:{ float x; std::memcpy(&x, &v.fb, 4); std::cout << x; break; }
        case gguf::V_BOOL:   std::cout << (v.b ? "true" : "false"); break;
        case gguf::V_STRING: std::cout << '"' << v.s << '"'; break;
        case gguf::V_ARRAY: {
            std::cout << "[";
            for (size_t i = 0; i < v.arr.size(); i++) {
                if (i) std::cout << ", ";
                dump_value(v.arr[i]);
            }
            std::cout << "]";
            break;
        }
        case gguf::V_UINT64:  std::cout << v.u; break;
        case gguf::V_INT64:   std::cout << v.i; break;
        case gguf::V_FLOAT64: std::cout << v.f64; break;
    }
}

int cmd_info(const std::string& in_path) {
    gguf::GGUFModel m = infer::read_model(in_path);
    cli::Console out(std::cout, cli::terminal_columns(stdout));
    if (out) {
        out.title("info");
        out.field("File", in_path);
        out.field("Tensors", m.tensors.size());
        out.section("Metadata (" + std::to_string(m.kv.size()) + " entries)");
    } else {
        std::cout << "File: " << in_path << "\n";
        std::cout << "Tensors: " << m.tensors.size() << "\n";
        std::cout << "Metadata: " << m.kv.size() << " entries\n";
    }
    for (const auto& kv : m.kv) {
        std::cout << "  " << kv.first << " = ";
        const auto& v = kv.second;
        if (out && v.vtype == gguf::V_ARRAY && v.arr.size() > 8) std::cout << "[" << v.arr.size() << " items]";
        else if (out && v.vtype == gguf::V_STRING && (v.s.size() > 100 || v.s.find('\n') != std::string::npos)) std::cout << "[" << v.s.size() << " bytes of text]";
        else dump_value(v);
        std::cout << "\n";
    }
    if (out) out.section("Tensor list");
    else std::cout << "Tensor list:\n";
    for (const auto& t : m.tensors) {
        std::cout << "  " << type_name(t.type) << " " << t.name << " shape=[";
        for (size_t d = 0; d < t.ne.size(); d++) {
            if (d) std::cout << ", ";
            std::cout << t.ne[d];
        }
        std::cout << "] elements=" << t.n_elements()
                  << " bytes=" << t.data_size() << "\n";
    }
    return 0;
}

int cmd_tokenize(const std::string& model_path, const std::string& text) {
    gguf::GGUFModel m = infer::read_model(model_path);
    bpe::Tokenizer t(m);
    std::vector<uint32_t> ids = t.encode(text);
    for (size_t i = 0; i < ids.size(); i++) {
        if (i) std::cout << ", ";
        std::cout << ids[i];
    }
    std::cout << "\n";
    return 0;
}

int cmd_detokenize(const std::string& model_path, const std::string& ids_arg) {
    gguf::GGUFModel m = infer::read_model(model_path);
    bpe::Tokenizer t(m);
    std::cout << t.decode(token_ids(ids_arg, t.vocab.size())) << "\n";
    return 0;
}

// The load mode after `flag`, checked as it is read, so an unknown name is refused before any model file is read.
infer::LoadMode load_mode_arg(int argc, char** argv, int& i, const std::string& flag) {
    const std::string name = flag_value(argc, argv, i, flag);
    try {
        return infer::load_mode_of(name);
    } catch (const std::runtime_error& e) {
        throw UsageError(flag + ": " + e.what());
    }
}

// The bounded lookup-table storage policy after `flag`, checked before the model file is opened.
infer::LookupStorage lookup_storage_arg(int argc, char** argv, int& i, const std::string& flag) {
    const std::string name = flag_value(argc, argv, i, flag);
    try {
        return infer::lookup_storage_of(name);
    } catch (const std::exception& e) {
        throw UsageError(flag + ": " + e.what());
    }
}

// The execution flags every model command takes, the "Execution options" of its help: reads argv[i] (and its value) into `exec` and returns true when it is one of them.
// `batch_threads` adds --threads-batch for generate, chat, perplexity and route-profile.
bool exec_flag(int argc, char** argv, int& i, const std::string& a, std::string_view f, ExecOptions& exec, bool batch_threads) {
    if (f == "--device") exec.device = flag_value(argc, argv, i, a);
    else if (f == "--layer-shares") { exec.layer_shares = nonempty_value(argc, argv, i, a, "a share for each device"); layer_shares(exec.layer_shares); }
    else if (f == "--tensor-width") exec.tensor_width = int_arg(argc, argv, i, a, 1);
    else if (f == "--n-cpu-moe") exec.cpu_moe = int_arg(argc, argv, i, a, 0);
    else if (f == "--cpu-moe") exec.cpu_moe = -1;
    else if (f == "--moe-stream-from") exec.moe_stream_from = count_arg(argc, argv, i, a, 0);
    else if (f == "--expert-cache") exec.expert_cache = bytes_arg(argc, argv, i, a);
    else if (f == "--expert-profile") exec.expert_profile = nonempty_value(argc, argv, i, a, "a path");
    else if (f == "--route-head") exec.route_head = nonempty_value(argc, argv, i, a, "a path");
    else if (f == "--expert-host") exec.expert_host = bytes_arg(argc, argv, i, a);
    else if (f == "--threads") exec.threads = int_arg(argc, argv, i, a, 0);
    else if (batch_threads && f == "--threads-batch") exec.threads_batch = int_arg(argc, argv, i, a, 0);
    else if (f == "--ubatch") exec.ubatch = count_arg(argc, argv, i, a, 1);
    else if (f == "--kv-tokens") exec.kv_tokens = count_arg(argc, argv, i, a, 1);
    else if (f == "--cache-type-k") exec.cache_type_k = cache_type_arg(argc, argv, i, a);
    else if (f == "--cache-type-v") exec.cache_type_v = cache_type_arg(argc, argv, i, a);
    else if (f == "--load-mode") exec.load_mode = load_mode_arg(argc, argv, i, a);
    else if (f == "--kernels") {
        const std::string v = flag_value(argc, argv, i, a);
        if (v != "default" && v != "generic") throw UsageError(a + ": expected default or generic, got '" + v + "'");
        exec.generic_kernels = v == "generic";
    }
    else if (f == "--numerics") {
        const std::string v = flag_value(argc, argv, i, a);
        if (v != "exact" && v != "relaxed") throw UsageError(a + ": expected exact or relaxed, got '" + v + "'");
        exec.relaxed_numerics = v == "relaxed";
    }
    else if (f == "--lookup-storage") exec.lookup_storage = lookup_storage_arg(argc, argv, i, a);
    else if (f == "--dtype") {
        const std::string value = flag_value(argc, argv, i, a);
        if (value == "auto") exec.dtype.reset();
        else if (value == "f32") exec.dtype = backend::Dtype::f32;
        else if (value == "f16") exec.dtype = backend::Dtype::f16;
        else if (value == "bf16") exec.dtype = backend::Dtype::bf16;
        else if (value == "int8") exec.dtype = backend::Dtype::int8;
        else throw UsageError("--dtype: expected auto, f16, bf16, f32 or int8");
    }
    else if (f == "--yarn") {
        exec.yarn = float_arg(argc, argv, i, a, 1.0f);
        if (*exec.yarn == 1.0f) throw UsageError("--yarn: a factor above 1");
    }
    else if (f == "--yarn-original-ctx") exec.yarn_original = count_arg<size_t>(argc, argv, i, a, 1);
    else return false;
    return true;
}


// The ids `--chat` makes of a prompt: one user message through the model's chat template with the assistant's header after it, as the server's chat routes render a conversation of that one message.
// With `images` the message's content is that many images, then the text, as parts.
std::vector<uint32_t> chat_ids(const chat::ChatFormat& format, const bpe::Tokenizer& tok, const std::string& text, size_t images = 0) {
    chat::Message m{ "user", text, std::nullopt };
    if (images) {
        m.parts.assign(images, chat::ContentPart{ true, "" });
        m.parts.push_back(chat::ContentPart{ false, text });
    }
    return format.encode(tok, { m }, true);
}

// --mmproj, --image and --image-max-tokens, which generate and logits take with --chat: the vision encoder's file and the images the one user message holds before its text (docs/VISION.md, section 6).
struct Images {
    std::string mmproj;
    std::vector<std::string> files;
    std::optional<uint64_t> max_tokens;
    // Every image's bytes, read before the model is opened.
    std::vector<std::string> read(const std::string& command) const {
        std::vector<std::string> bytes;
        for (const std::string& f : files) bytes.push_back(read_text_file(f, command));
        return bytes;
    }
    // The flags given together and with --chat, or none of them.
    void check(bool as_chat) const {
        if (files.empty() && mmproj.empty() && !max_tokens) return;
        if (files.empty()) throw UsageError(mmproj.empty() ? "--image-max-tokens sizes the images --image gives" : "--mmproj encodes the images --image gives");
        if (mmproj.empty()) throw UsageError("--image needs the vision encoder --mmproj names");
        if (!as_chat) throw UsageError("--image places its images in the one user message --chat sends");
    }
};

// The files an `--image` value lists, comma-separated, an empty entry refused.
std::vector<std::string> image_files(const std::string& list) {
    std::vector<std::string> files;
    for (const auto& entry : core::comma_list(list)) {
        if (entry.empty()) throw UsageError("--image: an empty entry in '" + list + "'");
        files.push_back(entry);
    }
    return files;
}

// One of the image flags; true when `f` is one of them.
// The stop texts with the one a repeated `--stop` adds, each at most stop_bytes long and at most stop_texts of them.
std::vector<std::string> with_stop(std::vector<std::string> stops, std::string text, const std::string& a) {
    if (text.size() > infer::Sampling::stop_bytes) throw UsageError(a + " takes a text of at most " + std::to_string(infer::Sampling::stop_bytes) + " bytes");
    stops.push_back(std::move(text));
    if (stops.size() > infer::Sampling::stop_texts) throw UsageError(a + " is given at most " + std::to_string(infer::Sampling::stop_texts) + " times");
    return stops;
}

bool images_flag(int argc, char** argv, int& i, const std::string& a, std::string_view f, Images& images) {
    if (f == "--mmproj") images.mmproj = nonempty_value(argc, argv, i, a, "a path");
    else if (f == "--image") images.files = image_files(nonempty_value(argc, argv, i, a, "a path"));
    else if (f == "--image-max-tokens") images.max_tokens = count_arg<uint64_t>(argc, argv, i, a, 1);
    else return false;
    return true;
}

// The prompt `--chat` makes of `text` with `images`: the rendered message's ids with each image's pad run, and the runs its rows are read from, the encoder opened on the model's embedding device at the model's dtype.
infer::ImagePrompt image_turn(const infer::LoadedModel& loaded, const Images& images, const std::vector<std::string>& bytes, const std::string& text) {
    const auto vision = infer::open_vision(images.mmproj, *loaded.model, loaded.file, *loaded.tok, loaded.dtype.effective, images.max_tokens);
    return infer::image_prompt(*vision, chat_ids(loaded.chat, *loaded.tok, text, bytes.size()), bytes);
}

// The sources a `--drafter` value lists, in the order they are tried: lookup, embedded or a drafter file, or off alone.
// Each rule is decided by the words: no empty entry, a source once, off alone, one source that runs a model, and lookup only ahead of it.
std::vector<std::string> drafter_sources(const std::string& value) {
    std::vector<std::string> sources;
    for (const auto& entry : core::comma_list(value)) {
        if (entry.empty()) throw UsageError("--drafter: an empty entry in '" + value + "'");
        if (std::find(sources.begin(), sources.end(), entry) != sources.end()) throw UsageError("--drafter: " + entry + " is listed twice");
        sources.push_back(entry);
    }
    const auto runs_model = [](const std::string& s) { return s != "lookup" && s != "off"; };
    if (sources.size() > 1 && std::find(sources.begin(), sources.end(), "off") != sources.end()) throw UsageError("--drafter: off stands alone");
    const auto model = std::find_if(sources.begin(), sources.end(), runs_model);
    if (model == sources.end()) return sources;
    const auto second = std::find_if(model + 1, sources.end(), runs_model);
    if (second != sources.end()) throw UsageError("--drafter: " + *model + " and " + *second + " both run a model; give one");
    if (model + 1 != sources.end()) throw UsageError("--drafter: lookup comes before a drafter that runs a model; give lookup first, as lookup," + *model);
    return sources;
}

// The phases a `--phases` value lists for a model bench; none is empty, unknown or listed twice.
BenchPhases bench_phases(const std::string& value) {
    BenchPhases p{value, false, false, false, false, false};
    for (const auto& name : core::comma_list(value)) {
        bool* phase = name == "pp" ? &p.pp : name == "tg" ? &p.tg : name == "tg-forced" ? &p.tg_forced : name == "rollback" ? &p.rollback : name == "draft-phase" ? &p.draft_phase : nullptr;
        if (!phase) throw UsageError("--phases takes pp, tg, tg-forced, rollback and draft-phase, comma separated, not '" + name + "'");
        if (*phase) throw UsageError("--phases: " + name + " is listed twice");
        *phase = true;
    }
    return p;
}

// The sources in the flag's own spelling, which it reads back.
std::string join_sources(const std::vector<std::string>& sources) {
    std::string joined;
    for (const auto& source : sources) joined += (joined.empty() ? "" : ",") + source;
    return joined;
}

// --draft-max sizes what a drafter drafts, so a line that names no drafter, or only off, is refused rather than ignored.
void check_drafts(const GivenFlags& given, const Drafts& drafts) {
    const std::string spelled = given.spelling("--draft-max");
    if (drafts.sources.empty() && !spelled.empty()) throw UsageError(spelled + " is the most drafts a drafter makes; give --drafter");
}

// --drafter and --draft-max, which generate, chat and serve take; true when `f` is one of them.
bool drafts_flag(int argc, char** argv, int& i, const std::string& a, std::string_view f, Drafts& drafts) {
    if (f == "--drafter") {
        const auto sources = drafter_sources(flag_value(argc, argv, i, a));
        drafts.embedded = false;
        drafts.proposer.reset();
        drafts.file.clear();
        drafts.lookup_first = false;
        drafts.sources.clear();
        drafts.lookup_first = sources.size() == 2;
        for (const auto& source : sources) {
            if (source == "off") continue;
            drafts.sources.push_back(source);
            if (source == "lookup") {
                if (!drafts.lookup_first) drafts.proposer = std::make_unique<infer::spec::Lookup>();
            } else if (source == "embedded") drafts.embedded = true;
            else drafts.file = source;
        }
        return true;
    }
    if (f == "--draft-max") {
        drafts.draft_max = (size_t)int_arg(argc, argv, i, a, 1, infer::spec::kMaxDrafts);
        return true;
    }
    return false;
}

// The history a prompt's command holds, which the fit budgets in place of the context (infer::LoadHistory): the text's tokens, raw or in the chat template, encoded into `ids`, and `more` after them.
// An image prompt has none, since its tokens are known only once its encoder reads it, so its fit budgets the whole context.
std::function<infer::LoadHistory(const infer::LoadedModel&)> prompt_history(const std::string& prompt, bool as_chat, bool images, size_t more, std::vector<uint32_t>& ids) {
    if (images) return {};
    return [&prompt, as_chat, more, &ids](const infer::LoadedModel& l) {
        ids = as_chat ? chat_ids(l.chat, *l.tok, prompt) : l.tok->encode(prompt);
        return infer::LoadHistory{ids.size() + more, &ids};
    };
}

int cmd_generate(const std::string& model_path, const std::string& prompt, bool as_chat, const infer::Sampling& gp, const ExecOptions& exec,
                 Drafts& drafts, const Images& images = {}) {
    const std::vector<std::string> image_bytes = images.read("generate");
    cli::Console out(std::cout, cli::terminal_columns(stdout));
    cli::Console status(std::cerr, cli::terminal_columns(stderr));
    if (status) status.title("generate");
    const bool progress = exec.verbose || bool(status);
    std::vector<uint32_t> text_ids;
    const auto history = prompt_history(prompt, as_chat, !image_bytes.empty(), (size_t)gp.max_tokens, text_ids);
    Open open;
    open.progress = progress;
    open.threads = exec.threads;
    open.show_plan = exec.verbose;
    if (!image_bytes.empty()) open.mmproj = images.mmproj;
    open.image_max_tokens = images.max_tokens;
    infer::LoadShape shape = drafts.shape();
    shape.history = history;
    const auto loaded = open_model(model_path, exec, open, shape);
    bpe::Tokenizer& tok = *loaded->tok;
    infer::Model& model = *loaded->model;
    attach_drafts(drafts, *loaded, exec, progress);
    const int decode_threads = model.threads_available();
    infer::RNG rng;
    if (gp.seed) rng.seed(gp.seed);

    infer::ImagePrompt turn;
    loaded->chat.refuse_image_text(prompt);
    if (!image_bytes.empty()) turn = image_turn(*loaded, images, image_bytes, prompt);
    else turn.ids = std::move(text_ids);
    const std::vector<uint32_t>& ids = turn.ids;
    if (ids.empty()) throw std::runtime_error("generate: empty prompt");

    double pp_ms = 0;
    if (exec.verbose) model.time_cards(infer::Model::Phase::none);
    const std::vector<float> logits = prefill_turn(model, exec, ids, decode_threads, progress, [&](double ms) {
        pp_ms = ms;
        if (exec.verbose) model.time_cards(infer::Model::Phase::prompt);
        if (status && ms > 0) status.field("Prompt rate", cli::decimal(1e3 * ids.size() / ms, 2) + " tok/s");
        if (out) return;
        if (exec.verbose) std::cout << "prompt tokens: " << ids.size() << "\n";
        // Preserve fractional throughput for slow models.
        printf("pp: %zu tok, %.0f ms, %.2f tok/s\n", ids.size(), pp_ms, (double)ids.size() / (pp_ms / 1e3));
    }, 0, turn.runs);
    if (out && status) std::cout << '\n';
    const auto t0 = std::chrono::steady_clock::now();
    const auto drafting = drafts.drafting(ids);
    if (drafting) drafting->images = model.image_rows();
    std::vector<uint32_t> gen = infer::generate(model, tok, gp, rng, logits, emit_text, drafting.get());
    std::cout << "\n";
    double tg_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (exec.verbose) model.time_cards(infer::Model::Phase::reply);
    if (out) {
        out.section("Timing");
        out.table({"Phase", "Tokens", "Time (ms)", "Rate (tok/s)"},
                  {{"Prompt", std::to_string(ids.size()), cli::decimal(pp_ms, 0), cli::decimal(1e3 * ids.size() / pp_ms, 2)},
                   {"Generation", std::to_string(gen.size()), cli::decimal(tg_ms, 0), cli::decimal(1e3 * gen.size() / tg_ms, 2)}});
    } else
        printf("tg: %zu tok, %.0f ms, %.2f tok/s\n", gen.size(), tg_ms, (double)gen.size() / (tg_ms / 1e3));
    if (exec.verbose) {
        show_reply(model, gen, drafting.get());
        matrix_record(*loaded);
    }
    return 0;
}

// `then_ids` appends exact generated IDs without re-tokenizing their text, and `last` reports the final positions, through the batched passes a prompt takes or with `per_token` one at a time through step.
// The --verbose line of a command that reads its text in batched passes or, with --per-token, through decode steps.
void show_pass_threads(const ExecOptions& exec, bool per_token, const infer::Model& model) {
    if (exec.verbose) std::cerr << "threads: " << (per_token ? "decode " : "prefill ") << model.threads_available() << "\n";
}

// A logits run's model, opened as the flags ask, and the prompt it reads: the text's tokens, raw or in the chat template, or its turn with the images, then the ids the `then_ids` file lists.
struct LogitsRun {
    std::unique_ptr<infer::LoadedModel> loaded;
    infer::ImagePrompt turn;
};
// The --then-ids file is read and its ids counted before the load, which budgets them, and checked against the model's vocabulary after it.
LogitsRun open_logits(const std::string& model_path, const std::string& text, bool as_chat, const ExecOptions& exec, const std::string& then_ids, const Images& images, bool progress) {
    const std::vector<std::string> image_bytes = images.read("logits");
    const std::string then_text = then_ids.empty() ? std::string() : read_text_file(then_ids, "logits");
    LogitsRun run;
    const auto history = prompt_history(text, as_chat, !image_bytes.empty(), token_ids(then_text, size_t(1) << 32).size(), run.turn.ids);
    Open open;
    open.progress = progress;
    open.threads = exec.threads;
    open.show_plan = exec.verbose;
    if (!image_bytes.empty()) open.mmproj = images.mmproj;
    open.image_max_tokens = images.max_tokens;
    infer::LoadShape shape;
    shape.history = history;
    run.loaded = open_model(model_path, exec, open, shape);
    const infer::LoadedModel& loaded = *run.loaded;
    loaded.chat.refuse_image_text(text);
    if (!image_bytes.empty()) run.turn = image_turn(loaded, images, image_bytes, text);
    const std::vector<uint32_t> more = token_ids(then_text, loaded.model->n_vocab());
    run.turn.ids.insert(run.turn.ids.end(), more.begin(), more.end());
    if (run.turn.ids.empty()) throw std::runtime_error("logits: empty prompt");
    return run;
}

// These logits support the external correctness gate in docs/ROADMAP.md #8.
int cmd_logits(const std::string& model_path, const std::string& text, bool as_chat,
               int topn, const ExecOptions& exec, const std::string& then_ids = "", size_t last = 0, bool per_token = false, const Images& images = {}) {
    cli::Console status(std::cerr, cli::terminal_columns(stderr));
    if (status) status.title("logits");
    const LogitsRun opened = open_logits(model_path, text, as_chat, exec, then_ids, images, bool(status));
    infer::LoadedModel& loaded = *opened.loaded;
    infer::Model& model = *loaded.model;
    const infer::ImagePrompt& turn = opened.turn;
    const std::vector<uint32_t>& ids = turn.ids;

    show_pass_threads(exec, per_token, model);

    // Ranked by the top list the server's log-probabilities take, a tie to the lower id; the values printed are the raw logits.
    auto top = [&](const float* logits) { return infer::top_logprobs(logits, model.n_vocab(), 0.0, (size_t)topn); };
    const size_t from = ids.size() - std::min(last, ids.size());
    auto row = [&](size_t pos, const float* logits) {
        if (pos < from) return;
        printf("%zu", pos);
        for (const auto& t : top(logits)) printf(" %u %.6f", t.id, logits[t.id]);
        printf("\n");
    };
    printf("tokens: %zu\n", ids.size());
    std::vector<float> logits;
    const float* lp = nullptr;
    if (per_token) {
        for (const infer::MediaRun& run : turn.runs) model.add_media(run);
        for (size_t pos = 0; pos < ids.size(); ++pos) {
            lp = model.step((int)ids[pos]);
            if (last) row(pos, lp);
        }
    } else if (last) {
        model.score(ids, row, turn.runs);
    } else {
        logits = model.prefill(ids, 0, turn.runs);
        lp = logits.data();
    }
    if (!last)
        for (const auto& t : top(lp)) printf("%u %.6f\n", t.id, lp[t.id]);
    if (!status || exec.verbose) matrix_record(loaded);
    return 0;
}

int cmd_perplexity(const std::string& model_path, const std::string& text,
                   const ExecOptions& exec, int context_size, int chunks, bool per_token) {
    cli::Console out(std::cout, cli::terminal_columns(stdout));
    cli::Console status(std::cerr, cli::terminal_columns(stderr));
    if (status) status.title("perplexity");
    const int threads = exec.threads_batch > 0 ? exec.threads_batch : exec.threads;   // main refuses --threads-batch with --per-token
    Open open;
    open.progress = bool(status);
    open.threads = threads;
    open.show_plan = exec.verbose;
    const auto loaded = open_model(model_path, exec, open, {});
    bpe::Tokenizer& tok = *loaded->tok;
    infer::Model& model = *loaded->model;
    show_pass_threads(exec, per_token, model);

    loaded->chat.refuse_image_text(text);
    std::vector<uint32_t> ids = tok.encode(text);
    const auto result = infer::perplexity(model, ids, context_size, chunks, per_token);
    if (out && exec.verbose) out.section("Scoring windows");
    if (exec.verbose)
        for (size_t w = 0; w < result.windows.size(); ++w)
            printf("chunk %zu: scored %zu, mean NLL %.9f\n", w + 1, result.windows[w].scored, result.windows[w].nll / (double)result.windows[w].scored);
    double mean_nll = result.mean_nll();
    double ppl = std::exp(mean_nll);
    if (out) {
        out.section("Perplexity result");
        out.field("Perplexity", ppl);
        out.field("Mean NLL", cli::decimal(mean_nll, 9));
        out.field("Tokens", std::to_string(result.scored_tokens) + " scored, " + std::to_string(result.used_tokens) + " used, " + std::to_string(ids.size()) + " input");
        out.field("Windows", result.windows.size());
        out.field("Window size", std::to_string(result.context) + " tokens");
    } else {
        std::cout << "tokens: " << ids.size() << "\n";
        std::cout << "used tokens: " << result.used_tokens << "\n";
        std::cout << "scored tokens: " << result.scored_tokens << "\n";
        std::cout << "chunks: " << result.windows.size() << "\n";
        std::cout << "context size: " << result.context << "\n";
        printf("mean NLL: %.9f\n", mean_nll);
        std::cout << "perplexity: " << ppl << "\n";
    }
    if (!status || exec.verbose) matrix_record(*loaded);
    return 0;
}

// route-profile: the text's picks counted through the batched passes a prompt takes, written beside the model or where --out says.
// `text_file` is the file the text came from, or empty.
int cmd_route_profile(const std::string& model_path, const std::string& text, const std::string& text_file, ExecOptions exec, int context_size, const std::string& out) {
    infer::RouteCounter counter;
    exec.routes = counter.hook();
    cli::Console console(std::cout, cli::terminal_columns(stdout));
    cli::Console status(std::cerr, cli::terminal_columns(stderr));
    if (status) status.title("route-profile");
    Open open;
    open.progress = bool(status);
    open.threads = exec.threads_batch > 0 ? exec.threads_batch : exec.threads;
    open.show_plan = exec.verbose;
    const auto loaded = open_model(model_path, exec, open, {});
    const std::string path = out.empty() ? model_path + ".routes" : out;
    std::vector<std::string> sources = loaded->files;
    for (const std::string& file : {text_file, exec.route_head})
        if (!file.empty()) sources.push_back(file);
    // Refused before the passes, which can take hours, and again as the file is written.
    format::spare_sources(std::filesystem::u8path(path), sources);
    const std::vector<uint32_t> ids = loaded->tok->encode(text);
    if (ids.empty()) throw std::runtime_error("route-profile: the text has no tokens");
    const size_t window = std::min<size_t>(context_size > 0 ? (size_t)context_size : infer::kRouteWindow, (size_t)loaded->model->context_length());
    counter.texts(infer::route_texts(ids, window, [&](uint32_t id) { return loaded->tok->is_eos(id); }));
    infer::route_windows(*loaded->model, ids, window);
    core::Sha digest(true);
    digest.update(text.data(), text.size());
    const infer::RouteProfile profile = counter.profile(loaded->routes, digest.hex());
    infer::write_route_profile(path, profile, sources);
    if (console) {
        console.section("Routing profile");
        console.field("Output", path);
        console.field("Tokens", profile.tokens);
        console.field("Texts", profile.texts);
        console.field("Routed layers", profile.counts.size());
        console.field("Experts/layer", profile.experts);
        console.field("Picks / token", profile.picks);
        console.field("Routers", profile.routers);
    } else {
        std::cout << "routed layers: " << profile.counts.size() << "\n";
        std::cout << "experts a layer: " << profile.experts << "\n";
        std::cout << "picks a token: " << profile.picks << "\n";
        std::cout << "tokens: " << profile.tokens << "\n";
        std::cout << "texts: " << profile.texts << "\n";
        std::cout << "routers: " << profile.routers << "\n";
        std::cout << "profile: " << path << "\n";
    }
    return 0;
}

int cmd_chat(const std::string& model_path, const std::string& system, const infer::Sampling& gp, const ExecOptions& exec, Drafts& drafts) {
    cli::Console status(std::cerr, cli::terminal_columns(stderr));
    cli::Console out(std::cout, cli::terminal_columns(stdout));
    const bool interactive = out && cli::terminal_columns(stdin) > 0;
    if (status) status.title("chat");
    const bool progress = exec.verbose || bool(status);
    // A model that keeps a state keeps it where the next turn will begin, and two slots let a turn's checkpoint take over from the last one's.
    Open open;
    open.progress = progress;
    open.threads = exec.threads;
    open.show_plan = exec.verbose;
    infer::LoadShape shape = drafts.shape();
    shape.checkpoints = 2;
    const auto loaded = open_model(model_path, exec, open, shape);
    bpe::Tokenizer& tok = *loaded->tok;
    infer::Model& model = *loaded->model;
    attach_drafts(drafts, *loaded, exec, progress);
    const chat::ChatFormat& format = loaded->chat;
    format.require();
    const int decode_threads = model.threads_available();
    infer::RNG rng;
    if (gp.seed) rng.seed(gp.seed);

    std::vector<chat::Message> messages;
    messages.push_back({ "system", system, std::nullopt });
    std::vector<uint32_t> cached_ids;
    size_t kept_extent = 0;   // the length of the prompt whose rows the model's checkpoint holds

    if (interactive) out.section("Chat ready. Enter a message, or press Ctrl+C to quit.");
    else std::cout << "Chat ready (type your message; Ctrl+C to quit)\n" << std::flush;
    std::string line;
    for (;;) {
        if (interactive) std::cout << "\nYou> " << std::flush;
        if (!std::getline(std::cin, line)) break;
        messages.push_back({ "user", line, std::nullopt });

        std::vector<uint32_t> gen_ids = format.encode(tok, messages, true);
        if (gen_ids.empty()) throw std::runtime_error("chat: template produced an empty prompt");
        // Templates can rewrite previous turns or change token boundaries.
        // Reuse only an exact prefix; an unchanged prompt also needs fresh logits because generate() does not retain its final distribution.
        if (cached_ids.size() >= gen_ids.size() ||
            !std::equal(cached_ids.begin(), cached_ids.end(), gen_ids.begin())) {
            // A model that keeps a state goes back to its checkpoint within the shared prefix, whose rows the last prompt computed as this one computes them.
            size_t shared = 0;
            while (shared < cached_ids.size() && shared + 1 < gen_ids.size() && cached_ids[shared] == gen_ids[shared]) ++shared;
            const bool alike = model.keeps_state() && model.row_class(kept_extent) == model.row_class(gen_ids.size());
            const size_t reached = alike ? model.retract(shared) : 0;
            if (!reached) model.reset();
            cached_ids.resize(reached);
        }
        // The state is kept where the next turn begins: whole blocks of the conversation rendered without the generation prompt.
        size_t keep_at = 0;
        if (model.keeps_state()) {
            const size_t n = std::min(chat::stable_prefix(format, tok, messages, gen_ids), gen_ids.size() - 1);
            keep_at = model.block_floor(n);
            if (keep_at <= cached_ids.size()) keep_at = 0;
            else kept_extent = gen_ids.size();
        }
        if (interactive && status && !exec.verbose)
            status.field("Processing", std::to_string(gen_ids.size() - cached_ids.size()) + " new prompt tokens");
        const std::vector<float> logits = prefill_turn(model, exec, std::vector<uint32_t>(gen_ids.begin() + cached_ids.size(), gen_ids.end()),
                                                       decode_threads, progress && (!interactive || exec.verbose), {}, keep_at);
        cached_ids = std::move(gen_ids);
        const auto drafting = drafts.drafting(cached_ids);
        if (interactive) std::cout << "Assistant> " << std::flush;
        std::vector<uint32_t> reply = infer::generate(model, tok, gp, rng, logits, emit_text, drafting.get());
        std::cout << "\n" << std::flush;
        // The token a reply ends on, a stop match's or the limit's, is returned without being fed.
        // EOS is excluded; the next rendered turn supplies its own closing tokens.
        const size_t fed = (size_t)model.n_tokens() - cached_ids.size();
        cached_ids.insert(cached_ids.end(), reply.begin(), reply.begin() + fed);

        messages.push_back(format.assistant(tok, reply));
    }
    return 0;
}


void serve_loaded(const std::string& model_path, const server::Config& cfg, const ExecOptions& exec, Drafts& drafts, const Images& images, size_t listed, server::Front& front);

// The keys the server admits, from the flags: auth is on unless --no-auth says otherwise, so a server without a key and without that flag does not start (docs/SERVER.md, Authentication).
// A bad key is a usage error naming the flag; a key file that cannot be opened fails as a missing model does.
server::Auth serve_auth(const server::Config& cfg) {
    if (!cfg.api_key_file.empty() && cfg.no_auth) throw UsageError("--api-key-file and --no-auth set the same thing; give one of them");
    if (cfg.api_key_file.empty() && !cfg.no_auth) throw UsageError("serve needs --api-key-file PATH, or --no-auth to serve every client");
    if (cfg.no_auth) return server::Auth::everyone();
    if (!std::filesystem::exists(std::filesystem::u8path(cfg.api_key_file))) throw std::runtime_error("cannot open file: " + cfg.api_key_file);
    try {
        std::string warning;
        server::Auth auth = server::Auth::file(cfg.api_key_file, &warning);
        if (!warning.empty()) std::cerr << warning << "\n";
        return auth;
    } catch (const std::runtime_error& e) {
        throw UsageError("--api-key-file: " + std::string(e.what()));
    }
}

// llmx serve: the multi-user server of docs/SERVER.md over one model.
int cmd_serve(const std::string& model_path, const server::Config& cfg, const ExecOptions& exec, Drafts& drafts, const Images& images) {
    // The flags' own refusals and a model path with nothing there, as the load would refuse it, come before the server listens, so a mistyped line fails at once.
    const auto specs = exec_specs(exec);
    const server::Auth auth = serve_auth(cfg);
    if (!std::filesystem::exists(std::filesystem::u8path(model_path))) throw std::runtime_error("cannot open file: " + model_path);
    // The server listens before it loads, so /v1/health tells how its start goes (docs/SERVER.md, Startup).
    http::Listener listener(cfg.host, cfg.port);
    server::Startup startup(std::filesystem::u8path(model_path).filename().u8string());
    startup.begin("devices");
    // Before the front's threads; a client that connects meanwhile waits in the listener's queue.
    backend::open_runtimes(specs);
    cli::Console status(std::cerr, cli::terminal_columns(stderr));
    if (status) {
        status.title("serve");
        status.field("Listening", "http://" + cfg.host + ":" + std::to_string(listener.port()));
        if (auth.open()) status.field("Warning", "No authentication. Any connected client may use the server.");
        else status.field("Authentication", "API key required");
    } else if (auth.open()) std::cerr << "server: no authentication: every client that reaches " << cfg.host << ":" << listener.port() << " may use it\n";
    server::Front front(listener, startup, server::connection_limit(cfg), auth);
    try {
        serve_loaded(model_path, cfg, exec, drafts, images, specs.size(), front);
    } catch (const std::exception& e) {
        startup.fail(e.what());
        throw;
    }
    return 0;
}

// The rest of `serve` once the server listens: the model loaded, the start recorded as it goes, then the routes served on `front`.
void serve_loaded(const std::string& model_path, const server::Config& cfg, const ExecOptions& exec, Drafts& drafts, const Images& images, size_t listed, server::Front& front) {
    server::Startup& startup = front.startup();
    Open open;
    open.progress = true;
    open.threads = exec.threads;
    open.timed = cfg.timing;
    open.watch = [&](const infer::LoadStep& step) { startup.step(step); };
    open.mmproj = images.mmproj;
    open.image_max_tokens = images.max_tokens;
    infer::LoadShape shape = server::load_shape(cfg.max_seqs, cfg.passes, listed, drafts.mark_rows(), exec.cpu_moe, exec.expert_cache);
    shape.checkpoints = cfg.state_checkpoints;
    shape.drafter = drafts.embedded;
    shape.drafter_file = drafts.file;
    shape.argmax_passes = true;
    shape.host_budget = cfg.host_cache_bytes;
    const auto loaded = open_model(model_path, exec, open, shape);
    bpe::Tokenizer& tok = *loaded->tok;
    infer::Model& model = *loaded->model;
    server::Prepared prepared = server::prepare(cfg, model_path, *loaded, drafts, images.mmproj, images.max_tokens,
                                                [] { return (hub::default_cache("--disk-cache-dir") / "kv").u8string(); }, startup);
    server::Config& c = prepared.config;
    const size_t limit = prepared.limit, rows = prepared.lookup_rows;
    const bool host_given = prepared.host_given;
    const std::string states = prepared.state_room ? " (" + std::to_string(prepared.state_room >> 20) + " MiB of it for states)" : std::string();
    const std::unique_ptr<infer::Vision>& vision = prepared.vision;
    // A split's plan, what each device was given, so a lopsided placement shows in the log.
    std::cerr << loaded->plan;
    const auto [kv_k, kv_v] = model.cache_types();
    const std::string cache_types = std::string(backend::kv_type_name(kv_k)) + "/" + backend::kv_type_name(kv_v);
    const int threads = model.threads_available();
    cli::Console status(std::cerr, cli::terminal_columns(stderr));
    // The line the start ends with, which serve writes once the routes are served.
    std::ostringstream serving;
    if (status) {
        status.section("Server configuration");
        status.field("Device", exec.device);
        if (threads) status.field("CPU workers", threads);
        status.field("Load mode", c.load_mode);
        status.field("Context", std::to_string(limit) + " tokens per request");
        status.field("KV cache", std::to_string(model.kv_tokens_total()) + " tokens shared, " + cache_types);
        status.field("KV sizing", exec.kv_tokens > 0 ? "Requested with --kv-tokens" :
                     !loaded->kv_kept_context.empty() ? "Model context default" : "Fits available memory");
        status.field("Active limit", std::to_string(c.max_seqs) + (c.max_seqs == 1 ? " sequence" : " sequences"));
        status.field("Queue limit", std::to_string(c.max_queue) + (c.max_queue == 1 ? " request" : " requests"));
        status.field("Host cache", std::to_string(*c.host_cache_bytes >> 20) + " MiB for evicted prefixes" + states);
        if (rows) status.field("Lookup tables", std::to_string(rows >> 20) + " MiB of hot rows in host memory");
        if (model.keeps_state()) {
            std::string checkpoints = std::to_string(model.checkpoint_slots());
            if (loaded->checkpoint_kv_tokens) checkpoints += " using " + std::to_string(loaded->checkpoint_kv_tokens) + " KV tokens";
            status.field("Checkpoints", checkpoints);
        }
        if (!drafts.sources.empty()) status.field("Drafting", join_sources(drafts.sources));
        if (vision) status.field("Image limit", std::to_string(vision->encoder->architecture().max_tokens(vision->params)) + " tokens");
    } else {
        serving << "serving " << c.model_name << " on http://" << c.host << ":" << front.listener().port()
              << " (device " << exec.device << ", up to " << c.max_seqs << " sequences over "
              << model.kv_tokens_total() << " KV tokens, a request holding up to " << limit << " tokens"
              << (model.keeps_state() ? ", " + std::to_string(model.checkpoint_slots()) + " state checkpoints" : std::string())
              << (loaded->checkpoint_kv_tokens ? " taking " + std::to_string(loaded->checkpoint_kv_tokens) + " KV tokens" : std::string())
              << (drafts.sources.empty() ? std::string() : ", drafting " + join_sources(drafts.sources) + (model.keeps_state() ? " for up to " + std::to_string(model.mark_slots()) + " requests at once" : std::string()))
              << (vision ? ", reading images of up to " + std::to_string(vision->encoder->architecture().max_tokens(vision->params)) + " tokens" : std::string())
              << ", " << (*c.host_cache_bytes >> 20) << " MiB of host memory for evicted prefixes" << states
              << (rows ? " and " + std::to_string(rows >> 20) + " MiB for the lookup tables' hot rows" : std::string())
              << ", queue of " << c.max_queue << ")";
        std::cerr << "server: KV cache " << cache_types << ", "
                  << (threads ? std::to_string(threads) + " CPU threads" : std::string("no layer on the CPU")) << ", load mode " << c.load_mode << "\n";
    }
    const size_t requested_context = c.ctx_size ? c.ctx_size : (size_t)model.context_length();
    if (!status && !loaded->kv_kept_context.empty())
        std::cerr << "server: the KV pool is the model's context, without --kv-tokens: " << loaded->kv_kept_context << "\n";
    if (limit < requested_context) {
        if (status) status.field("Context limit", "The KV pool caps requests below " + std::to_string(requested_context) + " tokens");
        else std::cerr << "server: a request holds at most the pool's " << limit << " tokens, fewer than the " << (c.ctx_size ? "--ctx-size" : "model's context") << " of "
                       << requested_context << "\n";
    }
    if (const std::string why = server::no_turns(model, *c.host_cache_bytes, host_given, limit); !why.empty()) {
        if (status) status.field("Cache warning", why);
        else std::cerr << "server: " << why << "\n";
    }
    auto ready = +[](size_t passes, size_t stages, size_t samplers) noexcept {
        core::note("  Pass limit      %zu over %zu stage%s\n  Sampling        %zu worker thread%s\n\nReady for requests",
                     passes, stages, stages == 1 ? "" : "s", samplers, samplers == 1 ? "" : "s");
    };
    auto completed = +[](const server::Scheduler::Completion& request) noexcept {
        char first[48] = "no first token", rate[40] = "";
        if (request.first_token) std::snprintf(first, sizeof first, "%.0f ms to first token", request.timing.first_token_ms());
        if (request.generated > 1 && request.timing.predicted_ms > 0)
            std::snprintf(rate, sizeof rate, "\n  %.1f tok/s decode", request.timing.predicted_per_second(request.generated));
        char error[512];
        size_t length = 0;
        while (length < sizeof(error) - 4 && request.error[length]) {
            const auto c = static_cast<unsigned char>(request.error[length]);
            error[length++] = c < 32 || c == 127 ? ' ' : static_cast<char>(c);
        }
        if (request.error[length]) std::memcpy(error + length, "...", 4);
        else error[length] = '\0';
        const auto passes = request.details.passes();
        const auto restore = request.details.restore();
        const auto& timing = request.timing;
        char drafts[112] = "", stalled[64] = "", paused[144] = "", late[72] = "", costs[640] = "";
        if (passes.drafted || passes.verifies)
            std::snprintf(drafts, sizeof drafts, "\n  %llu drafted, %llu kept, %llu verification%s",
                          (unsigned long long)passes.drafted, (unsigned long long)passes.kept, (unsigned long long)passes.verifies, passes.verifies == 1 ? "" : "s");
        if (request.stalls)
            std::snprintf(stalled, sizeof stalled, "\n  Missed passes: %zu", request.stalls);
        if (request.pauses)
            std::snprintf(paused, sizeof paused, "\n  Pauses: %zu, %zu taken back, %zu tokens recomputed",
                          request.pauses, request.taken_back, request.recomputed);
        if (const size_t tokens = request.details.restore_late())
            std::snprintf(late, sizeof late, "\n  Late read: %zu tokens", tokens);
        if (restore.restores || restore.waits)
            std::snprintf(costs, sizeof costs,
                          "\n  Cache: %zu tokens restored from %s (%.1f MiB)\n"
                          "  Restores %zu, waits %zu, timeouts %zu, failures %zu\n"
                          "  Queue (ms): %.0f wait, %.0f hold, %.0f enqueue, %.0f other\n"
                          "  Prompt (ms): %.0f first pass, %.0f other\n"
                          "  Overlap (ms): %.0f read, %.0f slabs, %.0f copies\n"
                          "  After first token: %.0f ms",
                          restore.tokens, restore.kind, (double)restore.bytes / (1 << 20), restore.restores, restore.waits, restore.timeouts, restore.failed,
                          restore.wait_ms, restore.hold_ms, restore.enqueue_ms, timing.queued_ms - restore.wait_ms - restore.hold_ms - restore.enqueue_ms,
                          restore.first_pass_ms, timing.prompt_ms - restore.first_pass_ms, restore.read_ms, restore.slabs_ms, restore.copies_ms, restore.after_first_ms);
        core::note("\nRequest #%llu (%s)\n  %zu prompt, %zu reused, %zu generated\n  %.0f ms queued, %s%s\n"
                     "  %.0f ms preparing, %llu step%s, %.2f ms per pass%s%s%s%s%s%s%s",
                     (unsigned long long)request.id, request.reason, request.prompt, request.reused, request.generated,
                     timing.queued_ms, first, rate, timing.prepared_ms, (unsigned long long)passes.steps, passes.steps == 1 ? "" : "s", passes.mean_ms(timing),
                     drafts, stalled, paused, late, costs, *error ? "\n  Error: " : "", error);
    };
    server::serve(model, tok, loaded->chat, c, front, serving.str(), status ? ready : nullptr, status ? completed : nullptr);
}

} // namespace

#include "cli/usage.hpp"

static int run_command(int argc, char** argv) {
    const core::Utf8Args utf8_args(argc, argv);
#if defined(_WIN32)
    SetConsoleOutputCP(CP_UTF8);
#else
    // Linux gives process 1 of a container no default action for a signal, so there a handler ends it, until serve sets its own.
    if (::getpid() == 1) {
        for (int sig : {SIGTERM, SIGINT}) std::signal(sig, [](int s) { ::_exit(128 + s); });
    }
#endif
    const std::string cmd = argc > 1 ? argv[1] : "";
    try {
        if (argc < 2) { print_usage({}, std::cout); return 1; }
        if (long_spelling(cmd) == "--help") {
            if (argc == 2) { print_usage({}, std::cout); return 0; }
            throw UsageError(cmd + " takes nothing after it; a command's page is llmx <command> --help");
        }
        if (argc == 3 && long_spelling(argv[2]) == "--help" && print_usage(cmd, std::cout)) return 0;
        if (long_spelling(cmd) == "--version") {
            if (argc > 2) throw UsageError(cmd + " takes nothing after it");
            std::cout << "llmx " << build_id::version() << " numerics " << std::string(build_id::numerics()).substr(0, 16) << "\n";
            return 0;
        }

        if (cmd == "pull") {
            if (argc < 3) throw UsageError("missing the <owner/repo> or <owner/repo>:<quant> to download");
            const std::string target = argv[2];
            const auto colon = target.find(':');
            hub::PullOptions options;
            options.repo = target.substr(0, colon);
            if (colon != std::string::npos) options.quant = target.substr(colon + 1);
#ifdef _WIN32
            char* token = nullptr;
            size_t token_size = 0;
            if (_dupenv_s(&token, &token_size, "HF_TOKEN")) throw std::runtime_error("pull: cannot read HF_TOKEN");
            std::unique_ptr<char, decltype(&std::free)> token_owner(token, &std::free);
            if (token) options.token = token;
#else
            if (const char* token = std::getenv("HF_TOKEN")) options.token = token;
#endif
            GivenFlags given;
            for (int i = 3; i < argc; ++i) {
                const int at = i;
                const std::string flag = argv[i];
                const std::string_view f = long_spelling(flag);
                if (f == "--revision") options.revision = flag_value(argc, argv, i, flag);
                else if (f == "--file") options.filename = nonempty_value(argc, argv, i, flag, "a file name");
                else if (f == "--cache-dir") options.cache = std::filesystem::u8path(nonempty_value(argc, argv, i, flag, "a path"));
                else if (f == "--parallel") options.parallel = int_arg(argc, argv, i, flag, 1u, hub::max_parallel_streams);
                else throw UsageError("unknown flag: " + flag);
                given.take(flag, f, i > at);
            }
            // A colon asks for a GGUF quant, which an empty one does not name.
            if (colon != std::string::npos) hub::validate_quant(options.quant);
            const int columns = cli::terminal_columns(stderr);
            if (columns) cli::Console(std::cerr, columns).title("pull");
            cli::PullPrinter printer(std::cerr, columns);
            const auto path = hub::pull(options, std::ref(printer));
            std::cout << path.u8string() << '\n';
            return 0;
        }


        if (cmd == "generate" || cmd == "chat") {
            const bool chat = cmd == "chat";
            if (argc < 3) throw UsageError("missing the model");
            infer::Sampling gp;
            ExecOptions exec;
            std::string system = kChatSystem;
            std::string prompt;
            bool have_prompt = false, as_chat = false;
            GivenFlags given;
            Drafts drafts;
            Images images;
            // generate takes its prompt from the file `--file` or `-f` names right after the model, as logits and perplexity take their text, for a prompt longer than a command line holds.
            const std::string third = argc > 3 ? argv[3] : "";
            const int first = !chat && long_spelling(third) == "--file" ? text_arg(argc, argv) : 3;
            have_prompt = first == 5;
            for (int i = first; i < argc; i++) {
                const int at = i;
                const std::string a = argv[i];
                const std::string_view f = long_spelling(a);
                if (!chat) no_second_text(a, f);
                if (f == "--max-tokens") gp.max_tokens = count_arg(argc, argv, i, a, 1);
                else if (f == "--temp") gp.temp = float_arg(argc, argv, i, a, infer::Sampling::temp_range.lo, infer::Sampling::temp_range.hi);
                else if (f == "--top-k") gp.top_k = int_arg(argc, argv, i, a, infer::Sampling::top_k_range.lo, infer::Sampling::top_k_range.hi);
                else if (f == "--top-p") gp.top_p = float_arg(argc, argv, i, a, infer::Sampling::top_p_range.lo, infer::Sampling::top_p_range.hi);
                else if (f == "--penalty") gp.penalty = float_arg(argc, argv, i, a, infer::Sampling::penalty_range.lo, infer::Sampling::penalty_range.hi);
                else if (f == "--presence-penalty") gp.presence_penalty = float_arg(argc, argv, i, a, infer::Sampling::presence_penalty_range.lo, infer::Sampling::presence_penalty_range.hi);
                else if (f == "--frequency-penalty") gp.frequency_penalty = float_arg(argc, argv, i, a, infer::Sampling::frequency_penalty_range.lo, infer::Sampling::frequency_penalty_range.hi);
                else if (f == "--min-p") gp.min_p = float_arg(argc, argv, i, a, infer::Sampling::min_p_range.lo, infer::Sampling::min_p_range.hi);
                else if (f == "--seed") gp.seed = int_arg<uint64_t>(argc, argv, i, a, 0);
                else if (f == "--stop") {
                    gp.stop = with_stop(std::move(gp.stop), nonempty_value(argc, argv, i, a, "a text"), a);
                }
                else if (f == "--ignore-eos") gp.ignore_eos = true;
                else if (drafts_flag(argc, argv, i, a, f, drafts)) {}
                else if (exec_flag(argc, argv, i, a, f, exec, true)) {}
                else if (f == "--system" && chat) system = flag_value(argc, argv, i, a);
                else if (f == "--chat" && !chat) as_chat = true;
                else if (f == "--chat-template-file") exec.chat_template_file = nonempty_value(argc, argv, i, a, "a path");
                else if (!chat && images_flag(argc, argv, i, a, f, images)) {}
                else if (f == "--verbose") exec.verbose = true;
                else if (!a.empty() && a[0] == '-') throw UsageError("unknown flag: " + a);
                else if (chat) throw UsageError("chat reads its messages from standard input, not '" + a + "'");
                else if (have_prompt) throw UsageError("a second prompt, '" + a + "'; quote the prompt to keep its spaces");
                else { prompt = a; have_prompt = true; }
                given.take(a, f, i > at);
            }
            check_drafts(given, drafts);
            if (chat) return cmd_chat(argv[2], system, gp, exec, drafts);
            if (!have_prompt) throw UsageError("missing the prompt");
            if (!as_chat && !exec.chat_template_file.empty()) throw UsageError("--chat-template-file renders the one user message --chat sends");
            images.check(as_chat);
            return cmd_generate(argv[2], first == 5 ? read_text_file(argv[4], cmd) : prompt, as_chat, gp, exec, drafts, images);
        }

        if (cmd == "route-profile") {
            ExecOptions exec;
            int context_size = 0;
            std::string out;
            GivenFlags given;
            const int first = text_arg(argc, argv);
            for (int i = first; i < argc; i++) {
                const int at = i;
                const std::string a = argv[i];
                const std::string_view f = long_spelling(a);
                no_second_text(a, f);
                if (f == "--ctx-size") context_size = count_arg(argc, argv, i, a, 1);
                else if (f == "--out") out = nonempty_value(argc, argv, i, a, "a path");
                else if (f == "--verbose") exec.verbose = true;
                else if (exec_flag(argc, argv, i, a, f, exec, true)) {}
                else throw UsageError("unknown flag: " + a);
                given.take(a, f, i > at);
            }
            return cmd_route_profile(argv[2], first == 5 ? read_text_file(argv[4], cmd) : argv[3], first == 5 ? argv[4] : "", exec, context_size, out);
        }

        if (cmd == "perplexity") {
            ExecOptions exec;
            int context_size = 0, chunks = 0;
            bool per_token = false;
            GivenFlags given;
            const int first = text_arg(argc, argv);
            for (int i = first; i < argc; i++) {
                const int at = i;
                const std::string a = argv[i];
                const std::string_view f = long_spelling(a);
                no_second_text(a, f);
                if (f == "--ctx-size") context_size = count_arg(argc, argv, i, a, infer::kMinPerplexityWindow);
                else if (f == "--chunks") chunks = int_arg(argc, argv, i, a, 1);
                else if (f == "--per-token") per_token = true;
                else if (f == "--verbose") exec.verbose = true;
                else if (exec_flag(argc, argv, i, a, f, exec, true)) {}
                else throw UsageError("unknown flag: " + a);
                given.take(a, f, i > at);
            }
            if (const std::string batch = given.spelling("--threads-batch"); per_token && !batch.empty())
                throw UsageError(batch + " sets the workers of batched passes, which --per-token does not run");
            const std::string text = first == 5 ? read_text_file(argv[4], cmd) : argv[3];
            return cmd_perplexity(argv[2], text, exec, context_size, chunks, per_token);
        }

        if (cmd == "logits") {
            ExecOptions exec;
            int topn = kLogitsTop;
            std::string then_ids;
            size_t last = 0;
            bool per_token = false;
            bool as_chat = false;
            Images images;
            GivenFlags given;
            const int first = text_arg(argc, argv);
            for (int i = first; i < argc; i++) {
                const int at = i;
                const std::string a = argv[i];
                const std::string_view f = long_spelling(a);
                no_second_text(a, f);
                if (f == "--top") topn = int_arg(argc, argv, i, a, 1);
                else if (f == "--then-ids") then_ids = nonempty_value(argc, argv, i, a, "a path");
                else if (f == "--last") last = (size_t)count_arg(argc, argv, i, a, 1);
                else if (f == "--per-token") per_token = true;
                else if (f == "--verbose") exec.verbose = true;
                else if (f == "--chat") as_chat = true;
                else if (f == "--chat-template-file") exec.chat_template_file = nonempty_value(argc, argv, i, a, "a path");
                else if (images_flag(argc, argv, i, a, f, images)) {}
                else if (exec_flag(argc, argv, i, a, f, exec, false)) {}
                else throw UsageError("unknown flag: " + a);
                given.take(a, f, i > at);
            }
            images.check(as_chat);
            if (!as_chat && !exec.chat_template_file.empty()) throw UsageError("--chat-template-file renders the one user message --chat sends");
            const std::string text = first == 5 ? read_text_file(argv[4], cmd) : argv[3];
            return cmd_logits(argv[2], text, as_chat, topn, exec, then_ids, last, per_token, images);
        }

        if (cmd == "tokenize") {
            if (argc != 4) throw UsageError("takes a model and a text");
            return cmd_tokenize(argv[2], argv[3]);
        }
        if (cmd == "detokenize") {
            if (argc != 4) throw UsageError("takes a model and a list of token ids");
            return cmd_detokenize(argv[2], argv[3]);
        }

        if (cmd == "quantize") {
            if (argc < 5 || argc > 6) throw UsageError("takes the JSON file, the binary file, the output file and optionally the type");
            return cmd_quantize(argv[2], argv[3], argv[4], argc == 6 ? argv[5] : kQuantType);
        }
        if (cmd == "dequantize") {
            if (argc != 5) throw UsageError("takes the model and the two output files");
            return cmd_dequantize(argv[2], argv[3], argv[4]);
        }
        if (cmd == "info") {
            if (argc != 3) throw UsageError("takes one model file");
            return cmd_info(argv[2]);
        }
        if (cmd == "serve") {
            if (argc < 3) throw UsageError("missing the model");
            server::Config cfg;
            ExecOptions exec;
            GivenFlags given;
            Drafts drafts;
            Images images;
            std::optional<uint64_t> host_bytes;
            for (int i = 3; i < argc; i++) {
                const int at = i;
                const std::string a = argv[i];
                const std::string_view f = long_spelling(a);
                if (f == "--host") cfg.host = flag_value(argc, argv, i, a);
                else if (f == "--api-key-file") cfg.api_key_file = nonempty_value(argc, argv, i, a, "a path");
                else if (f == "--no-auth") cfg.no_auth = true;
                else if (f == "--port") cfg.port = (uint16_t)int_arg(argc, argv, i, a, 0, 65535);   // 0 asks the system for a free port
                else if (f == "--max-seqs") cfg.max_seqs = (size_t)int_arg(argc, argv, i, a, 1);
                else if (f == "--max-queue") cfg.max_queue = (size_t)int_arg(argc, argv, i, a, 1);
                else if (f == "--passes") cfg.passes = (size_t)int_arg(argc, argv, i, a, 1);
                else if (f == "--state-checkpoints") cfg.state_checkpoints = int_arg(argc, argv, i, a, 0);
                else if (f == "--host-cache-bytes") host_bytes = bytes_arg(argc, argv, i, a, std::numeric_limits<size_t>::max());
                else if (f == "--disk-cache-bytes") cfg.disk.bytes = bytes_arg(argc, argv, i, a);
                else if (f == "--disk-cache-dir") cfg.disk.dir = nonempty_value(argc, argv, i, a, "a path");
                else if (f == "--disk-cache-floor") cfg.disk.floor = bytes_arg(argc, argv, i, a);
                else if (f == "--disk-cache-keep") cfg.disk.keep = true;
                else if (f == "--disk-cache-max-age") cfg.disk.max_age = seconds_arg(argc, argv, i, a);
                else if (f == "--disk-cache-adopt") {
                    const std::string v = nonempty_value(argc, argv, i, a, "exact or proved");
                    if (v != "exact" && v != "proved") throw UsageError("--disk-cache-adopt takes exact or proved, not " + v);
                    cfg.disk.adopt_proved = v == "proved";
                }
                else if (f == "--timing") cfg.timing = true;
                else if (f == "--context-overflow") {
                    const std::string v = nonempty_value(argc, argv, i, a, "refuse or shift");
                    if (v != "refuse" && v != "shift") throw UsageError("--context-overflow takes refuse or shift, not " + v);
                    cfg.context_shift = v == "shift";
                }
                else if (f == "--ctx-size") cfg.ctx_size = (size_t)count_arg(argc, argv, i, a, 1);
                else if (f == "--mmproj") images.mmproj = nonempty_value(argc, argv, i, a, "a path");
                else if (f == "--image-max-tokens") images.max_tokens = count_arg<uint64_t>(argc, argv, i, a, 1);
                else if (f == "--chat-template-file") exec.chat_template_file = nonempty_value(argc, argv, i, a, "a path");
                else if (drafts_flag(argc, argv, i, a, f, drafts)) {}
                else if (exec_flag(argc, argv, i, a, f, exec, false)) {}
                else throw UsageError("unknown flag: " + a);
                given.take(a, f, i > at);
            }
            if (host_bytes) cfg.host_cache_bytes = (size_t)*host_bytes;
            if (cfg.disk.adopt_proved && !cfg.disk.keep) throw UsageError("--disk-cache-adopt proved adopts what --disk-cache-keep left and leaves; give --disk-cache-keep");
            // Every other disk flag sets the tier --disk-cache-bytes sizes, which a size of 0, the default, leaves out.
            for (const char* flag : {"--disk-cache-dir", "--disk-cache-floor", "--disk-cache-keep", "--disk-cache-max-age", "--disk-cache-adopt"})
                if (!cfg.disk.bytes && !given.spelling(flag).empty()) throw UsageError(std::string(flag) + " sets the disk cache --disk-cache-bytes sizes, and it is 0; give --disk-cache-bytes");
            if (images.max_tokens && images.mmproj.empty()) throw UsageError("--image-max-tokens sizes the images the encoder --mmproj names reads");
            check_drafts(given, drafts);
            return cmd_serve(argv[2], cfg, exec, drafts, images);
        }
        if (cmd == "bench") {
            BenchNumbers n;
            BenchPhases phases;
            bool profile = false;
            Drafts drafts;
            bool p_given = false;
            std::string text, model_path, model_only, synthetic_only;   // the first flag given that only a model run reads, and the first only the synthetic bench reads
            ExecOptions exec;
            GivenFlags given;
            for (int i = 2; i < argc; i++) {
                const int at = i;
                const std::string a = argv[i];
                const std::string_view f = long_spelling(a, FlagScope::bench);
                if (f == "--size") { n.size = int_arg(argc, argv, i, a, 32); if (synthetic_only.empty()) synthetic_only = a; }
                else if (f == "--iters") { n.iters = int_arg(argc, argv, i, a, 1); if (synthetic_only.empty()) synthetic_only = a; }
                else if (f == "--prompt-tokens") { n.prompt = count_arg(argc, argv, i, a, 1); p_given = true; }
                else if (f == "--file") { text = nonempty_value(argc, argv, i, a, "a path"); if (model_only.empty()) model_only = a; }
                else if (f == "--decode-tokens") n.decode = count_arg(argc, argv, i, a, 1);
                else if (f == "--model") model_path = nonempty_value(argc, argv, i, a, "a path");
                else if (exec_flag(argc, argv, i, a, f, exec, false)) { if (f != "--device" && f != "--threads" && model_only.empty()) model_only = a; }
                else if (f == "--repeats") { n.repeats = int_arg(argc, argv, i, a, 1); if (model_only.empty()) model_only = a; }
                else if (f == "--seqs") { n.seqs = int_arg(argc, argv, i, a, 1); if (model_only.empty()) model_only = a; }
                else if (f == "--depth") { n.depth = count_arg(argc, argv, i, a, 0); if (model_only.empty()) model_only = a; }
                else if (f == "--profile") { profile = true; if (model_only.empty()) model_only = a; }
                else if (f == "--phases") { phases = bench_phases(flag_value(argc, argv, i, a)); if (model_only.empty()) model_only = a; }
                else if (drafts_flag(argc, argv, i, a, f, drafts)) { if (model_only.empty()) model_only = a; }
                else if (f == "--verbose") { exec.verbose = true; if (model_only.empty()) model_only = a; }
                else throw UsageError("unknown flag: " + a);
                given.take(a, f, i > at);
            }
            // The synthetic bench times one backend's kernels and reads only --device, --threads, --size, --iters, --p and --n; a model run reads neither --size nor --iters.
            if (model_path.empty() && !model_only.empty()) throw UsageError(model_only + " takes --model");
            if (!model_path.empty() && !synthetic_only.empty()) throw UsageError(synthetic_only + " is for the synthetic bench, not --model");
            if (n.size % 32 != 0) throw UsageError("--size must be a multiple of 32");
            // Batched decode already starts after each sequence's prompt.
            if (n.depth > 0 && n.seqs > 1) throw UsageError("--depth takes one sequence");
            if (profile) {
                const auto specs = backend::device_specs(exec.device);
                if (std::find(specs.begin(), specs.end(), "cpu") != specs.end()) throw UsageError("--profile times the kernels of Vulkan, ROCm and CUDA devices, not the CPU");
            }
            check_drafts(given, drafts);
            if (!phases.given.empty() && (phases.rollback || phases.draft_phase) && (drafts.sources.empty() || n.seqs > 1))
                throw UsageError("--phases rollback and draft-phase time a drafter on one sequence; give --drafter embedded or a file of MTP blocks, without --seqs");
            if (profile && !phases.pp && !phases.tg_forced && !phases.draft_phase) throw UsageError("--profile times the pp, tg-forced and draft-phase phases, and --phases names none of them");
            if (!model_path.empty())
                return cmd_bench_model(model_path, text, exec, text.empty() || p_given ? n.prompt : 0, n.decode, n.repeats, profile, phases, n.seqs, n.depth, drafts);
            return cmd_bench(n.size, n.iters, exec.threads, n.prompt, n.decode, exec.device);
        }
        std::cerr << "unknown command: " << cmd << "\n";
        return 2;
    } catch (const UsageError& e) {
        if (!print_usage(cmd, std::cerr)) print_usage({}, std::cerr);
        std::cerr << "\nerror: " << e.what() << "\n";
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}

// A closed standard output keeps its number, which the next file opened would otherwise take, and the command's text with it.
static void hold_output_number() {
#if !defined(_WIN32)
    if (::fcntl(STDOUT_FILENO, F_GETFD) >= 0) return;
    const int fd = ::open("/dev/null", O_RDONLY);
    if (fd < 0 || fd == STDOUT_FILENO) return;
    ::dup2(fd, STDOUT_FILENO);
    ::close(fd);
#endif
}

// The status a command ends with once what it wrote to standard output is out: std::cout and printf share that stream, whose error state lasts, so one look here covers every write before it.
static int finish_output(int status) {
    errno = 0;
    const bool flushed = std::fflush(stdout) == 0;
    const int reason = errno;
    if ((flushed && !std::ferror(stdout)) || status) return status;
#if defined(_WIN32)
    // A pipe refuses a write once its reader has left, which ends a program silently elsewhere, by SIGPIPE.
    if (GetFileType(GetStdHandle(STD_OUTPUT_HANDLE)) == FILE_TYPE_PIPE) return 1;
#endif
    std::cerr << "error: cannot write the output" << (flushed ? "" : std::string(": ") + std::strerror(reason)) << "\n";
    return 1;
}

int main(int argc, char** argv) {
    hold_output_number();
    return finish_output(run_command(argc, argv));
}
