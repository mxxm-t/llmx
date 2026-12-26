#include <array>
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
#include <charconv>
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
#include <unistd.h>
#endif

#include "config.hpp"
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

namespace {
using namespace cli;

// Defaults only the CLI owns, which each command's parser starts from and its help prints.
constexpr int kLogitsTop = 10;                                      // logits --top
constexpr const char* kChatSystem = "You are a helpful assistant.";  // chat --system
constexpr const char* kQuantType = "q8_0";                          // quantize without a type

// bench's numbers as its parser starts them, which its help prints as the defaults.
struct BenchNumbers {
    int size = 1024;    // the synthetic matrix width
    int iters = 5;      // the synthetic kernels' repetitions
    int prompt = 64;    // prompt tokens
    int decode = 64;    // decode tokens
    int repeats = 3;    // a model run's repetitions
    int seqs = 1;       // sequences decoding together
    int depth = 0;      // tokens of history each test runs after
};

// The value after `flag`, which a flag at the end of the line lacks.
std::string flag_value(int argc, char** argv, int& i, const std::string& flag) {
    if (i + 1 >= argc) throw UsageError(flag + " needs a value");
    return argv[++i];
}

// The value after a flag whose empty value would read as the flag not given; `what` names what the flag needs.
std::string nonempty_value(int argc, char** argv, int& i, const std::string& flag, const std::string& what) {
    std::string value = flag_value(argc, argv, i, flag);
    if (value.empty()) throw UsageError(flag + " needs " + what);
    return value;
}

enum class FlagScope { any, bench, non_bench };

struct OptionSpelling {
    std::string_view long_form;
    std::string_view short_form;
    std::string_view legacy = {};
    FlagScope scope = FlagScope::any;
};

// Parsing and help use the same spellings; only the token limit's -n depends on the command.
constexpr OptionSpelling kOptionSpellings[] = {
    {"--help", "-h"},
    {"--version", "-V"},
    {"--device", "-d"},
    {"--dtype", "-dt"},
    {"--yarn", "-y"},
    {"--yarn-original-ctx", "-yoc"},
    {"--layer-shares", "-ls"},
    {"--tensor-width", "-tw"},
    {"--threads", "-t"},
    {"--threads-batch", "-tb"},
    {"--ubatch", "-ub"},
    {"--kv-tokens", "-kv"},
    {"--cache-type-k", "-ctk"},
    {"--cache-type-v", "-ctv"},
    {"--n-cpu-moe", "-ncm"},
    {"--cpu-moe", "-cm"},
    {"--moe-stream-from", "-msf"},
    {"--expert-cache", "-ec"},
    {"--expert-profile", "-ep"},
    {"--route-head", "-rh"},
    {"--expert-host", "-eh"},
    {"--lookup-storage", "-lks"},
    {"--load-mode", "-lm"},
    {"--kernels", "-k"},
    {"--numerics", "-num"},
    {"--file", "-f"},
    {"--chat", "-ch"},
    {"--chat-template-file", "-ctf"},
    {"--mmproj", "-mm"},
    {"--image", "-im"},
    {"--image-max-tokens", "-imt"},
    {"--max-tokens", "-n", {}, FlagScope::non_bench},
    {"--stop", "-st"},
    {"--ignore-eos", "-ie"},
    {"--system", "-sys"},
    {"--verbose", "-v"},
    {"--temp", "-te"},
    {"--top-k", "-tk", "--topk"},
    {"--top-p", "-tp", "--topp"},
    {"--penalty", "-rp"},
    {"--presence-penalty", "-pres"},
    {"--frequency-penalty", "-fp"},
    {"--min-p", "-mp"},
    {"--seed", "-s"},
    {"--drafter", "-dr"},
    {"--draft-max", "-dm"},
    {"--host", "-ho"},
    {"--port", "-po"},
    {"--api-key-file", "-akf"},
    {"--no-auth", "-na"},
    {"--ctx-size", "-c"},
    {"--timing", "-tim"},
    {"--max-seqs", "-ms"},
    {"--max-queue", "-mq"},
    {"--passes", "-pa"},
    {"--host-cache-bytes", "-hcb"},
    {"--disk-cache-bytes", "-dcb"},
    {"--disk-cache-dir", "-dcd"},
    {"--disk-cache-floor", "-dcf"},
    {"--disk-cache-keep", "-dck"},
    {"--disk-cache-max-age", "-dcma"},
    {"--disk-cache-adopt", "-dca"},
    {"--context-overflow", "-co"},
    {"--state-checkpoints", "-sc"},
    {"--revision", "-rev"},
    {"--cache-dir", "-cd"},
    {"--parallel", "-par"},
    {"--chunks", "-ck"},
    {"--per-token", "-pt"},
    {"--top", "-top"},
    {"--then-ids", "-ti"},
    {"--last", "-l"},
    {"--out", "-o"},
    {"--prompt-tokens", "-p", "--p"},
    {"--decode-tokens", "-n", "--n", FlagScope::bench},
    {"--size", "-sz"},
    {"--iters", "-i"},
    {"--model", "-m"},
    {"--repeats", "-r", "--r"},
    {"--seqs", "-sq"},
    {"--depth", "-dep"},
    {"--profile", "-prof"},
};

const OptionSpelling* option_spelling(std::string_view arg, FlagScope scope = FlagScope::non_bench) {
    for (const auto& option : kOptionSpellings) {
        if (option.scope != FlagScope::any && option.scope != scope) continue;
        if (arg == option.long_form || arg == option.short_form || (!option.legacy.empty() && arg == option.legacy))
            return &option;
    }
    return nullptr;
}

std::string_view long_spelling(std::string_view arg, FlagScope scope = FlagScope::non_bench) {
    const auto* option = option_spelling(arg, scope);
    return option ? option->long_form : arg;
}

// The flags one command line gives, so a second value for a setting, in one spelling or two, is refused rather than overwriting the first.
class GivenFlags {
public:
    // Records `arg` once its branch has read it, `took_value` when the branch read a value after it; an argument without a dash is no flag.
    // A setting the line gave before is a usage error, unless this is the same switch again, which changes nothing, or --stop, each of which adds a stop text.
    void take(const std::string& arg, std::string_view flag, bool took_value) {
        if (arg.empty() || arg[0] != '-') return;
        const std::string_view name = setting(flag);
        if (std::find(std::begin(kRepeated), std::end(kRepeated), name) != std::end(kRepeated)) return;
        for (const auto& [earlier_name, earlier] : given_) {
            if (earlier_name != name) continue;
            if (!took_value && earlier == arg) return;
            throw UsageError(earlier == arg ? arg + " is given twice" : earlier + " and " + arg + " set the same thing; give one of them");
        }
        given_.emplace_back(std::string(name), arg);
    }
    // The spelling the line gave `flag`'s setting in, or empty when it gave none; `flag` is the long spelling.
    std::string spelling(std::string_view flag) const {
        for (const auto& [name, arg] : given_)
            if (name == flag) return arg;
        return {};
    }

private:
    // The flags each of which adds a value rather than setting one.
    static constexpr std::string_view kRepeated[] = {"--stop"};
    // --cpu-moe is --n-cpu-moe for every routed layer, so the two set one setting.
    static std::string_view setting(std::string_view flag) {
        return flag == "--cpu-moe" ? "--n-cpu-moe" : flag;
    }
    std::vector<std::pair<std::string, std::string>> given_;   // each setting's flag and the spelling that gave it
};

// The whole number after `flag`, from `lo` to `hi`.
template <class T = int>
T int_arg(int argc, char** argv, int& i, const std::string& flag, T lo, T hi = std::numeric_limits<T>::max()) {
    return whole_number<T>(flag_value(argc, argv, i, flag), flag, lo, hi);
}

// A suffix and what it multiplies by.
struct Unit {
    const char* name;
    uint64_t scale;
};

enum class Scaled { ok, malformed, too_large };

// The one reader of a number with a unit: digits, a fraction after a suffix when `fractions` that must scale to a whole number, then a suffix of `units`, in exact digit arithmetic.
// Sizes and counts fold case, and durations do not, since m and M would differ.
Scaled scaled_number(const std::string& text, const std::vector<Unit>& units, bool fold_case, bool fractions, uint64_t& out) {
    const auto digit = [](char c) { return c >= '0' && c <= '9'; };
    size_t p = 0;
    while (p < text.size() && digit(text[p])) p++;
    if (p == 0) return Scaled::malformed;
    size_t q = p, frac = 0;
    if (fractions && q < text.size() && text[q] == '.') {
        const size_t start = ++q;
        while (q < text.size() && digit(text[q])) q++;
        frac = q - start;
        if (frac == 0) return Scaled::malformed;
    }
    std::string suffix = text.substr(q);
    if (fold_case) for (char& c : suffix) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    uint64_t scale = 1;
    if (!suffix.empty()) {
        const Unit* found = nullptr;
        for (const Unit& u : units) if (suffix == u.name) found = &u;
        if (!found) return Scaled::malformed;
        scale = found->scale;
    } else if (frac) return Scaled::malformed;
    std::vector<unsigned> v;
    for (size_t k = 0; k < q; k++) if (digit(text[k])) v.push_back((unsigned)(text[k] - '0'));
    for (uint64_t m = scale; m > 1;) {
        const uint64_t f = m > (1u << 20) ? (1u << 20) : m;
        m /= f;
        uint64_t carry = 0;
        for (size_t k = v.size(); k-- > 0;) {
            const uint64_t x = v[k] * f + carry;
            v[k] = (unsigned)(x % 10);
            carry = x / 10;
        }
        std::vector<unsigned> top;
        for (; carry; carry /= 10) top.push_back((unsigned)(carry % 10));
        v.insert(v.begin(), top.rbegin(), top.rend());
    }
    for (size_t k = v.size() - frac; k < v.size(); k++) if (v[k]) return Scaled::malformed;
    std::string whole;
    for (size_t k = 0; k + frac < v.size(); k++) whole.push_back((char)('0' + v[k]));
    const size_t lead = whole.find_first_not_of('0');
    whole = lead == std::string::npos ? "0" : whole.substr(lead);
    const auto parsed = std::from_chars(whole.data(), whole.data() + whole.size(), out);
    return parsed.ec == std::errc() ? Scaled::ok : Scaled::too_large;
}

// The size after `flag`, in bytes: a whole number alone or a number (fractions allowed) followed by b, k, m, g or t, each also as kb or kib and so on, powers of 1024.
uint64_t bytes_arg(int argc, char** argv, int& i, const std::string& flag, uint64_t hi = std::numeric_limits<uint64_t>::max()) {
    static const std::vector<Unit> units = {{"b", 1ull}, {"k", 1ull << 10}, {"kb", 1ull << 10}, {"kib", 1ull << 10}, {"m", 1ull << 20}, {"mb", 1ull << 20}, {"mib", 1ull << 20},
                                            {"g", 1ull << 30}, {"gb", 1ull << 30}, {"gib", 1ull << 30}, {"t", 1ull << 40}, {"tb", 1ull << 40}, {"tib", 1ull << 40}};
    const std::string text = flag_value(argc, argv, i, flag);
    uint64_t v = 0;
    const Scaled r = scaled_number(text, units, true, true, v);
    if (r == Scaled::malformed) throw UsageError(flag + ": '" + text + "' is not a size, a whole number of bytes or a number followed by b, k, m, g or t (kb, kib, ... also work)");
    if (r == Scaled::too_large || v > hi) throw UsageError(flag + ": '" + text + "' is too large");
    return v;
}

// The whole number after `flag`, from `lo` to `hi`, alone or followed by k (1024) or m (1048576), for a count of tokens.
template <class T = int>
T count_arg(int argc, char** argv, int& i, const std::string& flag, T lo, T hi = std::numeric_limits<T>::max()) {
    static const std::vector<Unit> units = {{"k", 1ull << 10}, {"m", 1ull << 20}};
    const std::string text = flag_value(argc, argv, i, flag);
    uint64_t v = 0;
    if (scaled_number(text, units, true, true, v) != Scaled::ok || v < (uint64_t)lo || v > (uint64_t)hi)
        throw UsageError(flag + ": '" + text + "' is not a whole number " + range_text(lo, hi) + ", alone or followed by k or m");
    return (T)v;
}

// The length of time after `flag`, in seconds: a whole number alone or followed by s, m, h or d.
uint64_t seconds_arg(int argc, char** argv, int& i, const std::string& flag) {
    static const std::vector<Unit> units = {{"s", 1}, {"m", 60}, {"h", 3600}, {"d", 86400}};
    const std::string text = flag_value(argc, argv, i, flag);
    uint64_t v = 0;
    const Scaled r = scaled_number(text, units, false, false, v);
    if (r == Scaled::malformed) throw UsageError(flag + ": '" + text + "' is not a length of time, a whole number of seconds or one followed by s, m, h or d");
    if (r == Scaled::too_large) throw UsageError(flag + ": '" + text + "' is too large");
    return v;
}

// The decimal number after `flag`, from `lo` to `hi`: digits, a point and an exponent, so no infinity, NaN or hexadecimal form.
float float_arg(int argc, char** argv, int& i, const std::string& flag, float lo, float hi = std::numeric_limits<float>::max()) {
    const std::string text = flag_value(argc, argv, i, flag);
    const bool decimal = !text.empty() && text[0] != '+' && text.find_first_not_of("0123456789.eE+-") == std::string::npos;
    char* end = nullptr;
    const float v = decimal ? std::strtof(text.c_str(), &end) : 0.0f;
    if (!decimal || end != text.c_str() + text.size() || !(v >= lo && v <= hi))
        throw UsageError(flag + ": '" + text + "' is not a number " + range_text(lo, hi));
    return v;
}

// The cache type after `flag` in its one spelling, checked as it is read, so an empty or unknown name is refused before any model file is read.
std::string cache_type_arg(int argc, char** argv, int& i, const std::string& flag) {
    const std::string name = flag_value(argc, argv, i, flag);
    try {
        return backend::kv_type_name(backend::kv_type_of(name));
    } catch (const std::runtime_error& e) {
        throw UsageError(flag + ": " + e.what());
    }
}

// Token ids separated by commas or whitespace, each checked against the vocabulary while it is still 64 bits wide, so an id past 2^32 is not narrowed into it.
std::vector<uint32_t> token_ids(const std::string& text, size_t vocab_size) {
    static const char separators[] = ", \t\n\v\f\r";
    std::vector<uint32_t> ids;
    for (size_t i = text.find_first_not_of(separators); i != std::string::npos; i = text.find_first_not_of(separators, i)) {
        const size_t end = std::min(text.find_first_of(separators, i), text.size());
        const std::string item = text.substr(i, end - i);
        if (item.find_first_not_of("0123456789") != std::string::npos)
            throw std::runtime_error("'" + item + "' is not a token id");
        uint64_t id = 0;
        if (std::from_chars(item.data(), item.data() + item.size(), id).ec != std::errc() || id >= vocab_size)
            throw std::runtime_error("token id " + item + " is outside the vocabulary of " + std::to_string(vocab_size) + " tokens");
        ids.push_back((uint32_t)id);
        i = end;
    }
    return ids;
}

// logits and perplexity take their text right after the model, inline or from the file `--file` or `-f` names; returns the first flag's index, 5 for a file.
int text_arg(int argc, char** argv) {
    if (argc < 4) throw UsageError("missing the model or the text");
    const std::string a = argv[3];
    if (long_spelling(a) != "--file") return 4;
    if (argc < 5) throw UsageError(a + " needs a path");
    return 5;
}

// A file among the flags comes after the text, so it would be a second one.
void no_second_text(const std::string& a, std::string_view flag) {
    if (flag == "--file") throw UsageError(a + " goes right after the model, in place of the text");
}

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
                     !loaded->kv_kept_context.empty() ? "Model context default" : "Fits available device memory");
        status.field("Active limit", std::to_string(c.max_seqs) + (c.max_seqs == 1 ? " sequence" : " sequences"));
        status.field("Queue limit", std::to_string(c.max_queue) + (c.max_queue == 1 ? " request" : " requests"));
        status.field("Host cache", std::to_string(*c.host_cache_bytes >> 20) + " MiB for evicted prefixes");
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
              << ", " << (*c.host_cache_bytes >> 20) << " MiB of host memory for evicted prefixes"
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

// Writes the overview, or `command`'s page, to `out`; false when there is no such command.
bool print_usage(const std::string& command, std::ostream& out) {
    if (!command.empty() && command != "chat" && command != "generate" &&
        command != "serve" && command != "pull" && command != "info" &&
        command != "quantize" && command != "dequantize" && command != "tokenize" &&
        command != "detokenize" && command != "logits" && command != "perplexity" && command != "route-profile" &&
        command != "bench") return false;
    const FlagScope scope = command == "bench" ? FlagScope::bench : FlagScope::non_bench;
    const auto option_label = [scope](std::string_view flag, std::string_view value = {}) {
        const auto* option = option_spelling(flag, scope);
        std::string label;
        if (option) {
            label = option->short_form;
            label += ", ";
        }
        label += flag;
        label += value;
        if (option && !option->legacy.empty()) {
            label += ", ";
            label += option->legacy;
        }
        return label;
    };
    std::ostringstream page;
    auto write_page = [&] {
        std::istringstream input(page.str());
        std::vector<std::string> lines;
        std::string line;
        std::size_t description_column = 0;
        while (std::getline(input, line)) {
            const bool option = line.rfind("  --", 0) == 0;
            const bool synopsis = command.empty() && line.rfind("  ", 0) == 0;
            const std::size_t separator = option || synopsis ? line.find("  ", 2) : std::string::npos;
            if (separator != std::string::npos) {
                const std::string_view name(line.data() + 2, separator - 2);
                std::size_t width = name.size();
                if (option) {
                    const std::size_t space = name.find(' ');
                    const auto value = space == std::string_view::npos ? std::string_view{} : name.substr(space);
                    const std::string label = option_label(name.substr(0, space), value);
                    line.replace(2, width, label);
                    width = label.size();
                }
                description_column = std::max(description_column, width + 4);
            }
            lines.push_back(std::move(line));
        }
        bool first = true;
        const auto emit_line = [&](const std::string& prefix, const std::string& body) {
            if (!first) out << '\n';
            first = false;
            out << prefix << body;
        };
        const auto emit_wrapped = [&](std::string prefix, std::string body, std::size_t continuation_width) {
            const std::string continuation(continuation_width, ' ');
            if (prefix.size() >= 80) {
                emit_line(prefix, body);
                return;
            }
            while (prefix.size() + body.size() > 80) {
                const std::size_t room = 80 - prefix.size();
                const std::size_t cut = body.rfind(' ', room);
                if (cut == std::string::npos || cut == 0) break;
                emit_line(prefix, body.substr(0, cut));
                body.erase(0, cut + 1);
                prefix = continuation;
            }
            emit_line(prefix, body);
        };
        for (std::size_t i = 0; i < lines.size(); ++i) {
            line = lines[i];
            std::size_t indent = 0;
            while (indent < line.size() && line[indent] == ' ') ++indent;
            std::string prefix = line.substr(0, indent);
            std::string body = line.substr(indent);
            const bool listed = indent == 2 && !body.empty() && (body[0] == '-' || command.empty());
            if (listed) {
                const std::size_t separator = body.find("  ");
                if (separator != std::string::npos) {
                    prefix = "  " + body.substr(0, separator);
                    prefix.append(description_column - prefix.size(), ' ');
                    body = body.substr(separator);
                    while (!body.empty() && body[0] == ' ') body.erase(body.begin());
                }
                while (i + 1 < lines.size()) {
                    const std::string& next = lines[i + 1];
                    const std::size_t next_indent = next.find_first_not_of(' ');
                    if (next_indent < 20 || next_indent == std::string::npos) break;
                    body += " " + next.substr(next_indent);
                    ++i;
                }
                emit_wrapped(prefix, std::move(body), description_column);
                continue;
            }
            if (indent >= 20 && !body.empty()) prefix.assign(29, ' ');
            if (body.empty()) emit_line({}, {});
            else emit_wrapped(std::move(prefix), std::move(body), indent == 0 ? 0 : 29);
        }
        out << '\n';
    };
    page << "llmx " << LLMX_VERSION_STRING << " - ground-up LLM runtime\n\n";
    if (command.empty()) {
        page
            << "Usage: llmx <command> [arguments] [options]\n\n"
            << "Run a model:\n"
            << "  chat <model>  Interactive chat with follow-up turns\n"
            << "  generate <model> \"<prompt>\"  Generate from a raw text prompt\n"
            << "  serve <model>  Start the HTTP inference server\n\n"
            << "Manage models:\n"
            << "  pull <owner/repo>[:<quant>]  Download a GGUF or a safetensors directory from Hugging Face\n"
            << "  info <model>  Show metadata and tensor layouts\n"
            << "  quantize <json> <bin> <out.gguf>  Convert F32 tensors to Q8_0/Q4_0\n"
            << "  dequantize <gguf> <json> <bin>  Export tensors as F32\n\n"
            << "Inspect and measure:\n"
            << "  tokenize <model> \"<text>\"  Encode text to token IDs\n"
            << "  detokenize <model> <ids>  Decode comma/whitespace-separated IDs\n"
            << "  logits <model> \"<text>\"  Inspect next-token scores\n"
            << "  perplexity <model> \"<text>\"  Score text or a file\n"
            << "  route-profile <model> --file <path>  Count each expert's picks over a text, for --expert-profile\n"
            << "  bench  Measure kernels or a real model\n\n"
            << "A model is a GGUF file, the first shard of a GGUF set, or a Hugging Face model directory.\n"
            << "Downloads require curl 8.4+. No Python runtime is needed.\n\n"
            << "Help:     llmx <command> " << option_label("--help") << "\n"
            << "Version:  llmx " << option_label("--version") << "\n"
            << "Example:  llmx chat model.gguf --threads 6 --temp 0 -n 256\n";
        write_page();
        return true;
    }
    const infer::Sampling sampling;
    const ExecOptions defaults;
    const infer::ModelOptions caches;
    // A cache side's two types, the model's default first and marked.
    const auto cache_types = [](backend::KVType d) {
        const backend::KVType other = d == backend::KVType::f16 ? backend::KVType::f32 : backend::KVType::f16;
        return std::string(backend::kv_type_name(d)) + " (default) or " + backend::kv_type_name(other) +
               "; native, the model's declared format, where one is declared, which is then the default";
    };
    const auto image_options = [&]() {
        page << "  --mmproj PATH           Vision encoder file of the model's images, with --chat and --image\n"
             << "  --image PATH            Images, comma-separated, placed before the text of the one user message\n"
             << "  --image-max-tokens N    Most tokens of a resized image, 4k = 4096 (default: the encoder's)\n";
    };
    const auto model_options = [&](bool batch_threads) {
        page << "\nExecution options:\n"
            << "  --device D              " << defaults.device << " (default), or vulkan:N, rocm:N or cuda:N when built with them.\n"
            << "                          Several, comma separated, split the model by layers\n"
            << "                          over them in that order, fitted to their free memory\n"
            << "  --dtype T               Matmul inputs: auto (default), f16, bf16, f32 or int8.\n"
            << "                          Emulation or a wider fallback is reported per device\n"
            << "  --yarn F                Rope scaled by YaRN at factor F over the trained length;\n"
            << "                          the model context becomes F times that length\n"
            << "  --yarn-original-ctx N   The trained length --yarn scales, 32k = 32768\n"
            << "                          (default: the file's declared one, else its context)\n"
            << "  --layer-shares A,B      With several devices, their proportions of the layers\n"
            << "  --tensor-width N        Devices each layer is split across: the listed devices\n"
            << "                          form groups of N, the stages of the layer split (default: " << defaults.tensor_width << ")\n"
            << "  --threads N             CPU workers. 0 takes the fewest of the hardware threads\n"
            << "                          and the CPUs the affinity and the CPU quota allow,\n"
            << "                          at most 64 (default: " << defaults.threads << ")\n";
        if (batch_threads) page
            << "  --threads-batch N       CPU prefill workers. Default follows --threads\n";
        page
            << "  --ubatch N              Prompt tokens read in one pass. A longer prompt is read in slices (default: the widest the devices read faster, where memory allows, else " << infer::kDefaultUbatch << ", " << infer::kCachedUbatch << " or the widest that fits beside expert slots)\n"
            << "  --kv-tokens N           Tokens of conversation memory (KV cache), in whole blocks, backed at load.\n"
            << "                          A server's requests share them (default: the model context; for serve,\n"
            << "                          what the devices' free memory holds)\n"
            << "  --cache-type-k T        Key cache: " << cache_types(caches.kv_k) << "\n"
            << "  --cache-type-v T        Value cache: " << cache_types(caches.kv_v) << "\n"
            << "  --n-cpu-moe N           Keep the experts of the first N mixture-of-experts layers on the CPU (default: " << defaults.cpu_moe << ")\n"
            << "  --cpu-moe               Keep the experts of all mixture-of-experts layers on the CPU\n"
            << "  --moe-stream-from N     Copy those experts to the device for a prompt of\n"
            << "                          at least N tokens. Use 0 to disable this (default: " << defaults.moe_stream_from << ").\n"
            << "                          Generated tokens and one-token prompts stay on CPU.\n"
            << "  --expert-cache SIZE     Most device bytes for slots of those experts, 4gb = 4 GiB,\n"
            << "                          as many as each device has room for, which the load\n"
            << "                          fills whole layers first: a step pulls a missing expert\n"
            << "                          from the file or host memory and runs on the device; 0 runs\n"
            << "                          them on the CPU (default: the room the devices have left\n"
            << "                          beside the KV pool, where each layer holds a token's experts;\n"
            << "                          not with --moe-stream-from).\n"
            << "  --expert-profile PATH   Routing profile (llmx route-profile) whose most picked experts\n"
            << "                          of those layers fill their devices' room from the load\n"
            << "                          (default: the model's own .routes file beside it, if any).\n"
            << "  --route-head PATH       Route head file whose forecasts of the experts a later layer\n"
            << "                          picks the expert tier reads ahead; refused without\n"
            << "                          expert slots or for another model (default: none).\n"
            << "  --expert-host SIZE      Most host memory for the experts the slots read from\n"
            << "                          the file, which the host keeps as it reads them, the most\n"
            << "                          pulled first (default: what the host may still take, less\n"
            << "                          a twentieth of it, at most 4 GiB, and a server's\n"
            << "                          --host-cache-bytes).\n"
            << "  --lookup-storage S      Bounded lookup tables: auto, device, file or host (default: " << infer::lookup_storage_name(defaults.lookup_storage) << ").\n"
            << "                          Device keeps the whole table on the devices, giving up KV room if it must.\n"
            << "                          File reads each pass's rows from the model file.\n"
            << "                          Host holds the whole table in host memory and copies each pass's rows from it.\n"
            << "                          Auto tries host memory, then device memory, then the file. If all devices use host\n"
            << "                          memory in place, auto tries device first. Independent of --load-mode.\n"
            << "  --load-mode M           How weights are read: auto, mapped or direct (default: " << infer::load_mode_name(defaults.load_mode) << ")\n"
            << "  --kernels K             default or generic: generic runs the generic kernels on every device in place of the\n"
            << "                          kernel plan's faster kernels, the reference; both give the same bits (default: default)\n"
            << "  --numerics WHICH        exact or relaxed: exact (default) keeps the reference sum order bit for bit;\n"
            << "                          relaxed enables reordered prompt tiles with their own frozen HF budget and,\n"
            << "                          on an R9700 under Vulkan, routed Q4_K and all Q6_K prompts and 128-wide\n"
            << "                          prompt attention over an f16 cache on the matrix unit;\n"
            << "                          another Vulkan device has no relaxed path and says so\n"
            << "\nA count of tokens may end in k (1024) or m (1048576), as in 32k.\n";
    };
    if (command == "chat" || command == "generate") {
        const bool chat = command == "chat";
        page << (chat ? "Interactive chat with retained conversation history.\n\n"
                     : "Generate from raw text, or with --chat from one user message in the chat template.\n\n")
            << "Usage: llmx " << command << " <model.gguf>"
            << (chat ? " [options]\n" : " \"<prompt>\" [options]\n       llmx generate <model.gguf> --file <path> [options]\n")
            << "\nGeneration options:\n";
        if (!chat) page
            << "  --file PATH             UTF-8 prompt file, immediately after the model\n"
            << "  --chat                  Send the prompt as one user message through the model's chat template\n";
        page
            << "  --chat-template-file PATH  Chat template file that replaces the model's own" << (chat ? "" : ", with --chat") << "\n";
        if (!chat) image_options();
        page
            << "  --max-tokens N          Maximum generated tokens per turn (default: " << sampling.max_tokens << ")\n"
            << "  --stop TEXT             Stop when generated text contains TEXT. Repeat for more texts\n"
            << "  --ignore-eos            Never end at the end-of-text token. Run to -n or --stop\n";
        if (chat) page
            << "  --system TEXT           System message (default: " << kChatSystem << ")\n";
        page
            << "  --verbose               Show the prompt token count, its slices, progress and execution details" << (chat ? "" : ", and the generated ids") << "\n"
            << "\nSampling options:\n"
            << "  --temp F                Temperature. 0 is greedy (default: " << sampling.temp << ")\n"
            << "  --top-k N                Top-k sampling (default: " << sampling.top_k << ")\n"
            << "  --top-p F                Nucleus sampling (default: " << sampling.top_p << ")\n"
            << "  --penalty F             Repetition penalty (default: " << sampling.penalty << ")\n"
            << "  --presence-penalty F    Subtracted from the score of every token already generated, -2 to 2 (default: " << sampling.presence_penalty << ")\n"
            << "  --frequency-penalty F   Subtracted from a generated token's score once for each time, -2 to 2 (default: " << sampling.frequency_penalty << ")\n"
            << "  --min-p F               Drop tokens less likely than F times the likeliest, after --top-k and --top-p (default: " << sampling.min_p << ")\n"
            << "  --seed N                RNG seed. 0 keeps the fixed default state\n"
            << "\nSpeculative decoding (the output is the same either way):\n"
            << "  --drafter D             Propose several tokens and check them in one pass: off, or sources\n"
            << "                          tried in the order given, comma-separated: lookup (the tokens that\n"
            << "                          followed the last ones earlier), embedded (the MTP block the file\n"
            << "                          carries) or a drafter file beside the model (its MTP blocks or a\n"
            << "                          draft model). One that runs a model comes last: embedded alone, or\n"
            << "                          lookup,embedded to take the reply's own history first (default: off)\n"
            << "  --draft-max N           Most drafted tokens a draft holds, checked up to " << infer::spec::kVerifyRows - 1 << " a pass, 1 to "
            << infer::spec::kMaxDrafts << " (default: " << infer::spec::Drafts{}.draft_max << "); needs --drafter\n";
        model_options(true);
        if (chat) page << "\nEnter one message per line. Press Ctrl+C or end of input to exit.\n";
        page << "\nExample: llmx " << command << " model.gguf"
            << (chat ? "" : " \"The capital of France is\"") << " --temp 0 -n 256\n";
    } else if (command == "serve") {
        const server::Config cfg;
        page << "Serve concurrent requests with streaming and prefix reuse.\n\n"
            << "Usage: llmx serve <model.gguf> [options]\n\n"
            << "Server:\n"
            << "  --host H                Listen address (default: " << cfg.host << ")\n"
            << "  --port N                Listen port. 0 picks a free one (default: " << cfg.port << ")\n"
            << "  --api-key-file PATH     Admit requests that send Authorization: Bearer KEY with a key of PATH, one a\n"
            << "                          line of at least " << server::kMinKeyChars << " characters, blank lines and # comments skipped\n"
            << "  --no-auth               Serve every client, with a warning; bodies must then be application/json.\n"
            << "                          One of the two is required; /v1/live needs no key either way\n"
            << "  --ctx-size N            Tokens one request may hold, prompt and reply, at most the\n"
            << "                          model's context (default: model context)\n"
            << "  --timing                Time the rounds and each device's work for /v1/health. This slows serving\n"
            << "\nLimits:\n"
            << "  --max-seqs N            Requests served at once (default: " << cfg.max_seqs << ")\n"
            << "  --max-queue N           Requests waiting for a place, paused ones not counted. More get a 503, as do\n"
            << "                          connections not yet admitted past the seats, the queue and " << server::kConnectionReserve << " more (default: " << cfg.max_queue << ")\n"
            << "  --passes N              Batches the devices work on at once. Above 1 needs the model\n"
            << "                          split over several devices (default: one more than the stages of a layer\n"
            << "                          split, else 1, and 1 where an uneven split's expert cache misses experts)\n"
            << "\nPrefix cache (keeps conversations so a follow-up skips re-reading its prompt).\n"
            << "A SIZE is a number of bytes, or a number followed by b, k, m, g or t (also kb, kib and so on),\n"
            << "powers of 1024 in any case: 4g, 4GiB and 4096mb are 4294967296 bytes. A fraction needs a suffix, as in 1.5g.\n"
            << "  --host-cache-bytes SIZE  Host memory for a lookup table's hot rows and the prefixes the devices\n"
            << "                          evict, the rows taking first, at most half. A value of 0 keeps neither\n"
            << "                          (default: half the free host memory, the prefixes taking room for\n"
            << "                          --max-seqs full histories, none when every cache is on the CPU)\n"
            << "  --disk-cache-bytes SIZE  Disk for what the host cache drops. Needs a host cache (default: 0, none).\n"
            << "                          The other --disk-cache flags need it\n"
            << "  --disk-cache-dir PATH   Where the disk cache lives (default: <home>/" << hub::cache_in_home << "/kv)\n"
            << "  --disk-cache-floor SIZE  Free space the disk keeps after every write\n"
            << "                          (default: the larger of 16 GiB and a twentieth of the disk)\n"
            << "  --disk-cache-keep       Write what memory holds to disk while idle and at a clean exit, and keep it\n"
            << "                          for the next server. The exit writes for as long as the disk takes it\n"
            << "                          and gives up after " << server::kDiskFlush.count() << " s with no write running; a second signal ends it\n"
            << "  --disk-cache-max-age TIME  Delete entries unused for longer than TIME: seconds, or a number\n"
            << "                          followed by s, m, h or d. Use 0 for no limit (default: " << (server::DiskOptions{}.max_age / 3600) << "h)\n"
            << "  --disk-cache-adopt WHICH  Which kept entries a server takes over: exact, those of its own build,\n"
            << "                          or proved, also another build's of the same model and placement, each\n"
            << "                          compared at its first use with what this build computes and deleted where\n"
            << "                          it differs (default: exact). The comparison covers a conversation's first\n"
            << "                          block and its last stretch, not the rows between\n"
            << "  --context-overflow HOW  What to do when a prompt does not fit: refuse with a 413 and its numbers\n"
            << "                          (default), or shift, which drops the oldest turns to half the context,\n"
            << "                          also as a reply without max_tokens reaches it, so the reply goes on.\n"
            << "                          Use shift for chat front ends that do not manage their own context\n"
            << "  --state-checkpoints N   Saved conversation states for models with recurrent layers (Qwen 3.5),\n"
            << "                          so a follow-up turn skips re-reading its prompt (default: fitted, up to --max-seqs);\n"
            << "                          a count above 0 is refused on a model without them\n"
            << "\nSpeculative decoding (replies are the same either way):\n"
            << "  --drafter D             Propose several tokens and check them in one pass, where measured to help:\n"
            << "                          off, or sources tried in the order given, comma-separated: lookup (the\n"
            << "                          tokens that followed the last ones earlier), embedded (the MTP block the\n"
            << "                          file carries) or a file of MTP blocks beside the model. One that runs a\n"
            << "                          model comes last: embedded alone, or lookup,embedded (default: off)\n"
            << "  --draft-max N           Most drafted tokens a draft holds, checked up to " << infer::spec::kVerifyRows - 1 << " a pass, 1 to "
            << infer::spec::kMaxDrafts << " (default: " << infer::spec::Drafts{}.draft_max << "); needs --drafter\n"
            << "\nImages (on the chat routes, as image_url parts holding data: URLs of PNG or JPEG):\n"
            << "  --mmproj PATH           Vision encoder file of the model's images\n"
            << "  --image-max-tokens N    Most tokens of a resized image, 4k = 4096 (default: the encoder's)\n"
            << "\nChat template:\n"
            << "  --chat-template-file PATH  Chat template file that replaces the model's own on the chat routes\n";
        model_options(false);
        page << "\nRoutes:\n"
            << "  POST /v1/generate             POST /v1/chat\n"
            << "  POST /v1/completions          POST /v1/chat/completions\n"
            << "  POST /v1/tokenize             POST /v1/detokenize\n"
            << "  GET  /v1/health               GET  /v1/live\n"
            << "  GET  /v1/models\n\n"
            << "Sampling settings belong in each request's JSON body.\n\n"
            << "Examples:\n"
            << "  llmx serve model.gguf --device vulkan:0 --port 8080\n"
            << "  llmx serve model.gguf --device vulkan:0,vulkan:1 --disk-cache-bytes 100gib --disk-cache-keep\n"
            << "  llmx serve model.gguf --device vulkan:0 --drafter lookup --draft-max 4\n";
    } else if (command == "pull") {
        const hub::PullOptions pull;
        page << "Download and verify a GGUF model or complete shard set, or without a quant a safetensors model directory.\n\n"
            << "Usage: llmx pull <owner/repo>:<quant> [options]\n"
            << "       llmx pull <owner/repo> [options]\n\n"
            << "Options:\n"
            << "  --revision REF          Branch, tag or commit SHA (default: " << pull.revision << ")\n"
            << "  --file NAME             Choose a file when several match the quant\n"
            << "  --cache-dir PATH        Cache root (default: <home>/" << hub::cache_in_home << ")\n"
            << "  --parallel N            Streams per file, 1.." << hub::max_parallel_streams << " (default: " << pull.parallel << ")\n\n"
            << "Requires curl 8.4+. HF_TOKEN supplies gated-repo credentials.\n"
            << "The verified local path goes to stdout. Progress goes to stderr.\n\n"
            << "Examples:\n"
            << "  llmx pull Qwen/Qwen3-0.6B-GGUF:Q8_0 --parallel 4\n"
            << "  llmx pull Qwen/Qwen3-0.6B\n";
    } else if (command == "logits" || command == "perplexity") {
        const bool ppl = command == "perplexity";
        page << (ppl ? "Score next-token likelihoods over text or bounded windows.\n\n"
                    : "Print the highest next-token logits after a prompt.\n\n")
            << "Usage: llmx " << command << " <model.gguf> \"<text>\" [options]\n"
            << "       llmx " << command << " <model.gguf> --file <path> [options]\n"
            << (ppl ? "\nScoring options:\n" : "\nOptions:\n")
            << "  --file PATH             UTF-8 input file, immediately after the model\n";
        if (ppl) page
            << "  --ctx-size N            Window tokens (default: model context)\n"
            << "  --chunks N              Maximum windows (default: all)\n"
            << "  --per-token             Score through decode. Default uses batched passes\n"
            << "  --verbose               Show scoring phase, actual worker count and each window's NLL\n";
        else page
            << "  --chat                  Read the text as one user message through the model's chat template\n"
            << "  --chat-template-file PATH  Chat template file that replaces the model's own, with --chat\n"
            << "  --top N                 Number of logits to print (default: " << kLogitsTop << ")\n"
            << "  --then-ids PATH         Append these token IDs, comma or whitespace separated\n"
            << "  --last N                Print each of the last N positions, one per line\n"
            << "  --per-token             Read every token through decode steps. Default uses batched passes\n"
            << "  --verbose               Show the reading phase's worker count and a split's plan\n";
        if (!ppl) image_options();
        model_options(ppl);
        page << "\nExample: llmx " << command << " model.gguf "
            << (ppl ? "--file corpus.txt --ctx-size 512 --chunks 4\n"
                    : "\"The capital of France is\" --top 10\n");
    } else if (command == "route-profile") {
        page << "Count how often each expert of each routed layer is picked, and by how many texts.\n"
            << "A text ends at the model's end token, or after " << infer::kRouteText << " tokens.\n\n"
            << "Usage: llmx route-profile <model.gguf> \"<text>\" [options]\n"
            << "       llmx route-profile <model.gguf> --file <path> [options]\n"
            << "\nOptions:\n"
            << "  --file PATH             UTF-8 input file, immediately after the model\n"
            << "  --out PATH              The profile's file (default: the model's path with .routes)\n"
            << "  --ctx-size N            Tokens a window, each read from an empty history (default: " << infer::kRouteWindow << ")\n"
            << "  --verbose               Show the worker count and a split's plan\n";
        model_options(true);
        page << "\nExample: llmx route-profile model.gguf --file corpus.txt\n";
    } else if (command == "bench") {
        const BenchNumbers bench;
        page << "Measure synthetic kernels or a real model after warm-up: pp and tg run generate's path.\n\n"
            << "Usage: llmx bench [options]\n"
            << "       llmx bench --model <model.gguf> [options]\n\n"
            << "Benchmark options:\n"
            << "  --prompt-tokens N                   Prompt tokens (default: " << bench.prompt << ")\n"
            << "  --decode-tokens N                   Decode tokens (default: " << bench.decode << ")\n"
            << "  --size N                Synthetic matrix width, multiple of 32 (default: " << bench.size << ")\n"
            << "  --iters N               Synthetic kernel repetitions (default: " << bench.iters << ")\n"
            << "  --model PATH            Benchmark this model instead of synthetic weights\n"
            << "  --repeats N                   Real-model repetitions (default: " << bench.repeats << ")\n"
            << "  --seqs N                Concurrent replies for batched decode (default: " << bench.seqs << ")\n"
            << "  --depth N               History of N tokens, filled untimed, that each test runs after (default: " << bench.depth << ").\n"
            << "                          It counts toward --moe-stream-from's prompt length.\n"
            << "  --profile               Real-model kernel timing on Vulkan, ROCm and CUDA devices, and statistics on Vulkan\n"
            << "  --file PATH             Prompt text: its first --depth tokens are the history, then\n"
            << "                          the next --prompt-tokens tokens, or the rest, are the prompt\n"
            << "  --drafter D             Draft the tg reply as generate drafts (default: off); with\n"
            << "                          embedded or MTP blocks, also time a rollback and a draft's phases\n"
            << "  --draft-max N           Most drafts per verify, 1 to " << infer::spec::kMaxDrafts << " (default: " << infer::spec::Drafts{}.draft_max << ")\n"
            << "  --verbose               Each timed repetition's graph runs launched and built\n";
        model_options(false);
        page << "\nExecution options other than --device and --threads apply only with --model.\n"
            << "Example: llmx bench --model model.gguf --prompt-tokens 512 --decode-tokens 128 --repeats 3\n";
    } else if (command == "quantize") {
        page << "Convert raw F32 tensors into a quantized GGUF file.\n\n"
            << "Usage: llmx quantize <model.json> <model.bin> <out.gguf> [q8_0|q4_0]\n\n"
            << "Default quant: " << kQuantType << ". Input row widths must be divisible by 32.\n"
            << "The JSON describes tensor names and shapes. The binary contains F32 values.\n"
            << "Example: llmx quantize model.json model.bin model.gguf q8_0\n";
    } else if (command == "dequantize") {
        page << "Export supported GGUF tensors as JSON metadata and F32 values.\n\n"
            << "Usage: llmx dequantize <in.gguf> <out.json> <out.bin>\n\n"
            << "Example: llmx dequantize model.gguf model.json model.bin\n";
    } else if (command == "info") {
        page << "Show GGUF metadata, tensor types and dimensions.\n\n"
            << "Usage: llmx info <model.gguf>\n\n"
            << "For a sharded model, pass its first shard; a Hugging Face model directory shows as the GGUF file it reads as.\n"
            << "Example: llmx info model.gguf\n";
    } else if (command == "tokenize") {
        page << "Encode text with the model's tokenizer.\n\n"
            << "Usage: llmx tokenize <model.gguf> \"<text>\"\n\n"
            << "Example: llmx tokenize model.gguf \"hello world\"\n";
    } else {
        page << "Decode comma- or whitespace-separated token IDs.\n\n"
            << "Usage: llmx detokenize <model.gguf> <ids>\n\n"
            << "Example: llmx detokenize model.gguf \"1,2,3\"\n";
    }
    page << '\n' << option_label("--help") << " shows this page. Full reference: docs/CLI.md\n";
    write_page();
    return true;
}

} // namespace

int main(int argc, char** argv) {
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
            std::cout << "llmx " << LLMX_VERSION_STRING << " numerics " << std::string(LLMX_NUMERICS).substr(0, 16) << "\n";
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
            if (!model_path.empty())
                return cmd_bench_model(model_path, text, exec, text.empty() || p_given ? n.prompt : 0, n.decode, n.repeats, profile, n.seqs, n.depth, drafts);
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
