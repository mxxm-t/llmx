#pragma once
// The command line's flags: their spellings, the defaults only the CLI owns, and the readers that check a value as it is taken.

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>
#include "backends/backend.hpp"
#include "cli/model_command.hpp"
#include "core/args.hpp"
#include "core/list.hpp"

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
    {"--phases", "-ph"},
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

} // namespace
