// Include the real CLI so its glue is tested as it runs: removing the emitter's flush is observable without process-timing assumptions, and --device lists and cache types are read as the commands read them.
#include <atomic>
#include <set>
#define main llmx_cli_main
#include "../src/cli/main.cpp"
#undef main

class OutputBuffer : public std::stringbuf {
public:
    std::string delivered;
    int sync() override {
        delivered = str();
        return 0;
    }
};

// A --device list is canonical and each device appears once, however it is spelled; malformed entries are refused.
bool device_lists() {
    auto refused = [](const std::string& value) {
        try { backend::device_specs(value); } catch (const std::runtime_error&) { return true; }
        return false;
    };
    return backend::device_specs("vulkan,cpu,vulkan:01") == std::vector<std::string>{"vulkan:0", "cpu", "vulkan:1"} &&
           refused("vulkan,vulkan:0") && refused("vulkan:00,vulkan:0") && refused("cpu,cpu") && refused("vulkan:0,") &&
           refused("vulkan:x") && refused("gpu:0") && layer_shares("3,1") == std::vector<int>{3, 1} && refused("");
}

// A --drafter list is a list of sources in the order they are tried: each rule of it is decided by the words, every refusal is a usage error naming the flag, and a second --drafter replaces everything the first set.
bool drafter_lists() {
    auto read = [](const std::string& value, Drafts& drafts) {
        std::string flag = "--drafter", v = value;
        char* argv[] = {flag.data(), v.data()};
        int i = 0;
        return drafts_flag(2, argv, i, flag, "--drafter", drafts) && i == 1;
    };
    auto refused = [&](const std::string& value, const std::string& why) {
        Drafts drafts;
        try { read(value, drafts); } catch (const UsageError& e) { return std::string(e.what()).find(why) != std::string::npos; }
        return false;
    };
    const size_t plain = Drafts{}.draft_max + 1;
    Drafts a, b, c, d, e, f;
    const bool read_all = read("embedded", a) && read("lookup,embedded", b) && read("lookup,x.gguf", c) && read("x.gguf", d) && read("lookup", e) && read("off", f);
    if (!read_all) return false;
    Drafts again;
    read("lookup,embedded", again);
    read("off", again);
    return a.embedded && !a.lookup_first && !a.proposer && a.mark_rows() == plain && b.embedded && b.lookup_first && b.mark_rows() == plain &&
           c.file == "x.gguf" && c.lookup_first && c.mark_rows() == plain && d.file == "x.gguf" && !d.lookup_first && d.mark_rows() == plain &&
           e.proposer && !e.lookup_first && e.mark_rows() == plain && !f.proposer && !f.embedded && f.file.empty() && f.mark_rows() == 0 &&
           !again.embedded && !again.lookup_first && !again.proposer && again.file.empty() &&
           drafter_sources("lookup,embedded") == std::vector<std::string>{"lookup", "embedded"} &&
           refused("lookup,", "an empty entry in 'lookup,'") && refused(",embedded", "an empty entry") && refused("lookup,lookup", "lookup is listed twice") &&
           refused("x.gguf,x.gguf", "x.gguf is listed twice") && refused("off,off", "off is listed twice") && refused("off,lookup", "off stands alone") &&
           refused("embedded,off", "off stands alone") && refused("embedded,x.gguf", "embedded and x.gguf both run a model") &&
           refused("x.gguf,y.gguf", "x.gguf and y.gguf both run a model") && refused("embedded,lookup", "give lookup first, as lookup,embedded") &&
           refused("x.gguf,lookup", "give lookup first, as lookup,x.gguf") && refused("", "an empty entry");
}

// A cache type is kept in its one spelling, and an empty or unknown name is a usage error as the flag is read, before any model file is.
bool cache_types() {
    auto read = [](std::string flag, std::string value, ExecOptions& exec) {
        char* argv[] = {flag.data(), value.data()};
        int i = 0;
        return exec_flag(2, argv, i, flag, long_spelling(flag), exec, false) && i == 1;
    };
    auto refused = [&](const std::string& flag, const std::string& value) {
        ExecOptions exec;
        try { read(flag, value, exec); } catch (const UsageError&) { return exec.cache_type_k.empty() && exec.cache_type_v.empty(); }
        return false;
    };
    ExecOptions exec;
    return exec.cache_type_k.empty() && exec.cache_type_v.empty() && read("-ctk", "f32", exec) && read("--cache-type-v", "f16", exec) &&
           exec.cache_type_k == "f32" && exec.cache_type_v == "f16" && refused("-ctk", "") && refused("-ctv", "") &&
           refused("--cache-type-k", "q8_0") && refused("--cache-type-v", "F16");
}

// A load mode is read by its name, and an empty or unknown one is a usage error as the flag is read, before any model file is.
bool load_modes() {
    auto read = [](std::string value, ExecOptions& exec) {
        std::string flag = "--load-mode";
        char* argv[] = {flag.data(), value.data()};
        int i = 0;
        return exec_flag(2, argv, i, flag, long_spelling(flag), exec, false) && i == 1;
    };
    auto refused = [&](const std::string& value) {
        ExecOptions exec;
        try { read(value, exec); } catch (const UsageError&) { return exec.load_mode == infer::LoadMode{}; }
        return false;
    };
    ExecOptions exec;
    return exec.load_mode == infer::LoadMode::automatic && read("mapped", exec) && exec.load_mode == infer::LoadMode::mapped &&
           read("direct", exec) && exec.load_mode == infer::LoadMode::direct && read("auto", exec) && exec.load_mode == infer::LoadMode::automatic &&
           refused("") && refused("mmap") && refused("Auto");
}

// Lookup-storage policy names are shared by all model commands, with automatic selection by default.
bool lookup_storage_modes() {
    auto read = [](std::string value, ExecOptions& exec) {
        std::string flag = "--lookup-storage";
        char* argv[] = {flag.data(), value.data()};
        int i = 0;
        return exec_flag(2, argv, i, flag, long_spelling(flag), exec, false) && i == 1;
    };
    auto refused = [&](const std::string& value) {
        ExecOptions exec;
        try { read(value, exec); } catch (const UsageError&) { return exec.lookup_storage == infer::LookupStorage::automatic; }
        return false;
    };
    ExecOptions exec;
    if (exec.lookup_storage != infer::LookupStorage::automatic ||
        !read("device", exec) || exec.lookup_storage != infer::LookupStorage::device ||
        !read("file", exec) || exec.lookup_storage != infer::LookupStorage::file ||
        !read("host", exec) || exec.lookup_storage != infer::LookupStorage::host ||
        !read("auto", exec) || exec.lookup_storage != infer::LookupStorage::automatic ||
        !refused("") || !refused("memory") || !refused("Auto") || !refused("disk")) return false;
    std::ostringstream page;
    return print_usage("logits", page) && page.str().find("--lookup-storage S") != std::string::npos &&
           page.str().find("(default: auto)") != std::string::npos &&
           page.str().find("Independent of --load-mode") != std::string::npos;
}

// An empty --layer-shares would read as no shares given, so it is refused as the flag is read, as a malformed list is.
bool empty_layer_shares() {
    std::string flag = "--layer-shares", empty;
    char* argv[] = {flag.data(), empty.data()};
    ExecOptions exec;
    int i = 0;
    try { exec_flag(2, argv, i, flag, long_spelling(flag), exec, false); } catch (const UsageError&) { return true; }
    return false;
}

// A second value for a flag is refused in either spelling, and so are --cpu-moe and --n-cpu-moe together, while a switch given again is taken; an argument without a dash is no flag, and spelling() gives the spelling a line used.
// long_spelling gives the flag each short form stands for, and any other argument as it is.
bool given_flags() {
    // Each flag of a line is taken as its branch would take it, with a value (true) or as a switch (false).
    auto refused = [](const std::vector<std::pair<std::string, bool>>& line) {
        GivenFlags given;
        try {
            for (const auto& [a, took_value] : line) given.take(a, long_spelling(a), took_value);
        } catch (const UsageError&) {
            return true;
        }
        return false;
    };
    GivenFlags given;
    for (const char* a : {"-tb", "text", "text", "--threads"}) given.take(a, long_spelling(a), a[0] == '-');
    return refused({{"--temp", true}, {"--temp", true}}) && refused({{"-n", true}, {"--max-tokens", true}}) &&
           refused({{"--threads-batch", true}, {"-tb", true}}) && refused({{"-c", true}, {"--ctx-size", true}}) &&
           refused({{"-ctk", true}, {"--cache-type-k", true}}) && refused({{"--cache-type-v", true}, {"-ctv", true}}) &&
           refused({{"--lookup-storage", true}, {"--lookup-storage", true}}) &&
           refused({{"--cpu-moe", false}, {"--n-cpu-moe", true}}) && refused({{"--n-cpu-moe", true}, {"--cpu-moe", false}}) &&
           !refused({{"--cpu-moe", false}, {"--cpu-moe", false}}) && !refused({{"--verbose", false}, {"--verbose", false}}) &&
           !refused({{"-n", true}, {"--n", true}}) && !refused({{"--cache-type-k", true}, {"--cache-type-v", true}}) &&
           given.spelling("--threads-batch") == "-tb" && given.spelling("--threads") == "--threads" && given.spelling("--max-tokens").empty() &&
           long_spelling("-n") == "--max-tokens" && long_spelling("-tb") == "--threads-batch" && long_spelling("-c") == "--ctx-size" &&
           long_spelling("-ctk") == "--cache-type-k" && long_spelling("-ctv") == "--cache-type-v" && long_spelling("--n") == "--n" &&
           long_spelling("-n", FlagScope::bench) == "--decode-tokens" && long_spelling("--n", FlagScope::bench) == "--decode-tokens" &&
           long_spelling("-tw") == "--tensor-width" && long_spelling("--topk") == "--top-k" && long_spelling("text") == "text";
}

// pull's page prints --cache-dir's default from hub, where the cache root inside the home directory is kept.
bool pull_cache_default() {
    std::ostringstream page;
    return print_usage("pull", page) && page.str().find(std::string("Cache root (default: <home>/") + hub::cache_in_home + ")\n") != std::string::npos;
}

// --threads-batch and -tb are execution flags only where the command asks for them, as generate, chat and perplexity do; elsewhere they are not read, so the command refuses them as unknown.
bool batch_threads() {
    auto read = [](std::string flag, bool batch_threads, ExecOptions& exec) {
        std::string value = "3";
        char* argv[] = {flag.data(), value.data()};
        int i = 0;
        return exec_flag(2, argv, i, flag, long_spelling(flag), exec, batch_threads) && i == 1;
    };
    ExecOptions taken, left;
    return read("-tb", true, taken) && taken.threads_batch == 3 && read("--threads-batch", true, taken) &&
           !read("-tb", false, left) && !read("--threads-batch", false, left) && left.threads_batch == 0 &&
           read("--threads", false, left) && left.threads == 3 && left.threads_batch == 0;
}

// Runs `read` over the command line `flag value...` as a command's flag loop does, at the flag; the value it read, or nullopt when it refused the line as a usage error.
template <class Read>
auto read_flag(std::vector<std::string> line, Read read) -> std::optional<decltype(read(0, nullptr, std::declval<int&>()))> {
    std::vector<char*> argv;
    for (auto& s : line) argv.push_back(s.data());
    int i = 0;
    try {
        const auto v = read((int)argv.size(), argv.data(), i);
        if (i != 1) return std::nullopt;   // the reader must step past the value it read
        return v;
    } catch (const UsageError&) {
        return std::nullopt;
    }
}

// Every numeric flag reads a decimal number in its range and nothing else: a missing value, a sign, space, base prefix, fraction or trailing character where the form has none, and a value past the range or the type are refused.
bool number_readers() {
    const auto threads = [](int argc, char** argv, int& i) { return int_arg(argc, argv, i, "--threads", 0); };
    const auto port = [](int argc, char** argv, int& i) { return int_arg(argc, argv, i, "--port", 0, 65535); };
    const auto seed = [](int argc, char** argv, int& i) { return int_arg<uint64_t>(argc, argv, i, "--seed", 0); };
    // The sampling flags read the ranges of infer::Sampling, as generate and chat do.
    using infer::Sampling;
    const auto temp = [](int argc, char** argv, int& i) { return float_arg(argc, argv, i, "--temp", Sampling::temp_range.lo, Sampling::temp_range.hi); };
    const auto topk = [](int argc, char** argv, int& i) { return int_arg(argc, argv, i, "--topk", Sampling::top_k_range.lo, Sampling::top_k_range.hi); };
    const auto topp = [](int argc, char** argv, int& i) { return float_arg(argc, argv, i, "--topp", Sampling::top_p_range.lo, Sampling::top_p_range.hi); };
    const auto penalty = [](int argc, char** argv, int& i) {
        return float_arg(argc, argv, i, "--penalty", Sampling::penalty_range.lo, Sampling::penalty_range.hi);
    };
    bool ok = read_flag({"--threads", "0"}, threads) == 0 && read_flag({"--threads", "12"}, threads) == 12 &&
              read_flag({"--threads", "2147483647"}, threads) == 2147483647 &&
              read_flag({"--port", "0"}, port) == 0 && read_flag({"--port", "65535"}, port) == 65535 &&
              read_flag({"--seed", "18446744073709551615"}, seed) == UINT64_MAX && read_flag({"--seed", "010"}, seed) == 10 &&
              read_flag({"--temp", "0"}, temp) == 0.0f && read_flag({"--temp", "0.7"}, temp) == 0.7f &&
              read_flag({"--temp", "2.5e-1"}, temp) == 0.25f && read_flag({"--topk", "0"}, topk) == 0 &&
              read_flag({"--topp", "0"}, topp) == 0.0f && read_flag({"--topp", "1"}, topp) == 1.0f &&
              read_flag({"--penalty", "1"}, penalty) == 1.0f && read_flag({"--penalty", "1.3"}, penalty) == 1.3f;
    for (const char* bad : {"", "x", "4x", "4 ", " 4", "+4", "-1", "-0", "0x10", "1.5", "1e3", "2147483648", "99999999999999999999"})
        ok = ok && !read_flag({"--threads", bad}, threads);
    for (const char* bad : {"65536", "-1", "-0"}) ok = ok && !read_flag({"--port", bad}, port);
    for (const char* bad : {"-1", "0x10", "+1", "18446744073709551616"}) ok = ok && !read_flag({"--seed", bad}, seed);
    for (const char* bad : {"", "x", "0.5x", " 0.5", "+0.5", "-0.1", "nan", "inf", "-inf", "1e39", "0x1p-1", ".", "1e", "1,5"})
        ok = ok && !read_flag({"--temp", bad}, temp);
    ok = ok && !read_flag({"--topk", "-1"}, topk) && !read_flag({"--penalty", "0.99"}, penalty) && !read_flag({"--penalty", "0"}, penalty);
    for (const char* bad : {"1.5", "1.0001", "-0.5"}) ok = ok && !read_flag({"--topp", bad}, topp);
    // A length of time is seconds or a whole number with one unit, refused past what 64 bits of seconds hold.
    const auto age = [](int argc, char** argv, int& i) { return seconds_arg(argc, argv, i, "--disk-cache-max-age"); };
    ok = ok && read_flag({"--disk-cache-max-age", "0"}, age) == 0 && read_flag({"--disk-cache-max-age", "90"}, age) == 90 &&
         read_flag({"--disk-cache-max-age", "90s"}, age) == 90 && read_flag({"--disk-cache-max-age", "30m"}, age) == 1800 &&
         read_flag({"--disk-cache-max-age", "24h"}, age) == 86400 && read_flag({"--disk-cache-max-age", "7d"}, age) == 604800;
    for (const char* bad : {"", "h", "-1h", "+1h", "1.5h", "1hh", "1 h", "1w", "1H", "213503982334602d", "18446744073709551616"})
        ok = ok && !read_flag({"--disk-cache-max-age", bad}, age);
    ok = ok && read_flag({"--disk-cache-max-age", "213503982334602d"}, age) == std::nullopt && !read_flag({"--disk-cache-max-age", "90S"}, age) && !read_flag({"--disk-cache-max-age", "1.5h"}, age);
    // A size is bytes alone or followed by a binary unit in any case, with an exact fraction after a suffix only.
    const auto size = [](int argc, char** argv, int& i) { return bytes_arg(argc, argv, i, "--disk-cache-bytes"); };
    // The host flag's ceiling is size_t; half of it stands in so the refusal runs on a 64-bit build too.
    const auto host = [](int argc, char** argv, int& i) { return bytes_arg(argc, argv, i, "--host-cache-bytes", (uint64_t)std::numeric_limits<size_t>::max() >> 1); };
    const auto bytes = [&](const char* text) { return read_flag({"--disk-cache-bytes", text}, size); };
    const uint64_t gib4 = 4294967296ull;
    for (const char* same : {"4294967296", "4g", "4G", "4gb", "4GB", "4Gb", "4gib", "4GiB", "4gIb", "4096m", "4096mb", "4096MiB", "4194304k", "4194304kb", "4194304KiB", "4294967296b", "4294967296B", "0004g", "4.0g", "4.000gib", "4096.0m"})
        ok = ok && bytes(same) == gib4;
    ok = ok && bytes("0") == 0 && bytes("0g") == 0 && bytes("0.0g") == 0 && bytes("1") == 1 && bytes("010") == 10 && bytes("512b") == 512 &&
         bytes("1k") == 1024 && bytes("1kb") == 1024 && bytes("1kib") == 1024 && bytes("1KiB") == 1024 && bytes("1m") == 1048576 && bytes("1t") == (1ull << 40) &&
         bytes("1tb") == (1ull << 40) && bytes("1TiB") == (1ull << 40) && bytes("1.5g") == 1610612736 && bytes("0.5m") == 524288 && bytes("0.25k") == 256 &&
         bytes("2.25gib") == 2415919104ull && bytes("1.0g") == (1ull << 30) && bytes("0.0009765625k") == 1 && bytes("1.5b") == std::nullopt &&
         bytes("18446744073709551615") == UINT64_MAX && bytes("18446744073709551615b") == UINT64_MAX && bytes("16777215t") == 16777215ull * (1ull << 40) &&
         bytes("17592186044415m") == 17592186044415ull * (1ull << 20) && bytes("17179869183g") == 17179869183ull * (1ull << 30) && bytes("18014398509481983k") == 18014398509481983ull * 1024;
    for (const char* bad : {"", "g", "gb", "b", ".g", "x", "4x", "4w", "4 g", " 4g", "4g ", "4 ", "+4g", "-1g", "-0", "-0g", "0x10", "0x10g", "1e3", "1e3g", "1,5g", "1..5g", ".5g", "5.g", "1.5", "1.", "4gbb", "4gib b", "4mg", "4gg", "4mbit", "4Gbit", "4kbb", "4ib", "4kiB ", "0.1g", "0.3k", "1.5b", "0.00000000000000000000001g", "1.0000000000000000000000001m", "1.5e3g",
                           "18446744073709551616", "18446744073709551616b", "16777216t", "17592186044416m", "17179869184g", "18014398509481984k", "99999999999999999999999999g", "4g4", "g4"})
        ok = ok && !bytes(bad);
    ok = ok && !read_flag({"--host-cache-bytes", "9223372036854775808"}, host) && read_flag({"--host-cache-bytes", "9223372036854775807"}, host) == (uint64_t)std::numeric_limits<size_t>::max() >> 1 &&
         !read_flag({"--host-cache-bytes", "8589934592g"}, host) && read_flag({"--host-cache-bytes", "4g"}, host) == gib4;
    // A count of tokens takes k (1024) and m (1048576) only, in any case, and the flag's range still holds.
    const auto tokens = [](int argc, char** argv, int& i) { return count_arg(argc, argv, i, "--ctx-size", 1); };
    const auto depth = [](int argc, char** argv, int& i) { return count_arg(argc, argv, i, "--depth", 0); };
    ok = ok && read_flag({"--ctx-size", "256k"}, tokens) == 262144 && read_flag({"--ctx-size", "256K"}, tokens) == 262144 && read_flag({"--ctx-size", "1m"}, tokens) == 1048576 &&
         read_flag({"--ctx-size", "1M"}, tokens) == 1048576 && read_flag({"--ctx-size", "4096"}, tokens) == 4096 && read_flag({"--ctx-size", "0.5k"}, tokens) == 512 &&
         read_flag({"--ctx-size", "1.5m"}, tokens) == 1572864 && read_flag({"--ctx-size", "2097151k"}, tokens) == 2097151 * 1024 && read_flag({"--depth", "0"}, depth) == 0 &&
         read_flag({"--depth", "0k"}, depth) == 0;
    for (const char* bad : {"", "k", "0", "0k", "-1k", "+1k", "1kb", "1kib", "1g", "1b", "1t", "1 k", "1kk", "1.5", "0.1k", "0.0001k", "1e3k", "0x10", "2097152k", "2147483648", "99999999999999999999k", ".5k"})
        ok = ok && !read_flag({"--ctx-size", bad}, tokens);
    ok = ok && !read_flag({"--depth", "-1"}, depth) && !read_flag({"--ctx-size"}, tokens) && !read_flag({"--disk-cache-bytes"}, size) && !read_flag({"--disk-cache-max-age"}, age);
    // A flag at the end of the line has no value, for every reader.
    return ok && !read_flag({"--threads"}, threads) && !read_flag({"--temp"}, temp) && !read_flag({"--seed"}, seed) &&
           !read_flag({"--device"}, [](int argc, char** argv, int& i) { return flag_value(argc, argv, i, "--device"); });
}

// Token ids are separated by commas or any whitespace and are refused past the vocabulary before they are narrowed, so 2^32 does not become id 0.
bool token_id_lists() {
    const auto refused = [](const std::string& text) {
        try { token_ids(text, 10); } catch (const std::runtime_error&) { return true; }
        return false;
    };
    bool ok = token_ids("1,2 3\t4\n5\r\n6", 10) == std::vector<uint32_t>{1, 2, 3, 4, 5, 6} &&
              token_ids(" ,9,,0, ", 10) == std::vector<uint32_t>{9, 0} && token_ids("", 10).empty();
    for (const char* bad : {"10", "4294967296", "4294967301", "18446744073709551616", "1;2", "-1", "+1", "1.0", "0x1", "1a", "a"})
        ok = ok && refused(bad);
    return ok;
}

// The synthetic bench times the hot path alone: over a CPU backend that counts its allocations, nothing is allocated while the clock runs, so the history's storage, grown on a model's first steps, is not in the timed prefill.
struct CountingCpu : backend::CpuBackend {
    std::atomic<size_t> allocs{0};
    backend::BufferPtr alloc(size_t bytes, backend::Memory where) override {
        ++allocs;
        return backend::CpuBackend::alloc(bytes, where);
    }
};
bool bench_times_hot_path() {
    auto b = std::make_shared<CountingCpu>();
    b->set_threads(1);
    const gguf::GGUFModel sm = infer::synthetic_model({2, 256, 1024, 8, 2, 32, 512, 12345u});
    infer::Model model(infer::gguf_weights(sm), b);
    size_t before = 0;
    time_steps(model, 64, 64, 512, [&] { before = b->allocs.load(); });
    return b->allocs.load() == before;
}

// A model bench's batched decode runs in the model's own context, reserved for a ubatch and a row a sequence as the fit does: a prompt longer than the ubatch makes no second arena, and a second run allocates nothing.
struct SizingCpu : backend::CpuBackend {
    std::mutex m;
    std::vector<size_t> sizes;
    backend::BufferPtr alloc(size_t bytes, backend::Memory where) override {
        {
            std::lock_guard<std::mutex> lock(m);
            sizes.push_back(bytes);
        }
        return backend::CpuBackend::alloc(bytes, where);
    }
    std::vector<size_t> take() {
        std::lock_guard<std::mutex> lock(m);
        return std::exchange(sizes, {});
    }
};
bool bench_batched_in_model_context() {
    auto b = std::make_shared<SizingCpu>();
    b->set_threads(1);
    const gguf::GGUFModel sm = infer::synthetic_model({2, 256, 1024, 8, 2, 32, 512, 12345u});
    infer::Model model(infer::gguf_weights(sm), b);
    const int seqs = 2, ubatch = 16;
    model.set_ubatch(ubatch);
    b->take();
    model.reserve_prompt((size_t)ubatch + seqs);
    const std::vector<size_t> reserved = b->take();
    const size_t arena = reserved.empty() ? 0 : *std::max_element(reserved.begin(), reserved.end());
    const std::vector<uint32_t> prompt = bench_ids(12345u, 4 * (size_t)ubatch, 512), gen = bench_ids(777u, 4, 512);
    batched_tg(model, prompt, gen, seqs, {});
    const std::vector<size_t> first = b->take();
    batched_tg(model, prompt, gen, seqs, {});
    const std::vector<size_t> second = b->take();
    const size_t first_max = first.empty() ? 0 : *std::max_element(first.begin(), first.end());
    const bool ok = arena > 0 && first_max < arena && second.empty();
    if (!ok)
        std::cerr << "reserved arena " << arena << " B; first run's largest allocation " << first_max << " B of " << first.size() << "; second run " << second.size() << " allocations\n";
    return ok;
}

// A model bench's ids span the vocabulary as text does, so a model reading a table by token, such as Flash's per-layer table, reads as many distinct rows as a prompt makes it read; every id stays inside the vocabulary.
bool bench_ids_span() {
    for (const size_t vocab : {size_t(151936), size_t(248320)}) {
        const std::vector<uint32_t> ids = bench_ids(12345u, 4096, vocab);
        const std::set<uint32_t> distinct(ids.begin(), ids.end());
        const uint32_t top = *std::max_element(ids.begin(), ids.end());
        if (top >= vocab || top < vocab * 9 / 10 || distinct.size() < 3900) return false;
    }
    const std::vector<uint32_t> small = bench_ids(777u, 1000, 16);
    return *std::max_element(small.begin(), small.end()) < 16 && bench_ids(4242u, 0, 151936).empty();
}

// A logits run's KV is sized to its prompt and the ids --then-ids adds, as generate's is to its prompt and -n, not to the model's whole context, which a device may not hold beside what else it serves.
// The CPU backs the fitted budget whole at load, so what its storage allocated is the budget the fit gave.
bool logits_kv_fits_prompt() {
    gguf::GGUFModel m = infer::synthetic_model({2, 256, 1024, 8, 2, 32, 512, 12345u});
    gguf::MetaValue tokens;
    tokens.vtype = gguf::V_ARRAY;
    tokens.u = gguf::V_STRING;
    const auto encoder = bpe::build_byte_encoder();
    for (size_t i = 0; i < 512; ++i) {
        gguf::MetaValue token;
        token.vtype = gguf::V_STRING;
        token.s = i < 256 ? encoder.at((uint8_t)i) : "<filler" + std::to_string(i) + ">";
        tokens.arr.push_back(token);
    }
    gguf::MetaValue eos;
    eos.vtype = gguf::V_UINT32;
    eos.u = 511;
    m.kv.push_back({"tokenizer.ggml.tokens", tokens});
    m.kv.push_back({"tokenizer.ggml.eos_token_id", eos});
    const auto dir = std::filesystem::temp_directory_path();
    const std::string path = (dir / "llmx-cli-logits-kv.gguf").u8string(), ids_path = (dir / "llmx-cli-logits-kv.ids").u8string();
    gguf::write_gguf(m, path);
    std::ofstream(std::filesystem::u8path(ids_path), std::ios::binary) << "1 2 3";
    bool ok = false;
    try {
        const ExecOptions exec;
        const LogitsRun run = open_logits(path, "abc", false, exec, ids_path, {}, false);
        const auto whole = open_model(path, exec, Open{}, {});
        const size_t tokens_read = run.turn.ids.size(), budget = run.loaded->model->kv_tokens_total(), context = whole->model->kv_tokens_total();
        const size_t held = run.loaded->model->kv_allocated_bytes(), full = whole->model->kv_allocated_bytes();
        ok = tokens_read == 6 && budget >= tokens_read && budget < context && held < full;
        if (!ok)
            std::cerr << "logits of " << tokens_read << " tokens: KV budget " << budget << " tokens, " << held << " B; the context's " << context << " tokens, " << full << " B\n";
    } catch (const std::exception& e) {
        std::cerr << "logits load: " << e.what() << "\n";
    }
    std::filesystem::remove(std::filesystem::u8path(path));
    std::filesystem::remove(std::filesystem::u8path(ids_path));
    return ok;
}

// Check redraws without depending on the speed of the disk or a particular terminal.
bool progress_lines() {
    for (int columns : {20, 40, 60, 80, 100}) {
        std::ostringstream out;
        {
            cli::TransferLine live(out, columns);
            live.show("Weights", 1000000000, 2000000000, 50000000);
            const auto first = out.str();
            if (first.empty() || first.front() != '\r' || first.size() > size_t(columns) || first.find("50%") == std::string::npos) return false;
            if (columns >= 80 && (first.find("1.00 / 2.00 GB") == std::string::npos || first.find("ETA 0:20") == std::string::npos)) return false;
            live.weights(2000000000, 2000000000);
            const auto done = out.str();
            live.weights(2000000000, 2000000000);
            if (done != out.str() || done.find("100%") == std::string::npos || done.find("Preparing model") == std::string::npos ||
                done.find('\n') != std::string::npos) return false;
            live.finish_weights();
            if (out.str().find("Weights ready") == std::string::npos || out.str().find("2.00 GB") == std::string::npos) return false;
        }
        if (out.str().back() != '\n') return false;
    }
    std::ostringstream stopped;
    {
        cli::TransferLine line(stopped, 80);
        line.weights(0, 100);
    }
    return stopped.str().back() == '\r';
}

// The rows a terminal shows of `written`: a carriage return goes back to the row's first column and a newline starts the next row.
std::vector<std::string> terminal_rows(const std::string& written) {
    std::vector<std::string> rows(1);
    size_t column = 0;
    for (char c : written) {
        if (c == '\r') column = 0;
        else if (c == '\n') rows.emplace_back(), column = 0;
        else {
            std::string& row = rows.back();
            if (column < row.size()) row[column] = c;
            else row += c;
            ++column;
        }
    }
    for (auto& row : rows) row.erase(row.find_last_not_of(' ') + 1);
    return rows;
}

// A note a lower layer writes while a load stage is shown starts on its own row and the stage is shown again below it; a detail note is written only under --verbose.
bool load_notes() {
    std::ostringstream out;
    {
        cli::TransferLine line(out, 80);
        line.stage("Allocating model");
        core::note("%s: %d of %d marked matrices repacked in place", "rocm:0", 80, 230);
        core::note_detail("rocm: tensor group of devices 0, 1 timed its sums in place");
        core::verbose_notes(true);
        core::note_detail("rocm: tensor group of devices 0, 1 timed its sums in place");
        core::verbose_notes(false);
        const std::vector<std::string> rows = terminal_rows(out.str());
        if (rows != std::vector<std::string>{"rocm:0: 80 of 230 marked matrices repacked in place", "rocm: tensor group of devices 0, 1 timed its sums in place", "  Allocating model"})
            return false;
    }
    return true;
}

// The load's progress in a log or a pipe, where the next percent goes on behind the last: a note between two of them stands on a row of its own, and so does what follows a load that failed.
bool plain_load_notes() {
    OutputBuffer out;
    auto* saved = std::cerr.rdbuf(&out);
    {
        const infer::LoadReport report = progress_bar();
        core::note("rocm: noted before the weights");
        report({"weights", 45, 100});
        core::note("rocm: rocm:0 is no longer shared");
        core::note("rocm: rocm:1 is no longer shared");
        report({"weights", 100, 100});
        core::note("rocm: noted after the weights");
    }
    {
        const infer::LoadReport failed = progress_bar();
        failed({"weights", 45, 100});
    }
    std::cerr << "error: the load failed\n";
    std::cerr.rdbuf(saved);
    const std::string want = "rocm: noted before the weights\n\rLoading tensor data: 45%\nrocm: rocm:0 is no longer shared\nrocm: rocm:1 is no longer shared\n"
                             "\rLoading tensor data: 100%\nPreparing model...\nrocm: noted after the weights\n"
                             "\rLoading tensor data: 45%\nerror: the load failed\n";
    return out.str() == want;
}

int main() {
    if (!plain_load_notes()) {
        std::cerr << "a load note in a log ran on from the unfinished progress line, or the progress lines around it changed\n";
        return 1;
    }
    if (!progress_lines()) {
        std::cerr << "terminal progress row lost width, completion or cleanup\n";
        return 1;
    }
    if (!load_notes()) {
        std::cerr << "a load note was written over the terminal's status line, the status line not shown again after it, or a detail note written without --verbose\n";
        return 1;
    }
    OutputBuffer output;
    auto* saved = std::cout.rdbuf(&output);
    emit_text("A\xc3");
    const bool first = output.delivered == "A\xc3";
    emit_text("\xa9Z");
    const bool second = output.delivered == "A\xc3\xa9Z";
    std::cout.rdbuf(saved);
    if (!first || !second) {
        std::cerr << "CLI did not flush each byte chunk\n";
        return 1;
    }
    if (!device_lists()) {
        std::cerr << "CLI device lists not read canonically\n";
        return 1;
    }
    if (!drafter_lists()) {
        std::cerr << "CLI --drafter list not read in order, its state not replaced by a second value, or a malformed list not refused as the flag is read\n";
        return 1;
    }
    if (!cache_types()) {
        std::cerr << "CLI cache types not read as given or not refused as the flag is read\n";
        return 1;
    }
    if (!load_modes()) {
        std::cerr << "CLI load modes not read by name or not refused as the flag is read\n";
        return 1;
    }
    if (!lookup_storage_modes()) {
        std::cerr << "CLI lookup-storage policies not read by name, defaulted, refused or printed in help\n";
        return 1;
    }
    if (!empty_layer_shares()) {
        std::cerr << "CLI --layer-shares with an empty list read as no shares given\n";
        return 1;
    }
    if (!given_flags()) {
        std::cerr << "CLI second value for a flag not refused in one spelling or two, a switch given again refused, a line's spelling of a flag not kept, or a short form not read as its long one\n";
        return 1;
    }
    if (!pull_cache_default()) {
        std::cerr << "CLI pull help does not print hub's cache root as --cache-dir's default\n";
        return 1;
    }
    if (!batch_threads()) {
        std::cerr << "CLI --threads-batch read where the command does not ask for it, or not read where it does\n";
        return 1;
    }
    if (!number_readers()) {
        std::cerr << "CLI number flags accept a value outside their form or range\n";
        return 1;
    }
    if (!bench_times_hot_path()) {
        std::cerr << "the synthetic bench's timed steps allocate, so they time the model's first-run setup\n";
        return 1;
    }
    if (!bench_batched_in_model_context()) {
        std::cerr << "a model bench's batched decode makes an activation arena the fit did not reserve, or allocates on a second run\n";
        return 1;
    }
    if (!bench_ids_span()) {
        std::cerr << "a model bench's ids do not span the vocabulary, or leave it\n";
        return 1;
    }
    if (!token_id_lists()) {
        std::cerr << "CLI token id lists not read as comma or whitespace separated ids within the vocabulary\n";
        return 1;
    }
    if (!logits_kv_fits_prompt()) {
        std::cerr << "a logits load budgets KV for the model's whole context rather than its prompt and --then-ids\n";
        return 1;
    }
    std::cout << "CLI output: each byte chunk flushed immediately; device lists canonical; cache types, load modes and lookup-storage policies read by name; a second value for a flag refused and a switch given again taken; pull's cache default from hub; -tb read only where asked; numbers and token ids read strictly; the bench's timed steps allocate nothing; its batched decode runs in the model's reserved context; a logits load budgets KV for its prompt\n";
    return 0;
}
