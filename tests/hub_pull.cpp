#include "hub/pull.hpp"
#include <atomic>
#include <condition_variable>
#include <iostream>
#include <mutex>
#include <tuple>

static void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

static void rejects(const std::function<void()>& body) {
    bool caught = false;
    try { body(); } catch (const std::exception&) { caught = true; }
    require(caught, "failure was accepted");
}

static void write(const std::filesystem::path& path, const std::string& text) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    output.exceptions(std::ios::badbit | std::ios::failbit);
    output.write(text.data(), std::streamsize(text.size()));
}

// A pull without a quant fetches a safetensors directory's files into one snapshot, which it returns, and fetches nothing again from a verified cache; --file is a quant's and is refused without one.
static void directory_pull(const std::filesystem::path& root) {
    const std::map<std::string, std::string> files = {
        {"config.json", "{\"model_type\":\"qwen3\"}"}, {"tokenizer.json", "{}"}, {"tokenizer_config.json", "{ }"}, {"model.safetensors", std::string(100, 's')}};
    const std::string revision(40, 'd');
    std::string siblings = "{\"rfilename\":\"README.md\",\"size\":3,\"blobId\":\"" + std::string(40, 'e') + "\"}";
    for (const auto& [name, text] : files) {
        auto hash = hub::pull_detail::file_hasher({name, text.size(), {}, false});
        hash.update(text.data(), text.size());
        siblings += ",{\"rfilename\":\"" + name + "\",\"size\":" + std::to_string(text.size()) + ",\"blobId\":\"" + hash.hex() + "\"}";
    }
    const std::string metadata = "{\"sha\":\"" + revision + "\",\"siblings\":[" + siblings + "]}";
    std::vector<std::string> fetched;
    auto fetch = [&](const std::string& url, const std::string&, const std::filesystem::path& partial, uint64_t, std::optional<hub::ByteRange>) -> hub::Response {
        if (url.find("/api/models/") != std::string::npos) { write(partial, metadata); return {200, uint64_t(metadata.size())}; }
        const std::string prefix = "https://huggingface.co/test/dir/resolve/" + revision + "/";
        require(url.compare(0, prefix.size(), prefix) == 0 && files.count(url.substr(prefix.size())), "a directory pull fetched a file it does not take");
        fetched.push_back(url.substr(prefix.size()));
        const std::string& text = files.at(fetched.back());
        write(partial, text);
        return {200, uint64_t(text.size())};
    };
    hub::PullOptions options;
    options.repo = "test/dir";
    options.cache = root / "dir-cache";
    const auto snapshot = hub::pull_detail::pull(options, {}, fetch);
    require(snapshot == std::filesystem::canonical(options.cache) / "models--test--dir" / "snapshots" / revision && fetched.size() == files.size(), "directory pull layout");
    for (const auto& [name, text] : files) {
        std::ifstream input(snapshot / name, std::ios::binary);
        require(std::string(std::istreambuf_iterator<char>(input), {}) == text, "a directory pull's file differs");
    }
    fetched.clear();
    require(hub::pull_detail::pull(options, {}, fetch) == snapshot && fetched.empty(), "a cached directory was fetched again");
    options.filename = "model.safetensors";
    rejects([&] { hub::pull_detail::pull(options, {}, fetch); });
}

// An interrupted pull keeps its chunks in <cache>/.partial/<digest>: a rerun with another --parallel requests only the bytes it lacks, counts the resumed bytes once and gives the exact file.
// A resume folder recorded for another size, or one whose joined bytes fail the digest, is discarded and the file downloads fresh.
static void resume_pull(const std::filesystem::path& root) {
    const uint64_t size = 5 * 8 * 1024 * 1024 + 7;
    auto byte = [](uint64_t at) { return char((at * 7 + 3) % 253); };
    std::string buffer(65536, '\0');
    core::Sha sha(true);
    for (uint64_t at = 0; at < size;) {
        const size_t n = size_t(std::min<uint64_t>(buffer.size(), size - at));
        for (size_t i = 0; i < n; ++i) buffer[i] = byte(at + i);
        sha.update(buffer.data(), n); at += n;
    }
    const std::string digest = sha.hex(), revision(40, 'b');
    const std::string metadata = "{\"sha\":\"" + revision + "\",\"siblings\":[{\"rfilename\":\"model-Q8_0.gguf\",\"size\":" +
        std::to_string(size) + ",\"lfs\":{\"size\":" + std::to_string(size) + ",\"sha256\":\"" + digest + "\"}}]}";
    uint64_t die_at = 0;
    std::atomic<uint64_t> written{0};
    std::atomic<unsigned> requests{0};
    // The fake transport writes the asked bytes, appending where asked to, feeds the byte counter as they arrive, and drops the connection at die_at.
    auto fetch = [&](const std::string& url, const std::string&, const std::filesystem::path& partial, uint64_t,
                     std::optional<hub::ByteRange> range, auto... sink) -> hub::Response {
        if (url.find("/api/models/") != std::string::npos) { write(partial, metadata); return {200, uint64_t(metadata.size())}; }
        ++requests;
        bool append = false;
        std::atomic<uint64_t>* received = nullptr;
        if constexpr (sizeof...(sink) == 2) std::tie(append, received) = std::tuple(sink...);
        const uint64_t offset = range ? range->offset : 0, length = range ? range->length : size;
        const bool dies = die_at > offset && die_at < offset + length;
        std::ofstream output(partial, std::ios::binary | (append ? std::ios::app : std::ios::trunc));
        std::string bytes(65536, '\0');
        for (uint64_t at = offset, end = dies ? die_at : offset + length; at < end;) {
            const size_t n = size_t(std::min<uint64_t>(bytes.size(), end - at));
            for (size_t i = 0; i < n; ++i) bytes[i] = byte(at + i);
            output.write(bytes.data(), std::streamsize(n)); output.flush();
            written += n; if (received) *received += n;
            at += n;
        }
        output.close();
        if (dies) throw hub::TransportError("dropped connection fixture", 403, 22);
        return {range ? 206 : 200, length};
    };
    std::vector<std::string> lines;
    bool finished = false;
    uint64_t done = 0, resumed = 0;
    auto progress = [&](const std::string& line, const auto*... status) {
        lines.push_back(line);
        auto take = [&](const auto* s) { if (s && s->finished) { finished = true; done = s->done; resumed = s->resumed; } };
        (take(status), ...);
        (void)take;
    };
    hub::PullOptions options;
    options.repo = "test/resume"; options.quant = "Q8_0";
    options.cache = root / "resume-cache";
    std::filesystem::create_directories(options.cache);
    const auto folder = std::filesystem::canonical(options.cache) / ".partial" / digest;
    const hub::File file{"model-Q8_0.gguf", size, digest, true};

    options.parallel = 2; die_at = 3 * 8 * 1024 * 1024 + 1000;
    rejects([&] { hub::pull_detail::pull(options, progress, fetch); });
    const uint64_t first = written;
    require(first > 0 && first < size && std::filesystem::exists(folder), "an interrupted pull kept no resume folder");
    options.parallel = 3; die_at = 0; written = 0; requests = 0; lines.clear(); finished = false;
    const auto downloaded = hub::pull_detail::pull(options, progress, fetch);
    require(first + written == size, "a rerun requested bytes the interrupted pull already held");
    require(requests >= 2, "a rerun did not spread the missing chunks over its streams");
    require(hub::pull_detail::verified(downloaded, file), "a resumed file is not byte-exact");
    require(finished && done == size && resumed == first, "the byte counter did not reach the size with resumed bytes counted once");
    bool announced = false;
    for (const auto& line : lines) announced |= line.rfind("Resuming model-Q8_0.gguf: ", 0) == 0;
    require(announced, "a resumed download did not say what it resumed");
    require(!std::filesystem::exists(folder), "a published file left its resume folder");

    std::filesystem::remove(downloaded);
    std::filesystem::create_directories(folder);
    write(folder / "record", digest + " 1 1\n");
    write(folder / "0.part", "stale");
    written = 0;
    hub::pull_detail::pull(options, {}, fetch);
    require(written == size && hub::pull_detail::verified(downloaded, file) && !std::filesystem::exists(folder), "a resume folder of another size was kept");

    std::filesystem::remove(downloaded);
    options.parallel = 2; die_at = 3 * 8 * 1024 * 1024 + 1000;
    rejects([&] { hub::pull_detail::pull(options, {}, fetch); });
    {
        std::fstream changed(folder / "0.part", std::ios::in | std::ios::out | std::ios::binary);
        changed.put('X');
    }
    die_at = 0;
    rejects([&] { hub::pull_detail::pull(options, {}, fetch); });
    require(!std::filesystem::exists(folder) && !std::filesystem::exists(downloaded), "a resume folder that failed the digest was kept or published");
    written = 0;
    hub::pull_detail::pull(options, {}, fetch);
    require(written == size && hub::pull_detail::verified(downloaded, file), "a pull after a discarded resume folder failed");
}

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::runtime_error("fixture root argument required");
        const auto parent = std::filesystem::u8path(argv[1]);
        std::filesystem::create_directories(parent);
        hub::pull_detail::Temporary fixture(parent);
        hub::PullOptions options;
        options.repo = "test/model"; options.quant = "Q8_0";
        options.cache = fixture.path / std::filesystem::u8path("cache-\xc3\xa9");
        options.token = "private-fixture-token";
        const uint64_t size = 33554449;
        const std::string digest = "dff5b2f0725ee66b6c1fec1e6118b91622d727cda303e120c46c6e53d2deae96";
        const std::string revision(40, 'a');
        const std::string metadata = "{\"sha\":\"" + revision + "\",\"siblings\":[{\"rfilename\":\"model-Q8_0.gguf\",\"size\":" +
            std::to_string(size) + ",\"lfs\":{\"size\":" + std::to_string(size) + ",\"sha256\":\"" + digest + "\"}}]}";
        std::atomic<unsigned> active{0}, peak{0}, requests{0}, metadata_requests{0};
        bool fail = false, truncate = false, corrupt = false, retry = false;
        // While gather is set, each range request waits until all four have started, so the overlap check does not depend on thread start timing.
        // A serial pull meets the deadline alone, which turns gather off and leaves the peak below four.
        bool gather = false;
        unsigned gathered = 0;
        std::mutex meeting;
        std::condition_variable arrival;
        auto fetch = [&](const std::string& url, const std::string& token, const std::filesystem::path& partial,
                         uint64_t limit, std::optional<hub::ByteRange> range) -> hub::Response {
            require(token == options.token, "credential not passed to transport");
            if (url.find("/api/models/") != std::string::npos) {
                ++metadata_requests;
                require(url.find("/revision/main?blobs=true") != std::string::npos, "revision metadata URL");
                write(partial, metadata); return {200, uint64_t(metadata.size())};
            }
            require(url == "https://huggingface.co/test/model/resolve/" + revision + "/model-Q8_0.gguf", "mutable download URL");
            const unsigned request = requests++;
            if (retry && request == 0) {
                write(partial, "partial response");
                throw hub::TransportError("retry fixture", 429, 22);
            }
            const unsigned concurrent = ++active;
            unsigned previous = peak.load();
            while (concurrent > previous && !peak.compare_exchange_weak(previous, concurrent)) {}
            struct Done { std::atomic<unsigned>& n; ~Done() { --n; } } done{active};
            if (range) {
                require(range->total == size && range->length == limit && range->offset + range->length <= size, "invalid range plan");
                std::unique_lock<std::mutex> lock(meeting);
                if (gather) {
                    ++gathered;
                    arrival.notify_all();
                    if (!arrival.wait_for(lock, std::chrono::seconds(20), [&] { return gathered >= 4; })) gather = false;
                }
                lock.unlock();
                if (fail && !range->offset) throw hub::TransportError("range failure fixture", 403, 22);
            }
            std::ofstream output(partial, std::ios::binary | std::ios::trunc);
            output.exceptions(std::ios::badbit | std::ios::failbit);
            const uint64_t offset = range ? range->offset : 0;
            const uint64_t length = (range ? range->length : size) - (truncate ? 1 : 0);
            std::vector<char> buffer(65536);
            for (uint64_t pos = 0; pos < length;) {
                const size_t count = size_t(std::min<uint64_t>(buffer.size(), length - pos));
                for (size_t i = 0; i < count; ++i) buffer[i] = char((offset + pos + i + (corrupt ? 1 : 0)) % 251);
                output.write(buffer.data(), std::streamsize(count)); pos += count;
            }
            return {range ? 206 : 200, length};
        };
        std::vector<std::string> events;
        auto progress = [&](const std::string& event) { events.push_back(event); };
        gather = true;
        const auto downloaded = hub::pull_detail::pull(options, progress, fetch);
        gather = false;
        require(peak == 4 && requests == 4 && active == 0, "four streams did not overlap or join");
        require(downloaded == std::filesystem::canonical(options.cache) / "models--test--model" / "snapshots" / revision / "model-Q8_0.gguf", "cache layout");
        require(events.back() == "Ready model-Q8_0.gguf", "missing completion progress");
        const hub::File file{"model-Q8_0.gguf", size, digest, true};
        require(hub::pull_detail::verified(downloaded, file), "assembled digest differs");
        requests = 0;
        require(hub::pull_detail::pull(options, {}, fetch) == downloaded && requests == 0, "cache hit downloaded again");
        require(metadata_requests == 2, "revision was not refreshed");
        {
            std::fstream changed(downloaded, std::ios::in | std::ios::out | std::ios::binary);
            changed.put('X');
        }
        hub::pull_detail::pull(options, {}, fetch);
        require(requests == 4 && hub::pull_detail::verified(downloaded, file), "corrupt cache was not repaired");
        std::filesystem::remove(downloaded);
        fail = true; requests = 0;
        rejects([&] { hub::pull_detail::pull(options, {}, fetch); });
        require(active == 0 && !std::filesystem::exists(downloaded), "failure published output or left active streams");
        fail = false; truncate = true;
        rejects([&] { hub::pull_detail::pull(options, {}, fetch); });
        require(!std::filesystem::exists(downloaded), "truncated file published");
        truncate = false; corrupt = true;
        rejects([&] { hub::pull_detail::pull(options, {}, fetch); });
        require(!std::filesystem::exists(downloaded), "incorrect digest published");
        corrupt = false; retry = true; options.parallel = 1; requests = 0; peak = 0;
        hub::pull_detail::pull(options, {}, fetch);
        require(requests == 2 && peak == 1 && hub::pull_detail::verified(downloaded, file), "serial retry appended partial bytes");
        for (const auto& entry : std::filesystem::directory_iterator(options.cache))
            require(entry.path().filename().string().find(".pull-") != 0, "temporary state leaked");
        const auto git_file = fixture.path / "git.bin";
        write(git_file, "abc");
        require(hub::pull_detail::verified(git_file, {"git.bin",3,"f2ba8f84ab5c1bce84a7b441cb1959cfc7093b7f",false}), "Git blob identity");
        options.parallel = hub::max_parallel_streams + 1;
        rejects([&] { hub::pull_detail::pull(options, {}, fetch); });
        unsigned refused_requests = 0;
        auto long_wait = [&](const std::string&, const std::string&, const std::filesystem::path&,
                             uint64_t, std::optional<hub::ByteRange>) -> hub::Response {
            ++refused_requests;
            throw hub::TransportError("long wait fixture", 429, 22, 61);
        };
        rejects([&] { hub::pull_detail::request(long_wait, "https://example.test/model", "", git_file, 3); });
        require(refused_requests == 1, "retried before long server delay");
        directory_pull(fixture.path);
        resume_pull(fixture.path);
        std::cout << "hub: four overlapping ranges, exact assembly, cache repair, failure cleanup, serial retry, Git digest, a safetensors directory and a resumed pull pass\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
