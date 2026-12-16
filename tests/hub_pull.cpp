#include "cli/progress.hpp"
#include <atomic>
#include <condition_variable>
#include <iostream>
#include <mutex>
#include <sstream>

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

// The bytes of `count` a fake transfer may write, as the real transport claims them from its cut.
static size_t claimed(hub::Cut* cut, size_t count) { return cut ? size_t(cut->claim(count)) : count; }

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
    auto fetch = [&](const std::string& url, const std::string&, const std::filesystem::path& partial, uint64_t, std::optional<hub::ByteRange>,
                     bool, std::atomic<uint64_t>*, hub::Cut*) -> hub::Response {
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

// PullPrinter rewrites one status line in place with a carriage return on a terminal; elsewhere it prints plain lines every 10 seconds and never a carriage return, and both end with the totals.
static void printer_lines() {
    for (const bool terminal : {false, true}) {
        std::ostringstream out;
        cli::PullPrinter printer(out, terminal ? 100 : 0);
        printer("Downloading model.gguf (2 streams)", nullptr);
        hub::PullStatus status{"model.gguf", 0, 2000000000, 500000000, 2, 2};
        for (int second = 1; second <= 25; ++second) {
            status.seconds = second; status.done = status.resumed + uint64_t(second) * 50000000;
            printer("", &status);
        }
        status.done = status.total; status.seconds = 30; status.finished = true;
        printer("", &status);
        const std::string text = out.str();
        require((text.find('\r') != std::string::npos) == terminal, terminal ? "a terminal status line was not rewritten in place" : "a status line off a terminal held a carriage return");
        require(text.find("Downloaded model.gguf: 2.00 GB in 0:30") != std::string::npos && text.find("0.50 GB resumed\n") != std::string::npos, "the final totals line is missing");
        if (terminal) {
            require(text.find("Download") != std::string::npos && text.find("50.0 MB/s") != std::string::npos &&
                    text.find("ETA 0:") != std::string::npos && text.find("2/2 streams") != std::string::npos, "missing transfer details");
        }
        if (!terminal) {
            size_t lines = 0;
            for (size_t at = text.find("of 2 streams"); at != std::string::npos; at = text.find("of 2 streams", at + 1)) ++lines;
            require(lines == 2, "a plain status line did not come every 10 seconds");
        }
    }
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
    std::atomic<unsigned> requests{0}, off_grid{0};
    const auto grid = hub::pull_detail::chunk_grid(size);
    auto on_grid = [&](uint64_t offset) {
        for (const auto& chunk : grid) if (chunk.offset == offset) return true;
        return false;
    };
    // With hold, the request at offset 0 waits after its first block until another stream has taken part of its range.
    bool hold = false;
    // With thief_dies, the first request inside the first chunk but off the grid, a stream that split it, drops after 1000 bytes.
    std::atomic<bool> thief_dies{false};
    // The fake transport writes the bytes its cut gives, appending where asked to, feeds the byte counter as they arrive, and drops the connection at die_at.
    auto fetch = [&](const std::string& url, const std::string&, const std::filesystem::path& partial, uint64_t,
                     std::optional<hub::ByteRange> range, bool append, std::atomic<uint64_t>* received, hub::Cut* cut) -> hub::Response {
        if (url.find("/api/models/") != std::string::npos) { write(partial, metadata); return {200, uint64_t(metadata.size())}; }
        ++requests;
        const uint64_t offset = range ? range->offset : 0, length = range ? range->length : size;
        const bool split = range && !on_grid(offset);
        if (split) ++off_grid;
        bool dies = die_at > offset && die_at < offset + length;
        uint64_t stop = dies ? die_at : offset + length;
        if (split && offset < grid[1].offset && thief_dies.exchange(false)) { dies = true; stop = offset + 1000; }
        const bool waits = hold && offset == 0;
        std::ofstream output(partial, std::ios::binary | (append ? std::ios::app : std::ios::trunc));
        std::string bytes(65536, '\0');
        uint64_t at = offset;
        while (at < stop) {
            const size_t n = size_t(std::min<uint64_t>(bytes.size(), stop - at));
            for (size_t i = 0; i < n; ++i) bytes[i] = byte(at + i);
            const size_t taken = claimed(cut, n);
            output.write(bytes.data(), std::streamsize(taken)); output.flush();
            written += taken; if (received) *received += taken;
            at += taken;
            if (taken < n) break;
            if (waits && at == offset + n) {
                require(cut != nullptr, "a ranged transfer had no cut");
                for (unsigned tick = 0; tick < 20000; ++tick) {
                    { std::lock_guard<std::mutex> lock(cut->mutex); if (cut->end < offset + length) break; }
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            }
        }
        output.close();
        if (dies) throw hub::TransportError("dropped connection fixture", 403, 22);
        return {range ? 206 : 200, at - offset};
    };
    std::vector<std::string> lines;
    bool finished = false;
    uint64_t done = 0, resumed = 0;
    auto progress = [&](const std::string& line, const hub::PullStatus* s) {
        lines.push_back(line);
        if (s && s->finished) { finished = true; done = s->done; resumed = s->resumed; }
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
    write(folder / "record", digest + " 1\n");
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

    // A slow range is split: an idle stream takes the rest of it from an offset off the grid, and the bytes are written once and exact.
    std::filesystem::remove(downloaded);
    options.parallel = 4; hold = true; written = 0; off_grid = 0;
    hub::pull_detail::pull(options, {}, fetch);
    require(off_grid > 0, "an idle stream did not split the slow range");
    require(written == size && hub::pull_detail::verified(downloaded, file), "a split range was written more than once or wrong");

    // A split piece survives a failed run as <start>.part, and the rerun writes exactly the rest.
    std::filesystem::remove(downloaded);
    written = 0; thief_dies = true;
    rejects([&] { hub::pull_detail::pull(options, {}, fetch); });
    hold = false;
    const uint64_t before_split = written;
    bool kept = false;
    for (const auto& entry : std::filesystem::directory_iterator(folder)) {
        const auto stem = entry.path().stem().string();
        kept |= entry.path().extension() == ".part" && !on_grid(std::stoull(stem));
    }
    require(kept, "a failed run did not keep its split piece");
    written = 0;
    hub::pull_detail::pull(options, {}, fetch);
    require(before_split + written == size && hub::pull_detail::verified(downloaded, file) && !std::filesystem::exists(folder),
            "a rerun after a split did not write exactly the rest");

    // A run removes the temporary folders of runs that ended without removing them, and leaves a live run's.
    const auto cache = std::filesystem::canonical(options.cache);
    hub::pull_detail::Temporary live(cache);
    std::filesystem::create_directories(cache / ".pull-1-2");
    write(cache / ".pull-1-2" / "metadata.json", "{}");
    std::filesystem::create_directories(cache / ".pull-3-4");
    write(cache / ".pull-3-4" / "lock", "");
    write(cache / ".pull-3-4" / "metadata.json", "{}");
    hub::pull_detail::pull(options, {}, fetch);
    require(!std::filesystem::exists(cache / ".pull-1-2") && !std::filesystem::exists(cache / ".pull-3-4"), "a stale temporary folder was kept");
    require(std::filesystem::exists(live.path / "lock"), "a live run's temporary folder was removed");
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
                         uint64_t limit, std::optional<hub::ByteRange> range, bool append, std::atomic<uint64_t>* received,
                         hub::Cut* cut) -> hub::Response {
            require(token == options.token, "credential not passed to transport");
            if (url.find("/api/models/") != std::string::npos) {
                ++metadata_requests;
                require(url.find("/revision/main?blobs=true") != std::string::npos, "revision metadata URL");
                write(partial, metadata); return {200, uint64_t(metadata.size())};
            }
            require(url == "https://huggingface.co/test/model/resolve/" + revision + "/model-Q8_0.gguf", "mutable download URL");
            const unsigned request = requests++;
            if (retry && request == 0) {
                require(range && range->offset == 0 && !append, "serial retry fixture expects the first chunk");
                std::string head(16, '\0');
                for (size_t i = 0; i < head.size(); ++i) head[i] = char(i % 251);
                write(partial, head);
                if (received) *received += head.size();
                throw hub::TransportError("retry fixture", 429, 22);
            }
            if (retry && request == 1) require(range && range->offset == 16 && append, "serial retry did not resume at offset 16");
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
            std::ofstream output(partial, std::ios::binary | (append ? std::ios::app : std::ios::trunc));
            output.exceptions(std::ios::badbit | std::ios::failbit);
            const uint64_t offset = range ? range->offset : 0;
            const uint64_t length = (range ? range->length : size) - (truncate ? 1 : 0);
            std::vector<char> buffer(65536);
            uint64_t pos = 0;
            while (pos < length) {
                const size_t count = size_t(std::min<uint64_t>(buffer.size(), length - pos));
                for (size_t i = 0; i < count; ++i) buffer[i] = char((offset + pos + i + (corrupt ? 1 : 0)) % 251);
                const size_t taken = claimed(cut, count);
                output.write(buffer.data(), std::streamsize(taken)); pos += taken;
                if (received) *received += taken;
                if (taken < count) break;
            }
            return {range ? 206 : 200, pos};
        };
        std::vector<std::string> events;
        auto progress = [&](const std::string& event, const hub::PullStatus* status) { if (!status) events.push_back(event); };
        gather = true;
        const auto downloaded = hub::pull_detail::pull(options, progress, fetch);
        gather = false;
        require(peak == 4 && requests >= 4 && active == 0, "four streams did not overlap or join");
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
        require(requests >= 4 && hub::pull_detail::verified(downloaded, file), "corrupt cache was not repaired");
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
        require(requests == 5 && peak == 1 && hub::pull_detail::verified(downloaded, file), "serial retry did not resume its chunk exactly");
        for (const auto& entry : std::filesystem::directory_iterator(options.cache))
            require(entry.path().filename().string().find(".pull-") != 0, "temporary state leaked");
        const auto git_file = fixture.path / "git.bin";
        write(git_file, "abc");
        require(hub::pull_detail::verified(git_file, {"git.bin",3,"f2ba8f84ab5c1bce84a7b441cb1959cfc7093b7f",false}), "Git blob identity");
        options.parallel = hub::max_parallel_streams + 1;
        rejects([&] { hub::pull_detail::pull(options, {}, fetch); });
        unsigned refused_requests = 0;
        auto long_wait = [&](const std::string&, const std::string&, const std::filesystem::path&,
                             uint64_t, std::optional<hub::ByteRange>, bool, std::atomic<uint64_t>*, hub::Cut*) -> hub::Response {
            ++refused_requests;
            throw hub::TransportError("long wait fixture", 429, 22, 61);
        };
        rejects([&] { hub::pull_detail::request(long_wait, "https://example.test/model", "", git_file, 3); });
        require(refused_requests == 1, "retried before long server delay");
        // A connect or TLS failure after the Hub's redirect (curl exit 7 or 35 with the 302 status) is transient: the next attempt fetches the file.
        for (const int code : {7, 35}) {
            unsigned connect_requests = 0;
            auto connect_once = [&](const std::string&, const std::string&, const std::filesystem::path& destination,
                                    uint64_t, std::optional<hub::ByteRange>, bool, std::atomic<uint64_t>*, hub::Cut*) -> hub::Response {
                if (connect_requests++ == 0) throw hub::TransportError("connect after redirect fixture", 302, code);
                write(destination, "abc");
                return {200, 3};
            };
            hub::pull_detail::request(connect_once, "https://example.test/model", "", git_file, 3);
            require(connect_requests == 2, "a connect failure after a redirect was not retried");
        }
        directory_pull(fixture.path);
        resume_pull(fixture.path);
        printer_lines();
        std::cout << "hub: four overlapping ranges, exact assembly, cache repair, failure cleanup, serial retry, Git digest, a safetensors directory, a resumed pull and the progress printer pass\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
