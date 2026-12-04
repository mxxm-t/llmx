#pragma once
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <deque>
#include <functional>
#include <future>
#include <map>
#include <ostream>
#include <random>
#include <thread>
#include "core/sha.hpp"
#include "hub/manifest.hpp"
#include "hub/transport.hpp"
#ifndef _WIN32
#include <sys/file.h>
#include <sys/stat.h>
#endif

namespace hub {

// The most byte-range streams one file is downloaded over, the top of --parallel's range, which the CLI reads and pull checks.
constexpr unsigned max_parallel_streams = 16;

// The cache root inside the home directory, where pull keeps its files when PullOptions::cache is empty, which the CLI's help prints as --cache-dir's default.
constexpr const char* cache_in_home = ".cache/llmx";

struct PullOptions {
    std::string repo, quant, revision = "main", filename, token;
    std::filesystem::path cache;
    unsigned parallel = 4;   // from 1 to max_parallel_streams
};
// A file's download counts: bytes done of total, the part of them present from an earlier run, streams busy of those started, and seconds since it started.
struct PullStatus {
    std::string file;
    uint64_t done = 0, total = 0, resumed = 0;
    unsigned active = 0, streams = 0;
    double seconds = 0;
    bool finished = false;
};
// Pull reports a line, or with a status a file's counts, about once a second while it downloads and once when it is published.
using PullProgress = std::function<void(const std::string& line, const PullStatus* status)>;

// Bytes in the unit of the total they count toward: GB from one GB, MB below.
inline std::string size_text(uint64_t value, uint64_t total) {
    char text[32];
    if (total >= 1000000000) std::snprintf(text, sizeof(text), "%.2f GB", double(value) / 1e9);
    else std::snprintf(text, sizeof(text), "%.1f MB", double(value) / 1e6);
    return text;
}
inline std::string rate_text(double per_second) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.1f MB/s", per_second / 1e6);
    return text;
}
inline std::string clock_text(double seconds) {
    const uint64_t s = uint64_t(seconds + 0.5);
    char text[32];
    if (s >= 3600) std::snprintf(text, sizeof(text), "%llu:%02llu:%02llu", (unsigned long long)(s / 3600), (unsigned long long)(s / 60 % 60), (unsigned long long)(s % 60));
    else std::snprintf(text, sizeof(text), "%llu:%02llu", (unsigned long long)(s / 60), (unsigned long long)(s % 60));
    return text;
}
// Prints pull's progress: a file's counts as one status line, rewritten in place about once a second on a terminal and printed plainly every 10 seconds elsewhere.
class PullPrinter {
public:
    PullPrinter(std::ostream& out, bool terminal) : out_(out), terminal_(terminal) {}
    void operator()(const std::string& line, const PullStatus* status) {
        if (!status) { clear(); out_ << line << '\n' << std::flush; return; }
        if (status->file != file_ || status->done < (window_.empty() ? 0 : window_.back().second)) {
            file_ = status->file; window_.clear(); printed_ = 0;
        }
        window_.emplace_back(status->seconds, status->done);
        while (window_.size() > 2 && window_.front().first < status->seconds - speed_window) window_.pop_front();
        if (status->finished) {
            const double fetched = double(status->done - status->resumed), seconds = std::max(status->seconds, 1e-3);
            std::string text = "Downloaded " + status->file + ": " + size_text(status->done, status->total) + " in " + clock_text(status->seconds) +
                               ", " + rate_text(fetched / seconds) + " average";
            if (status->resumed) text += ", " + size_text(status->resumed, status->total) + " resumed";
            clear(); out_ << text << '\n' << std::flush;
            return;
        }
        if (!terminal_ && status->seconds < printed_ + plain_interval) return;
        printed_ = status->seconds;
        const double span = window_.back().first - window_.front().first;
        const double speed = span > 0 ? double(window_.back().second - window_.front().second) / span : 0;
        char percent[16];
        std::snprintf(percent, sizeof(percent), "%.1f%%", status->total ? 100.0 * double(status->done) / double(status->total) : 100.0);
        std::string text = status->file + " " + size_text(status->done, status->total) + " of " + size_text(status->total, status->total) + " (" + percent + "), " +
                           rate_text(speed) + ", ETA " + (speed > 0 ? clock_text(double(status->total - status->done) / speed) : std::string("--")) + ", " +
                           std::to_string(status->active) + " of " + std::to_string(status->streams) + " streams";
        if (status->resumed) text += ", " + size_text(status->resumed, status->total) + " resumed";
        if (!terminal_) { out_ << text << '\n' << std::flush; return; }
        out_ << '\r' << text;
        if (text.size() < shown_) out_ << std::string(shown_ - text.size(), ' ');
        out_ << std::flush;
        shown_ = text.size();
    }
private:
    static constexpr double speed_window = 5, plain_interval = 10;
    void clear() {
        if (shown_) out_ << '\r' << std::string(shown_, ' ') << '\r';
        shown_ = 0;
    }
    std::ostream& out_;
    bool terminal_;
    std::string file_;
    std::deque<std::pair<double, uint64_t>> window_;
    double printed_ = 0;
    size_t shown_ = 0;
};

// The home directory's llmx cache, under which pull keeps models and the server its disk cache; without a home directory the error names `flag`, which sets the path instead.
inline std::filesystem::path default_cache(const std::string& flag) {
#ifdef _WIN32
    const DWORD count = GetEnvironmentVariableW(L"USERPROFILE", nullptr, 0);
    if (count) {
        std::wstring home(count, L'\0');
        const DWORD copied = GetEnvironmentVariableW(L"USERPROFILE", home.data(), count);
        if (copied && copied < count) {
            home.resize(copied);
            return (std::filesystem::path(home) / cache_in_home).make_preferred();
        }
    }
#else
    const char* home = std::getenv("HOME");
    if (home && *home) return std::filesystem::path(home) / cache_in_home;
#endif
    throw std::runtime_error("home directory unavailable; use " + flag);
}

namespace pull_detail {

constexpr unsigned max_retry_after_seconds = 60;
constexpr uint64_t max_metadata_bytes = 16 * 1024 * 1024;

// A run's folder <cache>/.pull-<random>, whose first file is a lock the run holds while it lives; it removes the folders of runs that ended without removing theirs.
class Temporary {
public:
    std::filesystem::path path;
    explicit Temporary(const std::filesystem::path& root) {
        std::random_device random;
        for (unsigned attempt = 0; attempt < 20 && path.empty(); ++attempt) {
            auto candidate = root / (".pull-" + std::to_string(random()) + "-" + std::to_string(random()));
            if (!std::filesystem::create_directory(candidate)) continue;
            // A sweep may remove the folder before its lock exists, and then the lock cannot be made.
            if (hold(candidate / "lock")) path = std::move(candidate);
            else { std::error_code ec; std::filesystem::remove(candidate, ec); }
        }
        if (path.empty()) throw std::runtime_error("pull: cannot create temporary cache directory");
        sweep(root);
    }
    Temporary(const Temporary&) = delete;
    Temporary& operator=(const Temporary&) = delete;
    ~Temporary() {
        release();
        std::error_code ec;
        if (!path.empty()) std::filesystem::remove_all(path, ec);
    }
private:
    enum class Lock { held, missing, free };
#ifdef _WIN32
    HANDLE lock = INVALID_HANDLE_VALUE;
    // Opened without delete sharing, so another run's DeleteFileW fails while this one lives.
    bool hold(const std::filesystem::path& file) {
        lock = CreateFileW(file.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
        return lock != INVALID_HANDLE_VALUE;
    }
    void release() { if (lock != INVALID_HANDLE_VALUE) CloseHandle(lock); lock = INVALID_HANDLE_VALUE; }
    // Removes a folder whose lock no run holds; deleting the lock succeeds only then.
    static Lock clear(const std::filesystem::path& folder) {
        if (!DeleteFileW((folder / "lock").c_str())) {
            const DWORD error = GetLastError();
            return error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND ? Lock::missing : Lock::held;
        }
        std::error_code ec;
        std::filesystem::remove_all(folder, ec);
        return Lock::free;
    }
#else
    int lock = -1;
    // A sweep may have removed the lock between its creation and the flock, which leaves it with no links.
    bool hold(const std::filesystem::path& file) {
        lock = open(file.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0600);
        struct stat state;
        if (lock >= 0 && (flock(lock, LOCK_EX | LOCK_NB) != 0 || fstat(lock, &state) != 0 || state.st_nlink == 0)) release();
        return lock >= 0;
    }
    void release() { if (lock >= 0) close(lock); lock = -1; }
    // Removes a folder whose lock no run holds, keeping the lock until the folder is gone.
    static Lock clear(const std::filesystem::path& folder) {
        const int descriptor = open((folder / "lock").c_str(), O_RDONLY | O_CLOEXEC);
        if (descriptor < 0) return errno == ENOENT ? Lock::missing : Lock::held;
        const bool free = flock(descriptor, LOCK_EX | LOCK_NB) == 0;
        std::error_code ec;
        if (free) std::filesystem::remove_all(folder, ec);
        close(descriptor);
        return free ? Lock::free : Lock::held;
    }
#endif
    // A folder without a lock is removed only while empty, as a starting run's is; one with files and still no lock never had a live run.
    void sweep(const std::filesystem::path& root) const {
        std::error_code ec;
        std::vector<std::filesystem::path> others;
        for (std::filesystem::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
            std::error_code status_error;
            if (it->path().filename().string().rfind(".pull-", 0) == 0 && it->path() != path &&
                std::filesystem::is_directory(it->symlink_status(status_error)))
                others.push_back(it->path());
        }
        for (const auto& folder : others)
            if (clear(folder) == Lock::missing && !std::filesystem::remove(folder, ec) && clear(folder) == Lock::missing)
                std::filesystem::remove_all(folder, ec);
    }
};

inline std::string read_metadata(const std::filesystem::path& path) {
    const auto size = std::filesystem::file_size(path);
    if (size > max_metadata_bytes)
        throw std::runtime_error("pull: Hub metadata exceeds " + std::to_string(max_metadata_bytes / (1024 * 1024)) + " MiB");
    std::ifstream input(path, std::ios::binary);
    input.exceptions(std::ios::badbit | std::ios::failbit);
    std::string text(size_t(size), '\0');
    if (size) input.read(&text[0], std::streamsize(size));
    return text;
}

inline core::Sha file_hasher(const File& file) {
    core::Sha hash(file.lfs);
    if (!file.lfs) {
        const std::string header = "blob " + std::to_string(file.size) + '\0';
        hash.update(header.data(), header.size());
    }
    return hash;
}

inline void consume(std::istream& input, uint64_t bytes, core::Sha& hash, std::ostream* output = nullptr) {
    std::vector<char> buffer(1024 * 1024);
    while (bytes) {
        const size_t count = size_t(std::min<uint64_t>(bytes, buffer.size()));
        input.read(buffer.data(), std::streamsize(count));
        if (!input) throw std::runtime_error("pull: truncated file during verification");
        hash.update(buffer.data(), count);
        if (output) output->write(buffer.data(), std::streamsize(count));
        bytes -= count;
    }
    if (input.peek() != std::char_traits<char>::eof() || input.bad())
        throw std::runtime_error("pull: file extent changed during verification");
}

inline bool verified(const std::filesystem::path& path, const File& file) {
    if (std::filesystem::is_symlink(std::filesystem::symlink_status(path)))
        throw std::runtime_error("pull: cache file must not be a symlink");
    if (!std::filesystem::exists(path)) return false;
    if (!std::filesystem::is_regular_file(path)) throw std::runtime_error("pull: cache entry is not a file");
    if (std::filesystem::file_size(path) != file.size) return false;
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("pull: cannot read cached file");
    auto hash = file_hasher(file);
    consume(input, file.size, hash);
    return hash.hex() == file.digest;
}

inline std::filesystem::path cache_path(const std::filesystem::path& root,
                                      const std::string& relative) {
    validate_path(relative);
    std::filesystem::path result = root;
    const auto path = std::filesystem::u8path(relative);
    for (const auto& component : path.parent_path()) {
        result /= component;
        if (std::filesystem::is_symlink(std::filesystem::symlink_status(result)))
            throw std::runtime_error("pull: cache directory must not be a symlink");
        std::filesystem::create_directory(result);
        if (!std::filesystem::is_directory(result)) throw std::runtime_error("pull: invalid cache directory");
    }
    return result / path.filename();
}

inline void publish(const std::filesystem::path& partial, const std::filesystem::path& destination) {
#ifdef _WIN32
    if (!MoveFileExW(partial.c_str(), destination.c_str(), MOVEFILE_REPLACE_EXISTING))
        throw std::runtime_error("pull: cannot publish verified cache file");
#else
    std::filesystem::rename(partial, destination);
#endif
}

inline bool transient(const TransportError& error) {
    return error.status == 408 || error.status == 429 || error.status == 500 ||
           error.status == 502 || error.status == 503 || error.status == 504 ||
           (!error.status && (error.curl_code == 5 || error.curl_code == 6 || error.curl_code == 7)) ||
           error.curl_code == 18 || error.curl_code == 28 || error.curl_code == 52 ||
           error.curl_code == 55 || error.curl_code == 56 || error.curl_code == 92;
}

// Runs one transfer, retrying transient failures with backoff up to five attempts.
template<class Attempt>
inline void retrying(const Attempt& attempt) {
    for (unsigned tries = 0; ; ++tries) {
        try { attempt(); return; }
        catch (const TransportError& error) {
            if (tries == 4 || !transient(error)) throw;
            if (error.retry_after_seconds > max_retry_after_seconds)
                throw TransportError("server requests a wait longer than " + std::to_string(max_retry_after_seconds) +
                                     " seconds; retry the pull later", error.status, error.curl_code);
            const unsigned seconds = std::max(1u << tries, error.retry_after_seconds);
            std::this_thread::sleep_for(std::chrono::seconds(seconds));
        }
    }
}

// Fetches a whole file, each attempt from its first byte; `received` counts only the attempt that succeeds.
template<class Fetch>
inline void request(Fetch& fetch, const std::string& url, const std::string& token,
                    const std::filesystem::path& destination, uint64_t limit,
                    std::atomic<uint64_t>* received = nullptr) {
    retrying([&] {
        const uint64_t before = received ? received->load() : 0;
        try { fetch(url, token, destination, limit, std::nullopt, false, received, nullptr); }
        catch (...) { if (received) received->store(before); throw; }
    });
}

// Files of at least this size download in byte ranges over several streams and resume after a failure; smaller ones take one plain request.
constexpr uint64_t min_chunk = 8 * 1024 * 1024;
// The largest range a stream takes from the queue; once the queue is empty an idle stream takes half of the range with the most left.
constexpr uint64_t max_chunk = 64 * 1024 * 1024;
// The least a range must have left for an idle stream to split it.
constexpr uint64_t min_split = 2 * 1024 * 1024;

// A file's chunks: one per max_chunk, or up to max_parallel_streams of at least min_chunk where that is more, so the grid follows the size alone.
inline std::vector<ByteRange> chunk_grid(uint64_t size) {
    const uint64_t count = std::max<uint64_t>((size + max_chunk - 1) / max_chunk,
                                              std::min<uint64_t>(max_parallel_streams, size / min_chunk));
    std::vector<ByteRange> grid;
    const uint64_t width = size / count, remainder = size % count;
    for (uint64_t i = 0, offset = 0; i < count; ++i) {
        const uint64_t length = width + (i < remainder ? 1 : 0);
        grid.push_back({offset, length, size}); offset += length;
    }
    return grid;
}

// The resume folder of a file, <cache>/.partial/<digest>, kept across failed runs, holding a record of the digest and size it belongs to and pieces <start>.part; a folder recorded for anything else goes.
inline std::filesystem::path resume_folder(const std::filesystem::path& root, const File& file) {
    if (!hex_digest(file.digest, file.lfs ? 64 : 40)) throw std::runtime_error("pull: invalid file digest");
    const auto parent = root / ".partial", folder = parent / file.digest;
    for (const auto& path : {parent, folder})
        if (std::filesystem::is_symlink(std::filesystem::symlink_status(path))) throw std::runtime_error("pull: cache directory must not be a symlink");
    const std::string record = file.digest + " " + std::to_string(file.size) + "\n";
    const auto record_path = folder / "record";
    if (std::filesystem::exists(folder) && (!std::filesystem::is_regular_file(record_path) || read_metadata(record_path) != record))
        std::filesystem::remove_all(folder);
    if (std::filesystem::create_directories(folder)) {
        std::ofstream output(record_path, std::ios::binary | std::ios::trunc);
        output.exceptions(std::ios::badbit | std::ios::failbit);
        output << record;
    }
    return folder;
}

// Removes a file's resume folder, and the .partial folder once it is empty.
inline void forget(const std::filesystem::path& folder) {
    std::error_code ec;
    std::filesystem::remove_all(folder, ec);
    std::filesystem::remove(folder.parent_path(), ec);
}

inline std::filesystem::path piece_path(const std::filesystem::path& folder, uint64_t start) {
    return folder / (std::to_string(start) + ".part");
}

// A resume folder's pieces, start to bytes held: a name that is no piece goes, and a piece reaching past the next one's start or the file's end is cut back there, which also undoes a join stopped part-way.
inline std::map<uint64_t, uint64_t> pieces(const std::filesystem::path& folder, uint64_t size) {
    std::map<uint64_t, uint64_t> found;
    std::vector<std::filesystem::path> stray;
    for (const auto& entry : std::filesystem::directory_iterator(folder)) {
        const auto name = entry.path().filename().string();
        if (name == "record") continue;
        const auto stem = entry.path().stem().string();
        const bool canonical = entry.path().extension() == ".part" && !stem.empty() && stem.size() <= 19 &&
                               stem.find_first_not_of("0123456789") == std::string::npos && (stem == "0" || stem[0] != '0');
        if (canonical && std::filesystem::is_regular_file(entry.symlink_status()) && std::stoull(stem) < size)
            found[std::stoull(stem)] = uint64_t(entry.file_size());
        else stray.push_back(entry.path());
    }
    for (const auto& path : stray) std::filesystem::remove_all(path);
    for (auto it = found.begin(); it != found.end(); ++it) {
        const auto next = std::next(it);
        const uint64_t limit = (next == found.end() ? size : next->first) - it->first;
        if (it->second > limit) std::filesystem::resize_file(piece_path(folder, it->first), it->second = limit);
    }
    return found;
}

// A range a stream fills in the piece file at `start`, from the cut's position to its end, which an idle stream may lower to take the rest.
struct Piece {
    uint64_t start = 0;
    Cut cut;
    bool done = false;
};

template<class Fetch>
inline void acquire(Fetch& fetch, const PullOptions& options, const Manifest& manifest,
                    const File& file, const std::filesystem::path& temporary, const std::filesystem::path& root,
                    const std::filesystem::path& destination, const PullProgress& progress) {
    if (progress) progress("Checking " + file.name, nullptr);
    if (verified(destination, file)) {
        if (progress) progress("Cached " + file.name, nullptr);
        return;
    }
    const std::string url = "https://huggingface.co/" + options.repo + "/resolve/" +
                            manifest.revision + "/" + url_encode(file.name, true);
    const auto started = std::chrono::steady_clock::now();
    std::atomic<uint64_t> received{0};
    std::atomic<unsigned> active{0};
    PullStatus status{file.name, 0, file.size};
    auto report = [&](bool finished) {
        if (!progress) return;
        status.done = status.resumed + received.load();
        status.active = active.load();
        status.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        status.finished = finished;
        progress("", &status);
    };
    if (file.size < min_chunk) {
        if (progress) progress("Downloading " + file.name, nullptr);
        const auto whole = temporary / "verified.part";
        status.streams = 1;
        request(fetch, url, options.token, whole, file.size, &received);
        if (!verified(whole, file)) throw std::runtime_error("pull: downloaded file size or digest mismatch");
        publish(whole, destination);
        report(true);
        if (progress) progress("Ready " + file.name, nullptr);
        return;
    }
    const auto folder = resume_folder(root, file);
    // The work: each gap between pieces cut on the chunk grid, a gap's first range extending the piece that ends where it starts.
    std::vector<uint64_t> bounds;
    for (const auto& chunk : chunk_grid(file.size)) bounds.push_back(chunk.offset);
    bounds.push_back(file.size);
    std::vector<std::unique_ptr<Piece>> plan;
    auto fill = [&](uint64_t from, uint64_t to, std::optional<uint64_t> extend) {
        for (uint64_t at = from; at < to;) {
            const uint64_t next = std::min(to, *std::upper_bound(bounds.begin(), bounds.end(), at));
            plan.push_back(std::make_unique<Piece>());
            plan.back()->start = at == from && extend ? *extend : at;
            plan.back()->cut.position = at;
            plan.back()->cut.end = next;
            at = next;
        }
    };
    uint64_t covered = 0;
    std::optional<uint64_t> last;
    for (const auto& [start, bytes] : pieces(folder, file.size)) {
        status.resumed += bytes;
        if (start > covered) fill(covered, start, last);
        last = start;
        covered = start + bytes;
    }
    if (covered < file.size) fill(covered, file.size, last);
    // Streams beyond the queue's ranges start by splitting them, up to one per MiB missing.
    const uint64_t missing = file.size - status.resumed;
    status.streams = unsigned(std::min<uint64_t>(options.parallel, std::max<uint64_t>(plan.size(), missing / (1024 * 1024))));
    if (progress) {
        if (status.resumed) {
            progress("Resuming " + file.name + ": " + size_text(status.resumed, file.size) + " of " + size_text(file.size, file.size) +
                     " present, " + std::to_string(status.streams) + " streams", nullptr);
        } else progress("Downloading " + file.name + " (" + std::to_string(status.streams) + " streams)", nullptr);
    }
    // Streams take ranges from the queue, then halves of the range with the most left, so no stream idles while one has 2 MiB to go; after a failure none takes another.
    // The plan mutex is taken before a cut's; the first `queued` pieces are the queue.
    std::mutex plan_mutex;
    const size_t queued = plan.size();
    size_t next = 0;
    bool stopped = false;
    auto take = [&]() -> Piece* {
        std::lock_guard<std::mutex> lock(plan_mutex);
        if (stopped) return nullptr;
        if (next < queued) return plan[next++].get();
        // A range that shrinks below min_split before it is locked again sends the scan round once more.
        for (;;) {
            Piece* victim = nullptr;
            uint64_t most = 0;
            for (const auto& piece : plan) {
                if (piece->done) continue;
                std::lock_guard<std::mutex> cut(piece->cut.mutex);
                if (piece->cut.end - piece->cut.position > most) { most = piece->cut.end - piece->cut.position; victim = piece.get(); }
            }
            if (most < min_split) return nullptr;
            std::lock_guard<std::mutex> cut(victim->cut.mutex);
            const uint64_t left = victim->cut.end - victim->cut.position;
            if (left < min_split) continue;
            plan.push_back(std::make_unique<Piece>());
            Piece* piece = plan.back().get();
            piece->start = piece->cut.position = victim->cut.position + left / 2;
            piece->cut.end = victim->cut.end;
            victim->cut.end = piece->start;
            return piece;
        }
    };
    auto have = [&](const Piece& piece) {
        std::error_code ec;
        const auto size = std::filesystem::file_size(piece_path(folder, piece.start), ec);
        return ec ? uint64_t(0) : uint64_t(size);
    };
    std::vector<std::future<void>> tasks;
    for (unsigned s = 0; s < status.streams; ++s) {
        tasks.push_back(std::async(std::launch::async, [&] {
            try {
                while (Piece* piece = take()) {
                    struct Busy { std::atomic<unsigned>& n; explicit Busy(std::atomic<unsigned>& c) : n(c) { ++n; } ~Busy() { --n; } } busy(active);
                    retrying([&] {
                        const uint64_t held = have(*piece);
                        std::optional<ByteRange> rest;
                        {
                            std::lock_guard<std::mutex> cut(piece->cut.mutex);
                            if (held > piece->cut.end - piece->start) throw std::runtime_error("pull: resume piece is longer than its range");
                            piece->cut.position = piece->start + held;
                            if (piece->cut.position < piece->cut.end)
                                rest = ByteRange{piece->cut.position, piece->cut.end - piece->cut.position, file.size};
                        }
                        if (rest) fetch(url, options.token, piece_path(folder, piece->start), rest->length, rest, held > 0, &received, &piece->cut);
                    });
                    std::lock_guard<std::mutex> lock(plan_mutex);
                    std::lock_guard<std::mutex> cut(piece->cut.mutex);
                    if (have(*piece) != piece->cut.end - piece->start) throw std::runtime_error("pull: incomplete byte range");
                    piece->done = true;
                }
            } catch (...) {
                std::lock_guard<std::mutex> lock(plan_mutex);
                stopped = true;
                throw;
            }
        }));
    }
    std::exception_ptr failure;
    for (auto& task : tasks) {
        while (task.wait_for(std::chrono::seconds(1)) != std::future_status::ready) report(false);
        try { task.get(); } catch (...) { if (!failure) failure = std::current_exception(); }
    }
    if (failure) std::rethrow_exception(failure);
    if (progress) progress("Verifying " + file.name, nullptr);
    // The pieces must tile the file; the rest are appended to 0.part, each removed once it is in.
    const auto held = pieces(folder, file.size);
    uint64_t tiled = 0;
    for (const auto& [start, bytes] : held) if (start == tiled) tiled += bytes;
    if (tiled != file.size) throw std::runtime_error("pull: incomplete byte range");
    const auto joined = piece_path(folder, 0);
    auto hash = file_hasher(file);
    {
        std::ifstream input(joined, std::ios::binary);
        consume(input, held.begin()->second, hash);
    }
    {
        std::ofstream output(joined, std::ios::binary | std::ios::app);
        output.exceptions(std::ios::badbit | std::ios::failbit);
        for (auto it = std::next(held.begin()); it != held.end(); ++it) {
            std::ifstream input(piece_path(folder, it->first), std::ios::binary);
            consume(input, it->second, hash, &output);
            input.close();
            output.flush();
            std::filesystem::remove(piece_path(folder, it->first));
        }
    }
    if (hash.hex() != file.digest) {
        forget(folder);
        throw std::runtime_error("pull: " + file.name + " failed its digest after download; its partial download was discarded, run the pull again");
    }
    publish(joined, destination);
    forget(folder);
    report(true);
    if (progress) progress("Ready " + file.name, nullptr);
}

template<class Fetch>
inline std::filesystem::path pull(PullOptions options, const PullProgress& progress, Fetch fetch) {
    validate_repo(options.repo);
    // Without a quant the repository is a safetensors model directory (select_directory).
    const bool directory = options.quant.empty();
    if (!directory) validate_quant(options.quant);
    if (directory && !options.filename.empty()) throw std::runtime_error("pull: --file chooses among a quant's GGUF files; give owner/repo:quant");
    if (!options.filename.empty()) validate_path(options.filename);
    if (options.revision.empty() || options.revision.size() > 256)
        throw std::runtime_error("pull: invalid revision");
    transport_detail::clean_text(options.revision);
    if (options.parallel < 1 || options.parallel > max_parallel_streams)
        throw std::runtime_error("pull: --parallel must be between 1 and " + std::to_string(max_parallel_streams));
    if (options.cache.empty()) options.cache = default_cache("--cache-dir");
    std::filesystem::create_directories(options.cache);
    const auto root = std::filesystem::canonical(options.cache);
    Temporary temporary(root);
    if (progress) progress("Resolving " + options.repo + " at " + options.revision, nullptr);
    const std::string url = "https://huggingface.co/api/models/" + options.repo + "/revision/" +
                            url_encode(options.revision) + "?blobs=true";
    const auto metadata = temporary.path / "metadata.json";
    request(fetch, url, options.token, metadata, max_metadata_bytes);
    const Manifest manifest = directory ? select_directory(read_metadata(metadata)) : select(read_metadata(metadata), options.quant, options.filename);
    if (hex_digest(options.revision, 40) && manifest.revision != options.revision)
        throw std::runtime_error("pull: Hub returned a different revision");
    if (progress) progress("Resolved commit " + manifest.revision, nullptr);
    std::string repo_directory = "models--" + options.repo;
    repo_directory.replace(repo_directory.find('/'), 1, "--");
    std::filesystem::path first;
    for (const auto& file : manifest.files) {
        const auto destination = cache_path(root, repo_directory + "/snapshots/" + manifest.revision + "/" + file.name);
        acquire(fetch, options, manifest, file, temporary.path, root, destination, progress);
        if (first.empty()) first = destination;
    }
    // A directory's files all sit at its root, so the snapshot holds them; a GGUF pull gives its file, the first of a shard set.
    return directory ? first.parent_path() : first;
}

} // namespace pull_detail

inline std::filesystem::path pull(const PullOptions& options, const PullProgress& progress = {}) {
    return pull_detail::pull(options, progress, download);
}

} // namespace hub
