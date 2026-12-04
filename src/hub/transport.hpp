#pragma once
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include "core/json.hpp"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#else
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;
#endif

namespace hub {

struct ByteRange { uint64_t offset, length, total; };
// A ranged transfer's end, which pull may move down while it runs, never below `position`, the first byte the transfer has not yet claimed.
struct Cut {
    std::mutex mutex;
    uint64_t position = 0, end = 0;
    // Claims up to `count` bytes below the end for the transfer to write, and gives how many.
    uint64_t claim(uint64_t count) {
        std::lock_guard<std::mutex> lock(mutex);
        const uint64_t taken = std::min(count, end > position ? end - position : 0);
        position += taken;
        return taken;
    }
};
struct Response { int status; uint64_t bytes; };
struct TransportError : std::runtime_error {
    int status, curl_code;
    unsigned retry_after_seconds;
    explicit TransportError(const std::string& message, int http = 0, int code = 0, unsigned retry = 0)
        : std::runtime_error("pull: " + message), status(http), curl_code(code), retry_after_seconds(retry) {}
};

namespace transport_detail {

inline std::string config_string(const std::string& value) {
    std::string out = "\"";
    for (char c : value) {
        if (c == '\\' || c == '"') out += '\\';
        if (c == '\n') out += "\\n";
        else out += c;
    }
    return out + '"';
}

inline void clean_text(const std::string& value) {
    for (unsigned char c : value)
        if (c < 32 || c == 127) throw TransportError("control character in request");
}

template<class S> inline bool secret_environment(const S& entry) {
    std::string name;
    for (auto c : entry) {
        if (c == '=') break;
        if (c >= 'a' && c <= 'z') c -= 'a' - 'A';
        if (c > 127) return false;
        name += char(c);
    }
    return name == "HF_TOKEN" || name == "HUGGING_FACE_HUB_TOKEN" ||
           name == "SSLKEYLOGFILE";
}

struct ProcessResult { int code; std::string error, output; uint64_t body = 0; bool stopped = false; };
struct FileClose { void operator()(FILE* file) const { if (file) std::fclose(file); } };
// Drains curl's status beside the body; declared before the child, whose destructor ends curl, so the join cannot wait on it.
struct Drain { std::thread thread; ~Drain() { if (thread.joinable()) thread.join(); } };
inline std::mutex launch_mutex;
constexpr size_t CONFIG_LIMIT = 4096;
constexpr size_t STDERR_LIMIT = 65536;

#ifdef _WIN32
struct Handle {
    HANDLE value = nullptr;
    Handle() = default;
    explicit Handle(HANDLE h) : value(h) {}
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
    ~Handle() { reset(); }
    void reset() {
        if (value && value != INVALID_HANDLE_VALUE) CloseHandle(value);
        value = nullptr;
    }
};
struct Child {
    Handle process;
    bool done = false;
    ~Child() {
        if (process.value && !done) {
            TerminateProcess(process.value, 1);
            WaitForSingleObject(process.value, INFINITE);
        }
    }
};

inline std::filesystem::path curl_path() {
    wchar_t path[MAX_PATH + 1];
    const UINT n = GetSystemDirectoryW(path, MAX_PATH + 1);
    if (!n || n > MAX_PATH) throw TransportError("cannot locate system curl.exe");
    return std::filesystem::path(path) / L"curl.exe";
}
#else
struct Fd {
    int value = -1;
    Fd() = default;
    Fd(const Fd&) = delete;
    Fd& operator=(const Fd&) = delete;
    ~Fd() { reset(); }
    void reset() { if (value >= 0) close(value); value = -1; }
};
struct Child {
    pid_t pid = -1;
    ~Child() {
        if (pid > 0) {
            kill(pid, SIGKILL);
            while (waitpid(pid, nullptr, 0) < 0 && errno == EINTR) {}
        }
    }
};
inline void cloexec(int fd) {
    if (fcntl(fd, F_SETFD, FD_CLOEXEC) < 0)
        throw TransportError("cannot protect curl file descriptors");
}
inline void above_stdio(Fd& fd) {
    if (fd.value >= 3) { cloexec(fd.value); return; }
    const int copy = fcntl(fd.value, F_DUPFD_CLOEXEC, 3);
    if (copy < 0) throw TransportError("cannot protect curl file descriptors");
    fd.reset(); fd.value = copy;
}
inline std::filesystem::path curl_path() { return "curl"; }
#endif

// The body arrives through a pipe and the parent writes it, appending where asked, so `received` counts bytes as they arrive.
// With a cut the parent writes only what it claims and, at the cut's end, closes the pipe, which ends curl with its status still written (`stopped`).
inline ProcessResult process(const std::filesystem::path& executable,
                             const std::string& config,
                             const std::filesystem::path* destination, bool version = false,
                             bool append = false, std::atomic<uint64_t>* received = nullptr, Cut* cut = nullptr) {
    if (config.size() > CONFIG_LIMIT) throw TransportError("curl request exceeds 4096 bytes");
    ProcessResult result{};
    result.error.reserve(STDERR_LIMIT + 4096);
    // Serialize descriptor creation through spawn; transfers themselves run in parallel.
    std::unique_lock<std::mutex> lock(launch_mutex);
#ifdef _WIN32
    FILE* opened = nullptr;
    if (destination) _wfopen_s(&opened, destination->c_str(), append ? L"ab" : L"wb");
    std::unique_ptr<FILE, FileClose> output(opened);
#else
    std::unique_ptr<FILE, FileClose> output(destination ?
        std::fopen(destination->c_str(), append ? "ab" : "wb") : nullptr);
#endif
    if (destination && !output) throw TransportError("cannot open partial download file");
    auto store = [&](const char* data, size_t count) {
        const size_t taken = cut ? size_t(cut->claim(count)) : count;
        if (std::fwrite(data, 1, taken, output.get()) != taken) throw TransportError("cannot write partial download file");
        result.body += taken;
        if (received) *received += taken;
        result.stopped = taken < count;
        return !result.stopped;
    };
    bool status_failed = false;
#ifdef _WIN32
    SECURITY_ATTRIBUTES security{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    Handle input_read, input_write, error_read, error_write, body_read, body_write;
    if (!CreatePipe(&input_read.value, &input_write.value, &security, 8192) ||
        !CreatePipe(&error_read.value, &error_write.value, &security, 8192) ||
        (output && !CreatePipe(&body_read.value, &body_write.value, &security, 1 << 20)) ||
        !SetHandleInformation(error_read.value, HANDLE_FLAG_INHERIT, 0) ||
        !SetHandleInformation(input_write.value, HANDLE_FLAG_INHERIT, 0) ||
        (output && !SetHandleInformation(body_read.value, HANDLE_FLAG_INHERIT, 0)))
        throw TransportError("cannot prepare curl pipes");
    DWORD written = 0;
    if (!WriteFile(input_write.value, config.data(), DWORD(config.size()), &written, nullptr) ||
        written != config.size()) throw TransportError("cannot prepare curl configuration");
    input_write.reset();
    std::wstring environment;
    wchar_t* inherited = GetEnvironmentStringsW();
    if (!inherited) throw TransportError("cannot read process environment");
    struct FreeEnvironment { wchar_t* p; ~FreeEnvironment() { FreeEnvironmentStringsW(p); } } env_guard{inherited};
    for (const wchar_t* p = inherited; *p; p += wcslen(p) + 1) {
        const std::wstring entry(p);
        if (!secret_environment(entry)) { environment += entry; environment += L'\0'; }
    }
    environment += L'\0';
    if (environment.size() == 1) environment += L'\0';
    SIZE_T bytes = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &bytes);
    std::vector<unsigned char> storage(bytes);
    auto* attributes = reinterpret_cast<PPROC_THREAD_ATTRIBUTE_LIST>(storage.data());
    if (!InitializeProcThreadAttributeList(attributes, 1, 0, &bytes))
        throw TransportError("cannot initialize curl handle inheritance");
    struct Attributes { PPROC_THREAD_ATTRIBUTE_LIST p; ~Attributes() { DeleteProcThreadAttributeList(p); } } attr_guard{attributes};
    HANDLE handles[]{input_read.value, error_write.value, body_write.value};
    if (!UpdateProcThreadAttribute(attributes, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                                   handles, (output ? 3 : 2) * sizeof(HANDLE), nullptr, nullptr))
        throw TransportError("cannot restrict curl handle inheritance");
    STARTUPINFOEXW start{};
    start.StartupInfo.cb = sizeof(start);
    start.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    start.StartupInfo.hStdInput = input_read.value;
    start.StartupInfo.hStdOutput = output ? body_write.value : error_write.value;
    start.StartupInfo.hStdError = error_write.value;
    start.lpAttributeList = attributes;
    std::wstring command = L"\"" + executable.wstring() +
        (version ? L"\" -q --version" : L"\" -q --config -");
    // Drains curl's status beside the body; declared before the child, whose destructor ends curl so the join cannot wait on it.
    Drain drain;
    Child child;
    PROCESS_INFORMATION info{};
    if (!CreateProcessW(executable.c_str(), command.data(), nullptr, nullptr, TRUE,
            CREATE_NO_WINDOW | CREATE_UNICODE_ENVIRONMENT | EXTENDED_STARTUPINFO_PRESENT,
            environment.data(), nullptr, &start.StartupInfo, &info))
        throw TransportError("cannot launch curl; install an up-to-date system curl");
    child.process.value = info.hProcess;
    Handle thread(info.hThread);
    input_read.reset(); error_write.reset(); body_write.reset();
    lock.unlock();
    // Reads a pipe into `sink` to its end or until the sink refuses more; false on a read error.
    auto drain_pipe = [](HANDLE pipe, char* buffer, size_t size, const auto& sink) {
        for (;;) {
            DWORD count = 0;
            if (!ReadFile(pipe, buffer, DWORD(size), &count, nullptr)) return GetLastError() == ERROR_BROKEN_PIPE;
            if (!count || !sink(buffer, size_t(count))) return true;
        }
    };
    drain.thread = std::thread([&] {
        char buffer[4096];
        status_failed = !drain_pipe(error_read.value, buffer, sizeof(buffer), [&](const char* data, size_t count) {
            result.error.append(data, count);
            if (result.error.size() > STDERR_LIMIT) result.error.erase(0, result.error.size() - STDERR_LIMIT);
            return true;
        });
    });
    if (output) {
        std::vector<char> buffer(1 << 20);
        if (!drain_pipe(body_read.value, buffer.data(), buffer.size(), store)) throw TransportError("cannot read curl body");
        body_read.reset();
    }
    drain.thread.join();
    if (status_failed) throw TransportError("cannot read curl status");
    DWORD code = 0;
    if (WaitForSingleObject(child.process.value, INFINITE) != WAIT_OBJECT_0 ||
        !GetExitCodeProcess(child.process.value, &code))
        throw TransportError("cannot wait for curl");
    child.done = true;
    result.code = code <= INT_MAX ? int(code) : -1;
#else
    Fd input_read, input_write, error_read, error_write, body_read, body_write;
    int ends[2];
    if (output) {
        if (pipe(ends) != 0) throw TransportError("cannot prepare curl body pipe");
        body_read.value = ends[0]; body_write.value = ends[1];
        above_stdio(body_read); above_stdio(body_write);
    }
    if (pipe(ends) != 0) throw TransportError("cannot prepare curl input pipe");
    input_read.value = ends[0]; input_write.value = ends[1];
    above_stdio(input_read); above_stdio(input_write);
    if (pipe(ends) != 0) throw TransportError("cannot prepare curl status pipe");
    error_read.value = ends[0]; error_write.value = ends[1];
    above_stdio(error_read); above_stdio(error_write);
    const int flags = fcntl(input_write.value, F_GETFL);
    if (flags < 0 || fcntl(input_write.value, F_SETFL, flags | O_NONBLOCK) < 0)
        throw TransportError("cannot prepare nonblocking curl configuration pipe");
    // Fill before spawn with our read end open. Nonblocking avoids a PIPE_BUF/capacity assumption.
    ssize_t written;
    do { written = write(input_write.value, config.data(), config.size()); }
    while (written < 0 && errno == EINTR);
    if (written < 0 || size_t(written) != config.size())
        throw TransportError("curl request exceeds available configuration pipe capacity");
    input_write.reset();
    std::vector<std::string> environment;
    for (char** p = environ; *p; ++p)
        if (!secret_environment(std::string(*p))) environment.emplace_back(*p);
    std::vector<char*> env;
    for (auto& entry : environment) env.push_back(entry.data());
    env.push_back(nullptr);
    std::string command = executable.string();
    char disable[] = "-q", option[] = "--config", input[] = "-", version_option[] = "--version";
    char* argv[]{command.data(), disable, version ? version_option : option, version ? nullptr : input, nullptr};
    posix_spawn_file_actions_t actions;
    if (posix_spawn_file_actions_init(&actions)) throw TransportError("cannot prepare curl spawn");
    struct Actions { posix_spawn_file_actions_t* p; ~Actions() { posix_spawn_file_actions_destroy(p); } } action_guard{&actions};
    if (posix_spawn_file_actions_adddup2(&actions, input_read.value, STDIN_FILENO) ||
        posix_spawn_file_actions_adddup2(&actions, output ? body_write.value : error_write.value, STDOUT_FILENO) ||
        posix_spawn_file_actions_adddup2(&actions, error_write.value, STDERR_FILENO))
        throw TransportError("cannot prepare curl standard streams");
    // Drains curl's status beside the body; declared before the child, whose destructor ends curl so the join cannot wait on it.
    Drain drain;
    Child child;
    const int spawned = posix_spawnp(&child.pid, command.c_str(), &actions, nullptr, argv, env.data());
    if (spawned) { child.pid = -1; throw TransportError("cannot launch curl; install curl 8.4 or newer"); }
    input_read.reset(); error_write.reset(); body_write.reset();
    lock.unlock();
    // Reads a pipe into `sink` to its end or until the sink refuses more; false on a read error.
    auto drain_pipe = [](int pipe, char* buffer, size_t size, const auto& sink) {
        for (;;) {
            const ssize_t count = read(pipe, buffer, size);
            if (count < 0 && errno == EINTR) continue;
            if (count < 0) return false;
            if (!count || !sink(buffer, size_t(count))) return true;
        }
    };
    drain.thread = std::thread([&] {
        char buffer[4096];
        status_failed = !drain_pipe(error_read.value, buffer, sizeof(buffer), [&](const char* data, size_t count) {
            result.error.append(data, count);
            if (result.error.size() > STDERR_LIMIT) result.error.erase(0, result.error.size() - STDERR_LIMIT);
            return true;
        });
    });
    if (output) {
        std::vector<char> buffer(1 << 20);
        if (!drain_pipe(body_read.value, buffer.data(), buffer.size(), store)) throw TransportError("cannot read curl body");
        body_read.reset();
    }
    drain.thread.join();
    if (status_failed) throw TransportError("cannot read curl status");
    int status = 0;
    pid_t waited;
    do { waited = waitpid(child.pid, &status, 0); } while (waited < 0 && errno == EINTR);
    if (waited < 0) throw TransportError("cannot wait for curl");
    child.pid = -1;
    result.code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
    if (version) result.output = result.error;
    if (output && std::fclose(output.release()) != 0) throw TransportError("cannot close partial download file");
    return result;
}

inline void check_version(const std::filesystem::path& executable) {
    const auto r = process(executable, "", nullptr, true);
    std::istringstream in(r.output);
    std::string name;
    unsigned major = 0, minor = 0, patch = 0;
    char dot1 = 0, dot2 = 0;
    if (r.code || !(in >> name >> major >> dot1 >> minor >> dot2 >> patch) ||
        name != "curl" || dot1 != '.' || dot2 != '.' || major < 8 || (major == 8 && minor < 4))
        throw TransportError("curl 8.4 or newer is required for safe redirects and bounded downloads");
}

inline Response download_with(const std::filesystem::path& executable,
                             const std::string& url, const std::string& token,
                             const std::filesystem::path& partial, uint64_t max_bytes,
                             std::optional<ByteRange> range, bool append = false,
                             std::atomic<uint64_t>* received = nullptr, Cut* cut = nullptr) {
    clean_text(url); clean_text(token);
    if (url.compare(0, 8, "https://") != 0) throw TransportError("download URL must use HTTPS");
    const size_t host_end = url.find_first_of("/?#", 8);
    const auto host = url.substr(8, host_end == std::string::npos ? host_end : host_end - 8);
    if (host.empty() || host.find('@') != std::string::npos || host.find('\\') != std::string::npos)
        throw TransportError("invalid download URL authority");
    if (range && (!range->length || range->offset > range->total ||
                  range->length > range->total - range->offset))
        throw TransportError("invalid byte range");
    if (range && (!max_bytes || range->length < max_bytes)) max_bytes = range->length;
    if ((append || cut) && !range) throw TransportError("an appended or cut download needs a byte range");
    std::string config = "silent\nshow-error\nfail\nlocation\ngloboff\n"
        "proto = \"=https\"\nproto-redir = \"=https\"\nmax-redirs = 5\n"
        "connect-timeout = 30\nspeed-limit = 1\nspeed-time = 60\n";
    config += "url = " + config_string(url) + '\n';
    if (!token.empty()) config += "header = " + config_string("Authorization: Bearer " + token) + '\n';
    if (range) config += "range = " + config_string(std::to_string(range->offset) + "-" +
        std::to_string(range->offset + range->length - 1)) + '\n';
    if (max_bytes) config += "max-filesize = " + std::to_string(max_bytes) + '\n';
    config += "write-out = " + config_string("%{stderr}\nLLMX_RESPONSE\n%{http_code}\n%{header_json}\nLLMX_END\n") + '\n';
    if (config.size() > CONFIG_LIMIT) throw TransportError("curl request exceeds 4096 bytes");
    check_version(executable);
    std::error_code ec;
    const uint64_t kept = append && std::filesystem::exists(partial, ec) ? uint64_t(std::filesystem::file_size(partial)) : 0;
    auto result = process(executable, config, &partial, false, append, received, cut);
    // Windows curl writes its status stream in text mode, independently of the binary body.
    size_t normalized = 0;
    for (size_t i = 0; i < result.error.size(); ++i) {
        if (result.error[i] == '\r' && i + 1 < result.error.size() && result.error[i + 1] == '\n') continue;
        result.error[normalized++] = result.error[i];
    }
    result.error.resize(normalized);
    const std::string marker = "\nLLMX_RESPONSE\n", end = "\nLLMX_END\n";
    const auto start = result.error.rfind(marker);
    int status = 0;
    std::string headers;
    if (start != std::string::npos && result.error.size() >= end.size() &&
        result.error.compare(result.error.size() - end.size(), end.size(), end) == 0) {
        const size_t at = start + marker.size();
        if (result.error.size() > at + 4 && result.error[at + 3] == '\n' &&
            result.error[at] >= '0' && result.error[at] <= '9' &&
            result.error[at+1] >= '0' && result.error[at+1] <= '9' &&
            result.error[at+2] >= '0' && result.error[at+2] <= '9') {
            status = (result.error[at]-'0')*100 + (result.error[at+1]-'0')*10 + result.error[at+2]-'0';
            headers = result.error.substr(at + 4, result.error.size() - end.size() - at - 4);
        }
    }
    jmini::Value header_object;
    try { header_object = jmini::parse(headers); } catch (const std::runtime_error&) {}
    unsigned retry = 0;
    if (status == 429 || status == 503) {
        const auto* values = header_object.get("retry-after");
        if (values && values->isArray() && values->arr.size() == 1 && values->arr[0].isString()) {
            const auto& text = values->arr[0].str;
            if (!text.empty() && text.find_first_not_of("0123456789") == std::string::npos)
                // Saturates only so a long value cannot wrap; pull owns the longest wait it accepts.
                for (char c : text) retry = unsigned(std::min<uint64_t>(UINT_MAX, retry * uint64_t(10) + unsigned(c - '0')));
        }
    }
    bool range_valid = false;
    if (range && status == 206) {
        const auto* values = header_object.get("content-range");
        const std::string expected = "bytes " + std::to_string(range->offset) + "-" +
            std::to_string(range->offset + range->length - 1) + "/" + std::to_string(range->total);
        range_valid = values && values->isArray() && values->arr.size() == 1 &&
            values->arr[0].isString() && values->arr[0].str == expected;
    }
    // A ranged file keeps the bytes of a failed transfer only where the server answered the asked range, so a resumed chunk never holds another range's bytes.
    auto refuse = [&](const TransportError& error, bool keep = false) {
        if (range && !keep) {
            std::error_code ignored;
            std::filesystem::resize_file(partial, kept, ignored);
            if (received) *received -= result.body;
        }
        throw error;
    };
    if (result.code && !result.stopped) refuse(TransportError("curl transfer failed (exit " + std::to_string(result.code) +
        ", HTTP " + std::to_string(status) + ")", status, result.code, retry), range_valid);
    if (status != (range ? 206 : 200)) refuse(TransportError(range && status == 200 ?
        "server ignored byte range (HTTP 200)" : "unexpected HTTP status " + std::to_string(status), status, 0, retry));
    if (!header_object.isObject()) refuse(TransportError("invalid curl response headers", status));
    if (range && !range_valid) refuse(TransportError("invalid Content-Range response", status));
    const auto size = std::filesystem::file_size(partial, ec);
    if (ec) refuse(TransportError("cannot inspect partial download size", status));
    // A transfer stopped at its cut holds fewer bytes than it asked for, the rest being another transfer's.
    if (size != kept + result.body || (max_bytes && result.body > max_bytes) ||
        (range && (result.stopped ? result.body >= range->length : result.body != range->length)))
        refuse(TransportError("download byte count does not match request", status));
    return {status, result.body};
}
} // namespace transport_detail

// Downloads into `partial`, or with `append` adds a byte range to the bytes it holds; `received` counts body bytes as they arrive, and a `cut` ends the range where pull moves it.
inline Response download(const std::string& url, const std::string& token,
                         const std::filesystem::path& partial, uint64_t max_bytes = 0,
                         std::optional<ByteRange> range = std::nullopt, bool append = false,
                         std::atomic<uint64_t>* received = nullptr, Cut* cut = nullptr) {
    return transport_detail::download_with(transport_detail::curl_path(), url, token,
                                            partial, max_bytes, range, append, received, cut);
}
} // namespace hub
