// core::NoteWriter (docs/TESTS.md): a stderr nobody reads holds no thread that notes, and what is queued is written in order at the end and before a crash.
#include "core/notes.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <iostream>
#include <new>
#include <sstream>
#include <stdexcept>

#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#else
#include <unistd.h>
#endif

// Whether this thread's allocations fail, as under a full host memory.
static thread_local bool no_memory = false;
void* operator new(size_t n) {
    void* p = no_memory ? nullptr : std::malloc(n ? n : 1);
    if (!p) throw std::bad_alloc();
    return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { std::free(p); }

namespace {

#if defined(_WIN32)
int make_pipe(int* ends) { return _pipe(ends, 4096, _O_BINARY); }
int read_some(int fd, char* to, unsigned n) { return _read(fd, to, n); }
int write_some(int fd, const char* from, unsigned n) { return _write(fd, from, n); }
int copy_fd(int fd) { return _dup(fd); }
int move_fd(int from, int to) { return _dup2(from, to); }
void close_fd(int fd) { _close(fd); }
FILE* open_command(const char* command) { return _popen(command, "r"); }
int close_command(FILE* f) { return _pclose(f); }
#else
int make_pipe(int* ends) { return pipe(ends); }
int read_some(int fd, char* to, unsigned n) { return (int)read(fd, to, n); }
int write_some(int fd, const char* from, unsigned n) { return (int)write(fd, from, n); }
int copy_fd(int fd) { return dup(fd); }
int move_fd(int from, int to) { return dup2(from, to); }
void close_fd(int fd) { close(fd); }
FILE* open_command(const char* command) { return popen(command, "r"); }
int close_command(FILE* f) { return pclose(f); }
#endif

void need(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

constexpr size_t kLines = 3 * core::NoteWriter::kQueue / 100, kCrashLines = 20000;

void note_line(size_t i) { core::note("line %zu %090d", i, 0); }

void held_pipe() {
    int ends[2];
    need(make_pipe(ends) == 0, "no pipe");
    const int before = copy_fd(2);
    need(before >= 0 && move_fd(ends[1], 2) >= 0, "stderr was not replaced");
    close_fd(ends[1]);
    std::string text;
    std::thread reader;
    {
        core::NoteWriter log;
        auto noted = std::async(std::launch::async, [] {
            no_memory = true;
            for (size_t i = 0; i < kLines; ++i) note_line(i);
            no_memory = false;
        });
        if (noted.wait_for(std::chrono::seconds(120)) != std::future_status::ready) {
            std::cout << "notes: a note waited 120 s for a stderr nobody reads" << std::endl;
            std::_Exit(1);
        }
        noted.get();
        reader = std::thread([&] {
            char piece[4096];
            for (int n; (n = read_some(ends[0], piece, sizeof piece)) > 0;) text.append(piece, (size_t)n);
        });
        log.flush();
        core::note("read again");
    }
    core::note("written where it is noted");
    move_fd(before, 2);
    close_fd(before);
    reader.join();
    close_fd(ends[0]);

    std::istringstream in(text);
    std::string line, last[2];
    size_t next = 0, dropped = 0;
    const std::string drop = "lines dropped here, as stderr took none while the queue was full: ";
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.rfind(drop, 0) == 0) {
            const size_t n = std::stoul(line.substr(drop.size()));
            next += n, dropped += n;
        } else if (line.rfind("line ", 0) == 0) {
            need(std::stoul(line.substr(5)) == next, "line " + std::to_string(next) + " is missing or out of order: " + line);
            ++next;
        }
        last[0] = last[1], last[1] = line;
    }
    need(next == kLines && dropped > 0 && dropped < kLines, "the lines written and dropped are " + std::to_string(next) + ", not " + std::to_string(kLines) + ", " + std::to_string(dropped) + " of them dropped");
    need(last[0] == "read again" && last[1] == "written where it is noted", "the log ends with: " + last[0] + " / " + last[1]);
}

// `how` is --crash, or --crash-thread for a std::terminate on a second thread, whose handler on Windows is not the one main set.
// Its stderr is a pipe far smaller than what it queues, left unread for a second once it writes, so a process that ends before all is written loses lines.
void crash(const std::string& self, const std::string& how) {
    std::string command = "\"" + self + "\" " + how + " 2>&1";
#if defined(_WIN32)
    command = "\"" + command + "\"";
#endif
    FILE* in = open_command(command.c_str());
    need(in != nullptr, "the process that crashes did not start");
    std::string text;
    char piece[4096];
    for (size_t n; (n = std::fread(piece, 1, text.empty() ? 1 : sizeof piece, in)) > 0; text.append(piece, n))
        if (text.empty()) std::this_thread::sleep_for(std::chrono::seconds(1));
    need(close_command(in) != 0, "the process that crashes ended with 0");
    std::istringstream lines(text);
    std::string line;
    size_t n = 0;
    for (; n < kCrashLines && std::getline(lines, line); ++n) {
        char want[64];
        std::snprintf(want, sizeof want, "line %zu %030d", n, 0);
        need(line == want, how + " left " + std::to_string(n) + " lines, then: " + line);
    }
    need(n == kCrashLines, how + " left " + std::to_string(n) + " lines, not " + std::to_string(kCrashLines));
    std::string rest;
    while (std::getline(lines, line)) rest += line + "\n";
#if defined(_WIN32)
    const bool handled = how == "--crash";
#else
    const bool handled = true;
#endif
    need(rest == (handled ? "crash\n" : ""), how + "'s lines are followed by: " + rest);
}

} // namespace

int main(int argc, char** argv) try {
    if (argc == 2 && std::string(argv[1]).rfind("--crash", 0) == 0) {
#if defined(_WIN32)
        _set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);
#endif
        std::set_terminate([] {
            // Past the stream, whose lock would make this wait for the lines being written.
            std::_Exit(write_some(2, "crash\n", 6) == 6 ? 3 : 4);
        });
        const core::NoteWriter log;
        // Fewer bytes than the queue holds even where nothing is written meanwhile.
        for (size_t i = 0; i < kCrashLines; ++i) core::note("line %zu %030d", i, 0);
        if (std::string(argv[1]) == "--crash-thread") std::thread([] { std::terminate(); }).join();
        std::terminate();
    }
    held_pipe();
    crash(argv[0], "--crash");
    crash(argv[0], "--crash-thread");
    std::cout << "notes: ok\n";
    return 0;
} catch (const std::exception& e) {
    std::cout << "notes: " << e.what() << "\n";
    return 1;
}
