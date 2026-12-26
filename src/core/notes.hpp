#pragma once

#include <atomic>
#include <condition_variable>
#include <csignal>
#include <cstdarg>
#include <cstdio>
#include <exception>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

#if defined(__GNUC__)
#define LLMX_NOTE_FORMAT __attribute__((format(printf, 1, 2)))
#else
#define LLMX_NOTE_FORMAT
#endif

namespace core {

// A line written around the live status line a terminal shows (cli::TransferLine), which erases it first and draws it again after.
using LiveLine = std::function<void(const std::string& line)>;

class NoteWriter;

// Returns once every note so far is written, for a caller about to end the process with std::abort.
inline void flush_notes();

namespace detail {
struct Notes {
    std::recursive_mutex lock;
    LiveLine live;
    NoteWriter* writer = nullptr;
    std::atomic<bool> verbose{false};
};
inline Notes& notes() {
    static Notes n;
    return n;
}
} // namespace detail

// While one lives, notes are queued and its thread writes them in order, so a stderr that takes nothing holds no thread that notes.
// What the queue has no room for is dropped and counted in a line at that place; the end and std::terminate wait until all is written.
class NoteWriter {
public:
    static constexpr size_t kQueue = size_t(1) << 20;   // bytes waiting beside those being written

    NoteWriter() {
        waiting_.reserve(kQueue);
        writing_.reserve(kQueue);
        thread_ = std::thread([this] { loop(); });
        std::lock_guard<std::recursive_mutex> hold(detail::notes().lock);
        detail::notes().writer = this;
        before() = std::set_terminate([] {
            flush_notes();
            if (before()) before()();
        });
#if defined(_WIN32)
        // A terminate handler is its own thread's there, and one that ends any other thread goes to abort, which raises this first.
        std::signal(SIGABRT, [](int) { flush_notes(); });
#endif
    }
    ~NoteWriter() {
#if defined(_WIN32)
        std::signal(SIGABRT, SIG_DFL);
#endif
        std::set_terminate(before());
        // Notes write to stderr themselves again only once everything queued stands before them.
        for (bool ended = false; !ended;) {
            flush();
            std::lock_guard<std::recursive_mutex> hold(detail::notes().lock);
            std::lock_guard<std::mutex> lk(m_);
            if ((ended = written())) detail::notes().writer = nullptr, stop_ = true;
        }
        cv_.notify_all();
        thread_.join();
    }
    NoteWriter(const NoteWriter&) = delete;
    NoteWriter& operator=(const NoteWriter&) = delete;

    // The line of `size` bytes that `format` gives, written into what the constructor reserved: a note here allocates nothing, so it cannot throw for want of memory.
    void take(size_t size, const char* format, va_list args) {
        {
            std::lock_guard<std::mutex> lk(m_);
            if (const size_t at = waiting_.size(); dropped_ || at + size + 1 > kQueue) ++dropped_;
            else {
                waiting_.resize(at + size + 1);
                std::vsnprintf(&waiting_[at], size + 1, format, args);
                waiting_.back() = '\n';
            }
        }
        cv_.notify_all();
    }

    // Returns once everything queued is written, however long stderr takes.
    void flush() {
        std::unique_lock<std::mutex> lk(m_);
        cv_.wait(lk, [&] { return written(); });
    }

private:
    static std::terminate_handler& before() {
        static std::terminate_handler h = nullptr;
        return h;
    }
    bool written() const { return waiting_.empty() && !dropped_ && !busy_; }
    void loop() {
        std::unique_lock<std::mutex> lk(m_);
        for (;;) {
            cv_.wait(lk, [&] { return stop_ || !waiting_.empty() || dropped_; });
            if (stop_) return;
            waiting_.swap(writing_);
            const size_t dropped = std::exchange(dropped_, 0);
            busy_ = true;
            lk.unlock();
            std::fwrite(writing_.data(), 1, writing_.size(), stderr);
            if (dropped) std::fprintf(stderr, "lines dropped here, as stderr took none while the queue was full: %zu\n", dropped);
            writing_.clear();
            lk.lock();
            busy_ = false;
            cv_.notify_all();
        }
    }

    std::mutex m_;
    std::condition_variable cv_;
    std::string waiting_, writing_;   // whole lines
    size_t dropped_ = 0;              // lines after waiting_ that found no room
    bool busy_ = false, stop_ = false;
    std::thread thread_;
};

namespace detail {
inline void write_note(const char* format, va_list args) {
    va_list again;
    va_copy(again, args);
    const int n = std::vsnprintf(nullptr, 0, format, again);
    va_end(again);
    const size_t size = n > 0 ? size_t(n) : 0;
    Notes& s = notes();
    std::lock_guard<std::recursive_mutex> hold(s.lock);
    if (s.writer && !s.live) return s.writer->take(size, format, args);
    std::string line(size, '\0');
    if (size) std::vsnprintf(line.data(), size + 1, format, args);
    if (s.live) s.live(line);
    else std::fprintf(stderr, "%s\n", line.c_str());
}
} // namespace detail

// A diagnostic line on stderr, printf's format with no newline: it starts on a line of its own, whatever status line a terminal shows.
inline void note(const char* format, ...) LLMX_NOTE_FORMAT;
inline void note(const char* format, ...) {
    va_list args;
    va_start(args, format);
    detail::write_note(format, args);
    va_end(args);
}

// A diagnostic line written only under --verbose, as note writes it.
inline void note_detail(const char* format, ...) LLMX_NOTE_FORMAT;
inline void note_detail(const char* format, ...) {
    if (!detail::notes().verbose) return;
    va_list args;
    va_start(args, format);
    detail::write_note(format, args);
    va_end(args);
}

inline void flush_notes() {
    std::lock_guard<std::recursive_mutex> hold(detail::notes().lock);
    if (NoteWriter* w = detail::notes().writer) w->flush();
}

// Whether note_detail writes, set by the CLI from --verbose.
inline void verbose_notes(bool on) { detail::notes().verbose = on; }

// The live line notes are written around from now on, an empty one for none; the one it replaces is returned, to be given back.
inline LiveLine hold_live_line(LiveLine live) {
    std::lock_guard<std::recursive_mutex> hold(detail::notes().lock);
    return std::exchange(detail::notes().live, std::move(live));
}

// Held by the live line while it draws, so a note from another thread does not land inside a redraw.
inline std::unique_lock<std::recursive_mutex> notes_held() { return std::unique_lock<std::recursive_mutex>(detail::notes().lock); }

} // namespace core

#undef LLMX_NOTE_FORMAT
