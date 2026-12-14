#pragma once

#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <functional>
#include <mutex>
#include <string>
#include <utility>

#if defined(__GNUC__)
#define LLMX_NOTE_FORMAT __attribute__((format(printf, 1, 2)))
#else
#define LLMX_NOTE_FORMAT
#endif

namespace core {

// A line written around the live status line a terminal shows (cli::TransferLine), which erases it first and draws it again after.
using LiveLine = std::function<void(const std::string& line)>;

namespace detail {
struct Notes {
    std::recursive_mutex lock;
    LiveLine live;
    std::atomic<bool> verbose{false};
};
inline Notes& notes() {
    static Notes n;
    return n;
}
inline void write_note(const char* format, va_list args) {
    va_list again;
    va_copy(again, args);
    const int n = std::vsnprintf(nullptr, 0, format, again);
    va_end(again);
    std::string line(n > 0 ? size_t(n) : 0, '\0');
    if (n > 0) std::vsnprintf(line.data(), line.size() + 1, format, args);
    Notes& s = notes();
    std::lock_guard<std::recursive_mutex> hold(s.lock);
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
