#pragma once
#include "cli/console.hpp"
#include "core/notes.hpp"
#include "hub/pull.hpp"
#include <chrono>
#include <deque>
#include <utility>

namespace cli {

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
// A terminal row, its last column reserved against wrapping, cleared on cancellation as well as on success so the next diagnostic starts at column one.
// While it lives, a core::note from any layer is written on a row of its own above it (`note`).
class TransferLine {
public:
    TransferLine(std::ostream& out, int columns) : out_(out), width_(columns > 0 ? size_t(columns - 1) : 0) {
        if (width_) held_ = core::hold_live_line([this](const std::string& line) { note(line); });
    }
    TransferLine(const TransferLine&) = delete;
    TransferLine& operator=(const TransferLine&) = delete;
    ~TransferLine() {
        clear();
        if (width_) core::hold_live_line(std::move(held_));
    }

    void clear() {
        const auto hold = core::notes_held();
        if (shown_) out_ << '\r' << std::string(shown_, ' ') << '\r' << std::flush;
        shown_ = 0;
        text_.clear();
    }

    void show(std::string name, uint64_t done, uint64_t total, double speed, std::string extra = {}) {
        if (!width_) return;
        const int percent = done >= total ? 100 : std::min(99, int(double(done) / double(total) * 100));
        std::string pct = std::to_string(percent) + "%";
        if (width_ >= 4) pct.insert(0, 4 - pct.size(), ' ');
        const std::string label = width_ >= 64 && name.size() <= 16 ? "  " + name + std::string(16 - name.size(), ' ') :
                                  width_ >= name.size() + 6 ? name + " " : "";
        const size_t cells = width_ >= 98 ? 18 : width_ >= 77 ? 14 : width_ >= 60 ? 10 : width_ >= 31 ? 8 : 0;
        const size_t reserved = cells ? cells + 4 : 0;
        std::string details;
        const auto add = [&](const std::string& field) {
            if (!field.empty() && reserved + label.size() + pct.size() + details.size() + 2 + field.size() <= width_)
                details += "  " + field;
        };
        if (total >= 1000000) {
            const std::string size = hub::size_text(done, total);
            add(size.substr(0, size.find(' ')) + " / " + hub::size_text(total, total));
        } else if (total) add(std::to_string(done) + " / " + std::to_string(total) + " B");
        if (speed > 0) add(rate_text(speed));
        if (done < total && speed > 0) add("ETA " + clock_text(double(total - done) / speed));
        add(extra);
        std::string bar;
        if (cells) {
            const size_t filled = cells * percent / 100;
            bar = "[" + std::string(filled, '#') + std::string(cells - filled, '.') + "]  ";
        }
        rewrite(label + bar + pct + details);
    }

    void stage(std::string_view message) {
        rewrite("  " + std::string(message));
    }

    void weights(uint64_t done, uint64_t total) {
        if (finished_) return;
        const auto now = Clock::now();
        if (!started_) start_ = now, started_ = true;
        finished_ = done >= total;
        if (!finished_ && now < next_) return;
        next_ = now + std::chrono::milliseconds(200);
        const double seconds = std::chrono::duration<double>(now - start_).count();
        show("Loading", done, total, seconds >= 0.1 ? double(done) / seconds : 0);
        if (finished_) {
            weight_bytes_ = total;
            weight_seconds_ = seconds;
            stage("Preparing model");
        }
    }

    void finish_weights() {
        clear();
        if (!weight_bytes_) return;
        const std::string size = weight_bytes_ >= 1000000 ? hub::size_text(weight_bytes_, weight_bytes_) : std::to_string(weight_bytes_) + " B";
        Console(out_, int(width_ + 1)).field("Weights ready", size + " in " + decimal(weight_seconds_, 2) + " s");
    }

private:
    void rewrite(std::string_view text) {
        if (!width_) return;
        const auto hold = core::notes_held();
        text = text.substr(0, width_);
        out_ << '\r' << text;
        if (text.size() < shown_) out_ << std::string(shown_ - text.size(), ' ');
        out_ << std::flush;
        shown_ = text.size();
        text_ = text;
    }

    // A note's line where the status line was, then the status line again below it; called with the notes held.
    void note(const std::string& line) {
        const std::string shown = text_;
        clear();
        out_ << line << '\n';
        if (!shown.empty()) rewrite(shown);
        else out_ << std::flush;
    }

    using Clock = std::chrono::steady_clock;
    std::ostream& out_;
    size_t width_, shown_ = 0;
    std::string text_;   // the status line as last drawn, drawn again after a note
    core::LiveLine held_;   // the live line notes went around before this one
    Clock::time_point start_{}, next_{};
    bool started_ = false, finished_ = false;
    uint64_t weight_bytes_ = 0;
    double weight_seconds_ = 0;
};

// The share of the weights read where stderr is a log or a pipe, and the live line of the notes: a note ends an unfinished row first (docs/src/cli-progress.md).
class PercentLine {
public:
    explicit PercentLine(std::ostream& out) : out_(out) {
        held_ = core::hold_live_line([this](const std::string& line) {
            out_ << (std::exchange(open_, false) ? "\n" : "") << line << '\n' << std::flush;
        });
    }
    PercentLine(const PercentLine&) = delete;
    PercentLine& operator=(const PercentLine&) = delete;
    // A load that failed leaves its row unfinished: it ends here, and the error stands on the next.
    ~PercentLine() {
        const auto hold = core::notes_held();
        if (open_) out_ << '\n' << std::flush;
        core::hold_live_line(std::move(held_));
    }

    // A second report of completion prints nothing.
    void weights(uint64_t done, uint64_t total) {
        const int percent = total ? int(100.0 * double(done) / double(total)) : 100;
        const auto hold = core::notes_held();
        if (percent != std::exchange(shown_, percent)) {
            out_ << "\rLoading tensor data: " << percent << "%" << std::flush;
            open_ = true;
        }
        if (done == total && !std::exchange(finished_, true)) {
            out_ << "\nPreparing model...\n" << std::flush;
            open_ = false;
        }
    }

private:
    std::ostream& out_;
    int shown_ = -1;
    bool open_ = false, finished_ = false;   // whether the row stands unfinished; whether the last byte was reported
    core::LiveLine held_;   // the live line notes went around before this one
};

// Prints pull's progress: a file's counts as one status line, rewritten in place about once a second on a terminal and printed plainly every 10 seconds elsewhere.
class PullPrinter {
public:
    PullPrinter(std::ostream& out, int columns) : out_(out), terminal_(columns > 0), live_(out, columns) {}
    void operator()(const std::string& line, const hub::PullStatus* status) {
        if (!status) { live_.clear(); out_ << line << '\n' << std::flush; return; }
        if (status->file != file_ || status->done < (window_.empty() ? 0 : window_.back().second)) {
            file_ = status->file; window_.clear(); printed_ = 0;
        }
        window_.emplace_back(status->seconds, status->done);
        while (window_.size() > 2 && window_.front().first < status->seconds - speed_window) window_.pop_front();
        if (status->finished) {
            const double fetched = double(status->done - status->resumed), seconds = std::max(status->seconds, 1e-3);
            std::string text = "Downloaded " + status->file + ": " + hub::size_text(status->done, status->total) + " in " + clock_text(status->seconds) +
                               ", " + rate_text(fetched / seconds) + " average";
            if (status->resumed) text += ", " + hub::size_text(status->resumed, status->total) + " resumed";
            live_.clear(); out_ << text << '\n' << std::flush;
            return;
        }
        if (!terminal_ && status->seconds < printed_ + plain_interval) return;
        printed_ = status->seconds;
        const double span = window_.back().first - window_.front().first;
        const double speed = span > 0 ? double(window_.back().second - window_.front().second) / span : 0;
        if (terminal_) {
            live_.show("Download", status->done, status->total, speed,
                       std::to_string(status->active) + "/" + std::to_string(status->streams) + " streams");
            return;
        }
        char percent[16];
        std::snprintf(percent, sizeof(percent), "%.1f%%", status->total ? 100.0 * double(status->done) / double(status->total) : 100.0);
        std::string text = status->file + " " + hub::size_text(status->done, status->total) + " of " + hub::size_text(status->total, status->total) + " (" + percent + "), " +
                           rate_text(speed) + ", ETA " + (speed > 0 ? clock_text(double(status->total - status->done) / speed) : std::string("--")) + ", " +
                           std::to_string(status->active) + " of " + std::to_string(status->streams) + " streams";
        if (status->resumed) text += ", " + hub::size_text(status->resumed, status->total) + " resumed";
        out_ << text << '\n' << std::flush;
    }
private:
    static constexpr double speed_window = 5, plain_interval = 10;
    std::ostream& out_;
    bool terminal_;
    TransferLine live_;
    std::string file_;
    std::deque<std::pair<double, uint64_t>> window_;
    double printed_ = 0;
};

} // namespace cli
