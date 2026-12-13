#pragma once

#include <algorithm>
#include <cstdio>
#include <iomanip>
#include <ostream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <io.h>
#include <windows.h>
#else
#include <sys/ioctl.h>
#include <unistd.h>
#endif

namespace cli {

inline int terminal_columns(std::FILE* stream) {
#if defined(_WIN32)
    const int fd = _fileno(stream);
    if (fd < 0 || !_isatty(fd)) return 0;
    CONSOLE_SCREEN_BUFFER_INFO info{};
    if (GetConsoleScreenBufferInfo(reinterpret_cast<HANDLE>(_get_osfhandle(fd)), &info))
        return info.srWindow.Right - info.srWindow.Left + 1;
#else
    const int fd = fileno(stream);
    if (!isatty(fd)) return 0;
    winsize size{};
    if (ioctl(fd, TIOCGWINSZ, &size) == 0 && size.ws_col) return size.ws_col;
#endif
    return 80;
}

inline std::string decimal(double value, int places) {
    std::ostringstream s;
    s << std::fixed << std::setprecision(places) << value;
    return s.str();
}

class Console {
public:
    Console(std::ostream& out, int columns) : out_(out), columns_(columns) {}
    explicit operator bool() const { return columns_ > 0; }

    void title(std::string_view command) { out_ << "llmx " << command << '\n'; }
    void section(std::string_view name) { out_ << '\n' << name << '\n'; }

    template <class T>
    void field(std::string_view name, const T& value) {
        std::ostringstream line;
        line << value;
        std::string text = line.str();
        for (char& c : text)
            if (static_cast<unsigned char>(c) < 32 || c == 127) c = ' ';
        const size_t label = std::max<size_t>(16, name.size() + 2);
        if (2 + label + text.size() < static_cast<size_t>(columns_)) {
            out_ << "  " << name << std::string(label - name.size(), ' ') << text << '\n';
        } else {
            out_ << "  " << name << '\n';
            const size_t room = static_cast<size_t>(std::max(1, columns_ - 5));
            size_t start = 0;
            while (text.size() - start > room) {
                size_t next = text.rfind(' ', start + room);
                if (next == std::string::npos || next <= start) next = text.find(' ', start + room);
                if (next == std::string::npos) break;
                out_ << "    " << std::string_view(text).substr(start, next - start) << '\n';
                start = next + 1;
            }
            out_ << "    " << std::string_view(text).substr(start) << '\n';
        }
    }

    using Row = std::vector<std::string>;

    void table(const Row& headings, const std::vector<Row>& rows) {
        std::vector<size_t> width(headings.size());
        for (size_t i = 0; i < width.size(); ++i) {
            width[i] = headings[i].size();
            for (const auto& row : rows) width[i] = std::max(width[i], row[i].size());
        }
        size_t used = 0;
        for (size_t n : width) used += n + 2;
        if (used >= static_cast<size_t>(columns_)) {
            for (const auto& row : rows) {
                out_ << "  " << row.front() << '\n';
                for (size_t i = 1; i < width.size(); ++i) field(headings[i], row[i]);
            }
            return;
        }
        auto print = [&](const Row& row) {
            out_ << "  " << row.front() << std::string(width.front() - row.front().size(), ' ');
            for (size_t i = 1; i < width.size(); ++i)
                out_ << std::string(width[i] - row[i].size() + 2, ' ') << row[i];
            out_ << '\n';
        };
        print(headings);
        for (const auto& row : rows) print(row);
    }

private:
    std::ostream& out_;
    int columns_;
};

} // namespace cli
