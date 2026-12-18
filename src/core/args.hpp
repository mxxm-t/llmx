#pragma once
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <shellapi.h>
#pragma comment(lib, "shell32.lib")
#endif

// A program's arguments as UTF-8 (docs/src/core-args.md).

namespace core {

// On Windows argv arrives in the system ANSI codepage, which mangles non-ASCII text, so the command line is read again as UTF-16 and argc and argv are pointed at this object's UTF-8 copy; elsewhere they are left as they are.
class Utf8Args {
public:
    Utf8Args(int& argc, char**& argv) {
#if defined(_WIN32)
        int wide_argc = 0;
        LPWSTR* wide = CommandLineToArgvW(GetCommandLineW(), &wide_argc);
        if (!wide) return;
        store_.reserve((size_t)wide_argc);
        for (int i = 0; i < wide_argc; ++i) {
            const int n = WideCharToMultiByte(CP_UTF8, 0, wide[i], -1, nullptr, 0, nullptr, nullptr);
            std::string s(n > 0 ? (size_t)(n - 1) : 0, '\0');
            if (n > 1) WideCharToMultiByte(CP_UTF8, 0, wide[i], -1, &s[0], n, nullptr, nullptr);
            store_.push_back(std::move(s));
        }
        LocalFree(wide);
        for (std::string& s : store_) ptrs_.push_back(&s[0]);
        ptrs_.push_back(nullptr);
        argc = wide_argc;
        argv = ptrs_.data();
#else
        (void)argc;
        (void)argv;
#endif
    }
    Utf8Args(const Utf8Args&) = delete;
    Utf8Args& operator=(const Utf8Args&) = delete;

private:
    std::vector<std::string> store_;
    std::vector<char*> ptrs_;
};

} // namespace core
