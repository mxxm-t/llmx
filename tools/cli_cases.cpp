// Several llmx commands in one process, each through the CLI's own main, so a suite pays one process start for all of them (docs/TESTS.md, Several commands in one process).
#include "core/notes.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

// The main of src/cli/main.cpp, renamed in llmx's object file by the build (cmake/tests.cmake).
extern "C" int llmx_main(int argc, char** argv);

// llmx-cli-cases DIR: stdin holds commands, each its argument count on a line and that many arguments, every one ended by a NUL.
// Command K writes DIR/K.out and DIR/K.err, then its exit status to DIR/K.rc, which a command that ends the process never gets.
int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: llmx-cli-cases DIR < COMMANDS\n";
        return 2;
    }
    const std::string dir = argv[1];
    const auto point = [&](int fd, const std::string& path) {
        const int f = open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (f < 0 || dup2(f, fd) < 0) throw std::runtime_error("cannot write " + path);
        close(f);
    };
    std::string line;
    for (size_t k = 0; std::getline(std::cin, line); ++k) {
        std::vector<std::string> words(1, "llmx");
        for (size_t n = std::stoul(line); n; --n) {
            words.emplace_back();
            if (!std::getline(std::cin, words.back(), '\0') || std::cin.eof()) throw std::runtime_error("a command is cut short");
        }
        std::vector<char*> args;
        for (std::string& w : words) args.push_back(&w[0]);
        args.push_back(nullptr);
        const std::string at = dir + "/" + std::to_string(k);
        point(1, at + ".out"), point(2, at + ".err");
        core::verbose_notes(false);   // --verbose holds for its own command
        const int rc = llmx_main((int)words.size(), args.data());
        std::cout.flush(), std::cerr.flush(), std::fflush(nullptr);
        std::ofstream(at + ".rc") << rc;
    }
    return 0;
}
