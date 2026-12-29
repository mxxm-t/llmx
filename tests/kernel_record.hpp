#pragma once
// The kernel plan's record beside the launches a backend counts by kernel: no launch may be missing from it (docs/CLI.md, matrix-paths).
#include "backends/backend.hpp"
#include <functional>
#include <map>
#include <string>

namespace kernel_record {
using Require = std::function<void(bool, const std::string&)>;

// Every kernel launched is in the record as often as it ran, under the rows that launched it and, where none decided it, under a reason.
inline void whole(const backend::KernelPaths& record, const std::map<std::string, size_t>& launched, const Require& require, const std::string& what) {
    std::map<std::string, size_t> named;
    for (const auto* part : {&record.launches, &record.unplanned})
        for (const auto& [at, n] : *part) named[at.substr(at.find(' ') + 1)] += n;
    for (const auto& [kernel, n] : launched)
        require(named[kernel] == n, what + ": " + kernel + " ran " + std::to_string(n) + " times and the record holds " + std::to_string(named[kernel]));
    for (const auto& [kernel, n] : named) require(!n || launched.count(kernel), what + ": the record names " + kernel + ", which did not run");
}
}  // namespace kernel_record
