#pragma once
// The scratch each Vulkan kernel may take under a driver it was recorded for, held against the statistics that driver reports (docs/TESTS.md).
#include <algorithm>
#include <cstddef>
#include <map>
#include <string>
#include <vector>
namespace vulkan_scratch {

// A build that takes scratch, by the name kernel_statistics gives it, its bytes and why they stand.
// PLAIN before a name is attention_tile.comp's build on a device whose profile runs the lanes module in its place.
struct Row {
    const char* build;
    size_t bytes;
    const char* reason;
};
struct Driver {
    const char* identity;   // a part of Backend::identity that names the device and the driver's version
    std::vector<Row> rows;
};
inline const std::string PLAIN = "plain ";

inline const std::vector<Driver>& drivers() {
    static const char* const lanes = "the lanes tile's paired build holds 4 query rows a lane, which takes all 256 registers";
    static const std::vector<Driver> all = {
        {"R9700; AMD proprietary driver 26.12.1 ", {
            {"attention_tile_paired", 176, lanes},
            {"attention_tile_k16_paired", 192, lanes},
            {"attention_tile_v16_paired", 192, lanes},
            {"attention_tile_kv16_packed_paired", 96, lanes},
        }},
    };
    return all;
}

struct Result {
    bool recorded = false;   // the table has this device and driver, so `faults` was looked for
    size_t builds = 0, plain = 0, registers = 0;
    std::vector<std::string> scratch, faults;
};

// Each line of `statistics` is a build's name, a colon and name=value pairs; a build with two lines counts by the larger scratch.
// With `plain_ran`, a driver that reports scratch at all has to report it for a PLAIN build too, whether it has rows or not.
inline Result hold(const std::vector<Driver>& table, const std::string& identity, const std::string& statistics, bool plain_ran = false) {
    Result r;
    std::map<std::string, size_t> found;
    const auto value = [](const std::string& line, const std::string& name, size_t& out) {
        const size_t at = line.find(" " + name + "=");
        if (at != std::string::npos) out = std::stoul(line.substr(at + name.size() + 2));
        return at != std::string::npos;
    };
    for (size_t at = 0; at < statistics.size();) {
        const size_t end = std::min(statistics.find('\n', at), statistics.size());
        const std::string line = statistics.substr(at, end - at);
        at = end + 1;
        size_t bytes = 0, used = 0;
        if (!value(line, "scratchMemUsageInBytes", bytes)) continue;
        if (value(line, "numUsedVgprs", used)) r.registers = std::max(r.registers, used);
        size_t& most = found[line.substr(0, line.find(':'))];
        most = std::max(most, bytes);
    }
    r.builds = found.size();
    for (const auto& f : found) {
        if (f.first.rfind(PLAIN, 0) == 0) ++r.plain;
        if (f.second) r.scratch.push_back(f.first + " " + std::to_string(f.second));
    }
    if (plain_ran && !found.empty() && !r.plain) r.faults.push_back("no build of attention_tile.comp was read");
    for (const Driver& d : table) {
        if (identity.find(d.identity) == std::string::npos) continue;
        r.recorded = true;
        if (found.empty()) r.faults.push_back("the driver reports no scratch for any build");
        std::map<std::string, size_t> allowed;
        for (const Row& row : d.rows) allowed[row.build] = row.bytes;
        for (const auto& f : found) {
            const auto a = allowed.find(f.first);
            const size_t most = a == allowed.end() ? 0 : a->second;
            if (f.second > most) r.faults.push_back(f.first + " takes " + std::to_string(f.second) + " bytes of scratch, over the " + std::to_string(most) + " recorded");
        }
        for (const auto& a : allowed) {
            const auto f = found.find(a.first);
            if (f == found.end()) r.faults.push_back(a.first + " has a row and was not built");
            else if (f->second < a.second) r.faults.push_back(a.first + " takes " + std::to_string(f->second) + " bytes of scratch, under the " + std::to_string(a.second) + " of its row, which is to be lowered or removed");
        }
    }
    return r;
}

// The rule itself on written lines, which needs no device; the text of what it gets wrong, or empty.
inline std::string rule_fault() {
    const std::vector<Driver> table = {{"CARD; driver 1 ", {{"tile", 96, "a reason"}}}};
    const auto line = [](const std::string& build, size_t bytes) { return build + ": numUsedVgprs=12 numUsedSgprs=3 scratchMemUsageInBytes=" + std::to_string(bytes) + "\n"; };
    const auto faults = [&](const std::string& statistics, bool plain_ran = false) { return hold(table, "vulkan 1:2 CARD; driver 1 x", statistics, plain_ran).faults.size(); };
    if (faults(line("row", 0) + line("tile", 96))) return "a build at its row's scratch is a fault";
    if (faults(line("row", 0) + line("tile", 272)) != 1) return "a build over its row's scratch is no fault";
    if (faults(line("row", 16) + line("tile", 96)) != 1) return "scratch without a row is no fault";
    if (faults(line("row", 0) + line("tile", 0)) != 1) return "a row whose scratch is gone is no fault";
    if (faults(line("row", 0)) != 1) return "a row whose build is missing is no fault";
    if (faults("tile: numUsedVgprs=12\n") != 2) return "a driver that reports no scratch is no fault";
    if (faults(line("tile", 96), true) != 1) return "plain builds that were run and not read are no fault";
    if (faults(line("tile", 96) + PLAIN + "tile: numUsedVgprs=12\n", true) != 1) return "plain builds without a scratch figure are no fault";
    if (faults(line("tile", 96) + line(PLAIN + "tile", 0), true)) return "a plain build without scratch is a fault";
    if (faults(line("tile", 96) + line(PLAIN + "tile", 16), true) != 1) return "a plain build's scratch without a row is no fault";
    if (hold(table, "vulkan 1:2 CARD; driver 2 x", line("tile", 96), true).faults.size() != 1) return "a driver without a record may leave the plain builds unread";
    if (!hold(table, "vulkan 1:2 CARD; driver 2 x", "tile: numUsedVgprs=12\n", true).faults.empty()) return "a driver that reports no scratch owes the plain builds";
    const Result other = hold(table, "vulkan 1:2 CARD; driver 2 x", line("tile", 272));
    if (other.recorded || !other.faults.empty() || other.scratch.size() != 1 || other.registers != 12) return "a driver without a record is held to another's";
    return "";
}
}  // namespace vulkan_scratch
