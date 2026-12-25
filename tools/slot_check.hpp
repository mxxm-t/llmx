// The experts in a model's device slots against its file, for llmx-model-logits (docs/TESTS.md, model-logits) and the load test.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include "format/file_digest.hpp"
#include "format/output_file.hpp"
#include "model/runtime.hpp"

namespace slot_check {

struct Counts {
    size_t loaded = 0, landed = 0, wrong = 0;   // slots that hold the expert the load gave them, slots another one was copied to, and stacks that differ from the file
    size_t compared() const { return loaded + landed; }
};

// A hash of `n` bytes over four lanes of 64 bits.
inline uint64_t hash(const uint8_t* p, size_t n) {
    static constexpr uint64_t kMul = 0x9E3779B97F4A7C15ull;
    uint64_t lane[4] = {1, 2, 3, 4}, w[4], h = n;
    size_t i = 0;
    const auto mix = [](uint64_t v) { v *= kMul; return v ^ v >> 29; };
    for (; i + sizeof(w) <= n; i += sizeof(w)) {
        std::memcpy(w, p + i, sizeof(w));
        for (int k = 0; k < 4; ++k) lane[k] = mix(lane[k] ^ w[k]);
    }
    for (; i < n; ++i) h = mix(h ^ p[i]);
    for (const uint64_t v : lane) h = mix(h ^ v);
    return h;
}

// Compares every expert in a device slot of `model` with the files it was read from, a thread a device, and prints each difference to `out`.
// `table` keeps the hash of every stack once read from the files, with their names, sizes and times, and one made of other files is refused.
inline Counts run(const infer::Model& model, const std::vector<std::string>& files, const std::string& table, std::ostream& out) {
    std::string made_of;
    for (const std::string& f : files) {
        const format::FileStamp s = format::file_stamp(f);
        made_of += "file " + std::to_string(s.size) + " " + std::to_string(s.mtime) + " " + f + "\n";
    }
    using Key = std::array<size_t, 3>;   // the layer, the expert and the stack
    std::map<Key, uint64_t> known;
    if (std::ifstream in(std::filesystem::u8path(table), std::ios::binary); in) {
        std::string head(made_of.size(), '\0'), line;
        if (!in.read(head.data(), (std::streamsize)head.size()) || head != made_of) throw std::runtime_error("the slot table " + table + " is of other files than the model's");
        while (std::getline(in, line)) {
            std::istringstream fields(line);
            Key k;
            uint64_t h;
            if (!(fields >> k[0] >> k[1] >> k[2] >> h)) throw std::runtime_error("the slot table " + table + " has a broken line");
            known[k] = h;
        }
    }
    const size_t had = known.size();
    Counts n;
    std::mutex mu;
    std::exception_ptr failed;
    std::vector<std::thread> threads;
    for (size_t d = 0; d < model.slot_devices(); ++d)
        threads.emplace_back([&, d] {
            try {
                std::vector<uint8_t> got, want, again;
                model.each_slot_stack(d, [&](const infer::Model::SlotStack& s) {
                    got.resize(s.bytes), want.resize(s.bytes), again.resize(s.bytes);
                    s.device->read(*s.buffer, s.offset, got.data(), s.bytes);
                    const uint64_t h = hash(got.data(), s.bytes);
                    const Key key{s.layer, s.expert, s.stack};
                    std::unique_lock<std::mutex> lock(mu);
                    if (!s.stack) ++(s.landed ? n.landed : n.loaded);
                    const auto it = known.find(key);
                    const bool listed = it != known.end();
                    const uint64_t right = listed ? it->second : 0;
                    if (listed && right == h) return;
                    lock.unlock();
                    s.from_file(want.data());
                    const uint64_t filed = hash(want.data(), s.bytes);
                    if (listed && right != filed) throw std::runtime_error("the slot table " + table + " and the file differ at layer " + std::to_string(s.layer) + ", expert " + std::to_string(s.expert));
                    const auto reads_right = [&] { s.device->read(*s.buffer, s.offset, again.data(), s.bytes); return again == want; };
                    const bool same = filed == h, second = same || reads_right(), third = same || reads_right();
                    lock.lock();
                    known[key] = filed;
                    if (same) return;
                    ++n.wrong;
                    size_t first = s.bytes, last = 0, bytes = 0;
                    for (size_t i = 0; i < s.bytes; ++i)
                        if (got[i] != want[i]) first = std::min(first, i), last = i, ++bytes;
                    out << "slot-check: WRONG device " << d << " layer " << s.layer << " slot " << s.slot << " expert " << s.expert << " stack " << s.stack << (s.landed ? " (landed)" : " (loaded)") << ": " << bytes << " of " << s.bytes
                        << " bytes, " << first << " to " << last << "; read again: " << (second ? "right" : "wrong") << ", " << (third ? "right" : "wrong") << "\n";
                });
            } catch (...) {
                std::lock_guard<std::mutex> lock(mu);
                if (!failed) failed = std::current_exception();
            }
        });
    for (std::thread& t : threads) t.join();
    if (failed) std::rethrow_exception(failed);
    if (known.size() != had) {
        format::OutputFile file(table, std::ios::binary, files);
        file.write([&](std::ostream& to) {
            to << made_of;
            for (const auto& [k, h] : known) to << k[0] << " " << k[1] << " " << k[2] << " " << h << "\n";
        });
        file.publish();
    }
    out << "slot-check: " << n.compared() << " slots compared with the file, " << n.loaded << " as loaded and " << n.landed << " landed since, " << n.wrong << " stacks wrong, " << known.size() - had << " stacks new in the table\n";
    return n;
}

}  // namespace slot_check
