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
#include <optional>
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

// The wrong stacks of one check whose bytes are printed and looked for, since a layer's stacks and the tier are read whole for each.
constexpr size_t kDescribed = 4;

// Calls found(position) wherever `needle` lies in `hay`.
template <class F> void each_match(const uint8_t* hay, size_t n, const uint8_t* needle, size_t m, F&& found) {
    if (m > n) return;
    for (const uint8_t *p = hay, *end = hay + (n - m) + 1; p < end && (p = (const uint8_t*)std::memchr(p, needle[0], size_t(end - p))); ++p)
        if (!std::memcmp(p, needle, m)) found(size_t(p - hay));
}

// What tells the source of a wrong stack's bytes `got`: their place in the file, the way the slot was last filled, the tier's own copy, both sides' bytes, and where else the wrong ones lie (docs/TESTS.md, model-logits).
inline std::string describe(const infer::Model::SlotStack& s, const std::vector<uint8_t>& got, const std::vector<uint8_t>& want, size_t first, size_t last) {
    using Tier = backend::ExpertTier;
    static constexpr const char* kCame[] = {"the load", "another slot", "a frame in memory", "a frame read on a guess", "a read ahead it joined", "a frame filled from the file", "the file past the tier"};
    const backend::ExpertRing::Source& src = *s.source;
    std::ostringstream out;
    const std::string line = "slot-check:   ";
    uint64_t at = 0;
    src.shape.runs(s.stack, first, 1, [&](size_t from, size_t, size_t) { at = src.file_at[s.stack] + s.expert * src.shape.part[s.stack].whole + from; });
    out << line << "file " << src.file[s.stack]->path() << " offset " << at << ", modulo 512 " << at % 512 << ", 4096 " << at % 4096 << ", 1 MiB " << at % (size_t(1) << 20) << "\n";
    const std::optional<Tier::Came> came = src.tier ? src.tier->came(src.tier_layer, s.slot, uint32_t(s.expert)) : std::nullopt;
    const uint8_t* const frame = src.tier ? src.tier->holds(src.tier_layer, uint32_t(s.expert)) : nullptr;
    // The frame holds the stored stack whole, of which a tensor group's member has its runs.
    bool held = frame;
    if (frame) src.shape.runs(s.stack, 0, s.bytes, [&](size_t from, size_t to, size_t n) { held = held && !std::memcmp(frame + src.shape.at[s.stack] + from, want.data() + to, n); });
    out << line << "last filled from " << (came ? kCame[size_t(*came)] : "a place not recorded") << "; the tier's frame: " << (!frame ? "none" : held ? "right" : "wrong")
        << "; reads cut short in this process: " << format::FileReader::cut_reads() << "\n";
    out << line << "wrong ranges:";
    size_t ranges = 0;
    for (size_t i = first; i <= last; ++i) {
        if (got[i] == want[i]) continue;
        size_t end = i + 1;
        for (size_t k = end; k <= last && k < end + 16; ++k)
            if (got[k] != want[k]) end = k + 1;
        if (++ranges <= 16) out << " [" << i << ", " << end << ")";
        i = end;
    }
    out << (ranges > 16 ? " and " + std::to_string(ranges - 16) + " more" : "") << "\n";
    const size_t from = (first > 256 ? first - 256 : 0) / 32 * 32, to = std::min(s.bytes, last + 257);
    const auto hex = [&](const std::vector<uint8_t>& b, size_t i) {
        for (size_t k = i; k < std::min(i + 32, to); ++k) out << "0123456789abcdef"[b[k] >> 4] << "0123456789abcdef"[b[k] & 15];
        out << "\n";
    };
    for (size_t i = from; i < to; i += 32) {
        // Of a long range its two ends.
        if (to - from > 2048 && i >= from + 1024 && i + 1024 < to) continue;
        out << line << i << " slot ", hex(got, i);
        if (std::memcmp(got.data() + i, want.data() + i, std::min(size_t(32), to - i))) out << line << i << " file ", hex(want, i);
    }
    const uint8_t* const needle = got.data() + first;
    // Bytes of one run, since the file and the tier hold a part's runs apart.
    const size_t run = src.shape.part[s.stack].run, m = std::min({last + 1 - first, run - first % run, size_t(256)});
    if (std::all_of(needle, needle + m, [&](uint8_t b) { return b == needle[0]; })) {
        out << line << "the first " << m << " wrong bytes are all " << int(needle[0]) << "\n";
        return out.str();
    }
    if (m < 8) {
        out << line << "too few wrong bytes to look for\n";
        return out.str();
    }
    size_t files = 0, frames = 0;
    const auto found = [&](size_t& n, const std::string& where) {
        if (++n <= 8) out << line << "the first " << m << " wrong bytes are also at " << where << "\n";
    };
    std::vector<uint8_t> window;
    for (size_t i = 0; i < src.shape.stacks; ++i) {
        if (!src.shape.stride[i]) continue;
        const size_t whole = src.shape.part[i].whole, all = src.slots->n_expert * whole, piece = size_t(4) << 20;
        for (size_t pos = 0; pos < all; pos += piece) {
            window.resize(std::min(piece + m - 1, all - pos));
            // The slot is wrong whatever this read gives, so its report goes on without the stack's rest.
            size_t came_in = 0;
            std::string why = "it ended early";
            try {
                came_in = src.file[i]->read(src.file_at[i] + pos, window.data(), window.size());
            } catch (const std::exception& e) {
                why = e.what();
            }
            if (came_in != window.size()) {
                out << line << "stack " << i << " is not looked through from byte " << pos << " on, since a read of the file failed: " << why << "\n";
                break;
            }
            each_match(window.data(), window.size(), needle, m, [&](size_t k) { found(files, "file expert " + std::to_string((pos + k) / whole) + " stack " + std::to_string(i) + " byte " + std::to_string((pos + k) % whole)); });
        }
    }
    if (src.tier)
        src.tier->each_frame([&](uint32_t l, uint32_t e, const uint8_t* f) {
            each_match(f, src.tier->frame(), needle, m, [&](size_t k) { found(frames, "tier layer " + std::to_string(l) + " expert " + std::to_string(e) + " frame byte " + std::to_string(k)); });
        });
    out << line << "the first " << m << " wrong bytes lie " << files << " times in the layer's experts in the file and " << frames << " times in the tier\n";
    return out.str();
}

// Compares every expert in a device slot of `model` with the files it was read from, a thread a device, and prints each difference to `out`.
// `table` keeps the hash of every stack once read from the files, with their names, sizes and times, and one made of other files is refused.
inline Counts run(const infer::Model& model, const std::vector<std::string>& files, const std::string& table, std::ostream& out) {
    std::string made_of;
    for (const std::string& f : files) {
        const format::FileStamp s = format::file_stamp(f);
        made_of += "file " + std::to_string(s.size) + " " + std::to_string(s.mtime) + " " + f + "\n";
    }
    // The layer, the expert, the stack, and which of its stored bytes the slot holds (ExpertShape::Part and their count), since each member of a tensor group has a part of its own.
    using Key = std::array<size_t, 7>;
    std::map<Key, uint64_t> known;
    if (std::ifstream in(std::filesystem::u8path(table), std::ios::binary); in) {
        std::string head(made_of.size(), '\0'), line;
        if (!in.read(head.data(), (std::streamsize)head.size()) || head != made_of) throw std::runtime_error("the slot table " + table + " is of other files than the model's");
        while (std::getline(in, line)) {
            std::istringstream fields(line);
            Key k;
            uint64_t h;
            for (size_t& field : k) fields >> field;
            if (!(fields >> h)) throw std::runtime_error("the slot table " + table + " has a broken line");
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
                    const backend::ExpertShape::Part& part = s.source->shape.part[s.stack];
                    const Key key{s.layer, s.expert, s.stack, part.from, part.run, part.pitch, s.bytes};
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
                    const bool full = ++n.wrong <= kDescribed;
                    lock.unlock();
                    size_t first = s.bytes, last = 0, bytes = 0;
                    for (size_t i = 0; i < s.bytes; ++i)
                        if (got[i] != want[i]) first = std::min(first, i), last = i, ++bytes;
                    const std::string more = full ? describe(s, got, want, first, last) : std::string();
                    lock.lock();
                    out << "slot-check: WRONG device " << d << " layer " << s.layer << " slot " << s.slot << " expert " << s.expert << " stack " << s.stack << (s.landed ? " (landed)" : " (loaded)") << ": " << bytes << " of " << s.bytes
                        << " bytes, " << first << " to " << last << "; read again: " << (second ? "right" : "wrong") << ", " << (third ? "right" : "wrong") << "\n" << more;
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
            for (const auto& [k, h] : known) {
                for (const size_t field : k) to << field << " ";
                to << h << "\n";
            }
        });
        file.publish();
    }
    out << "slot-check: " << n.compared() << " slots compared with the file, " << n.loaded << " as loaded and " << n.landed << " landed since, " << n.wrong << " stacks wrong, " << known.size() - had << " stacks new in the table\n";
    return n;
}

}  // namespace slot_check
