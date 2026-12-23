#pragma once
// Where an expert's bytes lie: the one owner of the stacks' count, strides and frame offsets, and of the bytes a member of a tensor group holds of each (docs/src/backends-expert_shape.md).
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include "core/host_memory.hpp"
namespace backend {

// The requests whose picks of a layer's experts are counted apart, each in a row of its own behind row 0, which those past them share (ExpertSlots::picks_at, ExpertTier::Turn).
constexpr uint32_t kExpertTurns = 63;
// The need of a layer's experts as the device finds it at a close (ExpertTier::needs): expert e's is words[e] plus, for each row of `open`, `weight` for every one it counts at e, modulo 2^32.
struct ExpertNeed {
    struct Open {
        uint32_t turn, weight;
    };
    std::vector<uint32_t> words;
    std::vector<Open> open;  // the rows of counts (ExpertSlots::turn_words) of the requests with rows or answers recorded and not yet heard
    static constexpr size_t kMostOpen = 2 * (1 + kExpertTurns);
    static constexpr size_t most(size_t n_expert) { return n_expert + 1 + 2 * kMostOpen; }
    bool empty() const { return words.empty(); }
};

// One device's share of an expert: up to three stacks, in order the gate, the up and the down matrix.
// A stack's entry takes stride[i] bytes in a slot and in the ring, and starts at byte at[i] of the expert's host frame, which starts on a page.
struct ExpertShape {
    static constexpr size_t kMost = 3, kAlign = 16;
    static constexpr size_t kAny = SIZE_MAX;  // the phase of an entry that is not read from a file in place
    // The bytes of a stored expert of `whole` that the entry is: runs of `run` bytes, the r-th from byte from + r * pitch. A `whole` of 0 is the expert itself.
    struct Part {
        size_t whole = 0, from = 0, run = 0, pitch = 0;
    };
    size_t stacks = 0;  // up to the last stack the expert has; one before it with a stride of 0 is absent too
    size_t stride[kMost]{}, at[kMost]{};
    size_t bytes = 0;   // the strides' sum
    size_t end = 0;     // the frame's bytes up to this share's end, padded to kAlign, where the next member's begins
    Part part[kMost];

    ExpertShape() = default;
    // The share whose stacks begin at byte `begin` of the frame, one after another, each as far into a page as `phase` bytes of its file, so that a direct read lands in it.
    ExpertShape(const size_t (&strides)[kMost], const Part (&parts)[kMost], size_t begin, const size_t (&phase)[kMost]) : end(begin) {
        const size_t page = core::page_size(), kLimit = SIZE_MAX - kAlign - page;  // room for a sum's padding
        if (begin % kAlign || begin > kLimit) throw std::runtime_error("expert shape: a share off its frame's alignment or past its end");
        for (size_t i = 0; i < kMost; ++i) {
            stride[i] = strides[i];
            part[i] = parts[i].whole ? parts[i] : Part{stride[i], 0, stride[i], stride[i]};
            if (!stride[i]) {
                at[i] = end;
                continue;
            }
            const Part& p = part[i];
            if (!p.run || stride[i] % p.run || p.pitch < p.run || p.from > p.whole || p.run > p.whole - p.from || (stride[i] / p.run - 1) > (p.whole - p.from - p.run) / p.pitch)
                throw std::runtime_error("expert shape: a part outside its expert");
            at[i] = phase[i] == kAny ? end : end + (phase[i] % page + page - end % page) % page;
            if (at[i] > kLimit || stride[i] > kLimit - at[i]) throw std::runtime_error("expert shape: a share past the frame's last byte");
            stacks = i + 1, bytes += stride[i];
            end = (at[i] + stride[i] + kAlign - 1) / kAlign * kAlign;
        }
    }
    // Whole experts one after another from the frame's first byte.
    ExpertShape(const size_t (&strides)[kMost]) : ExpertShape(strides, {}, 0, {kAny, kAny, kAny}) {}

    // Whether stack i's entry is one run of the stored expert.
    bool one_run(size_t i) const { return part[i].run == stride[i]; }
    // Where stack i's entry of expert e, one run of it, starts past the first stored expert.
    size_t first(size_t i, size_t e) const { return e * part[i].whole + part[i].from; }
    // Bytes [pos, pos + len) of stack i's entry as runs of the stored expert: f(byte of the stored expert, byte of the entry, bytes), in order; no call for no bytes.
    template <class F>
    void runs(size_t i, size_t pos, size_t len, F&& f) const {
        if (i >= stacks || pos > stride[i] || len > stride[i] - pos) throw std::runtime_error("expert shape: bytes outside a stack's entry");
        if (!len) return;
        const Part& p = part[i];
        if (one_run(i)) return f(p.from + pos, pos, len);
        for (const size_t last = pos + len; pos < last;) {
            const size_t in = pos % p.run, n = std::min(p.run - in, last - pos);
            f(p.from + pos / p.run * p.pitch + in, pos, n);
            pos += n;
        }
    }
};

}  // namespace backend
