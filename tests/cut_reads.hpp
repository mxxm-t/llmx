#pragma once
// A FileReader whose system reads are cut short inside a granule, for tests of what fills memory from a file (docs/TESTS.md, read-queue).
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>

#include "format/file_reader.hpp"

// Two of three system reads of a thread end early, at the places of issue 2286 among others, and what they withhold is overwritten, so only a later read makes it right.
struct CutReads {
    std::atomic<uint64_t> cuts{0};
    std::atomic<bool> on{true};
    std::atomic<size_t> most{SIZE_MAX};   // a system read of more bytes gives none, as at a file's end
    explicit CutReads(format::FileReader& r) { r.gives = hook(r.granule()); }
    // For the readers opened until it goes; it outlives them.
    CutReads() { format::FileReader::gives_next = hook(4096); }
    ~CutReads() { format::FileReader::gives_next = nullptr; }
    CutReads(const CutReads&) = delete;
    CutReads& operator=(const CutReads&) = delete;

private:
    std::function<size_t(uint64_t, uint8_t*, size_t)> hook(size_t g) {
        return [this, g](uint64_t, uint8_t* dst, size_t bytes) {
            static constexpr size_t kAt[] = {3584, 1312, 3808, 288, 2784, 512, 4064, 32};
            thread_local size_t turn = 0;
            if (bytes > most) return size_t(0);
            if (!on || turn++ % 3 == 2) return bytes;
            const uint64_t n = cuts.fetch_add(1);
            const size_t cut = (n / 8 % 3) * g + kAt[n % 8];
            if (cut >= bytes) return bytes;
            std::memset(dst + cut, 0xA5, bytes - cut);
            return cut;
        };
    }
};
