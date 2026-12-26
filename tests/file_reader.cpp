// format::FileReader and core::HostPages: reads at any offset and length give the file's bytes and a read past the end is short by what the file lacks.
// Also held are empty and tiny files, several threads on one reader, refused reads and their retry, direct reads, pages committed and decommitted by range, also under the kernel's writes, and a size no whole number of pages holds refused.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <vector>
#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "core/host_memory.hpp"
#include "core/sha.hpp"
#include "format/file_digest.hpp"
#include "format/file_reader.hpp"

namespace {

int checks = 0;

void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
    ++checks;
}

std::vector<uint8_t> pattern(size_t bytes) {
    std::vector<uint8_t> v(bytes);
    uint32_t x = 0x12345678u;
    for (auto& b : v) {
        x = x * 1664525u + 1013904223u;
        b = (uint8_t)(x >> 24);
    }
    return v;
}

void save(const std::filesystem::path& path, const std::vector<uint8_t>& bytes) {
    std::ofstream out(path, std::ios::binary);
    out.write((const char*)bytes.data(), (std::streamsize)bytes.size());
    require((bool)out, "cannot write fixture " + path.u8string());
}

// A read the system cuts short goes on from where it ended, a direct one from the granule it ended in; a direct one that gets no further ends with what it has.
void cut_short(const std::filesystem::path& path, const std::vector<uint8_t>& big, format::FileReader& r) {
    const uint64_t g = r.granule(), part = 1312;
    const size_t bytes = 3 * (size_t)g;
    require(big.size() > bytes, "the fixture is too short to cut a read of three granules");
    core::HostPages buf(bytes);
    // Reads three granules with the first system reads cut to `cuts`, and checks the bytes and the offsets read at.
    const auto run = [&](const std::vector<uint64_t>& cuts, const std::vector<uint64_t>& offsets) {
        std::vector<uint64_t> at;
        std::memset(buf.data(), 0, bytes);
        r.gives = [&](uint64_t offset, uint8_t* dst, size_t n) {
            at.push_back(offset);
            const size_t cut = at.size() <= cuts.size() ? (size_t)cuts[at.size() - 1] : n;
            // What is withheld was read already, so it is spoiled: only a later read makes it right.
            for (size_t k = cut; k < n; ++k) dst[k] = uint8_t(~big[(size_t)offset + k]);
            return cut;
        };
        const uint64_t before = format::FileReader::cut_reads();
        const size_t got = r.read(0, buf.data(), bytes);
        r.gives = nullptr;
        const std::string what = "a read of " + path.u8string() + " first cut to " + std::to_string(cuts[0]) + " bytes";
        require(got == bytes && std::memcmp(buf.data(), big.data(), bytes) == 0, what + " does not give the file's bytes");
        require(at == offsets, what + " went on at another offset");
        require(format::FileReader::cut_reads() == before + cuts.size(), what + " is not counted a cut at a time");
    };
    run({g, g}, {0, g, 2 * g});
    if (!r.direct()) {
        run({g + part, g + part}, {0, g + part, 2 * (g + part)});
        run({part, part}, {0, part, 2 * part});
        return;
    }
    run({g + part, g + part}, {0, g, 2 * g});
    run({part, part}, {0, 0, 0});
    // The bytes of issue 2286 are [3584, 3808) of a granule of 4096.
    for (const uint64_t cut : {uint64_t(288), uint64_t(3584), uint64_t(3808)}) run({g + cut, cut}, {0, g, g});
    // Reads that end inside their first granule count in a row only: these are as many as end a read, with a whole granule between them.
    run({part, part, g, part, part}, {0, 0, 0, g, g, g});
    r.gives = [&](uint64_t, uint8_t*, size_t) { return (size_t)part; };
    require(r.read(0, buf.data(), bytes) == part, "a direct read that gets no further does not end");
    r.gives = nullptr;
}

#if defined(__linux__)
// Memory behind `bytes` from `p`, by the Rss and Swap of its mappings: a page entry that holds no memory of the process, as one of the kernel's shared zero page, does not count, though mincore counts it.
size_t resident_bytes(const void* p, size_t bytes) {
    const auto smaps = core::detail::read_text("/proc/self/smaps");
    require(smaps.has_value(), "cannot read /proc/self/smaps");
    const uint64_t first = (uintptr_t)p, last = first + bytes;
    size_t kb = 0, mappings = 0;
    bool inside = false;
    core::detail::each_line(*smaps, [&](std::string_view line) {
        std::string_view f[3];
        const size_t n = core::detail::fields(line, f, 3);
        if (!n) return;
        if (f[0].back() != ':') {
            const std::string span(f[0]);
            const size_t dash = span.find('-');
            require(dash != std::string::npos, "a mapping's line without its range");
            inside = std::stoull(span, nullptr, 16) < last && std::stoull(span.substr(dash + 1), nullptr, 16) > first;
            mappings += inside;
        } else if (inside && (f[0] == "Rss:" || f[0] == "Swap:")) {
            kb += std::stoull(std::string(f[1]));
        }
    });
    require(mappings > 0, "no mapping covers the range");
    return kb * 1024;
}
#endif

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::runtime_error("usage: llmx-file-reader-test DIRECTORY");
        const std::filesystem::path dir = std::filesystem::u8path(argv[1]);
        std::filesystem::create_directories(dir);

        const core::HostPages pages(1);
        require(pages.size() == core::page_size() && (uintptr_t)pages.data() % core::page_size() == 0, "host pages are not whole aligned pages");
        core::HostPages moved(3 * core::page_size() + 1);
        require(moved.size() == 4 * core::page_size(), "host pages were not rounded up to whole pages");
        uint8_t* held = moved.data();
        core::HostPages taken(std::move(moved));
        require(taken.data() == held && !moved.data() && !moved.size(), "moving host pages did not hand them over");

        // A size past the largest whole number of pages a size_t holds has no whole-page rounding: owned pages and a reservation both refuse it by name rather than wrap it to nothing.
        // The largest size that rounds is itself a whole number of pages, so it is not refused as a size, and the operating system refuses to give it.
        {
            const size_t page = core::page_size();
            const auto make = [](bool reserve, size_t bytes) { return reserve ? core::HostPages::reserved(bytes) : core::HostPages(bytes); };
            for (const bool reserve : {false, true}) {
                const std::string what = reserve ? "a reservation of " : "host pages of ";
                for (const size_t bytes : {SIZE_MAX, SIZE_MAX - page + 2}) {
                    std::string refused;
                    try { make(reserve, bytes); } catch (const std::length_error& e) { refused = e.what(); }
                    require(refused.find(std::to_string(bytes)) != std::string::npos, what + std::to_string(bytes) + " bytes was not refused by its size");
                }
                bool os_refused = false;
                try { make(reserve, SIZE_MAX - page + 1); } catch (const std::runtime_error&) { os_refused = true; }
                require(os_refused, what + std::to_string(SIZE_MAX - page + 1) + " bytes was given");
            }
        }

        // Reserved pages: address space rounded to pages, memory for a committed range only, which may start and end inside a page and be committed again, and back to the reservation on decommit.
        {
            const size_t page = core::page_size();
            const core::HostPages none = core::HostPages::reserved(0);
            require(!none.data() && !none.size(), "an empty reservation holds address space");
            core::HostPages r = core::HostPages::reserved(5 * page + 1);
            require(r.data() && r.size() == 6 * page && (uintptr_t)r.data() % page == 0, "a reservation is not whole aligned pages");
            r.commit(page - 1, 2);
            r.data()[page - 1] = 7;
            r.data()[page] = 9;
            r.commit(page - 1, page + 2);
            r.data()[2 * page] = 11;
            require(r.data()[page - 1] == 7 && r.data()[page] == 9 && r.data()[2 * page] == 11, "committing a range again lost what it held");
            for (const auto& [off, len] : std::vector<std::pair<size_t, size_t>>{{r.size(), 1}, {0, r.size() + 1}}) {
                bool outside = false;
                try { r.commit(off, len); } catch (const std::logic_error&) { outside = true; }
                require(outside, "a commit outside the reservation was taken");
            }
            r.decommit(page / 2, 2 * page);   // gives back the one whole page inside, keeping the two it covers in part
            require(r.data()[page - 1] == 7 && r.data()[2 * page] == 11, "a decommit took a page it covers only in part");
            r.commit(page, page);
            require(std::all_of(r.data() + page, r.data() + 2 * page, [](uint8_t b) { return b == 0; }), "a page committed again after a decommit kept the bytes it gave back");
            r.data()[page] = 3;
            require(r.data()[page] == 3, "a decommitted page could not be committed again");
            core::HostPages moved_r(std::move(r));
            require(moved_r.size() == 6 * page && !r.data(), "moving a reservation did not hand it over");
        }

#if defined(__linux__)
        // A decommit gives the memory back while the kernel still writes to the range, as a GPU driver does to the frames registered with it, and a range taken again at once keeps what is put there.
        // Reads of /dev/zero into the range stand in for the driver: the kernel faults the pages in for them and refuses them where there is no access.
        {
            const size_t page = core::page_size(), bytes = 1024 * page;
            core::HostPages r = core::HostPages::reserved(bytes);
            const int zero = open("/dev/zero", O_RDONLY | O_CLOEXEC);
            require(zero >= 0, "cannot open /dev/zero");
            std::atomic<bool> stop{false}, hold{false}, held{false};
            std::atomic<uint64_t> written{0};
            std::thread writer([&] {
                while (!stop) {
                    held = hold.load();
                    if (held) std::this_thread::yield();
                    else if (read(zero, r.data(), bytes) == (ssize_t)bytes) ++written;
                }
            });
            const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(60);
            bool writes = true;
            const auto until = [&](const auto& done) {
                while (writes && !done()) {
                    std::this_thread::yield();
                    writes = std::chrono::steady_clock::now() < end;
                }
            };
            // Two whole reads after the commit, the second begun after it, so every page has been written when the range is given back.
            const auto filled = [&] {
                r.commit(0, bytes);
                const uint64_t seen = written;
                until([&] { return written >= seen + 2; });
            };
            const auto left = [&](const auto& give_back, int rounds) {
                size_t kept = 0;
                for (int i = 0; i < rounds && writes; ++i) {
                    filled();
                    give_back();
                    kept += resident_bytes(r.data(), bytes);
                }
                return kept;
            };
            const auto damaged = [&](const auto& beside, int rounds) {
                // A value of its own for every word, so one page in another's place is seen.
                const size_t words = bytes / sizeof(uint32_t);
                uint32_t* const data = reinterpret_cast<uint32_t*>(r.data());
                const auto value = [&](int round, size_t k) { return uint32_t(size_t(round) * words + k + 1); };
                int bad = 0;
                for (int i = 0; i < rounds && writes; ++i) {
                    filled();
                    r.decommit(0, bytes);
                    hold = true;
                    until([&] { return held.load(); });
                    r.commit(0, bytes);
                    for (size_t k = 0; k < words; ++k) data[k] = value(i, k);
                    beside();
                    std::this_thread::sleep_for(std::chrono::milliseconds(20));
                    bool good = true;
                    for (size_t k = 0; k < words; ++k) good = good && data[k] == value(i, k);
                    bad += !good;
                    hold = false;
                    until([&] { return !held.load(); });
                }
                return bad;
            };
            const size_t whole = left([&] { r.decommit(0, bytes); }, 50);
            const int lost = damaged([] {}, 25);
            // The checks see a decommit that does nothing, one that leaves a page, and a page taken away after the range was taken again.
            const size_t nothing = left([] {}, 2), part = left([&] { r.decommit(0, bytes - page); }, 2);
            const int late = damaged([&] { madvise(r.data() + page, page, MADV_DONTNEED); }, 2);
            stop = true;
            writer.join();
            close(zero);
            require(writes, "the kernel wrote nothing into a committed range in 60 s");
            require(whole == 0, "50 decommits under the kernel's writes left " + std::to_string(whole) + " bytes of memory");
            require(lost == 0, std::to_string(lost) + " of 25 ranges taken again after a decommit lost what was put there");
            require(nothing >= 2 * bytes, "a decommit that does nothing was not seen: " + std::to_string(nothing) + " bytes left");
            require(part >= 2 * page, "a decommit that leaves a page was not seen: " + std::to_string(part) + " bytes left");
            require(late == 2, "a page taken away after the range was taken again was not seen");
        }
#endif

        // The large pages of a /proc/self/smaps text: those of the mappings that start inside the range alone, a device's and a file's mapping lines read as others.
        {
            const std::string smaps =
                "7f0000000000-7f0000400000 rw-p 00000000 00:00 0 \nSize:               4096 kB\nAnonHugePages:      4096 kB\nVmFlags: rd wr hg\n"
                "7f0000600000-7f0000900000 rw-p 00000000 00:00 0 \nSize:               3072 kB\nAnonHugePages:      2048 kB\nVmFlags: rd wr\n"
                "7f0000900000-7f0000a00000 r--p 00000000 08:01 42   /usr/lib/libc.so.6\nAnonHugePages:         0 kB\n"
                "7f0000c00000-7f0001000000 rw-p 00000000 00:00 0 [heap]\nAnonHugePages:      2048 kB\n";
            const uint64_t at = 0x7f0000000000;
            const size_t mb = size_t(1) << 20;
            require(core::large_page_bytes(smaps, at, at + 16 * mb) == 8 * mb && core::large_page_bytes(smaps, at + 1, at + 12 * mb) == 2 * mb && core::large_page_bytes(smaps, at + 16 * mb, at + 32 * mb) == 0 &&
                        core::large_page_bytes("", at, at + mb) == 0,
                    "the large pages of a mapping text were not those of the range");
        }

        // A file of several granules, the file system's larger than 1 MiB included, and an odd tail.
        size_t largest = 1024 * 1024;
        {
            const auto probe = dir / "file-reader-probe.bin";
            save(probe, pattern(4096));
            largest = std::max(largest, format::FileReader(probe.u8string()).granule());
            try { largest = std::max(largest, format::FileReader(probe.u8string(), true).granule()); } catch (const format::DirectUnavailable&) {}
        }
        const auto big = pattern(3 * largest + 4097);
        const auto path = dir / "file-reader-big.bin";
        save(path, big);
        {
            const format::FileReader r(path.u8string());
            require(r.size() == big.size(), "the reader gives the wrong size");
            require(r.granule() >= core::page_size() && r.granule() % core::page_size() == 0, "the granule is not a multiple of the page");
            core::HostPages buf(big.size() + r.granule());
            for (const auto& [off, len] : std::vector<std::pair<uint64_t, size_t>>{
                     {0, big.size()}, {0, r.granule()}, {r.granule(), 2 * r.granule()}, {1, 1}, {4095, 4098}, {big.size() - 1, 1}}) {
                const size_t n = r.read(off, buf.data(), len);
                require(n == len && std::memcmp(buf.data(), big.data() + off, len) == 0,
                        "a read of " + std::to_string(len) + " bytes at " + std::to_string(off) + " differs from the file");
            }
            // Past the end: short by what the file lacks, and nothing at or beyond it.
            require(r.read(big.size() - 10, buf.data(), 4096) == 10 && std::memcmp(buf.data(), big.data() + big.size() - 10, 10) == 0,
                    "a read past the end is not short by what the file lacks");
            require(r.read(big.size(), buf.data(), 4096) == 0 && r.read(big.size() + 4096, buf.data(), 1) == 0,
                    "a read at or past the end returned bytes");
            // Eight threads at once, each its own stripe, several times over.
            const size_t stripe = big.size() / 8;
            std::vector<std::thread> threads;
            std::vector<int> ok(8, 0);
            for (size_t t = 0; t < 8; ++t) {
                threads.emplace_back([&, t] {
                    core::HostPages mine(stripe + 4096);
                    int good = 0;
                    for (int round = 0; round < 16; ++round) {
                        const uint64_t off = t * stripe + (uint64_t)round * 7;
                        const size_t len = stripe - (size_t)round * 7;
                        good += r.read(off, mine.data(), len) == len && std::memcmp(mine.data(), big.data() + off, len) == 0;
                    }
                    ok[t] = good;
                });
            }
            for (auto& th : threads) th.join();
            for (int good : ok) require(good == 16, "a concurrent read differs from the file");
            // Memory reserved without pages makes the system refuse the read.
            const core::HostPages none = core::HostPages::reserved(4096);
#if defined(_WIN32)
            const std::string code = "(error " + std::to_string(ERROR_NOACCESS) + ")";
#else
            const std::string code = "(error " + std::to_string(EFAULT) + ")";
#endif
            std::string said;
            try { r.read(4096, none.data(), 4096); } catch (const std::runtime_error& e) { said = e.what(); }
            require(said.find(path.u8string() + ": 4096 bytes at offset 4096: ") != std::string::npos && said.find(code) != std::string::npos,
                    "a refused read does not name its file, offset, length and system error: " + said);
        }
        // The retry rule, through the reader's test hook: errors injected before each system read, whose offsets and lengths it records.
        {
            format::FileReader r(path.u8string());
            const size_t g = r.granule();
            core::HostPages buf(64 * g);
            std::vector<size_t> lengths;
            const auto refused = [&](unsigned long code) {
                std::string said;
                try { r.read(g, buf.data(), 64 * g); } catch (const std::runtime_error& e) { said = e.what(); }
                require(said.find(path.u8string() + ": ") != std::string::npos && said.find(" at offset " + std::to_string(g) + ": ") != std::string::npos &&
                            said.find("(error " + std::to_string(code) + ")") != std::string::npos,
                        "a refused read does not name its file, offset and code " + std::to_string(code) + ": " + said);
            };
#if defined(_WIN32)
            // Lacking resources for more than 4 granules, a read halves its length on the granule until one goes through, and the bytes are the file's.
            for (const unsigned long code : {(unsigned long)ERROR_NO_SYSTEM_RESOURCES, (unsigned long)ERROR_WORKING_SET_QUOTA}) {
                lengths.clear();
                r.fault = [&](uint64_t, size_t bytes) { lengths.push_back(bytes); return bytes > 4 * g ? code : 0ul; };
                require(r.read(g, buf.data(), 64 * g) == 64 * g && std::memcmp(buf.data(), big.data() + g, 64 * g) == 0,
                        "a read retried shorter after error " + std::to_string(code) + " differs from the file");
                require(lengths.size() >= 5 && lengths[0] == 64 * g && lengths[1] == 32 * g && lengths[2] == 16 * g && lengths[3] == 8 * g && lengths[4] == 4 * g,
                        "a read refused for lack of resources did not halve its length on the granule");
            }
            // At one granule it waits for the resources a bounded number of times, then succeeds or names the error.
            int left = 3;
            r.fault = [&](uint64_t, size_t) { return left-- > 0 ? (unsigned long)ERROR_NO_SYSTEM_RESOURCES : 0ul; };
            require(r.read(g, buf.data(), g) == g && std::memcmp(buf.data(), big.data() + g, g) == 0, "a read that waited for resources differs from the file");
            lengths.clear();
            r.fault = [&](uint64_t, size_t bytes) { lengths.push_back(bytes); return (unsigned long)ERROR_NO_SYSTEM_RESOURCES; };
            refused(ERROR_NO_SYSTEM_RESOURCES);
            require(lengths.size() == 7 + format::FileReader::kResourceWaits && lengths.back() == g, "a read lacking resources was not retried a bounded number of times");
            // Any other error fails at once.
            lengths.clear();
            r.fault = [&](uint64_t, size_t bytes) { lengths.push_back(bytes); return (unsigned long)ERROR_CRC; };
            refused(ERROR_CRC);
            require(lengths.size() == 1, "a read was retried after an error that is not a lack of resources");
#else
            lengths.clear();
            r.fault = [&](uint64_t, size_t bytes) { lengths.push_back(bytes); return (unsigned long)EIO; };
            refused(EIO);
            require(lengths.size() == 1, "a read was retried after an error");
#endif
        }
        {
            format::FileReader r(path.u8string());
            cut_short(path, big, r);
        }
        // Tiny and empty files.
        for (size_t bytes : {size_t(0), size_t(1), size_t(7)}) {
            const auto small = pattern(bytes);
            const auto p = dir / ("file-reader-" + std::to_string(bytes) + ".bin");
            save(p, small);
            const format::FileReader r(p.u8string());
            core::HostPages buf(4096);
            require(r.size() == bytes && r.read(0, buf.data(), 4096) == bytes && (!bytes || std::memcmp(buf.data(), small.data(), bytes) == 0),
                    "a " + std::to_string(bytes) + "-byte file did not read whole");
        }
        bool refused = false;
        try { format::FileReader r((dir / "file-reader-missing.bin").u8string()); } catch (const std::runtime_error&) { refused = true; }
        require(refused, "a missing file was opened");
        // Direct reads where this file system takes them: aligned ranges read the file, a read rounded up past the end is short by what the file lacks, and a misaligned request is refused rather than served.
        // Where it does not, opening for direct reads says so.
        try {
            format::FileReader r(path.u8string(), true);
            const size_t g = r.granule();
            require(r.direct() && g >= core::page_size() && g % core::page_size() == 0, "the direct granule is not a multiple of the page");
            core::HostPages buf(big.size() + 2 * g);
            require(r.read(0, buf.data(), 2 * g) == 2 * g && std::memcmp(buf.data(), big.data(), 2 * g) == 0, "a direct read differs from the file");
            const uint64_t last = big.size() / g * g;
            const size_t tail = big.size() - size_t(last);
            require(r.read(last, buf.data(), g) == tail && std::memcmp(buf.data(), big.data() + last, tail) == 0,
                    "a direct read rounded past the end is not short by what the file lacks");
            for (const auto& [off, len, at] : std::vector<std::tuple<uint64_t, size_t, size_t>>{{1, g, 0}, {0, g + 1, 0}, {0, g, 1}}) {
                bool misaligned = false;
                try { r.read(off, buf.data() + at, len); } catch (const std::logic_error&) { misaligned = true; }
                require(misaligned, "a misaligned direct read was served");
            }
            cut_short(path, big, r);
            std::cout << "file-reader: direct reads, granule " << g << "\n";
        } catch (const format::DirectUnavailable& e) {
            require(std::string(e.what()).find(path.u8string()) != std::string::npos, "a direct refusal does not name its file");
            std::cout << "file-reader: direct reads refused here: " << e.what() << "\n";
        }
        // A load is quicker around the cache on ZFS records of a few KiB alone and where that cache cannot hold it, and a file the system says nothing about is read through it.
        require(format::quicker_around(true, 4096, 101, 100) && format::quicker_around(true, 8192, 101, 100), "a load of ZFS records of a few KiB its cache cannot hold is read through it");
        require(!format::quicker_around(true, 4096, 100, 100) && !format::quicker_around(true, 4096, 101, std::nullopt), "a load the cache may hold is read around it");
        require(!format::quicker_around(true, 16384, 101, 100) && !format::quicker_around(true, size_t(1) << 20, 101, 100) && !format::quicker_around(true, 0, 101, 100) &&
                    !format::quicker_around(false, 4096, 101, 100),
                "a file quicker through the cache is read around it");
        require(!format::quicker_around((dir / "file-reader-missing.bin").u8string(), SIZE_MAX), "a missing file is read around the cache");
        // A file's SHA-256 (format::file_sha256) is the digest of its bytes, over pieces of 64 MiB and for an empty file; the cache (format::cached_file_sha256) returns its value while the file's stamp holds and reads the file again once it changes.
        {
            const std::filesystem::path file = dir / "digested.bin", cache = dir / "digests";
            std::filesystem::remove_all(cache);
            const std::vector<uint8_t> bytes = pattern((size_t(64) << 20) + 12345);
            save(file, bytes);
            core::Sha want(true);
            want.update(bytes.data(), bytes.size());
            require(format::file_sha256(file.u8string()) == want.hex(), "a file's SHA-256 is not the digest of its bytes");
            const std::filesystem::path empty = dir / "empty.bin";
            save(empty, {});
            require(format::file_sha256(empty.u8string()) == core::Sha(true).hex(), "an empty file's SHA-256 is not the empty digest");
            require(format::cached_file_sha256(cache.u8string(), file.u8string()) == want.hex(), "a digest computed for the cache differs");
            std::filesystem::path entry;
            for (const auto& e : std::filesystem::directory_iterator(cache)) entry = e.path();
            require(!entry.empty(), "the digest was not cached");
            std::string text;
            {
                std::ifstream in(entry, std::ios::binary);
                text.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
            }
            const std::string planted(64, 'a');
            const size_t at = text.rfind(want.hex());
            require(at != std::string::npos, "the cached entry does not hold the digest");
            text.replace(at, 64, planted);
            {
                std::ofstream out(entry, std::ios::binary | std::ios::trunc);
                out << text;
            }
            require(format::cached_file_sha256(cache.u8string(), file.u8string()) == planted, "a cached digest was not used while the file's stamp held");
            std::vector<uint8_t> changed = bytes;
            changed.push_back(7);
            save(file, changed);
            core::Sha again(true);
            again.update(changed.data(), changed.size());
            require(format::cached_file_sha256(cache.u8string(), file.u8string()) == again.hex(), "a changed file's digest was taken from the cache");
            require(format::cached_file_sha256(cache.u8string(), file.u8string()) == again.hex(), "the changed file's digest was not cached");
            std::filesystem::remove(file);
            std::filesystem::remove(empty);
        }
        // A stop set before the call, and one set as the first piece of a file of 2 GiB of holes is read, each end it with an error and cache nothing; the next call without one reads it whole and caches it.
        {
            const std::filesystem::path file = dir / "stopped.bin", cache = dir / "stopped-digests";
            std::filesystem::remove_all(cache);
            save(file, {});
            std::filesystem::resize_file(file, uint64_t(2) << 30);
            const auto stopped = [&](std::atomic<bool>& stop, uint64_t pieces, const std::string& what) {
                uint64_t read = 0;
                try {
                    (void)format::cached_file_sha256(cache.u8string(), file.u8string(), &stop, [&](uint64_t) { ++read, stop = true; });
                    require(false, what + ": the digest ran to its end");
                } catch (const std::runtime_error& e) {
                    require(std::string(e.what()).find("was stopped before its end") != std::string::npos, what + ": " + e.what());
                }
                require(read == pieces, what + ": the digest read " + std::to_string(read) + " pieces");
                require(!std::filesystem::exists(cache) || std::filesystem::is_empty(cache), what + ": a digest was cached");
            };
            std::atomic<bool> before{true};
            stopped(before, 0, "a stop set before the digest");
            std::atomic<bool> during{false};
            stopped(during, 1, "a stop set while the digest reads");
            const std::string whole = format::cached_file_sha256(cache.u8string(), file.u8string());
            require(whole == format::file_sha256(file.u8string()), "a digest after a stopped one is not the file's");
            require(std::filesystem::exists(cache) && !std::filesystem::is_empty(cache), "a digest after a stopped one was not cached");
            std::filesystem::remove(file);
        }
        std::cout << "file-reader: " << checks << " checks passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "file-reader: " << e.what() << '\n';
        return 1;
    }
}
