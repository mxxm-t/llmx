// format::ReadQueue: reads land whole and go around the file cache on the granule, a waiting pull goes first piece by piece and never waits for a prompt's threads, and the link counts reads at once.
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "core/host_memory.hpp"
#include "format/file_reader.hpp"
#include "format/read_queue.hpp"

namespace {

int checks = 0;

void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
    ++checks;
}

using Queue = format::ReadQueue;
constexpr size_t kPiece = 4096, kBytes = 64 * kPiece;

std::vector<uint8_t> make_file(const std::filesystem::path& path, size_t size = kBytes) {
    std::vector<uint8_t> bytes(size);
    uint32_t x = 20261220;
    for (uint8_t& b : bytes) x = x * 1664525u + 1013904223u, b = uint8_t(x >> 24);
    std::ofstream(path, std::ios::binary).write((const char*)bytes.data(), (std::streamsize)bytes.size());
    return bytes;
}

// Every read lands whole whatever its offset and length, many at once, and the link counts their pieces.
void reads_land_whole(const format::FileReader& file, const std::vector<uint8_t>& bytes) {
    Queue q(4, 4, kPiece);
    std::vector<std::vector<uint8_t>> to(12);
    std::atomic<int> ok{0};
    std::vector<Queue::Id> ids;
    for (size_t i = 0; i < to.size(); ++i) {
        const size_t at = i * 4099 + 7, len = 3 * kPiece + 5 + i * 11;
        to[i].assign(len, 0);
        ids.push_back(q.submit(i % 2 ? Queue::Class::demand : Queue::Class::prompt, file, at, to[i].data(), len, [&](bool good) { ok += good; }));
    }
    for (const Queue::Id id : ids) q.wait(id);
    require(ok == int(to.size()), "a read did not end well");
    for (size_t i = 0; i < to.size(); ++i) {
        require(std::equal(to[i].begin(), to[i].end(), bytes.begin() + (i * 4099 + 7)), "a read did not land its file's bytes");
    }
    require(q.link().uses() == 12 * 4 && q.link().peak() >= 1 && q.link().peak() <= 8 && q.link().busy_ns() > 0,
            "the link did not count the reads' pieces, or more ran at once than the two depths");
    bool refused = false;
    try {
        q.submit(Queue::Class::demand, file, kBytes - 16, to[0].data(), 64, [](bool) {});
    } catch (const std::exception&) {
        refused = true;
    }
    require(refused, "a read past the file's end was taken");
}

// The granule of reads around the cache of the file's system, or 0 where it takes none and the queue reads through the cache.
size_t direct_granule(const std::string& path) {
    try {
        return format::FileReader(path, true).granule();
    } catch (const format::DirectUnavailable&) {
        return 0;
    }
}

// Reads go around the file cache in pieces cut on the granule: one in step with its pages copies only its two ends, any other is copied whole, and a prompt's reads run up to the queue's depth.
void reads_go_around(const format::FileReader& file, const std::vector<uint8_t>& bytes, size_t granule) {
    require(Queue::kPiece == size_t(4) << 20 && Queue::kDemand == 4 && Queue::kPrompt == 12, "the queue's piece is not 4 MiB, or its depths are not 4 and 12");
    const bool direct = granule != 0;
    const size_t page = core::page_size(), g = direct ? granule : page;
    require(g % page == 0, "the granule is not whole pages");
    Queue q(1, 8, 2 * g);
    core::HostPages mem(4 * (8 * g + page));
    const auto run = [&](uint64_t at, uint8_t* to, size_t len) {
        const Queue::Counts before = q.counts();
        bool good = false;
        q.wait(q.submit(Queue::Class::prompt, file, at, to, len, [&](bool ok) { good = ok; }));
        require(good && std::equal(to, to + len, bytes.begin() + (std::ptrdiff_t)at), "a read around the cache did not land its file's bytes");
        Queue::Counts n = q.counts();
        n.direct -= before.direct, n.copied -= before.copied;
        return n;
    };
    const size_t len = 6 * g;
    // On the granule and on a page: nothing is copied.
    Queue::Counts n = run(2 * g, mem.data(), len);
    require(n.direct == (direct ? len : 0) && n.copied == 0, "a read on its granule and page was copied, or did not go around the cache");
    // Off the granule by 100 bytes with its memory 100 bytes into a page: only the two ends, under a granule each, are copied.
    n = run(2 * g + 100, mem.data() + 8 * g + page + 100, len);
    require(n.direct == (direct ? len : 0) && (direct ? n.copied == g : n.copied == 0), "a read in step with its pages copied more than its two ends");
    // Off the granule with its memory on a page: every byte is copied.
    n = run(2 * g + 100, mem.data() + 2 * (8 * g + page), len);
    require(n.direct == (direct ? len : 0) && n.copied == n.direct, "a read out of step with its pages was not copied whole");
    // A queue told to read through the cache reads no piece around it, and lands the same bytes.
    {
        Queue through(1, 8, 2 * g, false);
        bool good = false;
        through.wait(through.submit(Queue::Class::demand, file, 2 * g, mem.data(), len, [&](bool ok) { good = ok; }));
        const Queue::Counts c = through.counts();
        require(good && std::equal(mem.data(), mem.data() + len, bytes.begin() + (std::ptrdiff_t)(2 * g)) && !c.direct && !c.copied, "a queue told to read through the file cache read around it");
    }
    // The file's last bytes, which end off the granule.
    n = run(bytes.size() - 3 * g + 100, mem.data() + 3 * (8 * g + page) + 100, 3 * g - 100);
    require(n.direct == (direct ? 3 * g - 100 : 0), "the file's last bytes did not go around the cache");
    std::vector<std::vector<uint8_t>> to(12, std::vector<uint8_t>(8 * g));
    std::vector<Queue::Id> ids;
    for (auto& t : to) ids.push_back(q.submit(Queue::Class::prompt, file, 0, t.data(), t.size(), [](bool) {}));
    for (const Queue::Id id : ids) q.wait(id);
    require(q.link().peak() <= 8, "more pieces were read at once than a prompt's depth");
}

// Held in the ends of a prompt's reads, a prompt's threads leave a waiting pull its own: its read ends while they stand, and the prompt's next read does not.
void pull_never_waits_for_a_prompt(const format::FileReader& file) {
    std::mutex m;
    std::condition_variable cv;
    bool go = false;
    size_t held = 0;
    std::atomic<bool> pulled{false}, late{false};
    std::vector<uint8_t> a(kPiece), b(kPiece), c(3 * kPiece), d(kPiece);
    Queue q(1, 2, kPiece);
    const auto hold = [&](bool) {
        std::unique_lock<std::mutex> lock(m);
        ++held;
        cv.notify_all();
        cv.wait(lock, [&] { return go; });
    };
    std::vector<Queue::Id> ids = {q.submit(Queue::Class::prompt, file, 0, a.data(), a.size(), hold), q.submit(Queue::Class::prompt, file, 0, b.data(), b.size(), hold)};
    {
        std::unique_lock<std::mutex> lock(m);
        cv.wait(lock, [&] { return held == 2; });
    }
    ids.push_back(q.submit(Queue::Class::prompt, file, 0, d.data(), d.size(), [&](bool) { late = true; }));
    const Queue::Id pull = q.submit(Queue::Class::demand, file, 0, c.data(), c.size(), [&](bool ok) {
        std::lock_guard<std::mutex> lock(m);
        pulled = ok;
        cv.notify_all();
    });
    std::unique_lock<std::mutex> lock(m);
    const bool in_time = cv.wait_for(lock, std::chrono::seconds(10), [&] { return pulled.load(); });
    const bool early = late;
    go = true;
    lock.unlock();
    cv.notify_all();
    q.wait(pull);
    for (const Queue::Id id : ids) q.wait(id);
    require(in_time && !early && late, "a waiting pull's read waited for a prompt's threads, or a prompt took the pull's");
}

// With one thread a class, reads submitted together end by class, a prompt's piece starting only once no waiting pull has one left, and within a class the oldest first.
void classes_order_pieces(const format::FileReader& file) {
    Queue q(1, 1, kPiece);
    std::mutex m;
    std::vector<int> order;
    const auto note = [&](int who) {
        return [&, who](bool) {
            std::lock_guard<std::mutex> lock(m);
            order.push_back(who);
        };
    };
    std::vector<uint8_t> first(kPiece), p(kPiece), a(48 * kPiece), b(8 * kPiece);
    Queue::Id ip = 0, ia = 0, ib = 0;
    // The others are submitted from the end of the first read, which holds the demand class's one thread, so no piece of theirs starts before all are queued but the prompt's, submitted last.
    const Queue::Id start = q.submit(Queue::Class::demand, file, 0, first.data(), first.size(), [&](bool) {
        ia = q.submit(Queue::Class::demand, file, 0, a.data(), a.size(), note(0));
        ib = q.submit(Queue::Class::demand, file, 0, b.data(), b.size(), note(1));
        ip = q.submit(Queue::Class::prompt, file, 0, p.data(), p.size(), note(2));
    });
    q.wait(start);
    for (const Queue::Id i : {ia, ib, ip}) q.wait(i);
    // The prompt's piece may start with the pulls' last under way, so it is held only to end after the first pull.
    require(order.size() == 3 && order[0] == 0, "a prompt's read, or a younger pull, went before the oldest waiting pull");
    require(q.link().peak() <= 2 && q.link().uses() == 1 + 48 + 8 + 1, "the link did not count each piece once, or a class ran more than its depth");
}

// A forecast's read starts no piece beside one a pass waits for, a raised one goes with its new class, and a cancelled one ends unread; each read counts once in the class it began in.
void forecast_goes_last(const format::FileReader& file) {
    Queue q(1, 1, kPiece, true, 1);
    std::mutex m;
    std::vector<int> order;
    const auto note = [&](int who) {
        return [&, who](bool ok) {
            std::lock_guard<std::mutex> lock(m);
            order.push_back(ok ? who : -who);
        };
    };
    std::vector<uint8_t> first(kPiece), a(8 * kPiece), b(8 * kPiece), c(8 * kPiece), d(48 * kPiece);
    Queue::Id ids[4]{};
    bool cut = false, kept = true;
    // Submitted from the end of the first read with a waiting pull's queued before every other, so no forecast piece starts before all are queued.
    const Queue::Id start = q.submit(Queue::Class::demand, file, 0, first.data(), first.size(), [&](bool) {
        ids[0] = q.submit(Queue::Class::demand, file, 0, d.data(), d.size(), note(1));
        ids[1] = q.submit(Queue::Class::forecast, file, 0, a.data(), a.size(), note(2));
        ids[2] = q.submit(Queue::Class::forecast, file, 0, b.data(), b.size(), note(3));
        ids[3] = q.submit(Queue::Class::forecast, file, 0, c.data(), c.size(), note(4));
        q.raise(ids[2], Queue::Class::demand);
        cut = q.cancel(ids[3]);
        kept = q.cancel(ids[2]);
    });
    q.wait(start);
    for (const Queue::Id id : ids) q.wait(id);
    require(cut && !kept, "a forecast's read was not cancelled, or one a pull waits for was");
    require(order == std::vector<int>({-4, 1, 3, 2}), "the reads did not end cancelled first, then by class");
    const Queue::Counts n = q.counts();
    const auto of = [](const uint64_t* v, Queue::Class k) { return v[size_t(k)]; };
    require(n.dropped == c.size() && of(n.bytes, Queue::Class::forecast) == a.size() && of(n.started, Queue::Class::demand) == 3 && of(n.started, Queue::Class::prompt) == 0 && of(n.started, Queue::Class::forecast) == 1,
            "a dropped read's bytes were read, or a read counted in another class than it began in");
    require(of(n.waited_ns, Queue::Class::forecast) == of(n.waited_max, Queue::Class::forecast) && of(n.waited_max, Queue::Class::forecast) > 0, "a read's wait is not the time from its submit to its first piece");
}

// A read the queue's end cuts short between two pieces ends with false: `done(true)` means that every byte is there.
void end_cuts_reads_short(const format::FileReader& file, const std::vector<uint8_t>& bytes) {
    size_t cut = 0;
    for (int round = 0; round < 20; ++round) {
        std::vector<uint8_t> to(bytes.size());
        int ends = 0;
        bool whole = false;
        {
            Queue q(1, 1, 4096, false, 1);
            q.submit(Queue::Class::demand, file, 0, to.data(), to.size(), [&](bool ok) { ++ends, whole = ok; });
            while (!q.counts().bytes[size_t(Queue::Class::demand)]) std::this_thread::yield();
        }
        require(ends == 1, "a read under way at the queue's end did not end once");
        require(!whole || to == bytes, "a read the queue's end cut short ended as read whole");
        cut += !whole;
    }
    require(cut > 0, "no read was under way at the queue's end");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::runtime_error("usage: llmx-read-queue-test DIRECTORY");
        const std::filesystem::path dir = std::filesystem::u8path(argv[1]);
        std::filesystem::create_directories(dir);
        const std::vector<uint8_t> bytes = make_file(dir / "reads.bin");
        const format::FileReader file((dir / "reads.bin").u8string());
        reads_land_whole(file, bytes);
        // A file of 16 granules, whatever the granule of the directory's file system.
        const size_t granule = direct_granule(file.path());
        const std::vector<uint8_t> wide = make_file(dir / "wide.bin", 16 * std::max(granule, core::page_size()));
        reads_go_around(format::FileReader((dir / "wide.bin").u8string()), wide, granule);
        pull_never_waits_for_a_prompt(file);
        classes_order_pieces(file);
        forecast_goes_last(file);
        end_cuts_reads_short(file, bytes);
        std::cout << "read queue: " << checks << " checks passed, reads around the cache on a granule of " << granule << " bytes\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "read queue: " << e.what() << "\n";
        return 1;
    }
}
