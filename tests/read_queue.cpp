// format::ReadQueue: reads land whole and go around the file cache on the granule, a waiting pull goes first piece by piece and never waits for a prompt's threads, and the link counts reads at once.
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iostream>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "core/host_memory.hpp"
#include "core/nap.hpp"
#include "format/file_reader.hpp"
#include "format/read_queue.hpp"
#include "cut_reads.hpp"

namespace {

int checks = 0;

void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
    ++checks;
}

// A check declares its queue after the memory its reads write and what their ends use, so that the queue's threads end first, also where the check throws.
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
    std::vector<std::vector<uint8_t>> to(12);
    std::atomic<int> ok{0};
    Queue q(4, 4, kPiece);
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

#if defined(__linux__)
// The read calls this process has made, or 0 where the system does not say.
uint64_t read_calls() {
    std::ifstream io("/proc/self/io");
    for (std::string key; io >> key;)
        if (uint64_t v = 0; key == "syscr:" && io >> v) return v;
    return 0;
}

// A piece off the granule at both ends whose memory is in step with its pages takes one read call, not one for its middle and one for each end.
void piece_takes_one_call(const format::FileReader& file, const std::vector<uint8_t>& bytes, size_t g) {
    core::HostPages mem(6 * g);
    Queue q(1, 1, 4 * g);
    bool good = false;
    read_calls();
    const uint64_t start = read_calls(), before = read_calls(), own = before - start;
    q.wait(q.submit(Queue::Class::demand, file, 2 * g + 100, mem.data() + 100, 3 * g, [&](bool ok) { good = ok; }));
    const uint64_t took = read_calls() - before;
    require(good && std::equal(mem.data() + 100, mem.data() + 100 + 3 * g, bytes.begin() + (std::ptrdiff_t)(2 * g + 100)), "a piece read in one call did not land its file's bytes");
    require(!before || took == own + 1, "a piece off its granule took " + std::to_string(took - own) + " read calls and not 1");
}

// A piece off the granule whose one call its memory refuses, or the system cuts short, comes whole through the window in one more call.
void piece_with_ends_falls_back_whole(const std::string& path, const std::vector<uint8_t>& bytes, size_t g) {
    const auto run = [&](format::FileReader& file, const size_t& calls, const std::string& how) {
        core::HostPages mem(6 * g);
        Queue q(1, 1, 4 * g);
        bool good = false;
        q.wait(q.submit(Queue::Class::demand, file, 2 * g + 100, mem.data() + 100, 3 * g, [&](bool ok) { good = ok; }));
        require(good && std::equal(mem.data() + 100, mem.data() + 100 + 3 * g, bytes.begin() + (std::ptrdiff_t)(2 * g + 100)), "a piece " + how + " did not land its file's bytes");
        require(calls == 2, "a piece " + how + " took " + std::to_string(calls) + " calls and not 2");
        require(q.counts().copied == 3 * g, "a piece " + how + " does not count as copied whole");
    };
    const auto refused_by_its_memory = [&] {
        format::FileReader file(path, true);
        size_t calls = 0;
        std::set<uint64_t> refused;
        // The first read of more than a granule at each offset is the one into the caller's memory.
        file.fault = [&](uint64_t offset, size_t n) -> unsigned long { return ++calls, n > g && refused.insert(offset).second ? EFAULT : 0; };
        run(file, calls, "refused by its memory");
    };
    const auto cut_short = [&] {
        format::FileReader file(path, true);
        size_t calls = 0;
        file.fault = [&](uint64_t, size_t) -> unsigned long { return ++calls, 0; };
        file.gives = [&](uint64_t, uint8_t*, size_t n) { return calls == 1 && n > g ? core::page_size() : n; };
        const uint64_t before = format::FileReader::cut_reads();
        run(file, calls, "cut short");
        require(format::FileReader::cut_reads() == before + 1, "a piece cut short in its one call is not counted as one cut read");
    };
    refused_by_its_memory();
    cut_short();
}
#endif

// Reads go around the file cache in pieces cut on the granule: one in step with its pages copies its ends alone, any other is copied whole, and a prompt's reads run up to the queue's depth.
void reads_go_around(const format::FileReader& file, const std::vector<uint8_t>& bytes, size_t granule) {
    require(Queue::kPiece == size_t(4) << 20 && Queue::kDemand == 4 && Queue::kPrompt == 12, "the queue's piece is not 4 MiB, or its depths are not 4 and 12");
    const bool direct = granule != 0;
    const size_t page = core::page_size(), g = direct ? granule : page;
    require(g % page == 0, "the granule is not whole pages");
    core::HostPages mem(4 * (8 * g + page));
    Queue q(1, 8, 2 * g);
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
    // Off the granule by 100 bytes with its memory 100 bytes into a page: only the two ends are copied on Linux, elsewhere the first and the last piece whole.
    n = run(2 * g + 100, mem.data() + 8 * g + page + 100, len);
#if defined(__linux__)
    const size_t ends = g;
#else
    const size_t ends = 2 * g;
#endif
    require(n.direct == (direct ? len : 0) && n.copied == (direct ? ends : 0), "a read in step with its pages copied more than its ends");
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

// Reads the system cuts short inside a granule, what they withhold spoiled: every byte is the file's by the time `done` runs, for reads in step with their pages and through a window (issue 2286).
void cut_reads_land_whole(const std::string& path, const std::vector<uint8_t>& bytes, size_t granule) {
    for (const bool direct : {false, true}) {
        if (direct && !granule) continue;
        format::FileReader file(path, direct);
        CutReads cut(file);
        const size_t page = core::page_size(), g = std::max(granule, page), len = 7 * g - 700;
        require(bytes.size() > g + 4064 + len, "the fixture is too short for the cut reads");
        core::HostPages mem(8 * g + 2 * page);
        Queue q(2, 8, 4 * g, false);
        for (const size_t from : {size_t(0), size_t(288), size_t(1312), size_t(3584), size_t(3808)})
            for (const size_t to : {from % page, size_t(0), size_t(64), size_t(2784)})
                for (int round = 0; round < 8; ++round) {
                    std::memset(mem.data(), 0x5A, mem.size());
                    bool good = false, whole = false;
                    q.wait(q.submit(Queue::Class::demand, file, g + from, mem.data() + to, len, [&](bool ok) {
                        good = ok, whole = std::equal(mem.data() + to, mem.data() + to + len, bytes.begin() + (std::ptrdiff_t)(g + from));
                    }));
                    require(good && whole, "a read cut short was published without its file's bytes, from " + std::to_string(from) + " past a granule to " + std::to_string(to) + " past a page" + (direct ? ", direct" : ""));
                }
        require(cut.cuts > 100, "the reads were not cut short");
    }
}

// Memory the system reads no file into directly, as a device's mapped memory, still gets every byte: the refused pieces go through the thread's window and count as copied.
void refused_memory_reads_through_the_window(const std::string& path, const std::vector<uint8_t>& bytes, size_t granule) {
    if (!granule) return;
    format::FileReader file(path, true);
    std::mutex m;
    std::set<uint64_t> refused;
    // The first read at each offset is the one into the caller's memory, and the next there the window's.
    file.fault = [&](uint64_t offset, size_t) -> unsigned long {
        const std::lock_guard<std::mutex> lock(m);
#if defined(_WIN32)
        return refused.insert(offset).second ? ERROR_NOACCESS : ERROR_SUCCESS;
#else
        return refused.insert(offset).second ? EFAULT : 0;
#endif
    };
    const size_t len = 6 * granule;
    core::HostPages mem(len);
    bool good = false;
    Queue q(1, 8, 2 * granule);
    q.wait(q.submit(Queue::Class::demand, file, 2 * granule, mem.data(), len, [&](bool ok) { good = ok; }));
    require(!refused.empty(), "no read went straight into the memory the check refuses");
    require(good, "a direct read into memory the system refuses failed instead of going through the window");
    require(std::equal(mem.data(), mem.data() + len, bytes.begin() + (std::ptrdiff_t)(2 * granule)), "a read the memory refused did not land its file's bytes");
    require(q.counts().direct == len && q.counts().copied == len, "the pieces the memory refused do not count as copied");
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

// Guesses held in their ends take every thread of their class, and a waiting pull's read and a guess raised to one still go; the raised one's wait counts from the raise, when a pass began to need it.
void pull_never_waits_for_a_guess(const format::FileReader& file) {
    std::mutex m;
    std::condition_variable cv;
    bool go = false;
    size_t held = 0, pulled = 0;
    std::vector<uint8_t> a(kPiece), b(kPiece), c(3 * kPiece), d(3 * kPiece);
    Queue q(1, 1, kPiece, true, 2);
    const auto hold = [&](bool) {
        std::unique_lock<std::mutex> lock(m);
        ++held;
        cv.notify_all();
        cv.wait(lock, [&] { return go; });
    };
    const auto count = [&](bool ok) {
        std::lock_guard<std::mutex> lock(m);
        pulled += ok;
        cv.notify_all();
    };
    const Queue::Id guesses[] = {q.submit(Queue::Class::forecast, file, 0, a.data(), a.size(), hold), q.submit(Queue::Class::forecast, file, 0, b.data(), b.size(), hold)};
    const Queue::Id raised = q.submit(Queue::Class::forecast, file, 0, d.data(), d.size(), count);
    std::unique_lock<std::mutex> lock(m);
    cv.wait(lock, [&] { return held == 2; });
    lock.unlock();
    const auto t0 = std::chrono::steady_clock::now();
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    const auto t1 = std::chrono::steady_clock::now();
    q.raise(raised, Queue::Class::demand);
    const Queue::Id pull = q.submit(Queue::Class::demand, file, 0, c.data(), c.size(), count);
    lock.lock();
    const bool in_time = cv.wait_for(lock, std::chrono::seconds(10), [&] { return pulled == 2; });
    go = true;
    lock.unlock();
    cv.notify_all();
    for (const Queue::Id id : {guesses[0], guesses[1], raised, pull}) q.wait(id);
    require(in_time, "a waiting pull's read, or a guess raised to one, waited for the guesses' threads");
    const std::chrono::nanoseconds idle = t1 - t0, since = std::chrono::steady_clock::now() - t1;
    const uint64_t most = q.counts().waited_max[size_t(Queue::Class::demand)];
    require(most <= uint64_t(since.count()), "a raised read counts " + std::to_string(most / 1000000) + " ms as waited for, " + std::to_string(idle.count() / 1000000) + " of them from before any pass needed it");
}

// With one thread a class, reads submitted together end by class, a prompt's piece starting only once no waiting pull has one left, and within a class the oldest first.
void classes_order_pieces(const format::FileReader& file) {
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
    Queue q(1, 1, kPiece);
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

// A wait calls what goes on beside it until the read ended or no more is left, without the queue's lock.
void wait_goes_on(const format::FileReader& file) {
    std::atomic<bool> hold{true};
    std::vector<uint8_t> to(kPiece);
    Queue q(1, 1, kPiece);
    const auto held = [&] { return q.submit(Queue::Class::demand, file, 0, to.data(), to.size(), [&](bool) { while (hold) std::this_thread::yield(); }); };
    int calls = 0;
    q.wait(held(), [&] {
        (void)q.counts();
        if (++calls == 20) hold = false;
        return true;
    });
    require(calls >= 20, "nothing went on beside a wait");
    hold = true, calls = 0;
    std::thread later;
    q.wait(held(), [&] {
        later = std::thread([&] { std::this_thread::sleep_for(std::chrono::milliseconds(5)), hold = false; });
        return ++calls, false;
    });
    later.join();
    require(calls == 1, "a wait went on after there was no more to do");
}

// A forecast's read starts no piece beside one a pass waits for, a raised one goes with its new class, and a cancelled one ends unread; each read counts once in the class it began in.
void forecast_goes_last(const format::FileReader& file) {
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
    uint64_t early = 1;
    bool cut = false, kept = true;
    size_t waited = 0;
    Queue q(1, 1, kPiece, true, 1);
    // Submitted from the end of the first read with a waiting pull's queued before every other, so no forecast piece starts before all are queued.
    const Queue::Id start = q.submit(Queue::Class::demand, file, 0, first.data(), first.size(), [&](bool) {
        ids[0] = q.submit(Queue::Class::demand, file, 0, d.data(), d.size(), [&](bool ok) {
            // The raised read has every piece left here, so no forecast's has started.
            early = q.counts().started[size_t(Queue::Class::forecast)];
            note(1)(ok);
        });
        ids[1] = q.submit(Queue::Class::forecast, file, 0, a.data(), a.size(), note(2));
        ids[2] = q.submit(Queue::Class::forecast, file, 0, b.data(), b.size(), note(3));
        ids[3] = q.submit(Queue::Class::forecast, file, 0, c.data(), c.size(), note(4));
        q.raise(ids[2], Queue::Class::demand);
        waited = q.demanded()->load();
        cut = q.cancel(ids[3]);
        kept = q.cancel(ids[2]);
    });
    q.wait(start);
    for (const Queue::Id id : ids) q.wait(id);
    require(waited == 3 && q.demanded()->load() == 0, "the reads a decode step waits for were counted " + std::to_string(waited) + " and not 3, or some are left");
    require(cut && !kept, "a forecast's read was not cancelled, or one a pull waits for was");
    require(!early, "a forecast's piece started while a pull had pieces left");
    // The forecast's pieces may start once the raised read's last is under way, so those two may end in either order.
    require(order.size() == 4 && order[0] == -4 && order[1] == 1 && order[2] + order[3] == 5, "the reads did not end cancelled first, then by class");
    const Queue::Counts n = q.counts();
    const auto of = [](const uint64_t* v, Queue::Class k) { return v[size_t(k)]; };
    require(n.dropped == c.size() && of(n.bytes, Queue::Class::forecast) == a.size() && of(n.started, Queue::Class::demand) == 3 && of(n.started, Queue::Class::prompt) == 0 && of(n.started, Queue::Class::forecast) == 1,
            "a dropped read's bytes were read, or a read counted in another class than it began in");
    require(of(n.ended, Queue::Class::demand) == 3 && of(n.ended, Queue::Class::forecast) == 2 && of(n.took_ns, Queue::Class::demand) > of(n.waited_ns, Queue::Class::demand), "a read's time is not from its submit to its end");
    require(of(n.waited_ns, Queue::Class::forecast) == of(n.waited_max, Queue::Class::forecast) && of(n.waited_max, Queue::Class::forecast) > 0, "a read's wait is not the time from its submit to its first piece");
}

// A brief forecast's pieces, all its class may have under way, are one piece together, on whole blocks of the file system, while a plain one's are whole; once a pull waits for it, it goes on in whole pieces.
void brief_forecast_cuts_small(const format::FileReader& file, const std::vector<uint8_t>& bytes, size_t g) {
    const auto pieces = [&](size_t size, bool brief, bool raised) {
        std::atomic<bool> landed{false}, behind{false};
        std::vector<uint8_t> first(g), next(g), to(8 * g);
        Queue::Id pull = 0, id = 0;
        Queue q(1, 1, size, true, 4);
        // Submitted from the end of the first read behind a waiting pull's, so no piece of the forecast's starts before it is raised.
        q.wait(q.submit(Queue::Class::demand, file, 0, first.data(), first.size(), [&](bool) {
            // It ends well after a forecast's that is not raised, as when its thread gets no processor.
            pull = q.submit(Queue::Class::demand, file, 0, next.data(), next.size(), [&](bool) {
                while (!raised && !landed) std::this_thread::yield();
                if (!raised) std::this_thread::sleep_for(std::chrono::milliseconds(20));
                behind = true;
            });
            id = q.submit(Queue::Class::forecast, file, 0, to.data(), to.size(), [&](bool) { landed = true; }, brief);
            if (raised) q.raise(id, Queue::Class::demand);
        }));
        q.wait(id), q.wait(pull);
        require(behind, "a read was still under way as the memory it reads into went");
        require(std::equal(to.begin(), to.end(), bytes.begin()), "a brief read did not land its file's bytes");
        return q.link().uses() - 2;
    };
    require(pieces(4 * g, false, false) == 2 && pieces(4 * g, true, false) == 8, "a brief forecast's pieces are not one piece over its class's depth");
    require(pieces(2 * g, true, false) == 8, "a brief read's pieces are not whole blocks of the file system");
    require(pieces(4 * g, true, true) == 2, "a brief read a pull waits for kept its small pieces");
}

// Of queued forecasts of known worth the one that saves the most a byte is read next, whatever their age, by its chance and by whether it ends before it is due; one whose saving is gone is not read, and vain names it.
void most_saving_forecast_first(const format::FileReader& file) {
    std::mutex m;
    std::vector<int> order;
    std::vector<uint8_t> to(kPiece);
    const auto at = [&](int64_t t) { return std::make_shared<std::atomic<int64_t>>(t); };
    std::vector<Queue::Id> ids;
    std::vector<size_t> vain;
    Queue q(1, 1, kPiece, true, 1);
    // Queued from the end of the class's first read, so none starts before all are there.
    const auto run = [&](const std::vector<Queue::Worth>& worth, const std::function<void()>& then) {
        ids.clear(), order.clear(), vain.clear();
        q.wait(q.submit(Queue::Class::forecast, file, 0, to.data(), to.size(), [&](bool) {
            for (size_t i = 0; i < worth.size(); ++i) ids.push_back(q.submit(Queue::Class::forecast, file, 0, to.data(), to.size(), [&, i](bool ok) {
                std::lock_guard<std::mutex> lock(m);
                order.push_back(ok ? int(i) : -int(i));
            }, true, worth[i]));
            then();
        }));
    };
    const auto wait = [&] { for (const Queue::Id id : ids) q.wait(id); };
    run({{0.3f}, {0.9f}, {0.6f}, {0.1f}}, [&] { q.value(ids[3], {0.95f}); });
    wait();
    require(order == std::vector<int>({3, 1, 2, 0}), "forecasts were not read by their chance, or not by the one they last had");
    // A due time that has come leaves nothing to save, and one far off all of it.
    const int64_t now = q.free_ns();
    run({{0.9f, at(now - 1), 7}, {0.2f, at(now + int64_t(3600) * 1000000000)}, {0.1f}}, [&] {});
    q.wait(ids[1]), q.wait(ids[2]);
    q.vain(vain);
    require(order == std::vector<int>({1, 2}) && vain == std::vector<size_t>({7}), "a forecast too late to save time was read, or not named as in vain");
    require(q.cancel(ids[0]), "a forecast in vain could not be cancelled");
    // With a pull in every piece's time, a read must be needed more often than not.
    q.expect_pulls(1.0);
    run({{0.45f, nullptr, 5}, {0.55f}}, [&] {});
    q.wait(ids[1]);
    q.vain(vain);
    require(order == std::vector<int>({1}) && vain == std::vector<size_t>({5}) && q.saving({0.45f}, kPiece) < 0 && q.saving({0.55f}, kPiece) > 0, "a forecast was read against the pulls it would hold up");
    // Pulls that come more rarely wake the queue by themselves.
    q.expect_pulls(0);
    const auto read = [&] {
        std::lock_guard<std::mutex> lock(m);
        return order == std::vector<int>({1, 0});
    };
    for (int i = 0; i < 5000 && !read(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    require(read(), "a forecast that saves time again was not read");
    wait();
}

// A read the queue's end cuts short between two pieces ends once and with false: `done(true)` means that every byte is there.
// Its second piece is held in the reader's hook until the queue takes no more reads, which it says by refusing one, so the end always comes between two pieces.
void end_cuts_reads_short(const std::filesystem::path& path, const std::vector<uint8_t>& bytes) {
    require(bytes.size() > 3 * 4096, "the read has no piece left after its second");
    for (int round = 0; round < 20; ++round) {
        std::vector<uint8_t> to(bytes.size()), more(64);
        std::atomic<bool> under_way{false};
        int ends = 0;
        bool whole = true;
        format::FileReader file(path.u8string());
        Queue* queue = nullptr;
        file.fault = [&](uint64_t offset, size_t) -> unsigned long {
            if (offset != 4096 || under_way.exchange(true)) return 0;
            try {
                for (;; std::this_thread::sleep_for(std::chrono::milliseconds(1))) queue->submit(Queue::Class::forecast, file, 0, more.data(), more.size(), [](bool) {});
            } catch (const std::runtime_error&) {
            }
            return 0;
        };
        {
            Queue q(1, 1, 4096, false, 1);
            queue = &q;
            q.submit(Queue::Class::demand, file, 0, to.data(), to.size(), [&](bool ok) { ++ends, whole = ok; });
            while (!under_way) std::this_thread::yield();
        }
        require(ends == 1, "a read under way at the queue's end did not end once");
        require(!whole, "a read the queue's end cut short ended as read whole");
        require(std::equal(to.begin(), to.begin() + 2 * 4096, bytes.begin()), "the pieces read before the queue's end are not the file's");
    }
}

// The free clock stands while a pull's read is queued or under way, and each time one comes while none was there counts once.
void free_clock_stops_for_pulls(const format::FileReader& file) {
    std::vector<uint8_t> to(kPiece), wide(2 * kBytes);
    Queue q(2, 1, kPiece, true, 1);
    std::promise<void> go;
    const std::shared_future<void> gone = go.get_future().share();
    std::promise<void> held;
    // A forecast's read held in its end, then raised too late to count as a pull.
    const Queue::Id guess = q.submit(Queue::Class::forecast, file, 0, to.data(), to.size(), [&, gone](bool) { held.set_value(), gone.wait(); });
    held.get_future().wait();
    q.raise(guess, Queue::Class::demand);
    require(q.pulls() == 0, "a read that had ended was raised to a pull");
    go.set_value();
    q.wait(guess);
    const int64_t a = q.free_ns();
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    require(q.free_ns() - a >= 2000000, "the free clock stood with no pull there");
    std::vector<Queue::Id> ids;
    for (int i = 0; i < 2; ++i) ids.push_back(q.submit(Queue::Class::demand, file, 0, wide.data() + size_t(i) * kBytes, kBytes, [](bool) {}));
    for (const Queue::Id id : ids) q.wait(id);
    require(q.pulls() >= 1 && q.pulls() <= 2, "pulls that ran together were not counted by when they came");
}

// Reads whose ends stay in their `done` until `open`, each counted under a number as it gets there; the queue is the last member, so its threads end before what they count on, and a check that throws opens them first.
struct Held {
    std::mutex m;
    std::condition_variable cv;
    size_t in[4] = {}, all = 0, most = 0;
    bool opened = false;
    std::vector<uint8_t> to = std::vector<uint8_t>(16 * 64);
    std::vector<Queue::Id> ids;
    const format::FileReader& file;
    Queue q;
    Held(const format::FileReader& file, size_t demand, size_t prompt, size_t forecast) : file(file), q(demand, prompt, 4096, true, forecast) {}
    ~Held() { open(); }
    Queue::Id submit(Queue::Class c, size_t k) {
        ids.push_back(q.submit(c, file, 0, to.data() + 64 * ids.size(), 64, [this, k](bool) {
            std::unique_lock<std::mutex> lock(m);
            ++in[k], most = std::max(most, ++all);
            cv.notify_all();
            cv.wait(lock, [this] { return opened; });
        }));
        return ids.back();
    }
    bool comes(size_t k, size_t n) {
        std::unique_lock<std::mutex> lock(m);
        return cv.wait_for(lock, std::chrono::seconds(30), [&] { return in[k] == n; });
    }
    // Whether after a while no more than `n` have come under `k`, and never more than `at_once` in all.
    bool stays(size_t k, size_t n, size_t at_once) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        std::lock_guard<std::mutex> lock(m);
        return in[k] == n && most <= at_once;
    }
    void open() {
        {
            std::lock_guard<std::mutex> lock(m);
            opened = true;
        }
        cv.notify_all();
        for (const Queue::Id id : ids) q.wait(id);
    }
};

// The class of a step's next wave starts a piece only while fewer than the deepest class's depth are under way for the waves before it and itself, and a raised read's piece counts with its new class at once.
void next_fills_what_is_left(const format::FileReader& file) {
    Held h(file, 1, 2, 1);
    h.submit(Queue::Class::prompt, 1);
    require(h.comes(1, 1), "a prompt's read did not start");
    const Queue::Id first = h.submit(Queue::Class::next, 2);
    h.submit(Queue::Class::next, 2), h.submit(Queue::Class::next, 2);
    require(h.comes(2, 1), "a read of the next wave did not take the place a prompt left");
    require(h.stays(2, 1, 2), "reads of the next wave went past the depth of the waves before it");
    // The first is raised while under way, so with it the prompt's class has its depth and its next read waits, while a decode step's own class has room.
    h.q.raise(first, Queue::Class::prompt);
    h.submit(Queue::Class::prompt, 1);
    require(h.stays(1, 1, 2) && h.stays(2, 1, 2), "a raised read's piece did not count with its new class");
    h.submit(Queue::Class::demand, 0);
    require(h.comes(0, 1), "a decode step's read waited for the next wave's");
}

// A forecast's pieces under way stay the forecasts' as a pass comes to wait for their read, so they take none of the pieces that pass's own reads may have under way.
void raised_forecast_keeps_its_place(const format::FileReader& file) {
    Held h(file, 1, 1, 1);
    const Queue::Id guess = h.submit(Queue::Class::forecast, 3);
    require(h.comes(3, 1), "a forecast's read did not start");
    h.q.raise(guess, Queue::Class::demand);
    h.submit(Queue::Class::demand, 0);
    require(h.comes(0, 1), "a read a decode step waits for stood behind a forecast's it waits for too");
    h.submit(Queue::Class::forecast, 3);
    require(h.stays(3, 1, 2), "a raised forecast's piece no longer counted as one");
}

// core::wait_beside asks its condition no more once it held, whether the work beside it goes on or has ended: one that takes its news would answer no the second time.
void wait_beside_asks_until_it_holds() {
    for (const bool more : {true, false}) {
        std::mutex m;
        std::condition_variable cv;
        std::unique_lock<std::mutex> lock(m);
        int asked = 0, held = 0;
        // Holds from its third question on, so that a wait asking again still ends.
        core::wait_beside(cv, lock, [&] { ++asked; const bool holds = asked >= (more ? 3 : 1); held += holds; return holds; }, [&] { return more; });
        require(held == 1 && asked == (more ? 3 : 1), "a wait beside other work asked its condition again after it held");
    }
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
        // A file of 16 blocks, whatever the block and the granule of the directory's file system.
        const size_t granule = direct_granule(file.path()), block = std::max(granule, file.granule());
        const std::vector<uint8_t> wide = make_file(dir / "wide.bin", 16 * block);
        reads_go_around(format::FileReader((dir / "wide.bin").u8string()), wide, granule);
#if defined(__linux__)
        if (granule) piece_takes_one_call(format::FileReader((dir / "wide.bin").u8string()), wide, granule);
        if (granule) piece_with_ends_falls_back_whole((dir / "wide.bin").u8string(), wide, granule);
#endif
        refused_memory_reads_through_the_window((dir / "wide.bin").u8string(), wide, granule);
        cut_reads_land_whole((dir / "wide.bin").u8string(), wide, granule);
        pull_never_waits_for_a_prompt(file);
        pull_never_waits_for_a_guess(file);
        classes_order_pieces(file);
        most_saving_forecast_first(file);
        free_clock_stops_for_pulls(file);
        end_cuts_reads_short(dir / "reads.bin", bytes);
        forecast_goes_last(file);
        brief_forecast_cuts_small(format::FileReader((dir / "wide.bin").u8string()), wide, block);
        next_fills_what_is_left(file);
        raised_forecast_keeps_its_place(file);
        wait_beside_asks_until_it_holds();
        wait_goes_on(file);
        std::cout << "read queue: " << checks << " checks passed, reads around the cache on a granule of " << granule << " bytes\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "read queue: " << e.what() << "\n";
        return 1;
    }
}
