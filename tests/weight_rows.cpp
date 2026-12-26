#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <chrono>
#include <thread>
#include <vector>

#include "format/file_reader.hpp"
#include "model/weight_rows.hpp"

// Allocations fail while this is set, so a start can be made to fail once its checks have passed.
std::atomic<bool> fail_allocations{false};
void* operator new(std::size_t n) {
    if (fail_allocations.load()) throw std::bad_alloc();
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace {

int checks = 0;

void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
    ++checks;
}

std::vector<uint8_t> payload(size_t rows, size_t bytes_per_row) {
    std::vector<uint8_t> out(rows * bytes_per_row);
    for (size_t r = 0; r < rows; ++r)
        for (size_t i = 0; i < bytes_per_row; ++i)
            out[r * bytes_per_row + i] = uint8_t((r * 37 + i * 13) & 255);
    return out;
}

void save(const std::filesystem::path& path, const std::vector<uint8_t>& bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write((const char*)bytes.data(), (std::streamsize)bytes.size());
    require(bool(out), "cannot write " + path.string());
}

// A read started and finished at once, as a stage does across its layers (Model::start_lookup, Model::finish_lookup).
infer::WeightRows::Rows read_rows(const infer::WeightRows& source, const uint32_t* ids, size_t count, infer::WeightRows::Scratch& scratch) {
    source.start(ids, count, scratch);
    return source.finish(scratch);
}

void check_rows(const infer::WeightRows& source, const std::vector<uint8_t>& original,
                size_t row_bytes, const std::vector<uint32_t>& ids, size_t capacity) {
    infer::WeightRows::Scratch scratch(source, capacity);
    const infer::WeightRows::Rows got = read_rows(source, ids.data(), ids.size(), scratch);
    std::vector<uint32_t> unique = ids;
    std::sort(unique.begin(), unique.end());
    unique.erase(std::unique(unique.begin(), unique.end()), unique.end());
    require(got.unique == unique.size() && got.requested == ids.size() && got.row_bytes == row_bytes,
            "read reports the wrong row counts or width");
    for (size_t i = 0; i < unique.size(); ++i) {
        require(got.ids[i] == unique[i], "unique row IDs are not sorted");
        require(std::equal(got.data + i * row_bytes, got.data + (i + 1) * row_bytes,
                           original.data() + size_t(unique[i]) * row_bytes),
                "packed unique rows are not sorted raw source rows");
    }
    for (size_t i = 0; i < ids.size(); ++i) {
        const size_t mapped = got.remap[i];
        require(mapped < got.unique && unique[mapped] == ids[i], "request row remap lost order or duplicates");
    }
}

// The bytes each of `ids` reads now, row after row in the order asked.
std::vector<uint8_t> read_now(const infer::WeightRows& source, const std::vector<uint32_t>& ids) {
    infer::WeightRows::Scratch scratch(source, ids.size());
    const auto got = read_rows(source, ids.data(), ids.size(), scratch);
    std::vector<uint8_t> out;
    for (size_t i = 0; i < ids.size(); ++i)
        out.insert(out.end(), got.data + got.remap[i] * got.row_bytes, got.data + (got.remap[i] + 1) * got.row_bytes);
    return out;
}

// How many of `ids` read the bytes `version` gives them.
size_t rows_of(const std::vector<uint8_t>& got, const std::vector<uint8_t>& version, const std::vector<uint32_t>& ids, size_t row_bytes) {
    size_t n = 0;
    for (size_t i = 0; i < ids.size(); ++i)
        n += std::equal(got.begin() + i * row_bytes, got.begin() + (i + 1) * row_bytes, version.begin() + size_t(ids[i]) * row_bytes);
    return n;
}

// A store takes memory as rows are read, its index included, and finds every row again after the index has grown.
void store_growth_checks(const std::filesystem::path& dir) {
    const size_t rows = 70000, row_bytes = quant::row_bytes(quant::GGML_TYPE_Q8_0, 32);
    const auto v1 = payload(rows, row_bytes);
    const auto path = dir / "weight-rows-growth.bin";
    save(path, v1);
    auto reader = std::make_shared<const format::FileReader>(path.u8string());
    const infer::WeightRows table(quant::GGML_TYPE_Q8_0, 32, rows, {{reader, 0, v1.size()}});
    table.hold(infer::WeightRows::store_bytes_for(rows, row_bytes));
    require(table.store_taken() * 4 < table.store_bytes(), "a store that holds no row has taken its memory");
    std::vector<uint32_t> ids(rows);
    for (size_t i = 0; i < rows; ++i) ids[i] = uint32_t(i * 7919 % rows);
    size_t taken = table.store_taken(), widest = 0;
    for (size_t at = 0; at < rows; at += 10000) {
        const std::vector<uint32_t> part(ids.begin() + at, ids.begin() + at + 10000);
        const size_t step = table.store_step();
        require(rows_of(read_now(table, part), v1, part, row_bytes) == part.size(), "a growing store gave other rows than the file's");
        require(table.store_taken() >= taken && table.store_taken() <= table.store_bytes(), "a store took more than its bytes, or gave some back");
        // What it took beside its rows is its index, whose wider copy lies beside the old one while the entries go over.
        const size_t index = table.store_taken() - taken - part.size() * (row_bytes + sizeof(uint32_t) + 1);
        require(2 * index <= step, "a store's index grew by more than the step it gave");
        widest = std::max(widest, index);
        taken = table.store_taken();
    }
#if !defined(_WIN32)
    auto v2 = v1;
    for (auto& b : v2) b ^= 0xff;
    save(path, v2);
#endif
    require(rows_of(read_now(table, ids), v1, ids, row_bytes) == rows, "a row was lost as its store's index grew");
    require(widest && table.store_step() == 0, "the index did not grow, or a full store still has a step to take");
}

// A table's hot rows held in host memory. Off Windows, which refuses to rewrite a file its reader holds, the file is rewritten between reads, so a row read back with the old bytes came from the store.
void store_checks(const std::filesystem::path& dir) {
    const size_t rows = 4096, row_bytes = quant::row_bytes(quant::GGML_TYPE_Q8_0, 160);
    auto v1 = payload(rows, row_bytes);
    auto v2 = v1, v3 = v1;
    for (auto& b : v2) b ^= 0xff;
    for (auto& b : v3) b ^= 0x0f;
    const auto path = dir / "weight-rows-store.bin";
    save(path, v1);
    auto reader = std::make_shared<const format::FileReader>(path.u8string());
    const infer::WeightRows table(quant::GGML_TYPE_Q8_0, 160, rows, {{reader, 0, v1.size()}});

    // The store's bytes are its real allocation, whole pages each part, and the slots a size holds the most whose store fits it.
    for (size_t bytes : {size_t(0), size_t(1), size_t(100000), size_t(1) << 20, size_t(5000000)}) {
        const size_t s = infer::WeightRows::store_slots_within(bytes, row_bytes);
        require(infer::WeightRows::store_bytes_for(s, row_bytes) <= bytes && infer::WeightRows::store_bytes_for(s + 1, row_bytes) > bytes,
                "the slots a size holds are not the most whose store fits it");
    }
    require(infer::WeightRows::store_bytes_for(0, row_bytes) == 0 && table.store_bytes() == 0 && table.host_bytes() == 0,
            "a table that holds no rows counts host bytes");

    const size_t budget = infer::WeightRows::store_bytes_for(100, row_bytes);
    const size_t slots = infer::WeightRows::store_slots_within(budget, row_bytes);
    table.hold(budget);
    require(slots >= 100 && 2 * slots <= rows && table.store_bytes() == infer::WeightRows::store_bytes_for(slots, row_bytes) &&
                table.host_bytes() == table.store_bytes(),
            "a held table does not count its store's bytes once");
    require(table.store_taken() < table.store_bytes() - slots * row_bytes && table.store_taken() > 0, "an empty store counts more than its index as taken");

    // One row takes its own bytes, not those of the slots whose pages are given with it.
    const size_t index = table.store_taken();
    read_now(table, {0u});
    require(table.store_taken() > index && table.store_taken() < index + 2 * row_bytes, "a store counts pages given ahead of its rows as taken");
    // A batch as large as the store is held whole: read again after the file changed, every row comes from memory.
    std::vector<uint32_t> first, second;
    for (uint32_t r = 0; r < slots; ++r) first.push_back(r * 2);
    for (uint32_t r = 0; r < slots / 2; ++r) second.push_back(r * 2 + 1);
    require(rows_of(read_now(table, first), v1, first, row_bytes) == first.size(), "a first read did not give the file's rows");
    require(table.store_taken() <= table.store_bytes() && table.store_taken() >= slots * row_bytes, "a full store does not count its rows as taken");
    require(rows_of(read_now(table, first), v1, first, row_bytes) == first.size(), "held rows are not the file's rows");
#if !defined(_WIN32)
    save(path, v2);
    require(rows_of(read_now(table, first), v1, first, row_bytes) == first.size(), "a held row was read from the file again");
    // New rows take older ones' slots and the store keeps to its slots: the batch just read is held whole, and of the first batch only what the slots leave.
    require(rows_of(read_now(table, second), v2, second, row_bytes) == second.size(), "missing rows were not read from the file");
    save(path, v3);
    require(rows_of(read_now(table, second), v2, second, row_bytes) == second.size(), "a publish gave up its own rows");
    const auto again = read_now(table, first);
    require(rows_of(again, v1, first, row_bytes) == slots - second.size() && rows_of(again, v3, first, row_bytes) == second.size(),
            "the store held more rows than its slots, or gave up other rows than CLOCK's");
#endif

    // Readers on their own scratches share the table's store and each get the rows asked.
    std::vector<std::thread> threads;
    std::vector<int> ok(4, 0);
    for (size_t t = 0; t < ok.size(); ++t)
        threads.emplace_back([&, t] {
            try {
                std::vector<uint32_t> ids;
                for (uint32_t r = 0; r < 300; ++r) ids.push_back(uint32_t((r * 7 + t * 11) % rows));
                const auto got = read_now(table, ids);
                size_t right = 0;
                for (size_t i = 0; i < ids.size(); ++i) {
                    const auto at = got.begin() + i * row_bytes;
                    for (const auto* v : {&v1, &v2, &v3})
                        if (std::equal(at, at + row_bytes, v->begin() + size_t(ids[i]) * row_bytes)) { ++right; break; }
                }
                ok[t] = right == ids.size();
            } catch (...) {}
        });
    for (auto& thread : threads) thread.join();
    for (int k : ok) require(k == 1, "readers sharing a store got other rows than a table's");

    table.hold(0);
    require(table.store_bytes() == 0 && table.host_bytes() == 0, "a table that gave up its store still counts it");
#if !defined(_WIN32)
    // Holding nothing reads every row from the file.
    require(rows_of(read_now(table, first), v3, first, row_bytes) == first.size(), "a table that holds no rows read rows from memory");
    // A read that fails publishes none of its rows, the ones read before the failure included.
    table.hold(budget);
    save(path, v1);
    std::filesystem::resize_file(path, v1.size() - 1);
    bool failed = false;
    try { read_now(table, {0, uint32_t(rows - 1)}); }
    catch (const std::runtime_error&) { failed = true; }
    require(failed, "a short read of a held table was accepted");
    save(path, v2);
    require(rows_of(read_now(table, {0}), v2, {0}, row_bytes) == 1, "a failed read published its rows");
#endif
}

// The longest a test waits for a prefetch to finish; a wait that reaches it is a failure, not a pause.
constexpr std::chrono::milliseconds kPrefetchWait(10000);
// Waits until `done`; a wait past the limit ends the test, whose other threads may wait for this one.
constexpr std::chrono::seconds kWait(20);
template <class Done>
void wait_until(Done done, const std::string& what) {
    const auto end = std::chrono::steady_clock::now() + kWait;
    while (!done()) {
        if (std::chrono::steady_clock::now() > end) {
            std::cerr << "weight-rows: FAIL: " << what << " did not come within " << kWait.count() << " s" << std::endl;
            std::_Exit(1);
        }
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
}

// Holds the reads of a file from `from` on before they reach the system while it is shut, so a long read is under way for as long as a test wants.
class Gate {
public:
    explicit Gate(uint64_t from) : from_(from) {}
    std::shared_ptr<const format::FileReader> reader(const std::filesystem::path& path) {
        const auto r = std::make_shared<format::FileReader>(path.u8string());
        r->fault = [this](uint64_t offset, size_t) -> unsigned long {
            if (offset < from_ || !shut_) return 0;
            std::unique_lock<std::mutex> lk(m_);
            ++held_;
            cv_.wait(lk, [&] { return !shut_; });
            --held_;
            return 0;
        };
        return r;
    }
    void shut() { shut_ = true; }
    void open() {
        { std::lock_guard<std::mutex> lk(m_); shut_ = false; }
        cv_.notify_all();
    }
    size_t held() const { return held_; }

private:
    const uint64_t from_;
    std::atomic<bool> shut_{false};
    std::atomic<size_t> held_{0};
    std::mutex m_;
    std::condition_variable cv_;
};

// The depth a long read settles at where `rate` gives the rows a second at a depth: the last one a doubling was taken back to, or the one it ends at.
size_t depth_reached(const std::function<double(size_t)>& rate, infer::WeightRows::ReadDepth& d) {
    size_t depth = d.begin(), settled = 0;
    for (size_t reads = 0; reads < 200000; ++reads) {
        if (!d.ended(d.sample(), uint64_t(1e9 * double(depth) / rate(depth)))) continue;
        const size_t to = d.measured();
        if (to < depth) settled = to;
        depth = to;
    }
    return settled ? settled : depth;
}
// Each read measures its own depth, from how long its reads take alone, so a pause between them changes nothing; the calm depth is an eighth of the reads the disk serves at once.
void read_depth_follows_the_rate() {
    using Rows = infer::WeightRows;
    Rows::ReadDepth d;
    const auto up_to = [](double most) { return [most](size_t depth) { return std::min(most, 9000.0 * double(depth)); }; };
    require(depth_reached(up_to(9000), d) == Rows::kFirstDepth && d.calm() == Rows::kFirstDepth, "a disk at its limit was read deeper");
    require(depth_reached(up_to(1e9), d) == Rows::kMostReadThreads && d.calm() == Rows::kMostReadThreads / 8, "a disk that gives more with each thread was not read at the most threads");
    size_t reached = depth_reached(up_to(600000), d);
    require(reached == 64 && d.calm() == 8, "a disk at its limit with 66 reads was read with " + std::to_string(reached) + ", and held at " + std::to_string(d.calm()));
    reached = depth_reached(up_to(75000), d);
    require(reached >= 8 && reached <= 16 && d.calm() == 1, "a later read kept an earlier one's depth, " + std::to_string(reached));
    // The rates of a raidz1 pool and of an NVMe disk, whose reads slow down long before the rate stops growing.
    depth_reached([](size_t depth) { return 1000.0 * double(depth) / (1 + double(depth) / 55); }, d);
    require(d.calm() >= 4 && d.calm() <= 6, "held at " + std::to_string(d.calm()) + " reads on a disk that serves about 40 at once");
    // One slow measurement costs the read a rest, not its depth.
    size_t depth = d.begin(), slow = 0, most = 0;
    for (size_t reads = 0; reads < 200000; ++reads)
        if (d.ended(d.sample(), depth == 2 && !slow ? 10000000 : 100000)) slow += depth == 2, depth = d.measured(), most = std::max(most, depth);
    require(most == Rows::kMostReadThreads, "a read slowed down once stayed at depth " + std::to_string(most));
    const uint32_t before = d.sample();
    while (!d.ended(d.sample(), 100000)) {}
    require(!d.ended(before, 100000), "a measurement took more reads than it asks for");
    d.measured();
    require(!d.ended(before, 100000), "a read begun in one measurement was counted in the next");
}

// While a decode step waits for an expert, a long read no reply waits for keeps to the calm depth from its next read on; a short read of its own table does not wait for it either.
void long_read_gives_way(const std::filesystem::path& dir) {
    using Rows = infer::WeightRows;
    const auto demanded = std::make_shared<std::atomic<size_t>>(0);
    const auto shared = std::make_shared<Rows::Threads>();
    shared->give_way(demanded);
    {
        Rows::Threads::Long prompt(*shared, false), reply(*shared, true);
        core::JobThreads::Lane* const wide = prompt.lane();
        for (size_t i = 0; shared->depth().depth() < 64 && i < 100000; ++i) prompt.ended(1, wide, prompt.sample(), 100000);
        require(wide->most() == 64 && !prompt.ended(1, wide, prompt.sample() - 1, 0), "a long read did not reach its depth");
        *demanded = 1;
        require(prompt.ended(1, wide, prompt.sample(), 1), "a long read kept its threads beside a read a decode step waits for");
        core::JobThreads::Lane* const calm = prompt.lane();
        require(calm != wide && calm->most() >= 4 && calm->most() == shared->depth().calm(), "a long read that gives way does not keep to the calm depth");
        require(!prompt.ended(1, calm, prompt.sample(), 1), "a long read at the calm depth let its threads go");
        require(!reply.ended(1, wide, reply.sample(), 160000) && reply.lane() == wide, "the rows a reply waits for gave way to a reply's experts");
        *demanded = 0;
        require(prompt.ended(1, calm, prompt.sample(), 1) && prompt.lane() == wide && wide->most() == 64, "a long read did not take its depth back");
    }

    const size_t rows = 200000, row_bytes = quant::row_bytes(quant::GGML_TYPE_Q8_0, 160);
    const auto bytes = payload(rows, row_bytes);
    const auto path = dir / "weight-rows-way.bin";
    save(path, bytes);
    Gate gate(rows / 2 * row_bytes);   // the long read takes the second half of the rows, the short ones the first
    const Rows table(quant::GGML_TYPE_Q8_0, 160, rows, {{gate.reader(path), 0, bytes.size()}}, shared);
    std::vector<uint32_t> many;
    for (uint32_t r = rows / 2; r < rows; r += 2) many.push_back(r);
    Rows::Scratch s(table, many.size()), reply(table, 18);
    *demanded = 1;
    size_t exact = 0, calm = 0;
    const size_t rounds = 8;
    for (size_t round = 0; round < rounds; ++round) {
        gate.shut();
        table.start(many.data(), many.size(), s);
        // Every read the calm depth allows is held, so what ends from here on waited for none of the long read.
        wait_until([&] { return gate.held() == shared->depth().calm(); }, "a long read at its calm depth");
        std::atomic<bool> ran{false};
        std::thread job([&] { shared->jobs().run(4, [](size_t) {}, UINT64_MAX); ran = true; });
        wait_until([&] { return ran.load(); }, "a job behind a long read");
        job.join();
        std::vector<uint32_t> few;
        for (uint32_t r = 0; r < 18; ++r) few.push_back(r * 5003 + uint32_t(round));
        table.start(few.data(), few.size(), reply);
        wait_until([&] { return table.ready(reply); }, "a short read beside a long one of its table");
        calm += gate.held() == shared->depth().calm() && !table.ready(s);
        const auto got = table.finish(reply);
        for (size_t i = 0; i < few.size(); ++i)
            exact += !std::memcmp(got.data + got.remap[i] * row_bytes, bytes.data() + few[i] * row_bytes, row_bytes);
        gate.open();
        table.finish(s);
    }
    require(calm == rounds, "a long read that gives way left its calm depth");
    require(exact == rounds * 18, "a short read beside a long one of its table gave wrong rows");
}

// Two tables on one set of threads: a short read of one ends while a long read of the other is under way, also when a prefetch batch of its own table was under way at its start.
// A job of the test's own holds every shared thread, so each read runs on its caller alone, and the long one is held at its first row until the short one has ended.
void short_read_first(const std::filesystem::path& dir) {
    const size_t rows = 200000, row_bytes = quant::row_bytes(quant::GGML_TYPE_Q8_0, 160);
    const auto bytes = payload(rows, row_bytes);
    const auto path = dir / "weight-rows-order.bin";
    save(path, bytes);
    const auto reader = std::make_shared<const format::FileReader>(path.u8string());
    Gate gate(0);
    const auto shared = std::make_shared<infer::WeightRows::Threads>();
    shared->give_way(std::make_shared<std::atomic<size_t>>(1));   // a long read at full depth starts threads the test's job does not hold
    const infer::WeightRows table_a(quant::GGML_TYPE_Q8_0, 160, rows, {{reader, 0, bytes.size()}}, shared);
    const infer::WeightRows table_b(quant::GGML_TYPE_Q8_0, 160, rows, {{gate.reader(path), 0, bytes.size()}}, shared);
    table_a.hold(infer::WeightRows::store_bytes_for(65536, row_bytes));

    std::atomic<size_t> held{0};
    std::atomic<bool> open{false};
    const size_t all = shared->jobs().threads() + 1;
    std::thread holder([&] {
        shared->jobs().run(all, [&](size_t) {
            ++held;
            while (!open) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        });
    });
    wait_until([&] { return held == all; }, "a job on every shared thread");

    std::vector<uint32_t> few, many;
    for (uint32_t r = 0; r < 40; ++r) few.push_back(r * 4001 + 2);
    for (uint32_t r = 0; r < rows; r += 2) many.push_back(r);   // no two neighbours, which would be read together
    infer::WeightRows::Scratch a(table_a, few.size()), b(table_b, many.size());
    size_t exact = 0;
    const size_t rounds = 8;
    for (size_t prefetched = 0; prefetched < 2; ++prefetched)
        for (size_t round = 0; round < rounds; ++round) {
            // The batch's own thread takes the second call of this job and stays in it, its batch under way, until both reads have started.
            std::atomic<size_t> inside{0};
            std::atomic<bool> go{false};
            std::thread hold;
            if (prefetched) {
                hold = std::thread([&] {
                    shared->jobs().run(2, [&](size_t) {
                        ++inside;
                        while (!go) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    });
                });
                wait_until([&] { return inside > 0; }, "the job the prefetch batch is to enter");
                std::vector<uint32_t> warm;   // rows of the round's own, as a batch of rows the store has reads nothing and enters no job
                for (uint32_t r = 0; r < 128; ++r) warm.push_back(uint32_t(round * 128 + r) * 5);
                table_a.prefetch(warm.data(), warm.size());
                wait_until([&] { return inside == 2; }, "the prefetch batch's own thread");
            }
            gate.shut();
            table_b.start(many.data(), many.size(), b);
            wait_until([&] { return gate.held() == 1; }, "a long read at its first row");
            for (uint32_t& id : few) id += 1;
            table_a.start(few.data(), few.size(), a);
            go = true;
            wait_until([&] { return table_a.ready(a); }, std::string("a short read ") + (prefetched ? "behind a prefetch batch" : "alone") + " beside another table's long one");
            const auto got = table_a.finish(a);
            for (size_t i = 0; i < few.size(); ++i)
                exact += !std::memcmp(got.data + got.remap[i] * row_bytes, bytes.data() + few[i] * row_bytes, row_bytes);
            gate.open();
            table_b.finish(b);
            table_a.cancel_prefetch();
            if (hold.joinable()) hold.join();
        }
    open = true;
    holder.join();
    require(exact == 2 * rounds * few.size(), "a short read beside a long one gave wrong rows");
}

// Background prefetch warms the hot-row store, yields to foreground start() reads, handles cancel/supersede/errors and drains cleanly on hold/destruction.
void prefetch_checks(const std::filesystem::path& dir) {
    const size_t rows = 4096, row_bytes = quant::row_bytes(quant::GGML_TYPE_Q8_0, 160);
    auto v1 = payload(rows, row_bytes);
    auto v2 = v1;
    for (auto& b : v2) b ^= 0xff;
    const auto path = dir / "weight-rows-prefetch.bin";
    save(path, v1);
    auto reader = std::make_shared<const format::FileReader>(path.u8string());
    const infer::WeightRows table(quant::GGML_TYPE_Q8_0, 160, rows, {{reader, 0, v1.size()}});

    require(!table.can_prefetch(), "a table without a store should not report can_prefetch");
    const size_t budget = infer::WeightRows::store_bytes_for(512, row_bytes);
    table.hold(budget);
    require(table.can_prefetch(), "a held table should report can_prefetch");

    std::vector<uint32_t> pref;
    for (uint32_t r = 0; r < 200; ++r) pref.push_back(r * 3 + 1);
    table.prefetch(pref.data(), pref.size());
#if !defined(_WIN32)
    // Wait until background prefetch populates the store, then overwrite the file and verify every row hits memory.
    require(table.wait_prefetch(kPrefetchWait), "background prefetch did not finish");
    save(path, v2);
    require(rows_of(read_now(table, pref), v1, pref, row_bytes) == pref.size(),
            "prefetched rows were not served from the hot-row store");
    save(path, v1);
#endif

    // Concurrent prefetch waves + foreground start() readers (both cached and uncached) must all read exact rows without races or duplicate store keys.
    table.hold(infer::WeightRows::store_bytes_for(1024, row_bytes));
    std::vector<uint32_t> wave1, wave2;
    for (uint32_t r = 0; r < 400; ++r) wave1.push_back(r * 5);
    for (uint32_t r = 0; r < 400; ++r) wave2.push_back(r * 5 + 2);
    table.prefetch(wave1.data(), wave1.size());
    std::vector<std::thread> threads;
    std::vector<int> ok(4, 0);
    for (size_t t = 0; t < ok.size(); ++t) {
        threads.emplace_back([&, t] {
            try {
                for (int iter = 0; iter < 4; ++iter) {
                    if (t == 0 && iter == 1) table.prefetch(wave2.data(), wave2.size());
                    if (t == 0 && iter == 2) table.cancel_prefetch();
                    std::vector<uint32_t> ids;
                    for (uint32_t r = 0; r < 80; ++r) ids.push_back(uint32_t((r * 13 + t * 17 + iter * 7) % rows));
                    const auto got = read_now(table, ids);
                    if (rows_of(got, v1, ids, row_bytes) != ids.size()) return;
                }
                ok[t] = 1;
            } catch (...) {}
        });
    }
    for (auto& th : threads) th.join();
    for (int k : ok) require(k == 1, "concurrent prefetch + foreground start disagreed");

    // Repeated inline-sized store hits (<= kInlineBytes) after prefetch must serve original bytes without re-reading the file.
#if !defined(_WIN32)
    table.hold(infer::WeightRows::store_bytes_for(512, row_bytes));
    std::vector<uint32_t> hot;
    for (uint32_t r = 0; r < 16; ++r) hot.push_back(r * 7 + 3);
    table.prefetch(hot.data(), hot.size());
    require(table.wait_prefetch(kPrefetchWait), "background prefetch did not finish");
    save(path, v2);
    for (int iter = 0; iter < 4; ++iter)
        require(rows_of(read_now(table, hot), v1, hot, row_bytes) == hot.size(),
                "inline store hit path did not serve prefetched rows from memory");
    save(path, v1);
#endif

    // Where the store has room for the whole table, one prefetch reads every row asked for, more than half of the slots too.
    {
        const size_t few = 8;
        const std::vector<uint8_t> bytes = payload(few, row_bytes);
        const auto short_path = dir / "weight-rows-prefetch-short.bin";
        save(short_path, bytes);
        const infer::WeightRows whole(quant::GGML_TYPE_Q8_0, 160, few, {{std::make_shared<const format::FileReader>(short_path.u8string()), 0, bytes.size()}});
        whole.hold(infer::WeightRows::store_bytes_for(few, row_bytes));
        const std::vector<uint32_t> all{0, 1, 2, 3, 4, 5, 6, 7};
        whole.prefetch(all.data(), all.size());
        require(whole.wait_prefetch(kPrefetchWait), "background prefetch did not finish");
        const size_t read = whole.store_taken();
        whole.prefetch(all.data(), all.size());
        require(whole.wait_prefetch(kPrefetchWait), "background prefetch did not finish");
        require(whole.store_taken() == read, "a prefetch of a table its store has room for left rows out: " + std::to_string(read) + " bytes, then " + std::to_string(whole.store_taken()));
    }
    // A prefetch of rows the one under way reads too leaves it to end, as a prompt's first slice asks for its next one's rows while the load's read of them all goes on.
    {
        const size_t many = 60000;
        const std::vector<uint8_t> bytes = payload(many, row_bytes);
        const auto long_path = dir / "weight-rows-prefetch-long.bin";
        save(long_path, bytes);
        const infer::WeightRows whole(quant::GGML_TYPE_Q8_0, 160, many, {{std::make_shared<const format::FileReader>(long_path.u8string()), 0, bytes.size()}});
        whole.hold(infer::WeightRows::store_bytes_for(many, row_bytes));
        std::vector<uint32_t> all;
        for (uint32_t r = 0; r < many; r += 3) all.push_back(r);
        whole.prefetch(all.data(), all.size());
        whole.prefetch(all.data() + 8, 8);
        require(whole.wait_prefetch(kPrefetchWait), "background prefetch did not finish");
        require(whole.store_taken() >= all.size() * row_bytes, "a prefetch of rows already being read ahead cut that read off");
    }

    // Supersede + hold(0) / hold_all() drain cleanly and disable prefetch.
    table.prefetch(wave1.data(), wave1.size());
    table.hold(0);
    require(!table.can_prefetch(), "hold(0) must disable can_prefetch");
    table.hold_all();
    require(!table.can_prefetch(), "hold_all must disable can_prefetch");
    table.prefetch(wave1.data(), wave1.size()); // no-op

#if !defined(_WIN32)
    // Advisory prefetch swallows I/O errors; foreground start/finish still surfaces them.
    const auto short_path = dir / "weight-rows-prefetch-short.bin";
    save(short_path, v1);
    auto short_reader = std::make_shared<const format::FileReader>(short_path.u8string());
    const infer::WeightRows short_table(quant::GGML_TYPE_Q8_0, 160, rows, {{short_reader, 0, v1.size()}});
    short_table.hold(budget);
    std::filesystem::resize_file(short_path, v1.size() - 1);
    std::vector<uint32_t> bad_ids{uint32_t(rows - 1)};
    short_table.prefetch(bad_ids.data(), bad_ids.size());
    require(short_table.wait_prefetch(kPrefetchWait), "background prefetch did not finish");
    bool threw = false;
    try { read_now(short_table, bad_ids); }
    catch (const std::runtime_error&) { threw = true; }
    require(threw, "foreground start/finish must still report a short file read after advisory prefetch");
#endif
}

// A whole table held in plain host memory (--lookup-storage host): read once over several chunks from an unaligned offset, counted as host bytes, then every row copied from memory.
void whole_checks(const std::filesystem::path& dir, bool direct) {
    const size_t row_bytes = quant::row_bytes(quant::GGML_TYPE_Q8_0, 160), rows = 2 * infer::WeightRows::kWholeChunk / row_bytes + 77;
    const auto v1 = payload(rows, row_bytes);
    std::vector<uint8_t> file(37, 0xa5);
    file.insert(file.end(), v1.begin(), v1.end());
    file.insert(file.end(), 29, 0x5a);
    const auto path = dir / (direct ? "weight-rows-whole-direct.bin" : "weight-rows-whole.bin");
    save(path, file);
    auto reader = std::make_shared<const format::FileReader>(path.u8string(), direct);
    const infer::WeightRows table(quant::GGML_TYPE_Q8_0, 160, rows, {{reader, 37, v1.size()}});
    const size_t windows = direct ? (infer::WeightRows::kMostReadThreads - 1 + infer::WeightRows::kOwnThreads) * reader->granule() : 0;
    table.hold_all();
    require(table.store_bytes() == 0 && table.host_bytes() == v1.size() + 2 * reader->granule(), "a whole table does not count its bytes once");
    bool early = false;
    try { read_now(table, {0}); }
    catch (const std::logic_error&) { early = true; }
    require(early, "a whole table gave rows before it was read");
    // A store set after hold_all replaces the whole table, as a later placement that does not choose host leaves the shared table.
    table.hold(0);
    require(table.host_bytes() == 0 && table.shared_bytes() == windows, "a store set after hold_all kept the whole table, or the read windows are miscounted");
    table.hold_all();
    table.read_all({reader.get()});
    std::vector<uint32_t> ids;
    for (uint32_t r = 0; r < 3000; ++r) ids.push_back(uint32_t((size_t(r) * 7919) % rows));
    ids.push_back(uint32_t(rows - 1));
    ids.push_back(0);
    check_rows(table, v1, row_bytes, ids, ids.size());
    // Both sides of the copy start makes itself: the most rows within kInlineBytes, one more, and the large read above on the readers.
    const size_t inline_rows = infer::WeightRows::kInlineBytes / row_bytes;
    require(inline_rows >= 2 && ids.size() * row_bytes > infer::WeightRows::kInlineBytes, "the whole table's checks miss a side of kInlineBytes");
    const std::vector<uint32_t> edge(ids.begin(), ids.begin() + std::ptrdiff_t(inline_rows)), past(ids.begin(), ids.begin() + std::ptrdiff_t(inline_rows + 1));
    check_rows(table, v1, row_bytes, edge, edge.size());
    check_rows(table, v1, row_bytes, past, past.size());
    check_rows(table, v1, row_bytes, {uint32_t(rows - 1), 3, uint32_t(rows - 1)}, 3);
#if !defined(_WIN32)
    auto v2 = v1;
    for (auto& b : v2) b ^= 0xff;
    std::vector<uint8_t> changed(37, 0xa5);
    changed.insert(changed.end(), v2.begin(), v2.end());
    save(path, changed);
    require(rows_of(read_now(table, ids), v1, ids, row_bytes) == ids.size(), "a whole table read a row from the file after read_all");
    require(rows_of(read_now(table, edge), v1, edge, row_bytes) == edge.size(), "a whole table's few rows were read from the file after read_all");
#endif
}

// A table in three parts, two in one file with bytes between them and one in another, read row by row across their boundaries from the files and whole by read_all.
void parts_checks(const std::filesystem::path& dir, bool direct) {
    const size_t row_bytes = quant::row_bytes(quant::GGML_TYPE_Q8_0, 160), rows = infer::WeightRows::kWholeChunk / row_bytes + 301;
    const size_t a = 113, b = rows / 2 + 7;
    const auto v1 = payload(rows, row_bytes);
    std::vector<uint8_t> first(37, 0xa5), second(11, 0x3c);
    first.insert(first.end(), v1.begin(), v1.begin() + std::ptrdiff_t(a * row_bytes));
    first.insert(first.end(), 29, 0x5a);
    first.insert(first.end(), v1.begin() + std::ptrdiff_t(a * row_bytes), v1.begin() + std::ptrdiff_t(b * row_bytes));
    first.insert(first.end(), 4096, 0x77);
    second.insert(second.end(), v1.begin() + std::ptrdiff_t(b * row_bytes), v1.end());
    second.insert(second.end(), 4096, 0x77);
    const auto first_path = dir / (direct ? "weight-rows-parts-direct-a.bin" : "weight-rows-parts-a.bin");
    const auto second_path = dir / (direct ? "weight-rows-parts-direct-b.bin" : "weight-rows-parts-b.bin");
    save(first_path, first);
    save(second_path, second);
    auto x = std::make_shared<const format::FileReader>(first_path.u8string(), direct);
    auto y = std::make_shared<const format::FileReader>(second_path.u8string(), direct);
    const std::vector<infer::WeightRows::Part> parts = {{x, 37, a * row_bytes}, {x, 37 + a * row_bytes + 29, (b - a) * row_bytes}, {y, 11, (rows - b) * row_bytes}};
    std::vector<uint32_t> ids = {uint32_t(a - 1), uint32_t(a), uint32_t(b - 1), uint32_t(b), 0, uint32_t(rows - 1)};
    for (uint32_t r = 0; r < 500; ++r) ids.push_back(uint32_t((size_t(r) * 7919) % rows));
    for (uint32_t r = uint32_t(a - 3); r < uint32_t(a + 3); ++r) ids.push_back(r);
    for (uint32_t r = uint32_t(b - 3); r < uint32_t(b + 3); ++r) ids.push_back(r);
    const infer::WeightRows file(quant::GGML_TYPE_Q8_0, 160, rows, parts);
    check_rows(file, v1, row_bytes, ids, ids.size());
    const infer::WeightRows whole(quant::GGML_TYPE_Q8_0, 160, rows, parts);
    whole.hold_all();
    whole.read_all({x.get(), x.get(), y.get()});
    check_rows(whole, v1, row_bytes, ids, ids.size());
    bool refused = false;
    try { infer::WeightRows bad(quant::GGML_TYPE_Q8_0, 160, rows, {parts[0], parts[2]}); }
    catch (const std::invalid_argument&) { refused = true; }
    require(refused, "a table whose parts miss rows was accepted");
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::runtime_error("usage: llmx-weight-rows-test DIRECTORY");
        const std::filesystem::path dir = std::filesystem::u8path(argv[1]);
        std::filesystem::create_directories(dir);

        const size_t rows = 9, row_bytes = quant::row_bytes(quant::GGML_TYPE_Q8_0, 160);
        const auto data = payload(rows, row_bytes);
        const std::vector<uint32_t> ids{8, 1, 8, 2, 4, 1};
        const auto file_bytes = [&] {
            std::vector<uint8_t> v(37, 0xa5);
            v.insert(v.end(), data.begin(), data.end());
            v.insert(v.end(), 29, 0x5a);
            return v;
        }();
        const auto path = dir / "weight-rows.bin";
        save(path, file_bytes);
        auto reader = std::make_shared<const format::FileReader>(path.u8string());
        const infer::WeightRows file(quant::GGML_TYPE_Q8_0, 160, rows, {{reader, 37, data.size()}});
        check_rows(file, data, row_bytes, ids, 8);
        require(file.host_bytes() == 0 && file.shared_bytes() == 0, "a buffered source counts I/O windows it does not hold");

        bool bad_width = false;
        try { infer::WeightRows bad(quant::GGML_TYPE_Q8_0, 159, rows, {{reader, 37, data.size()}}); }
        catch (const std::runtime_error&) { bad_width = true; }
        require(bad_width, "a partial quantized row was accepted");
        bool bad_extent = false;
        try { infer::WeightRows bad(quant::GGML_TYPE_Q8_0, 160, rows, {{reader, 37, data.size() - 1}}); }
        catch (const std::invalid_argument&) { bad_extent = true; }
        require(bad_extent, "a file extent that disagrees with its shape was accepted");
        bool zero_columns = false;
        try { infer::WeightRows bad(quant::GGML_TYPE_Q8_0, 0, 1, {{reader, 37, 0}}); }
        catch (const std::invalid_argument&) { zero_columns = true; }
        require(zero_columns, "a table with zero columns was accepted");
        bool ids_overflow = false;
        try { infer::WeightRows bad(quant::GGML_TYPE_Q8_0, 160, size_t(uint64_t(UINT32_MAX) + 2), {{reader, 37, SIZE_MAX}}); }
        catch (const std::invalid_argument&) { ids_overflow = true; }
        require(ids_overflow, "a table with rows outside the ID range was accepted");
        bool no_reader = false;
        try { infer::WeightRows bad(quant::GGML_TYPE_Q8_0, 160, rows, {{nullptr, 37, data.size()}}); }
        catch (const std::invalid_argument&) { no_reader = true; }
        require(no_reader, "a table without a file reader was accepted");

        infer::WeightRows::Scratch scratch(file, ids.size());
        const auto empty = read_rows(file, nullptr, 0, scratch);
        require(!empty.data && !empty.ids && !empty.remap && !empty.unique && !empty.requested && empty.row_bytes == row_bytes,
                "an empty null-ID request has the wrong result");
        const auto previous = read_rows(file, ids.data(), ids.size(), scratch);
        std::vector<uint8_t> before(previous.data, previous.data + previous.unique * row_bytes);
        bool invalid = false;
        try {
            const uint32_t bad_ids[] = {3, uint32_t(rows)};
            read_rows(file, bad_ids, 2, scratch);
        } catch (const std::out_of_range&) { invalid = true; }
        require(invalid, "an out-of-range row id was accepted");
        require(std::equal(before.begin(), before.end(), previous.data), "an invalid id changed row output before refusal");
        bool over_capacity = false;
        infer::WeightRows::Scratch short_capacity(file, 2);
        const uint32_t small_ids[] = {2, 3};
        const auto small = read_rows(file, small_ids, 2, short_capacity);
        std::vector<uint8_t> small_before(small.data, small.data + 2 * row_bytes);
        try { read_rows(file, ids.data(), ids.size(), short_capacity); }
        catch (const std::length_error&) { over_capacity = true; }
        require(over_capacity, "a request past scratch capacity was accepted");
        require(std::equal(small_before.begin(), small_before.end(), small.data), "an over-capacity request changed row output");
        bool missing_ids = false;
        try { read_rows(file, nullptr, 1, scratch); }
        catch (const std::invalid_argument&) { missing_ids = true; }
        require(missing_ids, "a nonempty null-ID request was accepted");
        bool bad_file_extent = false;
        try { infer::WeightRows bad(quant::GGML_TYPE_Q8_0, 160, rows, {{reader, 37, data.size() + 1}}); }
        catch (const std::invalid_argument&) { bad_file_extent = true; }
        require(bad_file_extent, "a file span beyond the reader extent was accepted");
        // A row wider than the I/O window is assembled from bounded reads.
        const size_t wide_row = quant::row_bytes(quant::GGML_TYPE_Q8_0, 4096);
        const auto wide = payload(4, wide_row);
        const auto wide_path = dir / "weight-rows-wide.bin";
        std::vector<uint8_t> wide_file(11, 0x7c);
        wide_file.insert(wide_file.end(), wide.begin(), wide.end());
        save(wide_path, wide_file);
        auto wide_reader = std::make_shared<const format::FileReader>(wide_path.u8string());
        const infer::WeightRows wide_source(quant::GGML_TYPE_Q8_0, 4096, 4, {{wide_reader, 11, wide.size()}});
        check_rows(wide_source, wide, wide_row, {3, 0, 3}, 3);
        bool incompatible = false;
        infer::WeightRows::Scratch wide_scratch(wide_source, ids.size());
        try { read_rows(file, ids.data(), ids.size(), wide_scratch); }
        catch (const std::invalid_argument&) { incompatible = true; }
        require(incompatible, "scratch of another row layout was reused");

        // A read started ahead gives at finish the file's rows; finish without a start is refused.
        {
            infer::WeightRows::Scratch ahead(file, ids.size());
            file.start(ids.data(), ids.size(), ahead);
            const auto got = file.finish(ahead);
            bool same = got.unique == 4 && got.requested == ids.size();
            for (size_t i = 0; i < ids.size() && same; ++i)
                same = std::equal(got.data + got.remap[i] * row_bytes, got.data + (got.remap[i] + 1) * row_bytes, data.data() + size_t(ids[i]) * row_bytes);
            require(same, "a file read started ahead gave other rows at finish");
            bool unstarted = false;
            try { file.finish(ahead); }
            catch (const std::logic_error&) { unstarted = true; }
            require(unstarted, "finish without a started read was accepted");
            // A read started and never finished is dropped by the next start, whose rows are its own.
            const uint32_t first[] = {0, 1}, second[] = {6, 7, 6};
            file.start(first, 2, ahead);
            file.start(second, 3, ahead);
            const auto next = file.finish(ahead);
            require(next.unique == 2 && next.ids[0] == 6 && next.ids[1] == 7 && next.remap[0] == 0 && next.remap[2] == 0 &&
                        std::equal(next.data, next.data + 2 * row_bytes, data.data() + 6 * row_bytes),
                    "a read started over an abandoned one did not give its own rows");
            // A start that fails once its checks have passed, here at its first allocation, leaves finish refusing, never giving the last read's rows under the new ids.
            infer::WeightRows::Scratch failing(file, ids.size());
            read_rows(file, ids.data(), ids.size(), failing);
            const uint32_t others[] = {0, 5};
            bool start_failed = false;
            fail_allocations = true;
            try { file.start(others, 2, failing); } catch (const std::bad_alloc&) { start_failed = true; }
            fail_allocations = false;
            require(start_failed, "the injected allocation failure did not fail the start");
            bool refused = false;
            try { file.finish(failing); } catch (const std::logic_error&) { refused = true; }
            require(refused, "finish after a failed start gave the last read's rows");
            // A scratch dropped with its read in flight waits for it.
            infer::WeightRows::Scratch dropped(file, ids.size());
            file.start(ids.data(), ids.size(), dropped);
        }

        store_checks(dir);
        store_growth_checks(dir);
        prefetch_checks(dir);
        short_read_first(dir);
        read_depth_follows_the_rate();
        long_read_gives_way(dir);
        whole_checks(dir, false);
        parts_checks(dir, false);

        // Many spans, more than the read threads, each read into its own place: a table of 600 rows asked for every third row and some twice.
        {
            const size_t many = 600;
            const auto table = payload(many, row_bytes);
            std::vector<uint8_t> table_file(5, 0x33);
            table_file.insert(table_file.end(), table.begin(), table.end());
            const auto table_path = dir / "weight-rows-many.bin";
            save(table_path, table_file);
            auto table_reader = std::make_shared<const format::FileReader>(table_path.u8string());
            const infer::WeightRows table_source(quant::GGML_TYPE_Q8_0, 160, many, {{table_reader, 5, table.size()}});
            std::vector<uint32_t> spread;
            for (uint32_t r = 0; r < many; r += 3) spread.push_back(r);
            for (uint32_t r = 0; r < many; r += 30) spread.push_back(r + 1);
            for (uint32_t r = 0; r < 40; ++r) spread.push_back(r * 7 % many);
            std::reverse(spread.begin(), spread.end());
            check_rows(table_source, table, row_bytes, spread, spread.size());
        }

        std::vector<std::thread> threads;
        std::vector<int> thread_ok(4, 0);
        for (size_t t = 0; t < thread_ok.size(); ++t) {
            threads.emplace_back([&, t] {
                try {
                    infer::WeightRows::Scratch local(file, ids.size());
                    const auto got = read_rows(file, ids.data(), ids.size(), local);
                    bool same = got.unique == 4 && got.remap[0] == got.remap[2] && got.remap[1] != got.remap[0];
                    for (size_t i = 0; i < got.unique && same; ++i)
                        same = got.ids[i] < rows && std::equal(got.data + i * row_bytes, got.data + (i + 1) * row_bytes,
                                                               data.data() + size_t(got.ids[i]) * row_bytes);
                    for (size_t i = 0; i < ids.size() && same; ++i)
                        same = got.remap[i] < got.unique && got.ids[got.remap[i]] == ids[i];
                    thread_ok[t] = same;
                } catch (...) {}
            });
        }
        for (auto& thread : threads) thread.join();
        for (int ok : thread_ok) require(ok == 1, "concurrent readers with separate scratch disagreed");

        // A shrink after construction must not publish partial rows.
#if !defined(_WIN32)
        const auto short_path = dir / "weight-rows-short.bin";
        save(short_path, file_bytes);
        auto short_reader = std::make_shared<const format::FileReader>(short_path.u8string());
        const infer::WeightRows short_source(quant::GGML_TYPE_Q8_0, 160, rows, {{short_reader, 37, data.size()}});
        std::filesystem::resize_file(short_path, 37 + data.size() - 1);
        infer::WeightRows::Scratch short_scratch(short_source, ids.size());
        bool short_read = false;
        try { read_rows(short_source, ids.data(), ids.size(), short_scratch); }
        catch (const std::runtime_error&) { short_read = true; }
        require(short_read, "a short file read was accepted");
        // Started ahead, the short read fails at finish and leaves no rows.
        short_source.start(ids.data(), ids.size(), short_scratch);
        bool short_finish = false;
        try { short_source.finish(short_scratch); }
        catch (const std::runtime_error&) { short_finish = true; }
        require(short_finish, "a short file read started ahead was accepted at finish");
#endif

        // Two tables on one set of threads, read at once by several callers: each gives its own rows.
        {
            auto rows_reader = std::make_shared<const format::FileReader>(path.u8string());
            const auto shared = std::make_shared<infer::WeightRows::Threads>();
            const size_t half = rows / 2;
            const infer::WeightRows low(quant::GGML_TYPE_Q8_0, 160, half, {{rows_reader, 37, half * row_bytes}}, shared);
            const infer::WeightRows high(quant::GGML_TYPE_Q8_0, 160, half, {{rows_reader, 37 + half * row_bytes, half * row_bytes}}, shared);
            std::vector<uint32_t> all(half);
            for (size_t i = 0; i < half; ++i) all[i] = uint32_t(half - 1 - i);
            infer::WeightRows::Scratch a(low, half), b(high, half);
            for (int round = 0; round < 20; ++round) {
                low.start(all.data(), half, a);
                high.start(all.data(), half, b);
                const auto second = high.finish(b), first = low.finish(a);
                for (size_t i = 0; i < half; ++i)
                    require(!std::memcmp(first.data + first.remap[i] * row_bytes, data.data() + all[i] * row_bytes, row_bytes) &&
                                !std::memcmp(second.data + second.remap[i] * row_bytes, data.data() + (half + all[i]) * row_bytes, row_bytes),
                            "two tables on one set of threads gave wrong rows");
            }
        }
        // Direct reads are checked only on file systems that support them.
        try {
            const auto eof_path = dir / "weight-rows-direct-eof.bin";
            std::vector<uint8_t> eof_file(37, 0xa5);
            eof_file.insert(eof_file.end(), data.begin(), data.end());
            save(eof_path, eof_file);
            auto direct = std::make_shared<const format::FileReader>(eof_path.u8string(), true);
            const infer::WeightRows direct_source(quant::GGML_TYPE_Q8_0, 160, rows, {{direct, 37, data.size()}});
            check_rows(direct_source, data, row_bytes, ids, 8);
            require(direct_source.shared_bytes() == (infer::WeightRows::kMostReadThreads - 1 + infer::WeightRows::kOwnThreads) * direct->granule(),
                    "a direct source does not count an aligned window for each of its readers");

            if (direct->granule() <= (size_t(1) << 20)) {
                const size_t g = direct->granule();
                const size_t columns = (g / quant::Q8_0_TYPESIZE + 1) * quant::Q8_0_BLOCK;
                const size_t large_row = quant::row_bytes(quant::GGML_TYPE_Q8_0, columns);
                const auto large = payload(2, large_row);
                std::vector<uint8_t> large_file(11, 0x7c);
                large_file.insert(large_file.end(), large.begin(), large.end());
                large_file.resize(large_file.size() + 2 * g, 0x55);
                const auto large_path = dir / "weight-rows-direct-wide.bin";
                save(large_path, large_file);
                auto large_reader = std::make_shared<const format::FileReader>(large_path.u8string(), true);
                const infer::WeightRows large_source(quant::GGML_TYPE_Q8_0, columns, 2, {{large_reader, 11, large.size()}});
                check_rows(large_source, large, large_row, {1, 0}, 2);
            }
            whole_checks(dir, true);
            parts_checks(dir, true);
            std::cout << "weight-rows: direct reads, granule " << direct->granule() << "\n";
        } catch (const format::DirectUnavailable& e) {
            require(std::string(e.what()).find((dir / "weight-rows-direct-eof.bin").u8string()) != std::string::npos,
                    "direct-read refusal does not name the file");
            std::cout << "weight-rows: direct reads unavailable here\n";
        }

        std::cout << "weight-rows: " << checks << " checks passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "weight-rows: FAIL: " << e.what() << "\n";
        return 1;
    }
}
