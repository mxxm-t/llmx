#include <atomic>
#include <array>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <ctime>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include "backends/cpu/cpu_backend.hpp"
#include "op_refusals.hpp"

static std::atomic<int> fail_allocation{-1};

void* operator new(std::size_t size) {
    if (fail_allocation.load() >= 0 && fail_allocation.fetch_sub(1) == 0) {
        fail_allocation.store(-1);
        throw std::bad_alloc();
    }
    if (void* p = std::malloc(size ? size : 1)) return p;
    throw std::bad_alloc();
}
#if defined(__GNUC__)
// Keep GCC's allocation-pair warning from inlining through this test allocator.
__attribute__((noinline))
#endif
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }

struct AllocationFailure {
    explicit AllocationFailure(int after) { fail_allocation.store(after); }
    ~AllocationFailure() { fail_allocation.store(-1); }
};

struct Failure { int worker; };

static void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

static void check_interface(backend::CpuBackend& cpu) {
    cpu.set_threads(2);
    backend::Backend& api = cpu;
    api.set_threads(0);
    require(api.threads_available() == 2, "zero thread hint changed the worker count");
    cpu.run_prefill([&] {
        api.set_threads(0);
        require(api.threads_available() == 2, "zero thread hint changed an active prefill");
    });
    std::atomic<int> workers{0};
    cpu.run_parallel([&](int) { ++workers; });
    require(workers == 2, "zero thread hint changed the pool participants");
    cpu.set_threads(1);

    const std::array<unsigned char, 4> expected{0x31, 0x61, 0x90, 0xee};
    auto bytes = expected;
    unsigned char sentinel = 0x5a;
    const auto live = api.adopt(bytes.data(), bytes.size());
    const auto copy = api.alloc(bytes.size());
    api.write(*copy, 0, expected.data(), expected.size());
    api.copy(*live, 0, *copy, 0, bytes.size());
    std::array<unsigned char, 4> read{};
    api.read(*copy, 0, read.data(), read.size());
    require(read == expected && bytes == expected, "nonempty transfers changed their bytes");

    size_t valid = 0, invalid = 0;
    auto rejects = [&](auto&& work, const char* label) {
        bool rejected = false;
        try { work(); } catch (const std::runtime_error&) { rejected = true; }
        require(rejected, label);
        ++invalid;
    };
    for (const auto& empty : {api.alloc(0), api.adopt(nullptr, 0)}) {
        api.read(*empty, 0, &sentinel, 0); ++valid;
        api.write(*empty, 0, &sentinel, 0); ++valid;
        api.write(*empty, 0, nullptr, 0); ++valid;
        api.copy(*empty, 0, *empty, 0, 0); ++valid;
        api.copy(*live, bytes.size(), *empty, 0, 0); ++valid;
        api.copy(*empty, 0, *live, bytes.size(), 0); ++valid;
        rejects([&] { api.read(*empty, 1, &sentinel, 0); }, "empty read accepted an invalid offset");
        rejects([&] { api.write(*empty, 1, nullptr, 0); }, "empty write accepted an invalid offset");
        rejects([&] { api.copy(*empty, 1, *live, 0, 0); }, "empty copy accepted an invalid destination offset");
        rejects([&] { api.copy(*live, 0, *empty, 1, 0); }, "empty copy accepted an invalid source offset");
    }
    api.read(*live, bytes.size(), &sentinel, 0); ++valid;
    api.write(*live, bytes.size(), nullptr, 0); ++valid;
    api.copy(*live, bytes.size(), *live, bytes.size(), 0); ++valid;
    rejects([&] { api.read(*live, bytes.size() + 1, &sentinel, 0); }, "read accepted an offset beyond the end");
    rejects([&] { api.write(*live, bytes.size() + 1, nullptr, 0); }, "write accepted an offset beyond the end");
    rejects([&] { api.copy(*live, bytes.size() + 1, *copy, 0, 0); }, "copy accepted an offset beyond the destination");
    rejects([&] { api.copy(*live, 0, *copy, bytes.size() + 1, 0); }, "copy accepted an offset beyond the source");
    rejects([&] { api.write(*live, 0, nullptr, 1); }, "nonempty write accepted a null source");
    require(bytes == expected && sentinel == 0x5a, "empty or rejected transfer changed storage");
    std::printf("CPU interface: %zu empty transfers, %zu rejected ranges/sources, 3 thread-hint checks passed\n", valid, invalid);
}

// Every op sizes a row through quant::row_bytes, so each refuses a row that ends inside a block rather than truncating it, and row runs are checked whole before any row is computed.
static void check_contracts(backend::CpuBackend& cpu) {
    size_t refused = 0;
    auto rejects = [&](auto&& work, const char* label) {
        bool rejected = false;
        try { work(); } catch (const std::runtime_error&) { rejected = true; }
        require(rejected, label);
        ++refused;
    };
    for (uint32_t id = 0; id <= 44; ++id) {
        const auto* storage = quant::storage_type(id);
        const auto* kernel = quant::Registry::instance().get(id);
        const bool implemented = id == 0 || id == 1 || id == 2 || id == 3 || id == 6 || id == 7 || id == 8 || id == 10 || id == 11 || id == 12 || id == 13 || id == 14 || id == 16 || id == 17 || id == 18 || id == 19 || id == 20 || id == 21 || id == 22 || id == 23 || id == 29 || id == 30 || id == 34 || id == 35 || id == 39 || id == 40 || id == 41 || id == 42 || id == 43;
        require(bool(kernel) == implemented && cpu.supports_type(id) == implemented,
                "storage metadata changed execution support");
        if (kernel) {
            require(storage && std::strcmp(kernel->name, storage->name) == 0 && kernel->block_size == storage->block_size &&
                    kernel->type_size == storage->type_size, "decoder metadata differs from storage metadata");
        }
    }
    auto refusal = [&](uint32_t id, size_t width, size_t rows, const char* expected) {
        std::string error;
        try { quant::row_bytes(id, width, rows); }
        catch (const std::runtime_error& e) { error = e.what(); }
        require(error == expected, "row sizing refusal text or ordering changed");
        ++refused;
    };
    refusal(9999, std::numeric_limits<size_t>::max(), 2, "quant: unsupported tensor type 9999");
    refusal(4, std::numeric_limits<size_t>::max(), 0, "quant: unsupported tensor type 4");
    refusal(quant::GGML_TYPE_Q8_0, 48, 0, "quant: a row of 48 values is not whole Q8_0 blocks");
    refusal(10, 128, std::numeric_limits<size_t>::max(), "quant: a row of 128 values is not whole Q2_K blocks");
    refusal(1, size_t(1) << 63, 1, "quant: row size overflows");
    require(quant::row_bytes(1, 37) == 74 && quant::row_bytes(30, 37, 2) == 148 && quant::row_bytes(10, 512, 3) == 504 &&
            quant::row_bytes(1, std::numeric_limits<size_t>::max(), 0) == 0,
            "known storage was not sized by its layout");
    require(quant::row_bytes(quant::GGML_TYPE_F32, 37) == 148 && quant::row_bytes(quant::GGML_TYPE_Q8_0, 64) == 68 &&
            quant::row_bytes(quant::GGML_TYPE_Q6_K, 512) == 420, "row bytes differ from the block layout");
    rejects([] { quant::row_bytes(quant::GGML_TYPE_Q4_K, 128); }, "a row inside one K-quant block was sized");
    rejects([] { quant::row_bytes(9999, 32); }, "an unknown type was sized");
    rejects([] { quant::row_bytes(quant::GGML_TYPE_Q8_0, std::numeric_limits<size_t>::max() / 32 * 32); },
            "a row size that wraps was returned");
    // Several rows, and none: zero rows take zero bytes however wide a whole-block row, and the type and the block are checked all the same.
    require(quant::row_bytes(quant::GGML_TYPE_Q8_0, 64, 3) == 204 &&
            quant::row_bytes(quant::GGML_TYPE_Q8_0, std::numeric_limits<size_t>::max() / 32 * 32, 0) == 0,
            "rows of whole blocks differ from the block layout");
    rejects([] { quant::row_bytes(9999, 32, 0); }, "an unknown type was sized with no rows");
    rejects([] { quant::row_bytes(quant::GGML_TYPE_Q8_0, 48, 0); }, "a row inside a block was sized with no rows");
    rejects([] { quant::row_bytes(quant::GGML_TYPE_F32, size_t(1) << 31, size_t(1) << 31); },
            "a size that wraps across rows was returned");
    rejects([] { quant::row_bytes(quant::GGML_TYPE_Q8_0, 32, (size_t(1) << 59) - 1); },
            "a size that wraps across rows of one block was returned");

    // Q8_0 rows of 48 values, a block and a half, with storage for two whole blocks a row so a truncating op would run.
    // One column takes the decode path and two the batched one.
    const size_t nin = 48, nout = 2;
    std::vector<uint8_t> w(nout * 2 * quant::Q8_0_TYPESIZE, 0);
    std::vector<float> x(3 * 64, 1.0f), wf(nout * 64, 1.0f), y(4 * 64, 7.0f);
    const auto wb = cpu.adopt(w.data(), w.size()), wfb = cpu.adopt(wf.data(), wf.size() * sizeof(float));
    const auto xb = cpu.adopt(x.data(), x.size() * sizeof(float)), yb = cpu.adopt(y.data(), y.size() * sizeof(float));
    for (size_t nbatch : {size_t(1), size_t(2)})
        rejects([&] { cpu.matmul({quant::GGML_TYPE_Q8_0, {wb.get(), 0}}, {xb.get(), 0}, {yb.get(), 0}, nin, nout, nbatch); },
                "matmul computed a row that ends inside a block");
    const uint32_t id = 1;
    rejects([&] { cpu.embed({yb.get(), 0}, {quant::GGML_TYPE_Q8_0, {wb.get(), 0}}, nin, nout, &id, 1); },
            "embed gathered a row that ends inside a block");

    // Runs out of order that reach past the call, runs in order that reach past it, runs out of order that would take one path, and runs short of the call.
    // Q8_0 covers the separate float calls and Q4_0 the grouped integer dots, each with whole rows of 64 values.
    const backend::RowRun past[2] = {{3, 1}, {2, 2}}, in_order_past[2] = {{1, 1}, {3, 1}}, merged[2] = {{3, 1}, {2, 1}}, short_of[1] = {{1, 1}};
    for (const backend::RowRuns runs : {backend::RowRuns{past, 2}, backend::RowRuns{in_order_past, 2}, backend::RowRuns{merged, 2}, backend::RowRuns{short_of, 1}}) {
        rejects([&] { cpu.matmul({quant::GGML_TYPE_F32, {wfb.get(), 0}}, {xb.get(), 0}, {yb.get(), 0}, 64, nout, 2, runs); },
                "matmul accepted malformed row runs");
        for (uint32_t type : {quant::GGML_TYPE_Q8_0, quant::GGML_TYPE_Q4_0}) rejects([&] {
            cpu.matmul_group({{{type, {wb.get(), 0}}, {yb.get(), 0}, 1},
                              {{type, {wb.get(), 0}}, {yb.get(), 2}, 1}},
                             {xb.get(), 0}, 64, 2, runs);
        }, "matmul_group accepted malformed row runs");
    }
    for (float v : y) require(v == 7.0f, "a refused call wrote rows");
    std::printf("backend contracts: %zu refusals, no rows written\n", refused);
}

static void check_dispatch(backend::CpuBackend& cpu, int threads, int failing) {
    std::atomic<int> entered{0}, finished{0};
    bool caught = false;
    try {
        cpu.run_parallel([&](int worker) {
            entered.fetch_add(1);
            while (entered.load() != threads) std::this_thread::yield();
            if (worker == failing || failing == -1) {
                finished.fetch_add(1);
                throw Failure{worker};
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            finished.fetch_add(1);
        });
    } catch (const Failure& error) {
        caught = true;
        require(failing == -1 || error.worker == failing, "wrong exception payload");
        require(finished.load() == threads, "exception escaped before workers finished");
    }
    require(caught, "task exception was swallowed");
    std::atomic<int> calls{0};
    cpu.parallel_for(37, [&](int) { calls.fetch_add(1); });
    require(calls.load() == 37, "pool not reusable after exception");
}

static void check_startup() {
    bool success = false;
    int constructor_failures = 0, resize_failures = 0, start_failures = 0;
    for (int after = 0; after < 128 && !success; ++after) {
        try {
            AllocationFailure fail(after);
            backend::CpuBackend cpu;
            success = true;
        } catch (const std::bad_alloc&) { ++constructor_failures; }
    }
    require(success && constructor_failures > 0, "constructor fault sweep incomplete");
    backend::CpuBackend cpu;
    cpu.set_threads(2);
    check_dispatch(cpu, 2, 1);
    success = false;
    for (int after = 0; after < 128 && !success; ++after) {
        try {
            AllocationFailure fail(after);
            cpu.set_threads(3);
            success = true;
        } catch (const std::bad_alloc&) {
            ++resize_failures;
            require(cpu.threads_available() == 2, "failed count change did not keep the count");
            check_dispatch(cpu, 2, 0);
        }
    }
    require(success && resize_failures > 0, "resize fault sweep incomplete");
    success = false;
    // The first dispatch at a count starts the pool, so that is where a start fails; the count stays, and the next dispatch starts the whole pool without a new count.
    for (int after = 0; after < 128 && !success; ++after) {
        cpu.set_threads(1);
        cpu.set_threads(4);
        try {
            AllocationFailure fail(after);
            cpu.run_parallel([](int) {});
            success = true;
        } catch (const std::bad_alloc&) {
            ++start_failures;
            require(cpu.threads_available() == 4, "a failed start changed the count");
            const size_t started = cpu.workers_started();
            std::atomic<int> participants{0};
            cpu.run_parallel([&](int) { ++participants; });
            require(participants == 4 && cpu.workers_started() == started + 3, "the dispatch after a failed start did not start the whole pool");
            check_dispatch(cpu, 4, 2);
        }
    }
    require(success && start_failures > 1, "start fault sweep incomplete");
    std::printf("startup allocation failures: constructor=%d resize=%d start=%d\n",
                constructor_failures, resize_failures, start_failures);
}

// Construction and count changes start no threads; the first dispatch at a count starts one pool of that size, which later dispatches reuse.
static void check_lazy_start() {
    std::atomic<int> participants{0};
    auto dispatch = [&](backend::CpuBackend& cpu) {
        participants = 0;
        cpu.run_parallel([&](int) { ++participants; });
        return participants.load();
    };
    {
        backend::CpuBackend cpu;
        require(cpu.workers_started() == 0, "construction started workers");
        cpu.set_threads(1);
        std::atomic<int> calls{0};
        cpu.parallel_for(1000, [&](int) { ++calls; });
        require(calls == 1000 && dispatch(cpu) == 1, "serial backend dispatch changed");
        require(cpu.workers_started() == 0, "a serial backend started workers");
    }
    backend::CpuBackend cpu;
    cpu.set_threads(3);
    cpu.set_threads(5);
    require(cpu.workers_started() == 0, "a count change before any work started workers");
    require(dispatch(cpu) == 5 && cpu.workers_started() == 4, "first dispatch did not start the pool at the count in use");
    require(dispatch(cpu) == 5 && cpu.workers_started() == 4, "a second dispatch restarted the pool");
    cpu.set_threads(0);
    cpu.set_threads(5);
    require(dispatch(cpu) == 5 && cpu.workers_started() == 4, "an unchanged count restarted the pool");
    cpu.set_threads(2);
    require(cpu.workers_started() == 4, "a count change after work started workers before a dispatch");
    require(dispatch(cpu) == 2 && cpu.workers_started() == 5, "a count change after work did not start a pool of the new size");
    cpu.set_threads(1);
    require(dispatch(cpu) == 1 && cpu.workers_started() == 5, "a serial count started workers");
    std::printf("lazy pool start: %zu workers started for pools of 5 and 2\n", cpu.workers_started());
}

// A run_entrants job ends with the caller's loop and the workers inside it, so a worker that wakes late must skip it, never run a later run_parallel job twice or under a stale count, and a task's exception reaches the caller.
static void check_entrants() {
    backend::CpuBackend cpu;
    cpu.set_threads(4);
    for (int round = 0; round < 4000; ++round) {
        const size_t n = round % 3 == 0 ? 0 : 64;
        std::vector<std::atomic<int>> done(64);
        std::atomic<size_t> next{0};
        cpu.run_entrants([&](int) {
            for (size_t t = next.fetch_add(1); t < n; t = next.fetch_add(1)) ++done[t];
        });
        for (size_t t = 0; t < n; ++t) require(done[t] == 1, "a run_entrants task ran other than once");
        std::atomic<int> seen[4] = {};
        cpu.run_parallel([&](int i) { ++seen[i]; });
        for (auto& s : seen) require(s == 1, "a late entrant changed the next run_parallel's participants");
    }
    std::atomic<size_t> next{0};
    bool threw = false;
    try {
        cpu.run_entrants([&](int) {
            for (size_t t = next.fetch_add(1); t < 64; t = next.fetch_add(1))
                if (t == 37) throw std::runtime_error("task 37");
        });
    } catch (const std::runtime_error& e) {
        threw = std::string(e.what()) == "task 37";
    }
    require(threw, "a run_entrants task's exception did not reach the caller");
    std::atomic<int> participants{0};
    cpu.run_parallel([&](int) { ++participants; });
    require(participants == 4, "the pool after a failed run_entrants job lost participants");
    std::printf("entrants: 4000 rounds of run_entrants then run_parallel, each task once\n");
}

// Four parts counted by index, and those of the workers that ran on the caller.
struct Parts {
    std::atomic<int> seen[4] = {}, by_caller{0};
    const std::thread::id caller = std::this_thread::get_id();
    void run(int w) { ++seen[w]; if (w && std::this_thread::get_id() == caller) ++by_caller; }
    void once(int dispatches) const { for (auto& s : seen) require(s == dispatches, "a part of a dispatch ran other than once"); }
};

#ifndef _WIN32
// Keeps workers off their CPU inside a signal handler until they are let go, `limit_ms` at most, as a busy host does.
namespace held {
static std::atomic<bool> on{false};
static std::atomic<int> inside{0}, limit_ms{0};
static void handler(int) {
    const int saved = errno;
    ++inside;
    for (int i = 0; on && i < limit_ms; ++i) { timespec ms{0, 1000000}; nanosleep(&ms, nullptr); }
    --inside;
    errno = saved;
}
static void hold(const std::vector<pthread_t>& workers, int ms) {
    limit_ms = ms;
    on = true;
    for (pthread_t t : workers) require(pthread_kill(t, SIGUSR1) == 0, "a worker could not be signalled");
}
static void let_go() { on = false; while (inside) std::this_thread::yield(); }
}

// Workers that do not come hold no dispatch up, not even one whose taken part throws, and once they come they leave the finished jobs alone.
static void check_held_workers(backend::CpuBackend& cpu) {
    struct sigaction act = {}, before = {};
    act.sa_handler = held::handler;
    act.sa_flags = SA_RESTART;
    require(sigaction(SIGUSR1, &act, &before) == 0, "no signal handler");
    std::vector<pthread_t> workers(3);
    std::atomic<int> entered{0}, named{0};
    const std::thread::id caller = std::this_thread::get_id();
    // Every part waits for the others, so each worker runs one.
    cpu.run_parallel([&](int) {
        if (std::this_thread::get_id() != caller) workers[size_t(named++)] = pthread_self();
        ++entered;
        while (entered != 4) std::this_thread::yield();
    });
    bool alone = false;
    // A worker caught while it holds the pool's mutex does hold the caller up, so a round may be repeated.
    for (int round = 0; round < 5 && !alone; ++round) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        held::hold(workers, 2000);
        while (held::inside != 3) std::this_thread::yield();
        Parts parts, failed;
        bool threw = false;
        for (int d = 0; d < 4; ++d) {
            try { cpu.run_parallel([&, d](int w) { (d == 2 ? failed : parts).run(w); if (d == 2 && w == 2) throw Failure{w}; }); }
            catch (const Failure& e) { threw = d == 2 && e.worker == 2; }
        }
        alone = held::inside == 3 && parts.by_caller == 9;
        held::let_go();
        require(threw, "the exception of a part was lost");
        cpu.run_parallel([&](int w) { parts.run(w); });
        parts.once(4);
        for (auto& s : failed.seen) require(s <= 1, "a part of a failed dispatch ran more than once");
    }
    require(alone, "a dispatch waited for workers that did not come");
    // Workers stopped wherever they are, between reading a job and taking its part included, over the dispatches that follow.
    for (int round = 0; round < 300; ++round) {
        held::hold({workers[size_t(round) % 3]}, 2);
        Parts parts;
        for (int d = 0; d < 3; ++d) cpu.run_parallel([&](int w) { parts.run(w); });
        held::on = false;
        parts.once(3);
    }
    // Late workers meet the pool's end, and the next pool counts its dispatches from the start.
    held::hold(workers, 2000);
    { Parts parts; cpu.run_parallel([&](int w) { parts.run(w); }); parts.once(1); }
    held::on = false;
    cpu.set_threads(2);
    cpu.set_threads(4);
    { Parts parts; for (int d = 0; d < 3; ++d) cpu.run_parallel([&](int w) { parts.run(w); }); parts.once(3); }
    require(sigaction(SIGUSR1, &before, nullptr) == 0, "the signal handler stayed");
    std::printf("held workers: the caller ran their parts of 4 dispatches\n");
}
#endif

// The caller of run_parallel runs the parts no worker has begun, each part once.
static void check_take_over() {
    backend::CpuBackend cpu;
    cpu.set_threads(4);
    int taken = 0;
    for (int round = 0; round < 300; ++round) {
        if (round % 3 == 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));   // the workers park
        Parts parts;
        cpu.run_parallel([&](int w) { parts.run(w); });
        parts.once(1);
        taken += parts.by_caller;
    }
#ifndef _WIN32
    check_held_workers(cpu);
#endif
    require(taken > 0, "the caller waited for workers that had not begun");
    std::printf("take over: the caller ran %d parts of 300 dispatches\n", taken);
}

int main() {
    try {
        check_startup();
        check_lazy_start();
        check_entrants();
        check_take_over();
        backend::CpuBackend cpu;
        check_interface(cpu);
        check_contracts(cpu);
        std::printf("op refusals: %zu calls refused\n", op_refusals::check(cpu, {"backend: ", "backend: ", false, "argmax over more ids than 32 bits hold", "row mix without its taps", "a row mix reads a row past its table"}));
        for (int threads : {1, 2, 4}) {
            cpu.set_threads(threads);
            for (int repeat = 0; repeat < 10; ++repeat)
                for (int failing = -1; failing < threads; ++failing)
                    check_dispatch(cpu, threads, failing);
            bool caught = false;
            try {
                cpu.parallel_for(64, [](int i) { if (i == 63) throw std::bad_alloc(); });
            } catch (const std::bad_alloc&) { caught = true; }
            require(caught, "allocation exception type was lost");
            check_dispatch(cpu, threads, 0);
        }
        std::puts("backend errors: passed");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    } catch (...) {
        std::fputs("unexpected exception\n", stderr);
        return 1;
    }
}
