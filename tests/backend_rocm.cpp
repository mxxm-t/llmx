// backend-rocm: the ROCm backend's buffers, tickets, refusals and dense F32 ops against the CPU backend, and each op's batch invariance; exits 77 without a runtime or a device.
#include "backends/cpu/cpu_backend.hpp"
#include "backends/devices.hpp"
#include "backends/expert_tier.hpp"
#include "backends/gpu/backend_core.hpp"
#include "backends/gpu/kernels/shapes.h"
#include "backends/kv_storage.hpp"
#include "backends/gpu/kernel_table.hpp"
#include "backends/rocm/rocm_backend.hpp"
#include "backends/rocm/rocm_device.hpp"
#include "backends/rocm/rocm_runtime.hpp"
#include "backends/expert_tier.hpp"
#include "core/bf16.hpp"
#include "core/fp16.hpp"
#include "core/host_memory.hpp"
#include "core/nap.hpp"
#include "format/file_reader.hpp"
#include "deepseek4_checks.hpp"
#include "inkling2_checks.hpp"
#include "model/kv_cache.hpp"
#include "quant/fp4.hpp"
#include "quant/types.hpp"
#include "group_sums.hpp"
#include "moe_checks.hpp"
#include "nemochonk_checks.hpp"
#include "op_refusals.hpp"
#include "qwen35_checks.hpp"
#include "row_classes.hpp"
#include "scratch_growth.hpp"
#include "twin_checks.hpp"
#include "expert_net.hpp"
#include "moe_step.hpp"
#include "attention_tiles.hpp"
#include "expert_wave_twin.hpp"
#include "plan_twins.hpp"
#include "dspine_checks.hpp"
#include "vision_checks.hpp"
#include "route_head_checks.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cfloat>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace backend;

namespace {

int failures = 0;
void require(bool ok, const std::string& what) {
    if (!ok) {
        std::cout << "FAIL " << what << "\n";
        ++failures;
    }
}
template <class F> bool throws(F f) {
    try { f(); } catch (const std::exception&) { return true; }
    return false;
}
// The HIP devices this build has kernels for, in HIP's order, which main fills: the test's device k is HIP's device used[k].
std::vector<int> used;
BackendPtr rocm_backend(size_t k, bool diagnostics = false) { return make_rocm_backend(used.at(k), diagnostics); }
using twin_checks::flash_shapes;
using twin_checks::q8_matrix;
using twin_checks::read;
using twin_checks::twin_rule;
using twin_checks::typed_matrix;
void close(const std::vector<float>& got, const std::vector<float>& want, const std::string& what) { require(twin_checks::f32_close(got, want), what); }
using twin_checks::same;

// The plan's own answer for a shape were every row live (row_of): whether an F32 call sits in a staged box, and whether a one-projection Q4_K call sits in a box of the set's tile at its layout.
static bool staged_box(size_t rows, size_t nin, size_t nout) {
    return row_of(gpu_plan::Op::rows_staged, {{(int)quant::GGML_TYPE_F32, gpu_plan::kAnyType, gpu_plan::kAnyType}, rows, nin, nout}).pick == gpu_plan::Pick::staged_f32;
}
static bool hand_tile(bool lt8, size_t rows, size_t nin, size_t nout) {
    return row_of(gpu_plan::Op::prompt_tile, {{(int)quant::GGML_TYPE_Q4_K, gpu_plan::kAnyType, gpu_plan::kAnyType}, rows, nin, nout, 1, gpu_plan::kInt8, (uint8_t)(lt8 ? gpu_plan::kLayoutLt8 : 0)}).pick == gpu_plan::Pick::set_tile;
}

void buffers(Backend& g) {
    const std::vector<float> x = row_classes::values(1000, 1);
    auto d = g.alloc(4000), h = g.alloc(4000, Memory::host_visible);
    require(read(g, *d, 1000) == std::vector<float>(1000, 0.0f), "device memory reads as zeros");
    require(read(g, *h, 1000) == std::vector<float>(1000, 0.0f), "host-visible memory reads as zeros");
    g.write(*d, 40, x.data() + 10, 400);
    g.copy(*h, 0, *d, 0, 4000);
    g.sync();
    std::vector<float> want(1000, 0.0f);
    std::copy(x.begin() + 10, x.begin() + 110, want.begin() + 10);
    require(read(g, *d, 1000) == want, "a write at an offset reads back");
    require(std::memcmp(h->host_ptr(), want.data(), 4000) == 0, "host-visible memory holds a copy in place after sync");
    auto a = g.adopt(x.data(), 4000);
    require(read(g, *a, 1000) == x, "an adopted buffer holds its bytes");
    // A buffer dropped right after the work that reads it: the work is ordered on the stream before the free.
    {
        auto tmp = g.adopt(x.data(), 4000);
        g.copy(*d, 0, *tmp, 0, 4000);
    }
    require(read(g, *d, 1000) == x, "a buffer dropped after its copy was enqueued gave its bytes");
    // A large buffer dropped while many copies out of it are still queued: hipFree unmaps it at once, so its memory must wait for them.
    {
        const size_t n = size_t(256) << 20;
        auto dst = g.alloc(n);
        {
            auto src = g.alloc(n);
            g.write(*src, 0, x.data(), 4000);
            for (int i = 0; i < 64; ++i) g.copy(*dst, 0, *src, 0, n);
        }
        require(read(g, *dst, 1000) == x, "a large buffer dropped with copies out of it queued gave its bytes");
    }
    require(throws([&] { g.read(*d, 3999, nullptr, 2); }), "a read past the buffer is refused");
    require(throws([&] { g.write(*d, 0, x.data(), 4001); }), "a write past the buffer is refused");
    auto big = [&] { g.alloc(size_t(1) << 50); };
    require(throws(big), "an allocation past the device's memory is refused");
    const Ticket t1 = g.submit(), t2 = g.submit();
    require(t2 == t1 + 1, "tickets increase by one");
    g.wait(t2);
    require(g.done(t1) && g.done(t2), "waited tickets read as done");
    // More tickets than events, so slots are reused.
    for (int i = 0; i < 2100; ++i) g.submit();
    g.sync();
    require(g.done(t2 + 2100), "tickets past the event ring retire");
    // Another thread waits on each ticket while this one keeps launching and submitting, as a scheduler waits on a pass while the next is recorded.
    {
        auto buf = g.alloc(1 << 20);
        std::atomic<Ticket> handed{0};
        std::atomic<bool> stop{false}, ok{true};
        std::thread waiter([&] {
            Ticket seen = 0;
            while (!stop || seen < handed) {
                const Ticket t = handed;
                if (t == seen) continue;
                g.wait(t);
                if (!g.done(t)) ok = false;
                seen = t;
            }
        });
        for (int i = 0; i < 3000; ++i) {
            g.copy(*buf, 0, *buf, 1 << 19, 1 << 19);
            handed = g.submit();
        }
        stop = true;
        waiter.join();
        g.sync();
        require(ok && g.done(handed), "tickets waited on from another thread while this one submits read as done");
    }
    // A ticket another thread is waiting on reads as not done at once: HIP would hold the query until the work ends, stalling a recording thread that only asks.
    {
        const size_t n = size_t(256) << 20;
        auto src = g.alloc(n), dst = g.alloc(n);
        for (int i = 0; i < 256; ++i) g.copy(*dst, 0, *src, 0, n);
        const Ticket t = g.submit();
        std::atomic<bool> entering{false};
        std::thread waiter([&] {
            entering.store(true);
            g.wait(t);
        });
        while (!entering.load()) std::this_thread::yield();
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        const auto from = std::chrono::steady_clock::now();
        const bool early = g.done(t);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count();
        waiter.join();
        if (ms >= 50.0) std::fprintf(stderr, "  done took %.1f ms\n", ms);
        require(!early && ms < 50.0, "a ticket another thread waits on reads as not done without waiting");
        require(g.done(t), "the waited ticket reads as done once its waiter returns");
    }
    // A dropped buffer's memory goes back without draining the work queued after the drop: hipFree waits for every stream of the device, so a submitting or waiting thread that freed would sit behind all of that work.
    {
        const size_t n = size_t(256) << 20, dropped = size_t(512) << 20;
        auto src = g.alloc(n), dst = g.alloc(n);
        g.sync();
        const size_t before = g.memory_available().value_or(0);
        auto heavy = [&] {
            for (int i = 0; i < 256; ++i) g.copy(*dst, 0, *src, 0, n);
        };
        auto since = [](std::chrono::steady_clock::time_point from) {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count();
        };
        // Through a submission: the drop's ticket is seen done, then the next submission follows a long queue.
        {
            auto victim = g.alloc(dropped);
            g.copy(*victim, 0, *src, 0, n);
        }
        const Ticket t1 = g.submit();
        while (!g.done(t1)) {}
        heavy();
        auto from = std::chrono::steady_clock::now();
        const Ticket t2 = g.submit();
        double ms = since(from);
        const bool queued = !g.done(t2);
        if (ms >= 50.0 || !queued) std::fprintf(stderr, "  submit after a drop took %.1f ms\n", ms);
        require(queued && ms < 50.0, "a submission leaves a dropped buffer's free to run beside the work queued before it");
        g.sync();
        // Through a wait: the drop's ticket is waited on while a long queue follows it.
        {
            auto victim = g.alloc(dropped);
            g.copy(*victim, 0, *src, 0, n);
        }
        const Ticket t3 = g.submit();
        heavy();
        const Ticket t4 = g.submit();
        from = std::chrono::steady_clock::now();
        g.wait(t3);
        ms = since(from);
        const bool waiting = !g.done(t4);
        if (ms >= 50.0 || !waiting) std::fprintf(stderr, "  wait after a drop took %.1f ms\n", ms);
        require(waiting && ms < 50.0, "a wait leaves a dropped buffer's free to run beside the work queued after it");
        g.sync();
        // The fit reads free memory right after sync, so the drops' memory must be back then, with no polling.
        require(g.memory_available().value_or(0) + (size_t(64) << 20) >= before, "dropped buffers' memory is free again at once after sync");
        // A drop after the last ticket, with work queued before it, goes back at sync too.
        {
            auto victim = g.alloc(dropped);
            g.copy(*victim, 0, *src, 0, n);
            heavy();
            (void)g.submit();
        }
        g.sync();
        require(g.memory_available().value_or(0) + (size_t(64) << 20) >= before, "a buffer dropped after the last submission is free again at once after sync");
        // An allocation the device refuses waits for dropped memory whose work is still queued, and is still refused with nothing dropped.
        const size_t want = size_t(1) << 30, chunk = size_t(256) << 20;
        auto victim = g.alloc(want);
        std::vector<BufferPtr> fill;
        auto fill_up = [&] {
            while (g.memory_available().value_or(0) >= chunk + want / 2) {
                BufferPtr f;
                if (throws([&] { f = g.alloc(chunk); })) break;
                fill.push_back(f);
            }
        };
        // Filled again after a sync, so memory a sync gives back late still leaves less than one allocation.
        fill_up();
        g.sync();
        fill_up();
#if defined(_WIN32)
        // WDDM places an allocation past the free device memory in host memory rather than refuse it (docs/ROCM.md, Windows).
        if (!throws([&] { g.alloc(want); })) std::cout << "backend-rocm: an allocation past the free memory is placed by WDDM, so no refusal to check\n";
#else
        require(throws([&] { g.alloc(want); }), "an allocation past the free memory is refused with nothing dropped");
#endif
        g.copy(*victim, 0, *src, 0, n);
        heavy();
        victim.reset();
        const Ticket t5 = g.submit();
        const bool pending = !g.done(t5);
        BufferPtr again;
        const bool refused = throws([&] { again = g.alloc(want); });
        if (refused || !pending) std::fprintf(stderr, "  retry: work queued %d, refused %d, free %zu\n", int(pending), int(refused), g.memory_available().value_or(0));
        require(pending && !refused && again && again->size() == want, "an allocation the device refuses takes the memory of a buffer dropped under a ticket with work queued");
        again.reset();
        fill.clear();
        g.sync();
    }
}

#if defined(__linux__)
// Pages taken away under a registration stop the queues, which the driver counts and the backend reads within its watch's second, in a container too, whose pid the driver does not know.
void stopped_queues(Backend& g) {
    const std::optional<uint64_t> before = g.held_queues.ms();
    if (!before) {
        std::cout << "backend-rocm: the driver does not say how long it stopped the queues, not checked\n";
        return;
    }
    const size_t bytes = size_t(16) << 20;
    core::HostPages pages(bytes);
    std::memset(pages.data(), 1, bytes);
    const BufferPtr view = g.wrap_host(pages.data(), bytes), d = g.alloc(bytes);
    if (!view) throw std::runtime_error("backend-rocm: host pages could not be wrapped");
    g.copy(*d, 0, *view, 0, bytes);
    g.wait(g.submit());
    for (const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(20); g.held_queues.ms() == before && std::chrono::steady_clock::now() < until; std::this_thread::sleep_for(std::chrono::milliseconds(50))) {
        madvise(pages.data(), bytes, MADV_DONTNEED);
        std::memset(pages.data(), 1, bytes);
    }
    std::cout << "backend-rocm: queues stopped for " << *before << " ms, then " << g.held_queues.ms().value_or(0) << " ms\n";
    require(g.held_queues.ms() > before, "the driver stopped the queues and the backend did not read it");
}
#endif

// Host memory a device copies from in place (Backend::wrap_host): the caller frees it once its views are gone, so a dropped view must leave it unregistered and the next memory at its address must read as itself.
void host_views(Backend& g) {
    HipFn& f = hip();
    const size_t n = 1 << 16, bytes = n * sizeof(float);
    std::vector<float> x(n);
    for (size_t i = 0; i < n; ++i) x[i] = float(i) * 0.5f;
    {
        // A view dropped after its copy ran, with no backend wait since, must unregister at once: a raw device synchronize does not run the backend's deferred cleanup.
        using SyncFn = hipError_t (*)();
        const SyncFn device_sync = reinterpret_cast<SyncFn>(hip_symbol("hipDeviceSynchronize"));
        require(device_sync != nullptr, "hipDeviceSynchronize was not found");
        if (device_sync) {
            core::HostPages pages(bytes);
            std::memcpy(pages.data(), x.data(), bytes);
            BufferPtr view = g.wrap_host(pages.data(), bytes), d = g.alloc(bytes);
            g.copy(*d, 0, *view, 0, bytes);
            g.submit();
            require(device_sync() == hipSuccess, "hipDeviceSynchronize failed");
            view.reset();
            const hipError_t u = f.hipHostUnregister(pages.data());
            require(u == hipErrorHostMemoryNotRegistered, std::string("host pages whose view dropped after a raw device synchronize stayed registered: ") + f.hipGetErrorName(u));
            g.wait(g.submit());
        }
    }
    void* first = nullptr;
    {
        core::HostPages pages(bytes);
        first = pages.data();
        std::memcpy(pages.data(), x.data(), bytes);
        BufferPtr view = g.wrap_host(pages.data(), bytes), again = g.wrap_host(pages.data(), bytes);
        require(view && again && view->host_ptr() == pages.data(), "host pages were not wrapped twice");
        require(!g.wrap_host(pages.data(), bytes / 2), "a second span at a wrapped address was wrapped");
        BufferPtr d = g.alloc(bytes), e = g.alloc(bytes);
        g.copy(*d, 0, *view, 0, bytes);
        g.wait(g.submit());
        // One view dropped, and its stream moved on past the drop, leaves the other its registration.
        view.reset();
        g.wait(g.submit());
        g.copy(*e, 0, *again, 0, bytes);
        require(read(g, *e, n) == x, "a copy through a view after another view of its memory dropped is not its bytes");
        require(read(g, *d, n) == x, "a copy out of wrapped host pages is not their bytes");
        again.reset();
        // HIP takes a second registration of a span and drops it at one unregister, so the probe is the unregister: it must find nothing left.
        const hipError_t u = f.hipHostUnregister(pages.data());
        require(u == hipErrorHostMemoryNotRegistered, std::string("host pages whose views were dropped stayed registered: ") + f.hipGetErrorName(u));
        if (u != hipErrorHostMemoryNotRegistered) return;
    }
    core::HostPages pages(bytes);
    for (size_t i = 0; i < n; ++i) x[i] = -float(i);
    std::memcpy(pages.data(), x.data(), bytes);
    BufferPtr view = g.wrap_host(pages.data(), bytes), d = g.alloc(bytes);
    require(view != nullptr, "host pages mapped after others were freed were not wrapped");
    g.copy(*d, 0, *view, 0, bytes);
    require(read(g, *d, n) == x, "a copy out of host pages mapped after others were freed is not their bytes");
    // Rows gathered out of wrapped pages keep every bit pattern, and a weight's gathered rows count as written ones, so a matrix marked for a repack is packed behind its last.
    {
        std::vector<uint32_t> bits(n);
        for (size_t i = 0; i < n; ++i) bits[i] = uint32_t(i * 2654435761u) | (i % 5 ? 0u : 0x7f800001u);
        std::memcpy(pages.data(), bits.data(), bytes);
        const size_t stride = 136, width = 68, rows = 400, from = 68 + 8;
        BufferPtr packed = g.alloc_weight(rows * width * sizeof(float));
        g.copy_rows({packed.get(), 0}, width, {view.get(), from}, stride, 150, width, false);
        g.copy_rows({packed.get(), 150 * width}, width, {view.get(), from + 150 * stride}, stride, rows - 150, width, false);
        std::vector<uint32_t> got(rows * width);
        g.read(*packed, 0, got.data(), got.size() * sizeof(uint32_t));
        bool same = true;
        for (size_t r = 0; r < rows; ++r) same = same && !std::memcmp(&got[r * width], &bits[from + r * stride], width * sizeof(uint32_t));
        require(same, "rows gathered out of wrapped host pages are not their bytes");
    }
    std::cout << "backend-rocm: wrapped host pages copy in place, give their rows to a gather and drop their registration with their last view"
              << (pages.data() == first ? ", the second at the first's address\n" : "\n");
    if (used.size() < 2) return;
    // Two members of a head group: member 0's view dropped, member 1 still copies into the memory, and once its view drops nothing is registered.
    BackendPtr h = rocm_backend(1);
    core::HostPages rows(bytes);
    std::vector<BufferPtr> views = {g.wrap_host(rows.data(), bytes), h->wrap_host(rows.data(), bytes)};
    require(views[0] && views[1], "two members did not wrap one host memory");
    views[0].reset();
    g.wait(g.submit());
    BufferPtr src = h->alloc(bytes);
    h->write(*src, 0, x.data(), bytes);
    h->copy(*views[1], 0, *src, 0, bytes);
    h->wait(h->submit());
    require(std::memcmp(rows.data(), x.data(), bytes) == 0, "a member's copy into host memory after the other member's view dropped is not its rows");
    views[1].reset();
    h->wait(h->submit());
    const hipError_t u = f.hipHostUnregister(rows.data());
    require(u == hipErrorHostMemoryNotRegistered, std::string("host memory both members' views dropped stayed registered: ") + f.hipGetErrorName(u));
    std::cout << "backend-rocm: a member copies into host memory after the other member's view dropped, and the last drop unregisters it\n";
}

void refusals(Backend& g) {
    std::vector<uint8_t> q4k(144 * 4, 0);
    auto w = g.adopt(q4k.data(), q4k.size());
    auto x = g.alloc(256 * 4), y = g.alloc(16);
    require(g.supports_type(quant::GGML_TYPE_F32) && g.supports_type(quant::GGML_TYPE_Q8_0) && g.supports_type(quant::GGML_TYPE_Q4_K) && !g.supports_type(quant::GGML_TYPE_I8),
            "the backend supports the types of its descriptor table and no other");
    require(throws([&] { g.matmul({quant::GGML_TYPE_I8, {w.get(), 0}}, {x.get(), 0}, {y.get(), 0}, 256, 4, 1); }), "an I8 matmul is refused");
    require(throws([&] { g.matmul({quant::GGML_TYPE_Q4_K, {w.get(), 0}}, {x.get(), 0}, {y.get(), 0}, 128, 4, 1); }), "a Q4_K row ending inside a block is refused");
    require(throws([&] { g.matmul({quant::GGML_TYPE_Q8_0, {w.get(), 0}}, {x.get(), 0}, {y.get(), 0}, 48, 4, 1); }), "a Q8_0 row ending inside a block is refused");
    // The ops ROCm implements are its `implements`, which the kernel checks below reach one by one: every op but the ones it lacks.
    // The loop ends at Op's last enumerator (backend.hpp), so an Op appended there moves this end with it.
    for (int i = 0; i <= int(Op::gate_mix_sigmoid_lerp); ++i) {
        const Op op = Op(i);
        const bool lacked = op == Op::mixed_experts;
        require(g.implements(op) != lacked, std::string("the backend reports ") + backend::op_name(op) + (lacked ? ", which it lacks" : " as it lacks it"));
    }
}

// Plain host memory copied to the card, on to another buffer there and back, and bytes written on the card saved: each round's bytes arrive, on an idle stream, behind each other and with the ring's thread busy.
void plain_copies(Backend& g) {
    g.ready_plain();
    size_t old = 0;
    for (const size_t bytes : {size_t(4096), size_t(65536), size_t(496640), size_t(4) << 20, size_t(32) << 20}) {
        const size_t n = bytes / sizeof(float);
        const int rounds = bytes > (size_t(4) << 20) ? 6 : 24;
        auto landed = g.alloc(rounds * bytes, Memory::device), next = g.alloc(rounds * bytes, Memory::device), back = g.alloc(rounds * bytes, Memory::host), made = g.alloc(rounds * bytes, Memory::device), saved = g.alloc(rounds * bytes, Memory::host), busy = g.alloc(size_t(64) << 20, Memory::host);
        BufferPtr from[2] = {g.alloc(bytes, Memory::host), g.alloc(bytes, Memory::host)};
        std::vector<float> x(n), all(rounds * n), much((size_t(64) << 20) / sizeof(float), 1.0f);
        int turn = 0;
        for (const char* arm : {"idle", "behind", "busy thread"}) {
            const bool idle = std::string(arm) != "behind", work = std::string(arm) == "busy thread";
            const auto value = [&](int r, size_t i) { return float((size_t(turn * rounds + r + 1) * 8191 + i) & 0xffffff); };
            g.sync();
            for (int r = 0; r < rounds; ++r) {
                for (size_t i = 0; i < n; ++i) x[i] = value(r, i);
                if (work) g.write(*busy, 0, much.data(), much.size() * sizeof(float));
                g.write(*from[r % 2], 0, x.data(), bytes);
                g.copy(*landed, r * bytes, *from[r % 2], 0, bytes);
                g.copy(*next, r * bytes, *landed, r * bytes, bytes);
                g.copy(*back, r * bytes, *next, r * bytes, bytes);
                g.write(*made, r * bytes, x.data(), bytes);
                g.copy(*saved, r * bytes, *made, r * bytes, bytes);
                const backend::Ticket t = g.submit();
                if (idle) g.wait(t);
            }
            g.sync();
            const std::pair<const char*, Buffer*> ends[] = {{"to the card", landed.get()}, {"on the card", next.get()}, {"back to the host", back.get()}, {"written on the card and saved", saved.get()}};
            for (const auto& [end, at] : ends) {
                g.read(*at, 0, all.data(), all.size() * sizeof(float));
                size_t whole = 0, part = 0;
                for (int r = 0; r < rounds; ++r) {
                    size_t wrong = 0;
                    for (size_t i = 0; i < n; ++i) wrong += all[r * n + i] != value(r, i);
                    whole += wrong == n, part += wrong && wrong < n;
                }
                old += whole + part;
                std::cout << "  plain copies: " << bytes << " B, " << arm << ", " << end << ": " << whole << " of " << rounds << " whole and " << part << " in part not the bytes written before them" << std::endl;
            }
            ++turn;
        }
    }
    require(old == 0, "a copy from plain host memory brought bytes from before the last write");
}

// A product into pinned host memory, as the logits are, gives the bits of the same product into device memory, both written and added, for a generated row and a prompt's rows.
// A copy between two host memories, as a tensor group's head copies its member logits into the rows every member wraps: enqueued behind queued work, it returns at once and holds the source's bytes once that work retires.
void host_copies(Backend& g) {
    const size_t nin = 4096, nout = 4096, cols = 64, n = 124160;
    const std::vector<float> x = row_classes::values(nin * cols, 61), v = row_classes::values(nin * nout, 62), want = row_classes::values(n + 3, 63);
    auto wb = g.adopt(v.data(), v.size() * 4), xb = g.adopt(x.data(), x.size() * 4), y = g.alloc(nout * cols * 4);
    const auto work = [&](int calls) {
        for (int i = 0; i < calls; ++i) g.matmul({quant::GGML_TYPE_F32, {wb.get(), 0}}, {xb.get(), 0}, {y.get(), 0}, nin, nout, cols, {}, Dtype::f32);
    };
    // Enough queued work to take 200 ms at least on this device.
    int calls = 1;
    for (;; calls *= 2) {
        g.sync();
        const auto t0 = std::chrono::steady_clock::now();
        work(calls);
        g.sync();
        if (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() >= 200) break;
    }
    core::HostPages pages((n + 3) * sizeof(float));
    BufferPtr view = g.wrap_host(pages.data(), pages.size()), src = g.alloc((n + 3) * sizeof(float), Memory::host_visible);
    require(view && src, "the host memories of a host copy were not made");
    g.write(*src, 0, want.data(), (n + 3) * sizeof(float));
    std::memset(pages.data(), 0, pages.size());
    g.sync();
    // A whole-word copy and one of three floats at an offset of one, which takes the byte loop.
    const auto t0 = std::chrono::steady_clock::now();
    work(calls);
    const auto t1 = std::chrono::steady_clock::now();
    g.copy(*view, 0, *src, 0, n * sizeof(float));
    g.copy(*view, (n + 1) * sizeof(float), *src, n * sizeof(float), 2 * sizeof(float));
    const auto t2 = std::chrono::steady_clock::now();
    g.wait(g.submit());
    const auto t3 = std::chrono::steady_clock::now();
    const double queued = std::chrono::duration<double, std::milli>(t3 - t1).count(), call = std::chrono::duration<double, std::milli>(t2 - t1).count();
    std::printf("backend-rocm: two host-to-host copies behind %d products: %.3f ms in the calls, %.1f ms until the work retired (%.1f ms to queue it)\n", calls, call,
                queued, std::chrono::duration<double, std::milli>(t1 - t0).count());
    require(call < queued / 4, "a copy between host memories waited for the work queued before it");
    const float* got = (const float*)pages.data();
    require(std::memcmp(got, want.data(), n * sizeof(float)) == 0, "a host-to-host copy is not the source's bytes");
    require(got[n] == 0.0f && std::memcmp(got + n + 1, want.data() + n, 2 * sizeof(float)) == 0, "an unaligned host-to-host copy is not the source's bytes or wrote past them");
#if !defined(_WIN32)
    // A pass's logits: copies between device and host memory behind the work, during which no thread of the process polls for the work's end.
    auto dev = g.alloc((n + 3) * sizeof(float), Memory::device), back = g.alloc((n + 3) * sizeof(float), Memory::device);
    g.write(*dev, 0, want.data(), (n + 3) * sizeof(float));
    const auto busy = [&](bool copies) {
        g.sync();
        std::memset(pages.data(), 0, pages.size());
        const auto cpu = [] { timespec t{}; clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t); return double(t.tv_sec) * 1e3 + double(t.tv_nsec) * 1e-6; };
        work(calls);
        if (copies) g.copy(*view, 0, *dev, 0, (n + 3) * sizeof(float)), g.copy(*back, 0, *view, 0, (n + 3) * sizeof(float)), g.copy(*src, 0, *back, 0, (n + 3) * sizeof(float));
        const backend::Ticket t = g.submit();
        const double c0 = cpu();
        const auto w0 = std::chrono::steady_clock::now();
        while (!g.done(t)) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        return (cpu() - c0) / std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count();
    };
    (void)busy(true);
    const double alone = busy(false);
    (void)gpu_take_launches(g);
    const double with = busy(true);
    const size_t kernels = gpu_take_launches(g)["llmx_copy_host"];
    // On an idle stream the runtime makes them, with the same bytes.
    g.sync();
    std::memset(pages.data(), 0, pages.size());
    g.copy(*view, 0, *dev, 0, (n + 3) * sizeof(float));
    g.wait(g.submit());
    const size_t idle = gpu_take_launches(g)["llmx_copy_host"];
    std::printf("backend-rocm: while %d products run the process keeps %.2f of a processor busy, with three host copies behind them %.2f, %zu of them by kernel, and %zu of one on an idle stream\n", calls, alone, with, kernels, idle);
    require(std::memcmp(pages.data(), want.data(), (n + 3) * sizeof(float)) == 0 && std::memcmp(src->host_ptr(), want.data(), (n + 3) * sizeof(float)) == 0, "a copy between device and host memory is not the source's bytes");
    require(idle == 0, "a host copy on an idle stream ran as a kernel");
    require(with < 0.5, "a thread polls while a host copy waits for the work before it");
    // Sizes whose blocks take less than a whole piece, with bytes past the last word, both ways.
    for (const size_t bytes : {size_t(16388), size_t(65548), size_t(307208)}) {
        std::memset(pages.data(), 0, pages.size());
        std::memset(const_cast<void*>(src->host_ptr()), 0, (n + 3) * sizeof(float));
        work(1);
        g.copy(*view, 0, *dev, 0, bytes);
        g.copy(*back, 0, *view, 0, bytes);
        g.copy(*src, 0, *back, 0, bytes);
        g.wait(g.submit());
        const auto exact = [&](const void* p) { return std::memcmp(p, want.data(), bytes) == 0 && ((const uint8_t*)p)[bytes] == 0; };
        require(exact(pages.data()) && exact(src->host_ptr()), "host copies of " + std::to_string(bytes) + " bytes behind work are not the source's bytes or went past them");
        require(!kernels || gpu_take_launches(g)["llmx_copy_host"] == 3, "a host copy of " + std::to_string(bytes) + " bytes behind work was not the kernel's");
    }
    // Host memory used again, as a handoff's buffer is: each round's copy is queued behind a word before the host writes the round's bytes, so no submission of its own drops the bytes the round before left in the device's cache.
    size_t stale = 0;
    const int rounds = 24;
    std::vector<float> marks(rounds);
    for (int r = 0; r < rounds; ++r) marks[r] = float(r + 1);
    auto landed = g.alloc(rounds * n * sizeof(float), Memory::device), word = g.alloc(sizeof(uint64_t), Memory::host_coherent), from = g.alloc(rounds * sizeof(float), Memory::host_visible), done = g.alloc(rounds * sizeof(float), Memory::host_coherent);
    g.sync();
    std::memcpy(const_cast<void*>(from->host_ptr()), marks.data(), rounds * sizeof(float));
    std::memset(const_cast<void*>(done->host_ptr()), 0, rounds * sizeof(float));
    auto* const go = new (const_cast<void*>(word->host_ptr())) std::atomic<uint64_t>(0);
    const Buffer* const used[2] = {src.get(), view.get()};
    for (int r = 0; r < rounds; ++r) {
        rocm_wait_word(g, *word, 0, uint64_t(r) + 1);
        g.copy(*landed, r * n * sizeof(float), *used[r % 2], 0, n * sizeof(float));
        g.copy(*done, r * sizeof(float), *from, r * sizeof(float), sizeof(float));
    }
    const backend::Ticket last = g.submit();
    const auto value = [&](int r, size_t i) { return float((size_t(r) * 7919 + i) & 0xffffff); };
    bool in_time = true;
    for (int r = 0; r < rounds; ++r) {
        float* const bytes = (float*)const_cast<void*>(used[r % 2]->host_ptr());
        for (size_t i = 0; i < n; ++i) bytes[i] = value(r, i);
        go->store(uint64_t(r) + 1, std::memory_order_release);
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (((const volatile float*)done->host_ptr())[r] != marks[r] && in_time) in_time = std::chrono::steady_clock::now() < until;
    }
    g.wait(last);
    const size_t again = gpu_take_launches(g)["llmx_copy_host"];
    std::vector<float> all(rounds * n);
    g.read(*landed, 0, all.data(), all.size() * sizeof(float));
    for (int r = 0; r < rounds; ++r)
        for (size_t i = 0; i < n; ++i) stale += all[r * n + i] != value(r, i);
    std::printf("backend-rocm: %d rounds of new bytes in the same host memory, copied behind a word: %zu copies by kernel, %zu wrong values\n", rounds, again, stale);
    require(in_time, "a copy behind a word did not end within 5 s of its word");
    require(stale == 0, "a copy from host memory used again took old bytes");
    require(!kernels || again == size_t(rounds), "a round's copy did not run as a kernel");
#endif
    view.reset();
    g.sync();
}

#if !defined(_WIN32)
// Reply steps launched as graphs keep no thread of the process polling: 300 steps of 16 products, each waited for by naps, take under half a processor in all.
void graph_waits(Backend& g) {
    // 8 rows are the most of a reply step; a submission of more is a prompt's and launches no graphs (docs/src/backends-gpu.md, Runs).
    const size_t nin = 4096, nout = 4096, cols = 8, steps = 300;
    const std::vector<float> x = row_classes::values(nin * cols, 61), v = row_classes::values(nin * nout, 62);
    auto wb = g.adopt(v.data(), v.size() * 4), xb = g.adopt(x.data(), x.size() * 4), y = g.alloc(nout * cols * 4);
    std::deque<backend::Ticket> flying;
    // One step, after which the host naps until fewer than `most` are in flight.
    const auto step = [&](size_t most) {
        for (int i = 0; i < 16; ++i) g.matmul({quant::GGML_TYPE_F32, {wb.get(), 0}}, {xb.get(), 0}, {y.get(), 0}, nin, nout, cols, {}, Dtype::f32);
        for (flying.push_back(g.submit()); flying.size() >= most; flying.pop_front())
            while (!g.done(flying.front())) std::this_thread::sleep_for(std::chrono::microseconds(30));
    };
    const auto cpu = [] { timespec t{}; clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t); return double(t.tv_sec) * 1e3 + double(t.tv_nsec) * 1e-6; };
    g.sync();
    const auto measure = [&](const char* when, size_t most) {
        for (size_t i = 0; i < steps; ++i) step(most);   // the graph is built
        (void)g.take_runs();
        const double c0 = cpu();
        const auto w0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < steps; ++i) step(most);
        const double wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count(), busy = (cpu() - c0) / wall;
        const size_t graphs = g.take_runs().first;
        std::printf("backend-rocm: %s, %zu steps launched as %zu graphs, %.3f ms a step, keep %.2f of a processor busy\n", when, steps, graphs, wall / double(steps), busy);
        require(graphs >= steps, "the steps did not launch as graphs");
        require(busy < 0.5, std::string("a thread polls while the host naps through steps launched as graphs, ") + when);
    };
    measure("on the backend's streams", 1);
    measure("sixteen in flight", 16);
    // The streams a backend, its group and HIP make late, made here while launches are in flight.
    for (int i = 0; i < 16; ++i) step(32);
    uint32_t from = 7;
    void* to = nullptr;
    hipStream_t late[3] = {};
    hip_check(hip().hipSetDevice(used[0]), "hipSetDevice");
    hip_check(hip().hipMalloc(&to, sizeof from), "hipMalloc");
    for (hipStream_t& l : late) {
        hip_check(hip().hipStreamCreateWithFlags(&l, hipStreamNonBlocking), "hipStreamCreateWithFlags");
        hip_check(hip().hipMemsetAsync(to, 0, sizeof from, l), "hipMemsetAsync");
    }
    hip_check(hip().hipMemcpyAsync(to, &from, sizeof from, hipMemcpyHostToDevice, nullptr), "hipMemcpyAsync");
    measure("after streams made late", 1);
    measure("after streams made late, sixteen in flight", 16);
    for (hipStream_t l : late) hip_check(hip().hipStreamDestroy(l), "hipStreamDestroy");
    hip_check(hip().hipFree(to), "hipFree");
}
#endif

void host_output(Backend& g) {
    const size_t nin = 256, nout = 300;
    const std::vector<uint8_t> w = q8_matrix(nin, nout, 51);
    const std::vector<float> x = row_classes::values(nin * 3, 52), y0 = row_classes::values(nout * 3, 53);
    auto wb = g.adopt(w.data(), w.size()), xb = g.adopt(x.data(), x.size() * 4);
    const WeightView wv{quant::GGML_TYPE_Q8_0, {wb.get(), 0}};
    for (size_t rows : {size_t(1), size_t(3)})
        for (bool add : {false, true}) {
            auto dev = g.adopt(y0.data(), nout * rows * 4), host = g.alloc(nout * rows * 4, Memory::host_visible);
            g.write(*host, 0, y0.data(), nout * rows * 4);
            if (add) {
                g.matmul_add(wv, {xb.get(), 0}, {dev.get(), 0}, nin, nout, rows);
                g.matmul_add(wv, {xb.get(), 0}, {host.get(), 0}, nin, nout, rows);
            } else {
                g.matmul(wv, {xb.get(), 0}, {dev.get(), 0}, nin, nout, rows);
                g.matmul(wv, {xb.get(), 0}, {host.get(), 0}, nin, nout, rows);
            }
            g.sync();
            require(same(read(g, *dev, nout * rows), read(g, *host, nout * rows)),
                    std::string("a product into host memory is the product into device memory (") + (add ? "added" : "written") + ", " + std::to_string(rows) + " rows)");
        }
}

using twin_checks::DoubleSums;
using twin_checks::double_sums;
void exact_close(const std::vector<float>& got, const DoubleSums& d, const std::string& what) { require(twin_checks::exact_close(got, d), what); }

// Each weight type's routed and plain products from a weight at the end of its allocation, where a kernel's read past the last block faults, have the bits they have with a row's room behind the weight.
// docs/TESTS.md gives the reason of each width and describes `only` and `kernel`.
void weight_ends(Backend& g, int only = -1, const std::string& kernel = "") {
    const size_t n_expert = 8, k = 2, nout = 256, map = size_t(2) << 20;
    const uint32_t kinds[] = {quant::GGML_TYPE_F32, quant::GGML_TYPE_Q8_0, quant::GGML_TYPE_Q4_K, quant::GGML_TYPE_Q5_K, quant::GGML_TYPE_Q6_K, quant::GGML_TYPE_Q4_0, quant::GGML_TYPE_Q4_1,
                             quant::GGML_TYPE_Q5_0, quant::GGML_TYPE_Q5_1, quant::GGML_TYPE_BF16, quant::GGML_TYPE_F16, quant::GGML_TYPE_IQ4_NL, quant::GGML_TYPE_MXFP4, quant::GGML_TYPE_NVFP4,
                             quant::GGML_TYPE_Q2_K, quant::GGML_TYPE_Q3_K, quant::GGML_TYPE_IQ4_XS, quant::GGML_TYPE_IQ2_XXS, quant::GGML_TYPE_IQ2_XS, quant::GGML_TYPE_IQ2_S, quant::GGML_TYPE_IQ3_XXS,
                             quant::GGML_TYPE_IQ3_S, quant::GGML_TYPE_IQ1_S, quant::GGML_TYPE_IQ1_M, quant::GGML_TYPE_TQ1_0, quant::GGML_TYPE_TQ2_0, quant::GGML_TYPE_Q1_0, quant::GGML_TYPE_Q2_0};
    size_t products = 0, odd = 0;
    const std::string reader = moe_checks::Moe::matrix_tile(g, Dtype::f16) ? "llmx_q8_0_routed_tile16_mat" : "llmx_q8_0_routed_thin16";   // of Q8_0's short groups
    for (uint32_t type : kinds) {
        if (only >= 0 && type != uint32_t(only)) continue;
        for (size_t nin : {32, 288, 2048, 2080, 2304}) {
            if (nin % quant::storage_type(type)->block_size) continue;
            const std::vector<uint8_t> w = typed_matrix(type, nin, n_expert * nout, uint32_t(type * 37 + nin));
            const size_t whole = std::max(2 * map, (w.size() + map - 1) / map * map), at = whole - w.size(), last = at + w.size() / n_expert * (n_expert - 1);
            require(at % 4 == 0 && last % 4 == 0, "a slice's offset counts 4-byte values");
            const BufferPtr weights[2] = {g.alloc(whole + w.size() / (n_expert * nout)), g.alloc(whole)};
            for (const BufferPtr& b : weights) g.write(*b, at, w.data(), w.size());
            for (size_t n : {1, 2, 4, 8, 32, 64, 128}) {   // the routed products take a quarter as many entries an expert
                const std::vector<float> x = row_classes::values(n * nin, uint32_t(n + 7)), wts(n * k, 0.5f);
                std::vector<uint32_t> ids(n * k);
                for (size_t e = 0; e < ids.size(); ++e) ids[e] = uint32_t((e * 5) % n_expert);
                const auto xb = g.adopt(x.data(), x.size() * 4), ib = g.adopt(ids.data(), ids.size() * 4), tb = g.adopt(wts.data(), wts.size() * 4);
                const Backend::Routing routing{{ib.get(), 0}, {tb.get(), 0}, k, n_expert};
                for (size_t extent : {n, size_t(1)}) {   // one prompt's rows, then as many generated ones
                    if (extent != n && n > 8) continue;
                    const RowRun runs[1] = {{n, extent}};
                    for (Dtype dt : {Dtype::int8, Dtype::f16, Dtype::f32})
                        for (bool routed : {true, false}) {
                            const std::string what = std::string(quant::storage_type(type)->name) + " " + std::to_string(nin) + ": " + std::to_string(n) + (extent == n ? " prompt" : " generated") + (routed ? " rows routed, " : " rows, ") + dtype_name(dt);
                            const size_t values = (routed ? k : 1) * n * nout;
                            const auto product = [&](const BufferPtr& b) {
                                const auto y = g.alloc(values * 4);
                                if (routed) g.matmul_experts({Projection{{type, {b.get(), at / 4}}, {y.get(), 0}, nout}}, {xb.get(), 0}, nin, n, routing, {runs, 1}, dt);
                                else g.matmul({type, {b.get(), last / 4}}, {xb.get(), 0}, {y.get(), 0}, nin, nout, n, {runs, 1}, dt);
                                return read(g, *y, values);
                            };
                            (void)gpu_take_launches(g);
                            const std::vector<float> room = product(weights[0]);
                            bool wanted = kernel.empty();
                            std::string names;
                            for (const auto& launch : gpu_take_launches(g)) names += " " + launch.first, wanted = wanted || launch.first == kernel;
                            if (only >= 0) std::cout << "weight end, " << what << ":" << names << std::endl;
                            if (!wanted) continue;
                            require(same(product(weights[1]), room), what + " from a weight at its allocation's end");
                            odd += type == quant::GGML_TYPE_Q8_0 && nin / 32 % 2 && names.find(reader) != std::string::npos;
                            ++products;
                        }
                }
            }
        }
    }
    require(products > 0, "a weight type was checked at its allocation's end");
    require(odd > 0 || !kernel.empty() || (only >= 0 && uint32_t(only) != quant::GGML_TYPE_Q8_0), "Q8_0's rows of an odd number of blocks ran " + reader);
    std::cout << "backend-rocm: weight ends, " << products << " products\n";
}

// The descriptor table's types at Flash-Next's shapes: embeddings the CPU's rows bit for bit, exact products of the CPU and the device within the F32 bound of a double sum, and a row of a call the row alone.
void types(Backend& g, Backend& c) {
    const uint32_t kinds[] = {quant::GGML_TYPE_Q4_K, quant::GGML_TYPE_Q5_K, quant::GGML_TYPE_Q6_K, quant::GGML_TYPE_Q4_0, quant::GGML_TYPE_Q4_1, quant::GGML_TYPE_Q5_0,
                              quant::GGML_TYPE_Q5_1, quant::GGML_TYPE_BF16, quant::GGML_TYPE_F16, quant::GGML_TYPE_IQ4_NL, quant::GGML_TYPE_MXFP4, quant::GGML_TYPE_NVFP4,
                              quant::GGML_TYPE_Q2_K, quant::GGML_TYPE_Q3_K, quant::GGML_TYPE_IQ4_XS,
                              quant::GGML_TYPE_IQ2_XXS, quant::GGML_TYPE_IQ2_XS, quant::GGML_TYPE_IQ2_S, quant::GGML_TYPE_IQ3_XXS, quant::GGML_TYPE_IQ3_S,
                              quant::GGML_TYPE_IQ1_S, quant::GGML_TYPE_IQ1_M, quant::GGML_TYPE_TQ1_0, quant::GGML_TYPE_TQ2_0, quant::GGML_TYPE_Q1_0, quant::GGML_TYPE_Q2_0};
    for (uint32_t type : kinds) {
        const std::string name = quant::storage_type(type)->name;
        require(g.supports_type(type), name + " is supported");
        for (const auto& sh : flash_shapes(type)) {
            const size_t nin = sh[0], nout = sh[1];
            const std::string at = name + " " + std::to_string(nin) + "->" + std::to_string(nout);
            const std::vector<uint8_t> w = typed_matrix(type, nin, nout, uint32_t(type * 31 + nin + nout));
            const std::vector<float> x = row_classes::values(nin * 33, uint32_t(nin + 5));
            // The last id is past the table, which writes a zero row (Backend::embed).
            const uint32_t ids[5] = {uint32_t(nout - 1), 0, 7, uint32_t(nout / 2), uint32_t(nout)};
            std::vector<float> emb[2];
            Backend* bs[2] = {&g, &c};
            for (int k = 0; k < 2; ++k) {
                Backend& b = *bs[k];
                auto wb = b.adopt(w.data(), w.size()), eb = b.alloc(5 * nin * 4);
                b.embed({eb.get(), 0}, {type, {wb.get(), 0}}, nin, nout, ids, 5);
                emb[k] = read(b, *eb, 5 * nin);
            }
            require(std::all_of(emb[0].end() - std::ptrdiff_t(nin), emb[0].end(), [](float v) { return v == 0.0f && !std::signbit(v); }),
                    "a " + at + " embedding writes a zero row for an id past its table");
            for (size_t i = 0; i < emb[0].size(); ++i)
                if (std::memcmp(&emb[0][i], &emb[1][i], 4)) {
                    std::fprintf(stderr, "  value %zu: %.9g against %.9g\n", i, emb[0][i], emb[1][i]);
                    break;
                }
            require(same(emb[0], emb[1]), "a " + at + " embedding gives the CPU's rows, bit for bit");
            auto cw = c.adopt(w.data(), w.size()), cx = c.adopt(x.data(), x.size() * 4), cy = c.alloc(nout * 33 * 4);
            std::vector<uint32_t> every(nout);
            for (size_t i = 0; i < nout; ++i) every[i] = uint32_t(i);
            auto ce = c.alloc(nout * nin * 4);
            c.embed({ce.get(), 0}, {type, {cw.get(), 0}}, nin, nout, every.data(), nout);
            const DoubleSums want = double_sums(read(c, *ce, nout * nin), x, nin, nout);
            c.matmul({type, {cw.get(), 0}}, {cx.get(), 0}, {cy.get(), 0}, nin, nout, 33, {}, Dtype::f32);
            exact_close(read(c, *cy, nout * 33), want, "a " + at + " CPU matmul of 33 rows against the double sum");
            auto wb = g.adopt(w.data(), w.size()), xb = g.adopt(x.data(), x.size() * 4), yb = g.alloc(nout * 33 * 4);
            // A type with twins takes its exact kernel in the F32 class alone (twin_types), and F16 weights' prompt rows outside it the half tile on binary16 inputs (half_tile).
            const bool twins = !twin_checks::exact_only(type), halves = type == quant::GGML_TYPE_F16;
            std::vector<float> xh(x.size());
            for (size_t i = 0; i < x.size(); ++i) xh[i] = f16_to_f32(f32_to_f16(x[i]));
            const DoubleSums want_half = halves ? double_sums(read(c, *ce, nout * nin), xh, nin, nout) : DoubleSums{};
            for (Dtype dt : {Dtype::int8, Dtype::f16, Dtype::f32}) {
                if (twins && dt != Dtype::f32) continue;
                const bool tiled = halves && dt != Dtype::f32;
                MatrixPaths paths;
                g.swap_matrix_paths(paths);
                g.matmul({type, {wb.get(), 0}}, {xb.get(), 0}, {yb.get(), 0}, nin, nout, 33, {}, dt);
                g.swap_matrix_paths(paths);
                exact_close(read(g, *yb, nout * 33), tiled ? want_half : want, "a " + at + " matmul of 33 rows against the double sum, " + dtype_name(dt));
                require(paths.take() == std::vector<std::string>{tiled ? "f16" : "f32"},
                        "a " + at + " matmul runs the " + (tiled ? "half tile, " : "exact kernel, ") + dtype_name(dt));
            }
            const std::vector<float> all = read(g, *yb, nout * 33);
            auto y1 = g.alloc(nout * 4);
            g.matmul({type, {wb.get(), 0}}, {xb.get(), 32 * nin}, {y1.get(), 0}, nin, nout, 1, {}, Dtype::f32);
            require(std::memcmp(read(g, *y1, nout).data(), all.data() + 32 * nout, nout * 4) == 0, "a row of a " + at + " matmul is the row alone, bit for bit");
        }
    }
}

// The shared twin checks (twin_checks.hpp) at this device's wave, over the types and classes ROCm runs.
bool quarter_form(uint32_t type, size_t nin, bool int8) { return twin_checks::quarter_form(type, nin, rocm_device(used[0]).caps.subgroup_size, int8); }
// The type witnesses that read the backend's caps and profile (twin_checks::Bits), with ROCm's launches.
// The caps are the backend's own, not the enumerated device's, since integer_dot is set only when the backend loads its dot module.
twin_checks::Bits& bits(Backend& g) {
    static twin_checks::Bits b{gpu_caps(g), gpu_profile, gpu_take_launches, require};
    b.caps = gpu_caps(g);
    return b;
}
// The 16-bit and wide tiles' checks: default numerics keeps BF16 prompts on the exact rows (bit-identical to F32) at every extent;
// --numerics relaxed enables llmx_bf16_tile_wide from stand_in_rows_from with per-prompt extent invariance.
void tile_checks(Backend& g) {
    DeviceProfile& profile = gpu_profile(g);
    const size_t keep = profile.stand_in_rows_from;
    profile.stand_in_rows_from = 2;
    g.relaxed_numerics(false);
    bits(g).half_tile(g, false, false);
    bits(g).half_range(g, false);
    g.relaxed_numerics(true);
    bits(g).half_tile(g, false, true);
    g.relaxed_numerics(false);
    bits(g).wide_tile(g);
    profile.stand_in_rows_from = keep;
    const size_t nin = 64, nout = 65, rows = std::max<size_t>(keep, 2);
    std::vector<uint8_t> w(nin * nout * 2, 0);
    for (size_t i = 0; i < nin * nout; ++i) w[2 * i + 1] = uint8_t(0x3c + i % 3);
    const std::vector<float> x = row_classes::values(nin * rows, 91u);
    auto wb = g.adopt(w.data(), w.size()), xb = g.adopt(x.data(), x.size() * 4), yb = g.alloc(nout * rows * 4), yf = g.alloc(nout * rows * 4);
    const WeightView wt{quant::GGML_TYPE_BF16, {wb.get(), 0}};
    // Default (exact) numerics: never launches llmx_bf16_tile_wide even at stand_in_rows_from, bit-identical to F32.
    gpu_take_launches(g);
    g.matmul(wt, {xb.get(), 0}, {yb.get(), 0}, nin, nout, rows, {}, Dtype::f16);
    const auto exact_ran = gpu_take_launches(g);
    const size_t exact = exact_ran.count("llmx_matmul_rows_bf16") ? exact_ran.at("llmx_matmul_rows_bf16") : 0, columns = exact_ran.count("llmx_matmul_cols_few_bf16") + exact_ran.count("llmx_matmul_cols_many_bf16");
    require(!exact_ran.count("llmx_bf16_tile_wide") && exact + columns == 1 && (columns == 0 || profile.exact_on_columns(rows)),
            "a BF16 call of " + std::to_string(rows) + " rows keeps the exact rows, or the exact columns up to exact_cols_upto, under default numerics");
    g.matmul(wt, {xb.get(), 0}, {yf.get(), 0}, nin, nout, rows, {}, Dtype::f32);
    require(std::memcmp(read(g, *yb, nout * rows).data(), read(g, *yf, nout * rows).data(), nout * rows * 4) == 0,
            "a BF16 call of " + std::to_string(rows) + " rows under default numerics matches F32 bit for bit");
    // Relaxed numerics: takes llmx_bf16_tile_wide from stand_in_rows_from and keeps shorter prompts exact.
    g.relaxed_numerics(true);
    for (const size_t n : {rows - 1, rows}) {
        if (n < 2) continue;
        gpu_take_launches(g), g.take_kernel_paths();
        g.matmul(wt, {xb.get(), 0}, {yb.get(), 0}, nin, nout, n, {}, Dtype::f16);
        const std::map<std::string, size_t> rules = g.take_kernel_paths().took;
        require((rules.count("prompt_stand_in:0") ? rules.at("prompt_stand_in:0") : 0u) == (n >= keep ? 1u : 0u), "a BF16 call of " + std::to_string(n) + " rows counts the plan's stand-in row once where it launches the wide tile");
        require(gpu_take_launches(g).count("llmx_bf16_tile_wide") == (n >= keep ? 1u : 0u), "a BF16 call of " + std::to_string(n) + " rows takes the wide tile under relaxed numerics from stand_in_rows_from " + std::to_string(keep));
    }
    const size_t a = keep - 1, b = keep + 8;
    if (a < 2) { g.relaxed_numerics(false); return; }
    const std::vector<float> xs = row_classes::values(nin * (a + b), 92u);
    auto xab = g.adopt(xs.data(), xs.size() * 4), yab = g.alloc(nout * (a + b) * 4), ya = g.alloc(nout * a * 4), ylong = g.alloc(nout * b * 4);
    const RowRun both[2] = {{a, a}, {a + b, b}}, short_run[1] = {{a, a}}, long_run[1] = {{b, b}};
    gpu_take_launches(g);
    g.matmul(wt, {xab.get(), 0}, {yab.get(), 0}, nin, nout, a + b, {both, 2}, Dtype::f16);
    const auto ran = gpu_take_launches(g);
    require(ran.count("llmx_bf16_tile_wide") == 1 && ran.count("llmx_matmul_rows_bf16") == 1, "BF16 prompts of extents " + std::to_string(a) + " and " + std::to_string(b) + " in one call take the exact rows and the wide tile under relaxed numerics");
    g.matmul(wt, {xab.get(), 0}, {ya.get(), 0}, nin, nout, a, {short_run, 1}, Dtype::f16);
    g.matmul(wt, {xab.get(), a * nin}, {ylong.get(), 0}, nin, nout, b, {long_run, 1}, Dtype::f16);
    const std::vector<float> all = read(g, *yab, nout * (a + b)), alone_a = read(g, *ya, nout * a), alone_b = read(g, *ylong, nout * b);
    require(std::memcmp(all.data(), alone_a.data(), alone_a.size() * 4) == 0, "a BF16 prompt of extent " + std::to_string(a) + " beside a longer one is the prompt alone, bit for bit");
    require(std::memcmp(all.data() + a * nout, alone_b.data(), alone_b.size() * 4) == 0, "a BF16 prompt of extent " + std::to_string(b) + " beside a shorter one is the prompt alone, bit for bit");
    g.relaxed_numerics(false);
}
// The routed experts' checks (moe_checks.hpp) at this device's wave, with ROCm's launches and routed-build filter.
moe_checks::Moe& routed_checks() {
    static const auto device = rocm_device(used[0]);
    static moe_checks::Moe m{device.caps.subgroup_size, gpu_take_launches, gpu_route_only, require, device.arch.rfind("gfx906", 0) == 0};
    return m;
}
// Two and three F32 projections of a row, or of three rows keeping one-row bits, take one launch and three prompt rows of a wide weight take the matmul's tile, each output its matmul's bits, at a wide row and at 16 or 32 lanes an output.
// Row 0 of the second projection has every product underflow to a signed zero, so a narrow output keeps the +0 the wave's zero lanes give it.
void f32_group_bits(Backend& g, size_t nin);
void f32_group_bits(Backend& g) {
    for (size_t nin : {size_t(2 * 1152 + 3), size_t(64), size_t(63), size_t(100), size_t(128), size_t(129)})
        f32_group_bits(g, nin);
}
void f32_group_bits(Backend& g, size_t nin) {
    const size_t nouts[3] = {1152, 7, 1153};
    const std::vector<float> x = row_classes::values(nin, 81);
    auto xb = g.adopt(x.data(), x.size() * 4);
    std::vector<std::vector<float>> w;
    std::vector<std::shared_ptr<Buffer>> wb, yb, sb;
    for (size_t p = 0; p < 3; ++p) {
        w.push_back(row_classes::values(nin * nouts[p], 82 + uint32_t(p)));
        if (p == 1)
            for (size_t i = 0; i < nin; ++i) w[p][i] = x[i] > 0.0f ? -1e-45f : 1e-45f;
        wb.push_back(g.adopt(w[p].data(), w[p].size() * 4));
        yb.push_back(g.alloc(nouts[p] * 4));
        sb.push_back(g.alloc(nouts[p] * 4));
        g.matmul({quant::GGML_TYPE_F32, {wb[p].get(), 0}}, {xb.get(), 0}, {sb[p].get(), 0}, nin, nouts[p], 1, {}, Dtype::f16);
    }
    for (size_t n : {size_t(2), size_t(3)}) {
        gpu_take_launches(g);
        if (n == 2)
            g.matmul_group({{{quant::GGML_TYPE_F32, {wb[0].get(), 0}}, {yb[0].get(), 0}, nouts[0]}, {{quant::GGML_TYPE_F32, {wb[1].get(), 0}}, {yb[1].get(), 0}, nouts[1]}},
                           {xb.get(), 0}, nin, 1, {}, Dtype::f16);
        else
            g.matmul_group({{{quant::GGML_TYPE_F32, {wb[0].get(), 0}}, {yb[0].get(), 0}, nouts[0]}, {{quant::GGML_TYPE_F32, {wb[1].get(), 0}}, {yb[1].get(), 0}, nouts[1]},
                            {{quant::GGML_TYPE_F32, {wb[2].get(), 0}}, {yb[2].get(), 0}, nouts[2]}},
                           {xb.get(), 0}, nin, 1, {}, Dtype::f16);
        const std::map<std::string, size_t> l = gpu_take_launches(g);
        require(l.size() == 1 && l.count("llmx_matmul_group_f32") && l.at("llmx_matmul_group_f32") == 1, "a group of " + std::to_string(n) + " F32 projections takes one launch");
        for (size_t p = 0; p < n; ++p) {
            const std::vector<float> got = read(g, *yb[p], nouts[p]), want = read(g, *sb[p], nouts[p]);
            require(std::memcmp(got.data(), want.data(), nouts[p] * 4) == 0, "grouped F32 projection " + std::to_string(p) + " of " + std::to_string(n) + " is its matmul's bits");
        }
    }
    // A prompt's one-row tail of wide F32 weights takes each weight's wide tile, as its own matmul does, not the one-row group.
    if (nin % 32 == 0) {
        WeightView w0{quant::GGML_TYPE_F32, {wb[0].get(), 0}}, w1{quant::GGML_TYPE_F32, {wb[1].get(), 0}};
        w0.wide = w1.wide = true;
        const RowRun tail[1] = {{1, 64}};
        // The tail's own references, so the one-row references in sb stay for the six-projection check below.
        const std::shared_ptr<Buffer> tb[2] = {g.alloc(nouts[0] * 4), g.alloc(nouts[1] * 4)};
        g.matmul(w0, {xb.get(), 0}, {tb[0].get(), 0}, nin, nouts[0], 1, {tail, 1}, Dtype::f16);
        g.matmul(w1, {xb.get(), 0}, {tb[1].get(), 0}, nin, nouts[1], 1, {tail, 1}, Dtype::f16);
        gpu_take_launches(g);
        g.matmul_group({{w0, {yb[0].get(), 0}, nouts[0]}, {w1, {yb[1].get(), 0}, nouts[1]}}, {xb.get(), 0}, nin, 1, {tail, 1}, Dtype::f16);
        const std::map<std::string, size_t> l = gpu_take_launches(g);
        require(!l.count("llmx_matmul_group_f32") && l.count("llmx_f32_tile"), "a prompt's one-row tail of wide F32 projections takes the wide tile, not the one-row group");
        for (size_t p = 0; p < 2; ++p)
            require(std::memcmp(read(g, *yb[p], nouts[p]).data(), read(g, *tb[p], nouts[p]).data(), nouts[p] * 4) == 0, "a prompt's one-row tail of wide F32 projection " + std::to_string(p) + " is its matmul's bits");
    }
    // Six projections, the last three reading their own second row (Projection::in), take one launch too.
    const std::vector<float> x2 = row_classes::values(nin, 83);
    auto xb2 = g.adopt(x2.data(), x2.size() * 4);
    std::vector<std::shared_ptr<Buffer>> y2, s2;
    for (size_t p = 0; p < 3; ++p) {
        y2.push_back(g.alloc(nouts[p] * 4));
        s2.push_back(g.alloc(nouts[p] * 4));
        g.matmul({quant::GGML_TYPE_F32, {wb[p].get(), 0}}, {xb2.get(), 0}, {s2[p].get(), 0}, nin, nouts[p], 1, {}, Dtype::f16);
    }
    const auto own = [&](size_t p) {
        Projection q{{quant::GGML_TYPE_F32, {wb[p].get(), 0}}, {y2[p].get(), 0}, nouts[p]};
        q.in = {xb2.get(), 0};
        return q;
    };
    gpu_take_launches(g);
    g.matmul_group({{{quant::GGML_TYPE_F32, {wb[0].get(), 0}}, {yb[0].get(), 0}, nouts[0]}, own(0), {{quant::GGML_TYPE_F32, {wb[1].get(), 0}}, {yb[1].get(), 0}, nouts[1]}, own(1),
                    {{quant::GGML_TYPE_F32, {wb[2].get(), 0}}, {yb[2].get(), 0}, nouts[2]}, own(2)},
                   {xb.get(), 0}, nin, 1, {}, Dtype::f16);
    const std::map<std::string, size_t> l = gpu_take_launches(g);
    require(l.size() == 1 && l.count("llmx_matmul_group_f32") && l.at("llmx_matmul_group_f32") == 1, "a group of six F32 projections of two inputs takes one launch");
    const auto bits = [&](Buffer& a, Buffer& b, size_t n) { return std::memcmp(read(g, a, n).data(), read(g, b, n).data(), n * 4) == 0; };
    for (size_t p = 0; p < 3; ++p)
        require(bits(*yb[p], *sb[p], nouts[p]) && bits(*y2[p], *s2[p], nouts[p]),
                "grouped F32 projection " + std::to_string(p) + " of six, on either input, is its matmul's bits");
    const size_t rows = 3;
    const std::vector<float> xr = row_classes::values(rows * nin, 84);
    auto xrb = g.adopt(xr.data(), xr.size() * 4);
    const RowRun gen[rows] = {{1, 1}, {2, 1}, {3, 1}};
    struct Case { bool generated, wide; };
    for (const Case c : {Case{true, false}, {false, false}, {true, true}, {false, true}}) {
        const RowRuns rr = c.generated ? RowRuns{gen, rows} : RowRuns{};
        WeightView wv[2] = {{quant::GGML_TYPE_F32, {wb[0].get(), 0}}, {quant::GGML_TYPE_F32, {wb[1].get(), 0}}};
        for (WeightView& v : wv) v.wide = c.wide;
        std::vector<std::shared_ptr<Buffer>> yr, sr;
        for (size_t p = 0; p < 2; ++p) {
            yr.push_back(g.alloc(rows * nouts[p] * 4));
            sr.push_back(g.alloc(rows * nouts[p] * 4));
            g.matmul(wv[p], {xrb.get(), 0}, {sr[p].get(), 0}, nin, nouts[p], rows, rr, Dtype::f16);
        }
        gpu_take_launches(g);
        g.matmul_group({{wv[0], {yr[0].get(), 0}, nouts[0]}, {wv[1], {yr[1].get(), 0}, nouts[1]}}, {xrb.get(), 0}, nin, rows, rr, Dtype::f16);
        const std::map<std::string, size_t> l = gpu_take_launches(g);
        const std::string what = std::string(c.generated ? "generated" : "prompt") + " rows of " + std::to_string(nin) + (c.wide ? " of a wide weight" : "");
        // Rows the column builds take stay on them (exact_group); others keeping one-row bits take the grouped one-row product.
        const size_t one = (l.count("llmx_matmul_group_f32") ? l.at("llmx_matmul_group_f32") : 0) + (l.count("llmx_matmul_cols_few_f32") ? l.at("llmx_matmul_cols_few_f32") : 0);
        if (c.generated || !c.wide || nin % 32)
            require(l.size() == 1 && one == 1, "a group of two F32 projections of three " + what + " takes one launch");
        else
            require(!one, "a group of two F32 projections of three " + what + " takes the matmul's tile");
        for (size_t p = 0; p < 2; ++p)
            require(bits(*yr[p], *sr[p], rows * nouts[p]), "grouped F32 projection " + std::to_string(p) + " of three " + what + " is its matmul's bits");
    }
}
// A grouped norm of one row or of up to 8 generated rows into an F32 product takes one launch, llmx_matmul_normed_f32, as do three in a list; inkling2_checks.hpp holds the bits.
// Two prompt rows of a weight without the wide tile keep one-row bits and take it too; two prompt rows of a wide weight, which take its F32 tile, and 9 generated rows take the norm and then the product.
void normed_product_launches(Backend& g) {
    const size_t dim = 2304, width = 2 * dim, nout = 64;
    const std::vector<float> x = row_classes::values(9 * width, 91), w = row_classes::values(width * nout, 92), ones(width, 1.0f);
    auto xb = g.adopt(x.data(), x.size() * 4), wb = g.adopt(w.data(), w.size() * 4), nb = g.adopt(ones.data(), ones.size() * 4), normed = g.alloc(9 * width * 4), yb = g.alloc(9 * nout * 4);
    auto yg = g.alloc(9 * nout * 4);
    const RowRun gen[9] = {{1, 1}, {2, 1}, {3, 1}, {4, 1}, {5, 1}, {6, 1}, {7, 1}, {8, 1}, {9, 1}};
    struct Case { size_t rows; bool generated, wide; };
    for (const Case c : {Case{1, false, false}, {2, false, false}, {8, false, false}, {2, false, true}, {2, true, false}, {8, true, false}, {9, true, false}}) {
        const size_t rows = c.rows;
        gpu_take_launches(g);
        WeightView weight{quant::GGML_TYPE_F32, {wb.get(), 0}};
        weight.wide = c.wide;
        g.group_rms_norm({normed.get(), 0}, {xb.get(), 0}, {nb.get(), 0}, rows, 2, dim, 1e-6f, c.generated ? RowRuns{gen, rows} : RowRuns{}, {},
                         {weight, {yb.get(), 0}, nout, Dtype::f16});
        const std::map<std::string, size_t> l = gpu_take_launches(g);
        const std::string what = std::to_string(rows) + (c.generated ? " generated" : "") + (rows == 1 ? " row" : " rows") + (c.wide ? " of a wide weight" : "");
        if (rows == 1 || (rows <= 8 && (c.generated || !c.wide))) {
            require(l.size() == 1 && l.count("llmx_matmul_normed_f32") && l.at("llmx_matmul_normed_f32") == 1, "a grouped norm of " + what + " into an F32 product takes one launch");
            // normed_product:0's twin under --kernels generic is the norm and then the product, with the same bits.
            g.generic_kernels(true);
            g.group_rms_norm({normed.get(), 0}, {xb.get(), 0}, {nb.get(), 0}, rows, 2, dim, 1e-6f, c.generated ? RowRuns{gen, rows} : RowRuns{}, {}, {weight, {yg.get(), 0}, nout, Dtype::f16});
            const std::map<std::string, size_t> chain = gpu_take_launches(g);
            g.generic_kernels(false);
            require(chain.count("llmx_group_rms_norm") && !chain.count("llmx_matmul_normed_f32"), "under --kernels generic a grouped norm of " + what + " into an F32 product takes the norm and then the product");
            require(same(read(g, *yb, rows * nout), read(g, *yg, rows * nout)), "under --kernels generic a grouped norm of " + what + " into an F32 product keeps the product's bits");
        } else require(l.count("llmx_group_rms_norm") && !l.count("llmx_matmul_normed_f32"), "a grouped norm of " + what + " into a product takes the norm and then the product");
    }
    // Three such norms of one list call take one launch.
    auto y3 = g.alloc(3 * nout * 4);
    gpu_take_launches(g);
    const auto item = [&](size_t i) { return backend::NormRows{{normed.get(), 0}, {xb.get(), 0}, {}, {{quant::GGML_TYPE_F32, {wb.get(), 0}}, {y3.get(), i * nout}, nout, Dtype::f16}}; };
    const backend::NormRows three[3] = {item(0), item(1), item(2)};
    g.group_rms_norm(three, 3, {nb.get(), 0}, 1, 2, dim, 1e-6f);
    const std::map<std::string, size_t> l = gpu_take_launches(g);
    require(l.size() == 1 && l.count("llmx_matmul_normed_f32") && l.at("llmx_matmul_normed_f32") == 1, "three grouped norms of one row into F32 products, one list call, take one launch");
}

// The launches since the last call, once their work ended: a check's own uploads before it and readbacks after it, which run as llmx_copy_host behind work, stay out of what it counts.
// A refused launch and a failure the device reported throw here, before any launch is taken.
std::map<std::string, size_t> ended_launches(Backend& g) {
    g.wait(g.submit());
    g.raise(0);
    return gpu_take_launches(g);
}

// Backend::route_head against a double reference and the base's composition, and its launches: an F16 product a matrix, the two biases and the gelu, for a decode row and prompt rows.
void route_head_launches(Backend& g) {
    route_head_checks::check_all(g, "rocm");
    const auto count = [](const std::map<std::string, size_t>& l, const std::string& k) { return l.count(k) ? l.at(k) : size_t(0); };
    for (const size_t rows : {size_t(1), size_t(64)}) {
        const route_head_checks::Case c(320, 256, 96, rows, 7300 + uint32_t(rows));
        const route_head_checks::OnDevice d(g, c);
        const BufferPtr out = d.start(g, c);
        (void)ended_launches(g);   // the inputs' uploads
        g.route_head(d.head, {d.x.get(), 0}, {out.get(), 0}, rows, Dtype::f16);
        const std::map<std::string, size_t> l = ended_launches(g);
        size_t products = 0, all = 0;
        std::string names;
        for (const auto& [k, v] : l) {
            all += v;
            names += " " + k + "x" + std::to_string(v);
            if (k.compare(0, 11, "llmx_matmul") == 0 || k.compare(0, 13, "llmx_f16_tile") == 0) products += v;
        }
        require(products == 3 && count(l, "llmx_add_bias") == 2 && count(l, "llmx_gelu") == 1 && all == products + 3,
                "route_head of " + std::to_string(rows) + " rows launches one F16 product a matrix, the two biases and the gelu (launched" + names + ")");
    }
}

// Both gfx906 assembly modules are built together. A gfx906 device alone does not imply either is present.
#if defined(LLMX_ROCM_SET_MODULE)
extern "C" const unsigned char llmx_rocm_tile256_module[], llmx_rocm_gfx906set_module[];
constexpr const unsigned char* tile_module = llmx_rocm_tile256_module;
constexpr const unsigned char* set_module = llmx_rocm_gfx906set_module;
constexpr bool set_built = true;
#else
constexpr const unsigned char* tile_module = nullptr;
constexpr const unsigned char* set_module = nullptr;
constexpr bool set_built = false;
#endif

// A Q4_K matrix can be repacked only when the build has a tile that reads the records.
bool has_gfx906_set() { return set_built && rocm_device(used[0]).arch.rfind("gfx906", 0) == 0; }

// A prepared Q4_K matrix's int8 columns of 1 to 16 and its prompt tiles read the tile copy (llmx_q4_kt_rows8_*, llmx_q4_kt_tile8) with the bits of the builds on the raw rows.
// A group holds copies alone or beside raw rows, where each kind takes its own launches at the group's split.
void q4k_tile8_wide(Backend& g) {
    if (rocm_device(used[0]).caps.subgroup_size != 64) return;
    const bool packed_rows = has_gfx906_set();
    const size_t below = gpu_profile(g).prompt_rows_below;
    const auto count = [](const std::map<std::string, size_t>& l, const std::string& k) { return l.count(k) ? l.at(k) : size_t(0); };
    const auto starts = [](const std::map<std::string, size_t>& l, const std::string& prefix) {
        size_t n = 0;
        for (const auto& [k, v] : l)
            if (k.compare(0, prefix.size(), prefix) == 0) n += v;
        return n;
    };
    const auto raw = [&](const std::map<std::string, size_t>& l) { return count(l, "llmx_q4_k_tile8") + starts(l, "llmx_q4_k_rows8_") + starts(l, "llmx_q4_k_place8_"); };
    const auto copies = [&](const std::map<std::string, size_t>& l) { return count(l, "llmx_q4_k_tile8_rows") + starts(l, "llmx_q4_kt_"); };
    // The second call can reuse the first call's input conversion. Compare the weight readers alone.
    const auto readers = [](const std::map<std::string, size_t>& launches) {
        std::map<std::string, size_t> rows;
        for (const auto& entry : launches)
            if (entry.first.rfind("llmx_q4_k", 0) == 0) rows.insert(entry);
        return rows;
    };
    const auto same = [&](const BufferPtr& a, const BufferPtr& b, size_t n, const std::string& what) {
        std::vector<float> oa(n), ob(n);
        g.read(*a, 0, oa.data(), n * 4);
        g.read(*b, 0, ob.data(), n * 4);
        require(std::memcmp(oa.data(), ob.data(), n * 4) == 0, what + ": the tile copy's product has the raw rows' bits");
    };
    struct Cell {
        size_t rows;
        bool prompt;
    };
    // The build a call of `rows` generated rows or a prompt of `rows` takes on a copy.
    const auto build = [&](const Cell c) -> std::string {
        if (c.prompt && c.rows >= below) return "llmx_q4_kt_tile8";
        const size_t cols = std::min<size_t>(c.rows, 16);
        if (cols == 1) return "one column";
        return cols <= 2 ? "llmx_q4_kt_rows8_2" : cols <= 4 ? "llmx_q4_kt_rows8_4" : cols <= 8 ? "llmx_q4_kt_rows8_8" : "llmx_q4_kt_rows8_16";
    };
    const auto repack = [&](const WeightView& w, size_t nin, size_t nout) {
        require(g.repack_matrix(w, nin, nout) == packed_rows, "Q4_K wide repack follows tile availability");
    };
    g.set_run_dtype(Dtype::int8, true);
    const Cell cells[] = {{1, false}, {2, false}, {3, false}, {4, false}, {7, false}, {8, false}, {12, false}, {16, false}, {33, false}, {9, true}, {32, true}, {63, true}, {64, true}, {65, true}, {512, true}};
    for (const size_t nin : {size_t(1024), size_t(2048), size_t(4096)})
        for (const size_t nout : {size_t(8), size_t(2048)}) {
            const std::vector<uint8_t> w = typed_matrix(quant::GGML_TYPE_Q4_K, nin, nout, uint32_t(7001 + nin + nout));
            auto a = g.alloc(w.size()), b = g.alloc(w.size());
            const WeightView wa{quant::GGML_TYPE_Q4_K, {a.get(), 0}}, wb{quant::GGML_TYPE_Q4_K, {b.get(), 0}};
            g.write(*a, 0, w.data(), w.size());
            g.write(*b, 0, w.data(), w.size());
            repack(wa, nin, nout);
            for (const Cell c : cells) {
                if (nin != 2048 && (c.rows == 3 || c.rows == 7 || c.rows == 12 || c.rows == 33 || c.rows == 63 || c.rows == 65)) continue;
                const std::string name = std::to_string(nout) + " x " + std::to_string(nin) + " Q4_K, " + std::to_string(c.rows) + (c.prompt ? " prompt rows" : " columns");
                const std::vector<float> x = row_classes::values(nin * c.rows, uint32_t(51 + c.rows)), base = row_classes::values(nout * c.rows, 29);
                auto xb = g.adopt(x.data(), x.size() * 4), ya = g.alloc(base.size() * 4), yb = g.alloc(base.size() * 4);
                const RowRun run[1] = {{c.rows, c.prompt ? c.rows : size_t(1)}};
                // A prompt's checks name the generic tiles, which the gfx906 set's tile replaces by default.
                g.generic_kernels(c.prompt);
                for (const bool add : {false, true}) {
                    g.write(*ya, 0, base.data(), base.size() * 4);
                    g.write(*yb, 0, base.data(), base.size() * 4);
                    gpu_take_launches(g);
                    if (add) g.matmul_add(wa, {xb.get(), 0}, {ya.get(), 0}, nin, nout, c.rows, RowRuns{run, 1}, Dtype::int8);
                    else g.matmul(wa, {xb.get(), 0}, {ya.get(), 0}, nin, nout, c.rows, RowRuns{run, 1}, Dtype::int8);
                    const std::map<std::string, size_t> la = gpu_take_launches(g);
                    if (add) g.matmul_add(wb, {xb.get(), 0}, {yb.get(), 0}, nin, nout, c.rows, RowRuns{run, 1}, Dtype::int8);
                    else g.matmul(wb, {xb.get(), 0}, {yb.get(), 0}, nin, nout, c.rows, RowRuns{run, 1}, Dtype::int8);
                    const std::map<std::string, size_t> lb = gpu_take_launches(g);
                    // One column takes the tile build on a 32-lane cluster and the one-column lt8 build on any other.
                    const size_t took = build(c) == "one column" ? count(la, "llmx_q4_k_tile8_rows") + count(la, "llmx_q4_kt_rows8_1") : count(la, build(c));
                    require(packed_rows ? took >= 1 && !raw(la) : readers(la) == readers(lb),
                            name + (packed_rows ? ": the prepared matrix takes " + build(c) + " and no build on raw rows" : ": both calls use file rows"));
                    require(!copies(lb) && raw(lb), name + ": a matrix not prepared keeps the builds on raw rows");
                    require(count(la, "llmx_tile_reduce") == count(lb, "llmx_tile_reduce"), name + ": the copy's tile takes the raw tile's parts");
                    same(ya, yb, base.size(), name + (add ? ", added" : ""));
                }
                g.generic_kernels(false);
            }
        }
    const size_t nin = 2048, nouts[3] = {512, 64, 8};
    BufferPtr wp[3], wu[3];
    for (int i = 0; i < 3; ++i) {
        const std::vector<uint8_t> w = typed_matrix(quant::GGML_TYPE_Q4_K, nin, nouts[i], uint32_t(911 + i));
        wp[i] = g.alloc(w.size());
        wu[i] = g.alloc(w.size());
        g.write(*wp[i], 0, w.data(), w.size());
        g.write(*wu[i], 0, w.data(), w.size());
        repack({quant::GGML_TYPE_Q4_K, {wp[i].get(), 0}}, nin, nouts[i]);
    }
    for (const Cell c : {Cell{1, false}, Cell{2, false}, Cell{5, false}, Cell{16, false}, Cell{9, true}, Cell{64, true}, Cell{512, true}}) {
        const std::vector<float> x = row_classes::values(nin * c.rows, uint32_t(77 + c.rows));
        auto xb = g.adopt(x.data(), x.size() * 4);
        BufferPtr yp[3], yu[3];
        for (int i = 0; i < 3; ++i) yp[i] = g.alloc(nouts[i] * c.rows * 4), yu[i] = g.alloc(nouts[i] * c.rows * 4);
        const RowRun run[1] = {{c.rows, c.prompt ? c.rows : size_t(1)}};
        const RowRuns runs{run, 1};
        const CSlice X{xb.get(), 0};
        const auto proj = [&](const BufferPtr* w, const BufferPtr* y, int i) { return Projection{{quant::GGML_TYPE_Q4_K, {w[i].get(), 0}}, {y[i].get(), 0}, nouts[i]}; };
        // Each group's members as copy (1) or raw (0), against the same group on raw rows.
        for (const int kind : {0x11, 0x111, 0x001, 0x10, 0x101}) {
            const int n = kind > 0xff ? 3 : 2, held = (kind & 1) + (kind >> 4 & 1) + (kind >> 8 & 1);
            const BufferPtr* ws[3] = {kind & 1 ? wp : wu, kind >> 4 & 1 ? wp : wu, kind >> 8 & 1 ? wp : wu};
            const std::string name = std::to_string(n) + " Q4_K projections, " + std::to_string(held) + " prepared, " + std::to_string(c.rows) + (c.prompt ? " prompt rows" : " columns");
            gpu_take_launches(g);
            if (n == 2) g.matmul_group({proj(ws[0], yp, 0), proj(ws[1], yp, 1)}, X, nin, c.rows, runs, Dtype::int8);
            else g.matmul_group({proj(ws[0], yp, 0), proj(ws[1], yp, 1), proj(ws[2], yp, 2)}, X, nin, c.rows, runs, Dtype::int8);
            const std::map<std::string, size_t> lp = gpu_take_launches(g);
            if (n == 2) g.matmul_group({proj(wu, yu, 0), proj(wu, yu, 1)}, X, nin, c.rows, runs, Dtype::int8);
            else g.matmul_group({proj(wu, yu, 0), proj(wu, yu, 1), proj(wu, yu, 2)}, X, nin, c.rows, runs, Dtype::int8);
            const std::map<std::string, size_t> lu = gpu_take_launches(g);
            const size_t each = raw(lu);
            require(each && !copies(lu), name + ": a group not prepared keeps the builds on raw rows");
            require(packed_rows ? copies(lp) == each && raw(lp) == (held < n ? each : 0u) : readers(lp) == readers(lu),
                    name + ": each kind takes its launches, " + std::to_string(copies(lp)) + " on copies and " + std::to_string(raw(lp)) + " on raw rows of " + std::to_string(each));
            require(count(lp, "llmx_tile_reduce") == (packed_rows && held < n ? 2 : 1) * count(lu, "llmx_tile_reduce"), name + ": each kind's tile takes the group's parts");
            for (int i = 0; i < n; ++i) same(yp[i], yu[i], nouts[i] * c.rows, name + ", projection " + std::to_string(i));
        }
    }
    g.set_run_dtype(Dtype::f16, true);
}
// A prepared Q4_K matrix of whole 8-row tiles and 1024-value spans takes llmx_q4_k_tile8_rows for an int8 column when the set is available, packed once before its first product and again after a write, with the row build's bits.
// Unprepared, f16-read, f16-prepared or out-of-shape matrices pack nothing; groups of two or three prepared matrices take one tile launch, one with an unprepared matrix none, and an accumulating product keeps its bits.
void q4k_tile8(Backend& g) {
    const bool packed_rows = has_gfx906_set();
    const auto repack = [&](const WeightView& w, size_t nin, size_t nout) {
        g.repack_matrix(w, nin, nout);
    };
    const auto count = [](const std::map<std::string, size_t>& l, const char* k) { return l.count(k) ? l.at(k) : size_t(0); };
    const auto same = [&](const BufferPtr& a, const BufferPtr& b, size_t n, const std::string& what) {
        std::vector<float> oa(n), ob(n);
        g.read(*a, 0, oa.data(), n * 4);
        g.read(*b, 0, ob.data(), n * 4);
        require(std::memcmp(oa.data(), ob.data(), n * 4) == 0, what + ": the prepared matrices' products have the row build's bits");
    };
    {
        g.set_run_dtype(Dtype::f16, true);
        const size_t nin = 1024, nout = 64;
        const std::vector<float> x = row_classes::values(nin, 93);
        auto xb = g.adopt(x.data(), x.size() * 4), y = g.alloc(nout * 4);
        auto a = g.alloc(quant::row_bytes(quant::GGML_TYPE_Q4_K, nin, nout));
        const WeightView wa{quant::GGML_TYPE_Q4_K, {a.get(), 0}};
        g.repack_matrix(wa, nin, nout);
        const std::vector<uint8_t> w = typed_matrix(quant::GGML_TYPE_Q4_K, nin, nout, 5);
        g.write(*a, 0, w.data(), w.size());
        gpu_take_launches(g);
        g.matmul(wa, {xb.get(), 0}, {y.get(), 0}, nin, nout, 1, {}, Dtype::int8);
        const std::map<std::string, size_t> l = gpu_take_launches(g);
        require(!count(l, "llmx_q4_k_tile8_rows") && !count(l, "llmx_q4_k_tile8_pack"), "a Q4_K matrix prepared for an f16 run has no tile copy");
    }
    g.set_run_dtype(Dtype::int8, true);
    struct Shape {
        size_t nin, nout;
        bool tiles;
    };
    for (const Shape sh : {Shape{1024, 64, true}, Shape{4096, 64, true}, Shape{1024, 60, false}, Shape{768, 64, false}}) {
        const std::string name = std::to_string(sh.nout) + " x " + std::to_string(sh.nin) + " Q4_K";
        const bool tiles = packed_rows && sh.tiles;
        const std::vector<float> x = row_classes::values(sh.nin, 93);
        auto xb = g.adopt(x.data(), x.size() * 4), ya = g.alloc(sh.nout * 4), yb = g.alloc(sh.nout * 4);
        const size_t wbytes = quant::row_bytes(quant::GGML_TYPE_Q4_K, sh.nin, sh.nout);
        auto a = g.alloc(wbytes), b = g.alloc(wbytes);
        const WeightView wa{quant::GGML_TYPE_Q4_K, {a.get(), 0}}, wb{quant::GGML_TYPE_Q4_K, {b.get(), 0}};
        for (uint32_t seed : {1u, 2u}) {
            const std::vector<uint8_t> w = typed_matrix(quant::GGML_TYPE_Q4_K, sh.nin, sh.nout, uint32_t(seed * 977 + sh.nin + sh.nout));
            if (seed == 2 && tiles) {
                bool threw = false;
                try {
                    g.write(*a, 0, w.data(), w.size());
                } catch (const std::logic_error&) {
                    threw = true;
                }
                require(threw, name + ": a write into a repacked matrix throws");
                break;
            }
            g.write(*a, 0, w.data(), w.size());
            g.write(*b, 0, w.data(), w.size());
            if (seed == 1) {
                gpu_take_launches(g);
                repack(wa, sh.nin, sh.nout);
                const std::map<std::string, size_t> lr = gpu_take_launches(g);
                require(count(lr, "llmx_q4_k_tile8_pack") == (tiles ? 1u : 0u), name + ": the load repacks the matrix once, in place");
                require(a->size() == (tiles ? sh.nout * (sh.nin / 256) * 148 : wbytes), name + ": the repacked buffer holds the lt8 records");
            }
            for (int again = 0; again < 2; ++again) {
                gpu_take_launches(g);
                g.matmul(wa, {xb.get(), 0}, {ya.get(), 0}, sh.nin, sh.nout, 1, {}, Dtype::int8);
                const std::map<std::string, size_t> la = gpu_take_launches(g);
                g.matmul(wb, {xb.get(), 0}, {yb.get(), 0}, sh.nin, sh.nout, 1, {}, Dtype::int8);
                const std::map<std::string, size_t> lb = gpu_take_launches(g);
                const size_t packs = la.count("llmx_q4_k_tile8_pack") ? la.at("llmx_q4_k_tile8_pack") : 0, rows = la.count("llmx_q4_k_tile8_rows") ? la.at("llmx_q4_k_tile8_rows") : 0;
                require(rows == (tiles ? 1u : 0u) && packs == 0u,
                        name + (again ? ", read again" : ", written") + ": the prepared matrix launches the tile build " + std::to_string(rows) + " times and the pack " + std::to_string(packs));
                require(!lb.count("llmx_q4_k_tile8_rows") && !lb.count("llmx_q4_k_tile8_pack"), name + ": a matrix not prepared keeps the row builds");
                std::vector<float> oa(sh.nout), ob(sh.nout);
                g.read(*ya, 0, oa.data(), oa.size() * 4);
                g.read(*yb, 0, ob.data(), ob.size() * 4);
                require(std::memcmp(oa.data(), ob.data(), oa.size() * 4) == 0, name + ", seed " + std::to_string(seed) + ": the prepared matrix's product has the row build's bits");
            }
        }
        gpu_take_launches(g);
        bool threw = false;
        try {
            g.matmul(wa, {xb.get(), 0}, {ya.get(), 0}, sh.nin, sh.nout, 1, {}, Dtype::f16);
        } catch (const std::logic_error&) {
            threw = true;
        }
        g.sync();
        const std::map<std::string, size_t> lf = gpu_take_launches(g);
        require(threw == tiles && !lf.count("llmx_q4_k_tile8_rows") && !lf.count("llmx_q4_k_tile8_pack"), name + ": an f16 product of a repacked matrix throws, of a raw one keeps the row builds");
    }
    const size_t nin = 2048;
    const std::vector<float> x = row_classes::values(nin, 41);
    auto xb = g.adopt(x.data(), x.size() * 4);
    const size_t nouts[3] = {64, 32, 128};
    BufferPtr wp[3], wu[3], yp[3], yu[3];
    for (int i = 0; i < 3; ++i) {
        const std::vector<uint8_t> w = typed_matrix(quant::GGML_TYPE_Q4_K, nin, nouts[i], uint32_t(311 + i));
        wp[i] = g.alloc(w.size());
        wu[i] = g.alloc(w.size());
        g.write(*wp[i], 0, w.data(), w.size());
        g.write(*wu[i], 0, w.data(), w.size());
        repack({quant::GGML_TYPE_Q4_K, {wp[i].get(), 0}}, nin, nouts[i]);
        yp[i] = g.alloc(nouts[i] * 4);
        yu[i] = g.alloc(nouts[i] * 4);
    }
    const auto proj = [&](const BufferPtr* w, const BufferPtr* y, int i) { return Projection{{quant::GGML_TYPE_Q4_K, {w[i].get(), 0}}, {y[i].get(), 0}, nouts[i]}; };
    for (int n : {2, 3}) {
        const std::string name = std::to_string(n) + " Q4_K projections of 2048";
        gpu_take_launches(g);
        if (n == 2) g.matmul_group({proj(wp, yp, 0), proj(wp, yp, 1)}, {xb.get(), 0}, nin, 1, {}, Dtype::int8);
        else g.matmul_group({proj(wp, yp, 0), proj(wp, yp, 1), proj(wp, yp, 2)}, {xb.get(), 0}, nin, 1, {}, Dtype::int8);
        const std::map<std::string, size_t> lp = gpu_take_launches(g);
        if (n == 2) g.matmul_group({proj(wu, yu, 0), proj(wu, yu, 1)}, {xb.get(), 0}, nin, 1, {}, Dtype::int8);
        else g.matmul_group({proj(wu, yu, 0), proj(wu, yu, 1), proj(wu, yu, 2)}, {xb.get(), 0}, nin, 1, {}, Dtype::int8);
        const std::map<std::string, size_t> lu = gpu_take_launches(g);
        require(count(lp, "llmx_q4_k_tile8_rows") == (packed_rows ? 1u : 0u), name + ": the group takes one tile launch, " + std::to_string(count(lp, "llmx_q4_k_tile8_rows")) + " seen");
        require(!count(lu, "llmx_q4_k_tile8_rows"), name + ": a group not prepared keeps the row builds");
        for (int i = 0; i < n; ++i) same(yp[i], yu[i], nouts[i], name + ", projection " + std::to_string(i));
    }
    gpu_take_launches(g);
    g.matmul_group({proj(wp, yp, 0), proj(wu, yp, 1)}, {xb.get(), 0}, nin, 1, {}, Dtype::int8);
    require(count(gpu_take_launches(g), "llmx_q4_k_tile8_rows") == (packed_rows ? 1u : 0u), "the prepared matrix of a group with one not prepared takes the tile build");
    for (int i = 0; i < 2; ++i) same(yp[i], yu[i], nouts[i], "a group with a matrix not prepared, projection " + std::to_string(i));
    const std::vector<float> base = row_classes::values(nouts[2], 17);
    g.write(*yp[2], 0, base.data(), base.size() * 4);
    g.write(*yu[2], 0, base.data(), base.size() * 4);
    gpu_take_launches(g);
    g.matmul_add({quant::GGML_TYPE_Q4_K, {wp[2].get(), 0}}, {xb.get(), 0}, {yp[2].get(), 0}, nin, nouts[2], 1, {}, Dtype::int8);
    require(count(gpu_take_launches(g), "llmx_q4_k_tile8_rows") == (packed_rows ? 1u : 0u), "an accumulating Q4_K product of a prepared matrix takes the tile build");
    g.matmul_add({quant::GGML_TYPE_Q4_K, {wu[2].get(), 0}}, {xb.get(), 0}, {yu[2].get(), 0}, nin, nouts[2], 1, {}, Dtype::int8);
    same(yp[2], yu[2], nouts[2], "an accumulating product");
    g.set_run_dtype(Dtype::f16, true);
}
// A reading of free memory after a drop ends once the driver counts the drop (Graves::counted), for every size near the 2 MiB below which the runtime may place a buffer among others, whose pages do not come back.
void small_drops_counted(Backend& g) {
    for (const size_t bytes : {size_t(1) << 20, (size_t(1) << 20) + 4, (size_t(1) << 20) + 65536, size_t(3) << 19, size_t(2) << 20, (size_t(2) << 20) + 4, size_t(3) << 20}) {
        double longest = 0;
        size_t late = 0, back = 0;
        constexpr size_t kDrops = 8;
        const BufferPtr beside = g.alloc(bytes, Memory::device);   // may share its pages with the one dropped
        for (size_t i = 0; i < kDrops; ++i) {
            const std::vector<uint8_t> file(bytes, uint8_t(i + 1));
            BufferPtr one = g.alloc(bytes, Memory::device);
            g.write(*one, 0, file.data(), bytes);
            g.sync();
            const size_t held = g.memory_available().value_or(0);
            one.reset();
            g.sync();
            const auto t0 = std::chrono::steady_clock::now();
            const size_t after = g.memory_available().value_or(0);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            longest = std::max(longest, ms), late += ms > 50, back += after > held;
        }
        std::printf("small_drops_counted: %zu bytes, %zu of %zu drops back, longest reading %.2f ms\n", bytes, back, kDrops, longest);
        require(late <= 1, "a reading after a drop of " + std::to_string(bytes) + " bytes waited over 50 ms in " + std::to_string(late) + " of " + std::to_string(kDrops) + " drops");
    }
}
// A load repacks a whole Q4_K product matrix in place into the lt8 records (docs/src/backends-gpu.md, Q4_K repack), and the file's 144-byte rows are freed.
// The delta group {gate repacked, beta raw} with alpha F32 beside it gives the generic products' bits; a write or a kernel that does not know the layout throws.
void q4k_repack_in_place(Backend& g) {
    if (rocm_device(used[0]).caps.subgroup_size != 64) return;
    const bool packed_rows = has_gfx906_set();
    const size_t nin = 4096, ng = 4096, nb = 32, lt8 = ng * (nin / 256) * 148;
    const std::vector<uint8_t> wg = typed_matrix(quant::GGML_TYPE_Q4_K, nin, ng, 4101), wbeta = typed_matrix(quant::GGML_TYPE_Q4_K, nin, nb, 4102);
    const std::vector<float> walpha = row_classes::values(nin * nb, 4103);
    auto rg = g.alloc(wg.size()), rb = g.alloc(wbeta.size()), ra = g.alloc(walpha.size() * 4), pb = g.alloc(wbeta.size()), pa = g.alloc(walpha.size() * 4);
    g.write(*rg, 0, wg.data(), wg.size());
    g.write(*rb, 0, wbeta.data(), wbeta.size());
    g.write(*pb, 0, wbeta.data(), wbeta.size());
    g.write(*ra, 0, walpha.data(), walpha.size() * 4);
    g.write(*pa, 0, walpha.data(), walpha.size() * 4);
    g.set_run_dtype(Dtype::int8, true);
    g.sync();
    const std::optional<size_t> before = g.memory_available();
    auto pg = g.alloc(wg.size());
    g.write(*pg, 0, wg.data(), wg.size());
    const WeightView gate{quant::GGML_TYPE_Q4_K, {pg.get(), 0}};
    (void)g.take_kernel_paths();
    require(g.repack_matrix(gate, nin, ng) == packed_rows, "Q4_K in-place repack follows tile availability");
    g.sync();
    const backend::KernelPaths packed = g.take_kernel_paths();
    if (!packed_rows) {
        require(packed.took.empty() && packed.launches.empty() && packed.fallbacks.empty(), "no pack when the set is absent");
    } else {
        require(packed.took == std::map<std::string, size_t>{{"repack:0", 1}}, "the repack table's lt8 row, repack:0, takes the marked Q4_K matrix once");
        require(packed.launches == std::map<std::string, size_t>{{"repack:0 llmx_q4_k_tile8_pack", 1}} && packed.fallbacks.empty(), "the lt8 pack's one launch records the row that picked it, repack:0");
    }
    // A one-column read of the records launches its lt8 copy once under the row that repacked the matrix and counts no row, rows_place:0 included.
    {
        const std::vector<float> x1 = row_classes::values(nin, 4106);
        auto x1b = g.adopt(x1.data(), x1.size() * 4), y1 = g.alloc(ng * 4);
        (void)gpu_take_launches(g);
        g.matmul(gate, {x1b.get(), 0}, {y1.get(), 0}, nin, ng, 1, {}, Dtype::int8);
        g.sync();
        const auto launched = gpu_take_launches(g);
        const backend::KernelPaths record = g.take_kernel_paths();
        const auto& rules = record.took;
        const auto& paths = record.launches;
        std::string got;
        for (const auto& [k, n] : launched) got += " " + k + " x" + std::to_string(n);
        for (const auto& [r, n] : rules) got += " counts " + r + " x" + std::to_string(n);
        for (const auto& [p, n] : paths) got += " records " + p + " x" + std::to_string(n);
        const bool one = paths.size() == 1 && paths.begin()->second == 1 && paths.begin()->first.rfind("repack:0 ", 0) == 0 && launched.count(paths.begin()->first.substr(9));
        const bool file = (launched.count("llmx_q4_k_place8_1") || launched.count("llmx_q4_k_rows8_1")) &&
                          !rules.count("repack:0") && std::none_of(paths.begin(), paths.end(), [](const auto& entry) {
                              return entry.first.rfind("repack:0 ", 0) == 0;
                          });
        require(packed_rows ? one && rules.empty() : file,
                "a one-column read records the packed launch only for lt8, got" + got);
    }
    require(pg->size() == (packed_rows ? lt8 : wg.size()), "the buffer size matches the selected Q4_K layout");
    // One reading each: memory_available has what was freed even where a group's members map each other's memory and the driver counts it late (docs/src/backends-gpu.md).
    if (const std::optional<size_t> after = g.memory_available(); packed_rows && before && after) {
        const size_t used = *before > *after ? *before - *after : 0;
        require(used < lt8 + (size_t(4) << 20), "the file's 144-byte rows are freed after the repack: " + std::to_string(used) + " bytes held for " + std::to_string(lt8));
        std::printf("q4k_repack_in_place: %zu bytes held for a %zu-byte lt8 matrix of %zu file bytes\n", used, lt8, wg.size());
    }
    struct Cell {
        size_t rows;
        bool prompt;
    };
    for (const Cell c : {Cell{1, false}, Cell{2, false}, Cell{5, false}, Cell{16, false}, Cell{9, true}, Cell{64, true}, Cell{512, true}}) {
        const std::string name = "the delta group, " + std::to_string(c.rows) + (c.prompt ? " prompt rows" : " columns");
        const std::vector<float> x = row_classes::values(nin * c.rows, uint32_t(61 + c.rows));
        auto xb = g.adopt(x.data(), x.size() * 4);
        const CSlice X{xb.get(), 0};
        const RowRun run[1] = {{c.rows, c.prompt ? c.rows : size_t(1)}};
        const RowRuns runs{run, 1};
        BufferPtr y[2][3];
        for (int arm = 0; arm < 2; ++arm) {
            y[arm][0] = g.alloc(ng * c.rows * 4), y[arm][1] = g.alloc(nb * c.rows * 4), y[arm][2] = g.alloc(nb * c.rows * 4);
            g.generic_kernels(arm != 0);
            (void)g.take_kernel_paths();
            const BufferPtr& wgate = arm == 0 ? pg : rg;
            g.matmul_group({Projection{{quant::GGML_TYPE_Q4_K, {wgate.get(), 0}}, {y[arm][0].get(), 0}, ng}, Projection{{quant::GGML_TYPE_Q4_K, {(arm == 0 ? pb : rb).get(), 0}}, {y[arm][1].get(), 0}, nb}},
                           X, nin, c.rows, runs, Dtype::int8);
            g.matmul({quant::GGML_TYPE_F32, {(arm == 0 ? pa : ra).get(), 0}}, X, {y[arm][2].get(), 0}, nin, nb, c.rows, runs, Dtype::int8);
            const backend::KernelPaths record = g.take_kernel_paths();
            if (arm) require(record.live.empty() && record.took.empty(), name + ": no plan row is live or takes a call under the generic switch");
            if (arm) require(record.launches.empty() && record.fallbacks.empty(), name + ": no launch records a plan row under the generic switch");
        }
        const size_t n[3] = {ng, nb, nb};
        for (int i = 0; i < 3; ++i) {
            std::vector<float> a(n[i] * c.rows), b(n[i] * c.rows);
            g.read(*y[0][i], 0, a.data(), a.size() * 4);
            g.read(*y[1][i], 0, b.data(), b.size() * 4);
            require(std::memcmp(a.data(), b.data(), a.size() * 4) == 0, name + ", member " + std::to_string(i) + ": the default group has the generic bits");
        }
    }
    // The set's prompt tile has a row a layout: 256 prompt rows of a 4096 x 2048 matrix, which the generic tile runs unsplit, take prompt_tile:4 on lt8 records and prompt_tile:0 on the file's rows, with the same bits.
    {
        const size_t tin = 2048, tout = 4096, trows = 256;
        const std::vector<uint8_t> wt = typed_matrix(quant::GGML_TYPE_Q4_K, tin, tout, 4104);
        auto pt = g.alloc(wt.size()), rt = g.alloc(wt.size());
        g.write(*pt, 0, wt.data(), wt.size());
        g.write(*rt, 0, wt.data(), wt.size());
        g.generic_kernels(false);
        require(g.repack_matrix({quant::GGML_TYPE_Q4_K, {pt.get(), 0}}, tin, tout) == packed_rows, "4096 x 2048 Q4_K repack follows tile availability");
        const std::vector<float> tx = row_classes::values(tin * trows, 4105);
        auto txb = g.adopt(tx.data(), tx.size() * 4);
        const RowRun trun[1] = {{trows, trows}};
        std::vector<float> out[2];
        for (int arm = 0; arm < 2; ++arm) {
            auto ty = g.alloc(tout * trows * 4);
            (void)g.take_kernel_paths();
            g.matmul({quant::GGML_TYPE_Q4_K, {(arm == 0 ? pt : rt).get(), 0}}, {txb.get(), 0}, {ty.get(), 0}, tin, tout, trows, {trun, 1}, Dtype::int8);
            const backend::KernelPaths record = g.take_kernel_paths();
            if (!packed_rows) {
                require(record.took.empty() && record.launches.empty() && record.fallbacks.empty(), "the file tile needs no assembly row");
            } else {
                const std::map<std::string, size_t>& rules = record.took;
                const char* const id = arm == 0 ? "prompt_tile:4" : "prompt_tile:0";
                const std::string tile = std::string(id) + (arm == 0 ? " llmx_q4_kt_tile8_gfx906" : " llmx_q4_k_tile8_gfx906");
                require(record.launches == std::map<std::string, size_t>{{tile, 1}} && record.fallbacks.empty(), "the set tile's one launch records the row that picked it, " + tile);
                std::string got;
                for (const auto& [rule, n] : rules) got += " " + rule + " x" + std::to_string(n);
                require(rules == std::map<std::string, size_t>{{id, 1}}, std::string("256 prompt rows of ") + (arm == 0 ? "lt8 records" : "file rows") + " take the rule " + id + " alone, got" + (got.empty() ? " none" : got));
            }
            out[arm].resize(tout * trows);
            g.read(*ty, 0, out[arm].data(), out[arm].size() * 4);
        }
        require(std::memcmp(out[0].data(), out[1].data(), out[0].size() * 4) == 0, "the set's lt8 tile has its file-row tile's bits");
        g.generic_kernels(true);
    }
    bool wrote = false, read16 = false;
    try {
        g.write(*pg, 0, wg.data(), 64);
    } catch (const std::logic_error&) {
        wrote = true;
    }
    const std::vector<float> x = row_classes::values(nin, 71);
    auto xb = g.adopt(x.data(), x.size() * 4), yf = g.alloc(ng * 4);
    try {
        g.matmul(gate, {xb.get(), 0}, {yf.get(), 0}, nin, ng, 1, {}, Dtype::f16);
    } catch (const std::logic_error&) {
        read16 = true;
    }
    g.sync();
    require(wrote == packed_rows && read16 == packed_rows, "writes and f16 products are rejected only for lt8");
    g.generic_kernels(false);
    g.set_run_dtype(Dtype::f16, true);
}
// The fused decode builds that read their weights as file rows, the MoE step's and the hyper-connection mix's, take a repacked Q4_K matrix through the base's ops with the file rows' bits.
void q4k_repack_fused(Backend& g) {
    if (rocm_device(used[0]).caps.subgroup_size != 64) return;
    const bool packed_rows = has_gfx906_set();
    const uint32_t q4k = quant::GGML_TYPE_Q4_K;
    const auto file_copy = [&](const std::vector<uint8_t>& m) {
        BufferPtr b = g.alloc(m.size());
        g.write(*b, 0, m.data(), m.size());
        return b;
    };
    const auto repacked = [&](const std::vector<uint8_t>& m, size_t nin, size_t rows, const std::string& what) {
        BufferPtr b = file_copy(m);
        require(g.repack_matrix({q4k, {b.get(), 0}}, nin, rows) == packed_rows, what + " repack follows tile availability");
        return b;
    };
    // The default call, which must not throw; false when it did.
    const auto by_default = [&](const std::string& what, auto&& call) {
        bool ok = true;
        try {
            call();
            g.sync();
        } catch (const std::logic_error& e) {
            ok = false;
            require(false, what + " throws: " + e.what());
        }
        return ok;
    };
    const RowRun decode[1] = {{1, 1}};
    g.set_run_dtype(Dtype::int8, true);
    {
        // Qwen3.6-35B-A3B's step shape with a Q4_K shared expert, a shape the fused step takes on gfx906 from file rows.
        const size_t nin = 2048, ne = 256, k = 8, ff = 512, few = 24;
        const std::vector<float> h = row_classes::values(nin, 191), rgw = row_classes::values(nin, 192, 0.01f);
        double hh = 0;
        for (float v : h) hh += double(v) * v;
        std::vector<float> router(ne * nin);
        for (size_t e = 0; e < ne; ++e) {
            const double score = e < few ? 1.0 + 0.17 * double((e * 7) % few) : -10.0;
            for (size_t i = 0; i < nin; ++i) router[e * nin + i] = float(h[i] * score / hh);
        }
        const std::vector<float> zero(nin, 0.0f);
        auto hb = g.adopt(h.data(), nin * 4), rb = g.adopt(router.data(), router.size() * 4), gb = g.adopt(rgw.data(), nin * 4), zb = g.adopt(zero.data(), nin * 4);
        const auto stack = [&](size_t width, size_t rows, uint32_t seed) {
            const std::vector<uint8_t> m = typed_matrix(q4k, width, few * rows, seed);
            BufferPtr b = g.alloc(quant::row_bytes(q4k, width, ne * rows));
            g.write(*b, 0, m.data(), m.size());
            return b;
        };
        const BufferPtr wg = stack(nin, ff, 193), wu = stack(nin, ff, 194), wd = stack(ff, nin, 195);
        const std::vector<uint8_t> sg = typed_matrix(q4k, nin, ff, 196), su = typed_matrix(q4k, nin, ff, 197), sd = typed_matrix(q4k, ff, nin, 198);
        const BufferPtr fg = file_copy(sg), fu = file_copy(su), sdb = file_copy(sd), pg = repacked(sg, nin, ff, "the shared gate"), pu = repacked(su, nin, ff, "the shared up");
        struct Out {
            BufferPtr scores, ids, weights, gate, up, act, sgate, sup, sact, rg, y;
            std::vector<RowRun> scratch;
        };
        const auto outs = [&] {
            return Out{g.alloc(ne * 4), g.alloc(k * 4), g.alloc(k * 4), g.alloc(k * ff * 4), g.alloc(k * ff * 4), g.alloc(k * ff * 4), g.alloc(ff * 4),
                       g.alloc(ff * 4), g.alloc(ff * 4), g.alloc(4), g.alloc(nin * 4), {}};
        };
        // The base's ops over the file rows, then the step over the repacked shared gate and up.
        Out o[2] = {outs(), outs()};
        MoeShared sh[2];
        MoeStep st[2];
        for (int a = 0; a < 2; ++a) {
            sh[a] = MoeShared{Projection{{q4k, {(a ? pg : fg).get(), 0}}, {o[a].sgate.get(), 0}, ff}, Projection{{q4k, {(a ? pu : fu).get(), 0}}, {o[a].sup.get(), 0}, ff},
                              {q4k, {sdb.get(), 0}}, {o[a].sact.get(), 0}, Projection{{quant::GGML_TYPE_F32, {gb.get(), 0}}, {o[a].rg.get(), 0}, 1}};
            st[a] = MoeStep{Projection{{quant::GGML_TYPE_F32, {rb.get(), 0}}, {o[a].scores.get(), 0}, ne}, k, backend::RouteRule::softmax(true), {o[a].ids.get(), 0},
                            {o[a].weights.get(), 0}, Projection{{q4k, {wg.get(), 0}}, {o[a].gate.get(), 0}, ff}, Projection{{q4k, {wu.get(), 0}}, {o[a].up.get(), 0}, ff},
                            {q4k, {wd.get(), 0}}, {o[a].act.get(), 0}, &sh[a], zb.get(), &o[a].scratch};
        }
        g.Backend::moe_step(st[0], {hb.get(), 0}, {o[0].y.get(), 0}, nin, 1, {decode, 1}, Dtype::int8);
        g.sync();
        const std::string at = "a decode moe_step of a repacked Q4_K shared gate and up";
        if (by_default(at, [&] { g.moe_step(st[1], {hb.get(), 0}, {o[1].y.get(), 0}, nin, 1, {decode, 1}, Dtype::int8); })) {
            require(same(read(g, *o[0].ids, k), read(g, *o[1].ids, k)) && same(read(g, *o[0].weights, k), read(g, *o[1].weights, k)), at + " picks the file rows' experts and weights");
            require(same(read(g, *o[0].sact, ff), read(g, *o[1].sact, ff)) && same(read(g, *o[0].y, nin), read(g, *o[1].y, nin)), at + " has the file rows' shared act and output");
        }
    }
    {
        // hc_join_bits' Q4_K mix of 4 streams of 2048, low rank 256, with no inject, which the fused mix takes from file rows.
        const size_t H = 4, E = 2048, L = 256, R = H * E;
        const std::vector<uint8_t> down = typed_matrix(q4k, R, L, 201), up = typed_matrix(q4k, L, R, 202);
        const std::vector<float> nw = row_classes::values(R, 203), xs = row_classes::values(R, 204);
        auto wb = g.adopt(nw.data(), R * 4), ub = g.adopt(up.data(), up.size());
        const BufferPtr fd = file_copy(down), pd = repacked(down, R, L, "the hyper-connection down");
        struct Run {
            BufferPtr x, out, normed, low, gates, injg;
        };
        const auto make = [&] {
            Run r{g.alloc(R * 4), g.alloc(E * 4), g.alloc(R * 4), g.alloc(L * 4), g.alloc(R * 4), g.alloc(H * 4)};
            g.write(*r.x, 0, xs.data(), R * 4);
            return r;
        };
        const auto mix = [&](const Run& r, const BufferPtr& d) {
            return Backend::HyperMix{{wb.get(), 0}, {q4k, {d.get(), 0}}, {q4k, {ub.get(), 0}}, WeightView{}, {r.normed.get(), 0}, {r.low.get(), 0}, {r.gates.get(), 0}, {r.injg.get(), 0}};
        };
        const Run r[2] = {make(), make()};
        g.sync();
        g.Backend::hyper_mix({r[0].out.get(), 0}, {r[0].x.get(), 0}, mix(r[0], fd), 1, H, E, L, 1e-6f, {decode, 1}, Dtype::int8);
        g.sync();
        const std::string at = "a decode hyper_mix of a repacked Q4_K down";
        if (by_default(at, [&] { g.hyper_mix({r[1].out.get(), 0}, {r[1].x.get(), 0}, mix(r[1], pd), 1, H, E, L, 1e-6f, {decode, 1}, Dtype::int8); }))
            require(same(read(g, *r[0].out, E), read(g, *r[1].out, E)) && same(read(g, *r[0].normed, R), read(g, *r[1].normed, R)) && same(read(g, *r[0].low, L), read(g, *r[1].low, L)),
                    at + " has the file rows' out, normed streams and low rows");
    }
    g.set_run_dtype(Dtype::f16, true);
    std::cout << "backend-rocm: the fused MoE step and hyper-connection mix take repacked Q4_K matrices through the base's ops with the file rows' bits\n";
}
// A streamed load marks a matrix for repack before its file rows arrive (alloc_weight, repack_matrix, then the writes), part of it written before the mark as a shard's zero runs are.
// The writes are taken at any byte boundary, the matrix is packed once when its rows are whole, its products have the raw rows' bits, and a write after that throws.
void q4k_repack_streamed(Backend& g) {
    if (rocm_device(used[0]).caps.subgroup_size != 64) return;
    const bool packed_rows = has_gfx906_set();
    const auto count = [](const std::map<std::string, size_t>& l, const char* k) { return l.count(k) ? l.at(k) : size_t(0); };
    g.set_run_dtype(Dtype::int8, true);
    struct Shape {
        size_t nin, nout, before;
        bool gathered;   // the rows come by copy_rows, as a column shard's do, rather than by writes
    };
    for (const Shape sh : {Shape{2048, 64, 0, false}, Shape{4096, 512, 4099, false}, Shape{2048, 64, 0, true}}) {
        const std::string name = std::to_string(sh.nout) + " x " + std::to_string(sh.nin) + (sh.gathered ? " Q4_K gathered" : " Q4_K streamed");
        const std::vector<uint8_t> w = typed_matrix(quant::GGML_TYPE_Q4_K, sh.nin, sh.nout, uint32_t(3501 + sh.nin + sh.nout));
        const size_t lt8 = sh.nout * (sh.nin / 256) * 148;
        auto a = g.alloc_weight(w.size()), b = g.alloc(w.size());
        g.write(*b, 0, w.data(), w.size());
        const WeightView wa{quant::GGML_TYPE_Q4_K, {a.get(), 0}}, wb{quant::GGML_TYPE_Q4_K, {b.get(), 0}};
        bool threw = false;
        const auto put = [&](size_t from, size_t to) {
            try {
                g.write(*a, from, w.data() + from, to - from);
            } catch (const std::logic_error&) {
                threw = true;
            }
        };
        if (sh.before) put(0, sh.before);
        gpu_take_launches(g);
        const bool marked = g.repack_matrix(wa, sh.nin, sh.nout);
        const size_t cut1 = w.size() / 3 + 7, cut2 = w.size() / 2 + 13;
        if (sh.gathered) {
            const size_t row = w.size() / sh.nout / sizeof(float), half = sh.nout / 2;
            g.copy_rows({a.get(), half * row}, row, {b.get(), half * row}, row, sh.nout - half, row, false);
            g.copy_rows({a.get(), 0}, row, {b.get(), 0}, row, half, row, false);
        } else {
            put(sh.before, cut1);
            put(cut2, w.size());
            put(cut1, cut2);
        }
        g.sync();
        const std::map<std::string, size_t> lw = gpu_take_launches(g);
        require(marked == packed_rows, name + ": the repack mark follows tile availability");
        require(!threw, name + ": the file's rows written after the mark are taken");
        require(count(lw, "llmx_q4_k_tile8_pack") == (packed_rows ? 1u : 0u), name + ": only an lt8 load packs once after the last write, " + std::to_string(count(lw, "llmx_q4_k_tile8_pack")) + " packs");
        require(a->size() == (packed_rows ? lt8 : w.size()), name + ": final size matches the selected layout");
        for (const size_t rows : {size_t(1), size_t(5), size_t(64)}) {
            const bool prompt = rows == 64;
            const std::vector<float> x = row_classes::values(sh.nin * rows, uint32_t(81 + rows));
            auto xb = g.adopt(x.data(), x.size() * 4), ya = g.alloc(sh.nout * rows * 4), yb = g.alloc(sh.nout * rows * 4);
            const RowRun run[1] = {{rows, prompt ? rows : size_t(1)}};
            g.matmul(wa, {xb.get(), 0}, {ya.get(), 0}, sh.nin, sh.nout, rows, {run, 1}, Dtype::int8);
            g.generic_kernels(true);
            g.matmul(wb, {xb.get(), 0}, {yb.get(), 0}, sh.nin, sh.nout, rows, {run, 1}, Dtype::int8);
            g.generic_kernels(false);
            std::vector<float> oa(sh.nout * rows), ob(sh.nout * rows);
            g.read(*ya, 0, oa.data(), oa.size() * 4);
            g.read(*yb, 0, ob.data(), ob.size() * 4);
            require(std::memcmp(oa.data(), ob.data(), oa.size() * 4) == 0, name + ", " + std::to_string(rows) + (prompt ? " prompt rows" : " columns") + ": the repacked matrix's product has the raw rows' bits");
        }
        bool late = false;
        try {
            g.write(*a, 0, w.data(), 64);
        } catch (const std::logic_error&) {
            late = true;
        }
        g.sync();
        require(late == packed_rows, name + ": only a completed repack rejects a later write");
    }
    g.set_run_dtype(Dtype::f16, true);
}
// rms_norm_rows takes llmx_rms_norm_row64* from four rows a compute unit where it writes a twin, the held builds otherwise.
// Where a map lays the twin out it stops at 64 rows a unit up to 2560 values and at 16 above; a width off 32 values or rows apart write no twin, and a call without runs writes a flat one.
void norm_row64_choice(Backend& g) {
    const size_t u = std::max(1u, rocm_device(0).caps.compute_units), seed = 64, nout = 40;
    const std::vector<uint8_t> m = q8_matrix(seed, nout, 106);
    auto mb = g.adopt(m.data(), m.size()), x = g.alloc((64 * u + 1) * 4096 * 4), y = g.alloc((64 * u + 1) * 4096 * 4), w = g.alloc(8192 * 4), sx = g.alloc(64 * seed * 4), sy = g.alloc(64 * nout * 4);
    const WeightView wv{quant::GGML_TYPE_Q8_0, {mb.get(), 0}};
    struct Cell {
        size_t n, rows, stride;
        bool mapped, twin, row64;
    };
    const Cell cells[] = {
        {512, 4 * u - 1, 512, true, true, false},   {512, 4 * u, 512, true, true, true},         {2560, 64 * u, 2560, true, true, true},   {2560, 64 * u + 1, 2560, true, true, false},
        {2592, 16 * u, 2592, true, true, true},     {2592, 16 * u + 1, 2592, true, true, false}, {4096, 16 * u, 4096, true, true, true},   {4096, 16 * u + 1, 4096, true, true, false},
        {8192, 16 * u, 8192, true, true, true},     {8192, 16 * u + 1, 8192, true, true, false}, {8192, 4 * u - 1, 8192, false, true, false}, {8192, 4 * u, 8192, false, true, true},
        {2592, 16 * u + 1, 2592, false, true, true}, {4096, 64 * u + 1, 4096, false, true, true}, {508, 4 * u, 508, false, false, false},  {1020, 16 * u, 1020, false, false, false},
        {512, 4 * u, 1024, false, false, false},    {2048, 8 * u, 4096, false, false, false},    {8188, 4 * u, 8188, false, false, false}, {8192, 4 * u, 16384, false, false, false}};
    for (const Cell& c : cells)
        for (const Dtype dt : {Dtype::f16, Dtype::int8})
            for (const bool inplace : {false, true}) {
                const RowRun prompt[1] = {{64, 64}}, run[1] = {{c.rows, c.rows}};
                g.matmul(wv, {sx.get(), 0}, {sy.get(), 0}, seed, nout, 64, {prompt, 1}, dt);
                (void)ended_launches(g);   // the product's own uploads
                g.rms_norm_rows({y.get(), 0}, {inplace ? y.get() : x.get(), 0}, {w.get(), 0}, c.rows, c.n, c.stride, 1e-6f, c.mapped ? RowRuns{run, 1} : RowRuns{});
                const std::string want = std::string(c.row64 ? "llmx_rms_norm_row64" : c.n > 4096 ? "llmx_rms_norm_32" : "llmx_rms_norm_16") +
                                         (!c.twin ? "" : dt == Dtype::int8 ? "_twin8" : "_twin16") + (c.mapped ? "_major" : "");
                const std::map<std::string, size_t> l = gpu_take_launches(g);
                require(l.size() == 1 && l.begin()->first == want && l.begin()->second == 1,
                        std::to_string(c.rows) + " rows of " + std::to_string(c.n) + " values " + std::to_string(c.stride) + " apart" + (inplace ? ", in place" : "") + ": the norm launches " + want +
                            " once, not " + (l.empty() ? "nothing" : l.begin()->first));
            }
}
// rms_norm_rows of four rows a compute unit or more takes llmx_rms_norm_row64* where it writes a twin, one row under that the held builds: each row has the bits of the row normed alone, in place or not.
// Its twin, in both classes, for a prompt's run and for runs of both kernels, gives a product the bits of a product of a copy, and the product makes no twin of its own.
void norm_row64(Backend& g) {
    const size_t cross = 4 * size_t(std::max(1u, rocm_device(0).caps.compute_units)), n = 2304, nout = 40;
    const std::vector<uint8_t> m = q8_matrix(n, nout, 103);
    auto mb = g.adopt(m.data(), m.size());
    const WeightView wv{quant::GGML_TYPE_Q8_0, {mb.get(), 0}};
    for (const size_t rows : {cross - 1, cross, cross + 3}) {
        const std::string at = std::to_string(rows) + " rows of " + std::to_string(n) + " at a crossover of " + std::to_string(cross);
        const std::vector<float> x = row_classes::values(rows * n, 101), w = row_classes::values(n, 102);
        auto xb = g.adopt(x.data(), x.size() * 4), wb = g.adopt(w.data(), w.size() * 4), ob = g.alloc(rows * n * 4), cb = g.alloc(rows * n * 4);
        auto y = g.alloc(nout * rows * 4), yc = g.alloc(nout * rows * 4);
        gpu_take_launches(g);
        g.rms_norm_rows({ob.get(), 0}, {xb.get(), 0}, {wb.get(), 0}, rows, n, n, 1e-6f);
        const auto l = gpu_take_launches(g);
        size_t row64 = 0, twin = 0;
        for (const auto& [k, v] : l) row64 += k.rfind("llmx_rms_norm_row64", 0) == 0 ? v : 0, twin += k.find("_twin") != std::string::npos ? v : 0;
        // The last product before the call decides whether it writes a twin (product_core.hpp, twin_out).
        require((rows >= cross && twin == 1) == (row64 == 1), at + ": the 64-thread build runs from the crossover where the norm writes a twin");
        const std::vector<float> all = read(g, *ob, rows * n);
        bool alone = true;
        for (const size_t r : {size_t(0), size_t(1), rows / 2, rows - 1}) {
            g.rms_norm_rows({cb.get(), 0}, {xb.get(), r * n}, {wb.get(), 0}, 1, n, n, 1e-6f);
            alone = alone && std::memcmp(read(g, *cb, n).data(), all.data() + r * n, n * 4) == 0;
        }
        g.copy(*cb, 0, *xb, 0, rows * n * 4);
        g.rms_norm_rows({cb.get(), 0}, {cb.get(), 0}, {wb.get(), 0}, rows, n, n, 1e-6f);
        require(alone && std::memcmp(read(g, *cb, rows * n).data(), all.data(), rows * n * 4) == 0, at + ": each row has the bits of the row normed alone, in place too");
        const RowRun prompt[1] = {{rows, rows}}, mixed[3] = {{3, 1}, {rows - 3, rows - 6}, {rows, 1}};
        for (const Dtype dt : {Dtype::f16, Dtype::int8})
            for (const RowRuns runs : {RowRuns{prompt, 1}, RowRuns{mixed, 3}}) {
                bool ok = true;
                size_t twins = 0, row64 = 0;
                for (int pass = 0; pass < 2; ++pass) {
                    gpu_take_launches(g);
                    g.rms_norm_rows({ob.get(), 0}, {xb.get(), 0}, {wb.get(), 0}, rows, n, n, 1e-6f, runs);
                    g.matmul(wv, {ob.get(), 0}, {y.get(), 0}, n, nout, rows, runs, dt);
                    twins = row64 = 0;
                    for (const auto& [k, v] : gpu_take_launches(g)) twins += k.rfind("llmx_twin", 0) == 0 ? v : 0, row64 += k.rfind("llmx_rms_norm_row64", 0) == 0 ? v : 0;
                    g.copy(*cb, 0, *ob, 0, rows * n * 4);
                    g.matmul(wv, {cb.get(), 0}, {yc.get(), 0}, n, nout, rows, runs, dt);
                    ok = ok && same(read(g, *y, nout * rows), read(g, *yc, nout * rows));
                }
                const std::string what = at + (dt == Dtype::int8 ? ", 8-bit" : ", 16-bit") + (runs.n == 1 ? ", a prompt's run" : ", runs of both kernels");
                require(ok && twins == 0 && (row64 == 1) == (rows >= cross), what + ": a product of the norm's output reads its twin with the bits of a product of a copy");
            }
    }
    // group_rms_norm of two groups of 2304 in two slices (one row under four blocks a compute unit) and in one: four values a thread on 16 bytes and one a thread a float past them give the same bits.
    for (const size_t rows : {cross / 2 - 1, cross / 2}) {
        const size_t width = 2 * n, all = rows * width;
        const std::vector<uint8_t> m2 = q8_matrix(width, nout, 104);
        const std::vector<float> a = row_classes::values(all + 1, 105), w = row_classes::values(width + 1, 106);
        auto m2b = g.adopt(m2.data(), m2.size()), ab = g.adopt(a.data(), a.size() * 4), wb = g.adopt(w.data(), w.size() * 4), a0 = g.alloc(all * 4), w0 = g.alloc(width * 4);
        auto o0 = g.alloc(all * 4), o1 = g.alloc((all + 1) * 4), y0 = g.alloc(nout * rows * 4), y1 = g.alloc(nout * rows * 4);
        const WeightView w2{quant::GGML_TYPE_Q8_0, {m2b.get(), 0}};
        g.copy(*a0, 0, *ab, 4, all * 4);
        g.copy(*w0, 0, *wb, 4, width * 4);
        const RowRun prompt[1] = {{rows, rows}};
        for (const Dtype dt : {Dtype::f16, Dtype::int8}) {
            g.group_rms_norm({o0.get(), 0}, {a0.get(), 0}, {w0.get(), 0}, rows, 2, n, 1e-6f, {prompt, 1});
            g.matmul(w2, {o0.get(), 0}, {y0.get(), 0}, width, nout, rows, {prompt, 1}, dt);
            g.group_rms_norm({o1.get(), 1}, {ab.get(), 1}, {wb.get(), 1}, rows, 2, n, 1e-6f, {prompt, 1});
            g.matmul(w2, {o1.get(), 1}, {y1.get(), 0}, width, nout, rows, {prompt, 1}, dt);
            const std::string at = std::to_string(2 * rows) + " groups of " + std::to_string(n) + (dt == Dtype::int8 ? ", 8-bit" : ", 16-bit");
            require(same(read(g, *o0, all), read(g, *o1, all, 1)) && same(read(g, *y0, nout * rows), read(g, *y1, nout * rows)), at + ": group_rms_norm and its product have the bits of the one-value form");
        }
    }
}
// A ring convolution of one row whose input is its Q8_0 product runs in the product's store, one launch of llmx_q8_0_rows16_1_conv, with the bits of the product and then the conv, the ring's included.
// Two rows take the product and then llmx_conv_ring.
void conv_store_launches(Backend& g) {
    const size_t nin = 256, C = 128, K = 4, R = 5, off = 3;
    const std::vector<uint8_t> w = q8_matrix(nin, C, 61);
    const std::vector<float> taps = row_classes::values(C * K, 62), out0 = row_classes::values(2 * C, 63);
    auto wb = g.adopt(w.data(), w.size()), tb = g.adopt(taps.data(), taps.size() * 4);
    const WeightView wv{quant::GGML_TYPE_Q8_0, {wb.get(), 0}};
    for (size_t rows : {size_t(1), size_t(2)})
        for (bool acc : {true, false}) {
            std::unique_ptr<backend::StateStorage> st0 = g.state_alloc(1, 1, backend::StateShape{}, {off + R * C}), st1 = g.state_alloc(1, 1, backend::StateShape{}, {off + R * C});
            auto o0 = g.adopt(out0.data(), rows * C * 4), o1 = g.adopt(out0.data(), rows * C * 4), y0 = g.alloc(rows * C * 4), y1 = g.alloc(rows * C * 4);
            backend::DepthwiseConv d;
            d.w = {tb.get(), 0}, d.channels = C, d.taps = K, d.residual_from = backend::ConvResidual::input, d.divisor = std::sqrt(5.0f);
            d.history = backend::ConvHistory::ring, d.ring_offset = off, d.ring_rows = R, d.accumulate = acc;
            for (size_t len = 0; len < 7; len += rows) {
                const std::vector<float> x = row_classes::values(rows * nin, 70 + len);
                auto xb = g.adopt(x.data(), x.size() * 4);
                const backend::StateView v0{st0.get(), 0, 0, len, rows}, v1{st1.get(), 0, 0, len, rows};
                g.matmul(wv, {xb.get(), 0}, {y0.get(), 0}, nin, C, rows, {}, Dtype::f16);
                g.depthwise_conv({o0.get(), 0}, {y0.get(), 0}, d, 0, &v0, 1);
                gpu_take_launches(g);
                g.depthwise_conv({{{o1.get(), 0}, {y1.get(), 0}, d, {wv, {xb.get(), 0}, {y1.get(), 0}, nin, {}, Dtype::f16}}}, 0, &v1, 1);
                const std::map<std::string, size_t> l = gpu_take_launches(g);
                const std::string at = " (rows " + std::to_string(rows) + ", length " + std::to_string(len) + (acc ? ", added)" : ")");
                if (rows == 1) require(l.count("llmx_q8_0_rows16_1_conv") && l.at("llmx_q8_0_rows16_1_conv") == 1 && !l.count("llmx_conv_ring"), "a one-row conv of its product runs in the product's store" + at);
                else require(l.count("llmx_conv_ring") && !l.count("llmx_q8_0_rows16_1_conv"), "a two-row conv of its product takes the product and then llmx_conv_ring" + at);
                const std::vector<float> a = read(g, *o0, rows * C), b = read(g, *o1, rows * C), ya = read(g, *y0, rows * C), yb = read(g, *y1, rows * C);
                require(std::memcmp(a.data(), b.data(), rows * C * 4) == 0 && std::memcmp(ya.data(), yb.data(), rows * C * 4) == 0, "a conv in its product's store keeps the product's and the conv's bits" + at);
            }
        }
}
// A ring convolution of one row whose input is a MoE step's output (ConvProduct::step) runs in the store of the step's routed down and combine, one llmx_q8_0_routed16_walk3_add_conv launch.
// Its output, the step's and the ring's bits are the step's and then llmx_conv_ring's, plain and added, as the ring fills and wraps.
void step_conv_store(Backend& g) {
    if (rocm_device(used[0]).caps.subgroup_size != 64) {
        std::cout << "backend-rocm: step conv store skipped, waves of " << rocm_device(used[0]).caps.subgroup_size << " lanes\n";
        return;
    }
    const auto count = [&](const std::map<std::string, size_t>& m, const std::string& name) { return m.count(name) ? m.at(name) : size_t(0); };
    const size_t E = 16, nin = 2304, ff = 1536, k = 8, K = 4, R = 5, off = 3;
    const std::vector<uint8_t> gate = q8_matrix(nin, E * ff, 81), up = q8_matrix(nin, E * ff, 82), down = q8_matrix(ff, E * nin, 83);
    const std::vector<float> router = row_classes::values(E * nin, 84), bias = row_classes::values(E, 85), taps = row_classes::values(nin * K, 86), out0 = row_classes::values(nin, 87),
                             zero(nin, 0.0f);
    auto gb = g.adopt(gate.data(), gate.size()), ub = g.adopt(up.data(), up.size()), db = g.adopt(down.data(), down.size()), rb = g.adopt(router.data(), router.size() * 4),
         bb = g.adopt(bias.data(), bias.size() * 4), tb = g.adopt(taps.data(), taps.size() * 4), zb = g.adopt(zero.data(), zero.size() * 4);
    auto scores = g.alloc(E * 4), ids = g.alloc(k * 4), wts = g.alloc(k * 4), go = g.alloc(k * ff * 4), uo = g.alloc(k * ff * 4), act = g.alloc(k * ff * 4);
    std::vector<RowRun> scratch;
    const RowRun one[1] = {{1, 1}};
    const backend::MoeStep m{Projection{{quant::GGML_TYPE_F32, {rb.get(), 0}}, {scores.get(), 0}, E}, k, backend::RouteRule::sigmoid({bb.get(), 0}, 8.0f, true, 1e-20f), {ids.get(), 0},
                             {wts.get(), 0}, Projection{{quant::GGML_TYPE_Q8_0, {gb.get(), 0}}, {go.get(), 0}, ff}, Projection{{quant::GGML_TYPE_Q8_0, {ub.get(), 0}}, {uo.get(), 0}, ff},
                             {quant::GGML_TYPE_Q8_0, {db.get(), 0}}, {act.get(), 0}, nullptr, zb.get(), &scratch, {4.0f, backend::GluForm::softcap, 25.0f}};
    for (bool acc : {true, false}) {
        std::unique_ptr<backend::StateStorage> st0 = g.state_alloc(1, 1, backend::StateShape{}, {off + R * nin}), st1 = g.state_alloc(1, 1, backend::StateShape{}, {off + R * nin});
        auto o0 = g.adopt(out0.data(), nin * 4), o1 = g.adopt(out0.data(), nin * 4), y0 = g.alloc(nin * 4), y1 = g.alloc(nin * 4);
        backend::DepthwiseConv d;
        d.w = {tb.get(), 0}, d.channels = nin, d.taps = K, d.residual_from = backend::ConvResidual::input, d.divisor = std::sqrt(5.0f);
        d.history = backend::ConvHistory::ring, d.ring_offset = off, d.ring_rows = R, d.accumulate = acc;
        for (size_t len = 0; len < 7; ++len) {
            const std::vector<float> h = row_classes::values(nin, 90 + uint32_t(len));
            auto hb = g.adopt(h.data(), h.size() * 4);
            const backend::StateView v0{st0.get(), 0, 0, len, 1}, v1{st1.get(), 0, 0, len, 1};
            gpu_take_launches(g);
            g.moe_step(m, {hb.get(), 0}, {y0.get(), 0}, nin, 1, {one, 1}, Dtype::f16);
            g.depthwise_conv({o0.get(), 0}, {y0.get(), 0}, d, 0, &v0, 1);
            const std::map<std::string, size_t> apart = gpu_take_launches(g);
            backend::ConvProduct p;
            p.y = {y1.get(), 0}, p.nin = nin, p.runs = {one, 1}, p.step = &m, p.h = {hb.get(), 0};
            g.depthwise_conv({{{o1.get(), 0}, {y1.get(), 0}, d, p}}, 0, &v1, 1);
            const std::map<std::string, size_t> l = gpu_take_launches(g);
            const std::string at = " (length " + std::to_string(len) + (acc ? ", added)" : ")");
            require(count(apart, "llmx_q8_0_routed16_walk3_add") == 1 && count(apart, "llmx_conv_ring") == 1, "the step's routed down walks and its conv is llmx_conv_ring" + at);
            require(count(l, "llmx_q8_0_routed16_walk3_add_conv") == 1 && !count(l, "llmx_q8_0_routed16_walk3_add") && !count(l, "llmx_conv_ring"),
                    "a one-row conv of a step runs in the store of its routed down and combine" + at);
            const std::vector<float> a = read(g, *o0, nin), b = read(g, *o1, nin), ya = read(g, *y0, nin), yb = read(g, *y1, nin);
            require(std::memcmp(a.data(), b.data(), nin * 4) == 0 && std::memcmp(ya.data(), yb.data(), nin * 4) == 0, "a conv in its step's store keeps the step's and the conv's bits" + at);
        }
        const size_t n = st0->layer(0).size() / sizeof(float);
        std::vector<float> ra(n), rb2(n);
        g.read(st0->layer(0), 0, ra.data(), n * sizeof(float));
        g.read(st1->layer(0), 0, rb2.data(), n * sizeof(float));
        require(std::memcmp(ra.data(), rb2.data(), n * sizeof(float)) == 0, std::string("a conv in its step's store leaves the ring's bits") + (acc ? ", added" : ""));
    }
}
// Three normed tanh gate mixes whose outputs lie one after another, as Inkling-2's loop mixer gates its q, k and v planes: one held norm launch, and products of each plane build no twin.
// Each plane and each product have the bits of three separate mixes and their products, in 16-bit and 8-bit products, at one row and two.
void held_gate_mix_twin(Backend& g) {
    const auto count = [&](const std::map<std::string, size_t>& m, const std::string& name) { return m.count(name) ? m.at(name) : size_t(0); };
    const size_t E = 2304, nout = 40;
    const std::vector<uint8_t> w = q8_matrix(E, nout, 91);
    auto wb = g.adopt(w.data(), w.size());
    const WeightView wv{quant::GGML_TYPE_Q8_0, {wb.get(), 0}};
    for (const Dtype dt : {Dtype::f16, Dtype::int8})
        for (const size_t rows : {size_t(1), size_t(2)}) {
            const size_t packed = rows * E;
            const RowRun run[1] = {{rows, 1}};
            BufferPtr in[3][5];
            for (size_t i = 0; i < 3; ++i)
                for (size_t j = 0; j < 5; ++j) {
                    const std::vector<float> v = row_classes::values(j == 4 ? E : packed, uint32_t(100 + 10 * i + j));
                    in[i][j] = g.adopt(v.data(), v.size() * 4);
                }
            const auto item = [&](BufferPtr& out, size_t i) {
                return backend::GateMixItem{{out.get(), i * packed}, {in[i][0].get(), 0}, {in[i][1].get(), 0}, {in[i][2].get(), 0}, {in[i][3].get(), 0}, {in[i][4].get(), 0}};
            };
            BufferPtr a = g.alloc(3 * packed * 4), b = g.alloc(3 * packed * 4), ya[3] = {g.alloc(rows * nout * 4), g.alloc(rows * nout * 4), g.alloc(rows * nout * 4)},
                      yb[3] = {g.alloc(rows * nout * 4), g.alloc(rows * nout * 4), g.alloc(rows * nout * 4)};
            for (size_t i = 0; i < 3; ++i) g.tanh_gate_mix({item(a, i)}, rows, E, E, E, E, {run, 1}, 1e-6f);
            for (size_t i = 0; i < 3; ++i) g.matmul(wv, {a.get(), i * packed}, {ya[i].get(), 0}, E, nout, rows, {run, 1}, dt);
            gpu_take_launches(g);
            g.tanh_gate_mix({item(b, 0), item(b, 1), item(b, 2)}, rows, E, E, E, E, {run, 1}, 1e-6f);
            const std::map<std::string, size_t> mixed = gpu_take_launches(g);
            for (size_t i = 0; i < 3; ++i) g.matmul(wv, {b.get(), i * packed}, {yb[i].get(), 0}, E, nout, rows, {run, 1}, dt);
            const std::map<std::string, size_t> products = gpu_take_launches(g);
            const std::string at = std::string(" (") + (dt == Dtype::int8 ? "8-bit" : "16-bit") + ", " + std::to_string(rows) + " rows)";
            size_t total = 0;
            for (const auto& [name, n] : mixed) total += n;
            const std::string norm = dt == Dtype::int8 ? "llmx_tanh_norm_16_twin8" : "llmx_tanh_norm_16_twin16";
            require(total == 1 && count(mixed, norm) == 1, "three gate mixes one after another are one " + norm + " launch" + at);
            require(!count(products, "llmx_twin16") && !count(products, "llmx_twin8"), "products of each gated plane read the kept twin of all three" + at);
            bool same = std::memcmp(read(g, *a, 3 * packed).data(), read(g, *b, 3 * packed).data(), 3 * packed * 4) == 0;
            for (size_t i = 0; i < 3; ++i) same = same && std::memcmp(read(g, *ya[i], rows * nout).data(), read(g, *yb[i], rows * nout).data(), rows * nout * 4) == 0;
            require(same, "one launch of three gate mixes keeps each plane's and each product's bits" + at);
        }
}
// A one-row mix of three queries normed each against its own weight is one llmx_query_mix_norm launch, as Inkling-2 norms its q, k and v planes.
// The planes and each product have the bits of the mix, three rms_norm_rows and each product's own matmul, in 16-bit and 8-bit products; seven items take the mix and the norms apart.
void query_mix_norm_planes(Backend& g) {
    const auto count = [&](const std::map<std::string, size_t>& m, const std::string& name) { return m.count(name) ? m.at(name) : size_t(0); };
    const size_t E = 2304, rows3[5] = {3072, 24, 384, 1024, 1024}, plane_of[5] = {0, 0, 0, 1, 2};
    for (const Dtype dtype : {Dtype::f16, Dtype::int8})
        for (const size_t items : {size_t(1), size_t(6), size_t(7)}) {
            const std::string at = std::to_string(items) + " items, " + (dtype == Dtype::int8 ? "int8" : "f16");
            const std::vector<float> src = row_classes::values(items * E, uint32_t(500 + items)), qs = row_classes::values(3 * E, 510);
            auto sb = g.adopt(src.data(), src.size() * 4), qb = g.adopt(qs.data(), qs.size() * 4);
            BufferPtr nw[3], plane[2] = {g.alloc(3 * E * 4), g.alloc(3 * E * 4)};
            for (size_t i = 0; i < 3; ++i) {
                const std::vector<float> w = row_classes::values(E, uint32_t(520 + i));
                nw[i] = g.adopt(w.data(), w.size() * 4);
            }
            std::vector<BufferPtr> ws, ya, yb;
            for (size_t i = 0; i < 5; ++i) {
                const std::vector<uint8_t> w = q8_matrix(E, rows3[i], uint32_t(E + 43 * i + rows3[i]));
                ws.push_back(g.adopt(w.data(), w.size()));
                ya.push_back(g.alloc(rows3[i] * 4));
                yb.push_back(g.alloc(rows3[i] * 4));
            }
            const auto proj = [&](size_t i) {
                Projection p{{quant::GGML_TYPE_Q8_0, {ws[i].get(), 0}}, {ya[i].get(), 0}, rows3[i]};
                p.in = CSlice{plane[0].get(), plane_of[i] * E};
                return p;
            };
            backend::QueryMixRows m{{plane[0].get(), 0}, {sb.get(), 0}, {qb.get(), 0}, items, 3};
            for (size_t i = 0; i < 3; ++i) m.norm[i] = {nw[i].get(), 0};
            m.norm_eps = 1e-5f;
            // A product of the class first sets the level of the twin the mix writes.
            g.matmul({quant::GGML_TYPE_Q8_0, {ws[3].get(), 0}}, {plane[0].get(), 0}, {yb[3].get(), 0}, E, rows3[3], 1, {}, dtype);
            gpu_take_launches(g);
            g.query_mix({m}, 1, E, items * E, 1e-6f);
            const auto mixed = gpu_take_launches(g);
            g.matmul_group({proj(0), proj(1), proj(2), proj(3), proj(4)}, {plane[0].get(), 0}, E, 1, {}, dtype);
            const auto group = gpu_take_launches(g);
            g.query_mix({{{plane[1].get(), 0}, {sb.get(), 0}, {qb.get(), 0}, items, 3}}, 1, E, items * E, 1e-6f);
            for (size_t i = 0; i < 3; ++i) g.rms_norm_rows({plane[1].get(), i * E}, {plane[1].get(), i * E}, {nw[i].get(), 0}, 1, E, 3 * E, 1e-5f);
            for (size_t i = 0; i < 5; ++i) g.matmul({quant::GGML_TYPE_Q8_0, {ws[i].get(), 0}}, {plane[1].get(), plane_of[i] * E}, {yb[i].get(), 0}, E, rows3[i], 1, {}, dtype);
            gpu_take_launches(g);
            size_t total = 0, launched = 0;
            for (const auto& [name, times] : mixed) total += times;
            for (const auto& [name, times] : group) launched += times;
            const size_t lists = count(group, "llmx_q8_0_half8_1h2_list") + count(group, "llmx_q8_0_half8_1h3_list") + count(group, "llmx_q8_0_half8_1h4_list") + count(group, "llmx_q8_0_half8_1h5_list") + count(group, "llmx_q8_0_half8_1h6_list") + count(group, "llmx_q8_0_half8_1h7_list") + count(group, "llmx_q8_0_half8_1h8_list") + count(group, "llmx_q8_0_half8_1h9_list");
            if (items <= 6) require(total == 1 && count(mixed, "llmx_query_mix_norm") == 1, "a normed mix of three queries is one llmx_query_mix_norm launch, " + at);
            else require(count(mixed, "llmx_query_mix_norm") == 0 && total == 4, "seven items are the mix and three norms, " + at);
            if (items <= 6 && dtype == Dtype::int8) require(lists == 1 && launched == 1, "the five products of the three planes are one held list launch and no twin, " + at);
            else if (items <= 6) require(lists == 0, "a group of three inputs in f16 has no list build, " + at);
            require(same(read(g, *plane[0], 3 * E), read(g, *plane[1], 3 * E)), "the three planes are the mix's and the norms', " + at);
            for (size_t i = 0; i < 5; ++i) require(same(read(g, *ya[i], rows3[i]), read(g, *yb[i], rows3[i])), "product " + std::to_string(i) + " of the group is its own matmul's, " + at);
            // query_norm:0's twin under --kernels generic is the mix and a norm a query, with the same planes and products.
            const BufferPtr twin = g.alloc(3 * E * 4);
            std::vector<BufferPtr> yc;
            for (size_t i = 0; i < 5; ++i) yc.push_back(g.alloc(rows3[i] * 4));
            g.generic_kernels(true);
            g.matmul({quant::GGML_TYPE_Q8_0, {ws[3].get(), 0}}, {twin.get(), 0}, {yc[3].get(), 0}, E, rows3[3], 1, {}, dtype);
            gpu_take_launches(g);
            backend::QueryMixRows m2 = m;
            m2.out = {twin.get(), 0};
            g.query_mix({m2}, 1, E, items * E, 1e-6f);
            const auto chain = gpu_take_launches(g);
            for (size_t i = 0; i < 5; ++i) g.matmul({quant::GGML_TYPE_Q8_0, {ws[i].get(), 0}}, {twin.get(), plane_of[i] * E}, {yc[i].get(), 0}, E, rows3[i], 1, {}, dtype);
            gpu_take_launches(g);
            g.generic_kernels(false);
            require(!count(chain, "llmx_query_mix_norm"), "under --kernels generic a normed mix runs the mix and the norms apart, " + at);
            require(same(read(g, *plane[0], 3 * E), read(g, *twin, 3 * E)), "under --kernels generic the three planes keep their bits, " + at);
            for (size_t i = 0; i < 5; ++i) require(same(read(g, *ya[i], rows3[i]), read(g, *yc[i], rows3[i])), "under --kernels generic product " + std::to_string(i) + " keeps its bits, " + at);
        }
}
// Message-gate items with their down steps at one row, as Inkling-2's loop controllers run them: one llmx_normed_gate_mix launch in place of the down, product and mix launches.
// Each out, low row and product of a normed out have the bits of group_rms_norm, the gate products and tanh_gate_mix apart, for one item mixed in place and three normed items, in 16-bit and 8-bit products.
void normed_gate_mix_steps(Backend& g) {
    if (rocm_device(used[0]).caps.subgroup_size != 64) {
        std::cout << "backend-rocm: normed gate mix skipped, waves of " << rocm_device(used[0]).caps.subgroup_size << " lanes\n";
        return;
    }
    const auto count = [&](const std::map<std::string, size_t>& m, const std::string& name) { return m.count(name) ? m.at(name) : size_t(0); };
    const size_t R = 64, nout = 40;
    // Each width has its own body, and one item launches 32 blocks an item where three launch 16 (kernels/f32.gpu).
    for (const size_t E : {size_t(256), size_t(1280), size_t(2304)}) {
        const std::vector<uint8_t> w = q8_matrix(E, nout, 91);
        auto wb = g.adopt(w.data(), w.size());
        const WeightView wv{quant::GGML_TYPE_Q8_0, {wb.get(), 0}};
        const auto adopt = [&](size_t n, uint32_t seed, float scale) {
            std::vector<float> v = row_classes::values(n, seed);
            for (float& x : v) x *= scale;
            return g.adopt(v.data(), v.size() * 4);
        };
        const std::vector<float> one(2 * E, 1.0f);
        auto ones = g.adopt(one.data(), one.size() * 4), scratch = g.alloc(2 * E * 4);
        const RowRun run[1] = {{1, 1}};
        for (const Dtype dt : {Dtype::f16, Dtype::int8})
            for (const size_t n : {size_t(1), size_t(3)}) {
                const bool normed = n == 3;
                // Arm 0 runs the chain apart, arm 1 the call with its down steps, and arm 2 that call under --kernels generic.
                BufferPtr h[3][3], m[3], down[3], fw[3], gw[3], norm[3], low[3], fg[3], out[3], y[3][3];
                for (size_t k = 0; k < 3; ++k) low[k] = g.alloc(3 * R * 4), fg[k] = g.alloc(6 * E * 4), out[k] = g.alloc(3 * E * 4);
                for (size_t i = 0; i < n; ++i) {
                    for (size_t k = 0; k < 3; ++k) h[k][i] = adopt(E, uint32_t(300 + 10 * i), 1.0f), y[k][i] = g.alloc(nout * 4);
                    m[i] = adopt(E, uint32_t(301 + 10 * i), 1.0f);
                    down[i] = adopt(2 * E * R, uint32_t(302 + 10 * i), 0.01f), fw[i] = adopt(E * R, uint32_t(303 + 10 * i), 0.1f), gw[i] = adopt(E * R, uint32_t(304 + 10 * i), 0.1f);
                    norm[i] = adopt(E, uint32_t(305 + 10 * i), 1.0f);
                }
                const auto item = [&](size_t k, size_t i) {
                    const Slice o = normed ? Slice{out[k].get(), i * E} : Slice{h[k][i].get(), 0};
                    const CSlice hs = normed ? CSlice{h[k][i].get(), 0} : CSlice(o);
                    backend::GateMixItem it{o, hs, {m[i].get(), 0}, {fg[k].get(), 2 * i * E}, {fg[k].get(), (2 * i + 1) * E}, normed ? CSlice{norm[i].get(), 0} : CSlice{}};
                    it.forget = Projection{{quant::GGML_TYPE_F32, {fw[i].get(), 0}}, {fg[k].get(), 2 * i * E}, E}, it.forget.in = {low[k].get(), i * R};
                    it.gain = Projection{{quant::GGML_TYPE_F32, {gw[i].get(), 0}}, {fg[k].get(), (2 * i + 1) * E}, E}, it.gain.in = {low[k].get(), i * R};
                    it.rank = R, it.dtype = dt;
                    it.down = backend::NormRows{{scratch.get(), 0}, hs, {{m[i].get(), 0}, 1, E, E}, {{quant::GGML_TYPE_F32, {down[i].get(), 0}}, {low[k].get(), i * R}, R, dt}};
                    it.down_w = {ones.get(), 0};
                    return it;
                };
                const backend::GateMixItem a[3] = {item(0, 0), item(0, n > 1 ? 1 : 0), item(0, n > 2 ? 2 : 0)}, b[3] = {item(1, 0), item(1, n > 1 ? 1 : 0), item(1, n > 2 ? 2 : 0)},
                                           c[3] = {item(2, 0), item(2, n > 1 ? 1 : 0), item(2, n > 2 ? 2 : 0)};
                // Apart: the downs as one grouped norm, then the mix of items without them.
                backend::GateMixItem plain[3] = {a[0], a[1], a[2]};
                for (backend::GateMixItem& it : plain) it.down = {}, it.down_w = {};
                if (normed) {
                    const backend::NormRows downs[3] = {a[0].down, a[1].down, a[2].down};
                    g.group_rms_norm(downs, 3, {ones.get(), 0}, 1, 2, E, 1e-6f, {run, 1});
                    g.tanh_gate_mix({plain[0], plain[1], plain[2]}, 1, E, E, E, E, {run, 1}, 1e-6f);
                } else {
                    g.group_rms_norm(&a[0].down, 1, {ones.get(), 0}, 1, 2, E, 1e-6f, {run, 1});
                    g.tanh_gate_mix({plain[0]}, 1, E, E, E, E, {run, 1}, 1e-6f);
                }
                for (size_t i = 0; normed && i < n; ++i) g.matmul(wv, {out[0].get(), i * E}, {y[0][i].get(), 0}, E, nout, 1, {run, 1}, dt);
                gpu_take_launches(g);
                if (normed) g.tanh_gate_mix({b[0], b[1], b[2]}, 1, E, E, E, E, {run, 1}, 1e-6f);
                else g.tanh_gate_mix({b[0]}, 1, E, E, E, E, {run, 1}, 1e-6f);
                const std::map<std::string, size_t> mixed = gpu_take_launches(g);
                for (size_t i = 0; normed && i < n; ++i) g.matmul(wv, {out[1].get(), i * E}, {y[1][i].get(), 0}, E, nout, 1, {run, 1}, dt);
                const std::map<std::string, size_t> products = gpu_take_launches(g);
                const std::string at = std::string(" (") + (dt == Dtype::int8 ? "8-bit" : "16-bit") + ", " + std::to_string(n) + " items of " + std::to_string(E) + ")";
                size_t total = 0;
                for (const auto& [name, c] : mixed) total += c;
                const std::string k = !normed ? "llmx_normed_gate_mix" : dt == Dtype::int8 ? "llmx_normed_gate_mix_twin8" : "llmx_normed_gate_mix_twin16";
                require(total == 1 && count(mixed, k) == 1, "gate mix items with down steps at one row are one " + k + " launch" + at);
                require(!count(products, "llmx_twin16") && !count(products, "llmx_twin8"), "products of the normed outs read the kept twin" + at);
                // gate_mix:0's twin under --kernels generic is the chain apart, with the same bits.
                g.generic_kernels(true);
                if (normed) g.tanh_gate_mix({c[0], c[1], c[2]}, 1, E, E, E, E, {run, 1}, 1e-6f);
                else g.tanh_gate_mix({c[0]}, 1, E, E, E, E, {run, 1}, 1e-6f);
                const std::map<std::string, size_t> chain = gpu_take_launches(g);
                for (size_t i = 0; normed && i < n; ++i) g.matmul(wv, {out[2].get(), i * E}, {y[2][i].get(), 0}, E, nout, 1, {run, 1}, dt);
                (void)gpu_take_launches(g);
                g.generic_kernels(false);
                require(!count(chain, "llmx_normed_gate_mix") && !count(chain, "llmx_normed_gate_mix_twin16") && !count(chain, "llmx_normed_gate_mix_twin8"),
                        "under --kernels generic gate mix items with down steps run the chain apart" + at);
                const auto same_as = [&](size_t k) {
                    bool same = std::memcmp(read(g, *low[0], n * R).data(), read(g, *low[k], n * R).data(), n * R * 4) == 0;
                    for (size_t i = 0; i < n; ++i) {
                        const Buffer& o0 = normed ? *out[0] : *h[0][i];
                        const Buffer& o1 = normed ? *out[k] : *h[k][i];
                        const size_t off = normed ? i * E : 0;
                        same = same && std::memcmp(read(g, o0, off + E).data() + off, read(g, o1, off + E).data() + off, E * 4) == 0;
                        if (normed) same = same && std::memcmp(read(g, *y[0][i], nout).data(), read(g, *y[k][i], nout).data(), nout * 4) == 0;
                    }
                    return same;
                };
                require(same_as(1), "one launch of a gate mix with its down steps keeps each low row's, out's and product's bits" + at);
                require(same_as(2), "under --kernels generic a gate mix with its down steps keeps each low row's, out's and product's bits" + at);
            }
        // A prompt's one-row tail is a prompt row: with wide F32 forget and gain it takes the launches its run takes in a wider call, with that row's bits, never the one-row launch.
        // Extents 2, 8 and 9 sit on both sides of the row builds' edge (DeviceProfile::prompt_rows_below), where mix_tile and the twins' layout switch.
        for (const Dtype dt : {Dtype::f16, Dtype::int8})
          for (const size_t ext : {size_t(2), size_t(8), size_t(9), size_t(64)}) {
            const RowRun pair[1] = {{2, ext}}, tail[1] = {{1, ext}};
            auto fw = adopt(E * R, 403, 0.1f), gw = adopt(E * R, 404, 0.1f), down = adopt(2 * E * R, 402, 0.01f), m = adopt(2 * E, 401, 1.0f), dst = g.alloc(4 * E * 4);
            BufferPtr h[2] = {adopt(2 * E, 400, 1.0f), adopt(2 * E, 400, 1.0f)}, low[2] = {g.alloc(2 * R * 4), g.alloc(2 * R * 4)}, fg[2] = {g.alloc(4 * E * 4), g.alloc(4 * E * 4)};
            const auto item = [&](size_t k, size_t row) {
                const Slice o{h[k].get(), row * E};
                backend::GateMixItem it{o, CSlice(o), {m.get(), row * E}, {fg[k].get(), 0}, {fg[k].get(), 2 * E}};
                it.forget = Projection{{quant::GGML_TYPE_F32, {fw.get(), 0}}, {fg[k].get(), 0}, E}, it.forget.in = {low[k].get(), 0};
                it.gain = Projection{{quant::GGML_TYPE_F32, {gw.get(), 0}}, {fg[k].get(), 2 * E}, E}, it.gain.in = {low[k].get(), 0};
                it.forget.weight.wide = it.gain.weight.wide = true;
                it.rank = R, it.dtype = dt;
                it.down = backend::NormRows{{dst.get(), 0}, CSlice(o), {{m.get(), row * E}, 1, E, E}, {{quant::GGML_TYPE_F32, {down.get(), 0}}, {low[k].get(), 0}, R, dt}};
                it.down_w = {ones.get(), 0};
                return it;
            };
            gpu_take_launches(g);
            g.tanh_gate_mix({item(0, 0)}, 2, E, E, E, E, {pair, 1}, 1e-6f);
            const std::map<std::string, size_t> wide = gpu_take_launches(g);
            g.tanh_gate_mix({item(1, 1)}, 1, E, E, E, E, {tail, 1}, 1e-6f);
            const std::map<std::string, size_t> l = gpu_take_launches(g);
            const std::string at = std::string(" (") + (dt == Dtype::int8 ? "8-bit" : "16-bit") + ", width " + std::to_string(E) + ", extent " + std::to_string(ext) + ")";
            require(!count(l, "llmx_normed_gate_mix") && count(l, "llmx_f32_tile_mix") == count(wide, "llmx_f32_tile_mix"),
                    "a prompt's one-row tail of a gate mix with down steps takes its run's launches, not the one-row launch" + at);
            require(std::memcmp(read(g, *h[1], 2 * E).data() + E, read(g, *h[0], 2 * E).data() + E, E * 4) == 0, "a prompt's one-row tail of a gate mix has its row's bits in a wider call" + at);
        }
    }
}
// moe_step's routed act on a 64-lane wave where gate and up take the walk build: one llmx_q8_0_routed16_walk5_glu or walk3_glu launch (llmx_q8_0_routed_half8_walk3_glu in the int8 class) in place of the products and silu_mul.
// Its act, the act's twin through the down that reads it, and the step's output have the bits of the products and silu_mul, for each GLU form, at 8 of 16 Q8_0 experts.
void step_walk_glu(Backend& g) {
    if (rocm_device(used[0]).caps.subgroup_size != 64) {
        std::cout << "backend-rocm: step walk glu skipped, waves of " << rocm_device(used[0]).caps.subgroup_size << " lanes\n";
        return;
    }
    const auto count = [&](const std::map<std::string, size_t>& m, const std::string& name) { return m.count(name) ? m.at(name) : size_t(0); };
    const size_t E = 16, ff = 1152, k = 8;
    const RowRun one[1] = {{1, 1}};
    using Case = std::tuple<size_t, const char*, Dtype>;
    for (const auto& [nin, walk, dtype] : {Case{2304, "walk5", Dtype::f16}, Case{1280, "walk3", Dtype::f16}, Case{2304, "walk5", Dtype::int8}, Case{1280, "walk3", Dtype::int8}}) {
        const bool int8 = dtype == Dtype::int8;
        const std::vector<uint8_t> gate = q8_matrix(nin, E * ff, 91), up = q8_matrix(nin, E * ff, 92), down = q8_matrix(ff, E * nin, 93);
        const std::vector<float> router = row_classes::values(E * nin, 94), bias = row_classes::values(E, 95), h = row_classes::values(nin, 96), zero(nin, 0.0f);
        auto gb = g.adopt(gate.data(), gate.size()), ub = g.adopt(up.data(), up.size()), db = g.adopt(down.data(), down.size()), rb = g.adopt(router.data(), router.size() * 4),
             bb = g.adopt(bias.data(), bias.size() * 4), hb = g.adopt(h.data(), h.size() * 4), zb = g.adopt(zero.data(), zero.size() * 4);
        auto scores = g.alloc(E * 4), ids = g.alloc(k * 4), wts = g.alloc(k * 4), go = g.alloc(k * ff * 4), uo = g.alloc(k * ff * 4);
        for (const backend::Glu glu : {backend::Glu{4.0f, backend::GluForm::softcap, 25.0f}, backend::Glu{7.0f, backend::GluForm::silu, 0.0f}, backend::Glu{0.0f, backend::GluForm::quick_gelu, 0.0f}}) {
            std::vector<RowRun> scratch;
            BufferPtr act[2] = {g.alloc(k * ff * 4), g.alloc(k * ff * 4)}, y[2] = {g.alloc(nin * 4), g.alloc(nin * 4)};
            const auto step = [&](int i) {
                return backend::MoeStep{Projection{{quant::GGML_TYPE_F32, {rb.get(), 0}}, {scores.get(), 0}, E}, k, backend::RouteRule::sigmoid({bb.get(), 0}, 8.0f, true, 1e-20f), {ids.get(), 0},
                                        {wts.get(), 0}, Projection{{quant::GGML_TYPE_Q8_0, {gb.get(), 0}}, {go.get(), 0}, ff}, Projection{{quant::GGML_TYPE_Q8_0, {ub.get(), 0}}, {uo.get(), 0}, ff},
                                        {quant::GGML_TYPE_Q8_0, {db.get(), 0}}, {act[i].get(), 0}, nullptr, zb.get(), &scratch, glu};
            };
            const backend::MoeStep m0 = step(0), m1 = step(1);
            const backend::Backend::Routing routing{m0.ids, m0.weights, k, E};
            gpu_take_launches(g);
            g.moe_router(m0, {hb.get(), 0}, nin, 1, {one, 1});
            g.Backend::moe_act(m0, {hb.get(), 0}, nin, 1, routing, {one, 1}, dtype);
            g.matmul_experts_add(m0.down, m0.act, {y[0].get(), 0}, ff, nin, 1, routing, {one, 1}, dtype, m0.zero);
            const std::map<std::string, size_t> base = gpu_take_launches(g);
            g.moe_step(m1, {hb.get(), 0}, {y[1].get(), 0}, nin, 1, {one, 1}, dtype);
            const std::map<std::string, size_t> l = gpu_take_launches(g);
            const std::string at = std::string(" (") + (int8 ? "int8" : walk) + ", GLU form " + std::to_string(int(glu.form)) + ")";
            const std::string name = int8 ? "llmx_q8_0_routed_half8_walk3" : std::string("llmx_q8_0_routed16_") + walk, silu = int8 ? "llmx_silu_mul_twin8" : "llmx_silu_mul_twin16";
            require((int8 || count(base, name) == 1) && count(base, silu) == 1, "the base's act takes its products and then silu_mul" + at);
            require(count(l, name + "_glu") == 1 && !count(l, silu), "the step's act is one walk launch with its GLU" + at);
            const std::vector<float> a = read(g, *act[0], k * ff), b = read(g, *act[1], k * ff), ya = read(g, *y[0], nin), yb = read(g, *y[1], nin);
            require(std::memcmp(a.data(), b.data(), k * ff * 4) == 0 && std::memcmp(ya.data(), yb.data(), nin * 4) == 0, "the walk's GLU keeps the act's and the step's bits" + at);
        }
    }
}
// glu_products of one row on a 64-lane wave where gate and up take the walk at eight rows a wave: one routed walk GLU launch over expert 0 in place of the products and silu_mul.
// At the widths where the walk takes four rows a wave the base runs; either way the act, its twin through the down that reads it, and the output keep the base's bits, for each GLU form.
void dense_walk_glu(Backend& g) {
    const auto& caps = rocm_device(used[0]).caps;
    if (caps.subgroup_size != 64) {
        std::cout << "backend-rocm: dense walk glu skipped, waves of " << caps.subgroup_size << " lanes\n";
        return;
    }
    const auto count = [&](const std::map<std::string, size_t>& m, const std::string& name) { return m.count(name) ? m.at(name) : size_t(0); };
    const size_t fill = size_t(gpu_profile(g).row_walk_waves_per_cu) * caps.compute_units;
    // The narrowest ff whose 2 ff rows walk at eight, and the widest below it, which walks at four.
    const size_t ff8 = (4 * fill + 31) / 32 * 32, ff4 = ff8 - 32;
    require(2 * ff4 / 8 < fill && 2 * ff4 / 4 >= fill, "the narrower feed-forward walks at four rows a wave");
    const RowRun one[1] = {{1, 1}};
    for (const auto& [nin, walk] : {std::pair<size_t, const char*>{2304, "walk5"}, {1280, "walk3"}})
        for (const size_t ff : {ff8, ff4}) {
            const std::vector<uint8_t> gate = q8_matrix(nin, ff, 81), up = q8_matrix(nin, ff, 82), down = q8_matrix(ff, nin, 83);
            const std::vector<float> h = row_classes::values(nin, 84);
            auto gb = g.adopt(gate.data(), gate.size()), ub = g.adopt(up.data(), up.size()), db = g.adopt(down.data(), down.size()), hb = g.adopt(h.data(), h.size() * 4);
            auto go = g.alloc(ff * 4), uo = g.alloc(ff * 4);
            for (const backend::Glu glu : {backend::Glu{4.0f, backend::GluForm::softcap, 25.0f}, backend::Glu{7.0f, backend::GluForm::silu, 0.0f}, backend::Glu{0.0f, backend::GluForm::quick_gelu, 0.0f}}) {
                BufferPtr act[2] = {g.alloc(ff * 4), g.alloc(ff * 4)}, y[2] = {g.alloc(nin * 4), g.alloc(nin * 4)};
                const Projection gp{{quant::GGML_TYPE_Q8_0, {gb.get(), 0}}, {go.get(), 0}, ff}, upp{{quant::GGML_TYPE_Q8_0, {ub.get(), 0}}, {uo.get(), 0}, ff};
                const backend::WeightView dw{quant::GGML_TYPE_Q8_0, {db.get(), 0}};
                gpu_take_launches(g);
                g.Backend::glu_products(gp, upp, {act[0].get(), 0}, glu, {hb.get(), 0}, nin, 1, {one, 1}, Dtype::f16);
                g.matmul(dw, {act[0].get(), 0}, {y[0].get(), 0}, ff, nin, 1, {one, 1}, Dtype::f16);
                gpu_take_launches(g);
                g.glu_products(gp, upp, {act[1].get(), 0}, glu, {hb.get(), 0}, nin, 1, {one, 1}, Dtype::f16);
                const std::map<std::string, size_t> l = gpu_take_launches(g);
                g.matmul(dw, {act[1].get(), 0}, {y[1].get(), 0}, ff, nin, 1, {one, 1}, Dtype::f16);
                const std::string at = std::string(" (") + walk + ", ff " + std::to_string(ff) + ", GLU form " + std::to_string(int(glu.form)) + ")", name = std::string("llmx_q8_0_routed16_") + walk + "_glu";
                if (ff == ff8) require(count(l, name) == 1 && !count(l, "llmx_silu_mul_twin16") && !count(l, std::string("llmx_q8_0_rows16_1_") + walk + "_pair"), "the act is one walk launch with its GLU" + at);
                else require(!count(l, name) && count(l, "llmx_silu_mul_twin16") == 1, "a walk at four rows a wave leaves the act to the products and silu_mul" + at);
                const std::vector<float> a = read(g, *act[0], ff), b = read(g, *act[1], ff), ya = read(g, *y[0], nin), yb = read(g, *y[1], nin);
                require(std::memcmp(a.data(), b.data(), ff * 4) == 0 && std::memcmp(ya.data(), yb.data(), nin * 4) == 0, "the walk's GLU keeps the act's and the down's bits" + at);
            }
        }
}
// llmx_conv_ring stages several rows a view (a block 16 to kThreads channels) and keeps a thread a channel for one row; llmx_conv_ring_parts takes 128 rows or more not in place.
// nq rows against nq one-row calls, outputs and state bit for bit: 1-3 stretches, R below and above nq, short history, src != dst, two items and views, in place, strided add, SiLU, dynamic taps.
void conv_ring_paths(Backend& g) {
    const size_t C1 = 130, C2 = 300, heads = 2, slots = 3;
    size_t cases = 0;
    for (size_t T = 1; T <= 4; ++T)
        for (size_t nq : {size_t(2), size_t(3), size_t(5), size_t(16), size_t(17), size_t(127), size_t(128), size_t(129), size_t(255), size_t(256), size_t(257), size_t(258), size_t(260), size_t(512), size_t(513)})
            for (int v = 0; v < 3; ++v) {
                // v 0: one item, src = dst, SiLU, no history, R below nq; v 1: src != dst, two items (C2 dynamic), added at a stride, R above nq; v 2: two views, the second 3 rows, in place, one row of history.
                const size_t R = v == 1 ? nq + 3 : std::max<size_t>(T > 1 ? T - 1 : 1, 2), len = v == 0 ? 0 : v == 1 ? 5 : 1, n_items = v == 1 ? 2 : 1, n_views = v == 2 ? 2 : 1;
                const size_t nqs[2] = {nq, 3}, Cs[2] = {C1, C2}, stride = v == 1 ? C2 + 7 : C2, dyn_stride = heads * T + 3, off2 = 5 + R * C1 + 1;
                size_t rows = 0;
                for (size_t i = 0; i < n_views; ++i) rows += nqs[i];
                const std::vector<float> taps = row_classes::values(C2 * T, uint32_t(200 + T)), x = row_classes::values(rows * C2, uint32_t(300 + nq + v)),
                                         dyn = row_classes::values(rows * dyn_stride, uint32_t(400 + nq)), out0 = row_classes::values(2 * rows * stride, uint32_t(500 + v)),
                                         seed = row_classes::values(slots * (off2 + R * C2), uint32_t(600 + T));
                auto tb = g.adopt(taps.data(), taps.size() * 4), db = g.adopt(dyn.data(), dyn.size() * 4);
                std::unique_ptr<backend::StateStorage> st[2];
                decltype(g.alloc(4)) ob[2], xb[2];
                for (int a = 0; a < 2; ++a) {
                    st[a] = g.state_alloc(1, slots, backend::StateShape{}, {off2 + R * C2});
                    g.write(st[a]->layer(0), 0, seed.data(), std::min(seed.size() * 4, st[a]->layer(0).size()));
                    xb[a] = g.adopt(x.data(), x.size() * 4);
                    ob[a] = v == 2 ? nullptr : g.adopt(out0.data(), out0.size() * 4);
                }
                const auto conv = [&](size_t i, size_t row) {
                    backend::DepthwiseConv d;
                    d.w = {tb.get(), 0}, d.channels = Cs[i], d.taps = T, d.residual_from = backend::ConvResidual::input, d.divisor = i ? 3.0f : std::sqrt(5.0f);
                    d.history = backend::ConvHistory::ring, d.ring_offset = i ? off2 : 5, d.ring_rows = R, d.accumulate = v == 1, d.out_stride = v == 1 ? stride : 0;
                    if (v == 0) d.act = backend::ConvAct::silu;
                    if (i) d.dyn = {db.get(), row * dyn_stride}, d.dyn_heads = heads, d.dyn_stride = dyn_stride;
                    return d;
                };
                const size_t src = v == 1 ? 0 : 1, dst = 1;
                // Staged: every view's rows in one call.
                std::vector<backend::StateView> views;
                for (size_t i = 0; i < n_views; ++i) views.push_back({st[0].get(), i ? 2 : src, i ? 2 : dst, len, nqs[i]});
                // v 2 writes its input (out == x, rows C1 apart).
                const auto item = [&](int a, size_t i, size_t row) {
                    const backend::Slice o = v == 2 ? backend::Slice{xb[a].get(), row * C1} : backend::Slice{ob[a].get(), i * rows * stride + row * (v == 1 ? stride : Cs[i])};
                    return backend::ConvRows{o, {xb[a].get(), row * Cs[i]}, conv(i, row), {}};
                };
                gpu_take_launches(g);
                if (n_items == 2) g.depthwise_conv({item(0, 0, 0), item(0, 1, 0)}, 0, views.data(), n_views);
                else g.depthwise_conv({item(0, 0, 0)}, 0, views.data(), n_views);
                const std::map<std::string, size_t> l = gpu_take_launches(g);
                const bool parts = v != 2 && nq >= 128;
                const std::string at = " (taps " + std::to_string(T) + ", rows " + std::to_string(nq) + ", ring " + std::to_string(R) + ", variant " + std::to_string(v) + ")";
                require(l.count(parts ? "llmx_conv_ring_parts" : "llmx_conv_ring") && !l.count(parts ? "llmx_conv_ring" : "llmx_conv_ring_parts"),
                        std::string(parts ? "a long view not in place runs in parts" : "a short or in-place call runs staged") + at);
                // A thread a channel: one row a call, in order.
                for (size_t i = 0, row = 0; i < n_views; row += nqs[i], ++i)
                    for (size_t b = 0; b < nqs[i]; ++b) {
                        const backend::StateView one{st[1].get(), i ? 2 : b ? dst : src, i ? 2 : dst, len + b, 1};
                        if (n_items == 2) g.depthwise_conv({item(1, 0, row + b), item(1, 1, row + b)}, 0, &one, 1);
                        else g.depthwise_conv({item(1, 0, row + b)}, 0, &one, 1);
                    }
                const std::vector<float> a = v == 2 ? read(g, *xb[0], x.size()) : read(g, *ob[0], out0.size()), b = v == 2 ? read(g, *xb[1], x.size()) : read(g, *ob[1], out0.size());
                require(std::memcmp(a.data(), b.data(), a.size() * 4) == 0, "a staged ring conv has the one-row calls' output bits" + at);
                const size_t n = st[0]->layer(0).size() / sizeof(float);
                std::vector<float> ra(n), rb(n);
                g.read(st[0]->layer(0), 0, ra.data(), n * sizeof(float));
                g.read(st[1]->layer(0), 0, rb.data(), n * sizeof(float));
                require(std::memcmp(ra.data(), rb.data(), n * sizeof(float)) == 0, "a staged ring conv leaves the one-row calls' ring bits" + at);
                ++cases;
            }
    std::cout << "backend-rocm: conv ring paths, " << cases << " cases\n";
}
void exact_rows(Backend& g) {
    const bool staged_bf16 = rocm_device(used[0]).arch.rfind("gfx906", 0) == 0 && rocm_device(used[0]).caps.subgroup_size == 64;
    twin_checks::exact_rows(g, gpu_profile(g), rocm_device(used[0]).caps.subgroup_size, {quant::GGML_TYPE_F32, quant::GGML_TYPE_Q8_0, quant::GGML_TYPE_Q4_K, quant::GGML_TYPE_Q5_K, quant::GGML_TYPE_Q6_K, quant::GGML_TYPE_Q4_0, quant::GGML_TYPE_Q4_1, quant::GGML_TYPE_Q5_0,
                               quant::GGML_TYPE_Q5_1, quant::GGML_TYPE_BF16, quant::GGML_TYPE_F16, quant::GGML_TYPE_IQ4_NL, quant::GGML_TYPE_MXFP4, quant::GGML_TYPE_NVFP4,
                               quant::GGML_TYPE_Q2_K, quant::GGML_TYPE_Q3_K, quant::GGML_TYPE_IQ4_XS,
                              quant::GGML_TYPE_IQ2_XXS, quant::GGML_TYPE_IQ2_XS, quant::GGML_TYPE_IQ2_S, quant::GGML_TYPE_IQ3_XXS, quant::GGML_TYPE_IQ3_S,
                              quant::GGML_TYPE_IQ1_S, quant::GGML_TYPE_IQ1_M, quant::GGML_TYPE_TQ1_0, quant::GGML_TYPE_TQ2_0, quant::GGML_TYPE_Q1_0, quant::GGML_TYPE_Q2_0},
                            gpu_take_launches, require, staged_bf16);
}
// Check staged F32 and BF16 rows against one-row products on gfx906, with and without addition.
// Cover aligned 2048-wide vectors and the wider scalar tiles.
void staged_rows_bits(Backend& g) {
    const bool built = rocm_device(used[0]).arch.rfind("gfx906", 0) == 0 && rocm_device(used[0]).caps.subgroup_size == 64;
    const DeviceProfile& profile = gpu_profile(g);
    const size_t nin = 2048, most = 2048;
    struct Shape { uint32_t type; size_t nout; };
    const Shape shapes[] = {{quant::GGML_TYPE_F32, 16}, {quant::GGML_TYPE_F32, 129}, {quant::GGML_TYPE_F32, 256}, {quant::GGML_TYPE_F32, 512}, {quant::GGML_TYPE_BF16, 512}, {quant::GGML_TYPE_BF16, 128}, {quant::GGML_TYPE_BF16, 250}, {quant::GGML_TYPE_BF16, 1}, {quant::GGML_TYPE_BF16, 11}};
    const std::vector<float> x = row_classes::values(nin * most, 91);
    auto xb = g.adopt(x.data(), x.size() * 4);
    size_t cases = 0, launches = 0;
    for (const Shape& sh : shapes) {
        size_t took = 0;
        const bool f32 = sh.type == quant::GGML_TYPE_F32;
        const std::string tname = f32 ? "f32" : "bf16", at = tname + " 2048->" + std::to_string(sh.nout);
        const std::vector<float> v = row_classes::values(nin * sh.nout, uint32_t(92 + sh.nout));
        std::vector<uint8_t> w(nin * sh.nout * (f32 ? 4 : 2));
        if (f32) std::memcpy(w.data(), v.data(), w.size());
        else
            for (size_t i = 0; i < v.size(); ++i) {
                uint32_t u;
                std::memcpy(&u, &v[i], 4);
                const uint16_t h = uint16_t(u >> 16);
                std::memcpy(w.data() + 2 * i, &h, 2);
            }
        auto wb = g.adopt(w.data(), w.size());
        const WeightView weight{sh.type, {wb.get(), 0}};
        // Each row's one-row product, a wave an output (exact_wave), the bits every row build keeps.
        auto rb = g.alloc(sh.nout * most * 4);
        for (size_t r = 0; r < most; ++r) g.matmul(weight, {xb.get(), r * nin}, {rb.get(), r * sh.nout}, nin, sh.nout, 1, {}, Dtype::f32);
        const std::vector<float> ref = read(g, *rb, sh.nout * most), y0 = row_classes::values(sh.nout * most, uint32_t(93 + sh.nout));
        auto yb = g.alloc(sh.nout * most * 4);
        const auto check = [&](size_t n, int add, const std::string& what) {
            const std::vector<float> got = read(g, *yb, sh.nout * n);
            std::vector<float> want(ref.begin(), ref.begin() + sh.nout * n);
            if (add)
                for (size_t i = 0; i < want.size(); ++i) want[i] = y0[i] + ref[i];
            require(std::memcmp(got.data(), want.data(), want.size() * 4) == 0, what + " is its one-row products' bits");
            ++cases;
        };
        const std::string staged = "llmx_matmul_rows_staged_" + tname, rows = "llmx_matmul_rows_" + tname;
        const auto want_staged = [&](size_t n) { return built && (!f32 || staged_box(n, nin, sh.nout)); };
        require(twin_checks::plan_edges(row_of, row_at, require) > 0, "the plan's fast paths hold their boxes to the edge (twin_checks.hpp, fast_paths)");
        std::vector<size_t> ns = {1, 12, 13, 63, 64, 159, 160, 192, 193, 255, 256, 512, 1021, 2048};
        if (sh.nout == 129) { ns.push_back(23); ns.push_back(24); ns.push_back(508); ns.push_back(509); }
        size_t took_exact = 0;
        for (size_t n : ns)
            for (int add = 0; add < 2; ++add) {
                const std::string what = "a " + at + " exact product over " + std::to_string(n) + " rows" + (add ? ", added," : "");
                g.write(*yb, 0, y0.data(), y0.size() * 4);
                gpu_take_launches(g);
                if (add) g.matmul_add(weight, {xb.get(), 0}, {yb.get(), 0}, nin, sh.nout, n, {}, Dtype::f32);
                else g.matmul(weight, {xb.get(), 0}, {yb.get(), 0}, nin, sh.nout, n, {}, Dtype::f32);
                const auto l = gpu_take_launches(g);
                const bool blocked = n > 1 && !profile.exact_on_columns(n), ws = want_staged(n);
                require(l.count(staged) == size_t(blocked && ws) && l.count(rows) == size_t(blocked && !ws), what + " takes " + (blocked && ws ? staged : rows));
                took += l.count(staged);
                took_exact += l.count(rows);
                check(n, add, what);
            }
        if (built && f32) require(took_exact > 0, "a " + at + " product outside kStagedRows takes " + rows);
        // A ragged buffer ending right at the last row checks both sides of each F32 switch edge with no trailing padding.
        if (f32 && sh.nout == 129)
            for (size_t n : {size_t(23), size_t(24), size_t(508), size_t(509)}) {
                auto xt = g.adopt(x.data(), nin * n * 4), yt = g.alloc(sh.nout * n * 4);
                g.write(*yt, 0, y0.data(), sh.nout * n * 4);
                gpu_take_launches(g);
                g.matmul_add(weight, {xt.get(), 0}, {yt.get(), 0}, nin, sh.nout, n, {}, Dtype::f32);
                const auto l = gpu_take_launches(g);
                const bool ws = want_staged(n);
                const std::string what = "a tight " + at + " added product over " + std::to_string(n) + " rows";
                require(l.count(staged) == size_t(ws) && l.count(rows) == size_t(!ws), what + " takes " + (ws ? staged : rows));
                const std::vector<float> got = read(g, *yt, sh.nout * n);
                std::vector<float> want(sh.nout * n);
                for (size_t i = 0; i < want.size(); ++i) want[i] = y0[i] + ref[i];
                require(std::memcmp(got.data(), want.data(), want.size() * 4) == 0, what + " is its one-row products' bits");
                ++cases;
            }
        // A prompt's run of generated rows past the column builds takes the row block from half_product too; one generated row is held to its bits alone.
        if (f32)
            for (size_t n : {size_t(1), size_t(7), size_t(64), size_t(1021)}) {
                WeightView wide = weight;
                wide.wide = true;
                const RowRun run[1] = {{n, 1}};
                const std::string what = "a " + at + " wide product's " + std::to_string(n) + " generated rows";
                gpu_take_launches(g);
                g.matmul(wide, {xb.get(), 0}, {yb.get(), 0}, nin, sh.nout, n, {run, 1}, Dtype::f16);
                const auto l = gpu_take_launches(g);
                const bool ws = want_staged(n);
                if (n > 1) require(l.count(ws ? staged : rows) == 1, what + " take " + (ws ? staged : rows));
                took += l.count(staged);
                check(n, 0, what);
            }
        require(!built || took > 0, "a " + at + " product takes " + staged);
        launches += took;
        // X one float off 16-byte alignment: F32 takes exact_rows; BF16's 12x8 scalar loader keeps staged_bf16 from 12 outputs on, both with the same bits.
        {
            const size_t n = f32 ? (sh.nout <= 16 ? 64 : 512) : 64;
            std::vector<float> xs(nin * n + 1, 0.0f);
            std::memcpy(xs.data() + 1, x.data(), nin * n * 4);
            auto xm = g.adopt(xs.data(), xs.size() * 4);
            gpu_take_launches(g);
            g.matmul(weight, {xm.get(), 1}, {yb.get(), 0}, nin, sh.nout, n, {}, Dtype::f32);
            const auto l = gpu_take_launches(g);
            const bool bf16_staged = !f32 && built && sh.nout >= 12;
            require(l.count(staged) == size_t(bf16_staged) && l.count(rows) == size_t(!bf16_staged),
                    "a " + at + " exact product on a misaligned X takes " + (bf16_staged ? staged : rows));
            check(n, 0, "a " + at + " exact product on a misaligned X");
        }
    }
    // Another width takes exact_rows.
    {
        const size_t w2 = 2304, nout = 256, n = 64;
        const std::vector<float> wv = row_classes::values(w2 * nout, 94), xv = row_classes::values(w2 * n, 95);
        auto wb = g.adopt(wv.data(), wv.size() * 4), xw = g.adopt(xv.data(), xv.size() * 4), yb = g.alloc(nout * n * 4);
        gpu_take_launches(g);
        g.matmul({quant::GGML_TYPE_F32, {wb.get(), 0}}, {xw.get(), 0}, {yb.get(), 0}, w2, nout, n, {}, Dtype::f32);
        const auto l = gpu_take_launches(g);
        require(!l.count("llmx_matmul_rows_staged_f32") && l.count("llmx_matmul_rows_f32") == 1, "an F32 exact product 2304 wide takes llmx_matmul_rows_f32");
    }
    // BF16 exact products of general width >= 256 (including non-multiples of 256 and non-multiples of 12 outputs) take llmx_matmul_rows_staged_bf16, and llmx_matmul_rows_bf16 under --kernels generic, both with one-row bits.
    for (const auto [w2, nout, n] : std::initializer_list<std::tuple<size_t, size_t, size_t>>{{256, 13, 17}, {300, 37, 19}, {2304, 250, 64}}) {
        const std::vector<float> wv = row_classes::values(w2 * nout, uint32_t(96 + w2)), xv = row_classes::values(w2 * n, uint32_t(97 + nout));
        std::vector<uint8_t> wb_raw(w2 * nout * 2);
        for (size_t i = 0; i < wv.size(); ++i) {
            uint32_t u;
            std::memcpy(&u, &wv[i], 4);
            const uint16_t h = uint16_t(u >> 16);
            std::memcpy(wb_raw.data() + 2 * i, &h, 2);
        }
        auto wb = g.adopt(wb_raw.data(), wb_raw.size()), xw = g.adopt(xv.data(), xv.size() * 4), yb = g.alloc(nout * n * 4), rb = g.alloc(nout * n * 4);
        const WeightView wt{quant::GGML_TYPE_BF16, {wb.get(), 0}};
        for (size_t r = 0; r < n; ++r) g.matmul(wt, {xw.get(), r * w2}, {rb.get(), r * nout}, w2, nout, 1, {}, Dtype::f32);
        const std::vector<float> want = read(g, *rb, nout * n);
        for (const bool generic : {false, true}) {
            g.generic_kernels(generic);
            gpu_take_launches(g);
            g.matmul(wt, {xw.get(), 0}, {yb.get(), 0}, w2, nout, n, {}, Dtype::f32);
            const auto l = gpu_take_launches(g);
            g.generic_kernels(false);
            const bool staged = built && !generic;
            const std::string what = "a BF16 exact product " + std::to_string(w2) + "x" + std::to_string(nout) + (generic ? " under the generic switch" : "");
            require(l.count("llmx_matmul_rows_staged_bf16") == size_t(staged) && l.count("llmx_matmul_rows_bf16") == size_t(!staged),
                    what + " takes " + (staged ? "llmx_matmul_rows_staged_bf16" : "llmx_matmul_rows_bf16"));
            const std::vector<float> got = read(g, *yb, nout * n);
            require(std::memcmp(got.data(), want.data(), want.size() * 4) == 0, what + " is its one-row products' bits");
            ++cases;
            launches += l.count("llmx_matmul_rows_staged_bf16");
        }
    }
    // Every count of rows in the last row block, with a last output block of one and of twelve, against the one-row products; rows past the call keep what they held.
    for (const size_t nout : {size_t(37), size_t(48)}) {
        constexpr size_t width = 2304, most = 65, room = 72;
        const std::vector<float> wv = row_classes::values(width * nout, uint32_t(102 + nout)), xv = row_classes::values(width * most, 103), initial = row_classes::values(nout * room, 104);
        std::vector<uint8_t> raw(wv.size() * 2);
        for (size_t i = 0; i < wv.size(); ++i) std::memcpy(raw.data() + 2 * i, reinterpret_cast<const char*>(&wv[i]) + 2, 2);
        auto wb = g.adopt(raw.data(), raw.size()), xb = g.adopt(xv.data(), xv.size() * 4), yb = g.alloc(nout * room * 4), rb = g.alloc(nout * most * 4);
        const WeightView wt{quant::GGML_TYPE_BF16, {wb.get(), 0}};
        for (size_t r = 0; r < most; ++r) g.matmul(wt, {xb.get(), r * width}, {rb.get(), r * nout}, width, nout, 1, {}, Dtype::f32);
        const std::vector<float> one = read(g, *rb, nout * most);
        for (size_t n = 1; n <= most; n == 17 ? n = 57 : ++n)
            for (const bool add : {false, true}) {
                std::vector<float> want = initial;
                for (size_t i = 0; i < nout * n; ++i) want[i] = add ? initial[i] + one[i] : one[i];
                g.write(*yb, 0, initial.data(), initial.size() * 4);
                gpu_take_launches(g);
                if (add) g.matmul_add(wt, {xb.get(), 0}, {yb.get(), 0}, width, nout, n, {}, Dtype::f32);
                else g.matmul(wt, {xb.get(), 0}, {yb.get(), 0}, width, nout, n, {}, Dtype::f32);
                const auto l = gpu_take_launches(g);
                const std::string what = "a BF16 exact product of " + std::to_string(n) + " rows by " + std::to_string(nout) + " outputs" + (add ? ", added" : "");
                require(l.count("llmx_matmul_rows_staged_bf16") == size_t(built && n > 1 && !profile.exact_on_columns(n)), what + " takes the expected kernel");
                const std::vector<float> got = read(g, *yb, want.size());
                require(std::memcmp(got.data(), want.data(), want.size() * 4) == 0, what + " is its one-row products' bits and leaves the rows past them");
                ++cases;
                launches += l.count("llmx_matmul_rows_staged_bf16");
            }
    }
    // The F32 scalar tile ends in eight live outputs. The counts from the first it takes leave 1 to 7 rows in the last block, and 128 fills it.
    {
        constexpr size_t width = 2560, outputs = 512, limit = 128;
        const auto weights = row_classes::values(width * outputs, 99), inputs = row_classes::values(width * limit, 100), initial = row_classes::values(outputs * limit, 101);
        auto wb = g.adopt(weights.data(), weights.size() * 4), input = g.adopt(inputs.data(), inputs.size() * 4), out = g.alloc(initial.size() * 4);
        const WeightView wt{quant::GGML_TYPE_F32, {wb.get(), 0}};
        for (size_t n = 64; n <= limit; n == 71 ? n = limit : ++n)
            for (bool add : {false, true}) {
                std::vector<float> want;
                for (bool generic : {true, false}) {
                    g.generic_kernels(generic);
                    g.write(*out, 0, initial.data(), initial.size() * 4);
                    gpu_take_launches(g);
                    if (add) g.matmul_add(wt, {input.get(), 0}, {out.get(), 0}, width, outputs, n, {}, Dtype::f32);
                    else g.matmul(wt, {input.get(), 0}, {out.get(), 0}, width, outputs, n, {}, Dtype::f32);
                    const auto l = gpu_take_launches(g);
                    const auto got = read(g, *out, initial.size());
                    const bool wide = built && !generic && n >= 65 && !profile.exact_on_columns(n);
                    require(l.count("llmx_matmul_rows_f32_12") == size_t(wide), "2560 x 512 F32 selects the expected tile");
                    if (generic) want = got;
                    else require(std::memcmp(want.data(), got.data(), got.size() * 4) == 0, "2560 x 512 F32 keeps the generic bits and tail");
                    launches += l.count("llmx_matmul_rows_f32_12");
                    ++cases;
                }
            }
    }
    std::cout << "backend-rocm: staged rows, " << cases << " cases, " << launches << " staged launches" << (built ? "" : " (no staged build)") << "\n";
}
// The integer types whose gfx12 matrix tiles share Q4_K's body.
const std::pair<uint32_t, std::string> kMatTypes[] = {{quant::GGML_TYPE_Q5_K, "q5_k"}, {quant::GGML_TYPE_Q6_K, "q6_k"}, {quant::GGML_TYPE_Q4_0, "q4_0"}, {quant::GGML_TYPE_Q4_1, "q4_1"}, {quant::GGML_TYPE_Q5_0, "q5_0"}, {quant::GGML_TYPE_Q5_1, "q5_1"}, {quant::GGML_TYPE_IQ4_NL, "iq4_nl"}, {quant::GGML_TYPE_Q3_K, "q3_k"}, {quant::GGML_TYPE_Q2_K, "q2_k"}, {quant::GGML_TYPE_IQ4_XS, "iq4_xs"}, {quant::GGML_TYPE_IQ2_XXS, "iq2_xxs"}, {quant::GGML_TYPE_IQ2_XS, "iq2_xs"}, {quant::GGML_TYPE_IQ3_S, "iq3_s"}, {quant::GGML_TYPE_IQ2_S, "iq2_s"}, {quant::GGML_TYPE_IQ3_XXS, "iq3_xxs"}, {quant::GGML_TYPE_IQ1_S, "iq1_s"}, {quant::GGML_TYPE_IQ1_M, "iq1_m"}, {quant::GGML_TYPE_Q1_0, "q1_0"}, {quant::GGML_TYPE_Q2_0, "q2_0"}, {quant::GGML_TYPE_NVFP4, "nvfp4"}, {quant::GGML_TYPE_MXFP4, "mxfp4"}};
// The prompt tile row that `kernel` serves, by the list plan_edges holds to the plan's table, so a row that moves is still the one asked.
std::string prompt_row(const std::string& kernel) {
    for (const twin_checks::FastPath& f : twin_checks::fast_paths())
        if (f.op == gpu_plan::Op::prompt_tile && kernel == f.kernels) return twin_checks::rule_id(f.op, f.rule);
    require(false, kernel + ": a row of the prompt tile's plan names the kernel");
    return {};
}
// The types whose 16-bit prompt calls take the matrix tile by default on this device, by the live rows of the plan; mat_tile holds its bits to the generic tile's.
std::set<uint32_t> matrix_prompts(Backend& g) {
    const std::vector<std::string> live = g.take_kernel_paths().live;
    std::set<uint32_t> types;
    const auto add = [&](uint32_t type, const std::string& name) {
        if (std::find(live.begin(), live.end(), prompt_row("llmx_" + name + "_tile16_mat")) != live.end()) types.insert(type);
    };
    add(quant::GGML_TYPE_Q4_K, "q4_k");
    for (const auto& [type, name] : kMatTypes) add(type, name);
    return types;
}
// At prompt_rows_below 2, so a prompt of 2 rows takes the tile it takes on devices without the crossover; prompt_crossover holds the rows below it.
void twin_types(Backend& g, Backend& c) {
    DeviceProfile& profile = gpu_profile(g);
    const size_t keep = profile.prompt_rows_below;
    profile.prompt_rows_below = 2;
    const std::set<uint32_t> mat = matrix_prompts(g);
    twin_checks::twin_types(g, c, {quant::GGML_TYPE_Q4_K, quant::GGML_TYPE_Q5_K, quant::GGML_TYPE_Q6_K, quant::GGML_TYPE_Q4_0, quant::GGML_TYPE_Q4_1, quant::GGML_TYPE_Q5_0, quant::GGML_TYPE_Q5_1, quant::GGML_TYPE_IQ4_NL,
                                   quant::GGML_TYPE_MXFP4, quant::GGML_TYPE_Q3_K, quant::GGML_TYPE_Q2_K, quant::GGML_TYPE_IQ4_XS, quant::GGML_TYPE_IQ2_XXS, quant::GGML_TYPE_IQ2_XS, quant::GGML_TYPE_IQ3_S,
                                   quant::GGML_TYPE_IQ2_S, quant::GGML_TYPE_IQ3_XXS, quant::GGML_TYPE_IQ1_S, quant::GGML_TYPE_IQ1_M,
                                   quant::GGML_TYPE_Q1_0, quant::GGML_TYPE_Q2_0},
                            {Dtype::f16, Dtype::int8}, rocm_device(used[0]).caps.subgroup_size, gpu_take_launches,
                            [&mat](uint32_t type, Dtype dt, size_t, size_t, size_t) { return std::string(dt == Dtype::f16 && mat.count(type) ? "_mat" : ""); }, require);
    profile.prompt_rows_below = keep;
}

// At prompt_rows_below 2, so its products of up to 5 rows reach the tile kernels the check requires to have run.
void nvfp4_scales(Backend& g, Backend& c) {
    DeviceProfile& profile = gpu_profile(g);
    const size_t keep = profile.prompt_rows_below;
    profile.prompt_rows_below = 2;
    twin_checks::nvfp4_scales(g, c, gpu_take_launches, matrix_prompts(g).count(quant::GGML_TYPE_NVFP4) ? "llmx_nvfp4_tile16_mat" : "llmx_nvfp4_tile16", require);
    profile.prompt_rows_below = keep;
}

// Exercise a partial group, a full group, the neighboring widths and a pair shaped like a single down projection.
void paired_q8_experts(Backend& g) {
    const bool gfx906 = rocm_device(used[0]).arch.rfind("gfx906", 0) == 0;
    struct Shape { size_t rows, nin, gate, up; };
    for (const auto [rows, nin, gate, up] : {Shape{2, 2048, 256, 256}, {3, 2048, 256, 256}, {4, 2048, 256, 256}, {5, 2048, 256, 256}, {9, 2048, 256, 256},
                                            {3, 2016, 256, 256}, {3, 2080, 256, 256}, {3, 2048, 255, 257}, {3, 256, 1024, 1024}}) {
        std::vector<uint32_t> ids;
        std::vector<RowRun> runs;
        for (size_t r = 0; r < rows; ++r) {
            ids.insert(ids.end(), {uint32_t(r % 4), uint32_t((r + 1) % 4)});
            runs.push_back({r + 1, 1});
        }
        const bool window = rows == 4;
        const size_t ag = gate + (window ? 3 : 0), bu = up + (window ? 5 : 0);
        const auto a = q8_matrix(nin, ag * 4, 811), b = q8_matrix(nin, bu * 4, 812);
        const auto input = row_classes::values(nin * rows, 813);
        const std::vector<float> weights(ids.size(), 0.5f);
        auto wa = g.adopt(a.data(), a.size()), wb = g.adopt(b.data(), b.size());
        auto x = g.adopt(input.data(), input.size() * sizeof(float)), id = g.adopt(ids.data(), ids.size() * sizeof(uint32_t)), wt = g.adopt(weights.data(), weights.size() * sizeof(float));
        const Backend::Routing routing{{id.get(), 0}, {wt.get(), 0}, 2, 4};
        const auto run = [&](bool generic, Dtype dtype) {
            g.generic_kernels(generic);
            auto ya = g.alloc(ids.size() * gate * sizeof(float)), yb = g.alloc(ids.size() * up * sizeof(float));
            Projection pa{{quant::GGML_TYPE_Q8_0, {wa.get(), 0}}, {ya.get(), 0}, gate}, pb{{quant::GGML_TYPE_Q8_0, {wb.get(), 0}}, {yb.get(), 0}, up};
            if (window) {
                pa.first = 1, pa.pitch = ag;
                pb.first = 2, pb.pitch = bu;
            }
            gpu_take_launches(g);
            (void)g.take_kernel_paths();
            g.matmul_experts({pa, pb}, {x.get(), 0}, nin, rows, routing, {runs.data(), rows}, dtype);
            const auto ran = gpu_take_launches(g);
            const auto record = g.take_kernel_paths();
            const auto& paths = record.launches;
            const bool eligible = !generic && gfx906 && dtype == Dtype::f16 && nin == 2048 && gate == 256 && up == 256;
            const bool pair = eligible && rows >= 3 && rows <= 4;
            require(ran.count("llmx_q8_0_routed16_pair") == size_t(pair), "Q8_0 paired gate and up dispatch");
            if (dtype == Dtype::int8) require(ran.count("llmx_q8_0_routed_half8_g2"), "int8 gate and up use the ordinary two-entry group");
            require(pair ? paths == std::map<std::string, size_t>{{"routed_rows:8 llmx_q8_0_routed16_pair", 1}} : paths.empty(), "Q8_0 paired rule");
            const bool fallback = eligible && !pair;
            require(fallback ? record.fallbacks == std::map<std::string, size_t>{{"pair_group", 1}} : record.fallbacks.empty(), "Q8_0 paired group fallback");
            auto values = read(g, *ya, ids.size() * gate);
            const auto other = read(g, *yb, ids.size() * up);
            values.insert(values.end(), other.begin(), other.end());
            return values;
        };
        const auto check = [&](Dtype dtype) {
            const auto reference = run(true, dtype);
            require(same(reference, run(false, dtype)), "Q8_0 paired gate and up match the ordinary launches");
        };
        check(Dtype::f16);
        if (rows == 3 && nin == 2048 && gate == 256 && up == 256) check(Dtype::int8);
    }
}

// Each expert reads its own input row. Only the 256 by 2048 projection takes the gfx906 kernel.
void short_q8_down(Backend& g) {
    const bool gfx906 = rocm_device(used[0]).arch.rfind("gfx906", 0) == 0;
    // Each run is short enough for the row kernel. Together they cross the grouping threshold and both width changes.
    for (size_t rows : {1u, 2u, 3u, 4u, 5u, 8u, 9u}) {
        std::vector<uint32_t> ids;
        std::vector<float> weights;
        std::vector<RowRun> runs;
        for (size_t r = 0; r < rows; ++r) {
            ids.insert(ids.end(), {2, 0, 3, 1});
            weights.insert(weights.end(), {0.5f, -0.25f, 0.125f, 0.375f});
            runs.push_back({r + 1, 1});
        }
        auto id = g.adopt(ids.data(), ids.size() * sizeof(uint32_t)), wt = g.adopt(weights.data(), weights.size() * sizeof(float));
        const Backend::Routing routing{{id.get(), 0}, {wt.get(), 0}, 4, 4};
        const std::string group = rows == 1 ? "" : rows <= 2 ? "_g2" : rows <= 4 ? "_g4" : "_g8";
        const std::string short_name = "llmx_q8_0_routed16_short" + group, base = "llmx_q8_0_routed16" + group;
        struct Shape { size_t nin, nout; };
        for (const auto [nin, nout] : {Shape{224, 2048}, {256, 2047}, {256, 2048}, {256, 2049}, {288, 2048}}) {
            const auto matrix = q8_matrix(nin, nout * 4, 731);
            const auto input = row_classes::values(nin * 4 * rows, 732);
            const std::vector<float> zero(nout);
            auto w = g.adopt(matrix.data(), matrix.size()), x = g.adopt(input.data(), input.size() * sizeof(float));
            auto z = g.adopt(zero.data(), nout * sizeof(float));
            const auto run = [&](bool generic, Dtype dtype) {
                g.generic_kernels(generic);
                auto y = g.alloc(rows * nout * sizeof(float));
                gpu_take_launches(g);
                (void)g.take_kernel_paths();
                g.matmul_experts_add({quant::GGML_TYPE_Q8_0, {w.get(), 0}}, {x.get(), 0}, {y.get(), 0}, nin, nout, rows, routing, {runs.data(), rows}, dtype, z.get());
                const auto ran = gpu_take_launches(g);
                const bool halves = !generic && gfx906 && dtype == Dtype::f16 && nin == 256 && nout == 2048;
                const auto record = g.take_kernel_paths();
                std::map<std::string, size_t> want;
                if (halves)
                    want["routed_rows:0 " + short_name] = 1;
                if (!generic && nout % 4 == 0)
                    want["moe_combine:0 llmx_moe_combine4"] = 1;
                require(record.fallbacks.empty(), "Q8_0 short product records no fallback");
                require(record.launches == want, "only the short Q8_0 down launch and the four-wide combine record their plan rows");
                const std::string ordinary = dtype == Dtype::int8 ? "llmx_q8_0_routed_half8" + group : base;
                require(ran.count(short_name) == size_t(halves) && ran.count(ordinary) == size_t(!halves),
                        "Q8_0 down dispatch at " + std::to_string(nin) + " by " + std::to_string(nout) + group);
                return read(g, *y, rows * nout);
            };
            const auto check = [&](Dtype dtype) {
                const auto reference = run(true, dtype);
                require(same(reference, run(false, dtype)), "Q8_0 down keeps the generic sum and output bits");
            };
            check(Dtype::f16);
            if (rows == 2 && nin == 256 && nout == 2048) check(Dtype::int8);
        }
    }
}

// Qwen4-35B-A3B has 256 experts. Exercise both sides of the grouping and width changes
// with empty experts, full groups, uneven tails and the sentinel for a discarded pick.
void skew_q8_down(Backend& g) {
    constexpr size_t nin = 256, nout = 2048, experts = 256;
    const bool gfx906 = rocm_device(used[0]).arch.rfind("gfx906", 0) == 0;
    auto matrix = q8_matrix(nin, nout, 1045);
    std::vector<uint8_t> all(experts * matrix.size());
    for (size_t e = 0; e < experts; ++e) {
        uint8_t* dst = all.data() + e * matrix.size();
        std::memcpy(dst, matrix.data(), matrix.size());
        for (size_t b = 0; b < matrix.size(); b += 34) dst[b + 2] = uint8_t(e);
    }
    // Unit scales and -128 weights in expert zero's first output give an exact integer check.
    for (size_t b = 0; b < nin / 32; ++b) {
        all[34 * b] = 0;
        all[34 * b + 1] = 0x3c;
        std::memset(all.data() + 34 * b + 2, 128, 32);
    }
    auto w = g.adopt(all.data(), all.size());
    const std::vector<float> zero(nout);
    auto z = g.adopt(zero.data(), zero.size() * sizeof(float));
    for (size_t entries : {319u, 320u, 321u, 512u, 513u, 1024u, 1025u, 2048u}) {
        const size_t picks = entries % 8 ? 1 : 8;
        const size_t rows = entries / picks;
        auto input = row_classes::values(entries * nin, 1151);
        std::vector<uint32_t> ids(entries);
        std::vector<float> weights(entries, 1.0f);
        uint32_t state = 23;
        for (size_t r = 0; r < rows; ++r) {
            state = state * 1664525u + 1013904223u;
            const size_t first = r % 3 == 0 ? 0 : (state >> 16) % (experts - 1);
            for (size_t j = 0; j < picks; ++j) {
                ids[r * picks + j] = uint32_t((first + j * 17) % (experts - 1));
                if (r < 3 && j > 0) ids[r * picks + j] = Backend::kNoExpert;
            }
        }
        ids[0] = ids[picks] = 0;
        ids[2 * picks] = Backend::kNoExpert;
        std::fill_n(input.begin(), nin, -32767.0f);
        std::fill_n(input.begin() + picks * nin, nin, 32767.0f);
        auto x = g.adopt(input.data(), input.size() * sizeof(float));
        auto id = g.adopt(ids.data(), ids.size() * sizeof(uint32_t)), wt = g.adopt(weights.data(), weights.size() * sizeof(float));
        const auto run = [&](size_t first, size_t count, bool generic) {
            g.generic_kernels(generic);
            std::vector<RowRun> runs;
            for (size_t r = 0; r < count; ++r) runs.push_back({r + 1, 1});
            const size_t begin = first * picks, total = count * picks;
            const Backend::Routing routing{{id.get(), begin}, {wt.get(), begin}, picks, experts};
            auto y = g.alloc(count * nout * sizeof(float));
            gpu_take_launches(g);
            g.matmul_experts_add({quant::GGML_TYPE_Q8_0, {w.get(), 0}}, {x.get(), begin * nin}, {y.get(), 0}, nin, nout, count,
                                 routing, {runs.data(), count}, Dtype::f16, z.get());
            const auto ran = gpu_take_launches(g);
            const std::string group = total < 320 ? "" : total <= 512 ? "_g2" : total <= 1024 ? "_g4" : "_g8";
            const std::string which = !generic && gfx906 ? "_short" : "";
            require(ran.count("llmx_q8_0_routed16" + which + group) == 1, "skew reader at " + std::to_string(total));
            return read(g, *y, count * nout);
        };
        const auto reference = run(0, rows, true);
        const auto joined = run(0, rows, false);
        require(same(reference, joined), "skewed Q8 down matches stock at " + std::to_string(entries));
        constexpr float product = 256.0f * 128.0f * 32767.0f;
        require(joined[0] == product && joined[nout] == -product && joined[2 * nout] == 0, "Q8 down extremes and missing expert");
        if (entries == 512) {
            auto left = run(0, 17, false);
            const auto right = run(17, rows - 17, false);
            left.insert(left.end(), right.begin(), right.end());
            require(same(left, joined), "two requests keep the bits of their separate Q8 down products");
        }
    }
}

// The fused step still runs at 52 and 63 rows. At 64 the base operations read the same packed weights.
void mixed_expert_layouts(Backend& g) {
    if (rocm_device(used[0]).arch.rfind("gfx906", 0) != 0) return;
    constexpr uint32_t q4 = quant::GGML_TYPE_Q4_K, q8 = quant::GGML_TYPE_Q8_0;
    g.set_run_dtype(Dtype::int8, true);
    for (size_t rows : {52u, 63u, 64u}) {
        const auto run = [&](bool generic) {
            g.generic_kernels(generic);
            (void)g.take_kernel_paths();
            (void)gpu_take_launches(g);
            auto out = plan_twins::step(g, q4, q8, q8, rows, 2560, 640, 10, 512, false, Dtype::int8, true, true);
            const auto paths = g.take_kernel_paths();
            auto calls = gpu_take_launches(g);
            if (generic) {
                require(paths.took.empty(), "the generic step takes no plan rows");
                for (const auto& k : calls)
                    require(k.first.find("llmx_q4pair_") != 0 && k.first.find("llmx_exp20_") != 0, "the generic step reads file weights");
            } else {
                require(calls["llmx_q4pair_pack"] == 2 && calls["llmx_exp20_pack"] == 1, "both gate stacks and the down stack pack once");
                require((rows <= 63 ? calls["llmx_q4pair_up"] : calls["llmx_q4pair_g2"] + calls["llmx_q4pair_g4"] + calls["llmx_q4pair_g8"]) && calls[rows <= 63 ? "llmx_exp20_down" : "llmx_exp20_g2"],
                        "both packed readers run across the step boundary");
            }
            return out;
        };
        const auto packed = run(false);
        const auto plain = run(true);
        require(!packed.empty() && packed.size() == plain.size() && !std::memcmp(packed.data(), plain.data(), plain.size() * sizeof(float)),
                "packed gate, up and down return the generic step's bits");
    }
    g.generic_kernels(false);
    g.set_run_dtype(Dtype::f16, true);
}

// Products into a fresh output, each written with y0 first and read back, 400 times on each arm: every call equals the arm's first, and the arms agree.
// On Windows HIP about 1 call in 300 read back y0, or W x on a zero output, until every kernel named its structs' allocations (docs/src/backends-gpu.md, Seen allocations).
void write_order(Backend& g) {
    struct Cell { size_t nout, nin, rows; bool add; };
    const Cell cells[] = {{512, 2048, 17, false}, {77, 256, 8, true}};
    const uint32_t type = quant::GGML_TYPE_Q4_K;
    constexpr int kCalls = 400;
    for (const Cell& s : cells) {
        const std::vector<uint8_t> w = typed_matrix(type, s.nin, s.nout, uint32_t(s.nin * 7 + s.nout));
        auto wb = g.adopt(w.data(), w.size());
        const std::vector<float> x = row_classes::values(s.nin * s.rows, uint32_t(s.rows + s.nin)), y0 = row_classes::values(s.nout * s.rows, uint32_t(s.rows * 3 + 1));
        auto xb = g.adopt(x.data(), x.size() * 4);
        const RowRun rr{s.rows, s.rows};
        const std::string cell = "order " + std::to_string(s.nout) + "x" + std::to_string(s.nin) + " rows " + std::to_string(s.rows) + (s.add ? " add" : "");
        std::vector<float> want[2];
        size_t bad[2] = {}, stale[2] = {};
        for (int it = 0; it < kCalls; ++it)
            for (int set : {0, 1}) {
                auto yb = g.alloc(s.nout * s.rows * 4);
                g.write(*yb, 0, y0.data(), y0.size() * 4);
                g.generic_kernels(!set);
                if (s.add) g.matmul_add({type, {wb.get(), 0}}, {xb.get(), 0}, {yb.get(), 0}, s.nin, s.nout, s.rows, {&rr, 1}, Dtype::f16);
                else g.matmul({type, {wb.get(), 0}}, {xb.get(), 0}, {yb.get(), 0}, s.nin, s.nout, s.rows, {&rr, 1}, Dtype::f16);
                g.generic_kernels(false);
                const std::vector<float> got = read(g, *yb, s.nout * s.rows);
                if (!it) {
                    want[set] = got;
                    continue;
                }
                if (std::memcmp(want[set].data(), got.data(), got.size() * 4) == 0) continue;
                ++bad[set];
                stale[set] += std::memcmp(y0.data(), got.data(), got.size() * 4) == 0;
            }
        require(std::memcmp(want[0].data(), want[1].data(), want[0].size() * 4) == 0, cell + ": the arms differ at the first call");
        for (int set : {0, 1})
            require(!bad[set], cell + (set ? " default" : " generic") + ": " + std::to_string(bad[set]) + " of " + std::to_string(kCalls - 1) + " calls differ from the first, " + std::to_string(stale[set]) + " of them the bytes written before the call");
    }
}

// By default a gfx12 device's Q4_K and Q8_0 16-bit prompt tiles run on the matrix unit (llmx_q4_k_tile16_mat, llmx_q8_0_tile16_mat) with the generic tile's bits, in the cells docs/TESTS.md lists.
// A device where a type's row, prompt_tile:6 or prompt_tile:8, is not live runs the generic tile in both arms; where it is live the row takes calls.
struct MatKind {
    uint32_t type;
    const char *row, *mat, *tile, *tall;
};
void mat_tile(Backend& g, const MatKind& kind) {
    g.generic_kernels(false);
    const std::vector<std::string> live = g.take_kernel_paths().live;
    const bool mat_live = std::find(live.begin(), live.end(), kind.row) != live.end();
    const uint32_t type = kind.type;
    const size_t qk = quant::storage_type(type)->block_size;
    const auto has = [](const std::map<std::string, size_t>& l, const char* k) { return l.count(k) && l.at(k) > 0; };
    const auto generic_tile = [&](const std::map<std::string, size_t>& l) { return has(l, kind.tile) || has(l, kind.tall); };
    size_t took = 0, split = 0;
    struct Shape {
        size_t nout, nin;
    };
    for (const Shape s : {Shape{8192, 2048}, Shape{4096, 2048}, Shape{2048, 4096}, Shape{512, 2048}, Shape{1024, 2304}, Shape{640, 5376}, Shape{1000, 2048}, Shape{77, 256}, Shape{4096, 5120}, Shape{1000, 2080}}) {
        if (s.nin % qk) continue;
        const std::vector<uint8_t> w = typed_matrix(type, s.nin, s.nout, uint32_t(s.nin * 7 + s.nout));
        auto wb = g.adopt(w.data(), w.size());
        for (size_t rows : {size_t(8), size_t(16), size_t(17), size_t(33), size_t(63), size_t(64), size_t(65), size_t(127), size_t(449), size_t(512), size_t(1025), size_t(2049)}) {
            if (rows > 1025 && s.nout * s.nin > 4096 * 2048) continue;
            const std::vector<float> x = row_classes::values(s.nin * rows, uint32_t(rows + s.nin)), y0 = row_classes::values(s.nout * rows, uint32_t(rows * 3 + 1));
            auto xb = g.adopt(x.data(), x.size() * 4), yb = g.alloc(s.nout * rows * 4);
            const RowRun rr{rows, rows};
            for (int add : {0, 1}) {
                const std::string cell = std::string(kind.mat) + " " + std::to_string(s.nout) + "x" + std::to_string(s.nin) + " rows " + std::to_string(rows) + " add " + std::to_string(add);
                size_t ruled = 0;
                const auto run = [&](bool set) {
                    g.write(*yb, 0, y0.data(), y0.size() * 4);
                    g.generic_kernels(!set);
                    gpu_take_launches(g), (void)g.take_kernel_paths();
                    if (add) g.matmul_add({type, {wb.get(), 0}}, {xb.get(), 0}, {yb.get(), 0}, s.nin, s.nout, rows, {&rr, 1}, Dtype::f16);
                    else g.matmul({type, {wb.get(), 0}}, {xb.get(), 0}, {yb.get(), 0}, s.nin, s.nout, rows, {&rr, 1}, Dtype::f16);
                    const std::map<std::string, size_t> l = gpu_take_launches(g);
                    const std::map<std::string, size_t> took_by = g.take_kernel_paths().took;
                    if (set && took_by.count(kind.row)) ruled += took_by.at(kind.row);
                    g.generic_kernels(false);
                    return std::make_pair(read(g, *yb, s.nout * rows), l);
                };
                const auto [base, gl] = run(false);
                const auto [got, tl] = run(true);
                require(!has(gl, kind.mat), cell + ": the generic set never runs the matrix tile");
                require(std::memcmp(base.data(), got.data(), base.size() * 4) == 0, cell + ": the matrix tile gives the generic tile's bits");
                if (mat_live && generic_tile(gl)) {
                    require(has(tl, kind.mat) && !generic_tile(tl), cell + ": the default takes the matrix tile in place of the generic tile");
                    took += ruled;
                    split += has(tl, "llmx_tile_reduce");
                } else require(!has(tl, kind.mat), cell + ": a call the generic tile does not run, or a device without the kernel, never runs the matrix tile");
                if (mat_live && s.nout == 640 && s.nin == 5376 && rows >= 449)
                    require(has(tl, kind.mat), cell + ": the 640 outputs, a band cut to 2 tiles, took the type's matrix tile");
            }
        }
    }
    // Three projections of one input in one call, the 35B-A3B's qkv widths with an odd one.
    {
        const size_t nin = 2048, nouts[3] = {8192, 512, 1000};
        const std::vector<uint8_t> w[3] = {typed_matrix(type, nin, nouts[0], 21), typed_matrix(type, nin, nouts[1], 22), typed_matrix(type, nin, nouts[2], 23)};
        const std::shared_ptr<Buffer> wb[3] = {g.adopt(w[0].data(), w[0].size()), g.adopt(w[1].data(), w[1].size()), g.adopt(w[2].data(), w[2].size())};
        for (size_t rows : {size_t(16), size_t(449), size_t(2048)}) {
            const std::vector<float> x = row_classes::values(nin * rows, uint32_t(rows + 5));
            auto xb = g.adopt(x.data(), x.size() * 4);
            const std::shared_ptr<Buffer> yb[3] = {g.alloc(nouts[0] * rows * 4), g.alloc(nouts[1] * rows * 4), g.alloc(nouts[2] * rows * 4)};
            const RowRun rr{rows, rows};
            const std::string cell = std::string(kind.mat) + " three projections rows " + std::to_string(rows);
            size_t ruled = 0;
            const auto run = [&](bool set) {
                g.generic_kernels(!set);
                gpu_take_launches(g), (void)g.take_kernel_paths();
                g.matmul_group({{{type, {wb[0].get(), 0}}, {yb[0].get(), 0}, nouts[0]}, {{type, {wb[1].get(), 0}}, {yb[1].get(), 0}, nouts[1]}, {{type, {wb[2].get(), 0}}, {yb[2].get(), 0}, nouts[2]}}, {xb.get(), 0}, nin, rows, {&rr, 1}, Dtype::f16);
                const std::map<std::string, size_t> l = gpu_take_launches(g);
                const std::map<std::string, size_t> took_by = g.take_kernel_paths().took;
                if (set && took_by.count(kind.row)) ruled += took_by.at(kind.row);
                g.generic_kernels(false);
                std::vector<float> all = read(g, *yb[0], nouts[0] * rows);
                for (int i : {1, 2}) {
                    const std::vector<float> y = read(g, *yb[i], nouts[i] * rows);
                    all.insert(all.end(), y.begin(), y.end());
                }
                return std::make_pair(all, l);
            };
            const auto [base, gl] = run(false);
            const auto [got, tl] = run(true);
            require(std::memcmp(base.data(), got.data(), base.size() * 4) == 0, cell + ": the matrix tile gives the generic tile's bits");
            if (mat_live && generic_tile(gl)) {
                require(has(tl, kind.mat) && !generic_tile(tl), cell + ": the default takes the matrix tile for a group");
                took += ruled;
                split += has(tl, "llmx_tile_reduce");
            }
        }
    }
    if (mat_live) require(took > 0 && split > 0, std::string("the matrix tile's row, ") + kind.row + ", took whole and split calls: " + std::to_string(took) + " calls, " + std::to_string(split) + " split");
    std::cout << "mat_tile " << kind.mat << ": " << took << " matrix-tile calls, " << split << " split\n";
}
void mat_tile(Backend& g) {
    g.generic_kernels(false);
    const std::vector<std::string> live = g.take_kernel_paths().live;
    const auto is_live = [&](const char* row) { return std::find(live.begin(), live.end(), row) != live.end(); };
    require(is_live("prompt_tile:6") == is_live("prompt_tile:8"), "a device whose matrix unit takes Q4_K's 16-bit prompt tile takes Q8_0's");
    mat_tile(g, {quant::GGML_TYPE_Q4_K, "prompt_tile:6", "llmx_q4_k_tile16_mat", "llmx_q4_k_tile16", "llmx_q4_k_tile16_tall"});
    mat_tile(g, {quant::GGML_TYPE_Q8_0, "prompt_tile:8", "llmx_q8_0_tile16_mat", "llmx_q8_0_tile16", "llmx_q8_0_tile16_tall"});
    for (const auto& [type, name] : kMatTypes) {
        const std::string tile = "llmx_" + name + "_tile16", mat = tile + "_mat", tall = tile + "_tall", row = prompt_row(mat);
        require(is_live(row.c_str()) == is_live("prompt_tile:6"), "a device whose matrix unit takes Q4_K's 16-bit prompt tile takes that of " + name);
        mat_tile(g, {type, row.c_str(), mat.c_str(), tile.c_str(), tall.c_str()});
    }
}

// By default a gfx12 device's routed groups of a prompt at 16-bit activations run on the matrix unit (llmx_q4_k_routed_tile16_mat and its like for a type) with the generic builds' bits, in the cells docs/TESTS.md lists.
// A device without the kernel runs the generic builds in both arms.
void routed_mat_tile(Backend& g, uint32_t type, const std::string& name) {
    const bool gfx12 = rocm_device(used[0]).arch.rfind("gfx12", 0) == 0;
    const std::string builds = "llmx_" + name + "_routed_", kernel = builds + "tile16_mat";
    const char* mat = kernel.c_str();
    const auto has = [](const std::map<std::string, size_t>& l, const char* k) { return l.count(k) && l.at(k) > 0; };
    const auto generic_build = [&](const std::map<std::string, size_t>& l) {
        for (const auto& [k, n] : l)
            if (n && k.rfind(builds, 0) == 0 && k != kernel) return true;
        return false;
    };
    // Entries an expert, on both sides of a wave's row groups (16, 32, 48), the tile's 64 rows and its second group; an expert of none is the last.
    const size_t counts[] = {1, 2, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 80, 129, 0};
    const size_t n_half = sizeof counts / sizeof *counts, n_expert = 2 * n_half;
    size_t rows = 0;
    for (size_t c : counts) rows += c;
    // A row's first pick walks the first half of the experts by their counts and its second the other half in another order, so no row picks an expert twice.
    std::vector<uint32_t> first;
    for (size_t e = 0; e < n_half; ++e) first.insert(first.end(), counts[e], uint32_t(e));
    size_t took = 0;
    struct Shape {
        size_t nin, ff, nproj, k;
    };
    std::vector<Shape> shapes = {{2048, 512, 2, 2}, {512, 2048, 1, 2}, {2304, 77, 2, 1}, {256, 1000, 1, 1}, {2048, 512, 3, 2}};
    // Q8_0's blocks are 32 values, so its rows may end in half of a two-block step.
    if (type == quant::GGML_TYPE_Q8_0) shapes.push_back({2080, 200, 2, 2});
    for (const Shape& sh : shapes) {
        const size_t nin = sh.nin, ff = sh.ff, k = sh.k, entries = rows * k;
        std::vector<uint32_t> idv(entries);
        for (size_t r = 0; r < rows; ++r) {
            idv[r * k] = first[(r * 37) % rows];
            if (k == 2) idv[r * k + 1] = uint32_t(n_half + first[rows - 1 - (r * 41) % rows]);
        }
        // Rows with no candidate leave their entries unwritten in both arms.
        idv[5 * k] = Backend::kNoExpert;
        const std::vector<uint8_t> w = typed_matrix(type, nin, n_expert * ff, uint32_t(nin + ff));
        const std::shared_ptr<Buffer> wb[3] = {g.adopt(w.data(), w.size()), g.adopt(w.data(), w.size()), g.adopt(w.data(), w.size())};
        const std::vector<float> x = row_classes::values((sh.nproj > 1 ? rows : entries) * nin, uint32_t(901 + nin)), wts = row_classes::values(entries, 902);
        const std::vector<float> y0 = row_classes::values((sh.nproj > 1 ? entries : rows) * ff, 903);
        auto xb = g.adopt(x.data(), x.size() * 4), ib = g.adopt(idv.data(), idv.size() * 4), tb = g.adopt(wts.data(), wts.size() * 4);
        const std::shared_ptr<Buffer> yb[3] = {g.alloc(y0.size() * 4), g.alloc(y0.size() * 4), g.alloc(y0.size() * 4)};
        const Backend::Routing routing{{ib.get(), 0}, {tb.get(), 0}, k, n_expert};
        const RowRun prompt[1] = {{rows, rows}};
        const std::string cell = name + " " + std::to_string(nin) + "x" + std::to_string(ff) + " x" + std::to_string(sh.nproj) + " k " + std::to_string(k);
        const auto run = [&](bool set) {
            for (const auto& y : yb) g.write(*y, 0, y0.data(), y0.size() * 4);
            g.generic_kernels(!set);
            gpu_take_launches(g);
            const Projection p[3] = {{{type, {wb[0].get(), 0}}, {yb[0].get(), 0}, ff}, {{type, {wb[1].get(), 0}}, {yb[1].get(), 0}, ff}, {{type, {wb[2].get(), 0}}, {yb[2].get(), 0}, ff}};
            if (sh.nproj == 3) g.matmul_experts({p[0], p[1], p[2]}, {xb.get(), 0}, nin, rows, routing, {prompt, 1}, Dtype::f16);
            else if (sh.nproj == 2) g.matmul_experts({p[0], p[1]}, {xb.get(), 0}, nin, rows, routing, {prompt, 1}, Dtype::f16);
            else g.matmul_experts_add(p[0].weight, {xb.get(), 0}, {yb[0].get(), 0}, nin, ff, rows, routing, {prompt, 1}, Dtype::f16);
            const std::map<std::string, size_t> l = gpu_take_launches(g);
            g.generic_kernels(false);
            std::vector<float> all;
            for (size_t i = 0; i < sh.nproj; ++i) {
                const std::vector<float> y = read(g, *yb[i], y0.size());
                all.insert(all.end(), y.begin(), y.end());
            }
            return std::make_pair(all, l);
        };
        const auto [base, gl] = run(false);
        const auto [got, tl] = run(true);
        require(!has(gl, mat), cell + ": the generic set never runs the routed matrix tile");
        require(generic_build(gl), cell + ": the generic set runs the routed builds");
        require(std::memcmp(base.data(), got.data(), base.size() * 4) == 0, cell + ": the routed matrix tile gives the generic builds' bits");
        if (gfx12) {
            require(has(tl, mat) && !generic_build(tl), cell + ": the default takes the routed matrix tile in place of every generic build");
            took += has(tl, mat);
        } else require(!has(tl, mat), cell + ": a device without the kernel never runs the routed matrix tile");
    }
    if (gfx12) require(took == shapes.size(), "the routed matrix tile of " + name + " ran in each cell: " + std::to_string(took) + " of " + std::to_string(shapes.size()));
    std::cout << "routed_mat_tile " << name << ": " << took << " routed matrix-tile calls\n";
}
void routed_mat_tile(Backend& g) {
    routed_mat_tile(g, quant::GGML_TYPE_Q4_K, "q4_k");
    routed_mat_tile(g, quant::GGML_TYPE_Q8_0, "q8_0");
    for (const auto& [type, name] : kMatTypes) routed_mat_tile(g, type, name);
}

// By default the gfx906 set's Q4_K tile gives the generic 8-bit tile's bits over a model's shapes, both adds and the tall build's calls, on both sides of hand_tile's edges.
// Fewer than 16 rows, a split call, a group or a shape hand_tile does not name runs the generic tile by default; every other 64-output or tall call takes the gfx906 tile.
void set_tile(Backend& g) {
    const bool have_set = has_gfx906_set();
    const uint32_t type = quant::GGML_TYPE_Q4_K;
    size_t took = 0, routed = 0, ruled = 0;
    struct Shape {
        size_t nout, nin;
    };
    // The 35B-A3B's dense projections, odd widths of 9 and 21 superblocks, 1000 outputs, a part of the last 64-output tile, and 4096 x 5120, a wide input the set's tile takes up to 1024 rows.
    for (const Shape s : {Shape{8192, 2048}, Shape{4096, 2048}, Shape{2048, 4096}, Shape{512, 2048}, Shape{1024, 2304}, Shape{640, 5376}, Shape{1000, 2048}, Shape{4096, 5120}}) {
        const std::vector<uint8_t> w = typed_matrix(type, s.nin, s.nout, uint32_t(s.nin * 7 + s.nout));
        auto wb = g.adopt(w.data(), w.size());
        for (size_t rows : {size_t(8), size_t(16), size_t(17), size_t(63), size_t(64), size_t(127), size_t(128), size_t(449), size_t(512), size_t(1023), size_t(1024), size_t(1025), size_t(2049)}) {
            if (rows > 1025 && s.nout * s.nin > 4096 * 2048) continue;
            const std::vector<float> x = row_classes::values(s.nin * rows, uint32_t(rows + s.nin)), y0 = row_classes::values(s.nout * rows, uint32_t(rows * 3 + 1));
            auto xb = g.adopt(x.data(), x.size() * 4), yb = g.alloc(s.nout * rows * 4);
            const RowRun rr{rows, rows};
            for (int add : {0, 1}) {
                const std::string cell = std::to_string(s.nout) + "x" + std::to_string(s.nin) + " rows " + std::to_string(rows) + " add " + std::to_string(add);
                const auto run = [&](bool set) {
                    g.write(*yb, 0, y0.data(), y0.size() * 4);
                    g.generic_kernels(!set);
                    gpu_take_launches(g);
                    if (add) g.matmul_add({type, {wb.get(), 0}}, {xb.get(), 0}, {yb.get(), 0}, s.nin, s.nout, rows, {&rr, 1}, Dtype::int8);
                    else g.matmul({type, {wb.get(), 0}}, {xb.get(), 0}, {yb.get(), 0}, s.nin, s.nout, rows, {&rr, 1}, Dtype::int8);
                    const std::map<std::string, size_t> l = gpu_take_launches(g);
                    g.generic_kernels(false);
                    return std::make_pair(read(g, *yb, s.nout * rows), l);
                };
                const auto [base, gl] = run(false);
                const auto [got, tl] = run(true);
                const auto has = [](const std::map<std::string, size_t>& l, const char* k) { return l.count(k) && l.at(k) > 0; };
                require(!has(gl, "llmx_q4_k_tile8_gfx906"), cell + ": the generic set never runs the gfx906 tile");
                require(std::memcmp(base.data(), got.data(), base.size() * 4) == 0, cell + ": the set's tile gives the generic tile's bits");
                // The square build of more than 64 rows stays generic; the 64-output and tall builds are the ones the gfx906 tile replaces.
                const bool tiled = has(gl, "llmx_q4_k_tile8") || has(gl, "llmx_q4_k_tile8_tall");
                const bool ran = has(tl, "llmx_q4_k_tile8_gfx906");
                const bool split = has(gl, "llmx_tile_reduce");
                if (!have_set) require(!ran && (!tiled || has(tl, "llmx_q4_k_tile8") || has(tl, "llmx_q4_k_tile8_tall")), cell + ": a build without the set keeps the generic Q4_K tile");
                else if (rows < 16) require(!ran, cell + ": fewer than 16 rows run the generic tile by default");
                else if (tiled && split) {
                    require(!ran && (has(tl, "llmx_q4_k_tile8") || has(tl, "llmx_q4_k_tile8_tall")), cell + ": a split call runs the generic tile by default");
                    ++routed;
                } else if (tiled && hand_tile(false, rows, s.nin, s.nout)) {
                    require(ran && !has(tl, "llmx_q4_k_tile8") && !has(tl, "llmx_q4_k_tile8_tall"), cell + ": the default takes the gfx906 tile in place of the generic tile");
                    took += ran;
                } else if (tiled) {
                    require(!ran && (has(tl, "llmx_q4_k_tile8") || has(tl, "llmx_q4_k_tile8_tall")), cell + ": a shape hand_tile does not name runs the generic tile by default");
                    ++ruled;
                }
            }
        }
    }
    // Two projections of one input in one call, 512 and 1000 outputs wide: a group stays on the generic tile by default, with each output's bits.
    {
        const size_t nin = 2048, nouts[2] = {512, 1000};
        const std::vector<uint8_t> w[2] = {typed_matrix(type, nin, nouts[0], 11), typed_matrix(type, nin, nouts[1], 12)};
        const std::shared_ptr<Buffer> wb[2] = {g.adopt(w[0].data(), w[0].size()), g.adopt(w[1].data(), w[1].size())};
        for (size_t rows : {size_t(16), size_t(449)}) {
            const std::vector<float> x = row_classes::values(nin * rows, uint32_t(rows + 5));
            auto xb = g.adopt(x.data(), x.size() * 4);
            const std::shared_ptr<Buffer> yb[2] = {g.alloc(nouts[0] * rows * 4), g.alloc(nouts[1] * rows * 4)};
            const RowRun rr{rows, rows};
            const std::string cell = "two projections rows " + std::to_string(rows);
            const auto run = [&](bool set) {
                g.generic_kernels(!set);
                gpu_take_launches(g);
                g.matmul_group({{{type, {wb[0].get(), 0}}, {yb[0].get(), 0}, nouts[0]}, {{type, {wb[1].get(), 0}}, {yb[1].get(), 0}, nouts[1]}}, {xb.get(), 0}, nin, rows, {&rr, 1}, Dtype::int8);
                const std::map<std::string, size_t> l = gpu_take_launches(g);
                g.generic_kernels(false);
                return std::make_tuple(read(g, *yb[0], nouts[0] * rows), read(g, *yb[1], nouts[1] * rows), l);
            };
            const auto [b0, b1, gl] = run(false);
            const auto [t0, t1, tl] = run(true);
            require(std::memcmp(b0.data(), t0.data(), b0.size() * 4) == 0 && std::memcmp(b1.data(), t1.data(), b1.size() * 4) == 0, cell + ": the set's tile gives the generic tile's bits");
            const auto count = [](const std::map<std::string, size_t>& l, const char* k) { return l.count(k) ? l.at(k) : size_t(0); };
            require(!count(tl, "llmx_q4_k_tile8_gfx906"), cell + ": a group runs the generic tile by default");
            if (count(gl, "llmx_tile_reduce") == 0)
                require(count(tl, "llmx_q4_k_tile8") + count(tl, "llmx_q4_k_tile8_tall") == count(gl, "llmx_q4_k_tile8") + count(gl, "llmx_q4_k_tile8_tall"), cell + ": the default runs the generic group's tiles");
        }
    }
    // Repacked matrices take the set's lt8 tile by default with the file rows' bits, where the generic lt8 tile runs unsplit over 16 rows or more and hand_tile names the shape.
    // A group mixing repacked and file-row matrices runs a call a layout, which hand_tile names as it would the matrix alone; fewer than 16 rows, a split call or a shape past hand_tile's edge runs the generic tiles by default.
    size_t lt8_took = 0, mixed_took = 0;
    if (rocm_device(used[0]).caps.subgroup_size == 64) {
        g.set_run_dtype(Dtype::int8, true);
        const size_t nin = 2048, nouts[2] = {512, 4096};
        std::vector<uint8_t> w[2];
        std::shared_ptr<Buffer> raw[2], rep[2];
        for (int i = 0; i < 2; ++i) {
            w[i] = typed_matrix(type, nin, nouts[i], uint32_t(21 + i));
            raw[i] = g.adopt(w[i].data(), w[i].size());
            rep[i] = g.alloc(w[i].size());
            g.write(*rep[i], 0, w[i].data(), w[i].size());
            require(g.repack_matrix({type, {rep[i].get(), 0}}, nin, nouts[i]) == have_set, "Q4_K repacks exactly when the gfx906 set can read lt8");
        }
        const auto count = [](const std::map<std::string, size_t>& l, const char* k) { return l.count(k) ? l.at(k) : size_t(0); };
        for (size_t rows : {size_t(8), size_t(16), size_t(449), size_t(512), size_t(513), size_t(2047), size_t(2048)}) {
            const std::vector<float> x = row_classes::values(nin * rows, uint32_t(rows + 31));
            auto xb = g.adopt(x.data(), x.size() * 4);
            const RowRun rr{rows, rows};
            for (int i = 0; i < 2; ++i)
                for (int add : {0, 1}) {
                    const std::string cell = "repacked " + std::to_string(nouts[i]) + "x2048 rows " + std::to_string(rows) + " add " + std::to_string(add);
                    const std::vector<float> y0 = row_classes::values(nouts[i] * rows, uint32_t(rows * 5 + i));
                    auto yb = g.alloc(nouts[i] * rows * 4);
                    const auto run = [&](const std::shared_ptr<Buffer>& wb, bool set) {
                        g.write(*yb, 0, y0.data(), y0.size() * 4);
                        g.generic_kernels(!set);
                        gpu_take_launches(g);
                        if (add) g.matmul_add({type, {wb.get(), 0}}, {xb.get(), 0}, {yb.get(), 0}, nin, nouts[i], rows, {&rr, 1}, Dtype::int8);
                        else g.matmul({type, {wb.get(), 0}}, {xb.get(), 0}, {yb.get(), 0}, nin, nouts[i], rows, {&rr, 1}, Dtype::int8);
                        const std::map<std::string, size_t> l = gpu_take_launches(g);
                        g.generic_kernels(false);
                        return std::make_pair(read(g, *yb, nouts[i] * rows), l);
                    };
                    const auto [base, bl] = run(raw[i], false);
                    const auto [gen, gl] = run(rep[i], false);
                    const auto [got, tl] = run(rep[i], true);
                    require(std::memcmp(base.data(), gen.data(), base.size() * 4) == 0, cell + ": the generic lt8 tile gives the file rows' bits");
                    require(std::memcmp(base.data(), got.data(), base.size() * 4) == 0, cell + ": the set's lt8 tile gives the file rows' bits");
                    require(!count(gl, "llmx_q4_kt_tile8_gfx906"), cell + ": the generic set never runs the gfx906 lt8 tile");
                    const bool ran = count(tl, "llmx_q4_kt_tile8_gfx906") > 0;
                    const bool tiled = count(gl, "llmx_q4_kt_tile8") > 0, split = count(gl, "llmx_tile_reduce") > 0;
                    if (rows < 16 || split || !have_set) require(!ran, cell + ": the call runs the generic tiles by default");
                    else if (tiled && hand_tile(true, rows, nin, nouts[i])) {
                        require(ran && !count(tl, "llmx_q4_kt_tile8") && !count(tl, "llmx_q4_k_tile8_gfx906"), cell + ": the default takes the gfx906 lt8 tile in place of the generic lt8 tile");
                        ++lt8_took;
                    } else if (tiled) {
                        require(!ran && count(tl, "llmx_q4_kt_tile8") > 0, cell + ": a shape hand_tile does not name runs the generic lt8 tile by default");
                        ++ruled;
                    }
                }
            if (rows < 16) continue;
            const std::string cell = "repacked and file rows in one group, rows " + std::to_string(rows);
            const std::shared_ptr<Buffer> y[2] = {g.alloc(nouts[0] * rows * 4), g.alloc(nouts[1] * rows * 4)};
            const auto run = [&](const std::shared_ptr<Buffer>& w0, bool set) {
                g.generic_kernels(!set);
                gpu_take_launches(g);
                g.matmul_group({{{type, {w0.get(), 0}}, {y[0].get(), 0}, nouts[0]}, {{type, {raw[1].get(), 0}}, {y[1].get(), 0}, nouts[1]}}, {xb.get(), 0}, nin, rows, {&rr, 1}, Dtype::int8);
                const std::map<std::string, size_t> l = gpu_take_launches(g);
                g.generic_kernels(false);
                return std::make_tuple(read(g, *y[0], nouts[0] * rows), read(g, *y[1], nouts[1] * rows), l);
            };
            const auto [b0, b1, bl] = run(raw[0], false);
            const auto [g0, g1, gl] = run(rep[0], false);
            const auto [t0, t1, tl] = run(rep[0], true);
            require(std::memcmp(b0.data(), g0.data(), b0.size() * 4) == 0 && std::memcmp(b1.data(), g1.data(), b1.size() * 4) == 0, cell + ": the generic group gives the file rows' bits");
            require(std::memcmp(b0.data(), t0.data(), b0.size() * 4) == 0 && std::memcmp(b1.data(), t1.data(), b1.size() * 4) == 0, cell + ": the default group gives the file rows' bits");
            // The generic group already launches a call for each layout at the group's split, so each call is the one-projection call hand_tile timed.
            const bool whole = have_set && !count(gl, "llmx_tile_reduce");
            const size_t lt8_tiles = count(gl, "llmx_q4_kt_tile8"), file_tiles = count(gl, "llmx_q4_k_tile8") + count(gl, "llmx_q4_k_tile8_tall");
            const bool hand_lt8 = whole && lt8_tiles && hand_tile(true, rows, nin, nouts[0]);
            const bool hand_file = whole && file_tiles && hand_tile(false, rows, nin, nouts[1]);
            require(count(tl, "llmx_q4_kt_tile8_gfx906") == size_t(hand_lt8) && count(tl, "llmx_q4_kt_tile8") == (hand_lt8 ? size_t(0) : lt8_tiles), cell + ": the repacked call takes the gfx906 lt8 tile where hand_tile names its shape alone");
            require(count(tl, "llmx_q4_k_tile8_gfx906") == size_t(hand_file) && count(tl, "llmx_q4_k_tile8") + count(tl, "llmx_q4_k_tile8_tall") == (hand_file ? size_t(0) : file_tiles),
                    cell + ": the file-row call takes the gfx906 tile where hand_tile names its shape alone");
            mixed_took += size_t(hand_lt8) + size_t(hand_file);
        }
        g.set_run_dtype(Dtype::f16, true);
        if (have_set) require(lt8_took > 0 && mixed_took > 0, "the gfx906 lt8 tile ran in no cell, or no mixed group took a set tile");
    }
    if (have_set) require(took > 0 && routed > 0 && ruled > 0, "the gfx906 tile ran " + std::to_string(took) + " cells, " + std::to_string(routed) + " split cells and " + std::to_string(ruled) + " ruled cells ran generic");
    // Repacked Q8_0 tile copies (kCopyQ8T): bit-exact against file rows on generic and default paths, running llmx_q8_0_tile8_gfx906 at 64+ rows on gfx906 and splitting mixed groups.
    size_t q8_took = 0, q8_mixed = 0;
    {
        const uint32_t q8 = quant::GGML_TYPE_Q8_0;
        const auto count = [](const std::map<std::string, size_t>& l, const char* k) { return l.count(k) ? l.at(k) : size_t(0); };
        const size_t nins[2] = {2048, 288}, nouts[2] = {2048, 512};
        g.set_run_dtype(Dtype::int8, true);
        std::shared_ptr<Buffer> raw[2], rep[2];
        for (int i = 0; i < 2; ++i) {
            const std::vector<uint8_t> w = typed_matrix(q8, nins[i], nouts[i], uint32_t(31 + i));
            raw[i] = g.adopt(w.data(), w.size());
            rep[i] = g.alloc(w.size());
            g.write(*rep[i], 0, w.data(), w.size());
            require(g.repack_matrix({q8, {rep[i].get(), 0}}, nins[i], nouts[i]) == have_set, "Q8_0 repacks exactly when the gfx906 set can read the tile copy");
        }
        for (size_t rows : {size_t(16), size_t(64), size_t(512), size_t(751), size_t(1024)}) {
            const RowRun rr{rows, rows};
            for (int i = 0; i < 2; ++i) {
                const std::vector<float> x = row_classes::values(nins[i] * rows, uint32_t(rows * 7 + i));
                auto xb = g.adopt(x.data(), x.size() * 4);
                const std::vector<float> y0 = row_classes::values(nouts[i] * rows, uint32_t(rows * 11 + i));
                auto yb = g.alloc(nouts[i] * rows * 4);
                for (int add : {0, 1}) {
                    const std::string cell = "q8 repacked " + std::to_string(nouts[i]) + "x" + std::to_string(nins[i]) + " rows " + std::to_string(rows) + " add " + std::to_string(add);
                    const auto run = [&](const std::shared_ptr<Buffer>& wb, bool set) {
                        g.write(*yb, 0, y0.data(), y0.size() * 4);
                        g.generic_kernels(!set);
                        gpu_take_launches(g);
                        if (add) g.matmul_add({q8, {wb.get(), 0}}, {xb.get(), 0}, {yb.get(), 0}, nins[i], nouts[i], rows, {&rr, 1}, Dtype::int8);
                        else g.matmul({q8, {wb.get(), 0}}, {xb.get(), 0}, {yb.get(), 0}, nins[i], nouts[i], rows, {&rr, 1}, Dtype::int8);
                        const std::map<std::string, size_t> l = gpu_take_launches(g);
                        g.generic_kernels(false);
                        return std::make_pair(read(g, *yb, nouts[i] * rows), l);
                    };
                    const auto [base, bl] = run(raw[i], false);
                    const auto [gen, gl] = run(rep[i], false);
                    const auto [got, tl] = run(rep[i], true);
                    require(std::memcmp(base.data(), gen.data(), base.size() * 4) == 0, cell + ": generic path over repacked Q8_0 gives file rows' bits");
                    require(std::memcmp(base.data(), got.data(), base.size() * 4) == 0, cell + ": default path over repacked Q8_0 gives file rows' bits");
                    require(!count(gl, "llmx_q8_0_tile8_gfx906"), cell + ": generic set never runs llmx_q8_0_tile8_gfx906");
                    const bool ran = count(tl, "llmx_q8_0_tile8_gfx906") > 0;
                    const bool split = count(gl, "llmx_tile_reduce") > 0;
                    if (!have_set) require(!ran && count(tl, "llmx_q8_0_tile8") == count(gl, "llmx_q8_0_tile8") &&
                                           count(tl, "llmx_q8_0_tile8_tall") == count(gl, "llmx_q8_0_tile8_tall"), cell + ": the generic Q8_0 tiles stay in use without the set");
                    else if (rows < 64 || split) require(!ran, cell + ": runs generic Q8_0 tile");
                    else {
                        require(ran && !count(tl, "llmx_q8_0_tile8") && !count(tl, "llmx_q8_0_tile8_tall"), cell + ": default takes llmx_q8_0_tile8_gfx906");
                        ++q8_took;
                    }
                }
            }
            if (rows < 64) continue;
            // Mixed group of one repacked and one un-repacked Q8_0 matrix on the same input (2048 wide).
            const std::vector<uint8_t> w1 = typed_matrix(q8, nins[0], nouts[0], 41);
            auto raw1 = g.adopt(w1.data(), w1.size());
            const std::vector<float> x = row_classes::values(nins[0] * rows, uint32_t(rows * 13 + 3));
            auto xb = g.adopt(x.data(), x.size() * 4);
            std::shared_ptr<Buffer> y[2] = {g.alloc(nouts[0] * rows * 4), g.alloc(nouts[0] * rows * 4)};
            const std::string cell = "q8 mixed group rows " + std::to_string(rows);
            const auto run = [&](const std::shared_ptr<Buffer>& w0, bool set) {
                g.generic_kernels(!set);
                gpu_take_launches(g);
                g.matmul_group({{{q8, {w0.get(), 0}}, {y[0].get(), 0}, nouts[0]}, {{q8, {raw1.get(), 0}}, {y[1].get(), 0}, nouts[0]}}, {xb.get(), 0}, nins[0], rows, {&rr, 1}, Dtype::int8);
                const std::map<std::string, size_t> l = gpu_take_launches(g);
                g.generic_kernels(false);
                return std::make_tuple(read(g, *y[0], nouts[0] * rows), read(g, *y[1], nouts[0] * rows), l);
            };
            const auto [b0, b1, bl] = run(raw[0], false);
            const auto [g0, g1, gl] = run(rep[0], false);
            const auto [t0, t1, tl] = run(rep[0], true);
            require(std::memcmp(b0.data(), g0.data(), b0.size() * 4) == 0 && std::memcmp(b1.data(), g1.data(), b1.size() * 4) == 0, cell + ": generic group gives file rows' bits");
            require(std::memcmp(b0.data(), t0.data(), b0.size() * 4) == 0 && std::memcmp(b1.data(), t1.data(), b1.size() * 4) == 0, cell + ": default mixed group gives file rows' bits");
            if (have_set && !count(gl, "llmx_tile_reduce")) {
                require(count(tl, "llmx_q8_0_tile8_gfx906") == 1 && count(tl, "llmx_q8_0_tile8") + count(tl, "llmx_q8_0_tile8_tall") >= 1, cell + ": mixed group splits repacked onto llmx_q8_0_tile8_gfx906 and raw onto generic");
                ++q8_mixed;
            }
        }
        // Per-tensor repack budget (Backend::set_repack_budget): fits one matrix and skips the next cleanly with generic bits.
        if (have_set) {
            const std::vector<uint8_t> wa = typed_matrix(q8, nins[1], nouts[1], 71), wb = typed_matrix(q8, nins[1], nouts[1], 72);
            auto ba = g.alloc(wa.size()), bb = g.alloc(wb.size());
            g.write(*ba, 0, wa.data(), wa.size());
            g.write(*bb, 0, wb.data(), wb.size());
            g.set_repack_budget(g.allocation_bytes(wa.size()));
            require(g.repack_matrix({q8, {ba.get(), 0}}, nins[1], nouts[1]), "first Q8_0 matrix fits inside per-tensor repack budget");
            require(!g.repack_matrix({q8, {bb.get(), 0}}, nins[1], nouts[1]), "second Q8_0 matrix exceeds per-tensor repack budget and keeps generic layout");
            g.set_repack_budget(SIZE_MAX);
        }
        g.set_run_dtype(Dtype::f16, true);
        if (have_set) require(q8_took > 0 && q8_mixed > 0, "llmx_q8_0_tile8_gfx906 ran " + std::to_string(q8_took) + " cells and " + std::to_string(q8_mixed) + " mixed splits");
        std::cout << "gfx906 set Q8_0 tile: " << q8_took << " repacked cells, " << q8_mixed << " mixed-group splits" << (have_set ? "\n" : " (generic only)\n");
    }
    std::cout << "gfx906 set Q4_K tile: " << took << " cells on the gfx906 set, " << routed << " split cells generic, " << ruled << " cells generic by hand_tile, " << lt8_took << " repacked cells on the lt8 tile, " << mixed_took << " mixed-group calls on the set's tiles" << (have_set ? "\n" : " (generic only)\n");
}

// The 8-bit tile's offset types, IQ4_NL and the types whose decode sets no min take their term in one fma against the scale times 1.5 * 2^23 (docs/PRECISION.md, Biased sums in the 8-bit HIP tile).
// An infinite weight scale gives NaN at each output it reaches, where a multiply gave an infinity, and leaves the other outputs' bits.
void biased_edges(Backend& g) {
    for (uint32_t type : {quant::GGML_TYPE_Q4_0, quant::GGML_TYPE_Q5_0, quant::GGML_TYPE_Q6_K, quant::GGML_TYPE_IQ4_NL, quant::GGML_TYPE_IQ4_XS, quant::GGML_TYPE_IQ2_XXS, quant::GGML_TYPE_IQ2_XS,
                          quant::GGML_TYPE_IQ2_S, quant::GGML_TYPE_IQ3_XXS, quant::GGML_TYPE_IQ3_S, quant::GGML_TYPE_IQ1_S, quant::GGML_TYPE_IQ1_M, quant::GGML_TYPE_Q1_0, quant::GGML_TYPE_Q2_0}) {
        const quant::StorageType& st = *quant::storage_type(type);
        const std::string name = st.name;
        std::string tname = name;
        for (char& ch : tname) ch = char(std::tolower(ch));
        const size_t nin = 512, nout = 64, rows = 64, blocks = nin / st.block_size;
        std::vector<uint8_t> w = typed_matrix(type, nin, nout, uint32_t(type * 13 + 5));
        const std::vector<float> x = row_classes::values(nin * rows, 17);
        auto xb = g.adopt(x.data(), x.size() * 4), yb = g.alloc(nout * rows * 4);
        const RowRun rr{rows, rows};
        const auto run = [&]() {
            auto wb = g.adopt(w.data(), w.size());
            gpu_take_launches(g);
            g.matmul({type, {wb.get(), 0}}, {xb.get(), 0}, {yb.get(), 0}, nin, nout, rows, {&rr, 1}, Dtype::int8);
            std::map<std::string, size_t> ran;
            for (const auto& [k, v] : gpu_take_launches(g))
                if (k.rfind("llmx_" + tname, 0) == 0) ran[k] = v;
            require(ran.size() == 1 && ran.begin()->first == "llmx_" + tname + "_tile8", "a " + name + " int8 prompt of 64 rows runs its 8-bit tile alone");
            return read(g, *yb, nout * rows);
        };
        const std::vector<float> base = run();
        // Output 5's second block: its half scale ends a Q6_K block, sits in the high nibbles of an IQ1_M block's bytes 49, 51, 53 and 55, and leads every other one here.
        const size_t at = (5 * blocks + 1) * st.type_size + (type == quant::GGML_TYPE_Q6_K ? 208 : 0);
        if (type == quant::GGML_TYPE_IQ1_M) w[at + 49] &= 0x0f, w[at + 51] &= 0x0f, w[at + 53] = uint8_t((w[at + 53] & 0x0f) | 0xc0), w[at + 55] = uint8_t((w[at + 55] & 0x0f) | 0x70);
        else w[at] = 0x00, w[at + 1] = 0x7c;
        const std::vector<float> got = run();
        bool nan = true, kept = true;
        for (size_t r = 0; r < rows; ++r)
            for (size_t o = 0; o < nout; ++o) {
                const size_t i = r * nout + o;
                if (o == 5) nan = nan && std::isnan(got[i]);
                else kept = kept && std::memcmp(&got[i], &base[i], 4) == 0;
            }
        require(nan, "a " + name + " int8 tile gives NaN at an output whose weight scale is infinite");
        require(kept, "a " + name + " int8 tile keeps the other outputs' bits beside an infinite weight scale");
    }
}

// Printed, never asserted: the exact products at Qwen3.8-Flash-Next's F32 and BF16 shapes and Qwen3's F16 ones over 1 to 293 rows, and the F16 half tile over 293 and 512, in wall time a call.
void exact_rates(Backend& g) {
    struct Shape { const char* name; uint32_t type; size_t nin, nout; };
    const Shape shapes[] = {{"flash router", quant::GGML_TYPE_F32, 2560, 512}, {"flash hc_pre", quant::GGML_TYPE_F32, 10240, 24}, {"flash hc_post", quant::GGML_TYPE_F32, 10240, 4},
                            {"flash ssm_alpha", quant::GGML_TYPE_F32, 2560, 24}, {"flash shexp gate", quant::GGML_TYPE_F32, 2560, 1},
                            {"flash bf16 512", quant::GGML_TYPE_BF16, 2560, 512}, {"flash bf16 128", quant::GGML_TYPE_BF16, 2560, 128},
                            {"qwen3-0.6b f16 ffn_up", quant::GGML_TYPE_F16, 1024, 3072}, {"qwen3-4b f16 ffn_up", quant::GGML_TYPE_F16, 2560, 9728},
                            {"qwen3-4b f16 ffn_down", quant::GGML_TYPE_F16, 9728, 2560}};
    std::cout << "backend-rocm: exact rates; type, shape (in x out), rows, and F16 weights' half tile in the F16 class: us a call, TMAC/s, kernels\n";
    for (const Shape& s : shapes) {
        const std::vector<float> x = row_classes::values(s.nin * 512, 901), v = row_classes::values(s.nin * s.nout, 902);
        std::vector<uint8_t> w(quant::row_bytes(s.type, s.nin, s.nout));
        for (size_t i = 0; i < v.size(); ++i) {
            uint32_t u;
            std::memcpy(&u, &v[i], 4);
            if (s.type == quant::GGML_TYPE_F32) std::memcpy(&w[4 * i], &u, 4);
            else if (s.type == quant::GGML_TYPE_F16) w[2 * i] = uint8_t(f32_to_f16(v[i])), w[2 * i + 1] = uint8_t(f32_to_f16(v[i]) >> 8);
            else w[2 * i] = uint8_t(u >> 16), w[2 * i + 1] = uint8_t(u >> 24);
        }
        auto xb = g.adopt(x.data(), x.size() * 4), wb = g.adopt(w.data(), w.size()), y = g.alloc(s.nout * 512 * 4);
        for (const auto& [n, dt] : std::vector<std::pair<size_t, Dtype>>{{1, Dtype::f32}, {2, Dtype::f32}, {3, Dtype::f32}, {4, Dtype::f32}, {8, Dtype::f32}, {9, Dtype::f32},
                                                                         {293, Dtype::f32}, {293, Dtype::f16}, {512, Dtype::f16}}) {
            if (dt != Dtype::f32 && s.type != quant::GGML_TYPE_F16) continue;
            const auto call = [&] { g.matmul({s.type, {wb.get(), 0}}, {xb.get(), 0}, {y.get(), 0}, s.nin, s.nout, n, {}, dt); };
            for (int i = 0; i < 3; ++i) call();
            g.sync();
            gpu_take_launches(g);
            const int iters = 20;
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) call();
            g.sync();
            const double us = 1e6 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / iters;
            std::string ran;
            for (const auto& [k, n2] : gpu_take_launches(g)) ran += (ran.empty() ? "" : "+") + k;
            std::printf("backend-rocm: exact rate %s %s (%zu x %zu), %zu, %s: %.1f us, %.3f TMAC/s, %s\n", quant::storage_type(s.type)->name, s.name, s.nin, s.nout, n, dtype_name(dt), us,
                        double(s.nin) * s.nout * n / us / 1e6, ran.c_str());
        }
    }
}

// Printed, never asserted: the twin types' products at Qwen3.8-Flash-Next's projection shapes, generated rows of 1, 16 and 64 columns and a 320-row prompt, in wall time a call over a synchronized loop, with the kernels that ran.
void rates(Backend& g) {
    struct Shape { const char* name; size_t nin, nout; };
    const Shape shapes[] = {{"flash attn_qkv", 2560, 10240}, {"flash ssm_out", 6144, 2560}, {"flash hc_down", 10240, 320}, {"flash shexp_gate", 2560, 640}};
    const uint32_t kinds[] = {quant::GGML_TYPE_Q8_0, quant::GGML_TYPE_Q4_K, quant::GGML_TYPE_Q5_K, quant::GGML_TYPE_Q6_K, quant::GGML_TYPE_Q4_0, quant::GGML_TYPE_Q4_1, quant::GGML_TYPE_Q5_0, quant::GGML_TYPE_Q5_1, quant::GGML_TYPE_IQ4_NL, quant::GGML_TYPE_MXFP4};
    const size_t widths[] = {1, 16, 64, 320};
    std::cout << "backend-rocm: rates; type, dtype, shape (in x out), rows (320 a prompt): us a call, TMAC/s, kernels\n";
    for (const Shape& s : shapes) {
        const std::vector<float> x = row_classes::values(s.nin * 320, 900);
        auto xb = g.adopt(x.data(), x.size() * 4), y = g.alloc(s.nout * 320 * 4);
        for (uint32_t type : kinds) {
            const std::vector<uint8_t> w = typed_matrix(type, s.nin, s.nout, 7);
            auto wb = g.adopt(w.data(), w.size());
            for (Dtype dt : {Dtype::f16, Dtype::int8})
                for (size_t n : widths) {
                    const RowRun rr{n, n == 320 ? n : 1};
                    const auto call = [&] { g.matmul({type, {wb.get(), 0}}, {xb.get(), 0}, {y.get(), 0}, s.nin, s.nout, n, {&rr, 1}, dt); };
                    for (int i = 0; i < 3; ++i) call();
                    g.sync();
                    gpu_take_launches(g);
                    const int iters = 20;
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int i = 0; i < iters; ++i) call();
                    g.sync();
                    const double us = 1e6 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / iters;
                    std::string ran;
                    for (const auto& [k, v] : gpu_take_launches(g)) ran += (ran.empty() ? "" : "+") + k;
                    std::printf("backend-rocm: rate %s %s %s (%zu x %zu), %zu: %.1f us, %.3f TMAC/s, %s\n", quant::storage_type(type)->name, dtype_name(dt), s.name, s.nin, s.nout,
                                n, us, double(s.nin) * s.nout * n / us / 1e6, ran.c_str());
                }
        }
    }
    std::fflush(stdout);
}

// The median wall time of `call` in us over seven rounds of 100 calls after a warm-up, which the decode rates print; a round's spread is printed beside it so a busy machine shows.
std::pair<double, double> median_us(Backend& g, const std::function<void()>& call) {
    for (int i = 0; i < 5; ++i) call();
    g.sync();
    std::vector<double> t;
    for (int round = 0; round < 7; ++round) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 100; ++i) call();
        g.sync();
        t.push_back(1e6 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / 100);
    }
    std::sort(t.begin(), t.end());
    return {t[3], t[6] - t[0]};
}

// Decode calls, printed, never asserted: one generated row's dense Q8_0 products at Flash-Next's shapes and Q4_0 to Q5_1 at Qwen3's in both twin classes, from weights outside the L2 cache, the gated delta rule and the router.
// Each with its median us a call, the kernels taken and, for the products, an FNV-1a hash of the outputs, which two builds compare.
void decode_rates(Backend& g) {
    struct Shape { const char* name; size_t nin, nout; };
    const Shape shapes[] = {{"hc_up", 512, 10240}, {"hc_up_320", 320, 10240}, {"hc_down", 10240, 320}, {"shexp_down", 768, 2560}, {"shexp_gate_up", 2560, 1280},
                            {"attn_gate", 2560, 6144}, {"attn_qkv", 2560, 10240}, {"ssm_out", 6144, 2560}, {"narrow_odd", 576, 333}};
    const auto kernels = [&] {
        std::string ran;
        for (const auto& [k, v] : gpu_take_launches(g)) ran += (ran.empty() ? "" : "+") + k;
        return ran;
    };
    for (const Shape& s : shapes) {
        const std::vector<float> x = row_classes::values(s.nin, 901);
        const std::vector<uint8_t> w = typed_matrix(quant::GGML_TYPE_Q8_0, s.nin, s.nout, 8);
        // Copies of the weights past the L2 cache, taken in turn, so each call reads its weights from memory as a decode step does.
        std::vector<BufferPtr> wb;
        for (size_t i = 0; i < std::max<size_t>(1, (size_t(32) << 20) / w.size()); ++i) wb.push_back(g.adopt(w.data(), w.size()));
        auto xb = g.adopt(x.data(), x.size() * 4), y = g.alloc(s.nout * 4);
        for (Dtype dt : {Dtype::f16, Dtype::int8}) {
            const RowRun rr{1, 1};
            gpu_take_launches(g);
            size_t turn = 0;
            const auto [us, spread] = median_us(g, [&] {
                g.matmul({quant::GGML_TYPE_Q8_0, {wb[turn++ % wb.size()].get(), 0}}, {xb.get(), 0}, {y.get(), 0}, s.nin, s.nout, 1, {&rr, 1}, dt);
            });
            const std::string ran = kernels();
            const std::vector<float> out = read(g, *y, s.nout);
            uint64_t h = 1469598103934665603ull;
            for (const float f : out) {
                uint32_t u;
                std::memcpy(&u, &f, 4);
                for (int i = 0; i < 4; ++i) h = (h ^ ((u >> (8 * i)) & 0xff)) * 1099511628211ull;
            }
            std::printf("backend-rocm: decode rate Q8_0 %s %s (%zu x %zu): %.1f us (spread %.1f), %s, hash %016llx\n", dtype_name(dt), s.name, s.nin, s.nout, us, spread, ran.c_str(),
                        (unsigned long long)h);
        }
    }
    // One generated row of Qwen3-0.6B's, 4B's and 14B's dense products in the 32-value twin types, by which row_form's lane form is chosen; GB/s counts the weight bytes read.
    const Shape dense[] = {{"0.6b ffn_up", 1024, 3072}, {"0.6b ffn_down", 3072, 1024}, {"4b ffn_up", 2560, 9728}, {"4b ffn_down", 9728, 2560}, {"14b attn_out", 5120, 5120},
                           {"14b attn_qkv", 5120, 7168}, {"14b ffn_up", 5120, 17408}, {"14b ffn_down", 17408, 5120}};
    for (uint32_t type : {quant::GGML_TYPE_Q4_0, quant::GGML_TYPE_Q4_1, quant::GGML_TYPE_Q5_0, quant::GGML_TYPE_Q5_1})
        for (const Shape& s : dense) {
            const std::vector<float> x = row_classes::values(s.nin, 902);
            const std::vector<uint8_t> w = typed_matrix(type, s.nin, s.nout, 9);
            std::vector<BufferPtr> wb;
            for (size_t i = 0; i < std::max<size_t>(1, (size_t(64) << 20) / w.size()); ++i) wb.push_back(g.adopt(w.data(), w.size()));
            auto xb = g.adopt(x.data(), x.size() * 4), y = g.alloc(s.nout * 4);
            for (Dtype dt : {Dtype::f16, Dtype::int8}) {
                const RowRun rr{1, 1};
                gpu_take_launches(g);
                size_t turn = 0;
                const auto [us, spread] = median_us(g, [&] { g.matmul({type, {wb[turn++ % wb.size()].get(), 0}}, {xb.get(), 0}, {y.get(), 0}, s.nin, s.nout, 1, {&rr, 1}, dt); });
                std::printf("backend-rocm: decode rate %s %s %s (%zu x %zu): %.1f us (spread %.1f), %.0f GB/s, %s\n", quant::storage_type(type)->name, dtype_name(dt), s.name, s.nin, s.nout, us,
                            spread, w.size() / us / 1e3, kernels().c_str());
            }
        }
    // The gated delta rule of one sequence at Flash-Next's linear-attention heads, 1 and 4 rows a call and a 9-row prompt slice, on a state with a history.
    const StateShape sh{16, 48, 128, 128};
    const size_t C = sh.channels();
    auto storage = g.state_alloc(1, 1, sh);
    for (size_t nq : {size_t(1), size_t(4), size_t(9)}) {
        const std::vector<float> u = row_classes::values(nq * C, 911, 0.5f), ab = row_classes::values(2 * nq * sh.v_heads, 912), adt = row_classes::values(2 * sh.v_heads, 913, 0.1f);
        auto ub = g.adopt(u.data(), u.size() * 4), abb = g.adopt(ab.data(), ab.size() * 4), adb = g.adopt(adt.data(), adt.size() * 4), ob = g.alloc(nq * sh.v_heads * sh.v_dim * 4);
        const StateView view{storage.get(), 0, 0, 5, nq};
        gpu_take_launches(g);
        const auto [us, spread] = median_us(g, [&] {
            g.gated_delta_rule({ob.get(), 0}, {ub.get(), 0}, {abb.get(), 0}, {abb.get(), nq * sh.v_heads}, {adb.get(), 0}, {adb.get(), sh.v_heads}, 0, &view, 1);
        });
        std::printf("backend-rocm: decode rate delta rule %zu rows (%zu V heads of %zu x %zu): %.1f us (spread %.1f), %s\n", nq, sh.v_heads, sh.k_dim, sh.v_dim, us, spread, kernels().c_str());
    }
    // The router of one generated row over 256 and 512 experts.
    for (const auto& [n_expert, k] : {std::pair<size_t, size_t>{256, 8}, {512, 10}}) {
        const std::vector<float> sc = row_classes::values(n_expert, 921, 4.0f);
        auto sb = g.adopt(sc.data(), sc.size() * 4), ib = g.alloc(k * 4), wb = g.alloc(k * 4);
        gpu_take_launches(g);
        const auto [us, spread] = median_us(g, [&] { g.route_experts({sb.get(), 0}, 1, n_expert, k, backend::RouteRule::softmax(true), {ib.get(), 0}, {wb.get(), 0}); });
        // A hash of 256 rows' picks and weights, which two builds of the router compare bit for bit.
        const size_t hr = 256;
        const std::vector<float> hs = row_classes::values(hr * n_expert, 922, 4.0f);
        auto hsb = g.adopt(hs.data(), hs.size() * 4), hib = g.alloc(hr * k * 4), hwb = g.alloc(hr * k * 4);
        g.route_experts({hsb.get(), 0}, hr, n_expert, k, backend::RouteRule::softmax(true), {hib.get(), 0}, {hwb.get(), 0});
        std::vector<float> out = read(g, *hib, hr * k), wout = read(g, *hwb, hr * k);
        out.insert(out.end(), wout.begin(), wout.end());
        uint64_t h = 1469598103934665603ull;
        for (const float f : out) {
            uint32_t u;
            std::memcpy(&u, &f, 4);
            for (int i = 0; i < 4; ++i) h = (h ^ ((u >> (8 * i)) & 0xff)) * 1099511628211ull;
        }
        std::printf("backend-rocm: decode rate route %zu of %zu experts: %.1f us (spread %.1f), %s, hash %016llx\n", k, n_expert, us, spread, kernels().c_str(), (unsigned long long)h);
    }
    std::fflush(stdout);
}

void ops(Backend& g, Backend& c) {
    // Q8_0 rows decoded exactly: a matmul and an embedding against the CPU.
    {
        const size_t nin = 4096, nout = 37, rows = 3;
        const std::vector<uint8_t> w = q8_matrix(nin, nout, 21);
        const std::vector<float> x = row_classes::values(nin * rows, 22);
        const uint32_t ids[3] = {36, 0, 5};
        std::vector<std::vector<float>> prod(2), emb(2);
        Backend* bs[2] = {&g, &c};
        for (int k = 0; k < 2; ++k) {
            Backend& b = *bs[k];
            auto wb = b.adopt(w.data(), w.size()), xb = b.adopt(x.data(), x.size() * 4), yb = b.alloc(nout * rows * 4), eb = b.alloc(3 * nin * 4);
            b.matmul({quant::GGML_TYPE_Q8_0, {wb.get(), 0}}, {xb.get(), 0}, {yb.get(), 0}, nin, nout, rows, {}, Dtype::f32);
            prod[k] = read(b, *yb, nout * rows);
            b.embed({eb.get(), 0}, {quant::GGML_TYPE_Q8_0, {wb.get(), 0}}, nin, nout, ids, 3);
            emb[k] = read(b, *eb, 3 * nin);
        }
        close(prod[0], prod[1], "a Q8_0 matmul against the CPU");
        require(same(emb[0], emb[1]), "a Q8_0 embedding gives the CPU's rows, bit for bit");
    }
    // An embedding of 65536 ids, the most rows HIP takes in one launch, and of 131077, the 16 lookup rows a token of 8192 prompt rows of Qwen4-35B-A3B and 5 more.
    for (size_t count : {size_t(65536), size_t(131077)}) {
        const size_t nin = 64, nout = 37;
        const std::vector<uint8_t> w = q8_matrix(nin, nout, 23);
        std::vector<uint32_t> ids(count);
        for (size_t i = 0; i < count; ++i) ids[i] = uint32_t((i * 7 + i / nout) % nout);
        std::vector<std::vector<float>> emb(2);
        Backend* bs[2] = {&g, &c};
        for (int k = 0; k < 2; ++k) {
            Backend& b = *bs[k];
            auto wb = b.adopt(w.data(), w.size()), eb = b.alloc(count * nin * 4);
            b.embed({eb.get(), 0}, {quant::GGML_TYPE_Q8_0, {wb.get(), 0}}, nin, nout, ids.data(), count);
            emb[k] = read(b, *eb, count * nin);
        }
        require(same(emb[0], emb[1]), "a Q8_0 embedding of " + std::to_string(count) + " ids gives the CPU's rows, bit for bit");
    }
    // Products: odd widths, several rows, and each row of a call equal to the row alone, bit for bit.
    for (size_t nin : {size_t(1000), size_t(4096)}) {
        const size_t nout = 37, rows = 5;
        const std::vector<float> w = row_classes::values(nin * nout, 2), x = row_classes::values(nin * rows, 3), base = row_classes::values(nout * rows, 4);
        std::vector<std::vector<float>> out(2);
        Backend* bs[2] = {&g, &c};
        for (int k = 0; k < 2; ++k) {
            Backend& b = *bs[k];
            auto wb = b.adopt(w.data(), w.size() * 4), xb = b.adopt(x.data(), x.size() * 4), yb = b.adopt(base.data(), base.size() * 4);
            b.matmul_add({quant::GGML_TYPE_F32, {wb.get(), 0}}, {xb.get(), 0}, {yb.get(), 0}, nin, nout, rows);
            out[k] = read(b, *yb, nout * rows);
            if (k == 0) {
                auto ya = b.alloc(nout * rows * 4);
                b.matmul({quant::GGML_TYPE_F32, {wb.get(), 0}}, {xb.get(), 0}, {ya.get(), 0}, nin, nout, rows);
                const std::vector<float> all = read(b, *ya, nout * rows);
                bool alone = true;
                for (size_t r = 0; r < rows; ++r) {
                    auto y1 = b.alloc(nout * 4);
                    b.matmul({quant::GGML_TYPE_F32, {wb.get(), 0}}, {xb.get(), r * nin}, {y1.get(), 0}, nin, nout, 1);
                    alone = alone && std::memcmp(read(b, *y1, nout).data(), all.data() + r * nout, nout * 4) == 0;
                }
                require(alone, "each row of a matmul " + std::to_string(nin) + " wide is the row alone, bit for bit");
            }
        }
        close(out[0], out[1], "matmul_add " + std::to_string(nin) + " wide against the CPU");
    }
    // Norms and elementwise ops.
    {
        const size_t rows = 3, n = 1000, stride = 1100;
        const std::vector<float> x = row_classes::values(rows * stride, 5), w = row_classes::values(n, 6), y = row_classes::values(rows * stride, 7);
        std::vector<std::vector<float>> norm(2), sm(2), ad(2);
        Backend* bs[2] = {&g, &c};
        for (int k = 0; k < 2; ++k) {
            Backend& b = *bs[k];
            auto xb = b.adopt(x.data(), x.size() * 4), wb = b.adopt(w.data(), w.size() * 4), yb = b.adopt(y.data(), y.size() * 4), ob = b.alloc(x.size() * 4);
            b.rms_norm_rows({ob.get(), 0}, {xb.get(), 0}, {wb.get(), 0}, rows, n, stride, 1e-6f);
            norm[k] = read(b, *ob, rows * stride);
            b.silu_mul({ob.get(), 0}, {xb.get(), 0}, {yb.get(), 0}, rows * stride, {});
            sm[k] = read(b, *ob, rows * stride);
            b.add({ob.get(), 0}, {yb.get(), 0}, rows * stride);
            ad[k] = read(b, *ob, rows * stride);
        }
        close(norm[0], norm[1], "rms_norm_rows against the CPU");
        close(sm[0], sm[1], "silu_mul against the CPU");
        close(ad[0], ad[1], "add against the CPU");
    }
    // quick_gelu with and without the limit, beside the calibration it is read against: the device's silu at quick_gelu's sigmoid arguments, gate 1.702 g and up 1, on the path the form leaves as it was.
    {
        const size_t n = 50001;
        const std::vector<float> gv = row_classes::values(n, 8, 12.0f), uv = row_classes::values(n, 9, 12.0f), one(n, 1.0f);
        std::vector<float> scaled(n);
        for (size_t i = 0; i < n; ++i) scaled[i] = 1.702f * gv[i];
        auto worst = [](const std::vector<float>& a, const std::vector<float>& b) {
            double m = 0;
            for (size_t i = 0; i < a.size(); ++i) m = std::max(m, double(std::fabs(a[i] - b[i])) / (1.0 + std::fabs(b[i])));
            return m;
        };
        std::vector<float> cal[2], qg[2][2];
        Backend* bs[2] = {&g, &c};
        for (int k = 0; k < 2; ++k) {
            Backend& b = *bs[k];
            auto gb = b.adopt(gv.data(), n * 4), ub = b.adopt(uv.data(), n * 4), sb = b.adopt(scaled.data(), n * 4), ob = b.adopt(one.data(), n * 4), out = b.alloc(n * 4);
            b.silu_mul({out.get(), 0}, {sb.get(), 0}, {ob.get(), 0}, n, {});
            cal[k] = read(b, *out, n);
            for (int l = 0; l < 2; ++l) {
                b.silu_mul({out.get(), 0}, {gb.get(), 0}, {ub.get(), 0}, n, {l ? 7.0f : 0.0f, backend::GluForm::quick_gelu});
                qg[l][k] = read(b, *out, n);
            }
        }
        std::printf("  silu at quick_gelu's arguments %.3g, quick_gelu %.3g and at limit 7 %.3g from the CPU, relative to 1 + |CPU|\n", worst(cal[0], cal[1]), worst(qg[0][0], qg[0][1]),
                    worst(qg[1][0], qg[1][1]));
        close(qg[0][0], qg[0][1], "silu_mul's quick_gelu against the CPU");
        close(qg[1][0], qg[1][1], "silu_mul's quick_gelu at limit 7 against the CPU");
    }
    // The rope with and without a norm, positions out of order, on unit tables and on tables YaRN's attention factor scales (1.2).
    for (const float scale : {1.0f, 1.2f})
    for (bool weighted : {true, false}) {
        const size_t rows = 4, heads = 3, head_dim = 128, half = 64, positions = 50;
        const std::vector<float> x = row_classes::values(rows * heads * head_dim, 8), w = row_classes::values(head_dim, 9);
        std::vector<float> cos(positions * half), sin(positions * half);
        for (size_t p = 0; p < positions; ++p)
            for (size_t j = 0; j < half; ++j) {
                const float a = (float)p * std::pow(10000.0f, -2.0f * (float)j / (float)head_dim);
                cos[p * half + j] = std::cos(a) * scale;
                sin[p * half + j] = std::sin(a) * scale;
            }
        const uint32_t pos[rows] = {7, 0, 49, 3};
        std::vector<std::vector<float>> out(2);
        Backend* bs[2] = {&g, &c};
        for (int k = 0; k < 2; ++k) {
            Backend& b = *bs[k];
            auto xb = b.adopt(x.data(), x.size() * 4), wb = b.adopt(w.data(), w.size() * 4);
            auto cb = b.adopt(cos.data(), cos.size() * 4), sb = b.adopt(sin.data(), sin.size() * 4);
            b.norm_rope_partial({xb.get(), 0}, {xb.get(), 0}, rows, heads * head_dim, head_dim, heads, head_dim, 2 * half,
                                weighted ? CSlice{wb.get(), 0} : CSlice{}, 1e-6f, {cb.get(), 0}, {sb.get(), 0}, pos, backend::RopeForm{});
            out[k] = read(b, *xb, x.size());
        }
        close(out[0], out[1], std::string("norm_rope_partial ") + (weighted ? "with" : "without") + " a norm against the CPU");
    }
    // Rows of a table: embed and gather_rows.
    {
        const size_t width = 300, nrows = 20;
        const std::vector<float> t = row_classes::values(width * nrows, 10);
        const uint32_t ids[4] = {19, 0, 7, 7};
        auto tb = g.adopt(t.data(), t.size() * 4), ob = g.alloc(4 * width * 4);
        g.embed({ob.get(), 0}, {quant::GGML_TYPE_F32, {tb.get(), 0}}, width, nrows, ids, 4);
        std::vector<float> want;
        for (uint32_t id : ids) want.insert(want.end(), t.begin() + id * width, t.begin() + (id + 1) * width);
        require(same(read(g, *ob, 4 * width), want), "embed gives the table's rows");
        g.gather_rows({ob.get(), 0}, {tb.get(), 0}, width, ids, 4);
        require(same(read(g, *ob, 4 * width), want), "gather_rows gives the source's rows");
        const uint32_t past[2] = {20, 3};
        g.embed({ob.get(), 0}, {quant::GGML_TYPE_F32, {tb.get(), 0}}, width, nrows, past, 2);
        want.assign(width, 0.0f);
        want.insert(want.end(), t.begin() + 3 * width, t.begin() + 4 * width);
        require(same(read(g, *ob, 2 * width), want), "an embedding id past the table writes a zero row beside the table's rows");
    }
}

// KV writes and attention after histories across block edges, both cache types and two sequences in one call, against the CPU; then attention's rows, alone and beside others, bit for bit.
// Heads 128 and 256 wide take the per-row body, its only check at 256 (Flash-Next's MTP block, qwen35's full attention), split from 33 tokens on and at the profile's limit by 3000.
void attention(Backend& g, Backend& c) {
    for (const int head_dim : {128, 256})
    for (KVType kt : {KVType::f32, KVType::f16})
        for (size_t hist : {size_t(0), size_t(70), size_t(130), size_t(3000)}) {
            const int n_head = 4, n_head_kv = 2;
            const size_t qw = (size_t)n_head * head_dim, kvw = (size_t)n_head_kv * head_dim;
            const size_t rows = 3;
            const std::vector<float> keys = row_classes::values((hist + rows) * kvw * 2, 11), vals = row_classes::values((hist + rows) * kvw * 2, 12);
            const std::vector<float> q = row_classes::values(rows * 2 * qw, 13, 4.0f);
            std::vector<std::vector<float>> out(2);
            Backend* bs[2] = {&g, &c};
            for (int k = 0; k < 2; ++k) {
                Backend& b = *bs[k];
                auto kb = b.adopt(keys.data(), keys.size() * 4), vb = b.adopt(vals.data(), vals.size() * 4);
                auto qb = b.adopt(q.data(), q.size() * 4), ob = b.alloc(rows * 2 * qw * 4);
                auto st = b.kv_alloc(1, n_head_kv, head_dim, 6400, kt, kt);
                infer::BlockPool pool;
                pool.configure(st->max_blocks());
                infer::KVSequence s1(&pool, b.kv_layout().block_tokens), s2(&pool, b.kv_layout().block_tokens);
                for (infer::KVSequence* s : {&s1, &s2}) {
                    if (!hist) continue;
                    s->prepare(hist);
                    const KVView h = s->view(st.get());
                    const size_t at = s == &s1 ? 0 : (hist + rows) * kvw;
                    b.kv_write(0, &h, 1, {kb.get(), at}, {vb.get(), at});
                    s->commit();
                }
                s1.prepare(rows);
                s2.prepare(rows);
                const KVView v[2] = {s1.view(st.get()), s2.view(st.get())};
                std::vector<float> kr, vr;
                for (size_t sq = 0; sq < 2; ++sq) {
                    const size_t at = sq * (hist + rows) * kvw + hist * kvw;
                    kr.insert(kr.end(), keys.begin() + at, keys.begin() + at + rows * kvw);
                    vr.insert(vr.end(), vals.begin() + at, vals.begin() + at + rows * kvw);
                }
                auto krb = b.adopt(kr.data(), kr.size() * 4), vrb = b.adopt(vr.data(), vr.size() * 4);
                b.kv_write(0, v, 2, {krb.get(), 0}, {vrb.get(), 0});
                if (k == 0) gpu_take_launches(b);
                b.attention({qb.get(), 0}, 0, v, 2, {ob.get(), 0}, n_head, n_head_kv, head_dim);
                out[k] = read(b, *ob, rows * 2 * qw);
                if (k == 0) {
                    const auto ran = gpu_take_launches(b);
                    const std::string body = head_dim == 256 ? "llmx_attention_vec256" : "llmx_attention_vec";
                    require(ran.count(body) || ran.count(body + "_major"), "attention of heads " + std::to_string(head_dim) + " wide runs the per-row body");
                    // The first sequence alone gives its rows' bits.
                    auto o1 = b.alloc(rows * qw * 4);
                    b.attention({qb.get(), 0}, 0, v, 1, {o1.get(), 0}, n_head, n_head_kv, head_dim);
                    require(std::memcmp(read(b, *o1, rows * qw).data(), out[0].data(), rows * qw * 4) == 0,
                            "attention of a sequence alone gives its rows beside another, bit for bit");
                }
                s1.abort();
                s2.abort();
            }
            close(out[0], out[1], std::string("attention, heads ") + std::to_string(head_dim) + " wide, " + kv_type_name(kt) + " cache, history " + std::to_string(hist) + ", two sequences, against the CPU");
        }
}

// moe_step of one generated row in the int8 and f16 classes: on a 64-lane device with the dot module, three launches (llmx_moe_step_*) whose every output is the bits of the base's ops (Backend::moe_step).
// Flash-Next's shape and narrower ones, other expert and pick counts, Q8_0 shared experts and K-quant shared experts of the routed types; the router sends every pick to the first `few` experts, so only theirs are filled.

// The fused gate+up ("up") or down ("down") a routed type takes (kernels/int16_moe_step.h, LLMX_STEP_UP_CN and LLMX_STEP_DOWN_CN).
std::string step_name(const char* part, uint32_t type) {
    std::string n = std::string("llmx_moe_step_") + part + "_" + quant::storage_type(type)->name;
    for (char& ch : n) ch = char(std::tolower(ch));
    return n;
}
// Launches with the fused step's chain-count builds (_c2, _c4; kernels/int16_moe_step.h, LLMX_STEP) under their one-chain names.
std::map<std::string, size_t> one_chain(const std::map<std::string, size_t>& launches) {
    std::map<std::string, size_t> m;
    for (const auto& [key, n] : launches) {
        std::string name = key;
        for (const char* c : {"_c2", "_c4"})
            if (const size_t at = name.find(c); name.rfind("llmx_moe_step_", 0) == 0 && at != std::string::npos) name.erase(at, 3);
        m[name] += n;
    }
    return m;
}

void moe_step_bits(Backend& g) {
    const auto live = g.take_kernel_paths().live;
    const bool down640 = std::find(live.begin(), live.end(), "moe_down:3") != live.end();
    const size_t few = 24;
    // The build compiles the dot module for gfx906 alone (CMakeLists.txt, int16dot).
    const bool fused = rocm_device(used[0]).arch.rfind("gfx906", 0) == 0 && rocm_device(used[0]).caps.subgroup_size == 64;
    struct Shape {
        size_t nin, ne, k;
    };
    const Shape shapes[] = {{2560, 512, 10}, {1280, 512, 10}, {2560, 128, 10}, {2560, 512, 6}, {1280, 64, 4}, {2048, 256, 8}};
    // The route launches of any build, the one-row build of 256 experts (llmx_moe_step_route_j4) among them.
    const auto routes = [](const std::map<std::string, size_t>& l) {
        size_t n = 0;
        for (const auto& [name, count] : l)
            if (name.rfind("llmx_moe_step_route", 0) == 0) n += count;
        return n;
    };
    for (const Shape& shape : shapes) {
        const size_t nin = shape.nin, ne = shape.ne, k = shape.k;
        // One row of 256 experts with an F32 router and row gate takes the route's one-row build.
        const std::string route = ne == 256 ? "llmx_moe_step_route_j4" : "llmx_moe_step_route";
        const std::vector<float> h = row_classes::values(nin, 171), rgw = row_classes::values(nin, 172, 0.01f);
        double hh = 0;
        for (float v : h) hh += double(v) * v;
        std::vector<float> router(ne * nin);
        for (size_t e = 0; e < ne; ++e) {
            const double score = e < few ? 1.0 + 0.17 * double((e * 7) % few) : -10.0;
            for (size_t i = 0; i < nin; ++i) router[e * nin + i] = float(h[i] * score / hh);
        }
        const std::vector<float> zero(nin, 0.0f);
        auto hb = g.adopt(h.data(), nin * 4), rb = g.adopt(router.data(), router.size() * 4), gb = g.adopt(rgw.data(), nin * 4), zb = g.adopt(zero.data(), nin * 4);
        // h in host memory, which the fused step refuses, since its twin would take the slot the routed act's twin takes.
        BufferPtr hhost = g.alloc(nin * 4, Memory::host_visible);
        g.write(*hhost, 0, h.data(), nin * 4);
        const auto stack = [&](uint32_t type, size_t width, size_t rows, uint32_t seed) {
            const std::vector<uint8_t> m = type == quant::GGML_TYPE_Q8_0 ? q8_matrix(width, few * rows, seed) : typed_matrix(type, width, few * rows, seed);
            BufferPtr b = g.alloc(quant::row_bytes(type, width, ne * rows));
            g.write(*b, 0, m.data(), m.size());
            return b;
        };
        // At Flash-Next's shape also odd block counts, 17 and 5 (its member's width at --tensor-width 4), which the fused step takes unless the routed down is Q8_0.
        const bool flash = nin == 2560 && ne == 512 && k == 10;
        // At Qwen3.6-35B-A3B's shape the widths of whole Q5_K blocks, 16 lane units and 8.
        std::vector<size_t> widths = nin == 2048 ? std::vector<size_t>{512, 256, 128} : std::vector<size_t>{320, 640};
        if (flash) widths.insert(widths.end(), {544, 160});
        for (const size_t ff : widths)
            for (const uint32_t gt : {quant::GGML_TYPE_Q4_K, quant::GGML_TYPE_Q5_K, quant::GGML_TYPE_Q6_K, quant::GGML_TYPE_Q4_0, quant::GGML_TYPE_Q5_1, quant::GGML_TYPE_Q8_0, quant::GGML_TYPE_IQ2_XXS})
                for (const uint32_t dt : {quant::GGML_TYPE_Q5_1, quant::GGML_TYPE_Q8_0, quant::GGML_TYPE_Q5_K, quant::GGML_TYPE_Q6_K, quant::GGML_TYPE_Q4_0, quant::GGML_TYPE_Q4_K, quant::GGML_TYPE_IQ2_S, quant::GGML_TYPE_IQ3_S})
                    for (const bool typed_shared : {false, true})
                        for (const Dtype dtype : {Dtype::int8, Dtype::f16}) {
                            // IQ2_XXS experts with an IQ2_S or IQ3_S down stand beside a Q5_K and Q6_K shared expert, Qwen3.6-35B-A3B UD-IQ2_XXS's layer, at the one shape its builds hold.
                            const bool pair = gt == quant::GGML_TYPE_IQ2_XXS, iq_down = dt == quant::GGML_TYPE_IQ2_S || dt == quant::GGML_TYPE_IQ3_S;
                            if (pair != iq_down || (pair && (nin != 2048 || ff != 512 || !typed_shared || dtype != Dtype::int8))) continue;
                            if ((ff == 544 || ff == 160) && gt != quant::GGML_TYPE_Q4_K) continue;
                            // Four blocks (ff 128) for the Q8_0 down alone, whose 16-lane build then holds half blocks past the row.
                            if (ff == 128 && dt != quant::GGML_TYPE_Q8_0) continue;
                            // A down's rows hold whole blocks of its type, so a K-type down has no row of 320 or 640 values in any file.
                            if (ff % quant::storage_type(dt)->block_size) continue;
                            // The gates beyond Q4_K and Q5_K with one down each, which bounds the test's time.
                            if (!pair && gt != quant::GGML_TYPE_Q4_K && gt != quant::GGML_TYPE_Q5_K && dt != quant::GGML_TYPE_Q6_K && (gt != quant::GGML_TYPE_Q8_0 || dt != gt)) continue;
                            // A shared expert of the routed types, Qwen4's K-quant layers, at both classes; Q8_0's at f16 under Q8_0 experts, and once under Q4_K ones, which runs the base's ops.
                            const auto k_type = [](uint32_t t) { return t == quant::GGML_TYPE_Q4_K || t == quant::GGML_TYPE_Q5_K || t == quant::GGML_TYPE_Q6_K; };
                            if (typed_shared ? !pair && !(k_type(gt) && k_type(dt)) : dtype == Dtype::f16 && gt != quant::GGML_TYPE_Q4_K && gt != quant::GGML_TYPE_Q8_0) continue;
                            if (dt == quant::GGML_TYPE_Q4_K && gt != quant::GGML_TYPE_Q4_K) continue;
                            const std::string at = std::to_string(nin) + " wide, " + std::to_string(k) + " of " + std::to_string(ne) + " experts, " + quant::storage_type(gt)->name +
                                                   " gate and up, " + quant::storage_type(dt)->name + " down, ff " + std::to_string(ff) +
                                                   (pair ? ", Q5_K and Q6_K shared" : typed_shared ? ", shared of the routed types" : ", Q8_0 shared") + (dtype == Dtype::f16 ? ", f16" : ", int8");
                            const BufferPtr wg = stack(gt, nin, ff, 173), wu = stack(gt, nin, ff, 174), wd = stack(dt, ff, nin, 175);
                            const uint32_t sgt = pair ? quant::GGML_TYPE_Q5_K : typed_shared ? gt : quant::GGML_TYPE_Q8_0, sdt = pair ? quant::GGML_TYPE_Q6_K : typed_shared ? dt : quant::GGML_TYPE_Q8_0;
                            const std::vector<uint8_t> sg = typed_shared ? typed_matrix(sgt, nin, ff, 176) : q8_matrix(nin, ff, 176), su = typed_shared ? typed_matrix(sgt, nin, ff, 177) : q8_matrix(nin, ff, 177),
                                                       sd = typed_shared ? typed_matrix(sdt, ff, nin, 178) : q8_matrix(ff, nin, 178);
                            auto sgb = g.adopt(sg.data(), sg.size()), sub = g.adopt(su.data(), su.size()), sdb = g.adopt(sd.data(), sd.size());
                            struct Out {
                                BufferPtr scores, ids, weights, gate, up, act, sgate, sup, sact, rg, y;
                                std::vector<RowRun> scratch;
                            };
                            const auto outs = [&] {
                                return Out{g.alloc(ne * 4), g.alloc(k * 4), g.alloc(k * 4), g.alloc(k * ff * 4), g.alloc(k * ff * 4), g.alloc(k * ff * 4), g.alloc(ff * 4),
                                           g.alloc(ff * 4), g.alloc(ff * 4), g.alloc(4), g.alloc(nin * 4), {}};
                            };
                            // The base's outputs, then the step's with h's twin kept, with it not kept, and with h in host memory.
                            Out o[4] = {outs(), outs(), outs(), outs()};
                            MoeShared sh[4];
                            MoeStep st[4];
                            for (int a = 0; a < 4; ++a) {
                                sh[a] = MoeShared{Projection{{sgt, {sgb.get(), 0}}, {o[a].sgate.get(), 0}, ff},
                                                  Projection{{sgt, {sub.get(), 0}}, {o[a].sup.get(), 0}, ff}, {sdt, {sdb.get(), 0}}, {o[a].sact.get(), 0},
                                                  Projection{{quant::GGML_TYPE_F32, {gb.get(), 0}}, {o[a].rg.get(), 0}, 1}};
                                st[a] = MoeStep{Projection{{quant::GGML_TYPE_F32, {rb.get(), 0}}, {o[a].scores.get(), 0}, ne}, k, backend::RouteRule::softmax(true), {o[a].ids.get(), 0},
                                                {o[a].weights.get(), 0}, Projection{{gt, {wg.get(), 0}}, {o[a].gate.get(), 0}, ff}, Projection{{gt, {wu.get(), 0}}, {o[a].up.get(), 0}, ff},
                                                {dt, {wd.get(), 0}}, {o[a].act.get(), 0}, &sh[a], zb.get(), &o[a].scratch};
                            }
                            // A prompt's one-row tail is a prompt row, which the fused step does not give, so it runs the base's ops; the host arm below writes o[3] again.
                            const RowRun tail[1] = {{1, 64}};
                            gpu_take_launches(g);
                            g.moe_step(st[3], {hb.get(), 0}, {o[3].y.get(), 0}, nin, 1, {tail, 1}, dtype);
                            require(!routes(gpu_take_launches(g)), "a prompt's one-row tail runs the base's ops, " + at);
                            const RowRun decode[1] = {{1, 1}};
                            gpu_take_launches(g);
                            g.Backend::moe_step(st[0], {hb.get(), 0}, {o[0].y.get(), 0}, nin, 1, {decode, 1}, dtype);
                            const auto base = gpu_take_launches(g);
                            (void)g.take_kernel_paths();
                            g.moe_step(st[1], {hb.get(), 0}, {o[1].y.get(), 0}, nin, 1, {decode, 1}, dtype);
                            const auto step = one_chain(gpu_take_launches(g));
                            const bool refused = g.take_kernel_paths().fallbacks.count("fused_step");
                            // A write forgets every kept twin, so the route launch makes h's.
                            g.write(*hb, 0, h.data(), nin * 4);
                            gpu_take_launches(g);
                            g.moe_step(st[2], {hb.get(), 0}, {o[2].y.get(), 0}, nin, 1, {decode, 1}, dtype);
                            const auto unkept = gpu_take_launches(g);
                            g.moe_step(st[3], {hhost.get(), 0}, {o[3].y.get(), 0}, nin, 1, {decode, 1}, dtype);
                            const auto host = gpu_take_launches(g);
                            // A walk GLU launch forms the act without keeping the gate and up products, so the base's act then leaves them unwritten.
                            bool glued = false;
                            for (const auto& [name, n] : base) glued = glued || (name.size() > 4 && name.compare(name.size() - 4, 4, "_glu") == 0);
                            size_t base_steps = 0, twins = 0;
                            for (const auto& [name, n] : base) base_steps += name.rfind("llmx_moe_step", 0) == 0 ? n : 0;
                            for (const auto& [name, n] : unkept) twins += name.rfind("llmx_twin", 0) == 0 ? n : 0;
                            require(base_steps == 0, "the base's moe_step launches no fused kernel, " + at);
                            // The f16 class's builds carry the int16 twin's suffix.
                            // A Q4_K or Q6_K down of one-block rows (ff 256) with a typed shared expert at int8 takes the thread-a-row build, llmx_moe_step_down1_<type>, and a Q4_K or Q5_K one at f16 the 8-lane team build of the same name and suffix.
                            const bool rows1 = typed_shared && ff == 256 && (dtype == Dtype::int8 ? k <= 8 && (dt == quant::GGML_TYPE_Q4_K || dt == quant::GGML_TYPE_Q6_K) : dt == quant::GGML_TYPE_Q4_K || dt == quant::GGML_TYPE_Q5_K);
                            // A Q8_0 down of at most 8 blocks and 8 picks with a Q8_0 shared expert at int8 takes the 16-lane build, llmx_moe_step_down_q8_0_p16, with the base's bits checked below.
                            const bool q51 = dtype == Dtype::int8 && !typed_shared && dt == quant::GGML_TYPE_Q5_1 && ff == 640 && nin == 2560 && k == 10;
                            const bool q8_down = dtype == Dtype::int8 && !typed_shared && dt == quant::GGML_TYPE_Q8_0;
                            const bool p16 = q8_down && ff <= 256 && k <= 8;
                            const bool four = q8_down && down640 && nin == 2560 && ff == 640 && k == 10;
                            // A Q8_0 gate and up 2048 wide with a Q8_0 shared expert at int8 takes the two-rows-a-wave build, llmx_moe_step_up_q8_0_n, with the base's bits checked below.
                            const bool q8n = dtype == Dtype::int8 && !typed_shared && gt == quant::GGML_TYPE_Q8_0 && nin == 2048;
                            const bool q4 = dtype == Dtype::int8 && !typed_shared && gt == quant::GGML_TYPE_Q4_K && nin == 2560 && ff == 640 && k == 10;
                            // Q8_0 experts 2048 wide with a Q8_0 shared one at f16 take the walk's builds, whose rows hold the int16 twin as byte planes, the down by whether its row fits half a wave.
                            const bool walk = dtype == Dtype::f16 && !typed_shared && gt == quant::GGML_TYPE_Q8_0 && dt == gt && nin == 2048;
                            const std::string up = pair ? step_name("up", gt) + "_q5_k" : walk ? "llmx_moe_step_up_q8_0_walk4" : q4 ? "llmx_moe_step_up_q4_k_640" : q8n ? step_name("up", gt) + "_n" : step_name("up", gt) + (dtype == Dtype::f16 ? "16" : ""),
                                              down = pair ? step_name("down", dt) + "_q6_k" : walk ? ff <= 256 ? "llmx_moe_step_down_q8_0_walk1_short" : "llmx_moe_step_down_q8_0_walk1" : q51 ? "llmx_moe_step_down_q5_1_640" : rows1 ? step_name("down1", dt) + (dtype == Dtype::f16 ? "16" : "") : step_name("down", dt) + (p16 ? "_p16" : four ? "_640" : dtype != Dtype::f16 ? "" : dt == quant::GGML_TYPE_Q6_K && ff == 512 ? "16_512" : "16");
                            // An odd block count runs the base's ops under a routed Q8_0 down, and so does a step at f16 with a Q8_0 shared expert that the walk's builds do not take.
                            if (fused && (ff / 32 % 2 == 0 || dt != quant::GGML_TYPE_Q8_0) && (dtype == Dtype::int8 || typed_shared || walk)) {
                                require(step.size() == 3 && step.count(route) && (step.count(up) || (!q8n && !walk && step.count(up + "_w"))) && step.count(down), "moe_step is the three fused launches, " + at);
                                require(unkept.size() == 3 && unkept.count(route) && twins == 0, "with h's twin not kept the route launch makes it, " + at);
                                require(!refused, "a step the fused kernels take counts no refusal, " + at);
                            } else {
                                require(refused == fused, "a step the fused kernels refuse is counted, " + at);
                                require(!routes(step) && !routes(unkept), "a step the fused kernels do not hold runs the base's ops, " + at);
                            }
                            require(!routes(host), "a step of h in host memory runs the base's ops, " + at);
                            const std::vector<float> ids = read(g, *o[0].ids, k);
                            bool picked = true;
                            for (float v : ids) {
                                uint32_t u;
                                std::memcpy(&u, &v, 4);
                                picked = picked && u < few;
                            }
                            require(picked, "the router picks among the filled experts, " + at);
                            for (int a = 1; a < 4; ++a) {
                                const std::string of = std::string(a == 1 ? "" : a == 2 ? "h's twin not kept, " : "h in host memory, ") + at;
                                require(same(ids, read(g, *o[a].ids, k)), "the step's picks are the base's, " + of);
                                require(same(read(g, *o[0].weights, k), read(g, *o[a].weights, k)), "the step's weights are the base's, " + of);
                                require(same(read(g, *o[0].scores, ne), read(g, *o[a].scores, ne)), "the step's router scores are the base's, " + of);
                                require(same(read(g, *o[0].rg, 1), read(g, *o[a].rg, 1)), "the step's row gate is the base's, " + of);
                                require(glued || (same(read(g, *o[0].gate, k * ff), read(g, *o[a].gate, k * ff)) && same(read(g, *o[0].up, k * ff), read(g, *o[a].up, k * ff))),
                                        "the step's routed gate and up are the base's, " + of);
                                require(same(read(g, *o[0].act, k * ff), read(g, *o[a].act, k * ff)), "the step's routed act is the base's, " + of);
                                require(same(read(g, *o[0].sact, ff), read(g, *o[a].sact, ff)), "the step's shared act is the base's, " + of);
                                require(same(read(g, *o[0].y, nin), read(g, *o[a].y, nin)), "the step's output is the base's, " + of);
                            }
                            // A step the fused kernels do not compute, a clamped SiLU or another score, runs the base's ops, which ROCm implements, and launches no fused kernel.
                            MoeStep clamped = st[1], scored = st[1];
                            clamped.glu.limit = 7.0f;
                            scored.rule = backend::RouteRule::sqrt_softplus({}, 1.0f, true);
                            gpu_take_launches(g);
                            g.moe_step(clamped, {hb.get(), 0}, {o[1].y.get(), 0}, nin, 1, {decode, 1}, dtype);
                            require(!routes(gpu_take_launches(g)), "a clamped moe_step runs the base's ops, " + at);
                            g.moe_step(scored, {hb.get(), 0}, {o[1].y.get(), 0}, nin, 1, {decode, 1}, dtype);
                            require(!routes(gpu_take_launches(g)), "a sqrt_softplus moe_step runs the base's ops, " + at);
                            // A per-row bias (a -vl file's image rows) runs the base's ops, so no fused route reads one bias for every row.
                            std::vector<float> bias(ne);
                            for (size_t e = 0; e < ne; ++e) bias[e] = 0.01f * float(e % 7);
                            const BufferPtr bb = g.alloc(ne * 4);
                            g.write(*bb, 0, bias.data(), ne * 4);
                            MoeStep strided = st[1];
                            strided.rule = backend::RouteRule::sqrt_softplus({bb.get(), 0}, 1.0f, true);
                            strided.rule.bias_stride = ne;
                            g.moe_step(strided, {hb.get(), 0}, {o[1].y.get(), 0}, nin, 1, {decode, 1}, dtype);
                            require(!routes(gpu_take_launches(g)), "a moe_step with a per-row bias runs the base's ops, " + at);
                        }
    }
}

// The cache's waves against the host reference wave (expert_wave_twin.hpp): views whose keys stay in registers and views scanned at every take, alone and as a pool's second layer, with one row, with three requests' and with a prompt's.
// Then a lend and its return over a pool of two layers, word for word, with a step over the grown view between them.
void expert_wave_twins(Backend& g) {
    if (!g.caches_experts()) return;
    for (size_t view : {size_t(200), size_t(256), size_t(257), size_t(300)})
        for (bool pool : {false, true})
            for (size_t rows : {size_t(1), wave_twin::kReplying, size_t(32)}) {
                gpu_take_launches(g);
                wave_twin::run(g, rows, view, pool, Dtype::int8, require);
                require(gpu_take_launches(g).count("llmx_expert_wave") == 1, "an expert cache wave twin step did not run llmx_expert_wave");
            }
    gpu_take_launches(g);
    wave_twin::lend_run(g, Dtype::int8, require);
    require(gpu_take_launches(g).count("llmx_expert_lend") == 1, "an expert lend twin did not run llmx_expert_lend");
    wave_twin::lend_run(g, Dtype::int8, require, true);
    require(gpu_take_launches(g).count("llmx_expert_keep") == 1, "a close that keeps experts did not run llmx_expert_keep");
    for (Dtype dtype : {Dtype::f16, Dtype::int8}) wave_twin::paused(g, dtype, require);
}


// The guess kernels against the rule in doubles.
// Each rank's expert scores as the host's of that rank does to a tolerance, a launch repeats its bits, and a residual without a usable scale makes a record of no expert and leaves the next one alone.
void expert_guess_ids(Backend& g) {
    if (!g.caches_experts()) return;
    // The backend's ring, whose reader takes the records, comes with its first cached step.
    wave_twin::run(g, 1, 200, false, Dtype::int8, require);
    struct Shape {
        size_t nin, ne, streams;
        backend::RouteRule::Score score;
        bool bias;
    };
    for (const Shape& s : {Shape{5120, 384, 4, backend::RouteRule::Score::sqrt_softplus, true}, Shape{2048, 256, 1, backend::RouteRule::Score::softmax, false}, Shape{1000, 100, 4, backend::RouteRule::Score::sigmoid, true}}) {
        const size_t width = s.nin * s.streams;
        const std::vector<float> router = row_classes::values(s.ne * s.nin, 301, 0.02f), norm = row_classes::values(s.nin, 302, 0.5f), fn = row_classes::values(s.streams * width, 303, 0.01f), base = {0.3f, -0.4f, 0.1f, -1.0f}, scale = {0.7f};
        std::vector<float> bias = row_classes::values(s.ne, 304, 0.05f);
        std::vector<uint16_t> packed(router.size());
        for (size_t i = 0; i < router.size(); ++i) packed[i] = f32_to_bf16(router[i]);
        const auto up = [&](const void* p, size_t n) { BufferPtr b = g.alloc(n, Memory::device); g.write(*b, 0, p, n); return b; };
        const BufferPtr w = up(packed.data(), packed.size() * 2), nb = up(norm.data(), norm.size() * 4), fb = up(fn.data(), fn.size() * 4), bb = up(base.data(), 16), sb = up(scale.data(), 4), eb = up(bias.data(), bias.size() * 4);
        format::ReadQueue reads;
        backend::ExpertTier tier(4096, 1, 0, [] { return std::optional<size_t>(); }, reads);
        const size_t stride[3] = {1024, 1024, 1024};
        for (int l = 0; l < 3; ++l) tier.add_layer(s.ne, 2, stride, {}, {});
        backend::ExpertAhead a;
        a.router = {quant::GGML_TYPE_BF16, {w.get(), 0}}, a.experts = s.ne, a.streams = s.streams, a.norm = {nb.get(), 0}, a.score = s.score;
        if (s.bias) a.bias = {eb.get(), 0};
        if (s.streams > 1) a.fn = {fb.get(), 0}, a.base = {bb.get(), 0}, a.scale = {sb.get(), 0};
        a.eps = 1e-6f, a.mix_eps = 0.1f, a.layer = 2, a.guesses = 5, a.line = g.alloc(backend::ExpertRecord::kBytes, Memory::host_coherent);
        std::memset(const_cast<void*>(a.line->host_ptr()), 0, backend::ExpertRecord::kBytes);
        backend::ExpertSlots c{};
        c.tier = &tier, c.tier_layer = 0, c.n_expert = s.ne, c.next = &a, c.coming = 1;
        uint64_t pass = 0;
        const auto guess = [&](const std::vector<float>& x, size_t rows) {
            const BufferPtr xb = up(x.data(), x.size() * 4);
            const uint64_t from = ++pass;
            tier.begin_pass(from, false);
            gpu_take_launches(g);
            rocm_guess_experts(g, c, {xb.get(), 0}, from, s.nin, rows);
            const auto ran = gpu_take_launches(g);
            require(ran.count("llmx_expert_guess_bf16"), "a guess the kernel takes did not run it");
            g.wait(g.submit());
            const auto r = backend::ExpertRecord::read((const uint64_t*)a.line->host_ptr(), from);
            require(r.has_value(), "a guess left no record of its step");
            return r.value_or(backend::ExpertRecord{});
        };
        std::vector<std::vector<double>> score;  // host's last call's, by row and expert
        const auto host = [&](const std::vector<float>& x, size_t rows) {
            score.assign(rows, std::vector<double>(s.ne));
            for (size_t r = 0; r < rows; ++r) {
                const float* row = x.data() + r * width;
                double q = 0, m = 0;
                for (size_t i = 0; i < width; ++i) q += double(row[i]) * row[i];
                const double unit = 1 / std::sqrt(q / double(width) + 1e-6);
                std::vector<double> u(s.nin, 0.0);
                for (size_t j = 0; j < s.streams; ++j) {
                    double dot = 0;
                    for (size_t i = 0; i < width; ++i) dot += double(fn[j * width + i]) * row[i];
                    const double pre = s.streams > 1 ? 1 / (1 + std::exp(-(dot * unit * scale[0] + base[j]))) + 0.1f : 1;
                    for (size_t i = 0; i < s.nin; ++i) u[i] += pre * row[j * s.nin + i];
                }
                for (const double v : u) m += v * v;
                const double rms = std::sqrt(m / double(s.nin) + 1e-6);
                for (size_t e = 0; e < s.ne; ++e) {
                    double v = 0;
                    for (size_t i = 0; i < s.nin; ++i) v += double(bf16_to_f32(packed[e * s.nin + i])) * u[i] * norm[i];
                    v /= rms;
                    score[r][e] = (s.score == backend::RouteRule::Score::softmax ? v : s.score == backend::RouteRule::Score::sigmoid ? 1 / (1 + std::exp(-v)) : std::sqrt(std::log1p(std::exp(v)))) + (s.bias ? bias[e] : 0);
                }
            }
            if (rows == 1) return score[0];
            std::vector<double> sum(s.ne, 0.0);
            for (const std::vector<double>& one : score) {
                std::vector<size_t> order(s.ne);
                std::iota(order.begin(), order.end(), size_t(0));
                std::sort(order.begin(), order.end(), [&](size_t i, size_t j) { return one[i] > one[j]; });
                for (size_t q = 0; q < 8; ++q) sum[order[q]] += s.score == backend::RouteRule::Score::softmax ? std::exp(one[order[q]] - one[order[0]]) : one[order[q]];
            }
            return sum;
        };
        // The half a record holds beside its expert i.
        const auto told = [](const backend::ExpertRecord& r, size_t i) { return f16_to_f32(uint16_t(r.word[4 + i / 4] >> i % 4 * 16)); };
        for (const size_t rows : {size_t(1), size_t(4), size_t(8)}) {
            const std::vector<float> x = row_classes::values(rows * width, 305 + rows, 3.0f);
            const backend::ExpertRecord r = guess(x, rows);
            const std::vector<double> want = host(x, rows);
            std::vector<double> top = want;
            std::sort(top.begin(), top.end(), std::greater<double>());
            const std::string at = "a guess of " + std::to_string(rows) + " rows of " + std::to_string(s.nin) + " by " + std::to_string(s.ne);
            require(r.n() == 8 && r.rows() == rows && r.target() == 2 && r.distance() == 2, at + " wrote a wrong header");
            double worst = 0;
            for (size_t i = 0; i < r.n(); ++i) worst = std::max({worst, r.id(i) < s.ne ? std::abs(want[r.id(i)] - top[i]) : 1e9, std::abs(double(told(r, i)) - top[i]) - std::abs(top[i]) * 1e-3});
            require(worst < 2e-3 * double(rows), at + " is " + std::to_string(worst) + " from the host's scores");
            // Each row's own experts, from which the planner forecasts, lie as near to that row's.
            worst = 0;
            for (size_t row = 0; row < rows; ++row) {
                std::vector<double> own = score[row];
                std::sort(own.begin(), own.end(), std::greater<double>());
                for (size_t i = 0; i < 8; ++i) worst = std::max(worst, r.row_id(row, i) < s.ne ? std::abs(score[row][r.row_id(row, i)] - own[i]) : 1e9);
            }
            require(worst < 2e-3, at + " names a row's own experts " + std::to_string(worst) + " from the host's scores");
            for (const float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), 1e30f}) {
                std::vector<float> y = x;
                for (size_t i = bad == 1e30f ? 0 : width - 1; i < width; ++i) y[i] = bad;
                const backend::ExpertRecord none = guess(y, rows);
                require(none.n() == 0, at + " with a value of " + std::to_string(bad) + " named an expert");
            }
            const backend::ExpertRecord again = guess(x, rows);
            require(std::equal(again.word + 1, again.word + gpu_shape::kGuessWords, r.word + 1), at + " did not repeat its bits after refused ones");
            std::vector<float> small = x;
            for (float& v : small) v *= 0x1p-10f;
            const backend::ExpertRecord tiny = guess(small, rows);
            const std::vector<double> wt = host(small, rows);
            top = wt, std::sort(top.begin(), top.end(), std::greater<double>());
            double off = tiny.n() == 8 ? 0 : 1e9;
            for (size_t i = 0; i < tiny.n(); ++i) off = std::max(off, std::abs(wt[tiny.id(i)] - top[i]));
            require(off < 2e-3 * double(rows), at + " of small values is " + std::to_string(off) + " from the host's scores");
        }
        // Where the tier forecasts from records, one step guesses every coming layer it was given, and the planner reads each of them.
        backend::ExpertAhead both[2] = {a, a};
        both[0].layer = 1, both[1].guesses = 0, both[1].line = g.alloc(backend::ExpertRecord::kBytes, Memory::host_coherent);
        std::memset(const_cast<void*>(both[1].line->host_ptr()), 0, backend::ExpertRecord::kBytes);
        c.next = both, c.coming = 2, c.foretells = true;
        const uint64_t from = ++pass;
        tier.begin_pass(from, false);
        gpu_take_launches(g);
        const BufferPtr xb = up(row_classes::values(4 * width, 309, 3.0f).data(), 4 * width * sizeof(float));
        rocm_guess_experts(g, c, {xb.get(), 0}, from, s.nin, 4);
        auto ran = gpu_take_launches(g);
        g.wait(g.submit());
        tier.settle();
        const backend::ExpertTier::Counts counts = tier.counts();
        require(ran["llmx_expert_guess_bf16"] == 2 && counts.told_plans == 1 && !counts.told_lost && counts.timely[1].in_time >= 8 && counts.timely[2].in_time >= 8 && !counts.product_ns, "a step that forecasts two layers did not give the planner both records");
        g.sync();
    }
}

// DeepSeek's guess under a forced bound of resident workgroups: below its blocks llmx_expert_guess_mix runs before it, counted as guess_resident, at or past them not, and 1 and 8 rows give an unbounded launch's bits either way.
// The guesses of one launch also run beside another stream's products that do not spin, under an armed barrier deadline whose fault fails the check; both times are printed.
void expert_guess_resident(Backend& g) {
    if (!g.caches_experts()) return;
    wave_twin::run(g, 1, 200, false, Dtype::int8, require);
    const size_t nin = 5120, ne = 384, streams = 4, width = nin * streams, blocks = gpu_shape::guess_blocks(unsigned(nin), unsigned(ne), gpu_caps(g).subgroup_size);
    const std::vector<float> router = row_classes::values(ne * nin, 311, 0.02f), norm = row_classes::values(nin, 312, 0.5f), fn = row_classes::values(streams * width, 313, 0.01f), base = {0.3f, -0.4f, 0.1f, -1.0f}, scale = {0.7f};
    std::vector<uint16_t> packed(router.size());
    for (size_t i = 0; i < router.size(); ++i) packed[i] = f32_to_bf16(router[i]);
    const auto up = [&](const void* p, size_t n) { BufferPtr b = g.alloc(n, Memory::device); g.write(*b, 0, p, n); return b; };
    const BufferPtr w = up(packed.data(), packed.size() * 2), nb = up(norm.data(), nin * 4), fb = up(fn.data(), fn.size() * 4), bb = up(base.data(), 16), sb = up(scale.data(), 4);
    format::ReadQueue reads;
    backend::ExpertTier tier(4096, 1, 0, [] { return std::optional<size_t>(); }, reads);
    const size_t stride[3] = {1024, 1024, 1024};
    for (int l = 0; l < 3; ++l) tier.add_layer(ne, 2, stride, {}, {});
    backend::ExpertAhead a;
    a.router = {quant::GGML_TYPE_BF16, {w.get(), 0}}, a.experts = ne, a.streams = streams, a.norm = {nb.get(), 0}, a.score = backend::RouteRule::Score::sqrt_softplus;
    a.fn = {fb.get(), 0}, a.base = {bb.get(), 0}, a.scale = {sb.get(), 0};
    a.eps = 1e-6f, a.mix_eps = 0.1f, a.layer = 2, a.guesses = 5, a.line = g.alloc(backend::ExpertRecord::kBytes, Memory::host_coherent);
    std::memset(const_cast<void*>(a.line->host_ptr()), 0, backend::ExpertRecord::kBytes);
    backend::ExpertSlots c{};
    c.tier = &tier, c.tier_layer = 0, c.n_expert = ne, c.next = &a, c.coming = 1;
    const BufferPtr x1 = up(row_classes::values(width, 314, 3.0f).data(), width * 4), x8 = up(row_classes::values(8 * width, 315, 3.0f).data(), 8 * width * 4);
    const uint64_t* line = (const uint64_t*)a.line->host_ptr();
    // `n` guesses alternating 1 and 8 rows with no wait between them, then the last one's record; and its launches, by the witness.
    size_t mixes = 0;
    uint64_t pass = 0;
    const auto guess = [&](size_t n, size_t& ran) {
        gpu_take_launches(g);
        uint64_t from = 0;
        for (size_t i = 0; i < n; ++i) {
            tier.begin_pass(from = ++pass, false);
            rocm_guess_experts(g, c, {(i % 2 ? x8 : x1).get(), 0}, from, nin, i % 2 ? 8 : 1);
        }
        g.wait(g.submit());
        const auto launches = gpu_take_launches(g);
        const auto of = [&](const char* k) { const auto it = launches.find(k); return it == launches.end() ? size_t(0) : size_t(it->second); };
        ran = of("llmx_expert_guess_bf16"), mixes = of("llmx_expert_guess_mix");
        return backend::ExpertRecord::read(line, from);
    };
    size_t ran = 0;
    const auto one = guess(1, ran), eight = guess(2, ran);
    require(ran == 2 && one && eight && one->n() == 8 && eight->n() == 8, "an unbounded guess of DeepSeek's shape made no record");
    const auto same = [](const backend::ExpertRecord& r, const backend::ExpertRecord& s) { return std::equal(r.word + 2, r.word + 8, s.word + 2); };
    (void)g.take_kernel_paths();
    for (const size_t cap : {size_t(1), blocks - 1, blocks, blocks + 1}) {
        rocm_guess_cap(g, cap);
        const bool split = cap < blocks;
        for (const size_t n : {size_t(1), size_t(2), size_t(7), size_t(8)}) {
            const auto r = guess(n, ran);
            require(ran == n && mixes == (split ? n : 0) && r && same(*r, n % 2 ? *one : *eight), "back to back guesses at a bound of " + std::to_string(cap) + " for " + std::to_string(blocks) + " blocks lost their bits, or ran " + std::to_string(ran) + " and " + std::to_string(mixes) + " mixes");
        }
        const auto fell = g.take_kernel_paths().fallbacks;
        require((fell.count("guess_resident") ? fell.at("guess_resident") : 0) == (split ? 18 : 0), "guesses past their resident bound did not each count guess_resident");
    }
    // Products on another stream of the device, enough for 200 ms alone, while the guesses run.
    BackendPtr other = make_rocm_backend(used[0]);
    const size_t pin = 4096, pout = 4096, cols = 64;
    const std::vector<float> px = row_classes::values(pin * cols, 316), pv = row_classes::values(pin * pout, 317);
    auto pw = other->adopt(pv.data(), pv.size() * 4), pb = other->adopt(px.data(), px.size() * 4), py = other->alloc(pout * cols * 4);
    const auto work = [&](int calls) {
        for (int i = 0; i < calls; ++i) other->matmul({quant::GGML_TYPE_F32, {pw.get(), 0}}, {pb.get(), 0}, {py.get(), 0}, pin, pout, cols, {}, Dtype::f32);
        return other->submit();
    };
    int calls = 1;
    for (;; calls *= 2) {
        const auto t0 = std::chrono::steady_clock::now();
        other->wait(work(calls));
        if (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() >= 200) break;
    }
    rocm_device_shared(g, true);
    rocm_barrier_timeout(g, std::chrono::milliseconds(5000));
    const auto timed = [&] {
        const auto t0 = std::chrono::steady_clock::now();
        const auto r = guess(32, ran);
        require(ran == 32 && r && same(*r, *eight), "32 guesses beside another stream's products lost their bits");
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    rocm_guess_cap(g, blocks);
    const double alone = timed();
    const auto busy = work(calls);
    const double beside = timed();
    other->wait(busy);
    rocm_guess_cap(g, SIZE_MAX);
    rocm_device_shared(g, false);
    std::cout << "expert guess residency: " << blocks << " blocks, 32 guesses take " << alone << " ms alone and " << beside << " ms beside another stream's products\n";
    g.sync();
}

// A step of one or several generated rows of an expert cache whose picks are all in slots: one llmx_expert_look, the fused up and down and no wave, with the bits of the experts all on the device (docs/TESTS.md, the `step` selector).
// `mx` gives it MXFP4 experts with a Q8_0 shared expert, no row gate and a clamp of each act's own, and the other precisions Qwen3.6-35B-A3B's shape in Q4_K, the shared expert too, held to the base's ops.
struct MxStep {
    size_t nin, ff, k;
};
// `type` and `width` are the experts' type and feed-forward width at any dtype but int8, where the case has its own.
void expert_look_bits(Backend& g, size_t rows, size_t k, const MxStep* mx = nullptr, Dtype dtype = Dtype::int8, uint32_t type = quant::GGML_TYPE_Q4_K, size_t width = 512) {
    if (!(rocm_device(used[0]).arch.rfind("gfx906", 0) == 0 && rocm_device(used[0]).caps.subgroup_size == 64)) return;
    // Each stack's expert is 255 whole pages of 4 KiB, so the tier case's files can set every stack a page phase of its own; nin stays 2560, off the 2048 of llmx_moe_step_up_q8_0_n.
    const bool typed = dtype != Dtype::int8, twins = !typed || dtype == Dtype::f16;
    const size_t nin = mx ? mx->nin : typed ? 2048 : 2560, ne = mx ? 32 : typed ? 256 : 512, ff = mx ? mx->ff : typed ? width : 384, few = mx ? 12 : 24;
    const uint32_t q8 = quant::GGML_TYPE_Q8_0, et = mx ? (uint32_t)quant::GGML_TYPE_MXFP4 : typed ? type : q8, st = typed ? et : q8;
    const bool walk = typed && et == q8;
    const std::string up_name = mx ? "llmx_moe_step_up_mxfp4" : walk ? "llmx_moe_step_up_q8_0_walk4" : typed ? "llmx_moe_step_up_q4_k16" : "llmx_moe_step_up_q8_0";
    const std::string down_name = ff <= 256 ? "llmx_moe_step_down_q8_0_walk1_short" : "llmx_moe_step_down_q8_0_walk1";   // under `walk`
    const std::string of_type = std::string(" of ") + quant::storage_type(et)->name + " experts";
    std::vector<float> h = row_classes::values(rows * nin, 171);
    const std::vector<float> rgw = row_classes::values(nin, 172, 0.01f), zero(nin, 0.0f);
    // Up to 4096 wide h is the second of two gate mixes one launch norms, which leaves one kept twin of both.
    const bool pairs = mx && nin <= 4096;
    BufferPtr pair, in[2][5];
    const auto mix_pair = [&] {
        const auto item = [&](size_t i) { return backend::GateMixItem{{pair.get(), i * nin}, {in[i][0].get(), 0}, {in[i][1].get(), 0}, {in[i][2].get(), 0}, {in[i][3].get(), 0}, {in[i][4].get(), 0}}; };
        const RowRun run[1] = {{1, 1}};
        g.tanh_gate_mix({item(0), item(1)}, 1, nin, nin, nin, nin, {run, 1}, 1e-6f);
    };
    if (pairs) {
        pair = g.alloc(2 * nin * 4);
        for (size_t i = 0; i < 2; ++i)
            for (size_t j = 0; j < 5; ++j) {
                const std::vector<float> v = row_classes::values(nin, uint32_t(180 + 10 * i + j));
                in[i][j] = g.adopt(v.data(), v.size() * 4);
            }
        mix_pair();
        const std::vector<float> both = read(g, *pair, 2 * nin);
        h.assign(both.begin() + (std::ptrdiff_t)nin, both.end());
    }
    // Each row scores the first experts by an order of its own, so two rows share some picks and not all.
    std::vector<float> router(ne * nin);
    for (size_t r = 0; r < rows; ++r) {
        double hh = 0;
        for (size_t i = 0; i < nin; ++i) hh += double(h[r * nin + i]) * h[r * nin + i];
        for (size_t e = 0; e < ne; ++e) {
            const double score = e < few ? 1.0 + 0.17 * double((e * 7 + r * 5) % few) : -10.0;
            for (size_t i = 0; i < nin; ++i) router[e * nin + i] += float(h[r * nin + i] * score / hh);
        }
    }
    auto hb = g.adopt(h.data(), h.size() * 4), rb = g.adopt(router.data(), router.size() * 4), gb = g.adopt(rgw.data(), nin * 4), zb = g.adopt(zero.data(), nin * 4);
    std::vector<uint16_t> narrow(router.size());
    for (size_t i = 0; i < router.size(); ++i) narrow[i] = f32_to_bf16(router[i]);
    auto ab = g.adopt(narrow.data(), narrow.size() * 2);
    // Each stack whole on the host, the experts the router picks and as many it never picks filled, and whole on the device for the reference.
    const size_t stride[3] = {quant::row_bytes(et, nin, ff), quant::row_bytes(et, nin, ff), quant::row_bytes(et, ff, nin)};
    std::vector<uint8_t> host[3];
    BufferPtr whole[3];
    for (int i = 0; i < 3; ++i) {
        const size_t width = i < 2 ? nin : ff, outputs = 2 * few * (i < 2 ? ff : nin);
        const std::vector<uint8_t> m = et != q8 ? typed_matrix(et, width, outputs, 173 + (uint32_t)i) : q8_matrix(width, outputs, 173 + (uint32_t)i);
        host[i].assign(ne * stride[i], 0);
        std::memcpy(host[i].data(), m.data(), m.size());
        whole[i] = g.alloc(host[i].size());
        g.write(*whole[i], 0, host[i].data(), host[i].size());
    }
    const auto shared = [&](size_t width, size_t outputs, uint32_t seed) { return st != q8 ? typed_matrix(st, width, outputs, seed) : q8_matrix(width, outputs, seed); };
    const std::vector<uint8_t> sg = shared(nin, ff, 176), su = shared(nin, ff, 177), sd = shared(ff, nin, 178);
    auto sgb = g.adopt(sg.data(), sg.size()), sub = g.adopt(su.data(), su.size()), sdb = g.adopt(sd.data(), sd.size());
    struct Out {
        BufferPtr scores, ids, weights, gate, up, act, sgate, sup, sact, rg, y;
        std::vector<RowRun> scratch;
    };
    const auto outs = [&] {
        return Out{g.alloc(rows * ne * 4), g.alloc(rows * k * 4), g.alloc(rows * k * 4), g.alloc(rows * k * ff * 4), g.alloc(rows * k * ff * 4), g.alloc(rows * k * ff * 4), g.alloc(rows * ff * 4), g.alloc(rows * ff * 4), g.alloc(rows * ff * 4), g.alloc(rows * 4), g.alloc(rows * nin * 4), {}};
    };
    std::vector<float> bias(ne);
    for (size_t e = 0; e < ne; ++e) bias[e] = 0.01f * float(e % 7);
    const BufferPtr bb = g.adopt(bias.data(), ne * 4);
    float limit[2] = {};   // the routed act's clamp, then the shared one's
    const auto step = [&](Out& o, MoeShared& sh, const BufferPtr w[3]) {
        sh = MoeShared{Projection{{st, {sgb.get(), 0}}, {o.sgate.get(), 0}, ff}, Projection{{st, {sub.get(), 0}}, {o.sup.get(), 0}, ff}, {st, {sdb.get(), 0}}, {o.sact.get(), 0},
                       mx ? Projection{} : Projection{{quant::GGML_TYPE_F32, {gb.get(), 0}}, {o.rg.get(), 0}, 1}};
        sh.glu.limit = limit[1];
        MoeStep m{Projection{{quant::GGML_TYPE_F32, {rb.get(), 0}}, {o.scores.get(), 0}, ne}, k, mx ? backend::RouteRule::sqrt_softplus({bb.get(), 0}, 1.5f, true) : backend::RouteRule::softmax(true), {o.ids.get(), 0}, {o.weights.get(), 0},
                       Projection{{et, {w[0].get(), 0}}, {o.gate.get(), 0}, ff}, Projection{{et, {w[1].get(), 0}}, {o.up.get(), 0}, ff}, {et, {w[2].get(), 0}}, {o.act.get(), 0}, &sh, zb.get(), &o.scratch};
        m.glu.limit = limit[0];
        return m;
    };
    const RowRun decode[1] = {{rows, 1, true}};
    // The cache's step has two requests, whose picks count apart (ExpertSlots::picks).
    std::vector<RowRun> asks{{1, 1, true}};
    if (rows > 1) asks.push_back({rows, 1, true, 0, false, 5});
    Out ref = outs();
    MoeShared ref_sh;
    if (mx) {
        // The clamps are the middle sizes of the products they cut, so each acts on about half of its values and neither act passes with the other's.
        g.Backend::moe_step(step(ref, ref_sh, whole), {hb.get(), 0}, {ref.y.get(), 0}, nin, rows, {decode, 1}, dtype);
        const Buffer* products[2] = {ref.up.get(), ref.sup.get()};
        for (int i = 0; i < 2; ++i) {
            std::vector<float> v = read(g, *products[i], ff);
            for (float& x : v) x = std::fabs(x);
            std::nth_element(v.begin(), v.begin() + (std::ptrdiff_t)(ff / 2), v.end());
            limit[i] = v[ff / 2];
        }
        require(limit[0] > 0.0f && limit[1] > 0.0f && limit[0] != limit[1], "the two acts of an ungated step take clamps of their own");
    }
    const MoeStep ref_step = step(ref, ref_sh, whole);
    if (mx || typed) g.Backend::moe_step(ref_step, {hb.get(), 0}, {ref.y.get(), 0}, nin, rows, {decode, 1}, dtype);
    else g.moe_step(ref_step, {hb.get(), 0}, {ref.y.get(), 0}, nin, rows, {decode, 1}, dtype);
    // With h's twin kept, forgotten by a write, and kept as the second row of a longer one, the fused step gives every output of the base's ops.
    for (const char* kept : {"kept", "not kept", "the second of a kept pair"}) {
        const bool second = kept[0] == 't';
        if (!mx || (second && !pairs)) break;
        // An allocation forgets the kept twins, so the outputs come first and a step of its own leaves h's twin, which the write of the second case must drop.
        Out o = outs(), before = outs();
        MoeShared sh, before_sh;
        if (!second) g.moe_step(step(before, before_sh, whole), {hb.get(), 0}, {before.y.get(), 0}, nin, rows, {decode, 1}, dtype);
        if (kept[0] == 'n') g.write(*hb, 0, h.data(), h.size() * 4);
        if (second) mix_pair();
        gpu_take_launches(g);
        (void)g.take_kernel_paths();
        g.moe_step(step(o, sh, whole), second ? Slice{pair.get(), nin} : Slice{hb.get(), 0}, {o.y.get(), 0}, nin, rows, {decode, 1}, dtype);
        const auto ran = gpu_take_launches(g);
        require(!g.take_kernel_paths().fallbacks.count("fused_step"), "a step of MXFP4 experts the fused kernels take counts no refusal");
        const std::string at = "a step of " + std::to_string(k) + " MXFP4 experts " + std::to_string(nin) + " wide, ff " + std::to_string(ff) + ", without a row gate, h's twin " + kept;
        std::string names;
        for (const auto& [name, n] : ran) names += " " + name + ":" + std::to_string(n);
        const auto times = [&](const std::string& name) { return ran.count(name) ? ran.at(name) : size_t(0); };
        require(times(up_name) == 1 && times("llmx_moe_step_down_mxfp4") == 1 && ran.size() <= 4, at + ": the router and one launch of each fused kernel run, got" + names);
        require(times("llmx_twin8") == (kept[0] == 'n' ? 1u : 0u), at + ": only a twin nothing holds is built, got" + names);
        const std::tuple<const char*, const Buffer*, const Buffer*, size_t> parts[] = {{"scores", ref.scores.get(), o.scores.get(), ne}, {"picks", ref.ids.get(), o.ids.get(), k}, {"weights", ref.weights.get(), o.weights.get(), k},
            {"gate", ref.gate.get(), o.gate.get(), k * ff}, {"up", ref.up.get(), o.up.get(), k * ff}, {"act", ref.act.get(), o.act.get(), k * ff}, {"shared act", ref.sact.get(), o.sact.get(), ff}, {"output", ref.y.get(), o.y.get(), nin}};
        for (const auto& [what, x, y, n] : parts) require(same(read(g, *x, n), read(g, *y, n)), at + ": the base's " + what);
    }
    // A step's stacks are offered with its picks, which no planar pack takes, so its fused pair stays; a down packed all the same runs the base's ops to the same bits.
    if (mx) {
        g.set_run_dtype(Dtype::int8, true);
        for (int i = 0; i < 3; ++i) require(!g.repack_experts({et, {whole[i].get(), 0}}, {}, i < 2 ? nin : ff, i < 2 ? ff : nin, ne, k), "a stack offered with a step's picks keeps its file rows");
        BufferPtr mixed[3] = {whole[0], whole[1], g.alloc(host[2].size())};
        g.write(*mixed[2], 0, host[2].data(), host[2].size());
        require(g.repack_experts({et, {mixed[2].get(), 0}}, {}, ff, nin, ne, 0), "a down offered alone packs in planar fours");
        double us[2] = {};
        for (const int packed : {0, 1}) {
            Out o = outs();
            MoeShared sh;
            const MoeStep one = step(o, sh, packed ? mixed : whole);
            gpu_take_launches(g);
            (void)g.take_kernel_paths();
            g.moe_step(one, {hb.get(), 0}, {o.y.get(), 0}, nin, rows, {decode, 1}, Dtype::int8);
            const auto ran = gpu_take_launches(g);
            std::string names;
            for (const auto& [name, n] : ran) names += " " + name + ":" + std::to_string(n);
            require((ran.count(up_name) == 1) == !packed && (ran.count("llmx_mxfp4p_quad_routed8") == 1) == (packed != 0), "file rows keep the fused pair and a packed down leaves it, got" + names);
            require(g.take_kernel_paths().fallbacks.count("fused_step") == (packed ? 1u : 0u), "a step the packed down keeps from the fused pair is counted as refused");
            require(same(read(g, *ref.act, k * ff), read(g, *o.act, k * ff)) && same(read(g, *ref.y, nin), read(g, *o.y, nin)), "a step over a packed down gives the base's bits");
            constexpr int steps = 400;
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < steps; ++i) g.moe_step(one, {hb.get(), 0}, {o.y.get(), 0}, nin, rows, {decode, 1}, Dtype::int8);
            g.sync();
            us[packed] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / steps;
            std::cout << "MXFP4 step of " << nin << " in, ff " << ff << ", " << k << " picks, " << (packed ? "down in planar fours" : "file rows") << ": " << us[packed] << " us a step, launches" << names << "\n";
        }
        g.set_run_dtype(Dtype::f16, true);
    }
    const std::vector<float> want = read(g, *ref.y, rows * nin);
    if (mx) {
        // The fused kernels read h on the device, so a step whose h lies in host memory is the base's and is counted; a prompt's row is the base's by rule and is not.
        BufferPtr host = g.alloc(nin * 4, Memory::host_visible);
        g.write(*host, 0, h.data(), nin * 4);
        const RowRun prompt[1] = {{1, 2, true}};
        for (const bool generated : {true, false}) {
            Out o = outs();
            MoeShared sh;
            gpu_take_launches(g);
            (void)g.take_kernel_paths();
            g.moe_step(step(o, sh, whole), {host.get(), 0}, {o.y.get(), 0}, nin, rows, {generated ? decode : prompt, 1}, dtype);
            const std::string at = std::string("a ") + (generated ? "generated" : "prompt's") + " row of MXFP4 experts, ff " + std::to_string(ff) + ", with h in host memory";
            require(!gpu_take_launches(g).count(up_name), at + ": the base's kernels run");
            require(g.take_kernel_paths().fallbacks.count("fused_step") == (generated ? 1u : 0u), at + ": counted as refused only where no rule leaves it to the base");
            if (generated) require(same(read(g, *o.y, nin), want), at + ": the base's output");
        }
        // No fused kernel gates the shared expert's row beside MXFP4 experts, so that step is the base's and is counted.
        Out gated = outs(), o = outs();
        MoeShared gated_sh, sh;
        MoeStep base = step(gated, gated_sh, whole), m = step(o, sh, whole);
        gated_sh.row_gate = Projection{{quant::GGML_TYPE_F32, {gb.get(), 0}}, {gated.rg.get(), 0}, 1};
        sh.row_gate = Projection{{quant::GGML_TYPE_F32, {gb.get(), 0}}, {o.rg.get(), 0}, 1};
        g.Backend::moe_step(base, {hb.get(), 0}, {gated.y.get(), 0}, nin, rows, {decode, 1}, dtype);
        gpu_take_launches(g);
        (void)g.take_kernel_paths();
        g.moe_step(m, {hb.get(), 0}, {o.y.get(), 0}, nin, rows, {decode, 1}, dtype);
        const std::string at = "a generated row of MXFP4 experts, ff " + std::to_string(ff) + ", with a row gate";
        require(!gpu_take_launches(g).count(up_name), at + ": the base's kernels run");
        require(g.take_kernel_paths().fallbacks.count("fused_step") == 1, at + ": counted as refused");
        require(same(read(g, *o.rg, 1), read(g, *gated.rg, 1)) && same(read(g, *o.y, nin), read(g, *gated.y, nin)), at + ": the base's gate and output");
    }
    struct Case {
        const char* what;
        size_t loaded;   // the experts in slots before the step, expert first + e in the e-th of its slots from the last
        double cover;
        bool look, wave;
        size_t first = 0;
        bool tier = false;   // the step runs under a host tier that starts empty
        bool pool = false;   // the layer is the second of a pool of two, its slots after the first's in one buffer
        size_t slots = 0;    // the slots its picks may take, 0 for `few`
    };
    std::vector<uint32_t> looked;   // the cache's clock, hits and ages after the lookup's step
    for (Case c : {Case{"every pick in a slot", few, 1.0, true, false}, Case{"picks outside the slots", few / 2, 1.0, true, true}, Case{"a cache expected to miss", few, 0.9, false, true},
                          Case{"every slot another expert's, under a host tier", few, 1.0, true, true, few, true},
                          Case{"a cache expected to miss, every slot another expert's, under a host tier", few, 0.9, false, true, few, true},
                          Case{"picks outside the slots of the second layer of a pool", few / 2, 1.0, true, true, 0, false, true},
                          Case{"a cache expected to miss, picks outside the slots", few / 2, 0.9, false, true},
                          Case{"fewer slots than picks", 0, 0.9, false, true, 0, false, false, k - 2},
                          Case{"fewer slots of a pool dealt to the layer than picks", 0, 0.9, false, true, 0, false, true, k - 2}}) {
        if (c.tier && rows != 1) continue;
        // At f32 and bf16 no fused kernel serves the step, so the cache's own runs whatever it expects of its slots.
        if (!twins) c.look = false, c.wave = true;
        const size_t room = c.slots ? c.slots : few;
        backend::ExpertSlots slots;
        backend::ExpertSlots::RingCounts counts;
        slots.slots = room;
        slots.n_expert = ne;
        slots.cover = c.cover;
        slots.counts = &counts;
        // A pool's second layer: its state after the first's, its few slots after the first's few, the pool's owners and ages after both states.
        const size_t layer = backend::ExpertSlots::layer_words(ne), first = c.pool ? layer : 0;
        if (c.pool) slots.slots = 2 * few, slots.view = room, slots.tag = 1, slots.pool_at = layer;
        for (size_t s = 0; c.pool && s < room; ++s) slots.dealt.push_back(uint32_t(few + s));
        BufferPtr dst[3];
        std::vector<uint32_t> words = slots.fresh();
        for (int i = 0; i < 3; ++i) {
            dst[i] = g.alloc(slots.slots * stride[i]);
            slots.stack[i].dst = dst[i].get();
            slots.stack[i].host = host[i].data();
            slots.stack[i].stride = stride[i];
        }
        for (size_t e = 0; e < c.loaded; ++e) {
            const size_t at = slots.home(room - 1 - e);
            words[1 + c.first + e] = (uint32_t)at + 1;
            words[slots.owner_at() + at] = slots.tag << 16 | ((uint32_t)(c.first + e) + 1);
            for (int i = 0; i < 3; ++i) g.write(*dst[i], at * stride[i], host[i].data() + (c.first + e) * stride[i], stride[i]);
        }
        const size_t frames = 4 * few;
        std::filesystem::path paths[3];
        const moe::RemoveStacks removed{paths};
        std::unique_ptr<format::ReadQueue> reads;
        std::unique_ptr<backend::ExpertTier> tier;
        std::unique_ptr<format::FileReader> files[3];
        backend::ExpertAhead ahead;
        if (c.tier) {
            // A tier keeps what the ring reads from a file, so each stack is one here, after a lead that pads the frame between its stacks.
            const size_t lead[3] = {1024, 3072, 2048};
            for (int i = 0; i < 3; ++i) {
                paths[i] = std::filesystem::temp_directory_path() / ("llmx-backend-rocm-tier-" + std::to_string(i) + ".bin");
                std::ofstream f(paths[i], std::ios::binary);
                // The router picks none past `few`, so the file ends each stack behind the experts whose bytes are set, 2 * few of `ne`.
                f.write(std::string(lead[i], '\x5a').data(), (std::streamsize)lead[i]).write((const char*)host[i].data(), (std::streamsize)(2 * few * stride[i]));
                f.close();
                require(f.good(), "the tier case could not write " + paths[i].string() + ", is the disk full?");
                files[i] = std::make_unique<format::FileReader>(paths[i].string());
                slots.stack[i].file = files[i].get();
                slots.stack[i].file_at = lead[i];
            }
            const backend::ExpertShape laid = slots.shape();
            // The leads are page phases on 4 KiB pages; on larger pages a stack that is not whole pages takes no phase and follows the stack before it.
            if (core::page_size() == 4096)
                require(laid.at[0] == 1024 && laid.at[1] == laid.at[0] + stride[0] + 2048 && laid.at[2] == laid.at[1] + stride[1] + 3072, "the tier case's frame pads its stacks to their files' page phases");
            else
                for (int i = 0; i < 3; ++i)
                    if (stride[i] % core::page_size()) require(laid.at[i] == (i ? (laid.at[i - 1] + stride[i - 1] + 15) / 16 * 16 : 0), "the tier case's stack that is not whole pages follows the one before it");
            const size_t frame = backend::ExpertTier::whole_pages(slots.shape().end);
            reads = std::make_unique<format::ReadQueue>();
            tier = std::make_unique<backend::ExpertTier>(frame, frames, 0, [=] { return std::optional<size_t>(frames * frame); }, *reads);
            std::vector<uint32_t> cards(few);
            for (size_t e = 0; e < c.loaded; ++e) cards[few - 1 - e] = (uint32_t)(c.first + e);
            slots.tier = tier.get();
            // An expert no step picks starts with the need of one every text of a profile picked.
            std::vector<double> seed(ne, 0.0);
            seed[ne - 1] = 1;
            slots.tier_layer = tier->add_layer(ne, few, slots.shape(), cards, seed, ~size_t(0), {}, k);
            g.ready_frames(slots);
            // The step guesses a layer after it, whose experts have no file to be read from.
            tier->add_layer(ne, few, slots.shape(), {}, {});
            ahead.router = {quant::GGML_TYPE_BF16, {ab.get(), 0}}, ahead.experts = ne, ahead.streams = 1, ahead.norm = {zb.get(), 0}, ahead.score = backend::RouteRule::Score::softmax;
            ahead.eps = 1e-6f, ahead.layer = slots.tier_layer + 1, ahead.guesses = 5, ahead.line = g.alloc(backend::ExpertRecord::kBytes, Memory::host_coherent);
            std::memset(const_cast<void*>(ahead.line->host_ptr()), 0, backend::ExpertRecord::kBytes);
            slots.next = &ahead, slots.coming = 1, slots.foretells = true;
            tier->begin_pass(1, false);
        }
        backend::ExpertSlots other;
        other.slots = 2 * few, other.view = few, other.n_expert = ne, other.pool_at = 2 * layer;
        const std::vector<uint32_t> before = other.fresh();
        BufferPtr state = g.alloc((first + words.size()) * 4);
        if (c.pool) g.write(*state, 0, before.data(), layer * 4);
        g.write(*state, first * 4, words.data(), words.size() * 4);
        slots.state = {state.get(), first};
        slots.state_owner = state;
        const size_t turn_words = backend::ExpertSlots::turn_words(ne);
        BufferPtr table = g.alloc(turn_words * 4, backend::Memory::host_coherent);
        uint32_t* const heard = (uint32_t*)const_cast<void*>(table->host_ptr());
        std::fill(heard, heard + turn_words, 0u);
        slots.picks = {table.get(), 0};
        if (tier) tier->heard_from(slots.tier_layer, heard);
        Out o = outs();
        MoeShared sh;
        MoeStep m = step(o, sh, dst);
        m.slots = &slots;
        if (c.tier) m.residual = {hb.get(), 0}, m.pass = 1;
        gpu_take_launches(g);
        g.moe_step(m, {hb.get(), 0}, {o.y.get(), 0}, nin, rows, {asks.data(), asks.size()}, dtype);
        const std::vector<float> got = read(g, *o.y, rows * nin);
        const auto ran = one_chain(gpu_take_launches(g));
        const std::string at = "an expert cache's step of " + std::to_string(rows) + " generated rows" + (mx ? " of MXFP4 experts, ff " + std::to_string(ff) : typed ? of_type + " at " + dtype_name(dtype) + ", ff " + std::to_string(ff) : "") + ", " + c.what;
        // One row takes the fused kernels behind its waves too, unless its picks need several rounds; several rows without the lookup keep the base's products.
        const bool fused = twins && (c.look || (rows == 1 && room >= k));
        require(ran.count("llmx_expert_look") == (c.look ? 1u : 0u), at + ": the lookup " + (c.look ? "runs" : "does not run"));
        require(ran.count(up_name) + ran.count(up_name + "_w") == (fused ? 1u : 0u), at + ": the fused kernels " + (fused ? "run" : "do not run"));
        if (walk) require(ran.count(down_name) == (fused ? 1u : 0u), at + ": the walk's down " + (fused ? "runs" : "does not run"));
        require(ran.count("llmx_expert_wave") == (c.wave ? 1u : 0u), at + ": the cache's waves " + (c.wave ? "run" : "do not run"));
        require(std::memcmp(got.data(), want.data(), rows * nin * 4) == 0, at + ": the bits of the experts all on the device");
        std::vector<uint32_t> ids(rows * k), picked(turn_words, 0);
        g.read(*o.ids, 0, ids.data(), ids.size() * 4);
        for (size_t i = 0; i < ids.size(); ++i) picked.at((i / k ? 5 : 0) * ne + ids[i]) += ExpertTier::kPick;
        require(std::equal(picked.begin(), picked.end(), heard), at + ": the host's table holds each request's picks");
        require(counts.look_steps.load() == (c.look && !c.wave ? 1u : 0u) && counts.look_back.load() == (c.look && c.wave ? 1u : 0u), at + ": counted as served from slots or given back");
        require(counts.one_steps.load() == (rows == 1 ? 1u : 0u), at + ": counted once as a step of one row, got " + std::to_string(counts.one_steps.load()));
        if (c.tier) {
            // The step was told to the tier once and heard once, so no request is open. An expert no step picked has the profile's need alone, and half of it, since the end of the request that ran will count beside the profile as the second of two.
            const backend::ExpertNeed need = tier->needs(slots.tier_layer);
            const double first = double(1u << 29) / ExpertTier::kLength / 2;
            require(need.open.empty() && std::fabs(double(need.words[ne - 1]) - first) < 2, at + ": the needs have " + std::to_string(need.open.size()) + " requests open and " + std::to_string(need.words[ne - 1]) + " for an expert no step picked, against " + std::to_string(first));
            g.read(*state, 0, words.data(), words.size() * 4);
            const auto counted = [](const backend::ExpertTier::Counts& t) { return t.kept + t.unneeded + t.unregistered + t.ruled + t.busy + t.outranked + t.lost; };
            // The step's second wave may copy a leaver back into a frame of the first that was registered in between: it has left already and is kept, and in the tier, once the ring lets the frame go, which the sync's drain does.
            const backend::ExpertTier::Counts early = tier->counts();
            g.sync();
            size_t gone = 0, held = 0;
            for (size_t v = c.first; v < c.first + c.loaded; ++v) {
                if (words[1 + v]) continue;
                ++gone;
                held += tier->holds(slots.tier_layer, (uint32_t)v) != nullptr;
            }
            require(gone == k, at + ": each of the k picks takes a slot from an expert on the card");
            const backend::ExpertTier::Counts tc = tier->counts();
            require(held == tc.kept && counted(tc) == tc.left && tc.stranded == 0, at + ": the tier holds an expert that left a slot only where a copy back kept it, and each leaver is counted once (" + std::to_string(tc.left) + " left, " + std::to_string(counted(tc)) + " counted, " + std::to_string(tc.kept) + " kept, " + std::to_string(held) + " held)");
            std::printf("backend-rocm: %s: %llu experts left, %llu kept by copy back, %llu of them still on their way when the step had ended\n", at.c_str(), (unsigned long long)tc.left, (unsigned long long)tc.kept, (unsigned long long)(early.left - counted(early)));
            require(tier->counts().fills == k, at + ": the experts a wave reads from their files land in frames");
            g.sync();
            tier->settle();
            const auto guessed = ran.find("llmx_expert_guess_bf16");
            require(guessed != ran.end() && guessed->second == 1 && tier->counts().told_plans == (backend::ExpertTier::short_step(rows, k) ? 1u : 0u), at + ": one guess for the layer after it, given to the planner once");
            continue;
        }
        if (c.pool) {
            std::vector<uint32_t> all(first + words.size());
            g.read(*state, 0, all.data(), all.size() * 4);
            bool own = std::equal(before.begin(), before.begin() + (std::ptrdiff_t)layer, all.begin()), named = true;
            size_t held = 0;
            for (size_t v = 0; v < ne; ++v) {
                const uint32_t slot = all[first + 1 + v];
                if (!slot) continue;
                ++held;
                named = named && slot > few && slot <= 2 * few && all[first + slots.owner_at() + slot - 1] == (1u << 16 | (uint32_t)(v + 1));
            }
            for (size_t u = 0; u < few; ++u) own = own && all[first + slots.owner_at() + u] == 0;
            require(own, at + ": the pool's first layer's state and slots stay as they were");
            require(named && held >= std::min(k, room), at + ": each expert the layer holds is named by a pool slot of its own, whose owner word carries the layer's tag");
            continue;
        }
        if (c.loaded != few) continue;
        g.read(*state, 0, words.data(), words.size() * 4);
        std::vector<uint32_t> left{words[0], words[slots.counts_at()]};
        left.insert(left.end(), words.begin() + (std::ptrdiff_t)slots.age_at(), words.begin() + (std::ptrdiff_t)(slots.age_at() + few));
        if (looked.empty()) looked = left;
        require(looked == left, at + ": the clock, the hits and the ages the lookup leaves");
    }
    if (rows != 1 || k > gpu_shape::kGuessIds) return;
    // A second run of the step (MoeStep::again) with all, half or none of the experts in slots, with the bits of its twin in the base's ops.
    // No wave, no lookup, the state as it was, the weights of the entries in slots raised to the sum of all, and the picks in the tier's record alone: the pass's own steps count them for the needs.
    std::vector<float> all_w = read(g, *ref.weights, k);
    std::vector<uint32_t> picks(k);
    g.read(*ref.ids, 0, picks.data(), k * 4);
    const std::string what = std::string("a second run's step") + (mx ? " of MXFP4 experts" : typed ? of_type + " at " + dtype_name(dtype) + ", ff " + std::to_string(ff) : "");
    for (const size_t loaded : {few, few / 2, size_t(0)}) {
        backend::ExpertSlots slots;
        slots.slots = few, slots.n_expert = ne, slots.cover = 0.9;
        BufferPtr dst[3];
        std::vector<uint32_t> words = slots.fresh();
        for (int i = 0; i < 3; ++i) {
            dst[i] = g.alloc(few * stride[i]);
            slots.stack[i].dst = dst[i].get(), slots.stack[i].host = host[i].data(), slots.stack[i].stride = stride[i];
        }
        for (size_t e = 0; e < loaded; ++e) {
            const size_t at = few - 1 - e;
            words[1 + e] = (uint32_t)at + 1, words[slots.owner_at() + at] = (uint32_t)e + 1;
            for (int i = 0; i < 3; ++i) g.write(*dst[i], at * stride[i], host[i].data() + e * stride[i], stride[i]);
        }
        BufferPtr state = g.alloc(words.size() * 4), line = g.alloc(backend::ExpertRecord::kBytes, Memory::host_coherent);
        g.write(*state, 0, words.data(), words.size() * 4);
        std::memset(const_cast<void*>(line->host_ptr()), 0, backend::ExpertRecord::kBytes);
        slots.state = {state.get(), 0}, slots.state_owner = state;
        const size_t frame = backend::ExpertTier::whole_pages(slots.shape().end);
        format::ReadQueue reads;
        backend::ExpertTier tier(frame, 2 * few, 0, [=] { return std::optional<size_t>(2 * few * frame); }, reads);
        slots.tier = &tier, slots.tier_layer = tier.add_layer(ne, few, slots.shape(), {}, {});
        const std::vector<uint32_t> counted(backend::ExpertSlots::turn_words(ne), 0u);
        BufferPtr table = g.alloc(counted.size() * 4, Memory::host_coherent);
        uint32_t* const heard = (uint32_t*)const_cast<void*>(table->host_ptr());
        std::copy(counted.begin(), counted.end(), heard);
        slots.picks = {table.get(), 0};
        tier.heard_from(slots.tier_layer, heard);
        float all = 0, in = 0;
        for (size_t j = 0; j < k; ++j) all += all_w[j], in += picks[j] < loaded ? all_w[j] : 0.0f;
        const float by = in > 0 ? all / in : 0.0f;
        std::vector<float> weights(k), out[2];
        for (size_t j = 0; j < k; ++j) weights[j] = picks[j] < loaded ? all_w[j] * by : 0.0f;
        for (const bool twin : {false, true}) {
            const uint64_t pass = twin ? 2 : 1;
            const auto follow = tier.begin_pass(pass, false);
            Out o = outs();
            MoeShared sh;
            MoeStep m = step(o, sh, dst);
            m.slots = &slots, m.again = line.get(), m.pass = pass;
            g.generic_kernels(twin);
            gpu_take_launches(g);
            g.moe_step(m, {hb.get(), 0}, {o.y.get(), 0}, nin, rows, {decode, 1}, dtype);
            g.generic_kernels(false);
            out[twin] = read(g, *o.y, nin);
            const auto ran = one_chain(gpu_take_launches(g));
            const bool fused = twins && !twin;
            const std::string at = what + " with " + std::to_string(loaded) + " experts in slots" + (twin ? ", in the base's ops" : "");
            require(ran.count("llmx_expert_seated") == 1 && !ran.count("llmx_expert_wave") && !ran.count("llmx_expert_look") && !ran.count("llmx_expert_mark"), at + ": one launch reads the slots, with no lookup, mark or wave");
            require(ran.count(up_name) + ran.count(up_name + "_w") == (fused ? 1u : 0u), at + ": the fused kernels " + (fused ? "run" : "do not run"));
            if (walk) require(ran.count(down_name) == (fused ? 1u : 0u), at + ": the walk's down " + (fused ? "runs" : "does not run"));
            require(same(read(g, *o.weights, k), weights), at + ": the weights of the entries in slots, raised to the sum of all, and 0 for the others");
            std::vector<uint32_t> after(words.size());
            g.read(*state, 0, after.data(), after.size() * 4);
            require(after == words, at + ": the cache's state is as it was");
            const backend::ExpertNeed need = tier.needs(slots.tier_layer);
            require(std::equal(counted.begin(), counted.end(), heard) && need.open.empty() && std::all_of(need.words.begin(), need.words.end(), [](uint32_t w) { return !w; }), at + ": it adds nothing to the needs");
            const auto t0 = std::chrono::steady_clock::now();
            while (tier.counts().again_lines < pass && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5)) std::this_thread::yield();
            require(tier.counts().again_lines == pass && !tier.counts().told_wrong, at + ": the tier takes the record of its picks");
            const auto r = backend::ExpertRecord::read((const uint64_t*)line->host_ptr(), pass);
            bool named = r && r->n() == k;
            for (size_t j = 0; named && j < k; ++j) named = r->id(j) == picks[j];
            require(named, at + ": the record names the row's picks in their order");
            tier.end_pass(pass);
        }
        require(same(out[0], out[1]), what + " with " + std::to_string(loaded) + " experts in slots: the twin's bits");
        if (loaded == few) require(std::memcmp(out[0].data(), want.data(), nin * 4) == 0, what + " with every pick in a slot has the bits of the experts all on the device");
        g.sync();
    }
}

void expert_look_checks(Backend& g) {
    for (const auto& [rows, k] : {std::pair<size_t, size_t>{1, 10}, {3, 10}, {1, 8}}) expert_look_bits(g, rows, k);
    for (const auto& [rows, k] : {std::pair<size_t, size_t>{1, 8}, {3, 8}}) expert_look_bits(g, rows, k, nullptr, Dtype::f16);
    // Q8_0 experts with a Q8_0 shared one at f16: a lookup, or waves, before the walk's builds, whose down has a build for each of the two widths.
    for (const auto& [rows, ff] : {std::pair<size_t, size_t>{1, 512}, {3, 512}, {1, 256}}) expert_look_bits(g, rows, 8, nullptr, Dtype::f16, quant::GGML_TYPE_Q8_0, ff);
    for (const Dtype dtype : {Dtype::f32, Dtype::bf16}) expert_look_bits(g, 1, 8, nullptr, dtype);
    // DeepSeek-V4.1's layer whole and as a member of two, and a narrower one of whole quad rows; each stack's expert is whole pages of 4 KiB here too.
    for (const MxStep& mx : {MxStep{5120, 2304, 6}, MxStep{5120, 1152, 6}, MxStep{3072, 640, 3}}) expert_look_bits(g, 1, mx.k, &mx);
}

// The end net on one device, then on a second beside it, the same card where there is one.
void end_net(Backend& g) {
    const auto matrix = [](uint32_t, size_t nin, size_t rows, uint32_t seed) { return q8_matrix(nin, rows, seed); };
    expert_net::check(g, "backend-rocm", matrix);
    const BackendPtr other = make_rocm_backend(used[used.size() > 1 ? 1 : 0]);
    expert_net::check_sets(g, *other, "backend-rocm", matrix);
}

void expert_pool_steps(Backend& g) {
    const auto kernels = [&] {
        std::set<std::string> names;
        for (const auto& [name, count] : gpu_take_launches(g))
            if (name.find("_routed") != std::string::npos) names.insert(name);
        return names;
    };
    const auto groupings = [&] {
        size_t n = 0;
        for (const auto& [name, count] : gpu_take_launches(g))
            if (name.find("moe_group") != std::string::npos && name.find("moe_grouped") == std::string::npos) n += count;
        return n;
    };
    moe::check_group_views(g, typed_matrix, groupings, require);
    const size_t n = moe::check_pool_steps(g, typed_matrix, kernels, require);
    std::cout << "backend-rocm: " << n << " values of steps routed over a pool of 1100 slots, with the kernels of a pool of the layer's own and the bits of every expert on the device\n";
}

// Ends the process, naming what it waited for, where its scope lasts past `seconds`: a device's hung wait returns to no one.
class TimeLimit {
public:
    TimeLimit(std::string what, int seconds) : thread_([this, what = std::move(what), seconds] {
        std::unique_lock<std::mutex> lock(m_);
        if (cv_.wait_for(lock, std::chrono::seconds(seconds), [&] { return done_; })) return;
        std::cout << "FAIL " << what << " did not end in " << seconds << " s\n" << std::flush;
        std::_Exit(1);
    }) {}
    ~TimeLimit() {
        {
            std::lock_guard<std::mutex> lock(m_);
            done_ = true;
        }
        cv_.notify_all();
        thread_.join();
    }

private:
    std::mutex m_;
    std::condition_variable cv_;
    bool done_ = false;
    std::thread thread_;
};

// `second`'s landings of a frame of `tier` registered through the first card, timed beside its landings of memory it registered itself: one registration serves every card's copy engine, at 0.8 of the own rate at least.
void second_card_lands(Backend& second, const backend::ExpertTier& tier, size_t experts, size_t bytes, const std::string& at) {
    if (!second.lands()) return;
    const uint8_t* frame = nullptr;
    for (uint32_t e = 0; e < experts && !frame; ++e)
        if (const uint8_t* p = tier.holds(0, e); p && tier.pinned(p) == backend::ExpertTier::Pinned::yes) frame = p;
    if (!frame) return require(false, at + ": no frame registered through the first card");
    std::vector<uint8_t> memory(bytes + 4096);
    uint8_t* const own = (uint8_t*)(((uintptr_t)memory.data() + 4095) & ~uintptr_t(4095));
    std::memcpy(own, frame, bytes);
    const std::shared_ptr<void> pin = second.pin_frame(own, bytes);
    require(pin != nullptr, at + ": the second card registers no memory");
    if (!pin) return;
    const BufferPtr dst = second.alloc(bytes), words = second.alloc(64, Memory::host_coherent);
    second.sync();
    const auto* const word = reinterpret_cast<const std::atomic<uint64_t>*>(words->host_ptr());
    uint64_t value = 0;
    std::vector<uint8_t> back(bytes);
    std::fill(back.begin(), back.end(), uint8_t(0));
    // One landing's rate in GB/s, or 0 where it was refused or failed or, asked to look, its bytes are not the frame's.
    const auto rate = [&](const uint8_t* from, const std::shared_ptr<void>& hold, bool look) {
        if (look) second.write(*dst, 0, back.data(), bytes);
        const Ticket after = second.submit();
        second.wait(after);
        const auto t0 = std::chrono::steady_clock::now();
        const Backend::Piece p{from, dst.get(), 0, bytes, hold};
        if (!second.land(&p, 1, after, *words, 0, ++value)) return 0.0;
        while (word->load(std::memory_order_acquire) != value)
            if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(5)) return 0.0;
        const double gbs = double(bytes) / std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
        if (!look) return gbs;
        std::vector<uint8_t> seen(bytes);
        second.read(*dst, 0, seen.data(), bytes);
        return std::memcmp(seen.data(), frame, bytes) ? 0.0 : gbs;
    };
    // The medians of 40 landings each after 5 untimed ones, taken in turns, so that other work on the host's memory or the link slows both alike.
    double framed = 0, mine = 0;
    std::vector<double> a, b;
    for (int i = 0; i < 45; ++i) {
        framed = rate(frame, tier.registration(frame), !i), mine = rate(own, pin, !i);
        if (!(framed > 0 && mine > 0)) break;
        if (i >= 5) a.push_back(framed), b.push_back(mine);
    }
    if (framed > 0 && mine > 0) {
        std::sort(a.begin(), a.end()), std::sort(b.begin(), b.end());
        framed = a[a.size() / 2], mine = b[b.size() / 2];
    }
    std::printf("backend-rocm: card %d lands a frame registered through card %d at %.2f GB/s and memory it registered itself at %.2f GB/s (%zu bytes)\n", used[1], used[0], framed, mine, bytes);
    require(framed > 0 && mine > 0, at + ": the second card's landing was refused, failed or does not hold the frame's bytes");
    require(framed >= 0.8 * mine, at + ": the second card lands a frame registered through the first below 0.8 of its own memory's rate");
}

// A HIP stream of the process's own that copies 8 MiB host to device without a pause until it goes, as HIP's copies of other work may share land()'s copy engine.
// Every buffer dropped so far is freed: hipFree waits for all the device's streams, and a thread that then launches on the one it waits for stands with it, so a check that holds a stream and lets it go itself settles first.
void settle_drops(Backend& g) {
    g.sync();
    (void)g.memory_available();
}

// 0 before a host free, 1 while the runtime's has given the memory back and not returned, 2 after.
std::atomic<int> host_free_at{0};
decltype(HipFn::hipHostFree) host_free_real = nullptr;
hipError_t late_host_free(void* p) {
    const hipError_t e = host_free_real(p);
    host_free_at = 1;
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    host_free_at = 2;
    return e;
}
// Where the host free stood at the runtime's last allocation of device memory, -1 before one.
std::atomic<int> host_free_at_malloc{-1};
decltype(HipFn::hipMalloc) host_free_malloc = nullptr;
hipError_t malloc_beside_free(void** p, size_t bytes) { return host_free_at_malloc = host_free_at.load(), host_free_malloc(p, bytes); }
// No memory is allocated while a dropped host buffer's free runs: HIP frees host memory once for each device, and one made at its address in between goes with it.
void host_frees_alone(Backend& g) {
    settle_drops(g);
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    const auto beside_free = [&](const std::string& what, const std::function<bool()>& waits) {
        BufferPtr dropped = g.alloc(4096, Memory::host_visible);
        host_free_at = 0;
        host_free_real = std::exchange(hip().hipHostFree, late_host_free);
        dropped.reset();
        g.submit();
        while (!host_free_at && std::chrono::steady_clock::now() < until) std::this_thread::yield();
        require(host_free_at == 1, "a dropped host buffer's free is under way within 20 s");
        const bool alone = waits();
        while (host_free_at == 1) std::this_thread::yield();
        hip().hipHostFree = host_free_real;
        require(alone, what + " waits until a host free under way has returned");
        g.sync();
    };
    BufferPtr made[2];
    beside_free("an allocation of device memory", [&] { return made[0] = g.alloc(4096, Memory::device), host_free_at == 2; });
    beside_free("an allocation of host memory", [&] { return made[1] = g.alloc(4096, Memory::host_visible), host_free_at == 2; });
#if !defined(_WIN32)
    // Watches of the test's own, since the process's have opened this device already.
    if (!hsa() || !hsa()->hsa_amd_signal_async_handler) return;
    static QueueWatches watches(hsa());
    beside_free("the block a device's hardware queues are made with", [&] {
        host_free_malloc = std::exchange(hip().hipMalloc, malloc_beside_free);
        watches.open(hip(), 0);
        hip().hipMalloc = host_free_malloc;
        return host_free_at_malloc == 2;
    });
#endif
}

struct HipTraffic {
    std::atomic<bool> stop{false};
    std::atomic<size_t> copies{0};
    std::thread t;
    explicit HipTraffic(int device) {
        t = std::thread([this, device] {
            HipFn& f = hip();
            constexpr size_t kBytes = size_t(8) << 20;
            void *host = nullptr, *dev = nullptr;
            hipStream_t s = nullptr;
            hip_check(f.hipSetDevice(device), "hipSetDevice");
            hip_check(f.hipHostMalloc(&host, kBytes, 0), "hipHostMalloc");
            hip_check(f.hipMalloc(&dev, kBytes), "hipMalloc");
            hip_check(f.hipStreamCreateWithFlags(&s, 1), "hipStreamCreateWithFlags");
            while (!stop.load(std::memory_order_relaxed)) {
                hip_check(f.hipMemcpyAsync(dev, host, kBytes, hipMemcpyHostToDevice, s), "hipMemcpyAsync");
                hip_check(f.hipStreamSynchronize(s), "hipStreamSynchronize");
                ++copies;
            }
            (void)f.hipStreamDestroy(s), (void)f.hipFree(dev), (void)f.hipHostFree(host);
        });
    }
    ~HipTraffic() { stop = true, t.join(); }
};

// Backend::land on the device: a kernel launched after the host saw the word reads each round's new bytes, and pieces arrive while the device's stream has kernels to run and a host word to wait for behind them.
// With `traffic`, every round runs beside a HIP stream's host-to-device copies (HipTraffic).
void land_copies(Backend& g, bool traffic = false) {
    if (!g.lands()) return;
    const std::unique_ptr<HipTraffic> hip_copies = traffic ? std::make_unique<HipTraffic>(used[0]) : nullptr;
    constexpr size_t kPiece = size_t(1) << 20, kBytes = 19 * kPiece, n = kBytes / sizeof(float);
    std::vector<uint8_t> memory(kBytes + 4096);
    float* const frame = (float*)(((uintptr_t)memory.data() + 4095) & ~uintptr_t(4095));
    const std::shared_ptr<void> pin = g.pin_frame(frame, kBytes);
    require(pin != nullptr, "a frame is not registered");
    if (!pin) return;
    const BufferPtr stage = g.alloc(kBytes), sum = g.alloc(kBytes), words = g.alloc(64, Memory::host_coherent), busy = g.alloc(4 * kBytes);
    settle_drops(g);
    (void)g.take_kernel_paths();
    const auto* const word = reinterpret_cast<const std::atomic<uint64_t>*>((const uint8_t*)words->host_ptr() + 32);
    auto* const gate = reinterpret_cast<std::atomic<uint64_t>*>((uint8_t*)const_cast<void*>(words->host_ptr()) + 48);
    uint64_t value = 0;
    // The microseconds until every piece's word was seen, one piece under way at a time, or -1 where a call was refused, which `refused` says, or a word did not come within 5 s.
    bool refused = false;
    const auto land = [&](size_t pieces, Ticket after) {
        const auto t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < pieces; ++i) {
            const Backend::Piece p{(const uint8_t*)frame + i * kPiece, stage.get(), i * kPiece, kPiece, pin};
            if (!g.land(&p, 1, after, *words, 32, ++value)) return refused = true, -1.0;
            while (word->load(std::memory_order_acquire) != value)
                if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(5)) return -1.0;
        }
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    };
    std::vector<float> want(n, 0.0f);
    std::vector<double> idle, beside;
    bool came = true, right = true, held = false;
    // The kernel that read the bytes before is done before new ones land, and land() is given its ticket.
    Ticket reader = 0;
    for (uint32_t r = 0; r < 300 && came && right; ++r) {
        const size_t pieces = r % 10 ? 1 + r % 2 : 19, floats = pieces * kPiece / sizeof(float);
        for (size_t i = 0; i < floats; ++i) frame[i] = float((i * 31 + r * 977) % 1024);
        const bool load = r % 3 == 0;
        Ticket t = 0;
        if (load) {
            // 60 adds of 76 MiB run for about 18 ms on an MI50, and the stream ends only at the host's word after the landing, so one that waits for the stream does not come however busy the host is.
            for (int k = 0; k < 60; ++k) g.add({busy.get(), 0}, {busy.get(), 0}, 4 * n);
            rocm_wait_word(g, *words, 48, r + 1);
            t = g.submit();
        }
        while (!g.done(reader)) {}
        const double us = land(pieces, reader);
        came = us >= 0;
        held = load && !came && !refused && !g.done(t);
        if (load) gate->store(r + 1, std::memory_order_release);
        (load ? beside : idle).push_back(us / double(pieces));
        g.add({sum.get(), 0}, {stage.get(), 0}, floats);
        reader = g.submit();
        for (size_t i = 0; i < floats; ++i) want[i] += frame[i];
        if (r % 10 == 9 || r < 10) {
            const std::vector<float> got = read(g, *sum, n);
            right = std::memcmp(got.data(), want.data(), kBytes) == 0;
        }
    }
    if (!came) {
        std::string why;
        for (const auto& [k, v] : g.take_kernel_paths().lands) why += " " + k + ":" + std::to_string(v);
        require(false, (refused ? "a landing was refused; the record:" : held ? "a landing waited for its device's stream; the record:" : "a landing's word did not come within 5 s; the record:") + why);
    }
    require(right, "a kernel after a landing's word read other bytes than the landed ones");
    // The next piece issued while the one before still runs, so the link does not wait for the host between two.
    std::vector<double> paired;
    g.sync();
    reader = g.submit();
    while (!g.done(reader)) {}
    const auto* const other = reinterpret_cast<const std::atomic<uint64_t>*>((const uint8_t*)words->host_ptr() + 40);
    for (int r = 0; r < 40 && came; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        const uint64_t first = value + 1;
        for (size_t i = 0; i < 19 && came; ++i) {
            const Backend::Piece p{(const uint8_t*)frame + i * kPiece, stage.get(), i * kPiece, kPiece, pin};
            // A word's last value is two calls back.
            const std::atomic<uint64_t>* const w = i % 2 ? other : word;
            while (came && i > 1 && w->load(std::memory_order_acquire) != first + i - 2) came = std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5);
            came = came && g.land(&p, 1, reader, *words, i % 2 ? 40 : 32, ++value);
        }
        while (came && (word->load(std::memory_order_acquire) != first + 18 || other->load(std::memory_order_acquire) != first + 17)) came = std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5);
        paired.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 19);
    }
    require(came, "a word of two calls under way did not come");
    // A kernel's write to the destination lies in the device's cache until its ticket is done, after which a landing over it is what the next kernel reads.
    const size_t floats = kPiece / sizeof(float);
    std::vector<float> landed(floats, 0.0f);
    std::vector<uint8_t> none(kBytes, 0);
    g.write(*sum, 0, none.data(), kBytes);
    size_t wrong = 0, rounds = 0;
    for (; rounds < 6000 && came && !wrong; ++rounds) {
        for (size_t i = 0; i < floats; ++i) frame[i] = float((i * 17 + rounds * 311) % 512), landed[i] += frame[i];
        g.add({stage.get(), 0}, {busy.get(), 0}, floats);
        const Ticket t = g.submit();
        while (!g.done(t)) {}
        came = land(1, t) >= 0;
        g.add({sum.get(), 0}, {stage.get(), 0}, floats);
        if (rounds % 50 == 49) {
            const std::vector<float> got = read(g, *sum, floats);
            for (size_t i = 0; i < floats; ++i) wrong += std::memcmp(&got[i], &landed[i], sizeof(float)) != 0;
        }
    }
    require(came && !wrong, "a landing over bytes a kernel wrote, issued once its ticket was done, is not what the next kernel reads");
    // A kernel queued before the call, behind a word the host stores once it has seen the landing's, reads the new bytes, after a kernel that read the old ones and after one that wrote them.
    size_t queued = 0;
    for (uint64_t open = 301; queued < 2000 && came && !wrong; ++queued, ++open) {
        for (size_t i = 0; i < floats; ++i) frame[i] = float((i * 13 + queued * 101) % 256), landed[i] += frame[i];
        if (queued % 2) g.add({stage.get(), 0}, {busy.get(), 0}, floats);
        else g.add({busy.get(), 0}, {stage.get(), 0}, floats);
        const Ticket t = g.submit();
        while (!g.done(t)) {}
        rocm_wait_word(g, *words, 48, open);
        g.add({sum.get(), 0}, {stage.get(), 0}, floats);
        const Ticket after = g.submit();
        came = land(1, t) >= 0;
        gate->store(open, std::memory_order_release);
        g.wait(after);
        if (queued % 50 == 49) {
            const std::vector<float> got = read(g, *sum, floats);
            for (size_t i = 0; i < floats; ++i) wrong += std::memcmp(&got[i], &landed[i], sizeof(float)) != 0;
        }
    }
    require(came && !wrong, "a kernel queued before a landing behind a host word read other bytes than the landed ones");
    // Pieces of 16 bytes, 4099, 1 MiB and 6 MiB and 8 in one call, the largest past what one SDMA packet copies, land whole before their word.
    const std::pair<size_t, size_t> mixed[] = {{0, 16}, {4096, 4099}, {kPiece, kPiece}, {3 * kPiece, 6 * kPiece + 8}};
    size_t mixed_wrong = 0;
    for (uint32_t r = 0; r < 50 && came; ++r) {
        for (size_t i = 0; i < n; ++i) frame[i] = float((i * 7 + r * 131) % 2048);
        std::vector<Backend::Piece> ps;
        for (const auto& [at, bytes] : mixed) ps.push_back({(const uint8_t*)frame + at, stage.get(), at, bytes, pin});
        const Ticket t = g.submit();
        while (!g.done(t)) {}
        const auto t0 = std::chrono::steady_clock::now();
        came = g.land(ps.data(), ps.size(), t, *words, 32, ++value);
        while (came && word->load(std::memory_order_acquire) != value) came = std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5);
        std::vector<uint8_t> got(kBytes);
        g.read(*stage, 0, got.data(), kBytes);
        for (const auto& [at, bytes] : mixed) mixed_wrong += std::memcmp(got.data() + at, (const uint8_t*)frame + at, bytes) != 0;
    }
    require(came && !mixed_wrong, "pieces of mixed sizes in one call were not all there at their word");
    // Calls end in the order they were made: at the word of 16 bytes sent behind 6 MiB, the 6 MiB are there too, though its own word was moved on by the host the round before.
    size_t late = 0;
    auto* const moved = const_cast<std::atomic<uint64_t>*>(word);
    for (uint32_t r = 0; r < 100 && came; ++r) {
        for (size_t i = 0; i < n; ++i) frame[i] = float((i * 5 + r * 173) % 4096);
        const Backend::Piece large{(const uint8_t*)frame, stage.get(), 0, 6 * kPiece, pin}, small{(const uint8_t*)frame + 7 * kPiece, stage.get(), 7 * kPiece, 16, pin};
        const Ticket t = g.submit();
        while (!g.done(t)) {}
        const auto t0 = std::chrono::steady_clock::now();
        const uint64_t v = value += 2;
        came = g.land(&large, 1, t, *words, 32, v) && g.land(&small, 1, t, *words, 40, v);
        while (came && other->load(std::memory_order_acquire) != v) came = std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5);
        late += word->load(std::memory_order_acquire) < v;
        moved->store(v + 1, std::memory_order_release);
        std::vector<uint8_t> got(6 * kPiece);
        g.read(*stage, 0, got.data(), got.size());
        late += std::memcmp(got.data(), frame, got.size()) != 0;
    }
    ++value;
    require(came, "a landing on a word the host had moved on was refused, or its word did not come");
    require(!late, "a call ended before the call made before it");
    const auto mid = [](std::vector<double>& v) { return v.empty() ? 0.0 : (std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end()), v[v.size() / 2]); };
    const std::map<std::string, size_t> lands = g.take_kernel_paths().lands;
    const auto count = [&](const char* k) { const auto it = lands.find(k); return it == lands.end() ? size_t(0) : it->second; };
    require(count("landed") > 0 && !count("failed"), "a landing failed");
    std::cout << (traffic ? "  land beside HIP copies: a 1 MiB piece in " : "  land: a 1 MiB piece in ") << mid(idle) << " us idle, " << mid(beside) << " us beside kernels, " << mid(paired) << " us with two under way; " << rounds << " landings over a kernel's bytes and " << queued << " read by a kernel queued before them, " << wrong << " wrong floats\n";
    const Backend::Piece past{(const uint8_t*)frame + kBytes - 16, stage.get(), 0, 32, pin}, plain{want.data(), stage.get(), 0, 16, pin};
    require(!g.land(&past, 1, 0, *words, 32, value + 1) && !g.land(&plain, 1, 0, *words, 32, value + 1), "memory outside a registration was taken");
    g.raise(g.submit());
}

// Landings come while a copy to host memory on the stream beside waits for the main stream, which itself waits for a word given only once the landing is there, as a held step waits for its experts while a state is kept.
void land_beside_copy(Backend& g) {
    if (!g.lands()) return;
    using Clock = std::chrono::steady_clock;
    constexpr size_t kPiece = size_t(1) << 20, kKept = 32 * kPiece, kRounds = 300;
    std::vector<uint8_t> memory(kPiece + 4096);
    uint8_t* const frame = (uint8_t*)(((uintptr_t)memory.data() + 4095) & ~uintptr_t(4095));
    const std::shared_ptr<void> pin = g.pin_frame(frame, kPiece);
    require(pin != nullptr, "a landing beside a kept copy: its frame is not registered");
    if (!pin) return;
    const BufferPtr stage = g.alloc(kPiece), sum = g.alloc(kPiece), kept = g.alloc(kKept), host = g.alloc(kKept, Memory::host), words = g.alloc(64, Memory::host_coherent);
    settle_drops(g);
    const auto* const word = reinterpret_cast<const std::atomic<uint64_t>*>((const uint8_t*)words->host_ptr() + 32);
    auto* const gate = reinterpret_cast<std::atomic<uint64_t>*>((uint8_t*)const_cast<void*>(words->host_ptr()) + 48);
    size_t late = 0, refused = 0;
    double longest = 0, recorded = 0;
    for (uint64_t r = 1; r <= kRounds && late < 3; ++r) {
        rocm_wait_word(g, *words, 48, r);
        g.add({sum.get(), 0}, {stage.get(), 0}, kPiece / sizeof(float));
        const Ticket after = g.submit();
        // The landing is another thread's, as the expert ring's reader's is, a little later each round.
        std::thread lands([&] {
            core::nap(std::chrono::microseconds(20 * (r % 25)));
            const Backend::Piece p{frame, stage.get(), 0, kPiece, pin};
            const auto t0 = Clock::now();
            const auto ms = [&] { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); };
            if (!g.land(&p, 1, 0, *words, 32, r)) ++refused;
            else
                while (word->load(std::memory_order_acquire) != r && ms() < 2000) std::this_thread::yield();
            late += ms() >= 2000, longest = std::max(longest, ms());
            gate->store(r, std::memory_order_release);
        });
        const auto t0 = Clock::now();
        g.begin_beside();
        g.copy(*host, 0, *kept, 0, kKept);
        const Ticket copied = g.submit_beside();
        recorded = std::max(recorded, std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        lands.join();
        g.wait(after), g.wait(copied);
        g.wait_landings();
    }
    std::cout << "  land: beside a kept copy that waits, " << late << " landings came late and " << refused << " were refused, the longest took " << longest << " ms, and recording the copy at most " << recorded << " ms\n";
    require(!late && !refused, "a landing stood behind a copy on the stream beside that waits for the main stream");
}

// Copies nobody waits for yet (Backend::copy_behind) on the card: their bytes whole, a cut one's up to what it says is there and none past it, and a landing beside one within two pieces.
void copies_behind(Backend& g) {
    if (!g.lands()) return;
    using Clock = std::chrono::steady_clock;
    using S = Backend::BehindAt::State;
    constexpr size_t kMiB = size_t(1) << 20, kBytes = 17 * kMiB + 4096;
    std::vector<uint8_t> memory(2 * kBytes + 4096), seen(kBytes), none(kBytes);
    uint8_t* const frame = (uint8_t*)(((uintptr_t)memory.data() + 4095) & ~uintptr_t(4095));
    for (size_t i = 0; i < kBytes; ++i) frame[i] = uint8_t(i * 31 + (i >> 12) + 1) | 1;
    const std::shared_ptr<void> pin = g.pin_frame(frame, 2 * kBytes);
    require(pin != nullptr, "copies behind: a frame is not registered");
    if (!pin) return;
    const BufferPtr to = g.alloc(kBytes), stage = g.alloc(kMiB), words = g.alloc(64, Memory::host_coherent);
    settle_drops(g);
    const auto word = [&](size_t at) { return reinterpret_cast<const std::atomic<uint64_t>*>((const uint8_t*)words->host_ptr() + at)->load(std::memory_order_acquire); };
    const auto since = [](Clock::time_point t0) { return std::chrono::duration<double, std::micro>(Clock::now() - t0).count(); };
    const auto median = [](std::vector<double> v) { return std::sort(v.begin(), v.end()), v.empty() ? 0.0 : v[v.size() / 2]; };
    const Backend::Piece whole{frame, to.get(), 0, kBytes, pin}, one{frame, stage.get(), 0, kMiB, pin};
    const auto clear = [&] {
        g.write(*to, 0, none.data(), kBytes);
        const Ticket t = g.submit();
        g.wait(t);
        return t;
    };
    // Until `b` is in a state of its end, asked as the ring's reader does, or 5 s.
    const auto end = [&](const Backend::BehindPtr& b) {
        const auto t0 = Clock::now();
        while (g.copies_go_on() && since(t0) < 5e6) core::nap(std::chrono::microseconds(50));
        return g.copy_at(b);
    };
    std::vector<double> land, behind, alone, beside;
    bool right = true;
    uint64_t v = 0;
    for (int r = 0; r < 30 && right; ++r) {
        Ticket t = clear();
        auto t0 = Clock::now();
        right = g.land(&whole, 1, t, *words, 0, ++v);
        while (right && word(0) != v) right = since(t0) < 5e6;
        land.push_back(since(t0));
        g.read(*to, 0, seen.data(), kBytes);
        right = right && !std::memcmp(seen.data(), frame, kBytes);
        g.wait_landings();
        t = clear(), t0 = Clock::now();
        const auto b = g.copy_behind(&whole, 1, t, r % 2 != 0);
        const Backend::BehindAt a = b ? end(b) : Backend::BehindAt{};
        behind.push_back(since(t0));
        g.read(*to, 0, seen.data(), kBytes);
        right = right && b && a.state == S::landed && a.there == kBytes && !std::memcmp(seen.data(), frame, kBytes);
        // A landing alone, and one that finds a copy under way.
        for (const bool with : {false, true}) {
            t = clear();
            const auto under = with ? g.copy_behind(&whole, 1, t, true) : nullptr;
            t0 = Clock::now();
            right = right && (!with || under) && g.land(&one, 1, t, *words, 0, ++v);
            while (right && word(0) != v) right = since(t0) < 5e6;
            (with ? beside : alone).push_back(since(t0));
            if (with) right = right && end(under).state == S::landed;
            g.wait_landings();
        }
    }
    require(right, "copies behind: a copy or a landing beside it was refused, did not end or brought other bytes");
    bool cut_right = true;
    size_t kept = 0;
    for (int r = 0; r < 20 && cut_right; ++r) {
        const Ticket t = clear();
        const auto b = g.copy_behind(&whole, 1, t, false);
        const auto t0 = Clock::now();
        while (b && g.copy_at(b).there < size_t(r % 8) * kMiB && since(t0) < 5e6) std::this_thread::yield();
        g.copy_cut(b);
        const Backend::BehindAt a = end(b);
        g.read(*to, 0, seen.data(), kBytes);
        const size_t nothing = (size_t)std::count(seen.begin() + (std::ptrdiff_t)a.there, seen.end(), uint8_t(0));
        cut_right = b && (a.state == S::cut || a.state == S::landed) && a.sent == a.there && !std::memcmp(seen.data(), frame, a.there) && nothing == kBytes - a.there;
        kept += a.state == S::cut;
    }
    require(cut_right && kept > 10, "copies behind: a cut copy brought other bytes than it says, or none was cut before its end");
    // One slot back to the host through the ring the expert cache copies its leavers on.
    backend::ExpertSlots slots;
    slots.slots = 1, slots.stack[0].dst = to.get(), slots.stack[0].stride = kBytes;
    const backend::ExpertShape shape = slots.shape();
    const backend::ExpertShape* const shapes[1] = {&shape};
    format::ReadQueue reads;
    backend::ExpertTier tier(kBytes, 1, 0, [] { return std::optional<size_t>(size_t(1) << 30); }, reads);
    slots.tier = &tier, slots.tier_layer = tier.add_layer(1, 1, slots.shape(), {}, {});
    g.ready_frames(slots);
    g.write(*to, 0, frame, kBytes);
    const Ticket filled = g.submit();
    g.wait(filled);
    const uint32_t which = 0;
    uint8_t* const host = frame + kBytes;
    std::vector<double> back;
    bool came = true, same = true;
    for (uint64_t r = 1; r <= 30 && came; ++r) {
        std::memset(host, 0, kBytes);
        const auto t0 = Clock::now();
        came = g.queue_expert_slots(slots, &which, &host, shapes, 1, filled) && g.ticket_expert_slots(*words, 8, r);
        while (came && word(8) != r) came = since(t0) < 5e6;
        back.push_back(since(t0));
        same = same && !std::memcmp(host, frame, kBytes);
    }
    require(came, "copies behind: a slot's copy back was refused or did not come");
    require(same, "copies behind: a slot's copy back brought other bytes");
    // Slots a kernel wrote last, small enough to lie whole in the device's cache, which an engine reads and writes past (issue 2286).
    // Behind the kernel's ticket slot 0 comes back with the kernel's values, and slot 1 keeps the bytes a landing brings when the cache is written back after it; 100 rounds behind an older ticket tell whether this device shows the difference.
    constexpr size_t kInCache = 256 * 1024, kFloats = kInCache / sizeof(float), kEarly = 100, kRounds = 5000;
    backend::ExpertSlots two;
    two.slots = 2, two.stack[0].dst = to.get(), two.stack[0].stride = kInCache;
    const backend::ExpertShape in_cache = two.shape();
    const backend::ExpertShape* const both[2] = {&in_cache, &in_cache};
    const uint32_t from[2] = {0, 1};
    uint8_t* const ends[2] = {host, host + kInCache};
    std::vector<float> fill(2 * kFloats, 1.0f);
    const BufferPtr ones = g.alloc(2 * kInCache);
    g.write(*ones, 0, fill.data(), 2 * kInCache);
    std::fill(fill.begin(), fill.end(), 0.0f);
    g.write(*to, 0, fill.data(), 2 * kInCache);
    Ticket last = g.submit();
    g.wait(last);
    size_t wrong[2][2] = {}, rounds = 0;
    came = true;
    const auto until = [&](size_t at) {
        const auto t0 = Clock::now();
        while (came && word(at) != v) came = since(t0) < 5e6;
    };
    for (uint64_t r = 1; r <= kEarly + kRounds && came; ++r) {
        const bool early = r <= kEarly;
        const Ticket old = last;
        g.add({to.get(), 0}, {ones.get(), 0}, 2 * kFloats);
        if (early) std::this_thread::sleep_for(std::chrono::milliseconds(2));
        else last = g.submit();
        while (!early && !g.done(last)) {}
        const uint8_t* const lands = frame + 4096 * (r % 64);
        const Backend::Piece piece{lands, to.get(), kInCache, kInCache, pin};
        ++v;
        came = g.queue_expert_slots(two, from, ends, both, 1, early ? old : last) && g.ticket_expert_slots(*words, 8, v) && g.land(&piece, 1, early ? old : last, *words, 0, v);
        until(8), until(0);
        const float* const got = (const float*)host;
        wrong[early][0] += std::any_of(got, got + kFloats, [&](float x) { return x != float(r); });
        // The next submission writes the cache back, and the copy back then reads what memory holds.
        g.add({stage.get(), 0}, {stage.get(), 0}, 16);
        last = g.submit(), g.wait(last), ++v;
        came = came && g.queue_expert_slots(two, from + 1, ends + 1, both, 1, last) && g.ticket_expert_slots(*words, 8, v);
        until(8);
        wrong[early][1] += std::memcmp(host + kInCache, lands, kInCache) != 0;
        rounds += came && !early;
    }
    std::printf("backend-rocm: slots in the device's cache: behind their ticket %zu of %zu copied back and %zu landed wrong, before it %zu and %zu of %zu\n", wrong[0][0], rounds, wrong[0][1], wrong[1][0], wrong[1][1], kEarly);
    require(came, "copies behind: a copy of a slot in the device's cache was refused or did not come");
    require(!wrong[0][0] && !wrong[0][1], "copies behind: the ticket of the kernel that wrote a slot does not prove its bytes in memory");
    g.wait_expert_slots();
    const auto lands = g.take_kernel_paths().lands;
    const auto rate = [&](const std::vector<double>& us) { return double(kBytes) / 1e3 / median(us); };
    std::printf("backend-rocm: copies of %zu bytes by %s: landing %.2f GB/s, behind %.2f GB/s, slot back %.2f GB/s; a landing of 1 MiB %.0f us alone, %.0f us beside a copy behind\n", kBytes,
                lands.count("by_kernel") ? "the copy kernel" : "a copy engine", rate(land), rate(behind), rate(back), median(alone), median(beside));
}

void landed_reads(Backend& g) {
    if (!g.lands()) return;
    constexpr size_t kPage = 4096, rounds = 50;
    for (const size_t bytes : {kPage, 16 * kPage, 512 * kPage}) {
        const size_t n = bytes / sizeof(float);
        std::vector<uint8_t> memory(bytes + kPage);
        float* const frame = (float*)(((uintptr_t)memory.data() + kPage - 1) & ~uintptr_t(kPage - 1));
        const std::shared_ptr<void> pin = g.pin_frame(frame, bytes);
        require(pin != nullptr, "landed reads: a frame is not registered");
        if (!pin) return;
        const std::vector<float> zero(n, 0.0f), one(n, 1.0f);
        const BufferPtr slot = g.alloc(bytes), before = g.alloc(bytes, Memory::host_coherent), after = g.alloc(bytes), words = g.alloc(64, Memory::host_coherent);
        g.write(*slot, 0, one.data(), bytes), g.write(*after, 0, zero.data(), bytes);
        std::memset(const_cast<void*>(before->host_ptr()), 0, bytes);
        settle_drops(g);
        const auto* const first = reinterpret_cast<const std::atomic<float>*>(before->host_ptr());
        // Round r reads r and lands r + 1, so a round that reads the old bytes leaves the sum short and every round moves the first reader's sum.
        float sum = 0, old = 0;
        size_t refused = 0, unread = 0;
        std::string held;
        for (size_t r = 1; r <= rounds && !unread; ++r) {
            std::fill(frame, frame + n, (float)(r + 1)), sum += (float)(r + 1), old += (float)r;
            g.add({before.get(), 0}, {slot.get(), 0}, n);
            rocm_wait_landed(g, *words, 8, r);
            g.add({after.get(), 0}, {slot.get(), 0}, n);
            const Ticket t = g.submit();
            // The landing waits until the first reader's every value is there, since the driver may stop a card's queues for longer than any fixed pause.
            size_t there = 0;
            for (const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5); there < n && std::chrono::steady_clock::now() < until;) {
                while (there < n && first[there].load(std::memory_order_relaxed) == old) ++there;
            }
            unread = n - there;
            if (unread) held = "value " + std::to_string(there) + " of round " + std::to_string(r) + " is " + std::to_string(first[there].load(std::memory_order_relaxed)) + " in place of " + std::to_string(old);
            // The stream's time to reach the word.
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            const Backend::Piece p{frame, slot.get(), 0, bytes, pin};
            if (!g.land(&p, 1, 0, *words, 8, r)) {
                ++refused, reinterpret_cast<std::atomic<uint64_t>*>((uint8_t*)const_cast<void*>(words->host_ptr()) + 8)->store(r, std::memory_order_release);
            }
            g.wait(t);
            g.wait_landings();
        }
        const std::vector<float> got = read(g, *after, n);
        const size_t wrong = size_t(std::count_if(got.begin(), got.end(), [&](float x) { return x != sum; }));
        std::cout << "  landed reads: " << bytes << " bytes, " << wrong << " of " << n << " values old behind the wait, " << unread << " the first reader had not read before a landing\n";
        require(!unread, "landed reads: a first reader had not read its round's old bytes within 5 s, so the round shows nothing: " + held);
        require(!refused, "landed reads: " + std::to_string(refused) + " landings refused");
        require(!wrong, "landed reads: " + std::to_string(wrong) + " of " + std::to_string(n) + " values read bytes from before a landing");
    }
    std::cout << "  landed reads: a pass reads the bytes landed behind its wait\n";
}

std::vector<BackendPtr> rocm_devices(size_t most, bool timing = false);
std::vector<Backend*> raw(const std::vector<BackendPtr>& d, size_t W);
bool groups_refused(const char* what);
// The streams a backend opens (docs/ROCM.md, Streams): a landing's word and copies of slots back come while the main stream waits behind a host word, the landing first, and a tensor group's sum beside landings on both members runs to its end.
void streams_check() {
#if defined(_WIN32)
    return;   // nothing is copied beside the streams there (docs/ROCM.md, Streams)
#endif
    std::vector<BackendPtr> d = rocm_devices(2);
    Backend& g = *d[0];
    using Clock = std::chrono::steady_clock;
    constexpr size_t kPiece = size_t(1) << 20;
    std::vector<uint8_t> memory(kPiece + 4096);
    uint8_t* const frame = (uint8_t*)(((uintptr_t)memory.data() + 4095) & ~uintptr_t(4095));
    const std::shared_ptr<void> pin = g.pin_frame(frame, kPiece);
    require(pin != nullptr, "streams: a frame is not registered");
    if (!pin) return;
    const BufferPtr stage = g.alloc(kPiece), busy = g.alloc(kPiece), words = g.alloc(64, Memory::host_coherent);
    // 8 slots of 8 MiB, which take about 5 ms back to the host on an MI50.
    constexpr size_t kSlot = size_t(8) << 20, kSlots = 8;
    std::vector<uint8_t> slot_bytes(kSlot * kSlots), back(kSlot * kSlots + 4096);
    for (size_t i = 0; i < slot_bytes.size(); ++i) slot_bytes[i] = uint8_t(i * 31 + (i >> 12));
    uint8_t* const back_at = (uint8_t*)(((uintptr_t)back.data() + 4095) & ~uintptr_t(4095));
    const std::shared_ptr<void> back_pin = g.pin_frame(back_at, slot_bytes.size());
    require(back_pin != nullptr, "streams: the memory for the slots is not registered");
    if (!back_pin) return;
    const BufferPtr slot_buf = g.alloc(slot_bytes.size());
    g.write(*slot_buf, 0, slot_bytes.data(), slot_bytes.size());
    backend::ExpertSlots slots;
    slots.slots = kSlots, slots.stack[0].dst = slot_buf.get(), slots.stack[0].stride = kSlot;
    uint32_t which[kSlots];
    uint8_t* to[kSlots];
    const backend::ExpertShape shape = slots.shape();
    const backend::ExpertShape* shapes[kSlots];
    for (size_t i = 0; i < kSlots; ++i) which[i] = (uint32_t)i, to[i] = back_at + i * kSlot, shapes[i] = &shape;
    format::ReadQueue reads;
    backend::ExpertTier tier(kSlot, 1, 0, [] { return std::optional<size_t>(size_t(1) << 30); }, reads);
    slots.tier = &tier, slots.tier_layer = tier.add_layer(kSlots, kSlots, slots.shape(), {}, {});
    g.ready_frames(slots);
    g.sync();
    const Ticket filled = g.submit();
    g.wait(filled);
    auto* const gate = reinterpret_cast<std::atomic<uint64_t>*>((uint8_t*)const_cast<void*>(words->host_ptr()) + 8);
    const auto* const word = reinterpret_cast<const std::atomic<uint64_t>*>((const uint8_t*)words->host_ptr() + 16);
    settle_drops(g);
    void* dropped = nullptr;
    hip_check(hip().hipSetDevice(used[0]), "hipSetDevice");
    hip_check(hip().hipMalloc(&dropped, 4096), "hipMalloc");
    rocm_wait_word(g, *words, 8, 1);
    g.add({busy.get(), 0}, {busy.get(), 0}, 16);
    const Ticket held = g.submit();
    // A releaser lets the main stream go after 5 s, so a landing behind it fails the check rather than hanging it, and an exception lets it go before it leaves.
    std::atomic<bool> freeing{false}, freed{false}, late{false};
    hipError_t set = hipSuccess, let_go = hipSuccess;
    std::thread releaser, freer;
    struct Ends {
        std::atomic<uint64_t>* gate;
        std::thread &releaser, &freer;
        void operator()() {
            gate->store(1, std::memory_order_release);
            if (releaser.joinable()) releaser.join();
            if (freer.joinable()) freer.join();
        }
        ~Ends() { (*this)(); }
    } ends{gate, releaser, freer};
    releaser = std::thread([gate, &late] {
        const auto t0 = Clock::now();
        while (gate->load(std::memory_order_acquire) == 0 && !late) {
            late = Clock::now() - t0 > std::chrono::seconds(5);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        gate->store(1, std::memory_order_release);
    });
    // A hipFree, which waits for every stream and so for the held one, runs beside the rounds, as a buffer dropped in a pass does.
    freer = std::thread([&] {
        set = hip().hipSetDevice(used[0]);
        freeing = true;
        if (set == hipSuccess) let_go = hip().hipFree(dropped);
        freed = true;
    });
    while (!freeing && !late) std::this_thread::yield();
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    // An engine keeps the order of its copies, so a landing behind the copies back never comes before the word behind them; one that does not wait is seen first unless the host was away for all of them, so one such round of 20 tells.
    const auto* const back_word = word + 1;
    const Backend::Piece p{frame, stage.get(), 0, kPiece, pin};
    bool queued = true, taken = true, first = false;
    double ms = 0, back_ms = 0;
    uint64_t rounds = 0;
    while (queued && taken && !first && rounds < 20) {
        ++rounds;
        const auto t0 = Clock::now();
        const auto since = [&] { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); };
        queued = g.queue_expert_slots(slots, which, to, shapes, kSlots, filled) && g.ticket_expert_slots(*words, 24, rounds);
        // Where the backend lands nothing, the copies back alone must come.
        taken = queued && (!g.lands() || g.land(&p, 1, 0, *words, 16, rounds));
        while (taken && g.lands() && word->load(std::memory_order_acquire) != rounds) taken = since() < 5000.0;
        first = !g.lands() || (taken && back_word->load(std::memory_order_acquire) != rounds);
        ms = since();
        g.wait_expert_slots();
        back_ms = since();
    }
    const bool behind = !g.done(held) && !late, beside_free = freeing && !freed && !late;
    ends();
    require(set == hipSuccess && let_go == hipSuccess, "streams: the hipFree beside the rounds failed");
    require(beside_free, "streams: the hipFree beside the rounds ended before the held stream was let go, so the rounds did not run beside one");
    g.wait(held);
    require(taken && behind, "streams: a landing was refused or its word did not come with the main stream held behind a host word");
    require(queued && !std::memcmp(back_at, slot_bytes.data(), slot_bytes.size()), "streams: slots copied back with the main stream held behind a host word do not hold their bytes");
    require(first, "streams: a landing of 1 MiB came behind 64 MiB copied back in each of " + std::to_string(rounds) + " rounds, so it waited for them");
    // A pass that waits on the device for the word behind its copies back, round after round, as a cached step's pull does.
    (void)g.take_kernel_paths();
    double slowest = 0;
    for (uint64_t r = 0; queued && r < 100 && slowest < 5000.0; ++r) {
        const auto t0 = Clock::now();
        const uint64_t v = rounds + 1 + r;
        queued = g.queue_expert_slots(slots, which, to, shapes, kSlots, held) && g.ticket_expert_slots(*words, 24, v);
        if (!queued) break;
        rocm_wait_word(g, *words, 24, v);
        g.add({busy.get(), 0}, {busy.get(), 0}, 16);
        const Ticket pass = g.submit();
        g.wait_expert_slots();
        g.wait(pass);
        slowest = std::max(slowest, std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    }
    require(queued && slowest < 5000.0, "streams: a pass that waits for its copies back was refused them or waited " + std::to_string(slowest) + " ms");
    const auto by = g.take_kernel_paths().lands;
    const bool by_kernel = by.count("by_kernel") && by.at("by_kernel");
    const char* const sdma = std::getenv("HSA_ENABLE_SDMA");
    require(!g.lands() || by_kernel || !sdma || std::string(sdma) != "0", "streams: with the copy engines turned off the copy kernel made no copy back");
    std::cout << "  streams: 100 passes that wait for 64 MiB copied back, slowest " << slowest << " ms, " << (by_kernel ? "by the copy kernel" : g.lands() ? "by a copy engine" : "by HIP") << "\n";
    if (!g.lands()) return;
    std::cout << "  streams: a landing's word in " << ms << " ms and 64 MiB copied back in " << back_ms << " ms with the main stream held, round " << rounds << "\n";
    if (d.size() < 2) return;
    const std::vector<Backend*> group = raw(d, 2);
    constexpr size_t rows = 64, width = 97;
    std::unique_ptr<Collective> c = d[0]->join(group, rows, width);
    require(c != nullptr, "streams: two ROCm devices joined no collective");
    if (!c) return;
    // Each member's landings run beside the sum: 19 pieces on member 0, whose frame is registered, and none on the other.
    const std::vector<float> held1(rows * width, 1.0f), held2(rows * width, 2.0f);
    double worst = 0;
    size_t wrong = 0;
    for (int r = 0; r < 50 && worst < 5.0; ++r) {
        group[0]->write(*c->partial(0).buffer, c->partial(0).offset * sizeof(float), held1.data(), held1.size() * sizeof(float));
        group[1]->write(*c->partial(1).buffer, c->partial(1).offset * sizeof(float), held2.data(), held2.size() * sizeof(float));
        const auto s0 = Clock::now();
        const uint64_t v = rounds + 1 + (uint64_t)r;
        const bool took = g.land(&p, 1, 0, *words, 16, v);
        c->sum_in_place(rows, width);
        for (Backend* b : group) b->sync();
        while (took && word->load(std::memory_order_acquire) != v && Clock::now() - s0 < std::chrono::seconds(5)) {}
        worst = std::max(worst, std::chrono::duration<double>(Clock::now() - s0).count());
        for (size_t m = 0; m < 2; ++m) {
            std::vector<float> got(rows * width);
            group[m]->read(*c->partial(m).buffer, c->partial(m).offset * sizeof(float), got.data(), got.size() * sizeof(float));
            for (float x : got) wrong += x != 3.0f;
        }
        wrong += !took;
    }
    require(!wrong && worst < 5.0, "streams: a group's sum beside a landing gave " + std::to_string(wrong) + " wrong floats or refused calls, slowest round " + std::to_string(worst) + " s");
    std::cout << "  streams: 50 group sums beside landings, slowest " << worst * 1e3 << " ms\n";
}

// A step's copy back on a card whose pulls read the host's tier in place: every seated expert a pull takes the slot of and the tier has no frame for leaves its slot's bytes in a registered frame of lower need, and the step's bits hold.
template <class Step>
void expert_copy_back(Backend& g, Step&& run, const std::vector<float>& picked_words, const std::vector<uint8_t> host[3], const backend::ExpertShape& shape, format::ReadQueue& reads) {
    const size_t ne = 512, k = picked_words.size(), few = 24;
    std::vector<uint32_t> picked(k);
    std::memcpy(picked.data(), picked_words.data(), k * 4);
    // The seated experts: the router's experts the step does not pick and the load does not warm, one a slot, each with need so the frames warmed for experts it never picks are below them.
    std::vector<uint32_t> seated;
    const std::vector<uint32_t> warmed = {2, 6, 10, 16, 20};
    for (uint32_t e = 0; e < few && seated.size() < k; ++e)
        if (std::find(picked.begin(), picked.end(), e) == picked.end() && std::find(warmed.begin(), warmed.end(), e) == warmed.end()) seated.push_back(e);
    require(seated.size() == k, "backend-rocm: copy back: the router left fewer than k experts to seat");
    std::vector<double> seed(ne, 0.0);
    for (const uint32_t e : seated) seed[e] = 1.0;
    const size_t frames64 = 64 * backend::ExpertTier::whole_pages(shape.end);
    backend::ExpertTier tier(shape.end, ne, frames64, [&] { return std::optional<size_t>(2 * frames64); }, reads);
    tier.add_layer(ne, k, shape, seated, seed);
    size_t warm = 0;
    for (uint32_t e = 0; e < ne && warm < 2 * k + warmed.size(); ++e) {
        const bool picked_or_warmed = std::find(warmed.begin(), warmed.end(), e) != warmed.end();
        if (!picked_or_warmed && e < few) continue;
        if (uint8_t* to = tier.warm(0, e)) {
            for (size_t i = 0; i < shape.stacks; ++i) std::memcpy(to + shape.at[i], host[i].data() + e * shape.stride[i], shape.stride[i]);
            ++warm;
        }
    }
    // The load's call alone has the frames registered, before any step.
    backend::ExpertSlots loaded;
    loaded.tier = &tier, loaded.frame_at = shape.at[0];
    for (size_t i = 0; i < shape.stacks; ++i) loaded.stack[i].stride = shape.stride[i];
    g.ready_frames(loaded);
    for (int i = 0; i < 10000 && tier.counts().pinned < warm; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    require(tier.counts().pinned == warm, "backend-rocm: copy back: the card did not register the load's frames");
    const bool same = run(tier, k, seated);
    const backend::ExpertTier::Counts c = tier.counts();
    require(same, "backend-rocm: copy back: a step whose pulls took every seated expert's slot kept the bits");
    require(c.left == k && c.kept + c.unregistered + c.ruled + c.busy + c.outranked + c.unneeded + c.lost == c.left && c.unregistered == 0 && c.kept > 0 && c.lost == 0 && c.stranded == 0,
            "backend-rocm: copy back: every seated expert that left counted once, and some kept, none lost or stranded");
    // A step from empty slots runs both ring halves again, which releases the first step's frames; it pulls only experts the tier holds, so it gives none of them away.
    require(run(tier, k, {}), "backend-rocm: copy back: a later step from empty slots kept the bits");
    size_t found = 0;
    for (const uint32_t e : seated) {
        const uint8_t* at = tier.holds(0, e);
        if (!at) continue;
        bool equal = true;
        for (size_t i = 0; i < shape.stacks; ++i) equal = equal && std::memcmp(at + shape.at[i], host[i].data() + e * shape.stride[i], shape.stride[i]) == 0;
        require(equal, "backend-rocm: copy back: a kept expert's frame holds other bytes than its slot had");
        ++found;
    }
    require(found == c.kept, "backend-rocm: copy back: the seated experts the tier holds are the copies back counted kept");
    std::cout << "backend-rocm: copy back: " << c.left << " experts left their slots, " << c.kept << " kept by copy back, " << c.busy << " whose frames waves held, " << c.outranked << " needed less than every frame's\n";
}

// The host tier's need by reply rows, with a step's copy back where the device registers frames, which no Windows build does.
void reply_need(Backend& g) {
#if defined(_WIN32)
    const bool copies_back = false;
    if (g.caches_experts()) std::cout << "backend-rocm: reply need's copy back skipped, no frame is registered on Windows\n";
#else
    const bool copies_back = true;
#endif
    moe::check_reply_need(g, [](uint32_t, size_t nin, size_t rows, uint32_t seed) { return q8_matrix(nin, rows, seed); }, require, "backend-rocm", copies_back);
}

// A cached step from the host's tier, some experts warm: each pull reads its frame in place, with the bits of every expert on the device and of the generic ring, and with `first` a second card reads the frames `first` registered.
// Shrinks forced while the waves run let frames go and keep the bits, every pull counted on one path and every step under a time limit; a Windows module's pull is told its allocations, so it reads every frame through the ring.
void expert_frames(Backend& g, int warm = 20, Backend* first = nullptr) {
    if (!g.caches_experts()) return;
    const size_t nin = 2560, ne = 512, k = 10, ff = 320, few = 24;
    const uint32_t q8 = quant::GGML_TYPE_Q8_0;
    const std::vector<float> h = row_classes::values(nin, 181), rgw = row_classes::values(nin, 182, 0.01f), zero(nin, 0.0f);
    std::vector<float> router(ne * nin);
    double hh = 0;
    for (float v : h) hh += double(v) * v;
    for (size_t e = 0; e < ne; ++e)
        for (size_t i = 0; i < nin; ++i) router[e * nin + i] = float(h[i] * (e < few ? 1.0 + 0.17 * double((e * 7) % few) : -10.0) / hh);
    auto hb = g.adopt(h.data(), h.size() * 4), rb = g.adopt(router.data(), router.size() * 4), gb = g.adopt(rgw.data(), nin * 4), zb = g.adopt(zero.data(), nin * 4);
    const size_t stride[3] = {quant::row_bytes(q8, nin, ff), quant::row_bytes(q8, nin, ff), quant::row_bytes(q8, ff, nin)};
    const std::filesystem::path path = std::filesystem::temp_directory_path() / ("llmx-expert-frames-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".bin");
    // Declared before the file's reader, so the reader has closed it by then.
    struct Removed {
        const std::filesystem::path& path;
        ~Removed() {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    } const removed{path};
    std::vector<uint8_t> host[3];
    BufferPtr whole[3];
    uint64_t file_at[3] = {0, 0, 0};
    {
        std::ofstream out(path, std::ios::binary);
        for (int i = 0; i < 3; ++i) {
            const std::vector<uint8_t> m = i < 2 ? q8_matrix(nin, few * ff, 183 + (uint32_t)i) : q8_matrix(ff, few * nin, 185);
            host[i].assign(ne * stride[i], 0);
            std::memcpy(host[i].data(), m.data(), m.size());
            whole[i] = g.alloc(host[i].size());
            g.write(*whole[i], 0, host[i].data(), host[i].size());
            // The router picks none past `few`, so the file ends each stack there.
            if (i < 2) file_at[i + 1] = file_at[i] + m.size();
            out.write((const char*)m.data(), (std::streamsize)m.size());
        }
    }
    const format::FileReader file(path.u8string());
    const std::vector<uint8_t> sg = q8_matrix(nin, ff, 186), su = q8_matrix(nin, ff, 187), sd = q8_matrix(ff, nin, 188);
    auto sgb = g.adopt(sg.data(), sg.size()), sub = g.adopt(su.data(), su.size()), sdb = g.adopt(sd.data(), sd.size());
    struct Out {
        BufferPtr scores, ids, weights, gate, up, act, sgate, sup, sact, rg, y;
        std::vector<RowRun> scratch;
    };
    const auto outs = [&] {
        return Out{g.alloc(ne * 4), g.alloc(k * 4), g.alloc(k * 4), g.alloc(k * ff * 4), g.alloc(k * ff * 4), g.alloc(k * ff * 4), g.alloc(ff * 4), g.alloc(ff * 4), g.alloc(ff * 4), g.alloc(4), g.alloc(nin * 4), {}};
    };
    const auto step = [&](Out& o, MoeShared& sh, const BufferPtr w[3]) {
        sh = MoeShared{Projection{{q8, {sgb.get(), 0}}, {o.sgate.get(), 0}, ff}, Projection{{q8, {sub.get(), 0}}, {o.sup.get(), 0}, ff}, {q8, {sdb.get(), 0}}, {o.sact.get(), 0},
                       Projection{{quant::GGML_TYPE_F32, {gb.get(), 0}}, {o.rg.get(), 0}, 1}};
        return MoeStep{Projection{{quant::GGML_TYPE_F32, {rb.get(), 0}}, {o.scores.get(), 0}, ne}, k, backend::RouteRule::softmax(true), {o.ids.get(), 0}, {o.weights.get(), 0},
                       Projection{{q8, {w[0].get(), 0}}, {o.gate.get(), 0}, ff}, Projection{{q8, {w[1].get(), 0}}, {o.up.get(), 0}, ff}, {q8, {w[2].get(), 0}}, {o.act.get(), 0}, &sh, zb.get(), &o.scratch};
    };
    const RowRun decode[1] = {{1, 1}};
    Out ref = outs();
    MoeShared ref_sh;
    g.moe_step(step(ref, ref_sh, whole), {hb.get(), 0}, {ref.y.get(), 0}, nin, 1, {decode, 1}, Dtype::int8);
    const std::vector<float> want = read(g, *ref.y, nin);
    // A tier of every expert, five of the router's picks warm from the load, which reads them through a view of the whole tier as Model::home_stacks gives it; the first takes frame 0, where that view starts.
    backend::ExpertSlots laid;
    for (int i = 0; i < 3; ++i) laid.stack[i].stride = stride[i], laid.stack[i].file = &file, laid.stack[i].file_at = file_at[i];
    const backend::ExpertShape shape = laid.shape();
    const size_t frame_bytes = shape.end;
    // The room leaves 64 frames past the reserve, so none at all is a shrink that lets every frame go.
    const size_t frames64 = 64 * backend::ExpertTier::whole_pages(frame_bytes);
    format::ReadQueue reads;
    std::atomic<size_t> room{2 * frames64};
    const auto make_tier = [&](const std::vector<uint32_t>& in = {2, 6, 10, 16, 20}) {
        auto t = std::make_unique<backend::ExpertTier>(frame_bytes, ne, frames64, [&] { return std::optional<size_t>(room.load()); }, reads);
        t->add_layer(ne, few, shape, {}, {});
        for (const uint32_t e : in)
            if (uint8_t* to = t->warm(0, e))
                for (size_t i = 0; i < shape.stacks; ++i) std::memcpy(to + shape.at[i], host[i].data() + e * stride[i], stride[i]);
        const BufferPtr view = g.wrap_host(t->data(), t->size());
        const BufferPtr sink = g.alloc(stride[0]);
        // Windows HIP may refuse the registration, as the load allows (expert_homes.hpp, Model::home_stacks).
        if (view) g.copy(*sink, 0, *view, size_t(t->holds(0, in[0]) - t->data()), stride[0]);
        return t;
    };
    struct Arm {
        std::vector<float> y;
        uint64_t pulled, kept, in_frame, no_frame, late, unpinned, no_place, landed, fences, by_kernel;
        backend::ExpertTier::Counts tier;
        uint64_t queued = 0, ahead = 0;  // the bytes the step's second wave queued while the first read, and those sent by then
    };
    uint64_t past = 0;  // added to where a step's experts are read, so a step past the file's end reads none
    const auto arm = [&](backend::ExpertTier& tier, bool generic) {
        backend::ExpertSlots slots;
        backend::ExpertSlots::RingCounts counts;
        slots.slots = few, slots.n_expert = ne, slots.cover = 0.5, slots.counts = &counts, slots.tier = &tier;
        BufferPtr dst[3];
        for (int i = 0; i < 3; ++i) {
            dst[i] = g.alloc(few * stride[i]);
            slots.stack[i].dst = dst[i].get(), slots.stack[i].host = host[i].data(), slots.stack[i].stride = stride[i], slots.stack[i].file = &file, slots.stack[i].file_at = file_at[i] + past;
        }
        const std::vector<uint32_t> words = slots.fresh();
        BufferPtr state = g.alloc(words.size() * 4);
        g.write(*state, 0, words.data(), words.size() * 4);
        slots.state = {state.get(), 0};
        slots.state_owner = state;
        Out o = outs();
        MoeShared sh;
        MoeStep m = step(o, sh, dst);
        m.slots = &slots;
        g.generic_kernels(generic);
        // The load's call for a tiered layer, which makes the ring and opens the engine the waves copy slots back on.
        g.ready_frames(slots);
        const uint64_t fences = rocm_landed_fences(g);
        (void)g.take_kernel_paths();
        g.moe_step(m, {hb.get(), 0}, {o.y.get(), 0}, nin, 1, {decode, 1}, Dtype::int8);
        Arm a{read(g, *o.y, nin), 0, 0, 0, 0, 0, 0, 0, 0, rocm_landed_fences(g) - fences, 0, {}};
        g.sync();
        // The copies of both directions that a kernel made for want of an engine.
        const auto lands = g.take_kernel_paths().lands;
        a.by_kernel = lands.count("by_kernel") ? lands.at("by_kernel") : 0;
        g.generic_kernels(false);
        a.pulled = counts.pulled, a.kept = counts.kept, a.in_frame = counts.in_frame, a.no_frame = counts.no_frame, a.late = counts.late, a.unpinned = counts.unpinned, a.no_place = counts.no_place, a.landed = counts.landed;
        a.tier = tier.counts();
        a.queued = counts.land_queued, a.ahead = counts.land_ahead;
        return a;
    };
    const auto bits = [&](const Arm& a) { return a.y.size() == nin && std::memcmp(a.y.data(), want.data(), nin * 4) == 0; };
    const auto counted = [&](const Arm& a) { return a.pulled == k && a.in_frame + a.no_frame + a.late + a.unpinned + a.no_place + a.landed == a.pulled; };
#if defined(_WIN32)
    const bool placed = false;
#else
    const bool placed = true;
#endif
    // A pull from a registered frame lands beside the device's work where the backend lands copies, and is read in the frame by the device's own pull where it does not.
    const auto from_frames = [&](const Arm& a) { return g.lands() ? a.landed : a.in_frame; };
    const auto other_way = [&](const Arm& a) { return g.lands() ? a.in_frame : a.landed; };
    const auto paths = [&](const Arm& a) {
        return " (" + std::to_string(a.landed) + " landed, " + std::to_string(a.in_frame) + " in a frame, " + std::to_string(a.no_frame) + " with no frame, " + std::to_string(a.late) + " late, " + std::to_string(a.unpinned) + " unpinned, " + std::to_string(a.no_place) + " with no place, " +
               std::to_string(a.kept) + " kept of " + std::to_string(a.pulled) + " pulled, the backend " + (g.lands() ? "lands" : "does not land") + ")";
    };
    const auto in_place_tier = make_tier(), bounce_tier = make_tier();
    const std::string at = std::string(first ? "a second card's " : "an ") + "expert cache step read from its file through the host's tier";
    if (first) {
        require(in_place_tier->registrar(typeid(*first), [first](void* memory, size_t bytes) { return first->pin_frame(memory, bytes); }), at + ": the first card did not become the tier's registrar");
        for (int i = 0; i < 10000 && in_place_tier->counts().pinned < 5; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        require(in_place_tier->counts().pinned == (placed ? 5 : 0), at + ": the first card did not register the load's frames");
    }
    const auto timed = [&](backend::ExpertTier& tier, bool generic, const char* what) {
        const TimeLimit limit(at + ": " + what, 60);
        return arm(tier, generic);
    };
    const Arm in_place = timed(*in_place_tier, false, "a step in place"), bounce = timed(*bounce_tier, true, "a step under --kernels generic");
    require(bits(in_place) && bits(bounce), at + ": the bits of the experts all on the device, in place and through the ring");
    // The pulls the device took from their frames: landed, or without a copy engine all read in place.
    // The first step asks for every frame's registration, a fill's at its commit, which the tier's thread makes beside the reader, so its pulls land once that is done and are copied until then.
    require(counted(in_place) && in_place.kept == k / 2 && from_frames(in_place) + in_place.late == (placed ? k : 0) && other_way(in_place) == 0 && in_place.unpinned == 0 && in_place.no_place == (placed ? 0 : k) && in_place.tier.refused == 0,
            at + ": every pull taken from its frame or copied while its frame's registration was asked for, the load's frames among them" + paths(in_place));
    for (int i = 0; i < 10000 && in_place_tier->counts().asking; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    require(in_place_tier->counts().pinned == (placed ? k : 0), at + ": the tier's thread did not register every frame the first step asked for");
    require(counted(bounce) && bounce.no_place == k && bounce.tier.pinned == 0, at + ": every pull under --kernels generic counted as read through the ring");
    // The step's first wave, its eight lowest ids, comes from the file and its second is in memory, so the second goes to its slots while the first reads: up to 20 cold tiers until the reads last long enough.
    if (!first && g.lands()) {
        std::vector<uint32_t> last(k);
        g.read(*ref.ids, 0, last.data(), last.size() * 4);
        std::sort(last.begin(), last.end());
        last.erase(last.begin(), last.begin() + (std::ptrdiff_t)backend::ExpertRing::kHalf);
        const uint64_t whole_wave = last.size() * (stride[0] + stride[1] + stride[2]);
        Arm beside{};
        int rounds = 0;
        for (; rounds < 20 && (!beside.ahead || beside.queued != whole_wave); ++rounds) {
            const auto tier = make_tier(last);
            require(tier->registrar(typeid(g), [&g](void* memory, size_t bytes) { return g.pin_frame(memory, bytes); }), at + ": the card did not become the tier's registrar");
            for (int i = 0; i < 10000 && tier->counts().pinned < last.size(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            beside = timed(*tier, false, "a step whose second wave is in memory");
            require(bits(beside) && counted(beside) && beside.kept == last.size(), at + ": a second wave sent while the first read kept the bits" + paths(beside));
        }
        std::cout << "backend-rocm: " << at << ": a second wave in memory queued " << beside.queued << " bytes while the first read and sent " << beside.ahead << " of them before the card waited, in round " << rounds << "\n";
        require(beside.queued == whole_wave && beside.ahead, at + ": no step queued a second wave in memory whole and sent bytes of it while the first read, in " + std::to_string(rounds) + " steps");
    }
    // Steps whose experts the tier holds already, so the reader fills a wave as soon as the device has asked for it.
    using Clock = std::chrono::steady_clock;
    const auto ms = [](Clock::duration d) { return std::chrono::duration<double, std::milli>(d).count(); };
    std::vector<double> warm_ms;
    for (int i = 0; i < warm; ++i) {
        const auto t0 = Clock::now();
        const Arm again = timed(*in_place_tier, false, "a step on a warm tier");
        warm_ms.push_back(ms(Clock::now() - t0));
        require(bits(again), at + ": a step on a warm tier kept the bits");
        require(counted(again) && again.kept == k, at + ": a step on a warm tier read no file" + paths(again));
        require(from_frames(again) == (placed ? k : 0) && other_way(again) == 0, at + ": a step on a warm tier took every pull from its registered frame" + paths(again));
        require(!again.landed || !again.fences == !!again.by_kernel, at + ": a step that landed pulls recorded a fence behind their word where an engine landed them, and none where the copy kernel did");
    }
    if (first) return second_card_lands(g, *in_place_tier, few, stride[0] + stride[1] + stride[2], at);
    // A step whose experts cannot be read ends with the ring's fault, its pulls refusing the failed tickets, and the next one starts from an empty cache.
    {
        const auto failing = make_tier(), fresh = make_tier();
        std::string fault;
        past = uint64_t(1) << 40;
        try {
            const TimeLimit limit(at + ": a step whose experts cannot be read", 60);
            (void)arm(*failing, false);
        } catch (const std::exception& e) {
            fault = e.what();
        }
        past = 0;
        require(fault.find("found its experts unread") != std::string::npos, at + ": a step whose experts cannot be read did not end with the ring's fault");
        const TimeLimit limit(at + ": a step after a fault", 60);
        require(bits(arm(*fresh, false)), at + ": a step after a fault kept the bits");
    }
    // Shrinks to no room and back, forced over and over while the waves run and the reader waits on the next wave's ticket, for up to 20 steps until one has let frames go.
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> shrinks{0};
    std::thread shrink([&] {
        for (bool none = true; !stop.load(); none = !none) {
            room = none ? 0 : 2 * frames64;
            in_place_tier->refresh(true);
            shrinks.fetch_add(1);
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    });
    while (shrinks.load() < 2) std::this_thread::yield();
    uint64_t dropped = in_place.tier.dropped;
    for (int i = 0; i < 20 && dropped == in_place.tier.dropped; ++i) {
        const Arm shrunk = timed(*in_place_tier, false, "a step under forced shrinks");
        require(bits(shrunk) && counted(shrunk), at + ": a step under forced shrinks kept the bits and counted every pull on one path");
        dropped = shrunk.tier.dropped;
    }
    stop = true;
    shrink.join();
    require(dropped > in_place.tier.dropped, at + ": 20 steps under forced shrinks let no frame go");
    // 50 steps beside shrinks to no room one at a time, each timed from the shrink until the tier's thread has given back every frame it let go, then the room back; the figures are printed beside the warm steps', not required.
    std::vector<double> drop_ms, shrunk_ms;
    stop = false;
    std::thread measured([&] {
        while (!stop.load()) {
            room = 0;
            const auto t0 = Clock::now();
            in_place_tier->refresh(true);
            if (in_place_tier->counts().leaving) {
                while (in_place_tier->counts().leaving && Clock::now() - t0 < std::chrono::seconds(5)) std::this_thread::sleep_for(std::chrono::microseconds(20));
                drop_ms.push_back(ms(Clock::now() - t0));
            }
            room = 2 * frames64;
            in_place_tier->refresh(true);
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    });
    for (int i = 0; i < 50; ++i) {
        const auto t0 = Clock::now();
        const Arm shrunk = timed(*in_place_tier, false, "a step beside measured shrinks");
        shrunk_ms.push_back(ms(Clock::now() - t0));
        require(bits(shrunk) && counted(shrunk), at + ": a step beside measured shrinks kept the bits and counted every pull on one path");
    }
    stop = true;
    measured.join();
    const auto at_q = [](std::vector<double> v, double q) { return v.empty() ? 0.0 : (std::sort(v.begin(), v.end()), v[std::min(v.size() - 1, size_t(q * double(v.size())))]); };
    std::cout << "backend-rocm: " << at << ": " << drop_ms.size() << " shrinks' drops given back in p50 " << at_q(drop_ms, 0.5) << " ms, p99 " << at_q(drop_ms, 0.99) << " ms, max " << at_q(drop_ms, 1.0)
              << " ms; a step's p50 " << at_q(warm_ms, 0.5) << " ms on a warm tier and " << at_q(shrunk_ms, 0.5) << " ms beside the shrinks\n";
    // The copy back's frames start 1 KiB in, so a copy that packed the stacks from the frame's first byte would land where no pull reads them.
    laid.frame_at = 1024;
    if (!first && placed) expert_copy_back(g, [&](backend::ExpertTier& tier, size_t slots, const std::vector<uint32_t>& seated) {
        // The step of `arm` on `slots` slots that start holding `seated`, their bytes written in, so each pull takes a seated expert's slot.
        backend::ExpertSlots c;
        backend::ExpertSlots::RingCounts counts;
        c.slots = slots, c.n_expert = ne, c.cover = 0.5, c.counts = &counts, c.tier = &tier, c.frame_at = laid.frame_at;
        BufferPtr dst[3];
        for (int i = 0; i < 3; ++i) {
            dst[i] = g.alloc(slots * stride[i]);
            for (size_t s = 0; s < seated.size(); ++s) g.write(*dst[i], s * stride[i], host[i].data() + seated[s] * stride[i], stride[i]);
            c.stack[i].dst = dst[i].get(), c.stack[i].host = host[i].data(), c.stack[i].stride = stride[i], c.stack[i].file = &file, c.stack[i].file_at = file_at[i];
        }
        std::vector<uint32_t> words = c.fresh();
        for (size_t s = 0; s < seated.size(); ++s) words[1 + seated[s]] = uint32_t(s + 1), words[c.owner_at() + s] = seated[s] + 1;
        BufferPtr state = g.alloc(words.size() * 4);
        g.write(*state, 0, words.data(), words.size() * 4);
        c.state = {state.get(), 0};
        c.state_owner = state;
        Out o = outs();
        MoeShared sh;
        MoeStep m = step(o, sh, dst);
        m.slots = &c;
        g.moe_step(m, {hb.get(), 0}, {o.y.get(), 0}, nin, 1, {decode, 1}, Dtype::int8);
        const bool same = bits(Arm{read(g, *o.y, nin), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, {}});
        g.sync();
        return same;
    }, read(g, *ref.ids, k), host, laid.shape(), reads);
}


// The expert cache's pull with the first bytes of a guessed expert in a staging buffer that holds other bytes than its frame, so each 64 KiB chunk shows where it came from: from staging where all of it is there, else from the frame.
// The staged lengths meet a chunk's and each stack's edge; the wave's other pulls read their frame or ring entry, and a word left over from another wave counts for nobody.
void pull_from_stage(Backend& g) {
    if (!g.caches_experts()) return;
    using backend::ExpertRing;
    constexpr size_t kChunk = ExpertRing::kChunk, kSlots = 6, kFrames = 3;
    const size_t stride[3] = {2 * kChunk + 48, kChunk, kChunk + 16}, lead = 512, expert = stride[0] + stride[1] + stride[2], frame = (lead + expert + 4095) / 4096 * 4096;
    const auto bytes = [](size_t n, uint32_t seed) {
        std::mt19937 rng(seed);
        std::vector<uint8_t> v(n);
        for (uint8_t& b : v) b = uint8_t(rng() >> 11);
        return v;
    };
    std::vector<uint8_t> memory(kFrames * frame + 4096);
    uint8_t* const frames = (uint8_t*)(((uintptr_t)memory.data() + 4095) & ~uintptr_t(4095));
    const std::vector<uint8_t> in_frames = bytes(kFrames * frame, 501);
    std::memcpy(frames, in_frames.data(), in_frames.size());
    const std::shared_ptr<void> pin = g.pin_frame(frames, kFrames * frame);
    if (!pin) return;
    std::vector<uint8_t> entries[3];
    BufferPtr ring[3], dst[3];
    for (int i = 0; i < 3; ++i) {
        entries[i] = bytes(ExpertRing::kHalf * stride[i], 502 + uint32_t(i));
        ring[i] = g.alloc(entries[i].size(), Memory::host_visible), dst[i] = g.alloc(kSlots * stride[i]);
        std::memcpy(const_cast<void*>(ring[i]->host_ptr()), entries[i].data(), entries[i].size());
    }
    const BufferPtr xchg = g.alloc(ExpertRing::words(ExpertRing::kHalf) * 4, Memory::host_coherent), stage = g.alloc(expert), landed = g.alloc(64, Memory::host_coherent);
    // Pulls into slots 3, 0, 5 and 1: frame 1 from staging as far as it goes, ring entry 2, and frames 2 and 0 in place.
    struct Pull {
        uint32_t slot, entry;
    };
    const Pull pulls[4] = {{3, ExpertRing::kInFrame | ExpertRing::kInStage | 1}, {0, 2}, {5, ExpertRing::kInFrame | 2}, {1, ExpertRing::kInFrame}};
    const uint32_t four = 4;
    const BufferPtr count = g.adopt(&four, 4);
    uint32_t* const words = (uint32_t*)const_cast<void*>(xchg->host_ptr());
    uint32_t* const half = words + ExpertRing::kAlign;
    uint64_t seq = 0;
    Ticket read = 0;  // the last pull that read the staging buffer, done before a landing over it
    const auto run = [&](size_t staged, const std::vector<uint8_t>& in_stage, bool guessed, const std::function<void()>& meanwhile = {}) {
        seq += 2;
        half[ExpertRing::kPulls] = four, half[ExpertRing::kTag] = uint32_t(seq), half[ExpertRing::staged(ExpertRing::kHalf)] = uint32_t(staged / 16);
        for (size_t p = 0; p < 4; ++p) half[ExpertRing::kPairs + 2 * p] = pulls[p].slot << 16 | uint32_t(p), half[ExpertRing::kPairs + 2 * p + 1] = guessed ? pulls[p].entry : pulls[p].entry & ~ExpertRing::kInStage;
        GpuExpertPull call{xchg.get(), {ring[0].get(), ring[1].get(), ring[2].get()}, stage.get(), count.get(), {dst[0].get(), dst[1].get(), dst[2].get()}, {stride[0], stride[1], stride[2]}, frames, frame, lead, seq};
        rocm_pull_experts(g, call);
        const Ticket t = g.submit();
        // The launch waits for the ticket, as it waits for the ring's reader.
        if (meanwhile) meanwhile();
        reinterpret_cast<std::atomic<uint64_t>*>(half)->store(seq, std::memory_order_release);
        g.wait(t);
        read = t;
        size_t wrong = 0, at = 0;
        for (int i = 0; i < 3; at += stride[i], ++i) {
            std::vector<uint8_t> got(kSlots * stride[i]);
            g.read(*dst[i], 0, got.data(), got.size());
            for (const Pull& p : pulls)
                for (size_t first = 0; first < stride[i]; first += kChunk) {
                    const size_t last = std::min(first + kChunk, stride[i]);
                    const bool from_stage = guessed && (p.entry & ExpertRing::kInStage) && at + last <= staged;
                    const uint8_t* const want = from_stage ? in_stage.data() + at + first : p.entry & ExpertRing::kInFrame ? in_frames.data() + (p.entry & 0xffff) * frame + lead + at + first : entries[i].data() + p.entry * stride[i] + first;
                    wrong += std::memcmp(got.data() + p.slot * stride[i] + first, want, last - first) != 0;
                }
        }
        return wrong;
    };
    const std::vector<uint8_t> other = bytes(expert, 510);
    g.write(*stage, 0, other.data(), expert);
    settle_drops(g);   // each run holds the stream and launches on it before it lets it go
    std::vector<size_t> lengths{0, 16, expert};
    for (const size_t edge : {kChunk, 2 * kChunk, stride[0], stride[0] + stride[1], stride[0] + stride[1] + kChunk})
        for (const size_t n : {edge - 16, edge, edge + 16}) lengths.push_back(std::min(n, expert));
    for (const size_t n : lengths) require(run(n, other, true) == 0, "a pull with " + std::to_string(n) + " bytes staged took a chunk from the wrong memory");
    require(run(expert, other, false) == 0, "a pull without a guess read the staging buffer");
    require(words[ExpertRing::kFault] == 0, "a pull faulted");
    // The staging buffer landed anew each time, read by a pull queued before its bytes came: a line the device kept from the wave before would show.
    if (!g.lands()) return;
    size_t wrong = 0;
    bool came = true;
    for (uint32_t r = 0; r < 200 && !wrong && came; ++r) {
        const size_t from = (r % kFrames) * frame + lead;
        wrong = run(expert, {in_frames.begin() + (std::ptrdiff_t)from, in_frames.begin() + (std::ptrdiff_t)(from + expert)}, true, [&] {
            const Backend::Piece p{frames + from, stage.get(), 0, expert, pin};
            const auto t0 = std::chrono::steady_clock::now();
            came = came && g.land(&p, 1, read, *landed, 0, r + 1);
            while (came && reinterpret_cast<const std::atomic<uint64_t>*>(landed->host_ptr())->load(std::memory_order_acquire) != r + 1) came = std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5);
        });
    }
    require(came, "a frame did not land while the stream waited for its ticket");
    require(wrong == 0, "a pull read a staging buffer's bytes from before they were landed anew");
    // A half's words landed into device memory, other pairs and counts each time over the same addresses, in a half of the ring's own size and in one of 32, whose words take several cache lines.
    // The exchange's own pairs say landed once the copy came, so a pull that read them, or an old line, would copy nothing or the wrong expert.
    for (const size_t wide : {ExpertRing::kHalf, size_t(32)}) {
        const BufferPtr own = g.alloc(ExpertRing::words(wide) * 4, Memory::host_coherent), told = g.alloc(own->size()), some = g.alloc(4);
        uint32_t* const head = (uint32_t*)const_cast<void*>(own->host_ptr());
        uint32_t* const to = head + ExpertRing::kAlign;
        BufferPtr slots[3];
        std::vector<uint8_t> want[3];
        for (int i = 0; i < 3; ++i) {
            want[i].resize(wide * stride[i]), slots[i] = g.alloc(want[i].size());
            g.write(*slots[i], 0, want[i].data(), want[i].size());
        }
        const size_t at = (ExpertRing::kAlign + ExpertRing::kPulls) * 4, mark = ExpertRing::kStageWord * 4;
        const Backend::Piece piece{(const uint8_t*)head + at, told.get(), at, (ExpertRing::staged(wide) + 1 - ExpertRing::kPulls) * 4, own};
        // The zeros of the words' copy (alloc) retire before the first landing, or they could go over it.
        Ticket last = g.submit();
        g.wait(last);
        settle_drops(g);   // the last half's buffers, whose free would stand against a pull that holds the stream
        uint64_t wave = 0;
        // One pull of n experts, the entries turned by r: its words land where `lands`, and its ticket then comes with `flags`.
        const auto pull = [&](uint32_t r, uint32_t n, bool lands, uint64_t flags = 0) {
            wave += 2;
            g.write(*some, 0, &n, 4);
            to[ExpertRing::kPulls] = n, to[ExpertRing::kTag] = uint32_t(wave);
            for (uint32_t p = 0; p < n; ++p) {
                const uint32_t slot = (r + p) % uint32_t(wide), entry = (r / 3 + 5 * p) % uint32_t(ExpertRing::kHalf);
                to[ExpertRing::kPairs + 2 * p] = slot << 16 | p, to[ExpertRing::kPairs + 2 * p + 1] = entry;
                if (flags && lands && !p) to[ExpertRing::kPairs + 1] = ExpertRing::kLanded;
                for (int i = 0; i < 3 && !flags; ++i) std::memcpy(want[i].data() + slot * stride[i], entries[i].data() + entry * stride[i], stride[i]);
            }
            GpuExpertPull call{own.get(), {ring[0].get(), ring[1].get(), ring[2].get()}, stage.get(), some.get(), {slots[0].get(), slots[1].get(), slots[2].get()}, {stride[0], stride[1], stride[2]}, frames, frame, lead, wave, told.get(), wide};
            rocm_pull_experts(g, call);
            const Ticket t = g.submit();
            if (lands) {
                const auto* const word = reinterpret_cast<const std::atomic<uint64_t>*>((const uint8_t*)own->host_ptr() + mark);
                const auto t0 = std::chrono::steady_clock::now();
                came = came && g.land(&piece, 1, last, *own, mark, wave);
                while (came && word->load(std::memory_order_acquire) != wave) came = std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5);
                for (uint32_t q = 0; q < n && came; ++q) to[ExpertRing::kPairs + 2 * q + 1] = ExpertRing::kLanded;
            }
            reinterpret_cast<std::atomic<uint64_t>*>(to)->store(wave | flags, std::memory_order_release);
            g.wait(t);
            last = t;
        };
        const auto whole = [&] {
            for (int i = 0; i < 3; ++i) {
                std::vector<uint8_t> got(want[i].size());
                g.read(*slots[i], 0, got.data(), got.size());
                if (got != want[i]) return false;
            }
            return true;
        };
        const std::string size = " in a half of " + std::to_string(wide);
        bool same = true;
        for (uint32_t r = 0; r < 200 && same && came; ++r) pull(r, 1 + 7 * r % uint32_t(wide), true), same = whole();
        require(came, "a half's words did not land in device memory" + size);
        require(same && head[ExpertRing::kFault] == 0, "a pull read a half's words from before they were landed anew, or in the exchange" + size);
        // Words that never landed leave the last wave's in device memory, whose tag sends the pull to the exchange.
        for (uint32_t r = 200; r < 210 && same; ++r) pull(r, uint32_t(wide), false), same = whole();
        require(same && head[ExpertRing::kFault] == 0, "a pull whose words did not land did not read them in the exchange" + size);
        // A pull behind a failed ticket faults and copies nothing, whether its words landed, the first pull with them, or not.
        pull(210, uint32_t(wide), false, Backend::kLandFailed);
        require(head[ExpertRing::kFault] == 1 && whole(), "a pull behind a failed ticket did not fault, or copied" + size);
        head[ExpertRing::kFault] = 0;
        pull(211, uint32_t(wide), true, Backend::kLandFailed);
        require(came && head[ExpertRing::kFault] == 1 && whole(), "a pull whose words landed did not fault at a failed ticket, or copied behind it" + size);
    }
}
// A decode moe_step of one row of 256 experts 2048 wide whose F32 router and row gate a load marked (repack_matrix) takes llmx_moe_step_route_j4_bf16 once their packs are done, every value BF16-exact.
// Its picks, weights, scores, row gate and output are the bits of the F32 route (llmx_moe_step_route_j4); one inexact value in either matrix keeps the F32 route, as does a device without the fused step.
void moe_route_bf16(Backend& g) {
    const size_t nin = 2048, ne = 256, k = 8, ff = 512, few = 24;
    const bool fused = rocm_device(used[0]).arch.rfind("gfx906", 0) == 0 && rocm_device(used[0]).caps.subgroup_size == 64;
    const auto exact = [](float v) {
        uint32_t u;
        std::memcpy(&u, &v, 4);
        u &= 0xffff0000u;
        std::memcpy(&v, &u, 4);
        return v;
    };
    std::vector<float> h = row_classes::values(nin, 181), rgw = row_classes::values(nin, 182, 0.01f);
    for (float& v : rgw) v = exact(v);
    double hh = 0;
    for (float v : h) hh += double(v) * v;
    std::vector<float> router(ne * nin);
    for (size_t e = 0; e < ne; ++e) {
        const double score = e < few ? 1.0 + 0.17 * double((e * 7) % few) : -10.0;
        for (size_t i = 0; i < nin; ++i) router[e * nin + i] = exact(float(h[i] * score / hh));
    }
    const std::vector<float> zero(nin, 0.0f);
    auto hb = g.adopt(h.data(), nin * 4), zb = g.adopt(zero.data(), nin * 4);
    const std::vector<uint8_t> wgate = q8_matrix(nin, ff * ne, 183), wup = q8_matrix(nin, ff * ne, 184), wdown = q8_matrix(ff, nin * ne, 185);
    const std::vector<uint8_t> sg = q8_matrix(nin, ff, 186), su = q8_matrix(nin, ff, 187), sd = q8_matrix(ff, nin, 188);
    auto wg = g.adopt(wgate.data(), wgate.size()), wu = g.adopt(wup.data(), wup.size()), wd = g.adopt(wdown.data(), wdown.size());
    auto sgb = g.adopt(sg.data(), sg.size()), sub = g.adopt(su.data(), su.size()), sdb = g.adopt(sd.data(), sd.size());
    const uint32_t q8 = quant::GGML_TYPE_Q8_0, f32 = quant::GGML_TYPE_F32;
    struct Run {
        std::map<std::string, size_t> launches;
        std::vector<float> scores, ids, weights, rg, y;
        bool marked = true;
    };
    // One decode step on router and row gate buffers of these values, marked as a load marks them where `mark`, after a sync that sees their packs done.
    const auto run = [&](const std::vector<float>& rv, const std::vector<float>& gv, bool mark) {
        auto rb = g.adopt(rv.data(), rv.size() * 4), gb = g.adopt(gv.data(), nin * 4);
        Run r;
        if (mark) r.marked = g.repack_matrix({f32, {rb.get(), 0}}, nin, ne) && g.repack_matrix({f32, {gb.get(), 0}}, nin, 1);
        g.sync();
        BufferPtr scores = g.alloc(ne * 4), ids = g.alloc(k * 4), weights = g.alloc(k * 4), gate = g.alloc(k * ff * 4), up = g.alloc(k * ff * 4), act = g.alloc(k * ff * 4);
        BufferPtr sgate = g.alloc(ff * 4), sup = g.alloc(ff * 4), sact = g.alloc(ff * 4), rg = g.alloc(4), y = g.alloc(nin * 4);
        std::vector<RowRun> scratch;
        MoeShared sh{Projection{{q8, {sgb.get(), 0}}, {sgate.get(), 0}, ff}, Projection{{q8, {sub.get(), 0}}, {sup.get(), 0}, ff}, {q8, {sdb.get(), 0}}, {sact.get(), 0},
                     Projection{{f32, {gb.get(), 0}}, {rg.get(), 0}, 1}};
        MoeStep st{Projection{{f32, {rb.get(), 0}}, {scores.get(), 0}, ne}, k, backend::RouteRule::softmax(true), {ids.get(), 0}, {weights.get(), 0},
                   Projection{{q8, {wg.get(), 0}}, {gate.get(), 0}, ff}, Projection{{q8, {wu.get(), 0}}, {up.get(), 0}, ff}, {q8, {wd.get(), 0}}, {act.get(), 0}, &sh, zb.get(), &scratch};
        const RowRun decode[1] = {{1, 1}};
        gpu_take_launches(g);
        g.moe_step(st, {hb.get(), 0}, {y.get(), 0}, nin, 1, {decode, 1}, Dtype::int8);
        r.launches = gpu_take_launches(g);
        r.scores = read(g, *scores, ne), r.ids = read(g, *ids, k), r.weights = read(g, *weights, k), r.rg = read(g, *rg, 1), r.y = read(g, *y, nin);
        return r;
    };
    const auto same_run = [](const Run& a, const Run& b) { return same(a.scores, b.scores) && same(a.ids, b.ids) && same(a.weights, b.weights) && same(a.rg, b.rg) && same(a.y, b.y); };
    // An int8 run with the tuned kernels, as a load of Qwen4-35B-A3B at --dtype int8 sets it; the test's default is f16.
    g.set_run_dtype(Dtype::int8, true);
    const Run base = run(router, rgw, false), copied = run(router, rgw, true);
    if (!fused) {
        require(!copied.marked, "a device without the fused step keeps no BF16 copy of an F32 router");
        require(same_run(base, copied), "a marked F32 router gives the unmarked one's bits on a device without the fused step");
        g.set_run_dtype(Dtype::f16, true);
        return;
    }
    require(base.launches.count("llmx_moe_step_route_j4") && !base.launches.count("llmx_moe_step_route_j4_bf16"), "an unmarked F32 router of one row of 256 experts takes llmx_moe_step_route_j4");
    require(copied.marked, "a load keeps a BF16 copy of an F32 router and row gate of one row of 256 experts 2048 wide");
    require(copied.launches.count("llmx_moe_step_route_j4_bf16") && !copied.launches.count("llmx_moe_step_route_j4"), "a BF16-exact marked router and row gate take llmx_moe_step_route_j4_bf16");
    require(same_run(base, copied), "the BF16 route's scores, picks, weights, row gate and output are the F32 route's bits");
    // One value with low bits in the router, then in the row gate: the F32 route with its own bits.
    for (const bool in_router : {true, false}) {
        std::vector<float> rv = router, gv = rgw;
        float& v = in_router ? rv[3 * nin + 17] : gv[17];
        uint32_t u;
        std::memcpy(&u, &v, 4);
        u |= 1;
        std::memcpy(&v, &u, 4);
        const std::string what = in_router ? "router" : "row gate";
        const Run plain = run(rv, gv, false), kept = run(rv, gv, true);
        require(kept.launches.count("llmx_moe_step_route_j4") && !kept.launches.count("llmx_moe_step_route_j4_bf16"), "a marked " + what + " with an inexact value keeps llmx_moe_step_route_j4");
        require(same_run(plain, kept), "a marked " + what + " with an inexact value gives the F32 route's bits");
    }
    // Multi-row grouped Q8_0 decode (rows = 4, ff = 256): exact BF16 copies take llmx_moe_step_route_g_bf16 with the F32 grouped route's bits; an inexact bit keeps llmx_moe_step_route_g.
    {
        const size_t rows = 4, ff2 = 256;
        std::vector<float> h4 = row_classes::values(rows * nin, 189);
        const std::vector<float> z4(rows * nin, 0.0f);
        auto hb4 = g.adopt(h4.data(), h4.size() * 4), zb4 = g.adopt(z4.data(), z4.size() * 4);
        const std::vector<uint8_t> wg2 = q8_matrix(nin, ff2 * ne, 190), wu2 = q8_matrix(nin, ff2 * ne, 191), wd2 = q8_matrix(ff2, nin * ne, 192);
        const std::vector<uint8_t> sg2 = q8_matrix(nin, ff2, 193), su2 = q8_matrix(nin, ff2, 194), sd2 = q8_matrix(ff2, nin, 195);
        auto wgb2 = g.adopt(wg2.data(), wg2.size()), wub2 = g.adopt(wu2.data(), wu2.size()), wdb2 = g.adopt(wd2.data(), wd2.size());
        auto sgb2 = g.adopt(sg2.data(), sg2.size()), sub2 = g.adopt(su2.data(), su2.size()), sdb2 = g.adopt(sd2.data(), sd2.size());
        const auto run_g = [&](const std::vector<float>& rv, const std::vector<float>& gv, bool mark) {
            auto rb = g.adopt(rv.data(), rv.size() * 4), gb = g.adopt(gv.data(), nin * 4);
            Run r;
            if (mark) r.marked = g.repack_matrix({f32, {rb.get(), 0}}, nin, ne) && g.repack_matrix({f32, {gb.get(), 0}}, nin, 1);
            g.sync();
            const size_t entries = rows * k;
            BufferPtr scores = g.alloc(rows * ne * 4), ids = g.alloc(entries * 4), weights = g.alloc(entries * 4);
            BufferPtr gate = g.alloc(entries * ff2 * 4), up = g.alloc(entries * ff2 * 4), act = g.alloc(entries * ff2 * 4);
            BufferPtr sgate = g.alloc(rows * ff2 * 4), sup = g.alloc(rows * ff2 * 4), sact = g.alloc(rows * ff2 * 4), rg = g.alloc(rows * 4), y = g.alloc(rows * nin * 4);
            std::vector<RowRun> scratch;
            MoeShared sh{Projection{{q8, {sgb2.get(), 0}}, {sgate.get(), 0}, ff2}, Projection{{q8, {sub2.get(), 0}}, {sup.get(), 0}, ff2}, {q8, {sdb2.get(), 0}}, {sact.get(), 0},
                         Projection{{f32, {gb.get(), 0}}, {rg.get(), 0}, 1}};
            MoeStep st{Projection{{f32, {rb.get(), 0}}, {scores.get(), 0}, ne}, k, backend::RouteRule::softmax(true), {ids.get(), 0}, {weights.get(), 0},
                       Projection{{q8, {wgb2.get(), 0}}, {gate.get(), 0}, ff2}, Projection{{q8, {wub2.get(), 0}}, {up.get(), 0}, ff2}, {q8, {wdb2.get(), 0}}, {act.get(), 0}, &sh, zb4.get(), &scratch};
            RowRun runs[4];
            for (size_t i = 0; i < rows; ++i) runs[i] = {i + 1, 1};
            gpu_take_launches(g);
            g.moe_step(st, {hb4.get(), 0}, {y.get(), 0}, nin, rows, {runs, rows}, Dtype::int8);
            r.launches = gpu_take_launches(g);
            r.scores = read(g, *scores, rows * ne), r.ids = read(g, *ids, entries), r.weights = read(g, *weights, entries), r.rg = read(g, *rg, rows), r.y = read(g, *y, rows * nin);
            return r;
        };
        const Run gbase = run_g(router, rgw, false), gcopied = run_g(router, rgw, true);
        require(gbase.launches.count("llmx_moe_step_route_g") && !gbase.launches.count("llmx_moe_step_route_g_bf16"), "an unmarked multi-row F32 router takes llmx_moe_step_route_g");
        require(gcopied.marked && gcopied.launches.count("llmx_moe_step_route_g_bf16") && !gcopied.launches.count("llmx_moe_step_route_g"), "a BF16-exact marked multi-row router and row gate take llmx_moe_step_route_g_bf16");
        require(same_run(gbase, gcopied), "the multi-row BF16 route's scores, picks, weights, row gate and output are the F32 route's bits");
        for (const bool in_router : {true, false}) {
            std::vector<float> rv = router, gv = rgw;
            float& v = in_router ? rv[3 * nin + 17] : gv[17];
            uint32_t u;
            std::memcpy(&u, &v, 4);
            u |= 1;
            std::memcpy(&v, &u, 4);
            const std::string what = in_router ? "router" : "row gate";
            const Run plain = run_g(rv, gv, false), kept = run_g(rv, gv, true);
            require(kept.launches.count("llmx_moe_step_route_g") && !kept.launches.count("llmx_moe_step_route_g_bf16"), "a marked multi-row " + what + " with an inexact value keeps llmx_moe_step_route_g");
            require(same_run(plain, kept), "a marked multi-row " + what + " with an inexact value gives the F32 route's bits");
        }
    }
    g.set_run_dtype(Dtype::f16, true);
}

// moe_step's times, printed, never asserted: Qwen3.6-35B-A3B's layer (2048 wide, 8 of 256 experts, ff 512, Q8_0 shared expert) at its gate, up and down types, fused and through the base's ops.
// h cycles through eight sets of rows so the picks move among 64 filled experts, about 120 MB of rows, outside the L2 cache; each arm prints its median us a step and its launches.
void moe_rates(Backend& g) {
    const size_t nin = 2048, ne = 256, k = 8, ff = 512, filled = 64, sets = 8;
    std::vector<float> router = row_classes::values(ne * nin, 501, 0.05f), rgw = row_classes::values(nin, 502, 0.01f);
    std::fill(router.begin() + filled * nin, router.end(), 0.0f);
    const std::vector<float> zero(nin, 0.0f);
    auto rb = g.adopt(router.data(), router.size() * 4), gb = g.adopt(rgw.data(), nin * 4), zb = g.adopt(zero.data(), nin * 4);
    const auto stack = [&](uint32_t type, size_t width, size_t rows, uint32_t seed) {
        std::vector<uint8_t> m(quant::row_bytes(type, width, ne * rows), 0);
        const std::vector<uint8_t> f = type == quant::GGML_TYPE_Q8_0 ? q8_matrix(width, filled * rows, seed) : typed_matrix(type, width, filled * rows, seed);
        std::copy(f.begin(), f.end(), m.begin());
        BufferPtr b = g.alloc(m.size());
        g.write(*b, 0, m.data(), m.size());
        return b;
    };
    const std::vector<uint8_t> sg = q8_matrix(nin, ff, 507), su = q8_matrix(nin, ff, 508), sd = q8_matrix(ff, nin, 509);
    auto sgb = g.adopt(sg.data(), sg.size()), sub = g.adopt(su.data(), su.size()), sdb = g.adopt(sd.data(), sd.size());
    for (const size_t rows : {(size_t)1, (size_t)4, (size_t)8}) {
        std::vector<BufferPtr> hs;
        for (uint32_t s = 0; s < sets; ++s) {
            const std::vector<float> h = row_classes::values(rows * nin, 510 + 16 * (uint32_t)rows + s);
            hs.push_back(g.adopt(h.data(), h.size() * 4));
        }
        const RowRun generated[1] = {{rows, 1}};
        struct Arm { const char* name; uint32_t gt, dt; bool base; };
        constexpr uint32_t q4k = quant::GGML_TYPE_Q4_K, q5k = quant::GGML_TYPE_Q5_K, q6k = quant::GGML_TYPE_Q6_K;
        const Arm arms[] = {{"fused Q5_K down", q4k, q5k, false}, {"base Q5_K down", q4k, q5k, true}, {"fused Q6_K down", q4k, q6k, false}, {"base Q6_K down", q4k, q6k, true},
                             {"fused Q5_1 down", q4k, quant::GGML_TYPE_Q5_1, false}, {"fused Q8_0 down", q4k, quant::GGML_TYPE_Q8_0, false},
                             {"fused Q6_K gate Q5_K down", q6k, q5k, false}, {"base Q6_K gate Q5_K down", q6k, q5k, true},
                             {"fused Q8_0 gate Q5_K down", quant::GGML_TYPE_Q8_0, q5k, false}, {"base Q8_0 gate Q5_K down", quant::GGML_TYPE_Q8_0, q5k, true}};
        for (const Arm& arm : arms) {
            const BufferPtr wg = stack(arm.gt, nin, ff, 503), wu = stack(arm.gt, nin, ff, 504), wd = stack(arm.dt, ff, nin, 505);
            BufferPtr sc = g.alloc(rows * ne * 4), ids = g.alloc(rows * k * 4), wts = g.alloc(rows * k * 4), gt = g.alloc(rows * k * ff * 4), up = g.alloc(rows * k * ff * 4),
                      act = g.alloc(rows * k * ff * 4), sgt = g.alloc(rows * ff * 4), sup = g.alloc(rows * ff * 4), sact = g.alloc(rows * ff * 4), rg = g.alloc(rows * 4),
                      y = g.alloc(rows * nin * 4);
            std::vector<RowRun> scratch;
            MoeShared sh{Projection{{quant::GGML_TYPE_Q8_0, {sgb.get(), 0}}, {sgt.get(), 0}, ff}, Projection{{quant::GGML_TYPE_Q8_0, {sub.get(), 0}}, {sup.get(), 0}, ff},
                               {quant::GGML_TYPE_Q8_0, {sdb.get(), 0}}, {sact.get(), 0}, Projection{{quant::GGML_TYPE_F32, {gb.get(), 0}}, {rg.get(), 0}, 1}};
            const MoeStep st{Projection{{quant::GGML_TYPE_F32, {rb.get(), 0}}, {sc.get(), 0}, ne}, k, backend::RouteRule::softmax(true), {ids.get(), 0}, {wts.get(), 0},
                             Projection{{arm.gt, {wg.get(), 0}}, {gt.get(), 0}, ff}, Projection{{arm.gt, {wu.get(), 0}}, {up.get(), 0}, ff}, {arm.dt, {wd.get(), 0}}, {act.get(), 0}, &sh, zb.get(), &scratch};
            size_t turn = 0;
            const auto call = [&] {
                const BufferPtr& h = hs[turn++ % sets];
                if (arm.base) g.Backend::moe_step(st, {h.get(), 0}, {y.get(), 0}, nin, rows, {generated, 1}, Dtype::int8);
                else g.moe_step(st, {h.get(), 0}, {y.get(), 0}, nin, rows, {generated, 1}, Dtype::int8);
            };
            gpu_take_launches(g);
            call();
            g.sync();
            std::string ran;
            size_t launches = 0;
            for (const auto& [kn, n] : gpu_take_launches(g)) ran += (ran.empty() ? "" : "+") + kn + (n > 1 ? "x" + std::to_string(n) : ""), launches += n;
            const auto [us, spread] = median_us(g, call);
            gpu_take_launches(g);
            std::printf("backend-rocm: moe rate Qwen3.6-35B-A3B rows %zu %s: %.1f us (spread %.1f), %zu launches [%s]\n", rows, arm.name, us, spread, launches, ran.c_str());
        }
    }
}


// delta_step's times, printed, never asserted: the base's ops against the fused step at Qwen3.8-27B's linear layer shards, Q8_0 throughout, one view a generated row as streams decoding together give them, from weights outside the L2 cache.
// Each arm prints its median us a step, its launches and whether every slot it writes matches the base's bits.
void delta_rates(Backend& g) {
    struct Shape { const char* name; size_t hk, hv; };
    const Shape shapes[] = {{"1x4", 4, 12}, {"2x2", 8, 24}, {"1x1", 16, 48}};
    const size_t E = 5120, slots = 8;
    for (const Shape& sp : shapes) {
        const StateShape sh{sp.hk, sp.hv, 128, 128};
        const size_t C = sh.channels(), V = sp.hv * 128;
        struct Set { BufferPtr qkv, gate, wa, wb; };
        std::vector<Set> sets;
        for (uint32_t k = 0; k < 2; ++k) {
            const auto mk = [&](size_t rows, uint32_t seed) { const std::vector<uint8_t> m = q8_matrix(E, rows, seed + 10 * k); return g.adopt(m.data(), m.size()); };
            sets.push_back({mk(C, 401), mk(V, 402), mk(sp.hv, 403), mk(sp.hv, 404)});
        }
        std::vector<float> a = row_classes::values(sp.hv, 406, 1.0f), dt = row_classes::values(sp.hv, 407, 0.5f), nw = row_classes::values(128, 408, 1.0f),
                           cw = row_classes::values(C * kConvTaps, 409, 0.5f), state = row_classes::values(slots * sh.slot_floats(), 410, 0.1f);
        for (float& v : a) v = -std::fabs(v) - 0.05f;
        auto ap = g.adopt(a.data(), a.size() * 4), db = g.adopt(dt.data(), dt.size() * 4), nb = g.adopt(nw.data(), nw.size() * 4), cb = g.adopt(cw.data(), cw.size() * 4);
        // Rows 1 and 4 as one-row views of streams decoding together, and rows 4 as one view, a verify of three drafts.
        for (int lay = 0; lay < 3; ++lay)
            for (Dtype dt_ : {Dtype::int8, Dtype::f16}) {
                const size_t rows = lay ? 4 : 1;
                const bool one_view = lay == 2;
                const std::vector<float> mixed = row_classes::values(rows * E, 411 + (uint32_t)rows, 1.0f);
                auto mb = g.adopt(mixed.data(), mixed.size() * 4);
                std::vector<RowRun> runs;
                for (size_t r = 0; r < rows; ++r) runs.push_back(RowRun{r + 1, 1});
                struct Arm { std::unique_ptr<StateStorage> st; BufferPtr raw, conv, gate, ab, out; };
                Arm arm[2];
                std::vector<float> got[2];
                std::string ran[2];
                double us[2], spread[2];
                for (int k = 0; k < 2; ++k) {
                    arm[k] = Arm{g.state_alloc(1, slots, sh), g.alloc(rows * C * 4), g.alloc(rows * C * 4), g.alloc(rows * V * 4), g.alloc(2 * rows * sp.hv * 4), g.alloc(rows * V * 4)};
                    g.write(arm[k].st->layer(0), 0, state.data(), state.size() * 4);
                    std::vector<StateView> views;
                    if (one_view) views.push_back(StateView{arm[k].st.get(), 0, 1, 100, rows});
                    else
                        for (size_t r = 0; r < rows; ++r) views.push_back(StateView{arm[k].st.get(), 2 * r, 2 * r + 1, 100, 1});
                    const auto step = [&](const Set& w) {
                        return DeltaStep{Projection{{quant::GGML_TYPE_Q8_0, {w.qkv.get(), 0}}, {arm[k].raw.get(), 0}, C}, Projection{{quant::GGML_TYPE_Q8_0, {w.gate.get(), 0}}, {arm[k].gate.get(), 0}, V},
                                         Projection{{quant::GGML_TYPE_Q8_0, {w.wa.get(), 0}}, {arm[k].ab.get(), 0}, sp.hv},
                                         Projection{{quant::GGML_TYPE_Q8_0, {w.wb.get(), 0}}, {arm[k].ab.get(), rows * sp.hv}, sp.hv},
                                         {cb.get(), 0}, {ap.get(), 0}, {db.get(), 0}, {nb.get(), 0}, {arm[k].conv.get(), 0}, {arm[k].out.get(), 0}, 1e-6f, NormGate::silu};
                    };
                    const RowRuns rr{runs.data(), runs.size()};
                    size_t turn = 0;
                    const auto call = [&] {
                        const DeltaStep d = step(sets[turn++ % sets.size()]);
                        if (k == 0) g.Backend::delta_step(d, {mb.get(), 0}, E, rows, 0, views.data(), views.size(), rr, dt_);
                        else g.delta_step(d, {mb.get(), 0}, E, rows, 0, views.data(), views.size(), rr, dt_);
                    };
                    gpu_take_launches(g);
                    call();
                    g.sync();
                    for (const auto& [kn, n] : gpu_take_launches(g)) ran[k] += (ran[k].empty() ? "" : "+") + kn + (n > 1 ? "x" + std::to_string(n) : "");
                    for (const BufferPtr* b : {&arm[k].raw, &arm[k].gate, &arm[k].out}) {
                        const std::vector<float> v = read(g, **b, (*b == arm[k].raw ? C : V) * rows);
                        got[k].insert(got[k].end(), v.begin(), v.end());
                    }
                    const std::vector<float> abv = read(g, *arm[k].ab, 2 * rows * sp.hv), stv = read(g, arm[k].st->layer(0), state.size());
                    got[k].insert(got[k].end(), abv.begin(), abv.end());
                    got[k].insert(got[k].end(), stv.begin(), stv.end());
                    const auto timed = median_us(g, call);
                    us[k] = timed.first, spread[k] = timed.second;
                    gpu_take_launches(g);
                }
                size_t differ = 0;
                for (size_t i = 0; i < got[0].size(); ++i) differ += std::memcmp(&got[0][i], &got[1][i], 4) != 0;
                std::printf("backend-rocm: delta rate Qwen3.8-27B %s Q8_0 %s rows %zu%s: base %.1f us (spread %.1f) [%s], fused %.1f us (spread %.1f) [%s], %zu of %zu floats differ\n", sp.name,
                            dtype_name(dt_), rows, one_view ? " one view" : "", us[0], spread[0], ran[0].c_str(), us[1], spread[1], ran[1].c_str(), differ, got[0].size());
            }
    }
}

// moe_step of several generated rows against the base's ops (Backend::moe_step) bit for bit, with the launches that show which ran: at int8, and with a typed shared expert at f16, f32 and bf16 too, the last two always the base's.
// The fused step takes the rows while the base's routed products would not group their entries, rows * k below the gate type's break-even of entries an expert (kernel_table.hpp, kQ4KTwins to kQ6KTwins).
void moe_rows_bits(Backend& g) {
    const auto live = g.take_kernel_paths().live;
    const bool down640 = std::find(live.begin(), live.end(), "moe_down:3") != live.end();
    const size_t few = 24;
    const bool fused = rocm_device(used[0]).arch.rfind("gfx906", 0) == 0 && rocm_device(used[0]).caps.subgroup_size == 64;
    size_t wide_runs = 0, lean_runs = 0;
    std::set<std::string> routes_run;
    constexpr uint32_t F32 = quant::GGML_TYPE_F32, F16 = quant::GGML_TYPE_F16, BF16 = quant::GGML_TYPE_BF16;
    struct Shape {
        size_t ne, k, ff;
        uint32_t gt, dt;
        uint32_t ft = quant::GGML_TYPE_F32;   // the router's float type, F16 and BF16 fused at one row alone
        uint32_t rt = quant::GGML_TYPE_F32;   // the row gate's float type, the same rule
        bool typed = false;                   // a shared expert of the routed types, Qwen3.6-35B-A3B's, at 2048 inputs and both classes
    };
    // Every pair of router and row gate types the route builds take, the mixed ones at the cheapest shape.
    // The F32 pair also at 64 and 384 experts, one and six keys a lane, which no other shape reaches.
    const Shape shapes[] = {{512, 10, 320, quant::GGML_TYPE_Q4_K, quant::GGML_TYPE_Q5_1}, {512, 10, 640, quant::GGML_TYPE_Q5_K, quant::GGML_TYPE_Q8_0},
                            {128, 10, 640, quant::GGML_TYPE_Q4_K, quant::GGML_TYPE_Q5_1},
                            {64, 8, 320, quant::GGML_TYPE_Q5_K, quant::GGML_TYPE_Q5_1}, {384, 8, 320, quant::GGML_TYPE_Q5_K, quant::GGML_TYPE_Q5_1},
                            // Q8_0 downs of at most 8 blocks at 8, 6 and 4 picks, which take the 16-lane build, and at 10 picks, which keeps the base's.
                            {256, 8, 256, quant::GGML_TYPE_Q4_K, quant::GGML_TYPE_Q8_0}, {256, 6, 256, quant::GGML_TYPE_Q4_K, quant::GGML_TYPE_Q8_0},
                            {256, 4, 128, quant::GGML_TYPE_Q4_K, quant::GGML_TYPE_Q8_0}, {256, 10, 256, quant::GGML_TYPE_Q4_K, quant::GGML_TYPE_Q8_0},
                            {128, 6, 320, quant::GGML_TYPE_Q5_K, quant::GGML_TYPE_Q5_1}, {256, 8, 512, quant::GGML_TYPE_Q4_K, quant::GGML_TYPE_Q5_K}, {256, 8, 512, quant::GGML_TYPE_Q4_K, quant::GGML_TYPE_Q6_K},
                            {256, 8, 512, quant::GGML_TYPE_Q4_K, quant::GGML_TYPE_Q5_K, BF16, BF16}, {256, 8, 512, quant::GGML_TYPE_Q4_K, quant::GGML_TYPE_Q5_K, F16, F16},
                            {128, 6, 320, quant::GGML_TYPE_Q5_K, quant::GGML_TYPE_Q5_1, F32, F16}, {128, 6, 320, quant::GGML_TYPE_Q5_K, quant::GGML_TYPE_Q5_1, F32, BF16},
                            {128, 6, 320, quant::GGML_TYPE_Q5_K, quant::GGML_TYPE_Q5_1, F16, F32}, {128, 6, 320, quant::GGML_TYPE_Q5_K, quant::GGML_TYPE_Q5_1, F16, BF16},
                            {128, 6, 320, quant::GGML_TYPE_Q5_K, quant::GGML_TYPE_Q5_1, BF16, F32}, {128, 6, 320, quant::GGML_TYPE_Q5_K, quant::GGML_TYPE_Q5_1, BF16, F16},
                            // Qwen3.6-35B-A3B's layers, on one card and as a member of two, and every other pair of K types.
                            {256, 8, 512, quant::GGML_TYPE_Q4_K, quant::GGML_TYPE_Q4_K, F32, F32, true}, {256, 8, 512, quant::GGML_TYPE_Q4_K, quant::GGML_TYPE_Q6_K, F32, F32, true},
                            {256, 8, 256, quant::GGML_TYPE_Q4_K, quant::GGML_TYPE_Q4_K, F32, F32, true}, {256, 8, 256, quant::GGML_TYPE_Q4_K, quant::GGML_TYPE_Q6_K, F32, F32, true},
                            {256, 8, 512, quant::GGML_TYPE_Q4_K, quant::GGML_TYPE_Q5_K, F32, F32, true}, {256, 8, 512, quant::GGML_TYPE_Q5_K, quant::GGML_TYPE_Q6_K, F32, F32, true},
                            {256, 8, 512, quant::GGML_TYPE_Q6_K, quant::GGML_TYPE_Q6_K, F32, F32, true},
                            // Q8_0 throughout at f16, the walk's builds.
                            {256, 8, 512, quant::GGML_TYPE_Q8_0, quant::GGML_TYPE_Q8_0, F32, F32, true}, {256, 8, 256, quant::GGML_TYPE_Q8_0, quant::GGML_TYPE_Q8_0, F32, F32, true},
                            // A row of 12 blocks, whose last lanes of a wave add nothing.
                            {256, 8, 384, quant::GGML_TYPE_Q8_0, quant::GGML_TYPE_Q8_0, F32, F32, true}};
    const auto float_name = [](uint32_t t) { return std::string(t == quant::GGML_TYPE_F32 ? "f32" : t == quant::GGML_TYPE_F16 ? "f16" : "bf16"); };
    for (const Shape& sh : shapes) {
        const size_t ne = sh.ne, k = sh.k, ff = sh.ff, nin = sh.typed ? 2048 : 2560;
        // The last row count the fused step takes, and one more, which the base takes.
        const auto last_of = [&](Dtype dtype) { return (size_t)std::ceil((dtype == Dtype::f16 && sh.gt != quant::GGML_TYPE_Q6_K && sh.gt != quant::GGML_TYPE_Q8_0 ? 2.5 : 1.25) * double(ne) / double(k)) - 1; };
        const size_t max_rows = last_of(sh.typed ? Dtype::f16 : Dtype::int8) + 1;
        // The rows share most of h, so each routes among `few` filled experts, and the router's own part of those reorders the picks a row.
        // Filled expert e sits at id e / 2 + (e % 2) * (ne - 64), two to a lane at its first and last key, so keys past a lane's first decide picks.
        const auto spot = [&](size_t e) { return ne == 64 ? e : e / 2 + (e % 2) * (ne - 64); };
        const std::vector<float> h0 = row_classes::values(nin, 181), noise = row_classes::values(max_rows * nin, 182, 0.25f), rgw = row_classes::values(nin, 183, 0.01f);
        const std::vector<float> rnoise = row_classes::values(few * nin, 184, 0.02f);
        std::vector<float> h(max_rows * nin);
        for (size_t i = 0; i < h.size(); ++i) h[i] = h0[i % nin] + noise[i];
        double hh = 0;
        for (float v : h0) hh += double(v) * v;
        std::vector<float> router(ne * nin);
        for (size_t e = 0; e < ne; ++e)
            for (size_t i = 0; i < nin; ++i) router[e * nin + i] = float(h0[i] * -10.0 / hh);
        // Expert 10 takes 17's router row, in another lane, and 21 takes 20's, in 20's lane past ne 64, so top picks tie across lanes and within one.
        for (size_t e = 0; e < few; ++e) {
            const size_t t = e == 10 ? 17 : e == 21 ? 20 : e;
            const double score = 1.0 + 0.17 * double((t * 7) % few);
            for (size_t i = 0; i < nin; ++i) router[spot(e) * nin + i] = float(h0[i] * score / hh) + rnoise[t * nin + i];
        }
        const std::vector<float> zero(max_rows * nin, 0.0f);
        auto hb = g.adopt(h.data(), h.size() * 4), zb = g.adopt(zero.data(), zero.size() * 4);
        const auto floats_as = [&](const std::vector<float>& v, uint32_t ft) {
            std::vector<uint8_t> b(quant::row_bytes(ft, v.size(), 1));
            for (size_t i = 0; i < v.size(); ++i) {
                uint32_t u;
                std::memcpy(&u, &v[i], 4);
                const uint16_t x = ft == quant::GGML_TYPE_F16 ? uint16_t(f32_to_f16(v[i])) : uint16_t(u >> 16);
                if (ft == quant::GGML_TYPE_F32) std::memcpy(&b[4 * i], &u, 4);
                else std::memcpy(&b[2 * i], &x, 2);
            }
            BufferPtr r = g.alloc(b.size());
            g.write(*r, 0, b.data(), b.size());
            return r;
        };
        const BufferPtr rb = floats_as(router, sh.ft), gb = floats_as(rgw, sh.rt);
        const auto stack = [&](uint32_t type, size_t width, size_t rows, uint32_t seed) {
            const std::vector<uint8_t> m = type == quant::GGML_TYPE_Q8_0 ? q8_matrix(width, few * rows, seed) : typed_matrix(type, width, few * rows, seed);
            const size_t eb = quant::row_bytes(type, width, rows);
            BufferPtr b = g.alloc(quant::row_bytes(type, width, ne * rows));
            for (size_t e = 0; e < few; ++e) g.write(*b, spot(e) * eb, m.data() + e * eb, eb);
            return b;
        };
        const BufferPtr wg = stack(sh.gt, nin, ff, 185), wu = stack(sh.gt, nin, ff, 186), wd = stack(sh.dt, ff, nin, 187);
        const uint32_t sgt = sh.typed ? sh.gt : quant::GGML_TYPE_Q8_0, sdt = sh.typed ? sh.dt : quant::GGML_TYPE_Q8_0;
        const auto shared = [&](uint32_t type, size_t width, size_t rows, uint32_t seed) { return type != quant::GGML_TYPE_Q8_0 ? typed_matrix(type, width, rows, seed) : q8_matrix(width, rows, seed); };
        const std::vector<uint8_t> sg = shared(sgt, nin, ff, 188), su = shared(sgt, nin, ff, 189), sd = shared(sdt, ff, nin, 190);
        auto sgb = g.adopt(sg.data(), sg.size()), sub = g.adopt(su.data(), su.size()), sdb = g.adopt(sd.data(), sd.size());
        const bool q4 = sh.gt == quant::GGML_TYPE_Q4_K && ff == 640 && k == 10;
        for (const Dtype dtype : {Dtype::int8, Dtype::f16, Dtype::f32, Dtype::bf16}) {
            if (dtype != Dtype::int8 && !sh.typed) continue;
            const bool walk = sh.typed && sh.gt == quant::GGML_TYPE_Q8_0;
            if (walk && dtype != Dtype::f16) continue;
            // The precisions above the integer twins', which the fused step has no kernel for, once a down type at whole width.
            const bool twins = dtype == Dtype::int8 || dtype == Dtype::f16;
            if (!twins && (sh.gt != quant::GGML_TYPE_Q4_K || ff != 512)) continue;
            const std::string half = dtype == Dtype::f16 ? "16" : "", up = walk ? "llmx_moe_step_up_q8_0_walk4" : q4 ? "llmx_moe_step_up_q4_k_640" : step_name("up", sh.gt) + half;
            const size_t last = last_of(dtype);
            std::vector<size_t> counts{1, 2, 3, 4, last - 1, last, last + 1};
            if (sh.typed) counts.insert(counts.begin() + 4, {5, 6, 7, 8});
            if (!twins) counts = {1, 2};
            for (const size_t rows : counts) {
                const std::string at = std::to_string(rows) + " rows, " + std::to_string(k) + " of " + std::to_string(ne) + " experts, " + quant::storage_type(sh.gt)->name +
                                       " gate and up, " + quant::storage_type(sh.dt)->name + " down, ff " + std::to_string(ff) + ", " + quant::storage_type(sh.ft)->name + " router, " +
                                       quant::storage_type(sh.rt)->name + " row gate" + (sh.typed ? ", shared of the routed types, " : ", ") + dtype_name(dtype);
                const size_t entries = rows * k;
                struct Out {
                    BufferPtr scores, ids, weights, gate, up, act, sgate, sup, sact, rg, y;
                    std::vector<RowRun> scratch;
                };
                const auto outs = [&] {
                    return Out{g.alloc(rows * ne * 4), g.alloc(entries * 4), g.alloc(entries * 4), g.alloc(entries * ff * 4), g.alloc(entries * ff * 4), g.alloc(entries * ff * 4),
                               g.alloc(rows * ff * 4), g.alloc(rows * ff * 4), g.alloc(rows * ff * 4), g.alloc(rows * 4), g.alloc(rows * nin * 4), {}};
                };
                // The base's outputs, then the step's with h's twin kept and, at one row and at the last, with it not kept.
                Out o[3] = {outs(), outs(), outs()};
                MoeShared shr[3];
                MoeStep st[3];
                for (int a = 0; a < 3; ++a) {
                    shr[a] = MoeShared{Projection{{sgt, {sgb.get(), 0}}, {o[a].sgate.get(), 0}, ff},
                                       Projection{{sgt, {sub.get(), 0}}, {o[a].sup.get(), 0}, ff}, {sdt, {sdb.get(), 0}}, {o[a].sact.get(), 0},
                                       Projection{{sh.rt, {gb.get(), 0}}, {o[a].rg.get(), 0}, 1}};
                    st[a] = MoeStep{Projection{{sh.ft, {rb.get(), 0}}, {o[a].scores.get(), 0}, ne}, k, backend::RouteRule::softmax(true), {o[a].ids.get(), 0},
                                    {o[a].weights.get(), 0}, Projection{{sh.gt, {wg.get(), 0}}, {o[a].gate.get(), 0}, ff}, Projection{{sh.gt, {wu.get(), 0}}, {o[a].up.get(), 0}, ff},
                                    {sh.dt, {wd.get(), 0}}, {o[a].act.get(), 0}, &shr[a], zb.get(), &o[a].scratch};
                }
                const RowRun generated[1] = {{rows, 1}};
                gpu_take_launches(g);
                g.Backend::moe_step(st[0], {hb.get(), 0}, {o[0].y.get(), 0}, nin, rows, {generated, 1}, dtype);
                const auto base = gpu_take_launches(g);
                (void)g.take_kernel_paths();
                MatrixPaths paths;
                g.swap_matrix_paths(paths);
                g.moe_step(st[1], {hb.get(), 0}, {o[1].y.get(), 0}, nin, rows, {generated, 1}, dtype);
                g.swap_matrix_paths(paths);
                const auto step = one_chain(gpu_take_launches(g));
                // Rows past the break-even and the precisions without twins are the base's by rule, so only a router the step's rows cannot read is a refusal.
                const auto fallbacks = g.take_kernel_paths().fallbacks;
                const bool half_router = rows > 1 && (sh.ft != quant::GGML_TYPE_F32 || sh.rt != quant::GGML_TYPE_F32);
                require(fallbacks.count("fused_step") == (fused && half_router && rows <= last ? 1u : 0u), "a step the fused kernels refuse is counted, and one a rule leaves to the base is not, " + at);
                if (!twins)
                    for (const std::string& path : paths.take()) require(path.rfind("block-int", 0) != 0, "no product of the step runs in " + path + ", " + at);
                // A write forgets every kept twin, so the route launch makes h's over all the rows, through its strided twin loop.
                const bool unkept_arm = rows == 1 || rows == last;
                std::map<std::string, size_t> unkept;
                if (unkept_arm) {
                    g.write(*hb, 0, h.data(), rows * nin * 4);
                    gpu_take_launches(g);
                    g.moe_step(st[2], {hb.get(), 0}, {o[2].y.get(), 0}, nin, rows, {generated, 1}, dtype);
                    unkept = gpu_take_launches(g);
                }
                size_t base_steps = 0, step_twins = 0, unkept_twins = 0;
                for (const auto& [name, n] : base) base_steps += name.rfind("llmx_moe_step", 0) == 0 ? n : 0;
                for (const auto& [name, n] : step) step_twins += name.rfind("llmx_twin", 0) == 0 ? n : 0;
                for (const auto& [name, n] : unkept) unkept_twins += name.rfind("llmx_twin", 0) == 0 ? n : 0;
                require(base_steps == 0, "the base's moe_step launches no fused kernel, " + at);
                const bool p16 = sh.dt == quant::GGML_TYPE_Q8_0 && ff <= 256 && k <= 8;
                const bool four = sh.dt == quant::GGML_TYPE_Q8_0 && down640 && ff == 640 && k == 10;
                const bool q51 = sh.dt == quant::GGML_TYPE_Q5_1 && ff == 640 && k == 10;
                // A one-block K down with a typed shared expert takes the thread-a-row build at int8 and, where a block has 8 lane units, the 8-lane team build at f16.
                const bool rows1 = sh.typed && ff == 256 && (dtype == Dtype::int8 || sh.dt == quant::GGML_TYPE_Q4_K || sh.dt == quant::GGML_TYPE_Q5_K);
                const std::string down = walk ? ff <= 256 ? "llmx_moe_step_down_q8_0_walk1_short" : "llmx_moe_step_down_q8_0_walk1" : q51 ? "llmx_moe_step_down_q5_1_640" : rows1 ? step_name("down1", sh.dt) + half : step_name("down", sh.dt) + (p16 ? "_p16" : four ? "_640" : dtype == Dtype::f16 && sh.dt == quant::GGML_TYPE_Q6_K && ff == 512 ? "16_512" : half);
                const size_t wide = step.count(up + "_w") ? step.at(up + "_w") : 0, lean = step.count(up) ? step.at(up) : 0;
                // The router and row gate take the route build of their two decoders, the F32 pair the plain name.
                const bool f32_pair = sh.ft == quant::GGML_TYPE_F32 && sh.rt == quant::GGML_TYPE_F32;
                // One row of 256 experts of the F32 pair takes the one-row build, llmx_moe_step_route_j4.
                const std::string route = f32_pair && ne == 256 && rows == 1 ? std::string("llmx_moe_step_route_j4") : "llmx_moe_step_route" + (f32_pair ? std::string() : "_" + float_name(sh.ft) + "_" + float_name(sh.rt));
                const auto routes = [](const auto& l) {
                    size_t n = 0;
                    for (const auto& [name, count] : l)
                        if (name.rfind("llmx_moe_step_route", 0) == 0) n += count;
                    return n;
                };
                if (fused && twins && rows <= last && (f32_pair || rows == 1)) {
                    require(step.size() == 3 && step.count(route) && step.at(route) == 1 && wide + lean == 1 && step.count(down) && step.at(down) == 1,
                            "moe_step is the three fused launches below the grouped break-even, " + at);
                    routes_run.insert(route);
                    require(step_twins == 0, "with h's twin kept the fused step launches no twin, " + at);
                    if (unkept_arm) require(unkept.size() == 3 && unkept.count(route) && unkept_twins == 0, "with h's twin not kept the route launch makes it, " + at);
                    wide_runs += wide, lean_runs += lean;
                } else {
                    require(!routes(step) && wide + lean == 0, "moe_step from the grouped break-even on, of several rows of a half-precision router, or at f32 or bf16, runs the base's ops, " + at);
                    if (unkept_arm) require(!routes(unkept), "a step the fused kernels do not take runs the base's ops, " + at);
                }
                for (int a = 1; a < (unkept_arm ? 3 : 2); ++a) {
                    const std::string of = std::string(a == 2 ? "h's twin not kept, " : "") + at;
                    require(same(read(g, *o[0].ids, entries), read(g, *o[a].ids, entries)), "the step's picks are the base's, " + of);
                    require(same(read(g, *o[0].weights, entries), read(g, *o[a].weights, entries)), "the step's weights are the base's, " + of);
                    require(same(read(g, *o[0].scores, rows * ne), read(g, *o[a].scores, rows * ne)), "the step's router scores are the base's, " + of);
                    require(same(read(g, *o[0].rg, rows), read(g, *o[a].rg, rows)), "the step's row gates are the base's, " + of);
                    require(same(read(g, *o[0].act, entries * ff), read(g, *o[a].act, entries * ff)), "the step's routed act is the base's, " + of);
                    require(same(read(g, *o[0].sact, rows * ff), read(g, *o[a].sact, rows * ff)), "the step's shared act is the base's, " + of);
                    require(same(read(g, *o[0].y, rows * nin), read(g, *o[a].y, rows * nin)), "the step's output is the base's, " + of);
                }
            }
        }
    }
    // One row at ff 320 is 110 workgroups, which the wide build holds resident on a 60-unit gfx906; the rows near the break-even are far past it.
    if (fused) require(wide_runs > 0 && lean_runs > 0, "the fused gate+up takes the wide build where its grid is resident and the lean one elsewhere");
    if (fused) require(routes_run.size() == 10, "each of the ten route builds ran, " + std::to_string(routes_run.size()) + " did");
}

// Expert-grouped fused Q8_0 moe_step over 2 to 128 generated rows at nin 2048 against the base's ops (Backend::moe_step) bit for bit.
void moe_grouped_q8_bits(Backend& g) {
    const size_t nin = 2048, few = 24;
    const bool fused = rocm_device(used[0]).arch.rfind("gfx906", 0) == 0 && rocm_device(used[0]).caps.subgroup_size == 64;
    struct Shape { size_t ne, k, ff; };
    const Shape shapes[] = {{256, 8, 256}, {256, 6, 128}, {64, 8, 256}};
    const size_t row_counts[] = {1, 2, 4, 16, 32, 64, 128};
    const size_t max_rows = 128;
    for (const Shape& sh : shapes) {
        const size_t ne = sh.ne, k = sh.k, ff = sh.ff;
        const auto spot = [&](size_t e) { return ne == 64 ? e : e / 2 + (e % 2) * (ne - 64); };
        const std::vector<float> h0 = row_classes::values(nin, 211), noise = row_classes::values(max_rows * nin, 212, 0.25f), rgw = row_classes::values(nin, 213, 0.01f);
        const std::vector<float> rnoise = row_classes::values(few * nin, 214, 0.02f);
        std::vector<float> h(max_rows * nin);
        for (size_t i = 0; i < h.size(); ++i) h[i] = h0[i % nin] + noise[i];
        double hh = 0;
        for (float v : h0) hh += double(v) * v;
        std::vector<float> router(ne * nin);
        for (size_t e = 0; e < ne; ++e)
            for (size_t i = 0; i < nin; ++i) router[e * nin + i] = float(h0[i] * -10.0 / hh);
        for (size_t e = 0; e < few; ++e) {
            const size_t t = e == 10 ? 17 : e == 21 ? 20 : e;
            const double score = 1.0 + 0.17 * double((t * 7) % few);
            for (size_t i = 0; i < nin; ++i) router[spot(e) * nin + i] = float(h0[i] * score / hh) + rnoise[t * nin + i];
        }
        const std::vector<float> zero(max_rows * nin, 0.0f);
        auto hb = g.adopt(h.data(), h.size() * 4), zb = g.adopt(zero.data(), zero.size() * 4);
        auto rb = g.adopt(router.data(), router.size() * 4), gb = g.adopt(rgw.data(), rgw.size() * 4);
        const auto stack = [&](size_t width, size_t rows, uint32_t seed) {
            const std::vector<uint8_t> m = q8_matrix(width, few * rows, seed);
            const size_t eb = quant::row_bytes(quant::GGML_TYPE_Q8_0, width, rows);
            BufferPtr b = g.alloc(quant::row_bytes(quant::GGML_TYPE_Q8_0, width, ne * rows));
            for (size_t e = 0; e < few; ++e) g.write(*b, spot(e) * eb, m.data() + e * eb, eb);
            return b;
        };
        const BufferPtr wg = stack(nin, ff, 215), wu = stack(nin, ff, 216), wd = stack(ff, nin, 217);
        const std::vector<uint8_t> sg = q8_matrix(nin, ff, 218), su = q8_matrix(nin, ff, 219), sd = q8_matrix(ff, nin, 220);
        auto sgb = g.adopt(sg.data(), sg.size()), sub = g.adopt(su.data(), su.size()), sdb = g.adopt(sd.data(), sd.size());
        for (const size_t rows : row_counts) {
            const std::string at = "grouped Q8_0 " + std::to_string(rows) + " rows, " + std::to_string(k) + " of " + std::to_string(ne) + " experts, ff " + std::to_string(ff);
            const size_t entries = rows * k;
            struct Out {
                BufferPtr scores, ids, weights, gate, up, act, sgate, sup, sact, rg, y;
                std::vector<RowRun> scratch;
            };
            const auto outs = [&] {
                return Out{g.alloc(rows * ne * 4), g.alloc(entries * 4), g.alloc(entries * 4), g.alloc(entries * ff * 4), g.alloc(entries * ff * 4), g.alloc(entries * ff * 4),
                           g.alloc(rows * ff * 4), g.alloc(rows * ff * 4), g.alloc(rows * ff * 4), g.alloc(rows * 4), g.alloc(rows * nin * 4), {}};
            };
            Out o[3] = {outs(), outs(), outs()};
            MoeShared shr[3];
            MoeStep st[3];
            for (int a = 0; a < 3; ++a) {
                shr[a] = MoeShared{Projection{{quant::GGML_TYPE_Q8_0, {sgb.get(), 0}}, {o[a].sgate.get(), 0}, ff},
                                   Projection{{quant::GGML_TYPE_Q8_0, {sub.get(), 0}}, {o[a].sup.get(), 0}, ff}, {quant::GGML_TYPE_Q8_0, {sdb.get(), 0}}, {o[a].sact.get(), 0},
                                   Projection{{quant::GGML_TYPE_F32, {gb.get(), 0}}, {o[a].rg.get(), 0}, 1}};
                st[a] = MoeStep{Projection{{quant::GGML_TYPE_F32, {rb.get(), 0}}, {o[a].scores.get(), 0}, ne}, k, backend::RouteRule::softmax(true), {o[a].ids.get(), 0},
                                {o[a].weights.get(), 0}, Projection{{quant::GGML_TYPE_Q8_0, {wg.get(), 0}}, {o[a].gate.get(), 0}, ff}, Projection{{quant::GGML_TYPE_Q8_0, {wu.get(), 0}}, {o[a].up.get(), 0}, ff},
                                {quant::GGML_TYPE_Q8_0, {wd.get(), 0}}, {o[a].act.get(), 0}, &shr[a], zb.get(), &o[a].scratch};
            }
            const RowRun generated[1] = {{rows, 1}};
            gpu_take_launches(g);
            g.Backend::moe_step(st[0], {hb.get(), 0}, {o[0].y.get(), 0}, nin, rows, {generated, 1}, Dtype::int8);
            const auto base = gpu_take_launches(g);
            bool glued = false;
            for (const auto& [name, n] : base) glued = glued || (name.size() > 4 && name.compare(name.size() - 4, 4, "_glu") == 0);
            g.moe_step(st[1], {hb.get(), 0}, {o[1].y.get(), 0}, nin, rows, {generated, 1}, Dtype::int8);
            const auto step = one_chain(gpu_take_launches(g));
            const bool unkept_arm = rows == 2 || rows == 128;
            std::map<std::string, size_t> unkept;
            if (unkept_arm) {
                g.write(*hb, 0, h.data(), rows * nin * 4);
                gpu_take_launches(g);
                g.moe_step(st[2], {hb.get(), 0}, {o[2].y.get(), 0}, nin, rows, {generated, 1}, Dtype::int8);
                unkept = gpu_take_launches(g);
            }
            size_t step_twins = 0, unkept_twins = 0;
            for (const auto& [name, n] : step) step_twins += name.rfind("llmx_twin", 0) == 0 ? n : 0;
            for (const auto& [name, n] : unkept) unkept_twins += name.rfind("llmx_twin", 0) == 0 ? n : 0;
            if (fused && rows >= 2) {
                const std::string up_k = rows > 64 ? "llmx_moe_step_up_q8_0_g2" : "llmx_moe_step_up_q8_0_g";
                require(step.size() == 4 && step.count("llmx_moe_step_route_g") == 1 && step.count(up_k) == 1 &&
                        step.count("llmx_moe_step_down_q8_0_g") == 1 && step.count("llmx_moe_combine4_shared") == 1 && step_twins == 0,
                        "grouped Q8_0 moe_step is the four expert-grouped fused launches with no twin launch, " + at);
                if (unkept_arm)
                    require(unkept.size() == 4 && unkept.count("llmx_moe_step_route_g") == 1 && unkept_twins == 0,
                            "grouped Q8_0 moe_step with h twin unkept builds it in route_g, " + at);
            }
            for (int a = 1; a < (unkept_arm ? 3 : 2); ++a) {
                const std::string of = std::string(a == 2 ? "h twin unkept, " : "") + at;
                require(same(read(g, *o[0].ids, entries), read(g, *o[a].ids, entries)), "grouped ids match base, " + of);
                require(same(read(g, *o[0].weights, entries), read(g, *o[a].weights, entries)), "grouped weights match base, " + of);
                require(same(read(g, *o[0].scores, rows * ne), read(g, *o[a].scores, rows * ne)), "grouped scores match base, " + of);
                require(same(read(g, *o[0].rg, rows), read(g, *o[a].rg, rows)), "grouped row_gate matches base, " + of);
                if (!glued) {
                    require(same(read(g, *o[0].gate, entries * ff), read(g, *o[a].gate, entries * ff)), "grouped gate matches base, " + of);
                    require(same(read(g, *o[0].up, entries * ff), read(g, *o[a].up, entries * ff)), "grouped up matches base, " + of);
                }
                require(same(read(g, *o[0].act, entries * ff), read(g, *o[a].act, entries * ff)), "grouped act matches base, " + of);
                require(same(read(g, *o[0].sgate, rows * ff), read(g, *o[a].sgate, rows * ff)), "grouped sgate matches base, " + of);
                require(same(read(g, *o[0].sup, rows * ff), read(g, *o[a].sup, rows * ff)), "grouped sup matches base, " + of);
                require(same(read(g, *o[0].sact, rows * ff), read(g, *o[a].sact, rows * ff)), "grouped sact matches base, " + of);
                require(same(read(g, *o[0].y, rows * nin), read(g, *o[a].y, rows * nin)), "grouped y matches base, " + of);
            }
        }
    }
}

// Three projections straddle four-row waves and the last workgroup. Each column must agree with its own single-row call.
void wide_q8_rows_bits(Backend& g) {
    const auto& caps = gpu_caps(g);
    // On wave64 each block covers 16 outputs. Exercise both a full group of 16 blocks and a partial group.
    const size_t edge = size_t(4) * gpu_profile(g).row_four_waves_per_cu * caps.compute_units;
    const size_t full = (edge / 256 + 1) * 256;
    for (size_t nin : {size_t(288), size_t(2048)}) {
        const size_t total = nin == 288 ? full + 1 : full - 1;
        const size_t widths[] = {17, 31, total - 48};
        const auto x = row_classes::values(17 * nin, uint32_t(nin + 9));
        auto xb = g.adopt(x.data(), x.size() * sizeof(float));
        BufferPtr w[3], y[3], ref[3];
        for (size_t j = 0; j < 3; ++j) {
            const auto bytes = q8_matrix(nin, widths[j], uint32_t(nin + j));
            w[j] = g.adopt(bytes.data(), bytes.size());
            y[j] = g.alloc(18 * widths[j] * sizeof(float));
            ref[j] = g.alloc(17 * widths[j] * sizeof(float));
            for (size_t r = 0; r < 17; ++r)
                g.matmul({quant::GGML_TYPE_Q8_0, {w[j].get(), 0}}, {xb.get(), r * nin}, {ref[j].get(), r * widths[j]}, nin, widths[j], 1, {}, Dtype::f16);
        }
        const auto proj = [&](size_t j) { return Projection{{quant::GGML_TYPE_Q8_0, {w[j].get(), 0}}, {y[j].get(), 0}, widths[j]}; };
        RowRun runs[17];
        for (size_t r = 0; r < 17; ++r) runs[r] = {r + 1, 1};
        const std::vector<float> sentinel(18 * std::max(widths[1], widths[2]), -1234567.0f);
        for (size_t rows = 8; rows <= 17; ++rows) {
            for (size_t j = 0; j < 3; ++j) g.write(*y[j], 0, sentinel.data(), 18 * widths[j] * sizeof(float));
            gpu_take_launches(g);
            g.matmul_group({proj(0), proj(1), proj(2)}, {xb.get(), 0}, nin, rows, {runs, rows}, Dtype::f16);
            const auto calls = gpu_take_launches(g);
            const std::string at = std::to_string(nin) + " inputs and " + std::to_string(rows) + " columns";
            // At 17 the first launch takes 16 and the last takes one.
            const bool split = caps.subgroup_size == 64 && rows >= 9;
            require(calls.count("llmx_q8_0_rows16_16_r4") == size_t(split), "Q8_0 wide four-row launch at " + at);
            require(calls.count("llmx_q8_0_rows16_16") == size_t(rows > 8 && !split), "Q8_0 wide two-row launch at " + at);
            for (size_t j = 0; j < 3; ++j) {
                auto want = read(g, *ref[j], widths[j] * rows);
                want.resize(18 * widths[j], sentinel.front());
                require(same(read(g, *y[j], want.size()), want), "Q8_0 projection or tail " + std::to_string(j) + " differs at " + at);
            }
        }
    }
}

// A one-column Q8_0 group of four to six projections in one pair launch (kernels/int16_row_kernels.h, LLMX_PAIR), each output the bits of its projection's own matmul: Inkling-2-Mini's attention groups at 2304 values and a small group at 512.
// int8 takes the held pair build at 2304 values, and at 512, whose int8 build has no pair, a launch a three, with the same bits (`pair` and the full run).
void pair_rows_bits(Backend& g) {
    const size_t fill = size_t(gpu_profile(g).row_walk_waves_per_cu) * rocm_device(used[0]).caps.compute_units;
    const auto count = [&](const std::map<std::string, size_t>& m, const std::string& name) { return m.count(name) ? m.at(name) : size_t(0); };
    const auto held_pairs = [&](const std::map<std::string, size_t>& m) {
        return count(m, "llmx_q8_0_half8_1h2_pair") + count(m, "llmx_q8_0_half8_1h3_pair") + count(m, "llmx_q8_0_half8_1h4_pair") + count(m, "llmx_q8_0_half8_1h5_pair") + count(m, "llmx_q8_0_half8_1h6_pair") + count(m, "llmx_q8_0_half8_1h7_pair") + count(m, "llmx_q8_0_half8_1h8_pair") + count(m, "llmx_q8_0_half8_1h9_pair");
    };
    struct Case {
        size_t nin;
        std::vector<size_t> rows;
    };
    const Case cases[] = {{2304, {3072, 24, 1024, 3072, 384, 1024}}, {2304, {3072, 24, 384, 3072}}, {512, {64, 8, 32, 64, 40}}};
    for (const Case& k : cases)
        for (const Dtype dtype : {Dtype::f16, Dtype::int8}) {
            const size_t nin = k.nin, n = k.rows.size();
            const std::vector<float> x = row_classes::values(nin, 800 + uint32_t(nin));
            auto xb = g.adopt(x.data(), x.size() * 4);
            std::vector<BufferPtr> ws, ya, yb;
            for (size_t i = 0; i < n; ++i) {
                const std::vector<uint8_t> w = q8_matrix(nin, k.rows[i], uint32_t(nin + 31 * i + k.rows[i]));
                ws.push_back(g.adopt(w.data(), w.size()));
                ya.push_back(g.alloc(k.rows[i] * 4));
                yb.push_back(g.alloc(k.rows[i] * 4));
            }
            const auto proj = [&](size_t i, std::vector<BufferPtr>& y) { return Projection{{quant::GGML_TYPE_Q8_0, {ws[i].get(), 0}}, {y[i].get(), 0}, k.rows[i]}; };
            gpu_take_launches(g);
            if (n == 6) g.matmul_group({proj(0, ya), proj(1, ya), proj(2, ya), proj(3, ya), proj(4, ya), proj(5, ya)}, {xb.get(), 0}, nin, 1, {}, dtype);
            else if (n == 5) g.matmul_group({proj(0, ya), proj(1, ya), proj(2, ya), proj(3, ya), proj(4, ya)}, {xb.get(), 0}, nin, 1, {}, dtype);
            else g.matmul_group({proj(0, ya), proj(1, ya), proj(2, ya), proj(3, ya)}, {xb.get(), 0}, nin, 1, {}, dtype);
            const auto group = gpu_take_launches(g);
            for (size_t i = 0; i < n; ++i) g.matmul({quant::GGML_TYPE_Q8_0, {ws[i].get(), 0}}, {xb.get(), 0}, {yb[i].get(), 0}, nin, k.rows[i], 1, {}, dtype);
            gpu_take_launches(g);
            const std::string at = std::to_string(n) + " projections of " + std::to_string(nin) + (dtype == Dtype::int8 ? ", int8" : ", f16");
            const size_t pairs = count(group, "llmx_q8_0_rows16_1_pair") + count(group, "llmx_q8_0_rows16_1_walk3_pair") + count(group, "llmx_q8_0_rows16_1_walk5_pair");
            if (dtype == Dtype::f16) {
                require(pairs == 1, "a one-column f16 group of " + at + " is one pair launch");
                // The summed rows choose the build, so 11592 rows walk on a 60-unit device and 6552 take the two-row build (block_rows).
                size_t total = 0;
                for (const size_t r : k.rows) total += r;
                const bool walks = rocm_device(used[0]).caps.subgroup_size == 64 && total / 4 >= fill;
                if (nin == 2304) require(count(group, walks ? "llmx_q8_0_rows16_1_walk5_pair" : "llmx_q8_0_rows16_1_pair") == 1, "the 2304-wide group of " + at + " takes the build its summed rows give");
                if (nin == 512) require(count(group, "llmx_q8_0_rows16_1_pair") == 1, "the 512-wide group of " + at + " takes the two-row build");
            } else {
                const size_t held = held_pairs(group);
                require(pairs == 0 && held == (nin == 2304 ? 1u : 0u), "an int8 group of " + at + (nin == 2304 ? " is one held pair launch" : " takes no pair build"));
            }
            for (size_t i = 0; i < n; ++i) require(same(read(g, *ya[i], k.rows[i]), read(g, *yb[i], k.rows[i])), "projection " + std::to_string(i) + " of the group is its own matmul's, " + at);
        }
    // Groups of two inputs (Projection::in): Inkling-2-Mini's k and v alone and with their conv projections, and a small group at 512; one pair launch with no twin built past the two inputs', except int8 at 512, a matmul a projection.
    // Four projections of one input and one of the other are three calls, at 2304 one int8 held list launch (LLMX_HELD_LIST); f16 has no list build, so the first input's four take a pair launch.
    const Case split_cases[] = {{2304, {1024, 1024}}, {2304, {1024, 24, 1024, 24}}, {512, {64, 8, 32, 40}}, {2304, {3072, 24, 384, 3072, 1024}}};
    const size_t splits[] = {1, 2, 3, 4};
    const auto held_lists = [&](const std::map<std::string, size_t>& m) {
        return count(m, "llmx_q8_0_half8_1h2_list") + count(m, "llmx_q8_0_half8_1h3_list") + count(m, "llmx_q8_0_half8_1h4_list") + count(m, "llmx_q8_0_half8_1h5_list") + count(m, "llmx_q8_0_half8_1h6_list") + count(m, "llmx_q8_0_half8_1h7_list") + count(m, "llmx_q8_0_half8_1h8_list") + count(m, "llmx_q8_0_half8_1h9_list");
    };
    for (size_t c = 0; c < 4; ++c)
        for (const Dtype dtype : {Dtype::f16, Dtype::int8}) {
            const Case& k = split_cases[c];
            const size_t nin = k.nin, n = k.rows.size(), split = splits[c];
            const std::vector<float> x0 = row_classes::values(nin, 900 + uint32_t(nin)), x1 = row_classes::values(nin, 950 + uint32_t(nin));
            auto xb0 = g.adopt(x0.data(), x0.size() * 4), xb1 = g.adopt(x1.data(), x1.size() * 4);
            std::vector<BufferPtr> ws, ya, yb;
            for (size_t i = 0; i < n; ++i) {
                const std::vector<uint8_t> w = q8_matrix(nin, k.rows[i], uint32_t(nin + 37 * i + k.rows[i]));
                ws.push_back(g.adopt(w.data(), w.size()));
                ya.push_back(g.alloc(k.rows[i] * 4));
                yb.push_back(g.alloc(k.rows[i] * 4));
            }
            const auto in = [&](size_t i) { return CSlice{i < split ? xb0.get() : xb1.get(), 0}; };
            const auto proj = [&](size_t i) {
                Projection p{{quant::GGML_TYPE_Q8_0, {ws[i].get(), 0}}, {ya[i].get(), 0}, k.rows[i]};
                p.in = in(i);
                return p;
            };
            gpu_take_launches(g);
            if (n == 2) g.matmul_group({proj(0), proj(1)}, {xb0.get(), 0}, nin, 1, {}, dtype);
            else if (n == 5) g.matmul_group({proj(0), proj(1), proj(2), proj(3), proj(4)}, {xb0.get(), 0}, nin, 1, {}, dtype);
            else g.matmul_group({proj(0), proj(1), proj(2), proj(3)}, {xb0.get(), 0}, nin, 1, {}, dtype);
            const auto group = gpu_take_launches(g);
            for (size_t i = 0; i < n; ++i) g.matmul({quant::GGML_TYPE_Q8_0, {ws[i].get(), 0}}, in(i), {yb[i].get(), 0}, nin, k.rows[i], 1, {}, dtype);
            gpu_take_launches(g);
            const std::string at = std::to_string(n) + " projections of two inputs at " + std::to_string(nin) + (dtype == Dtype::int8 ? ", int8" : ", f16");
            const size_t pairs = count(group, "llmx_q8_0_rows16_1_pair") + count(group, "llmx_q8_0_rows16_1_walk3_pair") + count(group, "llmx_q8_0_rows16_1_walk5_pair");
            size_t launches = 0;
            for (const auto& [name, times] : group) launches += times;
            if (n == 5) require(dtype == Dtype::f16 ? pairs == 1 && held_lists(group) == 0 : pairs == 0 && held_pairs(group) == 0 && held_lists(group) == 1 && launches == 3,
                                dtype == Dtype::f16 ? "the first input's four projections of " + at + " are one pair launch" : "a one-column int8 group of " + at + " is two twins and one held list launch");
            else if (dtype == Dtype::f16) require(pairs == 1 && launches == 3, "a one-column f16 group of " + at + " is two twins and one pair launch");
            else if (nin == 2304) require(pairs == 0 && held_pairs(group) == 1 && launches == 3, "a one-column int8 group of " + at + " is two twins and one held pair launch");
            else require(pairs == 0 && held_pairs(group) == 0, "an int8 group of " + at + " takes no pair build");
            for (size_t i = 0; i < n; ++i) require(same(read(g, *ya[i], k.rows[i]), read(g, *yb[i], k.rows[i])), "projection " + std::to_string(i) + " of the two-input group is its own matmul's, " + at);
        }
    // Three distinct input planes, one after another in the kept twin of three gate mixes (as Inkling-2's later passes norm them): five projections of 3072, 24, 384, 1024 and 1024 rows on planes 0, 0, 0, 1 and 2.
    // int8 is one held list launch with no twin built, f16 has no list build; each output has the bits of its own matmul, and with the twin not kept the group is its runs' calls.
    const size_t E = 2304, rows3[5] = {3072, 24, 384, 1024, 1024}, plane_of[5] = {0, 0, 0, 1, 2};
    for (const Dtype dtype : {Dtype::f16, Dtype::int8})
        for (const bool kept : {true, false}) {
            const std::string at = std::string("five projections of three input planes at 2304, ") + (dtype == Dtype::int8 ? "int8" : "f16") + (kept ? "" : ", twin not kept");
            BufferPtr in[3][5];
            for (size_t i = 0; i < 3; ++i)
                for (size_t j = 0; j < 5; ++j) {
                    const std::vector<float> v = row_classes::values(E, uint32_t(300 + 10 * i + j));
                    in[i][j] = g.adopt(v.data(), v.size() * 4);
                }
            const RowRun run[1] = {{1, 1}};
            const auto item = [&](BufferPtr& out, size_t i) {
                return backend::GateMixItem{{out.get(), i * E}, {in[i][0].get(), 0}, {in[i][1].get(), 0}, {in[i][2].get(), 0}, {in[i][3].get(), 0}, {in[i][4].get(), 0}};
            };
            BufferPtr planes = g.alloc(3 * E * 4);
            std::vector<BufferPtr> ws, ya, yb;
            for (size_t i = 0; i < 5; ++i) {
                const std::vector<uint8_t> w = q8_matrix(E, rows3[i], uint32_t(E + 41 * i + rows3[i]));
                ws.push_back(g.adopt(w.data(), w.size()));
                ya.push_back(g.alloc(rows3[i] * 4));
                yb.push_back(g.alloc(rows3[i] * 4));
            }
            const auto proj = [&](size_t i) {
                Projection p{{quant::GGML_TYPE_Q8_0, {ws[i].get(), 0}}, {ya[i].get(), 0}, rows3[i]};
                p.in = CSlice{planes.get(), plane_of[i] * E};
                return p;
            };
            // A product of the class first sets the level of the twin the mixes write.
            g.matmul({quant::GGML_TYPE_Q8_0, {ws[3].get(), 0}}, {planes.get(), 0}, {yb[3].get(), 0}, E, rows3[3], 1, {}, dtype);
            g.tanh_gate_mix({item(planes, 0), item(planes, 1), item(planes, 2)}, 1, E, E, E, E, {run, 1}, 1e-6f);
            // A write to a plane forgets the kept twin, so the same planes are read back unkept.
            if (!kept) {
                const std::vector<float> back = read(g, *planes, 3 * E);
                g.write(*planes, 0, back.data(), 3 * E * 4);
            }
            gpu_take_launches(g);
            g.matmul_group({proj(0), proj(1), proj(2), proj(3), proj(4)}, {planes.get(), 0}, E, 1, {}, dtype);
            const auto group = gpu_take_launches(g);
            for (size_t i = 0; i < 5; ++i) g.matmul({quant::GGML_TYPE_Q8_0, {ws[i].get(), 0}}, {planes.get(), plane_of[i] * E}, {yb[i].get(), 0}, E, rows3[i], 1, {}, dtype);
            gpu_take_launches(g);
            size_t launches = 0;
            for (const auto& [name, times] : group) launches += times;
            if (dtype == Dtype::int8 && kept) require(held_lists(group) == 1 && launches == 1, "a kept three-plane int8 group is one held list launch and no twin, " + at);
            else require(held_lists(group) == 0, "a group with no list build or no kept twins takes no list launch, " + at);
            for (size_t i = 0; i < 5; ++i) require(same(read(g, *ya[i], rows3[i]), read(g, *yb[i], rows3[i])), "projection " + std::to_string(i) + " of the three-plane group is its own matmul's, " + at);
        }
    // Inkling-2-Mini's full-attention mixer group, q, a BF16 sink, rel and gate, on plane 1 of the gate mixes' kept twin at one generated row: no pair or list build holds it, so it is one call a projection.
    // The integer calls after the BF16 one read plane 1's blocks of the kept twin as the first did, and each output has the bits of its own matmul.
    const size_t mixed_rows[4] = {1024, 32, 384, 1024};
    for (const Dtype dtype : {Dtype::f16, Dtype::int8}) {
        const std::string at = std::string("a Q8_0, BF16, Q8_0, Q8_0 group on plane 1 at 2304, ") + (dtype == Dtype::int8 ? "int8" : "f16");
        BufferPtr in[3][5];
        for (size_t i = 0; i < 3; ++i)
            for (size_t j = 0; j < 5; ++j) {
                const std::vector<float> v = row_classes::values(E, uint32_t(400 + 10 * i + j));
                in[i][j] = g.adopt(v.data(), v.size() * 4);
            }
        const RowRun run[1] = {{1, 1}};
        const auto item = [&](BufferPtr& out, size_t i) {
            return backend::GateMixItem{{out.get(), i * E}, {in[i][0].get(), 0}, {in[i][1].get(), 0}, {in[i][2].get(), 0}, {in[i][3].get(), 0}, {in[i][4].get(), 0}};
        };
        BufferPtr planes = g.alloc(3 * E * 4);
        std::vector<BufferPtr> ws, ya, yb;
        std::vector<WeightView> wv;
        for (size_t i = 0; i < 4; ++i) {
            std::vector<uint8_t> w = q8_matrix(E, mixed_rows[i], uint32_t(E + 53 * i));
            if (i == 1) {
                const std::vector<float> v = row_classes::values(E * mixed_rows[i], 450, 0.02f);
                w.resize(v.size() * 2);
                for (size_t k = 0; k < v.size(); ++k) {
                    const uint16_t h = f32_to_bf16(v[k]);
                    w[2 * k] = uint8_t(h), w[2 * k + 1] = uint8_t(h >> 8);
                }
            }
            ws.push_back(g.adopt(w.data(), w.size()));
            wv.push_back({i == 1 ? quant::GGML_TYPE_BF16 : quant::GGML_TYPE_Q8_0, {ws[i].get(), 0}});
            ya.push_back(g.alloc(mixed_rows[i] * 4));
            yb.push_back(g.alloc(mixed_rows[i] * 4));
        }
        g.matmul(wv[0], {planes.get(), 0}, {yb[0].get(), 0}, E, mixed_rows[0], 1, {}, dtype);
        g.tanh_gate_mix({item(planes, 0), item(planes, 1), item(planes, 2)}, 1, E, E, E, E, {run, 1}, 1e-6f);
        g.matmul_group({{wv[0], {ya[0].get(), 0}, mixed_rows[0]}, {wv[1], {ya[1].get(), 0}, mixed_rows[1]}, {wv[2], {ya[2].get(), 0}, mixed_rows[2]}, {wv[3], {ya[3].get(), 0}, mixed_rows[3]}},
                       {planes.get(), E}, E, 1, {run, 1}, dtype);
        for (size_t i = 0; i < 4; ++i) g.matmul(wv[i], {planes.get(), E}, {yb[i].get(), 0}, E, mixed_rows[i], 1, {run, 1}, dtype);
        for (size_t i = 0; i < 4; ++i) require(same(read(g, *ya[i], mixed_rows[i]), read(g, *yb[i], mixed_rows[i])), "projection " + std::to_string(i) + " of the mixed group is its own matmul's, " + at);
    }
}

// The walk builds of one 16-bit Q8_0 column (kernels/int16_rows.h, q8_0_walk) against the two-row build, bit for bit: dense calls and an 8-entry routed call large enough to walk four and eight rows a wave, against a call too small to walk.
// Every width of build is reached, 768 for two passes, 1536 for three and 2304 for five, plain and adding into the output (backend-rocm, `moe`).
void walk_rows_bits(Backend& g) {
    const auto& caps = gpu_caps(g);
    if (caps.subgroup_size != 64) {
        std::cout << "backend-rocm: walk rows skipped, waves of " << caps.subgroup_size << " lanes\n";
        return;
    }
    const size_t fill = size_t(gpu_profile(g).row_walk_waves_per_cu) * caps.compute_units, chunk = 1024;
    require(chunk / 4 < fill, "a call of 1024 rows is too small to walk");
    if (caps.integer_dot) {
        for (const size_t nin : {size_t(320), size_t(10240)}) {
            const bool expand = nin == 320;
            const size_t limit = expand ? 4 * fill : 8 * size_t(caps.compute_units);
            const auto x = row_classes::values(nin, 319);
            const auto w = q8_matrix(nin, limit + 1, 257);
            auto xb = g.adopt(x.data(), x.size() * sizeof(float)), wb = g.adopt(w.data(), w.size());
            auto y = g.alloc((limit + 1) * sizeof(float));
            std::vector<float> prev;
            for (const bool generic : {false, true}) for (const size_t rows : {limit - 1, limit, limit + 1}) {
                g.generic_kernels(generic);
                gpu_take_launches(g);
                g.matmul({quant::GGML_TYPE_Q8_0, {wb.get(), 0}}, {xb.get(), 0}, {y.get(), 0}, nin, rows, 1, {}, Dtype::f16);
                const auto launches = gpu_take_launches(g);
                g.generic_kernels(false);
                const bool specialized = !generic && (expand ? rows >= limit : rows <= limit);
                const char* kernel = specialized ? (expand ? "llmx_q8_0_rows16_1_walk1" : "llmx_q8_0_rows16_1_single") : "llmx_q8_0_rows16_1";
                require(launches.count(kernel) && launches.at(kernel) == 1, std::string("Q8_0 stream row threshold") + (generic ? " under the generic switch" : "") + " takes " + kernel);
                const auto out = read(g, *y, rows);
                if (!prev.empty()) require(std::memcmp(prev.data(), out.data(), std::min(prev.size(), out.size()) * sizeof(float)) == 0, "Q8_0 stream row thresholds keep the same output bits");
                prev = out;
            }
        }
        std::cout << "backend-rocm: checked Q8_0 stream row dispatch and bits at six threshold edges, by default and under the generic switch\n";
    }
    const auto count = [&](const std::map<std::string, size_t>& m, const std::string& name) { return m.count(name) ? m.at(name) : size_t(0); };
    for (const size_t nin : {size_t(768), size_t(1536), size_t(2304)}) {
        const std::string h = nin == 768 ? "2" : nin == 1536 ? "3" : "5", walk = "llmx_q8_0_rows16_1_walk" + h, routed_walk = "llmx_q8_0_routed16_walk" + h;
        const std::vector<float> x = row_classes::values(nin, 700 + uint32_t(nin));
        auto xb = g.adopt(x.data(), x.size() * 4);
        for (const size_t walk_rows : {size_t(4), size_t(8)}) {
            const size_t rows = (walk_rows * fill + chunk - 1) / chunk * chunk;
            const std::string at = std::to_string(rows) + " rows of " + std::to_string(nin);
            const std::vector<uint8_t> w = q8_matrix(nin, rows, uint32_t(nin + rows));
            const std::vector<float> y0 = row_classes::values(rows, 701);
            auto wb = g.adopt(w.data(), w.size());
            auto yw = g.alloc(rows * 4), yr = g.alloc(rows * 4);
            const size_t row_floats = quant::row_bytes(quant::GGML_TYPE_Q8_0, nin, chunk) / 4;
            for (const bool add : {false, true}) {
                g.write(*yw, 0, y0.data(), rows * 4);
                g.write(*yr, 0, y0.data(), rows * 4);
                gpu_take_launches(g);
                if (add) g.matmul_add({quant::GGML_TYPE_Q8_0, {wb.get(), 0}}, {xb.get(), 0}, {yw.get(), 0}, nin, rows, 1, {}, Dtype::f16);
                else g.matmul({quant::GGML_TYPE_Q8_0, {wb.get(), 0}}, {xb.get(), 0}, {yw.get(), 0}, nin, rows, 1, {}, Dtype::f16);
                const auto big = gpu_take_launches(g);
                for (size_t c = 0; c < rows / chunk; ++c) {
                    if (add) g.matmul_add({quant::GGML_TYPE_Q8_0, {wb.get(), c * row_floats}}, {xb.get(), 0}, {yr.get(), c * chunk}, nin, chunk, 1, {}, Dtype::f16);
                    else g.matmul({quant::GGML_TYPE_Q8_0, {wb.get(), c * row_floats}}, {xb.get(), 0}, {yr.get(), c * chunk}, nin, chunk, 1, {}, Dtype::f16);
                }
                const auto small = gpu_take_launches(g);
                const std::string of = at + (add ? ", adding" : "");
                require(count(big, walk) == 1, "a dense call of " + of + " is one " + walk + " launch");
                require(count(small, "llmx_q8_0_rows16_1") == rows / chunk && count(small, walk) == 0, "calls of 1024 rows take llmx_q8_0_rows16_1, " + of);
                require(same(read(g, *yw, rows), read(g, *yr, rows)), "the walk build's rows are the two-row build's, " + of);
            }
        }
        // Eight entries of one row over 16 experts, gate and up for the five-pass width and one projection for the three-pass one; each entry alone is too small to walk.
        const size_t n_expert = 16, k = 8, ff = 2304, nproj = nin == 2304 ? 2 : 1;
        require(ff * nproj * k / 8 >= fill && ff * nproj / 4 < fill, "eight entries walk and one does not");
        const std::vector<uint8_t> e = q8_matrix(nin, n_expert * ff, uint32_t(nin + 9));
        auto ea = g.adopt(e.data(), e.size()), eb = g.alloc(e.size());
        g.copy(*eb, 0, *ea, 0, e.size());
        std::vector<uint32_t> idv(k);
        for (size_t j = 0; j < k; ++j) idv[j] = uint32_t((j * 5 + 3) % n_expert);
        const std::vector<float> wts(k, 0.125f);
        auto ib = g.adopt(idv.data(), idv.size() * 4), tb = g.adopt(wts.data(), wts.size() * 4);
        auto ga = g.alloc(k * ff * 4), gb = g.alloc(k * ff * 4), ra = g.alloc(k * ff * 4), rb = g.alloc(k * ff * 4);
        const RowRun one[1] = {{1, 1}};
        gpu_take_launches(g);
        const Projection pa{{quant::GGML_TYPE_Q8_0, {ea.get(), 0}}, {ga.get(), 0}, ff}, pb{{quant::GGML_TYPE_Q8_0, {eb.get(), 0}}, {gb.get(), 0}, ff};
        if (nproj == 2) g.matmul_experts({pa, pb}, {xb.get(), 0}, nin, 1, {{ib.get(), 0}, {tb.get(), 0}, k, n_expert}, {one, 1}, Dtype::f16);
        else g.matmul_experts({pa}, {xb.get(), 0}, nin, 1, {{ib.get(), 0}, {tb.get(), 0}, k, n_expert}, {one, 1}, Dtype::f16);
        const auto big = gpu_take_launches(g);
        for (size_t j = 0; j < k; ++j) {
            const Projection qa{{quant::GGML_TYPE_Q8_0, {ea.get(), 0}}, {ra.get(), j * ff}, ff}, qb{{quant::GGML_TYPE_Q8_0, {eb.get(), 0}}, {rb.get(), j * ff}, ff};
            const Backend::Routing alone{{ib.get(), j}, {tb.get(), j}, 1, n_expert};
            if (nproj == 2) g.matmul_experts({qa, qb}, {xb.get(), 0}, nin, 1, alone, {one, 1}, Dtype::f16);
            else g.matmul_experts({qa}, {xb.get(), 0}, nin, 1, alone, {one, 1}, Dtype::f16);
        }
        const auto small = gpu_take_launches(g);
        const std::string at = "8 entries of " + std::to_string(nproj) + " projections of " + std::to_string(ff) + " rows of " + std::to_string(nin);
        require(count(big, routed_walk) == 1, "a routed call of " + at + " is one " + routed_walk + " launch");
        require(count(small, "llmx_q8_0_routed16") == k && count(small, routed_walk) == 0, "an entry alone takes llmx_q8_0_routed16, " + at);
        require(same(read(g, *ga, k * ff), read(g, *ra, k * ff)), "the routed walk build's first projection is the two-row build's, " + at);
        if (nproj == 2) require(same(read(g, *gb, k * ff), read(g, *rb, k * ff)), "the routed walk build's second projection is the two-row build's, " + at);
        // The routed down of one row's eight entries, each its own twin row, adds its weighted sum in the walk launch (q8_0_walk_combine): from a zero row and into y, all slots set and with slots 0 and 5 empty.
        // Its rows are each entry's product alone, which takes llmx_q8_0_routed16, summed here in llmx_moe_combine's order.
        const std::vector<float> xk = row_classes::values(k * nin, 900 + uint32_t(nin));
        auto xkb = g.adopt(xk.data(), xk.size() * 4);
        const std::vector<float> ones(k, 1.0f), zero(ff, 0.0f), wk = {0.31f, -0.2f, 0.13f, 0.1f, 0.09f, -0.08f, 0.07f, 0.02f}, ybase = row_classes::values(ff, 901);
        auto ob = g.adopt(ones.data(), ones.size() * 4), zb = g.adopt(zero.data(), zero.size() * 4), wkb = g.adopt(wk.data(), wk.size() * 4);
        for (const bool empty : {false, true})
            for (const bool into : {false, true}) {
                std::vector<uint32_t> ids = idv;
                if (empty) ids[0] = ids[5] = 0xffffffffu;
                auto idb = g.adopt(ids.data(), ids.size() * 4);
                auto yd = g.alloc(ff * 4), parts = g.alloc(k * ff * 4);
                g.write(*yd, 0, into ? ybase.data() : zero.data(), ff * 4);
                gpu_take_launches(g);
                g.matmul_experts_add({quant::GGML_TYPE_Q8_0, {ea.get(), 0}}, {xkb.get(), 0}, {yd.get(), 0}, nin, ff, 1, {{idb.get(), 0}, {wkb.get(), 0}, k, n_expert}, {one, 1}, Dtype::f16,
                                     into ? nullptr : zb.get());
                const auto fused = gpu_take_launches(g);
                for (size_t j = 0; j < k; ++j)
                    if (ids[j] != 0xffffffffu)
                        g.matmul_experts_add({quant::GGML_TYPE_Q8_0, {ea.get(), 0}}, {xkb.get(), j * nin}, {parts.get(), j * ff}, nin, ff, 1, {{idb.get(), j}, {ob.get(), j}, 1, n_expert}, {one, 1},
                                             Dtype::f16, zb.get());
                const std::vector<float> p = read(g, *parts, k * ff);
                std::vector<float> want(ff);
                for (size_t o = 0; o < ff; ++o) {
                    float s = 0.0f;
                    for (size_t j = 0; j < k; ++j)
                        if (ids[j] != 0xffffffffu) {
                            volatile const float product = wk[j] * p[j * ff + o];
                            s = j == 0 ? product : s + product;
                        }
                    want[o] = (into ? ybase[o] : 0.0f) + s;
                }
                const std::string down = std::string(nin == 768 ? "llmx_q8_0_routed16_walk2_add" : nin == 1536 ? "llmx_q8_0_routed16_walk3_add" : "llmx_q8_0_routed16_walk5_add"), of = std::string(empty ? "slots 0 and 5 empty, " : "") + (into ? "into y, " : "") + at;
                require(fused.size() == 2 && count(fused, down) == 1 && count(fused, "llmx_twin16") == 1, "a routed down of eight entries is one " + down + " launch after its twin, " + of);
                require(same(read(g, *yd, ff), want), "the walk launch's sum is each entry's product summed in llmx_moe_combine's order, " + of);
            }
    }
}

// The int8 routed down with its weighted sum in one launch (kernels/int16_routed_kernels.h, q8_0_walk_combine) against each entry's llmx_q8_0_routed_half8s1 product summed in llmx_moe_combine's order, bit for bit (backend-rocm, `moe`).
// Rows of 18, 24 and 32 blocks walk; 17 blocks (odd) and 34 (past half a wave) keep the two launches; 2300 outputs leave a block's last rows past the matrix.
void walk_half8_combine_bits(Backend& g) {
    if (rocm_device(used[0]).caps.subgroup_size != 64) {
        std::cout << "backend-rocm: int8 walk combine skipped, waves of " << rocm_device(used[0]).caps.subgroup_size << " lanes\n";
        return;
    }
    const auto count = [&](const std::map<std::string, size_t>& m, const std::string& name) { return m.count(name) ? m.at(name) : size_t(0); };
    const size_t n_expert = 16, k = 8;
    const RowRun one[1] = {{1, 1}};
    const std::vector<float> wk = {0.31f, -0.2f, 0.13f, 0.1f, 0.09f, -0.08f, 0.07f, 0.02f}, ones(k, 1.0f);
    auto wkb = g.adopt(wk.data(), wk.size() * 4), ob = g.adopt(ones.data(), ones.size() * 4);
    for (const size_t nin : {size_t(576), size_t(768), size_t(1024), size_t(544), size_t(1088)})
        for (const size_t ff : {size_t(2304), size_t(2300)}) {
            const bool walks = nin / 32 % 2 == 0 && nin / 32 <= 32;
            const std::vector<uint8_t> e = q8_matrix(nin, n_expert * ff, uint32_t(nin + ff));
            auto ea = g.adopt(e.data(), e.size());
            const std::vector<float> xk = row_classes::values(k * nin, 950 + uint32_t(nin)), zero(ff, 0.0f), ybase = row_classes::values(ff, 951);
            auto xkb = g.adopt(xk.data(), xk.size() * 4), zb = g.adopt(zero.data(), zero.size() * 4);
            for (const bool empty : {false, true})
                for (const bool into : {false, true}) {
                    std::vector<uint32_t> ids(k);
                    for (size_t j = 0; j < k; ++j) ids[j] = uint32_t((j * 5 + 3) % n_expert);
                    if (empty) ids[0] = ids[5] = 0xffffffffu;
                    auto idb = g.adopt(ids.data(), ids.size() * 4);
                    auto yd = g.alloc(ff * 4), parts = g.alloc(k * ff * 4);
                    g.write(*yd, 0, into ? ybase.data() : zero.data(), ff * 4);
                    gpu_take_launches(g);
                    g.matmul_experts_add({quant::GGML_TYPE_Q8_0, {ea.get(), 0}}, {xkb.get(), 0}, {yd.get(), 0}, nin, ff, 1, {{idb.get(), 0}, {wkb.get(), 0}, k, n_expert}, {one, 1}, Dtype::int8,
                                         into ? nullptr : zb.get());
                    const auto fused = gpu_take_launches(g);
                    size_t used = 0;
                    for (size_t j = 0; j < k; ++j)
                        if (ids[j] != 0xffffffffu) {
                            const Projection pj{{quant::GGML_TYPE_Q8_0, {ea.get(), 0}}, {parts.get(), j * ff}, ff};
                            g.matmul_experts({pj}, {xkb.get(), j * nin}, nin, 1, {{idb.get(), j}, {ob.get(), j}, 1, n_expert}, {one, 1}, Dtype::int8);
                            ++used;
                        }
                    const auto alone = gpu_take_launches(g);
                    const std::vector<float> p = read(g, *parts, k * ff);
                    std::vector<float> want(ff);
                    for (size_t o = 0; o < ff; ++o) {
                        float s = 0.0f;
                        for (size_t j = 0; j < k; ++j)
                            if (ids[j] != 0xffffffffu) {
                                volatile const float product = wk[j] * p[j * ff + o];
                                s = j == 0 ? product : s + product;
                            }
                        want[o] = (into ? ybase[o] : 0.0f) + s;
                    }
                    const std::string of = std::to_string(ff) + " outputs of " + std::to_string(nin) + (empty ? ", slots 0 and 5 empty" : "") + (into ? ", into y" : "");
                    if (nin / 32 % 2 == 0) require(count(alone, "llmx_q8_0_routed_half8s1") == used, "an int8 entry alone takes llmx_q8_0_routed_half8s1, " + of);
                    if (walks)
                        require(fused.size() == 2 && count(fused, "llmx_q8_0_routed_half8_walk_add") == 1 && count(fused, "llmx_twin8") == 1,
                                "an int8 routed down of eight entries is one llmx_q8_0_routed_half8_walk_add launch after its twin, " + of);
                    else {
                        const std::string combine = ff % 4 == 0 ? "llmx_moe_combine4" : "llmx_moe_combine";
                        require(!count(fused, "llmx_q8_0_routed_half8_walk_add") && count(fused, combine) == 1, "an int8 routed down outside the walk keeps " + combine + ", " + of);
                    }
                    require(same(read(g, *yd, ff), want), "the int8 routed down's sum is each entry's product summed in llmx_moe_combine's order, " + of);
                }
        }
}

// A generated row's inject_streams held as the pending join, then a Q4_K hyper_mix of Qwen4's shape (4 x 2048, low 256), is one llmx_hc_join_q4_k launch (16 at f16).
// Its streams, out, normed streams, low rows and inject gates are the bits of the same calls with the inject issued first by a submission, which take llmx_hc_mix_q4_k.
void hc_join_bits(Backend& g) {
    if (rocm_device(used[0]).caps.subgroup_size != 64) {
        std::cout << "backend-rocm: llmx_hc_join skipped, waves of " << rocm_device(used[0]).caps.subgroup_size << " lanes run the chain\n";
        return;
    }
    const size_t H = 4, E = 2048, L = 256, R = H * E;
    const std::vector<float> nw = row_classes::values(R, 183), inj = row_classes::values(H * R, 184), xs = row_classes::values(R, 185), blk = row_classes::values(E, 186),
                             gin = row_classes::values(H, 187);
    auto wb = g.adopt(nw.data(), nw.size() * 4), ib = g.adopt(inj.data(), inj.size() * 4);
    for (const uint32_t type : {uint32_t(quant::GGML_TYPE_Q4_K), uint32_t(quant::GGML_TYPE_Q8_0)}) {
    const bool q8 = type == quant::GGML_TYPE_Q8_0;
    const std::vector<uint8_t> down = q8 ? q8_matrix(R, L, 181) : typed_matrix(type, R, L, 181), up = q8 ? q8_matrix(L, R, 182) : typed_matrix(type, L, R, 182);
    auto db = g.adopt(down.data(), down.size()), ub = g.adopt(up.data(), up.size());
    for (const Dtype dt : {Dtype::int8, Dtype::f16})
        for (const bool with_inj : {true, false}) {
            const std::string at = std::string(q8 ? "Q8_0 " : "Q4_K ") + (dt == Dtype::f16 ? "f16" : "int8") + (with_inj ? " with inject gates" : "");
            struct Run {
                std::vector<float> x, out, normed, low, injg;
                std::map<std::string, size_t> ran;
            };
            const auto run = [&](bool issued) {
                auto xb = g.alloc(R * 4), bb = g.alloc(E * 4), gb = g.alloc(H * 4), out = g.alloc(E * 4), normed = g.alloc(R * 4), low = g.alloc(L * 4), gates = g.alloc(R * 4),
                     injg = g.alloc(H * 4);
                g.write(*xb, 0, xs.data(), R * 4);
                g.write(*bb, 0, blk.data(), E * 4);
                g.write(*gb, 0, gin.data(), H * 4);
                g.sync();
                const Backend::HyperMix m{{wb.get(), 0}, {type, {db.get(), 0}}, {type, {ub.get(), 0}},
                                          with_inj ? WeightView{quant::GGML_TYPE_F32, {ib.get(), 0}} : WeightView{}, {normed.get(), 0}, {low.get(), 0}, {gates.get(), 0}, {injg.get(), 0}};
                const RowRun decode[1] = {{1, 1}};
                gpu_take_launches(g);
                g.inject_streams({xb.get(), 0}, {bb.get(), 0}, {gb.get(), 0}, 1, H, E);
                if (issued) g.wait(g.submit());
                g.hyper_mix({out.get(), 0}, {xb.get(), 0}, m, 1, H, E, L, 1e-6f, {decode, 1}, dt);
                g.sync();
                Run r{read(g, *xb, R), read(g, *out, E), read(g, *normed, R), read(g, *low, L), read(g, *injg, H), {}};
                r.ran = gpu_take_launches(g);
                return r;
            };
            const Run joined = run(false), issued = run(true);
            const std::string join = q8 ? "llmx_hc_join_q8" : "llmx_hc_join_q4_k", mix = q8 ? "llmx_hc_mix_q8" : "llmx_hc_mix_q4_k";
            const auto names = [](const Run& r) {
                std::string n;
                for (const auto& [k, v] : r.ran) n += " " + k + "=" + std::to_string(v);
                return n;
            };
            const std::string seen = "; joined ran" + names(joined) + "; issued ran" + names(issued);
            if (q8) {
                // A Q8_0 mix takes the held inject only at int8 with inject gates; otherwise neither run launches llmx_hc_join_q8.
                if (dt == Dtype::int8 && with_inj) {
                    require(joined.ran.count(join) && joined.ran.at(join) == 1 && !joined.ran.count(mix), "a held inject and a Q8_0 mix of 4 x 2048 low 256 are one " + join + " launch, " + at + seen);
                    require(!issued.ran.count(join) && issued.ran.count(mix), "a Q8_0 mix after its inject was issued is one " + mix + " launch, " + at + seen);
                } else {
                    for (const Run* r : {&joined, &issued}) require(!r->ran.count(join) && !r->ran.count(mix), "a Q8_0 mix launches neither " + join + " nor " + mix + ", " + at + seen);
                }
            } else if (dt == Dtype::int8) {
                require(joined.ran.count(join) && joined.ran.at(join) == 1 && !joined.ran.count(mix), "a held inject and a Q4_K mix of 4 x 2048 low 256 are one " + join + " launch, " + at);
                require(!issued.ran.count(join) && issued.ran.count(mix), "a Q4_K mix after its inject was issued is one " + mix + " launch, " + at);
            } else {
                // The f16 class keeps the chain, so neither run launches a fused mix.
                for (const Run* r : {&joined, &issued})
                    for (const auto& [k, v] : r->ran) require(k.rfind("llmx_hc_join", 0) != 0 && k.rfind("llmx_hc_mix", 0) != 0, "a Q4_K mix at f16 runs the chain, not " + k + ", " + at);
            }
            require(same(joined.x, issued.x) && same(joined.out, issued.out) && same(joined.normed, issued.normed) && same(joined.low, issued.low) &&
                        (!with_inj || same(joined.injg, issued.injg)),
                    "the joined mix gives the streams, out, normed streams, low rows and inject gates of the inject issued first, " + at);
        }
    }
    std::cout << "backend-rocm: a held inject and a Q4_K mix are one llmx_hc_join_q4_k launch at int8, a Q8_0 mix with inject gates one llmx_hc_join_q8, and the chain at f16, with the bits of the inject issued first\n";
}

// The hyper-connection mix's launches (llmx_hc_mix and its column builds) against the chain of ops they replace (Backend::hyper_mix's own steps), bit for bit, over 1 to 16 generated rows (backend-rocm, `twins`).
// Each column of a launch of several is also the one-column launch's, so verify rows mix as decode rows; with `other`, another device's backend is made current before each fused call, as a layer split's earlier stage leaves it.
void hyper_mix_bits(Backend& g, Backend* other = nullptr) {
    struct Shape {
        size_t streams, dim, low;
        bool inject;
        uint32_t type = quant::GGML_TYPE_Q8_0;
        Dtype dt = Dtype::int8;
    };
    // Widths of a multiple of 1280 mix under the entry rule (hc_entry_rows), so the widest shapes here sit just beside it, and Q4_K rows take the same launches with the row kernels' bits (k_rows at the row's cluster).
    // A Q8_0 column that hc_q8_fits takes is one llmx_hc_mix_q8 launch and 2 to 128 such columns one llmx_hc_mix_q8c launch; Q8_0 rows of an odd block count run the chain, whose rows take the quarter order (docs/src/backends-gpu.md).
    const Shape shapes[] = {{4, 2304, 320, true}, {4, 2304, 320, false}, {2, 512, 64, true}, {2, 256, 64, true}, {4, 2048, 256, true}, {4, 512, 64, true}, {4, 2048, 256, false},
                            {4, 576, 64, true}, {4, 2048, 288, true}, {4, 384, 32, true}, {3, 352, 64, true}, {4, 2048, 256, true, quant::GGML_TYPE_Q4_K}, {4, 2048, 256, false, quant::GGML_TYPE_Q4_K}, {2, 512, 256, true, quant::GGML_TYPE_Q4_K},
                            {4, 2048, 256, true, quant::GGML_TYPE_Q4_K, Dtype::f16}, {4, 2048, 256, false, quant::GGML_TYPE_Q4_K, Dtype::f16},
                            {2, 512, 256, true, quant::GGML_TYPE_Q4_K, Dtype::f16}};
    // The fused mix runs on a 64-lane wave at int8 alone (hyper_mix's fit); other waves and the f16 class run the chain, which those calls must then launch.
    const bool wave64 = rocm_device(used[other ? 1 : 0]).caps.subgroup_size == 64;
    for (const Shape& sh : shapes)
        for (size_t rows : {1, 2, 3, 4, 5, 7, 8, 9, 13, 14, 15, 16, 17, 24, 31, 32, 33, 64, 128, 129}) {
            const size_t width = sh.streams * sh.dim, nout = 64;
            const bool q8 = sh.type == quant::GGML_TYPE_Q8_0, fuses = wave64 && sh.dt == Dtype::int8 && (!q8 || (width / 32 % 2 == 0 && sh.low / 32 % 2 == 0));
            const std::vector<uint8_t> down = q8 ? q8_matrix(width, sh.low, 151) : typed_matrix(sh.type, width, sh.low, 151),
                                       up = q8 ? q8_matrix(sh.low, width, 152) : typed_matrix(sh.type, sh.low, width, 152), head = q8_matrix(sh.dim, nout, 153);
            const std::vector<float> x = row_classes::values(rows * width, 154), w = row_classes::values(width, 155), inj = row_classes::values(sh.streams * width, 156);
            auto db = g.adopt(down.data(), down.size()), ub = g.adopt(up.data(), up.size()), hb = g.adopt(head.data(), head.size());
            auto xb = g.adopt(x.data(), x.size() * 4), wb = g.adopt(w.data(), w.size() * 4), ib = g.adopt(inj.data(), inj.size() * 4);
            (void)ended_launches(g);   // the inputs' uploads
            const WeightView hv{quant::GGML_TYPE_Q8_0, {hb.get(), 0}};
            struct Slots {
                BufferPtr out, normed, low, gates, injg, y;
            };
            const auto slots = [&] {
                return Slots{g.alloc(rows * sh.dim * 4), g.alloc(rows * width * 4), g.alloc(rows * sh.low * 4), g.alloc(rows * width * 4), g.alloc(rows * sh.streams * 4),
                             g.alloc(rows * nout * 4)};
            };
            Slots s[3] = {slots(), slots(), slots()};
            const RowRun generated[1] = {{rows, 1}}, decode[1] = {{1, 1}};
            const auto mix = [&](Slots& o, size_t r) {
                return Backend::HyperMix{{wb.get(), 0}, {sh.type, {db.get(), 0}}, {sh.type, {ub.get(), 0}},
                                         sh.inject ? WeightView{quant::GGML_TYPE_F32, {ib.get(), 0}} : WeightView{}, {o.normed.get(), r * width}, {o.low.get(), r * sh.low},
                                         {o.gates.get(), r * width}, {o.injg.get(), r * sh.streams}};
            };
            // A product in the 8-bit class first, so the producers write their twins.
            g.matmul(hv, {xb.get(), 0}, {s[0].y.get(), 0}, sh.dim, nout, 1, {}, sh.dt);
            gpu_take_launches(g);
            g.Backend::hyper_mix({s[0].out.get(), 0}, {xb.get(), 0}, mix(s[0], 0), rows, sh.streams, sh.dim, sh.low, 1e-6f, {generated, 1}, sh.dt);
            g.matmul(hv, {s[0].out.get(), 0}, {s[0].y.get(), 0}, sh.dim, nout, rows, {generated, 1}, sh.dt);
            const size_t chain_fused = gpu_take_launches(g).count("llmx_hc_mix");
            if (other) (void)other->alloc(4);
            (void)g.take_kernel_paths();
            g.hyper_mix({s[1].out.get(), 0}, {xb.get(), 0}, mix(s[1], 0), rows, sh.streams, sh.dim, sh.low, 1e-6f, {generated, 1}, sh.dt);
            const auto fused = gpu_take_launches(g);
            const backend::KernelPaths fused_record = g.take_kernel_paths();
            const auto& fused_paths = fused_record.launches;
            const auto& fused_rules = fused_record.took;
            plan_twins::counted_ran(fused_rules, fused_paths, require, "a mix of " + std::to_string(rows) + " rows");
            g.matmul(hv, {s[1].out.get(), 0}, {s[1].y.get(), 0}, sh.dim, nout, rows, {generated, 1}, sh.dt);
            const backend::KernelPaths product_record = g.take_kernel_paths();
            plan_twins::counted_ran(product_record.took, product_record.launches, require, "the product of a mix's " + std::to_string(rows) + " rows");
            size_t twins = 0;
            for (const auto& [k, v] : gpu_take_launches(g))
                if (k.rfind("llmx_twin", 0) == 0) twins += v;
            // Each column alone, as a decode row.
            (void)g.take_kernel_paths();
            for (size_t r = 0; r < rows; ++r) g.hyper_mix({s[2].out.get(), r * sh.dim}, {xb.get(), r * width}, mix(s[2], r), 1, sh.streams, sh.dim, sh.low, 1e-6f, {decode, 1}, sh.dt);
            const auto alone = gpu_take_launches(g);
            const backend::KernelPaths alone_record = g.take_kernel_paths();
            const auto& alone_paths = alone_record.launches;
            const auto& alone_rules = alone_record.took;
            size_t launches = 0, wanted = 0, wide_chunks = 0, mid_chunks = 0;
            for (const auto& [k, v] : fused) launches += (k.rfind("llmx_hc_mix", 0) == 0 || k.rfind("llmx_hc_wide_", 0) == 0) ? v : 0;
            const bool q8_one = q8 && sh.streams == 4 && sh.inject && sh.dim <= 2048 && sh.low <= 256 && sh.dim / 32 <= (sh.low + 3) / 4 + 4;
            const size_t per = q8_one ? 128 : 8;
            for (size_t left = rows; left;) {
                const size_t n = std::min<size_t>(left, per);
                left -= n;
                if (q8_one && n >= 16) wanted += 3, ++wide_chunks;
                else {
                    ++wanted;
                    if (n > 1) ++mid_chunks;
                }
            }
            const std::string at = std::string(quant::storage_type(sh.type)->name) + (sh.dt == Dtype::f16 ? " f16 " : " ") + std::to_string(sh.streams) + "x" + std::to_string(sh.dim) + " low " + std::to_string(sh.low) + (sh.inject ? " with inject gates" : "") + ", " +
                                   std::to_string(rows) + " rows";
            require(chain_fused == 0, "the hyper mix's chain launches no llmx_hc_mix, " + at);
            // A type's builds: llmx_hc_mix and llmx_hc_mix8 for Q8_0, llmx_hc_mix_q8 / llmx_hc_mix_q8c / llmx_hc_wide_* where hc_q8_fits, the type's name after them for a K type.
            std::string suffix = q8 ? "" : "_" + std::string(quant::storage_type(sh.type)->name) + (sh.dt == Dtype::f16 ? "16" : "");
            for (char& ch : suffix) ch = (char)std::tolower((unsigned char)ch);
            const std::string one = q8_one ? "llmx_hc_mix_q8" : "llmx_hc_mix" + suffix, eight = q8_one ? "llmx_hc_mix_q8c" : "llmx_hc_mix8" + suffix;
            if (fuses && q8_one && rows > 1) require((fused.count(one) != 0) == (rows % per == 1), "a lone last column is llmx_hc_mix_q8 where its shape fits, " + at);
            const size_t mid = fused.count(eight) ? fused.at(eight) : 0;
            const size_t wp = fused.count("llmx_hc_wide_prep") ? fused.at("llmx_hc_wide_prep") : 0,
                         wd = fused.count("llmx_hc_wide_down") ? fused.at("llmx_hc_wide_down") : 0,
                         wu = fused.count("llmx_hc_wide_up_mix") ? fused.at("llmx_hc_wide_up_mix") : 0;
            if (!fuses) require(launches == 0 && std::none_of(alone.begin(), alone.end(), [](const auto& kv) { return kv.first.rfind("llmx_hc_mix", 0) == 0; }), "the hyper mix off a 64-lane wave, at f16 or on Q8_0 rows of an odd block count launches no llmx_hc_mix, " + at);
            if (fuses) require(launches == wanted && mid == mid_chunks && wp == wide_chunks && wd == wide_chunks && wu == wide_chunks && (rows > 1 || fused.count(one)), "the hyper mix is launches of " + std::to_string(per) + " columns at most of " + eight + " / llmx_hc_wide_* and " + one + " for one, " + at);
            for (const auto& [k, v] : fused) require(!fuses || k.rfind("llmx_hc_mix", 0) == 0 || k.rfind("llmx_hc_wide_", 0) == 0, "the fused hyper mix launches " + k + ", " + at);
            require(!fuses || (alone.size() == 1 && alone.count(one) && alone.at(one) == rows), "a column alone is one llmx_hc_mix launch, " + at);
            // The record names every launch of a hyper-connection row's kernel under the row that took the call (Backend::take_kernel_paths): hyper_mix:0 to 6 and hyper_join:0 and 1.
            // A mix the family takes records none, though it may launch a row's kernel, and a chain's products record their own rows, which other checks hold.
            const auto recorded = [&](const std::map<std::string, size_t>& ran, const std::map<std::string, size_t>& rules) {
                std::map<std::string, size_t> want;
                for (const auto& [id, k] : {std::pair<const char*, const char*>{"hyper_mix:0", "llmx_hc_wide_prep"}, {"hyper_mix:0", "llmx_hc_wide_down"},
                                            {"hyper_mix:0", "llmx_hc_wide_up_mix"}, {"hyper_mix:1", "llmx_hc_mix_q8c"}, {"hyper_mix:2", "llmx_hc_mix_q8"}, {"hyper_mix:3", "llmx_hc_mix"},
                                            {"hyper_mix:4", "llmx_hc_mix8"}, {"hyper_mix:5", "llmx_hc_mix_q4_k"}, {"hyper_mix:6", "llmx_hc_mix8_q4_k"}, {"hyper_join:0", "llmx_hc_join_q8"},
                                            {"hyper_join:1", "llmx_hc_join_q4_k"}})
                    if (rules.count(id) && ran.count(k)) want[std::string(id) + " " + k] = ran.at(k);
                return want;
            };
            const auto mixes = [](const std::map<std::string, size_t>& paths) {
                std::map<std::string, size_t> m;
                for (const auto& [k, v] : paths)
                    if (k.rfind("hyper_", 0) == 0) m[k] = v;
                return m;
            };
            const auto named = [](const std::map<std::string, size_t>& paths) {
                std::string got;
                for (const auto& [k, v] : paths) got += " " + k + " x" + std::to_string(v);
                return got.empty() ? std::string(" none") : got;
            };
            require(mixes(fused_paths) == recorded(fused, fused_rules), "the fused mix's launches record the row that took it, " + at + ", got" + named(fused_paths) + ", rules" + named(fused_rules));
            require(mixes(alone_paths) == recorded(alone, alone_rules), "a column alone's launch records the row that took it, " + at + ", got" + named(alone_paths) + ", rules" + named(alone_rules));
            require(!fuses || twins == 0, "a product of the fused mix's output reads its kept twin, " + at);
            for (int k = 1; k < 3; ++k) {
                const std::string of = (k == 1 ? "the fused mix's " : "a column alone's ") + std::string("%s are the chain's, ") + at;
                const auto says = [&](const char* what) {
                    std::string m = of;
                    m.replace(m.find("%s"), 2, what);
                    return m;
                };
                require(same(read(g, *s[0].out, rows * sh.dim), read(g, *s[k].out, rows * sh.dim)), says("outputs"));
                require(same(read(g, *s[0].normed, rows * width), read(g, *s[k].normed, rows * width)), says("normed streams"));
                require(same(read(g, *s[0].low, rows * sh.low), read(g, *s[k].low, rows * sh.low)), says("low rows"));
                require(same(read(g, *s[0].gates, rows * width), read(g, *s[k].gates, rows * width)), says("gates"));
                if (sh.inject) require(same(read(g, *s[0].injg, rows * sh.streams), read(g, *s[k].injg, rows * sh.streams)), says("inject gates"));
            }
            require(same(read(g, *s[0].y, rows * nout), read(g, *s[1].y, rows * nout)), "a product of the fused mix's output and twin is the chain's, " + at);
            if (!sh.inject) continue;
            // Generated rows' inject before the mix, which one llmx_hc_mix_q8c launch takes where the width joins, with the bits of llmx_inject_streams before the chain.
            const std::vector<float> blk = row_classes::values(rows * sh.dim, 157), gin = row_classes::values(rows * sh.streams, 158);
            auto bb = g.adopt(blk.data(), blk.size() * 4), gb = g.adopt(gin.data(), gin.size() * 4);
            BufferPtr xs[2] = {g.adopt(x.data(), x.size() * 4), g.adopt(x.data(), x.size() * 4)};
            Slots j[2] = {slots(), slots()};
            g.inject_streams({xs[0].get(), 0}, {bb.get(), 0}, {gb.get(), 0}, rows, sh.streams, sh.dim);
            g.Backend::hyper_mix({j[0].out.get(), 0}, {xs[0].get(), 0}, mix(j[0], 0), rows, sh.streams, sh.dim, sh.low, 1e-6f, {generated, 1}, sh.dt);
            gpu_take_launches(g);
            g.inject_streams({xs[1].get(), 0}, {bb.get(), 0}, {gb.get(), 0}, rows, sh.streams, sh.dim);
            g.hyper_mix({j[1].out.get(), 0}, {xs[1].get(), 0}, mix(j[1], 0), rows, sh.streams, sh.dim, sh.low, 1e-6f, {generated, 1}, sh.dt);
            const auto folded = gpu_take_launches(g);
            // One row's inject joins llmx_hc_join_q8 at the same widths, and llmx_hc_join_q4_k on 4 Q4_K streams of whole blocks of 256 up to 2048.
            const bool q4_join = fuses && sh.type == quant::GGML_TYPE_Q4_K && sh.streams == 4 && sh.dim <= 2048 && rows == 1;
            const bool folds = (fuses && q8_one && rows <= per && sh.dim % 256 == 0) || (q4_join && sh.dim % 256 == 0);
            const std::string fold_k = (q8_one && rows >= 16) ? "llmx_hc_wide_prep" : eight;
            require((folded.count("llmx_inject_streams") + folded.count("llmx_inject_streams_four")) == (folds ? 0u : 1u) && (!folds || rows == 1 || folded.count(fold_k) == 1), "the inject before " + std::to_string(rows) + " joining columns folds into the mix, " + at);
            require(same(read(g, *xs[0], rows * width), read(g, *xs[1], rows * width)), "the injected streams are llmx_inject_streams', " + at);
            require(same(read(g, *j[0].out, rows * sh.dim), read(g, *j[1].out, rows * sh.dim)), "the mix after an inject has the chain's outputs, " + at);
            require(same(read(g, *j[0].normed, rows * width), read(g, *j[1].normed, rows * width)), "the mix after an inject has the chain's normed streams, " + at);
            require(same(read(g, *j[0].low, rows * sh.low), read(g, *j[1].low, rows * sh.low)), "the mix after an inject has the chain's low rows, " + at);
            require(same(read(g, *j[0].gates, rows * width), read(g, *j[1].gates, rows * width)), "the mix after an inject has the chain's gates, " + at);
            require(same(read(g, *j[0].injg, rows * sh.streams), read(g, *j[1].injg, rows * sh.streams)), "the mix after an inject has the chain's inject gates, " + at);
        }
}

// Attention times at heads 128 and 256 wide over an f16 cache, generated rows after a history and prompts on the tile; checks nothing.
void attention_rates(Backend& g) {
    struct Case { int n_head, n_head_kv, head_dim; size_t hist, rows, extent; };
    std::cout << "backend-rocm: attention rates; heads, KV heads, width, history, rows, extent: us a call, kernels\n";
    for (const Case cs : {Case{16, 2, 128, 4096, 1, 1}, Case{16, 2, 128, 4096, 16, 1}, Case{16, 2, 128, 16000, 1, 1}, Case{16, 2, 128, 0, 512, 512}, Case{16, 2, 128, 4096, 512, 512},
                          Case{16, 8, 128, 0, 512, 512}, Case{16, 8, 128, 16384, 512, 512}, Case{16, 16, 128, 16384, 512, 512}, Case{24, 2, 256, 16384, 1, 1},
                          Case{24, 2, 256, 16384, 4, 1}, Case{24, 2, 256, 16384, 16, 16}, Case{24, 2, 256, 16384, 64, 64}, Case{24, 2, 256, 16384, 512, 512},
                          Case{24, 4, 256, 0, 512, 512}, Case{24, 4, 256, 16384, 512, 512}, Case{24, 8, 256, 16384, 512, 512}}) {
        const int n_head = cs.n_head, n_head_kv = cs.n_head_kv, head_dim = cs.head_dim;
        const size_t qw = (size_t)n_head * head_dim, kvw = (size_t)n_head_kv * head_dim;
        const size_t all = cs.hist + cs.rows;
        const std::vector<float> keys = row_classes::values(all * kvw, 81), vals = row_classes::values(all * kvw, 82), q = row_classes::values(cs.rows * qw, 83, 4.0f);
        auto kb = g.adopt(keys.data(), keys.size() * 4), vb = g.adopt(vals.data(), vals.size() * 4), qb = g.adopt(q.data(), q.size() * 4);
        auto ob = g.alloc(cs.rows * qw * 4);
        auto st = g.kv_alloc(1, n_head_kv, head_dim, 16896, KVType::f16, KVType::f16);
        infer::BlockPool pool;
        pool.configure(st->max_blocks());
        infer::KVSequence s(&pool, g.kv_layout().block_tokens);
        s.prepare(all);
        KVView v = s.view(st.get());
        g.kv_write(0, &v, 1, {kb.get(), 0}, {vb.get(), 0});
        v.length = cs.hist;
        v.nq = cs.rows;
        v.extent = cs.extent;
        const auto call = [&] { g.attention({qb.get(), 0}, 0, &v, 1, {ob.get(), 0}, n_head, n_head_kv, head_dim); };
        for (int i = 0; i < 3; ++i) call();
        g.sync();
        gpu_take_launches(g);
        const int iters = 20;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) call();
        g.sync();
        const double us = 1e6 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / iters;
        std::string ran;
        for (const auto& [k, n] : gpu_take_launches(g)) ran += (ran.empty() ? "" : "+") + k;
        std::printf("backend-rocm: attention rate %d, %d, %d, %zu, %zu, %zu: %.1f us, %s\n", n_head, n_head_kv, head_dim, cs.hist, cs.rows, cs.extent, us, ran.c_str());
        s.abort();
    }
    // A serving round of Qwen3-0.6B's shape: 15 decode rows of 576 positions, alone, then beside a 512-token prompt, then the prompt alone.
    {
        const int n_head = 16, n_head_kv = 8, head_dim = 128;
        const size_t qw = (size_t)n_head * head_dim, kvw = (size_t)n_head_kv * head_dim, decode = 15, hist = 576, prompt = 512;
        auto st = g.kv_alloc(1, n_head_kv, head_dim, 16896, KVType::f16, KVType::f16);
        infer::BlockPool pool;
        pool.configure(st->max_blocks());
        std::vector<std::unique_ptr<infer::KVSequence>> seqs;
        std::vector<KVView> views;
        for (size_t i = 0; i <= decode; ++i) {
            const size_t all = i < decode ? hist : prompt;
            seqs.push_back(std::make_unique<infer::KVSequence>(&pool, g.kv_layout().block_tokens));
            seqs.back()->prepare(all);
            const std::vector<float> keys = row_classes::values(all * kvw, 81 + i), vals = row_classes::values(all * kvw, 182 + i);
            auto kb = g.adopt(keys.data(), keys.size() * 4), vb = g.adopt(vals.data(), vals.size() * 4);
            KVView v = seqs.back()->view(st.get());
            g.kv_write(0, &v, 1, {kb.get(), 0}, {vb.get(), 0});
            g.sync();
            if (i < decode) v.length = hist - 1, v.nq = 1;
            else v.length = 0, v.nq = prompt, v.extent = prompt;
            views.push_back(v);
        }
        const std::vector<float> q = row_classes::values((decode + prompt) * qw, 83, 4.0f);
        auto qb = g.adopt(q.data(), q.size() * 4), ob = g.alloc(q.size() * 4);
        for (const auto& [name, first, count] : {std::tuple<const char*, size_t, size_t>{"decode", 0, decode}, {"mixed", 0, decode + 1}, {"prompt", decode, 1}}) {
            const auto call = [&] { g.attention({qb.get(), 0}, 0, views.data() + first, count, {ob.get(), 0}, n_head, n_head_kv, head_dim); };
            for (int i = 0; i < 3; ++i) call();
            g.sync();
            gpu_take_launches(g);
            const int iters = 20;
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) call();
            g.sync();
            const double us = 1e6 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / iters;
            std::string ran;
            for (const auto& [k, n] : gpu_take_launches(g)) ran += (ran.empty() ? "" : "+") + k;
            std::printf("backend-rocm: attention round %s, %zu decode rows of %zu beside a %zu-token prompt: %.1f us, %s\n", name, decode, hist, prompt, us, ran.c_str());
        }
        for (auto& s : seqs) s->abort();
    }
    std::fflush(stdout);
}

// argmax_rows over Flash-Next's 248320 logits at 1 and 16 rows, at each slice the profile may take: printed, not checked.
void argmax_rates(Backend& g) {
    const size_t n = 248320;
    const size_t keep = gpu_profile(g).argmax_slice;
    for (const size_t rows : {size_t(1), size_t(16)}) {
        const std::vector<float> logits = row_classes::values(rows * n, 91, 8.0f);
        auto lb = g.adopt(logits.data(), logits.size() * 4), ib = g.alloc(rows * 4);
        for (const size_t slice : {size_t(1024), size_t(4096), size_t(16384), size_t(65536), n}) {
            gpu_profile(g).argmax_slice = slice;
            const auto call = [&] { g.argmax_rows({ib.get(), 0}, {lb.get(), 0}, rows, n); };
            for (int i = 0; i < 3; ++i) call();
            g.sync();
            const int iters = 50;
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) call();
            g.sync();
            const double us = 1e6 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / iters;
            std::printf("backend-rocm: argmax rate %zu rows of %zu, slice %zu: %.1f us\n", rows, n, slice, us);
        }
    }
    gpu_profile(g).argmax_slice = keep;
    std::fflush(stdout);
}

// The per-row attention's bits on gfx906 after 100 and 3000 tokens, one split and several, pinned so a build that sums in another order fails here (docs/STATUS-2026-11.md, ROCm block-major twin).
void vec_bits(Backend& g) {
    const int n_head = 8, n_head_kv = 2, head_dim = 128;
    const size_t qw = (size_t)n_head * head_dim, kvw = (size_t)n_head_kv * head_dim, rows = 3;
    const bool pinned = g.identity().find(" gfx906") != std::string::npos;
    struct Case { size_t hist; uint64_t want; };
    for (const Case cs : {Case{100, 0x6dd90927b3b484a2ull}, Case{3000, 0x2abdc799a2845129ull}}) {
        const size_t all = cs.hist + rows;
        const std::vector<float> keys = row_classes::values(all * kvw, 71), vals = row_classes::values(all * kvw, 72), q = row_classes::values(rows * qw, 73, 4.0f);
        auto kb = g.adopt(keys.data(), keys.size() * 4), vb = g.adopt(vals.data(), vals.size() * 4), qb = g.adopt(q.data(), q.size() * 4);
        auto ob = g.alloc(rows * qw * 4);
        auto st = g.kv_alloc(1, n_head_kv, head_dim, 3200, KVType::f16, KVType::f16);
        infer::BlockPool pool;
        pool.configure(st->max_blocks());
        infer::KVSequence s(&pool, g.kv_layout().block_tokens);
        s.prepare(all);
        KVView v = s.view(st.get());
        g.kv_write(0, &v, 1, {kb.get(), 0}, {vb.get(), 0});
        v.length = cs.hist;
        v.nq = rows;
        v.extent = 1;
        g.attention({qb.get(), 0}, 0, &v, 1, {ob.get(), 0}, n_head, n_head_kv, head_dim);
        const std::vector<float> out = read(g, *ob, rows * qw);
        uint64_t h = 1469598103934665603ull;
        for (float x : out) {
            uint32_t u;
            std::memcpy(&u, &x, 4);
            for (int k = 0; k < 4; ++k) h = (h ^ ((u >> (8 * k)) & 0xff)) * 1099511628211ull;
        }
        std::cout << "per-row attention after " << cs.hist << " tokens: bits 0x" << std::hex << h << std::dec << (pinned ? "" : " (not pinned on this device)") << "\n";
        if (pinned) require(h == cs.want, "the per-row attention after " + std::to_string(cs.hist) + " tokens gives its pinned bits on gfx906");
        s.abort();
    }
}

// The per-row attention's splits are priced for the rows that kernel takes, those of views short of the prompt tile, not for every row of a pass (docs/src/backends-gpu.md, Scratch).
// More such rows run in turns through the buffer reserve_scratch made, each row with the bits it has alone, and the device's memory does not grow.
void attention_rows_held(const std::function<BackendPtr()>& make, const std::function<size_t()>& device_used) {
    BackendPtr own = make();
    Backend& g = *own;
    const DeviceProfile& p = gpu_profile(g);
    const int n_head = 8, n_head_kv = 2, head_dim = 256;
    const size_t qw = (size_t)n_head * head_dim, kvw = (size_t)n_head_kv * head_dim, short_rows = p.attention_tile_rows - 1, views_n = 12, hist = 2048, all = hist + short_rows;
    const size_t rows = views_n * short_rows, splits = std::min(p.attention_split_max_wide, (all + p.attention_split_chunk - 1) / p.attention_split_chunk);
    const auto parts = [&](size_t r, size_t s) { return r * n_head * s * (head_dim + 2) * sizeof(float); };
    backend::PassWidths w;
    w.rows = rows, w.heads = n_head, w.head_dim = head_dim, w.context = all;
    const size_t none = g.scratch_bytes(w);
    w.dense_attention = true;
    // One short view's splits and the fused decode attention's one row, and no chunk-kernel parts, which 256-wide heads never launch.
    const size_t decode = parts(1, p.attention_split_max_wide);
    require(g.scratch_bytes(w) - none == g.allocation_bytes(std::max(decode, parts(short_rows, splits))), "the per-row attention's splits are priced for one view short of the tile");
    w.reply_rows = 64;
    require(g.scratch_bytes(w) - none == g.allocation_bytes(std::max(decode, parts(64 + short_rows, splits))), "a server pass's replies are priced beside one short view");
    w.reply_rows = 0;
    g.reserve_scratch(w);
    auto st = g.kv_alloc(1, n_head_kv, head_dim, views_n * (all + 64), KVType::f16, KVType::f16);
    infer::BlockPool pool;
    pool.configure(st->max_blocks());
    std::vector<std::unique_ptr<infer::KVSequence>> seqs;
    std::vector<KVView> views;
    for (size_t i = 0; i < views_n; ++i) {
        seqs.push_back(std::make_unique<infer::KVSequence>(&pool, g.kv_layout().block_tokens));
        seqs.back()->prepare(all);
        const std::vector<float> keys = row_classes::values(all * kvw, 301 + i), vals = row_classes::values(all * kvw, 401 + i);
        auto kb = g.adopt(keys.data(), keys.size() * 4), vb = g.adopt(vals.data(), vals.size() * 4);
        KVView v = seqs.back()->view(st.get());
        g.kv_write(0, &v, 1, {kb.get(), 0}, {vb.get(), 0});
        g.sync();
        v.length = hist, v.nq = short_rows, v.extent = short_rows;
        views.push_back(v);
    }
    const std::vector<float> q = row_classes::values(rows * qw, 302, 4.0f);
    auto qb = g.adopt(q.data(), q.size() * 4), alone = g.alloc(q.size() * 4), together = g.alloc(q.size() * 4);
    for (size_t i = 0; i < views_n; ++i) g.attention({qb.get(), i * short_rows * qw}, 0, &views[i], 1, {alone.get(), i * short_rows * qw}, n_head, n_head_kv, head_dim);
    g.sync();
    gpu_take_launches(g);
    const size_t before = device_used();
    g.attention({qb.get(), 0}, 0, views.data(), views.size(), {together.get(), 0}, n_head, n_head_kv, head_dim);
    g.sync();
    const size_t after = device_used();
    const auto ran = gpu_take_launches(g);
    const auto count = [&](const char* k) { return ran.count(k) ? ran.at(k) : size_t(0); };
    const size_t turns = count("llmx_attention_vec256") + count("llmx_attention_vec256_major");
    const std::vector<float> a = read(g, *alone, q.size()), b = read(g, *together, q.size());
    require(turns > 1, "short views past the priced rows take the per-row attention in turns");
    require(after <= before + parts(rows, splits) / 4, "short views past the priced rows grow no device memory");
    require(std::memcmp(a.data(), b.data(), a.size() * 4) == 0, "short views in turns give each row's bits alone");
    std::cout << "backend-rocm: " << rows << " rows of " << views_n << " short views at " << splits << " splits: " << turns << " turns, " << (after > before ? after - before : 0) << " bytes grown\n";
    for (auto& s : seqs) s->abort();
}

// Refuses device allocations of `turns_refuse_from` bytes or more, on HIP device `turns_refuse_on` alone where that is not negative, and counts them.
std::atomic<size_t> turns_refuse_from{SIZE_MAX}, turns_refused{0};
std::atomic<int> turns_refuse_on{-1};
decltype(HipFn::hipMalloc) turns_malloc = nullptr;
hipError_t malloc_refused_from(void** p, size_t bytes) {
    int device = -1;
    (void)hip().hipGetDevice(&device);
    if (bytes >= turns_refuse_from && (turns_refuse_on < 0 || turns_refuse_on == device)) return ++turns_refused, hipErrorOutOfMemory;
    return turns_malloc(p, bytes);
}
struct TurnsRefusal {
    TurnsRefusal() { turns_malloc = std::exchange(hip().hipMalloc, malloc_refused_from); }
    ~TurnsRefusal() {
        turns_refuse_from = SIZE_MAX, turns_refuse_on = -1;
        hip().hipMalloc = turns_malloc;
    }
};

// A product of joined 32-row prompts behind one reply row, whose split tile call keeps its parts in a device buffer.
struct TurnsCase {
    uint32_t type;
    backend::Dtype dtype;
    size_t nout;
    const char* name;
};
// Every tile of HIP's modules takes 64 rows a workgroup, Q4_K's too: the 128-row build is CUDA's alone (GPU_IMMA8), and gpu-core holds its turns.
const TurnsCase kTurnsCases[] = {{quant::GGML_TYPE_Q8_0, backend::Dtype::int8, 2048, "Q8_0 at int8"},
                                 {quant::GGML_TYPE_Q8_0, backend::Dtype::f16, 2048, "Q8_0 at f16"},
                                 {quant::GGML_TYPE_F32, backend::Dtype::f16, 2048, "F32 on the wide tile"},
                                 {quant::GGML_TYPE_Q4_K, backend::Dtype::int8, 8192, "Q4_K at int8"}};
constexpr size_t kTurnsIn = 4096, kTurnsPrompts = 800, kTurnsRows = kTurnsPrompts + 1;
// The bytes from which a buffer is refused: what the whole call keeps at two parts, the fewest of a split, so a device of any number of compute units meets the refusal.
// A turn of 64 rows stays below it at the most parts the profile gives.
size_t turns_refused_bytes(const TurnsCase& c) { return 2 * kTurnsPrompts * c.nout * sizeof(float); }
static_assert(kTurnsIn / 32 / backend::DeviceProfile{}.tile_split_min_blocks * 64 < 2 * kTurnsPrompts, "a turn of 64 rows is never refused");
std::vector<float> turns_weights(const TurnsCase& c, uint32_t seed) {
    std::vector<float> v = row_classes::values(quant::row_bytes(c.type, kTurnsIn, c.nout) / 4, seed);
    uint8_t* b = (uint8_t*)v.data();
    // Any byte is a code; a block's half scales are kept small and finite.
    if (c.type == quant::GGML_TYPE_Q8_0)
        for (size_t i = 0; i < kTurnsIn / 32 * c.nout; ++i) b[i * 34] = uint8_t(i * 37), b[i * 34 + 1] = uint8_t(0x10 + i % 8);
    if (c.type == quant::GGML_TYPE_Q4_K)
        for (size_t i = 0; i < kTurnsIn / 256 * c.nout; ++i)
            for (size_t s = 0; s < 2; ++s) b[i * 144 + 2 * s] = uint8_t(i * 37 + s), b[i * 144 + 2 * s + 1] = uint8_t(0x10 + i % 8);
    return v;
}
void turns_product(Backend& g, const TurnsCase& c, const BufferPtr& w, const BufferPtr& x, Slice y, size_t prompts) {
    std::vector<backend::RowRun> runs = {{1, 1}};
    for (size_t end = 32; end <= prompts; end += 32) runs.push_back({end + 1, 32});
    backend::WeightView v{c.type, {w.get(), 0}};
    v.wide = c.type == quant::GGML_TYPE_F32;
    g.matmul(v, {x.get(), 0}, y, kTurnsIn, c.nout, prompts + 1, {runs.data(), runs.size()}, c.dtype);
}
size_t turns_taken(std::map<std::string, size_t>& ran) {
    const size_t n = ran.count("llmx_tile_reduce") ? ran.at("llmx_tile_reduce") : 0;
    ran.erase("llmx_tile_reduce");
    return n;
}
std::string turns_kernels(const std::map<std::string, size_t>& ran) {
    std::string s;
    for (const auto& [k, n] : ran)
        if (k.find("tile") != std::string::npos) s += k + " ";
    return s;
}

// A split tile call whose larger parts buffer the device refuses runs in turns through the one it has, in turns of several sizes, with the bits and the kernel of the whole call (issue 3701).
void split_turns_same(int index) {
    const TurnsRefusal hook;
    for (const TurnsCase& c : kTurnsCases) {
        const std::vector<float> values = turns_weights(c, 511), xs = row_classes::values(kTurnsRows * kTurnsIn, 512, 4.0f);
        std::vector<float> want;
        std::string kernels;
        // The rows the kept buffer holds: SIZE_MAX refuses nothing, 0 keeps no buffer before the refusal.
        for (const size_t kept : {size_t(SIZE_MAX), size_t(0), size_t(64), size_t(128), size_t(320)}) {
            const std::string at = std::string("split turns, ") + c.name + (kept == SIZE_MAX ? ", whole: " : ", " + std::to_string(kept) + " rows kept: ");
            BackendPtr own = make_rocm_backend(index);
            Backend& g = *own;
            BufferPtr w = g.adopt(values.data(), values.size() * 4), x = g.adopt(xs.data(), xs.size() * 4), y = g.alloc(kTurnsRows * c.nout * 4);
            if (kept && kept != SIZE_MAX) turns_product(g, c, w, x, {y.get(), 0}, kept);
            g.sync();
            (void)gpu_take_launches(g);
            turns_refused = 0;
            if (kept != SIZE_MAX) turns_refuse_from = turns_refused_bytes(c);
            const std::string failed = [&]() -> std::string {
                try {
                    turns_product(g, c, w, x, {y.get(), 0}, kTurnsPrompts);
                    g.sync();
                } catch (const std::exception& e) {
                    return e.what();
                }
                return "";
            }();
            turns_refuse_from = SIZE_MAX;
            require(failed.empty(), at + "the call failed: " + failed);
            if (!failed.empty()) continue;
            std::map<std::string, size_t> ran = gpu_take_launches(g);
            const size_t turns = turns_taken(ran), least = 64, turn = kept == SIZE_MAX ? kTurnsPrompts : std::max(kept / least * least, least);
            const std::string took = turns_kernels(ran);
            const std::vector<float> got = read(g, *y, kTurnsRows * c.nout);
            require(turns == (kTurnsPrompts + turn - 1) / turn, at + std::to_string(turns) + " turns, " + std::to_string((kTurnsPrompts + turn - 1) / turn) + " expected, by " + took);
            require((turns_refused > 0) == (kept != SIZE_MAX), at + std::to_string(turns_refused.load()) + " allocations refused");
            if (kept == SIZE_MAX) {
                want = got, kernels = took;
                continue;
            }
            require(took == kernels, at + "the turns launch " + took + "and the whole call " + kernels);
            require(want.size() == got.size() && std::memcmp(want.data(), got.data(), got.size() * 4) == 0, at + "the turns do not give the whole call's bits");
            std::cout << "backend-rocm: " << at << kTurnsPrompts << " rows in " << turns << " turns with the whole call's bits\n";
        }
    }
}

// Two members of a tensor group form a product into their partials and sum it: with the larger buffer refused on member 1 alone, whose call then runs in turns while member 0's is whole, both hold the sums of the round without a refusal.
void split_turns_group() {
    if (groups_refused("split_turns_group")) return;
    std::vector<BackendPtr> all = rocm_devices(2);
    if (all.size() < 2) {
        std::cout << "backend-rocm: split turns of a group skipped, one device\n";
        return;
    }
    const TurnsCase& c = kTurnsCases[0];
    const std::vector<float> xs = row_classes::values(kTurnsRows * kTurnsIn, 513, 4.0f);
    const TurnsRefusal hook;
    std::vector<std::vector<float>> want;
    for (const bool refuse : {false, true}) {
        // Fresh members, so that neither keeps a buffer from the round before.
        all.clear();
        all = rocm_devices(2);
        std::vector<Backend*> d = raw(all, 2);
        std::unique_ptr<Collective> sum = d[0]->join(d, kTurnsRows, c.nout, true);
        require(sum != nullptr, "split turns of a group: the two devices joined no collective");
        if (!sum) return;
        std::vector<BufferPtr> w, x;
        for (size_t m = 0; m < 2; ++m) {
            const std::vector<float> values = turns_weights(c, uint32_t(520 + m));
            w.push_back(d[m]->adopt(values.data(), values.size() * 4)), x.push_back(d[m]->adopt(xs.data(), xs.size() * 4));
            d[m]->sync();
            (void)gpu_take_launches(*d[m]);
        }
        turns_refuse_on = 1;
        if (refuse) turns_refuse_from = turns_refused_bytes(c);
        bool threw = false;
        try {
            for (size_t m = 0; m < 2; ++m) turns_product(*d[m], c, w[m], x[m], sum->partial(m), kTurnsPrompts);
            sum->sum_in_place(kTurnsRows, c.nout);
            for (Backend* b : d) b->wait(b->submit());
        } catch (const std::exception& e) {
            threw = true;
            require(false, std::string("split turns of a group: ") + (refuse ? "with member 1 refused: " : "whole: ") + e.what());
        }
        turns_refuse_from = SIZE_MAX;
        if (threw) return;
        size_t turns[2];
        std::vector<std::vector<float>> got;
        for (size_t m = 0; m < 2; ++m) {
            std::map<std::string, size_t> ran = gpu_take_launches(*d[m]);
            turns[m] = turns_taken(ran);
            got.push_back(read(*d[m], *sum->partial(m).buffer, kTurnsRows * c.nout, sum->partial(m).offset));
        }
        require(turns[0] == 1 && (refuse ? turns[1] > 1 : turns[1] == 1), "split turns of a group: " + std::to_string(turns[0]) + " and " + std::to_string(turns[1]) + " turns");
        require(std::memcmp(got[0].data(), got[1].data(), got[0].size() * 4) == 0, "split turns of a group: the members hold different sums");
        if (!refuse) want = got;
        else {
            require(std::memcmp(want[0].data(), got[0].data(), got[0].size() * 4) == 0, "split turns of a group: one member in turns changes the sums");
            std::cout << "backend-rocm: a group with member 1 in " << turns[1] << " turns and member 0 whole gives the sums of the round without a refusal\n";
        }
    }
}

// The scratch a fit prices holds every pass of its widths (Backend::reserve_scratch, docs/src/backends-gpu.md, Scratch), on a synthetic Qwen3 and on a GGUF `file` when given.
// HIP's free memory, polled through a server's passes, falls below its reading by no more than the device keeps; a model whose scratch was made for one row must show the growth.
void scratch_reserved(const std::string& file, int index) {
    const auto used = [index] {
        static thread_local bool set = false;
        if (!set) set = hip().hipSetDevice(index) == hipSuccess;
        size_t f = 0, t = 0;
        return hip().hipMemGetInfo(&f, &t) == hipSuccess ? t - f : 0;
    };
    const auto make = [index] { return make_rocm_backend(index); };
    const std::string name = "rocm:" + std::to_string(index);
    const gguf::GGUFModel qwen3 = infer::synthetic_model({2, 1024, 1024, 8, 2, 128, 8192, 20261111u});
    const std::string why = scratch_growth::failure(infer::gguf_weights(qwen3), make, name, used, true);
    require(why.empty(), "Qwen3: " + why);
    attention_rows_held(make, used);
    if (file.empty()) return;
    gguf::GGUFModel m = gguf::read_gguf(file);
    gguf::map_payload(m);
    const std::string file_why = scratch_growth::failure(infer::gguf_weights(m), make, name, used, false);
    require(file_why.empty(), file + ": " + file_why);
}

// Whether the device's f16 cache takes the 256-wide prompt tile that stages halves, which is built in 64-lane waves alone, on gfx12 in the 64-lane module (kernels/wave64.gpu, llmx_attention_tile256_h); every target builds the 128-wide one.
bool tile256_stages_halves(Backend& g) { return g.identity().find(" gfx9") != std::string::npos || g.identity().find(" gfx12") != std::string::npos; }

// The 256-wide tile an f16 cache takes for one prompt of `rows` rows: gfx906's assembly where the build has it, else the halves tile, on gfx12 its build of 32 rows a block where that makes hardly more blocks, else the f32 staging.
std::string tile256_halves(Backend& g, size_t rows = 40) {
    if (!tile256_stages_halves(g)) return "llmx_attention_tile256";
    const bool hand = set_built && g.identity().find(" gfx906") != std::string::npos;
    const bool mid = gpu_caps(g).subgroup_size == 32 && (rows + 31) / 32 * 10 <= (rows + 63) / 64 * 14;
    return hand ? "llmx_attention_tile256_gfx906" : mid ? "llmx_attention_tile256_h_mid" : "llmx_attention_tile256_h";
}

// Whether the device takes the matrix prompt tile under --numerics relaxed, by the row that names it: a gfx12 card whose profile sets attention_matrix (kernels/wave64.gpu, attention_mma_pass).
bool matrix_attention(Backend& g) {
    const gpu_plan::Row* row = row_at(gpu_plan::Op::attention_tile, 0);
    const bool has = gpu_profile(g).attention_matrix && g.identity().find(" gfx120") != std::string::npos;
    require(row && row->tier == gpu_plan::Tier::order && row->budget == gpu_plan::Budget::by_hand, "attention_tile:0 is of another order, measured by hand against HF");
    const auto live = [&] { const std::vector<std::string> rows = g.take_kernel_paths().live; return std::count(rows.begin(), rows.end(), "attention_tile:0"); };
    require(live() == 0, "attention_tile:0 is not live by default");
    g.relaxed_numerics(true);
    require(live() == (has ? 1 : 0), "attention_tile:0 is live under --numerics relaxed on a gfx12 card whose profile sets attention_matrix alone");
    g.relaxed_numerics(false);
    return has;
}

// Whether the device has the prompt tile's builds of fewer rows a block.
bool short_tiles(Backend& g) { return g.identity().find(" gfx12") != std::string::npos || g.identity().find(" gfx9") != std::string::npos; }

// The 128-wide f16 build a prompt call of `rows` rows and `heads` heads takes on the units the device reports.
std::string prompt_tile(Backend& g, size_t rows, int heads) {
    const bool few = short_tiles(g), wave32 = gpu_caps(g).subgroup_size == 32;
    const size_t units = std::max(1u, gpu_caps(g).compute_units), blocks = (rows + 15) / 16 * heads, of32 = (rows + 31) / 32 * heads, of64 = (rows + 63) / 64 * heads;
    if (few && (blocks <= units * (wave32 ? gpu_shape::kAttentionFew32 : gpu_shape::kAttentionFew64) || blocks * 10 <= of32 * gpu_shape::kAttentionFewShare)) return "llmx_attention_tile_h_few";
    return few && wave32 && (blocks <= units * gpu_shape::kAttentionMid32 || of32 * 10 <= of64 * gpu_shape::kAttentionMidShare) ? "llmx_attention_tile_h_mid" : "llmx_attention_tile_h";
}

// The prompt tile's checks at every 128-wide build a device has: on many units a call takes the build of 16 rows a block, on one unit a smaller build where it makes hardly more blocks.
void halves_tiles(Backend& g) {
    uint32_t& units = gpu_caps(g).compute_units;
    const uint32_t own = units;
    const bool few = short_tiles(g), wave32 = gpu_caps(g).subgroup_size == 32;
    const auto build = [&](size_t rows) { return prompt_tile(g, rows, 4); };
    for (const uint32_t u : {1024u, 1u}) {
        units = u;
        attention_tiles::check(g, gpu_take_launches, require, true, tile256_halves(g), build);
        for (const size_t rows : {size_t(40), size_t(72), size_t(104)}) attention_tiles::later_rows(g, gpu_take_launches, require, build(rows), 128, KVType::f16, rows), attention_tiles::seen_factors(g, gpu_take_launches, require, build(rows), 128, KVType::f16, rows), attention_tiles::held_zero_signs(g, gpu_take_launches, require, build(rows + 8), 128, KVType::f16, rows + 8);
    }
    attention_tiles::later_rows(g, gpu_take_launches, require, tile256_halves(g), 256), attention_tiles::seen_factors(g, gpu_take_launches, require, tile256_halves(g), 256), attention_tiles::held_zero_signs(g, gpu_take_launches, require, tile256_halves(g), 256);
    // 32 rows, the most one block of gfx12's smaller 256-wide build holds; on other devices the kernel above again.
    attention_tiles::later_rows(g, gpu_take_launches, require, tile256_halves(g, 32), 256, KVType::f16, 32), attention_tiles::seen_factors(g, gpu_take_launches, require, tile256_halves(g, 32), 256, KVType::f16, 32), attention_tiles::held_zero_signs(g, gpu_take_launches, require, tile256_halves(g, 32), 256, KVType::f16, 32);
    attention_tiles::later_rows(g, gpu_take_launches, require, "llmx_attention_tile", 128, KVType::f32), attention_tiles::seen_factors(g, gpu_take_launches, require, "llmx_attention_tile", 128, KVType::f32), attention_tiles::held_zero_signs(g, gpu_take_launches, require, "llmx_attention_tile", 128, KVType::f32);
    attention_tiles::later_rows(g, gpu_take_launches, require, "llmx_attention_tile256", 256, KVType::f32), attention_tiles::seen_factors(g, gpu_take_launches, require, "llmx_attention_tile256", 256, KVType::f32), attention_tiles::held_zero_signs(g, gpu_take_launches, require, "llmx_attention_tile256", 256, KVType::f32);
    // Where 12 blocks are the most the build of 16 rows takes, 4 heads leave it past 48 rows and on gfx12 the build of 32 rows past 96; every count from 33 to 98 has the bits of the same rows in a prompt of 98 on the full build.
    if (few) {
        const size_t hist = 300, most = 98, qw = 4 * 128, kvw = 2 * 128;
        const std::vector<float> q = row_classes::values(most * qw, 63, 4.0f), k = row_classes::values((hist + most) * kvw, 61), v = row_classes::values((hist + most) * kvw, 62);
        const auto first = [](const std::vector<float>& x, size_t n) { return std::vector<float>(x.begin(), x.begin() + n); };
        const std::vector<float> whole = attention_tiles::run(g, q, k, v, hist, most, 4, 2, 128, false);
        units = 12 / (wave32 ? gpu_shape::kAttentionFew32 : gpu_shape::kAttentionFew64);
        for (size_t rows = 33; rows <= most; ++rows) {
            gpu_take_launches(g);
            const std::vector<float> got = attention_tiles::run(g, first(q, rows * qw), first(k, (hist + rows) * kvw), first(v, (hist + rows) * kvw), hist, rows, 4, 2, 128, false);
            const std::string want = rows <= 48 ? "llmx_attention_tile_h_few" : wave32 && rows <= 96 ? "llmx_attention_tile_h_mid" : "llmx_attention_tile_h";
            require(gpu_take_launches(g).count(want) == 1, "a prompt of " + std::to_string(rows) + " rows of 4 heads on " + std::to_string(units) + " units takes " + want);
            require(std::memcmp(got.data(), whole.data(), got.size() * 4) == 0, "a prompt of " + std::to_string(rows) + " rows has the bits its rows have in one of 98 on the full build");
        }
    }
    units = own;
    std::printf("backend-rocm: %u compute units of %u-lane waves, %u bytes of shared memory each\n", own, gpu_caps(g).subgroup_size, gpu_caps(g).shared_bytes);
    if (matrix_attention(g)) {
        g.relaxed_numerics(true);
        for (const int dim : {128, 256}) {
            const std::string build = dim == 256 ? "llmx_attention_tile256_mma" : "llmx_attention_tile_mma";
            attention_tiles::later_rows(g, gpu_take_launches, require, build, dim), attention_tiles::seen_factors(g, gpu_take_launches, require, build, dim, KVType::f16, 40, true);
        }
        g.relaxed_numerics(false);
    }
}

// The matrix tiles of 128-wide heads, and on a device that has them of 256-wide ones, each beside the default tile of its width.
void matrix_tiles(Backend& g) {
    const bool matrix = matrix_attention(g);
    attention_tiles::check_matrix(g, gpu_take_launches, require, matrix, [&](size_t rows, int heads) { return prompt_tile(g, rows, heads); });
    if (matrix) attention_tiles::check_matrix(g, gpu_take_launches, require, true, [&](size_t rows, int) { return tile256_halves(g, rows); }, 256);
}

// Every row of the plan that keeps the generic path's bits, from the plan's own tables: each row live on the device runs with each kernel it launches, and no other row's kernels launch.
void plan_twin_rows(Backend& g) { plan_twins::check(g, {row_at, kernel_name, gpu_take_launches, gpu_caps(g), gpu_profile(g)}, require); }

// A stream on one compute unit, so a grid wider than the blocks one unit holds is never resident at once.
hipError_t one_unit_stream(hipStream_t* s, unsigned) {
    using MaskFn = hipError_t (*)(hipStream_t*, uint32_t, const uint32_t*);
    const uint32_t mask = 1u;
    return reinterpret_cast<MaskFn>(hip_symbol("hipExtStreamCreateWithCUMask"))(s, 1, &mask);
}

// The grid barrier deadline is armed only while another process has queues on the device: alone its guard holds no deadline, and it arms and disarms in stream order as the answer flips.
void barrier_arming() {
    BackendPtr t = make_rocm_backend(used[0]);
    Backend& g = *t;
    rocm_device_shared(g, false);
    require(rocm_grid_timeout(g) == 0, "barrier arming: a device no other process shares leaves the grid barriers without a deadline");
    rocm_device_shared(g, true);
    const uint64_t armed = rocm_grid_timeout(g);
    require(armed != 0, "barrier arming: a device another process shares gives the grid barriers a deadline");
    rocm_device_shared(g, false);
    require(rocm_grid_timeout(g) == 0, "barrier arming: the deadline goes when the device is no longer shared");
    rocm_device_shared(g, true);
    require(rocm_grid_timeout(g) == armed, "barrier arming: the same deadline returns when the device is shared again");
    std::cout << "backend-rocm: the grid barrier deadline is 0 on a device held alone and " << armed << " ticks while shared, armed and disarmed as sharing flips\n";
}

// One generated row's step between two sublayers at 4 streams of 5120, hc_expand, an F32 mixes product and hc_coeffs_collapse, is one llmx_hc_step launch on a 64-lane wave with the three launches' bits and kept twin.
// Everything else runs the three: other rows, shapes, orders or mixes, an expansion out of place, an operation in between, and a collapsed row over the expansion's input (docs/src/backends-gpu.md, The mHC step).
void hc_step_bits(Backend& g) {
    const bool wave64 = rocm_device(used[0]).caps.subgroup_size == 64;
    enum How { plain, after_expand, after_mixes, other_mixes, out_of_place, dest_source, expand_alone, over_input };
    struct Shape {
        size_t hc, dim, rows;
        How how = plain;
        Dtype dt = Dtype::int8;
    };
    const Shape shapes[] = {{4, 5120, 1}, {4, 5120, 1, plain, Dtype::f16}, {4, 5120, 1, plain, Dtype::f32}, {4, 5120, 2}, {4, 5120, 1, after_expand}, {4, 5120, 1, after_mixes},
                            {4, 5120, 1, other_mixes}, {4, 5120, 1, out_of_place}, {4, 5120, 1, dest_source}, {4, 5120, 1, expand_alone}, {4, 5120, 1, over_input}, {4, 2560, 1}, {2, 5120, 1}, {4, 5376, 1}};
    const auto same = [](const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * 4) == 0); };
    size_t cases = 0;
    for (const Shape& sh : shapes)
        for (uint32_t seed : {161u, 162u}) {
            const size_t width = sh.hc * sh.dim, mix = (sh.hc + 2) * sh.hc, nout = 64, rows = sh.rows, steps = 4;
            const bool fuses = wave64 && sh.hc == 4 && sh.dim == 5120 && rows == 1 && sh.how == plain;
            const std::vector<float> fn = row_classes::values(mix * width, seed, 0.01f), x = row_classes::values(rows * width, seed + 10, 1.5f), f = row_classes::values(steps * rows * sh.dim, seed + 11, 0.8f),
                                     scale = {0.4f, 0.7f, 0.9f}, base = row_classes::values(mix, seed + 20, 0.2f), w = row_classes::values(sh.dim, seed + 30), post = row_classes::values(rows * sh.hc, seed + 40, 0.5f),
                                     stale = row_classes::values(rows * mix, seed + 50);
            // A comb near the one the coefficients leave, so the streams stay in range over the steps.
            std::vector<float> comb = row_classes::values(rows * sh.hc * sh.hc, seed + 41, 0.2f), pre_in = row_classes::values(rows * sh.hc, seed + 42, 0.3f);
            for (float& c : comb) c = std::fabs(c) + 0.1f;
            for (float& p : pre_in) p = std::fabs(p) + 0.2f;
            const std::vector<uint8_t> head = q8_matrix(sh.dim, nout, seed + 60);
            const auto put = [&](const std::vector<float>& v) { return g.adopt(v.data(), v.size() * 4); };
            const auto fb = put(fn), ub = put(f), sb = put(scale), bb = put(base), wb = put(w);
            const auto hb = g.adopt(head.data(), head.size());
            const WeightView fv{quant::GGML_TYPE_F32, {fb.get(), 0}}, hv{quant::GGML_TYPE_Q8_0, {hb.get(), 0}};
            const RowRun generated[1] = {{rows, 1}};
            std::map<std::string, size_t> ran[2];
            std::vector<float> got[2][8];
            for (int k = 0; k < 2; ++k) {
                const auto slot = [&](const std::vector<float>& v) {
                    auto b = g.alloc(v.size() * 4);
                    g.write(*b, 0, v.data(), v.size() * 4);
                    return b;
                };
                BufferPtr xs = slot(x), away = slot(x), mixes = slot(stale), side = slot(stale), po = slot(post), co = slot(comb), in = slot(f), dst = g.alloc(rows * sh.dim * 4), y = g.alloc(steps * rows * nout * 4);
                BufferPtr pre[2] = {slot(pre_in), slot(pre_in)};
                g.generic_kernels(k == 1);
                // A product in the run's class first, so the collapse writes its output's twin where the class has one.
                g.matmul(hv, {ub.get(), 0}, {y.get(), 0}, sh.dim, nout, 1, {}, sh.dt);
                gpu_take_launches(g);
                // Steps as a decode pass runs them, each reading the post, comb and pre the step before left.
                for (size_t step = 0; step < steps; ++step) {
                    if (sh.how == out_of_place) std::swap(xs, away);
                    const backend::Slice into{xs.get(), 0};
                    g.hc_expand(into, {in.get(), step * rows * sh.dim}, {sh.how == out_of_place ? away.get() : xs.get(), 0}, {po.get(), 0}, {co.get(), 0}, rows, sh.hc, sh.dim,
                                sh.how == dest_source ? backend::CombOrder::dest_source : backend::CombOrder::source_dest);
                    if (sh.how == after_expand) g.add(into, {away.get(), 0}, rows * width);
                    if (sh.how == expand_alone) {
                        g.wait(g.submit());
                        continue;
                    }
                    const backend::Slice ms{sh.how == other_mixes ? side.get() : mixes.get(), 0};
                    g.matmul(fv, into, ms, width, mix, rows, {generated, 1}, Dtype::f32);
                    if (sh.how == after_mixes) g.add(ms, {side.get(), 0}, rows * mix);
                    const backend::Slice row = sh.how == over_input ? backend::Slice{in.get(), step * rows * sh.dim} : backend::Slice{dst.get(), 0};
                    g.hc_coeffs_collapse({pre[step % 2].get(), 0}, {po.get(), 0}, {co.get(), 0}, {mixes.get(), 0}, into, {sb.get(), 0}, {bb.get(), 0}, 1e-6f, 20, row,
                                         {pre[1 - step % 2].get(), 0}, {wb.get(), 0}, rows, sh.hc, sh.dim, 1e-6f);
                    g.matmul(hv, row, {y.get(), step * rows * nout}, sh.dim, nout, rows, {generated, 1}, sh.dt);
                }
                got[k][0] = read(g, *xs, rows * width);
                ran[k] = gpu_take_launches(g);
                if (sh.how == expand_alone) continue;
                const BufferPtr* outs[7] = {&mixes, &pre[0], &pre[1], &po, &co, sh.how == over_input ? &in : &dst, &y};
                const size_t counts[7] = {rows * mix, rows * sh.hc, rows * sh.hc, rows * sh.hc, rows * sh.hc * sh.hc, rows * sh.dim, steps * rows * nout};
                for (int i = 0; i < 7; ++i) got[k][i + 1] = read(g, **outs[i], counts[i]);
            }
            g.generic_kernels(false);
            const std::string at = std::to_string(sh.hc) + "x" + std::to_string(sh.dim) + ", " + std::to_string(rows) + " rows, case " + std::to_string((int)sh.how) + ", seed " + std::to_string(seed);
            const auto count = [](const std::map<std::string, size_t>& m, const char* name) { return m.count(name) ? m.at(name) : size_t(0); };
            require(count(ran[1], "llmx_hc_step") == 0 && count(ran[1], "llmx_hc_expand") == steps, "the generic kernels run llmx_hc_expand a step and no llmx_hc_step, " + at);
            require(count(ran[0], "llmx_hc_step") == (fuses ? steps : 0), std::string(fuses ? "each step is one llmx_hc_step launch, " : "no llmx_hc_step launches, ") + at);
            for (const char* name : {"llmx_hc_expand", "llmx_matmul_f32", "llmx_hc_coeffs_collapse"})
                require(count(ran[0], name) == (fuses ? 0 : count(ran[1], name)), std::string(name) + " runs exactly where llmx_hc_step does not, " + at);
            size_t twins[2] = {0, 0};
            for (int k = 0; k < 2; ++k)
                for (const auto& [name, v] : ran[k])
                    if (name.rfind("llmx_twin", 0) == 0) twins[k] += v;
            require(twins[0] == twins[1], "the product after the step reads the same kept twin on both paths, " + at);
            const char* names[8] = {"streams", "mixes", "pre", "pre before", "post", "comb", "collapsed row", "products of the collapsed rows"};
            for (int i = 0; i < 8; ++i) {
                require(same(got[0][i], got[1][i]), std::string("the step's ") + names[i] + " are the three launches' bits, " + at);
                require(std::all_of(got[1][i].begin(), got[1][i].end(), [](float v) { return std::isfinite(v); }), std::string("the step's ") + names[i] + " are finite, " + at);
            }
            ++cases;
        }
    std::cout << "backend-rocm: one row's mHC step at 4 x 5120 is " << (wave64 ? "one llmx_hc_step launch" : "three launches off a 64-lane wave") << " with the bits of llmx_hc_expand, llmx_matmul_f32 and llmx_hc_coeffs_collapse over " << cases
              << " cases, and other shapes, orders and operations between run the three\n";
}

// A grid barrier whose blocks cannot all be resident, as when another process holds the device's compute units, ends at its deadline with an error naming it instead of waiting forever.
// The stream holds one unit while the caps claim eight times the device's, so the 8-row llmx_hc_mix_q8c launch of 192 blocks passes the resident check and never fills its barrier; the device is taken as shared, which arms the deadline.
void barrier_deadline() {
    if (rocm_device(used[0]).caps.subgroup_size != 64 || !hip_symbol("hipExtStreamCreateWithCUMask")) {
        std::cout << "backend-rocm: barrier deadline skipped, no 64-lane wave or no compute unit masks\n";
        return;
    }
    const auto made = hip().hipStreamCreateWithFlags;
    hip().hipStreamCreateWithFlags = one_unit_stream;
    BackendPtr t = make_rocm_backend(used[0]);
    hip().hipStreamCreateWithFlags = made;
    Backend& g = *t;
    gpu_caps(g).compute_units *= 8;
    rocm_barrier_timeout(g, std::chrono::milliseconds(100));
    rocm_device_shared(g, true);
    std::atomic<bool> done{false};
    std::string error;
    std::map<std::string, size_t> launched;
    std::thread run([&] {
        try {
            const size_t streams = 4, dim = 2048, low = 256, width = streams * dim, rows = 8, nout = 64;
            const std::vector<uint8_t> down = q8_matrix(width, low, 151), up = q8_matrix(low, width, 152), head = q8_matrix(dim, nout, 153);
            const std::vector<float> x = row_classes::values(rows * width, 154), w = row_classes::values(width, 155), inj = row_classes::values(streams * width, 156);
            auto db = g.adopt(down.data(), down.size()), ub = g.adopt(up.data(), up.size()), hb = g.adopt(head.data(), head.size());
            auto xb = g.adopt(x.data(), x.size() * 4), wb = g.adopt(w.data(), w.size() * 4), ib = g.adopt(inj.data(), inj.size() * 4);
            BufferPtr out = g.alloc(rows * dim * 4), normed = g.alloc(rows * width * 4), lo = g.alloc(rows * low * 4), gates = g.alloc(rows * width * 4), injg = g.alloc(rows * streams * 4),
                      y = g.alloc(nout * 4);
            const RowRun generated[1] = {{rows, 1}};
            // A product in the 8-bit class first, so the producers write their twins as hyper_mix_bits has them.
            g.matmul(WeightView{quant::GGML_TYPE_Q8_0, {hb.get(), 0}}, {xb.get(), 0}, {y.get(), 0}, dim, nout, 1, {}, Dtype::int8);
            gpu_take_launches(g);
            g.hyper_mix({out.get(), 0}, {xb.get(), 0},
                        Backend::HyperMix{{wb.get(), 0}, {quant::GGML_TYPE_Q8_0, {db.get(), 0}}, {quant::GGML_TYPE_Q8_0, {ub.get(), 0}}, WeightView{quant::GGML_TYPE_F32, {ib.get(), 0}},
                                          {normed.get(), 0}, {lo.get(), 0}, {gates.get(), 0}, {injg.get(), 0}},
                        rows, streams, dim, low, 1e-6f, {generated, 1}, Dtype::int8);
            std::vector<float> got(rows * dim);
            g.read(*out, 0, got.data(), got.size() * 4);
        } catch (const std::runtime_error& e) {
            error = e.what();
        }
        launched = gpu_take_launches(g);
        done = true;
    });
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (!done && std::chrono::steady_clock::now() < until) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    if (!done) {
        std::cout << "backend-rocm: barrier deadline FAIL, an llmx_hc_mix_q8c grid wider than its resident blocks still waits after 20 s\n" << std::flush;
        std::_Exit(1);
    }
    run.join();
    require(launched.count("llmx_hc_mix_q8c") == 1, "barrier deadline: the 8-row mix is one llmx_hc_mix_q8c launch");
    require(error.find("grid barrier") != std::string::npos, "barrier deadline: a grid barrier past its deadline throws an error naming it, got '" + error + "'");
    std::cout << "backend-rocm: an llmx_hc_mix_q8c grid of more blocks than one compute unit holds ends at its 100 ms barrier deadline with an error naming the grid barrier\n";
}

// A hyper-connection mix whose grid is not resident runs the chain, and the record counts the fallback by its kind (Backend::take_kernel_paths): the caps claim one compute unit, which no 8-row llmx_hc_mix_q8c grid fits.
void hc_fallback() {
    if (rocm_device(used[0]).caps.subgroup_size != 64) {
        std::cout << "backend-rocm: hyper mix fallback skipped, no 64-lane wave\n";
        return;
    }
    BackendPtr t = make_rocm_backend(used[0]);
    Backend& g = *t;
    gpu_caps(g).compute_units = 1;
    const size_t streams = 4, dim = 2048, low = 256, width = streams * dim, rows = 8;
    const std::vector<uint8_t> down = q8_matrix(width, low, 161), up = q8_matrix(low, width, 162);
    const std::vector<float> x = row_classes::values(rows * width, 163), w = row_classes::values(width, 164), inj = row_classes::values(streams * width, 165);
    auto db = g.adopt(down.data(), down.size()), ub = g.adopt(up.data(), up.size());
    auto xb = g.adopt(x.data(), x.size() * 4), wb = g.adopt(w.data(), w.size() * 4), ib = g.adopt(inj.data(), inj.size() * 4);
    BufferPtr out = g.alloc(rows * dim * 4), normed = g.alloc(rows * width * 4), lo = g.alloc(rows * low * 4), gates = g.alloc(rows * width * 4), injg = g.alloc(rows * streams * 4);
    const RowRun generated[1] = {{rows, 1}};
    (void)gpu_take_launches(g);
    (void)g.take_kernel_paths();
    for (int i = 0; i < 2; ++i)
        g.hyper_mix({out.get(), 0}, {xb.get(), 0},
                    Backend::HyperMix{{wb.get(), 0}, {quant::GGML_TYPE_Q8_0, {db.get(), 0}}, {quant::GGML_TYPE_Q8_0, {ub.get(), 0}}, WeightView{quant::GGML_TYPE_F32, {ib.get(), 0}},
                                      {normed.get(), 0}, {lo.get(), 0}, {gates.get(), 0}, {injg.get(), 0}},
                    rows, streams, dim, low, 1e-6f, {generated, 1}, Dtype::int8);
    g.sync();
    const auto launched = gpu_take_launches(g);
    const backend::KernelPaths record = g.take_kernel_paths();
    std::string got;
    for (const auto& [k, n] : record.launches) got += " " + k + " x" + std::to_string(n);
    for (const auto& [k, n] : record.fallbacks) got += " fallback " + k + " x" + std::to_string(n);
    require(!launched.count("llmx_hc_mix_q8c") && !launched.count("llmx_hc_mix8"), "hyper mix fallback: a grid past the resident blocks runs the chain");
    bool hyper_row = false;
    for (const auto& [k, n] : record.launches) hyper_row |= k.rfind("hyper_", 0) == 0;
    require(!hyper_row && record.fallbacks == std::map<std::string, size_t>{{"hc_resident", 2}}, "hyper mix fallback: the record counts each fallback under its kind and no hyper row, got" + (got.empty() ? std::string(" none") : got));
    std::cout << "backend-rocm: a hyper mix past the resident blocks runs the chain and the record counts the hc_resident fallback\n";
}

// llmx_hc_mix_q8c runs on 64 down blocks and 4 blocks an inject output within two blocks a compute unit, else 2 where they are resident, else on its looped grid, from 5 columns on at least two teams, with the chain's bits.
// The caps' compute units stand for the resident blocks, the device's own, then half of them, and at least 64 for the few columns that take 4 blocks an output there, so one count must explain every grid a backend took.
void hc_grids() {
    if (rocm_device(used[0]).caps.subgroup_size != 64) {
        std::cout << "backend-rocm: hyper mix grids skipped, no 64-lane wave\n";
        return;
    }
    const size_t streams = 4, dim = 2048, low = 256, width = streams * dim, nout = 64;
    const std::vector<uint8_t> down = q8_matrix(width, low, 171), up = q8_matrix(low, width, 172), head = q8_matrix(dim, nout, 173);
    const std::vector<float> w = row_classes::values(width, 174), inj = row_classes::values(streams * width, 175);
    size_t by_blocks[4] = {};
    const uint32_t own = rocm_device(used[0]).caps.compute_units;
    for (const uint32_t claim : {own, std::max(1u, own / 2), std::max(64u, own)}) {
        // Past its own units a device holds these grids still, 128 blocks at most.
        const bool wide = claim > own;
        BackendPtr t = make_rocm_backend(used[0]);
        Backend& g = *t;
        const size_t units = gpu_caps(g).compute_units = claim;
        auto db = g.adopt(down.data(), down.size()), ub = g.adopt(up.data(), up.size()), hb = g.adopt(head.data(), head.size());
        auto wb = g.adopt(w.data(), w.size() * 4), ib = g.adopt(inj.data(), inj.size() * 4);
        // The resident blocks are at least every grid taken and less than every wider grid passed over.
        size_t least = 0, most = SIZE_MAX;
        for (size_t rows = wide ? 3 : 2; rows <= (wide ? 5u : 15u); ++rows)
            for (bool fold : {false, true}) {
                const std::vector<float> x = row_classes::values(rows * width, 176 + (unsigned)rows), blk = row_classes::values(rows * dim, 177), gin = row_classes::values(rows * streams, 178);
                auto bb = g.adopt(blk.data(), blk.size() * 4), gb = g.adopt(gin.data(), gin.size() * 4);
                struct Slots {
                    BufferPtr x, out, normed, low, gates, injg;
                };
                const auto slots = [&] {
                    return Slots{g.adopt(x.data(), x.size() * 4), g.alloc(rows * dim * 4), g.alloc(rows * width * 4), g.alloc(rows * low * 4), g.alloc(rows * width * 4), g.alloc(rows * streams * 4)};
                };
                Slots s[2] = {slots(), slots()};
                BufferPtr y = g.alloc(nout * 4);
                const RowRun generated[1] = {{rows, 1}};
                const auto mix = [&](Slots& o) {
                    return Backend::HyperMix{{wb.get(), 0}, {quant::GGML_TYPE_Q8_0, {db.get(), 0}}, {quant::GGML_TYPE_Q8_0, {ub.get(), 0}}, WeightView{quant::GGML_TYPE_F32, {ib.get(), 0}},
                                             {o.normed.get(), 0}, {o.low.get(), 0}, {o.gates.get(), 0}, {o.injg.get(), 0}};
                };
                // A product in the 8-bit class first, so the producers write their twins as hyper_mix_bits has them.
                g.matmul(WeightView{quant::GGML_TYPE_Q8_0, {hb.get(), 0}}, {s[0].x.get(), 0}, {y.get(), 0}, dim, nout, 1, {}, Dtype::int8);
                if (fold) g.inject_streams({s[0].x.get(), 0}, {bb.get(), 0}, {gb.get(), 0}, rows, streams, dim);
                g.Backend::hyper_mix({s[0].out.get(), 0}, {s[0].x.get(), 0}, mix(s[0]), rows, streams, dim, low, 1e-6f, {generated, 1}, Dtype::int8);
                (void)gpu_take_launches(g);
                (void)rocm_take_grids(g);
                if (fold) g.inject_streams({s[1].x.get(), 0}, {bb.get(), 0}, {gb.get(), 0}, rows, streams, dim);
                g.hyper_mix({s[1].out.get(), 0}, {s[1].x.get(), 0}, mix(s[1]), rows, streams, dim, low, 1e-6f, {generated, 1}, Dtype::int8);
                const auto ran = gpu_take_launches(g);
                const auto grids = rocm_take_grids(g);
                const std::string at = std::to_string(rows) + " columns" + (fold ? " after an inject" : "") + ", " + std::to_string(units) + " compute units";
                require(same(read(g, *s[0].x, rows * width), read(g, *s[1].x, rows * width)) && same(read(g, *s[0].out, rows * dim), read(g, *s[1].out, rows * dim)) &&
                            same(read(g, *s[0].normed, rows * width), read(g, *s[1].normed, rows * width)) && same(read(g, *s[0].low, rows * low), read(g, *s[1].low, rows * low)) &&
                            same(read(g, *s[0].gates, rows * width), read(g, *s[1].gates, rows * width)) && same(read(g, *s[0].injg, rows * streams), read(g, *s[1].injg, rows * streams)),
                        "hyper mix grids: the mix has the chain's streams, outputs, normed streams, low rows, gates and inject gates, " + at);
                if (!ran.count("llmx_hc_mix_q8c")) {
                    most = std::min<size_t>(most, 71);
                    continue;
                }
                const size_t got = grids.count("llmx_hc_mix_q8c") ? grids.at("llmx_hc_mix_q8c").blocks : 0, part = streams * rows, base = (low + 3) / 4, pair = 2 * std::max(base, dim / 32);
                // With half the units the one-column join's grid is not resident, so the inject before the mix may launch on its own.
                require(ran.at("llmx_hc_mix_q8c") == 1 && (!fold || units < own || (!ran.count("llmx_inject_streams") && !ran.count("llmx_inject_streams_four"))), "hyper mix grids: the mix is one llmx_hc_mix_q8c launch that takes its inject, " + at);
                least = std::max(least, got);
                const bool four = base + 4 * part <= 2 * units;
                if (rows > 4 && got < pair) most = std::min(most, pair - 1);
                if (got == base + 4 * part) {
                    ++by_blocks[0];
                    require(four, "hyper mix grids: 4 blocks an output stay within two blocks a compute unit, " + at + ", got " + std::to_string(got));
                } else if (got == base + 2 * part) {
                    ++by_blocks[1];
                    if (four) most = std::min(most, base + 4 * part - 1);
                } else if (rows > 4 && got == pair) {
                    // Two teams' blocks pass over 2 blocks an output too where that is the wider grid.
                    ++by_blocks[3];
                    require(!four || pair > base + 4 * part, "hyper mix grids: 4 blocks an output come before two teams' blocks, " + at);
                    if (got < base + 2 * part) most = std::min(most, base + 2 * part - 1);
                } else {
                    ++by_blocks[2];
                    require(got >= base + 2 * streams && got <= base + part, "hyper mix grids: a looped grid is between the two-column grid and a block an output, " + at + ", got " + std::to_string(got));
                    most = std::min(most, got < base + part ? got : base + 2 * part - 1);
                }
            }
        require(least <= most, "hyper mix grids: each launch takes 4 blocks an output within two blocks a compute unit, else 2 where resident, else the looped grid, and two teams where resident; " + std::to_string(units) + " compute units ran a grid of " +
                                   std::to_string(least) + " and passed over one of " + std::to_string(most == SIZE_MAX ? 0 : most + 1));
    }
    std::cout << "backend-rocm: llmx_hc_mix_q8c grids follow the resident blocks with the chain's bits: " << by_blocks[0] << " launches on 4 blocks an output, " << by_blocks[1] << " on 2, " << by_blocks[2]
              << " looped, " << by_blocks[3] << " on two teams\n";
}

decltype(HipFn::hipModuleLoadData) real_load = nullptr;
hipError_t refuse_tile(hipModule_t* m, const void* image) { return image == tile_module ? hipErrorNoBinaryForGpu : real_load(m, image); }

hipError_t refuse_set(hipModule_t* m, const void* image) { return image == set_module ? hipErrorNoBinaryForGpu : real_load(m, image); }

// The routed Q8_0 short and pair kernels are the dot module's, so a gfx906 backend whose set module is refused, as on Windows or under xnack, takes them with the same launches.
void routed_q8_without_set() {
    real_load = hip().hipModuleLoadData;
    hip().hipModuleLoadData = refuse_set;
    BackendPtr bare = make_rocm_backend(used[0]);
    hip().hipModuleLoadData = real_load;
    short_q8_down(*bare);
    paired_q8_experts(*bare);
}

// llmx_attention_tile256_gfx906 against its twin on one device: a backend whose tile module is refused takes llmx_attention_tile256_h, with the assembly's bits, and a device without the assembly holds that kernel to the generic path's.
// A NaN meets a NaN of any sign and payload (docs/PRECISION.md), which only the case with an infinite key, a NaN value and an infinite value may give.
void tile_twin(Backend& g) {
    const bool assembly = tile256_halves(g) == "llmx_attention_tile256_gfx906";
    const std::string refusal = assembly ? " where the tile module is refused" : "";
    if (!tile256_stages_halves(g)) {
        std::cout << "backend-rocm: tile twin skipped, " << g.identity() << " stages no halves 256 wide\n";
        return;
    }
    BackendPtr refused;
    if (assembly) {
        real_load = hip().hipModuleLoadData;
        hip().hipModuleLoadData = refuse_tile;
        refused = make_rocm_backend(used[0]);
        hip().hipModuleLoadData = real_load;
    }
    Backend* const twin = assembly ? refused.get() : &g;
    struct Case { int n_head, n_head_kv; size_t hist, rows; bool wild; };
    const Case cases[] = {{4, 2, 0, 40, false}, {4, 2, 37, 40, false}, {4, 2, 300, 40, false}, {2, 2, 61, 33, false}, {8, 1, 1000, 64, false}, {3, 1, 129, 95, false},
                          {2, 1, 4096 + 37, 40, false}, {2, 1, 16384, 40, false}, {4, 2, 300, 40, true}, {4, 2, 300, 32, false}, {2, 1, 4096 + 37, 32, false}, {4, 2, 300, 32, true}};
    for (const Case& cs : cases) {
        const int dim = 256;
        const size_t n = cs.hist + cs.rows, kvw = (size_t)cs.n_head_kv * dim;
        std::vector<float> k = row_classes::values(n * kvw, 81), v = row_classes::values(n * kvw, 82);
        for (float& x : k) x = f16_to_f32(f32_to_f16(x));
        for (float& x : v) x = f16_to_f32(f32_to_f16(x));
        for (size_t i = 0; i < k.size(); i += 97) k[i] = v[i] = (i & 1 ? -1.0f : 1.0f) * f16_to_f32((uint16_t)(1 + i % 1023));
        for (size_t i = 5; i < k.size(); i += 89) k[i] = v[i] = -0.0f;
        if (cs.wild) {
            k[kvw * 17 + 3] = std::numeric_limits<float>::infinity();
            v[kvw * 200 + 7] = std::numeric_limits<float>::quiet_NaN();
            v[kvw * 310 + 9] = -std::numeric_limits<float>::infinity();
        }
        const std::vector<float> q = row_classes::values(cs.rows * cs.n_head * dim, 83, 4.0f);
        std::string at = std::to_string(cs.n_head) + " heads over " + std::to_string(cs.n_head_kv) + ", " + std::to_string(cs.rows) + " rows after " + std::to_string(cs.hist) + " tokens";
        if (cs.wild) at += " with an infinite key, a NaN value and an infinite value";
        gpu_take_launches(g), gpu_take_launches(*twin), (void)twin->take_kernel_paths();
        const std::vector<float> ref = attention_tiles::run(*twin, q, k, v, cs.hist, cs.rows, cs.n_head, cs.n_head_kv, dim, false);
        const std::vector<float> hand = assembly ? attention_tiles::run(g, q, k, v, cs.hist, cs.rows, cs.n_head, cs.n_head_kv, dim, false) : ref;
        require(!assembly || gpu_take_launches(g).count("llmx_attention_tile256_gfx906") == 1, "a prompt of " + at + " takes llmx_attention_tile256_gfx906");
        const auto ran = gpu_take_launches(*twin);
        const std::string halves = assembly ? "llmx_attention_tile256_h" : tile256_halves(g, cs.rows), plan_row = halves == "llmx_attention_tile256_h" ? "attention_tile:9" : "attention_tile:8";
        require(twin->take_kernel_paths().took.count(plan_row) == 1, "a prompt of " + at + " is " + plan_row + "'s" + refusal);
        // The row's twin, which row 1 shadows on the first backend: the generic switch takes llmx_attention_tile256 with the same bits.
        twin->generic_kernels(true);
        const std::vector<float> plain = attention_tiles::run(*twin, q, k, v, cs.hist, cs.rows, cs.n_head, cs.n_head_kv, dim, false);
        const auto ran_plain = gpu_take_launches(*twin);
        twin->generic_kernels(false);
        require(ran_plain.count("llmx_attention_tile256") == 1 && !ran_plain.count(halves), "the generic switch takes llmx_attention_tile256 at " + at);
        size_t off = 0;
        for (size_t i = 0; i < ref.size(); ++i) off += !(std::isnan(ref[i]) && std::isnan(plain[i])) && std::memcmp(&ref[i], &plain[i], 4) != 0;
        std::printf("backend-rocm: %s twin, %s: %zu of %zu differ from llmx_attention_tile256\n", plan_row.c_str(), at.c_str(), off, ref.size());
        require(plain.size() == ref.size() && off == 0, plan_row + " has the generic path's bits at " + at);
        require(ran.count(halves) == 1 && !ran.count("llmx_attention_tile256_gfx906"), "a prompt of " + at + " takes " + halves + refusal);
        if (!assembly) continue;
        size_t differ = 0, nans = 0;
        for (size_t i = 0; i < hand.size(); ++i) {
            const bool both = std::isnan(hand[i]) && std::isnan(ref[i]);
            nans += both;
            differ += !both && std::memcmp(&hand[i], &ref[i], 4) != 0;
        }
        std::printf("backend-rocm: tile twin, %s: %zu of %zu differ, %zu both NaN\n", at.c_str(), differ, hand.size(), nans);
        require(differ == 0 && (cs.wild ? nans != 0 : nans == 0), "llmx_attention_tile256_gfx906 has its twin's bits at " + at);
    }
    if (!assembly) return;
    // Rows whose sums are exactly -0 before tokens they do not see, whose zeros the twin adds: finite ones, and an inf among them, which it leaves out.
    for (const size_t hist : {size_t(304), size_t(300)})
        for (const size_t from : {size_t(1), size_t(22), size_t(39), size_t(46), size_t(48)})
            for (const bool inf : {false, true}) {
                if (inf && from == 48) continue;
                const attention_tiles::ZeroSums in(hist, 48, 4, 256, from, inf);
                const std::vector<float> hand = attention_tiles::run(g, in.q, in.k, in.v, hist, 48, 4, 2, 256, false), ref = attention_tiles::run(*twin, in.q, in.k, in.v, hist, 48, 4, 2, 256, false);
                size_t differ = 0;
                for (size_t i = 0; i < hand.size(); ++i) differ += !(std::isnan(hand[i]) && std::isnan(ref[i])) && std::memcmp(&hand[i], &ref[i], 4) != 0;
                require(differ == 0, "llmx_attention_tile256_gfx906 has its twin's signs of zero before tokens of 1 and -1" + std::string(inf ? " and inf" : "") + " from row " + std::to_string(from) + " after " + std::to_string(hist) + " tokens: " + std::to_string(differ) + " differ");
            }
    // Several prompts in one call over blocks out of order: the kernel's view loop, tiles and rows that do not start at 0, and keys that end at a fold of 256 and 1 to 8 past it.
    struct Call { int n_head, n_head_kv; std::vector<attention_tiles::Prompt> prompts; };
    std::vector<attention_tiles::Prompt> fold1, fold4;
    for (size_t j = 0; j <= 8; ++j) fold1.push_back({224 + j, 40}), fold4.push_back({992 + j, 40});
    const Call calls[] = {{4, 2, {{300, 40}, {37, 70}, {0, 33}}}, {3, 1, {{129, 95}, {1000, 64}}}, {2, 1, fold1}, {8, 2, fold4}};
    for (const Call& c : calls) {
        const int dim = 256;
        const size_t kvw = (size_t)c.n_head_kv * dim, qw = (size_t)c.n_head * dim;
        size_t n = 0, rows = 0;
        std::string at = std::to_string(c.n_head) + " heads over " + std::to_string(c.n_head_kv) + ", " + std::to_string(c.prompts.size()) + " prompts in one call over shuffled blocks, rows after tokens";
        for (const auto& p : c.prompts) n += p.hist + p.rows, rows += p.rows, at += " " + std::to_string(p.rows) + "/" + std::to_string(p.hist);
        std::vector<float> k = row_classes::values(n * kvw, 84), v = row_classes::values(n * kvw, 85);
        for (float& x : k) x = f16_to_f32(f32_to_f16(x));
        for (float& x : v) x = f16_to_f32(f32_to_f16(x));
        const std::vector<float> q = row_classes::values(rows * qw, 86, 4.0f);
        gpu_take_launches(g), gpu_take_launches(*twin);
        const std::vector<float> hand = attention_tiles::run_views(g, q, k, v, c.prompts, c.n_head, c.n_head_kv, dim);
        const std::vector<float> ref = attention_tiles::run_views(*twin, q, k, v, c.prompts, c.n_head, c.n_head_kv, dim);
        require(gpu_take_launches(g).count("llmx_attention_tile256_gfx906") == 1, "a call of " + at + " takes llmx_attention_tile256_gfx906");
        const auto ran = gpu_take_launches(*twin);
        require(ran.count("llmx_attention_tile256_h") == 1 && !ran.count("llmx_attention_tile256_gfx906"), "a call of " + at + " takes llmx_attention_tile256_h where the tile module is refused");
        size_t differ = 0;
        for (size_t i = 0; i < hand.size(); ++i) differ += std::memcmp(&hand[i], &ref[i], 4) != 0;
        std::printf("backend-rocm: tile twin, %s: %zu of %zu differ, 0 both NaN\n", at.c_str(), differ, hand.size());
        require(hand.size() == rows * qw && differ == 0, "llmx_attention_tile256_gfx906 has its twin's bits at " + at);
        // Each prompt alone, over blocks in order, has the bits it has in the call, so a view read from another's table or rows fails without the twin.
        size_t token = 0, row = 0, apart = 0;
        for (const auto& p : c.prompts) {
            const size_t t = p.hist + p.rows;
            const std::vector<float> k1(k.begin() + token * kvw, k.begin() + (token + t) * kvw), v1(v.begin() + token * kvw, v.begin() + (token + t) * kvw);
            const std::vector<float> q1(q.begin() + row * qw, q.begin() + (row + p.rows) * qw);
            const std::vector<float> alone = attention_tiles::run(g, q1, k1, v1, p.hist, p.rows, c.n_head, c.n_head_kv, dim, false);
            apart += std::memcmp(alone.data(), hand.data() + row * qw, alone.size() * 4) != 0;
            token += t, row += p.rows;
        }
        require(apart == 0, "every prompt of " + at + " has in the call the bits it has alone");
    }
}

// A prompt's rows whose histories cross a change in the attention's chunks, at heads 128 and 256 wide and at 16K on the tile: each row the bits of that row alone in its class.
void attention_chunks(Backend& g) {
    const int n_head = 4, n_head_kv = 2;
    for (int head_dim : {128, 256})
    for (size_t hist : {size_t(250), size_t(4090), size_t(16300)}) {
        if (head_dim == 256 && hist > 8192) continue;
        const size_t qw = (size_t)n_head * head_dim, kvw = (size_t)n_head_kv * head_dim;
        const size_t rows = hist > 8192 ? 40 : 13;
        const std::vector<float> keys = row_classes::values((hist + rows) * kvw, 41), vals = row_classes::values((hist + rows) * kvw, 42);
        const std::vector<float> q = row_classes::values(rows * qw, 43, 4.0f);
        auto kb = g.adopt(keys.data(), keys.size() * 4), vb = g.adopt(vals.data(), vals.size() * 4);
        auto qb = g.adopt(q.data(), q.size() * 4), ob = g.alloc(rows * qw * 4), o1 = g.alloc(qw * 4);
        auto st = g.kv_alloc(1, n_head_kv, head_dim, 16448, KVType::f16, KVType::f16);
        infer::BlockPool pool;
        pool.configure(st->max_blocks());
        infer::KVSequence s(&pool, g.kv_layout().block_tokens);
        s.prepare(hist + rows);
        KVView all = s.view(st.get());
        g.kv_write(0, &all, 1, {kb.get(), 0}, {vb.get(), 0});
        KVView v = all;
        v.length = hist;
        v.nq = rows;
        v.extent = rows;   // the prompt's extent, which a row alone below keeps, so both are one row class
        gpu_take_launches(g);
        g.attention({qb.get(), 0}, 0, &v, 1, {ob.get(), 0}, n_head, n_head_kv, head_dim);
        const std::vector<float> together = read(g, *ob, rows * qw);
        if (head_dim == 256) {
            const auto ran = gpu_take_launches(g);
            require(ran.count("llmx_attention_vec256") || ran.count("llmx_attention_vec256_major"), "a 256-wide prompt's rows across a chunk change run the per-row body");
        }
        bool alone = true;
        for (size_t b = 0; b < rows; ++b) {
            KVView one = all;
            one.length = hist + b;
            one.nq = 1;
            one.extent = rows;
            g.attention({qb.get(), b * qw}, 0, &one, 1, {o1.get(), 0}, n_head, n_head_kv, head_dim);
            alone = alone && std::memcmp(read(g, *o1, qw).data(), together.data() + b * qw, qw * 4) == 0;
        }
        require(alone, "attention rows of heads " + std::to_string(head_dim) + " wide across a chunk change after a history of " + std::to_string(hist) + " are each the row alone, bit for bit");
        s.abort();
    }
}

// Sparse attention's dense limit at Qwen4's whole() of 2051: a prompt's rows that see at most 2051 positions run attention's causal tile, with attention's bits for those rows, and the rest the sparse call's bits without the limit.
// The views put the edge at extents 2050, 2051 and 2052, three tiled rows past a history of 2048, the edge inside a view, and tiled rows after a deep view's sparse rows.
void sparse_dense_route(Backend& g) {
    const int n_head = 8, n_head_kv = 2;
    const size_t whole = 2051, stride = whole;
    struct V { size_t length, nq; };
    const std::vector<std::vector<V>> cases = {{{0, 2050}}, {{0, 2051}}, {{0, 2052}}, {{2048, 32}}, {{2018, 40}}, {{3000, 33}, {0, 40}, {2018, 40}}};
    for (int head_dim : {128, 256})
        for (const auto& cs : cases) {
            const size_t qw = (size_t)n_head * head_dim, kvw = (size_t)n_head_kv * head_dim;
            size_t rows = 0, most = 0, taken_all = 0;
            for (const V& v : cs) rows += v.nq, most = std::max(most, v.length + v.nq), taken_all += whole > v.length ? std::min(v.nq, whole - v.length) : 0;
            const std::vector<float> keys = row_classes::values(most * kvw, 71), vals = row_classes::values(most * kvw, 72), q = row_classes::values(rows * qw, 73, 4.0f);
            auto kb = g.adopt(keys.data(), keys.size() * 4), vb = g.adopt(vals.data(), vals.size() * 4), qb = g.adopt(q.data(), q.size() * 4);
            auto st = g.kv_alloc(1, n_head_kv, head_dim, 8192, KVType::f16, KVType::f16);
            infer::BlockPool pool;
            pool.configure(st->max_blocks());
            std::vector<std::unique_ptr<infer::KVSequence>> seqs;
            std::vector<KVView> views;
            std::vector<uint32_t> ids(rows * stride, UINT32_MAX);
            size_t row = 0;
            for (const V& v : cs) {
                seqs.push_back(std::make_unique<infer::KVSequence>(&pool, g.kv_layout().block_tokens));
                seqs.back()->prepare(v.length + v.nq);
                KVView all = seqs.back()->view(st.get());
                g.kv_write(0, &all, 1, {kb.get(), 0}, {vb.get(), 0});
                KVView view = all;
                view.length = v.length;
                view.nq = v.nq;
                view.extent = v.nq;
                views.push_back(view);
                // Each row's ids are its visible positions in order, the last `whole` where it sees more, as the selection gives a row that takes every group.
                for (size_t b = 0; b < v.nq; ++b, ++row) {
                    const size_t seen = v.length + b + 1, from = seen > whole ? seen - whole : 0;
                    for (size_t p = from; p < seen; ++p) ids[row * stride + (p - from)] = (uint32_t)p;
                }
            }
            auto ib = g.adopt(ids.data(), ids.size() * 4), ob = g.alloc(rows * qw * 4), sb = g.alloc(rows * qw * 4), ab = g.alloc(rows * qw * 4);
            const std::string at = "heads " + std::to_string(head_dim) + " wide, " + std::to_string(cs.size()) + " views from length " + std::to_string(cs[0].length) + " nq " +
                                   std::to_string(cs[0].nq) + ": ";
            gpu_take_launches(g);
            g.sparse_attention({qb.get(), 0}, 0, views.data(), views.size(), {ib.get(), 0}, stride, {ob.get(), 0}, n_head, n_head_kv, head_dim, 1, 1, whole);
            const std::vector<float> routed = read(g, *ob, rows * qw);
            const auto ran = gpu_take_launches(g);
            size_t tile = 0, vec = 0;
            for (const auto& [name, n] : ran) {
                if (name.rfind("llmx_attention_tile", 0) == 0) tile += n;
                if (name.rfind("llmx_sparse_attention_vec", 0) == 0) vec += n;
            }
            // The three views' 40 and 33 tiled rows make 4 blocks of 32 rows to 2 of 64, as 40 rows alone do, and the 3 rows after 2048 tokens are a part block of gfx12's smaller 256-wide build.
            const std::string wide = tile256_halves(g, cs.size() == 1 ? taken_all : 40);
            require(tile == 1 && (head_dim == 256 ? ran.count(wide) || (wide == "llmx_attention_tile256_gfx906" && ran.count("llmx_attention_tile256_h")) : ran.count("llmx_attention_tile_h") + ran.count("llmx_attention_tile_h_few") + ran.count("llmx_attention_tile_h_mid") == 1),
                    at + "the rows under the dense limit run one launch of the f16 causal tile");
            require((taken_all == rows) == (vec == 0), at + "the sparse kernels run exactly where a row sees more than the dense limit");
            g.sparse_attention({qb.get(), 0}, 0, views.data(), views.size(), {ib.get(), 0}, stride, {sb.get(), 0}, n_head, n_head_kv, head_dim, 1, 1, 0);
            const std::vector<float> sparse = read(g, *sb, rows * qw);
            bool tiled_ok = true, rest_ok = true;
            row = 0;
            for (const KVView& view : views) {
                const size_t taken = whole > view.length ? std::min(view.nq, whole - view.length) : 0;
                if (taken) {
                    g.attention({qb.get(), row * qw}, 0, &view, 1, {ab.get(), 0}, n_head, n_head_kv, head_dim);
                    const std::vector<float> full = read(g, *ab, view.nq * qw);
                    KVView part = view;
                    part.nq = taken;
                    g.attention({qb.get(), row * qw}, 0, &part, 1, {ab.get(), 0}, n_head, n_head_kv, head_dim);
                    const std::vector<float> cut = read(g, *ab, taken * qw);
                    tiled_ok = tiled_ok && std::memcmp(routed.data() + row * qw, full.data(), taken * qw * 4) == 0 && std::memcmp(cut.data(), full.data(), taken * qw * 4) == 0;
                }
                const size_t from = (row + taken) * qw, n = (view.nq - taken) * qw;
                rest_ok = rest_ok && std::memcmp(routed.data() + from, sparse.data() + from, n * 4) == 0;
                row += view.nq;
            }
            gpu_take_launches(g);
            require(tiled_ok, at + "rows under the dense limit have attention's bits, over their view whole and over the routed rows alone");
            require(rest_ok, at + "rows past the dense limit have the bits of the call without it");
            for (auto& s : seqs) s->abort();
        }
}

// Sparse attention's dense limit on a part of 256 rows as a Qwen4 prompt meets it: heads 256 wide, f16 sides, after histories around the limit of 2051.
// Every row is held to a double softmax over the positions it names (its causal prefix where it sees at most the limit), and the rows past the tiled ones to the bits of the call without the limit.
void sparse_dense_mixed(Backend& g) {
    const int dim = 256;
    const size_t whole = 2051, stride = whole, nq = 256;
    // 16 query heads over 2 as one device holds Qwen4, and 8 over 1 as each of two tensor-split devices does.
    struct Shape { int n_head, n_head_kv; size_t length; };
    for (const auto& [n_head, n_head_kv, length] : std::vector<Shape>{
             {16, 2, 2048}, {16, 2, 2046}, {16, 2, 2047}, {16, 2, 2049}, {16, 2, 2050}, {16, 2, 2051}, {8, 1, 2048}, {8, 1, 2047}}) {
        const size_t qw = (size_t)n_head * dim, kvw = (size_t)n_head_kv * dim;
        const size_t most = length + nq, taken = whole > length ? std::min(nq, whole - length) : 0;
        std::vector<float> keys = row_classes::values(most * kvw, 81), vals = row_classes::values(most * kvw, 82);
        for (float& x : keys) x = f16_to_f32(f32_to_f16(x));
        for (float& x : vals) x = f16_to_f32(f32_to_f16(x));
        const std::vector<float> q = row_classes::values(nq * qw, 83, 4.0f);
        auto kb = g.adopt(keys.data(), keys.size() * 4), vb = g.adopt(vals.data(), vals.size() * 4), qb = g.adopt(q.data(), q.size() * 4);
        auto st = g.kv_alloc(1, n_head_kv, dim, 8192, KVType::f16, KVType::f16);
        infer::BlockPool pool;
        pool.configure(st->max_blocks());
        infer::KVSequence seq(&pool, g.kv_layout().block_tokens);
        seq.prepare(most);
        KVView all = seq.view(st.get());
        g.kv_write(0, &all, 1, {kb.get(), 0}, {vb.get(), 0});
        KVView view = all;
        view.length = length;
        view.nq = nq;
        view.extent = nq;
        // Each row names its visible positions in order, the last `whole` where it sees more, as the selection gives a row that takes every group.
        std::vector<uint32_t> ids(nq * stride, UINT32_MAX);
        for (size_t b = 0; b < nq; ++b) {
            const size_t seen = length + b + 1, from = seen > whole ? seen - whole : 0;
            for (size_t p = from; p < seen; ++p) ids[b * stride + (p - from)] = (uint32_t)p;
        }
        // A sentinel in the output shows a row nobody wrote.
        const std::vector<float> fill(nq * qw, std::numeric_limits<float>::quiet_NaN());
        auto ib = g.adopt(ids.data(), ids.size() * 4), ob = g.alloc(nq * qw * 4), sb = g.alloc(nq * qw * 4);
        g.write(*ob, 0, fill.data(), fill.size() * 4);
        g.write(*sb, 0, fill.data(), fill.size() * 4);
        const std::string at = std::to_string(n_head) + " heads over " + std::to_string(n_head_kv) + ", 256 wide, 256 rows after " + std::to_string(length) + ": ";
        gpu_take_launches(g);
        g.sparse_attention({qb.get(), 0}, 0, &view, 1, {ib.get(), 0}, stride, {ob.get(), 0}, n_head, n_head_kv, dim, 1, 1, whole);
        const std::vector<float> routed = read(g, *ob, nq * qw);
        const auto ran = gpu_take_launches(g);
        size_t tile = 0, vec = 0;
        for (const auto& [name, n] : ran) {
            if (name.rfind("llmx_attention_tile", 0) == 0) tile += n;
            if (name.rfind("llmx_sparse_attention_vec", 0) == 0) vec += n;
        }
        require(tile == (taken ? 1u : 0u), at + "the rows under the dense limit run one launch of the causal tile");
        require((taken < nq) == (vec > 0), at + "the sparse kernels run exactly where a row sees more than the dense limit");
        g.sparse_attention({qb.get(), 0}, 0, &view, 1, {ib.get(), 0}, stride, {sb.get(), 0}, n_head, n_head_kv, dim, 1, 1, 0);
        const std::vector<float> sparse = read(g, *sb, nq * qw);
        gpu_take_launches(g);
        require(std::memcmp(routed.data() + taken * qw, sparse.data() + taken * qw, (nq - taken) * qw * 4) == 0, at + "rows past the dense limit have the bits of the call without it");
        // The double softmax over each row's named positions; the error is in units of 1e-5 of the values' largest magnitude (1).
        double worst = 0.0, worst_sparse = 0.0;
        size_t worst_row = 0;
        std::string edge;
        for (size_t b = 0; b < nq; ++b) {
            if ((length != 2048 || n_head_kv != 2) && b >= 40 && b + 1 < nq) continue;
            const size_t seen = length + b + 1, from = seen > whole ? seen - whole : 0, n = seen - from;
            double err = 0.0, err_sparse = 0.0;
            std::vector<double> s(n);
            for (int h = 0; h < n_head; ++h) {
                const int kvh = h / (n_head / n_head_kv);
                const float* qr = q.data() + b * qw + (size_t)h * dim;
                double mx = -1e300;
                for (size_t t = 0; t < n; ++t) {
                    const float* kr = keys.data() + (from + t) * kvw + (size_t)kvh * dim;
                    double d = 0.0;
                    for (int e = 0; e < dim; ++e) d += (double)qr[e] * kr[e];
                    s[t] = d / 16.0;
                    mx = std::max(mx, s[t]);
                }
                double sum = 0.0;
                for (double& x : s) sum += (x = std::exp(x - mx));
                for (int e = 0; e < dim; ++e) {
                    double a = 0.0;
                    for (size_t t = 0; t < n; ++t) a += s[t] * vals[(from + t) * kvw + (size_t)kvh * dim + e];
                    const size_t i = b * qw + (size_t)h * dim + e;
                    const double want = a / sum;
                    err = std::max(err, std::isnan(routed[i]) ? 1e30 : std::fabs(routed[i] - want) / 1e-5);
                    err_sparse = std::max(err_sparse, std::fabs(sparse[i] - want) / 1e-5);
                }
            }
            if (err > worst) worst = err, worst_row = b;
            worst_sparse = std::max(worst_sparse, err_sparse);
            if (b + 2 >= taken && b <= taken + 1) {
                char line[120];
                std::snprintf(line, sizeof(line), " row %zu (%zu keys) %.3f [sparse %.3f]", b, seen, err, err_sparse);
                edge += line;
            }
        }
        std::printf("  sparse_dense_mixed %d/%d after %zu: worst %.3f at row %zu, sparse call worst %.3f;%s\n", n_head, n_head_kv, length, worst, worst_row, worst_sparse, edge.c_str());
        char what[200];
        std::snprintf(what, sizeof(what), "every row is within 1e-5 of a double softmax over its named positions, worst %.3f of it at row %zu", worst, worst_row);
        require(worst <= 1.0, at + what);
        seq.abort();
    }
}

// On an MI50 every layer's values start 68 KB past its keys modulo the 128 KB its memory channels repeat after, at each growth and shape, and every layer's keys and values hold what was written before a growth.
void values_apart_from_keys(Backend& g) {
    if (gpu_caps(g).device.find("MI60 / MI50") == std::string::npos) return;
    const auto at = [&](const Buffer& b) { return dynamic_cast<GpuTestHooks&>(g).address(b); };
    bool apart = true, kept = true;
    for (const auto& [heads, dim] : std::vector<std::pair<size_t, size_t>>{{8, 128}, {16, 128}, {4, 256}, {5, 64}})
        for (const auto& [kt, vt] : {std::pair(KVType::f16, KVType::f16), std::pair(KVType::f32, KVType::f32), std::pair(KVType::f32, KVType::f16)}) {
            auto st = g.kv_alloc(3, heads, dim, 4096, kt, vt);
            auto& s = dynamic_cast<BlockKVStorage&>(*st);
            std::vector<std::vector<uint8_t>> before(2 * s.layers());
            for (size_t id : {size_t(0), size_t(1), size_t(9), s.max_blocks() - 1}) {
                s.ensure(id);
                for (size_t l = 0; l < s.layers(); ++l)
                    apart = apart && (at(*s.v_buffer(l)) - at(*s.k_buffer(l))) % (128 << 10) == 68 << 10;
                // Each side is filled whole before any is read again, so sides that overlap show.
                for (size_t side = 0; side < before.size(); ++side) {
                    Buffer& b = side % 2 ? *s.v_buffer(side / 2) : *s.k_buffer(side / 2);
                    std::vector<uint8_t> now(b.size());
                    g.read(b, 0, now.data(), now.size());
                    kept = kept && std::equal(before[side].begin(), before[side].end(), now.begin()) && std::all_of(now.begin() + (std::ptrdiff_t)before[side].size(), now.end(), [](uint8_t x) { return !x; });
                    before[side].resize(now.size());
                    for (size_t i = 0; i < now.size(); ++i) before[side][i] = (uint8_t)(i * 31 + id + 1 + 37 * side);
                }
                for (size_t side = 0; side < before.size(); ++side) g.write(side % 2 ? *s.v_buffer(side / 2) : *s.k_buffer(side / 2), 0, before[side].data(), before[side].size());
                for (size_t side = 0; side < before.size(); ++side) {
                    std::vector<uint8_t> now(before[side].size());
                    g.read(side % 2 ? *s.v_buffer(side / 2) : *s.k_buffer(side / 2), 0, now.data(), now.size());
                    kept = kept && now == before[side];
                }
            }
        }
    require(kept, "every layer's keys and values survive every growth and new blocks read as zeros");
    require(apart, "every layer's values start 68 KB past its keys in the MI50's channel period");
}

// The fused norm_rope_kv against its twin under --kernels generic, the base's ops one at a time: q, k and both KV sides bit for bit, two sequences after histories, f32 and f16 caches, with and without the norms' weights.
void fused_norm_rope_kv(Backend& g) {
    const size_t n_head = 8, n_head_kv = 2, dim = 128, half = dim / 2, qw = n_head * dim, kvw = n_head_kv * dim, ctx = 256;
    const std::vector<float> cosv = row_classes::values(ctx * half, 51), sinv = row_classes::values(ctx * half, 52);
    const std::vector<float> qwt = row_classes::values(dim, 53), kwt = row_classes::values(dim, 54);
    bool ok = true;
    for (KVType kt : {KVType::f32, KVType::f16})
        for (bool weighted : {true, false})
            for (size_t hist : {size_t(0), size_t(61)}) {
                const size_t rows = 3;
                const std::vector<float> q = row_classes::values(rows * 2 * qw, 55, 3.0f), k = row_classes::values(rows * 2 * kvw, 56, 3.0f),
                                         v = row_classes::values(rows * 2 * kvw, 57);
                auto cb = g.adopt(cosv.data(), cosv.size() * 4), sb = g.adopt(sinv.data(), sinv.size() * 4);
                auto qwb = g.adopt(qwt.data(), qwt.size() * 4), kwb = g.adopt(kwt.data(), kwt.size() * 4);
                std::vector<float> outs[2][2];
                std::vector<uint8_t> caches[2][2];
                for (int fused = 0; fused < 2; ++fused) {
                    auto qb = g.adopt(q.data(), q.size() * 4), kb = g.adopt(k.data(), k.size() * 4), vb = g.adopt(v.data(), v.size() * 4);
                    auto st = g.kv_alloc(1, n_head_kv, dim, 512, kt, kt);
                    infer::BlockPool pool;
                    pool.configure(st->max_blocks());
                    infer::KVSequence s1(&pool, g.kv_layout().block_tokens), s2(&pool, g.kv_layout().block_tokens);
                    if (hist) {
                        for (infer::KVSequence* s : {&s1, &s2}) {
                            s->prepare(hist);
                            s->commit();
                        }
                    }
                    s1.prepare(rows);
                    s2.prepare(rows);
                    const KVView views[2] = {s1.view(st.get()), s2.view(st.get())};
                    std::vector<uint32_t> pos(rows * 2);
                    for (size_t r = 0; r < pos.size(); ++r) pos[r] = (uint32_t)(hist + r % rows + 7 * (r / rows));
                    const Backend::RopeArgs rope{{cb.get(), 0}, {sb.get(), 0}, half, pos.data(), 1e-6f};
                    const CSlice qn = weighted ? CSlice{qwb.get(), 0} : CSlice{}, kn = weighted ? CSlice{kwb.get(), 0} : CSlice{};
                    // Under --kernels generic the call, the twin of rope_kv:0, runs the norm-ropes and then the write.
                    gpu_take_launches(g);
                    g.generic_kernels(!fused);
                    g.norm_rope_kv({qb.get(), 0}, qw, n_head, qn, {kb.get(), 0}, {vb.get(), 0}, kvw, n_head_kv, kn, rope, rows * 2, 0, views, 2);
                    g.generic_kernels(false);
                    const auto ran = gpu_take_launches(g);
                    ok = ok && (fused ? ran.size() == 1 && ran.count("llmx_norm_rope_kv") : ran.count("llmx_norm_rope") && ran.count("llmx_kv_write") && !ran.count("llmx_norm_rope_kv"));
                    outs[fused][0] = read(g, *qb, q.size());
                    outs[fused][1] = read(g, *kb, k.size());
                    auto* bs = dynamic_cast<BlockKVStorage*>(st.get());
                    for (int side = 0; side < 2; ++side) {
                        const Buffer& buf = side ? *bs->v_buffer(0) : *bs->k_buffer(0);
                        caches[fused][side].resize(buf.size());
                        g.read(buf, 0, caches[fused][side].data(), buf.size());
                    }
                    s1.abort();
                    s2.abort();
                }
                ok = ok && same(outs[0][0], outs[1][0]) && same(outs[0][1], outs[1][1]) && caches[0][0] == caches[1][0] && caches[0][1] == caches[1][1];
            }
    require(ok, "the fused norm_rope_kv gives q, k and both KV sides of the ops one at a time, bit for bit");
}

// Fused norm_rope_kv_aux against its twin under --kernels generic, the base's separate norm_rope_partial + kv_write + write_aux: bit for bit on Q, K, IQ, KV caches, and auxiliary storage, in one launch.
void fused_norm_rope_kv_aux(Backend& g) {
    const size_t n_head = 8, n_head_kv = 1, dim = 256, n_head_iq = 4, iq_dim = 128, rope_dim = 64, half = rope_dim / 2, aux_w = 128, ctx = 256;
    const size_t qw = n_head * dim, raw_w = 2 * qw, kvw = n_head_kv * dim, iqw = n_head_iq * iq_dim;
    const std::vector<float> cosv = row_classes::values(ctx * half, 61), sinv = row_classes::values(ctx * half, 62);
    const std::vector<float> qwt = row_classes::values(dim, 63), kwt = row_classes::values(dim, 64), iqwt = row_classes::values(iq_dim, 65);
    bool ok = true;
    for (KVType kt : {KVType::f16, KVType::f32})
        for (bool with_iq : {false, true})
            for (size_t rows_each : {size_t(1), size_t(3)}) {
                const size_t total = rows_each * 2;
                const std::vector<float> raw = row_classes::values(total * raw_w, 66, 3.0f), k = row_classes::values(total * kvw, 67, 3.0f),
                                         v = row_classes::values(total * kvw, 68), iq = row_classes::values(total * iqw, 69, 3.0f),
                                         aux = row_classes::values(total * aux_w, 70);
                auto cb = g.adopt(cosv.data(), cosv.size() * 4), sb = g.adopt(sinv.data(), sinv.size() * 4);
                auto qwb = g.adopt(qwt.data(), qwt.size() * 4), kwb = g.adopt(kwt.data(), kwt.size() * 4), iqwb = g.adopt(iqwt.data(), iqwt.size() * 4);
                std::vector<float> outs[2][3];
                std::vector<uint8_t> caches[2][3];
                for (int fused = 0; fused < 2; ++fused) {
                    auto rawb = g.adopt(raw.data(), raw.size() * 4), qb = g.alloc(total * qw * 4);
                    auto kb = g.adopt(k.data(), k.size() * 4), vb = g.adopt(v.data(), v.size() * 4);
                    auto iqb = g.adopt(iq.data(), iq.size() * 4), auxb = g.adopt(aux.data(), aux.size() * 4);
                    auto st = g.kv_alloc(1, n_head_kv, dim, 512, kt, kt, {aux_w}, {AuxiliaryPool{4, aux_w}});
                    infer::BlockPool pool;
                    pool.configure(st->max_blocks());
                    infer::KVSequence s1(&pool, g.kv_layout().block_tokens), s2(&pool, g.kv_layout().block_tokens);
                    for (infer::KVSequence* s : {&s1, &s2}) { s->prepare(19); s->commit(); }
                    s1.prepare(rows_each); s2.prepare(rows_each);
                    const KVView views[2] = {s1.view(st.get()), s2.view(st.get())};
                    std::vector<uint32_t> pos(total);
                    for (size_t r = 0; r < total; ++r) pos[r] = (uint32_t)(19 + r % rows_each + 5 * (r / rows_each));
                    const Backend::NormRopeKvAux arg{
                        {qb.get(), 0}, {rawb.get(), 0}, raw_w, 2 * dim, n_head, dim, {qwb.get(), 0},
                        {kb.get(), 0}, {vb.get(), 0}, n_head_kv, {kwb.get(), 0},
                        with_iq ? Slice{iqb.get(), 0} : Slice{}, with_iq ? n_head_iq : size_t(0), iq_dim, with_iq ? CSlice{iqwb.get(), 0} : CSlice{},
                        {auxb.get(), 0}, rope_dim, 1e-6f, {cb.get(), 0}, {sb.get(), 0}, pos.data(), RopeStreams{}};
                    // Under --kernels generic the call, the twin of rope_kv_aux:0, runs the norm-ropes and then the write.
                    gpu_take_launches(g);
                    g.generic_kernels(!fused);
                    g.norm_rope_kv_aux(arg, total, 0, views, 2);
                    g.generic_kernels(false);
                    const auto ran = gpu_take_launches(g);
                    if (fused)
                        ok = ok && ran.count("llmx_norm_rope_kv_aux") && ran.at("llmx_norm_rope_kv_aux") == 1 && !ran.count("llmx_norm_rope") && !ran.count("llmx_kv_write");
                    else ok = ok && ran.count("llmx_norm_rope") && ran.count("llmx_kv_write") && !ran.count("llmx_norm_rope_kv_aux");
                    outs[fused][0] = read(g, *qb, total * qw);
                    outs[fused][1] = read(g, *kb, total * kvw);
                    outs[fused][2] = read(g, *iqb, total * iqw);
                    auto* bs = dynamic_cast<BlockKVStorage*>(st.get());
                    for (int side = 0; side < 3; ++side) {
                        const Buffer& buf = side == 0 ? *bs->k_buffer(0) : side == 1 ? *bs->v_buffer(0) : *bs->auxiliary_buffer(0);
                        caches[fused][side].resize(buf.size());
                        g.read(buf, 0, caches[fused][side].data(), buf.size());
                    }
                    s1.abort(); s2.abort();
                }
                ok = ok && same(outs[0][0], outs[1][0]) && same(outs[0][1], outs[1][1]) && same(outs[0][2], outs[1][2]) &&
                     caches[0][0] == caches[1][0] && caches[0][1] == caches[1][1] && caches[0][2] == caches[1][2];
            }
    require(ok, "the fused norm_rope_kv_aux matches separate norm_rope_partial + kv_write + auxiliary bit for bit in one launch");
}

// Grouped one-row BF16 matmul_group against separate matmul calls: bit for bit in one llmx_matmul_group_bf16 launch.
void grouped_bf16_1row_bits(Backend& g) {
    const size_t nin = 2048, n0 = 512, n1 = 128;
    const std::vector<float> xv = row_classes::values(nin, 81), w0f = row_classes::values(n0 * nin, 82), w1f = row_classes::values(n1 * nin, 83);
    std::vector<uint16_t> w0(n0 * nin), w1(n1 * nin);
    for (size_t i = 0; i < w0.size(); ++i) w0[i] = f32_to_bf16(w0f[i]);
    for (size_t i = 0; i < w1.size(); ++i) w1[i] = f32_to_bf16(w1f[i]);
    auto xb = g.adopt(xv.data(), xv.size() * 4), w0b = g.adopt(w0.data(), w0.size() * 2), w1b = g.adopt(w1.data(), w1.size() * 2);
    auto y0a = g.alloc(n0 * 4), y1a = g.alloc(n1 * 4), y0b = g.alloc(n0 * 4), y1b = g.alloc(n1 * 4);
    const WeightView wv0{quant::GGML_TYPE_BF16, {w0b.get(), 0}}, wv1{quant::GGML_TYPE_BF16, {w1b.get(), 0}};
    g.matmul(wv0, {xb.get(), 0}, {y0a.get(), 0}, nin, n0, 1, {}, Dtype::int8);
    g.matmul(wv1, {xb.get(), 0}, {y1a.get(), 0}, nin, n1, 1, {}, Dtype::int8);
    gpu_take_launches(g);
    g.matmul_group({{wv0, {y0b.get(), 0}, n0}, {wv1, {y1b.get(), 0}, n1}}, {xb.get(), 0}, nin, 1, {}, Dtype::int8);
    const auto ran = gpu_take_launches(g);
    const bool ok = ran.count("llmx_matmul_group_bf16") && ran.at("llmx_matmul_group_bf16") == 1 && !ran.count("llmx_matmul_bf16") &&
                    same(read(g, *y0a, n0), read(g, *y0b, n0)) && same(read(g, *y1a, n1), read(g, *y1b, n1));
    require(ok, "one-row BF16 matmul_group matches separate matmul calls bit for bit in one launch");
}

// Attention's output twin: a product of the output gives the bits of a product of its copy, whose twin llmx_twin8 or llmx_twin16 makes, at one split and at several, and with a row on the tile kernel, which writes none.
void attention_twins(Backend& g, Dtype dt) {
    const int n_head = 8, n_head_kv = 2, head_dim = 128;
    const size_t qw = (size_t)n_head * head_dim, kvw = (size_t)n_head_kv * head_dim, nout = 40;
    const std::vector<uint8_t> m = q8_matrix(qw, nout, 61);
    auto mb = g.adopt(m.data(), m.size());
    const WeightView wv{quant::GGML_TYPE_Q8_0, {mb.get(), 0}};
    bool ok = true;
    struct Case { size_t hist, rows, extent; };
    for (const Case cs : {Case{10, 1, 1}, Case{200, 1, 1}, Case{200, 3, 1}, Case{70, 5, 5}, Case{70, 40, 40}}) {
        const size_t rows = cs.rows, all = cs.hist + rows;
        const std::vector<float> keys = row_classes::values(all * kvw, 62), vals = row_classes::values(all * kvw, 63), q = row_classes::values(rows * qw, 64, 4.0f);
        auto kb = g.adopt(keys.data(), keys.size() * 4), vb = g.adopt(vals.data(), vals.size() * 4), qb = g.adopt(q.data(), q.size() * 4);
        auto ob = g.alloc(rows * qw * 4), cb = g.alloc(rows * qw * 4), y = g.alloc(nout * rows * 4), yc = g.alloc(nout * rows * 4);
        auto st = g.kv_alloc(1, n_head_kv, head_dim, 512, KVType::f16, KVType::f16);
        infer::BlockPool pool;
        pool.configure(st->max_blocks());
        infer::KVSequence s(&pool, g.kv_layout().block_tokens);
        s.prepare(all);
        KVView v = s.view(st.get());
        g.kv_write(0, &v, 1, {kb.get(), 0}, {vb.get(), 0});
        v.length = cs.hist;
        v.nq = rows;
        v.extent = cs.extent;
        const RowRun run[1] = {{rows, cs.extent}};
        g.attention({qb.get(), 0}, 0, &v, 1, {ob.get(), 0}, n_head, n_head_kv, head_dim);
        g.matmul(wv, {ob.get(), 0}, {y.get(), 0}, qw, nout, rows, {run, 1}, dt);
        g.copy(*cb, 0, *ob, 0, rows * qw * 4);
        g.matmul(wv, {cb.get(), 0}, {yc.get(), 0}, qw, nout, rows, {run, 1}, dt);
        ok = ok && same(read(g, *y, nout * rows), read(g, *yc, nout * rows));
        s.abort();
    }
    require(ok, std::string(dt == Dtype::int8 ? "8-bit" : "16-bit") + ": a product of attention's output gives the bits of a product of its copy");
}

// Gated attention, which writes no twin of the ungated output, gives attention then sigmoid_mul bit for bit with their kernels up to the twin's layout, the gate read in place from a q-and-gate row as qwen35 lays it.
void gated_attention_bits(Backend& g, Dtype dt) {
    const int n_head = 8, n_head_kv = 2, head_dim = 256;
    const size_t D = head_dim, qw = (size_t)n_head * D, kvw = (size_t)n_head_kv * D, nout = 40;
    const std::vector<uint8_t> m = q8_matrix(qw, nout, 71);
    auto mb = g.adopt(m.data(), m.size());
    const WeightView wv{quant::GGML_TYPE_Q8_0, {mb.get(), 0}};
    // Producers write the twin class the last product read, so one product in dt first starts both arms of the first case in that class.
    {
        const std::vector<float> x = row_classes::values(qw, 70);
        const RowRun one[1] = {{1, 1}};
        auto xb = g.adopt(x.data(), x.size() * 4), yb = g.alloc(nout * 4);
        g.matmul(wv, {xb.get(), 0}, {yb.get(), 0}, qw, nout, 1, {one, 1}, dt);
        read(g, *yb, nout);
    }
    struct Case { size_t hist, rows, extent; };
    for (const Case cs : {Case{10, 1, 1}, Case{200, 1, 1}, Case{200, 3, 1}, Case{70, 5, 5}, Case{70, 40, 40}}) {
        const size_t rows = cs.rows, all = cs.hist + rows;
        const std::vector<float> keys = row_classes::values(all * kvw, 72), vals = row_classes::values(all * kvw, 73), q = row_classes::values(rows * qw, 74, 4.0f),
                                 r = row_classes::values(rows * 2 * qw, 75, 6.0f);
        auto kb = g.adopt(keys.data(), keys.size() * 4), vb = g.adopt(vals.data(), vals.size() * 4), qb = g.adopt(q.data(), q.size() * 4), rb = g.adopt(r.data(), r.size() * 4);
        auto st = g.kv_alloc(1, n_head_kv, D, 512, KVType::f16, KVType::f16);
        infer::BlockPool pool;
        pool.configure(st->max_blocks());
        infer::KVSequence s(&pool, g.kv_layout().block_tokens);
        s.prepare(all);
        KVView v = s.view(st.get());
        g.kv_write(0, &v, 1, {kb.get(), 0}, {vb.get(), 0});
        v.length = cs.hist;
        v.nq = rows;
        v.extent = cs.extent;
        const RowRun run[1] = {{rows, cs.extent}};
        const CSlice gate{rb.get(), D};
        std::vector<float> outs[2], ys[2];
        std::map<std::string, size_t> ran[2];
        for (int arm = 0; arm < 2; ++arm) {
            auto ob = g.alloc(rows * qw * 4), y = g.alloc(nout * rows * 4);
            gpu_take_launches(g);
            if (arm == 0) {
                g.attention({qb.get(), 0}, 0, &v, 1, {ob.get(), 0}, n_head, n_head_kv, head_dim);
                g.sigmoid_mul({ob.get(), 0}, {ob.get(), 0}, gate, rows, n_head, D, 2 * qw, 2 * D, {run, 1});
            } else {
                g.gated_attention({qb.get(), 0}, 0, &v, 1, {ob.get(), 0}, n_head, n_head_kv, head_dim, {gate, rows, 2 * qw, 2 * D, {run, 1}});
            }
            g.matmul(wv, {ob.get(), 0}, {y.get(), 0}, qw, nout, rows, {run, 1}, dt);
            ran[arm] = gpu_take_launches(g);
            outs[arm] = read(g, *ob, rows * qw);
            ys[arm] = read(g, *y, nout * rows);
        }
        const std::string at = std::string(dt == Dtype::int8 ? "8-bit" : "16-bit") + ", history " + std::to_string(cs.hist) + ", rows " + std::to_string(rows);
        require(same(outs[0], outs[1]) && same(ys[0], ys[1]), at + ": gated attention gives the output and product of attention then sigmoid_mul");
        // Attention alone writes the output's twin, by the product's tile map where that map is not flat (twin_build), which the gated call leaves to the gate.
        // Only those four attention builds count as their map-free twins, and the run names them; every other kernel name must match as it is.
        const std::string mapped[] = {"llmx_attention_vec_major", "llmx_attention_vec256_major", "llmx_attention_vec_merge_major", "llmx_attention_vec_merge256_major"};
        std::map<std::string, size_t> plain;
        for (const auto& [k, n] : ran[0]) {
            const bool by_map = std::find(std::begin(mapped), std::end(mapped), k) != std::end(mapped);
            if (by_map) std::cout << "backend-rocm: gated attention, " << at << ": attention wrote its twin by the map in " << k << "\n";
            plain[by_map ? k.substr(0, k.size() - 6) : k] += n;
        }
        require(plain == ran[1], at + ": gated attention launches the kernels of attention then sigmoid_mul, up to attention's twin map");
        s.abort();
    }
}

// The largest |got - want| / (1 + |want|), infinite where a value is NaN or the sizes differ.
double worst_rel(const std::vector<float>& got, const std::vector<float>& want) {
    if (got.size() != want.size()) return INFINITY;
    double worst = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double e = std::fabs((double)got[i] - want[i]) / (1.0 + std::fabs((double)want[i]));
        if (!(e <= worst)) worst = std::isnan(e) ? INFINITY : e;
    }
    return worst;
}

// The gated attention layer against the base's four calls bit for bit; a row of the shared kernel against F32 CPU and llmx_attention_gated256 at the bound of attention's value sums (docs/PRECISION.md), its cache bit for bit.
// A shared row alone has the bits it has beside others; Hq over Hkv is the heads that share a tile, and `cells` keeps every case, the cache types beside the cases the shared kernel takes, or those alone.
enum class GatedCells { all, types, shared };
void gated_attention_layer_bits(Backend& g, Backend& cpu, Dtype dt, size_t Hq, size_t Hkv, GatedCells cells = GatedCells::all) {
    const size_t D = 256, qw = Hq * D, kvw = Hkv * D, nout = 40, ctx = 16640;
    const std::vector<uint8_t> m = q8_matrix(qw, nout, 81);
    const std::vector<float> cosv = row_classes::values(ctx * D / 2, 82), sinv = row_classes::values(ctx * D / 2, 83), qwt = row_classes::values(D, 84), kwt = row_classes::values(D, 85);
    constexpr double kBound = 4e-6;
    const KVType f16 = KVType::f16, f32 = KVType::f32;
    size_t& profile_from = gpu_profile(g).gated_shared_from;
    const size_t keep_from = profile_from;
    uint32_t& units = gpu_caps(g).compute_units;
    const uint32_t keep_units = units;
    double worst_cpu = 0.0, worst_one = 0.0;
    // `from` lowers gated_shared_from for a case, so a length of one tile reaches the shared kernel, on a device whose profile never takes it as well.
    // A one-tile row comes first: its one part never merges over a counter that is not zero, where a longer row's early merge can set it back to zero.
    struct Case { size_t hist, rows, views, rope; KVType kt, vt; bool apart = false; size_t from = 0, units = 0; };
    // `units` sets the compute units the rows shared are dealt to; 65 tiles wrap at each of them.
    const Case cases[] = {{40, 1, 1, 64, f16, f16, false, 1}, {4096, 1, 1, 64, f16, f16, false, 0, 1}, {4096, 1, 1, 64, f16, f16, false, 0, 8}, {4096, 1, 1, 64, f16, f16, false, 0, 64}, {4096, 1, 1, 64, f16, f16, false, 0, 128},
                          // 5, 6, 7, 8 and 13 parts: every count of records past the end in the merge's loop of four.
                          {319, 1, 1, 64, f16, f16, false, 1, 64}, {383, 1, 1, 64, f16, f16, false, 1, 64}, {447, 1, 1, 64, f16, f16, false, 1, 64}, {511, 1, 1, 64, f16, f16, false, 1, 64}, {831, 1, 1, 64, f16, f16, false, 1, 64},
                          {0, 1, 1, 64, f16, f16}, {31, 1, 1, 64, f16, f16}, {32, 1, 1, 64, f32, f32}, {32, 1, 1, 256, f16, f16}, {223, 1, 1, 64, f16, f16}, {40, 3, 1, 64, f16, f16},
                          {40, 1, 2, 64, f16, f16}, {40, 1, 1, 64, f16, f16, true}, {2047, 1, 1, 64, f16, f16}, {2048, 1, 1, 64, f32, f16}, {2048, 1, 1, 64, f16, f32}, {4095, 1, 1, 64, f32, f32},
                          {4095, 1, 1, 64, f32, f16}, {4095, 1, 1, 64, f16, f32}, {16384, 1, 1, 64, f32, f32}, {2048, 1, 1, 64, f16, f16}, {2049, 1, 1, 64, f16, f16}, {2079, 1, 1, 64, f16, f16},
                          {2110, 1, 1, 64, f16, f16}, {2111, 1, 1, 64, f16, f16}, {2112, 1, 1, 64, f16, f16}, {4094, 1, 1, 64, f16, f16}, {4095, 1, 1, 64, f16, f16}, {16382, 1, 1, 64, f16, f16},
                          {16383, 1, 1, 64, f16, f16}, {16384, 1, 1, 64, f16, f16}, {2046, 3, 1, 64, f16, f16}, {2045, 4, 1, 64, f16, f16}, {2110, 3, 1, 64, f16, f16}, {2111, 1, 2, 64, f16, f16},
                          {2110, 4, 2, 64, f16, f16}, {2045, 4, 2, 64, f16, f16}, {0, 1, 1, 64, f16, f16, false, 1}, {1, 1, 1, 64, f16, f16, false, 1}, {48, 1, 1, 64, f16, f16, false, 1},
                          {62, 1, 1, 64, f16, f16, false, 1}, {63, 1, 1, 64, f16, f16, false, 1}, {64, 1, 1, 64, f16, f16, false, 1}, {100, 1, 1, 64, f16, f16, false, 1}, {127, 1, 1, 64, f16, f16, false, 1}};
    for (const Case& cs : cases) {
        const size_t rows = cs.rows * cs.views;
        const size_t from = cs.from ? cs.from : keep_from;
        const size_t shared_rows = cs.kt != f16 || cs.vt != f16 || cs.rope != 64 || cs.apart || cs.hist + cs.rows < from ? 0 : cs.views * std::min(cs.rows, cs.hist + cs.rows + 1 - from);
        if (!shared_rows && (cs.units || cells == GatedCells::shared || (cells == GatedCells::types && cs.kt == f16 && cs.vt == f16))) continue;
        const bool fits = cs.rows == 1 && cs.views == 1 && !cs.apart;
        // Other inputs for the call that fills the scratch, and keys past the row that its sums must not read.
        const std::vector<float> dr = row_classes::values(rows * 2 * qw, 92, 5.0f), dk = row_classes::values(rows * kvw, 93, 3.0f), dv = row_classes::values(rows * kvw, 94, 7.0f);
        const std::vector<float> past = row_classes::values((cs.rows + 1) * kvw, 95, 60.0f), poison(rows * qw, NAN);
        const std::vector<float> hk = row_classes::values(std::max<size_t>(cs.hist, 1) * kvw, 86), hv = row_classes::values(std::max<size_t>(cs.hist, 1) * kvw, 87);
        const std::vector<float> r = row_classes::values(rows * 2 * qw, 88, 4.0f), k = row_classes::values(rows * kvw, 89, 3.0f), v = row_classes::values(rows * kvw, 90);
        const std::vector<float> ga = row_classes::values(rows * qw, 91);
        std::vector<uint32_t> pos(rows);
        for (size_t i = 0; i < rows; ++i) pos[i] = (uint32_t)(cs.hist + i % cs.rows);
        std::vector<RowRun> run;
        for (size_t i = 0; i < cs.views; ++i) run.push_back({(i + 1) * cs.rows, cs.rows});
        // Arms: the base's calls, the layer, F32 CPU, the layer a row at a time, and that without the shared kernel.
        std::vector<float> outs[5], ys[5];
        std::vector<uint8_t> caches[5][2];
        std::map<std::string, size_t> ran[5];
        for (int arm = 0; arm < (shared_rows ? 5 : 2); ++arm) {
            Backend& b = arm == 2 ? cpu : g;
            profile_from = arm == 4 ? SIZE_MAX : from;
            auto cb = b.adopt(cosv.data(), cosv.size() * 4), sb = b.adopt(sinv.data(), sinv.size() * 4), qwb = b.adopt(qwt.data(), qwt.size() * 4), kwb = b.adopt(kwt.data(), kwt.size() * 4);
            auto mb = b.adopt(m.data(), m.size());
            const WeightView wv{quant::GGML_TYPE_Q8_0, {mb.get(), 0}};
            // The four calls norm and rotate k in place, and the CPU adopts the caller's memory, so each arm has its own k.
            std::vector<float> own_k = k;
            auto rb = b.adopt(r.data(), r.size() * 4), kb = b.adopt(own_k.data(), own_k.size() * 4), vb = b.adopt(v.data(), v.size() * 4);
            auto gb = b.adopt(ga.data(), ga.size() * 4);
            auto qb = b.alloc(rows * qw * 4), ob = b.alloc(rows * qw * 4), y = b.alloc(nout * rows * 4);
            auto st = b.kv_alloc(1, Hkv, D, ctx, cs.kt, cs.vt);
            infer::BlockPool pool;
            pool.configure(st->max_blocks());
            std::vector<std::unique_ptr<infer::KVSequence>> seqs;
            std::vector<KVView> views;
            for (size_t i = 0; i < cs.views; ++i) {
                seqs.push_back(std::make_unique<infer::KVSequence>(&pool, b.kv_layout().block_tokens));
                if (cs.hist) {
                    seqs[i]->prepare(cs.hist);
                    const KVView hview = seqs[i]->view(st.get());
                    auto hkb = b.adopt(hk.data(), cs.hist * kvw * 4), hvb = b.adopt(hv.data(), cs.hist * kvw * 4);
                    b.kv_write(0, &hview, 1, {hkb.get(), 0}, {hvb.get(), 0});
                    seqs[i]->commit();
                }
                seqs[i]->prepare(cs.rows + 1);
            }
            for (auto& sq : seqs) {
                KVView view = sq->view(st.get());
                auto pb = b.adopt(past.data(), past.size() * 4);
                b.kv_write(0, &view, 1, {pb.get(), 0}, {pb.get(), 0});
                view.nq = cs.rows;
                views.push_back(view);
            }
            const Backend::GatedLayer in{{qb.get(), 0}, {rb.get(), 0}, {kb.get(), 0}, {vb.get(), 0}, cs.rope, {qwb.get(), 0}, {kwb.get(), 0}, 1e-6f, {cb.get(), 0}, {sb.get(), 0}, pos.data(), {}};
            const Backend::OutputGate gate = cs.apart ? Backend::OutputGate{{gb.get(), 0}, rows, qw, D, {run.data(), run.size()}} : Backend::OutputGate{{rb.get(), D}, rows, 2 * qw, 2 * D, {run.data(), run.size()}};
            // Scratch, q slots and the new slots hold another call's values and the output NaN, so nothing left from an equal call can pass for this one's.
            std::vector<float> own_dk = dk;
            if (cs.units && shared_rows && (arm == 1 || arm == 3)) units = (uint32_t)cs.units;
            if (arm != 2 && shared_rows) {
                auto drb = b.adopt(dr.data(), dr.size() * 4), dkb = b.adopt(own_dk.data(), own_dk.size() * 4), dvb = b.adopt(dv.data(), dv.size() * 4), dob = b.alloc(rows * qw * 4);
                const Backend::GatedLayer other{{qb.get(), 0}, {drb.get(), 0}, {dkb.get(), 0}, {dvb.get(), 0}, cs.rope, {qwb.get(), 0}, {kwb.get(), 0}, 1e-6f, {cb.get(), 0}, {sb.get(), 0}, pos.data(), {}};
                b.gated_attention_layer(other, 0, views.data(), views.size(), {dob.get(), 0}, (int)Hq, (int)Hkv, (int)D, Backend::OutputGate{{drb.get(), D}, rows, 2 * qw, 2 * D, {run.data(), run.size()}});
                read(b, *dob, rows * qw);
            }
            b.write(*ob, 0, poison.data(), poison.size() * 4);
            gpu_take_launches(g);
            if (arm >= 3) {
                for (size_t i = 0; i < rows; ++i) {
                    KVView one = views[i / cs.rows];
                    one.length += i % cs.rows;
                    one.nq = 1;
                    const RowRun single{1, 1};
                    const Backend::GatedLayer part{{qb.get(), i * qw}, {rb.get(), i * 2 * qw}, {kb.get(), i * kvw}, {vb.get(), i * kvw}, cs.rope, {qwb.get(), 0}, {kwb.get(), 0}, 1e-6f, {cb.get(), 0}, {sb.get(), 0}, pos.data() + i, {}};
                    b.gated_attention_layer(part, 0, &one, 1, {ob.get(), i * qw}, (int)Hq, (int)Hkv, (int)D, Backend::OutputGate{{rb.get(), i * 2 * qw + D}, 1, 2 * qw, 2 * D, {&single, 1}});
                }
            } else if (arm != 1) b.Backend::gated_attention_layer(in, 0, views.data(), views.size(), {ob.get(), 0}, (int)Hq, (int)Hkv, (int)D, gate);
            else b.gated_attention_layer(in, 0, views.data(), views.size(), {ob.get(), 0}, (int)Hq, (int)Hkv, (int)D, gate);
            if (shared_rows && (arm == 1 || arm == 3)) {
                const std::array<size_t, 3> scratch = rocm_gated_shared_scratch(g, Hq);
                require(scratch[0] && scratch[1] % 64 == 0, "the shared gated row's slots start on 64 bytes, heads " + std::to_string(Hq) + "/" + std::to_string(Hkv));
                require(scratch[2] <= 64 && scratch[2] == std::min<size_t>(units, 64), "the shared gated row takes a part a compute unit and never more than 64, at " + std::to_string(units) + " units");
            }
            units = keep_units;
            b.matmul(wv, {ob.get(), 0}, {y.get(), 0}, qw, nout, rows, {run.data(), run.size()}, dt);
            ran[arm] = gpu_take_launches(g);
            outs[arm] = read(b, *ob, rows * qw);
            ys[arm] = read(b, *y, nout * rows);
            if (arm == 1 && shared_rows) {
                auto fresh = b.adopt(outs[1].data(), outs[1].size() * 4), y2 = b.alloc(nout * rows * 4);
                b.matmul(wv, {fresh.get(), 0}, {y2.get(), 0}, qw, nout, rows, {run.data(), run.size()}, dt);
                require(same(ys[1], read(b, *y2, nout * rows)), "the gated attention layer's twin is its output's own, history " + std::to_string(cs.hist));
            }
            for (auto& sq : seqs) sq->abort();
            if (arm == 2) continue;
            auto* bs = dynamic_cast<BlockKVStorage*>(st.get());
            for (int side = 0; side < 2; ++side) {
                const Buffer& buf = side ? *bs->v_buffer(0) : *bs->k_buffer(0);
                caches[arm][side].resize(buf.size());
                b.read(buf, 0, caches[arm][side].data(), buf.size());
            }
        }
        profile_from = keep_from;
        const std::string at = std::string(dt == Dtype::int8 ? "8-bit" : "16-bit") + (cs.units ? ", units " + std::to_string(cs.units) : "") + (cs.kt == f32 ? ", f32 keys" : ", f16 keys") + (cs.vt == f32 ? ", f32 values" : ", f16 values") + ", heads " + std::to_string(Hq) + "/" + std::to_string(Hkv) + ", history " + std::to_string(cs.hist) +
                               ", rows " + std::to_string(cs.rows) + ", views " + std::to_string(cs.views) + ", rope " + std::to_string(cs.rope) + (cs.apart ? ", gate apart" : "");
        if (shared_rows) {
            require(same(outs[1], outs[3]) && same(ys[1], ys[3]), at + ": each gated attention row alone has the bits it has beside others");
            require(caches[1][0] == caches[3][0] && caches[1][1] == caches[3][1], at + ": rows alone write the cache they write together");
            const size_t alone = ran[3].count("llmx_attention_gated_shared256") ? ran[3].at("llmx_attention_gated_shared256") : 0;
            require(alone == shared_rows, at + ": the rows alone run in the kernel they run in together");
        }
        if (shared_rows) {
            const double to_cpu = worst_rel(outs[1], outs[2]), to_one = std::max(worst_rel(outs[1], outs[4]), worst_rel(outs[3], outs[4])), one_cpu = worst_rel(outs[4], outs[2]);
            worst_cpu = std::max(worst_cpu, to_cpu), worst_one = std::max(worst_one, to_one);
            std::printf("shared row %s: to F32 CPU %.3g, to gated256 %.3g, gated256 to F32 CPU %.3g\n", at.c_str(), to_cpu, to_one, one_cpu);
            require(to_cpu <= kBound, at + ": the shared gated attention row against F32 CPU");
            require(to_one <= kBound, at + ": the shared gated attention row, beside others and alone, against llmx_attention_gated256");
            require(caches[4][0] == caches[1][0] && caches[4][1] == caches[1][1], at + ": llmx_attention_gated256 writes the cache the shared kernel writes");
            require(!ran[4].count("llmx_attention_gated_shared256") && ran[4].count("llmx_attention_gated256") && ran[4].at("llmx_attention_gated256") == rows, at + ": the reference rows run in llmx_attention_gated256");
        }
        else require(same(outs[0], outs[1]) && same(ys[0], ys[1]), at + ": the gated attention layer gives the output and product of its four calls");
        require(caches[0][0] == caches[1][0] && caches[0][1] == caches[1][1], at + ": every K and V slot is that of the four calls");
        const size_t one = ran[1].count("llmx_attention_gated256") ? ran[1].at("llmx_attention_gated256") : 0;
        const size_t shared = ran[1].count("llmx_attention_gated_shared256") ? ran[1].at("llmx_attention_gated_shared256") : 0;
        require(shared == shared_rows, at + ": each row of gated_shared_from positions runs in llmx_attention_gated_shared256, every other in none");
        if (shared_rows) require(one == rows - shared_rows, at + ": the shorter rows beside them run in llmx_attention_gated256");
        else if (fits) require(one == 1, at + ": a decode row runs in llmx_attention_gated256");
        else require(one == 0 && ran[0] == ran[1], at + ": several rows, views or a gate apart take the four calls");
    }
    std::printf("shared rows, heads %zu/%zu: largest error to F32 CPU %.3g, to gated256 %.3g, bound %.3g\n", Hq, Hkv, worst_cpu, worst_one, kBound);
}

// One decode row of the gated layer behind a history written as it is: q head h is 16 in element 200 + h alone, so a key's score is that element of it, and the gates of 0 halve the output, which holds NaN before.
// `k` is the history's keys and `v` the values of the history and the new token, whose own key has none of the q heads' elements and scores 0; the row's output and its product with a Q8_0 matrix.
std::array<std::vector<float>, 2> gated_picked_row(Backend& g, size_t Hq, size_t Hkv, const std::vector<float>& k, const std::vector<float>& v, Dtype dt) {
    const size_t D = 256, kvw = Hkv * D, hist = k.size() / kvw, nout = 40;
    const std::vector<uint8_t> m = q8_matrix(Hq * D, nout, 81);
    const std::vector<float> ones(D, 1.0f), zeros(D, 0.0f), poison(Hq * D, NAN);
    std::vector<float> r(2 * Hq * D, 0.0f), knew(kvw, 0.0f);
    for (size_t h = 0; h < Hq; ++h) r[h * 2 * D + 200 + h] = 1.0f;
    for (size_t h = 0; h < Hkv; ++h) knew[h * D + 100] = 1.0f;
    auto cb = g.adopt(ones.data(), D * 4), sb = g.adopt(zeros.data(), D * 4), wb = g.adopt(ones.data(), D * 4), rb = g.adopt(r.data(), r.size() * 4), kb = g.adopt(knew.data(), kvw * 4);
    auto vb = g.adopt(v.data() + hist * kvw, kvw * 4), mb = g.adopt(m.data(), m.size()), qb = g.alloc(Hq * D * 4), ob = g.alloc(Hq * D * 4), yb = g.alloc(nout * 4);
    auto st = g.kv_alloc(1, Hkv, D, hist + 64, KVType::f16, KVType::f16);
    infer::BlockPool pool;
    pool.configure(st->max_blocks());
    infer::KVSequence seq(&pool, g.kv_layout().block_tokens);
    if (hist) {
        seq.prepare(hist);
        const KVView before = seq.view(st.get());
        auto hkb = g.adopt(k.data(), hist * kvw * 4), hvb = g.adopt(v.data(), hist * kvw * 4);
        g.kv_write(0, &before, 1, {hkb.get(), 0}, {hvb.get(), 0});
        seq.commit();
    }
    seq.prepare(1);
    const KVView view = seq.view(st.get());
    const uint32_t pos = 0;
    const RowRun one{1, 1};
    g.write(*ob, 0, poison.data(), poison.size() * 4);
    g.gated_attention_layer({{qb.get(), 0}, {rb.get(), 0}, {kb.get(), 0}, {vb.get(), 0}, 64, {wb.get(), 0}, {wb.get(), 0}, 0.0f, {cb.get(), 0}, {sb.get(), 0}, &pos, {}}, 0, &view, 1, {ob.get(), 0},
                            (int)Hq, (int)Hkv, (int)D, Backend::OutputGate{{rb.get(), D}, 1, 2 * Hq * D, 2 * D, {&one, 1}});
    g.matmul({quant::GGML_TYPE_Q8_0, {mb.get(), 0}}, {ob.get(), 0}, {yb.get(), 0}, Hq * D, nout, 1, {&one, 1}, dt);
    std::array<std::vector<float>, 2> got{read(g, *ob, Hq * D), read(g, *yb, nout)};
    seq.abort();
    return got;
}

// A shared gated row, llmx_attention_gated256 with its merge and the sums themselves have the same bits where every sum is exact in any order: a key weighs 1 or 0, as its score is 0 or -200, and the values are whole numbers of 1 to 32.
// The keys of weight 1 are a power of two and differ by q head, picked by no period, so a key of a wrong weight, a tile taken twice and a part left out each show as a whole number.
void gated_shared_exact_sums(Backend& g, Dtype dt, size_t Hq, size_t Hkv) {
    const size_t D = 256;
    size_t& from = gpu_profile(g).gated_shared_from;
    uint32_t& units = gpu_caps(g).compute_units;
    const size_t keep_from = from;
    const uint32_t keep_units = units;
    struct Case { size_t hist; uint32_t units; };
    const Case cases[] = {{40, 0}, {4096, 1}, {4096, 8}, {4096, 64}, {4096, 128}, {319, 64}, {383, 64}, {447, 64}, {511, 64}, {831, 64}, {0, 0}, {1, 0}, {48, 0}, {62, 0}, {63, 0}, {64, 0}, {100, 0}, {127, 0},
                          {2048, 0}, {2079, 0}, {2110, 0}, {2111, 0}, {2112, 0}, {4095, 0}, {16382, 0}, {16383, 0}, {16384, 0}};
    for (const Case& cs : cases) {
        const size_t n = cs.hist + 1;
        size_t live = 1;
        while (live * 4 <= n) live *= 2;
        std::vector<float> k(cs.hist * Hkv * D, 0.0f), v(n * Hkv * D);
        for (size_t i = 0; i < v.size(); ++i) v[i] = (float)(((uint32_t)i * 2654435761u >> 27) + 1);
        std::vector<float> want(Hq * D);
        for (size_t h = 0; h < Hq; ++h) {
            const size_t kvh = h / (Hq / Hkv);
            const std::vector<float> rank = row_classes::values(cs.hist, (uint32_t)(200 + h));
            std::vector<uint32_t> order(cs.hist);
            for (size_t t = 0; t < cs.hist; ++t) order[t] = (uint32_t)t;
            std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return rank[a] < rank[b]; });
            for (size_t i = live - 1; i < cs.hist; ++i) k[(order[i] * Hkv + kvh) * D + 200 + h] = -200.0f;
            order.resize(live - 1);
            order.push_back((uint32_t)cs.hist);
            for (size_t e = 0; e < D; ++e) {
                double sum = 0.0;
                for (const uint32_t t : order) sum += v[(t * Hkv + kvh) * D + e];
                want[h * D + e] = (float)(0.5 * sum / (double)live);
            }
        }
        const std::string at = "heads " + std::to_string(Hq) + "/" + std::to_string(Hkv) + ", " + std::to_string(n) + " positions" + (cs.units ? ", units " + std::to_string(cs.units) : "");
        std::array<std::vector<float>, 2> got[2];
        for (int split = 0; split < 2; ++split) {
            from = split ? SIZE_MAX : 1, units = cs.units && !split ? cs.units : keep_units;
            gpu_take_launches(g);
            got[split] = gated_picked_row(g, Hq, Hkv, k, v, dt);
            from = keep_from, units = keep_units;
            const auto ran = gpu_take_launches(g);
            require(ran.count("llmx_attention_gated_shared256") == (split ? 0u : 1u) && ran.count("llmx_attention_gated256") == (split ? 1u : 0u), at + ": the exact sums run in the kernel their arm names");
            require(same(got[split][0], want), at + (split ? ": llmx_attention_gated256 gives the exact sums" : ": the shared gated row gives the exact sums"));
        }
        require(same(got[0][1], got[1][1]), at + ": the shared gated row's twin has the split's bits on exact sums");
    }
}

// A shared gated row and then a row in splits below gated_shared_from on one backend keep one scratch, at a unit count whose shared bytes are below the 64 splits'.
void gated_shared_regrow() {
    BackendPtr own = make_rocm_backend(used[0]);
    Backend& b = *own;
    if (gpu_profile(b).gated_shared_from == SIZE_MAX) return;
    gpu_caps(b).compute_units = 60;
    const size_t D = 256, Hq = 8, Hkv = 2, qw = Hq * D, kvw = Hkv * D, ctx = 4096;
    const auto adopt = [&](size_t n, uint32_t seed) {
        const std::vector<float> v = row_classes::values(n, seed);
        auto p = b.alloc(n * 4);
        b.write(*p, 0, v.data(), n * 4);
        return p;
    };
    auto c = adopt(ctx * D / 2, 1), s = adopt(ctx * D / 2, 2), qn = adopt(D, 3), kn = adopt(D, 4), r = adopt(2 * qw, 5), k = adopt(kvw, 6), v = adopt(kvw, 7), q = b.alloc(qw * 4), o = b.alloc(qw * 4);
    auto st = b.kv_alloc(1, Hkv, D, ctx, KVType::f16, KVType::f16);
    infer::BlockPool pool;
    pool.configure(st->max_blocks());
    infer::KVSequence seq(&pool, b.kv_layout().block_tokens);
    std::array<size_t, 2> at{};
    const auto row = [&](size_t hist, const char* kernel) {
        KVView view = seq.view(st.get());
        view.length = hist;
        view.nq = view.extent = 1;
        const uint32_t pos = (uint32_t)hist;
        const RowRun run{1, 1};
        const Backend::GatedLayer in{{q.get(), 0}, {r.get(), 0}, {k.get(), 0}, {v.get(), 0}, 64, {qn.get(), 0}, {kn.get(), 0}, 1e-6f, {c.get(), 0}, {s.get(), 0}, &pos, {}};
        gpu_take_launches(b);
        b.gated_attention_layer(in, 0, &view, 1, {o.get(), 0}, (int)Hq, (int)Hkv, (int)D, Backend::OutputGate{{r.get(), D}, 1, 2 * qw, 2 * D, {&run, 1}});
        require(gpu_take_launches(b).count(kernel), std::string("the scratch check's row runs in ") + kernel);
        return rocm_gated_shared_scratch(b, Hq)[0];
    };
    seq.prepare(2101);
    const KVView whole = seq.view(st.get());
    auto hist = adopt(2101 * kvw, 8);
    b.kv_write(0, &whole, 1, {hist.get(), 0}, {hist.get(), 0});
    at[0] = row(2100, "llmx_attention_gated_shared256");
    at[1] = row(std::min<size_t>(1500, gpu_profile(b).gated_shared_from - 2), "llmx_attention_gated_merge256");
    read(b, *o, qw);
    seq.abort();
    require(at[0] && at[0] == at[1], "a row in splits after a shared gated row keeps the scratch");
}

// The head ratios the shared row is held at, its int8 twins and an odd count of kv heads among them.
void gated_attention_layers(Backend& g, Backend& c) {
    for (const Dtype dt : {Dtype::f16, Dtype::int8}) gated_attention_layer_bits(g, c, dt, 8, 2), gated_attention_layer_bits(g, c, dt, 12, 2);
    for (const size_t h : {4, 16}) gated_attention_layer_bits(g, c, Dtype::f16, h, 2, GatedCells::types), gated_attention_layer_bits(g, c, Dtype::int8, h, 2, GatedCells::shared);
    gated_attention_layer_bits(g, c, Dtype::f16, 8, 1, GatedCells::types), gated_attention_layer_bits(g, c, Dtype::int8, 8, 1, GatedCells::shared);
    gated_attention_layer_bits(g, c, Dtype::f16, 6, 2, GatedCells::shared), gated_attention_layer_bits(g, c, Dtype::f16, 12, 3, GatedCells::shared);
    for (const size_t h : {4, 8, 12, 16}) gated_shared_exact_sums(g, Dtype::f16, h, 2);
    gated_shared_exact_sums(g, Dtype::int8, 8, 2), gated_shared_exact_sums(g, Dtype::int8, 8, 1), gated_shared_exact_sums(g, Dtype::f16, 6, 2), gated_shared_exact_sums(g, Dtype::f16, 12, 3);
    gated_shared_regrow();
}

// Every pair of extents of one class gives the same bits, through a matmul and through attention after a history (row_classes.hpp's shapes).
// Prompts shorter than the profile's prompt_rows_below take the decode row builds with the one-column call's bits, and from it the tile, a run-less call by its rows' count (cases in docs/TESTS.md, backend-rocm).
void prompt_crossover(Backend& g) {
    DeviceProfile& profile = gpu_profile(g);
    const size_t keep = profile.prompt_rows_below, from = 9, nout = 300;
    profile.prompt_rows_below = 2;
    require(g.row_class(2) != g.row_class(1) && g.row_class(8) == g.row_class(9), "at prompt_rows_below 2 a prompt of 2 to 9 rows is one tile class");
    profile.prompt_rows_below = from;
    require(g.row_class(from - 1) != g.row_class(from) && g.row_class(from - 1) == g.row_class(2) && g.row_class(from - 1) != g.row_class(1), "the crossover's two sides are classes of their own, never a generated token's");
    const auto tiles = [](const std::map<std::string, size_t>& ran) {
        size_t n = 0;
        for (const auto& [k, v] : ran) n += k.rfind("llmx_q8_0_tile", 0) == 0 ? v : 0;
        return n;
    };
    for (Dtype dt : {Dtype::int8, Dtype::f16})
        for (size_t nin : {size_t(1024), size_t(1056)}) {
            const std::string what = std::string(dt == Dtype::int8 ? "int8" : "f16") + ", rows " + std::to_string(nin) + " wide";
            const size_t cols = 14 + (from - 1) + from;
            const std::vector<uint8_t> w = q8_matrix(nin, nout, 61);
            const std::vector<float> x = row_classes::values(cols * nin, 62);
            auto wb = g.adopt(w.data(), w.size()), xb = g.adopt(x.data(), x.size() * 4), y = g.alloc(nout * cols * 4), y1 = g.alloc(nout * cols * 4);
            const WeightView wv{quant::GGML_TYPE_Q8_0, {wb.get(), 0}};
            std::vector<float> one(nout * cols);
            for (size_t c = 0; c < cols; ++c) {
                const RowRun rr{1, 1};
                g.matmul(wv, {xb.get(), c * nin}, {y1.get(), 0}, nin, nout, 1, {&rr, 1}, dt);
                const std::vector<float> r = read(g, *y1, nout);
                std::copy(r.begin(), r.end(), one.begin() + std::ptrdiff_t(c * nout));
            }
            // 14 decode columns, a prompt of from - 1 rows across the chunk edge, then a prompt of `from` rows on the tile.
            const RowRun runs[3] = {{14, 1}, {14 + from - 1, from - 1}, {cols, from}};
            gpu_take_launches(g);
            g.matmul(wv, {xb.get(), 0}, {y.get(), 0}, nin, nout, cols, {runs, 3}, dt);
            const auto ran = gpu_take_launches(g);
            const std::vector<float> mixed = read(g, *y, nout * cols);
            const size_t short_end = 14 + from - 1;
            require(std::memcmp(mixed.data(), one.data(), nout * short_end * 4) == 0, what + ": decode columns and a short prompt across a chunk edge have the one-column bits");
            const RowRun alone{from, from};
            g.matmul(wv, {xb.get(), short_end * nin}, {y1.get(), 0}, nin, nout, from, {&alone, 1}, dt);
            require(std::memcmp(read(g, *y1, nout * from).data(), mixed.data() + short_end * nout, nout * from * 4) == 0, what + ": a prompt at the crossover in a mixed call has its bits alone");
            require(tiles(ran) == 1, what + ": a mixed call launches the tile once, for the prompt at the crossover");
            // Run-less calls: below the crossover each row a column, from it the tile with the bits it gives at prompt_rows_below 2.
            for (size_t rows = 2; rows <= 16; ++rows) {
                gpu_take_launches(g);
                g.matmul(wv, {xb.get(), 0}, {y.get(), 0}, nin, nout, rows, {}, dt);
                const auto r = gpu_take_launches(g);
                const std::string at = what + ", a run-less call of " + std::to_string(rows) + " rows";
                if (rows < from) {
                    require(tiles(r) == 0 && std::memcmp(read(g, *y, nout * rows).data(), one.data(), nout * rows * 4) == 0, at + " takes the row builds with the one-column bits");
                } else {
                    const std::vector<float> now = read(g, *y, nout * rows);
                    profile.prompt_rows_below = 2;
                    g.matmul(wv, {xb.get(), 0}, {y.get(), 0}, nin, nout, rows, {}, dt);
                    profile.prompt_rows_below = from;
                    require(tiles(r) == 1 && std::memcmp(now.data(), read(g, *y, nout * rows).data(), nout * rows * 4) == 0, at + " takes the tile with the bits it has at prompt_rows_below 2");
                }
            }
            // A norm's twin read by a short prompt's product: once a product has read one, the norm writes it and the product makes none.
            const std::vector<float> nw = row_classes::values(nin, 63);
            auto nb = g.adopt(nw.data(), nw.size() * 4), ob = g.alloc(5 * nin * 4);
            const RowRun five{5, 5};
            size_t twins = 0;
            for (int pass = 0; pass < 2; ++pass) {
                g.rms_norm_rows({ob.get(), 0}, {xb.get(), 0}, {nb.get(), 0}, 5, nin, nin, 1e-6f, {&five, 1});
                gpu_take_launches(g);
                g.matmul(wv, {ob.get(), 0}, {y.get(), 0}, nin, nout, 5, {&five, 1}, dt);
                twins = 0;
                for (const auto& [k, v] : gpu_take_launches(g)) twins += k.rfind("llmx_twin", 0) == 0 ? v : 0;
            }
            require(twins == 0, what + ": a short prompt's product reads its norm's twin without making one");
        }
    // Products of two rows at the extents about the crossover: one class, one set of bits.
    std::vector<std::vector<float>> out;
    std::vector<size_t> extents;
    const std::vector<uint8_t> w = q8_matrix(1024, 64, 64);
    const std::vector<float> x = row_classes::values(2 * 1024, 65);
    auto wb = g.adopt(w.data(), w.size()), xb = g.adopt(x.data(), x.size() * 4), y = g.alloc(64 * 2 * 4);
    for (size_t e = 2; e <= from + 2; ++e) {
        const RowRun rr{2, e};
        g.matmul({quant::GGML_TYPE_Q8_0, {wb.get(), 0}}, {xb.get(), 0}, {y.get(), 0}, 1024, 64, 2, {&rr, 1}, Dtype::int8);
        out.push_back(read(g, *y, 64 * 2));
    }
    bool ok = true;
    for (size_t i = 0; i < out.size(); ++i)
        for (size_t j = i + 1; j < out.size(); ++j)
            if (g.row_class(i + 2) == g.row_class(j + 2)) ok = ok && same(out[i], out[j]);
    require(ok, "extents of one class about the crossover give one set of bits");
    profile.prompt_rows_below = keep;
}

void classes(Backend& g) {
    require(g.row_class(1) != g.row_class(2), "a generated token is a class of its own");
    size_t pairs = 0;
    const size_t rows = 4, nout = 64;
    for (size_t nin : {size_t(256), size_t(4096)}) {
        const std::vector<float> w = row_classes::values(nin * nout, 71), x = row_classes::values(rows * nin, 72);
        auto wb = g.adopt(w.data(), w.size() * 4), xb = g.adopt(x.data(), x.size() * 4), y = g.alloc(rows * nout * 4);
        std::vector<std::vector<float>> out;
        for (size_t e : row_classes::kExtents) {
            const RowRun run[1] = {{rows, e}};
            g.matmul({quant::GGML_TYPE_F32, {wb.get(), 0}}, {xb.get(), 0}, {y.get(), 0}, nin, nout, rows, {run, 1}, Dtype::f32);
            out.push_back(read(g, *y, rows * nout));
        }
        pairs += row_classes::same_within_classes(g, out, "an F32 matmul, rows " + std::to_string(nin) + " wide");
    }
    // Attention of four query rows after a 70-token history at each extent, on both sides of the attention tile's threshold: rows of one class give the same bits.
    const int n_head = 4, n_head_kv = 2, head_dim = 128;
    const size_t hist = 70, qw = (size_t)n_head * head_dim, kvw = (size_t)n_head_kv * head_dim;
    const std::vector<float> keys = row_classes::values((hist + rows) * kvw, 79), vals = row_classes::values((hist + rows) * kvw, 80);
    const std::vector<float> q = row_classes::values(rows * qw, 81, 4.0f);
    auto kb = g.adopt(keys.data(), keys.size() * 4), vb = g.adopt(vals.data(), vals.size() * 4), qb = g.adopt(q.data(), q.size() * 4);
    auto ob = g.alloc(rows * qw * 4);
    auto st = g.kv_alloc(1, n_head_kv, head_dim, 512, KVType::f16, KVType::f16);
    infer::BlockPool pool;
    pool.configure(st->max_blocks());
    std::vector<std::vector<float>> att;
    for (size_t e : row_classes::kExtents) {
        infer::KVSequence seq(&pool, g.kv_layout().block_tokens);
        seq.prepare(hist);
        const KVView h = seq.view(st.get());
        g.kv_write(0, &h, 1, {kb.get(), 0}, {vb.get(), 0});
        seq.commit();
        seq.prepare(rows);
        KVView v = seq.view(st.get());
        v.extent = e;
        g.kv_write(0, &v, 1, {kb.get(), hist * kvw}, {vb.get(), hist * kvw});
        g.attention({qb.get(), 0}, 0, &v, 1, {ob.get(), 0}, n_head, n_head_kv, head_dim);
        att.push_back(read(g, *ob, rows * qw));
        seq.abort();
    }
    const size_t att_pairs = row_classes::same_within_classes(g, att, "attention");
    require(att_pairs > 0, "the attention row-class check compared pairs");
    pairs += att_pairs;
    require(pairs > 0, "the row-class check compared pairs");
}

// pass_arg and runs: 9000 decode steps of two layers, each reading its own rows, their pass values at the same places each step and their kernels in graph runs, give at the last step a fresh backend's bits.
void pass_args(Backend& g) {
    const int n_head = 4, n_head_kv = 2, head_dim = 128;
    const size_t steps = 9000, qw = (size_t)n_head * head_dim, kvw = (size_t)n_head_kv * head_dim;
    const std::vector<float> keys = row_classes::values(steps * kvw, 91), vals = row_classes::values(steps * kvw, 92), q = row_classes::values(qw, 93, 4.0f);
    std::vector<std::vector<float>> out;
    for (int fresh = 0; fresh < 2; ++fresh) {
        BackendPtr own = fresh ? rocm_backend(0) : nullptr;
        Backend& b = fresh ? *own : g;
        auto kb = b.adopt(keys.data(), keys.size() * 4), vb = b.adopt(vals.data(), vals.size() * 4), qb = b.adopt(q.data(), q.size() * 4);
        auto ob = b.alloc(2 * qw * 4), xb = b.alloc(qw * 4);
        auto st = b.kv_alloc(2, n_head_kv, head_dim, steps, KVType::f16, KVType::f16);
        infer::BlockPool pool;
        pool.configure(st->max_blocks());
        infer::KVSequence s(&pool, b.kv_layout().block_tokens);
        if (!fresh) {
            (void)b.take_runs();
            for (size_t t = 0; t < steps; ++t) {
                s.prepare(1);
                const KVView v = s.view(st.get());
                for (size_t l = 0; l < 2; ++l) {
                    for (int k = 0; k < 32; ++k) b.add({xb.get(), 0}, {qb.get(), 0}, qw);   // a scratch row, so the pass holds runs of kMinRun kernels
                    b.kv_write(l, &v, 1, {kb.get(), t * kvw}, {vb.get(), t * kvw});
                    b.attention({qb.get(), 0}, l, &v, 1, {ob.get(), l * qw}, n_head, n_head_kv, head_dim);
                }
                s.commit();
                (void)b.submit();
            }
            const auto runs = b.take_runs();
            std::printf("  runs over %zu steps: %zu launched, %zu built\n", steps, runs.first, runs.second);
            require(runs.first > 0, "the steps' kernels launch in runs");
        } else {
            s.prepare(steps);
            KVView v = s.view(st.get());
            for (size_t l = 0; l < 2; ++l) b.kv_write(l, &v, 1, {kb.get(), 0}, {vb.get(), 0});
            v.length = steps - 1;
            v.nq = 1;
            for (size_t l = 0; l < 2; ++l) b.attention({qb.get(), 0}, l, &v, 1, {ob.get(), l * qw}, n_head, n_head_kv, head_dim);
        }
        out.push_back(read(b, *ob, 2 * qw));
    }
    require(same(out[0], out[1]), "attention after 9000 decode steps of two layers, its pass values at the same places and its kernels in runs, gives a fresh backend's bits");
}

// Runs launched again: 256 decode steps of two layers over the same input rows differ only in their pass values, which sit at the same places each step.
// So their runs are built only where the history's blocks or splits change the kernels' arguments.
void run_repeats(Backend& g) {
    const int n_head = 4, n_head_kv = 2, head_dim = 128;
    const size_t steps = 256, qw = (size_t)n_head * head_dim, kvw = (size_t)n_head_kv * head_dim;
    const std::vector<float> keys = row_classes::values(kvw, 97), vals = row_classes::values(kvw, 98), q = row_classes::values(qw, 99, 4.0f);
    auto kb = g.adopt(keys.data(), keys.size() * 4), vb = g.adopt(vals.data(), vals.size() * 4), qb = g.adopt(q.data(), q.size() * 4);
    auto ob = g.alloc(2 * qw * 4);
    auto st = g.kv_alloc(2, n_head_kv, head_dim, steps, KVType::f16, KVType::f16);
    infer::BlockPool pool;
    pool.configure(st->max_blocks());
    infer::KVSequence s(&pool, g.kv_layout().block_tokens);
    g.sync();
    (void)g.take_runs();
    for (size_t t = 0; t < steps; ++t) {
        s.prepare(1);
        const KVView v = s.view(st.get());
        for (size_t l = 0; l < 2; ++l) {
            for (int k = 0; k < 32; ++k) g.add({ob.get(), l * qw}, {qb.get(), 0}, qw);   // past the first chunk, a run of kMinRun kernels
            g.kv_write(l, &v, 1, {kb.get(), 0}, {vb.get(), 0});
            g.attention({qb.get(), 0}, l, &v, 1, {ob.get(), l * qw}, n_head, n_head_kv, head_dim);
        }
        s.commit();
        (void)g.submit();
    }
    g.sync();
    const auto runs = g.take_runs();
    std::printf("  runs over %zu steps of fixed rows: %zu launched, %zu built\n", steps, runs.first, runs.second);
    require(runs.first >= steps && runs.second * 8 < runs.first, "decode steps that differ only in their pass values launch their runs again rather than build them");
}

// 512 decode steps of a gated attention layer from an empty history, each in a run with the adds before it, build a run only for each power of two of the length's splits.
// The length's own splits change every 32 tokens and its blocks every 64; neither may reach the kernels' grid or argument bytes, or a long decode rebuilds its runs past the cache's kRuns.
void gated_run_repeats(Backend& g, size_t start, size_t keys) {
    const size_t Hq = 8, Hkv = 2, D = 256, qw = Hq * D, kvw = Hkv * D, steps = 512, rope = 64, ctx = start + steps;
    const std::vector<float> cosv = row_classes::values(ctx * rope / 2, 101), sinv = row_classes::values(ctx * rope / 2, 102), qwt = row_classes::values(D, 103), kwt = row_classes::values(D, 104);
    const std::vector<float> r = row_classes::values(2 * qw, 105, 4.0f), k = row_classes::values(kvw, 106, 3.0f), v = row_classes::values(kvw, 107);
    auto cb = g.adopt(cosv.data(), cosv.size() * 4), sb = g.adopt(sinv.data(), sinv.size() * 4), qwb = g.adopt(qwt.data(), qwt.size() * 4), kwb = g.adopt(kwt.data(), kwt.size() * 4);
    auto rb = g.adopt(r.data(), r.size() * 4), kb = g.adopt(k.data(), k.size() * 4), vb = g.adopt(v.data(), v.size() * 4);
    auto qb = g.alloc(qw * 4), ob = g.alloc(qw * 4), xb = g.alloc(qw * 4);
    auto st = g.kv_alloc(1, Hkv, D, ctx, KVType::f16, KVType::f16);
    // Backed whole, as a server's cache is, so no growth copy cuts a step's run.
    st->back_all();
    infer::BlockPool pool;
    pool.configure(st->max_blocks());
    infer::KVSequence s(&pool, g.kv_layout().block_tokens);
    if (start) s.prepare(start), s.commit();
    const RowRun run{1, 1};
    // The scratch stands before the count, as a loaded model's does, since a growth's zero fill cuts one step's run.
    PassWidths widths;
    widths.rows = 1, widths.heads = Hq, widths.head_dim = D, widths.dense_attention = true, widths.context = ctx;
    g.reserve_scratch(widths);
    g.sync();
    (void)g.memory_available();   // frees the execs earlier checks dropped
    (void)g.take_runs();
    (void)gpu_take_launches(g);
    (void)g.take_kernel_paths();
    for (size_t t = 0; t < steps; ++t) {
        s.prepare(1);
        const KVView view = s.view(st.get());
        const uint32_t pos = (uint32_t)(start + t);
        for (int a = 0; a < 40; ++a) g.add({xb.get(), 0}, {qb.get(), 0}, qw);   // past the first chunk, a run of kMinRun kernels
        const Backend::GatedLayer in{{qb.get(), 0}, {rb.get(), 0}, {kb.get(), 0}, {vb.get(), 0}, rope, {qwb.get(), 0}, {kwb.get(), 0}, 1e-6f, {cb.get(), 0}, {sb.get(), 0}, &pos, {}};
        g.gated_attention_layer(in, 0, &view, 1, {ob.get(), 0}, (int)Hq, (int)Hkv, (int)D, Backend::OutputGate{{rb.get(), D}, 1, 2 * qw, 2 * D, {&run, 1}});
        s.commit();
        (void)g.submit();
        (void)g.memory_available();   // the destroy of an exec this step dropped ends here, so no step's build is put off beside it
    }
    g.sync();
    const auto runs = g.take_runs();
    // Two runs a step: the first chunk of adds, one key, then the rest with the layer, one key a power of two of the splits, 5 over 512 steps from none, and one key for every length of the shared kernel.
    // Only a key's first run launches one kernel at a time.
    const auto fallbacks = g.take_kernel_paths().fallbacks;
    const size_t put_off = fallbacks.count("run_build") ? fallbacks.at("run_build") : 0;
    std::printf("  gated attention runs over %zu decode steps from %zu: %zu launched, %zu built, %zu put off beside a destroy\n", steps, start, runs.first, runs.second, put_off);
    const size_t from = gpu_profile(g).gated_shared_from, want = start + steps < from ? 0 : start + 1 >= from ? steps : start + steps + 1 - from;
    const auto ran = gpu_take_launches(g);
    require((ran.count("llmx_attention_gated_shared256") ? ran.at("llmx_attention_gated_shared256") : 0) == want, "the decode steps past gated_shared_from run in llmx_attention_gated_shared256");
    require(runs.second <= keys, "decode steps of a gated attention layer build a run only where the power of two of the length's splits changes");
    require(!put_off, "no build of the gated decode steps is put off, since every destroy ends before the next step");
    require(runs.first + runs.second >= 2 * steps, "each gated decode step launches its two runs as graphs or builds them");
}

// Launches HIP was asked to make, and a refusal to give, read by the records check through the HIP call table.
int issued = 0;
bool refuse_launch = false;
decltype(HipFn::hipModuleLaunchKernel) issued_real = nullptr;
hipError_t issued_launch(hipFunction_t k, unsigned gx, unsigned gy, unsigned gz, unsigned tx, unsigned ty, unsigned tz, unsigned shared, hipStream_t s, void** args, void** extra) {
    ++issued;
    if (refuse_launch) return hipErrorInvalidValue;
    return issued_real(k, gx, gy, gz, tx, ty, tz, shared, s, args, extra);
}
// A run's kernels reach HIP as one graph launch (docs/src/backends-gpu.md, Runs): each graph's kernel nodes are counted at their adding, and a launch counts its exec's.
std::map<void*, int> graph_kernels, exec_kernels;
decltype(HipFn::hipGraphAddKernelNode) add_real = nullptr;
decltype(HipFn::hipGraphInstantiate) instantiate_real = nullptr;
decltype(HipFn::hipGraphLaunch) graph_launch_real = nullptr;
hipError_t counted_add(hipGraphNode_t* n, hipGraph_t g, const hipGraphNode_t* deps, size_t nd, const hipKernelNodeParams* p) {
    ++graph_kernels[g];
    return add_real(n, g, deps, nd, p);
}
hipError_t counted_instantiate(hipGraphExec_t* x, hipGraph_t g, hipGraphNode_t* at, char* log, size_t size) {
    const hipError_t e = instantiate_real(x, g, at, log, size);
    if (e == hipSuccess) exec_kernels[*x] = graph_kernels[g];
    graph_kernels.erase(g);
    return e;
}
hipError_t counted_graph_launch(hipGraphExec_t x, hipStream_t s) {
    issued += exec_kernels[x];
    return graph_launch_real(x, s);
}

// Held launches reach HIP at the profile's chunk or at a submission, and a decode of two layers through KV growth, copies and pass values gives the same bits at a chunk of 1 (every launch at once), 64 and 100000 (docs/TESTS.md, backend-rocm).
void records() {
    HipFn& f = hip();
    issued_real = f.hipModuleLaunchKernel;
    add_real = f.hipGraphAddKernelNode;
    instantiate_real = f.hipGraphInstantiate;
    graph_launch_real = f.hipGraphLaunch;
    f.hipGraphAddKernelNode = counted_add;
    f.hipGraphInstantiate = counted_instantiate;
    f.hipGraphLaunch = counted_graph_launch;
    {
        BackendPtr b = rocm_backend(0);
        auto x = b->alloc(4096);
        b->sync();
        gpu_profile(*b).dispatch_chunk = 8;
        f.hipModuleLaunchKernel = issued_launch;
        issued = 0;
        for (int i = 0; i < 7; ++i) b->add({x.get(), 0}, {x.get(), 0}, 1024);
        const int held = issued;
        b->add({x.get(), 0}, {x.get(), 0}, 1024);
        const int chunk = issued;
        for (int i = 0; i < 3; ++i) b->add({x.get(), 0}, {x.get(), 0}, 1024);
        const int before = issued;
        b->wait(b->submit());
        f.hipModuleLaunchKernel = issued_real;
        require(held == 0 && chunk == 8 && before == 8 && issued == 11, "held launches reached HIP other than at the chunk of 8 and the submission: " + std::to_string(held) + ", " + std::to_string(chunk) + ", " +
                                                                              std::to_string(before) + ", " + std::to_string(issued));
        // With nothing running, the first 32 held launches go at once and the rest at the profile's chunk.
        gpu_profile(*b).dispatch_chunk = 64;
        f.hipModuleLaunchKernel = issued_launch;
        issued = 0;
        for (int i = 0; i < 31; ++i) b->add({x.get(), 0}, {x.get(), 0}, 1024);
        const int idle_held = issued;
        b->add({x.get(), 0}, {x.get(), 0}, 1024);
        const int first = issued;
        for (int i = 0; i < 63; ++i) b->add({x.get(), 0}, {x.get(), 0}, 1024);
        const int rest = issued;
        b->add({x.get(), 0}, {x.get(), 0}, 1024);
        const int full = issued;
        b->wait(b->submit());
        f.hipModuleLaunchKernel = issued_real;
        require(idle_held == 0 && first == 32 && rest == 32 && full == 96, "an idle device's held launches reached HIP other than at its first 32 and then the chunk of 64: " + std::to_string(idle_held) + ", " +
                                                                              std::to_string(first) + ", " + std::to_string(rest) + ", " + std::to_string(full));
        // A launch HIP refuses as it is issued throws naming its kernel, and the backend goes on.
        gpu_profile(*b).dispatch_chunk = 64;
        b->add({x.get(), 0}, {x.get(), 0}, 1024);
        f.hipModuleLaunchKernel = issued_launch;
        refuse_launch = true;
        std::string what;
        try {
            b->submit();
        } catch (const std::exception& e) {
            what = e.what();
        }
        refuse_launch = false;
        f.hipModuleLaunchKernel = issued_real;
        require(what.find("llmx_add") != std::string::npos, "a held launch HIP refused threw without its kernel's name: " + what);
        b->add({x.get(), 0}, {x.get(), 0}, 1024);
        require(!throws([&] { b->wait(b->submit()); }), "a backend whose held launch HIP refused did not go on");
    }
    f.hipGraphAddKernelNode = add_real;
    f.hipGraphInstantiate = instantiate_real;
    f.hipGraphLaunch = graph_launch_real;
    const int n_head = 4, n_head_kv = 2, head_dim = 128;
    const size_t steps = 300, qw = (size_t)n_head * head_dim, kvw = (size_t)n_head_kv * head_dim;
    const std::vector<float> keys = row_classes::values(steps * kvw, 94), vals = row_classes::values(steps * kvw, 95), q = row_classes::values(steps * qw, 96, 4.0f);
    std::vector<std::vector<float>> out;
    for (const uint32_t chunk : {1u, 64u, 100000u}) {
        BackendPtr b = rocm_backend(0);
        gpu_profile(*b).dispatch_chunk = chunk;
        auto kb = b->adopt(keys.data(), keys.size() * 4), vb = b->adopt(vals.data(), vals.size() * 4), qb = b->adopt(q.data(), q.size() * 4);
        auto ob = b->alloc(2 * qw * 4), all = b->alloc(steps * 2 * qw * 4);
        // The storage backs blocks as the history reaches them, so the decode crosses KV growth.
        auto st = b->kv_alloc(2, n_head_kv, head_dim, steps, KVType::f16, KVType::f16);
        infer::BlockPool pool;
        pool.configure(st->max_blocks());
        infer::KVSequence s(&pool, b->kv_layout().block_tokens);
        for (size_t t = 0; t < steps; ++t) {
            s.prepare(1);
            const KVView v = s.view(st.get());
            for (size_t l = 0; l < 2; ++l) {
                b->kv_write(l, &v, 1, {kb.get(), t * kvw}, {vb.get(), t * kvw});
                b->attention({qb.get(), t * qw}, l, &v, 1, {ob.get(), l * qw}, n_head, n_head_kv, head_dim);
            }
            b->copy(*all, t * 2 * qw * 4, *ob, 0, 2 * qw * 4);
            s.commit();
            if (t % 7 == 0) (void)b->submit();
        }
        out.push_back(read(*b, *all, steps * 2 * qw));
    }
    require(same(out[0], out[1]) && same(out[0], out[2]), "a decode of two layers held in chunks of 64 or 100000 is not its bits launched at once");
}

// A failure the device reports at a ticket's event is kept as the first cause: raise(t) before results are read in place, a read and the next launch throw it.
void failure() {
    BackendPtr g = rocm_backend(0);
    HipFn& f = hip();
    const auto query = f.hipEventQuery;
    auto buf = g->alloc(4096);
    const Ticket t = g->submit();
    f.hipEventQuery = [](hipEvent_t) { return hipErrorLaunchFailure; };
    g->wait(t);
    f.hipEventQuery = query;
    std::vector<float> got(1024);
    require(throws([&] { g->raise(t); }), "raise throws a failure the device reported at the ticket's event");
    require(throws([&] { g->read(*buf, 0, got.data(), 4096); }), "a read after the failure throws it");
    require(throws([&] { g->add({buf.get(), 0}, {buf.get(), 0}, 1024); }), "a launch after the failure throws it");
}

// Counts of the group sum's launches and copies, and a launch to drop, read by the collective checks through the HIP call table.
struct GroupCalls {
    int launches = 0, copies = 0, fail = 0;   // fail: the launch, counted from 1, that HIP refuses
    int late = 0;                             // late: the launch, counted from 1, that the host makes only after a stall
    std::vector<void*> areas;                 // every uncached allocation, in order
};
GroupCalls group_calls;
decltype(HipFn::hipModuleLaunchKernel) real_launch = nullptr;
decltype(HipFn::hipMemcpyAsync) real_copy = nullptr;
decltype(HipFn::hipExtMallocWithFlags) real_uncached = nullptr;
hipError_t counted_launch(hipFunction_t k, unsigned gx, unsigned gy, unsigned gz, unsigned tx, unsigned ty, unsigned tz, unsigned shared, hipStream_t s, void** args, void** extra) {
    if (++group_calls.launches == group_calls.fail) return hipErrorLaunchFailure;
    if (group_calls.launches == group_calls.late) std::this_thread::sleep_for(std::chrono::milliseconds(2500));
    return real_launch(k, gx, gy, gz, tx, ty, tz, shared, s, args, extra);
}
// Sums whose first member gives up: of the launches with a serving sum's deadline, the next `sums` pairs get 20 ms in place of its 30 s and their second launch comes 100 ms late.
struct LateSums {
    int sums = 0, planted = 0;
    bool second = false;
};
LateSums late_sums;
hipError_t late_sum_launch(hipFunction_t k, unsigned gx, unsigned gy, unsigned gz, unsigned tx, unsigned ty, unsigned tz, unsigned shared, hipStream_t s, void** args, void** extra) {
    struct SumArgs {
        const void *peers, *own, *out;
        unsigned long long n, cap;
        int members, rank, flags;
        unsigned long long timeout, tick;
    };
    static_assert(sizeof(SumArgs) == 72 && offsetof(SumArgs, rank) == 44 && offsetof(SumArgs, timeout) == 56, "llmx_group_sum's arguments (kernels/f32.gpu)");
    if (late_sums.second) {
        late_sums.second = false;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    } else if (late_sums.sums && extra && *(size_t*)extra[3] == sizeof(SumArgs)) {
        SumArgs a;
        std::memcpy(&a, extra[1], sizeof a);
        if (a.members == 2 && a.rank == 0 && a.tick && a.timeout == a.tick * 30000) {
            a.timeout = a.tick * 20;
            --late_sums.sums;
            ++late_sums.planted;
            late_sums.second = true;
            void* hurried[] = {extra[0], &a, extra[2], extra[3], extra[4]};
            return real_launch(k, gx, gy, gz, tx, ty, tz, shared, s, args, hurried);
        }
    }
    return real_launch(k, gx, gy, gz, tx, ty, tz, shared, s, args, extra);
}
hipError_t counted_copy(void* d, const void* s, size_t n, hipMemcpyKind kind, hipStream_t st) {
    ++group_calls.copies;
    return real_copy(d, s, n, kind, st);
}
hipError_t kept_uncached(void** p, size_t n, unsigned flags) {
    const hipError_t e = real_uncached(p, n, flags);
    if (e == hipSuccess) group_calls.areas.push_back(*p);
    return e;
}
hipError_t no_peer(int* can, int, int) {
    *can = 0;
    return hipSuccess;
}
decltype(HipFn::hipHostMalloc) real_pinned = nullptr;
// Refuses pinned host memory past 64 MiB, which a full pass's staging asks for and nothing else of a sum.
hipError_t little_pinned(void** p, size_t n, unsigned flags) { return n > size_t(64) << 20 ? hipErrorOutOfMemory : real_pinned(p, n, flags); }
int streams_made = 0;   // stream creations while the queues check counts them
decltype(HipFn::hipStreamCreateWithFlags) real_stream = nullptr;
hipError_t counted_stream(hipStream_t* s, unsigned flags) {
    ++streams_made;
    return real_stream(s, flags);
}

std::vector<BackendPtr> rocm_devices(size_t most, bool timing) {
    std::vector<BackendPtr> d;
    for (size_t i = 0; i < most && i < used.size(); ++i) d.push_back(timing ? make_rocm_backend(used[i], true) : rocm_backend(i));
    return d;
}
std::vector<Backend*> raw(const std::vector<BackendPtr>& d, size_t W) {
    std::vector<Backend*> r;
    for (size_t m = 0; m < W; ++m) r.push_back(d[m].get());
    return r;
}

// A sum's launches and copies: one launch a member and no copy on the fast path, a copy for each peer on the conservative one; counted through the wait, whose flush issues a sum held under graph runs.
void sum_calls(Collective& c, size_t W, bool fast) {
    HipFn& f = hip();
    group_calls.launches = group_calls.copies = 0;
    f.hipModuleLaunchKernel = counted_launch;
    f.hipMemcpyAsync = counted_copy;
    c.sum_in_place(1, 97);
    c.wait(0);
    f.hipModuleLaunchKernel = real_launch;
    f.hipMemcpyAsync = real_copy;
    require(group_calls.launches == (int)W && group_calls.copies == (fast ? 0 : (int)(W * (W - 1))),
            fast ? "a fast group sum made other launches or copies than one launch a member" : "a conservative group sum made other launches or copies than a launch a member and a copy a peer");
}
// A sum in place and the submissions of its first W members, which issue it where graph runs hold it, so a refused launch throws here either way.
void summed_out(Collective& c, const std::vector<BackendPtr>& d, size_t W, size_t width = 97) {
    c.sum_in_place(1, width);
    for (size_t m = 0; m < W; ++m) d[m]->submit();
}

// Waits for every member's queued work.
void settle(const std::vector<Backend*>& group) {
    for (Backend* b : group) b->wait(b->submit());
}

// Two sequences of three sums of rows_a and rows_b rows, alone and then interleaved with and without waits between them, each ending with its bits alone (docs/TESTS.md).
// With `settled`, which ranks sharing one card need, a sequence's uploads end before its sums start (docs/ROCM.md, Streams).
void sums_in_flight(const std::vector<Backend*>& group, Collective& c, size_t width, uint32_t seed, size_t rows_a = 7, size_t rows_b = 64, bool settled = false) {
    const size_t W = group.size(), kSums = 3;
    struct Seq {
        size_t rows = 0;
        std::vector<float> start, want;
        std::vector<BufferPtr> x;
        std::vector<std::vector<BufferPtr>> staged;   // per sum, per member
    };
    auto make = [&](size_t rows) {
        Seq q;
        q.rows = rows;
        const size_t n = rows * width;
        group_sums::Case k = group_sums::make(W, n, seed++);
        q.start = k.start;
        q.want = k.start;
        for (size_t m = 0; m < W; ++m) q.x.push_back(group[m]->alloc(n * sizeof(float)));
        for (size_t s = 0; s < kSums; ++s) {
            if (s) {
                k = group_sums::make(W, n, seed++);
                k.start = q.want;
            }
            q.want = group_sums::oracle(k, false);
            q.staged.emplace_back();
            for (size_t m = 0; m < W; ++m) {
                q.staged.back().push_back(group[m]->alloc(n * sizeof(float)));
                group[m]->write(*q.staged.back().back(), 0, k.partial[m].data(), n * sizeof(float));
            }
        }
        return q;
    };
    auto reset = [&](Seq& q) {
        for (size_t m = 0; m < W; ++m) group[m]->write(*q.x[m], 0, q.start.data(), q.start.size() * sizeof(float));
        if (settled) settle(group);
    };
    auto step = [&](Seq& q, size_t s) {
        std::vector<Slice> xs;
        for (size_t m = 0; m < W; ++m) {
            const Slice p = c.partial(m);
            group[m]->copy(*p.buffer, 0, *q.staged[s][m], 0, q.rows * width * sizeof(float));
            xs.push_back({q.x[m].get(), 0});
        }
        c.sum_into(xs, q.rows, width);
    };
    auto got = [&](Seq& q, size_t m) {
        group[m]->submit();
        return read(*group[m], *q.x[m], q.start.size());
    };
    Seq a = make(rows_a), b = make(rows_b);
    for (Seq* q : {&a, &b}) {
        reset(*q);
        for (size_t s = 0; s < kSums; ++s) step(*q, s);
        for (size_t m = 0; m < W; ++m) require(same(got(*q, m), q->want), "a sequence of group sums of " + std::to_string(q->rows * width) + " floats alone at width " + std::to_string(W) + " is not the oracle's");
    }
    for (const bool waits : {false, true}) {
        reset(a);
        reset(b);
        for (size_t s = 0; s < kSums; ++s) {
            step(a, s);
            if (waits) c.wait(1);
            step(b, s);
            if (waits) c.wait(0);
        }
        for (size_t m = 0; m < W; ++m)
            require(same(got(a, m), a.want) && same(got(b, m), b.want),
                    "two sequences of group sums of " + std::to_string(a.rows * width) + " and " + std::to_string(b.rows * width) + " floats in flight at width " + std::to_string(W) + " differ from each alone");
    }
}

// Backend::device_ms, which serve --timing reads stage times from: the first reading starts the count, the next gives one submission's busy time exactly, and one after more submissions than the ticket events hold counts them all.
// `copy_ms` is one 64 MiB copy's busy time.
void device_times(Backend& b, double copy_ms) {
    const size_t big = (size_t)64 << 20;
    const BufferPtr from = b.alloc(big), to = b.alloc(big);
    require(b.device_ms() >= 0, "device_ms gave no reading on a ROCm device");
    for (int i = 0; i < 4; ++i) b.copy(*to, 0, *from, 0, big);
    const Ticket one = b.submit();
    b.wait(one);
    const double held = b.busy_ms(one - 1, one), read = b.device_ms();
    std::printf("backend-rocm: device_ms %.3f ms for a submission busy %.3f ms\n", read, held);
    require(held > 0 && read == held, "device_ms did not give the busy time of the one submission since the last reading");
    const int count = 2048;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < count; ++i) {
        b.copy(*to, 0, *from, 0, big);
        b.submit();
    }
    const double many = b.device_ms(), wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("backend-rocm: device_ms %.3f ms over %d submissions of one copy (%.3f ms a copy), %.3f ms wall\n", many, count, copy_ms, wall);
    require(many >= 0.75 * count * copy_ms && many < wall, "device_ms over more submissions than the ticket events hold left some out or exceeded the wall time");
}

// Backend::busy_ms: a known run of copies holds the device a positive time below the host's wall time around it, and a reader whose take waits behind the sender's 50 ms of copies is held for its copy alone.
void busy_times() {
    std::vector<BackendPtr> d = rocm_devices(2);
    const size_t big = (size_t)64 << 20, n = 4099, bytes = n * sizeof(float);
    const BufferPtr from = d[0]->alloc(big), to = d[0]->alloc(big);
    const Ticket before = d[0]->submit();
    d[0]->wait(before);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 32; ++i) d[0]->copy(*to, 0, *from, 0, big);
    const Ticket ran = d[0]->submit();
    d[0]->wait(ran);
    const double wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), held = d[0]->busy_ms(before, ran);
    std::printf("backend-rocm: busy %.3f ms of %.3f ms wall for 32 copies\n", held, wall);
    require(held > 0 && held < wall, "a run of copies was not held a positive time below its wall time");
    require(d[0]->busy_ms(ran, before) < 0 && d[0]->busy_ms(ran, ran + 1) < 0, "busy_ms answered for tickets out of order or not yet submitted");
    device_times(*d[0], held / 32);
    if (d.size() < 2) {
        std::cout << "backend-rocm: one device, so no busy time across a wait on another\n";
        return;
    }
    const std::unique_ptr<Handoff> h = d[0]->handoff({d[1].get()});
    require(h != nullptr, "a ROCm handoff to a ROCm reader is made");
    if (!h) return;
    const BufferPtr box = d[0]->alloc(bytes, Memory::host_visible), rows = d[0]->alloc(bytes), dst = d[1]->alloc(bytes);
    // The calibration keeps the least time per copy it sees: a host descheduled between chunk flushes leaves the device idle inside a submission's span, which only lengthens it.
    double one = held > 0 ? held / 32 : 1.0;
    for (int count = 32; count < 4096; count *= 2) {
        for (int i = 0; i < count; ++i) d[0]->copy(*to, 0, *from, 0, big);
        const Ticket t = d[0]->submit();
        d[0]->wait(t);
        const double each = d[0]->busy_ms(t - 1, t) / count;
        if (each > 0) one = std::min(one, each);
        if (each * count * 2 >= 50) break;
    }
    // Copies queued on the sender until they hold it 50 ms, ahead of the rows the reader waits for. A host gap can still spoil that setup, so only it is retried; the reader's own time is checked on every attempt.
    bool behind = false;
    for (int attempt = 0; attempt < 4 && !behind; ++attempt) {
        const int count = std::max(1, (int)std::ceil(50 / one));
        const Ticket last = d[1]->submit(), ahead = d[0]->submit();
        d[1]->wait(last);
        d[0]->wait(ahead);
        for (int i = 0; i < count; ++i) d[0]->copy(*to, 0, *from, 0, big);
        h->begin();
        d[0]->copy(*box, 0, *rows, 0, bytes);
        h->sent();
        const auto t1 = std::chrono::steady_clock::now();
        h->take(0, *dst, 0, *box, 0, bytes);
        h->taken(0);
        const Ticket took = d[1]->submit(), sent = d[0]->submit();
        d[1]->wait(took);
        const double read = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
        d[0]->wait(sent);
        const double waited = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count(), sender = d[0]->busy_ms(ahead, sent), took_ms = d[1]->busy_ms(last, took);
        std::printf("backend-rocm: a reader held %.3f ms of %.3f ms (its take done after %.3f ms) behind %.3f ms of the sender's copies (%d copies, attempt %d)\n", took_ms, waited, read, sender, count, attempt + 1);
        require(took_ms >= 0 && took_ms < 10, "a reader's busy time counted its wait for the sender's copies");
#if defined(_WIN32)
        // HIP on Windows may stamp the sender's end, recorded behind its running copies, early (docs/src/backends-gpu.md, Device times), so its span is not read; the host's wait for the reader's take shows it stood behind them.
        behind = read >= 45;
#else
        behind = sender >= 45 && waited >= 0.9 * sender;
        if (sender > 0 && sender < 45) one = std::min(one, sender / count);
#endif
    }
    require(behind, "no attempt held a reader 45 ms behind the sender's copies");
}

// Device-side crossings (Backend::handoff): device 0 sends rows through a host-visible buffer to every other device, each reader's queue waiting on the sender's, with every device's backend alive.
// A slow sender proves a reader's copy waits on the device and that take returns before the sender's work ends; a slow reader proves begin waits for its last take before the buffer is written again.
void handoffs() {
    std::vector<BackendPtr> d = rocm_devices(kMaxTensorWidth);
    BackendPtr cpu = make_cpu_backend();
    require(d[0]->handoff({cpu.get()}) == nullptr, "a ROCm handoff to the CPU alone is null");
    if (d.size() < 2) {
        std::cout << "backend-rocm: one device, so no handoff between devices\n";
        return;
    }
    const size_t n = 4099, bytes = n * sizeof(float), big = (size_t)64 << 20;
    std::vector<Backend*> readers;
    for (size_t r = 1; r < d.size(); ++r) readers.push_back(d[r].get());
    readers.push_back(cpu.get());
    const std::unique_ptr<Handoff> h = d[0]->handoff(readers);
    require(h != nullptr, "a ROCm handoff to ROCm readers is made");
    if (!h) return;
    for (size_t r = 0; r + 1 < readers.size(); ++r) require(h->serves(r), "a ROCm handoff serves a ROCm reader");
    require(!h->serves(readers.size() - 1), "a ROCm handoff does not serve the CPU");
    const BufferPtr box = d[0]->alloc(bytes, Memory::host_visible);
    const BufferPtr rows = d[0]->alloc(bytes);
    // Copies of a large buffer, about a millisecond each, queued ahead of a side's part.
    const auto slow = [&](Backend& b, const BufferPtr& from, const BufferPtr& to) {
        for (int i = 0; i < 32; ++i) b.copy(*to, 0, *from, 0, big);
    };
    std::vector<BufferPtr> s_from{d[0]->alloc(big)}, s_to{d[0]->alloc(big)};
    std::vector<BufferPtr> dst, r_from, r_to;
    for (size_t r = 1; r < d.size(); ++r) {
        dst.push_back(d[r]->alloc(bytes));
        r_from.push_back(d[r]->alloc(big));
        r_to.push_back(d[r]->alloc(big));
    }
    const auto values = [&](int round) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = float((int)((i * 7 + (size_t)round * 13) % 61) - 30) * 0.25f + (float)round;
        return v;
    };
    for (int round = 1; round <= 3; ++round) {
        const std::vector<float> want = values(round);
        d[0]->write(*rows, 0, want.data(), bytes);
        d[0]->wait(d[0]->submit());
        require(h->clear(), "a handoff whose readers' takes are done is clear");
        // Round 1 maps the buffer for every reader, round 2 slows the sender, round 3 every reader.
        const auto t0 = std::chrono::steady_clock::now();
        if (round == 2) slow(*d[0], s_from[0], s_to[0]);
        const auto ts = std::chrono::steady_clock::now();
        h->begin();
        d[0]->copy(*box, 0, *rows, 0, bytes);
        h->sent();
        const Ticket sent = d[0]->submit();
        std::vector<Ticket> took(d.size());
        const auto tt = std::chrono::steady_clock::now();
        for (size_t r = 1; r < d.size(); ++r) {
            if (round == 3) slow(*d[r], r_from[r - 1], r_to[r - 1]);
            h->take(r - 1, *dst[r - 1], 0, *box, 0, bytes);
            h->taken(r - 1);
            took[r] = d[r]->submit();
        }
        if (round == 2) {
            const bool early = !d[0]->done(sent);
            const auto t1 = std::chrono::steady_clock::now();
            d[0]->wait(sent);
            const double rest = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
            std::printf("backend-rocm: handoff round 2, slow %.3f send %.3f take %.3f; the host's calls %.3f ms, the sender's work ran %.3f ms past the readers' takes\n", std::chrono::duration<double, std::milli>(ts - t0).count(), std::chrono::duration<double, std::milli>(tt - ts).count(), std::chrono::duration<double, std::milli>(t1 - tt).count(), std::chrono::duration<double, std::milli>(t1 - t0).count(), rest);
            require(early, "a reader's take returns before the sender's slow work ends");
        }
        if (round == 3) {
            require(!h->clear(), "a handoff behind its slow readers' takes is not clear");
            // The next round's rows go in behind the slow readers' takes, or they read them in this round.
            const std::vector<float> next = values(4);
            d[0]->write(*rows, 0, next.data(), bytes);
            h->begin();
            d[0]->copy(*box, 0, *rows, 0, bytes);
            h->sent();
            d[0]->submit();
        }
        for (size_t r = 1; r < d.size(); ++r) {
            d[r]->wait(took[r]);
            std::vector<float> got(n);
            d[r]->read(*dst[r - 1], 0, got.data(), bytes);
            require(same(got, want), "handoff round " + std::to_string(round) + " reader " + std::to_string(r) + " reads the rows sent to it");
        }
        d[0]->sync();
        if (round == 3) {
            // The rows sent behind the slow readers reach them too.
            for (size_t r = 1; r < d.size(); ++r) {
                h->take(r - 1, *dst[r - 1], 0, *box, 0, bytes);
                h->taken(r - 1);
                std::vector<float> got(n);
                d[r]->read(*dst[r - 1], 0, got.data(), bytes);
                require(same(got, values(4)), "handoff reader " + std::to_string(r) + " reads the rows sent behind its slow take");
            }
        }
    }
    // A crossing in chunks: 8 chunks cross through the one buffer, a begin, sent, take and taken each, with no submission and no host wait between them, and every reader holds all the rows.
    {
        const size_t chunks = 8, all = chunks * bytes;
        const BufferPtr wide = d[0]->alloc(all);
        std::vector<float> want;
        for (size_t c = 0; c < chunks; ++c) {
            const std::vector<float> v = values(10 + (int)c);
            want.insert(want.end(), v.begin(), v.end());
        }
        d[0]->write(*wide, 0, want.data(), all);
        std::vector<BufferPtr> held;
        for (size_t r = 1; r < d.size(); ++r) held.push_back(d[r]->alloc(all));
        slow(*d[0], s_from[0], s_to[0]);
        for (size_t c = 0; c < chunks; ++c) {
            h->begin();
            d[0]->copy(*box, 0, *wide, c * bytes, bytes);
            h->sent();
            for (size_t r = 1; r < d.size(); ++r) {
                if (c == 3) slow(*d[r], r_from[r - 1], r_to[r - 1]);
                h->take(r - 1, *held[r - 1], c * bytes, *box, 0, bytes);
                h->taken(r - 1);
            }
        }
        for (size_t r = 1; r < d.size(); ++r) {
            std::vector<float> got(chunks * n);
            d[r]->read(*held[r - 1], 0, got.data(), all);
            require(same(got, want), "handoff reader " + std::to_string(r) + " holds the rows of 8 chunks crossed through one buffer with no submission between them");
        }
        d[0]->sync();
    }
#if defined(_WIN32)
    // On Windows the handoff orders by events and writes no count or mark (docs/ROCM.md, Windows), so a refused write has nothing to reach; gpu-core holds the event path's order.
    std::cout << "backend-rocm: the handoff orders by events on Windows, so no refused count or mark write is checked\n";
#else
    {
        // A count or mark whose write HIP refuses: taken and sent throw, and neither the sender's next begin nor any sync waits for the dropped write.
        HipFn& f = hip();
        const auto real_write = f.hipStreamWriteValue64;
        const auto refuse = [](hipStream_t, void*, uint64_t, unsigned) { return hipErrorLaunchFailure; };
        const auto from = std::chrono::steady_clock::now();
        h->begin();
        d[0]->copy(*box, 0, *rows, 0, bytes);
        h->sent();
        d[0]->submit();
        for (size_t r = 1; r < d.size(); ++r) {
            h->take(r - 1, *dst[r - 1], 0, *box, 0, bytes);
            if (r == 1) f.hipStreamWriteValue64 = refuse;
            require(throws([&] { h->taken(r - 1); }) == (r == 1), "a taken throws exactly where HIP refuses its count's write");
            f.hipStreamWriteValue64 = real_write;
            d[r]->submit();
        }
        h->begin();
        d[0]->copy(*box, 0, *rows, 0, bytes);
        f.hipStreamWriteValue64 = refuse;
        require(throws([&] { h->sent(); }), "a sent throws where HIP refuses its mark's write");
        f.hipStreamWriteValue64 = real_write;
        d[0]->submit();
        for (size_t r = 0; r < d.size(); ++r) d[r]->sync();
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - from).count();
        require(s < 2.0, "a handoff whose writes HIP refused waited " + std::to_string(s) + " s, past 2 s");
    }
#endif
    {
        // A reader's first copy from a buffer: a second host-visible buffer of the same sender after the first is warm tells a cost per buffer from one per device pair.
        const BufferPtr box2 = d[0]->alloc(bytes, Memory::host_visible);
        const std::unique_ptr<Handoff> h2 = d[0]->handoff(readers);
        double first = 0, again = 0;
        for (int i = 0; i < 2; ++i) {
            h2->begin();
            d[0]->copy(*box2, 0, *rows, 0, bytes);
            h2->sent();
            d[0]->wait(d[0]->submit());
            const auto t0 = std::chrono::steady_clock::now();
            h2->take(0, *dst[0], 0, *box2, 0, bytes);
            h2->taken(0);
            d[1]->submit();
            (i ? again : first) = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            d[1]->sync();
        }
        std::printf("backend-rocm: a reader's take from a new buffer of a warm pair holds its host %.3f ms the first time, %.3f ms the next\n", first, again);
    }
    std::cout << "backend-rocm: a handoff from device 0 reaches " << d.size() - 1 << " readers behind device-side waits, " << d.size() << " ROCm backends alive\n";
}

void lane_sums(const std::vector<Backend*>& group, Collective& c, size_t width, size_t a, size_t b, uint32_t& seed);

// Tensor groups are refused on Windows (docs/ROCM.md, Windows), so a check of a group or of its sums is named and skipped there; group_refusal holds the refusal.
bool groups_refused(const char* what) {
#if defined(_WIN32)
    std::cout << "backend-rocm: " << what << " skipped, tensor groups are refused on Windows\n";
    return true;
#else
    (void)what;
    return false;
#endif
}

// On Windows a join of two devices throws the refusal by name; elsewhere this checks nothing, as the group checks run.
void group_refusal() {
#if defined(_WIN32)
    std::vector<BackendPtr> d = rocm_devices(2);
    if (d.size() < 2) return;
    std::string why;
    try {
        (void)d[0]->join(raw(d, 2), 1, 64);
    } catch (const std::runtime_error& e) {
        why = e.what();
    }
    require(why == "rocm: tensor groups (--tensor-width above 1) are not supported on Windows", "a join of two devices is refused on Windows by name");
#endif
}

// The fast collective against the conservative one on the same cards, over partials of the armed bits, their quiet twin, NaN payloads, infinities, zeros and a denormal, every bit but a NaN's payload (docs/TESTS.md, backend-rocm).
// The forms follow one another by size, at tails and an unaligned residual, two sums in flight, and 1800 sums arm each parity half again hundreds of times.
void sentinel_sums() {
    if (groups_refused("sentinel_sums")) return;
    HipFn& f = hip();
    std::vector<BackendPtr> d = rocm_devices(4);
    if (d.size() < 2) return;
    static const uint32_t bits[] = {0x7f800001u, 0x7fc00001u, 0xff800001u, 0xffc00001u, 0x7fc00000u, 0x7f812345u, 0x7fd12345u, 0x7f800000u, 0xff800000u, 0x80000000u, 0x0u, 0x00000001u};
    const size_t cap = 8 * 1031, sizes[] = {1, 3, 5, 63, 64, 97, 255, 256, 1023, 1024, 1027, cap};
    // The fast arm's picks switch transport at each size, so a join that keeps both follows them with sums in flight across a switch.
    // Draws take 97 and the largest size, so chain and one-shot sums by peer writes follow and precede draws sums on the same staging.
    const std::map<size_t, GpuSumPick> forms = {{64, {GroupTransport::host_writes, GpuSumForm::shares}}, {97, {GroupTransport::peer_writes, GpuSumForm::draws}},
                                                {256, {GroupTransport::peer_writes, GpuSumForm::chain}}, {512, {GroupTransport::host_writes, GpuSumForm::chain}},
                                                {1024, {GroupTransport::peer_writes, GpuSumForm::one_shot}}, {1027, {GroupTransport::host_writes, GpuSumForm::pulls}},
                                                {1028, {GroupTransport::host_writes, GpuSumForm::one_shot}}, {2048, {GroupTransport::host_writes, GpuSumForm::pulls}},
                                                {2052, {GroupTransport::host_writes, GpuSumForm::one_shot}}, {4096, {GroupTransport::peer_writes, GpuSumForm::draws}}};
    for (size_t W = 2; W <= d.size(); ++W) {
        const std::vector<Backend*> group = raw(d, W);
        std::unique_ptr<Collective> fast = rocm_collective(group, cap, 1, forms);
        // Lanes whose picks differ in transport and form, the pulls of one on the members' streams while the other's sum may cross beside, each sum their lane's rows in member order; pulls never copy beside.
        // A lane starts on a float4 unit, so the pulls lane that comes first takes 2048 floats and the lane after it starts aligned.
        uint32_t lane_seed = 9001 + (uint32_t)W;
        for (const auto& [a, b] : {std::pair<size_t, size_t>{1024, 1027}, {2048, 1024}, {256, 512}, {64, 1028}}) lane_sums(group, *fast, 1, a, b, lane_seed);
        const size_t least = W >= 4 ? 64 : 128;
        require(fast->copies_beside(least) && !fast->copies_beside(least - 1) && !fast->copies_beside(1027) && fast->copies_beside(1028), "a ROCm group's lane sums copy beside where their pick is a kernel form");
        // All three arms sum on the same backends, one a device as the product makes them, so their sums queue in one order on every card (backend-rocm-queues).
        const auto can = f.hipDeviceCanAccessPeer;
        f.hipDeviceCanAccessPeer = no_peer;
        std::unique_ptr<Collective> host = d[0]->join(group, cap, 1);
        f.hipDeviceCanAccessPeer = can;
        sum_calls(*host, W, true);
        std::unique_ptr<Collective> slow = rocm_collective(group, cap, 1, GpuSumForm::one_shot, GroupTransport::pulls);
        sum_calls(*slow, W, false);
        constexpr size_t kArms = 3;   // peer writes, host writes, pulls; the last is the reference
        const std::vector<Backend*> sides[kArms] = {group, group, group};
        Collective* arms[kArms] = {fast.get(), host.get(), slow.get()};
        std::vector<BufferPtr> x[kArms][2];   // per arm, per sum in flight, per member
        for (size_t a = 0; a < kArms; ++a)
            for (size_t s = 0; s < 2; ++s)
                for (size_t m = 0; m < W; ++m) x[a][s].push_back(sides[a][m]->alloc((cap + 7) * sizeof(float)));
        uint32_t seed = 7001 + (uint32_t)W;
        auto value = [&] {
            seed = seed * 1664525u + 1013904223u;
            const uint32_t r = seed >> 8;
            float v;
            if (r % 3) {
                std::memcpy(&v, &bits[r % (sizeof(bits) / sizeof(bits[0]))], sizeof(v));
            } else {
                v = float(int(r % 4001) - 2000) / 16.0f;
            }
            return v;
        };
        size_t one_shots = 0;
        for (size_t it = 0; it < 1800; ++it) {
            const size_t n = sizes[(it * 7 + it / 12) % (sizeof(sizes) / sizeof(sizes[0]))], offset = it % 2 ? 7 : 0;
            const bool in_place = it % 3 == 0, twice = !in_place && it % 10 == 1;
            auto it_form = forms.upper_bound(n);
            one_shots += (it_form == forms.begin() || std::prev(it_form)->second.form == GpuSumForm::one_shot) ? (twice ? 2 : 1) : 0;
            std::vector<std::vector<float>> partial[2];
            std::vector<float> start(n);
            for (size_t s = 0; s < (twice ? 2u : 1u); ++s) {
                partial[s].assign(W, std::vector<float>(n));
                for (size_t m = 0; m < W; ++m)
                    for (size_t i = 0; i < n; ++i) partial[s][m][i] = value();
            }
            for (size_t i = 0; i < n; ++i) start[i] = value();
            for (size_t a = 0; a < kArms; ++a) {
                Collective& c = *arms[a];
                const std::vector<Backend*>& g = sides[a];
                for (size_t s = 0; s < (twice ? 2u : 1u); ++s) {
                    std::vector<Slice> xs;
                    for (size_t m = 0; m < W; ++m) {
                        const Slice p = c.partial(m);
                        g[m]->write(*p.buffer, p.offset * sizeof(float), partial[s][m].data(), n * sizeof(float));
                        if (!in_place) g[m]->write(*x[a][s][m], offset * sizeof(float), start.data(), n * sizeof(float));
                        xs.push_back({x[a][s][m].get(), offset});
                    }
                    if (in_place) c.sum_in_place(n, 1);
                    else c.sum_into(xs, n, 1);
                }
            }
            for (size_t s = 0; s < (twice ? 2u : 1u); ++s)
                for (size_t m = 0; m < W; ++m) {
                    std::vector<float> got[kArms];
                    for (size_t a = 0; a < kArms; ++a) {
                        sides[a][m]->submit();
                        got[a] = in_place ? read(*sides[a][m], *arms[a]->partial(m).buffer, n) : read(*sides[a][m], *x[a][s][m], n, offset);
                    }
                    for (size_t a = 0; a + 1 < kArms; ++a) {
                        size_t bad = n;
                        for (size_t i = 0; i < n && bad == n; ++i) {
                            uint32_t u[2];
                            std::memcpy(&u[0], &got[a][i], 4);
                            std::memcpy(&u[1], &got[kArms - 1][i], 4);
                            if (u[0] != u[1] && !(std::isnan(got[a][i]) && std::isnan(got[kArms - 1][i]))) {
                                bad = i;
                                std::fprintf(stderr, "  float %zu of %zu: %s %08x, conservative %08x\n", i, n, a ? "host writes" : "peer writes", u[0], u[1]);
                            }
                        }
                        require(bad == n, "sum " + std::to_string(it) + " of " + std::to_string(n) + " floats over " + std::to_string(W) + " devices: member " + std::to_string(m) + "'s " +
                                              (a ? "host-written" : "peer-written") + " sum is not the conservative path's");
                    }
                }
        }
        sum_calls(*fast, W, true);
        sums_in_flight(group, *fast, 1, seed);
        std::cout << "backend-rocm: " << W << " devices, 1800 sums of armed bits, NaN payloads, infinities and zeros, " << one_shots << " in the one-shot, give the conservative path's bits by peer and by host writes\n";
    }
}

// The host golden of the hyper mix's entry rule (Backend::hyper_mix, docs/PRECISION.md) for one generated row, from the injected streams x.
// Its sums follow the rule's orders exactly; low and out pass through expf, whose last bit the host and the device may round apart, so the up product starts from the device's low.
struct EntryGolden {
    std::vector<float> rr, low, injg, out;
    std::vector<double> mag;   // per output, the sum of its stream terms' magnitudes
};
void entry_twin(const float* v, int8_t* q, float* d) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(v[i]));
    if (amax == 0.0f) {
        std::fill(q, q + 32, int8_t(0));
        *d = 0.0f;
        return;
    }
    int e = 0;
    (void)std::frexp(amax, &e);
    const int s = (amax >= 0x1p-100f && amax <= 0x1p100f) ? 0 : 1 - e;
    const float an = std::ldexp(amax, s);
    for (int i = 0; i < 32; ++i) {
        const float r = std::ldexp(v[i], s) * (127.0f / an);
        const float t = std::fmin(std::floor(std::fabs(r) + 0.5f), 127.0f);
        q[i] = (int8_t)(r < 0.0f ? -t : t);
    }
    *d = std::ldexp(an / 127.0f, -s);
}
// Blocks 2p and 2p + 1 of a Q8_0 row against the twin's: fmaf(d1 xd1, i1, (d0 xd0) i0).
float entry_pair(const uint8_t* w, const int8_t* q, const float* qd) {
    int s[2] = {0, 0};
    float d[2];
    for (int k = 0; k < 2; ++k) {
        uint16_t h;
        std::memcpy(&h, w + 34 * k, 2);
        d[k] = f16_to_f32(h);
        for (int i = 0; i < 32; ++i) s[k] += (int)(int8_t)w[34 * k + 2 + i] * (int)q[32 * k + i];
    }
    return std::fma(d[1] * qd[1], (float)s[1], (d[0] * qd[0]) * (float)s[0]);
}
// The pairwise tree of n values, n a power of two: a[i] += a[i + s] for s = n / 2 down to 1.
float entry_tree(std::vector<float> a) {
    for (size_t s = a.size() / 2; s; s >>= 1)
        for (size_t i = 0; i < s; ++i) a[i] += a[i + s];
    return a[0];
}
EntryGolden entry_golden(const std::vector<float>& x, const std::vector<float>& nw, const std::vector<uint8_t>& down, const std::vector<uint8_t>& up, const std::vector<float>* inj,
                         const std::vector<float>& dev_low, size_t H, size_t E, size_t L, float eps) {
    const size_t G = 1280, KG = E / G, R = H * E, drow = R / 32 * 34, urow = L / 32 * 34;
    EntryGolden o;
    std::vector<float> pss(H * KG), pdown(H * KG * L), pinj(H * KG * H);
    for (size_t kg = 0; kg < H * KG; ++kg) {
        const size_t gb = kg * G;
        std::vector<float> y(G), qd(G / 32), ss(256, 0.0f);
        std::vector<int8_t> q(G);
        for (size_t i = 0; i < G; ++i) y[i] = x[gb + i] * nw[gb + i];
        for (size_t b = 0; b < G / 32; ++b) entry_twin(&y[b * 32], &q[b * 32], &qd[b]);
        for (size_t k = 0; k < G / 256; ++k)
            for (size_t t = 0; t < 256; ++t) ss[t] = std::fma(x[gb + t + k * 256], x[gb + t + k * 256], ss[t]);
        pss[kg] = entry_tree(ss);
        for (size_t r = 0; inj && r < H; ++r) {
            std::vector<float> ip(256, 0.0f);
            for (size_t k = 0; k < G / 256; ++k)
                for (size_t t = 0; t < 256; ++t) ip[t] = std::fma((*inj)[r * R + gb + t + k * 256], y[t + k * 256], ip[t]);
            pinj[kg * H + r] = entry_tree(ip);
        }
        for (size_t row = 0; row < L; ++row) {
            std::vector<float> v(32, 0.0f);
            for (size_t p = 0; p < G / 64; ++p) v[p] = entry_pair(&down[row * drow + (gb / 32 + 2 * p) * 34], &q[64 * p], &qd[2 * p]);
            pdown[kg * L + row] = entry_tree(v);
        }
    }
    const auto across = [&](const float* part, size_t stride, size_t at) {
        float v = 0.0f;
        for (size_t h = 0; h < H; ++h) {
            float ts = part[(h * KG) * stride + at];
            for (size_t g = 1; g < KG; ++g) ts = ts + part[(h * KG + g) * stride + at];
            v = h ? std::fma(o.rr[h], ts, v) : o.rr[h] * ts;
        }
        return v;
    };
    for (size_t h = 0; h < H; ++h) {
        float sum = pss[h * KG];
        for (size_t g = 1; g < KG; ++g) sum = sum + pss[h * KG + g];
        o.rr.push_back(1.0f / std::sqrt(sum / (float)E + eps));
    }
    for (size_t r = 0; inj && r < H; ++r) o.injg.push_back(across(pinj.data(), H, r));
    for (size_t row = 0; row < L; ++row) {
        const float v = across(pdown.data(), L, row) * (1.0f / float(H));
        o.low.push_back(v / (1.0f + std::exp(-v)));
    }
    std::vector<int8_t> uq(L);
    std::vector<float> ud(L / 32);
    for (size_t b = 0; b < L / 32; ++b) entry_twin(&dev_low[b * 32], &uq[b * 32], &ud[b]);
    for (size_t d = 0; d < E; ++d) {
        float sum = 0.0f;
        double mag = 0.0;
        for (size_t h = 0; h < H; ++h) {
            const uint8_t* w = &up[(h * E + d) * urow];
            float g = entry_pair(w, &uq[0], &ud[0]);
            for (size_t p = 1; p < L / 64; ++p) g += entry_pair(w + p * 68, &uq[64 * p], &ud[2 * p]);
            const float c = x[h * E + d] * (o.rr[h] * nw[h * E + d]), s = 1.0f / (1.0f + std::exp(-g));
            sum = std::fma(c, s, sum);
            mag += std::fabs((double)c * s);
        }
        o.out.push_back(sum / (float)H);
        o.mag.push_back(mag);
    }
    return o;
}
// The largest distance in units in the last place between two runs of floats of one sign.
uint32_t max_ulp(const std::vector<float>& a, const std::vector<float>& b) {
    uint32_t m = 0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        int32_t x, y;
        std::memcpy(&x, &a[i], 4);
        std::memcpy(&y, &b[i], 4);
        m = std::max<uint32_t>(m, (uint32_t)std::abs((long long)x - (long long)y));
    }
    return m;
}

// Batch invariance of the entry rule: 1 to 9 generated rows injected and mixed in one call give each row the bytes it gets alone as a decode row, one llmx_hc_entry launch.
// Rows past one run llmx_hc_entry_rows, 2 to 8 rows a launch, and a last single row llmx_hc_entry_row, so 9 rows take two launches.
void hc_entry_rows(Backend& g, bool with_inj) {
    const size_t H = 4, E = 2560, L = 320, R = H * E, kMax = 9;
    const float eps = 1e-6f;
    const std::vector<uint8_t> down = q8_matrix(R, L, 171), up = q8_matrix(L, R, 172);
    const std::vector<float> nw = row_classes::values(R, 173), inj = row_classes::values(H * R, 174), xs = row_classes::values(kMax * R, 175), blks = row_classes::values(kMax * E, 176),
                             gins = row_classes::values(kMax * H, 177);
    auto db = g.adopt(down.data(), down.size()), ub = g.adopt(up.data(), up.size()), wb = g.adopt(nw.data(), nw.size() * 4), ib = g.adopt(inj.data(), inj.size() * 4);
    struct Run {
        std::vector<float> x, out, low, injg;
        std::map<std::string, size_t> ran;
    };
    // Rows first to first + n, injected and mixed as one call, n generated rows unless runs are given.
    const auto run = [&](size_t first, size_t n, std::vector<RowRun> runs = {}) {
        auto xb = g.alloc(n * R * 4), bb = g.alloc(n * E * 4), gb = g.alloc(n * H * 4), out = g.alloc(n * E * 4), normed = g.alloc(n * R * 4), low = g.alloc(n * L * 4),
             gates = g.alloc(n * R * 4), injg = g.alloc(n * H * 4);
        g.write(*xb, 0, xs.data() + first * R, n * R * 4);
        g.write(*bb, 0, blks.data() + first * E, n * E * 4);
        g.write(*gb, 0, gins.data() + first * H, n * H * 4);
        g.sync();
        const Backend::HyperMix m{{wb.get(), 0}, {quant::GGML_TYPE_Q8_0, {db.get(), 0}}, {quant::GGML_TYPE_Q8_0, {ub.get(), 0}},
                                  with_inj ? WeightView{quant::GGML_TYPE_F32, {ib.get(), 0}} : WeightView{}, {normed.get(), 0}, {low.get(), 0}, {gates.get(), 0}, {injg.get(), 0}};
        std::vector<RowRun> gen(n);
        for (size_t r = 0; r < n; ++r) gen[r] = {r + 1, 1};
        if (!runs.empty()) gen = runs;
        gpu_take_launches(g);
        g.inject_streams({xb.get(), 0}, {bb.get(), 0}, {gb.get(), 0}, n, H, E);
        g.hyper_mix({out.get(), 0}, {xb.get(), 0}, m, n, H, E, L, eps, {gen.data(), gen.size()}, Dtype::int8);
        Run r{read(g, *xb, n * R), read(g, *out, n * E), read(g, *low, n * L), read(g, *injg, n * H), {}};
        r.ran = gpu_take_launches(g);
        return r;
    };
    const auto part = [](const std::vector<float>& v, size_t at, size_t n) { return std::vector<float>(v.begin() + at * n, v.begin() + (at + 1) * n); };
    std::vector<Run> alone;
    for (size_t r = 0; r < kMax; ++r) alone.push_back(run(r, 1));
    // The entry runs on a 64-lane wave alone (hyper_mix's fit); other waves run the chain, whose rows must keep the same bytes.
    const bool fuses = rocm_device(used[0]).caps.subgroup_size == 64;
    for (size_t r = 0; r < kMax && fuses; ++r)
        require(alone[r].ran.count("llmx_hc_entry") && alone[r].ran.at("llmx_hc_entry") == 1, "a decode row's inject and mix are one llmx_hc_entry launch, row " + std::to_string(r));
    for (size_t n : {size_t(1), size_t(2), size_t(3), size_t(4), size_t(8), size_t(9)}) {
        const Run b = run(0, n);
        bool exact = true;
        for (size_t r = 0; r < n; ++r)
            exact = exact && same(part(b.x, r, R), alone[r].x) && same(part(b.out, r, E), alone[r].out) && same(part(b.low, r, L), alone[r].low) &&
                    same(part(b.injg, r, H), alone[r].injg);
        const std::string at = std::to_string(n) + " generated rows" + (with_inj ? " with inject gates" : "");
        require(exact, at + " in one call give each row its decode bytes");
        const auto ran = [&](const char* k) { return b.ran.count(k) ? size_t(b.ran.at(k)) : size_t(0); };
        const size_t many = n == 1 ? 0 : n / 8 + (n % 8 > 1), single = n > 1 && n % 8 == 1;
        require(!fuses || (ran("llmx_hc_entry") == size_t(n == 1) && ran("llmx_hc_entry_rows") == many && ran("llmx_hc_entry_row") == single && !b.ran.count("llmx_hc_mix") && !b.ran.count("llmx_hc_mix8")),
                at + " mix as one llmx_hc_entry for a row, else llmx_hc_entry_rows launches of 2 to 8 rows and llmx_hc_entry_row for a last single row");
        // Under --kernels generic the entry's fusions are left (hyper_entry:0 and 1): the inject goes alone and llmx_hc_entry_row, the rule's one-row build, mixes each row with the same bytes.
        g.generic_kernels(true);
        const Run t = run(0, n);
        g.generic_kernels(false);
        bool twin = true;
        for (size_t r = 0; r < n; ++r)
            twin = twin && same(part(t.x, r, R), alone[r].x) && same(part(t.out, r, E), alone[r].out) && same(part(t.low, r, L), alone[r].low) && same(part(t.injg, r, H), alone[r].injg);
        const auto tran = [&](const char* k) { return t.ran.count(k) ? size_t(t.ran.at(k)) : size_t(0); };
        require(twin && (!fuses || (tran("llmx_hc_entry_row") == n && tran("llmx_inject_streams") == 1 && !tran("llmx_hc_entry") && !tran("llmx_hc_entry_rows"))),
                at + " under --kernels generic issue the inject alone and run llmx_hc_entry_row a row, with each row's decode bytes");
    }
    // Generated rows beside another request's prompt run of 3 rows, as a server pass batches them, keep their bytes.
    const Run mixed = run(0, 5, {{1, 1}, {4, 3}, {5, 1}});
    require(same(part(mixed.out, 0, E), alone[0].out) && same(part(mixed.low, 0, L), alone[0].low) && same(part(mixed.out, 4, E), alone[4].out) &&
                same(part(mixed.low, 4, L), alone[4].low) && same(part(mixed.injg, 4, H), alone[4].injg),
            std::string("generated rows beside a prompt run keep their decode bytes") + (with_inj ? " with inject gates" : ""));
    std::cout << "backend-rocm: 1, 2, 3, 4, 8 and 9 generated rows in one call" << (with_inj ? " with inject gates" : "") << " give each row the bytes " << (fuses ? "llmx_hc_entry" : "the chain") << " gives it alone, and beside a prompt run too\n";
}

// A launch that issues a held inject at the chunk keeps its own arguments: the inject's flush must not leave it reading the bytes the launches after it write.
// Seven adds and the inject fill an idle device's first chunk of 8, so the inject goes from inside the next add's hold and that add is the first of the next chunk.
void inject_at_chunk() {
    BackendPtr b = rocm_backend(0);
    gpu_profile(*b).dispatch_chunk = 64;
    const size_t n = 1024, E = 1280;
    const std::vector<float> one(n, 1.0f), zero(E, 0.0f);
    auto ones = b->alloc(n * 4), pad = b->alloc(n * 4), x = b->alloc(E * 4), blk = b->alloc(E * 4), gate = b->alloc(64);
    std::vector<BufferPtr> ys;
    b->write(*ones, 0, one.data(), n * 4);
    b->write(*pad, 0, one.data(), n * 4);
    for (int i = 0; i < 9; ++i) {
        ys.push_back(b->alloc(n * 4));
        const std::vector<float> v(n, (float)(i + 1));
        b->write(*ys.back(), 0, v.data(), n * 4);
    }
    b->write(*x, 0, zero.data(), E * 4);
    b->write(*blk, 0, zero.data(), E * 4);
    b->write(*gate, 0, zero.data(), 4);
    b->sync();
    for (int i = 0; i < 7; ++i) b->add({pad.get(), 0}, {ones.get(), 0}, n);
    b->inject_streams({x.get(), 0}, {blk.get(), 0}, {gate.get(), 0}, 1, 1, E);
    for (int i = 0; i < 9; ++i) b->add({ys[i].get(), 0}, {ones.get(), 0}, n);
    b->wait(b->submit());
    bool exact = read(*b, *pad, n) == std::vector<float>(n, 8.0f);
    std::string got;
    for (int i = 0; i < 9; ++i) {
        const std::vector<float> y = read(*b, *ys[i], n);
        exact = exact && y == std::vector<float>(n, (float)(i + 2));
        got += " " + std::to_string((int)y[0]);
    }
    require(exact, "the adds around a held inject issued at the chunk gave other sums (want 2 to 10, got" + got + ")");
    std::cout << "backend-rocm: a launch that issues a held inject at the chunk keeps its own arguments\n";
}

// A generated row's Q8_0 inject and mix at E values a stream and low rank L, whose operands each member makes and writes before any sum, since a write issues a pending join.
struct HcRow {
    static constexpr size_t H = 4;
    static constexpr float eps = 1e-6f;
    size_t E, L, R;
    std::vector<uint8_t> down, up;
    std::vector<float> x0, nw, inj, p0, p1, gin, blk;
    struct Run {
        std::vector<float> x, out, low, injg;
        std::map<std::string, size_t> ran;
    };
    struct Ops {
        BufferPtr db, ub, wb, ib, xb, gb, out, normed, low, gates, injg;
    };
    HcRow(size_t e, size_t l)
        : E(e), L(l), R(H * e), down(q8_matrix(R, L, 161)), up(q8_matrix(L, R, 162)), x0(row_classes::values(R, 163)), nw(row_classes::values(R, 164)), inj(row_classes::values(H * R, 165)),
          p0(row_classes::values(E, 166)), p1(row_classes::values(E, 167)), gin(row_classes::values(H, 168)), blk(E) {
        for (size_t i = 0; i < E; ++i) blk[i] = p0[i] + p1[i];
    }
    MixShape shape() const { return {quant::GGML_TYPE_Q8_0, quant::GGML_TYPE_Q8_0, quant::GGML_TYPE_F32, H, E, L, eps, Dtype::int8}; }
    Ops prepare(Backend& g) const {
        auto db = g.adopt(down.data(), down.size()), ub = g.adopt(up.data(), up.size()), wb = g.adopt(nw.data(), nw.size() * 4), ib = g.adopt(inj.data(), inj.size() * 4);
        auto xb = g.alloc(R * 4), gb = g.alloc(H * 4), out = g.alloc(E * 4), normed = g.alloc(R * 4), low = g.alloc(L * 4), gates = g.alloc(R * 4), injg = g.alloc(H * 4);
        g.write(*xb, 0, x0.data(), R * 4);
        g.write(*gb, 0, gin.data(), H * 4);
        g.sync();
        return Ops{db, ub, wb, ib, xb, gb, out, normed, low, gates, injg};
    }
    // One member's inject and mix, unread; `between` runs on the backend after the inject.
    void issue(Backend& g, Ops& o, CSlice block, const std::function<void(Backend&)>& between, bool chain) const {
        const Backend::HyperMix m{{o.wb.get(), 0}, {quant::GGML_TYPE_Q8_0, {o.db.get(), 0}}, {quant::GGML_TYPE_Q8_0, {o.ub.get(), 0}},
                                  WeightView{quant::GGML_TYPE_F32, {o.ib.get(), 0}}, {o.normed.get(), 0}, {o.low.get(), 0}, {o.gates.get(), 0}, {o.injg.get(), 0}};
        const RowRun gen[1] = {{1, 1}};
        gpu_take_launches(g);
        g.inject_streams({o.xb.get(), 0}, block, {o.gb.get(), 0}, 1, H, E);
        if (between) between(g);
        if (chain) g.Backend::hyper_mix({o.out.get(), 0}, {o.xb.get(), 0}, m, 1, H, E, L, eps, {gen, 1}, Dtype::int8);
        else g.hyper_mix({o.out.get(), 0}, {o.xb.get(), 0}, m, 1, H, E, L, eps, {gen, 1}, Dtype::int8);
    }
    Run collect(Backend& g, const Ops& o) const {
        std::map<std::string, size_t> ran = ended_launches(g);
        return Run{read(g, *o.xb, R), read(g, *o.out, E), read(g, *o.low, L), read(g, *o.injg, H), std::move(ran)};
    }
    Run go(Backend& g, Ops& o, CSlice block, const std::function<void(Backend&)>& between, bool chain) const {
        issue(g, o, block, between, chain);
        return collect(g, o);
    }
    Run run(Backend& g, CSlice block, const std::function<void(Backend&)>& between, bool chain) const {
        Ops o = prepare(g);
        return go(g, o, block, between, chain);
    }
    static size_t launched(const Run& r, const char* k) { return r.ran.count(k) ? r.ran.at(k) : size_t(0); }
    static std::string names(const Run& r) {
        std::string n;
        for (const auto& [k, v] : r.ran) n += " " + k + "=" + std::to_string(v);
        return n;
    }
};

// A fused take-and-mix kernel over a pair: a sum in place pushes and each member's `kernel` launch takes its peer's partial, with the bytes width 1 gives the summed block.
// Plain sums of odd counts before a join, a refused push (its peer's take opens on the abort: NaN streams, which the collective tells) and a refused mix (its peer exact) leave later sums conservative and exact.
void hc_take_pair(std::vector<BackendPtr>& d, const HcRow& w, const char* kernel) {
    const std::string k = kernel;
    if (d.size() < 2) {
        std::cout << "backend-rocm: one device, so no " << k << " at width 2\n";
        return;
    }
    using Run = HcRow::Run;
    const auto launched = HcRow::launched;
    const size_t E = w.E, R = w.R;
    Backend& g = *d[0];
    auto bb = g.adopt(w.blk.data(), E * 4), other = g.alloc(64 * 4);
    const Run one = w.run(g, {bb.get(), 0}, nullptr, false);
    require(launched(one, kernel) == 1, "a generated row's inject and mix are one " + k + " launch at width 1");
    std::unique_ptr<Collective> c = d[0]->join(raw(d, 2), 1, E);
    require(c != nullptr, "two ROCm devices joined no collective");
    if (!c) return;
    const auto partials = [&](Collective& cc) {
        for (size_t m = 0; m < 2; ++m) d[m]->write(*cc.partial(m).buffer, cc.partial(m).offset * 4, (m ? w.p1 : w.p0).data(), E * 4);
    };
    // A sum no mix is named for is one launch, and member 1's first mix after it takes the summed block at width 1.
    const MixShape next = w.shape();
    partials(*c);
    (void)gpu_take_launches(*d[0]);
    (void)gpu_take_launches(*d[1]);
    c->sum_in_place(1, E);
    for (size_t m = 0; m < 2; ++m) {
        const std::map<std::string, size_t> n = gpu_take_launches(*d[m]);
        require(n.count("llmx_group_sum") && n.at("llmx_group_sum") == 1 && !n.count("llmx_group_push"), "a sum no mix is named for is one llmx_group_sum launch on member " + std::to_string(m));
    }
    const Run first = w.run(*d[1], CSlice(c->partial(1)), nullptr, false);
    require(launched(first, kernel) == 1 && same(first.out, one.out), "member 1's first mix is a width-1 " + k + " with width 1's bytes; ran" + HcRow::names(first));
    std::map<std::string, size_t> pre[2];   // each member's launches of the sum itself, taken where no launch is refused
    // fail: 0 none, 1 member 0's push refused, 2 member 0's fused launch refused (its flush issues the push, held under graph runs, then the mix).
    const auto summed = [&](Collective& cc, const std::function<void(Backend&)>& between, int fail) {
        partials(cc);
        HcRow::Ops ops[2] = {w.prepare(*d[0]), w.prepare(*d[1])};
        cc.sum_in_place(1, E, &next);
        for (size_t m = 0; m < 2 && !fail; ++m) pre[m] = gpu_take_launches(*d[m]);
        std::vector<Run> rs;
        for (size_t m = 0; m < 2; ++m) {
            HipFn& f = hip();
            if (fail && !m) {
                group_calls.launches = 0;
                group_calls.fail = fail;
                f.hipModuleLaunchKernel = counted_launch;
            }
            bool threw = false;
            if (fail == 1 && m) {
                // No call of a refused push's peer throws the lost sum, not its flush, its reads or its next raise: the collective tells it, each time it is asked.
                Run r;
                w.issue(*d[m], ops[m], CSlice(cc.partial(m)), between, false);
                const bool peer_threw = throws([&] {
                    d[m]->sync();
                    r = w.collect(*d[m], ops[m]);
                    d[m]->raise(0);
                });
                require(!peer_threw && cc.gave_up() && cc.gave_up(), "the peer of a refused push threw the lost sum, or its collective does not tell it each time it is asked, " + k);
                rs.push_back(r);
            } else {
                try {
                    rs.push_back(w.go(*d[m], ops[m], CSlice(cc.partial(m)), between, false));
                } catch (const std::exception&) {
                    threw = true;
                    rs.push_back({});
                }
            }
            f.hipModuleLaunchKernel = real_launch;
            group_calls.fail = 0;
            require(threw == (fail && !m), "a member's refused launch throws there alone, " + k);
        }
        if (fail) (void)throws([&] { d[0]->raise(0); });
        return rs;
    };
    const auto joined = [&](const std::vector<Run>& rs, const std::string& what) {
        for (size_t m = 0; m < 2; ++m) {
            const std::string at = ", " + what + ", member " + std::to_string(m);
            require(launched(rs[m], kernel) == 1 && launched(rs[m], "llmx_group_take") == 0 && launched(rs[m], "llmx_group_sum") == 0, "the sum's take and the mix are one " + k + " launch" + at);
            require(same(rs[m].x, one.x) && same(rs[m].out, one.out) && same(rs[m].low, one.low) && same(rs[m].injg, one.injg), k + " at width 2 gives width 1's bytes" + at);
        }
    };
    joined(summed(*c, nullptr, 0), "the first joined sum");
    const std::vector<Run> took = summed(*c, [&](Backend& b) { (void)read(b, *other, 64); }, 0);
    for (size_t m = 0; m < 2; ++m)
        require(launched(took[m], "llmx_group_take") == 1 && launched(took[m], kernel) == 0 && same(took[m].x, one.x) && same(took[m].out, one.out),
                "a read between the sum and the mix takes the sum alone and gives the fused bytes on member " + std::to_string(m) + ", " + k);
    // Under --kernels generic no mix takes the sum, so it is one whole launch and the mix gives the fused bytes.
    for (size_t m = 0; m < 2; ++m) d[m]->generic_kernels(true);
    const std::vector<Run> generic = summed(*c, nullptr, 0);
    for (size_t m = 0; m < 2; ++m) d[m]->generic_kernels(false);
    for (size_t m = 0; m < 2; ++m)
        require(pre[m].count("llmx_group_sum") && !pre[m].count("llmx_group_push") && launched(generic[m], "llmx_group_take") == 0 && launched(generic[m], kernel) == 0 && same(generic[m].x, one.x) && same(generic[m].out, one.out) && same(generic[m].low, one.low),
                "under --kernels generic the sum is one llmx_group_sum and the mix gives the fused bytes on member " + std::to_string(m) + ", " + k);
    std::cout << "backend-rocm: " << k << " at width 2 takes the peer's partial and gives width 1's bytes; a read before the mix takes the sum alone and --kernels generic sums whole, the same bytes\n";
    // Plain sums whose take a read issues, 1, 3 and 81 of them, then a joined sum, twice each, so a join follows an odd count on either slot.
    for (const size_t n : {size_t(1), size_t(3), size_t(81)})
        for (int token = 0; token < 2; ++token) {
            const std::string at = std::to_string(n) + " plain sums, token " + std::to_string(token);
            for (size_t m = 0; m < 2; ++m) (void)gpu_take_launches(*d[m]);
            for (size_t i = 0; i < n; ++i) {
                partials(*c);
                c->sum_in_place(1, E, &next);
                for (size_t m = 0; m < 2; ++m) require(same(read(*d[m], *c->partial(m).buffer, E), w.blk), "a plain sum between joins gives the summed block, " + at);
            }
            for (size_t m = 0; m < 2; ++m) {
                const std::map<std::string, size_t> ran = gpu_take_launches(*d[m]);
                require(ran.count("llmx_group_take") && ran.at("llmx_group_take") == n, "each plain sum's read issues one llmx_group_take, " + at + ", member " + std::to_string(m));
            }
            joined(summed(*c, nullptr, 0), "a joined sum after " + at);
        }
    std::cout << "backend-rocm: " << k << " after 1, 3 and 81 plain sums, over two tokens, takes the right slot with width 1's bytes\n";
    // A refused push: member 0 throws, member 1's take opens on the group's abort and gives NaN streams, which the collective tells, and later sums are conservative and exact.
    require(!c->gave_up(), "a group whose sums all met gave up a sum, " + k);
    const std::vector<Run> pushed = summed(*c, nullptr, 1);
    bool nan = pushed[1].x.size() == R;
    for (size_t i = 0; nan && i < R; ++i) nan = std::isnan(pushed[1].x[i]);
    require(nan && launched(pushed[1], kernel) == 1, "the peer of a refused push runs one " + k + " launch and gives NaN streams");
    for (int token = 0; token < 2; ++token) {
        const std::vector<Run> rs = summed(*c, nullptr, 0);
        for (size_t m = 0; m < 2; ++m)
            require(launched(rs[m], kernel) == 1 && launched(rs[m], "llmx_group_take") == 0 && same(rs[m].x, one.x) && same(rs[m].out, one.out),
                    "after a refused push the group sums conservatively and " + k + " still runs once, width 1's bytes, on member " + std::to_string(m));
    }
    std::cout << "backend-rocm: a refused push before " << k << " throws on its member, its peer gives NaN streams, which their collective tells, and later sums are conservative and exact\n";
    // A refused fused launch on a fresh collective: it throws on its member, the peer is exact, and the group's next sums are conservative and exact.
    c.reset();
    std::unique_ptr<Collective> c2 = d[0]->join(raw(d, 2), 1, E);
    require(c2 != nullptr, "two ROCm devices joined no second collective");
    if (!c2) return;
    joined(summed(*c2, nullptr, 0), "a fresh collective's joined sum");
    const std::vector<Run> failed = summed(*c2, nullptr, 2);
    require(same(failed[1].out, one.out), "the peer of a member whose " + k + " launch was refused gives width 1's bytes");
    const std::vector<Run> after = summed(*c2, nullptr, 0);
    for (size_t m = 0; m < 2; ++m)
        require(launched(after[m], kernel) == 1 && launched(after[m], "llmx_group_take") == 0 && same(after[m].out, one.out),
                "after a refused " + k + " launch the group sums conservatively and the inject and mix still run as one launch, width 1's bytes, on member " + std::to_string(m));
    const Run again = w.run(g, {bb.get(), 0}, nullptr, false);
    require(launched(again, kernel) == 1 && same(again.out, one.out), "a member whose " + k + " launch was refused runs it again with the same bytes");
    std::cout << "backend-rocm: a refused " << k << " launch throws on its member, its peer is exact, and the group's later sums are conservative and exact\n";
}

// llmx_hc_entry, a generated row's inject and mix as one launch, at widths 1 and 2 against the host golden of the entry rule, with the flush paths between them giving the entry's bytes.
// A refused entry launch throws and turns its group conservative, and a sum no mix is named for is one llmx_group_sum launch.
void hc_entry() {
    inject_at_chunk();
    real_launch = hip().hipModuleLaunchKernel;
    std::vector<BackendPtr> d = rocm_devices(2);
    if (rocm_device(used[0]).caps.subgroup_size != 64) {
        std::cout << "backend-rocm: llmx_hc_entry skipped, waves of " << rocm_device(used[0]).caps.subgroup_size << " lanes run the chain\n";
        hc_entry_rows(*d[0], true);
        hc_entry_rows(*d[0], false);
        return;
    }
    const HcRow w(2560, 320);
    const size_t H = HcRow::H, E = w.E, L = w.L, R = w.R;
    using Run = HcRow::Run;
    const auto run = [&](Backend& b, CSlice block, const std::function<void(Backend&)>& between, bool chain) { return w.run(b, block, between, chain); };
    const auto launched = HcRow::launched;
    Backend& g = *d[0];
    auto bb = g.adopt(w.blk.data(), E * 4);
    const Run chain = run(g, {bb.get(), 0}, nullptr, true), one = run(g, {bb.get(), 0}, nullptr, false);
    require(launched(one, "llmx_hc_entry") == 1 && one.ran.size() == 1, "a generated row's inject and mix are one llmx_hc_entry launch at width 1; ran" + HcRow::names(one));
    require(same(one.x, chain.x), "llmx_hc_entry's injected streams are inject_streams' bits");
    const EntryGolden want = entry_golden(one.x, w.nw, w.down, w.up, &w.inj, one.low, H, E, L, HcRow::eps);
    require(same(one.injg, want.injg), "llmx_hc_entry's inject gates are the entry rule's bits");
    // The device's expf is within 1 ulp (HIP's math table) and the host's within 0.502, so e = expf(-v) differs by at most 1 ulp, 1 + e by 1 ulp and each rounded quotient by 2^-22 of itself.
    // The output adds that per stream over H fmaf steps, each a rounding of at most 2^-23 of the terms' magnitudes apart, then divides by H (exact for a power of two, another 2^-23 otherwise).
    const double kLow = 0x1p-22 * (1 + 0x1p-20), kOut = (2.0 + H) * 0x1p-23 * (1 + 0x1p-20) / H, tiny = 0x1p-148;
    double hl = 0.0, ho = 0.0;
    bool inside = one.low.size() == L && one.out.size() == E;
    for (size_t i = 0; inside && i < L; ++i) {
        const double bound = kLow * std::fabs(want.low[i]) + tiny, e = std::fabs((double)one.low[i] - want.low[i]);
        inside = e <= bound;
        hl = std::max(hl, e / bound);
    }
    for (size_t i = 0; inside && i < E; ++i) {
        const double bound = kOut * want.mag[i] + ((H & (H - 1)) ? 0x1p-23 * std::fabs(want.out[i]) : 0.0) + tiny, e = std::fabs((double)one.out[i] - want.out[i]);
        inside = e <= bound;
        ho = std::max(ho, e / bound);
    }
    const uint32_t ul = max_ulp(one.low, want.low), uo = max_ulp(one.out, want.out);
    require(inside, "llmx_hc_entry's low and output are the entry rule's within the bounds expf's error gives");
    std::cout << "backend-rocm: llmx_hc_entry at width 1 is the entry rule: streams and inject gates exact, low within " << ul << " ulp (" << hl << " of its bound) and output within " << uo
              << " ulp (" << ho << " of its bound) of the host golden\n";
    hc_entry_rows(g, true);
    hc_entry_rows(g, false);
    // Any operation between the inject and the mix issues the inject first, and the mix of the injected row is llmx_hc_entry_row's, with the entry's bytes.
    auto other = g.alloc(64 * 4), other2 = g.alloc(64 * 4), x2 = g.alloc(R * 4);
    const std::pair<const char*, std::function<void(Backend&)>> paths[] = {
        {"a launch", [&](Backend& b) { b.inject_streams({x2.get(), 0}, {bb.get(), 0}, {other.get(), 0}, 1, 1, 640); }},
        {"a read", [&](Backend& b) { (void)read(b, *other, 64); }},
        {"a copy", [&](Backend& b) { b.copy(*other2, 0, *other, 0, 64 * 4); }},
        {"a second inject", [&](Backend& b) { b.inject_streams({x2.get(), 0}, {bb.get(), 0}, {other.get(), 0}, 1, 4, 640); }}};
    for (const auto& [what, between] : paths) {
        const Run r = run(g, {bb.get(), 0}, between, false);
        require(launched(r, "llmx_hc_entry") == 0 && launched(r, "llmx_hc_entry_row") == 1, std::string("llmx_hc_entry_row and no llmx_hc_entry with ") + what + " between the inject and the mix");
        require(same(r.x, one.x) && same(r.out, one.out) && same(r.low, one.low) && same(r.injg, one.injg), std::string("with ") + what + " between the inject and the mix, the entry's bytes");
    }
    std::cout << "backend-rocm: a launch, a read, a copy or a second inject between the inject and the mix gives llmx_hc_entry_row with the entry's bytes\n";
    hc_take_pair(d, w, "llmx_hc_entry");
}

// llmx_hc_join_q8, a Q8_0 row's pending join, the inject and a pair's take, run in llmx_hc_mix_q8's stream blocks, at 4 x 2048 low 256 as Qwen4's Q8_0 decode mixes.
// Width 1 gives the chain's bits from the first call; at width 2 this join takes no sum, so one llmx_group_sum goes before it.
void hc_join_q8() {
    real_launch = hip().hipModuleLaunchKernel;
    std::vector<BackendPtr> d = rocm_devices(2);
    if (rocm_device(used[0]).caps.subgroup_size != 64) {
        std::cout << "backend-rocm: llmx_hc_join_q8 skipped, waves of " << rocm_device(used[0]).caps.subgroup_size << " lanes run the chain\n";
        return;
    }
    const HcRow w(2048, 256);
    Backend& g = *d[0];
    auto bb = g.adopt(w.blk.data(), w.E * 4);
    const HcRow::Run chain = w.run(g, {bb.get(), 0}, nullptr, true), one = w.run(g, {bb.get(), 0}, nullptr, false);
    require(HcRow::launched(one, "llmx_hc_join_q8") == 1 && !HcRow::launched(one, "llmx_hc_mix_q8") && !HcRow::launched(one, "llmx_inject_streams"),
            "a device's first inject and Q8_0 mix of 4 x 2048 low 256 are one llmx_hc_join_q8 launch at width 1; ran" + HcRow::names(one));
    require(same(one.x, chain.x) && same(one.out, chain.out) && same(one.low, chain.low) && same(one.injg, chain.injg), "llmx_hc_join_q8 at width 1 gives the chain's streams, output, low rows and inject gates");
    std::cout << "backend-rocm: llmx_hc_join_q8 at width 1 is one launch with the chain's bits\n";
    if (d.size() < 2) {
        std::cout << "backend-rocm: one device, so no width-2 llmx_hc_join_q8 check\n";
        return;
    }
    std::unique_ptr<Collective> c = d[0]->join(raw(d, 2), 1, w.E);
    require(c != nullptr, "two ROCm devices joined no collective for llmx_hc_join_q8");
    if (!c) return;
    for (size_t m = 0; m < 2; ++m) d[m]->write(*c->partial(m).buffer, c->partial(m).offset * 4, (m ? w.p1 : w.p0).data(), w.E * 4);
    HcRow::Ops ops[2] = {w.prepare(*d[0]), w.prepare(*d[1])};
    for (size_t m = 0; m < 2; ++m) (void)gpu_take_launches(*d[m]);
    const MixShape next = w.shape();
    c->sum_in_place(1, w.E, &next);
    std::map<std::string, size_t> pre[2];
    for (size_t m = 0; m < 2; ++m) {
        pre[m] = gpu_take_launches(*d[m]);
        w.issue(*d[m], ops[m], CSlice(c->partial(m)), nullptr, false);
    }
    for (size_t m = 0; m < 2; ++m) {
        HcRow::Run r = w.collect(*d[m], ops[m]);
        for (const auto& kv : pre[m]) r.ran[kv.first] += kv.second;
        require(HcRow::launched(r, "llmx_group_sum") == 1 && HcRow::launched(r, "llmx_hc_join_q8") == 1 && !HcRow::launched(r, "llmx_group_push") && !HcRow::launched(r, "llmx_group_take") && !HcRow::launched(r, "llmx_inject_streams"),
                "width-2 Q8_0 HC runs llmx_group_sum then llmx_hc_join_q8 on member " + std::to_string(m) + "; ran" + HcRow::names(r));
        require(same(r.x, one.x) && same(r.out, one.out) && same(r.low, one.low) && same(r.injg, one.injg),
                "width-2 llmx_group_sum + llmx_hc_join_q8 gives width 1's bytes on member " + std::to_string(m));
    }
    std::cout << "backend-rocm: llmx_hc_join_q8 at width 2 follows llmx_group_sum with width 1's bits\n";
}

// Kernels that reached HIP, by stream, for the held sums' check: a direct launch counts one and a graph launch its exec's kernels.
std::map<hipStream_t, int> stream_kernels;
int direct_kernels = 0;
hipError_t stream_launch(hipFunction_t k, unsigned gx, unsigned gy, unsigned gz, unsigned tx, unsigned ty, unsigned tz, unsigned shared, hipStream_t s, void** args, void** extra) {
    ++stream_kernels[s];
    ++direct_kernels;
    return real_launch(k, gx, gy, gz, tx, ty, tz, shared, s, args, extra);
}
hipError_t stream_graph_launch(hipGraphExec_t x, hipStream_t s) {
    stream_kernels[s] += exec_kernels[x];
    return graph_launch_real(x, s);
}

// The held sums' free check: a graves thread's free of one buffer waits, bounded, in its hook for member 0 to launch the add after its part of the sum, and the sum fence makes the group's flush wait out the free, so that add launches late.
std::atomic<int> free_phase{0};   // 1 armed, 2 the free in its hook, 3 member 0 launching the add inside its wait, 4 the free went on to HIP after that launch, 5 its wait ran out first
std::atomic<int> free_late{0};   // member 0's adds launched after the free's wait ran out
void* free_target = nullptr;
hipFunction_t free_add = nullptr;   // the add kernel's function, noted from one add launched alone
decltype(HipFn::hipMalloc) malloc_real = nullptr;
decltype(HipFn::hipFree) free_real = nullptr;
decltype(HipFn::hipSetDevice) free_set_real = nullptr;
thread_local int free_device = -1;   // the device this thread last set while the check is armed
hipError_t free_set(int device) {
    free_device = device;
    return free_set_real(device);
}
hipError_t malloc_noted(void** p, size_t bytes) {
    const hipError_t e = malloc_real(p, bytes);
    if (e == hipSuccess) free_target = *p;
    return e;
}
bool phase_reached(int at_least, int ms) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
    while (free_phase.load() < at_least)
        if (std::chrono::steady_clock::now() > until) return false;
    return true;
}
hipError_t free_behind_launch(void* p) {
    int armed = 1;
    if (p == free_target && free_phase.compare_exchange_strong(armed, 2)) {
        const bool launched = phase_reached(3, 500);
        free_phase.store(launched ? 4 : 5);
    }
    return free_real(p);
}
hipError_t launch_around_free(hipFunction_t k, unsigned gx, unsigned gy, unsigned gz, unsigned tx, unsigned ty, unsigned tz, unsigned shared, hipStream_t s, void** args, void** extra) {
    int freeing = 2;
    if (k == free_add && free_device == used[0] && free_phase.load() == 5) ++free_late;
    if (k == free_add && free_device == used[0] && free_phase.compare_exchange_strong(freeing, 3) && phase_reached(4, 300))
        std::this_thread::sleep_for(std::chrono::milliseconds(50));   // the free is inside HIP by now
    return real_launch(k, gx, gy, gz, tx, ty, tz, shared, s, args, extra);
}
hipError_t add_noted(hipFunction_t k, unsigned gx, unsigned gy, unsigned gz, unsigned tx, unsigned ty, unsigned tz, unsigned shared, hipStream_t s, void** args, void** extra) {
    free_add = k;
    return real_launch(k, gx, gy, gz, tx, ty, tz, shared, s, args, extra);
}
// The held sums' stream-wait check: a graves thread's wait before its free stays in its hook, bounded, until member 0's part of the sum is on its stream, and then goes on to HIP while member 0 issues what follows the sum.
decltype(HipFn::hipStreamSynchronize) stream_sync_real = nullptr;
decltype(HipFn::hipEventQuery) event_query_real = nullptr;
std::thread::id graves_thread;   // the thread whose wait the hook took
std::thread::id caller_thread;   // the test's own thread, whose waits the check leaves alone
hipFunction_t sum_kernel = nullptr;   // member 0's sum kernel, noted from one sum launched alone
std::atomic<int> sum_late{0};   // member 0's sums launched after the free's wait ran out
std::set<void*> sum_graphs, sum_execs;   // the graphs being built and the execs that hold it
std::atomic<int> wait_at{0};   // the graves thread's armed wait: 1 given to HIP, 2 back from it
hipStream_t sum_stream = nullptr;   // member 0's stream, noted with its sum kernel
uint64_t* test_gate = nullptr;   // a host word member 0's stream waits behind until the test sets it
std::atomic<int> gated_frees{0}, open_frees{0};   // frees of the dropped buffer that reached HIP with the gate closed and open
bool gate_is_open() { return host_load(reinterpret_cast<unsigned*>(test_gate)) != 0; }
void open_gate() { host_store(test_gate, uint64_t(1)); }
hipError_t free_at_gate(void* p) {
    if (p == free_target) ++(gate_is_open() ? open_frees : gated_frees);
    return free_real(p);
}
std::atomic<int> sum_in_run{0}, kernels_behind_sum{0}, runs_behind_sum{0};   // member 0's sum launched in an exec, and its kernels and execs launched after the sum
bool wait_behind_launch() {
    int armed = 1;
    if (std::this_thread::get_id() == caller_thread || !free_phase.compare_exchange_strong(armed, 2)) return false;
    free_phase.store(phase_reached(3, 500) ? 4 : 5);
    return true;
}
template <class Wait> hipError_t wait_timed(Wait wait) {
    const bool taken = wait_behind_launch();
    if (taken) wait_at.store(1);
    const hipError_t e = wait();
    if (taken) wait_at.store(2);
    return e;
}
hipError_t stream_sync_behind_launch(hipStream_t s) {
    return wait_timed([&] { return stream_sync_real(s); });
}
// A wait polls its event, so the taken wait stays in HIP, as a synchronise would, until its event reports the work done.
hipError_t event_query_behind_launch(hipEvent_t e) {
    const bool taken = wait_behind_launch();
    if (taken) graves_thread = std::this_thread::get_id(), wait_at.store(1);
    const hipError_t r = event_query_real(e);
    if (r != hipErrorNotReady && std::this_thread::get_id() == graves_thread && wait_at.load() == 1) wait_at.store(2);
    return r;
}
// Member 0's part of the sum is on its stream: the graves thread's wait goes on to HIP, and member 0's next call finds it there.
void sum_issued() {
    int waiting = 2;
    if (free_phase.compare_exchange_strong(waiting, 3) && phase_reached(4, 300)) std::this_thread::sleep_for(std::chrono::milliseconds(50));
}
hipError_t sum_noted(hipFunction_t k, unsigned gx, unsigned gy, unsigned gz, unsigned tx, unsigned ty, unsigned tz, unsigned shared, hipStream_t s, void** args, void** extra) {
    if (free_device == used[0]) sum_kernel = k, sum_stream = s;
    return real_launch(k, gx, gy, gz, tx, ty, tz, shared, s, args, extra);
}
hipError_t launch_behind_sum(hipFunction_t k, unsigned gx, unsigned gy, unsigned gz, unsigned tx, unsigned ty, unsigned tz, unsigned shared, hipStream_t s, void** args, void** extra) {
    const bool mine = free_device == used[0];
    if (mine && free_phase.load() >= 3) ++kernels_behind_sum;
    if (mine && k == sum_kernel && free_phase.load() == 5) ++sum_late;
    const hipError_t e = real_launch(k, gx, gy, gz, tx, ty, tz, shared, s, args, extra);
    if (mine && k == sum_kernel) sum_issued();
    return e;
}
hipError_t graph_add_noted(hipGraphNode_t* n, hipGraph_t g, const hipGraphNode_t* deps, size_t nd, const hipKernelNodeParams* p) {
    if (p->func == (void*)sum_kernel) sum_graphs.insert(g);
    return counted_add(n, g, deps, nd, p);
}
hipError_t graph_instantiate_noted(hipGraphExec_t* x, hipGraph_t g, hipGraphNode_t* at, char* log, size_t size) {
    const bool sum = sum_graphs.erase(g) > 0;
    const hipError_t e = counted_instantiate(x, g, at, log, size);
    if (sum && e == hipSuccess) sum_execs.insert(*x);
    return e;
}
hipError_t graph_launch_behind_sum(hipGraphExec_t x, hipStream_t s) {
    const bool mine = free_device == used[0];
    if (mine && free_phase.load() >= 3) ++runs_behind_sum;
    const hipError_t e = graph_launch_real(x, s);
    if (mine && sum_execs.count(x)) {
        ++sum_in_run;
        sum_issued();
    }
    return e;
}

// Sums held under graph runs (docs/src/backends-gpu.md, Runs): a kernel form's sum stays held with the work around it, and the group's flush issues every member together.
// The members have issued alike when a sum returns, decode steps around a sum give the oracle's bits, and a dropped view or a member taken into a second group issues the held group.
void held_sums() {
    if (groups_refused("held_sums")) return;
    std::vector<BackendPtr> d = rocm_devices(3);
    if (d.size() < 2) {
        std::cout << "backend-rocm: one device, so no held sums\n";
        return;
    }
    HipFn& f = hip();
    real_launch = f.hipModuleLaunchKernel;
    add_real = f.hipGraphAddKernelNode;
    instantiate_real = f.hipGraphInstantiate;
    graph_launch_real = f.hipGraphLaunch;
    f.hipGraphAddKernelNode = counted_add;
    f.hipGraphInstantiate = counted_instantiate;
    const auto hooks = [&](bool on) {
        f.hipModuleLaunchKernel = on ? stream_launch : real_launch;
        f.hipGraphLaunch = on ? stream_graph_launch : graph_launch_real;
    };
    const size_t width = 97, bytes = width * sizeof(float);
    const std::vector<Backend*> group = raw(d, 2);
    // rocm_collective is never probed, so the group's own join enables the peer access its forced form needs.
    const std::unique_ptr<Collective> joined = d[0]->join(group, 1, width);
    require(joined != nullptr, "held sums: the two devices joined no collective");
    if (!joined) return;
    std::unique_ptr<Collective> c = rocm_collective(group, 64, width, GpuSumForm::one_shot);
    uint32_t seed = 701;
    std::vector<BufferPtr> x, staged, scratch, zero;
    for (Backend* b : group) {
        x.push_back(b->alloc(bytes));
        staged.push_back(b->alloc(bytes));
        scratch.push_back(b->alloc(bytes));
        zero.push_back(b->alloc(bytes));
    }
    const std::vector<Slice> xs = {{x[0].get(), 0}, {x[1].get(), 0}};
    // The residuals at the case's start and its partials staged, then copied into the sum's partials before each sum.
    const auto start = [&](const group_sums::Case& k) {
        for (size_t m = 0; m < 2; ++m) {
            group[m]->write(*x[m], 0, k.start.data(), bytes);
            group[m]->write(*staged[m], 0, k.partial[m].data(), bytes);
            group[m]->wait(group[m]->submit());
        }
    };
    const auto stage = [&] {
        for (size_t m = 0; m < 2; ++m) {
            const Slice p = c->partial(m);
            group[m]->copy(*p.buffer, p.offset * sizeof(float), *staged[m], 0, bytes);
        }
    };
    const auto work = [&](size_t m, size_t n) {
        for (size_t i = 0; i < n; ++i) group[m]->add({scratch[m].get(), 0}, {zero[m].get(), 0}, width);
    };
    const auto bits = [&](const std::vector<float>& want) {
        bool ok = true;
        for (size_t m = 0; m < 2; ++m) {
            group[m]->submit();
            ok = ok && same(read(*group[m], *x[m], width), want);
        }
        return ok;
    };
    using clock = std::chrono::steady_clock;
    const auto seconds = [](clock::time_point t0) { return std::chrono::duration<double>(clock::now() - t0).count(); };
    // Each count of operations before the sum, the members' copies included, puts the first chunk's flush at another launch of it.
    for (size_t k = 0; k <= 33; ++k) {
        const group_sums::Case cs = group_sums::make(2, width, seed++);
        start(cs);
        for (size_t m = 0; m < 2; ++m) work(m, k);
        stage();
        stream_kernels.clear();
        hooks(true);
        c->sum_into(xs, 1, width);
        hooks(false);
        std::vector<int> issued;
        for (const auto& s : stream_kernels) issued.push_back(s.second);
        const bool alike = issued.empty() || (issued.size() == 2 && issued[0] == issued[1]);
        require(alike, "a held sum after " + std::to_string(k) + " operations returned with its members issued unalike (" + std::to_string(issued.size()) + " streams, " +
                           std::to_string(issued.empty() ? 0 : issued[0]) + " kernels on the first): one member's part waits for a peer's the host still holds");
        require(bits(group_sums::oracle(cs, false)), "a held sum after " + std::to_string(k) + " operations is not the oracle's");
    }
    // 256 decode steps: work, the sum and more work in one submission a member, the sums' kernels in the runs around them.
    // 40 adds before the stage copy cut at the 32-op first chunk into one run, and the remaining 8 adds, the in-run kCopy stage copy, the sum and 12 adds form a second run; four steps first build every run.
    {
        const size_t steps = 256, warm = 4;
        const group_sums::Case cs = group_sums::make(2, width, seed++);
        start(cs);
        group_sums::Case at = cs;
        hooks(true);
        for (size_t t = 0; t < warm + steps; ++t) {
            if (t == warm) {
                for (Backend* b : group) (void)b->take_runs();
                direct_kernels = 0;
            }
            for (size_t m = 0; m < 2; ++m) work(m, 40);
            stage();
            c->sum_into(xs, 1, width);
            for (size_t m = 0; m < 2; ++m) work(m, 12);
            for (Backend* b : group) (void)b->submit();
            at.start = group_sums::oracle(at, false);
        }
        for (Backend* b : group) b->sync();
        hooks(false);
        const auto runs = group[0]->take_runs();
        std::printf("  held sums over %zu steps: %zu runs launched, %zu built, %d kernels launched alone\n", steps, runs.first, runs.second, direct_kernels);
        require(runs.first == 2 * steps && runs.second == 0 && direct_kernels == 0, "decode steps' sums and stage copies held under graph runs did not launch in two runs a step");
        require(bits(at.start), "decode steps with their sums held under graph runs are not the oracle's");
    }
    // A peer flushed with the group at member 0's first chunk does not fire a second first-chunk flush of its own on the next 32 operations.
    {
        const group_sums::Case cs = group_sums::make(2, width, seed++);
        start(cs);
        work(0, 29);
        work(1, 16);
        stage();
        c->sum_into(xs, 1, width);
        work(0, 2);   // member 0 crosses kFirstChunk (32) and flushes both members
        stream_kernels.clear();
        hooks(true);
        work(1, 32);
        hooks(false);
        require(stream_kernels.empty(), "a peer flushed by member 0's first chunk fired a second first-chunk flush");
        require(bits(group_sums::oracle(cs, false)), "a peer flushed by member 0's first chunk lost its sum");
    }
    // A wrapped view dropped while a sum is held issues the held group before its own stream is waited for, so the wait does not run into the peer's timeout.
    {
        const group_sums::Case cs = group_sums::make(2, width, seed++);
        start(cs);
        core::HostPages pages(bytes);
        BufferPtr view = group[0]->wrap_host(pages.data(), bytes);
        require(view != nullptr, "held sums: wrap_host gave no view, so the drop under a held sum is not checked");
        stage();
        c->sum_into(xs, 1, width);
        const clock::time_point t0 = clock::now();
        view.reset();
        const double s = seconds(t0);
        require(s < 5.0, "a wrapped view dropped while a sum was held waited " + std::to_string(s) + " s, for a peer's held part");
        require(bits(group_sums::oracle(cs, false)), "a sum held while a wrapped view was dropped is not the oracle's");
    }
    // A free on member 0's graves thread that would start between the members' launches of a held sum waits for the group's flush, so it never holds member 1's launch behind member 0's sum.
    {
        const group_sums::Case cs = group_sums::make(2, width, seed++);
        start(cs);
        f.hipModuleLaunchKernel = add_noted;
        work(0, 1);
        group[0]->wait(group[0]->submit());
        f.hipModuleLaunchKernel = real_launch;
        malloc_real = f.hipMalloc;
        f.hipMalloc = malloc_noted;
        BufferPtr dropped = group[0]->alloc(bytes);
        f.hipMalloc = malloc_real;
        free_real = f.hipFree;
        free_set_real = f.hipSetDevice;
        f.hipFree = free_behind_launch;
        f.hipSetDevice = free_set;
        f.hipModuleLaunchKernel = launch_around_free;
        free_phase.store(1);
        dropped.reset();
        group[0]->submit();
        const bool entered = phase_reached(2, 2000);
        stage();
        c->sum_into(xs, 1, width);
        work(0, 1);
        const clock::time_point t0 = clock::now();
        const bool threw = throws([&] {
            group[0]->wait(group[0]->submit());
            group[1]->wait(group[1]->submit());
        });
        const double s = seconds(t0);
        (void)phase_reached(4, 1000);
        f.hipModuleLaunchKernel = real_launch;
        f.hipSetDevice = free_set_real;
        f.hipFree = free_real;
        const int phase = free_phase.exchange(0);
        free_target = nullptr;
        require(free_add != nullptr, "held sums: the free check noted no add kernel, so its trigger never fired");
        require(entered && phase == 5 && free_late.exchange(0) > 0, "held sums: member 0's add launched while its free was in its hook (free phase " + std::to_string(phase) + "), or the trigger matched no add: the group's flush did not wait for the free");
        free_add = nullptr;
        require(entered, "held sums: member 0's graves thread never freed the dropped buffer, so a free between a held sum's launches is not checked");
        require(!threw && s < 5.0, "a held sum with a free on member 0's graves thread " + std::string(threw ? "gave up" : "waited") + " after " + std::to_string(s) + " s (free phase " + std::to_string(phase) + "): the free held member 1's launch behind member 0's sum");
        require(bits(group_sums::oracle(cs, false)), "a held sum with a free on a graves thread is not the oracle's");
    }
    // A free on member 0's graves thread that would start between the members' launches of a lane's sum beside waits for those launches, so it never holds member 1's launch behind member 0's part.
    {
        const group_sums::Case cs = group_sums::make(2, width, seed++);
        const auto lane = [&] {
            stage();
            c->send(0, 0, 1, width, &xs);
            c->finish(0, 0, 1, width);
        };
        start(cs);
        free_set_real = f.hipSetDevice;
        f.hipSetDevice = free_set;
        f.hipModuleLaunchKernel = sum_noted;
        lane();
        for (Backend* b : group) b->wait(b->submit());
        f.hipModuleLaunchKernel = real_launch;
        start(cs);
        malloc_real = f.hipMalloc;
        f.hipMalloc = malloc_noted;
        BufferPtr dropped = group[0]->alloc(bytes);
        f.hipMalloc = malloc_real;
        free_real = f.hipFree;
        f.hipFree = free_behind_launch;
        f.hipModuleLaunchKernel = launch_behind_sum;
        sum_late.store(0);
        free_phase.store(1);
        dropped.reset();
        group[0]->submit();
        const bool entered = phase_reached(2, 2000);
        const clock::time_point t0 = clock::now();
        const bool threw = throws([&] {
            lane();
            group[0]->wait(group[0]->submit());
            group[1]->wait(group[1]->submit());
        });
        const double s = seconds(t0);
        (void)phase_reached(4, 1000);
        f.hipModuleLaunchKernel = real_launch;
        f.hipSetDevice = free_set_real;
        f.hipFree = free_real;
        const int phase = free_phase.exchange(0);
        free_target = nullptr;
        const bool noted = sum_kernel != nullptr;
        sum_kernel = nullptr;
        kernels_behind_sum.store(0);
        require(entered, "lane sums: member 0's graves thread never freed the dropped buffer, so a free between a lane's launches is not checked");
        require(noted, "lane sums: the free check noted no sum kernel on member 0, so its trigger never fired");
        require(!threw && s < 5.0, "a lane's sum beside with a free on member 0's graves thread " + std::string(threw ? "gave up" : "waited") + " after " + std::to_string(s) + " s (free phase " + std::to_string(phase) + "): the free held member 1's launch behind member 0's part");
        require(phase == 5, "lane sums: member 0's part launched while its graves thread's free was in its hook (free phase " + std::to_string(phase) + "): the lane's launches did not wait for the free");
        require(sum_late.load() > 0, "lane sums: member 0 launched no sum after the free's wait ran out, so the free check's trigger matched nothing");
        require(bits(group_sums::oracle(cs, false)), "a lane's sum beside with a free on a graves thread is not the oracle's");
    }
    // A wait for member 0's work on its graves thread that starts once member 0's part of a held sum is out never holds member 0's next launch behind that sum, whose peer part the host has not issued.
    // The sum goes out once alone with an add behind it and once inside a graph run with a copy and a second run behind it, each time behind long work the awaited ticket covers.
    {
        group_sums::Case at = group_sums::make(2, width, seed++);
        start(at);
        const auto finish = [&] {
            for (Backend* b : group) b->wait(b->submit());
            at.start = group_sums::oracle(at, false);
        };
        // Under runs: 31 adds leave with the stage copy at the 32-op first chunk, the sum and seven adds are one run, an overlapping self-copy ends it, and eight adds are the next run.
        const auto step = [&](bool runs) {
            if (runs) work(0, 31);
            stage();
            c->sum_into(xs, 1, width);
            work(0, runs ? 7 : 1);
            if (!runs) return;
            group[0]->copy(*scratch[0], 4, *scratch[0], 0, bytes - 4);
            work(0, 8);
        };
        free_set_real = f.hipSetDevice;
        f.hipSetDevice = free_set;
        f.hipModuleLaunchKernel = sum_noted;
        stage();
        c->sum_into(xs, 1, width);
        finish();
        f.hipModuleLaunchKernel = real_launch;
        require(sum_kernel != nullptr, "held sums: the stream-wait check noted no sum kernel on member 0, so its trigger never fires");
        // Four steps build the run that holds the sum at both of its halves.
        f.hipGraphAddKernelNode = graph_add_noted;
        f.hipGraphInstantiate = graph_instantiate_noted;
        for (int i = 0; i < 4; ++i) {
            step(true);
            finish();
        }
        f.hipGraphAddKernelNode = counted_add;
        f.hipGraphInstantiate = counted_instantiate;
        require(!sum_execs.empty(), "held sums: no run was built that holds member 0's sum, so the sum under runs is not checked");
        // Member 0's stream waits behind a word only the test sets, so the awaited ticket's work cannot be done before the test looks.
        hip_check(f.hipSetDevice(used[0]), "hipSetDevice");
        hip_check(f.hipHostMalloc((void**)&test_gate, sizeof(uint64_t), hipHostMallocCoherent), "hipHostMalloc");
        void* gate_device = nullptr;
        hip_check(f.hipHostGetDevicePointer(&gate_device, test_gate, 0), "hipHostGetDevicePointer");
        for (const bool runs : {false, true}) {
            const std::string how = runs ? " under graph runs" : "";
            malloc_real = f.hipMalloc;
            f.hipMalloc = malloc_noted;
            BufferPtr dropped = group[0]->alloc(bytes);
            f.hipMalloc = malloc_real;
            // Both members' work is done and their recorded graves freed, so no earlier wait of a graves thread takes the armed one.
            for (Backend* b : group) {
                b->sync();
                (void)b->memory_available();
            }
            caller_thread = std::this_thread::get_id();
            stream_sync_real = f.hipStreamSynchronize;
            event_query_real = f.hipEventQuery;
            f.hipStreamSynchronize = stream_sync_behind_launch;
            f.hipEventQuery = event_query_behind_launch;
            f.hipModuleLaunchKernel = launch_behind_sum;
            f.hipGraphLaunch = graph_launch_behind_sum;
            free_real = f.hipFree;
            f.hipFree = free_at_gate;
            wait_at.store(0);
            gated_frees.store(0);
            open_frees.store(0);
            host_store(test_gate, uint64_t(0));
            hip_check(f.hipSetDevice(used[0]), "hipSetDevice");
            hip_check(f.hipStreamWaitValue64(sum_stream, gate_device, 1, hipStreamWaitValueGte, ~0ull), "hipStreamWaitValue64");
            // A launch that blocks behind the gate would hold the test for good, so the gate opens after 10 s and the check fails.
            std::atomic<bool> looked{false}, gave_up{false};
            std::thread watchdog([&] {
                const auto until = clock::now() + std::chrono::seconds(10);
                while (!looked.load() && clock::now() < until) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                if (looked.load()) return;
                gave_up.store(true);
                open_gate();
            });
            group[0]->add({dropped.get(), 0}, {zero[0].get(), 0}, width);
            free_phase.store(1);
            dropped.reset();
            group[0]->submit();
            const bool entered = phase_reached(2, 2000);
            if (!entered) open_gate();   // no wait to check, so nothing below may block behind the gate
            const clock::time_point t0 = clock::now();
            bool held = false;
            const bool threw = throws([&] {
                step(runs);
                const Ticket a = group[0]->submit(), b = group[1]->submit();
                // Every launch is out while the gate is closed: the graves thread is still in its wait and has freed nothing.
                held = !gate_is_open() && wait_at.load() == 1 && !gated_frees.load();
                looked.store(true);
                open_gate();
                group[0]->wait(a);
                group[1]->wait(b);
            });
            looked.store(true);
            watchdog.join();
            open_gate();
            const double s = seconds(t0);
            // The graves thread wakes on its own time, so the test waits for its wait's return and its free before it reads them.
            const auto back = clock::now() + std::chrono::seconds(10);
            while (entered && (wait_at.load() != 2 || !(open_frees.load() + gated_frees.load())) && clock::now() < back) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            group[0]->sync();
            (void)group[0]->memory_available();
            f.hipFree = free_real;
            free_target = nullptr;
            f.hipGraphLaunch = graph_launch_real;
            f.hipModuleLaunchKernel = real_launch;
            f.hipEventQuery = event_query_real;
            f.hipStreamSynchronize = stream_sync_real;
            const int phase = free_phase.exchange(0), came_back = wait_at.load(), early = gated_frees.load(), late = open_frees.load();
            const int in_run = sum_in_run.exchange(0), kernels = kernels_behind_sum.exchange(0), execs = runs_behind_sum.exchange(0);
            at.start = group_sums::oracle(at, false);
            require(entered && phase == 4, "held sums: member 0's graves thread did not start its wait as member 0's part of the sum went out" + how + " (phase " + std::to_string(phase) + "), so that wait is not checked");
            require(runs ? in_run == 1 && execs >= 1 : in_run == 0 && kernels >= 1, "held sums: member 0's sum did not go out" + std::string(runs ? " in a run with a run launched behind it" : " alone with an add launched behind it") + " (" + std::to_string(in_run) + " sums in runs, " + std::to_string(kernels) + " kernels and " + std::to_string(execs) + " runs behind), so the launch behind the sum is not checked");
            require(held && !gave_up, "held sums: the graves thread's wait" + how + " was not in HIP with every member's launches out and the test's gate closed (wait " + std::to_string(came_back) + ", " + std::to_string(early) + " frees behind the gate" + (gave_up ? ", the gate opened by its 10 s limit)" : ")"));
            require(came_back == 2 && early == 0 && late == 1, "held sums: the dropped buffer" + how + " was not freed once and only after the work it waited for (wait " + std::to_string(came_back) + ", " + std::to_string(early) + " frees before it, " + std::to_string(late) + " after)");
            require(!threw && s < 5.0, "a held sum with a wait on member 0's graves thread" + how + " " + std::string(threw ? "gave up" : "waited") + " after " + std::to_string(s) + " s: the wait held member 0's launch after its part of the sum behind that sum");
            if (threw) break;
            require(bits(at.start), "a held sum with a wait on a graves thread" + how + " is not the oracle's");
        }
        f.hipSetDevice = free_set_real;
        (void)f.hipHostFree(test_gate);
        test_gate = nullptr;
        sum_kernel = nullptr;
        sum_stream = nullptr;
        sum_graphs.clear();
        sum_execs.clear();
    }
    // A member taken into a second group while the first group's sum is held issues the first group and unmarks it, so a wait on the second group finds every part it waits behind issued.
    if (d.size() < 3) {
        std::cout << "backend-rocm: two devices, so no member in two groups\n";
    } else {
        const std::vector<Backend*> other = {d[0].get(), d[2].get()};
        const std::unique_ptr<Collective> joined2 = d[0]->join(other, 1, width);
        std::unique_ptr<Collective> c2 =rocm_collective(other, 64, width, GpuSumForm::one_shot);
        const group_sums::Case cs = group_sums::make(2, width, seed++), cs2 = group_sums::make(2, width, seed++);
        start(cs);
        std::vector<BufferPtr> y = {other[0]->alloc(bytes), other[1]->alloc(bytes)}, staged2 = {other[0]->alloc(bytes), other[1]->alloc(bytes)};
        for (size_t m = 0; m < 2; ++m) {
            other[m]->write(*y[m], 0, cs2.start.data(), bytes);
            other[m]->write(*staged2[m], 0, cs2.partial[m].data(), bytes);
            other[m]->wait(other[m]->submit());
        }
        stage();
        c->sum_into(xs, 1, width);
        for (size_t m = 0; m < 2; ++m) {
            const Slice p = c2->partial(m);
            other[m]->copy(*p.buffer, p.offset * sizeof(float), *staged2[m], 0, bytes);
        }
        c2->sum_into({{y[0].get(), 0}, {y[1].get(), 0}}, 1, width);
        // The first group's other member, which holds nothing now, issues nothing on a flush: not the shared member's part of the second group's sum.
        stream_kernels.clear();
        hooks(true);
        group[1]->submit();
        hooks(false);
        require(stream_kernels.empty(), "a flush of a first group's member issued the shared member's part of a second group's held sum");
        const clock::time_point t0 = clock::now();
        other[1]->wait(other[1]->submit());
        const double s = seconds(t0);
        require(s < 5.0, "a wait on a second group's member took " + std::to_string(s) + " s, behind a first group's part the host still held");
        require(bits(group_sums::oracle(cs, false)), "a held sum of a group whose member a second group took is not the oracle's");
        const std::vector<float> want2 = group_sums::oracle(cs2, false);
        for (size_t m = 0; m < 2; ++m) {
            other[m]->submit();
            require(same(read(*other[m], *y[m], width), want2), "the second group's sum over a shared member is not the oracle's");
        }
    }
    f.hipGraphAddKernelNode = add_real;
    f.hipGraphInstantiate = instantiate_real;
    std::cout << "backend-rocm: sums held under graph runs issue every member together\n";
}

// The held rows' push (GpuCollective, push_rows): a sum whose rows a held 8-bit product wrote last is the walking build alone under rows_push:0, with the bits of the same sum after a copy and under --kernels generic.
// Both parity halves, widths 3 and 4, a tile-exact and a ragged row count, the two- and five-span builds, one member left to llmx_group_sum and a lane's later row are taken (docs/TESTS.md).
void held_push(bool timing = false) {
    std::vector<BackendPtr> d = rocm_devices(kMaxTensorWidth, timing);
    if (d.size() < 3 || gpu_profile(*d[0]).held_push_members == 0 || d.size() < gpu_profile(*d[0]).held_push_members) {
        std::cout << "backend-rocm: no group the held builds push, so no held push\n";
        return;
    }
    struct Shape {
        size_t nin, nout;
        const char* kernel;
    };
    const Shape shapes[] = {{1536, 5120, "llmx_q8_0_half8_1h2w"}, {4352, 5120, "llmx_q8_0_half8_1h5w"}, {1536, 204, "llmx_q8_0_half8_1h2w"}};
    // rocm_collective is never probed, so the devices' own join enables the peer access its forced form needs.
    const size_t widest = std::min<size_t>(d.size(), 4);
    const std::unique_ptr<Collective> joined = d[0]->join(raw(d, widest), 1, 64);
    require(joined != nullptr, "held push: the devices joined no collective");
    if (!joined) return;
    for (size_t W = std::max<size_t>(3, gpu_profile(*d[0]).held_push_members); W <= widest; ++W)
        for (const Shape& s : shapes) {
            const std::vector<Backend*> group = raw(d, W);
            // Forced to the one-shot, whose rows the held build pushes; a timed join may pick another form at these sizes.
            std::unique_ptr<Collective> c = rocm_collective(group, 1, s.nout, GpuSumForm::one_shot);
            require(c != nullptr, "ROCm devices joined no collective");
            if (!c) return;
            std::vector<BufferPtr> wb, xb, other;
            for (size_t m = 0; m < W; ++m) {
                const std::vector<uint8_t> w = q8_matrix(s.nin, s.nout, 71 + (uint32_t)m);
                const std::vector<float> x = row_classes::values(s.nin, 81 + (uint32_t)m);
                wb.push_back(d[m]->adopt(w.data(), w.size()));
                xb.push_back(d[m]->adopt(x.data(), x.size() * 4));
                other.push_back(d[m]->alloc(8, Memory::device));
            }
            // A copy after the product leaves the sum its push, so the sum is the one llmx_group_sum launch the product cannot reach; under --kernels generic the product is no held build.
            const std::string walk = std::string("rows_push:0 ") + s.kernel;
            const auto summed = [&](unsigned copies, bool generic = false) {
                for (size_t m = 0; m < W; ++m) {
                    (void)gpu_take_launches(*d[m]);
                    d[m]->generic_kernels(generic);
                    (void)d[m]->take_kernel_paths();
                    d[m]->matmul({quant::GGML_TYPE_Q8_0, {wb[m].get(), 0}}, {xb[m].get(), 0}, c->partial(m), s.nin, s.nout, 1, {}, Dtype::int8);
                    if (copies >> m & 1) d[m]->copy(*other[m], 0, *other[m], 4, 4);
                }
                c->sum_in_place(1, s.nout);
                std::vector<std::vector<float>> out;
                for (size_t m = 0; m < W; ++m) {
                    d[m]->sync();
                    out.push_back(read(*d[m], *c->partial(m).buffer, s.nout));
                    const std::map<std::string, size_t> k = gpu_take_launches(*d[m]);
                    const backend::KernelPaths record = d[m]->take_kernel_paths();
                    d[m]->generic_kernels(false);
                    const auto count = [&](const char* name) { return k.count(name) ? k.at(name) : size_t(0); };
                    const std::string at = " at width " + std::to_string(W) + ", " + std::to_string(s.nin) + " x " + std::to_string(s.nout) + ", member " + std::to_string(m);
                    if (generic)
                        require(count("llmx_group_sum") == 1 && !count("llmx_group_take") && !count(s.kernel) && record.took.empty() && record.launches.empty(),
                                "under --kernels generic a sum after a product is one llmx_group_sum launch and no row" + at);
                    else if (copies >> m & 1) require(count("llmx_group_sum") == 1 && !count("llmx_group_take") && !count(s.kernel), "a sum after a copy is one llmx_group_sum launch" + at);
                    else
                        require(count(s.kernel) == 1 && !count("llmx_group_take") && !count("llmx_group_sum") && record.took.size() == 1 && record.took.count("rows_push:0") && record.launches.size() == 1 &&
                                    record.launches.count(walk) && record.launches.at(walk) == 1,
                                std::string("a sum after a held product is ") + s.kernel + " alone, under rows_push:0 and no other row" + at);
                }
                return out;
            };
            const std::vector<std::vector<float>> want = summed((1u << W) - 1);
            for (size_t m = 1; m < W; ++m) require(same(want[m], want[0]), "every member's sum has member 0's bits");
            for (int r = 0; r < 3; ++r) {
                const std::vector<std::vector<float>> got = summed(0);
                for (size_t m = 0; m < W; ++m)
                    require(same(got[m], want[0]), "a pushed sum has the bits of the sum llmx_group_sum gives, run " + std::to_string(r) + " at width " + std::to_string(W) + ", " + std::to_string(s.nout) + " rows, member " + std::to_string(m));
            }
            for (size_t one = 0; one < 2 * W; ++one) {
                const std::vector<std::vector<float>> got = summed(one < W ? 1u << one : 0u);
                for (size_t m = 0; m < W; ++m)
                    require(same(got[m], want[0]), "a sum member " + std::to_string(one % W) + (one < W ? " leaves to llmx_group_sum" : " walks again") + " has llmx_group_sum's bits at width " + std::to_string(W) + ", " + std::to_string(s.nout) + " rows, member " + std::to_string(m));
            }
            {
                const std::vector<std::vector<float>> got = summed(0, true);
                for (size_t m = 0; m < W; ++m) require(same(got[m], want[0]), "under --kernels generic a sum after a product has the pushed sum's bits at width " + std::to_string(W) + ", " + std::to_string(s.nout) + " rows, member " + std::to_string(m));
            }
            if (&s != &shapes[0]) continue;
            // A lane's sum of the second row after a held product of the first sums the second row's own values in its own launch, as after a copy; no build pushes the product's rows for it.
            {
                std::unique_ptr<Collective> c2 = rocm_collective(group, 2, s.nout, GpuSumForm::one_shot);
                std::vector<std::vector<float>> second;
                for (size_t m = 0; m < W; ++m) second.push_back(row_classes::values(s.nout, 91 + (uint32_t)m));
                std::string push = s.kernel;
                push.back() = 'p';
                const auto lane = [&](bool copied) {
                    for (size_t m = 0; m < W; ++m) {
                        (void)gpu_take_launches(*d[m]);
                        d[m]->write(*c2->partial(m).buffer, s.nout * sizeof(float), second[m].data(), s.nout * sizeof(float));
                        d[m]->matmul({quant::GGML_TYPE_Q8_0, {wb[m].get(), 0}}, {xb[m].get(), 0}, c2->partial(m), s.nin, s.nout, 1, {}, Dtype::int8);
                        if (copied) d[m]->copy(*other[m], 0, *other[m], 4, 4);
                    }
                    c2->send(1, 1, 1, s.nout, nullptr);
                    c2->finish(1, 1, 1, s.nout);
                    std::vector<std::vector<float>> out;
                    for (size_t m = 0; m < W; ++m) {
                        d[m]->sync();
                        std::vector<float> v(s.nout);
                        d[m]->read(*c2->partial(m).buffer, s.nout * sizeof(float), v.data(), v.size() * sizeof(float));
                        out.push_back(v);
                        const std::map<std::string, size_t> k = gpu_take_launches(*d[m]);
                        const auto count = [&](const char* name) { return k.count(name) ? k.at(name) : size_t(0); };
                        require(count("llmx_group_sum") == 1 && !count("llmx_group_take") && !count(s.kernel) && !count(push.c_str()), "a lane's sum of the second row is one llmx_group_sum launch at width " + std::to_string(W) + ", member " + std::to_string(m));
                    }
                    return out;
                };
                const std::vector<std::vector<float>> plain = lane(true), got = lane(false);
                for (size_t m = 0; m < W; ++m)
                    require(same(got[m], plain[0]) && same(plain[m], plain[0]), "a lane's sum of the second row after a held product has the bits of the same sum after a copy at width " + std::to_string(W) + ", member " + std::to_string(m));
            }
            // Decode steps of 32 adds, the held product and its walk, and 8 adds more: the first 32 adds go out as their own run at the first-chunk flush (Runs).
            // The walk's arguments follow only the parity half, so after four steps the walk and the adds after it are a second run on each member and none is built.
            {
                const size_t steps = 64, warm = 4, width = 256;
                std::vector<BufferPtr> scratch, zero;
                for (size_t m = 0; m < W; ++m) {
                    scratch.push_back(d[m]->alloc(width * 4));
                    zero.push_back(d[m]->alloc(width * 4));
                }
                // The buffers' zero fills go out first, so the first step's runs are cut as every later step's.
                for (size_t m = 0; m < W; ++m) d[m]->sync();
                for (size_t t = 0; t < warm + steps; ++t) {
                    if (t == warm)
                        for (size_t m = 0; m < W; ++m) (void)d[m]->take_runs();
                    for (size_t m = 0; m < W; ++m) {
                        for (int i = 0; i < 32; ++i) d[m]->add({scratch[m].get(), 0}, {zero[m].get(), 0}, width);
                        d[m]->matmul({quant::GGML_TYPE_Q8_0, {wb[m].get(), 0}}, {xb[m].get(), 0}, c->partial(m), s.nin, s.nout, 1, {}, Dtype::int8);
                    }
                    c->sum_in_place(1, s.nout);
                    // Every member's adds are recorded before any submits, since the first submit issues every member's held work.
                    for (size_t m = 0; m < W; ++m)
                        for (int i = 0; i < 8; ++i) d[m]->add({scratch[m].get(), 0}, {zero[m].get(), 0}, width);
                    for (size_t m = 0; m < W; ++m) (void)d[m]->submit();
                }
                for (size_t m = 0; m < W; ++m) {
                    d[m]->sync();
                    const auto runs = d[m]->take_runs();
                    const std::string at = " at width " + std::to_string(W) + ", member " + std::to_string(m) + ": " + std::to_string(runs.first) + " runs launched, " + std::to_string(runs.second) + " built";
                    // A member that times launches every kernel alone (GpuBackend::runs_on), so it has no run to repeat.
                    require(timing ? runs.first == 0 && runs.second == 0 : runs.first >= 2 * steps && runs.second == 0, std::string("decode steps whose sum is the walking build ") + (timing ? "launch graph runs on members that time" : "do not repeat their graph runs") + at);
                    require(same(read(*d[m], *c->partial(m).buffer, s.nout), want[0]), "decode steps whose sum is the walking build lost llmx_group_sum's bits" + at);
                }
            }
            // A held product whose launch fails as the sum is issued, the first launch of the sum, while its peers' products push and wait for its rows: the issue throws and cancels, and the group's later sums are conservative.
            HipFn& f = hip();
            const auto held = [&] {
                for (size_t m = 0; m < W; ++m) {
                    (void)gpu_take_launches(*d[m]);
                    d[m]->matmul({quant::GGML_TYPE_Q8_0, {wb[m].get(), 0}}, {xb[m].get(), 0}, c->partial(m), s.nin, s.nout, 1, {}, Dtype::int8);
                }
            };
            held();
            summed_out(*c, d, W, s.nout);
            for (size_t m = 0; m < W; ++m) require(gpu_take_launches(*d[m]).count(s.kernel) == 1, std::string("the dry sum's ") + s.kernel + " pushes on member " + std::to_string(m));
            for (size_t m = 0; m < W; ++m) d[m]->sync();
            held();
            group_calls.launches = 0;
            group_calls.fail = 1;
            f.hipModuleLaunchKernel = counted_launch;
            require(throws([&] { summed_out(*c, d, W, s.nout); }), "a sum whose first held product failed to launch did not throw");
            f.hipModuleLaunchKernel = real_launch;
            group_calls.fail = 0;
            c->wait(0);
            for (size_t m = 0; m < W; ++m) throws([&] { d[m]->raise(0); });
            sum_calls(*c, W, false);
            std::cout << "backend-rocm: a sum whose first held product failed to launch at width " << W << " was cancelled; later sums conservative\n";
        }
    std::cout << "backend-rocm: a sum after a held 8-bit product is its walking build alone under rows_push:0, with llmx_group_sum's bits, at both halves\n";
}

// The timing group's free: member 0's graves thread, about to free a dropped buffer and outside every fence, stays in its reading of the free memory until member 0's part of a sum is on its stream.
decltype(HipFn::hipMemGetInfo) info_real = nullptr;
hipError_t info_until_sum(size_t* free, size_t* total) {
    int armed = 1;
    if (free_phase.compare_exchange_strong(armed, 2)) (void)phase_reached(3, 2000);
    return info_real(free, total);
}
hipError_t launch_then_free(hipFunction_t k, unsigned gx, unsigned gy, unsigned gz, unsigned tx, unsigned ty, unsigned tz, unsigned shared, hipStream_t s, void** args, void** extra) {
    const hipError_t e = real_launch(k, gx, gy, gz, tx, ty, tz, shared, s, args, extra);
    int waiting = 2;
    if (k == sum_kernel && free_device == used[0] && free_phase.compare_exchange_strong(waiting, 3))
        std::this_thread::sleep_for(std::chrono::milliseconds(50));   // the free is at its fence by now
    return e;
}

// Sums of timing backends, whose members flush each behind its own gate: no free of another thread runs between the members' launches of one sum, where HIP's free would wait for the first part until it gives up.
void timed_sums() {
    if (groups_refused("timed_sums")) return;
    const std::vector<BackendPtr> d = rocm_devices(2, true);
    if (d.size() < 2) {
        std::cout << "backend-rocm: one device, so no sums of timing backends\n";
        return;
    }
    HipFn& f = hip();
    real_launch = f.hipModuleLaunchKernel;
    info_real = f.hipMemGetInfo;
    free_set_real = f.hipSetDevice;
    const std::vector<Backend*> group = raw(d, 2);
    const size_t width = 97, bytes = width * sizeof(float);
    // rocm_collective is never probed, so the group's own join enables the peer access its forced form needs.
    const std::unique_ptr<Collective> joined = d[0]->join(group, 1, width);
    require(joined != nullptr, "timed sums: the two devices joined no collective");
    if (!joined) return;
    std::vector<BufferPtr> x = {group[0]->alloc(bytes), group[1]->alloc(bytes)};
    const std::vector<Slice> xs = {{x[0].get(), 0}, {x[1].get(), 0}};
    uint32_t seed = 907;
    for (const bool lane : {false, true}) {
        std::unique_ptr<Collective> c = rocm_collective(group, 64, width, GpuSumForm::one_shot);
        f.hipSetDevice = free_set;
        // The first sum gives the kernel its first launch, which no gate holds, and names member 0's kernel.
        for (int i = 0; i < 5; ++i) {
            const std::string what = std::string("timed sums: ") + (lane ? "a lane's sum" : "a sum on the members' streams") + (i ? " with a free on member 0's graves thread behind its part" : ", the kernel's first launch,");
            const group_sums::Case cs = group_sums::make(2, width, seed++);
            for (size_t m = 0; m < 2; ++m) {
                const Slice p = c->partial(m);
                group[m]->write(*x[m], 0, cs.start.data(), bytes);
                group[m]->write(*p.buffer, p.offset * sizeof(float), cs.partial[m].data(), bytes);
            }
            // A buffer of its own pages, before whose free a graves thread of a joined device reads the free memory.
            BufferPtr dropped = group[0]->alloc(size_t(16) << 20, Memory::device);
            for (Backend* b : group) b->wait(b->submit());
            bool reached = true;
            if (i) {
                f.hipMemGetInfo = info_until_sum;
                free_phase.store(1);
                dropped.reset();
                (void)group[0]->submit();
                reached = phase_reached(2, 2000);
            }
            f.hipModuleLaunchKernel = i ? launch_then_free : sum_noted;
            const auto t0 = std::chrono::steady_clock::now();
            const bool threw = throws([&] {
                if (lane) c->send(0, 0, 1, width, &xs), c->finish(0, 0, 1, width);
                else c->sum_into(xs, 1, width);
                for (Backend* b : group) b->wait(b->submit());
            });
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            f.hipModuleLaunchKernel = real_launch;
            const int phase = free_phase.exchange(0);
            f.hipMemGetInfo = info_real;
            require(!i || (reached && phase == 3), what + ": the free did not wait for member 0's part (phase " + std::to_string(phase) + "), so nothing was checked");
            bool ok = !threw;
            for (size_t m = 0; ok && m < 2; ++m) ok = same(read(*group[m], *x[m], width), group_sums::oracle(cs, false));
            require(ok && s < 5.0, what + (threw ? " threw" : ok ? "" : " is not the oracle's") + " after " + std::to_string(s) + " s");
        }
        f.hipSetDevice = free_set_real;
        sum_kernel = nullptr;
    }
    // A whole sum that a ring convolution takes, and at three members or more a sum the product launches walk, keep their bits on timing members.
    twin_checks::conv_sums(group, gpu_take_launches, require);
    held_push(true);
}

// A backend that opens beside a group's sum: 1 as its trial for a copy stream holds its streams, 2 with member 0's part out, 3 with every part out.
std::atomic<int> trial_at{0};
std::atomic<size_t> trial_early{0}, trial_late{0};   // its calls that may wait on a stream, before every part was out and after
thread_local bool trial_thread = false;
size_t trial_parts = 0;   // of the group's sum, on the launching thread alone
decltype(HipFn::hipStreamWaitValue64) trial_wait = nullptr;
decltype(HipFn::hipStreamSynchronize) trial_sync = nullptr;
decltype(HipFn::hipStreamDestroy) trial_destroy = nullptr;
decltype(HipFn::hipFree) trial_free = nullptr;
decltype(HipFn::hipHostFree) trial_host_free = nullptr;
bool trial_reached(int at, int ms) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
    while (trial_at < at)
        if (std::chrono::steady_clock::now() > until) return false;
        else std::this_thread::yield();
    return true;
}
// A call made too early is counted and held back, so the sum it would have stopped goes on.
void trial_may_wait() {
    if (!trial_thread || !trial_at) return;
    if (trial_at == 2) ++trial_early, (void)trial_reached(3, 5000);
    else ++trial_late;
}
hipError_t trial_waits(hipStream_t s, void* word, uint64_t value, unsigned how, uint64_t mask) {
    int before = 0;
    if (trial_thread && trial_at.compare_exchange_strong(before, 1)) (void)trial_reached(2, 5000);
    return trial_wait(s, word, value, how, mask);
}
hipError_t trial_launch(hipFunction_t k, unsigned gx, unsigned gy, unsigned gz, unsigned tx, unsigned ty, unsigned tz, unsigned shared, hipStream_t s, void** args, void** extra) {
    const hipError_t e = real_launch(k, gx, gy, gz, tx, ty, tz, shared, s, args, extra);
    if (trial_thread || trial_at < 1 || trial_at > 2) return e;
    if (++trial_parts == 1) {
        trial_at = 2;
        std::this_thread::sleep_for(std::chrono::milliseconds(1000));   // past the 8 streams of 50 ms each a trial takes at most
    } else trial_at = 3;
    return e;
}
// A free beside a trial for a copy stream: whether the trial's first stream stands, whether the free is about to come, and the word that lets the streams go.
std::atomic<bool> free_stands{false}, free_asked{false};
std::atomic<size_t> frees_early{0}, frees_late{0};   // other threads' frees that reached HIP before the trial let its streams go, and after
std::mutex free_word_m;
void* free_word = nullptr;   // null once the trial gives the words back
bool free_let_go() {
    const std::lock_guard<std::mutex> lock(free_word_m);
    return !free_word || static_cast<const std::atomic<uint64_t>*>(free_word)->load() == 1;
}
hipError_t free_waits(hipStream_t s, void* word, uint64_t value, unsigned how, uint64_t mask) {
    const hipError_t e = trial_wait(s, word, value, how, mask);
    if (!trial_thread || free_stands) return e;
    {
        const std::lock_guard<std::mutex> lock(free_word_m);
        free_word = word;
    }
    free_stands = true;
    while (!free_asked) std::this_thread::yield();
    // Until the free reaches HIP, or a second where the fence keeps it out.
    for (const auto t0 = std::chrono::steady_clock::now(); !frees_early && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(1);) std::this_thread::yield();
    return e;
}
// A free that comes early is counted and held back until the streams go, so that it hangs nothing.
hipError_t free_comes(void* p) {
    if (!trial_thread && free_stands) {
        if (free_let_go()) ++frees_late;
        else {
            ++frees_early;
            while (!free_let_go()) std::this_thread::yield();
        }
    }
    return trial_free(p);
}
hipError_t free_words_back(void* p) {
    if (trial_thread) {
        const std::lock_guard<std::mutex> lock(free_word_m);
        if (p == free_word) free_word = nullptr;
    }
    return trial_host_free(p);
}
// While a trial's streams wait, no other thread's free may begin: it can stand on a stream whose hardware queue lies behind a waiting one, holding the lock the trial's next wait takes (issue 3566).
void stream_trial_free() {
    HipFn& f = hip();
    // Its backend is gone, so the buffer is freed where it is dropped and at once, not by a graves thread behind a ticket nothing here records.
    BufferPtr dropped = rocm_backend(0)->alloc(1 << 20);
    trial_wait = std::exchange(f.hipStreamWaitValue64, free_waits);
    trial_free = std::exchange(f.hipFree, free_comes);
    trial_host_free = std::exchange(f.hipHostFree, free_words_back);
    BackendPtr opened;
    std::atomic<bool> open{false};
    std::thread opener([&] { trial_thread = true, opened = rocm_backend(0), open = true; });
    while (!free_stands && !open) std::this_thread::yield();
    const bool stood = free_stands;
    free_asked = true;
    dropped.reset();
    opener.join();
    // The opened backend's graves thread frees through the table, so it ends its frees before the table is put back.
    if (opened) (void)opened->memory_available();
    f.hipStreamWaitValue64 = trial_wait, f.hipFree = trial_free, f.hipHostFree = trial_host_free;
    require(stood && opened && opened->lands(), std::string("stream trial: ") + (stood ? "the trial made no copy stream" : "no trial held a stream, so nothing was checked; it needs HSA_ENABLE_SDMA=0"));
    require(frees_early + frees_late > 0, "stream trial: the dropped buffer was not freed, so nothing was checked");
    require(!frees_early, "stream trial: " + std::to_string(frees_early) + " frees of another thread reached HIP while the trial's streams waited");
}
// Without a copy engine (HSA_ENABLE_SDMA=0) a backend that opens tries streams for its copies; what the trial frees and waits for keeps out of a group's sum under way (issue 3158).
void stream_trial() {
    const std::vector<BackendPtr> d = rocm_devices(2, true);
    if (d.size() < 2) {
        std::cout << "backend-rocm: one device, so no stream trial beside a sum\n";
        return;
    }
    HipFn& f = hip();
    real_launch = f.hipModuleLaunchKernel;
    const std::vector<Backend*> group = raw(d, 2);
    const size_t width = 97, bytes = width * sizeof(float);
    const std::unique_ptr<Collective> joined = d[0]->join(group, 1, width);
    require(joined != nullptr, "stream trial: the two devices joined no collective");
    if (!joined) return;
    const std::unique_ptr<Collective> c = rocm_collective(group, 64, width, GpuSumForm::one_shot);
    std::vector<BufferPtr> x = {group[0]->alloc(bytes), group[1]->alloc(bytes)};
    const std::vector<Slice> xs = {{x[0].get(), 0}, {x[1].get(), 0}};
    for (const bool beside : {false, true}) {
        const std::string what = beside ? "stream trial: a sum beside a backend that opens" : "stream trial: a sum alone";
        const group_sums::Case cs = group_sums::make(2, width, 1311 + beside);
        for (size_t m = 0; m < 2; ++m) {
            const Slice p = c->partial(m);
            group[m]->write(*x[m], 0, cs.start.data(), bytes);
            group[m]->write(*p.buffer, p.offset * sizeof(float), cs.partial[m].data(), bytes);
        }
        for (Backend* b : group) b->wait(b->submit());
        BackendPtr opened;
        std::thread opener;
        bool held = true;
        if (beside) {
            trial_wait = std::exchange(f.hipStreamWaitValue64, trial_waits);
            trial_sync = std::exchange(f.hipStreamSynchronize, [](hipStream_t s) { return trial_may_wait(), trial_sync(s); });
            trial_destroy = std::exchange(f.hipStreamDestroy, [](hipStream_t s) { return trial_may_wait(), trial_destroy(s); });
            trial_free = std::exchange(f.hipFree, [](void* p) { return trial_may_wait(), trial_free(p); });
            trial_host_free = std::exchange(f.hipHostFree, [](void* p) { return trial_may_wait(), trial_host_free(p); });
            f.hipModuleLaunchKernel = trial_launch;
            opener = std::thread([&] { trial_thread = true, opened = rocm_backend(used.size() > 2 ? 2 : 1); });
            held = trial_reached(1, 60000);
        }
        const auto t0 = std::chrono::steady_clock::now();
        const bool threw = throws([&] {
            c->sum_into(xs, 1, width);
            for (Backend* b : group) b->wait(b->submit());
        });
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (beside) {
            opener.join();
            f.hipModuleLaunchKernel = real_launch;
            f.hipStreamWaitValue64 = trial_wait, f.hipStreamSynchronize = trial_sync, f.hipStreamDestroy = trial_destroy, f.hipFree = trial_free, f.hipHostFree = trial_host_free;
            require(held && trial_at == 3 && opened && opened->lands() && trial_late, what + ": no trial ran beside the sum (at " + std::to_string(trial_at) + "), so nothing was checked; it needs HSA_ENABLE_SDMA=0");
            require(!trial_early, what + ": " + std::to_string(trial_early) + " calls of the trial that may wait on a stream ran before every member's part was out");
        }
        bool ok = !threw;
        for (size_t m = 0; ok && m < 2; ++m) ok = same(read(*group[m], *x[m], width), group_sums::oracle(cs, false));
        require(ok && s < 10.0, what + (threw ? " threw" : ok ? "" : " is not the oracle's") + " after " + std::to_string(s) + " s");
    }
}

// What a walk sends while its total lands on the rows it sends from (rocm_walk_alone): the peers' rows wait in its slots before it starts, so only its own hold the sum back.
// Each of eight members in turn walks on one device, whose other members are buffers, and every slot it sends to must hold its rows and no total, in the product's tile and in one of the whole launch (docs/TESTS.md).
void walk_sends_rows() {
    BackendPtr g = rocm_backend(0);
    const size_t W = 8, nin = 1536, n = 16384;
    if (gpu_profile(*g).held_push_members == 0 || gpu_profile(*g).held_push_members > W) {
        std::cout << "backend-rocm: the held builds do not push on this device, so no walk alone\n";
        return;
    }
    const std::vector<uint8_t> w = q8_matrix(nin, n, 171);
    const std::vector<float> x = row_classes::values(nin, 181);
    const BufferPtr wb = g->adopt(w.data(), w.size()), xb = g->adopt(x.data(), x.size() * 4), rows = g->alloc(n * 4);
    const auto product = [&] { g->matmul({quant::GGML_TYPE_Q8_0, {wb.get(), 0}}, {xb.get(), 0}, {rows.get(), 0}, nin, n, 1, {}, Dtype::int8); };
    product();
    const std::vector<float> own = read(*g, *rows, n);
    const uint32_t armed = 0x7f800001u;   // kernels/group.h, kGroupArmed
    std::vector<BufferPtr> stages;
    for (size_t m = 0; m < W; ++m) stages.push_back(g->alloc(W * n * 4));
    for (const unsigned tile : {16u, 4096u})
        for (size_t rank = 0; rank < W; ++rank) {
            std::vector<uint32_t> slots(W * n, armed);
            for (size_t m = 0; m < W; ++m) g->write(*stages[m], 0, slots.data(), slots.size() * 4);
            std::vector<float> peers(W * n), want(n);
            for (size_t m = 0; m < W; ++m)
                for (size_t i = 0; i < n; ++i) {
                    const float v = m == rank ? own[i] : float(m + 1) * 0.25f + float(i % 97);
                    peers[m * n + i] = v;
                    want[i] = m ? want[i] + v : v;
                }
            for (size_t m = 0; m < W; ++m)
                if (m != rank) g->write(*stages[rank], m * n * 4, peers.data() + m * n, n * 4);
            const std::string at = ", member " + std::to_string(rank) + " at " + std::to_string(tile) + " blocks a tile";
            require(rocm_walk_alone(*g, product, {rows.get(), 0}, n, stages, rank, tile), "a held row launch has its walk" + at);
            require(same(read(*g, *rows, n), want), "a walk alone gives the members' sum" + at);
            size_t wrong = 0;
            for (size_t m = 0; m < W; ++m) {
                if (m == rank) continue;
                const std::vector<float> sent = read(*g, *stages[m], W * n);
                for (size_t i = 0; i < n; ++i) wrong += std::memcmp(&sent[rank * n + i], &own[i], 4) != 0;
            }
            require(wrong == 0, "a walk sends its rows, not the total written over them" + at + ": " + std::to_string(wrong) + " of " + std::to_string((W - 1) * n) + " floats wrong");
        }
    std::cout << "backend-rocm: a walk alone sends its rows to seven peers while its total lands on them\n";
}

// The collective over 2 up to kMaxTensorWidth devices where they open, fast and conservative, a sum that gives up and the epochs' wrap (docs/TESTS.md, backend-rocm).
// The wide whole sum's retry check: the first device allocation an armed test makes is refused for want of memory, so the backend settles its graves and takes it again.
std::atomic<bool> malloc_refuse{false};
hipError_t malloc_refused_once(void** p, size_t bytes) {
    if (malloc_refuse.exchange(false)) return hipErrorOutOfMemory;
    return malloc_real(p, bytes);
}

// A wide whole sum with member 0's allocation refused after its convolution is recorded settles without waiting on member 0's sum, which waits for member 1's unissued part.
void wide_whole_sum_retry() {
    if (groups_refused("wide_whole_sum_retry")) return;
    std::vector<BackendPtr> all = rocm_devices(2);
    if (all.size() < 2) {
        std::cout << "backend-rocm: one device, so no wide whole sum with a refused allocation\n";
        return;
    }
    std::vector<Backend*> d = raw(all, 2);
    const size_t C = 1024, K = 4, R = 5, off = 3, wide = 9, bytes = C * 4;
    const std::vector<float> taps = row_classes::values(C * K, 181), out0 = row_classes::values(C, 182), table = row_classes::values(C * wide, 183);
    std::vector<uint32_t> ids(wide);
    for (size_t i = 0; i < wide; ++i) ids[i] = (uint32_t)i;
    std::unique_ptr<Collective> c = d[0]->join(d, 2, C, true);
    require(c != nullptr, "wide whole sum: the two devices joined no collective");
    if (!c) return;
    std::vector<BufferPtr> tb, tab, eb, staged;
    for (size_t m = 0; m < 2; ++m) {
        tb.push_back(d[m]->adopt(taps.data(), taps.size() * 4));
        tab.push_back(d[m]->adopt(table.data(), table.size() * 4));
        eb.push_back(d[m]->alloc(table.size() * 4));
        const std::vector<float> p = row_classes::values(C, 190 + m);
        staged.push_back(d[m]->adopt(p.data(), bytes));
    }
    const auto conv = [&](size_t m, backend::StateStorage& st, Buffer& out) {
        backend::DepthwiseConv a;
        a.w = {tb[m].get(), 0}, a.channels = C, a.taps = K, a.residual_from = backend::ConvResidual::input, a.divisor = std::sqrt(5.0f);
        a.history = backend::ConvHistory::ring, a.ring_offset = off, a.ring_rows = R;
        const backend::StateView v{&st, 0, 0, 0, 1};
        d[m]->depthwise_conv({&out, 0}, CSlice(c->partial(m)), a, 0, &v, 1);
    };
    // One round: a nine-row embed makes each submission a prompt's, the staged partials are summed in place, and member 0's convolution is recorded before member 1's.
    const auto round = [&](bool refuse) {
        std::vector<std::unique_ptr<backend::StateStorage>> st;
        std::vector<BufferPtr> ob;
        for (size_t m = 0; m < 2; ++m) {
            st.push_back(d[m]->state_alloc(1, 2, backend::StateShape{}, {off + R * C}));
            ob.push_back(d[m]->adopt(out0.data(), bytes));
            d[m]->sync();
        }
        BufferPtr dropped = d[0]->alloc(bytes);
        d[0]->sync();
        for (size_t m = 0; m < 2; ++m) {
            d[m]->embed({eb[m].get(), 0}, {quant::GGML_TYPE_F32, {tab[m].get(), 0}}, C, wide, ids.data(), wide);
            const Slice p = c->partial(m);
            d[m]->copy(*p.buffer, p.offset * 4, *staged[m], 0, bytes);
        }
        dropped.reset();
        c->sum_in_place(1, C);
        conv(0, *st[0], *ob[0]);
        double s = 0;
        bool threw = false;
        if (refuse) {
            // The submit stands in for a ticket a ring wrap records inside member 0's join, which hands the dropped buffer to its graves thread.
            const auto t0 = std::chrono::steady_clock::now();
            threw = throws([&] { (void)d[0]->submit(); });
            // Where the graves thread has freed the dropped buffer first, settle finds nothing to free and the refusal throws, as any allocation past free memory does.
            malloc_refuse.store(true);
            try {
                BufferPtr more = d[0]->alloc(bytes);
            } catch (const std::bad_alloc&) {
            }
            s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            malloc_refuse.store(false);
        }
        threw = throws([&] {
            conv(1, *st[1], *ob[1]);
            for (Backend* b : d) b->wait(b->submit());
        }) || threw;
        std::vector<float> got;
        for (size_t m = 0; m < 2; ++m) {
            const std::vector<float> p = read(*d[m], *c->partial(m).buffer, C, c->partial(m).offset), o = read(*d[m], *ob[m], C);
            got.insert(got.end(), p.begin(), p.end());
            got.insert(got.end(), o.begin(), o.end());
        }
        return std::make_tuple(got, s, threw);
    };
    HipFn& f = hip();
    // Both members take the sum in their convolution from the first round; the second, with no refusal, gives the bits and must take it whole.
    (void)round(false);
    for (Backend* b : d) (void)gpu_take_launches(*b);
    const std::vector<float> want = std::get<0>(round(false));
    for (size_t m = 0; m < 2; ++m) {
        const std::map<std::string, size_t> l = gpu_take_launches(*d[m]);
        require(l.count("llmx_conv_ring_sum") && l.at("llmx_conv_ring_sum") == 1 && !l.count("llmx_group_sum"), "wide whole sum: member " + std::to_string(m) + " did not take the sum in its convolution, so the refusal is not checked");
    }
    malloc_real = f.hipMalloc;
    f.hipMalloc = malloc_refused_once;
    const auto [got, s, threw] = round(true);
    f.hipMalloc = malloc_real;
    require(!threw && s < 5.0, "a wide whole sum with an allocation on member 0 refused for want of memory " + std::string(threw ? "gave up" : "waited") + " after " + std::to_string(s) +
                                   " s: the retry's settle waited on member 0's graves thread, whose stream waits in the sum for member 1's part the host still holds");
    require(got.size() == want.size() && std::memcmp(got.data(), want.data(), got.size() * 4) == 0, "a wide whole sum with a refused allocation is not the bits of the round without it");
    std::cout << "backend-rocm: a wide whole sum with an allocation refused on member 0 between the members' convolutions settles in " << s << " s with the bits of the round without it\n";
}

// A pass cut in two parts (Collective::send): lanes sent while the other crosses, finished in place and into residuals, sent step after step as Model::cut_record sends them, and dropped; each sum bit for bit the member-order sum.
void lane_sums(const std::vector<Backend*>& group, Collective& c, size_t width, size_t a, size_t b, uint32_t& seed) {
    const size_t W = group.size(), n = (a + b) * width;
    for (size_t round = 0; round < 5; ++round) {
        std::vector<std::vector<float>> partial(W, std::vector<float>(n));
        std::vector<float> start(b * width);
        for (size_t i = 0; i < n; ++i)
            for (size_t m = 0; m < W; ++m) {
                seed = seed * 1664525u + 1013904223u;
                partial[m][i] = float(int(seed >> 16) % 2001 - 1000) / 97.0f;
            }
        for (size_t i = 0; i < start.size(); ++i) start[i] = float(int(i * 2654435761u % 4001) - 2000) / 13.0f;
        std::vector<BufferPtr> x;
        std::vector<Slice> xs;
        for (size_t m = 0; m < W; ++m) {
            x.push_back(group[m]->alloc(b * width * sizeof(float)));
            group[m]->write(*x.back(), 0, start.data(), start.size() * sizeof(float));
            xs.push_back({x.back().get(), 0});
            const Slice p = c.partial(m);
            group[m]->write(*p.buffer, p.offset * sizeof(float), partial[m].data(), a * width * sizeof(float));
        }
        c.send(0, 0, a, width, nullptr);
        for (size_t m = 0; m < W; ++m) {
            const Slice p = c.partial(m);
            group[m]->write(*p.buffer, (p.offset + a * width) * sizeof(float), partial[m].data() + a * width, b * width * sizeof(float));
        }
        c.send(1, a, b, width, &xs);
        bool refused = false;
        try { c.sum_in_place(1, width); } catch (const std::logic_error&) { refused = true; }
        require(refused, "a ROCm sum made in one call while a lane's sum is sent");
        c.finish(0, 0, a, width);
        c.finish(1, a, b, width);
        for (size_t m = 0; m < W; ++m) {
            group[m]->submit();
            std::vector<float> got(a * width), added(b * width);
            const Slice p = c.partial(m);
            group[m]->read(*p.buffer, p.offset * sizeof(float), got.data(), got.size() * sizeof(float));
            group[m]->read(*x[m], 0, added.data(), added.size() * sizeof(float));
            for (size_t i = 0; i < n; ++i) {
                float all = partial[0][i];
                for (size_t k = 1; k < W; ++k) all += partial[k][i];
                const float want = i < a * width ? all : start[i - a * width] + all;
                const float have = i < a * width ? got[i] : added[i - a * width];
                require(std::memcmp(&have, &want, sizeof(float)) == 0, "a ROCm pass cut in two parts does not sum each lane's rows in member order");
            }
        }
    }
    // Steady state as Model::cut_record runs it: each lane finished into its residual, written again and sent while the other lane's sum may cross, so each lane's parity halves are reused step after step.
    constexpr size_t kSteps = 8;
    const size_t base[2] = {0, a}, rows[2] = {a, b};
    std::vector<std::vector<std::vector<float>>> step(kSteps, std::vector<std::vector<float>>(W));
    std::vector<std::vector<BufferPtr>> res(kSteps);
    std::vector<float> start(std::max(a, b) * width);
    for (size_t i = 0; i < start.size(); ++i) start[i] = float(int(i * 40503u % 3001) - 1500) / 7.0f;
    const auto sent = [&](size_t s) {
        const size_t h = s % 2;
        for (size_t m = 0; m < W; ++m) {
            step[s][m].resize(rows[h] * width);
            for (float& v : step[s][m]) {
                seed = seed * 1664525u + 1013904223u;
                v = float(int(seed >> 16) % 2001 - 1000) / 89.0f;
            }
            const Slice p = c.partial(m);
            group[m]->write(*p.buffer, (p.offset + base[h] * width) * sizeof(float), step[s][m].data(), step[s][m].size() * sizeof(float));
            res[s].push_back(group[m]->alloc(rows[h] * width * sizeof(float)));
            group[m]->write(*res[s].back(), 0, start.data(), rows[h] * width * sizeof(float));
        }
        std::vector<Slice> xs;
        for (size_t m = 0; m < W; ++m) xs.push_back({res[s][m].get(), 0});
        c.send(h, base[h], rows[h], width, &xs);
    };
    const auto finished = [&](size_t s) { c.finish(s % 2, base[s % 2], rows[s % 2], width); };
    sent(0);
    sent(1);
    for (size_t s = 2; s < kSteps; ++s) {
        finished(s - 2);
        sent(s);
    }
    finished(kSteps - 2);
    finished(kSteps - 1);
    for (size_t m = 0; m < W; ++m) {
        group[m]->submit();
        for (size_t s = 0; s < kSteps; ++s) {
            std::vector<float> got(step[s][m].size());
            group[m]->read(*res[s][m], 0, got.data(), got.size() * sizeof(float));
            for (size_t i = 0; i < got.size(); ++i) {
                float all = step[s][0][i];
                for (size_t k = 1; k < W; ++k) all += step[s][k][i];
                const float want = start[i] + all;
                require(std::memcmp(&got[i], &want, sizeof(float)) == 0, "a ROCm lane sent again while the other lane's sum crosses does not sum its rows in member order");
            }
        }
    }
    bool refused = false;
    try { c.finish(0, 0, a, width); } catch (const std::logic_error&) { refused = true; }
    require(refused, "a ROCm lane's sum finished that was not sent");
    // A failure between a send and its finish drops the lane, after which a sum in one call is taken again and the dropped lane cannot be finished.
    sent(0);
    c.drop();
    refused = false;
    try { c.finish(0, 0, a, width); } catch (const std::logic_error&) { refused = true; }
    require(refused, "a ROCm lane's sum finished after it was dropped");
    std::vector<std::vector<float>> whole(W, std::vector<float>(a * width));
    for (size_t m = 0; m < W; ++m) {
        for (size_t i = 0; i < whole[m].size(); ++i) whole[m][i] = float(int((i + 31 * m) * 2246822519u % 2001) - 1000) / 61.0f;
        const Slice p = c.partial(m);
        group[m]->write(*p.buffer, p.offset * sizeof(float), whole[m].data(), whole[m].size() * sizeof(float));
    }
    c.sum_in_place(a, width);
    for (size_t m = 0; m < W; ++m) {
        group[m]->submit();
        std::vector<float> got(a * width);
        const Slice p = c.partial(m);
        group[m]->read(*p.buffer, p.offset * sizeof(float), got.data(), got.size() * sizeof(float));
        for (size_t i = 0; i < got.size(); ++i) {
            float all = whole[0][i];
            for (size_t k = 1; k < W; ++k) all += whole[k][i];
            require(std::memcmp(&got[i], &all, sizeof(float)) == 0, "a ROCm sum in one call after a dropped lane is not the member-order sum");
        }
    }
}

// `rates forms`, printed, never asserted: a prompt chunk's sum in place at width 2 (2048 rows of 2304, 18.9 MB) by each forced pick, each behind its rows' Q8_0 product as a pass queues them, in interleaved rounds.
// A round also times the products alone, so a pick's cost is its product plus sum less that.
void form_rates() {
    std::vector<BackendPtr> d = rocm_devices(2);
    if (d.size() < 2) {
        std::cout << "backend-rocm: rates forms needs two devices\n";
        return;
    }
    const size_t rows = 2048, width = 2304, nin = 2304, iters = 10;
    const std::vector<Backend*> group = raw(d, 2);
    struct Arm {
        const char* name;
        GpuSumForm form;
        GroupTransport transport;
    };
    const Arm arms[] = {{"shares peer_writes", GpuSumForm::shares, GroupTransport::peer_writes}, {"pulls host_writes", GpuSumForm::pulls, GroupTransport::host_writes},
                        {"one_shot peer_writes", GpuSumForm::one_shot, GroupTransport::peer_writes}};
    std::vector<BufferPtr> wb, xb, yb;
    for (size_t m = 0; m < 2; ++m) {
        const std::vector<uint8_t> w = typed_matrix(quant::GGML_TYPE_Q8_0, nin, width, 61 + (uint32_t)m);
        const std::vector<float> x = row_classes::values(nin * rows, 63 + (uint32_t)m);
        wb.push_back(d[m]->adopt(w.data(), w.size()));
        xb.push_back(d[m]->adopt(x.data(), x.size() * 4));
        yb.push_back(d[m]->alloc(rows * width * 4));
    }
    const RowRun rr{rows, rows};
    // c: the collective whose partials the products write and which sums them after each, or null for the products alone.
    const auto run = [&](Collective* c) {
        for (size_t i = 0; i < iters; ++i) {
            for (size_t m = 0; m < 2; ++m) d[m]->matmul({quant::GGML_TYPE_Q8_0, {wb[m].get(), 0}}, {xb[m].get(), 0}, c ? c->partial(m) : Slice{yb[m].get(), 0}, nin, width, rows, {&rr, 1}, Dtype::int8);
            if (c) c->sum_in_place(rows, width);
        }
        for (size_t m = 0; m < 2; ++m) d[m]->sync();
        for (size_t m = 0; m < 2; ++m) d[m]->raise(0);
    };
    const auto ms = [&](Collective* c) {
        const auto t0 = std::chrono::steady_clock::now();
        run(c);
        return 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / iters;
    };
    // rocm_collective is never probed, so the group's own join enables the peer access the forced peer_writes forms need, as a model's group would have.
    const std::unique_ptr<Collective> joined = d[0]->join(group, 1, width);
    require(joined != nullptr, "rates forms: the two devices joined no collective");
    const auto arm_ms = [&](const Arm& a) {
        std::unique_ptr<Collective> c = rocm_collective(group, rows, width, a.form, a.transport);
        run(c.get());
        return ms(c.get());
    };
    run(nullptr);
    std::cout << "backend-rocm: rates forms; 2048 x 2304 sum in place at width 2 behind its Q8_0 product (int8, nin 2304): ms a product + sum, ms over the products alone\n";
    const size_t n_arms = sizeof(arms) / sizeof(arms[0]);
    for (int round = 0; round < 5; ++round) {
        const double alone = ms(nullptr);
        std::printf("backend-rocm: forms round %d products alone %.3f ms\n", round, alone);
        for (size_t k = 0; k < n_arms; ++k) {
            const size_t a = round % 2 ? n_arms - 1 - k : k;
            const double t = arm_ms(arms[a]);
            std::printf("backend-rocm: forms round %d %s %.3f ms, sum %.3f ms\n", round, arms[a].name, t, t - alone);
        }
    }
    std::fflush(stdout);
}

// `rates beside` prints eight layers of a prompt pass on tensor groups at Qwen3.6-27B's width, two pairs at once where four devices open, each phase summed whole or cut in two parts (docs/TENSOR-SPLIT.md, section 4.3).
// `lanes`, where given, is the form every lane's sum of the cut arm is forced to, on a collective of its own beside the joined one the whole arm sums on.
void beside_rates(const GpuSumForm* lanes) {
    std::vector<BackendPtr> d = rocm_devices(4);
    constexpr size_t width = 5120, layers = 8, most = 4096;
    struct Group {
        std::vector<Backend*> members;
        std::unique_ptr<Collective> c, lanes;
        std::vector<std::array<BufferPtr, 4>> w;
        std::vector<BufferPtr> x, h, res;
    };
    for (size_t W : {size_t(2), size_t(4)}) {
        if (d.size() < W) break;
        std::vector<Group> groups(W == 2 && d.size() >= 4 ? 2 : 1);
        const size_t shapes[4][2] = {{width, 10240 / W}, {6144 / W, width}, {width, 2 * 17408 / W}, {17408 / W, width}};
        const std::vector<float> v = row_classes::values(most * width, 903);
        for (size_t gi = 0; gi < groups.size(); ++gi) {
            Group& G = groups[gi];
            for (size_t m = 0; m < W; ++m) G.members.push_back(d[gi * W + m].get());
            G.c = G.members[0]->join(G.members, most, width);
            if (lanes) G.lanes = rocm_collective(G.members, most, width, *lanes);
            for (size_t m = 0; m < W; ++m) {
                Backend& b = *G.members[m];
                std::array<BufferPtr, 4> ws;
                for (size_t k = 0; k < 4; ++k) {
                    const std::vector<uint8_t> q = typed_matrix(quant::GGML_TYPE_Q8_0, shapes[k][0], shapes[k][1], uint32_t(11 + k + m));
                    ws[k] = b.adopt(q.data(), q.size());
                }
                G.w.push_back(std::move(ws));
                G.x.push_back(b.adopt(v.data(), v.size() * sizeof(float)));
                G.h.push_back(b.alloc(most * 2 * 17408 / W * sizeof(float)));
                G.res.push_back(b.alloc(most * width * sizeof(float)));
            }
        }
        // One phase of member m over rows [base, base + R) of a pass of T rows: the mixer's or the FFN's two products, the second writing the member's partial rows.
        const auto phase = [&](Group& G, Collective& c, size_t m, int ph, size_t base, size_t R, size_t T) {
            Backend& b = *G.members[m];
            const RowRun rr{R, T};
            const Slice p = c.partial(m);
            const size_t k = ph ? 2 : 0;
            b.matmul({quant::GGML_TYPE_Q8_0, {G.w[m][k].get(), 0}}, {G.x[m].get(), base * width}, {G.h[m].get(), 0}, shapes[k][0], shapes[k][1], R, {&rr, 1}, Dtype::int8);
            b.matmul({quant::GGML_TYPE_Q8_0, {G.w[m][k + 1].get(), 0}}, {G.h[m].get(), 0}, {p.buffer, p.offset + base * width}, shapes[k + 1][0], shapes[k + 1][1], R, {&rr, 1}, Dtype::int8);
        };
        const auto residual = [&](Group& G, size_t base) {
            std::vector<Slice> r;
            for (const BufferPtr& b : G.res) r.push_back({b.get(), base * width});
            return r;
        };
        // arm 0 computes alone, 1 sums each phase whole, 2 cuts each phase at T / 2; the ms a layer, the median of five passes after one.
        const auto pass_ms = [&](int arm, size_t T) {
            const size_t R = T / 2;
            std::vector<double> t;
            for (int rep = 0; rep < 6; ++rep) {
                const auto t0 = std::chrono::steady_clock::now();
                for (Group& G : groups) {
                    Collective& C = arm == 2 && G.lanes ? *G.lanes : *G.c;
                    bool sent[2] = {false, false};
                    for (size_t l = 0; l < layers; ++l)
                        for (int ph = 0; ph < 2; ++ph) {
                            if (arm < 2) {
                                for (size_t m = 0; m < W; ++m) phase(G, C, m, ph, 0, T, T);
                                if (arm == 1) C.sum_into(residual(G, 0), T, width);
                                continue;
                            }
                            for (size_t hh = 0; hh < 2; ++hh) {
                                const std::vector<Slice> r = residual(G, hh * R);
                                if (sent[hh]) C.finish(hh, hh * R, R, width);
                                for (size_t m = 0; m < W; ++m) phase(G, C, m, ph, hh * R, R, T);
                                C.send(hh, hh * R, R, width, &r);
                                sent[hh] = true;
                            }
                        }
                    for (size_t hh = 0; hh < 2 && arm == 2; ++hh) C.finish(hh, hh * R, R, width);
                }
                for (Group& G : groups)
                    for (Backend* b : G.members) b->sync();
                if (rep) t.push_back(1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / layers);
            }
            std::sort(t.begin(), t.end());
            return std::pair<double, double>{t[2], t[4] - t[0]};
        };
        for (size_t T : {128, 192, 256, 320, 384, 512, 768, 1024, 2048, 4096}) {
            const auto [c, cs] = pass_ms(0, T);
            const auto [whole, ws] = pass_ms(1, T);
            const auto [cut, cts] = pass_ms(2, T);
            std::printf("backend-rocm: beside %zux%zu cap %zu lanes %s rows %zu (parts of %zu): compute %.3f ms, whole %.3f ms (spread %.3f), cut %.3f ms (spread %.3f), cut against whole %+.1f%%, sums %.3f whole %.3f cut a layer\n",
                        groups.size(), W, kBesideBlocks, lanes ? sum_form_name(*lanes) : "timed", T, T / 2, c, whole, ws, cut, cts, 100.0 * (whole - cut) / whole, whole - c, cut - c);
            std::fflush(stdout);
        }
    }
}

// Collectives against a device's hardware queues (docs/TESTS.md, backend-rocm-queues): four collectives on a pair open no stream past a beside and a copy stream a backend.
// Their eight lane sums in flight, 500 rounds, must never give up where HIP gives the process eight queues a device, two to a pipe, which a stream of each collective's own shares between spinning sums.
void queues() {
    HipFn& f = hip();
    std::vector<BackendPtr> d = rocm_devices(2);
    if (d.size() < 2) {
        std::cout << "backend-rocm queues: one device, so no collective\n";
        return;
    }
    const std::vector<Backend*> group = raw(d, 2);
    constexpr size_t rows = 256, half = 128, width = 97, kRounds = 500;
    // The join turns peer access on for the forced collectives' peer writes, as the product's join does.
    std::unique_ptr<Collective> joined = d[0]->join(group, rows, width);
    require(joined != nullptr, "two ROCm devices joined no collective");
    if (!joined) return;
    real_stream = f.hipStreamCreateWithFlags;
    f.hipStreamCreateWithFlags = counted_stream;
    streams_made = 0;
    std::vector<std::unique_ptr<Collective>> cs;
    for (const GpuSumForm form : {GpuSumForm::one_shot, GpuSumForm::chain, GpuSumForm::shares, GpuSumForm::one_shot}) cs.push_back(rocm_collective(group, rows, width, form));
    // A fifth collective under host writes sums whole on the members' streams while the lanes cross beside.
    cs.push_back(rocm_collective(group, rows, width, GpuSumForm::one_shot, GroupTransport::host_writes));
    f.hipStreamCreateWithFlags = real_stream;
    require(streams_made <= 4, "five collectives on two ROCm backends opened " + std::to_string(streams_made) + " streams, more than a beside and a copy stream a backend");
    for (size_t k = 0; k + 1 < cs.size(); ++k) require(cs[k]->copies_beside(half * width), "a lane sum of the queues check does not cross beside");
    // Member 0 holds 1 and member 1 holds 2 in every float, written again each round, so every sum gives 3.
    const std::vector<float> held[2] = {std::vector<float>(rows * width, 1.0f), std::vector<float>(rows * width, 2.0f)};
    double worst = 0;
    for (size_t r = 0; r < kRounds; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        for (const auto& c : cs)
            for (size_t m = 0; m < 2; ++m) {
                const Slice p = c->partial(m);
                group[m]->write(*p.buffer, p.offset * sizeof(float), held[m].data(), rows * width * sizeof(float));
            }
        for (size_t k = 0; k + 1 < cs.size(); ++k) cs[k]->send(0, 0, half, width, nullptr), cs[k]->send(1, half, half, width, nullptr);
        cs.back()->sum_in_place(rows, width);
        for (size_t k = 0; k + 1 < cs.size(); ++k) cs[k]->finish(0, 0, half, width), cs[k]->finish(1, half, half, width);
        for (Backend* b : group) b->sync();
        worst = std::max(worst, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        if (worst >= 5.0) break;
    }
    size_t wrong = 0;
    for (const auto& c : cs)
        for (size_t m = 0; m < 2; ++m) {
            std::vector<float> got(rows * width);
            const Slice p = c->partial(m);
            group[m]->read(*p.buffer, p.offset * sizeof(float), got.data(), got.size() * sizeof(float));
            for (float v : got) wrong += v != 3.0f;
        }
    require(wrong == 0, "the queues check's lane sums gave " + std::to_string(wrong) + " floats other than their members' sum");
    require(worst < 5.0, "a round of the queues check's lane sums took " + std::to_string(worst) + " s, a sum that waited for a peer its pipe did not run");
    std::cout << "backend-rocm queues: 4 collectives on 2 devices opened " << streams_made << " streams; " << kRounds << " rounds of 8 lane sums, slowest " << worst * 1e3 << " ms\n";
}

decltype(HipFn::hipEventRecord) real_record = nullptr;
decltype(HipFn::hipSetDevice) real_set = nullptr;
hipEvent_t record_probe[2] = {};   // one a test device, recorded on the device the caller last set
thread_local int record_device = 0;
int records_stalled = 0;   // records that found their stream still running after kRecordWaitMs
constexpr int kRecordWaitMs = 2000;
// A record that first waits for its stream, as a record does while another thread frees memory of the device, since hipFree waits for every stream of the device under the lock a record takes.
hipError_t record_behind(hipEvent_t e, hipStream_t s) {
    HipFn& f = hip();
    if (real_record(record_probe[record_device], s) == hipSuccess) {
        const auto t0 = std::chrono::steady_clock::now();
        while (f.hipEventQuery(record_probe[record_device]) == hipErrorNotReady)
            if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(kRecordWaitMs)) {
                ++records_stalled;
                break;
            }
    }
    return real_record(e, s);
}
hipError_t set_noted(int device) {
    record_device = device == used[1] ? 1 : 0;
    return real_set(device);
}

// Lane sums beside on two devices whose every event record waits for its stream, as under a free on another thread: a record behind a member's sum whose peer has not launched holds that sum until it gives up (docs/TESTS.md, backend-rocm).
void records_behind_sums() {
    if (groups_refused("records_behind_sums")) return;
    HipFn& f = hip();
    std::vector<BackendPtr> d = rocm_devices(2);
    if (d.size() < 2) return;
    const std::vector<Backend*> group = raw(d, 2);
    constexpr size_t rows = 256, half = 128, width = 97, kRounds = 20;
    // The join turns peer access on for the forced collectives' peer writes, as the product's join does.
    std::unique_ptr<Collective> joined = d[0]->join(group, rows, width);
    require(joined != nullptr, "two ROCm devices joined no collective");
    if (!joined) return;
    std::vector<std::unique_ptr<Collective>> cs;
    for (const GpuSumForm form : {GpuSumForm::one_shot, GpuSumForm::chain, GpuSumForm::shares}) cs.push_back(rocm_collective(group, rows, width, form));
    for (const auto& c : cs) require(c->copies_beside(half * width), "a lane sum of the records check does not cross beside");
    for (int k = 0; k < 2; ++k) {
        (void)f.hipSetDevice(used[k]);
        require(f.hipEventCreateWithFlags(&record_probe[k], hipEventDisableTiming) == hipSuccess, "the records check made no event");
    }
    real_record = f.hipEventRecord;
    real_set = f.hipSetDevice;
    f.hipEventRecord = record_behind;
    f.hipSetDevice = set_noted;
    records_stalled = 0;
    // Member 0 holds 1 and member 1 holds 2 in every float, written again each round, so every sum gives 3.
    const std::vector<float> held[2] = {std::vector<float>(rows * width, 1.0f), std::vector<float>(rows * width, 2.0f)};
    size_t r = 0;
    for (; r < kRounds && !records_stalled; ++r) {
        for (const auto& c : cs)
            for (size_t m = 0; m < 2; ++m) {
                const Slice p = c->partial(m);
                group[m]->write(*p.buffer, p.offset * sizeof(float), held[m].data(), rows * width * sizeof(float));
            }
        for (const auto& c : cs) c->send(0, 0, half, width, nullptr), c->send(1, half, half, width, nullptr);
        for (const auto& c : cs) c->finish(0, 0, half, width), c->finish(1, half, half, width);
        for (Backend* b : group) b->sync();
    }
    f.hipEventRecord = real_record;
    f.hipSetDevice = real_set;
    for (hipEvent_t e : record_probe) (void)f.hipEventDestroy(e);
    require(records_stalled == 0, "a record on a ROCm lane sum's stream waited " + std::to_string(kRecordWaitMs) + " ms behind a sum whose peer had not launched");
    size_t wrong = 0;
    for (const auto& c : cs)
        for (size_t m = 0; m < 2; ++m) {
            std::vector<float> got(rows * width);
            const Slice p = c->partial(m);
            group[m]->read(*p.buffer, p.offset * sizeof(float), got.data(), got.size() * sizeof(float));
            for (float v : got) wrong += v != 3.0f;
        }
    require(wrong == 0, "the records check's lane sums gave " + std::to_string(wrong) + " floats other than their members' sum");
    std::cout << "backend-rocm records behind sums: " << r << " rounds of 6 lane sums, " << records_stalled << " records stalled\n";
}

void collective() {
    if (groups_refused("collective")) return;
    HipFn& f = hip();
    real_launch = f.hipModuleLaunchKernel;
    real_copy = f.hipMemcpyAsync;
    real_uncached = f.hipExtMallocWithFlags;
    std::vector<BackendPtr> d = rocm_devices(kMaxTensorWidth);
    if (d.size() < 2) {
        std::cout << "backend-rocm: one device, so no collective\n";
        return;
    }
    uint32_t seed = 101;
    auto print = [](bool ok, const std::string& what) { require(ok, what); };
    for (size_t W = 2; W <= d.size(); ++W) {
        const std::vector<Backend*> group = raw(d, W);
        std::unique_ptr<Collective> c = d[0]->join(group, 64, 97);
        require(c != nullptr, "ROCm devices joined no collective");
        if (!c) return;
        sum_calls(*c, W, true);
        group_sums::check(group, *c, 97, {1, 3, 64}, seed, print);
        seed += 100;
        sums_in_flight(group, *c, 97, seed);
        seed += 100;
        lane_sums(group, *c, 97, 40, 24, seed);
        group_sums::latent_join(group, seed + 50, print);
        const size_t least = W >= 4 ? 64 : 128;
        require(c->copies_beside(least * 97) && !c->copies_beside(least * 97 - 1), "a ROCm group's lane sums copy beside from 128 rows of its width at two or three members and 64 from four");
        // A collective for fewer rows of the same group takes the cached path and its own signals.
        std::unique_ptr<Collective> small = d[0]->join(group, 2, 97);
        group_sums::check(group, *small, 97, {1, 2}, seed, print);
        seed += 100;
        // Each form forced across the devices, about a chain's chunk and at 17 chunks, peer access on from the join above; draws also about its runs of 16 units a share and where the c6 timing saw it take over.
        for (const GpuSumForm form : {GpuSumForm::one_shot, GpuSumForm::chain, GpuSumForm::wrap, GpuSumForm::shares, GpuSumForm::draws}) {
            const size_t cap = 17 * 4 * 4096 + 5;
            std::unique_ptr<Collective> forced = rocm_collective(group, cap, 1, form);
            std::vector<size_t> sizes = {1, 4 * W + 1, 4 * 4096 + 1, cap};
            if (form == GpuSumForm::draws) sizes.insert(sizes.end(), {64 * W - 1, 64 * W, 64 * W + 1, 64 * 16 * W + 3, 20480, 65536, 65537});
            group_sums::check(group, *forced, 1, sizes, seed, print);
            seed += 100;
            lane_sums(group, *forced, 1, 4 * 4096 + 4, 4 * 4096 + 1, seed);
            seed += 100;
            // Sums back to back with no host wait between them, which reread the same peer slots in consecutive kernels; draws read them remotely, so a stale read shows here.
            for (int r = 0; r < 4; ++r) sums_in_flight(group, *forced, 1, seed + r * 16);
            seed += 100;
            // The draws also at 25, 128, 512, 1025 and 2062 units, whose blocks reread lines a cache still holds; far larger sums evict them, so only these catch a stale read.
            const size_t draw_rows[][2] = {{100, 512}, {2048, 4100}, {8248, 100}};
            if (form == GpuSumForm::draws)
                for (const auto& r : draw_rows) {
                    sums_in_flight(group, *forced, 1, seed, r[0], r[1]);
                    seed += 16;
                }
        }
        // The join times draws beside the other forms on the cards (stderr names each size's pick), and every pick it keeps sums exactly at the timed sizes.
        std::unique_ptr<Collective> timed = d[0]->join(group, 640, 1024);
        group_sums::check(group, *timed, 1024, {1, 4, 5, 20, 40, 80, 160, 320, 640}, seed, print);
        seed += 100;
        // The member order timed for the group is an order of its members, asked again the same, and the group in that order sums in its member order.
        const std::vector<size_t> order = d[0]->member_order(group, W, 64, 97);
        std::vector<size_t> sorted = order;
        std::sort(sorted.begin(), sorted.end());
        bool permutes = sorted.size() == W;
        for (size_t k = 0; permutes && k < W; ++k) permutes = sorted[k] == k;
        require(permutes && d[0]->member_order(group, W, 64, 97) == order, "a ROCm group's member order is not one order of its members, kept");
        std::vector<Backend*> ordered;
        for (size_t k : order) ordered.push_back(group[k]);
        std::unique_ptr<Collective> moved = ordered[0]->join(ordered, 64, 97);
        group_sums::check(ordered, *moved, 97, {1, 64}, seed, print);
        seed += 100;
        std::cout << "backend-rocm: a collective of " << W << " devices sums in member order by peer writes, two sums in flight, in each form forced and in its timed member order\n";
    }
    if (d.size() >= 4) {
        // The pick over every device in groups of two is a permutation of them, each device once, asked again the same, and each group it forms sums in its member order.
        const size_t N = d.size() / 2 * 2;
        const std::vector<Backend*> listing = raw(d, N);
        const std::vector<size_t> pick = d[0]->member_order(listing, 2, 64, 97);
        std::vector<size_t> sorted = pick;
        std::sort(sorted.begin(), sorted.end());
        bool permutes = sorted.size() == N;
        for (size_t k = 0; permutes && k < N; ++k) permutes = sorted[k] == k;
        require(permutes && d[0]->member_order(listing, 2, 64, 97) == pick, "a ROCm pick of groups is not one permutation of the devices, kept");
        // Each group in listing order and the groups by their first member, so timing noise between near ties cannot pick another order of the same groups.
        bool canonical = pick[0] == 0;
        for (size_t g = 0; g < N; g += 2) canonical = canonical && pick[g] < pick[g + 1] && (g == 0 || pick[g - 2] < pick[g]);
        require(canonical, "a ROCm pick of groups does not keep each group and the groups in listing order");
        for (size_t g = 0; permutes && g < N; g += 2) {
            const std::vector<Backend*> pair{listing[pick[g]], listing[pick[g + 1]]};
            std::unique_ptr<Collective> c = pair[0]->join(pair, 64, 97);
            group_sums::check(pair, *c, 97, {1, 64}, seed, print);
            seed += 100;
        }
        std::cout << "backend-rocm: a pick of " << N / 2 << " groups of two over " << N << " devices is a permutation of them, kept, each group summing in its member order\n";
    }
    {
        // Devices that cannot reach each other's memory sum by host writes, and by pulls where those are forced, the same bytes.
        std::vector<BackendPtr> e = rocm_devices(d.size());
        const auto can = f.hipDeviceCanAccessPeer;
        f.hipDeviceCanAccessPeer = no_peer;
        std::unique_ptr<Collective> c = e[0]->join(raw(e, e.size()), 64, 97);
        f.hipDeviceCanAccessPeer = can;
        sum_calls(*c, e.size(), true);
        group_sums::check(raw(e, e.size()), *c, 97, {1, 3, 64}, seed, print);
        seed += 100;
        sums_in_flight(raw(e, e.size()), *c, 97, seed);
        seed += 100;
        std::unique_ptr<Collective> pulls = rocm_collective(raw(e, e.size()), 64, 97, GpuSumForm::one_shot, GroupTransport::pulls);
        sum_calls(*pulls, e.size(), false);
        group_sums::check(raw(e, e.size()), *pulls, 97, {1, 3, 64}, seed, print);
        seed += 100;
        sums_in_flight(raw(e, e.size()), *pulls, 97, seed);
        seed += 100;
        lane_sums(raw(e, e.size()), *pulls, 97, 40, 24, seed);
        require(!pulls->copies_beside(size_t(1) << 40), "a ROCm group that pulls sends lane sums beside");
        std::cout << "backend-rocm: a collective of " << e.size() << " devices without peer access sums by host writes, and forced to pulls, the same bytes\n";
    }
    {
        // A member whose launch HIP refuses: the sum throws, the host cancels it so its launched peer stops waiting and leaves NaN, which the collective tells and no backend throws, and every later sum is conservative and exact.
        std::vector<BackendPtr> e = rocm_devices(2);
        std::unique_ptr<Collective> c = e[0]->join(raw(e, 2), 64, 97);
        const std::vector<float> rows(97, 1.0f);
        for (size_t m = 0; m < 2; ++m) e[m]->write(*c->partial(m).buffer, 0, rows.data(), rows.size() * sizeof(float));
        group_calls.launches = 0;
        group_calls.fail = 2;
        f.hipModuleLaunchKernel = counted_launch;
        const auto from = std::chrono::steady_clock::now();
        require(throws([&] { summed_out(*c, e, 2); }), "a group sum whose peer's launch failed did not throw");
        f.hipModuleLaunchKernel = real_launch;
        group_calls.fail = 0;
        c->wait(0);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - from).count();
        require(s < 0.5, "a group sum whose peer's launch failed waited " + std::to_string(s) + " s, past 0.5 s");
        require(c->gave_up() && c->gave_up(), "a group sum cancelled for a refused launch is not told each time it is asked");
        for (BackendPtr& b : e) require(!throws([&] { b->raise(0); }), "a cancelled group sum threw on a backend, which its collective tells");
        bool poisoned = true;
        for (float v : read(*e[0], *c->partial(0).buffer, 97)) poisoned = poisoned && std::isnan(v);
        require(poisoned, "a group sum that gave up left values other than NaN");
        sum_calls(*c, 2, false);
        group_sums::check(raw(e, 2), *c, 97, {1, 64}, seed, print);
        seed += 100;
        std::cout << "backend-rocm: a group sum whose peer's launch failed was cancelled in " << s << " s; later sums conservative and exact\n";
    }
    {
        // A launch that fails while join times the forms: join does not throw, the group is conservative from then on and its sums are exact.
        std::vector<BackendPtr> e = rocm_devices(2);
        group_calls.launches = 0;
        group_calls.fail = 15;   // the add checks, each transport's probe armings and sum, then the collective's armings for both transports, two launches each, come first
        f.hipModuleLaunchKernel = counted_launch;
        std::unique_ptr<Collective> c;
        require(!throws([&] { c = e[0]->join(raw(e, 2), 64, 97); }), "a launch that failed while join timed the forms threw out of join");
        f.hipModuleLaunchKernel = real_launch;
        group_calls.fail = 0;
        require(c != nullptr, "a join whose timing failed made no collective");
        if (c) {
            sum_calls(*c, 2, false);
            group_sums::check(raw(e, 2), *c, 97, {1, 64}, seed, print);
            seed += 100;
        }
        std::cout << "backend-rocm: a launch that failed while join timed the forms left the group conservative and exact\n";
    }
    {
        // A serving sum whose peer comes late gives up: its collective tells it from then on and no call throws it, the sums after it are conservative and exact, and the members joined again sum fast (Model::settle_sums).
        std::vector<BackendPtr> e = rocm_devices(2);
        std::unique_ptr<Collective> c = e[0]->join(raw(e, 2), 64, 97);
        require(!c->gave_up(), "a group with no late member gave up a sum");
        sum_calls(*c, 2, true);
        late_sums = {1};
        f.hipModuleLaunchKernel = late_sum_launch;
        const bool threw = throws([&] { summed_out(*c, e, 2); });
        c->wait(0);
        f.hipModuleLaunchKernel = real_launch;
        require(!threw && late_sums.planted == 1, "a sum with a late member threw as it was issued, or met " + std::to_string(late_sums.planted) + " late members");
        require(c->gave_up() && c->gave_up(), "a sum that gave up on a late member is not told each time it is asked");
        for (BackendPtr& b : e) require(!throws([&] { b->raise(0); }), "a sum that gave up threw on a backend, which its collective tells");
        sum_calls(*c, 2, false);
        group_sums::check(raw(e, 2), *c, 97, {1, 64}, seed, print);
        seed += 100;
        c.reset();
        c = e[0]->join(raw(e, 2), 64, 97);
        require(!c->gave_up(), "a group joined again tells the give-up of the one before");
        sum_calls(*c, 2, true);
        group_sums::check(raw(e, 2), *c, 97, {1, 64}, seed, print);
        seed += 100;
        std::cout << "backend-rocm: a sum that gave up on a late member was told by its collective; its group summed by pulls, and fast when joined again\n";
    }
    for (const int sums : {1, 2}) {
        // A sum that gives up while join times the forms, its peer late: the group is timed once more and stays fast, a second one leaves it on pulls, and neither throws past join or changes a later sum.
        std::vector<BackendPtr> e = rocm_devices(2);
        late_sums = {sums};
        f.hipModuleLaunchKernel = late_sum_launch;
        std::unique_ptr<Collective> c;
        const bool threw = throws([&] { c = e[0]->join(raw(e, 2), 64, 97); });
        f.hipModuleLaunchKernel = real_launch;
        const std::string what = "a join whose timing gave up " + std::to_string(sums) + " time" + (sums > 1 ? "s" : "");
        require(!threw && c, what + " threw");
        require(late_sums.planted == sums, what + " met " + std::to_string(late_sums.planted) + " late members");
        if (!c) continue;
        for (BackendPtr& b : e) require(!throws([&] { b->raise(0); }), what + " left a fault that a later call throws");
        sum_calls(*c, 2, sums == 1);
        group_sums::check(raw(e, 2), *c, 97, {1, 64}, seed, print);
        seed += 100;
        std::cout << "backend-rocm: " << what << (sums == 1 ? " timed the group once more and sums fast and exact\n" : " sums by pulls and exact\n");
    }
    {
        std::vector<BackendPtr> e = rocm_devices(2);
        const auto launches = [](Backend& b) {
            size_t n = 0;
            for (const auto& [name, count] : gpu_take_launches(b)) n += count;
            return n;
        };
        group_sums::past_timed(raw(e, 2), seed, launches, print);
        seed += 100;
        std::cout << "backend-rocm: a join of fewer rows than its group's order covered times nothing again, and a sum past the largest size timed is exact\n";
    }
    {
        std::vector<BackendPtr> e = rocm_devices(2);
        real_pinned = f.hipHostMalloc;
        const group_sums::Replaced alone(f.hipDeviceCanAccessPeer, no_peer);
        const std::unique_ptr<Collective> c = group_sums::refused_staging(raw(e, 2), seed, [&](bool on) { f.hipHostMalloc = on ? little_pinned : real_pinned; }, print);
        if (c) sum_calls(*c, 2, false);
        seed += 100;
        std::cout << "backend-rocm: a join whose host refuses its staging sums by pulls and exact\n";
    }
    {
        // A member whose launch comes after a host stall longer than the probe's wait, within kSumTimeoutMs: its peer is alive but late, so the sum stays fast and exact and nothing throws.
        std::vector<BackendPtr> e = rocm_devices(2);
        std::unique_ptr<Collective> c = e[0]->join(raw(e, 2), 64, 97);
        std::vector<float> rows(97), want(97);
        for (size_t i = 0; i < 97; ++i) {
            rows[i] = float((int)(i % 13) - 6) * 0.25f;
            want[i] = rows[i] + rows[i];
        }
        for (size_t m = 0; m < 2; ++m) e[m]->write(*c->partial(m).buffer, 0, rows.data(), rows.size() * sizeof(float));
        group_calls.launches = 0;
        group_calls.late = 2;
        f.hipModuleLaunchKernel = counted_launch;
        c->sum_in_place(1, 97);
        f.hipModuleLaunchKernel = real_launch;
        group_calls.late = 0;
        c->wait(0);
        require(!throws([&] { e[0]->raise(0); }) && !throws([&] { e[1]->raise(0); }), "a group sum whose peer launched late threw");
        for (size_t m = 0; m < 2; ++m)
            require(read(*e[m], *c->partial(m).buffer, 97) == want, "a group sum whose peer launched late did not give the members' sum on member " + std::to_string(m));
        sum_calls(*c, 2, true);
        std::cout << "backend-rocm: a group sum whose peer launched 2.5 s late stays fast and exact\n";
    }
    {
        // Epochs seeded below the 32-bit wrap: twelve sums in a chain, whose meetings count them, cross it, skipping 0, each exact.
        std::vector<BackendPtr> e = rocm_devices(2);
        group_calls.areas.clear();
        f.hipExtMallocWithFlags = kept_uncached;
        std::unique_ptr<Collective> c = rocm_collective(raw(e, 2), 64, 97, GpuSumForm::chain);
        f.hipExtMallocWithFlags = real_uncached;
        require(group_calls.areas.size() >= 2, "a fast collective made no uncached areas");
        if (group_calls.areas.size() < 2) return;
        const std::vector<void*> areas(group_calls.areas.end() - 2, group_calls.areas.end());
        const std::vector<unsigned> seeded(16, 0xfffffffcu);
        for (size_t m = 0; m < 2; ++m) {
            e[m]->sync();
            hip_check(f.hipSetDevice(used[m]), "hipSetDevice");
            hip_check(f.hipMemcpyAsync(areas[m], seeded.data(), seeded.size() * sizeof(unsigned), hipMemcpyHostToDevice, nullptr), "hipMemcpyAsync");
            hip_check(f.hipStreamSynchronize(nullptr), "hipStreamSynchronize");
        }
        group_sums::check(raw(e, 2), *c, 97, {1, 1, 1}, seed, print);
        for (size_t m = 0; m < 2; ++m) {
            e[m]->sync();
            unsigned epoch = 0;
            hip_check(f.hipSetDevice(used[m]), "hipSetDevice");
            hip_check(f.hipMemcpyAsync(&epoch, areas[m], sizeof(epoch), hipMemcpyDeviceToHost, nullptr), "hipMemcpyAsync");
            hip_check(f.hipStreamSynchronize(nullptr), "hipStreamSynchronize");
            require(epoch == 9, "twelve group sums from epoch 0xfffffffc ended at epoch " + std::to_string(epoch) + ", not 9");
        }
        std::cout << "backend-rocm: twelve group sums across the epochs' wrap, skipping 0, each exact\n";
    }
    {
        // A head group's logits rows: each member copies its slice into one host memory that every member wraps, the first registering it.
        const size_t n = 4096, bytes = 2 * n * sizeof(float);
        core::HostPages host(bytes);
        void* pages = host.data();
        std::vector<BufferPtr> views;
        for (size_t m = 0; m < 2; ++m) views.push_back(d[m]->wrap_host(pages, bytes));
        require(views[0] && views[1] && views[0]->host_ptr() == pages && views[1]->host_ptr() == pages, "ROCm members did not wrap one host memory");
        std::vector<std::vector<float>> want(2, std::vector<float>(n));
        for (size_t m = 0; m < 2; ++m) {
            for (size_t i = 0; i < n; ++i) want[m][i] = float(m * n + i) * 0.25f;
            BufferPtr src = d[m]->alloc(n * sizeof(float));
            d[m]->write(*src, 0, want[m].data(), n * sizeof(float));
            d[m]->copy(*views[m], m * n * sizeof(float), *src, 0, n * sizeof(float));
            d[m]->wait(d[m]->submit());
        }
        for (size_t m = 0; m < 2; ++m)
            require(std::memcmp((const float*)pages + m * n, want[m].data(), n * sizeof(float)) == 0, "a member's copy into wrapped host memory is not its rows");
        views.clear();
        for (size_t m = 0; m < 2; ++m) d[m]->sync();
        std::cout << "backend-rocm: two members copy into one wrapped host memory\n";
    }
    auto cpu = make_cpu_backend();
    require(throws([&] { d[0]->join({d[1].get(), d[0].get()}, 1, 1); }), "a ROCm collective joined by a member not first was made");
    require(throws([&] { d[0]->join({d[0].get(), cpu.get()}, 1, 1); }), "a ROCm collective over the CPU was made");
    require(throws([&] { d[0]->join({d[0].get(), d[0].get()}, 1, 1); }), "a ROCm collective over one device twice was made");
    std::string why;
    try { d[0]->join(std::vector<Backend*>(kMaxTensorWidth + 1, d[0].get()), 1, 1); } catch (const std::exception& e) { why = e.what(); }
    require(why.find("more than " + std::to_string(kMaxTensorWidth) + " devices") != std::string::npos, "a ROCm collective wider than the widest group was not refused for its size");
}

} // namespace

// The qwen35 layers' ops every device takes (q35::check_ops).

// Routed products at Flash-Next's expert shapes for every twin type: the one-column build against the build the call takes, medians of five interleaved.
// Each build's break-even, the figure TwinKernels::group_from holds, follows (docs/src/backends-gpu.md).
void routed_rates(Backend& g) {
    const size_t n_expert = 512, past = 1025, k = 10, kCounts = 8;
    const size_t counts[kCounts] = {1, 2, 4, 8, 16, 32, 64, 128};
    std::cout << "backend-rocm: routed rates; type, dtype, shape x projections, generated rows: us a call one-column, taken, ratio, build taken\n";
    for (uint32_t type : {quant::GGML_TYPE_Q8_0, quant::GGML_TYPE_Q4_K, quant::GGML_TYPE_Q5_K, quant::GGML_TYPE_Q6_K, quant::GGML_TYPE_Q4_0, quant::GGML_TYPE_Q4_1, quant::GGML_TYPE_Q5_0, quant::GGML_TYPE_Q5_1, quant::GGML_TYPE_IQ4_NL, quant::GGML_TYPE_MXFP4}) {
        const std::string name = quant::storage_type(type)->name;
        // Sums and the grouped builds' reach per lane form (quarter_form) and class, since each form has its own break-evens.
        double one_sum[2][2][kCounts] = {}, taken_sum[2][2][kCounts] = {};
        bool grouped_at[2][2][kCounts], measured[2][2] = {};
        for (auto& f : grouped_at)
            for (auto& row : f) std::fill(row, row + kCounts, true);
        for (const auto& sh : std::vector<std::array<size_t, 3>>{{2560, 640, 2}, {640, 2560, 1}}) {
            const size_t nin = sh[0], ff = sh[1], nproj = sh[2];
            if (nin % quant::storage_type(type)->block_size) continue;
            const std::vector<uint8_t> w = typed_matrix(type, nin, n_expert * ff, 7);
            const size_t wide = quant::row_bytes(type, nin, past * ff);
            auto wsrc = g.adopt(w.data(), w.size()), wa = g.alloc(wide), wb = g.alloc(wide);
            g.copy(*wa, 0, *wsrc, 0, w.size());
            g.copy(*wb, 0, *wsrc, 0, w.size());
            for (size_t ci = 0; ci < kCounts; ++ci) {
                const size_t rows = counts[ci], entries = rows * k;
                const std::vector<float> x = row_classes::values(rows * nin, 900);
                std::vector<uint32_t> idv(entries);
                for (size_t r = 0; r < rows; ++r)
                    for (size_t j = 0; j < k; ++j) idv[r * k + j] = uint32_t((r * 131 + j * 47 + (r * j) % 7) % n_expert);
                const std::vector<float> wts(entries, 0.1f);
                auto xb = g.adopt(x.data(), x.size() * 4), ib = g.adopt(idv.data(), idv.size() * 4), tb = g.adopt(wts.data(), wts.size() * 4);
                auto ya = g.alloc(entries * ff * 4), yb = g.alloc(entries * ff * 4);
                const Backend::Routing routing{{ib.get(), 0}, {tb.get(), 0}, k, n_expert}, one_column{{ib.get(), 0}, {tb.get(), 0}, k, past};
                std::vector<RowRun> decode(rows);
                for (size_t r = 0; r < rows; ++r) decode[r] = {r + 1, 1};
                const RowRuns runs{decode.data(), rows};
                for (int di = 0; di < 2; ++di) {
                    const Dtype dt = di ? Dtype::int8 : Dtype::f16;
                    const int lf = quarter_form(type, nin, di == 1);
                    measured[lf][di] = true;
                    const Projection pa{{type, {wa.get(), 0}}, {ya.get(), 0}, ff}, pb{{type, {wb.get(), 0}}, {yb.get(), 0}, ff};
                    const auto time = [&](const Backend::Routing& rt) {
                        const auto call = [&] {
                            if (nproj == 2) g.matmul_experts({pa, pb}, {xb.get(), 0}, nin, rows, rt, runs, dt);
                            else g.matmul_experts({pa}, {xb.get(), 0}, nin, rows, rt, runs, dt);
                        };
                        for (int i = 0; i < 2; ++i) call();
                        g.sync();
                        const int iters = 50;
                        const auto t0 = std::chrono::steady_clock::now();
                        for (int i = 0; i < iters; ++i) call();
                        g.sync();
                        return 1e6 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / iters;
                    };
                    std::vector<double> one, taken;
                    std::string build;
                    for (int rep = 0; rep < 5; ++rep) {
                        one.push_back(time(one_column));
                        gpu_take_launches(g);
                        taken.push_back(time(routing));
                        for (const auto& [kn, v] : gpu_take_launches(g))
                            if (kn.find("_routed") != std::string::npos) build = kn;
                    }
                    std::sort(one.begin(), one.end());
                    std::sort(taken.begin(), taken.end());
                    const bool grouped = build.find("_g", build.find("_routed")) != std::string::npos;
                    grouped_at[lf][di][ci] = grouped_at[lf][di][ci] && grouped;
                    one_sum[lf][di][ci] += one[2];
                    taken_sum[lf][di][ci] += taken[2];
                    std::printf("backend-rocm: routed rate %s, %s, %zux%zu x%zu, %zu: %.1f us, %.1f us, %.3f, %s\n", name.c_str(), dtype_name(dt), nin, ff, nproj, rows, one[2], taken[2], taken[2] / one[2], build.c_str());
                }
            }
        }
        for (int lf = 0; lf < 2; ++lf)
            for (int di = 0; di < 2; ++di) {
                if (!measured[lf][di]) continue;
                const char* dn = dtype_name(di ? Dtype::int8 : Dtype::f16);
                const std::string at = name + (lf ? " quarter form" : "") + ", " + dn;
                size_t from = kCounts;
                while (from > 0 && grouped_at[lf][di][from - 1] && taken_sum[lf][di][from - 1] <= 1.01 * one_sum[lf][di][from - 1]) --from;
                if (from == kCounts) std::printf("backend-rocm: routed break-even %s: the grouped build wins at no count measured\n", at.c_str());
                else std::printf("backend-rocm: routed break-even %s: grouped wins or is level from %.4g entries an expert (%zu rows)%s\n", at.c_str(), double(counts[from] * k) / double(n_expert), counts[from],
                                 from > 0 && !grouped_at[lf][di][from - 1] ? "; below it the table takes the one-column build, unmeasured here" : "");
            }
    }
    std::fflush(stdout);
}

// The routed tile's time against the grouped row builds over prompts of 32 to 512 rows at Flash-Next's expert shapes, medians of five interleaved; checks nothing.
// The tile arm times the tile only from the role's `tile_from`, so an entry is derived lower by building with it at 32.
void routed_tile_rates(Backend& g) {
    const size_t n_expert = 512, k = 10;
    std::cout << "backend-rocm: routed tile rates; type, dtype, shape x projections, prompt rows: us a call grouped rows, tile, ratio\n";
    for (uint32_t type : {quant::GGML_TYPE_Q8_0, quant::GGML_TYPE_Q4_K, quant::GGML_TYPE_Q5_K, quant::GGML_TYPE_Q6_K, quant::GGML_TYPE_Q4_0, quant::GGML_TYPE_Q4_1, quant::GGML_TYPE_Q5_0, quant::GGML_TYPE_Q5_1, quant::GGML_TYPE_IQ4_NL, quant::GGML_TYPE_MXFP4})
        for (const auto& sh : std::vector<std::array<size_t, 3>>{{2560, 640, 2}, {640, 2560, 1}, {768, 2560, 1}}) {
            const size_t nin = sh[0], ff = sh[1], nproj = sh[2], block = quant::storage_type(type)->block_size;
            if (nin % block || (nin == 768 && 640 % block == 0)) continue;
            const std::vector<uint8_t> w = typed_matrix(type, nin, n_expert * ff, 7);
            auto wa = g.adopt(w.data(), w.size()), wb = g.adopt(w.data(), w.size());
            for (size_t rows : {32, 128, 192, 256, 320, 384, 512}) {
                const size_t entries = rows * k;
                const std::vector<float> x = row_classes::values((nproj == 2 ? rows : entries) * nin, 900);
                std::vector<uint32_t> idv(entries);
                for (size_t r = 0; r < rows; ++r)
                    for (size_t j = 0; j < k; ++j) idv[r * k + j] = uint32_t((r * 131 + j * 47 + (r * j) % 7) % n_expert);
                const std::vector<float> wts(entries, 0.1f);
                auto xb = g.adopt(x.data(), x.size() * 4), ib = g.adopt(idv.data(), idv.size() * 4), tb = g.adopt(wts.data(), wts.size() * 4);
                auto ya = g.alloc(entries * ff * 4), yb = g.alloc(entries * ff * 4), yd = g.alloc(rows * ff * 4);
                const Backend::Routing routing{{ib.get(), 0}, {tb.get(), 0}, k, n_expert};
                std::vector<RowRun> short_runs(rows);
                for (size_t r = 0; r < rows; ++r) short_runs[r] = {r + 1, 1};
                // Runs of extent 2 keep the rows a prompt's, below the tile's extent, in one stretch.
                for (RowRun& r : short_runs) r.extent = 2;
                const RowRun prompt[1] = {{rows, rows}};
                for (Dtype dt : {Dtype::f16, Dtype::int8}) {
                    const Projection pa{{type, {wa.get(), 0}}, {ya.get(), 0}, ff}, pb{{type, {wb.get(), 0}}, {yb.get(), 0}, ff};
                    const auto time = [&](RowRuns runs) {
                        const auto call = [&] {
                            if (nproj == 2) g.matmul_experts({pa, pb}, {xb.get(), 0}, nin, rows, routing, runs, dt);
                            else g.matmul_experts_add(pa.weight, {xb.get(), 0}, {yd.get(), 0}, nin, ff, rows, routing, runs, dt);
                        };
                        for (int i = 0; i < 2; ++i) call();
                        g.sync();
                        const int iters = 10;
                        const auto t0 = std::chrono::steady_clock::now();
                        for (int i = 0; i < iters; ++i) call();
                        g.sync();
                        return 1e6 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / iters;
                    };
                    std::vector<double> rowb, tile;
                    for (int rep = 0; rep < 5; ++rep) {
                        rowb.push_back(time({short_runs.data(), rows}));
                        tile.push_back(time({prompt, 1}));
                    }
                    std::sort(rowb.begin(), rowb.end());
                    std::sort(tile.begin(), tile.end());
                    std::printf("backend-rocm: routed tile rate %s, %s, %zux%zu x%zu, %zu: %.1f us, %.1f us, %.3f\n", quant::storage_type(type)->name, dtype_name(dt), nin, ff, nproj, rows, rowb[2], tile[2], tile[2] / rowb[2]);
                }
            }
        }
    std::fflush(stdout);
}

void qwen35(Backend& g) {
    q35::Pair p(g);
    size_t runs = 0;
    gpu_take_launches(g);
    size_t values = q35::check_ops(p, runs);
    // The invariance check's lengths cross the short build's rule, so a sequence's bits are held across both delta rule builds.
    const std::map<std::string, size_t> ran = gpu_take_launches(g);
    require(ran.count("llmx_gated_delta_rule") && ran.count("llmx_gated_delta_rule_short"), "the qwen35 checks run both delta rule builds");
    values += q35::check_drafter_ops(p, gpu_profile(g).argmax_slice, typed_matrix);
    std::cout << "backend-rocm: qwen35 ops: " << values << " values against the CPU, " << runs << " device runs bit for bit across views, orders and passes; decay flush, state storage\n";
}

// MXFP4 expert stacks packed in planar fours against the same stacks in file rows, bit for bit: one bank and two of unlike widths, in both orders, at groups of every reader's entries, decode rows alone and grouped.
// One bank also runs as a down, every entry a row of its own whose product joins a weighted sum.
void planar_experts(Backend& g) {
    if (gpu_caps(g).subgroup_size != 64) return;
    constexpr uint32_t mx = quant::GGML_TYPE_MXFP4;
    const size_t ne = 8, k = 2;
    const int before = failures;
    std::set<std::string> ran;
    g.set_run_dtype(Dtype::int8, true);
    // The pack's box: a width past either edge keeps its file rows, and at 4096 a reader's staged rows fill their shared memory.
    for (const size_t nin : {size_t(384), size_t(4224)}) {
        const std::vector<uint8_t> w = typed_matrix(mx, nin, ne * 4, unsigned(nin));
        const BufferPtr stack = g.alloc(w.size());
        g.write(*stack, 0, w.data(), w.size());
        require(!g.repack_experts({mx, {stack.get(), 0}}, {}, nin, 4, ne, 0), "a stack of " + std::to_string(nin) + " inputs packs no planar fours");
    }
    for (const size_t nin : {size_t(512), size_t(768), size_t(1024), size_t(2304), size_t(4096)})
        for (const std::vector<size_t>& outs : std::vector<std::vector<size_t>>{{640}, {256, 256}, {252, 260}, {260, 252}}) {
            if ((nin == 512 || nin == 4096) && outs[0] >= 256 && outs.size() == 2) continue;
            std::vector<BufferPtr> raw, planar;
            for (size_t p = 0; p < outs.size(); ++p) {
                const std::vector<uint8_t> w = typed_matrix(mx, nin, ne * outs[p], unsigned(17 + 31 * p + outs[p]));
                for (auto* set : {&raw, &planar}) {
                    set->push_back(g.alloc(w.size()));
                    g.write(*set->back(), 0, w.data(), w.size());
                }
                require(!g.repack_experts({mx, {planar[p].get(), 0}}, {}, nin, outs[p], ne, k), "a stack offered as a step's packs no planar fours");
                require(g.repack_experts({mx, {planar[p].get(), 0}}, {}, nin, outs[p], ne, 0), "an MXFP4 stack offered alone packs in planar fours");
            }
            for (const size_t rows : {size_t(1), size_t(3), size_t(12), size_t(28), size_t(56), size_t(130), size_t(260)}) {
                const size_t entries = rows * k;
                std::vector<uint32_t> index(entries);
                for (size_t r = 0; r < rows; ++r) index[r * k] = uint32_t((r * 3 + 1) % ne), index[r * k + 1] = uint32_t((index[r * k] + 2) % ne);
                const std::vector<float> xs = row_classes::values(rows * nin, 411 + unsigned(rows)), ws(entries, 0.5f);
                const BufferPtr x = g.alloc(xs.size() * 4), ids = g.alloc(entries * 4), weights = g.alloc(entries * 4);
                g.write(*x, 0, xs.data(), xs.size() * 4), g.write(*ids, 0, index.data(), entries * 4), g.write(*weights, 0, ws.data(), entries * 4);
                const Backend::Routing routing{{ids.get(), 0}, {weights.get(), 0}, k, ne};
                for (const size_t extent : {size_t(1), rows}) {
                    const RowRun run{rows, extent};
                    std::vector<std::vector<float>> got[2];
                    for (const int packed : {0, 1}) {
                        std::vector<BufferPtr> y;
                        std::vector<Projection> proj;
                        for (size_t p = 0; p < outs.size(); ++p) {
                            y.push_back(g.alloc(entries * outs[p] * 4));
                            proj.push_back(Projection{{mx, {(packed ? planar : raw)[p].get(), 0}}, {y[p].get(), 0}, outs[p]});
                        }
                        gpu_take_launches(g);
                        if (proj.size() == 2) g.matmul_experts({proj[0], proj[1]}, {x.get(), 0}, nin, rows, routing, {&run, 1}, Dtype::int8);
                        else g.matmul_experts({proj[0]}, {x.get(), 0}, nin, rows, routing, {&run, 1}, Dtype::int8);
                        size_t readers = 0;
                        const std::map<std::string, size_t> launched = gpu_take_launches(g);
                        for (const auto& [name, count] : launched)
                            if (count && name.find("llmx_mxfp4p_") != std::string::npos) ran.insert(name), ++readers;
                        require((readers != 0) == (packed != 0), "a planar reader ran for file rows, or none for planar fours");
                        // Decode rows take one quad reader and no other: 2 entries of 8 experts their own launch, 6 groups of two, and more groups of four.
                        const char* quad = rows == 1 ? "llmx_mxfp4p_quad_routed8" : rows == 3 ? "llmx_mxfp4p_quad_g2" : "llmx_mxfp4p_quad_g4";
                        if (packed && extent == 1) require(readers == 1 && launched.count(quad), std::string("decode rows in planar fours did not take ") + quad + " alone");
                        for (size_t p = 0; p < outs.size(); ++p) got[packed].push_back(read(g, *y[p], entries * outs[p]));
                    }
                    if (extent == 1 && rows > 1) {
                        std::vector<BufferPtr> y;
                        std::vector<Projection> proj;
                        for (size_t p = 0; p < outs.size(); ++p) {
                            y.push_back(g.alloc(entries * outs[p] * 4));
                            proj.push_back(Projection{{mx, {planar[p].get(), 0}}, {y[p].get(), 0}, outs[p]});
                        }
                        rocm_planar_entries_alone(g, true);
                        gpu_take_launches(g);
                        if (proj.size() == 2) g.matmul_experts({proj[0], proj[1]}, {x.get(), 0}, nin, rows, routing, {&run, 1}, Dtype::int8);
                        else g.matmul_experts({proj[0]}, {x.get(), 0}, nin, rows, routing, {&run, 1}, Dtype::int8);
                        rocm_planar_entries_alone(g, false);
                        const std::map<std::string, size_t> launched = gpu_take_launches(g);
                        require(launched.count("llmx_mxfp4p_quad_routed8") && !launched.count("llmx_mxfp4p_quad_g2") && !launched.count("llmx_mxfp4p_quad_g4"), "decode rows held to one entry a launch took a grouped planar reader");
                        for (size_t p = 0; p < outs.size(); ++p) {
                            const std::vector<float> alone = read(g, *y[p], entries * outs[p]);
                            require(std::memcmp(alone.data(), got[1][p].data(), alone.size() * 4) == 0, "the grouped planar readers differ from the one-entry reader: " + std::to_string(outs[p]) + " x " + std::to_string(nin) + ", rows " + std::to_string(rows));
                        }
                    }
                    for (size_t p = 0; p < outs.size(); ++p)
                        require(std::memcmp(got[0][p].data(), got[1][p].data(), got[0][p].size() * 4) == 0,
                                "planar fours differ from file rows: bank " + std::to_string(p) + " of " + std::to_string(outs.size()) + ", " + std::to_string(outs[p]) + " x " + std::to_string(nin) + ", rows " + std::to_string(rows) + ", extent " + std::to_string(extent));
                    if (outs.size() != 1) continue;
                    const BufferPtr act = g.alloc(entries * nin * 4), zero = g.alloc(outs[0] * 4);
                    const std::vector<float> as = row_classes::values(entries * nin, 977 + unsigned(rows)), zs(outs[0], 0.0f);
                    g.write(*act, 0, as.data(), as.size() * 4), g.write(*zero, 0, zs.data(), zs.size() * 4);
                    std::vector<float> sum[2];
                    for (const int packed : {0, 1}) {
                        const BufferPtr y = g.alloc(rows * outs[0] * 4);
                        gpu_take_launches(g);
                        g.matmul_experts_add({mx, {(packed ? planar : raw)[0].get(), 0}}, {act.get(), 0}, {y.get(), 0}, nin, outs[0], rows, routing, {&run, 1}, Dtype::int8, zero.get());
                        size_t readers = 0;
                        for (const auto& [name, count] : gpu_take_launches(g)) readers += count && name.find("llmx_mxfp4p_") != std::string::npos;
                        require((readers != 0) == (packed != 0), "a planar reader ran for a down in file rows, or none for one in planar fours");
                        sum[packed] = read(g, *y, rows * outs[0]);
                    }
                    require(std::memcmp(sum[0].data(), sum[1].data(), sum[0].size() * 4) == 0,
                            "a down in planar fours differs from file rows: " + std::to_string(outs[0]) + " x " + std::to_string(nin) + ", rows " + std::to_string(rows) + ", extent " + std::to_string(extent));
                }
            }
        }
    for (const char* name : {"llmx_mxfp4p_routed_tile8", "llmx_mxfp4p_routed_stream8", "llmx_mxfp4p_routed_stream16_8", "llmx_mxfp4p_routed_stream32_8", "llmx_mxfp4p_quad_routed8", "llmx_mxfp4p_quad_g2", "llmx_mxfp4p_quad_g4"})
        require(ran.count(name) == 1, std::string("no case ran ") + name);
    g.set_run_dtype(Dtype::f16, true);
    if (failures == before) std::cout << "backend-rocm: planar MXFP4 experts equal their file rows bit for bit\n";
}

// A layer norm and a gate-first norm of at most 256 values a row on blocks of one wave against the generic blocks of 256 threads, bit for bit, in place too.
void short_norms(Backend& g) {
    const int before = failures;
    for (const size_t dim : {size_t(1), size_t(63), size_t(64), size_t(65), size_t(128), size_t(192), size_t(255), size_t(256), size_t(257)}) {
        const size_t rows = 5, heads = 3, n = rows * heads * dim;
        const unsigned seed = 2000 + unsigned(dim);
        const std::vector<float> x = row_classes::values(n, seed), z = row_classes::values(n, seed + 300), w = row_classes::values(heads * dim, seed + 600), b = row_classes::values(dim, seed + 900);
        const BufferPtr zb = g.adopt(z.data(), n * 4), wb = g.adopt(w.data(), w.size() * 4), bb = g.adopt(b.data(), dim * 4);
        for (const bool gated : {false, true}) {
            std::vector<float> got[2];
            for (const bool generic : {true, false}) {
                const BufferPtr v = g.alloc(n * 4);
                g.write(*v, 0, x.data(), n * 4);
                g.generic_kernels(generic);
                (void)rocm_take_grids(g);
                if (gated) g.gated_rms_norm({v.get(), 0}, {v.get(), 0}, {zb.get(), 0}, {wb.get(), 0}, rows, heads, dim, 1e-6f, {}, backend::NormGate::silu_first);
                else g.layer_norm_rows({v.get(), 0}, {v.get(), 0}, {wb.get(), 0}, {bb.get(), 0}, rows * heads, dim, dim, 1e-5f);
                g.generic_kernels(false);
                const std::map<std::string, backend::GpuGrid> grids = rocm_take_grids(g);
                const bool wave = !generic && dim <= 256;
                const std::string k = std::string(gated ? "llmx_gated_rms_norm_first" : "llmx_layer_norm_rows") + (wave ? "_wave" : "");
                const unsigned want = wave ? unsigned(gpu_caps(g).subgroup_size) : 256u;
                require(grids.count(k) && grids.at(k).threads == want, k + " of " + std::to_string(dim) + " values runs on blocks of " + std::to_string(want) + " threads");
                got[generic] = read(g, *v, n);
            }
            require(std::memcmp(got[0].data(), got[1].data(), n * 4) == 0, std::string(gated ? "a gate-first norm" : "a layer norm") + " of " + std::to_string(dim) + " values gives the bits of the 256-thread block");
        }
    }
    if (failures == before) std::cout << "backend-rocm: norms of short rows equal the 256-thread blocks bit for bit\n";
}

// Three streams' expansion in llmx_hc_expand3 and a prompt's collapse and norm in llmx_hc_collapse_norm against the generic kernels, bit for bit: weights a row or shared, both orders, in place, and the products that read the norm's twin.
void stream_rows(Backend& g) {
    const int before = failures;
    const size_t hc = 3, nout = 32;
    const uint32_t q8 = quant::GGML_TYPE_Q8_0;
    for (const size_t dim : {size_t(1), size_t(255), size_t(256), size_t(3072), size_t(3840), size_t(4096)})
        for (const size_t rows : {size_t(1), size_t(7), size_t(8), size_t(65)})
            for (const auto weights : {backend::HcWeights::per_row, backend::HcWeights::shared}) {
                const bool own = weights == backend::HcWeights::per_row;
                const size_t n = rows * dim, each = own ? rows : 1;
                const unsigned seed = 2600 + unsigned(dim + rows);
                const std::vector<float> x = row_classes::values(n * hc, seed), f = row_classes::values(n, seed + 1), pre = row_classes::values(each * hc, seed + 2), comb = row_classes::values(each * hc * hc, seed + 3),
                                         w = row_classes::values(dim, seed + 4);
                const BufferPtr xb = g.adopt(x.data(), x.size() * 4), fb = g.adopt(f.data(), n * 4), pb = g.adopt(pre.data(), pre.size() * 4), cb = g.adopt(comb.data(), comb.size() * 4), wb = g.adopt(w.data(), dim * 4);
                const std::string at = " of " + std::to_string(rows) + " rows " + std::to_string(dim) + " wide" + (own ? "" : " with shared weights");
                std::vector<float> got[2];
                for (const bool generic : {true, false}) {
                    const auto keep = [&](Buffer& b, size_t count) {
                        const std::vector<float> v = read(g, b, count);
                        got[generic].insert(got[generic].end(), v.begin(), v.end());
                    };
                    g.generic_kernels(generic);
                    (void)gpu_take_launches(g);
                    for (const auto order : {backend::CombOrder::source_dest, backend::CombOrder::dest_source}) {
                        const BufferPtr d = g.alloc(n * hc * 4), s = g.alloc(n * hc * 4);
                        g.write(*s, 0, x.data(), n * hc * 4);
                        g.hc_expand({d.get(), 0}, {fb.get(), 0}, {xb.get(), 0}, {pb.get(), 0}, {cb.get(), 0}, rows, hc, dim, order, weights);
                        g.hc_expand({s.get(), 0}, {fb.get(), 0}, {s.get(), 0}, {pb.get(), 0}, {cb.get(), 0}, rows, hc, dim, order, weights);
                        keep(*d, n * hc), keep(*s, n * hc);
                    }
                    const BufferPtr o = g.alloc(n * 4), y = g.alloc(rows * nout * 4);
                    g.hc_collapse_norm({o.get(), 0}, {xb.get(), 0}, {pb.get(), 0}, {wb.get(), 0}, rows, hc, dim, 1e-6f, weights);
                    keep(*o, n);
                    if (dim % 32 == 0) {
                        const std::vector<uint8_t> m = q8_matrix(dim, nout, seed + 5);
                        const BufferPtr mb = g.adopt(m.data(), m.size());
                        for (const Dtype dt : {Dtype::f16, Dtype::int8}) {
                            g.matmul({q8, {mb.get(), 0}}, {fb.get(), 0}, {y.get(), 0}, dim, nout, 1, {}, dt);
                            g.hc_collapse_norm({o.get(), 0}, {xb.get(), 0}, {pb.get(), 0}, {wb.get(), 0}, rows, hc, dim, 1e-6f, weights);
                            g.matmul({q8, {mb.get(), 0}}, {o.get(), 0}, {y.get(), 0}, dim, nout, rows, {}, dt);
                            keep(*o, n), keep(*y, rows * nout);
                        }
                    }
                    const std::map<std::string, size_t> ran = gpu_take_launches(g);
                    g.generic_kernels(false);
                    const bool norms = !generic && rows >= 8 && dim <= 3840;
                    require(ran.count("llmx_hc_expand3") == !generic && ran.count("llmx_hc_expand") == generic, (generic ? "generic kernels expand streams" : "three streams expand in their own kernel, an expansion") + at);
                    require(ran.count("llmx_hc_collapse_norm") == norms && ran.count("llmx_hc_coeffs_collapse") == !norms, "the kernel of a collapse and norm" + at);
                }
                require(got[0].size() == got[1].size() && std::memcmp(got[0].data(), got[1].data(), got[0].size() * 4) == 0, "the streams' own kernels give the generic kernels' bits, an expansion and a norm" + at);
            }
    if (failures == before) std::cout << "backend-rocm: three streams' expansion and prompt rows' collapse equal the generic kernels bit for bit\n";
}

// A delta step whose products already ran, at Nano's head widths: one launch for views of up to kDeltaProductViewRows rows on 64-lane waves, else and under the generic kernels the conv, the delta rule and the norm, all with the same bits.
void delta_paths(Backend& g) {
    const std::set<std::string> general = {"llmx_causal_conv_silu", "llmx_gated_delta_rule", "llmx_gated_delta_product", "llmx_gated_rms_norm_first"};
    constexpr size_t most = gpu_shape::kDeltaProductViewRows;
    for (const size_t rows : {size_t(1), most, most + 1}) {
        plan_twins::Floats got[2];
        for (const bool generic : {false, true}) {
            const std::string at = std::to_string(rows) + " rows a view" + (generic ? " under the generic kernels" : " by default");
            g.generic_kernels(generic);
            (void)gpu_take_launches(g);
            got[generic] = plan_twins::product_steps(g, 2, rows, 128, 64);
            const std::map<std::string, size_t> ran = gpu_take_launches(g);
            const bool one = !generic && rows <= most && gpu_caps(g).subgroup_size == 64;
            require(ran.count("llmx_delta_product_step") == one, "the one launch of a delta step runs only where its row holds, " + at);
            require(ran.count("llmx_causal_conv_silu") == !one, "the conv launches by itself only where the one launch does not run, " + at);
            if (generic)
                for (const std::string& k : general) require(ran.count(k), "the generic chain runs " + k + ", " + at);
        }
        g.generic_kernels(false);
        require(got[0].size() == got[1].size() && std::memcmp(got[0].data(), got[1].data(), got[0].size() * 4) == 0, "a delta step gives the generic kernels' output and state, " + std::to_string(rows) + " rows a view");
    }
}

// The nemochonk layers' ops against the CPU (nemochonk_checks.hpp), each build they add proven to run.
void nemochonk(Backend& g) {
    q35::Pair p(g);
    size_t runs = 0;
    gpu_take_launches(g);
    size_t values = nchk::check_ops(p, runs, true);
    const std::map<std::string, size_t> ran = gpu_take_launches(g);
    for (const char* k : {"llmx_gated_delta_product", "llmx_gated_delta_product_short", "llmx_gated_rms_norm_first_wave", "llmx_clamped_relu_sq", "llmx_route_biased_logit"}) require(ran.count(k), std::string("the nemochonk checks run ") + k);
    delta_paths(g);
    const auto take = [&] { return gpu_take_launches(g); };
    values += nchk::check_clamped_relu_sq_twin(p, take) + nchk::check_bf16_group6(p, take);
    std::cout << "backend-rocm: nemochonk ops: " << values << " values against the CPU, " << runs << " device runs bit for bit across views, orders and passes; decay floor\n";
}

// DeepSeek-V4.1's ops against the CPU (deepseek4_checks.hpp), those whose kernels form each value in the CPU's order held to its bits.
void deepseek4(Backend& g) {
    q35::Pair p(g);
    gpu_take_launches(g);
    const size_t values = ds4::check_ops(p, {"hc_collapse_norm", "hc_expand", "indexer_scores", "rope_forms", "mix_rows"});
    // The FP4 keys 128 wide reach the integer index tile wherever the 8-bit dot is built.
    // The running backend sets integer_dot on its own descriptor once the dot module loads; a fresh rocm_device descriptor keeps the default false.
    const std::map<std::string, size_t> index_ran = gpu_take_launches(g);
    const size_t index_int = index_ran.count("llmx_indexer_scores_int") ? index_ran.at("llmx_indexer_scores_int") : 0;
    // check_index_tile at key 128 runs the FP4 keys over 2 head counts and 2 candidate modes, one integer launch each.
    const size_t index_cases = 2 * 2;
    if (gpu_caps(g).integer_dot) require(index_int == index_cases, "deepseek4's index checks take llmx_indexer_scores_int once per case");
    // Its calls of two rows a view run at 32 heads alone, in both candidate modes.
    if (gpu_caps(g).integer_dot) require(index_ran.count("llmx_indexer_scores_int_row") && index_ran.at("llmx_indexer_scores_int_row") == 2, "deepseek4's index checks take llmx_indexer_scores_int_row twice");
    std::cout << "backend-rocm: deepseek4 index witness: " << (gpu_caps(g).integer_dot ? "llmx_indexer_scores_int launches " + std::to_string(index_int) : std::string("skipped, no 8-bit dot")) << "\n";
    // topk_rows in chunks of 128 and a merge (kernels/f32.gpu, modes 2 and 3), at n 300 with k 1 and 101 and at n 5000 with k 1, the CPU's ids at every cut, tie and length.
    size_t& chunk = gpu_profile(g).topk_chunk;
    const size_t kept = chunk;
    chunk = 0;
    gpu_take_launches(g);
    size_t split = ds4::check_selections(p);
    const size_t whole = gpu_take_launches(g)["llmx_topk_rows"];
    chunk = 128;
    split += ds4::check_selections(p);
    const size_t parts = gpu_take_launches(g)["llmx_topk_rows"];
    // The fit prices the chunks' candidates (scratch_sizes, slot 16): 3 rows of 101 picks over a context of 20000 at ratio 4 keep 39 chunks of picks a row, and a row of the vocabulary's 248320 scores at 16 picks 1940.
    const auto priced = [&](size_t items, size_t picks, size_t compression) {
        backend::PassWidths w;
        w.rows = 3;
        w.context = 20000;
        const size_t none = g.scratch_bytes(w);
        w.topk_items = items, w.topk_picks = picks, w.topk_compression = compression;
        return g.scratch_bytes(w) - none;
    };
    require(priced(0, 101, 4) == g.allocation_bytes(3 * 39 * 101 * 4) && priced(248320, 16, 0) == g.allocation_bytes(3 * 1940 * 16 * 4), "the fit prices topk_rows' chunk candidates");
    chunk = 0;
    require(priced(0, 101, 4) == 0, "a selection a block a row is priced no scratch");
    // A chunk of 4096 over 14500 items gives three chunks whose last holds 6308 items (> 6144), exercising mode 2's streamed path and mode 3's merge against the CPU bit for bit.
    chunk = 4096;
    {
        const size_t rows = 4, n = 14500, k = 512;
        std::vector<float> sc(rows * n);
        uint32_t st = 14501u;
        const float inf = std::numeric_limits<float>::infinity();
        for (size_t i = 0; i < sc.size(); ++i) {
            st = st * 1664525u + 1013904223u;
            float v = -3.0f + 6.0f * float(st >> 8) * (1.0f / 16777216.0f);
            if ((i / n) % 2) v = float(int(v * 1.5f));
            if (i % 17 == 3) v = -inf;
            if (i % 23 == 5) v = -0.0f;
            sc[i] = v;
        }
        const std::vector<uint32_t> lens = {uint32_t(n), uint32_t(n / 2), 0u, uint32_t(n - 1)};
        std::vector<float> lf(rows);
        std::memcpy(lf.data(), lens.data(), rows * sizeof(float));
        auto si = ds4::held(p, sc), li = ds4::held(p, lf);
        auto o = p.out(rows * k);
        gpu_take_launches(g);
        p.cpu.topk_rows(o.cs(), si.cs(), li.cs(), rows, n, k, 9);
        p.dev.topk_rows(o.vs(), si.vs(), li.vs(), rows, n, k, 9);
        auto r = p.results(o);
        require(gpu_take_launches(g)["llmx_topk_rows"] == 2, "chunk=4096 at n=14500 k=512 launches mode 2 chunks and mode 3 merge");
        split += ds4::same(r.first, r.second, "topk_rows chunk=4096 n=14500 k=512 streamed tail differs from the CPU");
    }
    chunk = kept;
    require(parts == whole + 6, "topk_rows takes its chunks and merge on six of the selections");
    std::cout << "backend-rocm: deepseek4 ops: " << values << " values against the CPU, the formats, selections, routing picks, collapse, expansion, index scores, rope forms and taps bit for bit; " << split << " selection values a block a row and in chunks\n";
    // SinkTerms (a bias by place, a gate into out, F32 tail rows beside packed ones) through every sparse build the plain shapes reach.
    std::cout << "backend-rocm: deepseek4 sparse attention with SinkTerms: " << ds4::check_sparse_shapes(p, {}, true) << " values against the CPU\n";
}

// Inkling-2-Mini's ops against the CPU and against their own bits alone, beside others and sliced (inkling2_checks.hpp), a failure counted rather than ending the run.
void inkling2(Backend& g) {
    try {
        ink2::device_ops(g);
        ink2::device_state_ops(g);
        gpu_take_launches(g);
        ink2::device_attention_terms(g);
        const auto ran = gpu_take_launches(g);
        // A 16384-position prompt takes the relative tile, and a last row after it the row kernel, each also in its head-group build at three query heads a kv head, as Inkling-2-Mini has.
        for (size_t group : {1, 3})
            for (bool decode : {false, true}) {
                ink2::attention_rel_sink_long(&g, 128, decode, group);
                const char* k = group == 3 ? decode ? "llmx_attention_rel_lanes_g3" : "llmx_attention_rel_tile_g3" : decode ? "llmx_attention_rel_sink" : "llmx_attention_rel_tile";
                require(gpu_take_launches(g).count(k) == 1, std::string("attention_rel_sink at 16384 positions takes ") + k);
            }
        // Three query heads a kv head take rel_tile:0, and --kernels generic the one-head tile, with the same bits (plan_twins::rel_tiles).
        std::vector<float> tiles[2];
        for (const bool generic : {false, true}) {
            g.generic_kernels(generic);
            gpu_take_launches(g);
            tiles[generic] = plan_twins::rel_tiles(g, 3);
            const auto ran = gpu_take_launches(g);
            const char *k = generic ? "llmx_attention_rel_tile" : "llmx_attention_rel_tile_g3", *other = generic ? "llmx_attention_rel_tile_g3" : "llmx_attention_rel_tile";
            require(ran.count(k) && !ran.count(other), std::string("the relative tile at three query heads a kv head takes ") + k + (generic ? " under --kernels generic" : " by default"));
        }
        g.generic_kernels(false);
        require(tiles[0].size() == tiles[1].size() && std::memcmp(tiles[0].data(), tiles[1].data(), tiles[0].size() * sizeof(float)) == 0,
                "the relative tile at three query heads a kv head gives the one-head tile's bits");
        // A token that is not finite changes neither tile's rows before it, nor those whose window has left it.
        for (const bool generic : {false, true}) {
            g.generic_kernels(generic);
            const std::string why = plan_twins::rel_unseen(g, 3);
            g.generic_kernels(false);
            require(why.empty(), std::string(generic ? "llmx_attention_rel_tile" : "llmx_attention_rel_tile_g3") + ": " + why);
        }
        // Both tiles read and write the output in 16-byte words, so an output off 16 bytes is refused before either launches.
        for (const bool generic : {false, true}) {
            g.generic_kernels(generic);
            std::string why;
            try {
                plan_twins::rel_tiles(g, 3, 1);
            } catch (const std::exception& e) {
                why = e.what();
            }
            g.generic_kernels(false);
            require(why.find("16 bytes") != std::string::npos, std::string("the relative tile refuses an output off 16 bytes") + (generic ? " under --kernels generic" : " by default"));
        }
        for (const char* k : {"llmx_attention_terms_g1", "llmx_attention_terms_g3", "llmx_attention_terms256_g1"})
            require(ran.count(k) == 1, std::string("inkling2's attention terms checks take ") + k);
        std::cout << "backend-rocm: inkling2 ops: " << ink2::checked << " checks passed\n";
    } catch (const std::exception& e) {
        require(false, std::string("inkling2 ops: ") + e.what());
    }
}

// attention_rel_sink's lanes builds sum a row as 256-thread blocks and 64-key parts doubled up to 16 do; --numerics relaxed takes the _wide builds, 512 threads and at most 8 parts of 32-key steps (docs/PRECISION.md).
// With q, rel, table and sink zero every softmax weight is exactly 1, so the row is its keys' values summed in the build's order over n + 1 terms, which the host repeats bit for bit.
void rel_lanes_order(Backend& g, size_t n) {
    const size_t D = 128, R = 16, extent = 1024, hist = n - 1;
    uint32_t s = 2463534242u;
    const auto next = [&] { return s ^= s << 13, s ^= s >> 17, s ^= s << 5; };
    // Values of mixed magnitude, so the order of their sums shows in the bits.
    std::vector<float> v(n * D);
    for (float& x : v) x = std::ldexp(float(next() % 2001) / 1000.0f - 1.0f, int(next() % 21) - 10);
    // The keys a part by the build's rule, a rule of n alone.
    const auto part_keys = [&](bool wide) {
        if (wide) return std::max<size_t>(64, ((n + 7) / 8 + 31) / 32 * 32);
        size_t k = 64;
        while (k * 16 < n) k *= 2;
        return k;
    };
    // Lane group j of a part takes its keys j, j + T/16 and on in order; a 64-lane wave's four groups merge as (a + b) + (c + d), then the waves in order, then the parts in order.
    // A 32-lane wave's two groups merge as a + b, and its shuffle 32 lanes apart doubles every wave's sums and weights alike, which the row's quotient cancels exactly.
    const size_t per_wave = rocm_device(used[0]).caps.subgroup_size / 16;
    const auto order = [&](bool wide, size_t e) {
        const size_t T = wide ? 512 : 256, NG = T / 16, keys = part_keys(wide);
        float total = 0.0f;
        for (size_t b0 = 0; b0 < n; b0 += keys) {
            std::vector<float> grp(NG, 0.0f);
            for (size_t i = b0; i < std::min(b0 + keys, n); ++i) grp[(i - b0) % NG] += v[i * D + e];
            float part = 0.0f;
            for (size_t w = 0; w < NG; w += per_wave) part += per_wave == 4 ? (grp[w] + grp[w + 1]) + (grp[w + 2] + grp[w + 3]) : grp[w] + grp[w + 1];
            total += part;
        }
        return total / float(n + 1);
    };
    std::vector<float> want[2];
    for (int wide = 0; wide < 2; ++wide)
        for (size_t e = 0; e < D; ++e) want[wide].push_back(order(wide != 0, e));
    require(std::memcmp(want[0].data(), want[1].data(), D * sizeof(float)) != 0, "attention_rel_sink's two lanes orders differ on the check's values");
    for (const size_t G : {size_t(3), size_t(4)}) {
        const size_t heads = G, KD = D, HD = heads * D;
        for (const bool relaxed : {false, true}) {
            g.relaxed_numerics(relaxed);
            std::unique_ptr<KVStorage> kv = g.kv_alloc(1, 0, 0, (n + 127) / 64 * 64, KVType::f32, KVType::f32, {0}, {{1, 2 * KD}});
            std::vector<int32_t> blocks;
            for (size_t b = 0; b < kv->max_blocks(); ++b) blocks.push_back(int32_t(b));
            const std::vector<float> zeros(hist * HD, 0.0f);
            const auto put = [&](const float* p, size_t count) {
                BufferPtr b = g.alloc(std::max<size_t>(count, 1) * sizeof(float), Memory::device);
                g.write(*b, 0, p, count * sizeof(float));
                return b;
            };
            const BufferPtr q = put(zeros.data(), hist * HD), kv_rows = put(v.data(), n * KD), rel = put(zeros.data(), hist * heads * R), table = put(zeros.data(), R * extent),
                            sink = put(zeros.data(), hist * heads), o = put(zeros.data(), hist * HD);
            // The history's keys, also its values, go to the pool through a prompt call; the decode row then reads them and its own.
            const auto call = [&](size_t length, size_t rows) {
                KVView w{kv.get(), blocks.data(), blocks.size(), length, rows};
                w.extent = rows;
                const RowRun run{rows, rows};
                g.attention_rel_sink({o.get(), 0}, {q.get(), 0}, {kv_rows.get(), length * KD}, {kv_rows.get(), length * KD}, {rel.get(), 0}, {table.get(), 0}, {sink.get(), 0}, heads, 1, D, R,
                                     extent, 0, float(1.0 / std::sqrt(double(D))), 0, nullptr, &w, 1, 0, 0, {&run, 1});
            };
            call(0, hist);
            g.sync();
            gpu_take_launches(g), g.take_kernel_paths();
            call(hist, 1);
            const auto ran = gpu_take_launches(g);
            require(g.take_kernel_paths().took.count("attention_lanes:0") == (relaxed ? 1u : 0u), "the plan's lanes row takes a decode row of " + std::to_string(n) + " keys under relaxed numerics alone");
            const std::string base = "llmx_attention_rel_lanes_g" + std::to_string(G), at = std::to_string(G) + " heads a kv head under " + (relaxed ? "relaxed" : "default") + " numerics";
            require(ran.count(relaxed ? base + "_wide" : base) == 1 && !ran.count(relaxed ? base : base + "_wide"), "a decode row of " + std::to_string(n) + " keys at " + at + " runs " + (relaxed ? base + "_wide" : base));
            const std::vector<float> got = read(g, *o, HD);
            bool same_bits = true;
            for (size_t h = 0; h < heads; ++h) same_bits = same_bits && std::memcmp(got.data() + h * D, want[relaxed].data(), D * sizeof(float)) == 0;
            require(same_bits, "attention_rel_sink's decode row of " + std::to_string(n) + " keys at " + at + " has the bits of the " + (relaxed ? "512-thread order" : "256-thread order"));
        }
    }
    g.relaxed_numerics(false);
}

// The vision encoder's ops against the CPU (vision_checks.hpp), each kernel the core adds for it reached.
void vision_ops(Backend& g) {
    q35::Pair p(g);
    gpu_take_launches(g);
    const size_t values = vision::check_ops(p);
    const std::map<std::string, size_t> ran = gpu_take_launches(g);
    for (const char* k : {"llmx_layer_norm_rows", "llmx_layer_norm_rows_wave", "llmx_gelu", "llmx_add_bias", "llmx_mix_rows", "llmx_norm_rope_streams", "llmx_attention_chunk"})
        require(ran.count(k), std::string("the vision checks take ") + k);
    // The per-row body writes a block-major twin once a product has read one (twin_build), so either build counts.
    require(ran.count("llmx_attention_vec") || ran.count("llmx_attention_vec_major"), "the vision checks take llmx_attention_vec");
    std::cout << "backend-rocm: vision encoder ops: " << values << " values against the CPU, bias exact, row mix, norm, gelu, rope over streams and non-causal attention within their bounds\n";
}

// The dense F32 kernels the backend links in (cmake/embed_modules.cmake).
extern "C" const unsigned char llmx_rocm_f32_module[];
constexpr const unsigned char* kF32Module = llmx_rocm_f32_module;

// A collective whose sums first wait for every member's queued work, so no copy waits in a hardware queue the members share behind a peer's sum that waits for this member.
struct Settled final : Collective {
    Settled(std::vector<Backend*> members, std::unique_ptr<Collective> c) : members(std::move(members)), c(std::move(c)) {}
    Slice partial(size_t member) override { return c->partial(member); }
    void sum_into(const std::vector<Slice>& residual, size_t rows, size_t width) override {
        settle(members);
        c->sum_into(residual, rows, width);
    }
    void sum_in_place(size_t rows, size_t width, const MixShape* next) override {
        settle(members);
        c->sum_in_place(rows, width, next);
    }
    std::vector<Backend*> members;
    std::unique_ptr<Collective> c;
};

// Each fast sum's form forced over ranks that are backends of device 0, at widths 2 to 5, 8 and 12, sizes about the shares' and chunks' edges, and a give-up in each form (docs/TESTS.md, backend-rocm-sixteen).
// The ranks may share the device's hardware queues, so sums start only behind finished uploads, and two sums in flight, which queue copies between sums, run only up to width 4, a compute pipe a rank (docs/ROCM.md, Streams).
void sum_forms() {
    HipFn& f = hip();
    real_launch = f.hipModuleLaunchKernel;
    real_copy = f.hipMemcpyAsync;
    const GpuSumForm forms[] = {GpuSumForm::one_shot, GpuSumForm::chain, GpuSumForm::wrap, GpuSumForm::shares, GpuSumForm::draws};
    const size_t chunk = 4 * 4096;   // a chain's largest chunk in floats (kernels/group.h, kChainUnits)
    auto print = [](bool ok, const std::string& what) { require(ok, what); };
    uint32_t seed = 1601;
    for (const size_t W : {2, 3, 4, 5, 8, 12}) {
        std::vector<BackendPtr> d;
        for (size_t m = 0; m < W; ++m) d.push_back(rocm_backend(0));
        const std::vector<Backend*> group = raw(d, W);
        const size_t cap = W > 5 ? 3 * chunk + 5 : 17 * chunk + 5;
        std::vector<size_t> sizes = {1, 4 * W - 1, 4 * W + 1, 20 * W + 3, chunk - 1, chunk + 1, cap};
        if (W <= 5) sizes.push_back(16 * chunk + 7);
        for (size_t k = 0; k < std::size(forms); ++k) {
            Settled c(group, rocm_collective(group, cap, 1, forms[k]));
            sum_calls(*c.c, W, true);
            group_sums::check(group, c, 1, sizes, seed, print);
            seed += 100;
            if (W <= 4) {
                std::unique_ptr<Collective> rows = rocm_collective(group, 64, 97, forms[k]);
                sums_in_flight(group, *rows, 97, seed, 7, 64, true);
                seed += 100;
            }
            std::cout << "backend-rocm: " << W << " ranks on one device sum in " << sum_form_name(forms[k]) << ", into and in place at " << sizes.size() << " sizes up to " << cap << " floats"
                      << (W <= 4 ? ", two sequences in flight," : ",") << " each the oracle's bits\n";
        }
    }
    std::vector<BackendPtr> e = {rocm_backend(0), rocm_backend(0)};
    for (size_t k = 0; k < std::size(forms); ++k) {
        std::unique_ptr<Collective> c = rocm_collective(raw(e, 2), 64, 97, forms[k]);
        const std::vector<float> rows(97, 1.0f);
        for (size_t m = 0; m < 2; ++m) e[m]->write(*c->partial(m).buffer, 0, rows.data(), rows.size() * sizeof(float));
        group_calls.launches = 0;
        group_calls.fail = 2;
        f.hipModuleLaunchKernel = counted_launch;
        require(throws([&] { summed_out(*c, e, 2); }), std::string(sum_form_name(forms[k])) + ": a group sum whose peer's launch failed did not throw");
        f.hipModuleLaunchKernel = real_launch;
        group_calls.fail = 0;
        c->wait(0);
        require(c->gave_up() && !throws([&] { e[0]->raise(0); }), std::string(sum_form_name(forms[k])) + ": a cancelled group sum is not told by its collective, or threw on its backend");
        bool poisoned = true;
        for (float v : read(*e[0], *c->partial(0).buffer, 97)) poisoned = poisoned && std::isnan(v);
        require(poisoned, std::string(sum_form_name(forms[k])) + ": a group sum that gave up left values other than NaN");
        sum_calls(*c, 2, false);
        group_sums::check(raw(e, 2), *c, 97, {1, 64}, seed, print);
        seed += 100;
        std::cout << "backend-rocm: a sum in " << sum_form_name(forms[k]) << " whose peer's launch failed turned the collective conservative, later sums exact\n";
    }
}

// The fast path's kernel at the widest group on one device: a launch of llmx_group_sum a rank in each form, each on its own stream and area, sums each the oracle's bits and no rank giving up (docs/TESTS.md).
// Only kernels go to the streams while sums run, since HIP gives this many streams on one device shared hardware queues, where a rank's queued copy would wait behind a peer's sum.
struct SixteenPeers {
    float* stage[kMaxTensorWidth];
    unsigned* signal[kMaxTensorWidth];
    unsigned* status;
    unsigned* cancel;
    unsigned* flush;   // null: these forms write their peers' memory, so none flushes
};
static_assert(sizeof(SixteenPeers) == 280 && offsetof(SixteenPeers, status) == 256 && offsetof(SixteenPeers, cancel) == 264 && offsetof(SixteenPeers, flush) == 272, "kernels/group.h, GroupPeers");

void sixteen_ranks() {
    HipFn& f = hip();
    const size_t W = kMaxTensorWidth, n = 3 * 4 * 4096 + 5, cap = (n + 3) / 4 * 4, signal = kGroupSignalBytes, units = (n + 3) / 4;
    hip_check(f.hipSetDevice(used[0]), "hipSetDevice");
    hipModule_t module = nullptr;
    hipFunction_t sums[3] = {}, arm = nullptr;
    hip_check(f.hipModuleLoadData(&module, kF32Module), "hipModuleLoadData");
    const char* const kernels[] = {"llmx_group_sum", "llmx_group_shares", "llmx_group_chain"};
    for (int k = 0; k < 3; ++k) hip_check(f.hipModuleGetFunction(&sums[k], module, kernels[k]), "hipModuleGetFunction");
    hip_check(f.hipModuleGetFunction(&arm, module, "llmx_group_arm"), "hipModuleGetFunction");
    int khz = 0;
    hip_check(f.hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, used[0]), "hipDeviceGetAttribute");
    unsigned long long timeout = (unsigned long long)khz * 1000, tick = (unsigned long long)khz;
    std::vector<void*> area(W), own(W), out(W);
    std::vector<hipStream_t> streams(W);
    unsigned *status = nullptr, *cancel = nullptr;
    hip_check(f.hipHostMalloc((void**)&status, W * sizeof(unsigned), hipHostMallocCoherent), "hipHostMalloc");
    hip_check(f.hipHostMalloc((void**)&cancel, sizeof(unsigned), hipHostMallocCoherent), "hipHostMalloc");
    std::memset(status, 0, W * sizeof(unsigned));
    *cancel = 0;
    for (size_t k = 0; k < W; ++k) {
        // Two parity halves of slots, armed, as the collective makes them at join.
        hip_check(f.hipExtMallocWithFlags(&area[k], signal + 2 * W * cap * sizeof(float), hipDeviceMallocUncached), "hipExtMallocWithFlags");
        hip_check(f.hipMalloc(&own[k], n * sizeof(float)), "hipMalloc");
        hip_check(f.hipMalloc(&out[k], n * sizeof(float)), "hipMalloc");
        hip_check(f.hipStreamCreateWithFlags(&streams[k], 1), "hipStreamCreateWithFlags");
        hip_check(f.hipMemsetAsync(area[k], 0, signal, streams[k]), "hipMemsetAsync");
        void* slots = (uint8_t*)area[k] + signal;
        unsigned long long words = 2 * W * cap;
        void* arm_args[] = {&slots, &words};
        hip_check(f.hipModuleLaunchKernel(arm, 256, 1, 1, 256, 1, 1, 0, streams[k], arm_args, nullptr), "hipModuleLaunchKernel");
    }
    for (hipStream_t s : streams) hip_check(f.hipStreamSynchronize(s), "hipStreamSynchronize");
    SixteenPeers peers{};
    for (size_t k = 0; k < W; ++k) {
        peers.stage[k] = (float*)((uint8_t*)area[k] + signal);
        peers.signal[k] = (unsigned*)area[k];
    }
    peers.status = status;
    peers.cancel = cancel;
    // The kernel reads the table from device memory, as the collective writes it at join.
    void* table = nullptr;
    hip_check(f.hipMalloc(&table, sizeof(SixteenPeers)), "hipMalloc");
    hip_check(f.hipMemcpyAsync(table, &peers, sizeof(SixteenPeers), hipMemcpyHostToDevice, streams[0]), "hipMemcpyAsync");
    hip_check(f.hipStreamSynchronize(streams[0]), "hipStreamSynchronize");
    uint32_t seed = 1601;
    // Each form's blocks for ranks sharing one device: the one-shot's 16, shares a block a 256 units of a share up to 16, the chain two a chunk of 4096 units.
    const unsigned blocks[] = {16, std::min(16u, (unsigned)(((units + W - 1) / W + 255) / 256)), (unsigned)(2 * ((units + 4095) / 4096))};
    int half = 0;   // the parity half, flipped by each one-shot and shares sum as the collective flips it
    // Form 3 is the wrap, the chain's kernel with flag 8.
    for (int form = 0; form < 4; ++form)
    for (const bool replace : {false, true}) {
        const group_sums::Case c = group_sums::make(W, n, seed++);
        for (size_t k = 0; k < W; ++k) {
            hip_check(f.hipMemcpyAsync(own[k], c.partial[k].data(), n * sizeof(float), hipMemcpyHostToDevice, streams[k]), "hipMemcpyAsync");
            hip_check(f.hipMemcpyAsync(out[k], replace ? c.partial[k].data() : c.start.data(), n * sizeof(float), hipMemcpyHostToDevice, streams[k]), "hipMemcpyAsync");
            hip_check(f.hipStreamSynchronize(streams[k]), "hipStreamSynchronize");
        }
        for (size_t k = 0; k < W; ++k) {
            const float* o = (const float*)own[k];
            float* x = (float*)(replace ? own[k] : out[k]);
            unsigned long long nn = n, cc = cap;
            int members = (int)W, rank = (int)k, flags = 2 | (replace ? 1 : 0) | half << 2 | (form == 3 ? 8 : 0);
            void* args[] = {&table, &o, &x, &nn, &cc, &members, &rank, &flags, &timeout, &tick};
            hip_check(f.hipModuleLaunchKernel(sums[std::min(form, 2)], blocks[std::min(form, 2)], 1, 1, 256, 1, 1, 0, streams[k], args, nullptr), "hipModuleLaunchKernel");
        }
        if (form < 2) half ^= 1;
        for (hipStream_t s : streams) hip_check(f.hipStreamSynchronize(s), "hipStreamSynchronize");
        bool met = true;
        for (size_t k = 0; k < W; ++k) met = met && !status[k];
        require(met, "a rank of the sixteen gave up waiting for its peers in form " + std::to_string(form) + (replace ? " in place" : " into"));
        const std::vector<float> want = group_sums::oracle(c, replace);
        for (size_t k = 0; k < W; ++k) {
            std::vector<float> got(n);
            hip_check(f.hipMemcpyAsync(got.data(), replace ? own[k] : out[k], n * sizeof(float), hipMemcpyDeviceToHost, streams[k]), "hipMemcpyAsync");
            hip_check(f.hipStreamSynchronize(streams[k]), "hipStreamSynchronize");
            require(same(got, want), "rank " + std::to_string(k) + " of sixteen in form " + std::to_string(form) + " is not the oracle's sum in member order");
        }
    }
    for (size_t k = 0; k < W; ++k) {
        (void)f.hipStreamDestroy(streams[k]);
        (void)f.hipFree(area[k]);
        (void)f.hipFree(own[k]);
        (void)f.hipFree(out[k]);
    }
    (void)f.hipFree(table);
    (void)f.hipHostFree(status);
    (void)f.hipHostFree(cancel);
    (void)f.hipModuleUnload(module);
    std::cout << "backend-rocm: " << W << " ranks of the fast sum on one device in each form, into and in place, each the oracle's bits\n";
}

// A chain with a peer whose totals land after its count: rank 0 is the kernel and the host plays rank 1, its second sum raising rank 0's back count 50 ms before the totals it orders.
// A read must wait for its data, so rank 0 sums the late totals and not what the first sum's take left in the slot, which a write passing another on the way to a peer would give (docs/TESTS.md).
void late_totals() {
    HipFn& f = hip();
    const size_t W = 2, n = 2048, cap = n, signal = kGroupSignalBytes;
    hip_check(f.hipSetDevice(used[0]), "hipSetDevice");
    hipModule_t module = nullptr;
    hipFunction_t sum = nullptr, arm = nullptr;
    hip_check(f.hipModuleLoadData(&module, kF32Module), "hipModuleLoadData");
    hip_check(f.hipModuleGetFunction(&sum, module, "llmx_group_chain"), "hipModuleGetFunction");
    hip_check(f.hipModuleGetFunction(&arm, module, "llmx_group_arm"), "hipModuleGetFunction");
    int khz = 0;
    hip_check(f.hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, used[0]), "hipDeviceGetAttribute");
    unsigned long long timeout = (unsigned long long)khz * 2000, tick = (unsigned long long)khz;
    std::vector<void*> area(W);
    void *own = nullptr, *out = nullptr, *table = nullptr;
    hipStream_t run = nullptr, peer = nullptr;
    hip_check(f.hipStreamCreateWithFlags(&run, 1), "hipStreamCreateWithFlags");
    hip_check(f.hipStreamCreateWithFlags(&peer, 1), "hipStreamCreateWithFlags");
    unsigned *status = nullptr, *cancel = nullptr, *word = nullptr;
    float* staged = nullptr;
    hip_check(f.hipHostMalloc((void**)&status, W * sizeof(unsigned), hipHostMallocCoherent), "hipHostMalloc");
    hip_check(f.hipHostMalloc((void**)&cancel, sizeof(unsigned), hipHostMallocCoherent), "hipHostMalloc");
    hip_check(f.hipHostMalloc((void**)&word, 2 * sizeof(unsigned), hipHostMallocCoherent), "hipHostMalloc");
    hip_check(f.hipHostMalloc((void**)&staged, n * sizeof(float), hipHostMallocCoherent), "hipHostMalloc");
    std::memset(status, 0, W * sizeof(unsigned));
    *cancel = 0;
    for (size_t k = 0; k < W; ++k) {
        hip_check(f.hipExtMallocWithFlags(&area[k], signal + 2 * W * cap * sizeof(float), hipDeviceMallocUncached), "hipExtMallocWithFlags");
        hip_check(f.hipMemsetAsync(area[k], 0, signal, run), "hipMemsetAsync");
        void* slots = (uint8_t*)area[k] + signal;
        unsigned long long words = 2 * W * cap;
        void* arm_args[] = {&slots, &words};
        hip_check(f.hipModuleLaunchKernel(arm, 256, 1, 1, 256, 1, 1, 0, run, arm_args, nullptr), "hipModuleLaunchKernel");
    }
    hip_check(f.hipMalloc(&own, n * sizeof(float)), "hipMalloc");
    hip_check(f.hipMalloc(&out, n * sizeof(float)), "hipMalloc");
    SixteenPeers peers{};
    for (size_t k = 0; k < W; ++k) {
        peers.stage[k] = (float*)((uint8_t*)area[k] + signal);
        peers.signal[k] = (unsigned*)area[k];
    }
    peers.status = status;
    peers.cancel = cancel;
    hip_check(f.hipMalloc(&table, sizeof(SixteenPeers)), "hipMalloc");
    hip_check(f.hipMemcpyAsync(table, &peers, sizeof(SixteenPeers), hipMemcpyHostToDevice, run), "hipMemcpyAsync");
    hip_check(f.hipStreamSynchronize(run), "hipStreamSynchronize");
    // Rank 0's GroupSignal words (kernels/group.h) after 32 epochs and the abort word: done[block][sender 1] for the chain's two blocks, then back[0] past the 32 x 16 done words and 16 ahead.
    const auto at = [&](size_t index) { return (uint8_t*)area[0] + index * sizeof(unsigned); };
    const auto put = [&](void* to, const void* from, size_t bytes) {
        hip_check(f.hipMemcpyAsync(to, from, bytes, hipMemcpyHostToDevice, peer), "hipMemcpyAsync");
        hip_check(f.hipStreamSynchronize(peer), "hipStreamSynchronize");
    };
    const unsigned chunks = 8;   // n floats are 512 units, which a chain's chunk halves from 4096 to 64 for kChainDepth chunks (kernels/group.h)
    unsigned* back_word = word + 1;
    float* totals = peers.stage[0] + cap;   // rank 0's slot from rank 1 in parity half 0, where the chain's total comes back
    for (unsigned epoch = 1; epoch <= 2; ++epoch) {
        const group_sums::Case c = group_sums::make(W, n, 1700 + epoch);
        const std::vector<float> want = group_sums::oracle(c, true);
        hip_check(f.hipMemcpyAsync(own, c.partial[0].data(), n * sizeof(float), hipMemcpyHostToDevice, run), "hipMemcpyAsync");
        hip_check(f.hipStreamSynchronize(run), "hipStreamSynchronize");
        const float* o = (const float*)own;
        float* x = (float*)out;
        unsigned long long nn = n, cc = cap;
        int members = (int)W, rank = 0, flags = 2 | 1;
        void* args[] = {&table, &o, &x, &nn, &cc, &members, &rank, &flags, &timeout, &tick};
        hip_check(f.hipModuleLaunchKernel(sum, 2, 1, 1, 256, 1, 1, 0, run, args, nullptr), "hipModuleLaunchKernel");
        std::memcpy(staged, want.data(), n * sizeof(float));
        *word = epoch;
        *back_word = chunks * epoch;
        if (epoch == 1) put(totals, staged, n * sizeof(float));
        put(at(32 + 1 + 3 * 32 * 16 + 16), back_word, sizeof(unsigned));
        if (epoch == 2) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            put(totals, staged, n * sizeof(float));
        }
        for (size_t b = 0; b < 2; ++b) put(at(32 + 1 + b * 16 + 1), word, sizeof(unsigned));
        hip_check(f.hipStreamSynchronize(run), "hipStreamSynchronize");
        require(!status[0], "the chain gave up on a peer whose totals came late in sum " + std::to_string(epoch));
        std::vector<float> got(n);
        hip_check(f.hipMemcpyAsync(got.data(), out, n * sizeof(float), hipMemcpyDeviceToHost, run), "hipMemcpyAsync");
        hip_check(f.hipStreamSynchronize(run), "hipStreamSynchronize");
        require(same(got, want), "the chain summed what its slot held before a peer's totals that landed after its count, sum " + std::to_string(epoch));
    }
    (void)f.hipStreamDestroy(run);
    (void)f.hipStreamDestroy(peer);
    for (void* a : area) (void)f.hipFree(a);
    (void)f.hipFree(own);
    (void)f.hipFree(out);
    (void)f.hipFree(table);
    for (void* h : {(void*)status, (void*)cancel, (void*)word, (void*)staged}) (void)f.hipHostFree(h);
    (void)f.hipModuleUnload(module);
    std::cout << "backend-rocm: the chain waits for a peer's totals that land after its count\n";
}

// Measurement for tools/sums_vs_reference.py: the joined group's sums per size in one member order, timed as `sums` times them.
void vsnccl(bool reversed, size_t W, size_t model) {
    std::vector<BackendPtr> d = rocm_devices(W);
    if (d.size() < W) return;
    std::vector<Backend*> group = raw(d, W);
    if (reversed) std::reverse(group.begin(), group.end());
    // A model width of 5120 times the 27B's rows and the odd row its picks cover; another width joins as a model of that width and times its one decode row.
    const std::unique_ptr<Collective> rows = group[0]->join(group, 512, model), odd = model == 5120 ? group[0]->join(group, 1, 65537) : nullptr;
    std::vector<size_t> rows_of = {1, 2, 4, 6, 8, 1, 13, 32, 128, 512}, widths = {5120, 5120, 5120, 5120, 5120, 65537, 5120, 5120, 5120, 5120};
    if (model != 5120) rows_of = {1}, widths = {model};
    for (size_t s = 0; s < rows_of.size(); ++s) {
        Collective& c = odd && widths[s] == 65537 ? *odd : *rows;
        const size_t n = rows_of[s] * widths[s];
        const int N = n >= 100000 ? 10 : 32;
        // A pass submits each device once for many sums, as all_reduce_perf queues its calls: the judged arm submits once per timed window, the llmx-each arm after every sum.
        c.sum_in_place(rows_of[s], widths[s]);
        for (Backend* m : group) m->submit();
        for (Backend* m : group) m->sync();
        for (const bool each : {false, true}) {
            std::vector<double> ms;
            for (int rep = 0; rep < 15; ++rep) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < N; ++i) {
                    c.sum_in_place(rows_of[s], widths[s]);
                    if (each)
                        for (Backend* m : group) m->submit();
                }
                if (!each)
                    for (Backend* m : group) m->submit();
                for (Backend* m : group) m->sync();
                ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / N);
            }
            std::sort(ms.begin(), ms.end());
            std::printf("ARM %s order %s n %zu us %.2f GBs %.3f min %.2f max %.2f width %zu\n", each ? "llmx-each" : "llmx", reversed ? "10" : "01", n, ms[7] * 1e3,
                        n * 4.0 / ms[7] / 1e6, ms[0] * 1e3, ms[14] * 1e3, W);
        }
    }
    std::fflush(stdout);
}

// An environment variable for the HIP runtime, set before it opens.
void set_env(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

// A sole twin, the only whole copy a striped norm leaves of its output: products read it through other twins and launches, a product of another layout throws rather than build one from the values, and a write releases it.
void held_twins(Backend& g, Dtype dt) {
    const std::string form = dt == Dtype::int8 ? "8-bit" : "16-bit";
    const size_t n = 4096, rows = 3, nout = 40;
    const std::vector<float> x = row_classes::values(rows * n, 71), w = row_classes::values(n, 72), up = row_classes::values(rows * n, 73);
    const std::vector<uint8_t> m = q8_matrix(n, nout, 74);
    auto xb = g.adopt(x.data(), x.size() * 4), wb = g.adopt(w.data(), w.size() * 4), ub = g.adopt(up.data(), up.size() * 4), mb = g.adopt(m.data(), m.size());
    auto ob = g.alloc(rows * n * 4), sb = g.alloc(rows * n * 4), y = g.alloc(nout * rows * 4), yh = g.alloc(nout * rows * 4);
    const WeightView wv{quant::GGML_TYPE_Q8_0, {mb.get(), 0}};
    // A product of the first two rows needs another twin.
    const RowRun run[1] = {{rows, rows}}, two[1] = {{2, 2}};
    // A product first, so the norm writes its twin in the class.
    g.matmul(wv, {xb.get(), 0}, {y.get(), 0}, n, nout, rows, {run, 1}, dt);
    g.rms_norm_rows({ob.get(), 0}, {xb.get(), 0}, {wb.get(), 0}, rows, n, n, 1e-6f, {run, 1});
    g.matmul(wv, {ob.get(), 0}, {y.get(), 0}, n, nout, rows, {run, 1}, dt);
    const std::vector<float> want = read(g, *y, nout * rows);
    rocm_sole_twin(g, {ob.get(), 0}, rows * n);
    // Two other twins take both slots and a producer launches between: the sole one stays.
    g.matmul(wv, {xb.get(), 0}, {yh.get(), 0}, n, nout, rows, {run, 1}, dt);
    g.matmul(wv, {ub.get(), 0}, {yh.get(), 0}, n, nout, rows, {run, 1}, dt);
    g.silu_mul({sb.get(), 0}, {xb.get(), 0}, {ub.get(), 0}, rows * n, {}, {run, 1});
    bool kept = !throws([&] { g.matmul(wv, {ob.get(), 0}, {yh.get(), 0}, n, nout, rows, {run, 1}, dt); });
    kept = kept && same(read(g, *yh, nout * rows), want);
    require(kept, form + ": a sole twin outlives other twins and launches, and a product reads its bits");
    require(throws([&] { g.matmul(wv, {ob.get(), 0}, {yh.get(), 0}, n, nout, 2, {two, 1}, dt); }), form + ": a product missing a sole twin throws");
    g.write(*ob, 0, up.data(), rows * n * 4);
    bool released = !throws([&] { g.matmul(wv, {ob.get(), 0}, {yh.get(), 0}, n, nout, 2, {two, 1}, dt); });
    g.matmul(wv, {ub.get(), 0}, {y.get(), 0}, n, nout, 2, {two, 1}, dt);
    released = released && same(read(g, *yh, nout * 2), read(g, *y, nout * 2));
    require(released, form + ": a write into a sole twin's values releases it");
    require(throws([&] { rocm_sole_twin(g, {sb.get(), 0}, n); }), form + ": only a kept twin is made sole");
}

// The striped sum with the next entry norm (Collective::sum_norm) against sum_into, rms_norm_rows and a product apart, bit for bit, at two and four members and rows 1 to 512.
// Each member's residual and norm hold the reference's bits on its stripe and their poison off it, a following Q8_0 product on every member reads the whole twin, and a gather leaves every residual whole.
void striped_sums() {
    const float eps = 1e-6f, nan = std::nanf("");
    const size_t nout = 40, most = 512;
    size_t checks = 0;
    for (size_t W : {size_t(2), size_t(4)}) {
        std::vector<BackendPtr> d = rocm_devices(W);
        if (d.size() < W) continue;
        const std::vector<Backend*> group = raw(d, W);
        DeviceProfile& profile = gpu_profile(*group[0]);
        const DeviceProfile saved = profile;
        for (size_t width : {size_t(4096), size_t(5120)}) {
            std::unique_ptr<Collective> c = group[0]->join(group, most, width);
            const std::vector<uint8_t> m = q8_matrix(width, nout, 81);
            const std::vector<float> nw = row_classes::values(width, 82);
            const size_t S = 256 / W;
            for (Dtype dt : {Dtype::f16, Dtype::int8})
                for (size_t rows : {size_t(1), size_t(8), size_t(64), size_t(512)}) {
                    const std::string what = "W " + std::to_string(W) + " width " + std::to_string(width) + " rows " + std::to_string(rows) + (dt == Dtype::int8 ? " 8-bit" : " 16-bit") + ": ";
                    const size_t n = rows * width;
                    const group_sums::Case k = group_sums::make(W, n, (uint32_t)(W * 1000 + rows + width));
                    const RowRun run[1] = {{rows, rows}};
                    const RowRuns runs{run, 1};
                    std::vector<BufferPtr> held;
                    const auto buf = [&](Backend& g, const void* v, size_t bytes) {
                        held.push_back(g.alloc(bytes));
                        g.write(*held.back(), 0, v, bytes);
                        return held.back().get();
                    };
                    const std::vector<float> poison(n, nan);
                    std::vector<Buffer*> xr, yr, x, y, mw;
                    std::vector<Slice> xrs, xs, ys;
                    std::vector<CSlice> ws;
                    for (size_t i = 0; i < W; ++i) {
                        Backend& g = *group[i];
                        mw.push_back(buf(g, m.data(), m.size()));
                        ws.push_back({buf(g, nw.data(), width * 4), 0});
                        xr.push_back(buf(g, k.start.data(), n * 4));
                        yr.push_back(buf(g, poison.data(), n * 4));
                        x.push_back(buf(g, k.start.data(), n * 4));
                        y.push_back(buf(g, poison.data(), n * 4));
                        xrs.push_back({xr.back(), 0});
                        xs.push_back({x.back(), 0});
                        ys.push_back({y.back(), 0});
                    }
                    const std::vector<WeightView> q8 = {{quant::GGML_TYPE_Q8_0, {mw[0], 0}}};
                    const auto partials = [&] {
                        for (size_t i = 0; i < W; ++i) {
                            const Slice p = c->partial(i);
                            group[i]->write(*p.buffer, p.offset * sizeof(float), k.partial[i].data(), n * sizeof(float));
                        }
                    };
                    const auto product = [&](size_t i, Buffer* in, Buffer* out) {
                        group[i]->matmul({quant::GGML_TYPE_Q8_0, {mw[i], 0}}, {in, 0}, {out, 0}, width, nout, rows, runs, dt);
                        return read(*group[i], *out, nout * rows);
                    };
                    // The reference: the sum, the held norm and the product apart, a product first so the norm writes its twin in the class.
                    partials();
                    c->sum_into(xrs, rows, width);
                    std::vector<std::vector<float>> want(W);
                    for (size_t i = 0; i < W; ++i) {
                        Buffer* o = buf(*group[i], poison.data(), nout * rows * 4);
                        product(i, xr[i], o);
                        group[i]->rms_norm_rows({yr[i], 0}, {xr[i], 0}, ws[i], rows, width, width, eps, runs);
                        want[i] = product(i, yr[i], o);
                    }
                    std::fill(std::begin(profile.striped_norm_from), std::end(profile.striped_norm_from), (uint32_t)rows + 1);
                    partials();
                    require(!c->sum_norm(xs, rows, width, EntryNorm{ws, ys, eps, runs, false, q8, dt}), what + "a striped sum below its crossover was taken");
                    std::fill(std::begin(profile.striped_norm_from), std::end(profile.striped_norm_from), 1u);
                    for (Backend* g : group) (void)gpu_take_launches(*g), (void)g->take_kernel_paths();
                    const bool taken = c->sum_norm(xs, rows, width, EntryNorm{ws, ys, eps, runs, false, q8, dt});
                    require(taken, what + "a striped sum was refused");
                    if (!taken) continue;
                    // Each member's striped sum is one launch of the build its twin's class picks, under group_sum:0 in the record.
                    const std::string fast = dt == Dtype::int8 ? "llmx_group_sum_norm8" : "llmx_group_sum_norm16";
                    for (Backend* g : group) {
                        const std::map<std::string, size_t> l = gpu_take_launches(*g);
                        const backend::KernelPaths record = g->take_kernel_paths();
                        require(l.count(fast) && l.at(fast) == 1 && record.took.count("group_sum:0") && record.took.at("group_sum:0") == 1 && record.launches.count("group_sum:0 " + fast) &&
                                    record.launches.at("group_sum:0 " + fast) == 1,
                                what + "a striped sum is one " + fast + " launch a member under group_sum:0 in the record");
                    }
                    std::vector<std::vector<float>> striped_x(W), striped_y(W);
                    for (size_t i = 0; i < W; ++i) {
                        Buffer* o = buf(*group[i], poison.data(), nout * rows * 4);
                        const std::vector<float> got = product(i, y[i], o), gx = read(*group[i], *x[i], n), gy = read(*group[i], *y[i], n);
                        striped_x[i] = gx, striped_y[i] = gy;
                        const std::vector<float> rx = read(*group[i], *xr[i], n), ry = read(*group[i], *yr[i], n);
                        bool stripe = true, off = true;
                        for (size_t e = 0; e < n; ++e) {
                            if (e % width % 256 / S == i) stripe = stripe && std::memcmp(&gx[e], &rx[e], 4) == 0 && std::memcmp(&gy[e], &ry[e], 4) == 0;
                            else off = off && std::memcmp(&gx[e], &k.start[e], 4) == 0 && std::isnan(gy[e]);
                        }
                        require(stripe, what + "a member's residual and norm stripe are not the reference's bits");
                        require(off, what + "a striped sum wrote a member's residual or norm off its stripe");
                        require(same(got, want[i]), what + "a product of a member's striped norm does not give the reference's bits from the whole twin");
                    }
                    // The gather: every member's residual whole, the oracle's sum in member order.
                    for (size_t i = 0; i < W; ++i) group[i]->write(*x[i], 0, k.start.data(), n * sizeof(float));
                    partials();
                    require(c->sum_norm(xs, rows, width, EntryNorm{{}, {}, 0.0f, {}, true}), what + "a gather was refused");
                    const std::vector<float> whole = group_sums::oracle(k, false);
                    for (size_t i = 0; i < W; ++i)
                        require(std::memcmp(read(*group[i], *x[i], n).data(), whole.data(), n * sizeof(float)) == 0, what + "a gather left a member's residual not the oracle's");
                    // --kernels generic refuses the striped sum, so the chain runs: the sum, then the held norm, with no row in the record and no launch of either build.
                    // Its residual and norm are the reference's bits whole, so they equal the striped arm's on each stripe, and a product of the norm gives the reference's bits.
                    for (Backend* g : group) g->generic_kernels(true), (void)gpu_take_launches(*g), (void)g->take_kernel_paths();
                    for (size_t i = 0; i < W; ++i) group[i]->write(*x[i], 0, k.start.data(), n * sizeof(float)), group[i]->write(*y[i], 0, poison.data(), n * sizeof(float));
                    partials();
                    require(!c->sum_norm(xs, rows, width, EntryNorm{ws, ys, eps, runs, false, q8, dt}), what + "under --kernels generic a striped sum was taken");
                    c->sum_into(xs, rows, width);
                    for (size_t i = 0; i < W; ++i) {
                        (void)product(i, x[i], buf(*group[i], poison.data(), nout * rows * 4));
                        group[i]->rms_norm_rows(ys[i], xs[i], ws[i], rows, width, width, eps, runs);
                    }
                    for (size_t i = 0; i < W; ++i) {
                        Backend& g = *group[i];
                        Buffer* o = buf(g, poison.data(), nout * rows * 4);
                        const std::vector<float> got = product(i, y[i], o), gx = read(g, *x[i], n), gy = read(g, *y[i], n);
                        const std::map<std::string, size_t> l = gpu_take_launches(g);
                        const backend::KernelPaths record = g.take_kernel_paths();
                        require(!l.count("llmx_group_sum_norm8") && !l.count("llmx_group_sum_norm16") && record.took.empty() && record.launches.empty(),
                                what + "under --kernels generic the chain runs with no row and no llmx_group_sum_norm launch");
                        bool stripe = true;
                        for (size_t e = 0; e < n; ++e)
                            if (e % width % 256 / S == i) stripe = stripe && std::memcmp(&gx[e], &striped_x[i][e], 4) == 0 && std::memcmp(&gy[e], &striped_y[i][e], 4) == 0;
                        require(stripe && std::memcmp(gx.data(), read(g, *xr[i], n).data(), n * 4) == 0 && std::memcmp(gy.data(), read(g, *yr[i], n).data(), n * 4) == 0 && same(got, want[i]),
                                what + "under --kernels generic the chain's residual, norm and product are not the striped arm's and the reference's bits");
                    }
                    for (Backend* g : group) g->generic_kernels(false);
                    checks += 3;
                }
        }
        profile = saved;
    }
    std::cout << "backend-rocm: " << checks << " striped sums with their norm, twin and gather bit for bit\n";
}

// The striped norm's twin follows the products that read its output, not the product before it: an F32-class reader, a tiled reader that needs the half sums and a reader of the other class each get the bits of the sum, norm and product apart.
void striped_readers() {
    const float eps = 1e-6f, nan = std::nanf("");
    const size_t width = 4096, nout = 40, most = 512;
    size_t checks = 0;
    struct Case {
        const char* name;
        Dtype writer_dt;
        uint32_t reader;
        Dtype reader_dt;
        bool mixed;   // 512 rows as eight generated rows each before 63 of a prompt, more regions than a twin map holds, so its twin is flat
    };
    const Case cases[] = {{"an F32 reader", Dtype::f16, quant::GGML_TYPE_F32, Dtype::f16, false},
                          {"a Q4_K reader", Dtype::f16, quant::GGML_TYPE_Q4_K, Dtype::f16, false},
                          {"a 16-bit reader after an 8-bit product", Dtype::int8, quant::GGML_TYPE_Q8_0, Dtype::f16, false},
                          {"a Q4_K reader of mixed runs", Dtype::f16, quant::GGML_TYPE_Q4_K, Dtype::f16, true}};
    for (size_t W : {size_t(2), size_t(4)}) {
        std::vector<BackendPtr> d = rocm_devices(W);
        if (d.size() < W) continue;
        const std::vector<Backend*> group = raw(d, W);
        DeviceProfile& profile = gpu_profile(*group[0]);
        const DeviceProfile saved = profile;
        std::unique_ptr<Collective> c = group[0]->join(group, most, width);
        const std::vector<uint8_t> m = q8_matrix(width, nout, 83);
        const std::vector<float> nw = row_classes::values(width, 84), fw = row_classes::values(width * nout, 85);
        for (const Case& cs : cases)
            for (size_t rows : {size_t(1), size_t(512)}) {
                if (cs.mixed && rows != 512) continue;
                const std::string what = "W " + std::to_string(W) + " rows " + std::to_string(rows) + ", " + cs.name + ": ";
                const size_t n = rows * width;
                const group_sums::Case k = group_sums::make(W, n, (uint32_t)(W * 2000 + rows));
                RowRun run[16] = {{rows, rows}};
                for (size_t e = 0; cs.mixed && e < 16; ++e) run[e] = e % 2 ? RowRun{e / 2 * 64 + 64, 512} : RowRun{e / 2 * 64 + 1, 1};
                const RowRuns runs{run, cs.mixed ? size_t(16) : size_t(1)};
                const std::vector<uint8_t> r = cs.reader == quant::GGML_TYPE_F32 ? std::vector<uint8_t>((const uint8_t*)fw.data(), (const uint8_t*)(fw.data() + fw.size()))
                                                                                  : typed_matrix(cs.reader, width, nout, 86);
                std::vector<BufferPtr> held;
                const auto buf = [&](Backend& g, const void* v, size_t bytes) {
                    held.push_back(g.alloc(bytes));
                    g.write(*held.back(), 0, v, bytes);
                    return held.back().get();
                };
                const std::vector<float> poison(n, nan);
                std::vector<Buffer*> xr, yr, x, y, mw, rw;
                std::vector<Slice> xrs, xs, ys;
                std::vector<CSlice> ws;
                for (size_t i = 0; i < W; ++i) {
                    Backend& g = *group[i];
                    mw.push_back(buf(g, m.data(), m.size()));
                    rw.push_back(buf(g, r.data(), r.size()));
                    ws.push_back({buf(g, nw.data(), width * 4), 0});
                    xr.push_back(buf(g, k.start.data(), n * 4));
                    yr.push_back(buf(g, poison.data(), n * 4));
                    x.push_back(buf(g, k.start.data(), n * 4));
                    y.push_back(buf(g, poison.data(), n * 4));
                    xrs.push_back({xr.back(), 0});
                    xs.push_back({x.back(), 0});
                    ys.push_back({y.back(), 0});
                }
                const auto partials = [&] {
                    for (size_t i = 0; i < W; ++i) {
                        const Slice p = c->partial(i);
                        group[i]->write(*p.buffer, p.offset * sizeof(float), k.partial[i].data(), n * sizeof(float));
                    }
                };
                const auto writer = [&](size_t i, Buffer* in) {
                    Buffer* o = buf(*group[i], poison.data(), nout * rows * 4);
                    group[i]->matmul({quant::GGML_TYPE_Q8_0, {mw[i], 0}}, {in, 0}, {o, 0}, width, nout, rows, runs, cs.writer_dt);
                };
                const auto reader = [&](size_t i, Buffer* in) {
                    Buffer* o = buf(*group[i], poison.data(), nout * rows * 4);
                    group[i]->matmul({cs.reader, {rw[i], 0}}, {in, 0}, {o, 0}, width, nout, rows, runs, cs.reader_dt);
                    return read(*group[i], *o, nout * rows);
                };
                partials();
                for (size_t i = 0; i < W; ++i) writer(i, xr[i]);
                c->sum_into(xrs, rows, width);
                std::vector<std::vector<float>> want(W);
                for (size_t i = 0; i < W; ++i) {
                    group[i]->rms_norm_rows({yr[i], 0}, {xr[i], 0}, ws[i], rows, width, width, eps, runs);
                    want[i] = reader(i, yr[i]);
                }
                std::fill(std::begin(profile.striped_norm_from), std::end(profile.striped_norm_from), 1u);
                partials();
                for (size_t i = 0; i < W; ++i) writer(i, x[i]);
                const bool taken = c->sum_norm(xs, rows, width, EntryNorm{ws, ys, eps, runs, false, {{cs.reader, {rw[0], 0}}}, cs.reader_dt});
                require(taken == (cs.reader != quant::GGML_TYPE_F32 && !cs.mixed), what + (taken ? "a striped norm read as it is was taken" : "a striped norm its readers take whole was refused"));
                if (!taken) {
                    c->sum_into(xs, rows, width);
                    for (size_t i = 0; i < W; ++i) group[i]->rms_norm_rows(ys[i], xs[i], ws[i], rows, width, width, eps, runs);
                }
                for (size_t i = 0; i < W; ++i) {
                    bool same_bits = false;
                    try {
                        same_bits = same(reader(i, y[i]), want[i]);
                    } catch (const std::exception& e) {
                        require(false, what + "the reader threw: " + e.what());
                        continue;
                    }
                    require(same_bits, what + "a reader of the norm's output does not give the bits of the sum, norm and product apart");
                }
                profile = saved;
                ++checks;
            }
    }
    std::cout << "backend-rocm: " << checks << " striped norms read by products of another class\n";
}

// The striped sum with its norm against sum_into then rms_norm_rows, with 16-bit and 8-bit twins, at W members and one width, arms interleaved; it checks nothing and sets striped_norm_from (device_profile.hpp).
void striped_rates(size_t W, size_t width) {
    std::vector<BackendPtr> d = rocm_devices(W);
    if (d.size() < W) return;
    const std::vector<Backend*> group = raw(d, W);
    DeviceProfile& profile = gpu_profile(*group[0]);
    const DeviceProfile saved = profile;
    std::fill(std::begin(profile.striped_norm_from), std::end(profile.striped_norm_from), 1u);
    const size_t most = 512, nout = 40;
    std::unique_ptr<Collective> c = group[0]->join(group, most, width);
    const std::vector<uint8_t> m = q8_matrix(width, nout, 91);
    const std::vector<float> nw = row_classes::values(width, 92), start = row_classes::values(most * width, 93);
    std::vector<BufferPtr> held;
    std::vector<Slice> xs, ys;
    std::vector<CSlice> ws;
    std::vector<Buffer*> mw, outs;
    for (Backend* g : group) {
        for (size_t k = 0; k < 4; ++k) held.push_back(g->alloc(k == 1 ? width * 4 : k == 3 ? nout * most * 4 : most * width * 4));
        g->write(*held[held.size() - 4], 0, start.data(), most * width * 4);
        g->write(*held[held.size() - 3], 0, nw.data(), width * 4);
        held.push_back(g->alloc(m.size()));
        g->write(*held.back(), 0, m.data(), m.size());
        xs.push_back({held[held.size() - 5].get(), 0});
        ws.push_back({held[held.size() - 4].get(), 0});
        ys.push_back({held[held.size() - 3].get(), 0});
        outs.push_back(held[held.size() - 2].get());
        mw.push_back(held.back().get());
    }
    for (const Dtype dt : {Dtype::f16, Dtype::int8})
    for (size_t rows : {size_t(1), size_t(8), size_t(32), size_t(64), size_t(128), size_t(256), size_t(512)}) {
        const RowRun run[1] = {{rows, rows}};
        const RowRuns runs{run, 1};
        const int N = rows >= 256 ? 8 : 32;
        // A product first, so the norms write their twins in the 16-bit class and, on a prompt's layout, the half sums.
        for (size_t i = 0; i < W; ++i) group[i]->matmul({quant::GGML_TYPE_Q8_0, {mw[i], 0}}, xs[i], {outs[i], 0}, width, nout, rows, runs, dt);
        const auto apart = [&] {
            c->sum_into(xs, rows, width);
            for (size_t i = 0; i < W; ++i) group[i]->rms_norm_rows(ys[i], xs[i], ws[i], rows, width, width, 1e-6f, runs);
        };
        const auto striped = [&] { return c->sum_norm(xs, rows, width, EntryNorm{ws, ys, 1e-6f, runs, false, {{quant::GGML_TYPE_Q8_0, {mw[0], 0}}}, dt}); };
        bool taken = striped();
        apart();
        for (Backend* g : group) g->submit();
        for (Backend* g : group) g->sync();
        std::vector<double> ms[2];
        for (int rep = 0; rep < 15 && taken; ++rep)
            for (int arm = 0; arm < 2 && taken; ++arm) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < N && taken; ++i) {
                    if (arm) taken = striped();
                    else apart();
                }
                for (Backend* g : group) g->submit();
                for (Backend* g : group) g->sync();
                ms[arm].push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / N);
            }
        if (!taken) {
            std::printf("STRIPED W %zu width %zu %s rows %zu refused\n", W, width, dt == Dtype::int8 ? "int8" : "f16", rows);
            continue;
        }
        for (std::vector<double>& v : ms) std::sort(v.begin(), v.end());
        std::printf("STRIPED W %zu width %zu %s rows %zu apart_us %.2f striped_us %.2f ratio %.3f apart_min %.2f striped_min %.2f\n", W, width, dt == Dtype::int8 ? "int8" : "f16", rows, ms[0][7], ms[1][7], ms[1][7] / ms[0][7],
                    ms[0][0], ms[1][0]);
    }
    std::fflush(stdout);
    profile = saved;
}

// More kernels than HIP's packet ring holds, issued in runs behind a wait the test ends once the host stops issuing, must all run: the host stops well short of the ring's 16384 packets and goes on when the wait ends.
// Without the bound the host fills the ring, where a card shared with other processes can stop for good under HIP 7.2's graph launch, which the limit below ends.
hipStream_t ring_stream = nullptr;   // the backend's stream, noted from its first launches
hipError_t ring_launch_noted(hipFunction_t k, unsigned gx, unsigned gy, unsigned gz, unsigned tx, unsigned ty, unsigned tz, unsigned shared, hipStream_t s, void** args, void** extra) {
    ring_stream = s;
    return real_launch(k, gx, gy, gz, tx, ty, tz, shared, s, args, extra);
}
void ring_room() {
    using clock = std::chrono::steady_clock;
    HipFn& f = hip();
    BackendPtr g = rocm_backend(0);
    const size_t n = 512, adds = 32, steps = 4736, ring = 16384;
    const std::vector<float> q = row_classes::values(n, 131);
    auto qb = g->adopt(q.data(), n * 4), ob = g->alloc(n * 4);
    auto step = [&] {
        for (size_t k = 0; k < adds; ++k) g->add({ob.get(), 0}, {qb.get(), 0}, n);
        (void)g->submit();
    };
    real_launch = f.hipModuleLaunchKernel;
    f.hipModuleLaunchKernel = ring_launch_noted;
    const size_t warm = 4;
    for (size_t i = 0; i < warm; ++i) step();
    g->sync();
    f.hipModuleLaunchKernel = real_launch;
    (void)g->take_runs();
    require(ring_stream != nullptr, "ring: no launch of the backend was seen");
    if (!ring_stream) return;
    uint64_t* gate = nullptr;
    void* gate_device = nullptr;
    hip_check(f.hipSetDevice(used[0]), "hipSetDevice");
    hip_check(f.hipHostMalloc((void**)&gate, sizeof(uint64_t), hipHostMallocCoherent), "hipHostMalloc");
    hip_check(f.hipHostGetDevicePointer(&gate_device, gate, 0), "hipHostGetDevicePointer");
    host_store(gate, uint64_t(0));
    hip_check(f.hipStreamWaitValue64(ring_stream, gate_device, 1, hipStreamWaitValueGte, ~0ull), "hipStreamWaitValue64");
    std::atomic<size_t> issued{0};
    std::atomic<bool> finished{false};
    size_t stopped_at = steps;
    // The gate opens once the host has issued nothing for half a second, and a host still not through 30 s later is held for good.
    std::thread opener([&] {
        size_t last = issued.load();
        clock::time_point since = clock::now();
        while (!finished.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            const size_t now = issued.load();
            if (now != last) last = now, since = clock::now();
            else if (clock::now() - since > std::chrono::milliseconds(500)) break;
        }
        stopped_at = last;
        host_store(gate, uint64_t(1));
        const clock::time_point until = clock::now() + std::chrono::seconds(30);
        while (!finished.load() && clock::now() < until) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        if (finished.load()) return;
        std::printf("FAIL: ring: the host stopped after %zu of %zu kernels behind a waiting stream and did not go on within 30 s of the wait's end\nbackend-rocm ring: FAIL\n", last * adds, steps * adds);
        std::fflush(stdout);
        std::_Exit(1);
    });
    for (size_t i = 0; i < steps; ++i) {
        step();
        issued.store(i + 1);
    }
    g->sync();
    finished.store(true);
    opener.join();
    const auto runs = g->take_runs();
    std::printf("  ring: the host stopped %zu kernels ahead of a waiting stream, %zu runs launched over %zu steps\n", stopped_at * adds, runs.first, steps);
    require(runs.first >= steps, "ring: the steps' kernels launch in runs");
    require(stopped_at < steps, "ring: the host stops issuing behind a stream that waits");
    require(stopped_at * adds <= ring * 3 / 4, "ring: the host stops issuing at most three quarters of HIP's packet ring ahead of its device");
    std::vector<float> want(n, 0.0f), got(n);
    for (size_t i = 0; i < (warm + steps) * adds; ++i)
        for (size_t j = 0; j < n; ++j) want[j] += q[j];
    g->read(*ob, 0, got.data(), n * 4);
    require(std::memcmp(got.data(), want.data(), n * 4) == 0, "ring: every kernel issued past the bound ran once, in order");
    (void)f.hipHostFree(gate);
}

int main(int argc, char** argv) {
    // `sixteen` runs groups of up to 16 ranks on one device, which with the backend's own stream need more hardware queues than HIP's default of 4; a real group runs one rank per device and needs none.
    const bool sixteen = argc > 1 && std::string(argv[1]) == "sixteen";
    if (sixteen) set_env("GPU_MAX_HW_QUEUES", "32");
    // `queues` takes eight hardware queues a device, two to each of the four pipes, as a user may set and the rig's runs do, so streams past four share a pipe.
    const bool queues_only = argc > 1 && std::string(argv[1]) == "queues";
    if (queues_only) set_env("GPU_MAX_HW_QUEUES", "8");
    // `step` and `expert-frames` copy beside a waiting pull at HIP's default of four hardware queues, whatever the environment gives.
    if (argc > 1 && (std::string(argv[1]) == "step" || std::string(argv[1]) == "expert-frames")) set_env("GPU_MAX_HW_QUEUES", "4");
    // Both run nothing but the sums of groups.
    if ((sixteen || queues_only) && groups_refused(argv[1])) return 77;
    // Every HIP device the backend opens, in HIP's order; one this build has no kernels for, which the backend refuses by name (GpuBackend), is skipped and named.
    // `timing K` runs the timing checks on HIP device K and opens no other.
    const int only = argc > 2 && std::string(argv[1]) == "timing" ? std::stoi(argv[2]) : -1;
    // The checks sum over groups, so every device is claimed as a tensor group's before the first is opened, and another process on one ends the test.
    std::vector<ClosedDevice> listed;
    std::vector<std::shared_ptr<DeviceClaim>> claims;
    try {
        std::vector<std::string> names;
        for (int i = std::max(only, 0); only < 0 || i == only; ++i) {
            ClosedDevice device = rocm_closed_device(i);
            if (device.file.empty()) break;
            listed.push_back(std::move(device));
            names.push_back("rocm:" + std::to_string(i));
        }
        claims = claim_devices(listed, names, 2);
    } catch (const RocmUnavailable&) {
        // The loop below names what is missing and skips.
    } catch (const std::runtime_error& e) {
        std::cout << "backend-rocm: FAIL, " << e.what() << "\n";
        return 1;
    }
    for (int i = std::max(only, 0);; ++i) {
        try {
            make_rocm_backend(i);
            if (const size_t k = size_t(i - std::max(only, 0)); k < listed.size()) DeviceClaim::mark_opened(listed[k].file);
            used.push_back(i);
            if (only >= 0) break;
        } catch (const RocmUnavailable& e) {
            if (i > 0) break;
            std::cout << "backend-rocm: skipped, " << e.what() << "\n";
            return 77;
        } catch (const std::runtime_error& e) {
            if (std::string(e.what()).find("has no kernels for") == std::string::npos) throw;
            std::cout << "backend-rocm: HIP device " << i << " skipped, " << e.what() << "\n";
        }
    }
    if (used.empty()) {
        std::cout << "backend-rocm: FAIL, this build has kernels for none of the HIP devices\n";
        return 1;
    }
    std::cout << "backend-rocm: on HIP device " << used[0] << " (" << rocm_device(used[0]).caps.device << ") and " << used.size() - 1 << " more\n";
    BackendPtr g = rocm_backend(0);
    // The default path is the baseline, as a load runs it; a check that names a generic kernel turns the generic path on around its calls.
    BackendPtr c = make_cpu_backend();
    c->set_threads(4);
    try {
        if (sixteen) {
            sixteen_ranks();
            late_totals();
            sum_forms();
            std::cout << (failures ? "backend-rocm: FAIL\n" : "backend-rocm: PASS\n");
            return failures ? 1 : 0;
        }
        // `rates` prints the twin types' product times at Flash-Next's shapes, the exact products' times, attention's times and the routed products' times and break-evens, and checks nothing.
        // `rates attention`, `argmax`, `routed`, `tile`, `exact` or `decode` prints one part; `rates delta` (the fused linear-attention step), `rates forms` (form_rates) and `rates beside` (beside_rates) run only when named.
        if (argc > 1 && std::string(argv[1]) == "vsnccl") {
            vsnccl(argc > 2 && std::string(argv[2]) == "10", argc > 3 ? (size_t)std::atoi(argv[3]) : 2, argc > 4 ? (size_t)std::atoi(argv[4]) : 5120);
            return 0;
        }
        // `striped W WIDTH` times the striped sum with its norm against the sum and the norm apart (striped_rates).
        if (argc > 1 && std::string(argv[1]) == "striped") {
            striped_rates(argc > 2 ? (size_t)std::atoi(argv[2]) : 2, argc > 3 ? (size_t)std::atoi(argv[3]) : 5120);
            return 0;
        }
        if (argc > 1 && std::string(argv[1]) == "rates") {
            const std::string part = argc > 2 ? argv[2] : "";
            if (part.empty()) rates(*g);
            if (part.empty() || part == "attention") attention_rates(*g);
            if (part.empty() || part == "argmax") argmax_rates(*g);
            if (part.empty() || part == "routed") routed_rates(*g);
            if (part.empty() || part == "tile") routed_tile_rates(*g);
            if (part.empty() || part == "exact") exact_rates(*g);
            if (part.empty() || part == "decode") decode_rates(*g);
            if (part == "delta") delta_rates(*g);
            if (part == "forms") form_rates();
            if (part == "moe") moe_rates(*g);
            // `rates beside FORM` forces every lane's sum to FORM (one-shot, chain, shares or wrap).
            if (part == "beside") {
                const std::string name = argc > 3 ? argv[3] : "";
                GpuSumForm form = GpuSumForm::one_shot;
                bool found = name.empty();
                for (GpuSumForm f : {GpuSumForm::one_shot, GpuSumForm::chain, GpuSumForm::shares, GpuSumForm::wrap})
                    if (name == sum_form_name(f)) form = f, found = true;
                require(found, "rates beside: no lane form " + name);
                beside_rates(name.empty() ? nullptr : &form);
            }
            return 0;
        }
        // `handoffs` runs only the device-side crossings over every visible device, and the busy times across them.
        if (argc > 1 && std::string(argv[1]) == "handoffs") {
            handoffs();
            busy_times();
            std::cout << (failures ? "backend-rocm handoffs: FAIL\n" : "backend-rocm handoffs: PASS\n");
            return failures ? 1 : 0;
        }
        // `collective` runs only the tensor group's collective checks over every visible device.
#if !defined(_WIN32)
        // `graph_waits` runs only the check that no thread polls while graphs run.
        if (argc > 1 && std::string(argv[1]) == "graph_waits") {
            graph_waits(*rocm_backend(0));
            std::cout << (failures ? "backend-rocm graph_waits: FAIL\n" : "backend-rocm graph_waits: PASS\n");
            return failures ? 1 : 0;
        }
#endif
        // `plain_copies` runs only the check of copies from plain host memory.
        if (argc > 1 && std::string(argv[1]) == "plain_copies") {
            plain_copies(*g);
            std::cout << (failures ? "backend-rocm plain_copies: FAIL\n" : "backend-rocm plain_copies: PASS\n");
            return failures ? 1 : 0;
        }
        // `host_copies` runs only the copies between host and device memory behind queued work.
        if (argc > 1 && std::string(argv[1]) == "host_copies") {
            host_copies(*rocm_backend(0));
            std::cout << (failures ? "backend-rocm host_copies: FAIL\n" : "backend-rocm host_copies: PASS\n");
            return failures ? 1 : 0;
        }
        // `hc_entry` runs only llmx_hc_entry's and llmx_hc_join_q8's checks, on one device and on a pair where two are visible.
        if (argc > 1 && std::string(argv[1]) == "hc_grids") {
            hc_grids();
            std::cout << (failures ? "backend-rocm hc_grids: FAIL\n" : "backend-rocm hc_grids: PASS\n");
            return failures ? 1 : 0;
        }
        if (argc > 1 && std::string(argv[1]) == "hc_entry") {
            hc_entry();
            hc_join_q8();
            std::cout << (failures ? "backend-rocm hc_entry: FAIL\n" : "backend-rocm hc_entry: PASS\n");
            return failures ? 1 : 0;
        }
        // `timing` runs only the checks of a backend timing its ops.
        if (argc > 1 && std::string(argv[1]) == "timing") {
            routed_checks().timed_first_launch(*rocm_backend(0, true), *g);
            twin_checks::kernel_times(*rocm_backend(0, true), *g, gpu_take_launches, require);
            twin_checks::host_stall(*rocm_backend(0, true), gpu_profile, gpu_delay_launches, require);
            twin_checks::gated_drop(*rocm_backend(0, true), *g, gpu_delay_launches, require);
            std::cout << (failures ? "backend-rocm timing: FAIL\n" : "backend-rocm timing: PASS\n");
            return failures ? 1 : 0;
        }
        // `ring` runs only the check of launches past HIP's packet ring.
        if (argc > 1 && std::string(argv[1]) == "ring") {
            ring_room();
            std::cout << (failures ? "backend-rocm ring: FAIL\n" : "backend-rocm ring: PASS\n");
            return failures ? 1 : 0;
        }
        if (queues_only) {
            queues();
            streams_check();
            std::cout << (failures ? "backend-rocm queues: FAIL\n" : "backend-rocm queues: PASS\n");
            return failures ? 1 : 0;
        }
        // `held_sums` runs only the checks of sums held under graph runs, on a pair and on three devices where they are visible.
        if (argc > 1 && std::string(argv[1]) == "held_sums") {
            held_sums();
            std::cout << (failures ? "backend-rocm held_sums: FAIL\n" : "backend-rocm held_sums: PASS\n");
            return failures ? 1 : 0;
        }
        // `timed_sums` runs only the checks of sums on timing backends.
        if (argc > 1 && std::string(argv[1]) == "timed_sums") {
            real_copy = hip().hipMemcpyAsync;
            timed_sums();
            std::cout << (failures ? "backend-rocm timed_sums: FAIL\n" : "backend-rocm timed_sums: PASS\n");
            return failures ? 1 : 0;
        }
        // `stream_trial` runs only the check of a backend that tries streams for its copies beside a sum, which needs HSA_ENABLE_SDMA=0.
        if (argc > 1 && std::string(argv[1]) == "stream_trial") {
            stream_trial_free();
            stream_trial();
            std::cout << (failures ? "backend-rocm stream_trial: FAIL\n" : "backend-rocm stream_trial: PASS\n");
            return failures ? 1 : 0;
        }
        // `held_push` runs only the walking held builds' checks: one member's walk alone, then sums on three devices or more.
        if (argc > 1 && std::string(argv[1]) == "held_push") {
            real_launch = hip().hipModuleLaunchKernel;
            real_copy = hip().hipMemcpyAsync;
            walk_sends_rows();
            held_push();
            std::cout << (failures ? "backend-rocm held_push: FAIL\n" : "backend-rocm held_push: PASS\n");
            return failures ? 1 : 0;
        }
        if (argc > 1 && std::string(argv[1]) == "collective") {
            records_behind_sums();
            collective();
            held_sums();
            held_push();
            timed_sums();
            walk_sends_rows();
            wide_whole_sum_retry();
            sentinel_sums();
            {
                std::vector<BackendPtr> d = rocm_devices(kMaxTensorWidth);
                for (size_t W = 2; W <= d.size(); ++W) twin_checks::conv_sums(raw(d, W), gpu_take_launches, require);
            }
            striped_sums();
            striped_readers();
            std::cout << (failures ? "backend-rocm collective: FAIL\n" : "backend-rocm collective: PASS\n");
            return failures ? 1 : 0;
        }
        // `qwen35` runs only the qwen35 layers' ops against the CPU and the device's bit-for-bit rules for them (qwen35_checks.hpp).
        if (argc > 1 && std::string(argv[1]) == "qwen35") {
            qwen35(*g);
            std::cout << (failures ? "backend-rocm qwen35: FAIL\n" : "backend-rocm qwen35: PASS\n");
            return failures ? 1 : 0;
        }
        // `nemochonk` runs only the nemochonk layers' ops against the CPU (nemochonk_checks.hpp).
        if (argc > 1 && std::string(argv[1]) == "nemochonk") {
            planar_experts(*g);
            short_norms(*g);
            stream_rows(*g);
            nemochonk(*g);
            std::cout << (failures ? "backend-rocm nemochonk: FAIL\n" : "backend-rocm nemochonk: PASS\n");
            return failures ? 1 : 0;
        }
        // `vision` runs only the vision encoder's ops against the CPU (vision_checks.hpp).
        if (argc > 1 && std::string(argv[1]) == "vision") {
            vision_ops(*g);
            std::cout << (failures ? "backend-rocm vision: FAIL\n" : "backend-rocm vision: PASS\n");
            return failures ? 1 : 0;
        }
        // `inkling2` runs only Inkling-2-Mini's ops against the CPU and their own bits alone, beside others and sliced (inkling2_checks.hpp).
        if (argc > 1 && std::string(argv[1]) == "inkling2") {
            inkling2(*g);
            rel_lanes_order(*g, 1023);
            rel_lanes_order(*g, 8200);
            normed_product_launches(*g);
            conv_store_launches(*g);
            step_conv_store(*g);
            step_walk_glu(*g);
            dense_walk_glu(*g);
            held_gate_mix_twin(*g);
            query_mix_norm_planes(*g);
            normed_gate_mix_steps(*g);
            conv_ring_paths(*g);
            std::cout << (failures ? "backend-rocm inkling2: FAIL\n" : "backend-rocm inkling2: PASS\n");
            return failures ? 1 : 0;
        }
        // `deepseek4` runs only DeepSeek-V4.1's ops against the CPU.
        if (argc > 1 && std::string(argv[1]) == "deepseek4") {
            deepseek4(*g);
            ds4::sparse_tile_pair(*g, gpu_caps, gpu_take_launches, require);
            ds4::router(*g, gpu_caps, gpu_take_launches, require);
            std::cout << (failures ? "backend-rocm deepseek4: FAIL\n" : "backend-rocm deepseek4: PASS\n");
            return failures ? 1 : 0;
        }
        // `moe` runs only the routed experts' checks, the focused test of their kernels.
        if (argc > 1 && std::string(argv[1]) == "moe") {
            routed_checks().routing(*g, *c);
            routed_checks().routing_keys(*g, true);
            routed_checks().experts(*g, *c);
            routed_checks().experts_grouped(*g);
            routed_checks().experts_tile(*g, *c);
            routed_checks().experts_quads(*g);
            routed_checks().routed_builds_witness(*g);
            routed_checks().experts_add(*g);
            walk_rows_bits(*g);
            walk_half8_combine_bits(*g);
            routed_checks().combine4(*g);
            moe_checks::list_lengths(*g, gpu_take_launches, require);
            step_walk_glu(*g);
            dense_walk_glu(*g);
            std::cout << (failures ? "backend-rocm moe: FAIL\n" : "backend-rocm moe: PASS\n");
            return failures ? 1 : 0;
        }
        // `host_frees` runs only the check that nothing is allocated beside a host free.
        if (argc > 1 && std::string(argv[1]) == "host_frees") {
            host_frees_alone(*g);
            std::cout << (failures ? "backend-rocm host_frees: FAIL\n" : "backend-rocm host_frees: PASS\n");
            return failures ? 1 : 0;
        }
        // `pair` checks the one-column pair launch and the wide Q8_0 row groups.
        if (argc > 1 && std::string(argv[1]) == "pair") {
            pair_rows_bits(*g);
            wide_q8_rows_bits(*g);
            std::cout << (failures ? "backend-rocm pair: FAIL\n" : "backend-rocm pair: PASS\n");
            return failures ? 1 : 0;
        }
        // `expert-frames [STEPS]` runs only a cached step from the host's tier, with STEPS steps, of two waves each, on a warm tier.
        if (argc > 1 && std::string(argv[1]) == "expert-frames") {
            expert_frames(*g, argc > 2 ? std::atoi(argv[2]) : 20);
#if !defined(_WIN32)
            if (rocm_devices(2).size() == 2) expert_frames(*rocm_backend(1), 2, g.get());
#endif
            std::cout << (failures ? "backend-rocm expert-frames: FAIL\n" : "backend-rocm expert-frames: PASS\n");
            return failures ? 1 : 0;
        }
        // `land` runs only the checks of copies beside the device's work.
        if (argc > 1 && std::string(argv[1]) == "land") {
            if (!g->lands()) std::cout << "  land: this backend lands no copies, so none was checked\n";
            land_copies(*g);
            land_copies(*g, true);
            land_beside_copy(*g);
            pull_from_stage(*g);
            copies_behind(*g);
            landed_reads(*g);
            streams_check();
            std::cout << (failures ? "backend-rocm land: FAIL\n" : "backend-rocm land: PASS\n");
            return failures ? 1 : 0;
        }
        // `guess` runs only the check of the guess kernel.
        if (argc > 1 && std::string(argv[1]) == "guess") {
            expert_guess_ids(*g);
            expert_guess_resident(*g);
            std::cout << (failures ? "backend-rocm guess: FAIL\n" : "backend-rocm guess: PASS\n");
            return failures ? 1 : 0;
        }
        // `step` runs only the fused moe_step's bit checks against the base's ops.
        if (argc > 1 && std::string(argv[1]) == "step") {
            moe_step_bits(*g);
            expert_look_checks(*g);
            expert_guess_ids(*g);
            expert_pool_steps(*g);
            reply_need(*g);
            end_net(*g);
            moe::check_pool_fault(*g, [](uint32_t, size_t nin, size_t rows, uint32_t seed) { return q8_matrix(nin, rows, seed); }, require, "backend-rocm");
            expert_frames(*g);
            expert_wave_twins(*g);
            moe_route_bf16(*g);
            moe_rows_bits(*g);
            moe_grouped_q8_bits(*g);
            std::cout << (failures ? "backend-rocm step: FAIL\n" : "backend-rocm step: PASS\n");
            return failures ? 1 : 0;
        }
        // `scratch [FILE [DEVICE]]` runs only the check that a fitted model's passes grow no device memory past what its fit priced, on FILE too when given.
        // `order [rocm:K]` runs only write_order, on HIP device K or device 0.
        if (argc > 1 && std::string(argv[1]) == "order") {
            BackendPtr own = argc > 2 ? make_rocm_backend(std::stoi(std::string(argv[2]).substr(5))) : nullptr;
            write_order(own ? *own : *g);
            std::cout << (failures ? "backend-rocm order: FAIL\n" : "backend-rocm order: PASS\n");
            return failures ? 1 : 0;
        }
        if (argc > 1 && std::string(argv[1]) == "scratch") {
            scratch_reserved(argc > 2 ? argv[2] : "", argc > 3 ? std::atoi(argv[3]) : used[0]);
            std::cout << (failures ? "backend-rocm scratch: FAIL\n" : "backend-rocm scratch: PASS\n");
            return failures ? 1 : 0;
        }
        // `split_turns` runs only the checks of split products in turns, on one device and on a pair where two are visible.
        if (argc > 1 && std::string(argv[1]) == "split_turns") {
            split_turns_same(used[0]);
            split_turns_group();
            std::cout << (failures ? "backend-rocm split_turns: FAIL\n" : "backend-rocm split_turns: PASS\n");
            return failures ? 1 : 0;
        }
        // `tiles` runs only the prompt attention tile's checks.
        if (argc > 1 && std::string(argv[1]) == "tiles") {
            sparse_dense_route(*g);
            sparse_dense_mixed(*g);
            halves_tiles(*g);
            attention_tiles::check_long(*g, gpu_take_launches, require, true, tile256_halves(*g)); attention_tiles::check_full(*g, gpu_take_launches, require);
            matrix_tiles(*g);
            tile_twin(*g);
            std::cout << (failures ? "backend-rocm tiles: FAIL\n" : "backend-rocm tiles: PASS\n");
            return failures ? 1 : 0;
        }
        // `dspine` runs only a DSpine drafter's ops, windowed attention and the four of its block.
        if (argc > 1 && std::string(argv[1]) == "dspine") {
            dspine_checks::window(*g, *c, gpu_take_launches, require);
            dspine_checks::window_noncausal(*g, *c, gpu_take_launches, require);
            dspine_checks::ops(*g, *c, require, {1, 4, 1}); dspine_checks::dflash2_ops(*g, *c, require, 0, 1);
            std::cout << (failures ? "backend-rocm dspine: FAIL\n" : "backend-rocm dspine: PASS\n");
            return failures ? 1 : 0;
        }
        // `attention` runs only the attention checks, the focused test of its kernels.
        if (argc > 1 && std::string(argv[1]) == "attention") {
            attention(*g, *c);
            classes(*g);
            attention_twins(*g, Dtype::f16);
            attention_twins(*g, Dtype::int8);
            gated_attention_bits(*g, Dtype::f16);
            gated_attention_bits(*g, Dtype::int8);
            gated_attention_layers(*g, *c);
            gated_run_repeats(*g, 0, 6), gated_run_repeats(*g, 2000, 3), gated_run_repeats(*g, 2100, 2);
            attention_chunks(*g);
            sparse_dense_route(*g);
            sparse_dense_mixed(*g);
            fused_norm_rope_kv_aux(*g);
            twin_checks::gated_sparse_attention_bits(*g, gpu_take_launches, require);
            halves_tiles(*g);
            attention_tiles::check_long(*g, gpu_take_launches, require, true, tile256_halves(*g)); attention_tiles::check_full(*g, gpu_take_launches, require);
            matrix_tiles(*g);
            tile_twin(*g);
            dspine_checks::window(*g, *c, gpu_take_launches, require);
            dspine_checks::window_noncausal(*g, *c, gpu_take_launches, require);
            vec_bits(*g);
            ds4::sparse_grouped(*g, gpu_caps, gpu_profile, gpu_take_launches, require);
            ds4::sparse_phased(*g, gpu_caps, gpu_profile, gpu_take_launches, require);
            std::cout << (failures ? "backend-rocm attention: FAIL\n" : "backend-rocm attention: PASS\n");
            return failures ? 1 : 0;
        }
        // `twins` runs only the producers' twins and the kept twin's rules, the hyper-connection mix's one launch against its chain and the fused moe_step against the base's.
        if (argc > 1 && std::string(argv[1]) == "twins") {
            for (Dtype dt : {Dtype::f16, Dtype::int8}) {
                twin_checks::producer_twins(*g, rocm_device(used[0]).caps, dt, gpu_take_launches, require);
                attention_tiles::vec_twin(*g, dt, gpu_take_launches, require);
                twin_checks::stream_twins(*g, dt, gpu_take_launches, require);
            }
            hyper_mix_bits(*g);
            if (rocm_devices(2).size() == 2) hyper_mix_bits(*rocm_backend(1), g.get());
            hc_step_bits(*g);
            hc_join_bits(*g);
            barrier_arming();
            barrier_deadline();
            hc_fallback();
            hc_grids();
            moe_step_bits(*g);
            expert_look_checks(*g);
            expert_guess_ids(*g);
            expert_pool_steps(*g);
            reply_need(*g);
            end_net(*g);
            moe::check_pool_fault(*g, [](uint32_t, size_t nin, size_t rows, uint32_t seed) { return q8_matrix(nin, rows, seed); }, require, "backend-rocm");
            expert_frames(*g);
            expert_wave_twins(*g);
            moe_rows_bits(*g);
            moe_grouped_q8_bits(*g);
            std::cout << (failures ? "backend-rocm twins: FAIL\n" : "backend-rocm twins: PASS\n");
            return failures ? 1 : 0;
        }
        // `delta` runs only the fused linear-attention step against the base's calls.
        if (argc > 1 && std::string(argv[1]) == "delta") {
            twin_checks::delta_step_bits(*g, rocm_device(used[0]).caps, gpu_take_launches, require);
            std::cout << (failures ? "backend-rocm delta: FAIL\n" : "backend-rocm delta: PASS\n");
            return failures ? 1 : 0;
        }
        // `ends [TYPE [KERNEL]]` runs only weight_ends, on the weight type of that number and the products that launch that kernel when given.
        if (argc > 1 && std::string(argv[1]) == "ends") {
            weight_ends(*g, argc > 2 ? std::atoi(argv[2]) : -1, argc > 3 ? argv[3] : "");
            std::cout << (failures ? "backend-rocm ends: FAIL\n" : "backend-rocm ends: PASS\n");
            return failures ? 1 : 0;
        }
        // `types` runs only the weight types' check, the focused test of their kernels.
        if (argc > 1 && std::string(argv[1]) == "repack") {
            small_drops_counted(*g);
            q4k_repack_in_place(*g);
            q4k_repack_fused(*g);
            q4k_repack_streamed(*g);
            std::cout << (failures ? "backend-rocm repack: FAIL\n" : "backend-rocm repack: PASS\n");
            return failures ? 1 : 0;
        }
        if (argc > 1 && std::string(argv[1]) == "mat") {
            mat_tile(*g);
            routed_mat_tile(*g);
            std::cout << (failures ? "backend-rocm mat: FAIL\n" : "backend-rocm mat: PASS\n");
            return failures ? 1 : 0;
        }
        if (argc > 1 && std::string(argv[1]) == "set") {
            set_tile(*g);
            short_q8_down(*g);
            routed_q8_without_set();
            paired_q8_experts(*g);
            skew_q8_down(*g);
            mixed_expert_layouts(*g);
            std::cout << (failures ? "backend-rocm set: FAIL\n" : "backend-rocm set: PASS\n");
            return failures ? 1 : 0;
        }
        // `plan` runs only the kernel plan's twins, each exact row against the generic path.
        if (argc > 1 && std::string(argv[1]) == "plan") {
            plan_twin_rows(*g);
            std::cout << (failures ? "backend-rocm plan: FAIL\n" : "backend-rocm plan: PASS\n");
            return failures ? 1 : 0;
        }
        if (argc > 1 && std::string(argv[1]) == "types") {
            types(*g, *c);
            weight_ends(*g);
            q4k_tile8(*g);
            q4k_tile8_wide(*g);
            q4k_repack_in_place(*g);
            q4k_repack_fused(*g);
            q4k_repack_streamed(*g);
            exact_rows(*g);
            staged_rows_bits(*g);
            f32_group_bits(*g);
            grouped_bf16_1row_bits(*g);
            tile_checks(*g);
            twin_types(*g, *c);
            biased_edges(*g);
            bits(*g).q8_decode_bits(*g);
            bits(*g).q8_columns_bits(*g);
            prompt_crossover(*g);
            bits(*g).mxfp4_decode_bits(*g);
            nvfp4_scales(*g, *c);
            twin_checks::fp8_grids(*g, *c, gpu_profile(*g), false, gpu_take_launches, require);
            std::cout << (failures ? "backend-rocm types: FAIL\n" : "backend-rocm types: PASS\n");
            return failures ? 1 : 0;
        }
        buffers(*g);
        host_frees_alone(*g);
        host_views(*g);
#if defined(__linux__)
        stopped_queues(*g);
#endif
        refusals(*g);
        land_copies(*g);
        pull_from_stage(*g);
        copies_behind(*g);
        landed_reads(*g);
        streams_check();
        ops(*g, *c);
        types(*g, *c);
        weight_ends(*g);
        exact_rows(*g);
        staged_rows_bits(*g);
        plan_twin_rows(*g);
        f32_group_bits(*g);
        grouped_bf16_1row_bits(*g);
        normed_product_launches(*g);
        route_head_launches(*g);
        q4k_tile8(*g);
        q4k_tile8_wide(*g);
        small_drops_counted(*g);
        q4k_repack_in_place(*g);
        q4k_repack_fused(*g);
        conv_store_launches(*g);
        step_conv_store(*g);
        step_walk_glu(*g);
        norm_row64_choice(*g);
        norm_row64(*g);
        held_gate_mix_twin(*g);
        query_mix_norm_planes(*g);
        normed_gate_mix_steps(*g);
        conv_ring_paths(*g);
        tile_checks(*g);
        twin_types(*g, *c);
        biased_edges(*g);
        set_tile(*g);
        mat_tile(*g);
        routed_mat_tile(*g);
        short_q8_down(*g);
        routed_q8_without_set();
        paired_q8_experts(*g);
        skew_q8_down(*g);
        mixed_expert_layouts(*g);
        bits(*g).q8_decode_bits(*g);
        bits(*g).q8_columns_bits(*g);
        prompt_crossover(*g);
        bits(*g).mxfp4_decode_bits(*g);
        nvfp4_scales(*g, *c);
        twin_checks::fp8_grids(*g, *c, gpu_profile(*g), false, gpu_take_launches, require);
        attention(*g, *c);
        classes(*g);
        twin_checks::twin_products(*g, rocm_device(used[0]).caps, Dtype::f16, gpu_take_launches, require);
        twin_checks::producer_twins(*g, rocm_device(used[0]).caps, Dtype::f16, gpu_take_launches, require);
        attention_tiles::vec_twin(*g, Dtype::f16, gpu_take_launches, require);
        held_twins(*g, Dtype::f16);
        held_twins(*g, Dtype::int8);
        twin_checks::stream_twins(*g, Dtype::f16, gpu_take_launches, require);
        twin_checks::twin_products(*g, rocm_device(used[0]).caps, Dtype::int8, gpu_take_launches, require);
        twin_checks::producer_twins(*g, rocm_device(used[0]).caps, Dtype::int8, gpu_take_launches, require);
        attention_tiles::vec_twin(*g, Dtype::int8, gpu_take_launches, require);
        twin_checks::stream_twins(*g, Dtype::int8, gpu_take_launches, require);
        hyper_mix_bits(*g);
        if (rocm_devices(2).size() == 2) hyper_mix_bits(*rocm_backend(1), g.get());
        hc_step_bits(*g);
        hc_join_bits(*g);
        barrier_arming();
        barrier_deadline();
        hc_fallback();
        hc_grids();
        moe_step_bits(*g);
        expert_look_checks(*g);
        expert_pool_steps(*g);
        expert_frames(*g);
#if !defined(_WIN32)
        if (rocm_devices(2).size() == 2) expert_frames(*rocm_backend(1), 2, g.get());
#endif
        expert_wave_twins(*g);
        expert_guess_ids(*g);
        moe_route_bf16(*g);
        twin_checks::delta_step_bits(*g, rocm_device(used[0]).caps, gpu_take_launches, require);
        moe_rows_bits(*g);
            moe_grouped_q8_bits(*g);
        walk_rows_bits(*g);
        walk_half8_combine_bits(*g);
        routed_checks().combine4(*g);
        moe_checks::list_lengths(*g, gpu_take_launches, require);
        pair_rows_bits(*g);
        wide_q8_rows_bits(*g);
        values_apart_from_keys(*g);
        fused_norm_rope_kv(*g);
        fused_norm_rope_kv_aux(*g);
        twin_checks::gated_sparse_attention_bits(*g, gpu_take_launches, require);
        attention_twins(*g, Dtype::f16);
        attention_twins(*g, Dtype::int8);
        gated_attention_bits(*g, Dtype::f16);
        gated_attention_bits(*g, Dtype::int8);
        gated_attention_layers(*g, *c);
        host_output(*g);
        host_copies(*g);
        plain_copies(*g);
#if !defined(_WIN32)
        graph_waits(*g);
#endif
        attention_chunks(*g);
        sparse_dense_route(*g);
        sparse_dense_mixed(*g);
        halves_tiles(*g);
        attention_tiles::check_long(*g, gpu_take_launches, require, true, tile256_halves(*g)); attention_tiles::check_full(*g, gpu_take_launches, require);
        matrix_tiles(*g);
        tile_twin(*g);
        dspine_checks::window(*g, *c, gpu_take_launches, require);
        dspine_checks::window_noncausal(*g, *c, gpu_take_launches, require);
        dspine_checks::ops(*g, *c, require, {1, 4, 1}); dspine_checks::dflash2_ops(*g, *c, require, 0, 1);
        vec_bits(*g);
        ds4::sparse_grouped(*g, gpu_caps, gpu_profile, gpu_take_launches, require);
        ds4::sparse_phased(*g, gpu_caps, gpu_profile, gpu_take_launches, require);
        pass_args(*g);
        routed_checks().timed_first_launch(*rocm_backend(0, true), *g);
        twin_checks::kernel_times(*rocm_backend(0, true), *g, gpu_take_launches, require);
        twin_checks::host_stall(*rocm_backend(0, true), gpu_profile, gpu_delay_launches, require);
        twin_checks::gated_drop(*rocm_backend(0, true), *g, gpu_delay_launches, require);
        run_repeats(*g);
        gated_run_repeats(*g, 0, 6), gated_run_repeats(*g, 2000, 3), gated_run_repeats(*g, 2100, 2);
        records();
        failure();
        records_behind_sums();
        group_refusal();
        collective();
        held_sums();
        timed_sums();
        held_push();
        walk_sends_rows();
        wide_whole_sum_retry();
        split_turns_same(used[0]);
        split_turns_group();
        hc_entry();
        hc_join_q8();
        sentinel_sums();
        handoffs();
        busy_times();
        qwen35(*g);
        std::cout << "backend-rocm: " << op_refusals::check(*g, {"rocm: "}) << " bad calls refused\n";
        planar_experts(*g);
        short_norms(*g);
        stream_rows(*g);
        nemochonk(*g);
        vision_ops(*g);
        inkling2(*g);
        rel_lanes_order(*g, 1023);
        rel_lanes_order(*g, 8200);
        deepseek4(*g);
        ds4::sparse_tile_pair(*g, gpu_caps, gpu_take_launches, require);
        ds4::router(*g, gpu_caps, gpu_take_launches, require);
        routed_checks().routing(*g, *c);
        routed_checks().routing_keys(*g, true);
        routed_checks().experts(*g, *c);
        routed_checks().experts_add(*g);
        routed_checks().experts_quads(*g);
        routed_checks().routed_builds_witness(*g);
    } catch (const std::exception& e) {
        std::cout << "FAIL threw: " << e.what() << "\n";
        ++failures;
    }
    std::cout << (failures ? "backend-rocm: FAIL\n" : "backend-rocm: PASS\n");
    return failures ? 1 : 0;
}
