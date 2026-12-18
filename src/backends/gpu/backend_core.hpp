#pragma once
// The GPU backend's host core (docs/src/backends-gpu.md), a class template over a vendor's Api: one stream a device, every op an asynchronous launch on it, a ticket an event recorded on the stream.
// The host never waits inside a pass: it waits only where a caller asks for a ticket, a read, or a ring of host memory it reuses; each vendor's translation unit instantiates it once (rocm/rocm_backend.cpp, cuda/cuda_backend.cpp).
#include "backends/backend.hpp"
#include "backends/device_profile.hpp"
#include "backends/expert_ring.hpp"
#include "backends/gpu/gpu_backend.hpp"
#include "backends/kernel_plan.hpp"
#include "backends/gpu/kernels/shapes.h"
#include "backends/kv_storage.hpp"
#include "core/job_threads.hpp"
#include "core/nap.hpp"
#include "core/notes.hpp"
#include "format/weight_scales.hpp"
#include "quant/model_formats.hpp"
#include "quant/types.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <iterator>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <vector>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace backend {
namespace {

constexpr unsigned kThreads = 256;         // the kernels' block size (kernels/f32.gpu)
constexpr size_t kGridY = 65535;          // a launch's grid height: HIP refuses a gridDimY over 65536 and CUDA one over 65535
constexpr unsigned kGridTimeoutMs = 30000;  // how long a grid barrier waits before it opens and fails the backend (kernels/port.h, grid_check), the sums' timeout
constexpr size_t kSparsePhasedFill = 2;   // blocks a compute unit a phased sparse launch keeps before more heads share a block, twice that for 8 (docs/DEVICE-TUNING.md)
constexpr size_t kBlockTokens = 64;        // tokens a KV block holds
// kernels/f32.gpu, attention_tile: its 256-wide HALVES tile reads its 8 tokens from one block.
static_assert(kBlockTokens % 8 == 0, "a prompt tile reads one KV block");
constexpr size_t kRawIndexRows = 16, kRawIndexThreads = 256;   // llmx_raw_index_scores' rows a block and its threads (kernels/f32.gpu)
constexpr size_t kIndexTileRows = 16, kIndexTilePositions = 32, kIndexTileThreads = 128, kIndexTileFixed = 16 * 32 * 4;   // llmx_indexer_scores_tile's tile and its static shared bytes (kernels/f32.gpu)
constexpr size_t kIndexIntRows = 32, kIndexIntPositions = 128, kIndexIntDim = 128;   // llmx_indexer_scores_int's tile and the one dim it reads (kernels/f32.gpu)
constexpr size_t kSparseWideRows = 8, kSparseTileWide = 128;   // the rows from which the sparse tile pair runs, and its tile width (kernels/f32.gpu, kSparseTileWide)
constexpr size_t kSparseTileHeads32 = 32, kSparseTileWide32 = 256;   // the heads up to which the pair's 32-head build runs, and its tile width (kernels/f32.gpu, kSparseTileWide32)
// The few-row sparse pair's tile width and its heads a block, 16 at most and 2 at least: 2 heads of 16 lanes keep a block a wave of the narrowest devices (kernels/f32.gpu, LLMX_SPARSE_FEW).
constexpr size_t kSparseFewWide = 16, kSparseFewMost = 16, kSparseFewLeast = 2;
constexpr size_t kSparseFewTwoPerUnit = 3;   // one-column blocks a compute unit from which the few-row values kernel takes two columns a lane (sparse_few_two)
constexpr size_t kEvents = 1024;           // tickets in flight before a submission waits for the oldest
constexpr size_t kRingSlots = 4;           // a host ring's slots, each reused once the submission that last read it retires
constexpr size_t kArgBytes = size_t(1) << 20, kStageBytes = size_t(16) << 20;
constexpr size_t kHostSlotBytes = size_t(32) << 20;   // a host ring slot, which moved 20% more than 16 MiB on an MI50 (docs/src/backends-gpu.md, Plain host memory)
constexpr size_t kGroupSignalBytes = 12288;  // a group member's signal block before its staging (kernels/f32.gpu, GroupSignal)

// The host's side of a word of registered host memory a kernel sets: an acquire load, an acquire-release exchange and a release store; MSVC's interlocked calls are full barriers, at least as strong.
#if defined(_MSC_VER)
inline unsigned host_load(unsigned* p) { return unsigned(_InterlockedCompareExchange(reinterpret_cast<volatile long*>(p), 0, 0)); }
inline uint64_t host_load(uint64_t* p) { return uint64_t(_InterlockedCompareExchange64(reinterpret_cast<volatile long long*>(p), 0, 0)); }
inline unsigned host_exchange(unsigned* p, unsigned v) { return unsigned(_InterlockedExchange(reinterpret_cast<volatile long*>(p), long(v))); }
inline void host_store(unsigned* p, unsigned v) { (void)_InterlockedExchange(reinterpret_cast<volatile long*>(p), long(v)); }
inline void host_store(uint64_t* p, uint64_t v) { (void)_InterlockedExchange64(reinterpret_cast<volatile long long*>(p), (long long)v); }
#else
inline unsigned host_load(unsigned* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
inline uint64_t host_load(uint64_t* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
inline unsigned host_exchange(unsigned* p, unsigned v) { return __atomic_exchange_n(p, v, __ATOMIC_ACQ_REL); }
inline void host_store(unsigned* p, unsigned v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }
inline void host_store(uint64_t* p, uint64_t v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }
#endif

// What a tensor group's first member keeps of the group's probes: the fast transports whose probes passed, why the others failed, and each fast sum's transport and form by its size, timed up to `timed` floats.
struct GroupPath {
    std::vector<GroupTransport> transports;   // peer writes before host writes; none for the conservative path
    std::string why;
    bool copies = false;   // host writes also time copies, whose own probe passed
    size_t timed = 0;
    std::map<size_t, GpuSumPick> forms;   // from each timed size up, the pick that won there; below the least, the one-shot of that pick's transport
};

// A transport as one bit of a set of them.
inline unsigned transport_bit(GroupTransport t) { return 1u << (unsigned)t; }

template <class Api> class GpuBackend;
template <class Api> class GpuCollective;
template <class Api> class GpuHandoff;

// A kernel's arguments by value, packed at their natural alignments as the kernel's argument segment lays them out, so a launch can be held and issued later.
// The base of a call struct holding no device pointers; any other struct argument holds some, and its kernel takes the seen slots (kernels/port.h, LLMX_SEEN).
struct NoPointers {};
template <class T>
constexpr bool holds_pointers = std::is_class_v<T> && !std::is_base_of_v<NoPointers, T>;

struct Args {
    static constexpr size_t kBytes = 1024;
    alignas(16) uint8_t bytes[kBytes];
    size_t size = 0;
    bool named = false;   // a struct argument holds device pointers, so the kernel takes the seen slots (kernels/port.h, LLMX_SEEN)
    template <class... A>
    explicit Args(const A&... a) { (put(a), ...); }
    template <class T>
    void put(const T& v) {
        static_assert(std::is_trivially_copyable_v<T>, "a kernel argument is copied by its bytes");
        named = named || holds_pointers<T>;
        const size_t at = (size + alignof(T) - 1) / alignof(T) * alignof(T);
        if (at + sizeof(T) > kBytes) throw std::logic_error("gpu: kernel arguments past their buffer");
        // The gap an alignment leaves is zeroed, since a run's key is its kernels' argument bytes (Runs) and stale bytes there made one run read as new.
        std::memset(bytes + size, 0, at - size);
        size = at;
        std::memcpy(bytes + size, &v, sizeof(T));
        size += sizeof(T);
    }
};

// Keeps timing flushes with a closed gate apart from runtime calls that wait on a stream or on every stream of a device, process wide.
// Such a call can hold a runtime lock while it waits behind the gate, and the flushing thread would then block on that lock before it opens the gate (docs/src/backends-gpu.md).
class GateFence {
public:
    void gate_enter() {
        std::unique_lock<std::mutex> lock(m_);
        wake_.wait(lock, [&] { return !waiting_ && !syncing_; });
        ++gated_;
    }
    void gate_leave() {
        std::lock_guard<std::mutex> lock(m_);
        if (!--gated_) wake_.notify_all();
    }
    void sync_enter() {
        std::unique_lock<std::mutex> lock(m_);
        ++waiting_;
        wake_.wait(lock, [&] { return !gated_; });
        --waiting_;
        ++syncing_;
    }
    void sync_leave() {
        std::lock_guard<std::mutex> lock(m_);
        if (!--syncing_) wake_.notify_all();
    }
private:
    std::mutex m_;
    std::condition_variable wake_;
    size_t gated_ = 0, waiting_ = 0, syncing_ = 0;   // flushes inside their gate, and waiting calls queued and running
};
inline GateFence& gate_fence() {
    static GateFence f;
    return f;
}
// Keeps a group's flush of a held sum apart from frees, process wide (docs/src/backends-gpu.md, Held sums).
// A free waits for every stream of its device under a runtime lock, which the next member's launch takes.
inline GateFence& sum_fence() {
    static GateFence f;
    return f;
}
// Held around a runtime call that may wait on a stream: a synchronise, a free, an unregister or a teardown; all but a synchronise also wait out a group's flush of a held sum (sum_fence).
struct Fenced {
    explicit Fenced(bool frees = true) : frees_(frees) {
        if (frees_) sum_fence().sync_enter();
        gate_fence().sync_enter();
    }
    ~Fenced() {
        gate_fence().sync_leave();
        if (frees_) sum_fence().sync_leave();
    }
    Fenced(const Fenced&) = delete;
    Fenced& operator=(const Fenced&) = delete;
    const bool frees_;
};

// What a grave holds: device memory, pinned host memory, or a graph exec of a kernel run (runs).
enum class Grave : uint8_t { device, host, run };

// A free that fails has nothing left to act on.
template <class Api>
void free_memory(void* p, Grave g) {
    const Fenced fenced;
    if (g == Grave::run) {
        if constexpr (Api::kRunGraphs) (void)Api::run_destroy(p);
        return;
    }
    (void)(g == Grave::host ? Api::host_free(p) : Api::free(p));
}
template <class Api>
void sync_stream(typename Api::Stream s) {
    const Fenced fenced(false);
    (void)Api::stream_sync(s);
}

// Host memory wrap_host registered with HIP, which registers an address once for every device and drops it at one unregister however often it was registered: each view counts, and the last one dropped unregisters it.
// HIP keys a registration by address, so one that outlived the caller's memory would be taken for the next memory mapped there, its pages long gone.
struct Registrations {
    std::mutex m;
    std::map<void*, std::pair<size_t, size_t>> held;   // bytes and views of each address
};
Registrations& registrations() {
    static Registrations r;
    return r;
}

// Registers `bytes` at `memory` or counts one more view of a registration of the same span; false where HIP refuses it or another span holds the address.
template <class Api>
bool register_host(void* memory, size_t bytes) {
    Registrations& r = registrations();
    std::lock_guard<std::mutex> lock(r.m);
    const auto it = r.held.find(memory);
    if (it != r.held.end()) {
        if (it->second.first != bytes) return false;
        ++it->second.second;
        return true;
    }
    if (Api::host_register(memory, bytes) != Api::kSuccess) return false;
    r.held[memory] = {bytes, 1};
    return true;
}

template <class Api>
void unregister_host(void* memory) {
    Registrations& r = registrations();
    std::lock_guard<std::mutex> lock(r.m);
    const auto it = r.held.find(memory);
    if (it == r.held.end() || --it->second.second) return;
    const Fenced fenced;
    (void)Api::host_unregister(memory);
    r.held.erase(it);
}

// The spans of memory one device's kernels may reach, which a launch names as its kernel's trailing pointers where the runtime orders work only by top-level pointer arguments (docs/src/backends-gpu.md, Seen allocations).
struct Allocations {
    std::mutex m;
    std::vector<std::pair<uintptr_t, uintptr_t>> spans;   // [base, end) by base, a span once per view of it
    uintptr_t lo = ~uintptr_t(0), hi = 0;                 // every span lies within [lo, hi)
    void add(const void* p, size_t bytes) {
        if (!p || !bytes) return;
        const uintptr_t b = (uintptr_t)p;
        std::lock_guard<std::mutex> lock(m);
        spans.insert(std::upper_bound(spans.begin(), spans.end(), std::make_pair(b, ~uintptr_t(0))), {b, b + bytes});
        lo = std::min(lo, b), hi = std::max(hi, b + bytes);
    }
    void drop(const void* p) {
        const uintptr_t b = (uintptr_t)p;
        std::lock_guard<std::mutex> lock(m);
        const auto it = std::lower_bound(spans.begin(), spans.end(), std::make_pair(b, uintptr_t(0)));
        if (it == spans.end() || it->first != b) return;
        spans.erase(it);
    }
    // The base of a span holding address a, or 0; spans of views may overlap, so every span from the first whose end passes a is looked at.
    uintptr_t base_of(uintptr_t a) const {
        if (a < lo || a >= hi) return 0;
        auto it = std::upper_bound(spans.begin(), spans.end(), std::make_pair(a, ~uintptr_t(0)));
        while (it != spans.begin())
            if ((--it)->second > a) return it->first;
        return 0;
    }
    // The distinct span bases the 8-byte words of a call's argument bytes fall in, into out[0, most), the rest null.
    void name(const uint8_t* bytes, size_t size, void** out, size_t most) {
        size_t n = 0;
        const auto put = [&](uintptr_t b) {
            if (!b || std::find(out, out + n, (void*)b) != out + n) return;
            if (n == most) throw std::logic_error("gpu: a kernel's arguments name more allocations than its seen slots");
            out[n++] = (void*)b;
        };
        std::lock_guard<std::mutex> lock(m);
        for (size_t at = 0; at + 8 <= size; at += 8) {
            uint64_t w;
            std::memcpy(&w, bytes + at, 8);
            put(base_of((uintptr_t)w));
        }
        std::fill(out + n, out + most, nullptr);
    }
};

// Memory of dropped buffers, freed once the work recorded before the drop is done, since hipFree does not wait for a launch or copy still queued that names it.
// The backend's own thread frees it: hipFree waits for every stream of the device, so a recording or waiting thread that freed would stop feeding its device until all the work queued after the drop had run (docs/src/backends-gpu.md).
template <class Api>
struct Graves {
    struct Drop {
        Ticket ticket;
        void* ptr;
        Grave kind;
        size_t bytes;
    };
    std::mutex m;
    std::condition_variable wake;
    std::vector<Drop> held;                                         // the ticket that covers the drop, the memory and its tracked device bytes
    size_t freeing = 0;                                             // graves the thread has taken and not yet freed
    size_t live_device = 0, peak_device = 0;                        // live and peak non-side-copy device bytes, so repacks preserve dropped pass-arena headroom
    const TicketLedger* tickets = nullptr;                          // null once the backend has drained its stream, when a drop frees at once
    typename Api::Stream stream = nullptr;                                   // the backend's stream, null once it is drained
    typename Api::Stream beside = nullptr;                                   // its beside stream once made, whose copies a drop also waits for
    std::function<void()> flush;                                    // issues the backend's held stream operations, before a drop waits for its stream
    std::function<void(Ticket)> await;                              // waits for a recorded ticket's work, without waiting for what was issued after it
    std::function<void()> watch;                                    // reads whether another process shares the device, at most once a second
    bool stop = false;                                              // set as the backend goes, which frees what is left and ends the thread
    std::thread thread;
    Allocations seen;                                               // the device's live spans, kept where Api::seen_args

    // The thread: a grave whose covering ticket is recorded has its work done once that ticket's event is; a stream synchronise would also wait for a held sum's part issued after it (docs/src/backends-gpu.md, Held sums).
    void run(int device) {
        (void)Api::set_device(device);
        std::unique_lock<std::mutex> lock(m);
        auto watched = std::chrono::steady_clock::now() + std::chrono::seconds(1);
        for (;;) {
            if (watch && std::chrono::steady_clock::now() >= watched) {
                const std::function<void()> look = watch;
                lock.unlock();
                look();
                lock.lock();
                watched = std::chrono::steady_clock::now() + std::chrono::seconds(1);
            }
            const Ticket last = tickets ? tickets->last() : ~Ticket(0);
            std::vector<Drop> ready;
            Ticket upto = 0;
            const auto kept = std::remove_if(held.begin(), held.end(), [&](const Drop& g) {
                if (g.ticket > last) return false;
                ready.push_back(g);
                upto = std::max(upto, g.ticket);
                return true;
            });
            held.erase(kept, held.end());
            if (ready.empty()) {
                if (stop) return;
                if (watch) wake.wait_until(lock, watched);
                else wake.wait(lock);
                continue;
            }
            freeing = ready.size();
            const std::function<void(Ticket)> w = stream ? await : nullptr;
            const typename Api::Stream b = beside;
            lock.unlock();
            if (w) {
                const Fenced fenced(false);
                w(upto);
            }
            if (b) sync_stream<Api>(b);
            size_t freed = 0;
            for (const Drop& r : ready) {
                free_memory<Api>(r.ptr, r.kind);
                freed += r.bytes;
            }
            lock.lock();
            live_device = live_device > freed ? live_device - freed : 0;
            freeing = 0;
            wake.notify_all();
        }
    }
    // A ticket was recorded: the graves it covers are ready for the thread.
    void recorded() {
        std::lock_guard<std::mutex> lock(m);
        if (!held.empty()) wake.notify_all();
    }
    // Waits until every grave whose ticket is recorded is freed, and says whether there was any.
    bool settle() {
        std::unique_lock<std::mutex> lock(m);
        const Ticket last = tickets ? tickets->last() : ~Ticket(0);
        auto pending = [&] { return freeing || std::any_of(held.begin(), held.end(), [&](const Drop& g) { return g.ticket <= last; }); };
        if (!pending()) return false;
        wake.notify_all();
        wake.wait(lock, [&] { return !pending(); });
        return true;
    }
    // Whether a drop waits for a ticket not yet recorded.
    bool unrecorded() {
        std::lock_guard<std::mutex> lock(m);
        const Ticket last = tickets ? tickets->last() : ~Ticket(0);
        return std::any_of(held.begin(), held.end(), [&](const Drop& g) { return g.ticket > last; });
    }
    size_t peak_drop() {
        std::lock_guard<std::mutex> lock(m);
        return peak_device > live_device ? peak_device - live_device : 0;
    }
};

// A device allocation refused for want of memory: a bad_alloc, as the fit's recut and the passes' retries catch it, carrying the runtime's reason.
class DeviceOutOfMemory final : public std::bad_alloc {
    std::string what_;
public:
    explicit DeviceOutOfMemory(std::string what) : what_(std::move(what)) {}
    const char* what() const noexcept override { return what_.c_str(); }
};

// Device memory from hipMalloc, pinned host memory the device reads in place (Memory::host_visible, coherent for Memory::host_coherent), or the caller's host memory registered with HIP (wrap_host).
// Dropped, HIP's memory goes to the backend's graves, while the caller's is unregistered at once, once the stream's copies naming it retire, since the caller may free it as soon as the view is gone (Backend::wrap_host).
template <class Api>
class GpuBuffer final : public Buffer {
    static void taken(typename Api::Error e, const char* what) {
        if (e != Api::kOutOfMemory) return Api::check(e, what);
        try {
            Api::check(e, what);
        } catch (const std::runtime_error& r) {
            throw DeviceOutOfMemory(r.what());
        }
    }
public:
    GpuBuffer(size_t bytes, bool host, std::shared_ptr<Graves<Api>> graves, bool coherent = false, size_t tracked = 0)
        : size_(bytes), host_(host), graves_(std::move(graves)) {
        if (!bytes) return;
        // Whole words: the prompt tile reads a Q8_0 quarter as aligned words, the last of which may run past a buffer's final block.
        const size_t words = (bytes + 3) & ~size_t(3);
        taken(host ? Api::host_malloc(&p_, words, coherent) : Api::malloc(&p_, words), host ? "host_malloc" : "malloc");
        device_ = p_;
        if (host) Api::check(Api::host_device_pointer(&device_, p_), "host_device_pointer");
        if constexpr (Api::seen_args) graves_->seen.add(device_, words);
        if (!host && tracked) {
            std::lock_guard<std::mutex> lock(graves_->m);
            tracked_ = tracked;
            graves_->live_device = size_add(graves_->live_device, tracked_);
            graves_->peak_device = std::max(graves_->peak_device, graves_->live_device);
        }
    }
    // A view of memory register_host holds a count of.
    GpuBuffer(void* memory, size_t bytes, void* device, std::shared_ptr<Graves<Api>> graves)
        : p_(memory), device_(device), size_(bytes), host_(true), registered_(true), graves_(std::move(graves)) {
        if constexpr (Api::seen_args) graves_->seen.add(device_, bytes);
    }
    // Plain process memory (Memory::host), zero from calloc, so a large block faults on a ring thread rather than the caller; a drop with copies queued frees it after them.
    explicit GpuBuffer(size_t bytes) : size_(bytes), host_(true) {
        if (!bytes) return;
        uint8_t* p = static_cast<uint8_t*>(std::calloc(bytes, 1));
        if (!p) throw std::runtime_error(Api::prefix + "out of host memory for " + std::to_string(bytes) + " plain bytes");
        plain_.reset(p, [](uint8_t* q) { std::free(q); });
    }
    ~GpuBuffer() override {
        if (!p_) return;
        if constexpr (Api::seen_args) graves_->seen.drop(device_);
        if (registered_) {
            {
                std::lock_guard<std::mutex> lock(graves_->m);
                if (graves_->stream) {
                    graves_->flush();
                    sync_stream<Api>(graves_->stream);
                }
            }
            unregister_host<Api>(p_);
            return;
        }
        {
            std::lock_guard<std::mutex> lock(graves_->m);
            if (graves_->tickets) {
                graves_->held.push_back({graves_->tickets->last() + 1, p_, host_ ? Grave::host : Grave::device, tracked_});
                return;
            }
        }
        free_memory<Api>(p_, host_ ? Grave::host : Grave::device);
        if (tracked_) {
            std::lock_guard<std::mutex> lock(graves_->m);
            graves_->live_device = graves_->live_device > tracked_ ? graves_->live_device - tracked_ : 0;
        }
    }
    GpuBuffer(const GpuBuffer<Api>&) = delete;
    GpuBuffer<Api>& operator=(const GpuBuffer<Api>&) = delete;
    size_t size() const override { return size_; }
    const void* host_ptr() const override { return plain_ ? plain_.get() : host_ ? p_ : nullptr; }
    void* data() const { return plain_ ? plain_.get() : p_; }
    // Where a kernel reaches the memory, which for host memory HIP may map at another address; plain memory no device reaches.
    void* device_ptr() const {
        if (plain_) throw std::logic_error(Api::prefix + "plain host memory has no device address");
        return device_;
    }
    bool plain() const { return size_ && !p_ && host_; }
    const std::shared_ptr<uint8_t>& plain_memory() const { return plain_; }
    // The record layout a load repacked this buffer's one matrix into in place (docs/src/backends-gpu.md, Q4_K repack), 0 for the file's rows, and the matrix's shape.
    uint8_t layout = 0;
    size_t layout_rows = 0, layout_nin = 0;
    // The BF16 copy a load keeps beside this F32 matrix's rows (kCopyBF16), the host-coherent flag its pack sets on a value with low bits and the pack's ticket.
    // half_exact is what the flag read once that ticket was done: 0 not read yet, 1 every value exact, 2 not, when the copy is dropped (exact_half).
    BufferPtr half, half_flag, q8_tile;
    uint64_t half_ticket = 0;
    uint8_t half_exact = 0;
    // Takes another buffer's memory for this one's, so a repack swaps its records in and the dropped buffer frees the file's rows behind the pack.
    void swap_memory(GpuBuffer<Api>& o) {
        std::swap(p_, o.p_);
        std::swap(device_, o.device_);
        std::swap(size_, o.size_);
        std::swap(tracked_, o.tracked_);
    }
    // A write into a repacked matrix would mix the file's rows into its records.
    void check_write() const {
        if (layout || half || q8_tile) throw std::logic_error(Api::prefix + "a write into a repacked matrix");
    }
    // A weight's storage (alloc_weight) counts the byte ranges written into it until its rows are whole, so a repack marked before a streamed upload waits for them.
    // `pending` is the layout such a mark packs and `pending_rule` the rule id of the repack row that chose it.
    bool tracks = false;
    uint8_t pending = 0;
    gpu_plan::RuleId pending_rule = 0;
    std::vector<std::pair<size_t, size_t>> filled;
    // Merges [off, off + n) into the written ranges, and stops counting once they cover the buffer.
    void note_write(size_t off, size_t n) {
        if (!tracks || !n) return;
        size_t lo = off, hi = off + n, i = 0;
        while (i < filled.size() && filled[i].second < lo) ++i;
        size_t j = i;
        for (; j < filled.size() && filled[j].first <= hi; ++j) lo = std::min(lo, filled[j].first), hi = std::max(hi, filled[j].second);
        filled.erase(filled.begin() + i, filled.begin() + j);
        filled.insert(filled.begin() + i, {lo, hi});
        if (filled.size() == 1 && !filled[0].first && filled[0].second >= size_) tracks = false, filled = {};
    }
private:
    void* p_ = nullptr;
    void* device_ = nullptr;
    size_t size_, tracked_ = 0;
    bool host_, registered_ = false;
    std::shared_ptr<Graves<Api>> graves_;
    std::shared_ptr<uint8_t> plain_;
};

constexpr size_t kHostCopyThreads = 2;   // the threads that copy one host ring slot's bytes, its leader and helpers (docs/src/backends-gpu.md, Plain host memory)
constexpr size_t kHostSplitBytes = size_t(1) << 20;   // a job's bytes below which its leader copies them alone

// One use of a host ring slot, as the host copies it: pieces between the slot and plain buffers, or a write's bytes into one, or a copy between two.
struct HostJob {
    enum Kind : uint8_t { to_plain, from_plain, write, plain_copy } kind = to_plain;
    size_t slot = 0;
    uint64_t use = 0, seq = 0;   // the slot's use, counted from 1, and the job's place in the ring's queue
    uint64_t after = 0;   // the job of the ring `first` that this one waits for (wait_device)
    struct Piece {
        std::shared_ptr<uint8_t> plain;
        size_t plain_off, at, n;   // at: the offset in the slot, or in a write's bytes
    };
    std::vector<Piece> pieces;
    std::vector<uint8_t> bytes;   // a write's bytes
    std::shared_ptr<uint8_t> from;   // a plain copy's source
    size_t from_off = 0;
};

// The pinned ring through which a device moves plain host memory (Memory::host): kRingSlots slots of kHostSlotBytes and two words a slot, made once, and the threads that copy between slots and plain buffers in queue order.
// Slot k's use n: the device waits free[k] >= n - 1 before filling the slot and writes ready[k] = n after, then the host copies it out and stores free[k] = n; towards the device the roles swap (docs/src/backends-gpu.md, Plain host memory).
template <class Api>
class HostRing {
public:
    explicit HostRing(const std::shared_ptr<Graves<Api>>& graves) {
        for (auto& s : slots_) s = std::make_shared<GpuBuffer<Api>>(kHostSlotBytes, true, graves);
        words_ = std::make_shared<GpuBuffer<Api>>(2 * kRingSlots * sizeof(uint64_t), true, graves, true);
        for (size_t i = 0; i < 2 * kRingSlots; ++i) host_store(word(i), uint64_t{0});
        leader_ = std::thread([this] { lead(); });
    }
    ~HostRing() { stop(); }
    HostRing(const HostRing&) = delete;
    HostRing& operator=(const HostRing&) = delete;

    uint8_t* slot(size_t k) const { return static_cast<uint8_t*>(slots_[k]->data()); }
    // The words as the device's wait and write name them.
    uint64_t* free_word(size_t k) const { return static_cast<uint64_t*>(words_->device_ptr()) + k; }
    uint64_t* ready_word(size_t k) const { return static_cast<uint64_t*>(words_->device_ptr()) + kRingSlots + k; }
    uint64_t push(HostJob job) {
        uint64_t seq;
        {
            std::lock_guard<std::mutex> lk(m_);
            if (broken_) throw std::runtime_error(Api::prefix + "the host ring stopped after a device failure");
            seq = job.seq = ++pushed_;
            job.after = after;
            queue_.push_back(std::move(job));
        }
        wake_.notify_one();
        return seq;
    }
    void check() const {
        if (halted_.load(std::memory_order_acquire)) throw std::runtime_error(Api::prefix + "the host ring stopped after a device failure");
    }
    bool done(uint64_t seq) const noexcept { return completed_.load(std::memory_order_acquire) >= seq; }
    // Whether w is one of the words as the device names them, and which: slot k's ready word, or its free word.
    bool slot_of(const void* w, size_t& k, bool& ready) const {
        const uintptr_t base = reinterpret_cast<uintptr_t>(words_->device_ptr()), p = reinterpret_cast<uintptr_t>(w);
        if (p < base || p >= base + 2 * kRingSlots * sizeof(uint64_t)) return false;
        const size_t i = (p - base) / sizeof(uint64_t);
        k = i % kRingSlots;
        ready = i >= kRingSlots;
        return true;
    }
    void wait(uint64_t seq) noexcept {
        if (done(seq)) return;
        std::unique_lock<std::mutex> lk(m_);
        finished_.wait(lk, [&] { return completed_.load(std::memory_order_acquire) >= seq; });
    }
    void drain() noexcept {
        uint64_t last;
        {
            std::lock_guard<std::mutex> lk(m_);
            last = pushed_;
        }
        wait(last);
    }
    // After a device failure the queued jobs only store their words, so the streams and every wait return, and new copies throw.
    void abandon() noexcept {
        {
            std::lock_guard<std::mutex> lk(m_);
            broken_ = true;
        }
        halted_.store(true, std::memory_order_release);
    }
    // Jobs whose words are already met still copy, so a stop after the streams drained loses nothing.
    void stop() noexcept {
        {
            std::lock_guard<std::mutex> lk(m_);
            if (stop_) return;
            stop_ = true;
        }
        halted_.store(true, std::memory_order_release);
        wake_.notify_all();
        if (leader_.joinable()) leader_.join();
    }

    // The recording thread's state: the slot being filled and its job, the next slot and each slot's uses.
    bool open = false;
    size_t used = 0, next = 0;
    HostJob job;
    std::array<uint64_t, kRingSlots> uses{};
    uint64_t last = 0;   // the last job queued, which the stream's next ticket covers
    HostRing* first = nullptr;   // the beside stream's ring, whose job `after` the main stream's next jobs wait for
    uint64_t after = 0;

private:
    uint64_t* word(size_t i) const { return static_cast<uint64_t*>(words_->data()) + i; }
    // Polls a word the device writes: a short spin, then sleeps of up to 100 us, since a busy host holds several devices' rings.
    bool await(uint64_t* w, uint64_t v) const {
        for (unsigned spin = 0;; ++spin) {
            if (host_load(w) >= v) return true;
            if (halted_.load(std::memory_order_acquire)) return false;
            if (spin < 64) std::this_thread::yield();
            else core::nap(std::chrono::microseconds(std::min(100u, 1u << std::min(spin - 64, 7u))));
        }
    }
    // A word the host stores never goes back, also where an abandoned job stores it out of turn.
    static void raise_to(uint64_t* w, uint64_t v) {
        if (host_load(w) < v) host_store(w, v);
    }
    void lead() {
        std::unique_lock<std::mutex> lk(m_);
        for (;;) {
            wake_.wait(lk, [&] { return stop_ || !queue_.empty(); });
            if (queue_.empty()) return;
            HostJob j = std::move(queue_.front());
            queue_.pop_front();
            lk.unlock();
            if (j.after) first->wait(j.after);
            run(j);
            const uint64_t seq = j.seq;
            j = {};
            lk.lock();
            completed_.store(seq, std::memory_order_release);
            finished_.notify_all();
        }
    }
    void run(const HostJob& j) {
        if (j.kind == HostJob::to_plain) {
            if (await(word(kRingSlots + j.slot), j.use)) copy(j);
            raise_to(word(j.slot), j.use);
        } else if (j.kind == HostJob::from_plain) {
            if (await(word(j.slot), j.use - 1)) copy(j);
            raise_to(word(kRingSlots + j.slot), j.use);
        } else if (halted_.load(std::memory_order_acquire) && broken_) {
            return;
        } else if (j.kind == HostJob::write) {
            copy(j);
        } else {
            const HostJob::Piece& p = j.pieces[0];
            std::memmove(p.plain.get() + p.plain_off, j.from.get() + j.from_off, p.n);
        }
    }
    // The job's bytes in kHostCopyThreads equal ranges, which the leader and its helpers take as they come free.
    void copy(const HostJob& j) {
        size_t total = 0;
        for (const HostJob::Piece& p : j.pieces) total += p.n;
        if (kHostCopyThreads == 1 || total < kHostSplitBytes) return copy_range(j, 0, total);
        helpers_.run(kHostCopyThreads, [&](size_t i) { copy_range(j, total * i / kHostCopyThreads, total * (i + 1) / kHostCopyThreads); });
    }
    // Bytes [lo, hi) of the job's pieces laid end to end.
    void copy_range(const HostJob& j, size_t lo, size_t hi) const {
        size_t at = 0;
        for (const HostJob::Piece& p : j.pieces) {
            const size_t a = std::max(lo, at), b = std::min(hi, at + p.n);
            if (a < b) {
                uint8_t* plain = p.plain.get() + p.plain_off + (a - at);
                const size_t s = p.at + (a - at);
                if (j.kind == HostJob::to_plain) std::memcpy(plain, slot(j.slot) + s, b - a);
                else if (j.kind == HostJob::from_plain) std::memcpy(slot(j.slot) + s, plain, b - a);
                else std::memcpy(plain, j.bytes.data() + s, b - a);
            }
            at += p.n;
            if (at >= hi) return;
        }
    }

    std::array<std::shared_ptr<GpuBuffer<Api>>, kRingSlots> slots_;
    std::shared_ptr<GpuBuffer<Api>> words_;   // free[kRingSlots], then ready[kRingSlots]
    core::JobThreads helpers_{kHostCopyThreads - 1};   // made before the leader starts and stopped after it joins
    std::thread leader_;
    std::mutex m_;
    std::condition_variable wake_, finished_;
    std::deque<HostJob> queue_;
    uint64_t pushed_ = 0;
    std::atomic<uint64_t> completed_{0};
    bool stop_ = false;
    std::atomic<bool> broken_{false}, halted_{false};
};

template <class Api>
const GpuBuffer<Api>& as_gpu(const Buffer& b) {
    const auto* r = dynamic_cast<const GpuBuffer<Api>*>(&b);
    if (!r) throw std::runtime_error(Api::prefix + "a buffer of another backend");
    return *r;
}

// KV blocks on the device, kept and grown by BlockKVStorage; an old buffer a growth copied from is dropped, its memory kept until the copies retire (Graves).
template <class Api>
class GpuKVStorage final : public BlockKVStorage {
public:
    GpuKVStorage(GpuBackend<Api>& owner, const std::vector<KVShape>& shapes, size_t max_tokens, KVType kt, KVType vt,
                  const std::vector<size_t>& auxiliary_widths, const std::vector<AuxiliaryPool>& auxiliary_pools);
private:
    void retire(const BufferPtr& old) override;
};

template <class Api>
class GpuBackend final : public Backend {
public:
    // With `timing` (make_backend's diagnostics), flush times each kernel, copy and fill for kernel_times.
    GpuBackend(int index, bool timing) : dev_(Api::device(index)), timing_(timing) {
        graves_->tickets = &tickets_;
        Api::check(Api::set_device(index), "set_device");
        Api::check(Api::stream_create(&stream_), "stream_create");
        graves_->stream = stream_;
        graves_->flush = [this]() noexcept { flush_quiet(); };
        graves_->await = [this](Ticket t) noexcept { wait(t); };
        Api::check(Api::host_malloc((void**)&fault_, 2 * sizeof(unsigned) + 2 * sizeof(uint64_t), true), "host_malloc");
        fault_[0] = fault_[1] = 0;
        timeouts_ = reinterpret_cast<uint64_t*>(fault_ + 2);
        timeouts_[0] = timeouts_[1] = 0;
        for (auto* set : {&events_, &starts_})
            for (auto& e : *set) Api::check(Api::event_create(&e, true), "event_create");
        // A device whose architecture the build left out finds no code object in the modules.
        const typename Api::Error loaded = Api::module_load(&module_, Api::f32_module);
        if (Api::no_binary(loaded))
            throw std::runtime_error(Api::prefix + "this build has no kernels for " + dev_.arch + ": rebuild with it in " + Api::arch_option + " (docs/BUILD.md)");
        Api::check(loaded, "module_load");
        Api::check(Api::module_load(&int16_module_, Api::int16_module), "module_load");
        // The dot module loads only where the build compiled it for this device: that is the capability flag, read from the code object rather than from the device's name.
        dev_.caps.integer_dot = Api::module_load(&dot_module_, Api::int16_dot_module) == Api::kSuccess;
        if (!dev_.caps.integer_dot) dot_module_ = nullptr;
        // The 256-wide tile's assembly loads on gfx906 without xnack alone; every other device runs its twin, llmx_attention_tile256_h.
        if (Api::module_load(&tile_module_, Api::tile_module) != Api::kSuccess) tile_module_ = nullptr;
        // The gfx906 kernel set, which runs by default where it loads (--kernels generic keeps to the generic kernels), loads on gfx906 without xnack alone.
        if (Api::module_load(&set_module_, Api::set_module) != Api::kSuccess) set_module_ = nullptr;
        grid_guards();
        dev_.profile = profile_for(dev_.caps);
        // The two-column four-row block-int16 kernel also takes the dot module for its byte planes. The other narrow rows keep the plain module.
        for (size_t k = 0; k < kKernels; ++k) {
            const bool plain = k == kRows16x1 || k == kRows16x2 || k == kRows8x1 || k == kRows8x2 || k == kRows8x2r4 || k == kTileReduce ||
                               k == kRouted16 || k == kRouted8 || k == kRows16x1Conv || k == kRows8x1Conv;
            const typename Api::Module m = k < kRows16x1 ? module_ : !plain && dot_module_ ? dot_module_ : int16_module_;
            // The fused moe_step's products are in the dot module alone; without it every step runs the base's ops.
            if ((k == kRows16x1Walk1 || k == kRows16x1Single) && !dot_module_) continue;
            if (k >= kMoeStepUpQ4K && k <= kMoeStepDownQ6K16C4 && !dot_module_) continue;
            // The integer index tile is built for the targets with the 8-bit dot alone (GPU_DOT4 in kernels/port.h): under HIP the dot module marks them, and the API says where every target has it.
            if (k == kIndexerScoresInt && !dev_.caps.integer_dot && !Api::dot4_everywhere) continue;
            if (k >= kTallQ4K8 && k <= kSquareQ6K8 && !Api::int8_tensor_tiles) continue;
            if (k == kAttentionTile256Gfx906 && !tile_module_) continue;
            if (k >= kRoutedQ8Short && k <= kRoutedQ8Pair && (!set_module_ || !dot_module_)) continue;
            if (k == kRows16x16r4 && dev_.caps.subgroup_size != 64) continue;
            if ((k == kQ4KTile8Gfx906 || k == kQ4KTTile8Gfx906 || k == kQ8Tile8Gfx906) && !set_module_) continue;
            const typename Api::Error found = Api::module_function(&kernels_[k], k == kAttentionTile256Gfx906 ? tile_module_ : k == kQ4KTile8Gfx906 || k == kQ4KTTile8Gfx906 || k == kQ8Tile8Gfx906 ? set_module_ : m, kKernelNames[k]);
            // BF16's tensor-core tiles and columns are in the modules of targets that have the instructions alone (GPU_FLOAT_MMA in kernels/port.h): CUDA from sm_80, never HIP.
            // The shared gated row, the one-row delta step, the staged rows, the f16 cache's prompt tiles and the Q4_K repacks are in the wave64 code objects alone (kernels/f32.gpu, llmx_attention_tile_h).
            if (found != Api::kSuccess && ((k >= kBF16Tile && k <= kTwinBF16) || k == kColsF8 || k == kColsF8Many || k == kAttentionTileHalves || k == kAttentionTile256Halves || k == kAttentionGatedShared256 || k == kDeltaStepRow || k == kDeltaStepRowOcc2 || k == kRowsStagedF32 || k == kRowsStagedBF16 || k == kMoeStepDown1Q4K || k == kMoeStepDown1Q6K || k == kMoeStepDownQ8P16 || k == kMoeStepUpQ8N || k == kMoeStepRouteG || k == kMoeStepRouteGBF16 || k == kMoeCombine4Shared || k == kMoeStepUpQ8G || k == kMoeStepUpQ8G2 || k == kMoeStepDownQ8G || k == kRoutedQ8Short || k == kRowsQ4KTile8 || k == kPackQ4KTile8 || k == kTileQ4KT8 || k == kTileQ4K16Mat || k == kRoutedTileQ4K16Mat || k == kRowsQ4KT8x2 || k == kRowsQ4KT8x4 || k == kRowsQ4KT8x8 || k == kRowsQ4KT8x16 || k == kRowsQ4KT8x1)) {
                kernels_[k] = {};
                continue;
            }
            if (found != Api::kSuccess) Api::check(found, (std::string("module_function ") + kKernelNames[k]).c_str());
        }
        plan_rows();
        // Before the backend's own device memory: the runtime packs small allocations into a block, and one the pass block left part free hides them from the reading (docs/src/backends-gpu.md, Memory).
        probe_memory();
        for (size_t s = 0; s < kRingSlots; ++s) {
            args_.slots[s] = std::make_shared<GpuBuffer<Api>>(kArgBytes, true, graves_);
            stage_.slots[s] = std::make_shared<GpuBuffer<Api>>(kStageBytes, true, graves_);
        }
        host_ring_ = std::make_unique<HostRing<Api>>(graves_);
        beside_ring_ = std::make_unique<HostRing<Api>>(graves_);
        host_ring_->first = beside_ring_.get();
        if (timing_) {
            gate_ = std::make_shared<GpuBuffer<Api>>(sizeof(uint64_t), true, graves_, true);
            host_store(static_cast<uint64_t*>(as_gpu<Api>(*gate_).data()), uint64_t{0});
        }
        pass_.buffer = std::make_shared<GpuBuffer<Api>>(kArgBytes, false, graves_);
        // Unknown sharing keeps the deadline armed for good; a device that says is read again once a second (docs/src/backends-gpu.md, Grid barrier deadline).
        const int shared = Api::shared(dev_);
        share_ = shared != 0;
        if (share_) arm(true, shared > 0), Api::check(Api::stream_sync(stream_), "stream_sync");
        if (shared >= 0)
            graves_->watch = [this]() noexcept {
                int was = share_.load(std::memory_order_relaxed);
                if (!(was & kShareInjected)) share_.compare_exchange_strong(was, Api::shared(dev_) != 0, std::memory_order_relaxed);
            };
        graves_->thread = std::thread([g = graves_.get(), index] { g->run(index); });
    }
    ~GpuBackend() override {
        try { flush(); } catch (const std::exception&) {}
        (void)Api::set_device(dev_.index);
        sync_stream<Api>(stream_);
        if (host_stream_) sync_stream<Api>(host_stream_);
        for (auto s : {beside_stream_, copy_stream_})
            if (s) sync_stream<Api>(s), (void)Api::stream_destroy(s);
        // The streams may wait on words the ring's threads store, so it stops only once they drained.
        // The main ring's jobs may wait on the beside ring's, which drains first.
        if (beside_ring_) beside_ring_->stop();
        if (host_ring_) host_ring_->stop();
        ring_.reset();
        {
            std::lock_guard<std::mutex> lock(graves_->m);
            graves_->tickets = nullptr;
            graves_->stream = nullptr;
            graves_->beside = nullptr;
            graves_->flush = nullptr;
            graves_->await = nullptr;
            graves_->watch = nullptr;
            graves_->stop = true;
            graves_->wake.notify_all();
        }
        if (graves_->thread.joinable()) graves_->thread.join();
        parts_ = {};
        sparse_ = {};
        moe_out_ = {};
        step_twin_ = {};
        moe_tab_ = {};
        moe_group_ = {};
        hc_scratch_ = {};
        twin_ = {};
        staged_ = {};
        partials_ = {};
        scores_ = {};
        topk_work_ = {};
        select_state_ = {};
        argmax_parts_ = {};
        args_ = {};
        stage_ = {};
        host_ring_.reset();
        beside_ring_.reset();
        pass_ = {};
        uploads_ = {};
        const Fenced fenced;
        if constexpr (Api::kRunGraphs) {
            for (const Run& r : runs_) (void)Api::run_destroy(r.exec);
            for (void* x : retired_runs_) (void)Api::run_destroy(x);
        }
        if (module_) (void)Api::module_unload(module_);
        if (int16_module_) (void)Api::module_unload(int16_module_);
        if (dot_module_) (void)Api::module_unload(dot_module_);
        if (tile_module_) (void)Api::module_unload(tile_module_);
        if (set_module_) (void)Api::module_unload(set_module_);
        for (auto e : events_) if (e) (void)Api::event_destroy(e);
        for (auto e : starts_) if (e) (void)Api::event_destroy(e);
        for (auto e : marks_) if (e) (void)Api::event_destroy(e);
        for (auto e : timed_events_) (void)Api::event_destroy(e);
        if (host_stream_) (void)Api::stream_destroy(host_stream_);
        if (fork_) (void)Api::event_destroy(fork_);
        if (stream_) (void)Api::stream_destroy(stream_);
        if (fault_) free_memory<Api>(fault_, Grave::host);
    }

    // The device and its driver, not the index or PCI address: cards of one device and driver give the same bits, so a history continues on whichever of them holds its member.
    // --numerics relaxed sums in another order, so its histories are its own.
    std::string identity() const override { return Api::name + std::string(" ") + dev_.caps.device + "; " + dev_.caps.driver + (relaxed_ ? "; relaxed numerics" : ""); }
    size_t prompt_rows(size_t width, size_t stages) const override {
        if (stages > 1 && dev_.profile.prompt_rows_staged) return dev_.profile.prompt_rows_staged;
        return width >= 4 && dev_.profile.prompt_rows_wide ? dev_.profile.prompt_rows_wide : dev_.profile.prompt_rows;
    }
    // A split of several stages cuts its own slices (SlicePeriods), so only a single stage names a wider pass.
    size_t prompt_rows_most(size_t, size_t stages) const override { return stages > 1 ? 0 : dev_.profile.prompt_rows_most; }
    // The card as the device list names it, for messages.
    std::string ordinal() const { return Api::name + std::string(":") + std::to_string(dev_.index); }
    std::string pci_root() const override { return dev_.pci_root; }
    void set_threads(int) override {}
    int threads_available() const override { return 0; }
    // The recorded graves are freed first, so a reading after sync() counts dropped memory as free.
    std::optional<size_t> memory_available() const override {
        graves_->settle();
        size_t free = 0, total = 0;
        if (Api::set_device(dev_.index) != Api::kSuccess || Api::mem_info(&free, &total) != Api::kSuccess) return std::nullopt;
        return free;
    }
    // Each buffer as hipMalloc takes it (alloc_bytes), so a weight's fit counts its pages, a matrix a load repacks at its layout's bytes (repack_matrix).
    size_t resident_bytes(uint32_t type, size_t nin, size_t rows, size_t bytes, bool repack) const override {
        const uint8_t id = repack ? layout_of(repack_layout(type, nin, rows)) : 0;
        if (id == kCopyBF16) return size_add(alloc_bytes(bytes), alloc_bytes(size_mul(size_mul(nin, rows), 2)));
        if (id == kCopyQ8T) return size_add(alloc_bytes(bytes), alloc_bytes(bytes));
        return id ? alloc_bytes(layout_bytes(id, nin, rows)) : allocation_bytes(bytes);
    }
    // The record layouts a repack writes, by the id a buffer records: bytes a row's 256-value superblock, the rows its records group and the name errors give; 0 is the file's Q4_K rows.
    // A further layout adds its id here, its row in kRepackRows, its pack kernel in pack_matrix and its builds' check in rows_launch and tile.
    static constexpr uint8_t kLayoutLt8 = gpu_plan::kLayoutLt8, kCopyBF16 = gpu_plan::kCopyBF16, kCopyQ8T = gpu_plan::kCopyQ8T;  // kCopyBF16 is no layout: F32 rows with a BF16 copy beside them (copy_half)
    static size_t layout_record(uint8_t id) { return id == kLayoutLt8 ? 148 : 144; }
    static size_t layout_rows_group(uint8_t id) { return id == kLayoutLt8 ? 8 : 1; }
    static const char* layout_name(uint8_t id) { return id == kLayoutLt8 ? "lt8" : "file rows"; }
    static size_t layout_bytes(uint8_t id, size_t nin, size_t rows) {
        const size_t g = layout_rows_group(id);
        return size_mul((rows + g - 1) / g * g, nin / 256 * layout_record(id));
    }
    // A plan's choice with its rule id, the op times kRuleRows plus the row's place plus one, 0 the family: a launch of the row's kernels names it (launch, rule_of).
    struct Ruled : gpu_plan::Choice {
        gpu_plan::RuleId id = 0;
    };
    // The repack table's row for a marked matrix of an int8 run that keeps copies, live where a live row of another table reads its layout (plan_rows); no row keeps the file's rows.
    // It counts nothing, as a fit's estimate asks it too: repack_matrix counts the row once it schedules the repack.
    gpu_plan::Choice repack_layout(uint32_t type, size_t nin, size_t rows) const {
        if (!copies_) return {};
        return gpu_plan::repack(kRepackRows, live_[(size_t)gpu_plan::Op::repack], {{(int)type, kAnyT, kAnyT}, rows, nin, 1, 1, (uint16_t)(run_dtype_ == Dtype::int8 ? gpu_plan::kInt8 : 0)});
    }
    static uint8_t layout_of(const gpu_plan::Choice& c) { return c.rule == 0xff ? 0 : kRepackRows[c.rule].layout; }
    // The row of an op's table that holds a call were every row live, which the tests ask where a rule's edges lie.
    static gpu_plan::Choice row_of(gpu_plan::Op op, const gpu_plan::Call& c) {
        gpu_plan::Choice ch;
        tables([&](gpu_plan::Op o, const auto& rows) {
            if (o == op) ch = gpu_plan::plan(rows, ~0ull, c);
        });
        return ch;
    }
    // Row `rule` of an op's table, or null past its last row: the row a launch recorded under that rule id, whose tier and kernels the tests read.
    static const gpu_plan::Row* row_at(gpu_plan::Op op, uint8_t rule) { return rule < gpu_plan::kRuleRows ? rule_row((size_t)op * gpu_plan::kRuleRows + rule) : nullptr; }
    // The name of a kernel a row names, its id plus one as need_kernels and built hold it, or null for 0: the name the plan twin holds the generic arm to.
    static const char* kernel_name(uint16_t k) { return k && k <= kKernels ? kKernelNames[k - 1] : nullptr; }
private:
    Dtype run_dtype_ = Dtype::f16;   // set_run_dtype's, which repack_layout reads
    bool copies_ = true;
    size_t repack_budget_ = SIZE_MAX, repack_used_ = 0;
public:
    // A load's repack of a whole product matrix in place, once its rows are whole: at once for a written matrix, or at the write that completes a streamed upload (wrote).
    // A host buffer or a matrix sharing its buffer keeps the file's rows, and so does a device out of memory at the pack.
    size_t repack_extra_bytes(uint8_t id, size_t nin, size_t rows, size_t file_bytes) const {
        if (id == kCopyBF16) return alloc_bytes(size_mul(size_mul(nin, rows), 2));
        if (id == kCopyQ8T) return alloc_bytes(file_bytes);
        const size_t packed = alloc_bytes(layout_bytes(id, nin, rows)), raw = alloc_bytes(file_bytes);
        return packed > raw ? packed - raw : 0;
    }
    size_t repack_peak_bytes(uint8_t id, size_t nin, size_t rows, size_t file_bytes) const {
        if (id == kCopyBF16) return alloc_bytes(size_mul(size_mul(nin, rows), 2));
        if (id == kCopyQ8T) return alloc_bytes(file_bytes);
        return alloc_bytes(layout_bytes(id, nin, rows));
    }
    bool repack_matrix(WeightView weight, size_t nin, size_t rows) override {
        const gpu_plan::Choice row = weight.data.buffer ? repack_layout(weight.type, nin, rows) : gpu_plan::Choice{};
        const uint8_t id = layout_of(row);
        if (!id) return false;
        GpuBuffer<Api>& b = const_cast<GpuBuffer<Api>&>(as_gpu<Api>(*weight.data.buffer));
        const uint8_t had = b.layout ? b.layout : b.half ? kCopyBF16 : b.q8_tile ? kCopyQ8T : b.pending;
        if (had) return had == id && b.layout_rows == rows && b.layout_nin == nin && !weight.data.offset;
        if (b.host_ptr() || weight.data.offset || b.size() != quant::row_bytes(weight.type, nin, rows)) return false;
        const size_t extra = repack_extra_bytes(id, nin, rows, b.size());
        if (repack_budget_ != SIZE_MAX && size_add(repack_used_, extra) > repack_budget_) {
            const Fallback fb = (id == kCopyBF16 || id == kCopyQ8T) ? Fallback::copy_memory : Fallback::repack_memory;
            return fell_back(fb, [&] { return std::to_string(rows) + " x " + std::to_string(nin) + " matrix keeps generic layout: leftover fit budget full"; }), false;
        }
        repack_used_ = size_add(repack_used_, extra);
        b.pending = id, b.layout_rows = rows, b.layout_nin = nin, b.pending_rule = took(gpu_plan::Op::repack, row).id;
        return b.tracks || pack_matrix(b);
    }
    // The pack of a marked matrix's whole file rows on the same stream as their upload: the records go to fresh memory and take the buffer's place, the file's rows freed behind the pack.
    bool pack_matrix(GpuBuffer<Api>& b) {
        const uint8_t id = b.pending;
        const size_t rows = b.layout_rows, nin = b.layout_nin;
        const Ruled rule{{}, b.pending_rule};
        b.pending = 0;
        const size_t extra = repack_extra_bytes(id, nin, rows, b.size());
        if (repack_budget_ != SIZE_MAX) {
            const size_t peak = repack_peak_bytes(id, nin, rows, b.size());
            const std::optional<size_t> free = memory_available();
            const size_t keep = size_add(memory_kept(free.value_or(0)), graves_->peak_drop());
            if (free && *free < size_add(peak, keep)) {
                repack_used_ = repack_used_ > extra ? repack_used_ - extra : 0;
                const Fallback fb = (id == kCopyBF16 || id == kCopyQ8T) ? Fallback::copy_memory : Fallback::repack_memory;
                return fell_back(fb, [&] { return std::to_string(rows) + " x " + std::to_string(nin) + " matrix keeps generic layout: no headroom above reserved pass memory"; }), false;
            }
        }
        auto refund = [&](bool ok) {
            if (!ok) repack_used_ = repack_used_ > extra ? repack_used_ - extra : 0;
            return ok;
        };
        if (id == kCopyBF16) return refund(copy_half(b, rule));
        if (id == kCopyQ8T) return refund(copy_q8_tile(b, rule));
        BufferPtr fresh;
        try {
            fresh = alloc(layout_bytes(id, nin, rows), Memory::device);
        } catch (const DeviceOutOfMemory&) {
            repack_used_ = repack_used_ > extra ? repack_used_ - extra : 0;
            return fell_back(Fallback::repack_memory, [&] { return std::to_string(rows) + " x " + std::to_string(nin) + " Q4_K matrix keeps the file's rows: no memory for its repack"; }), false;
        }
        GpuBuffer<Api>& f = const_cast<GpuBuffer<Api>&>(as_gpu<Api>(*fresh));
        // Every pack takes (file rows, records, rows, superblocks a row), a thread for each row superblock.
        const unsigned long long n = rows, kblocks = nin / 256;
        const Kernel pack = kPackQ4KTile8;
        launch(rule, pack, (unsigned)((n * kblocks + kThreads - 1) / kThreads), 1, Args((const unsigned*)b.data(), (unsigned*)f.data(), n, kblocks));
        b.swap_memory(f);
        b.layout = id;
        return true;
    }
    // The BF16 copy of a marked F32 matrix beside its rows, on the stream after their upload, under a ticket of its own that exact_half reads before the flag; no host wait.
    bool copy_q8_tile(GpuBuffer<Api>& b, const Ruled& rule) {
        try {
            Api::check(Api::set_device(dev_.index), "set_device");
            b.q8_tile = std::make_shared<GpuBuffer<Api>>(b.size(), false, graves_, false, 0);
        } catch (const DeviceOutOfMemory&) {
            b.q8_tile.reset();
            return fell_back(Fallback::copy_memory, [&] { return std::to_string(b.layout_rows) + " x " + std::to_string(b.layout_nin) + " Q8_0 matrix keeps no tile copy: no memory for it"; }), false;
        }
        const unsigned nblk = (unsigned)(b.layout_nin / 32), nout = (unsigned)b.layout_rows;
        launch(rule, kPackQ8Tile8, nout / 64u, nblk, Args((const unsigned char*)b.data(), (unsigned char*)as_gpu<Api>(*b.q8_tile).data(), nblk, nout), 1, 64);
        return true;
    }
    const uint8_t* q8_tile_of(const WeightView& weight, size_t nin, size_t nout) const {
        if (weight.type != quant::GGML_TYPE_Q8_0 || !weight.data.buffer || weight.data.offset) return nullptr;
        const GpuBuffer<Api>& b = as_gpu<Api>(*weight.data.buffer);
        if (!b.q8_tile || b.layout_nin != nin || b.layout_rows != nout) return nullptr;
        return (const uint8_t*)as_gpu<Api>(*b.q8_tile).data();
    }
    bool copy_half(GpuBuffer<Api>& b, const Ruled& rule) {
        const size_t n = size_mul(b.layout_rows, b.layout_nin);
        try {
            Api::check(Api::set_device(dev_.index), "set_device");
            b.half = std::make_shared<GpuBuffer<Api>>(size_mul(n, 2), false, graves_, false, 0);
            b.half_flag = alloc(4, Memory::host_coherent);
        } catch (const DeviceOutOfMemory&) {
            b.half.reset(), b.half_flag.reset();
            return fell_back(Fallback::copy_memory, [&] { return std::to_string(b.layout_rows) + " x " + std::to_string(b.layout_nin) + " F32 matrix keeps no BF16 copy: no memory for it"; }), false;
        }
        launch(rule, kPackBF16Exact, (unsigned)((n + kThreads - 1) / kThreads), 1,
               Args((const unsigned*)b.data(), (unsigned short*)as_gpu<Api>(*b.half).data(), (unsigned long long)n, (unsigned*)as_gpu<Api>(*b.half_flag).device_ptr()));
        b.half_ticket = record();
        return true;
    }
    // A marked F32 matrix's BF16 copy once its pack's ticket is done and the flag read every value exact, else null; a value with low bits drops the copy for good.
    const uint8_t* exact_half(const WeightView& w) {
        if (w.type != quant::GGML_TYPE_F32 || !w.data.buffer || w.data.offset) return nullptr;
        GpuBuffer<Api>& b = const_cast<GpuBuffer<Api>&>(as_gpu<Api>(*w.data.buffer));
        if (!b.half) return nullptr;
        if (!b.half_exact) {
            if (!done(b.half_ticket)) return nullptr;
            b.half_exact = *(volatile const unsigned*)as_gpu<Api>(*b.half_flag).data() ? 2 : 1;
            b.half_flag.reset();
            if (b.half_exact == 2) b.half.reset();
        }
        return b.half ? (const uint8_t*)as_gpu<Api>(*b.half).data() : nullptr;
    }
    // A write's bytes counted toward a weight's whole rows; the write that completes a matrix marked for repack packs it.
    void wrote(const GpuBuffer<Api>& d, size_t off, size_t bytes) {
        GpuBuffer<Api>& b = const_cast<GpuBuffer<Api>&>(d);
        if (!b.tracks) return;
        b.note_write(off, bytes);
        if (b.pending && !b.tracks) pack_matrix(b);
    }
    size_t allocation_bytes(size_t bytes) const override { return alloc_bytes(bytes); }
    size_t scratch_bytes(const PassWidths& w) const override {
        size_t n = 0;
        for (size_t b : scratch_sizes(w)) n = size_add(n, alloc_bytes(b));
        return n;
    }
    // Each scratch buffer made at its priced size before the first pass, so no pass grows one and none waits in the graves beside its successor.
    void reserve_scratch(const PassWidths& w) override {
        const ScratchSizes z = scratch_sizes(w);
        for (size_t i = 0; i < z.size(); ++i) {
            BufferPtr& b = *scratch_buffer(i);
            if (z[i] && (!b || b->size() < z[i])) b = alloc(z[i], Memory::device);
        }
    }
    // The runtime's private scratch for the kernels that spill, which it takes at their first launch, a group's signal block beside the staging collective_bytes_per_row counts, and the runs' graph execs (runs).
    size_t memory_kept(size_t) const override { return size_add(size_add(driver_scratch_, alloc_bytes(kGroupSignalBytes)), Api::kRunGraphs ? kRuns * kRunBytes : 0); }
    std::unique_ptr<Collective> join(const std::vector<Backend*>& members, size_t rows, size_t width) override;
    std::vector<size_t> member_order(const std::vector<Backend*>& devices, size_t width, size_t rows, size_t summed) override;
    bool times_groups() const override { return true; }
    std::unique_ptr<Handoff> handoff(const std::vector<Backend*>& readers) override;
    // A member's partial rows beside two parity halves of a device slot a member for each transport its timed groups picked (GpuCollective<Api>), the staging or the slots pulls copy into, and two draw slots under peer writes.
    // Before any group of this device is timed, peer writes' alone.
    size_t collective_bytes_per_row(size_t members, size_t width) const override {
        if (!members) return 0;
        const unsigned by = summed_by_ ? summed_by_ : transport_bit(GroupTransport::peer_writes);
        size_t slots = 1;
        for (const GroupTransport t : {GroupTransport::peer_writes, GroupTransport::host_writes, GroupTransport::pulls})
            if (by & transport_bit(t)) slots += 2 * members + 2 * (t == GroupTransport::peer_writes);
        return size_mul(slots, size_mul(width, sizeof(float)));
    }
    bool supports_type(uint32_t type) const override { return type_kernels(type) != nullptr; }
    bool implements(Op op) const override {
        return op == Op::norm_rope_partial || op == Op::sigmoid_mul || op == Op::gated_rms_norm || op == Op::causal_conv_silu ||
               op == Op::gated_delta_rule || op == Op::routed_experts || op == Op::group_rms_norm || op == Op::silu_scaled || op == Op::mix_streams ||
               op == Op::inject_streams || op == Op::signed_sqrt_gate || op == Op::depthwise_conv || op == Op::select_kv || op == Op::sparse_attention || op == Op::argmax_rows || op == Op::embed_ids ||
               op == Op::hc_coeffs || op == Op::hc_collapse_norm || op == Op::hc_expand || op == Op::sparse_attention_sink || op == Op::topk_rows ||
               op == Op::candidate_blocks || op == Op::compress_pool || op == Op::indexer_scores || op == Op::model_format_qdq || op == Op::model_format_pack || op == Op::pool_write ||
               op == Op::sqrt_softplus_routing || op == Op::sigmoid_routing || op == Op::silu_mul_clamp || op == Op::rope_forms || op == Op::mix_rows || op == Op::layer_norm || op == Op::gelu || op == Op::add_bias || op == Op::rope_streams ||
               op == Op::attention_full || op == Op::glu_quick_gelu || op == Op::raw_index_scores || op == Op::sparse_attention_blocks || op == Op::attention_window ||
               op == Op::unit_rows || op == Op::sigmoid_gate_rows || op == Op::matmul_at_ids || op == Op::chain_pick ||
               op == Op::copy_rows || op == Op::softcap || op == Op::glu_softcap || op == Op::expert_window || op == Op::l2_clip ||
               op == Op::query_mix || op == Op::tanh_gate_mix || op == Op::depthwise_conv_ring || op == Op::attention_rel_sink || op == Op::tap_weighted_rows || op == Op::attention_first ||
               op == Op::tanh_gate_add || op == Op::gate_mix_sigmoid_lerp;
    }
    // A generated token is a class; a prompt's extent is classed by the tiles it reaches, product, routed and attention (docs/src/backends-gpu.md, batch invariance).
    size_t row_class(size_t extent) const override {
        if (extent == 1) return 1;
        constexpr size_t entries = sizeof(TwinKernels::tile_from) / sizeof(size_t);   // a type's tile extents, by role and width
        size_t routed = 0;   // the routed builds whose tile the extent reaches; their entries are ordered, so the count names the set
        for (const TypeKernels& t : kTypes)
            if (t.twin)
                for (const auto& role : t.twin->tile_from)
                    for (size_t from : role) routed += extent >= from;
        // A prompt on the row builds takes the split digit 0, which no extent on the tile has.
        return 2 + (extent >= dev_.profile.attention_tile_rows ? 1 : 0) + 2 * (routed + (entries * std::size(kTypes) + 1) * (on_rows(extent) ? 0 : split_tiles_of(extent)));
    }
    // Whether a run of this extent takes the decode row builds, a column each: a generated row, or a prompt shorter than the profile's crossover.
    bool on_rows(size_t extent) const { return extent == 1 || extent < dev_.profile.prompt_rows_below; }

    // HIP allocates on the calling thread's current device, and a backend may be called from several threads.
    BufferPtr alloc(size_t bytes, Memory where) override {
        // Plain memory takes no HIP call; the device moves it through the host ring (docs/src/backends-gpu.md, Plain host memory).
        if (where == Memory::host) {
            auto b = std::make_shared<GpuBuffer<Api>>(bytes);
            forget_twins();
            return b;
        }
        Api::check(Api::set_device(dev_.index), "set_device");
        const size_t tracked = (where == Memory::device && bytes) ? alloc_bytes(bytes) : 0;
        std::shared_ptr<GpuBuffer<Api>> b;
        try {
            b = std::make_shared<GpuBuffer<Api>>(bytes, where != Memory::device, graves_, where == Memory::host_coherent, tracked);
        } catch (const std::exception&) {
            // Dropped memory whose covering ticket is recorded goes back first, which waits for the whole stream; a drop since the last ticket waits for the next.
            // Nothing is recorded here, since alloc may run beside the thread that records.
            if (!graves_->settle()) throw;
            b = std::make_shared<GpuBuffer<Api>>(bytes, where != Memory::device, graves_, where == Memory::host_coherent, tracked);
        }
        forget_twins();
        if (!bytes) return b;
        // KV growth and the model read a fresh buffer as zeros.
        if (where != Memory::device) std::memset(b->data(), 0, bytes);
        else hold_fill(b->data(), bytes);
        return b;
    }
    // One registration serves every device's view of the memory; null where HIP refuses it, so the caller writes through staging.
    BufferPtr wrap_host(void* memory, size_t bytes) override {
        if (!memory || !bytes) return nullptr;
        Api::check(Api::set_device(dev_.index), "set_device");
        if (!register_host<Api>(memory, bytes)) return nullptr;
        void* device = nullptr;
        if (Api::host_device_pointer(&device, memory) != Api::kSuccess) {
            unregister_host<Api>(memory);
            return nullptr;
        }
        return std::make_shared<GpuBuffer<Api>>(memory, bytes, device, graves_);
    }
    // A weight's storage counts its writes until its rows are whole, so a repack marked before a streamed upload waits for them (repack_matrix).
    BufferPtr alloc_weight(size_t bytes) override {
        BufferPtr b = alloc(bytes, Memory::device);
        const_cast<GpuBuffer<Api>&>(as_gpu<Api>(*b)).tracks = bytes != 0;
        return b;
    }
    BufferPtr adopt(const void* src, size_t bytes) override {
        Api::check(Api::set_device(dev_.index), "set_device");
        auto b = std::make_shared<GpuBuffer<Api>>(bytes, false, graves_);
        write(*b, 0, src, bytes);
        return b;
    }

    // The work launched since the last ticket gets the next one; a slot is reused once its earlier ticket retires, which waits only when kEvents tickets are in flight.
    // A submission from the caller ends its calls' use of the pass values, so the next pass's values take the same places (pass_arg).
    Ticket submit() override {
        raise_failed();
        pass_.outgrown.clear();   // to the graves under the ticket recorded next, the submission's last
        const Ticket t = record();
        pass_.used = 0;
        next_upload_ = 0;
        for (Upload& u : uploads_) u.at = nullptr;
        return t;
    }
    // submit without the failure check, for the paths that cannot throw it to anyone: sync and a collective's wait.
    // Every operation held so far is issued first, so a ticket covers only work on the stream.
    Ticket record() {
        flush();
        // The event is recorded before the ticket is handed out, so a waiter on another thread never reads a slot not yet recorded for it.
        const Ticket t = tickets_.last() + 1;
        const size_t i = t % kEvents;
        if (t > kEvents) {
            wait(t - kEvents);
            // A thread still in wait() on the slot would synchronise on the ticket recorded next, behind work that may need it (the expert ring's reader), so the slot is closed and its waiters, on an event already done, leave first.
            slot_ticket_[i].store(0, std::memory_order_seq_cst);
            while (syncing_[i].load(std::memory_order_seq_cst)) std::this_thread::yield();
        }
        if (!started_) start();
        Api::check(Api::event_record(events_[i], stream_), "event_record");
        packets_ += 2;   // with its start
        beside_slot_[i] = false;
        ring_seq_[i].store(host_ring_->last, std::memory_order_relaxed);
        slot_ticket_[i].store(t, std::memory_order_release);
        tickets_.take();
        if (!retired_runs_.empty()) {
            std::lock_guard<std::mutex> lock(graves_->m);
            for (void* x : retired_runs_) graves_->held.push_back({t, x, Grave::run, 0});
            retired_runs_.clear();
        }
        compute_last_ = t;
        graves_->recorded();
        opened_ = started_ = asked_ = waited_ = wide_ = ids_ = rows_ = false;
        for (Ring* r : {&args_, &stage_}) r->tag(t);
        return t;
    }
    // The open submission's start: with no wait before it and its device still running the previous ticket, it starts as that one ends, so that one's event times it (docs/src/backends-gpu.md).
    void start() {
        const Ticket t = tickets_.last() + 1;
        chained_[t % kEvents] = !waited_ && t > 1 && !beside_slot_[(t - 1) % kEvents] && !tickets_.settled(t - 1) && !syncing_[(t - 1) % kEvents].load(std::memory_order_acquire) &&
                                Api::event_query(events_[(t - 1) % kEvents]) == Api::kNotReady;
        if (!chained_[t % kEvents]) Api::check(Api::event_record(starts_[t % kEvents], stream_), "event_record");
    }
    double busy_ms(Ticket a, Ticket b) override {
        if (a > b || b > tickets_.last() || a + kEvents <= tickets_.last()) return -1.0;
        double sum = 0;
        for (Ticket t = a + 1; t <= b; ++t) {
            if (beside_slot_[t % kEvents]) continue;
            float ms = 0;
            const typename Api::Event from = chained_[t % kEvents] ? events_[(t - 1) % kEvents] : starts_[t % kEvents];
            if (Api::event_elapsed(&ms, from, events_[t % kEvents]) != Api::kSuccess) return -1.0;
            sum += ms;
        }
        return sum;
    }
    Ticket last_ticket() const noexcept override { return tickets_.last(); }
    HostTimes host_times() const override {
        HostTimes t;
        t.launch_ms = launch_ms_;
        return t;
    }
    // The ops timed since the last reading, the first kTimedOps of them, read after the stream drains.
    KernelTimes kernel_times() override {
        KernelTimes out;
        if (!timing_) return out;
        sync();
        (void)Api::set_device(dev_.index);
        std::map<std::string, double> ms;
        for (size_t i = 0; i < timed_.size(); ++i) {
            float t = 0, gap = 0;
            if (Api::event_elapsed(&t, timed_events_[2 * i], timed_events_[2 * i + 1]) != Api::kSuccess) {
                ++out.unresolved;
                continue;
            }
            ms[std::string(timed_[i].name) + (timed_[i].head ? " head" : "")] += t;
            out.dispatches += timed_[i].kernel;
            if (i && Api::event_elapsed(&gap, timed_events_[2 * i - 1], timed_events_[2 * i]) == Api::kSuccess) out.gaps.push_back(std::max(gap, 0.0f));
        }
        out.kernels.assign(ms.begin(), ms.end());
        out.coarse = Api::early_stamps;
        out.ops = timed_.size();
        out.untimed = untimed_;
        untimed_ = 0;
        timed_.clear();
        return out;
    }
    void wait(Ticket t) noexcept override {
        const bool side = is_beside(t);
        if (!side && tickets_.settled(t)) return;
        if (side && t > tickets_.last()) return;
        std::atomic<uint32_t>& held = syncing_[t % kEvents];
        held.fetch_add(1, std::memory_order_seq_cst);
        // A slot holds another ticket only once t retired (record).
        if (slot_ticket_[t % kEvents].load(std::memory_order_seq_cst) != t) {
            held.fetch_sub(1, std::memory_order_acq_rel);
            if (!side) tickets_.retired(t);
            return;
        }
        // A ticket's copies into plain memory end on the host, behind its event (docs/src/backends-gpu.md, Plain host memory).
        const uint64_t seq = ring_seq_[t % kEvents].load(std::memory_order_relaxed);
        const uint64_t main_seq = side ? main_seq_[t % kEvents].load(std::memory_order_relaxed) : 0;
        typename Api::Error e = Api::kSuccess;
        if (has_ring_.load(std::memory_order_relaxed)) {
            const auto start = std::chrono::steady_clock::now();
            while ((e = Api::event_query(events_[t % kEvents])) == Api::kNotReady) {
                if (std::chrono::steady_clock::now() - start < std::chrono::microseconds(200)) std::this_thread::yield();
                else std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
        } else {
            e = Api::event_sync(events_[t % kEvents]);
        }
        held.fetch_sub(1, std::memory_order_acq_rel);
        if (e != Api::kSuccess) remember(e, "a submission");
        (side ? beside_ring_ : host_ring_)->wait(seq);
        // A beside ticket also covers the main ring's jobs queued before its window, such as a write into a slab it fills.
        if (side) host_ring_->wait(main_seq);
        if (!side) tickets_.retired(t);
    }
    bool done(Ticket t) noexcept override {
        const bool side = is_beside(t);
        if (!side && tickets_.settled(t)) return true;
        if (side && t > tickets_.last()) return true;
        // A slot submitted over again held an earlier ticket that submit waited for; a slot taken while this reads it only reads as later.
        if (t + kEvents <= tickets_.last()) {
            if (!side) tickets_.retired(t);
            return true;
        }
        // HIP holds an event while a thread synchronises on it and a query of it waits that long, so an event some thread waits on reads as not done.
        if (syncing_[t % kEvents].load(std::memory_order_acquire)) return false;
        const uint64_t seq = ring_seq_[t % kEvents].load(std::memory_order_relaxed);
        const uint64_t main_seq = side ? main_seq_[t % kEvents].load(std::memory_order_relaxed) : 0;
        const typename Api::Error e = Api::event_query(events_[t % kEvents]);
        if (e == Api::kNotReady) return false;
        if (e != Api::kSuccess) remember(e, "a submission");
        if (!(side ? beside_ring_ : host_ring_)->done(seq)) return false;
        if (side && !host_ring_->done(main_seq)) return false;
        if (!side) tickets_.retired(t);
        return true;
    }
    void sync() noexcept override {
        if (opened_ || graves_->unrecorded()) {
            flush_quiet();
            try { record(); } catch (const std::exception&) {}
        }
        wait(compute_last_);
        wait(beside_last_);
        host_ring_->drain();
        beside_ring_->drain();
        if (ring_) ring_->drain();
    }
    // The device's copies from here to submit_beside run on a stream of their own, after the work already recorded on the main stream (Backend::begin_beside).
    void begin_beside() override {
        if (beside_open_) return;
        flush();
        Api::check(Api::set_device(dev_.index), "set_device");
        if (!host_stream_) {
            Api::check(Api::stream_create(&host_stream_), "stream_create");
            Api::check(Api::event_create(&fork_, true), "event_create");
            std::lock_guard<std::mutex> lock(graves_->m);
            graves_->beside = host_stream_;
        }
        Api::check(Api::event_record(fork_, stream_), "event_record");
        Api::check(Api::stream_wait_event(host_stream_, fork_), "stream_wait_event");
        beside_open_ = true;
        beside_opened_ = opened_;
        beside_asked_ = asked_;
        beside_main_seq_ = host_ring_->last;
    }
    Ticket submit_beside() override {
        if (!beside_open_) return submit();
        raise_failed();
        flush();
        beside_open_ = false;
        opened_ = beside_opened_;
        asked_ = beside_asked_;
        const Ticket t = tickets_.last() + 1;
        const size_t i = t % kEvents;
        if (t > kEvents) {
            wait(t - kEvents);
            slot_ticket_[i].store(0, std::memory_order_seq_cst);
            while (syncing_[i].load(std::memory_order_seq_cst)) std::this_thread::yield();
        }
        Api::check(Api::event_record(events_[i], host_stream_), "event_record");
        beside_slot_[i] = true;
        ring_seq_[i].store(beside_ring_->last, std::memory_order_relaxed);
        main_seq_[i].store(beside_main_seq_, std::memory_order_relaxed);
        slot_ticket_[i].store(t, std::memory_order_release);
        tickets_.take();
        beside_last_ = t;
        graves_->recorded();
        // A main submission started before the window took this ticket's start event, so it starts again under the next one.
        if (started_) start();
        return t;
    }
    bool runs_beside() const override { return true; }
    void wait_device(Ticket t) override {
        if (!is_beside(t) || done(t)) return;
        hold_wait_event(events_[t % kEvents]);
        // Its copies into plain memory end on the beside ring's threads, which the main ring's next jobs wait for.
        host_ring_->after = std::max(host_ring_->after, ring_seq_[t % kEvents].load(std::memory_order_relaxed));
    }
    // Whether t is a ticket of the beside stream, whose retirement the ledger's watermark does not speak for.
    bool is_beside(Ticket t) const noexcept { return t && slot_ticket_[t % kEvents].load(std::memory_order_acquire) == t && beside_slot_[t % kEvents]; }
    // Results read in place after wait(t): the first failure the device reported throws, then an expert cache fault.
    void raise(Ticket t) override {
        (void)t;
        raise_failed();
        ExpertRing::raise(ring_, *this, Api::prefix);
    }

    void read(const Buffer& src_b, size_t off, void* dst, size_t bytes) override {
        const GpuBuffer<Api>& src = as_gpu<Api>(src_b);
        span(src, off, bytes);
        if (!bytes) return;
        if (src.host_ptr()) {
            sync();
            raise_failed();
            ExpertRing::raise(ring_, *this, Api::prefix);
            std::memcpy(dst, (const uint8_t*)src.data() + off, bytes);
            return;
        }
        for (size_t done = 0; done < bytes;) {
            const size_t n = std::min(bytes - done, kStageBytes);
            void* st = stage_.take(*this, n);
            hold_copy(st, (const uint8_t*)src.data() + off + done, n, Api::kToHost, "readback");
            wait(submit());
            raise_failed();
            ExpertRing::raise(ring_, *this, Api::prefix);
            std::memcpy((uint8_t*)dst + done, st, n);
            done += n;
        }
    }
    void write(Buffer& dst_b, size_t off, const void* src, size_t bytes) override {
        const GpuBuffer<Api>& dst = as_gpu<Api>(dst_b);
        span(dst, off, bytes);
        dst.check_write();
        forget_twins();
        forget_sole((const float*)((const uint8_t*)dst.data() + off), (bytes + sizeof(float) - 1) / sizeof(float));
        // A plain buffer takes the bytes on the ring's threads, in queue order behind the copies into it already recorded.
        if (dst.plain()) {
            ring().check();
            close_slot();
            HostJob j;
            j.kind = HostJob::write;
            j.bytes.assign((const uint8_t*)src, (const uint8_t*)src + bytes);
            j.pieces.push_back({dst.plain_memory(), off, 0, bytes});
            ring().last = ring().push(std::move(j));
            return;
        }
        for (size_t done = 0; done < bytes;) {
            const size_t n = std::min(bytes - done, kStageBytes);
            void* st = stage_.take(*this, n);
            std::memcpy(st, (const uint8_t*)src + done, n);
            // HIP copies from the stage into host memory on the host once the stream has drained, as copy() notes, and behind a timing backend's closed gate never.
            if (dst.host_ptr()) {
                const unsigned long long m = n;
                launch(kCopy, (unsigned)std::min<size_t>(1024, (n + 16 * kThreads - 1) / (16 * kThreads)), 1, Args((uint8_t*)dst.device_ptr() + off + done, (const uint8_t*)st, m));
            } else {
                hold_copy((uint8_t*)dst.data() + off + done, st, n, Api::kToDevice, "upload");
            }
            done += n;
        }
        wrote(dst, off, bytes);
    }
    void copy(Buffer& dst_b, size_t dst_off, const Buffer& src_b, size_t src_off, size_t bytes) override {
        const GpuBuffer<Api>& dst = as_gpu<Api>(dst_b);
        const GpuBuffer<Api>& src = as_gpu<Api>(src_b);
        span(dst, dst_off, bytes);
        span(src, src_off, bytes);
        if (!bytes) return;
        dst.check_write();
        // A copy forgets a kept twin only where it writes the twin's input, so a zero row written elsewhere keeps it.
        const float* written = (const float*)((const uint8_t*)dst.data() + dst_off);
        const size_t floats = (bytes + sizeof(float) - 1) / sizeof(float);
        if (dst.plain() || src.plain()) return copy_plain(dst, dst_off, src, src_off, bytes, written, floats);
        // HIP copies between two host memories on the host once the stream has drained, which blocks the caller, so the device copies them in the stream instead.
        // Under graph runs, a non-overlapping device-to-device copy inside a kernel sequence runs on kCopy too so it stays in the run rather than splitting it.
        const bool both_host = src.host_ptr() && dst.host_ptr();
        const bool both_dev = !src.host_ptr() && !dst.host_ptr() && !dst.tracks;
        const bool overlap = &dst == &src && dst_off < src_off + bytes && src_off < dst_off + bytes;
        if (both_host || (both_dev && !beside_open_ && runs_on() && !ops_.empty() && ops_.back().kind == Held::kernel && !overlap)) {
            uint8_t* d = (uint8_t*)(both_host ? dst.device_ptr() : dst.data()) + dst_off;
            const uint8_t* s = (const uint8_t*)(both_host ? src.device_ptr() : src.data()) + src_off;
            unsigned long long n = bytes;
            const Args args(d, s, n);
            return launch_writing({{written, floats}}, kCopy, (unsigned)std::min<size_t>(1024, (bytes + 16 * kThreads - 1) / (16 * kThreads)), 1, args);
        }
        hold_copy((uint8_t*)dst.data() + dst_off, (const uint8_t*)src.data() + src_off, bytes, Api::kAnyCopy, src.host_ptr() ? "upload" : dst.host_ptr() ? "readback" : "copy");
        forget_written(written, floats);
        wrote(dst, dst_off, bytes);
    }
    // A copy with a plain side: through the host ring to or from the device, on the ring's threads between two plain buffers, and on the caller's thread after a sync beside pinned memory, which nothing does in the steady state.
    void copy_plain(const GpuBuffer<Api>& dst, size_t dst_off, const GpuBuffer<Api>& src, size_t src_off, size_t bytes, const float* written, size_t floats) {
        HostRing<Api>& r = ring();
        if (dst.plain() && src.plain()) {
            r.check();
            close_slot();
            HostJob j;
            j.kind = HostJob::plain_copy;
            j.pieces.push_back({dst.plain_memory(), dst_off, 0, bytes});
            j.from = src.plain_memory();
            j.from_off = src_off;
            r.last = r.push(std::move(j));
        } else if (dst.host_ptr() && src.host_ptr()) {
            sync();
            raise_failed();
            std::memmove((uint8_t*)dst.data() + dst_off, (const uint8_t*)src.data() + src_off, bytes);
        } else if (dst.plain()) {
            ring_copy(true, dst, dst_off, (uint8_t*)src.data() + src_off, bytes);
        } else {
            ring_copy(false, src, src_off, (uint8_t*)dst.data() + dst_off, bytes);
            forget_written(written, floats);
        }
    }

    void matmul(WeightView weight, CSlice X, Slice Y, size_t nin, size_t nout, size_t nbatch, RowRuns runs, Dtype dtype) override {
        product(weight, X, Y, nin, nout, nbatch, false, runs, dtype);
    }
    // The output head's products, which kernel_times names with " head" after their kernel's.
    void matmul_logits(WeightView weight, CSlice X, Slice Y, size_t nin, size_t nout, size_t nbatch, RowRuns runs, Dtype dtype, float cap) override {
        head_ = timing_;
        try {
            product(weight, X, Y, nin, nout, nbatch, false, runs, dtype, cap);
        } catch (...) {
            head_ = false;
            throw;
        }
        head_ = false;
    }
    void matmul_add(WeightView weight, CSlice X, Slice Y, size_t nin, size_t nout, size_t nbatch, RowRuns runs, Dtype dtype) override {
        product(weight, X, Y, nin, nout, nbatch, true, runs, dtype);
    }
    // A group's projections as a range, so a run of them is a group too.
    struct Items {
        const Projection* first;
        size_t n;
        const Projection* begin() const { return first; }
        const Projection* end() const { return first + n; }
        size_t size() const { return n; }
    };
    // F32 projections of up to kGroupRows rows keeping one-row bits take one exact launch; other projections of own inputs (Projection::in) take one launch where inputs_list holds them.
    // Else each run of one input is a group of that input, until the rest of the group is one launch.
    void matmul_group(std::initializer_list<Projection> projections, CSlice X, size_t nin, size_t nbatch, RowRuns runs, Dtype dtype) override {
        const Items all{projections.begin(), projections.size()};
        if (exact_group(all, X, nin, nbatch, runs, dtype)) return;
        if (!own_inputs(projections)) return project_group(all, X, nin, nbatch, runs, dtype);
        for (size_t i = 0; i < all.n;) {
            if (inputs_list({all.first + i, all.n - i}, X, nin, nbatch, runs, dtype)) return;
            const CSlice in = input_of(all.first[i], X);
            size_t j = i + 1;
            while (j < all.n && same_input(input_of(all.first[j], X), in)) ++j;
            project_group({all.first + i, j - i}, in, nin, nbatch, runs, dtype);
            i = j;
        }
    }
    static bool same_input(CSlice a, CSlice b) { return a.buffer == b.buffer && a.offset == b.offset; }
    // F32 projections that keep their one-row bits (f32_rows_exact), each of X or its own input, take one launch of the one-row product a row where dense_group's group_f32 row holds them, each output the bits of its own call.
    bool exact_group(Items projections, CSlice X, size_t nin, size_t nbatch, RowRuns runs, Dtype dtype) {
        // Up to three projections of X whose rows the column builds take stay there (project_group), which loads each weight once for every row; own inputs leave that row.
        bool own = false;
        for (const Projection& p : projections) own = own || p.in.buffer;
        gpu_plan::Call call = columns_call(kF32T, nbatch, nin);
        call.cols = projections.size();
        if (own) call.flags = 0;
        const Ruled rule = nin && nbatch ? ask(gpu_plan::Op::dense_group, kDenseGroupRows, call) : Ruled{};
        bool exact = rule.pick == gpu_plan::Pick::group_f32;
        for (const Projection& p : projections)
            exact = exact && p.weight.data.buffer && p.weight.type == quant::GGML_TYPE_F32 && p.rows && !as_gpu<Api>(*p.out.buffer).host_ptr() && input_of(p, X).buffer &&
                    f32_rows_exact(p.weight, nin, nbatch, runs, dtype);
        if (!exact) return false;
        ExactGroup g{};
        size_t n = 0, most = 0;
        for (const Projection& p : projections) {
            const CSlice x = input_of(p, X);
            check_weight(p.weight, nin, "matrix", 1);
            check_grid(p.weight, nin, p.rows, 1);
            span(*x.buffer, x.offset * sizeof(float), size_mul(size_mul(nbatch, nin), sizeof(float)));
            span(*p.weight.data.buffer, p.weight.data.offset * sizeof(float), quant::row_bytes(p.weight.type, nin, p.rows));
            span(*p.out.buffer, p.out.offset * sizeof(float), size_mul(size_mul(nbatch, p.rows), sizeof(float)));
            g.w[n] = bytes(p.weight.data), g.y[n] = f32(p.out), g.x[n] = f32(x), g.nout[n++] = p.rows;
            most = std::max(most, p.rows);
        }
        unsigned long long ni = nin;
        const Args args(g, ni);
        // A row of at most 16 (32) values a chain's lane takes 16 (32) lanes an output, as the kernel's exact_lanes gives them (kernels/f32.gpu).
        const size_t wave = dev_.caps.subgroup_size, chains = kThreads / wave, lanes = nin <= 16 * chains ? 16 : nin <= 32 * chains && wave > 32 ? 32 : wave;
        const size_t per = kThreads / lanes;
        const auto kept = kept_;
        launch(took(rule), kMatmulGroupF32, (unsigned)((most + per - 1) / per), (unsigned)n, args, (unsigned)nbatch);
        kept_ = kept;
        for (size_t i = 0; i < n; ++i) forget_written(g.y[i], nbatch * g.nout[i]);
        record_matrix_path(MatrixPath::f32);
        return true;
    }
    // One twin of X serves every projection of the group.
    void project_group(Items projections, CSlice X, size_t nin, size_t nbatch, RowRuns runs, Dtype dtype) {
        // Integer projections into device memory take one twin and up to six a product_twin call in the order given, which launches each three, or six where a pair build holds them.
        // Past three, a prompt tile gives each projection its own call's split, so a row keeps the bits of its own matmul; up to three share the split of their summed tiles.
        bool together = projections.size() > 1 && nin && nbatch;
        for (const Projection& p : projections)
            together = together && p.weight.data.buffer && integer(p.weight, dtype) && p.weight.type == projections.begin()->weight.type && p.rows &&
                       !as_gpu<Api>(*p.out.buffer).host_ptr();
        if (together) {
            Proj proj[6];
            size_t n = 0, left = projections.size();
            span(*X.buffer, X.offset * sizeof(float), size_mul(size_mul(nin, nbatch), sizeof(float)));
            for (const Projection& p : projections) {
                check_weight(p.weight, nin, "matrix", 1);
                span(*p.weight.data.buffer, p.weight.data.offset * sizeof(float), quant::row_bytes(p.weight.type, nin, p.rows));
                span(*p.out.buffer, p.out.offset * sizeof(float), size_mul(size_mul(p.rows, nbatch), sizeof(float)));
                proj[n++] = proj_of(p.weight, f32(p.out), nin, p.rows, dtype == Dtype::int8);
                --left;
                if (n < 6 && left) continue;
                product_twin(*type_kernels(projections.begin()->weight.type)->twin, proj, n, X, nin, nbatch, false, runs, dtype == Dtype::int8, projections.size() > 3);
                n = 0;
            }
            return;
        }
        // Up to three exact projections of one type into disjoint device memory take one launch: every row on dense_group's column builds, or, at bf16, every row a decode row on the BF16 columns, each output with the bits of its own call.
        // The launch counts the dense_group row that takes it (took), so a group that leaves the row counts none.
        const TypeKernels* kinds = projections.size() ? type_kernels(projections.begin()->weight.type) : nullptr;
        const bool group = kinds && projections.size() > 1 && projections.size() <= 3 && nin && nbatch && X.buffer;
        bool brain = group && dtype == Dtype::bf16 && nbatch <= kBF16ColsRows && generated_rows(nbatch, runs) && !as_gpu<Api>(*X.buffer).host_ptr() && kernels_[kBF16TileBF16];
        const Ruled grouped = group ? ask(gpu_plan::Op::dense_group, kDenseGroupRows, columns_call((int)kinds->type, nbatch, nin)) : Ruled{};
        bool columns = grouped.pick == gpu_plan::Pick::column_builds, group_bf16 = grouped.pick == gpu_plan::Pick::group_bf16;
        for (auto p = projections.begin(); (columns || brain || group_bf16) && p != projections.end(); ++p) {
            const bool fits = p->weight.data.buffer && p->weight.type == projections.begin()->weight.type && !integer(p->weight, dtype) && !p->weight.scales.buffer && p->rows && p->out.buffer &&
                              !as_gpu<Api>(*p->out.buffer).host_ptr() && !overlaps(CSlice(p->out), size_mul(p->rows, nbatch), X, size_mul(nin, nbatch));
            columns = columns && fits && all_columns(*kinds, p->weight, f32(X), nin, nbatch, runs, dtype);
            brain = brain && fits && prompt_tile(*kinds, p->weight, bytes(p->weight.data), f32(X), nin, nbatch, runs, dtype) == kBF16TileBF16;
            group_bf16 = group_bf16 && fits && prompt_tile(*kinds, p->weight, bytes(p->weight.data), f32(X), nin, nbatch, runs, dtype) == kKernels;
            for (auto q = projections.begin(); (columns || brain || group_bf16) && q != p; ++q)
                if (overlaps(CSlice(p->out), size_mul(p->rows, nbatch), CSlice(q->out), size_mul(q->rows, nbatch))) columns = brain = group_bf16 = false;
        }
        if (columns || brain || group_bf16) {
            Proj proj[3];
            size_t n = 0;
            span(*X.buffer, X.offset * sizeof(float), size_mul(size_mul(nin, nbatch), sizeof(float)));
            for (const Projection& p : projections) {
                check_weight(p.weight, nin, "matrix", 1);
                check_grid(p.weight, nin, p.rows, 1);
                span(*p.weight.data.buffer, p.weight.data.offset * sizeof(float), quant::row_bytes(p.weight.type, nin, p.rows));
                span(*p.out.buffer, p.out.offset * sizeof(float), size_mul(size_mul(p.rows, nbatch), sizeof(float)));
                proj[n++] = {bytes(p.weight.data), f32(p.out), p.rows};
            }
            if (columns) exact_columns(*kinds, grouped, proj, n, f32(X), nin, nbatch, 0);
            else if (brain) brain_columns(proj, n, f32(X), true, nin, nbatch, 0);
            else {
                const size_t per = kThreads / dev_.caps.subgroup_size;
                ColsCall call{};
                for (size_t m = 0; m < n; ++m) {
                    call.w[m] = proj[m].w, call.y[m] = proj[m].y, call.nout[m] = proj[m].nout;
                    call.start[m + 1] = call.start[m] + (unsigned)((proj[m].nout + per - 1) / per);
                }
                for (size_t m = n; m < 3; ++m) call.start[m + 1] = call.start[n];
                unsigned long long ni = nin;
                const int add = 0;
                const Args args(call, f32(X), ni, add);
                const Proj& p1 = proj[n > 1 ? 1 : 0];
                const Proj& p2 = proj[n > 2 ? 2 : 0];
                launch_writing(took(grouped), {{proj[0].y, proj[0].nout}, {p1.y, p1.nout}, {p2.y, p2.nout}}, kMatmulGroupBF16, call.start[3], 1, args);
            }
            record_matrix_path((columns || group_bf16) ? MatrixPath::f32 : MatrixPath::bf16_mma);
            return;
        }
        // Each integer call finds its input's kept twin itself, which may be blocks of a larger kept twin rather than the slot's start.
        for (const Projection& p : projections) {
            if (!p.weight.data.buffer) throw std::runtime_error(Api::prefix + "projection without storage");
            product(p.weight, X, p.out, nin, p.rows, nbatch, false, runs, dtype);
        }
    }
    // A group of two or three inputs at one generated column, each run of one input's projections cut into calls of at most three: two calls as one pair launch, three or four as one list launch, each call on its input's twin.
    // Two inputs' twins are found or built in the two slots, three must lie in kept twins, and each row keeps the bits of its own matmul; false where no pair or list build holds the group.
    bool inputs_list(Items projections, CSlice X, size_t nin, size_t nbatch, RowRuns runs, Dtype dtype) {
        const Projection* p = projections.first;
        const size_t n = projections.n;
        if (nbatch != 1 || !nin || n < 2) return false;
        // The calls' first projections and their inputs, and the group's distinct inputs.
        size_t first[kListCalls + 1], calls = 0, inputs = 0;
        CSlice in[kListCalls], distinct[kListCalls];
        for (size_t i = 0; i < n;) {
            const CSlice x = input_of(p[i], X);
            size_t j = i + 1;
            while (j < n && j - i < 3 && same_input(input_of(p[j], X), x)) ++j;
            if (calls == kListCalls || as_gpu<Api>(*x.buffer).host_ptr()) return false;
            if (!inputs || !same_input(distinct[inputs - 1], x)) {
                for (size_t d = 0; d < inputs; ++d)
                    if (same_input(distinct[d], x)) return false;
                distinct[inputs++] = x;
            }
            first[calls] = i, in[calls++] = x;
            i = j;
        }
        first[calls] = n;
        if (inputs < 2 || inputs > 3) return false;
        for (size_t i = 0; i < n; ++i)
            if (!p[i].weight.data.buffer || !integer(p[i].weight, dtype) || p[i].weight.type != p[0].weight.type || !p[i].rows || as_gpu<Api>(*p[i].out.buffer).host_ptr()) return false;
        const RowRun whole[1] = {{1, 1}};
        const RowRuns all = runs.n ? runs : RowRuns{whole, 1};
        for (size_t r = 0; r < all.n; ++r)
            if (!on_rows(all.runs[r].extent)) return false;
        const TwinKernels& tk = *type_kernels(p[0].weight.type)->twin;
        const bool int8 = dtype == Dtype::int8;
        const int form = !int8 ? 0 : nin / 32 % 2 ? 1 : 2;
        const TwinKernels& rk = row_form(tk, nin, int8);
        size_t total = 0;
        for (size_t i = 0; i < n; ++i) total += p[i].rows;
        const auto [build, per, rule] = calls_build(rk, form, nin, total, calls);
        if (build == kKernels) return false;
        const TwinMap map = twin_map(all, 1, nin);
        if (inputs == 3)
            for (size_t d = 0; d < inputs; ++d)
                if (!twin_kept(f32(distinct[d]), nin / 32, int8, map)) return false;
        Proj proj[3 * kListCalls];
        for (size_t i = 0; i < n; ++i) {
            check_weight(p[i].weight, nin, "matrix", 1);
            span(*p[i].weight.data.buffer, p[i].weight.data.offset * sizeof(float), quant::row_bytes(p[i].weight.type, nin, p[i].rows));
            span(*p[i].out.buffer, p[i].out.offset * sizeof(float), size_mul(p[i].rows, sizeof(float)));
            proj[i] = {bytes(p[i].weight.data), f32(p[i].out), p[i].rows, scales(p[i].weight)};
        }
        half_span(form, 1, nin);
        size_t at = 0;
        unsigned xrow = 0, xblock = 0;
        map.locate(0, at, xrow, xblock);
        const size_t qb = int8 ? 32 : 64;
        // Each distinct input's twin in group order, so the first is found or built and kept before the second takes the other slot.
        TwinPlanes twin[kListCalls];
        for (size_t d = 0; d < inputs; ++d) {
            span(*distinct[d].buffer, distinct[d].offset * sizeof(float), size_mul(nin, sizeof(float)));
            twin[d] = twin_of(distinct[d], 1, nin, int8, map, false);
        }
        const auto twin_at = [&](size_t c) {
            size_t d = 0;
            while (!same_input(distinct[d], in[c])) ++d;
            return twin[d];
        };
        unsigned long long ni = nin;
        int add = 0;
        if (calls == 2) {
            const TwinPlanes ta = twin_at(0), tb = twin_at(1);
            rows_pair(rk, form, proj, n, first[1], 0, nin, 1, ta.q + at * qb, ta.d + at, tb.q + at * qb, tb.d + at, ni, add);
        } else {
            RowList l{};
            unsigned blocks = 0;
            for (size_t c = 0; c < calls; ++c) {
                const TwinPlanes t = twin_at(c);
                l.c[c] = row_call(proj + first[c], first[c + 1] - first[c], 0, rk, nin);
                l.q[c] = t.q + at * qb, l.dx[c] = t.d + at;
                if (c) l.start[c - 1] = blocks;
                blocks += (unsigned)((l.c[c].total + per - 1) / per);
            }
            for (size_t c = calls; c < kListCalls; ++c) l.start[c - 1] = blocks;
            launch(took(rule), build, blocks, 1, Args(l, ni, add));
        }
        record_matrix_path(int8 ? MatrixPath::block_int8 : MatrixPath::block_int16);
        for (size_t i = 0; i < n; ++i) forget_written(proj[i].y, proj[i].nout);
        return true;
    }
    std::vector<Dtype> native_dtypes() const override { return {Dtype::f16, Dtype::f32, Dtype::int8}; }
    void set_repack_budget(size_t bytes) override { repack_budget_ = bytes; repack_used_ = 0; }
    bool set_run_dtype(Dtype dtype, bool copies) override {
        run_dtype_ = dtype, copies_ = copies;
        return copies && dtype == Dtype::int8 && kernels_[kRowsQ4KTile8] && kernels_[kPackQ4KTile8];
    }
    // An explicit bf16 takes BF16 weights' BF16 prompt tile where the module has it and F32 everywhere else, so auto never selects it (docs/PRECISION.md, section 2).
    bool emulates_dtype(Dtype dtype) const override { return dtype == Dtype::bf16 && kernels_[kBF16TileBF16]; }
    std::string dtype_path(Dtype dtype) const override {
        if (dtype == Dtype::f32) return "f32";
        if (dtype == Dtype::bf16) return "bf16 (BF16 tile inputs, decode columns), f32 (other products, routers)";
        // A half tile reads binary16 inputs; the types without twins take their exact products in every class but there, wider than asked, and say so.
        std::string exact = "F32 weights";
        for (const TypeKernels& t : kTypes)
            if (!t.twin && t.type != quant::GGML_TYPE_F32) exact += std::string(exact == "F32 weights" ? ", " : "/") + t.name;
        exact += exact == "F32 weights" ? "" : " rows";
        std::string twins;
        for (const TypeKernels& t : kTypes)
            if (t.twin) twins += std::string(twins.empty() ? "" : "/") + t.name;
        std::string halves;
        for (const TypeKernels& t : kTypes)
            if (t.half != kKernels && kernels_[t.half]) halves += std::string(halves.empty() ? "f16 (" : "/") + t.name;
        halves += halves.empty() ? "" : " tile inputs), ";
        const std::string form = dtype == Dtype::int8 ? "block-int8 (" : "block-int16 (";
        return halves + form + twins + (dev_.caps.integer_dot ? std::string(" rows, and tiles on the ") + (dtype == Dtype::int8 ? "8" : "16") + "-bit dot), f32 (" : " rows and tiles), f32 (") + exact + ")";
    }
    // A prompt's embedding widens its submission, so the first chunk, flushed before its first product, launches no runs either.
    void embed(Slice dst, WeightView weight, size_t nin, size_t nrows, const uint32_t* ids, size_t count) override {
        const TypeKernels& kinds = check_weight(weight, nin, "embedding", 1);
        check_grid(weight, nin, nrows, 1);
        if (!count) return;
        gathered(count);
        if (nrows > UINT32_MAX) throw std::runtime_error(Api::prefix + "an embedding of more rows than 32-bit ids name");
        span(*weight.data.buffer, weight.data.offset * sizeof(float), quant::row_bytes(weight.type, nin, nrows));
        gather(kinds.embed, dst, bytes(weight.data), nin, (const unsigned*)pass_arg(ids, count * sizeof(uint32_t)), count, nrows, &kinds, &weight);
    }
    // embed's gather with the ids read where the device holds them; the kernel writes a zero row for an id of `nrows` or more.
    void embed_ids(Slice dst, WeightView weight, size_t nin, size_t nrows, CSlice ids, size_t count) override {
        const TypeKernels& kinds = check_weight(weight, nin, "embedding", 1);
        check_grid(weight, nin, nrows, 1);
        if (!count) return;
        gathered(count);
        if (nrows > UINT32_MAX) throw std::runtime_error(Api::prefix + "an embedding of more rows than 32-bit ids name");
        if (!ids.buffer) throw std::runtime_error(Api::prefix + "operand without storage");
        span(*weight.data.buffer, weight.data.offset * sizeof(float), quant::row_bytes(weight.type, nin, nrows));
        span(*ids.buffer, ids.offset * sizeof(float), size_mul(count, sizeof(float)));
        gather(kinds.embed, dst, bytes(weight.data), nin, (const unsigned*)f32(ids), count, nrows, &kinds, &weight);
    }
    // For each row of `n` logits the id of the largest (Backend::argmax_rows), in slices of the profile's argmax_slice ids merged a row; no ids is refused, as Vulkan refuses it.
    void argmax_rows(Slice ids, CSlice logits, size_t rows, size_t n, CSlice after = {}, size_t skip = SIZE_MAX) override {
        if (!rows) return;
        if (!n || n > UINT32_MAX) throw std::runtime_error(Api::prefix + "argmax over no ids or more than 32 bits name");
        if (!ids.buffer || !logits.buffer) throw std::runtime_error(Api::prefix + "operand without storage");
        span(*logits.buffer, logits.offset * sizeof(float), size_mul(size_mul(rows, n), sizeof(float)));
        span(*ids.buffer, ids.offset * sizeof(float), size_mul(rows, sizeof(float)));
        if (after.buffer) span(*after.buffer, after.offset * sizeof(float), size_mul(rows, sizeof(float)));
        const size_t slice = std::max<size_t>(1, std::min(dev_.profile.argmax_slice, n)), nslice = (n + slice - 1) / slice;
        if (size_mul(rows, nslice) > UINT32_MAX) throw std::runtime_error(Api::prefix + "argmax over too many slices");
        const float* lp = f32(logits);
        unsigned* ip = (unsigned*)f32(ids);
        const unsigned* ap = after.buffer ? (const unsigned*)f32(after) : nullptr;
        const size_t need = argmax_parts_bytes(rows, n);
        if (nslice > 1 && (!argmax_parts_ || argmax_parts_->size() < need)) argmax_parts_ = alloc(need, Memory::device);
        float* pp = nslice > 1 ? (float*)as_gpu<Api>(*argmax_parts_).data() : nullptr;
        unsigned nn = (unsigned)n, sl = (unsigned)slice, ns = (unsigned)nslice, sk = (unsigned)std::min(skip, n);
        const Args args(lp, ip, pp, nn, sl, ns, ap, sk);
        launch(kArgmaxSlices, (unsigned)(rows * nslice), 1, args);
        if (nslice > 1) {
            const Args margs(pp, ip, nn, ns, ap);
            launch(kArgmaxMerge, (unsigned)rows, 1, margs, 1, 64);
        }
    }
    // argmax_rows' slices into partials, then a row's partials into its candidate (Backend::argmax_part).
    void argmax_part(Slice cands, CSlice logits, size_t rows, size_t n, size_t first, size_t slot, size_t slots, size_t skip = SIZE_MAX) override {
        if (!rows) return;
        const unsigned own = (unsigned)part_skip(skip, first, n);
        if (!n || slot >= slots || first + n > kExactIds || (n == 1 && own == 0))
            throw std::runtime_error(Api::prefix + "argmax_part over no ids, ids a float does not hold, or a slot past its row");
        if (!cands.buffer || !logits.buffer) throw std::runtime_error(Api::prefix + "operand without storage");
        span(*logits.buffer, logits.offset * sizeof(float), size_mul(size_mul(rows, n), sizeof(float)));
        span(*cands.buffer, cands.offset * sizeof(float), size_mul(size_mul(rows, slots), 3 * sizeof(float)));
        const size_t slice = std::max<size_t>(1, std::min(dev_.profile.argmax_slice, n)), nslice = (n + slice - 1) / slice;
        if (size_mul(rows, nslice) > UINT32_MAX) throw std::runtime_error(Api::prefix + "argmax over too many slices");
        const size_t need = argmax_parts_bytes(rows, n);
        if (!argmax_parts_ || argmax_parts_->size() < need) argmax_parts_ = alloc(need, Memory::device);
        float* pp = (float*)as_gpu<Api>(*argmax_parts_).data();
        unsigned* none = nullptr;
        const unsigned* no_after = nullptr;
        unsigned nn = (unsigned)n, sl = (unsigned)slice, ns = (unsigned)nslice, f = (unsigned)first, at = (unsigned)slot, w = (unsigned)slots;
        const Args args(f32(logits), none, pp, nn, sl, ns, no_after, own);
        launch(kArgmaxSlices, (unsigned)(rows * nslice), 1, args);
        const Args pargs((const float*)pp, f32(cands), ns, f, at, w);
        launch(kArgmaxPart, (unsigned)rows, 1, pargs, 1, 64);
    }
    void argmax_pick(Slice ids, CSlice cands, size_t rows, size_t slots, size_t n, CSlice after = {}) override {
        if (!rows) return;
        if (!slots || n > kExactIds) throw std::runtime_error(Api::prefix + "argmax_pick over no candidates or ids a float does not hold");
        if (!ids.buffer || !cands.buffer) throw std::runtime_error(Api::prefix + "operand without storage");
        span(*cands.buffer, cands.offset * sizeof(float), size_mul(size_mul(rows, slots), 3 * sizeof(float)));
        span(*ids.buffer, ids.offset * sizeof(float), size_mul(rows, sizeof(float)));
        if (after.buffer) span(*after.buffer, after.offset * sizeof(float), size_mul(rows, sizeof(float)));
        const unsigned* ap = after.buffer ? (const unsigned*)f32(after) : nullptr;
        unsigned nn = (unsigned)n, w = (unsigned)slots;
        const Args args(f32(cands), (unsigned*)f32(ids), nn, w, ap);
        launch(kArgmaxPick, (unsigned)rows, 1, args, 1, 64);
    }
    // A block a row's run of columns, its taps summed in order by fused multiply-adds as the CPU sums them, then added to the row.
    void mix_rows(Slice dst, CSlice table, size_t width, size_t table_rows, const uint32_t* idx, const float* weight, size_t rows, size_t taps) override {
        if (!width || !taps) throw std::runtime_error(Api::prefix + "invalid row mix dimensions");
        if (!rows) return;
        const size_t picks = size_mul(rows, taps);
        if (!idx || !weight) throw std::runtime_error(Api::prefix + "a row mix without its taps");
        for (size_t i = 0; i < picks; ++i)
            if (idx[i] >= table_rows) throw std::runtime_error(Api::prefix + "a row mix names a row past its table");
        span(*dst.buffer, dst.offset * sizeof(float), size_mul(size_mul(rows, width), sizeof(float)));
        span(*table.buffer, table.offset * sizeof(float), size_mul(size_mul(table_rows, width), sizeof(float)));
        const Args args(f32(dst), f32(table), (const unsigned*)pass_arg(idx, picks * sizeof(uint32_t)), (const float*)pass_arg(weight, picks * sizeof(float)),
                        (unsigned long long)width, (unsigned)taps);
        launch(kMixRows, (unsigned)((width + kThreads - 1) / kThreads), (unsigned)rows, args);
    }
    // The vision encoder's ops (docs/VISION.md, section 3): a block a row for the norm and the bias, a thread an element for gelu.
    void layer_norm_rows(Slice dst, CSlice src, CSlice w, CSlice b, size_t rows, size_t n, size_t stride, float eps) override {
        if (!n || stride < n || n > INT32_MAX || !std::isfinite(eps) || eps < 0.0f) throw std::runtime_error(Api::prefix + "invalid layer norm dimensions");
        if (!rows) return;
        const size_t last = size_add(size_mul(rows - 1, stride), n);
        for (const CSlice& x : {CSlice(dst), src}) span(*x.buffer, x.offset * sizeof(float), size_mul(last, sizeof(float)));
        for (const CSlice& x : {w, b}) span(*x.buffer, x.offset * sizeof(float), size_mul(n, sizeof(float)));
        int nn = (int)n;
        unsigned long long st = stride;
        const Args args(f32(dst), f32(src), f32(w), f32(b), nn, st, eps);
        launch(kLayerNormRows, (unsigned)rows, 1, args);
    }
    void gelu(Slice dst, CSlice src, size_t n, GeluForm form) override {
        if (!n) return;
        for (const CSlice& x : {CSlice(dst), src}) span(*x.buffer, x.offset * sizeof(float), size_mul(n, sizeof(float)));
        unsigned long long nn = n;
        int erf_form = form == GeluForm::erf;
        const Args args(f32(dst), f32(src), nn, erf_form);
        launch(kGelu, (unsigned)((n + kThreads - 1) / kThreads), 1, args);
    }
    void add_bias(Slice dst, CSlice bias, size_t rows, size_t width, CSlice scale = {}) override {
        if (!width || width > UINT32_MAX || rows > UINT32_MAX) throw std::runtime_error(Api::prefix + "invalid bias dimensions");
        if (!rows) return;
        span(*dst.buffer, dst.offset * sizeof(float), size_mul(size_mul(rows, width), sizeof(float)));
        span(*bias.buffer, bias.offset * sizeof(float), size_mul(width, sizeof(float)));
        if (scale.buffer) span(*scale.buffer, scale.offset * sizeof(float), size_mul(width, sizeof(float)));
        unsigned wd = (unsigned)width;
        const float* sc = scale.buffer ? f32(scale) : nullptr;
        const Args args(f32(dst), f32(bias), sc, wd);
        launch(kAddBias, (unsigned)rows, 1, args);
    }
    // The elementwise row ops: a thread a float of a row, the grid's height stepping over rows (kernels/f32.gpu).
    void copy_rows(Slice dst, size_t dst_stride, CSlice src, size_t src_stride, size_t rows, size_t width, bool add) override {
        if (!width || width > UINT32_MAX || dst_stride < width || src_stride < width) throw std::runtime_error(Api::prefix + "invalid row copy dimensions");
        if (!rows) return;
        const size_t dn = size_add(size_mul(rows - 1, dst_stride), width), sn = size_add(size_mul(rows - 1, src_stride), width);
        floats(dst, dn);
        floats(src, sn);
        const GpuBuffer<Api>&db = as_gpu<Api>(*dst.buffer), &sb = as_gpu<Api>(*src.buffer);
        db.check_write();
        float* d = f32(dst);
        // Wrapped host memory (wrap_host) is at another address for a kernel.
        const float* s = sb.host_ptr() ? (const float*)sb.device_ptr() + src.offset : f32(src);
        unsigned long long ds = dst_stride, ss = src_stride, nr = rows;
        unsigned wd = (unsigned)width;
        int a = add;
        const Args args(d, s, ds, ss, nr, wd, a);
        launch_writing({{d, dn}}, kCopyRows, u32((width + kThreads - 1) / kThreads), (unsigned)std::min<size_t>(rows, 65535), args);
        // A streamed weight's rows count as its writes do (alloc_weight), rows apart each on their own.
        if (dst_stride == width) wrote(db, dst.offset * sizeof(float), dn * sizeof(float));
        else if (db.tracks)
            for (size_t r = 0; r < rows; ++r) wrote(db, (dst.offset + r * dst_stride) * sizeof(float), width * sizeof(float));
    }
    void softcap(Slice x, size_t n, float cap) override {
        if (!(cap > 0.0f) || !std::isfinite(cap)) throw std::runtime_error(Api::prefix + "a softcap that is not positive and finite");
        if (!n) return;
        floats(x, n);
        float* d = f32(x);
        unsigned long long nn = n;
        const Args args(d, nn, cap);
        launch_writing({{d, n}}, kSoftcap, u32((n + kThreads - 1) / kThreads), 1, args);
    }
    // The host's copies of llmx_normed_gate_mix's item and call (kernels/f32.gpu, GateStep and GateSteps), field for field.
    struct GateStep {
        const float *h, *m, *d0, *d1;
        const unsigned char *down, *forget, *gain;
        float *low, *mix, *out;
        const float* norm;
        void* q;
        float* d;
        void* s;
    };
    struct GateSteps {
        GateStep it[3];
        const float* down_w;
        unsigned* bar;
        unsigned width, cols, split;
        float eps;
        int normed;
    };
    static_assert(sizeof(GateStep) == 112 && sizeof(GateSteps) == 376 && offsetof(GateSteps, normed) == 368, "GateSteps is the kernel's layout");
    static constexpr size_t kGateRank = 64, kGateCols = 144;   // kernels/f32.gpu, kGateRank and 16 groups of kGatePasses
    // Items with down steps at one generated row as one launch of llmx_normed_gate_mix (kernels/f32.gpu) under gate_mix:0: F32 down, forget and gain weights of rank kGateRank and widths of 256 to 2304 in steps of 256.
    // Blocks of an item meet at grid barriers, so the grid is as many blocks as the compute units hold at one each; with norms the outputs lie one after another and keep one twin (docs/src/backends-gpu.md).
    bool gate_steps(std::initializer_list<GateMixItem> items, size_t rows, size_t width, RowRuns runs, float eps) {
        const size_t n = items.size(), packed = width;
        const GateMixItem* it = items.begin();
        const size_t cu = std::max(1u, dev_.caps.compute_units), B = 32 * n <= cu ? 32 : 16;
        if (rows != 1 || !generated_rows(rows, runs) || !n || n > 3 || dev_.caps.subgroup_size != 64 || width % kThreads || width / kThreads > kNormHeldSteps || width / 16 > kGateCols || B * n > cu ||
            !std::isfinite(eps) || eps <= 0.0f)
            return false;
        const Ruled rule = ask(gpu_plan::Op::gate_mix, kGateMixPlan, {{(int)it[0].down.into.weight.type, kAnyT, kAnyT}, n, width, kGateRank, 1});
        if (rule.pick != gpu_plan::Pick::gate_steps) return false;
        const bool normed = it[0].norm.buffer != nullptr;
        NormPlan p[3];
        uintptr_t bits = 0;
        for (size_t i = 0; i < n; ++i) {
            const GateMixItem& g = it[i];
            const NormProduct& d = g.down.into;
            if (g.form != MixForm::tanh || !d.weight.data.buffer || d.weight.type != quant::GGML_TYPE_F32 || d.nout != kGateRank || !d.y.buffer || as_gpu<Api>(*d.y.buffer).host_ptr() ||
                !same_input(g.down_w, it[0].down_w) || !g.forget.weight.data.buffer || !g.gain.weight.data.buffer || g.forget.weight.type != quant::GGML_TYPE_F32 ||
                g.gain.weight.type != quant::GGML_TYPE_F32 || g.rank != kGateRank || g.forget.rows != width || g.gain.rows != width || !same_input(g.forget.in, d.y) ||
                !same_input(g.gain.in, d.y) || !g.norm.buffer != !normed || as_gpu<Api>(*g.out.buffer).host_ptr())
                return false;
            p[i] = norm_plan(g.down, it[0].down_w, 1, 2, width);
            if (p[i].split != p[0].split) return false;
            bits |= (uintptr_t)p[i].s | (uintptr_t)p[i].s2 | (uintptr_t)f32(g.down.into.y) | (uintptr_t)bytes(d.weight.data) | (uintptr_t)bytes(g.forget.weight.data) |
                    (uintptr_t)bytes(g.gain.weight.data);
        }
        // What an item writes meets nothing another item reads or writes, nor its own inputs but h at exactly its out where there is no norm.
        for (size_t i = 0; i < n; ++i) {
            const GateMixItem& g = it[i];
            const CSlice low = g.down.into.y, mix = normed ? g.f : CSlice(g.out);
            for (size_t j = 0; j < n; ++j) {
                const GateMixItem& o = it[j];
                const CSlice reads[6] = {o.h, o.m, CSlice(o.down.into.y), p[j].an ? o.down.src : CSlice{}, p[j].bn ? p[j].rest : CSlice{}, o.norm};
                const size_t extents[6] = {packed, packed, kGateRank, p[j].an, p[j].bn, o.norm.buffer ? packed : 0};
                for (size_t r = 0; r < 6; ++r) {
                    if (!reads[r].buffer || !extents[r]) continue;
                    if (r != 2 && overlaps(low, kGateRank, reads[r], extents[r])) return false;
                    if (r == 2 && j != i && overlaps(low, kGateRank, reads[r], extents[r])) return false;
                    // An item's own down sources are read before its first barrier, so its mix may meet them; its low row is read by every block after it.
                    const bool own = j == i && (r == 3 || r == 4 || (r == 0 && !normed && same_input(mix, o.h)));
                    if (!own && overlaps(mix, packed, reads[r], extents[r])) return false;
                    if (normed && overlaps(g.out, packed, reads[r], extents[r])) return false;
                }
                if (j != i && (overlaps(mix, packed, normed ? o.f : CSlice(o.out), packed) || overlaps(g.out, packed, o.out, packed))) return false;
            }
            if (normed && overlaps(g.out, packed, mix, packed)) return false;
        }
        TwinOut t{};
        if (normed) {
            for (size_t i = 0; i < n; ++i)
                if (it[i].out.buffer != it[0].out.buffer || it[i].out.offset != it[0].out.offset + i * packed) return false;
            const TwinMap all = twin_map(runs, 1, size_mul(n, width));
            if (all.regions && !all.flat()) return false;
            t = twin_out(it[0].out, size_mul(n, packed), all);
        }
        if (bits % 16) return false;
        GateSteps a{};
        const size_t qsize = t.int8 ? 1 : 2, blocks = packed / 32;
        for (size_t i = 0; i < n; ++i) {
            const GateMixItem& g = it[i];
            check_weight(g.down.into.weight, 2 * width, "matrix", 1);
            check_grid(g.down.into.weight, 2 * width, kGateRank, 1);
            span(*g.down.into.weight.data.buffer, g.down.into.weight.data.offset * sizeof(float), quant::row_bytes(quant::GGML_TYPE_F32, 2 * width, kGateRank));
            span(*g.down.into.y.buffer, g.down.into.y.offset * sizeof(float), kGateRank * sizeof(float));
            for (const Projection* pr : {&g.forget, &g.gain}) {
                check_weight(pr->weight, kGateRank, "matrix", 1);
                check_grid(pr->weight, kGateRank, width, 1);
                span(*pr->weight.data.buffer, pr->weight.data.offset * sizeof(float), quant::row_bytes(quant::GGML_TYPE_F32, kGateRank, width));
            }
            a.it[i] = {f32(g.h), f32(g.m), p[i].s, p[i].s2, bytes(g.down.into.weight.data), bytes(g.forget.weight.data), bytes(g.gain.weight.data), f32(g.down.into.y),
                       normed ? (float*)f32(g.f) : f32(g.out), f32(g.out), normed ? f32(g.norm) : nullptr, !t.q ? nullptr : (uint8_t*)t.q + i * packed * qsize,
                       !t.q ? nullptr : t.d + i * blocks, !t.s ? nullptr : (uint8_t*)t.s + i * blocks * 4 * qsize};
        }
        a.down_w = f32(it[0].down_w), a.bar = step_counter() + 16, a.width = unsigned(width), a.cols = unsigned(width / B), a.split = p[0].split, a.eps = eps, a.normed = normed;
        const Kernel k = !t.q ? kNormedGateMix : t.int8 ? kNormedGateMixTwin8 : kNormedGateMixTwin16;
        const Args args(a);
        launch_writing(took(rule), {{a.it[0].out, normed ? n * packed : 0}, {a.it[0].mix, packed}, {a.it[0].low, kGateRank}, {a.it[1].mix, n > 1 ? packed : 0}, {a.it[1].low, n > 1 ? kGateRank : 0},
                        {a.it[2].mix, n > 2 ? packed : 0}, {a.it[2].low, n > 2 ? kGateRank : 0}},
                       k, unsigned(B), unsigned(n), args);
        if (t.q) keep_twin({a.it[0].out, size_mul(n, packed), t.int8, t.map, t.slot, t.s != nullptr, true});
        for (size_t i = 0; i < 2 * n; ++i) record_matrix_path(MatrixPath::f32);
        return true;
    }
    // With norms, rows of up to 4096 values lying row after row and apart from every item's inputs take the held norm with the mix as its values, up to three items whose outputs lie one after another a launch (kernels/f32.gpu, llmx_tanh_norm_16).
    // A sigmoid_lerp item runs unfused (llmx_tanh_gate_mix's lerp form, then rms_norm_rows).
    void tanh_gate_mix(std::initializer_list<GateMixItem> items, size_t rows, size_t width, size_t out_stride, size_t h_stride, size_t m_stride, RowRuns runs, float eps) override {
        if (!width || width > UINT32_MAX || out_stride < width || h_stride < width || m_stride < width) throw std::runtime_error(Api::prefix + "invalid gate mix dimensions");
        if (!rows) return;
        const auto strided = [&](size_t stride) { return size_add(size_mul(rows - 1, stride), width); };
        const size_t packed = size_mul(rows, width);
        for (const GateMixItem& it : items) {
            floats(it.out, strided(out_stride)), floats(it.h, strided(h_stride)), floats(it.m, strided(m_stride));
            floats(it.f, packed);
            if (it.form == MixForm::tanh) floats(it.g, packed);
            if (it.norm.buffer) floats(it.norm, width);
        }
        if (gate_steps(items, rows, width, runs, eps)) return;
        gate_downs(items, rows, width, eps, runs);
        if (mix_tile(items, rows, width, out_stride, h_stride, m_stride, runs, eps)) return;
        gate_products(items, rows, runs);
        const TwinMap map = twin_map(runs, rows, width);
        bool held = out_stride == width && width % 32 == 0 && width <= 16 * kThreads && (!map.regions || map.flat());
        for (const GateMixItem& it : items) {
            held = held && it.norm.buffer && it.form == MixForm::tanh;
            for (const GateMixItem& o : items)
                held = held && !overlaps(it.out, packed, o.h, strided(h_stride)) && !overlaps(it.out, packed, o.m, strided(m_stride)) && !overlaps(it.out, packed, o.f, packed) &&
                       !overlaps(it.out, packed, o.g, packed) && (&o == &it || !overlaps(it.out, packed, o.out, packed));
        }
        if (held) {
            // Up to three items whose outputs lie one after another in device memory share a launch and one twin of all their rows.
            const TwinMap all = twin_map(runs, rows, size_mul(items.size(), width));
            bool along = items.size() <= kHeldMixItems && (!all.regions || all.flat());
            for (const GateMixItem& it : items)
                along = along && it.out.buffer == items.begin()->out.buffer && it.out.offset == items.begin()->out.offset + size_t(&it - items.begin()) * packed &&
                        !as_gpu<Api>(*it.out.buffer).host_ptr();
            if (along) return held_mix(items.begin(), items.size(), rows, width, h_stride, m_stride, runs, eps);
            for (const GateMixItem& it : items) held_mix(&it, 1, rows, width, h_stride, m_stride, runs, eps);
            return;
        }
        for (const GateMixItem& it : items) gate_mix(it.out, it.h, it.m, it.f, it.g, rows, width, out_stride, h_stride, m_stride, it.form, runs, it.norm, eps);
    }
    // Items whose forget and gain are wide F32 weights of one input take f32_tile's mix build under tile_mix:0 on prompt runs the tile cannot split, without writing f or g; under --kernels generic the products and then the mix run.
    // Their norms then run in place in item order after every mix, so the k and v twins take the two slots as the held pair's do (kernels/int16.gpu, llmx_f32_tile_mix).
    bool mix_tile(std::initializer_list<GateMixItem> items, size_t rows, size_t width, size_t out_stride, size_t h_stride, size_t m_stride, RowRuns runs, float eps) {
        const RowRun whole[1] = {{rows, 2}};
        const RowRuns all = runs.n ? runs : RowRuns{whole, 1};
        bool tile = out_stride == width && items.size();
        for (size_t r = 0; r < all.n; ++r) tile = tile && !on_rows(all.runs[r].extent);
        const size_t packed = size_mul(rows, width);
        for (const GateMixItem& it : items) {
            const Projection &f = it.forget, &g = it.gain;
            const size_t nblk = it.rank / 32;
            tile = tile && it.form == MixForm::tanh && f.weight.data.buffer && g.weight.data.buffer && f.weight.type == quant::GGML_TYPE_F32 && g.weight.type == quant::GGML_TYPE_F32 && f.weight.wide && g.weight.wide && f.rows == width &&
                   g.rows == width && nblk && it.rank % 32 == 0 && f.in.buffer && same_input(f.in, g.in) && !as_gpu<Api>(*it.out.buffer).host_ptr() &&
                   split_blocks(dev_.profile, dev_.caps, 1, nblk, dev_.profile.float_tile_split_per_cu) == nblk && !overlaps(it.out, packed, f.in, size_mul(rows, it.rank));
        }
        if (!tile) return false;
        const Ruled rule = ask(gpu_plan::Op::tile_mix, kTileMixPlan, {{kF32T, kAnyT, kAnyT}, rows, items.begin()->rank, width, items.size()});
        if (rule.pick != gpu_plan::Pick::mix_in_tile) return false;
        for (const GateMixItem& it : items) {
            for (const Projection* p : {&it.forget, &it.gain}) {
                check_weight(p->weight, it.rank, "matrix", 1);
                check_grid(p->weight, it.rank, width, 1);
                span(*p->weight.data.buffer, p->weight.data.offset * sizeof(float), quant::row_bytes(quant::GGML_TYPE_F32, it.rank, width));
            }
            span(*it.forget.in.buffer, it.forget.in.offset * sizeof(float), size_mul(size_mul(rows, it.rank), sizeof(float)));
            TileCall c{};
            c.w[0] = bytes(it.forget.weight.data), c.w[1] = bytes(it.gain.weight.data), c.y[0] = f32(it.out), c.nout[0] = c.nout[1] = width, c.nproj = 2, c.nin = it.rank, c.nrows = rows;
            c.kper = (unsigned)(it.rank / 32), c.parts = 1;
            const TileMix mx{f32(it.h), f32(it.m), h_stride, m_stride};
            const Args args(c, (const float*)f32(it.forget.in), mx);
            launch_writing(took(rule), {{c.y[0], packed}}, kF32TileMix, u32((width + kTileOut - 1) / kTileOut), u32((rows + kTileRows - 1) / kTileRows), args);
        }
        for (const GateMixItem& it : items)
            if (it.norm.buffer) rms_norm_rows(it.out, it.out, it.norm, rows, width, out_stride, eps, runs);
        record_matrix_path(MatrixPath::f32);
        return true;
    }
    // The host's copy of f32_tile's mix operands (kernels/int16.gpu, TileMix), field for field.
    struct TileMix {
        const float* h;
        const float* m;
        unsigned long long h_stride, m_stride;
    };
    static_assert(sizeof(TileMix) == 32 && offsetof(TileMix, m_stride) == 24, "TileMix is the kernel's layout");
    static constexpr size_t kHeldMixItems = 3;   // kernels/f32.gpu, LLMX_NORM_MIX's items
    // One to three items of the held mix norm, their outputs one after another, as one launch, blockIdx.y the item, and one twin of all their rows kept, which a product of any one item's rows reads (find_twin).
    void held_mix(const GateMixItem* items, size_t n, size_t rows, size_t width, size_t h_stride, size_t m_stride, RowRuns runs, float eps) {
        const size_t packed = size_mul(rows, width);
        const TwinOut t = twin_out(items[0].out, size_mul(n, packed), twin_map(runs, rows, size_mul(n, width)));
        const size_t qsize = t.int8 ? 1 : 2, blocks = packed / 32;
        GateNorm g[kHeldMixItems]{};
        for (size_t i = 0; i < n; ++i) {
            const GateMixItem& it = items[i];
            g[i] = {f32(it.out), {f32(it.h), f32(it.m), f32(it.f), f32(it.g), h_stride, m_stride}, f32(it.norm), !t.q ? nullptr : (uint8_t*)t.q + i * packed * qsize,
                    !t.q ? nullptr : t.d + i * blocks, !t.s ? nullptr : (uint8_t*)t.s + i * blocks * 4 * qsize};
        }
        const Kernel k = !t.q ? kTanhNorm16 : t.int8 ? kTanhNorm16Twin8 : kTanhNorm16Twin16;
        int in = (int)width;
        const Args args(g[0], g[1], g[2], in, eps);
        // One part a row, since each part would recompute the whole row's mix for its sum (docs/src/backends-gpu.md).
        launch_writing({{g[0].dst, size_mul(n, packed)}}, k, (unsigned)rows, (unsigned)n, args, 1, kNormThreads);
        if (t.q) keep_twin({g[0].dst, size_mul(n, packed), t.int8, t.map, t.slot, t.s != nullptr, true});
    }
    void gate_mix(Slice out, CSlice h, CSlice m, CSlice f, CSlice g, size_t rows, size_t width, size_t out_stride, size_t h_stride, size_t m_stride, MixForm form, RowRuns runs,
                  CSlice norm, float eps) {
        const auto strided = [&](size_t stride) { return size_add(size_mul(rows - 1, stride), width); };
        const int lerp = form == MixForm::sigmoid_lerp;
        float* o = f32(out);
        unsigned long long nr = rows, os = out_stride, hs = h_stride, ms = m_stride;
        unsigned wd = (unsigned)width;
        const Args args(o, f32(h), f32(m), f32(f), lerp ? nullptr : f32(g), nr, wd, os, hs, ms, lerp);
        launch_writing({{o, strided(out_stride)}}, kTanhGateMix, u32((width + kThreads - 1) / kThreads), (unsigned)std::min<size_t>(rows, 65535), args);
        if (norm.buffer) rms_norm_rows(out, out, norm, rows, width, out_stride, eps, runs);
    }
    // The host's copy of llmx_tanh_norm_16's mix argument (kernels/f32.gpu, GateMix), field for field.
    struct GateMix {
        const float* h;
        const float* m;
        const float* f;
        const float* g;
        unsigned long long h_stride, m_stride;
    };
    static_assert(sizeof(GateMix) == 48 && offsetof(GateMix, m_stride) == 40, "GateMix is the kernel's layout");
    // The host's copy of llmx_tanh_norm_16's item (kernels/f32.gpu, GateNorm), field for field.
    struct GateNorm {
        float* dst;
        GateMix mx;
        const float* w;
        void* q;
        float* d;
        void* s;
    };
    static_assert(sizeof(GateNorm) == 88 && offsetof(GateNorm, s) == 80, "GateNorm is the kernel's layout");
    // Every item in one launch, a block a (row, head) of all the items' heads in order, or a segment of lanes a (row, head) where every head fits the lanes build and its blocks fill every compute unit (docs/src/backends-gpu.md).
    void l2_clip(std::initializer_list<ClipRows> items, size_t rows, RowRuns) override {
        if (items.size() > kClipItems) throw std::runtime_error(Api::prefix + "invalid l2 clip dimensions");
        ClipArgs a{};
        std::pair<const void*, size_t> written[kClipItems] = {};
        size_t heads = 0;
        for (const ClipRows& it : items) {
            const size_t width = size_mul(it.heads, it.dim);
            if (!it.heads || !it.dim || it.dim > UINT32_MAX || it.stride < width || !std::isfinite(it.threshold)) throw std::runtime_error(Api::prefix + "invalid l2 clip dimensions");
            heads += it.heads;
            if (heads > 65535) throw std::runtime_error(Api::prefix + "invalid l2 clip dimensions");
            if (!rows) continue;
            const size_t n = size_add(size_mul(rows - 1, it.stride), width);
            floats(it.x, n);
            if (it.scale.buffer) floats(it.scale, width);
            if (it.row_scale.buffer) floats(it.row_scale, rows);
            ClipItem& c = a.item[a.n];
            c = {f32(it.x), it.scale.buffer ? f32(it.scale) : nullptr, it.row_scale.buffer ? f32(it.row_scale) : nullptr, it.stride, (unsigned)it.dim, (unsigned)it.heads,
                 it.threshold, 0};
            written[a.n++] = {c.x, n};
        }
        if (!rows || !a.n) return;
        // As launch_writing, for a count of writes known only here.
        const auto kept = kept_;
        size_t pow2 = 1;
        for (unsigned i = 0; i < a.n; ++i)
            while (pow2 < a.item[i].dim) pow2 *= 2;
        const size_t lanes = std::min<size_t>(pow2, dev_.caps.subgroup_size), units = size_mul(rows, heads), per = kThreads / lanes, blocks = (units + per - 1) / per;
        // The lanes' segments fill the device where their blocks give every compute unit one.
        const uint16_t fills = blocks >= std::max(1u, dev_.caps.compute_units) ? gpu_plan::kFills : 0;
        const Ruled r = units <= UINT32_MAX - kThreads ? plan(gpu_plan::Op::clip_rows, kClipRows, {{kAnyT, kAnyT, kAnyT}, rows, pow2, heads, 1, fills}) : Ruled{};
        if (r.pick == gpu_plan::Pick::l2_lanes)
            launch(r, kL2ClipLanes, u32(blocks), 1, Args(a, (unsigned)heads, (unsigned)lanes, (unsigned)(pow2 / lanes), (unsigned)units));
        else
            launch(kL2Clip, u32(rows), (unsigned)heads, Args(a));
        kept_ = kept;
        for (unsigned i = 0; i < a.n; ++i) forget_written((const float*)written[i].first, written[i].second);
    }
    // The host's copy of llmx_query_mix's argument (kernels/f32.gpu, QueryMixArgs), field for field.
    struct QueryMixItem {
        float* out;
        const float* src;
        const float* queries;
        unsigned n, nq;
    };
    struct QueryMixArgs {
        QueryMixItem item[kQueryMixItems];
        unsigned long long stride;
        unsigned dim, count;
        float eps, norm_eps;
        void* tq;
        float* td;
        void* ts;
        int level;
        unsigned parts;
        const float* w[kQueryMixNorms];
    };
    static_assert(sizeof(QueryMixItem) == 32 && offsetof(QueryMixArgs, stride) == 32 * kQueryMixItems && offsetof(QueryMixArgs, eps) == 32 * kQueryMixItems + 16 &&
                      offsetof(QueryMixArgs, tq) == 32 * kQueryMixItems + 24 && offsetof(QueryMixArgs, parts) == 32 * kQueryMixItems + 52 && offsetof(QueryMixArgs, w) == 32 * kQueryMixItems + 56,
                  "QueryMixArgs is the kernel's layout");
    // Every item in one launch, a block a (row, query) of all the items' queries in order (kernels/f32.gpu).
    // A lone normed item of a held row is normed in its block with the twin a product reads next (llmx_query_mix_norm under query_norm:0), the planes of several queries one twin of parts; other normed items take rms_norm_rows after the mixes.
    void query_mix(std::initializer_list<QueryMixRows> items, size_t rows, size_t dim, size_t stride, float eps, RowRuns runs) override {
        std::pair<const void*, size_t> written[kQueryMixItems] = {};
        size_t queries = 0;
        QueryMixArgs a = query_mix_args(items, rows, dim, stride, eps, written, queries);
        if (!rows) return;
        const QueryMixRows& first = *items.begin();
        const TwinMap map = twin_map(runs, rows, dim);
        const size_t nq = first.nq;
        const Ruled normed = items.size() == 1 && first.norm[0].buffer && (!map.regions || map.flat()) ? ask(gpu_plan::Op::query_norm, kQueryNormPlan, {{kAnyT, kAnyT, kAnyT}, rows, dim, first.n, nq}) : Ruled{};
        if (normed.pick == gpu_plan::Pick::mix_norm) {
            // Several queries' planes are one twin of parts whose rows lie query after query, so only a single row has it serve a product of one plane.
            const bool plane_twin = nq == 1 || rows == 1;
            const TwinOut t = dim % 32 == 0 && plane_twin ? twin_out(first.out, size_mul(rows, size_mul(nq, dim)), nq == 1 ? map : twin_map(runs, rows, size_mul(nq, dim))) : TwinOut{};
            for (size_t q = 0; q < nq; ++q) a.w[q] = f32(first.norm[q]);
            a.norm_eps = first.norm_eps;
            a.tq = t.q, a.td = t.d, a.ts = t.s, a.level = !t.q ? 0 : t.int8 ? 2 : 1;
            // A row runs in parts of kThreads values, at most one block a compute unit, as rms_norm_rows' parts.
            a.parts = (unsigned)std::max<size_t>(1, std::min((dim + kThreads - 1) / kThreads, std::max(1u, dev_.caps.compute_units) / size_mul(rows, nq)));
            launch_writing(took(normed), {written[0]}, kQueryMixNorm, u32(rows), (unsigned)(nq * a.parts), Args(a));
            if (t.q) keep_twin({f32(first.out), size_mul(rows, size_mul(nq, dim)), t.int8, t.map, t.slot, t.s != nullptr, nq > 1});
            return;
        }
        // As launch_writing, for a count of writes known only here.
        const auto kept = kept_;
        const unsigned count = a.count;
        // With a row a compute unit or more, the call fills the device for the row form, a launch an item whose block loads a row once for all its queries.
        static constexpr Kernel row_form[kQueryMixRowsItems] = {kQueryMixRows1, kQueryMixRows2, kQueryMixRows3, kQueryMixRows4, kQueryMixRows5};
        const uint16_t fills = rows >= std::max(1u, dev_.caps.compute_units) ? gpu_plan::kFills : 0;
        unsigned rest = 0, most = 0;
        for (unsigned i = 0; i < a.count; ++i) {
            const Ruled r = plan(gpu_plan::Op::query_mix_rows, kQueryRows, {{kAnyT, kAnyT, kAnyT}, rows, dim, a.item[i].n, 1, fills});
            if (r.pick != gpu_plan::Pick::query_rows) {
                most = std::max(most, a.item[i].n);
                a.item[rest++] = a.item[i];
                continue;
            }
            QueryMixArgs one = a;
            one.item[0] = a.item[i], one.count = 1;
            launch(r, row_form[a.item[i].n - 1], u32(rows), 1, Args(one));
            queries -= a.item[i].nq;
        }
        a.count = rest;
        // Mixes of at most kQueryMixFew items each take the build of that many, whose registers allow four waves a SIMD where the full build holds one.
        if (a.count) {
            const Ruled r = plan(gpu_plan::Op::query_mix_few, kQueryFewRows, {{kAnyT, kAnyT, kAnyT}, rows, dim, most});
            launch(r, r.pick == gpu_plan::Pick::query_few ? kQueryMix4 : kQueryMix, u32(rows), (unsigned)queries, Args(a));
        }
        kept_ = kept;
        for (unsigned i = 0; i < count; ++i) forget_written((const float*)written[i].first, written[i].second);
        for (const QueryMixRows& it : items)
            for (size_t q = 0; it.norm[0].buffer && q < it.nq; ++q) rms_norm_rows(Slice{it.out.buffer, it.out.offset + q * dim}, Slice{it.out.buffer, it.out.offset + q * dim}, it.norm[q], rows, dim, it.nq * dim, it.norm_eps, runs);
    }
    // query_mix's checks and its kernel argument, each item's output and its floats in `written`, and the items' queries counted in `queries`.
    QueryMixArgs query_mix_args(std::initializer_list<QueryMixRows> items, size_t rows, size_t dim, size_t stride, float eps, std::pair<const void*, size_t>* written, size_t& queries) {
        if (!items.size() || items.size() > kQueryMixItems || !dim || dim > UINT32_MAX || !(eps >= 0.0f)) throw std::runtime_error(Api::prefix + "invalid query mix dimensions");
        QueryMixArgs a{};
        a.stride = stride;
        a.dim = (unsigned)dim;
        a.eps = eps;
        for (const QueryMixRows& it : items) {
            if (!it.n || it.n > 16 || !it.nq || stride < size_mul(it.n, dim)) throw std::runtime_error(Api::prefix + "invalid query mix dimensions");
            if (it.norm[0].buffer && (it.nq > kQueryMixNorms || !it.norm[it.nq - 1].buffer)) throw std::runtime_error(Api::prefix + "a normed query mix without a norm for each query");
            queries += it.nq;
            if (queries > 65535) throw std::runtime_error(Api::prefix + "invalid query mix dimensions");
            if (!rows) continue;
            const size_t on = size_mul(rows, size_mul(it.nq, dim));
            floats(it.out, on);
            floats(it.src, size_add(size_mul(rows - 1, stride), size_mul(it.n, dim)));
            floats(it.queries, size_mul(it.nq, dim));
            for (size_t q = 0; it.norm[0].buffer && q < it.nq; ++q) floats(it.norm[q], dim);
            for (const QueryMixRows& o : items) {
                bool hits = overlaps(it.out, on, o.src, size_add(size_mul(rows - 1, stride), size_mul(o.n, dim))) || overlaps(it.out, on, o.queries, size_mul(o.nq, dim)) ||
                            (&o != &it && overlaps(it.out, on, o.out, size_mul(rows, size_mul(o.nq, dim))));
                for (size_t q = 0; o.norm[0].buffer && q < o.nq; ++q) hits = hits || overlaps(it.out, on, o.norm[q], dim);
                if (hits) throw std::runtime_error(Api::prefix + "a query mix whose output overlaps its items");
            }
            a.item[a.count] = {f32(it.out), f32(it.src), f32(it.queries), (unsigned)it.n, (unsigned)it.nq};
            written[a.count] = {a.item[a.count].out, on};
            ++a.count;
        }
        return a;
    }
    void gather_rows(Slice dst, CSlice src, size_t width, const uint32_t* rows, size_t count) override {
        if (count && !rows) throw std::runtime_error(Api::prefix + "gather without rows");
        if (!count) return;
        span(*src.buffer, src.offset * sizeof(float), size_mul(size_mul(size_add(*std::max_element(rows, rows + count), 1), width), sizeof(float)));
        gather(kGather, dst, f32(src), width, (const unsigned*)pass_arg(rows, count * sizeof(uint32_t)), count, UINT32_MAX);
    }
    void rms_norm_rows(Slice dst, CSlice src, CSlice w, size_t rows, size_t n, size_t stride, float eps, RowRuns runs) override {
        if (!rows) return;
        const size_t last = size_add(size_mul(rows - 1, stride), n);
        span(*dst.buffer, dst.offset * sizeof(float), size_mul(last, sizeof(float)));
        span(*src.buffer, src.offset * sizeof(float), size_mul(last, sizeof(float)));
        span(*w.buffer, w.offset * sizeof(float), size_mul(n, sizeof(float)));
        float* d = f32(dst);
        const float* s = f32(src);
        const float* wp = f32(w);
        int in = (int)n;
        unsigned long long st = stride;
        if (n > 32 * kThreads) {
            const Args args(d, s, wp, in, st, eps);
            return launch(kRmsNorm, (unsigned)rows, 1, args);
        }
        // Rows of up to 8192 values take a held build, which writes the twin beside them where a product reads one next.
        const TwinOut t = stride == n && n % 32 == 0 ? twin_out(dst, rows * n, twin_map(runs, rows, n)) : TwinOut{};
        const bool wide = n > 16 * kThreads;
        const Kernel k = !t.q ? (wide ? kRmsNorm32 : kRmsNorm16) : t.int8 ? (wide ? kRmsNorm32Twin8 : kRmsNorm16Twin8) : (wide ? kRmsNorm32Twin16 : kRmsNorm16Twin16);
        void* q = t.q;
        float* td = t.d;
        TwinMap map = t.map;
        const Kernel build = twin_build(k, map);
        // Rows of at least four a compute unit that write a twin fill the device for the 64-thread build, up to a bound where a map lays the twin out (docs/src/backends-gpu.md).
        const size_t cu = std::max(1u, dev_.caps.compute_units);
        const bool fills = t.q && rows >= 4 * cu && (build == k || rows <= (n <= 10 * kThreads ? 64 : 16) * cu) && ((uintptr_t)d | (uintptr_t)s | (uintptr_t)wp) % 16 == 0;
        const Ruled r = plan(gpu_plan::Op::norm_rows, kNormRows, {{kAnyT, kAnyT, kAnyT}, rows, n, 1, 1, (uint16_t)((t.int8 ? gpu_plan::kInt8 : 0) | (fills ? gpu_plan::kFills : 0))});
        if (r.pick == gpu_plan::Pick::norm_row64) {
            const Kernel k64 = t.int8 ? kRmsNormRow64Twin8 : kRmsNormRow64Twin16, b64 = twin_build(k64, map);
            Args a(d, s, wp, in, st, eps, q, td, t.s);
            if (b64 != k64) a.put(map);
            launch_writing(r, {{d, size_mul(rows, n)}}, b64, (unsigned)rows, 1, a, 1, 64);
            keep(t, d, rows * n);
            return;
        }
        // A row runs in parts of about kNormPart values, at most one block a compute unit, each repeating the row's sum and writing its own share in whole twin blocks (docs/src/backends-gpu.md, kernels/f32.gpu).
        // In place it runs as one part, since a part's writes would reach another's sum.
        const size_t units = cu / rows;
        const unsigned parts = overlaps(CSlice(dst), rows * stride, src, rows * stride) ? 1 : (unsigned)std::max<size_t>(1, std::min((n + kNormPart - 1) / kNormPart, units));
        Args args(d, s, wp, in, st, eps, parts, q, td, t.s);
        if (build != k) args.put(map);
        launch_writing({{d, size_mul(rows, std::max<size_t>(n, stride))}}, build, (unsigned)rows, parts, args, 1, parts > 1 && build == k ? kThreads : kNormThreads);
        keep(t, d, rows * n);
    }
    void norm_rope_partial(Slice dst, CSlice src, size_t rows, size_t src_stride, size_t src_head_stride, size_t heads, size_t head_dim,
                           size_t rope_dim, CSlice w, float eps, CSlice cos, CSlice sin, const uint32_t* pos, const RopeForm& form, RopeStreams streams) override {
        if (!heads || !head_dim || !rope_dim || rope_dim % 2 || rope_dim > head_dim || form.offset > head_dim - rope_dim)
            throw std::runtime_error(Api::prefix + "invalid partial rope dimensions");
        if (!form.plain() && head_dim > 8 * kThreads) throw std::runtime_error(Api::prefix + "a rope form over a head wider than " + std::to_string(8 * kThreads));
        if (!streams.count || (streams.count > 1 && !streams.of)) throw std::runtime_error(Api::prefix + "a rope of several streams without their pairs");
        if (rows && !pos) throw std::runtime_error(Api::prefix + "partial rope without positions");
        if (!rows) return;
        const size_t width = size_mul(heads, head_dim), half = rope_dim / 2;
        span(*dst.buffer, dst.offset * sizeof(float), size_mul(size_mul(rows, width), sizeof(float)));
        const size_t last = size_add(size_add(size_mul(rows - 1, src_stride), size_mul(heads - 1, src_head_stride)), head_dim);
        span(*src.buffer, src.offset * sizeof(float), size_mul(last, sizeof(float)));
        if (w.buffer) span(*w.buffer, w.offset * sizeof(float), size_mul(head_dim, sizeof(float)));
        const size_t npos = size_mul(rows, streams.count);
        const size_t table = size_mul(size_add(*std::max_element(pos, pos + npos), 1), half * sizeof(float));
        span(*cos.buffer, cos.offset * sizeof(float), table);
        span(*sin.buffer, sin.offset * sizeof(float), table);
        float* d = f32(dst);
        const float* s = f32(src);
        if ((const float*)d == s && (src_stride != width || src_head_stride != head_dim))
            throw std::runtime_error(Api::prefix + "partial rope in place over heads that are not contiguous");
        const unsigned* p = (const unsigned*)pass_arg(pos, npos * sizeof(uint32_t));
        unsigned long long dst_stride = width, ss = src_stride, shs = src_head_stride;
        int hd = (int)head_dim, hf = (int)half;
        const float* wp = w.buffer ? f32(w) : nullptr;
        const float* c = f32(cos);
        const float* sn = f32(sin);
        if (streams.count == 1 && form.plain()) {
            const Args args(d, s, dst_stride, ss, shs, hd, hf, wp, eps, c, sn, p);
            return launch(kNormRope, (unsigned)rows, (unsigned)heads, args);
        }
        for (size_t i = 0; i < half && streams.count > 1; ++i)
            if (streams.of[i] >= streams.count) throw std::runtime_error(Api::prefix + "a rope pair of a stream past the row's");
        const unsigned char* of = streams.count > 1 ? (const unsigned char*)pass_arg(streams.of, half) : nullptr;
        int count = (int)streams.count;
        // The adjacent, offset and inverse forms take their own kernel, which forms the norm and the pairs as the CPU does (kernels/f32.gpu, llmx_norm_rope_form).
        if (!form.plain()) {
            unsigned hdu = (unsigned)head_dim, hfu = (unsigned)half, cu = (unsigned)count, adj = form.adjacent, off = (unsigned)form.offset, inv = form.inverse, hu = (unsigned)heads;
            unsigned long long items = size_mul(rows, heads);
            const Args args(d, s, dst_stride, ss, shs, hdu, hfu, wp, eps, c, sn, p, of, cu, adj, off, inv, hu, items);
            const size_t waves = kThreads / dev_.caps.subgroup_size;   // a wave a (row, head)
            return launch(kNormRopeForm, (unsigned)((items + waves - 1) / waves), 1, args);
        }
        const Args args(d, s, dst_stride, ss, shs, hd, hf, wp, eps, c, sn, p, of, count);
        launch(kNormRopeStreams, (unsigned)rows, (unsigned)heads, args);
    }
    void sigmoid_mul(Slice dst, CSlice x, CSlice gate, size_t rows, size_t heads, size_t dim, size_t gate_stride, size_t gate_head_stride, RowRuns runs) override {
        if (!heads || !dim) throw std::runtime_error(Api::prefix + "invalid sigmoid gate dimensions");
        if (!rows) return;
        const size_t width = size_mul(heads, dim), n = size_mul(rows, width);
        span(*dst.buffer, dst.offset * sizeof(float), size_mul(n, sizeof(float)));
        span(*x.buffer, x.offset * sizeof(float), size_mul(n, sizeof(float)));
        const size_t last = size_add(size_add(size_mul(rows - 1, gate_stride), size_mul(heads - 1, gate_head_stride)), dim);
        span(*gate.buffer, gate.offset * sizeof(float), size_mul(last, sizeof(float)));
        float* d = f32(dst);
        const float* xp = f32(x);
        const float* g = f32(gate);
        unsigned long long nn = n, wd = width, dd = dim, gs = gate_stride, ghs = gate_head_stride;
        StreamTwin t = stream_twin(dst, rows, width, runs);
        const Args args(d, xp, g, nn, wd, dd, gs, ghs, t.q, t.d, t.s, t.level, t.map, t.major);
        launch_writing({{d, n}}, kSigmoidMul, (unsigned)((n + kThreads - 1) / kThreads), 1, args);
        keep(t.t, d, n);
    }
    void tanh_gate_add(Slice dst, CSlice x, CSlice y, CSlice gate, size_t rows, size_t heads, size_t dim, size_t gate_stride) override {
        if (!heads || !dim || gate_stride < heads) throw std::runtime_error(Api::prefix + "invalid tanh gate dimensions");
        if (!rows) return;
        const size_t width = size_mul(heads, dim), n = size_mul(rows, width);
        for (const CSlice& v : {CSlice(dst), x, y}) span(*v.buffer, v.offset * sizeof(float), size_mul(n, sizeof(float)));
        span(*gate.buffer, gate.offset * sizeof(float), size_mul(size_add(size_mul(rows - 1, gate_stride), heads), sizeof(float)));
        float* d = f32(dst);
        unsigned long long nn = n, wd = width, dd = dim, gs = gate_stride;
        const Args args(d, f32(x), f32(y), f32(gate), nn, wd, dd, gs);
        launch_writing({{d, n}}, kTanhGateAdd, (unsigned)((n + kThreads - 1) / kThreads), 1, args);
    }
    void gated_rms_norm(Slice dst, CSlice x, CSlice z, CSlice w, size_t rows, size_t heads, size_t dim, float eps, RowRuns runs, NormGate gate) override {
        if (!heads || !dim) throw std::runtime_error(Api::prefix + "invalid gated norm dimensions");
        const size_t n = size_mul(size_mul(rows, heads), dim);
        for (const CSlice& v : {CSlice(dst), x, z}) span(*v.buffer, v.offset * sizeof(float), size_mul(n, sizeof(float)));
        span(*w.buffer, w.offset * sizeof(float), size_mul(dim, sizeof(float)));
        if (!rows) return;
        float* d = f32(dst);
        const float* xp = f32(x);
        const float* zp = f32(z);
        const float* wp = f32(w);
        int dm = (int)dim, sig = gate == NormGate::sigmoid;
        StreamTwin t = stream_twin(dst, rows, size_mul(heads, dim), runs, dim % 32 == 0);
        const Args args(d, xp, zp, wp, dm, eps, sig, t.q, t.d, t.s, t.level, t.map, t.major);
        launch_writing({{d, n}}, kGatedRmsNorm, (unsigned)size_mul(rows, heads), 1, args);
        keep(t.t, d, n);
    }
    // The view count, then five words a view (first row, rows, history length, source slot, destination slot), as the state kernels read them.
    static std::vector<unsigned> state_table(const StateView* views, size_t n_views) {
        std::vector<unsigned> tab{(unsigned)n_views};
        size_t row0 = 0;
        for (size_t i = 0; i < n_views; ++i) {
            const StateView& v = views[i];
            if (v.storage != views[0].storage) throw std::runtime_error(Api::prefix + "state views of two storages in one call");
            if (v.length > UINT32_MAX || row0 + v.nq > UINT32_MAX) throw std::runtime_error(Api::prefix + "a state view past 32-bit rows");
            tab.insert(tab.end(), {(unsigned)row0, (unsigned)v.nq, (unsigned)v.length, (unsigned)v.src, (unsigned)v.dst});
            row0 += v.nq;
        }
        return tab;
    }
    // A block a (view, V head, 32 V columns), in the Vulkan shader's order (kernels/f32.gpu, llmx_gated_delta_rule).
    void gated_delta_rule(Slice out, CSlice qkv, CSlice alpha, CSlice b, CSlice a, CSlice dt_bias, size_t layer, const StateView* views, size_t n_views) override {
        const size_t rows = check_state_views(views, n_views, layer);
        if (!rows) return;
        const std::vector<unsigned> tab = state_table(views, n_views);
        const StateStorage& ss = *views[0].storage;
        const StateShape& sh = ss.shape();
        const size_t Hk = sh.k_heads, Hv = sh.v_heads, Dk = sh.k_dim, Dv = sh.v_dim, C = sh.channels();
        // A column's K rows sit 16 in each of eight lanes, and a block stages 128 of each q and k row.
        if (Dk > 128) throw std::runtime_error(Api::prefix + "a linear-attention K head wider than 128");
        span(*out.buffer, out.offset * sizeof(float), size_mul(size_mul(rows, Hv * Dv), sizeof(float)));
        span(*qkv.buffer, qkv.offset * sizeof(float), size_mul(size_mul(rows, C), sizeof(float)));
        for (const CSlice& g : {alpha, b}) span(*g.buffer, g.offset * sizeof(float), size_mul(size_mul(rows, Hv), sizeof(float)));
        for (const CSlice& g : {a, dt_bias}) span(*g.buffer, g.offset * sizeof(float), size_mul(Hv, sizeof(float)));
        const size_t blocks = (Dv + 31) / 32, grid = size_mul(size_mul(n_views, Hv), blocks);
        if (grid > INT32_MAX || C > UINT32_MAX) throw std::runtime_error(Api::prefix + "a delta rule past the launch's grid");
        float* o = f32(out);
        const float* u = f32(qkv);
        const float* al = f32(alpha);
        const float* bp = f32(b);
        const float* ap = f32(a);
        const float* dt = f32(dt_bias);
        float* st = f32(Slice{&ss.layer(layer), 0});
        const unsigned* tp = (const unsigned*)pass_arg(tab.data(), tab.size() * sizeof(unsigned));
        unsigned cc = (unsigned)C, hk = (unsigned)Hk, hv = (unsigned)Hv, dk = (unsigned)Dk, dv = (unsigned)Dv, nb = (unsigned)blocks;
        unsigned long long slot = ss.slot_floats(layer);
        float scale = (float)(1.0 / std::sqrt((double)Dk)), eps = kL2NormEps;
        const Args args(o, u, al, bp, ap, dt, st, tp, cc, hk, hv, dk, dv, slot, nb, scale, eps);
        // A call's outputs are the most rows a view holds, which the short build's row takes up to 8 of; the staged count changes no bits (kernels/f32.gpu).
        size_t most = 0;
        for (size_t i = 0; i < n_views; ++i) most = std::max(most, views[i].nq);
        const Ruled r = plan(gpu_plan::Op::delta_rule, kDeltaRuleRows, {{kAnyT, kAnyT, kAnyT}, n_views, Dv, most});
        launch(r, r.pick == gpu_plan::Pick::delta_short ? kGatedDeltaRuleShort : kGatedDeltaRule, (unsigned)grid, 1, args);
    }
    // Rows a conv thread walks, a chunk of a view; at least the three a window holds, so only a view's first chunk reads the rows it carries in.
    static constexpr size_t kConvChunk = 16;
    void causal_conv_silu(Slice out, CSlice x, CSlice w, size_t layer, const StateView* views, size_t n_views) override {
        const size_t rows = check_state_views(views, n_views, layer);
        if (!rows) return;
        std::vector<unsigned> tab = state_table(views, n_views);
        size_t chunks = 0;
        for (size_t i = 0; i < n_views; ++i)
            for (size_t b0 = 0; b0 < views[i].nq; b0 += kConvChunk, ++chunks) tab.insert(tab.end(), {(unsigned)i, (unsigned)b0});
        const StateStorage& ss = *views[0].storage;
        const StateShape& sh = ss.shape();
        const size_t C = sh.channels();
        for (const CSlice& v : {CSlice(out), x}) span(*v.buffer, v.offset * sizeof(float), size_mul(size_mul(rows, C), sizeof(float)));
        span(*w.buffer, w.offset * sizeof(float), size_mul(size_mul(C, kConvTaps), sizeof(float)));
        if (chunks > 65535 || C > UINT32_MAX) throw std::runtime_error(Api::prefix + "a conv past the launch's grid");
        float* o = f32(out);
        const float* xp = f32(x);
        const float* wp = f32(w);
        float* st = f32(Slice{&ss.layer(layer), 0});
        const unsigned* tp = (const unsigned*)pass_arg(tab.data(), tab.size() * sizeof(unsigned));
        unsigned cc = (unsigned)C, chunk = (unsigned)kConvChunk;
        unsigned long long slot = ss.slot_floats(layer), carried = size_mul(sh.v_heads, sh.matrix_floats());
        const Args args(o, xp, wp, st, tp, cc, slot, carried, chunk);
        launch(kCausalConvSilu, (unsigned)((C + kThreads - 1) / kThreads), (unsigned)chunks, args);
    }
    // Where delta_holds, the products and then one launch of llmx_delta_step (docs/src/backends-gpu.md, delta_step), every slot but conv the base's bits.
    void delta_step(const DeltaStep& d, CSlice mixed, size_t nin, size_t rows, size_t layer, const StateView* views, size_t n_views, RowRuns runs = {},
                    Dtype dtype = Dtype::f16) override {
        if (!delta_holds(d, nin, rows, layer, views, n_views, runs, dtype)) return Backend::delta_step(d, mixed, nin, rows, layer, views, n_views, runs, dtype);
        check_runs(rows, runs);
        widen(rows);
        const StateStorage& ss = *views[0].storage;
        const StateShape& sh = ss.shape();
        const size_t Hv = sh.v_heads, C = sh.channels(), V = size_mul(Hv, sh.v_dim), n = size_mul(rows, V);
        span(*mixed.buffer, mixed.offset * sizeof(float), size_mul(size_mul(rows, nin), sizeof(float)));
        for (const Projection* p : {&d.alpha, &d.beta}) {
            check_weight(p->weight, nin, "delta step matrix", 1);
            span(*p->weight.data.buffer, p->weight.data.offset * sizeof(float), quant::row_bytes(p->weight.type, nin, Hv));
            span(*p->out.buffer, p->out.offset * sizeof(float), size_mul(size_mul(rows, Hv), sizeof(float)));
        }
        span(*d.conv_w.buffer, d.conv_w.offset * sizeof(float), size_mul(size_mul(C, kConvTaps), sizeof(float)));
        for (const CSlice& g : {d.a, d.dt_bias}) span(*g.buffer, g.offset * sizeof(float), size_mul(Hv, sizeof(float)));
        span(*d.norm.buffer, d.norm.offset * sizeof(float), size_mul(sh.v_dim, sizeof(float)));
        // Form 3 reads alpha and beta from the base's own products, of any type and class.
        // Otherwise generated rows give the same bits in any group, so they take qkv and gate as one; a prompt, a short one on the rows included, takes the two products, since the tile splits by the group's outputs.
        const int form = delta_form(d, nin, rows, runs, dtype);
        if (form == 3) delta_products(d, mixed, nin, rows, runs, dtype);
        else {
            unordered(true);
            if (generated_rows(rows, runs)) matmul_group({d.qkv, d.gate}, mixed, nin, rows, runs, dtype);
            else {
                matmul(d.qkv.weight, mixed, d.qkv.out, nin, d.qkv.rows, rows, runs, dtype);
                matmul(d.gate.weight, mixed, d.gate.out, nin, d.gate.rows, rows, runs, dtype);
            }
            unordered(false);
        }
        span(*d.out.buffer, d.out.offset * sizeof(float), size_mul(n, sizeof(float)));
        block_counters();
        const std::vector<unsigned> tab = state_table(views, n_views);
        // The half-block form reads the int8 twin of the rows the products just took, the kept twin, generated rows lying row after row.
        const uint8_t* xq = nullptr;
        const float* xd = nullptr;
        if (form == 2) {
            const RowRun whole[1] = {{rows, 1}};
            const TwinPlanes twin = twin_of(mixed, rows, nin, true, twin_map(runs.n ? runs : RowRuns{whole, 1}, rows, nin), false);
            xq = twin.q, xd = twin.d;
        }
        StreamTwin t = stream_twin(d.out, rows, V, runs, sh.v_dim % 32 == 0);
        const DeltaStepArgs A{f32(d.out), f32(d.qkv.out), f32(d.conv_w), f32(mixed), bytes(d.alpha.weight.data), bytes(d.beta.weight.data), f32(d.alpha.out),
                              f32(d.beta.out), f32(d.a), f32(d.dt_bias), f32(Slice{&ss.layer(layer), 0}), (const unsigned*)pass_arg(tab.data(), tab.size() * sizeof(unsigned)),
                              f32(d.gate.out), f32(d.norm), (unsigned*)as_gpu<Api>(*delta_counter_).data(), (unsigned)C, (unsigned)sh.k_heads, (unsigned)Hv, (unsigned)nin,
                              ss.slot_floats(layer), size_mul(Hv, sh.matrix_floats()), (float)(1.0 / std::sqrt((double)sh.k_dim)), kL2NormEps, d.eps, 0u, t.q, t.d, t.s, t.level,
                              t.major, t.map, (unsigned)sh.k_dim, (unsigned)sh.v_dim, (const int8_t*)xq, xd, (unsigned)form, d.norm_gate == NormGate::sigmoid ? 1u : 0u};
        const Ruled r = plan(gpu_plan::Op::delta_step, kDeltaStepRows, delta_call(sh, views, n_views));
        const bool split = r.pick == gpu_plan::Pick::delta_split;
        const Kernel step = r.pick == gpu_plan::Pick::delta_row ? kDeltaStepRow : r.pick == gpu_plan::Pick::delta_row_two ? kDeltaStepRowOcc2 : split ? kDeltaStepSplit : kDeltaStep;
        const unsigned blocks = (unsigned)size_mul(size_mul(n_views, Hv), split ? sh.v_dim / 32 : size_t(1));
        if (form == 3) launch_writing(r, {{A.o, n}}, step, blocks, 1, Args(A));
        else launch_writing(r, {{A.o, n}, {A.ao, size_mul(rows, Hv)}, {A.bo, size_mul(rows, Hv)}}, step, blocks, 1, Args(A));
        keep(t.t, A.o, n);
    }
    // llmx_delta_step's limits: K and V heads up to kDeltaHead wide in multiples of 4, rows a view, views a launch and its (view, K head) counters.
    static constexpr size_t kDeltaHead = 128, kDeltaRows = 8, kDeltaViews = 64, kDeltaCounters = 4096;
    static_assert(kConvTaps == 4, "llmx_delta_step's conv takes four taps");
    // Whether every run is a generated row, as a call without runs is when it holds one row.
    static bool generated_rows(size_t rows, RowRuns runs) {
        bool generated = runs.n ? true : rows == 1;
        for (size_t r = 0; r < runs.n; ++r) generated = generated && runs.runs[r].extent == 1;
        return generated;
    }
    // Whether F32 products of `weight` over these rows take each row's one-row bits: no prompt row takes an F32 tile (product, half_product), whose alignment is assumed met.
    bool f32_rows_exact(const WeightView& weight, size_t nin, size_t rows, RowRuns runs, Dtype dtype) const {
        return prompt_tile(*type_kernels(quant::GGML_TYPE_F32), weight, nullptr, nullptr, nin, rows, runs, dtype) == kKernels || generated_rows(rows, runs);
    }
    // How llmx_delta_step takes alpha and beta (kernels/f32.gpu, DeltaStepArgs form): summed in-kernel in the order the base's products take, or, form 3, read from those products.
    // F32 rows that ask for no wide tile and the F32 class's Q8_0 rows take exact_sum, the int8 class's generated Q8_0 rows of an even block count the row kernel's half-block order, and every other type and class form 3.
    static int delta_form(const DeltaStep& d, size_t nin, size_t rows, RowRuns runs, Dtype dtype) {
        const uint32_t t = d.alpha.weight.type;
        if (d.beta.weight.type != t) return 3;
        if (t == quant::GGML_TYPE_F32) return d.alpha.weight.wide || d.beta.weight.wide ? 3 : 0;
        if (t != quant::GGML_TYPE_Q8_0) return 3;
        if (dtype == Dtype::f32 || dtype == Dtype::bf16) return 1;
        return dtype == Dtype::int8 && nin / 32 % 2 == 0 && generated_rows(rows, runs) ? 2 : 3;
    }
    // Whether a step has the shape llmx_delta_step holds (docs/src/backends-gpu.md, delta_step), with state rows on four-float boundaries.
    bool delta_holds(const DeltaStep& d, size_t nin, size_t rows, size_t layer, const StateView* views, size_t n_views, RowRuns runs, Dtype dtype) const {
        if (!nin || nin > UINT32_MAX || !n_views || n_views > kDeltaViews || !views[0].storage) return false;
        const StateStorage& ss = *views[0].storage;
        const StateShape& sh = ss.shape();
        const auto width = [](size_t w) { return w && w <= kDeltaHead && w % 4 == 0; };
        if (!width(sh.k_dim) || !width(sh.v_dim) || !sh.k_heads || sh.v_heads % sh.k_heads || size_mul(n_views, sh.k_heads) > kDeltaCounters) return false;
        size_t total = 0;
        for (size_t i = 0; i < n_views; ++i) {
            if (!views[i].nq || views[i].nq > kDeltaRows || views[i].storage != &ss) return false;
            total += views[i].nq;
        }
        if (total != rows || layer >= ss.layers() || ss.slot_floats(layer) % 4 || size_mul(sh.v_heads, sh.matrix_floats()) % 4) return false;
        // A block runs a view's rows in turn over a whole V head, or over 32 V columns where the split's row holds the step, so views of several rows need blocks for half the compute units.
        // Where the backend has the split, a step its row holds takes llmx_delta_step under --kernels generic, the twin of the split's bits.
        if (total > n_views && 2 * size_mul(n_views, sh.v_heads) < dev_.caps.compute_units &&
            !(kernels_[kDeltaStepSplit] && row_of(gpu_plan::Op::delta_step, delta_call(sh, views, n_views)).pick == gpu_plan::Pick::delta_split))
            return false;
        return d.alpha.rows == sh.v_heads && d.beta.rows == sh.v_heads && d.gate.rows == size_mul(sh.v_heads, sh.v_dim) && d.qkv.rows == sh.channels();
    }
    // A delta step's call: its (view, K head) pairs, K and V head widths and the most rows a view holds.
    // kFills says V blocks of 32 columns give half the compute units blocks where whole V heads do not, with a counter for every (view, head), and kPastUnits that whole V heads give more blocks than compute units.
    gpu_plan::Call delta_call(const StateShape& sh, const StateView* views, size_t n_views) const {
        size_t most = 0;
        for (size_t i = 0; i < n_views; ++i) most = std::max(most, views[i].nq);
        const size_t heads = size_mul(n_views, sh.v_heads), cu = dev_.caps.compute_units;
        const bool fills = 2 * heads < cu && 2 * size_mul(heads, sh.v_dim / 32) >= cu && size_mul(n_views, sh.k_heads + sh.v_heads) <= kDeltaCounters;
        return {{kAnyT, kAnyT, kAnyT}, size_mul(n_views, sh.k_heads), sh.k_dim, sh.v_dim, most, uint32_t((fills ? gpu_plan::kFills : 0) | (heads > cu ? gpu_plan::kPastUnits : 0))};
    }
    // The Flash-Next stream ops (kernels/f32.gpu), plain F32 outputs whose products make their own twins; every refusal comes before any launch.
    // Items whose products all run the norm inside them go three a launch of llmx_matmul_normed_f32 under normed_product:0; the rest run as single calls, in order.
    void group_rms_norm_items(const NormRows* items, size_t n, CSlice w, size_t rows, size_t groups, size_t dim, float eps, RowRuns runs) override {
        if (!groups || !dim || !std::isfinite(eps) || eps <= 0.0f) throw std::runtime_error(Api::prefix + "invalid grouped norm dimensions or epsilon");
        if (!rows) return;
        for (size_t i = 0; i < n;) {
            const size_t k = std::min<size_t>(3, n - i);
            NormPlan p[3];
            for (size_t j = 0; j < k; ++j) p[j] = norm_plan(items[i + j], w, rows, groups, dim);
            size_t m = 0;
            while (m < k && norm_inside(items + i, p, m, w, rows, groups * dim, runs)) ++m;
            const Ruled rule = m ? ask(gpu_plan::Op::normed_product, kNormedProductPlan, {{kF32T, kAnyT, kAnyT}, rows, groups * dim, items[i].into.nout, m}) : Ruled{};
            if (rule.pick == gpu_plan::Pick::norm_in_product) {
                normed_products(rule, items + i, p, m, w, rows, groups, dim, eps);
            } else {
                norm_rows(items[i], p[0], w, rows, groups, dim, eps, runs);
                m = 1;
            }
            i += m;
        }
    }
    // A grouped norm item checked against its shape: its pointers, source strides and extents.
    struct NormPlan {
        float* d = nullptr;
        const float *s = nullptr, *s2 = nullptr;
        CSlice rest;
        unsigned long long st = 0, st2 = 0;
        unsigned split = 0;
        size_t an = 0, bn = 0;
        bool in_place = false;
    };
    NormPlan norm_plan(const NormRows& it, CSlice w, size_t rows, size_t groups, size_t dim) {
        const Slice dst = it.dst;
        const CSlice src = it.src;
        const size_t width = size_mul(groups, dim), n = size_mul(rows, width), blocks = size_mul(rows, groups);
        const NormSource f = it.from.resolve(src, groups, width);
        if (f.split > groups || f.stride < size_mul(f.split, dim) || f.rest_stride < size_mul(groups - f.split, dim)) throw std::runtime_error(Api::prefix + "invalid grouped norm sources");
        NormPlan p;
        p.in_place = f.contiguous(src, groups, width) && dst.buffer == src.buffer && dst.offset == src.offset;
        // Each source's extent, rows stride floats apart.
        p.an = f.split ? size_add(size_mul(rows - 1, f.stride), f.split * dim) : 0;
        p.bn = f.split < groups ? size_add(size_mul(rows - 1, f.rest_stride), (groups - f.split) * dim) : 0;
        span(*dst.buffer, dst.offset * sizeof(float), size_mul(n, sizeof(float)));
        if (p.an) span(*src.buffer, src.offset * sizeof(float), size_mul(p.an, sizeof(float)));
        if (p.bn) span(*f.rest.buffer, f.rest.offset * sizeof(float), size_mul(p.bn, sizeof(float)));
        span(*w.buffer, w.offset * sizeof(float), size_mul(width, sizeof(float)));
        if (!p.in_place && ((p.an && overlaps(dst, n, src, p.an)) || (p.bn && overlaps(dst, n, f.rest, p.bn))))
            throw std::runtime_error(Api::prefix + "grouped norm output must be disjoint or exactly in place");
        if (overlaps(dst, n, w, width)) throw std::runtime_error(Api::prefix + "grouped norm output overlaps its weights");
        if (blocks > INT32_MAX || dim > UINT32_MAX || f.split > UINT32_MAX) throw std::runtime_error(Api::prefix + "a grouped norm past the launch's grid");
        p.d = f32(dst);
        p.s = p.an ? f32(src) : f32(f.rest);
        p.s2 = p.bn ? f32(f.rest) : p.s;
        p.rest = f.rest, p.st = f.stride, p.st2 = f.rest_stride, p.split = unsigned(f.split);
        return p;
    }
    // Whether item m's product runs the norm inside it beside items 0 to m - 1: up to kGroupRows rows that keep their one-row bits (f32_rows_exact), an F32 product the shared memory fits, item 0's nout and split.
    // Its y lies on the device apart from w, every other y and every source, since the launch reads them while it writes.
    bool norm_inside(const NormRows* items, const NormPlan* p, size_t m, CSlice w, size_t rows, size_t width, RowRuns runs) {
        const NormProduct& into = items[m].into;
        const size_t yn = size_mul(rows, into.nout);
        if (!into.weight.data.buffer || !rows || rows > kGroupRows || into.weight.type != quant::GGML_TYPE_F32 || !f32_rows_exact(into.weight, width, rows, runs, into.dtype) || width > kNormWidth ||
            !into.y.buffer || as_gpu<Api>(*into.y.buffer).host_ptr() || overlaps(into.y, yn, w, width) || (m && (into.nout != items[0].into.nout || p[m].split != p[0].split)))
            return false;
        for (size_t j = 0; j <= m; ++j) {
            const NormProduct& o = items[j].into;
            const size_t on = size_mul(rows, o.nout);
            if ((p[j].an && overlaps(into.y, yn, items[j].src, p[j].an)) || (p[j].bn && overlaps(into.y, yn, p[j].rest, p[j].bn))) return false;
            if (j < m && ((overlaps(o.y, on, into.y, yn)) || (p[m].an && overlaps(o.y, on, items[m].src, p[m].an)) || (p[m].bn && overlaps(o.y, on, p[m].rest, p[m].bn))))
                return false;
        }
        return true;
    }
    // Up to three items' products in one launch of llmx_matmul_normed_f32, blockIdx.y the item and blockIdx.z the row: every block forms its item's normed row in shared memory and leaves dst unwritten (kernels/f32.gpu).
    void normed_products(const Ruled& rule, const NormRows* items, const NormPlan* p, size_t n, CSlice w, size_t rows, size_t groups, size_t dim, float eps) {
        const size_t width = groups * dim, nout = items[0].into.nout;
        for (size_t i = 0; i < n; ++i) {
            check_weight(items[i].into.weight, width, "matrix", 1);
            check_grid(items[i].into.weight, width, nout, 1);
        }
        if (!nout) return;
        NormItems a{};
        uintptr_t bits = (uintptr_t)f32(w);
        for (size_t i = 0; i < n; ++i) {
            const NormProduct& into = items[i].into;
            span(*into.weight.data.buffer, into.weight.data.offset * sizeof(float), quant::row_bytes(into.weight.type, width, nout));
            span(*into.y.buffer, into.y.offset * sizeof(float), size_mul(size_mul(rows, nout), sizeof(float)));
            a.W[i] = bytes(into.weight.data), a.Y[i] = f32(into.y), a.src0[i] = p[i].s, a.src1[i] = p[i].s2, a.st[i] = p[i].st, a.st2[i] = p[i].st2;
            bits |= (uintptr_t)p[i].s | (uintptr_t)p[i].s2 | (uintptr_t)a.W[i];
            if (rows > 1) bits |= uintptr_t(p[i].st | p[i].st2) * sizeof(float);
        }
        a.w = f32(w), a.groups = unsigned(groups), a.dim = unsigned(dim), a.split = p[0].split, a.eps = eps;
        unsigned long long no = nout;
        const Args args(no, a);
        // At most 2 groups of up to kNormHeldSteps * 256 floats on aligned rows, every row's source on 16 bytes, take the held form, two waves a block (kernels/f32.gpu, normed_held).
        const bool held = dev_.caps.subgroup_size == 64 && groups <= 2 && dim % kThreads == 0 && dim / kThreads <= kNormHeldSteps && bits % 16 == 0;
        const size_t waves = held ? 2 : kThreads / dev_.caps.subgroup_size;
        const size_t yn = size_mul(rows, nout);
        launch_writing(took(rule), {{a.Y[0], yn}, {a.Y[1], n > 1 ? yn : 0}, {a.Y[2], n > 2 ? yn : 0}}, kMatmulNormedF32, (unsigned)((nout + waves - 1) / waves), unsigned(n), args, unsigned(rows),
                       held ? unsigned(2 * 64) : kThreads, held ? 0u : u32(size_mul(width, sizeof(float))));
        for (size_t i = 0; i < n; ++i) record_matrix_path(MatrixPath::f32);
    }
    // One item as the norm's own launch, then its product.
    void norm_rows(const NormRows& it, const NormPlan& p, CSlice w, size_t rows, size_t groups, size_t dim, float eps, RowRuns runs) {
        const size_t width = size_mul(groups, dim), n = size_mul(rows, width), blocks = size_mul(rows, groups);
        const float* wp = f32(w);
        StreamTwin t = stream_twin(it.dst, rows, width, runs, dim % 32 == 0);
        // Four values a thread only where every operand lies on 16 bytes and every source row stays there, since a slice's offset may be any float.
        int four = dim % 4 == 0 && p.st % 4 == 0 && p.st2 % 4 == 0 && ((uintptr_t)p.d | (uintptr_t)p.s | (uintptr_t)p.s2 | (uintptr_t)wp) % 16 == 0;
        // Slices of a group, each repeating its reduction, up to what gives four blocks a compute unit (Vulkan's split, fc6f53415); one in place, where a slice's writes would meet another's reads.
        const size_t fill = (4 * size_t(std::max(1u, dev_.caps.compute_units)) + blocks - 1) / blocks;
        const size_t slices = p.in_place ? 1 : std::max<size_t>(1, std::min((dim + 1023) / 1024, fill));
        const Ruled r = plan(gpu_plan::Op::group_norm, kGroupNormRows, {{kAnyT, kAnyT, kAnyT}, rows, dim, groups, 1, four && slices == 1 ? gpu_plan::kFills : 0u});
        if (r.pick == gpu_plan::Pick::group_norm_cached) {
            const Args cargs(p.d, p.s, p.s2, p.st, p.st2, p.split, wp, unsigned(groups), unsigned(dim), eps, t.q, t.d, t.s, t.level, t.map, t.major);
            launch_writing(r, {{p.d, n}}, kGroupRmsNormCached, (unsigned)blocks, 1, cargs);
        } else {
            const Args args(p.d, p.s, p.s2, p.st, p.st2, p.split, wp, unsigned(groups), unsigned(dim), eps, t.q, t.d, t.s, t.level, t.map, t.major, four);
            launch_writing(r, {{p.d, n}}, kGroupRmsNorm, (unsigned)blocks, (unsigned)slices, args);
        }
        keep(t.t, p.d, n);
        norm_product(it.dst, it.into, rows, width, runs);
    }
    void silu_scaled(Slice dst, CSlice src, size_t rows, size_t width, float scale, RowRuns runs) override {
        if (!width || !std::isfinite(scale)) throw std::runtime_error(Api::prefix + "invalid scaled SiLU dimensions or scale");
        if (!rows) return;
        const size_t n = size_mul(rows, width);
        for (const CSlice& v : {CSlice(dst), src}) span(*v.buffer, v.offset * sizeof(float), size_mul(n, sizeof(float)));
        if (overlaps(dst, n, src, n) && !(dst.buffer == src.buffer && dst.offset == src.offset)) throw std::runtime_error(Api::prefix + "scaled SiLU output must be disjoint or exactly in place");
        float* d = f32(dst);
        const float* s = f32(src);
        unsigned long long nn = n;
        StreamTwin t = stream_twin(dst, rows, width, runs);
        const Args args(d, s, nn, scale, t.q, t.d, t.s, t.level, t.map, t.major);
        launch_writing({{d, n}}, kSiluScaled, (unsigned)((n + kThreads - 1) / kThreads), 1, args);
        keep(t.t, d, n);
    }
    void mix_streams(Slice dst, CSlice src, CSlice gate, size_t rows, size_t streams, size_t dim, RowRuns runs) override {
        if (!streams || !dim) throw std::runtime_error(Api::prefix + "invalid stream mix dimensions");
        if (!rows) return;
        const size_t n = size_mul(rows, size_mul(streams, dim)), out_n = size_mul(rows, dim);
        span(*dst.buffer, dst.offset * sizeof(float), size_mul(out_n, sizeof(float)));
        for (const CSlice& v : {src, gate}) span(*v.buffer, v.offset * sizeof(float), size_mul(n, sizeof(float)));
        if (overlaps(dst, out_n, src, n) || overlaps(dst, out_n, gate, n)) throw std::runtime_error(Api::prefix + "stream mix output must be disjoint from its inputs");
        if (streams > UINT32_MAX || dim > UINT32_MAX) throw std::runtime_error(Api::prefix + "a stream mix past 32-bit streams or widths");
        float* d = f32(dst);
        const float* s = f32(src);
        const float* g = f32(gate);
        unsigned long long nn = out_n;
        unsigned st = (unsigned)streams, dm = (unsigned)dim;
        StreamTwin t = stream_twin(dst, rows, dim, runs);
        const bool aligned = (!t.level || dim % 32 == 0) && ((uintptr_t)d | (uintptr_t)s | (uintptr_t)g) % 16 == 0;
        const Ruled r = plan(gpu_plan::Op::stream_mix, kStreamMixRows, {{kAnyT, kAnyT, kAnyT}, rows, dim, streams, 1, aligned ? gpu_plan::kFills : 0u});
        if (r.pick == gpu_plan::Pick::stream_mix_four) {
            const Args fargs(d, s, g, st, dm, t.q, t.d, t.s, t.level, t.map, t.major);
            launch_writing(r, {{d, out_n}}, kMixStreamsFour, (unsigned)((dim / 4 + kThreads - 1) / kThreads), (unsigned)rows, fargs);
        } else {
            const Args args(d, s, g, nn, st, dm, t.q, t.d, t.s, t.level, t.map, t.major);
            launch_writing(r, {{d, out_n}}, kMixStreams, (unsigned)((out_n + kThreads - 1) / kThreads), 1, args);
        }
        keep(t.t, d, out_n);
    }
    // The hyper-connection mix as persistent launches (kernels/int16.gpu, llmx_hc_mix) for generated rows over 8-bit activations on a 64-lane wave, up to 8 columns a launch; the chain of ops otherwise.
    // A column gives the one-column launch's bits in any build, so verify rows mix as the decode row would; on a shape the entry fits, every generated row follows the entry rule (entry, entry_rows).
    void hyper_mix(Slice out, CSlice x, const HyperMix& m, size_t rows, size_t streams, size_t dim, size_t low_rank, float eps, RowRuns runs, Dtype dtype) override {
        const bool inj = m.inject.data.buffer != nullptr;
        const size_t width = streams * dim;
        bool generated = runs.n ? rows > 0 : rows == 1;
        for (size_t r = 0; r < runs.n; ++r) generated = generated && runs.runs[r].extent == 1;
        // Q8_0 and Q4_K rows mix at int8 alone; the f16 class keeps the chain (docs/src/backends-gpu.md).
        const bool q8 = m.down.type == quant::GGML_TYPE_Q8_0;
        bool fits = dtype == Dtype::int8 && dev_.caps.subgroup_size == 64 && streams && dim % 32 == 0 && low_rank && low_rank % 32 == 0 &&
                    low_rank <= 512 && size_mul(width, gpu_shape::kHcQ8Rows) <= INT32_MAX && std::isfinite(eps) && eps > 0.0f && hc_rows(m.down.type, m.up.type, width, low_rank) &&
                    (!inj || m.inject.type == quant::GGML_TYPE_F32) && m.down.data.buffer && m.up.data.buffer && file_rows({m.down.data, m.up.data});
        if (fits)
            for (const CSlice& v : {CSlice(out), x, m.norm, CSlice(m.normed), CSlice(m.low), CSlice(m.gates), inj ? CSlice(m.inject_gates) : x})
                if (!v.buffer || as_gpu<Api>(*v.buffer).host_ptr()) fits = false;
        // A launch of n columns is ceil(low rank / 4) down blocks and a block an inject output of a column.
        const auto grid = [&](size_t n) { return (unsigned)((low_rank + 3) / 4 + (inj ? streams * n : 0)); };
        // One Q8_0 column of four streams of at most 2048 with an inject and a low rank of at most 256 takes llmx_hc_mix_q8, with llmx_hc_mix's bits, and 2 to 128 such columns one llmx_hc_mix_q8c (kernels/int16.gpu, hc_mix_q8 and hc_mix_q8c).
        const uint16_t hc_flags = (uint16_t)((inj ? gpu_plan::kInject : 0) | (dtype == Dtype::int8 ? gpu_plan::kInt8 : 0));
        const auto hc_pick = [&](size_t n) { return ask(gpu_plan::Op::hyper_mix, kHcMixRows, {{(int)m.down.type, kAnyT, kAnyT}, streams, dim, low_rank, n, hc_flags}); };
        const bool hc_q8_fits = hc_pick(1).pick == gpu_plan::Pick::hc_mix_q8;
        const size_t per_launch = hc_q8_fits ? gpu_shape::kHcQ8Rows : kHcColumns;
        // A launch of n columns runs the kernel of the row that takes n; where none does, kKernels, the call runs the chain.
        const auto build = [&](size_t n) {
            switch (hc_pick(n).pick) {
                case gpu_plan::Pick::hc_mix_q8c: return kHcMixQ8C;
                case gpu_plan::Pick::hc_mix_q8: return kHcMixQ8;
                case gpu_plan::Pick::hc_mix: return kHcMix;
                case gpu_plan::Pick::hc_mix8: return kHcMix8;
                case gpu_plan::Pick::hc_mix_q4k: return kHcMixQ4K;
                case gpu_plan::Pick::hc_mix8_q4k: return kHcMix8Q4K;
                default: return kKernels;
            }
        };
        // llmx_hc_mix_q8c splits an inject output's values over 4 blocks while the grid stays within two blocks a compute unit, else over 2 while it is resident (kernels/int16.gpu, hc_q8c_part).
        // Otherwise its stream blocks loop over the column roles, so its grid stops at the resident blocks, which hold at least its two-column grid.
        const auto bgrid = [&](size_t n) {
            if (!hc_q8_fits || n == 1) return grid(n) + (hc_q8_fits ? gpu_shape::kHcQ8NormBlocks : 0u);
            const size_t held = resident(hc_per_cu_[10], kHcMixQ8C), part = grid(n) - grid(0);
            if (grid(0) + part * 4 <= std::min(held, 2 * size_t(dev_.caps.compute_units))) return (unsigned)(grid(0) + part * 4);
            if (grid(0) + part * 2 <= held) return (unsigned)(grid(0) + part * 2);
            return (unsigned)std::min<size_t>(grid(n), std::max<size_t>(grid(2), held));
        };
        // A shape the entry fits mixes every generated row under the entry rule, whatever the rows in the call, so a row's bits never depend on them.
        const bool entry_rule = fits && q8 && entry_fits(streams, dim, low_rank, inj);
        if (entry_rule && !generated && std::any_of(runs.runs, runs.runs + runs.n, [](const RowRun& r) { return r.extent == 1; })) {
            mix_by_class(out, x, m, streams, dim, low_rank, eps, runs, dtype);
            return;
        }
        fits = fits && generated;
        const auto hc_wide_q8 = [&](size_t n) { return hc_pick(n).pick == gpu_plan::Pick::hc_wide_q8; };
        if (fits && !entry_rule)
            for (size_t left = rows; left && fits;) {
                const size_t n = std::min(left, per_launch);
                left -= n;
                if (!hc_wide_q8(n)) fits = build(n) != kKernels && hc_resident(build(n), bgrid(n));
            }
        if (!fits) {
            Backend::hyper_mix(out, x, m, rows, streams, dim, low_rank, eps, runs, dtype);
            return;
        }
        span(*out.buffer, out.offset * sizeof(float), size_mul(rows, dim * sizeof(float)));
        for (const CSlice& v : {x, CSlice(m.normed), CSlice(m.gates)}) span(*v.buffer, v.offset * sizeof(float), size_mul(rows, width * sizeof(float)));
        span(*m.norm.buffer, m.norm.offset * sizeof(float), width * sizeof(float));
        span(*m.low.buffer, m.low.offset * sizeof(float), size_mul(rows, low_rank * sizeof(float)));
        span(*m.down.data.buffer, m.down.data.offset * sizeof(float), quant::row_bytes(m.down.type, width, low_rank));
        span(*m.up.data.buffer, m.up.data.offset * sizeof(float), quant::row_bytes(m.up.type, low_rank, width));
        if (inj) {
            span(*m.inject.data.buffer, m.inject.data.offset * sizeof(float), size_mul(streams, width) * sizeof(float));
            span(*m.inject_gates.buffer, m.inject_gates.offset * sizeof(float), size_mul(rows, streams * sizeof(float)));
        }
        if (entry_rule) {
            entry_mixes_ = true;
            const gpu_plan::Call ec{{(int)m.down.type, kAnyT, kAnyT}, streams, dim, low_rank, 1, hc_flags};
            const bool held = rows == 1 && pending_ && pending_->inject && pending_->dst == f32(x) && (!pending_->take || pending_->take->members == 2);
            const Ruled er = held ? ask(gpu_plan::Op::hyper_entry, kHcEntryPlan, ec) : Ruled{};
            if (er.pick == gpu_plan::Pick::hc_entry) entry(out, x, m, streams, dim, low_rank, eps, runs, er);
            else entry_rows(out, x, m, rows, streams, dim, low_rank, eps, runs, ec);
            return;
        }
        // The launch's scratch: the two barrier counters first, which the allocation zeroes and every launch leaves at zero, then each stream's root, the twin's scales and the twin, for a launch's columns.
        // The counters keep their offset whatever the shape, so a launch on scratch a wider mix used reads zeros there, never that mix's twin bytes.
        const HcLayout hl = hc_layout(std::min(rows, per_launch), streams, width);
        const size_t rr_at = hl.rr_at, nd_at = hl.nd_at, nq_at = hl.nq_at, need = hl.need;
        // A K-quant row's cluster, the generic rows' (row_cluster), so a fused row keeps their bits; Q8_0's half-block rows take none.
        const unsigned dcl = q8 ? 0 : row_cluster(*type_kernels(m.down.type)->twin, width), ucl = q8 ? 0 : row_cluster(*type_kernels(m.up.type)->twin, low_rank);
        // The shape llmx_hc_join takes (kernels/int16.gpu, hc_mix_fused): one row whose pending join, the inject and a pair's take, it runs before its norm with their bits.
        // A Q8_0 column llmx_hc_mix_q8 takes joins in its stream blocks (llmx_hc_join_q8), a stream's values a thread's kHcJoinA.
        const Kernel jk = q8 ? kHcJoinQ8 : kHcJoinQ4K;
        const Ruled join_rule = ask(gpu_plan::Op::hyper_join, kHcJoinRows, {{(int)m.down.type, kAnyT, kAnyT}, streams, dim, low_rank, 1, hc_flags});
        const bool joins = q8 ? join_rule.pick == gpu_plan::Pick::hc_join_q8 && hc_resident(jk, bgrid(1))
                              : join_rule.pick == gpu_plan::Pick::hc_join_q4k && dcl == 32 && ucl == 8 && low_rank / type_kernels(m.up.type)->twin->block_values * type_kernels(m.up.type)->twin->row_lanes <= 8 &&
                                    grid(1) >= 4 && hc_resident(jk, grid(1));
        if (joins) { if (!q8) entry_mixes_ = true; join_dim_ = dim; }
        std::optional<Pending> jp;
        if (joins && rows == 1 && pending_ && pending_->inject && pending_->dst == f32(x) && pending_->streams == streams && pending_->dim == dim && (!pending_->take || (!q8 && pending_->take->members == 2))) {
            // The pending join leaves before the allocation, whose held fill would issue it first and leave the launch nothing to take.
            jp = pending_;
            pending_.reset();
        }
        // Generated rows' pending inject (inject_streams), which one llmx_hc_mix_q8c launch of all the rows takes into its stream blocks.
        if (hc_q8_fits && rows >= 2 && rows <= per_launch && pending_ && pending_->inject && !pending_->take && pending_->rows == rows && pending_->dst == f32(x) &&
            pending_->streams == streams && pending_->dim == dim) {
            jp = pending_;
            pending_.reset();
        }
        if (!hc_scratch_ || hc_scratch_->size() < need) {
            try {
                hc_scratch_ = alloc(need, Memory::device);
            } catch (...) {
                if (jp) pending_ = jp;
                throw;
            }
        }
        uint8_t* sc = (uint8_t*)as_gpu<Api>(*hc_scratch_).data();
        forget_twins();
        // The output's twin in the launch's class, row after row, at int8.
        StreamTwin t = stream_twin(out, rows, dim, runs);
        if (t.major || t.level != 2) t = {};
        for (size_t at = 0; at < rows;) {
            const size_t n = std::min(rows - at, per_launch);
            const HcMix a{f32(x) + at * width, f32(m.norm), bytes(m.down.data), inj ? f32(m.inject.data) : nullptr, bytes(m.up.data), f32(m.normed) + at * width,
                          (signed char*)(sc + nq_at), (float*)(sc + nd_at), f32(m.low) + at * low_rank, inj ? f32(m.inject_gates) + at * streams : nullptr,
                          f32(m.gates) + at * width, f32(out) + at * dim, t.q ? (signed char*)t.q + at * dim : nullptr, t.q ? t.d + at * dim / 32 : nullptr,
                          (float*)(sc + rr_at), (unsigned*)sc, (unsigned)streams, (unsigned)dim, (unsigned)low_rank, (unsigned)n, eps, 1.0f / float(streams), dcl, ucl};
            const Ruled mixed = hc_pick(n);
            // A row counts where the mix launches under it; a join launches under its own.
            if (mixed.pick == gpu_plan::Pick::hc_wide_q8 || build(n) == kHcMixQ8C || !jp) took(mixed);
            if (mixed.pick == gpu_plan::Pick::hc_wide_q8) {
                const unsigned ys = n >= 32 ? 8u : 4u;
                launch(mixed, kHcWidePrep, (unsigned)(streams * n), 1, Args(HcRows{a, jp ? jp->block : nullptr, jp ? jp->gate : nullptr, jp ? jp->dst : nullptr}));
                launch(mixed, kHcWideInjg, (unsigned)n, 1, Args(a));
                launch(mixed, kHcWideDown, (unsigned)((low_rank + 3) / 4), ys, Args(a));
                launch(mixed, kHcWideUpMix, (unsigned)(dim / 32), ys, Args(a), 1, 512);
            } else if (build(n) == kHcMixQ8C) {
                launch(mixed, kHcMixQ8C, bgrid(n), 1, Args(HcRows{a, jp ? jp->block : nullptr, jp ? jp->gate : nullptr, jp ? jp->dst : nullptr}));
            } else if (jp && q8) {
                launch(took(join_rule), kHcJoinQ8, bgrid(n), 1, Args(HcRows{a, jp->block, jp->gate, jp->dst}));
            } else if (jp) {
                const TakeDesc* k = jp->take ? &*jp->take : nullptr;
                const HcJoin j{a, k ? k->own : jp->block, jp->gate, jp->dst, k ? k->peers : nullptr, k ? k->half_at : 0, k ? k->cap : 0, k ? k->timeout : 0, k ? k->tick : 0, k ? 2u : 1u, k ? (unsigned)k->rank : 0u};
                launch(took(join_rule), jk, grid(n), 1, Args(j));
                if (k) take_status_ = k->status;
            } else {
                launch(mixed, build(n), bgrid(n), 1, Args(a));
            }
            at += n;
        }
        keep(t.t, f32(out), rows * dim);
    }
    // The kernel's argument, laid out as kernels/int16.gpu's HcMix.
    struct HcMix {
        const float* x;
        const float* norm_w;
        const uint8_t* down;
        const float* inj;
        const uint8_t* up;
        float* normed;
        signed char* nq;
        float* nd;
        float* low;
        float* injg;
        float* gates;
        float* out;
        signed char* oq;
        float* od;
        float* rr;
        unsigned* bar;
        unsigned streams, dim, lowr, cols;
        float eps, scale;
        unsigned dcl, ucl;
    };
    static_assert(offsetof(HcMix, streams) == 16 * sizeof(void*) && sizeof(HcMix) == 16 * sizeof(void*) + 8 * 4, "HcMix mirrors the kernel's argument");
    // The joining mix's argument, laid out as kernels/int16.gpu's HcJoin.
    struct HcJoin {
        HcMix m;
        const float* blk;
        const float* gin;
        float* xw;
        const void* peers;
        unsigned long long half_at, cap, timeout, tick;
        unsigned members, rank;
    };
    static_assert(offsetof(HcJoin, blk) == sizeof(HcMix) && offsetof(HcJoin, half_at) == sizeof(HcMix) + 4 * sizeof(void*) && sizeof(HcJoin) == sizeof(HcMix) + 4 * sizeof(void*) + 40, "HcJoin mirrors the kernel's argument");
    // The multi-column mix's argument, laid out as kernels/int16.gpu's HcRows: the pending inject's block and gates and the streams it writes, null for none.
    struct HcRows {
        HcMix m;
        const float* blk;
        const float* gin;
        float* xw;
    };
    static_assert(offsetof(HcRows, blk) == sizeof(HcMix) && sizeof(HcRows) == sizeof(HcMix) + 3 * sizeof(void*), "HcRows mirrors the kernel's argument");
    // Whether the fused mix takes down and up rows of these types: both Q8_0, or both Q4_K in whole blocks with the up row's cluster on 16 lanes (kernels/int16.gpu, hc_mix's lane_row).
    bool hc_rows(uint32_t down, uint32_t up, size_t width, size_t low) const {
        if (down != up) return false;
        // The chain's int8 rows take the half-block order, the fused mix's, only at an even block count (matmul's form), so an odd count in either product runs the chain.
        if (down == quant::GGML_TYPE_Q8_0) return width / 32 % 2 == 0 && low / 32 % 2 == 0;
        if (down != quant::GGML_TYPE_Q4_K) return false;
        const TwinKernels& tk = *type_kernels(down)->twin;
        return width % tk.block_values == 0 && low % tk.block_values == 0 && row_cluster(tk, low) <= 16 && row_cluster(tk, width) <= 64;
    }
    // The workgroups of build k the device holds at once: its occupancy a compute unit, read once into `per_cu`, times the units.
    size_t resident(int& per_cu, int k) {
        if (per_cu < 0) {
            // HIP finds the module's function through the calling thread's device, which another backend's call may have changed.
            Api::check(Api::set_device(dev_.index), "set_device");
            Api::check(Api::occupancy(&per_cu, kernels_[k], kThreads, 0), "occupancy");
        }
        return size_t(per_cu) * dev_.caps.compute_units;
    }
    // Whether a grid of the build is resident at once, which its barriers need; a grid past it is said once and runs the chain.
    bool hc_resident(int k, unsigned grid) {
        const size_t i = k == kHcMix ? 0 : k == kHcMix8 ? 1 : k == kHcEntry ? 2 : k == kHcEntryRows ? 3 : k == kHcMixQ4K ? 4 : k == kHcMix8Q4K ? 5 : k == kHcJoinQ4K ? 6 : k == kHcMixQ8 ? 8 : k == kHcJoinQ8 ? 9 : k == kHcMixQ8C ? 10 : k == kHcEntryRow ? 11 : 7;
        const bool ok = size_t(grid) <= resident(hc_per_cu_[i], k);
        if (!ok)
            fell_back(Fallback::hc_resident, [&] {
                return "the hyper-connection mix's " + std::to_string(grid) + " workgroups exceed the " + std::to_string(hc_per_cu_[i]) + " a compute unit times " + std::to_string(dev_.caps.compute_units) +
                       " units resident on " + identity() + "; it runs as separate launches";
            });
        return ok;
    }
    // The pending inject and the mix after it as one launch (kernels/int16.gpu, llmx_hc_entry), on a shape whose grid of streams * dim / 1280 * low / 32 blocks is resident.
    // The scratch holds the two barrier counters first, zero between launches, then the down, square and inject partials.
    static constexpr size_t kEntryGroup = 1280;   // kernels/int16.gpu, kEntGroup
    bool entry_fits(size_t streams, size_t dim, size_t low, bool inj) {
        if (streams > 8 || dim % kEntryGroup || low % 64 || low > 512 || (inj && streams > low / 32 - 1)) return false;
        const size_t nb = streams * (dim / 1280) * (low / 32);
        return nb <= UINT32_MAX && (dim / 32 + nb - 1) / nb * streams * 32 <= 512 && hc_resident(kHcEntry, (unsigned)nb) && hc_resident(kHcEntryRows, (unsigned)nb) && hc_resident(kHcEntryRow, (unsigned)nb);
    }
    // A call of generated rows beside prompt runs, on a shape the entry fits: each stretch of one class mixes alone, the generated rows under the entry rule and the prompt runs by the chain.
    void mix_by_class(Slice out, CSlice x, const HyperMix& m, size_t streams, size_t dim, size_t low, float eps, RowRuns runs, Dtype dtype) {
        const size_t width = streams * dim;
        const bool inj = m.inject.data.buffer != nullptr;
        size_t at = 0;
        for (size_t r = 0; r < runs.n;) {
            const bool gen = runs.runs[r].extent == 1;
            size_t e = r;
            while (e < runs.n && (runs.runs[e].extent == 1) == gen) ++e;
            std::vector<RowRun> part(runs.runs + r, runs.runs + e);
            for (RowRun& p : part) p.end -= at;
            const size_t n = part.back().end;
            HyperMix s = m;
            s.normed.offset += at * width, s.low.offset += at * low, s.gates.offset += at * width;
            if (inj) s.inject_gates.offset += at * streams;
            hyper_mix({out.buffer, out.offset + at * dim}, {x.buffer, x.offset + at * width}, s, n, streams, dim, low, eps, {part.data(), part.size()}, dtype);
            at += n;
            r = e;
        }
    }
    static constexpr size_t kEntryColumns = 8;   // llmx_hc_entry_rows' rows, kEntCols in kernels/int16.gpu
    static constexpr size_t kEntryArena = 7168;   // the floats of its LDS arena, kEntArena in kernels/int16.gpu
    // The scratch of a launch of n rows: the two barrier counters, then each row's down, square and inject partials; both builds take kEntryColumns' size, so the buffer is made once.
    static size_t entry_need(size_t n, size_t streams, size_t dim, size_t low) {
        const size_t ng = streams * (dim / kEntryGroup);
        return 64 + n * (ng * low + ng + ng * streams) * sizeof(float);
    }
    void entry_scratch(size_t need) {
        if (!hc_entry_scratch_ || hc_entry_scratch_->size() < need) hc_entry_scratch_ = alloc(need, Memory::device);
    }
    // Rows the inject already ran on, each with the one-row entry's bits: under hyper_entry:1 llmx_hc_entry_rows takes 2 to kEntryColumns rows a launch, as many as its arena holds, and llmx_hc_entry_row one otherwise.
    void entry_rows(Slice out, CSlice x, const HyperMix& m, size_t rows, size_t streams, size_t dim, size_t low, float eps, RowRuns runs, gpu_plan::Call ec) {
        const bool inj = m.inject.data.buffer != nullptr;
        const size_t width = streams * dim, nb = streams * (dim / kEntryGroup) * (low / 32);
        entry_scratch(entry_need(kEntryColumns, streams, dim, low));
        uint8_t* sc = (uint8_t*)as_gpu<Api>(*hc_entry_scratch_).data();
        forget_twins();
        StreamTwin t = stream_twin(out, rows, dim, runs);
        if (t.major || t.level == 1) t = {};
        const size_t per = low / 4 + low / 32 + streams * 32 * (low / 64) + streams * 32;
        for (size_t at = 0; at < rows;) {
            ec.cols = std::min({rows - at, kEntryColumns, kEntryArena / per});
            const Ruled er = ec.cols > 1 ? ask(gpu_plan::Op::hyper_entry, kHcEntryPlan, ec) : Ruled{};
            const size_t n = er.pick == gpu_plan::Pick::hc_entry_rows ? ec.cols : 1;
            const HcEntry a{const_cast<float*>(f32(x)) + at * width, nullptr, nullptr, f32(m.norm), bytes(m.down.data), bytes(m.up.data), inj ? f32(m.inject.data) : nullptr, (float*)(sc + 64),
                            f32(m.low) + at * low, inj ? f32(m.inject_gates) + at * streams : nullptr, f32(out) + at * dim, t.q ? (signed char*)t.q + at * dim : nullptr,
                            t.q ? t.d + at * dim / 32 : nullptr, (unsigned*)sc, nullptr, 0, 0, 0, 0, (unsigned)streams, (unsigned)dim, (unsigned)low, 1u, 0u, (unsigned)n, eps,
                            1.0f / float(streams)};
            if (n > 1) launch(took(er), kHcEntryRows, (unsigned)nb, 1, Args(a));
            else launch(kHcEntryRow, (unsigned)nb, 1, Args(a));
            at += n;
        }
        keep(t.t, f32(out), rows * dim);
    }
    void entry(Slice out, CSlice x, const HyperMix& m, size_t streams, size_t dim, size_t low, float eps, RowRuns runs, const Ruled& rule) {
        const bool inj = m.inject.data.buffer != nullptr;
        const size_t nb = streams * (dim / kEntryGroup) * (low / 32), need = entry_need(kEntryColumns, streams, dim, low);
        // The pending join leaves before the allocation, whose held fill would issue it first and leave the launch nothing to take.
        const Pending p = *pending_;
        pending_.reset();
        if (!hc_entry_scratch_ || hc_entry_scratch_->size() < need) {
            try {
                entry_scratch(need);
            } catch (...) {
                pending_ = p;
                throw;
            }
        }
        uint8_t* sc = (uint8_t*)as_gpu<Api>(*hc_entry_scratch_).data();
        forget_twins();
        StreamTwin t = stream_twin(out, 1, dim, runs);
        if (t.major || t.level == 1) t = {};
        // With a pending take, the block is this member's own partial and the kernel adds its peer's from the staging half the push filled.
        const TakeDesc* k = p.take ? &*p.take : nullptr;
        const HcEntry a{p.dst, k ? k->own : p.block, p.gate, f32(m.norm), bytes(m.down.data), bytes(m.up.data), inj ? f32(m.inject.data) : nullptr, (float*)(sc + 64), f32(m.low),
                        inj ? f32(m.inject_gates) : nullptr, f32(out), t.q ? (signed char*)t.q : nullptr, t.q ? t.d : nullptr, (unsigned*)sc, k ? k->peers : nullptr,
                        k ? k->half_at : 0, k ? k->cap : 0, k ? k->timeout : 0, k ? k->tick : 0, (unsigned)streams, (unsigned)dim, (unsigned)low, k ? 2u : 1u, k ? (unsigned)k->rank : 0u,
                        1u, eps, 1.0f / float(streams)};
        launch(took(rule), kHcEntry, (unsigned)nb, 1, Args(a));
        if (k) take_status_ = k->status;
        keep(t.t, f32(out), dim);
    }
    // The kernel's argument, laid out as kernels/int16.gpu's HcEntry.
    struct HcEntry {
        float* x;
        const float* blk;
        const float* gin;
        const float* nw;
        const uint8_t* down;
        const uint8_t* up;
        const float* inj;
        float* part;
        float* low;
        float* injg;
        float* out;
        signed char* oq;
        float* od;
        unsigned* bar;
        const void* peers;
        unsigned long long half_at, cap, timeout, tick;
        unsigned streams, dim, lowr, members, rank, cols;
        float eps, scale;
    };
    static_assert(offsetof(HcEntry, half_at) == 15 * sizeof(void*) && offsetof(HcEntry, streams) == 15 * sizeof(void*) + 32 && offsetof(HcEntry, scale) == 15 * sizeof(void*) + 60,
                  "HcEntry mirrors the kernel's argument");
    // A one-shot sum's take, recorded by its collective after the push (collective_core.hpp, pushed): llmx_group_sum's arguments and the launch's blocks.
    struct TakeDesc {
        const void* peers;
        const float* own;
        float* out;
        unsigned long long n, cap, half_at, timeout, tick;
        int members, rank, flags;
        unsigned blocks;
        unsigned* status;   // the member's status word in the collective's host memory, set where the take's launch fails so its next sum turns conservative
        bool whole = false;   // the push is held too: the next ring convolution of `out` runs both (conv_ring), else the whole one-shot launches as llmx_group_sum
    };
    // The join held until the next operation, which issues it first, unless the mix after it takes it (entry): a sum's take, a generated row's inject, or the take and the inject of its sum.
    struct Pending {
        std::optional<TakeDesc> take;
        bool inject;
        float* dst;
        const float* block;
        const float* gate;
        unsigned streams, dim;
        unsigned rows = 1;   // an inject's rows; more than one only for the multi-column mix to fold (hyper_mix)
    };
    std::optional<Pending> pending_;
    // A take's slots are armed again only by the take, so a flush that drops a held take turns its collective conservative (flush).
    unsigned* take_status_ = nullptr;
    void materialize() {
        if (!pending_) return;
        const Pending p = *pending_;
        pending_.reset();
        if (p.take) {
            const TakeDesc& k = *p.take;
            // A whole sum goes to the stream as it is held, as its peers' do (GpuCollective::summed); one whose launch throws stays pending, so it is not lost to a peer that waits for it.
            flush_held_ = k.whole;
            take_status_ = k.status;
            try {
                launch(k.whole ? kGroupSum : kGroupTake, k.blocks, 1, Args(k.peers, k.own, k.out, k.n, k.cap, k.members, k.rank, k.flags, k.timeout, k.tick));
            } catch (...) {
                flush_held_ = false;
                if (k.whole) pending_ = p;
                throw;
            }
        }
        if (p.inject) launch_inject(p.dst, p.block, p.gate, p.rows, p.streams, p.dim);
    }
    // One stream injection launch: multi-row 16-byte aligned prompts take llmx_inject_streams_four via stream_inject:0, one-row decode keeps llmx_inject_streams.
    void launch_inject(float* d, const float* b, const float* g, size_t rows, size_t streams, size_t dim) {
        const bool aligned = ((uintptr_t)d | (uintptr_t)b) % 16 == 0;
        const Ruled r = plan(gpu_plan::Op::stream_inject, kStreamInjectRows, {{kAnyT, kAnyT, kAnyT}, rows, dim, streams, 1, aligned ? gpu_plan::kFills : 0u});
        const Args args(d, b, g, (unsigned)streams, (unsigned)dim);
        if (r.pick == gpu_plan::Pick::stream_inject_four)
            launch(r, kInjectStreamsFour, (unsigned)((dim / 4 + kThreads - 1) / kThreads), (unsigned)rows, args);
        else
            launch(r, kInjectStreams, (unsigned)(rows * streams * ((dim + kThreads - 1) / kThreads)), 1, args);
    }
    // The collective's take, held as the pending join after every member's push went to its stream.
    void pend_take(const TakeDesc& k) {
        materialize();
        // A whole sum writes its rows wherever it runs, so no twin of them is kept past it.
        if (k.whole) forget_twins();
        pending_ = Pending{k, false, nullptr, nullptr, nullptr, 0, 0};
        opened_ = true;
    }
    BufferPtr hc_scratch_, hc_entry_scratch_, topk_work_;
    int hc_per_cu_[12] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
    // The dim whose generated row's pending join the fused K mix takes (hyper_mix), 0 for none: the collective holds such a row's take and inject_streams its inject.
    size_t join_dim_ = 0;
    // Whether a generated row's mix here fits the entry, so a row's sum in place holds its take for one (GpuCollective::sum_in_place); a backend no mix reaches keeps one launch a sum.
    bool entry_mixes_ = false;
    bool flush_held_ = false;   // the operation just held is a whole sum, flushed by hold at once
    int conv_sum_per_cu_ = -1, conv_mix_per_cu_ = -1, select_coop_per_cu_ = -1;
    // The rows the last one-shot sum in place here wrote, and whether a ring convolution has read such rows next, so a member's later sums hold for one (GpuCollective::sum_in_place); a backend no such convolution reaches keeps one launch a sum.
    const float* summed_out_ = nullptr;
    bool conv_sums_ = false;
    void inject_streams(Slice dst, CSlice block, CSlice gate, size_t rows, size_t streams, size_t dim) override {
        if (!streams || !dim) throw std::runtime_error(Api::prefix + "invalid stream injection dimensions");
        if (!rows) return;
        const size_t n = size_mul(rows, size_mul(streams, dim)), bn = size_mul(rows, dim), gn = size_mul(rows, streams);
        span(*dst.buffer, dst.offset * sizeof(float), size_mul(n, sizeof(float)));
        span(*block.buffer, block.offset * sizeof(float), size_mul(bn, sizeof(float)));
        span(*gate.buffer, gate.offset * sizeof(float), size_mul(gn, sizeof(float)));
        if (overlaps(dst, n, block, bn) || overlaps(dst, n, gate, gn) || overlaps(block, bn, gate, gn)) throw std::runtime_error(Api::prefix + "stream injection operands must be disjoint");
        const size_t chunks = (dim + kThreads - 1) / kThreads;
        if (gn > INT32_MAX / chunks || dim > UINT32_MAX) throw std::runtime_error(Api::prefix + "a stream injection past the launch's grid");
        float* d = f32(dst);
        const float* b = f32(block);
        const float* g = f32(gate);
        unsigned st = (unsigned)streams, dm = (unsigned)dim;
        // A generated row's inject waits for the mix after it, which may take it into one launch (entry); any other operation issues it first.
        if (rows == 1 && streams <= 8 && (dim % 1280 == 0 || dim == join_dim_) && !as_gpu<Api>(*dst.buffer).host_ptr() && !as_gpu<Api>(*block.buffer).host_ptr() && !as_gpu<Api>(*gate.buffer).host_ptr()) {
            // The take of the sum this inject reads joins it, so the mix after may take both.
            std::optional<TakeDesc> take;
            if (pending_ && pending_->take && !pending_->take->whole && !pending_->inject && pending_->take->out == b && pending_->take->n == dm) {
                take = pending_->take;
                pending_.reset();
            }
            materialize();
            forget_twins();
            pending_ = Pending{take, true, d, b, g, st, dm};
            opened_ = true;
            return;
        }
        // Generated rows at the width llmx_hc_mix_q8c joins wait the same way, for the multi-column mix to inject in its stream blocks (hyper_mix).
        if (rows >= 2 && rows <= gpu_shape::kHcQ8Rows && streams == 4 && dim == join_dim_ && !as_gpu<Api>(*dst.buffer).host_ptr() && !as_gpu<Api>(*block.buffer).host_ptr() &&
            !as_gpu<Api>(*gate.buffer).host_ptr()) {
            materialize();
            forget_twins();
            pending_ = Pending{std::nullopt, true, d, b, g, st, dm, (unsigned)rows};
            opened_ = true;
            return;
        }
        launch_inject(d, b, g, rows, streams, dim);
    }
    void signed_sqrt_gate(Slice dst, CSlice key, CSlice query, CSlice value, size_t rows, size_t groups, size_t dim, RowRuns, ZeroSign zero) override {
        if (!groups || !dim) throw std::runtime_error(Api::prefix + "invalid signed square-root gate dimensions");
        if (!rows) return;
        const size_t n = size_mul(rows, size_mul(groups, dim)), vn = size_mul(rows, dim), blocks = size_mul(rows, groups);
        for (const CSlice& v : {CSlice(dst), key, query}) span(*v.buffer, v.offset * sizeof(float), size_mul(n, sizeof(float)));
        span(*value.buffer, value.offset * sizeof(float), size_mul(vn, sizeof(float)));
        if (overlaps(dst, n, key, n) || overlaps(dst, n, query, n) || overlaps(dst, n, value, vn)) throw std::runtime_error(Api::prefix + "signed square-root gate output must be disjoint from its inputs");
        if (blocks > INT32_MAX || dim > UINT32_MAX) throw std::runtime_error(Api::prefix + "a signed square-root gate past the launch's grid");
        float* d = f32(dst);
        const float* k = f32(key);
        const float* q = f32(query);
        const float* v = f32(value);
        unsigned g = (unsigned)groups, dm = (unsigned)dim;
        float scale = 1.0f / std::sqrt(float(dim));
        unsigned kept = zero == ZeroSign::kept ? 1u : 0u;
        const Args args(d, k, q, v, g, dm, scale, kept);
        launch(kSignedSqrtGate, (unsigned)blocks, 1, args);
    }
    // The depthwise conv's tail, SiLU and given-residual subset: a thread a channel of a chunk of a view, chunks at least the history long so only a view's first chunk reads or leaves its carried rows (kernels/f32.gpu).
    void conv_one(Slice out, CSlice x, const DepthwiseConv& a, size_t layer, const StateView* views, size_t n_views) {
        if (a.history == ConvHistory::ring) {
            const ConvRows one{out, x, a};
            conv_ring(&one, 1, layer, views, n_views, false);
            return;
        }
        if (a.history != ConvHistory::tail || a.act != ConvAct::silu || a.residual_from != ConvResidual::given || a.divisor != 1.0f || a.dyn.buffer || a.out_stride || a.accumulate ||
            (out.buffer == x.buffer && out.offset == x.offset))
            lacks(Op::depthwise_conv_ring);
        if (!a.residual.buffer || !a.w.buffer) throw std::runtime_error("backend: depthwise_conv without its residual or weights");
        const CSlice residual = a.residual, w = a.w;
        const size_t channels = a.channels, taps = a.taps, dilation = a.dilation;
        if (!channels || !taps || !dilation) throw std::runtime_error(Api::prefix + "invalid dilated conv dimensions");
        const size_t rows = check_state_views(views, n_views, layer);
        if (!rows) return;
        std::vector<unsigned> tab = state_table(views, n_views);
        const StateStorage& ss = *views[0].storage;
        const size_t history = size_mul(taps - 1, dilation), n = size_mul(rows, channels), wn = size_mul(channels, taps);
        const size_t prefix = ss.shape().slot_floats(), slot = ss.slot_floats(layer);
        if (slot < size_add(prefix, size_mul(history, channels))) throw std::runtime_error(Api::prefix + "recurrent slot lacks dilated conv history");
        for (const CSlice& v : {CSlice(out), x, residual}) span(*v.buffer, v.offset * sizeof(float), size_mul(n, sizeof(float)));
        span(*w.buffer, w.offset * sizeof(float), size_mul(wn, sizeof(float)));
        if ((overlaps(out, n, residual, n) && !(out.buffer == residual.buffer && out.offset == residual.offset)) || overlaps(out, n, x, n) || overlaps(out, n, w, wn))
            throw std::runtime_error(Api::prefix + "dilated conv output may only alias the residual exactly");
        const CSlice state{&ss.layer(layer), 0};
        const size_t sn = ss.layer(layer).size() / sizeof(float);
        if (overlaps(out, n, state, sn) || overlaps(x, n, state, sn) || overlaps(residual, n, state, sn) || overlaps(w, wn, state, sn))
            throw std::runtime_error(Api::prefix + "dilated conv operand overlaps recurrent state storage");
        const size_t chunk = std::max(kConvChunk, history);
        size_t chunks = 0;
        for (size_t i = 0; i < n_views; ++i)
            for (size_t b0 = 0; b0 < views[i].nq; b0 += chunk, ++chunks) tab.insert(tab.end(), {(unsigned)i, (unsigned)b0});
        if (chunks > 65535 || channels > UINT32_MAX || taps > UINT32_MAX || history > UINT32_MAX) throw std::runtime_error(Api::prefix + "a dilated conv past the launch's grid");
        float* o = f32(out);
        const float* xp = f32(x);
        const float* rp = f32(residual);
        const float* wp = f32(w);
        float* st = f32(Slice{&ss.layer(layer), 0});
        const unsigned* tp = (const unsigned*)pass_arg(tab.data(), tab.size() * sizeof(unsigned));
        unsigned cc = (unsigned)channels, tt = (unsigned)taps, dl = (unsigned)dilation, hs = (unsigned)history, ch = (unsigned)chunk;
        unsigned long long sl = slot, pf = prefix;
        const Args args(o, xp, rp, wp, st, tp, cc, tt, dl, hs, sl, pf, ch);
        launch(kDilatedConvSiluAdd, (unsigned)((channels + kThreads - 1) / kThreads), (unsigned)chunks, args);
    }
    // The host's copy of llmx_conv_ring's argument (kernels/f32.gpu, ConvArgs), field for field.
    static constexpr size_t kConvItems = 2;
    static constexpr size_t kConvRaw = (256 + 3) * 16;   // as kernels/f32.gpu
    static constexpr size_t kConvPart = 8;                 // as kernels/f32.gpu
    static constexpr size_t kConvPartsFrom = 128;          // the longest view from which parts beat the staged build (docs/src/backends-gpu.md)
    struct ConvItem {
        float* o;
        const float* x;
        const float* w;
        const float* dyn;
        const float* res;
        unsigned long long ring, dyn_stride, out_stride;
        unsigned C, T, R, group, blocks;
        int silu, from, accumulate;
        float divisor;
        int kv_side;   // 0 none, 1 the KV write's k, 2 its v
        const float* post_w;
        unsigned post, post_dim;
        float post_limit;
        int kv_half;
    };
    struct ConvArgs {
        ConvItem item[kConvItems];
        float* st;
        const unsigned* tab;
        unsigned long long slot;
        unsigned n, cw;
        void* kc;
        void* vc;
        const int* kv_blocks;   // a view's KV block, then after kv_views of them its slot (kv_targets)
        unsigned bt, kv_views;
        unsigned parts, pad;  // nonzero: llmx_conv_ring_parts, a view's rows in parts of kConvPart on grid.z
    };
    static_assert(sizeof(ConvItem) == 128 && offsetof(ConvItem, C) == 64 && offsetof(ConvItem, divisor) == 96 && offsetof(ConvItem, kv_side) == 100 && offsetof(ConvItem, post) == 112 &&
                      offsetof(ConvItem, kv_half) == 124 && offsetof(ConvArgs, st) == 128 * kConvItems && offsetof(ConvArgs, kc) == 128 * kConvItems + 32 &&
                      offsetof(ConvArgs, parts) == 128 * kConvItems + 64 && sizeof(ConvArgs) == 128 * kConvItems + 72,
                  "ConvArgs is the kernel's layout");
    // Ring items that touch none of each other's writes, up to kConvItems, share one launch; any other list runs as the single calls in order.
    // A launch of one row a view takes its items' post steps and their KV writes where the heads allow (docs/src/backends-gpu.md, ring convolution items).
    ConvDone depthwise_conv_items(const ConvRows* items, size_t n, size_t layer, const StateView* views, size_t n_views, const ConvKv* kv) override {
        const size_t rows = check_state_views(views, n_views, layer);
        if (!rows || !n) return ConvDone::none;
        if (conv_in_store(items, n, rows, layer, views, n_views)) return ConvDone::posts;
        const auto out_n = [&](const DepthwiseConv& a) { return size_add(size_mul(rows - 1, a.out_stride ? a.out_stride : a.channels), a.channels); };
        // Whether p's output and ring meet nothing q reads or writes.
        const auto apart = [&](const ConvRows& p, const ConvRows& q) {
            const DepthwiseConv &a = p.conv, &b = q.conv;
            const size_t on = out_n(a), xn = size_mul(rows, b.channels);
            const size_t dn = b.dyn.buffer ? size_add(size_mul(rows - 1, b.dyn_stride), size_mul(b.dyn_heads, b.taps)) : 0;
            return !overlaps(p.out, on, q.out, out_n(b)) && !overlaps(p.out, on, q.x, xn) && !overlaps(p.out, on, b.w, size_mul(b.channels, b.taps)) &&
                   !(b.residual.buffer && overlaps(p.out, on, b.residual, xn)) && !(dn && overlaps(p.out, on, b.dyn, dn)) &&
                   (size_add(a.ring_offset, size_mul(a.ring_rows, a.channels)) <= b.ring_offset || size_add(b.ring_offset, size_mul(b.ring_rows, b.channels)) <= a.ring_offset);
        };
        bool shared = n <= kConvItems;
        for (size_t i = 0; shared && i < n; ++i) {
            shared = items[i].conv.history == ConvHistory::ring;
            for (size_t j = 0; shared && j < i; ++j) shared = apart(items[i], items[j]) && apart(items[j], items[i]);
        }
        bool posts = shared && rows == n_views;
        for (size_t i = 0; posts && i < n; ++i) {
            const DepthwiseConv& a = items[i].conv;
            const size_t D = a.post_heads ? a.channels / a.post_heads : 0;
            posts = a.post == ConvPost::none || (D && a.channels % a.post_heads == 0 && !(D & (D - 1)) && D % dev_.caps.subgroup_size == 0 && D <= kThreads && !a.accumulate &&
                                                 (a.post == ConvPost::l2_clip || (a.post_w.buffer && (!a.out_stride || a.out_stride == a.channels))));
        }
        bool stores = posts && kv && kv->n_views == n_views && kv->views;
        for (size_t v = 0; stores && v < n_views; ++v) stores = views[v].nq == 1 && kv->views[v].nq == 1;
        if (stores) {
            GpuKVStorage<Api>& s = storage(kv->views[0]);
            const size_t heads = s.heads(kv->layer), dim = s.dim(kv->layer);
            for (size_t i : {kv->k, kv->v}) {
                const DepthwiseConv& a = items[i].conv;
                stores = stores && a.post != ConvPost::none && a.post_heads == heads && a.channels == heads * dim && (!a.out_stride || a.out_stride == a.channels);
            }
        }
        if (shared) {
            conv_ring(items, n, layer, views, n_views, posts, stores ? kv : nullptr);
            return !posts ? ConvDone::none : stores ? ConvDone::posts_kv : ConvDone::posts;
        }
        for (size_t i = 0; i < n; ++i) conv_one(items[i].out, items[i].x, items[i].conv, layer, views, n_views);
        return ConvDone::none;
    }
    // One ring convolution of a row with no product or post step and the mix after it, in one launch where every mix item takes llmx_query_mix4 (conv_ring); otherwise the two calls.
    bool depthwise_conv_mix(const ConvRows* items, size_t n, size_t layer, const StateView* views, size_t n_views, const RowMix& then) override {
        const size_t rows = check_state_views(views, n_views, layer);
        const DepthwiseConv& c = items[0].conv;
        if (n != 1 || rows != 1 || n_views != 1 || items[0].from.weight.data.buffer || items[0].from.step || c.history != ConvHistory::ring || c.post != ConvPost::none ||
            then.dim > kQueryMixHeld || then.mix.norm[0].buffer || (then.before && then.before->norm[0].buffer))
            return false;
        std::pair<const void*, size_t> written[kQueryMixItems] = {};
        size_t queries = 0;
        const QueryMixArgs m = then.before ? query_mix_args({*then.before, then.mix}, rows, then.dim, then.stride, then.eps, written, queries)
                                           : query_mix_args({then.mix}, rows, then.dim, then.stride, then.eps, written, queries);
        for (unsigned i = 0; i < m.count; ++i)
            if (m.item[i].n > kQueryMixFew) return false;
        if (conv_ring(items, 1, layer, views, n_views, true, nullptr, &m)) return true;
        if (then.before) query_mix({*then.before, then.mix}, rows, then.dim, then.stride, then.eps, {});
        else query_mix({then.mix}, rows, then.dim, then.stride, then.eps, {});
        return true;
    }
    // A one-row ring convolution with its input as residual and no other step, over one view that keeps its slot, runs in its product's store where that product takes a one-column Q8_0 row kernel.
    // Otherwise the list's products run as their own calls and the convolutions after them, as llmx_conv_ring computes them (kernels/int16.gpu, ConvCols); false then.
    bool conv_in_store(const ConvRows* items, size_t n, size_t rows, size_t layer, const StateView* views, size_t n_views) {
        const ConvProduct& p = items[0].from;
        const DepthwiseConv& a = items[0].conv;
        const StateStorage& ss = *views[0].storage;
        const std::vector<unsigned> tab = state_table(views, n_views);
        const bool fits = n == 1 && (p.weight.data.buffer || p.step) && rows == 1 && n_views == 1 && tab[2] == 1 && tab[4] == tab[5] && a.history == ConvHistory::ring && a.dilation == 1 &&
                          a.taps && a.taps <= 4 && a.ring_rows >= a.taps - 1 && a.ring_rows <= UINT32_MAX && a.channels && a.channels <= UINT32_MAX && !a.dyn.buffer &&
                          a.act == ConvAct::none && a.residual_from == ConvResidual::input && a.post == ConvPost::none && a.divisor > 0.0f && std::isfinite(a.divisor) &&
                          items[0].x.buffer == p.y.buffer && items[0].x.offset == p.y.offset &&
                          (p.step ? !overlaps(items[0].out, a.channels, p.h, p.nin) && !overlaps(items[0].out, a.channels, p.step->act, size_mul(p.step->k, p.step->gate.rows))
                                  : !overlaps(items[0].out, a.channels, p.x, p.nin)) &&
                          ss.slot_floats(layer) >= size_add(a.ring_offset, size_mul(a.ring_rows, a.channels));
        if (!fits) {
            conv_products(items, n, rows);
            return false;
        }
        floats(a.w, size_mul(a.channels, a.taps));
        const ConvStore m{f32(a.w), f32(Slice{&ss.layer(layer), 0}) + size_t(tab[5]) * ss.slot_floats(layer) + a.ring_offset, f32(items[0].out) + size_t(tab[1]) * (a.out_stride ? a.out_stride : a.channels),
                          (unsigned)a.channels, (unsigned)a.taps, (unsigned)a.ring_rows, tab[3], a.divisor, a.accumulate ? 1 : 0};
        conv_stored_ = false;
        if (p.step) {
            // Only the step's routed down with its combine takes it (walk_combine), never a product before it.
            combine_store_ = &m;
            moe_step(*p.step, p.h, p.y, p.nin, rows, p.runs, p.dtype);
            combine_store_ = nullptr;
        } else {
            conv_store_ = &m;
            matmul(p.weight, p.x, p.y, p.nin, a.channels, rows, p.runs, p.dtype);
            conv_store_ = nullptr;
        }
        return conv_stored_;
    }
    // The host's copy of llmx_conv_ring_sum's sum (kernels/f32.gpu, ConvSum).
    struct ConvSum {
        const void* p;
        unsigned long long n, cap, half_at, timeout, tick;
        int members, rank;
    };
    static_assert(sizeof(ConvSum) == 56 && offsetof(ConvSum, members) == 48, "ConvSum is the kernel's layout");
    // depthwise_conv over a ring, a block cw channels of an item (16 to kThreads by the longest view) and its lanes the view's rows (kernels/f32.gpu, llmx_conv_ring).
    // With `mix`, the query mix after it runs in the launch where its blocks fit the convolution's resident grid of kThreads-channel blocks (llmx_conv_ring_mix4); true then.
    bool conv_ring(const ConvRows* items, size_t n_items, size_t layer, const StateView* views, size_t n_views, bool posts, const ConvKv* kv = nullptr, const QueryMixArgs* mix = nullptr) {
        const size_t rows = check_state_views(views, n_views, layer);
        if (!rows) return false;
        if (n_views > 65535) throw std::runtime_error(Api::prefix + "a ring convolution past the launch's grid");
        const StateStorage& ss = *views[0].storage;
        const size_t slot = ss.slot_floats(layer);
        ConvArgs args{};
        size_t blocks = 0;
        for (size_t i = 0; i < n_items; ++i) {
            args.item[i] = ring_item(items[i], rows, ss, layer);
            const DepthwiseConv& a = items[i].conv;
            if (posts && a.post != ConvPost::none) {
                if (a.post == ConvPost::rms_norm) floats(a.post_w, a.channels);
                args.item[i].post_w = a.post == ConvPost::rms_norm ? f32(a.post_w) : nullptr;
                args.item[i].post = a.post == ConvPost::l2_clip ? 1u : 2u;
                args.item[i].post_dim = (unsigned)(a.channels / a.post_heads);
                args.item[i].post_limit = a.post_limit;
            }
        }
        if (kv) {
            const KvTargets t = kv_targets(kv->layer, kv->views, kv->n_views);
            t.s->validate_auxiliary(kv->layer, CSlice{}, t.rows);
            args.kc = t.kc, args.vc = t.vc, args.kv_blocks = t.blocks, args.bt = (unsigned)kBlockTokens, args.kv_views = (unsigned)t.rows;
            args.item[kv->k].kv_side = 1, args.item[kv->k].kv_half = t.k_half;
            args.item[kv->v].kv_side = 2, args.item[kv->v].kv_half = t.v_half;
        }
        // The rows of a view take lanes up to 16, the next power of two of the longest view, so a one-row call, which alone takes a post step, keeps a thread a channel.
        size_t longest = 0, lanes = 1;
        for (size_t v = 0; v < n_views; ++v) longest = std::max(longest, views[v].nq);
        while (!posts && lanes < 16 && lanes < longest) lanes *= 2;
        static_assert(kConvRaw / (kThreads / 2) > 6, "the widest staged block, kThreads / 2 channels, stages more rows than its three lags");
        args.cw = (unsigned)(kThreads / lanes);
        for (size_t i = 0; i < n_items; ++i) blocks += args.item[i].blocks = (args.item[i].C + args.cw - 1) / args.cw;
        // A pending whole sum of the one item's input, which the blocks push and take before they read it (kernels/f32.gpu, llmx_conv_ring_sum) under conv_ring:0 where the grid is resident.
        // A member asks its collective to hold such sums whole (conv_sums_) only where that row is live, so under --kernels generic the sum is its own launch before llmx_conv_ring.
        const size_t C = args.item[0].C;
        const gpu_plan::Call whole{{kAnyT, kAnyT, kAnyT}, longest, C, 0, n_views, gpu_plan::kWholeSum};
        std::optional<TakeDesc> sum;
        Ruled sum_rule{};
        if (n_items == 1 && summed_out_ && summed_out_ == args.item[0].x) conv_sums_ = ask(gpu_plan::Op::conv_ring, kConvRingPlan, whole).pick == gpu_plan::Pick::ring_sum;
        if (pending_ && pending_->take && pending_->take->whole && !pending_->inject && n_items == 1) {
            const TakeDesc& k = *pending_->take;
            size_t covered = 0;
            for (size_t v = 0; v < n_views; ++v) covered += views[v].nq;
            const Ruled r = ask(gpu_plan::Op::conv_ring, kConvRingPlan, whole);
            if (r.pick == gpu_plan::Pick::ring_sum && k.out == args.item[0].x && k.own == k.out && k.n == size_mul(rows, C) && covered == rows && C % 4 == 0 && args.cw % 4 == 0 && ((uintptr_t)k.out & 15) == 0) {
                const size_t held = resident(conv_sum_per_cu_, kConvRingSum);
                if (size_mul(blocks, n_views) <= held) {
                    sum = k, sum_rule = r;
                    pending_.reset();
                } else {
                    fell_back(Fallback::conv_resident, [&] {
                        return "a ring convolution's " + std::to_string(size_mul(blocks, n_views)) + " workgroups exceed the " + std::to_string(held) + " resident on " + identity() + "; its whole sum runs as its own launch";
                    });
                }
            }
        }
        // The mix after a one-row convolution in its launch under conv_ring:1, which takes the sum too where conv_ring:0 took it.
        const unsigned queries = mix ? mix->item[0].nq + (mix->count > 1 ? mix->item[1].nq : 0) : 0;
        const Ruled mix_rule = mix && n_items == 1 && n_views == 1 && args.cw == kThreads && C % kThreads == 0
                                   ? ask(gpu_plan::Op::conv_ring, kConvRingPlan, {{kAnyT, kAnyT, kAnyT}, longest, C, queries, n_views, sum ? gpu_plan::kWholeSum : 0u})
                                   : Ruled{};
        const bool mixes = mix_rule.pick == gpu_plan::Pick::ring_mix && queries <= blocks && blocks <= resident(conv_mix_per_cu_, kConvRingMix4);
        // A taken sum whose launch throws is pending again, so it is not lost to a peer that waits for it.
        try {
            const std::vector<unsigned> tab = state_table(views, n_views);
            args.st = f32(Slice{&ss.layer(layer), 0});
            args.tab = (const unsigned*)pass_arg(tab.data(), tab.size() * sizeof(unsigned));
            args.slot = slot;
            args.n = (unsigned)n_items;
            if (sum) {
                const ConvSum cs{sum->peers, sum->n, sum->cap, sum->half_at, sum->timeout, sum->tick, sum->members, sum->rank};
                take_status_ = sum->status;
                if (mixes) launch(took(mix_rule), kConvRingMix4, u32(blocks), 1, Args(args, cs, *mix, conv_mix_bar()));
                else launch(took(sum_rule), kConvRingSum, u32(blocks), (unsigned)n_views, Args(args, cs));
                sum.reset();
                // A convolution whose sum the collective held stays held, and the group's flush issues the members together (GpuCollective::summed); any other goes to its stream as it is recorded, as the sum it replaces did.
                if (!sum_held_) flush();
                return mixes;
            }
        } catch (...) {
            if (sum) pending_ = Pending{sum, false, nullptr, nullptr, nullptr, 0, 0};
            throw;
        }
        if (mixes) {
            launch(took(mix_rule), kConvRingMix4, u32(blocks), 1, Args(args, ConvSum{}, *mix, conv_mix_bar()));
            return true;
        }
        // A view of kConvPartsFrom rows or more whose items write no input of their own runs in parts of kConvPart rows under conv_ring:2, a thread a channel (llmx_conv_ring_parts).
        bool own_input = false;
        for (size_t i = 0; i < n_items; ++i) own_input = own_input || args.item[i].o == args.item[i].x;
        const Ruled parts = !posts && !kv && !own_input ? ask(gpu_plan::Op::conv_ring, kConvRingPlan, {{kAnyT, kAnyT, kAnyT}, longest, C, 0, n_views}) : Ruled{};
        if (parts.pick == gpu_plan::Pick::ring_parts) {
            args.parts = 1, args.cw = (unsigned)kThreads, blocks = 0;
            for (size_t i = 0; i < n_items; ++i) blocks += args.item[i].blocks = (args.item[i].C + kThreads - 1) / kThreads;
            launch(took(parts), kConvRingParts, u32(blocks), (unsigned)n_views, Args(args), u32((longest + kConvPart - 1) / kConvPart));
            return false;
        }
        launch(kConvRing, u32(blocks), (unsigned)n_views, Args(args));
        return false;
    }
    // One ring convolution's checks and its launch item.
    ConvItem ring_item(const ConvRows& item, size_t rows, const StateStorage& ss, size_t layer) {
        const Slice out = item.out;
        const CSlice x = item.x;
        const DepthwiseConv& a = item.conv;
        if (a.dilation != 1 || !a.taps || a.taps > 4) throw std::runtime_error(Api::prefix + "a ring convolution takes dilation 1 and one to four taps");
        const size_t C = a.channels, T = a.taps, R = a.ring_rows;
        const bool dynamic = a.dyn.buffer != nullptr, given = a.residual_from == ConvResidual::given;
        if (!C || C > UINT32_MAX || !(a.divisor > 0.0f) || !std::isfinite(a.divisor) || given != (a.residual.buffer != nullptr) ||
            (dynamic && (!a.dyn_heads || C % a.dyn_heads || a.dyn_stride < size_mul(a.dyn_heads, T))))
            throw std::runtime_error(Api::prefix + "invalid depthwise convolution dimensions");
        if (!R || R < T - 1 || R > UINT32_MAX) throw std::runtime_error(Api::prefix + "depthwise convolution ring shorter than its history");
        const size_t n = size_mul(rows, C), wn = size_mul(C, T), slot = ss.slot_floats(layer);
        const size_t dn = dynamic ? size_add(size_mul(rows - 1, a.dyn_stride), size_mul(a.dyn_heads, T)) : 0;
        if (slot < size_add(a.ring_offset, size_mul(R, C))) throw std::runtime_error(Api::prefix + "depthwise convolution history outside the state slot");
        const size_t os = a.out_stride ? a.out_stride : C, on = size_add(size_mul(rows - 1, os), C);
        const bool strided = os != C || a.accumulate;
        if (os < C) throw std::runtime_error(Api::prefix + "depthwise convolution output rows overlap");
        floats(out, on);
        floats(x, n);
        floats(a.w, wn);
        if (given) floats(a.residual, n);
        if (dynamic) floats(a.dyn, dn);
        const auto exact = [](CSlice p, CSlice q) { return p.buffer == q.buffer && p.offset == q.offset; };
        if ((overlaps(out, on, x, n) && (strided || !exact(out, x))) || (given && overlaps(out, on, a.residual, n) && (strided || !exact(out, a.residual))))
            throw std::runtime_error(Api::prefix + "depthwise convolution output must be disjoint or exactly its input or residual");
        if (overlaps(out, on, a.w, wn) || (dynamic && overlaps(out, on, a.dyn, dn))) throw std::runtime_error(Api::prefix + "depthwise convolution output overlaps its taps");
        const CSlice state{&ss.layer(layer), 0};
        const size_t sn = ss.layer(layer).size() / sizeof(float);
        if (overlaps(out, on, state, sn) || overlaps(x, n, state, sn) || overlaps(a.w, wn, state, sn) || (given && overlaps(a.residual, n, state, sn)) || (dynamic && overlaps(a.dyn, dn, state, sn)))
            throw std::runtime_error(Api::prefix + "depthwise convolution operands overlap the state layer");
        return {f32(out), f32(x), f32(a.w), dynamic ? f32(a.dyn) : nullptr, given ? f32(a.residual) : nullptr, a.ring_offset, a.dyn_stride, os, (unsigned)C, (unsigned)T, (unsigned)R,
                dynamic ? (unsigned)(C / a.dyn_heads) : 1u, u32((C + kThreads - 1) / kThreads), a.act == ConvAct::silu, a.residual_from == ConvResidual::input ? 1 : given ? 2 : 0,
                a.accumulate, a.divisor, 0};
    }
    // The host's copy of attention_rel_sink's key operands (kernels/f32.gpu, RelKeys), field for field.
    struct RelKeys {
        const float* kn;
        const float* vn;
        const unsigned* tab;
        const float* st;
        const float* aux;
        unsigned long long slot, ring, block_floats;
        unsigned R, rows_floats, width, kd;
    };
    static_assert(sizeof(RelKeys) == 80 && offsetof(RelKeys, slot) == 40 && offsetof(RelKeys, kd) == 76, "RelKeys is the kernel's layout");
    // The host's copy of the tile's relative form (kernels/f32.gpu, RelTile), field for field.
    struct RelTile {
        RelKeys a;
        const float* rel;
        const float* table;
        const float* sink;
        unsigned NR, extent, window, tile_rows;
    };
    static_assert(sizeof(RelTile) == 120 && offsetof(RelTile, rel) == 80 && offsetof(RelTile, NR) == 104 && offsetof(RelTile, tile_rows) == 116, "RelTile is the kernel's layout");
    static constexpr size_t kRelTileValues = 16;   // kernels/f32.gpu, the most relative values a row the tile stages
    static constexpr size_t kRelScratchBytes = size_t(16) << 20;   // the most scratch one launch of the row kernel's key parts takes
    // The rows a launch of the row kernel takes at `parts` key parts a row: all of them in one part, else as many as kRelScratchBytes and the block counters hold.
    static size_t rel_slice_rows(size_t heads, size_t parts, size_t D) {
        if (parts <= 1) return SIZE_MAX;
        return std::max<size_t>(1, std::min(kDeltaCounters / heads, kRelScratchBytes / attention_parts_bytes(1, heads, parts, D)));
    }
    // A block a (row, query head) for the scores and values, then a launch storing the new [k|v] rows (kernels/f32.gpu, llmx_attention_rel_sink and llmx_rel_sink_store).
    // Without tile rows the row kernel also gates its output and writes the gated output's twin, and stores the new rows itself where no block reads a slot it writes.
    void attention_rel_sink(Slice out, Slice q, CSlice k_new, CSlice v_new, Slice rel, CSlice table, CSlice sink, size_t heads, size_t kv_heads, size_t D, size_t R,
                            size_t extent, size_t window, float scale, size_t layer, const StateView* rings, const KVView* pool, size_t n_views, size_t ring_offset,
                            size_t ring_rows, RowRuns runs = {}, const OutputGate& gate = {}, const RelClip& clip = {}) override {
        if (!heads || !kv_heads || heads % kv_heads || !D || !R || !extent || !std::isfinite(scale) || bool(rings) == bool(pool) ||
            (rings && (!ring_rows || (window && ring_rows + 1 < window) || !window)))
            throw std::runtime_error(Api::prefix + "invalid relative attention dimensions");
        if (D > kThreads || kThreads % D || R > 32 || heads > 65535 || extent > UINT32_MAX || window > UINT32_MAX || ring_rows > UINT32_MAX)
            throw std::runtime_error(Api::prefix + "relative attention takes heads of at most 256 floats dividing 256 and at most 32 relative values");
        const size_t KD = size_mul(kv_heads, D), HD = size_mul(heads, D), row_w = 2 * KD;
        std::vector<unsigned> tab(size_mul(n_views, 7));
        size_t rows = 0;
        RelKeys a{};
        if (rings) {
            rows = check_state_views(rings, n_views, layer);
            if (rows && rings[0].storage->slot_floats(layer) < size_add(ring_offset, size_mul(ring_rows, row_w)))
                throw std::runtime_error(Api::prefix + "relative attention ring outside the state slot");
            for (size_t i = 0; i < n_views; ++i) tab[7 * i + 3] = u32(rings[i].src), tab[7 * i + 4] = u32(rings[i].dst);
            if (rows) {
                a.st = f32(CSlice{&rings[0].storage->layer(layer), 0});
                a.slot = rings[0].storage->slot_floats(layer);
            }
            a.ring = ring_offset;
            a.R = u32(ring_rows);
        } else {
            GpuKVStorage<Api>& s = storage(pool[0]);
            for (size_t i = 0; i < n_views; ++i) {
                if (&storage(pool[i]) != &s) throw std::runtime_error(Api::prefix + "relative attention over views of different storages");
                const size_t used = s.check_view(pool[i], layer, true);
                if (s.auxiliary_pool(layer) != 1 || s.auxiliary_pool_width(layer) != row_w || !s.auxiliary_buffer(layer))
                    throw std::runtime_error(Api::prefix + "relative attention over a pool that is not one [k|v] row a position");
                tab[7 * i + 5] = u32(tab.size());
                tab.insert(tab.end(), pool[i].blocks, pool[i].blocks + used);
                rows = size_add(rows, pool[i].nq);
            }
            a.aux = f32(CSlice{s.auxiliary_buffer(layer).get(), 0});
            a.block_floats = s.auxiliary_block_bytes(layer) / sizeof(float);
            a.rows_floats = u32(s.auxiliary_rows_bytes(layer) / sizeof(float));
            a.width = u32(row_w);
        }
        for (size_t i = 0, first = 0; i < n_views; ++i) {
            const size_t nq = rings ? rings[i].nq : pool[i].nq, length = rings ? rings[i].length : pool[i].length;
            tab[7 * i] = u32(first), tab[7 * i + 1] = u32(nq), tab[7 * i + 2] = u32(length);
            if (size_add(length, nq) > UINT32_MAX) throw std::runtime_error(Api::prefix + "relative attention past 32-bit positions");
            first += nq;
        }
        if (!rows) return;
        for (size_t i = 0; i < n_views; ++i) {
            const size_t nq = tab[7 * i + 1], own = rings ? nq : (pool[i].extent ? pool[i].extent : nq);
            tab[7 * i + 6] = u32(std::min<size_t>(nq ? run_extent(runs, rows, tab[7 * i], own) : own, UINT32_MAX));
        }
        if (n_views > 65535 || rows > UINT32_MAX) throw std::runtime_error(Api::prefix + "relative attention past the launch's grid");
        floats(out, size_mul(rows, HD));
        floats(q, size_mul(rows, HD));
        floats(k_new, size_mul(rows, KD));
        floats(v_new, size_mul(rows, KD));
        floats(rel, size_mul(rows, size_mul(heads, R)));
        floats(table, size_mul(R, extent));
        floats(sink, size_mul(rows, heads));
        for (const auto& [in, n] : std::initializer_list<std::pair<CSlice, size_t>>{{q, HD}, {k_new, KD}, {v_new, KD}, {rel, heads * R}, {sink, heads}})
            if (overlaps(out, size_mul(rows, HD), in, size_mul(rows, n))) throw std::runtime_error(Api::prefix + "relative attention output overlaps an input");
        a.kn = f32(k_new);
        a.vn = f32(v_new);
        a.kd = u32(KD);
        // The views and block table in device memory, as the other attention ops take theirs: a pooled row reads a block index a key, which over PCIe cost 11 us a global layer (docs/DEVICE-TUNING.md).
        a.tab = (const unsigned*)pass_arg(tab.data(), tab.size() * sizeof(unsigned));
        float* o = f32(out);
        unsigned nv = u32(n_views), hh = u32(heads), kvh = u32(kv_heads), dd = u32(D), nr = u32(R), ex = u32(extent), wn = u32(window);
        // Views of a prompt whose extent reaches the profile's attention_tile_rows take the tile, the rest the row kernel: by the prompt's extent, its row class (row_class), never by the call's.
        const size_t tile_rows = D == 128 && R <= kRelTileValues ? dev_.profile.attention_tile_rows : 0;
        // Where a kv head serves gpu_shape::kRelTileGroup query heads, the plan's rel_tile:0 takes them all in a block and stages each key once, with the one-head tile's bits (llmx_attention_rel_tile_g3).
        const Ruled tile_rule = tile_rows ? ask(gpu_plan::Op::rel_tile, kRelTilePlan, {{kAnyT, kAnyT, kAnyT}, 1, heads % kv_heads ? 0 : heads / kv_heads}) : Ruled{};
        const bool tile_group = tile_rule.pick == gpu_plan::Pick::rel_tile_g3;
        const size_t tq = tile_group ? gpu_shape::kRelGroupRows : gpu_shape::kRelTileRows;
        size_t tiles = 0, narrow = 0;
        for (size_t i = 0; i < n_views; ++i) {
            const size_t nq = tab[7 * i + 1];
            if (tile_rows && tab[7 * i + 6] >= tile_rows) tiles += (nq + tq - 1) / tq;
            else narrow += nq;
        }
        // Both tiles read and write a row's output in 16-byte words, and no other build has their bits, so a tile call refuses an output off 16 bytes before anything launches.
        if (tiles && ((uintptr_t)o & 15)) throw std::runtime_error(Api::prefix + "relative attention's prompt tile needs its output on 16 bytes");
        const unsigned tr = u32(tile_rows);
        // A block takes gq query heads of one kv head, 3 or 4 dividing the kv head's group, in the lanes build where heads are 128 wide with at most 16 relative values; other shapes take the one-head row kernel.
        size_t gq = 1;
        for (size_t d = 3; d <= gpu_shape::kRelGroup; ++d)
            if ((heads / kv_heads) % d == 0) gq = d;
        if (D != 128 || R > 16) gq = 1;
        // The grid depth is the most key parts a narrow row takes (gpu_shape::rel_lane_parts in the lanes build, else rel_parts).
        // The lanes builds run 256-thread blocks; the plan's lanes row, live under --numerics relaxed, takes the _wide builds, whose 512 threads and fewer parts sum in another order (docs/PRECISION.md).
        const Ruled lane_rule = gq > 1 ? plan(gpu_plan::Op::attention_lanes, kLaneRows, {}) : Ruled{};
        const bool wide_lanes = lane_rule.pick == gpu_plan::Pick::rel_lanes_wide;
        const unsigned lane_threads = wide_lanes ? gpu_shape::kRelLaneWideThreads : gpu_shape::kRelLaneThreads;
        size_t most = 1;
        for (size_t i = 0; i < n_views; ++i) {
            const size_t nq = tab[7 * i + 1], end = size_add(tab[7 * i + 2], nq);
            const unsigned keys = u32(window ? std::min(window, end) : end);
            if (nq && !(tile_rows && tab[7 * i + 6] >= tile_rows)) most = std::max<size_t>(most, gq > 1 ? gpu_shape::rel_lane_parts(keys, lane_threads) : gpu_shape::rel_parts(keys));
        }
        // The row kernel clips q and rel as it stages them where a block holds one head and the row one key part; otherwise, and with tile rows, which read q from memory, the clip is its own launch first.
        // Every part block and every head of a group would repeat the clip's barriers: 4 us a call at three heads, more than the launch (docs/src/backends-gpu.md).
        const bool clip_in = clip.q_limit > 0.0f && !tiles && gq == 1 && most == 1;
        if (!clip_in) clip_rel(q, rel, heads, D, R, clip);
        const float *cq = nullptr, *cr = nullptr, *cs = nullptr;
        if (clip_in) {
            if (clip.q_scale.buffer) span(*clip.q_scale.buffer, clip.q_scale.offset * sizeof(float), size_mul(HD, sizeof(float))), cq = f32(clip.q_scale);
            if (clip.rel_scale.buffer) span(*clip.rel_scale.buffer, clip.rel_scale.offset * sizeof(float), size_mul(size_mul(heads, R), sizeof(float))), cr = f32(clip.rel_scale);
            if (clip.row_scale.buffer) span(*clip.row_scale.buffer, clip.row_scale.offset * sizeof(float), size_mul(rows, sizeof(float))), cs = f32(clip.row_scale);
        }
        if (tiles) {
            const size_t blocks = size_mul(tiles, tile_group ? kv_heads : heads);
            if (blocks > UINT32_MAX) throw std::runtime_error(Api::prefix + "relative attention past the launch's grid");
            const RelTile rt{a, f32(rel), f32(table), f32(sink), nr, ex, wn, u32(tile_rows)};
            if (tile_group) launch(took(tile_rule), kAttentionRelTileG3, u32(blocks), 1, Args(f32(q), o, rt, int(nv), int(hh), int(kvh), scale), 1, gpu_shape::kRelGroupThreads);
            else launch(kAttentionRelTile, u32(blocks), 1, Args(f32(q), o, rt, int(nv), int(hh), int(kvh), scale), 1, gpu_shape::kRelGroupThreads);
        }
        // A ring slot a row stores into holds a position no row reads once nq <= ring_rows + 1 - window; a pooled row past the length is never read from the pool.
        bool in_place = !tiles && heads / gq * kThreads >= row_w;
        for (size_t i = 0; rings && i < n_views; ++i) in_place = in_place && rings[i].src == rings[i].dst && rings[i].nq + window <= ring_rows + 1;
        const bool gated = gate.gate.buffer && !tiles && gate.rows == rows;
        const float* gp = nullptr;
        unsigned long long gs = 0, ghs = 0;
        if (gated) {
            const size_t last = size_add(size_add(size_mul(rows - 1, gate.stride), size_mul(heads - 1, gate.head_stride)), D);
            span(*gate.gate.buffer, gate.gate.offset * sizeof(float), size_mul(last, sizeof(float)));
            gp = f32(gate.gate), gs = gate.stride, ghs = gate.head_stride;
        }
        const StreamTwin t = gated ? stream_twin(out, rows, HD, gate.runs, D % 32 == 0) : StreamTwin{};
        const int store = in_place ? 1 : 0;
        // Rows run in slices whose parts fit the scratch and the counters (rel_slice_rows).
        const size_t slice = std::min(rows, rel_slice_rows(heads, most, D));
        float* pp = nullptr;
        unsigned* cp = nullptr;
        if (narrow && most > 1) {
            const size_t need = attention_parts_bytes(slice, heads, most, D);
            if (!parts_ || parts_->size() < need) parts_ = alloc(need, Memory::device);
            pp = (float*)as_gpu<Api>(*parts_).data();
            cp = block_counters();
        }
        for (size_t g0 = 0; narrow && g0 < rows; g0 += slice) {
            Args args(o, f32(q), f32(rel), f32(table), f32(sink), a, nv, hh, kvh, dd, nr, ex, wn, scale, tr, gp, gs, ghs, store, t.q, t.d, t.s, t.level, t.map, t.major, pp, cp, u32(g0));
            // Only the one-head instance takes the clip (the lanes builds never clip); a group of three or four heads takes its lanes build, ring or pooled keys alike.
            if (gq == 1) args.put(cq), args.put(cr), args.put(cs), args.put(clip_in ? clip.q_limit : 0.0f), args.put(clip.rel_limit);
            const Kernel lanes = gq == 3 ? (wide_lanes ? kAttentionRelLanesG3Wide : kAttentionRelLanesG3) : (wide_lanes ? kAttentionRelLanesG4Wide : kAttentionRelLanesG4);
            launch(lane_rule, gq == 1 ? kAttentionRelSink : lanes, u32(std::min(slice, rows - g0)), u32(heads / gq), args, u32(most), gq == 1 ? kThreads : lane_threads);
        }
        // A row chunk a workgroup beside the row's column blocks, at most kStoreChunks, so a prompt's rows store in parallel; a ring moving to another slot copies every row, chunked as those.
        constexpr size_t kStoreChunks = 64;
        if (!in_place) {
            size_t longest = 1;
            for (size_t i = 0; i < n_views; ++i) longest = std::max<size_t>(longest, rings && rings[i].src != rings[i].dst ? ring_rows : tab[7 * i + 1]);
            const unsigned cols = u32((row_w + kThreads - 1) / kThreads), chunks = u32(std::min(longest, kStoreChunks));
            launch(kRelSinkStore, cols * chunks, u32(n_views), Args(a, cols, chunks));
        }
        if (gated) keep(t.t, o, size_mul(rows, HD));
        else if (gate.gate.buffer) sigmoid_mul(out, out, gate.gate, gate.rows, heads, D, gate.stride, gate.head_stride, gate.runs);
    }
    // DeepSeek-V4.1's layer ops (docs/DEEPSEEK4.md, section 4.2), a kernel each (kernels/f32.gpu); the pooled-row ops read the auxiliary plane through pooled_table.
    void hc_coeffs(Slice pre, Slice post, Slice comb, CSlice mixes, CSlice stream, CSlice scale, CSlice base, size_t rows, size_t hc, size_t dim, float norm_eps, float eps,
                   size_t iters) override {
        hc_launch(&pre, post, comb, mixes, stream, scale, base, eps, iters, nullptr, {}, {}, rows, hc, dim, norm_eps);
    }
    void hc_collapse_norm(Slice dst, CSlice stream, CSlice pre, CSlice w, size_t rows, size_t hc, size_t dim, float eps) override {
        hc_launch(nullptr, {}, {}, {}, stream, {}, {}, 0.0f, 0, &dst, pre, w, rows, hc, dim, eps);
    }
    void hc_coeffs_collapse(Slice pre, Slice post, Slice comb, CSlice mixes, CSlice stream, CSlice scale, CSlice base, float hc_eps, size_t iters, Slice dst, CSlice pre_in,
                            CSlice w, size_t rows, size_t hc, size_t dim, float eps) override {
        hc_launch(&pre, post, comb, mixes, stream, scale, base, hc_eps, iters, &dst, pre_in, w, rows, hc, dim, eps);
    }
    void hc_expand(Slice dst, CSlice f, CSlice stream, CSlice post, CSlice comb, size_t rows, size_t hc, size_t dim,
                   CombOrder order = CombOrder::source_dest) override {
        if (!hc || hc > 16 || !dim) throw std::runtime_error(Api::prefix + "invalid mHC expansion dimensions");
        if (!rows) return;
        const size_t n = size_mul(rows, size_mul(hc, dim)), fn = size_mul(rows, dim), pn = size_mul(rows, hc), cn = size_mul(pn, hc);
        for (const auto& [s, count] : {std::pair<CSlice, size_t>{dst, n}, {f, fn}, {stream, n}, {post, pn}, {comb, cn}}) floats(s, count);
        const bool in_place = dst.buffer == stream.buffer && dst.offset == stream.offset;
        if ((!in_place && overlaps(dst, n, stream, n)) || overlaps(dst, n, f, fn) || overlaps(dst, n, post, pn) || overlaps(dst, n, comb, cn))
            throw std::runtime_error(Api::prefix + "mHC expansion output must be disjoint or exactly the stream");
        float* o = f32(dst);
        const float *fp = f32(f), *x = f32(stream), *p = f32(post), *c = f32(comb);
        unsigned h = (unsigned)hc, d = u32(dim);
        unsigned js = order == CombOrder::source_dest ? h : 1u, ks = order == CombOrder::source_dest ? 1u : h;
        unsigned long long lanes = fn;
        const Args args(o, fp, x, p, c, h, d, js, ks, lanes);
        launch(kHcExpand, u32((fn + kThreads - 1) / kThreads), 1, args);
    }
    // qdq and pack are one kernel, a lane a value (kernels/f32.gpu, llmx_model_format_qdq), writing values in place or each row's packed blocks to `out`.
    void model_format(float* out, size_t stride, CSlice x, size_t count, size_t dim, ModelFormat format) {
        if (format == ModelFormat::f32) throw std::runtime_error(Api::prefix + "f32 is no model format");
        const size_t block = format_block_values(format);
        if (count % block || dim % block) throw std::runtime_error(Api::prefix + "a model format's values are not whole blocks");
        if (!count) return;
        floats(x, count);
        float* p = const_cast<float*>(f32(x));
        unsigned long long blocks = count / block;
        unsigned fm = unsigned(format), row_blocks = u32(dim / block), st = u32(stride), words = u32(format_words(format, dim));
        float inv8 = 1.0f / quant::model_formats::FP8_MAX, inv4 = 1.0f / quant::model_formats::FP4_MAX;
        const Args args(p, out, blocks, fm, inv8, inv4, row_blocks, st, words);
        // A pack writes its rows at the decode position's ring slot, so it launches alone (positional); in place the arguments are the same every token.
        launch(kModelFormatQdq, u32((count + kThreads - 1) / kThreads), 1, args, 1, kThreads, 0, out != nullptr);
    }
    void model_format_qdq(Slice x, size_t count, ModelFormat format) override { model_format(nullptr, 0, x, count, format_block_values(format), format); }
    void model_format_pack(Slice out, size_t stride, CSlice x, size_t rows, size_t dim, ModelFormat format) override {
        const size_t words = format_words(format, dim);
        if (stride < words) throw std::runtime_error(Api::prefix + "packed rows closer than a row's words");
        if (!rows) return;
        const size_t on = size_add(size_mul(rows - 1, stride), words), xn = size_mul(rows, dim);
        floats(out, on);
        if (overlaps(out, on, x, xn)) throw std::runtime_error(Api::prefix + "packed model format output must be disjoint from its input");
        model_format(f32(out), stride, x, xn, dim, format);
    }
    // topk_rows and candidate_blocks are one kernel, a row a block (kernels/f32.gpu, llmx_topk_rows).
    void topk_rows(Slice ids, CSlice scores, CSlice lens, size_t rows, size_t n, size_t k, uint32_t offset) override {
        if (k > n || n >= UINT32_MAX || size_t(offset) + n >= UINT32_MAX) throw std::runtime_error(Api::prefix + "invalid top-k rows dimensions");
        if (!rows || !k) return;
        topk_select(ids, scores, lens, rows, n, k, k, offset, 0, 1, n);
    }
    // A DSpine drafter's ops, each a kernel of kernels/f32.gpu doing the CPU's arithmetic (Backend::unit_rows and the three after it).
    void unit_rows(Slice dst, Slice norms, CSlice src, size_t rows, size_t n, float gain, float eps, RowScale mode) override {
        if (!n) throw std::runtime_error(Api::prefix + "unit rows of no width");
        if (!rows) return;
        if (rows > UINT32_MAX) throw std::runtime_error(Api::prefix + "unit rows of more rows than a grid holds");
        floats(dst, size_mul(rows, n));
        floats(src, size_mul(rows, n));
        if (norms.buffer) floats(norms, rows);
        unsigned long long nn = n;
        int m = mode == RowScale::rms ? 0 : mode == RowScale::l2 ? 1 : 2;
        const Args args(f32(dst), norms.buffer ? f32(norms) : (float*)nullptr, f32(src), nn, gain, eps, m);
        launch(kUnitRows, (unsigned)rows, 1, args);
    }
    void sigmoid_gate_rows(Slice msg, CSlice q, CSlice s, CSlice v, CSlice bias, CSlice scale, size_t rows, size_t width, const uint32_t* q_rows, const uint32_t* from) override {
        if (!width || width > UINT32_MAX) throw std::runtime_error(Api::prefix + "code messages of no width");
        if (!rows) return;
        if (!q_rows || !from) throw std::runtime_error(Api::prefix + "code messages without their rows");
        size_t qn = 0, fn = 0;
        for (size_t r = 0; r < rows; ++r) {
            if (from[r] == UINT32_MAX) continue;
            qn = std::max(qn, size_t(q_rows[r]) + 1);
            fn = std::max(fn, size_t(from[r]) + 1);
        }
        floats(msg, size_mul(rows, width));
        floats(bias, width);
        if (qn) {
            floats(q, size_mul(qn, width));
            floats(scale, qn);
            floats(s, size_mul(fn, width));
            floats(v, size_mul(fn, width));
        }
        unsigned wd = (unsigned)width;
        const Args args(f32(msg), f32(q), f32(s), f32(v), f32(bias), f32(scale), wd, (const unsigned*)pass_arg(q_rows, rows * sizeof(uint32_t)),
                        (const unsigned*)pass_arg(from, rows * sizeof(uint32_t)));
        launch(kSigmoidGateRows, (unsigned)((width + kThreads - 1) / kThreads), (unsigned)rows, args);
    }
    // The head rows gathered by the embedding's kernel into scratch, then a block a (candidate, group) sums each of the group's rows against its candidate.
    void matmul_at_ids(Slice out, CSlice x, CSlice w, size_t w_stride, WeightView head, size_t width, size_t nrows, CSlice ids, size_t groups, size_t k, size_t per,
                       CSlice add, size_t add_stride) override {
        if (!width || !k || !per || per > k || k > UINT32_MAX || nrows > UINT32_MAX || (w_stride && w_stride < width))
            throw std::runtime_error(Api::prefix + "invalid grouped row dot dimensions");
        if (!groups) return;
        const size_t picks = size_mul(groups, k);
        floats(out, size_mul(picks, k));
        floats(x, size_mul(size_mul(groups, per), width));
        floats(w, size_add(size_mul(groups - 1, w_stride), width));
        floats(ids, picks);
        if (add.buffer) floats(add, size_add(size_mul(groups - 1, add_stride), nrows));
        const size_t need = size_mul(size_mul(picks, width), sizeof(float));
        if (!dot_rows_ || dot_rows_->size() < need) dot_rows_ = alloc(need, Memory::device);
        embed_ids(Slice{dot_rows_.get(), 0}, head, width, nrows, ids, picks);
        unsigned long long wd = width;
        unsigned nr = (unsigned)nrows, kk = (unsigned)k, pp = (unsigned)per;
        unsigned long long ws = w_stride, as = add_stride;
        const Args args(f32(out), f32(x), f32(w), (const float*)as_gpu<Api>(*dot_rows_).data(), (const unsigned*)f32(ids), wd, nr, kk, pp, ws,
                        add.buffer ? f32(add) : (const float*)nullptr, as);
        launch(kMatmulAtIds, kk, (unsigned)groups, args);
    }
    void tap_weighted_rows(Slice dst, CSlice src, size_t width, const uint32_t* idx, size_t rows, size_t taps, CSlice base, CSlice coeff, size_t coeff_stride, size_t group,
                           bool accumulate) override {
        if (!width || !taps || !group || width % group || width > UINT32_MAX || taps > UINT32_MAX || coeff_stride < size_mul(taps, width / group))
            throw std::runtime_error(Api::prefix + "invalid tap weighted rows dimensions");
        if (!rows) return;
        if (!idx) throw std::runtime_error(Api::prefix + "tap weighted rows without their taps' rows");
        if (rows > UINT32_MAX) throw std::runtime_error(Api::prefix + "tap weighted rows of more rows than a grid holds");
        size_t sn = 0;
        for (size_t i = 0; i < size_mul(rows, taps); ++i)
            if (idx[i] != UINT32_MAX) sn = std::max(sn, size_t(idx[i]) + 1);
        const size_t dn = size_mul(rows, width);
        floats(dst, dn);
        floats(base, size_mul(taps, width));
        floats(coeff, size_add(size_mul(rows - 1, coeff_stride), size_mul(taps, width / group)));
        if (sn) floats(src, size_mul(sn, width));
        if (sn && overlaps(dst, dn, src, size_mul(sn, width))) throw std::runtime_error(Api::prefix + "tap weighted rows into their own source");
        unsigned wd = (unsigned)width, tp = (unsigned)taps, gp = (unsigned)group;
        unsigned long long cs = coeff_stride;
        int acc = accumulate ? 1 : 0;
        const Args args(f32(dst), sn ? f32(src) : (const float*)nullptr, f32(base), f32(coeff), (const unsigned*)arg(idx, size_mul(rows, taps) * sizeof(uint32_t)), wd, tp, cs, gp, acc);
        launch(kTapWeightedRows, (unsigned)((width + kThreads - 1) / kThreads), (unsigned)rows, args);
    }
    void chain_pick(Slice next, CSlice score, CSlice cand, size_t seqs, size_t steps, size_t k) override {
        if (!k || k > UINT32_MAX) throw std::runtime_error(Api::prefix + "a chain over no candidates");
        if (!seqs || !steps) return;
        if (seqs > UINT32_MAX || steps > UINT32_MAX) throw std::runtime_error(Api::prefix + "a chain of more sequences or steps than 32 bits name");
        floats(next, size_mul(steps, seqs));
        floats(score, size_mul(size_mul(steps, seqs), size_mul(k, k)));
        floats(cand, size_mul(size_mul(steps, seqs), k));
        unsigned sq = (unsigned)seqs, st = (unsigned)steps, kk = (unsigned)k;
        const Args args((unsigned*)f32(next), f32(score), (const unsigned*)f32(cand), sq, st, kk);
        launch(kChainPick, (unsigned)((seqs + kThreads - 1) / kThreads), 1, args);
    }
    void candidate_blocks(Slice blocks, CSlice scores, CSlice lens, size_t rows, size_t n, size_t block_size, size_t k) override {
        if (!block_size || !n || n >= UINT32_MAX) throw std::runtime_error(Api::prefix + "invalid candidate block dimensions");
        if (!rows || !k) return;
        const size_t items = (n + block_size - 1) / block_size;
        topk_select(blocks, scores, lens, rows, n, k, std::min(k, items), 0, 1, block_size, items);
    }
    void compress_pool(Slice out, CSlice kv, CSlice score, CSlice w, size_t groups, size_t ratio, size_t dim, float eps) override {
        if (!ratio || !dim || !std::isfinite(eps) || eps <= 0.0f) throw std::runtime_error(Api::prefix + "invalid compressor pooling dimensions or epsilon");
        if (!groups) return;
        const size_t on = size_mul(groups, dim), in = size_mul(size_mul(groups, ratio), dim);
        for (const auto& [s, count] : {std::pair<CSlice, size_t>{out, on}, {kv, in}, {score, in}, {w, dim}}) floats(s, count);
        if (overlaps(out, on, kv, in) || overlaps(out, on, score, in) || overlaps(out, on, w, dim))
            throw std::runtime_error(Api::prefix + "compressor pooling output must be disjoint from its inputs");
        float* o = f32(out);
        const float *k = f32(kv), *s = f32(score), *wp = f32(w);
        unsigned r = u32(ratio), d = u32(dim);
        const Args args(o, k, s, wp, r, d, eps);
        launch(kCompressPool, u32(groups), 1, args);
    }
    void sparse_attention_sink(Slice out, CSlice q, CSlice kv, CSlice ids, CSlice sink, size_t rows, size_t heads, size_t dim, size_t kv_rows, size_t k, float scale,
                               size_t layer, const KVView* views, size_t n_views, CSlice entry_ids, size_t entry_k, ModelFormat kv_format,
                               ModelFormat entry_format, const SinkTerms& terms = {}) override {
        if (!heads || !dim || !std::isfinite(scale)) throw std::runtime_error(Api::prefix + "invalid sparse attention dimensions or scale");
        if (!n_views && (entry_k || entry_ids.buffer)) throw std::runtime_error(Api::prefix + "sparse attention entries without views");
        if (size_add(k, entry_k) > 1024) throw std::runtime_error(Api::prefix + "sparse attention names at most 1024 rows a row");
        if (!rows) return;
        const size_t kw = format_words(kv_format, dim), ew = format_words(entry_format, dim);
        const size_t qn = size_mul(rows, size_mul(heads, dim)), kvn = size_mul(kv_rows, kw), idn = size_mul(rows, k), en = entry_ids.buffer ? size_mul(rows, entry_k) : 0;
        const size_t bn = terms.place_bias.buffer ? size_mul(heads, k) : 0, gn = terms.gate.buffer ? size_mul(rows, heads) : 0;
        const size_t tail_rows = terms.tail.buffer ? terms.tail_rows : 0, tn = size_mul(tail_rows, dim);
        if (terms.tail_rows && !terms.tail.buffer) throw std::runtime_error(Api::prefix + "sparse attention tail rows without their buffer");
        if (terms.gate_form != GateForm::identity && !terms.gate.buffer) throw std::runtime_error(Api::prefix + "sparse attention gate form without its gate");
        if (size_add(kv_rows, tail_rows) >= UINT32_MAX) throw std::runtime_error(Api::prefix + "sparse attention names more rows than U32 ids hold");
        for (const auto& [s, count] : {std::pair<CSlice, size_t>{out, qn}, {q, qn}, {kv, kvn}, {ids, idn}, {sink, heads}}) floats(s, count);
        if (en) floats(entry_ids, en);
        if (bn) floats(terms.place_bias, bn);
        if (gn) floats(terms.gate, gn);
        if (tn) floats(terms.tail, tn);
        if (overlaps(out, qn, q, qn) || overlaps(out, qn, kv, kvn) || overlaps(out, qn, ids, idn) || overlaps(out, qn, sink, heads) || (en && overlaps(out, qn, entry_ids, en)) ||
            (bn && overlaps(out, qn, terms.place_bias, bn)) || (gn && overlaps(out, qn, terms.gate, gn)) || (tn && overlaps(out, qn, terms.tail, tn)))
            throw std::runtime_error(Api::prefix + "sparse attention output must be disjoint from its inputs");
        const PooledTable t = n_views ? pooled_table(layer, views, n_views, rows, ew, "sparse attention", false) : PooledTable{};
        float* o = f32(out);
        const float *qp = f32(q), *kp = f32(kv), *sk = f32(sink);
        const unsigned* ip = (const unsigned*)f32(ids);
        const unsigned* ep = en ? (const unsigned*)f32(entry_ids) : nullptr;
        const float* aux = t.aux;
        const unsigned* tab = t.rows;
        const float *bias = bn ? f32(terms.place_bias) : nullptr, *gate = gn ? f32(terms.gate) : nullptr, *tail = tn ? f32(terms.tail) : nullptr;
        const unsigned gt = terms.gate_form == GateForm::tanh ? 1u : 0u;
        const float* tail_end = tail ? tail + tn : nullptr;
        const unsigned trows = u32(tail_rows);
        // A call passing any term takes the pairs' _terms builds, which follow the plain builds in the same order (kernels/f32.gpu).
        constexpr int terms_at = kSparseScoresFew16Terms - kSparseScoresFew16;
        static_assert(kSparseValuesTile32Terms - kSparseValuesTile32 == terms_at && kSparseScoresFew16Terms == kSparseValuesTile32 + 1, "the _terms builds mirror the plain ones");
        const auto built = [&](Kernel kn) { return bias || gate || tail ? Kernel(kn + terms_at) : kn; };
        unsigned h = u32(heads), d = u32(dim), kk = u32(k), ek = u32(entry_k), kr = u32(kv_rows), tokens = t.tokens, bt = (unsigned)kBlockTokens, rf = t.rows_floats, width = t.width;
        unsigned long long bf = t.block_floats;
        unsigned kf = unsigned(kv_format), ef = unsigned(entry_format), kws = u32(kw);
        // The scratch holds a chunk of rows of at most 32 MiB: the scores by kept row and head, each tile's maxima, the kept rows and their two counts (kernels/f32.gpu).
        const size_t named = size_add(k, entry_k);
        const SinkLayout sl = sink_layout(rows, named, heads);
        const size_t chunk = sl.chunk, den_at = sl.den_at, kept_at = sl.kept_at, counts_at = sl.counts_at, need = sl.need;
        if (!sparse_ || sparse_->size() < need) sparse_ = alloc(need, Memory::device);
        uint8_t* sc = (uint8_t*)as_gpu<Api>(*sparse_).data();
        float *pt = (float*)sc, *den = (float*)(sc + den_at);
        const float** kept = (const float**)(sc + kept_at);
        unsigned* counts = (unsigned*)(sc + counts_at);
        const unsigned nm = u32(named);
        // The pair's arguments and grid follow the named rows, which grow toward the top-k from token to token, so a layer's call naming another count than its last launches alone.
        if (sparse_named_.size() <= layer) sparse_named_.resize(layer + 1, 0);
        const bool alone = sparse_named_[layer] != named;
        sparse_named_[layer] = named;
        for (size_t first = 0; first < rows; first += chunk) {
            const size_t n = std::min(chunk, rows - first);
            const unsigned fr = u32(first);
            // From kSparseWideRows rows the tile pair runs, sparse_rows' 32-head build at up to 32 heads; below them the few-row pair, its heads a block from the device's units, so that its blocks fill them.
            if (n >= kSparseWideRows) {
                const Ruled rule = plan(gpu_plan::Op::sparse_rows, kSparseRows, {{kAnyT, kAnyT, kAnyT}, n, heads, dim});
                const bool h32 = rule.pick == gpu_plan::Pick::sparse_tile32;
                const size_t tw = h32 ? kSparseTileWide32 : kSparseTileWide;
                launch(rule, built(h32 ? kSparseScoresTile32 : kSparseScoresTile), u32((named + tw - 1) / tw), u32(n),
                       Args(pt, den, kept, counts, qp, kp, ip, aux, tab, ep, h, d, kk, ek, scale, kr, tokens, bt, bf, rf, width, kf, ef, kws, fr, bias, tail, trows), 1, kThreads, 0, alone);
                launch(rule, built(h32 ? kSparseValuesTile32 : kSparseValuesTile), u32((dim + tw - 1) / tw), u32(n),
                       Args(o, (const float*)pt, (const float*)den, (const float* const*)kept, (const unsigned*)counts, sk, h, d, nm, kf, ef, fr, gate, gt, tail, tail_end), 1, kThreads, 0, alone);
                continue;
            }
            // The scores ask sparse_rows and the values sparse_values, each by the heads a block the device's units choose (cols), the values also by two columns a lane (kFills); the generic pair takes kSparseFewLeast heads.
            // Scores at twice kSparseFewMost heads take the register-tiled build, tiles twice as wide; the values kernel reads its tiles' maxima at that width.
            const auto heads_of = [](gpu_plan::Pick p) {
                return p == gpu_plan::Pick::sparse_few32 ? 32 : p == gpu_plan::Pick::sparse_few16 || p == gpu_plan::Pick::sparse_few16x2 || p == gpu_plan::Pick::values_few16 ? 16 :
                       p == gpu_plan::Pick::sparse_few8 || p == gpu_plan::Pick::values_few8 ? 8 : p == gpu_plan::Pick::sparse_few4 || p == gpu_plan::Pick::values_few4 ? 4 : kSparseFewLeast;
            };
            const Ruled scores_rule = plan(gpu_plan::Op::sparse_rows, kSparseRows, {{kAnyT, kAnyT, kAnyT}, n, heads, dim, sparse_few_heads(dev_.caps, n, heads, named, dim, kSparseFewWide, kSparseFewMost, kSparseFewLeast)});
            const size_t th = heads_of(scores_rule.pick), sw = th == 32 ? 2 * kSparseFewWide : kSparseFewWide, want = std::min(th, kSparseFewMost);
            const bool fills = sparse_few_two(dev_.caps, n, heads, dim, kSparseFewWide, want, kSparseFewMost, kSparseFewTwoPerUnit);
            const Ruled values_rule = plan(gpu_plan::Op::sparse_values, kSparseValueRows, {{kAnyT, kAnyT, kAnyT}, n, heads, dim, want, (uint16_t)(fills ? gpu_plan::kFills : 0)});
            const size_t tv = heads_of(values_rule.pick);
            const bool two = values_rule.pick == gpu_plan::Pick::sparse_few16x2;
            const auto by_heads = [](size_t w, Kernel k32, Kernel k16, Kernel k8, Kernel k4, Kernel k2) { return w == 32 ? k32 : w == 16 ? k16 : w == 8 ? k8 : w == 4 ? k4 : k2; };
            const unsigned tile = u32(sw), vw = u32((two ? 2 : 1) * kSparseFewWide);
            launch(scores_rule, built(by_heads(th, kSparseScoresFew32, kSparseScoresFew16, kSparseScoresFew8, kSparseScoresFew4, kSparseScoresFew2)), u32((named + sw - 1) / sw), u32(n),
                   Args(pt, den, kept, counts, qp, kp, ip, aux, tab, ep, h, d, kk, ek, scale, kr, tokens, bt, bf, rf, width, kf, ef, kws, fr, bias, tail, trows),
                   u32((heads + th - 1) / th), u32(th == 32 ? 256 : th * kSparseFewWide), 0, alone);
            launch(values_rule, built(two ? kSparseValuesFew16x2 : by_heads(tv, kSparseValuesFew16, kSparseValuesFew16, kSparseValuesFew8, kSparseValuesFew4, kSparseValuesFew2)), u32((dim + vw - 1) / vw), u32(n),
                   Args(o, (const float*)pt, (const float*)den, (const float* const*)kept, (const unsigned*)counts, sk, h, d, nm, tile, kf, ef, fr, gate, gt, tail, tail_end),
                   u32((heads + tv - 1) / tv),
                   u32(tv * kSparseFewWide), 0, alone);
        }
    }
    void indexer_scores(Slice out, CSlice q, size_t layer, const KVView* views, size_t n_views, CSlice w, float w_scale, size_t heads, size_t dim, ModelFormat key_format,
                        size_t n, CSlice blocks, size_t block_k, size_t block_size, IndexForm form = IndexForm::weighted_relu) override {
        if (form == IndexForm::raw_blocks) {
            if (w.buffer || blocks.buffer || block_k || key_format != ModelFormat::f32)
                throw std::runtime_error(Api::prefix + "raw index scores take no weights, candidate blocks or key format but f32");
            return raw_index_scores(out, q, layer, views, n_views, heads, dim, n, block_size);
        }
        if (!heads || heads > 1024 || !dim || n >= UINT32_MAX || (blocks.buffer && !block_size) || !std::isfinite(w_scale))
            throw std::runtime_error(Api::prefix + "invalid index score dimensions");
        size_t rows = 0;
        for (size_t vi = 0; vi < n_views && views; ++vi) rows = size_add(rows, views[vi].nq);
        if (!rows || !n) return;
        const size_t key_words = format_words(key_format, dim);
        const PooledTable t = pooled_table(layer, views, n_views, rows, key_words, "index scores", false);
        const size_t on = size_mul(rows, n), qn = size_mul(rows, size_mul(heads, dim)), wn = size_mul(rows, heads), bn = blocks.buffer ? size_mul(rows, block_k) : 0;
        for (const auto& [s, count] : {std::pair<CSlice, size_t>{out, on}, {q, qn}, {w, wn}}) floats(s, count);
        if (bn) floats(blocks, bn);
        if (overlaps(out, on, q, qn) || overlaps(out, on, w, wn) || (bn && overlaps(out, on, blocks, bn))) throw std::runtime_error(Api::prefix + "index scores output must be disjoint from its inputs");
        for (size_t vi = 0; vi < n_views; ++vi)
            if (views[vi].nq && size_add(views[vi].length, views[vi].nq) / t.tokens > n) throw std::runtime_error(Api::prefix + "index scores narrower than a row's groups");
        if (rows > 65535) throw std::runtime_error(Api::prefix + "index scores of more rows than a launch holds");
        float* o = f32(out);
        const float *qp = f32(q), *wp = f32(w);
        const float* aux = t.aux;
        const unsigned* tab = t.rows;
        const unsigned* bp = bn ? (const unsigned*)f32(blocks) : nullptr;
        unsigned nn = u32(n), h = u32(heads), d = u32(dim), tokens = t.tokens, bt = (unsigned)kBlockTokens, rf = t.rows_floats, width = t.width, bk = bn ? u32(block_k) : 0u,
                 bs = u32(block_size);
        unsigned long long bf = t.block_floats;
        unsigned kf = unsigned(key_format), kws = u32(key_words);
        // Two tile blocks fit a unit: half its shared memory under HIP, where a block may take it all, and a block's cap under CUDA, whose units hold two such blocks (Api::shared_block_cap).
        // Rows of a view in runs of kIndexTileRows share each decoded key in the tile kernel, taken where its work fills the device (tile_fills_twice); rows a view each, as decode's, keep a block a row.
        const size_t tile_shared = size_mul(size_add(kIndexTileRows, kIndexTilePositions), size_mul(dim + 4, sizeof(float))), tile_bytes = size_add(tile_shared, kIndexTileFixed);
        const bool fills = dim % 4 == 0 && rows >= size_mul(n_views, kIndexTileRows / 4) && tile_bytes <= (Api::shared_block_cap ? dev_.caps.shared_bytes : dev_.caps.shared_bytes / 2) &&
            tile_fills_twice(dev_.caps, tile_bytes, kIndexTileRows, kIndexTilePositions, rows, n);
        const Ruled tile_rule = plan(gpu_plan::Op::index_scores, kIndexScoreRows, {{kAnyT, kAnyT, kAnyT}, rows, dim, 1, 1, (uint16_t)((key_format == ModelFormat::fp4_power ? gpu_plan::kFp4Keys : 0) | (fills ? gpu_plan::kFills : 0))});
        const gpu_plan::Pick tile = tile_rule.pick;
        if (tile != gpu_plan::Pick::family) {
            const Args args(o, qp, aux, tab, wp, bp, nn, u32(rows), h, d, w_scale, tokens, bt, bf, rf, width, bk, bs, kf, kws);
            // FP4 power keys of the one dim the integer tile reads take it: the model rounds the query to FP4 power values first (deepseek4's model_format_qdq).
            if (tile == gpu_plan::Pick::index_int_tile)
                return launch(tile_rule, kIndexerScoresInt, u32((n + kIndexIntPositions - 1) / kIndexIntPositions), u32((rows + kIndexIntRows - 1) / kIndexIntRows), args);
            return launch(tile_rule, kIndexerScoresTile, u32((n + kIndexTilePositions - 1) / kIndexTilePositions), u32((rows + kIndexTileRows - 1) / kIndexTileRows), args, 1, kIndexTileThreads,
                          u32(tile_shared));
        }
        unsigned per = std::max(1u, (unsigned)kThreads / h);
        const Args args(o, qp, aux, tab, wp, bp, nn, h, d, w_scale, tokens, bt, bf, rf, width, bk, bs, kf, kws, per);
        launch(kIndexerScores, u32((n + per - 1) / per), (unsigned)rows, args);
    }
    // indexer_scores' raw form over the token rows of the layer's auxiliary plane, kRawIndexRows rows by 4 heads and one block a block (kernels/f32.gpu, llmx_raw_index_scores).
    void raw_index_scores(Slice out, CSlice q, size_t layer, const KVView* views, size_t n_views, size_t heads, size_t dim, size_t n, size_t block_size) {
        if (!heads || !dim || !block_size || n >= UINT32_MAX || size_mul(n, block_size) >= UINT32_MAX) throw std::runtime_error(Api::prefix + "invalid index score dimensions");
        if (!views && n_views) throw std::runtime_error(Api::prefix + "raw index scores without views");
        size_t rows = 0;
        for (size_t vi = 0; vi < n_views; ++vi) {
            rows = size_add(rows, views[vi].nq);
            if (views[vi].nq && (size_add(views[vi].length, views[vi].nq) + block_size - 1) / block_size > n) throw std::runtime_error(Api::prefix + "raw index scores narrower than a row's blocks");
        }
        if (!rows) return;
        const PooledTable t = pooled_table(layer, views, n_views, rows, dim, "raw index scores", true);
        const size_t on = size_mul(rows, size_mul(heads, n)), qn = size_mul(rows, size_mul(heads, dim));
        floats(out, on);
        floats(q, qn);
        if (overlaps(out, on, q, qn)) throw std::runtime_error(Api::prefix + "index scores output must be disjoint from its inputs");
        if (!n) return;
        if ((rows + kRawIndexRows - 1) / kRawIndexRows > 65535) throw std::runtime_error(Api::prefix + "raw index scores of more rows than a launch holds");
        const Args args(f32(out), f32(q), t.aux, t.rows, u32(rows), u32(heads), u32(dim), u32(n), u32(block_size), (unsigned)kBlockTokens, t.block_floats);
        launch(kRawIndexScores, u32(n), u32((rows + kRawIndexRows - 1) / kRawIndexRows), args, 1, kRawIndexThreads);
    }
    void pool_write(size_t layer, const KVView* views, size_t n_views, CSlice rows) override {
        if (!n_views) return;
        if (!views) throw std::runtime_error(Api::prefix + "pooled rows written without views");
        GpuKVStorage<Api>& s = storage(views[0]);
        for (size_t vi = 0; vi < n_views; ++vi) {
            if (&storage(views[vi]) != &s) throw std::runtime_error(Api::prefix + "pooled rows written to views of different storages");
            s.check_view(views[vi], layer, true);
        }
        const size_t tokens = s.auxiliary_pool(layer), width = s.auxiliary_pool_width(layer);
        if (!tokens || !s.auxiliary_buffer(layer)) throw std::runtime_error(Api::prefix + "pooled rows written to a layer that keeps none of their width");
        // Each group's first float in the plane, in view order and each view's groups in order.
        const size_t block_floats = s.auxiliary_block_bytes(layer) / sizeof(float), rows_floats = s.auxiliary_rows_bytes(layer) / sizeof(float);
        std::vector<unsigned long long> at;
        for (size_t vi = 0; vi < n_views; ++vi)
            for (size_t g = views[vi].length / tokens; g < size_add(views[vi].length, views[vi].nq) / tokens; ++g) {
                const size_t t = g * tokens;
                at.push_back((unsigned long long)views[vi].blocks[t / kBlockTokens] * block_floats + rows_floats + (t % kBlockTokens) / tokens * width);
            }
        if (at.empty()) return;
        const size_t n = size_mul(at.size(), width);
        floats(rows, n);
        float* aux = f32(Slice{s.auxiliary_buffer(layer).get(), 0});
        const float* src = f32(rows);
        const unsigned long long* ap = (const unsigned long long*)pass_arg(at.data(), at.size() * sizeof(unsigned long long));
        unsigned wd = u32(width);
        unsigned long long nn = n;
        const Args args(aux, src, ap, wd, nn);
        launch(kPoolWrite, u32((n + kThreads - 1) / kThreads), 1, args);
    }
    // A GLU's kernel form (kernels/quant.h, glu_value), its caps checked.
    static int glu_form(const Glu& glu) {
        const float limit = glu.limit, up_limit = glu.up_limit;
        const GluForm form = glu.form;
        if (!(limit >= 0.0f) || !std::isfinite(limit)) throw std::runtime_error(Api::prefix + "a SwiGLU limit that is negative or not finite");
        if (form == GluForm::softcap ? !(limit > 0.0f) || !(up_limit > 0.0f) || !std::isfinite(up_limit) : up_limit != 0.0f)
            throw std::runtime_error(Api::prefix + "a softcap GLU needs positive finite caps, and only it takes an up limit");
        return form == GluForm::softcap ? 2 : form == GluForm::quick_gelu;
    }
    void silu_mul(Slice dst, CSlice gate, CSlice up, size_t n, Glu glu, RowRuns runs) override {
        const float limit = glu.limit, up_limit = glu.up_limit;
        const int fm = glu_form(glu);
        if (!n) return;
        for (const CSlice& s : {CSlice(dst), gate, up}) span(*s.buffer, s.offset * sizeof(float), size_mul(n, sizeof(float)));
        float* d = f32(dst);
        const float* g = f32(gate);
        const float* u = f32(up);
        unsigned long long nn = n;
        const size_t rows = runs.n ? runs.runs[runs.n - 1].end : 0;
        const TwinOut t = twin_out(dst, n, rows && n % rows == 0 && n / rows % 32 == 0 ? twin_map(runs, rows, n / rows) : twin_map({}, 1, n));
        void* q = t.q;
        float* td = t.d;
        TwinMap map = t.map;
        const Kernel k = !t.q ? kSiluMul : t.int8 ? kSiluMulTwin8 : kSiluMulTwin16, build = twin_build(k, map);
        Args args(d, g, u, nn, limit, fm, up_limit, q, td, t.s);
        if (build != k) args.put(map);
        launch_writing({{d, n}}, build, (unsigned)((n + kThreads - 1) / kThreads), 1, args);
        keep(t, d, n);
    }
    // A row a block of 64, its reductions in one tree of 64 pairs (kernels/f32.gpu, llmx_moe_route).
    void route_experts(CSlice scores, size_t rows, size_t n_expert, size_t k, const RouteRule& rule, Slice ids, Slice weights) override {
        if (!k || k > n_expert || k > 256 || n_expert > 1024) throw std::runtime_error(Api::prefix + "routing takes 1 to 256 of at most 1024 experts");
        if (rule.score != RouteRule::Score::softmax && !std::isfinite(rule.scale)) throw std::runtime_error(Api::prefix + "a routing scale that is not finite");
        if (!rows) return;
        span(*scores.buffer, scores.offset * sizeof(float), size_mul(size_mul(rows, n_expert), sizeof(float)));
        for (const Slice& s : {ids, weights}) span(*s.buffer, s.offset * sizeof(float), size_mul(size_mul(rows, k), sizeof(float)));
        const float* sc = f32(scores);
        float* id = f32(ids);
        float* w = f32(weights);
        unsigned ne = (unsigned)n_expert, kk = (unsigned)k;
        int norm = rule.normalize;
        // The sqrt_softplus and sigmoid rules take a wave a row in the CPU's order (kernels/f32.gpu, llmx_route_biased).
        if (rule.score != RouteRule::Score::softmax) {
            const int sig = rule.score == RouteRule::Score::sigmoid;
            if (!sig) rule.factory_eps(Api::prefix);
            if (!(rule.eps >= 0.0f) || !std::isfinite(rule.eps)) throw std::runtime_error(Api::prefix + "a routing eps that is negative or not finite");
            float eps = rule.eps;
            if (rule.bias.buffer) floats(rule.bias, size_mul(rows - 1, rule.bias_stride) + n_expert);
            const float* bias = rule.bias.buffer ? f32(rule.bias) : nullptr;
            unsigned long long nr = rows, stride = rule.bias_stride;
            float scale = rule.scale;
            const Args args(sc, bias, id, w, nr, ne, kk, norm, scale, stride, sig, eps);
            return launch_writing({{id, size_mul(rows, k)}, {w, size_mul(rows, k)}}, kRouteBiased, u32(rows), 1, args, 1, 64);
        }
        rule.softmax_only(Api::name);
        const Args args(sc, id, w, ne, kk, norm);
        launch_writing({{id, size_mul(rows, k)}, {w, size_mul(rows, k)}}, kMoeRoute, (unsigned)rows, 1, args, 1, 64);
    }
    void matmul_experts(std::initializer_list<Projection> projections, CSlice X, size_t nin, size_t nrows, const Routing& routing, RowRuns runs, Dtype dtype) override {
        const size_t entries = size_mul(nrows, routing.k);
        if (projections.size() > 3) throw std::logic_error(Api::prefix + "more than three routed projections");
        if (!entries || !projections.size()) return;
        check_runs(nrows, runs);
        span(*X.buffer, X.offset * sizeof(float), size_mul(size_mul(nrows, nin), sizeof(float)));
        routed_runs(projections.begin(), projections.size(), X, nin, nrows, routing, false, runs, dtype);
    }
    // The slots' products land in scratch, then each row's weighted sum in slot order joins Y (kernels/f32.gpu, llmx_moe_combine).
    void matmul_experts_add(WeightView weight, CSlice X, Slice Y, size_t nin, size_t nout, size_t nrows, const Routing& routing, RowRuns runs, Dtype dtype,
                            const Buffer* from) override {
        const size_t entries = size_mul(nrows, routing.k);
        if (from && (!entries || !nout)) repeat_row(Y, *from, nrows, nout);
        if (!entries || !nout) return;
        if (from) span(*from, 0, size_mul(nout, sizeof(float)));
        if (walk_combine(weight, X, Y, nin, nout, nrows, routing, runs, dtype, from)) return;
        routed_parts(weight, X, nin, nout, nrows, routing, runs, dtype);
        combine_parts(Y, nout, nrows, routing, from);
    }
    // Each entry's product into moe_out_, an entry of no expert left as it was.
    void routed_parts(WeightView weight, CSlice X, size_t nin, size_t nout, size_t nrows, const Routing& routing, RowRuns runs, Dtype dtype) {
        const size_t entries = size_mul(nrows, routing.k);
        check_runs(nrows, runs);
        span(*X.buffer, X.offset * sizeof(float), size_mul(size_mul(entries, nin), sizeof(float)));
        const size_t out_bytes = moe_out_bytes(entries, nout);
        if (!moe_out_ || moe_out_->size() < out_bytes) moe_out_ = alloc(out_bytes, Memory::device);
        const Projection one{weight, Slice{moe_out_.get(), 0}, nout};
        routed_runs(&one, 1, X, nin, nrows, routing, true, runs, dtype);
    }
    // moe_out_'s parts, each row's weighted sum in j order, joining Y.
    void combine_parts(Slice Y, size_t nout, size_t nrows, const Routing& routing, const Buffer* from = nullptr) {
        const size_t k = routing.k, entries = size_mul(nrows, k);
        span(*Y.buffer, Y.offset * sizeof(float), size_mul(size_mul(nrows, nout), sizeof(float)));
        span(*routing.weights.buffer, routing.weights.offset * sizeof(float), size_mul(entries, sizeof(float)));
        float* y = f32(Y);
        const float* part = (const float*)as_gpu<Api>(*moe_out_).data();
        const float* w = f32(routing.weights);
        const float* id = f32(routing.ids);
        unsigned long long nr = nrows, no = nout;
        unsigned kk = (unsigned)k;
        // The rows start from `from`'s row, read in this launch (stride 0), or from Y itself.
        const float* y0 = from ? (const float*)as_gpu<Api>(*from).data() : y;
        unsigned long long y0s = from ? 0 : nout;
        const Args args(y, part, w, id, nr, no, kk, y0, y0s);
        const auto aligned = [](const float* p) { return ((uintptr_t)p & 15) == 0; };
        // A call's rows are its entries; the four-wide build's 16-byte loads and stores need its operands on 16 bytes.
        const Ruled r = aligned(y) && aligned(y0) && aligned(part) ? plan(gpu_plan::Op::moe_combine, kCombineRows, {{kAnyT, kAnyT, kAnyT}, entries, 1, nout}) : Ruled{};
        if (r.pick == gpu_plan::Pick::combine4) {
            launch_writing(r, {{y, size_mul(nrows, nout)}}, kMoeCombine4, (unsigned)((nrows * nout / 4 + kThreads - 1) / kThreads), 1, args);
            return;
        }
        launch_writing({{y, size_mul(nrows, nout)}}, kMoeCombine, (unsigned)((nrows * nout + kThreads - 1) / kThreads), 1, args);
    }
    // A routed down whose product the walk build would take adds its entries' weighted sum in the product's launch, up to kWalkEntries entries a row (kernels/int16.gpu, q8_0_walk_combine).
    // Each entry keeps its one-column bits and the sum moe_combine's order, so the launch gives the two launches' bits; false leaves the call to them.
    bool walk_combine(WeightView weight, CSlice X, Slice Y, size_t nin, size_t nout, size_t nrows, const Routing& routing, RowRuns runs, Dtype dtype, const Buffer* from) {
        constexpr size_t kWalkEntries = 8, kWalkOut = 8;   // kernels/int16.gpu
        const size_t k = routing.k, entries = size_mul(nrows, k);
        if (k > kWalkEntries || nrows > kGridY || weight.type != quant::GGML_TYPE_Q8_0 || !integer(weight, dtype)) return false;
        const bool int8 = dtype == Dtype::int8, conv = combine_store_ && nrows == 1 && nout == combine_store_->C;
        const TypeKernels& kinds = check_weight(weight, nin, "expert matrix", routing.n_expert);
        const TwinKernels& rk = row_form(*kinds.twin, nin, int8);
        for (size_t i = 0; i < runs.n; ++i)
            if (runs.runs[i].extent >= kinds.twin->tile_from[1][int8]) return false;
        // The int8 build holds one half-block step a lane, an entry an expert, the calls routed_runs gives llmx_q8_0_routed_half8s1; the 16-bit walk takes the calls the grouped builds leave.
        if (int8 ? rk.routed[2] != kRoutedHalf8 || entries > routing.n_expert : rk.routed[0] != kRouted16 || (rk.groups(entries, routing.n_expert, false) && routing.n_expert <= gpu_shape::kGroupExperts)) return false;
        const uint32_t flags = (int8 ? gpu_plan::kInt8 : 0) | gpu_plan::kCombine | (conv ? gpu_plan::kConvStore : 0) | (outputs(size_mul(nout, entries)) & gpu_plan::kManyOutputs) |
                               (nin / 32 < dev_.caps.subgroup_size ? gpu_plan::kShortRow : 0);
        const Ruled rule = ask(gpu_plan::Op::routed_rows, kRoutedRows, {{kQ8T, kAnyT, kAnyT}, entries, nin, nout, 1, flags});
        if (rule.pick != gpu_plan::Pick::q8_walk_add && rule.pick != gpu_plan::Pick::q8_add_conv) return false;
        const unsigned* ids = (const unsigned*)f32(routing.ids);
        const Projection one{weight, Y, nout};
        RoutedCall c = routed_call(&one, 1, nin, rk, ids, 1, routing.n_expert);
        const Kernel adds[4] = {kRouted16Walk2Add, kRouted16Walk3Add, kRouted16Walk5Add, kRoutedHalf8WalkAdd},
                     conv_adds[4] = {kRouted16Walk2AddConv, kRouted16Walk3AddConv, kRouted16Walk5AddConv, kRoutedHalf8WalkAddConv};
        const unsigned passes = gpu_shape::walk_passes(dev_.caps.subgroup_size, nin);
        const int h = int8 ? 3 : passes == 2 ? 0 : passes == 3 ? 1 : 2;
        check_grid(weight, nin, nout, routing.n_expert);
        span(*weight.data.buffer, weight.data.offset * sizeof(float), quant::row_bytes(weight.type, nin, size_mul(routing.n_expert, nout)));
        span(*routing.ids.buffer, routing.ids.offset * sizeof(float), size_mul(entries, sizeof(float)));
        half_span(int8 ? 2 : 0, entries, nin);
        auto [q, d, xs] = twin_of(X, entries, nin, int8, twin_map({}, entries, nin), false);
        (void)xs;
        float* y = f32(Y);
        const float* w = f32(routing.weights);
        const float* y0 = from ? (const float*)as_gpu<Api>(*from).data() : y;
        unsigned long long ni = nin, y0s = from ? 0 : nout;
        unsigned kk = (unsigned)k;
        const Args args(c, q, d, ni, y, w, y0, y0s, kk);
        const unsigned blocks = (unsigned)((nout + kWalkOut - 1) / kWalkOut), threads = unsigned(64 * kWalkEntries);
        if (rule.pick == gpu_plan::Pick::q8_add_conv) {
            launch_writing(took(rule), {{y, nout}, {combine_store_->out, nout}}, conv_adds[h], blocks, 1, Args(c, q, d, ni, y, w, y0, y0s, kk, *combine_store_), 1, threads);
            conv_stored_ = true;
        } else
            launch_writing(took(rule), {{y, size_mul(nrows, nout)}}, adds[h], blocks, (unsigned)nrows, args, 1, threads);
        record_matrix_path(int8 ? MatrixPath::block_int8 : MatrixPath::block_int16);
        return true;
    }
    void moe_act(const MoeStep& m, CSlice h, size_t nin, size_t rows, const Routing& routing, RowRuns runs, Dtype dtype) override {
        if (!walk_glu(m.gate, m.up, m.act, m.glu, h, nin, rows, &routing, runs, dtype)) Backend::moe_act(m, h, nin, rows, routing, runs, dtype);
    }
    void glu_products(const Projection& gate, const Projection& up, Slice act, Glu glu, CSlice X, size_t nin, size_t rows, RowRuns runs, Dtype dtype) override {
        if (rows != 1 || gate.in.buffer || up.in.buffer || !walk_glu(gate, up, act, glu, X, nin, rows, nullptr, runs, dtype)) Backend::glu_products(gate, up, act, glu, X, nin, rows, runs, dtype);
    }
    // Gate and up products that both take the walk build at eight rows a wave, or in the int8 class the half-block build at most three steps a lane, form their GLU and flat twin in their launch (kernels/int16.gpu, q8_0_walk_glu).
    // Routed, an entry is a row's pick, and dense the one row is the one entry of expert 0; each output keeps the bits of the products and silu_mul, and false leaves the act to them.
    bool walk_glu(const Projection& gate, const Projection& up, Slice act_s, const Glu& glu, CSlice h, size_t nin, size_t nrows, const Routing* routing, RowRuns runs, Dtype dtype) {
        constexpr size_t kGluOut = 32, kGluWaves = 8;   // kernels/int16.gpu
        const size_t k = routing ? routing->k : 1, n_expert = routing ? routing->n_expert : 1, entries = size_mul(nrows, k), ff = gate.rows;
        const char* what = routing ? "expert matrix" : "matrix";
        const Projection gu[2] = {gate, up};
        const bool int8 = dtype == Dtype::int8;
        if (!entries || entries > kGridY || !ff || ff % kGluOut || up.rows != ff || !integer(gu, 2, dtype)) return false;
        for (const Buffer* b : {h.buffer, (const Buffer*)act_s.buffer, (const Buffer*)gate.out.buffer, (const Buffer*)up.out.buffer})
            if (as_gpu<Api>(*b).host_ptr()) return false;
        const TypeKernels& kinds = check_weight(gate.weight, nin, what, n_expert);
        const TwinKernels& rk = row_form(*kinds.twin, nin, int8);
        for (size_t i = 0; i < runs.n; ++i)
            if (runs.runs[i].extent >= kinds.twin->tile_from[0][int8]) return false;
        // The int8 build is a routed call's, an entry an expert, which reads each expert's rows once as the grouped build would; the 16-bit walk takes the calls the grouped builds leave.
        if (int8 ? !routing || rk.routed[2] != kRoutedHalf8 || entries > n_expert : rk.routed[0] != kRouted16 || (routing && rk.groups(entries, n_expert, false) && n_expert <= gpu_shape::kGroupExperts)) return false;
        // The 16-bit build holds eight rows a wave, so its call states kManyOutputs where its outputs at eight a wave give each compute unit row_walk_waves_per_cu waves.
        const uint32_t flags = int8 ? gpu_plan::kInt8 : outputs(size_mul(ff, entries)) & gpu_plan::kManyOutputs;
        const Ruled rule = ask(gpu_plan::Op::routed_glu, kGluRows, {{(int)gate.weight.type, (int)up.weight.type, kAnyT}, entries, nin, 2 * ff, 1, flags});
        if (rule.pick != gpu_plan::Pick::q8_walk_glu) return false;
        const Kernel kernel = int8 ? kRoutedHalf8Walk3Glu : gpu_shape::walk_passes(dev_.caps.subgroup_size, nin) == 3 ? kRouted16Walk3Glu : kRouted16Walk5Glu;
        const unsigned* ids = routing ? (const unsigned*)f32(routing->ids) : nullptr;
        RoutedCall c = routed_call(gu, 2, nin, rk, ids, k, n_expert);
        const float limit = glu.limit, up_limit = glu.up_limit;
        const int form = glu_form(glu);
        check_runs(nrows, runs);
        span(*h.buffer, h.offset * sizeof(float), size_mul(size_mul(nrows, nin), sizeof(float)));
        if (routing) span(*routing->ids.buffer, routing->ids.offset * sizeof(float), size_mul(entries, sizeof(float)));
        span(*act_s.buffer, act_s.offset * sizeof(float), size_mul(size_mul(entries, ff), sizeof(float)));
        for (const Projection& p : gu) {
            check_weight(p.weight, nin, what, n_expert);
            check_grid(p.weight, nin, p.rows, n_expert);
            span(*p.weight.data.buffer, p.weight.data.offset * sizeof(float), quant::row_bytes(p.weight.type, nin, size_mul(n_expert, p.pitch ? p.pitch : p.rows)));
        }
        half_span(int8 ? 2 : 0, nrows, nin);
        auto [q, d, xs] = twin_of(h, nrows, nin, int8, twin_map({}, nrows, nin), false);
        (void)xs;
        // The act's twin goes to the slot h's twin does not hold, as silu_mul's would, in the call's class.
        float* act = f32(act_s);
        const size_t n = entries * ff;
        const TwinOut t = twin_out(act_s, n, twin_map({}, 1, n), (int8 ? 2 : 1) | (want_sums_ ? 4 : 0));
        unsigned long long ni = nin;
        const Args args(c, q, d, ni, act, t.q, t.d, t.s, limit, form, up_limit);
        launch_writing(took(rule), {{act, n}}, kernel, (unsigned)(ff / kGluOut), (unsigned)entries, args, 1, unsigned(64 * kGluWaves));
        keep(t, act, n);
        for (const Projection& p : gu) forget_written(f32(p.out), n);
        record_matrix_path(int8 ? MatrixPath::block_int8 : MatrixPath::block_int16);
        return true;
    }
    void add(Slice dst, CSlice src, size_t n) override {
        if (!n) return;
        for (const CSlice& s : {CSlice(dst), src}) span(*s.buffer, s.offset * sizeof(float), size_mul(n, sizeof(float)));
        float* d = f32(dst);
        const float* s = f32(src);
        unsigned long long nn = n;
        const Args args(d, s, nn);
        launch(kAdd, (unsigned)((n + kThreads - 1) / kThreads), 1, args);
    }

    KVLayout kv_layout() const override { return {kBlockTokens}; }
    std::unique_ptr<KVStorage> kv_alloc(size_t layers, size_t n_head_kv, size_t head_dim, size_t max_tokens, KVType k_type, KVType v_type,
                                        const std::vector<size_t>& auxiliary_widths, const std::vector<AuxiliaryPool>& auxiliary_pools,
                                        const std::vector<KVShape>& layer_shapes) override {
        const std::vector<KVShape> shapes = BlockKVStorage::shapes(Api::name, layers, n_head_kv, head_dim, layer_shapes);
        if (shapes.empty()) throw std::runtime_error(Api::prefix + "invalid KV storage shape");
        for (const KVShape& shape : shapes) {
            if (shape.heads && shape.dim == 0) throw std::runtime_error(Api::prefix + "invalid KV storage shape");
            if (shape.heads && shape.dim > kThreads) throw std::runtime_error(Api::prefix + "a KV head wider than " + std::to_string(kThreads) + " is not implemented");
        }
        return std::make_unique<GpuKVStorage<Api>>(*this, shapes, max_tokens, k_type, v_type, auxiliary_widths, auxiliary_pools);
    }
    void kv_write(size_t layer, const KVView* views, size_t n_views, CSlice k, CSlice v, CSlice auxiliary) override {
        if (n_views && !views) throw std::runtime_error(Api::prefix + "KV write without views");
        if (!n_views) {
            if (auxiliary.buffer) throw std::runtime_error(Api::prefix + "auxiliary KV rows supplied without views");
            return;
        }
        const KvTargets t = kv_targets(layer, views, n_views);
        GpuKVStorage<Api>& s = *t.s;
        const size_t floats = size_mul(size_mul(t.rows, s.heads(layer)), s.dim(layer));
        span(*k.buffer, k.offset * sizeof(float), size_mul(floats, sizeof(float)));
        span(*v.buffer, v.offset * sizeof(float), size_mul(floats, sizeof(float)));
        // A layer's auxiliary rows go into its own plane of the same blocks, token-major, through the shared storage's copies (BlockKVStorage::write_aux).
        s.validate_auxiliary(layer, auxiliary, t.rows);
        if (!t.rows) return;
        s.write_aux(layer, views, n_views, auxiliary);
        void* kc = t.kc;
        void* vc = t.vc;
        const float* kp = f32(k);
        const float* vp = f32(v);
        const int* bp = t.blocks;
        const int* sp = t.slots;
        unsigned heads = (unsigned)s.heads(layer), dim = (unsigned)s.dim(layer);
        int bt = (int)kBlockTokens, kh = t.k_half, vh = t.v_half;
        // A thread an element, so a narrow head leaves no lane of a block idle.
        if (floats > UINT32_MAX) throw std::runtime_error("kv_write: more than 2^32 elements in one write");
        unsigned n = (unsigned)floats;
        const Args args(kc, vc, kp, vp, bp, sp, heads, dim, bt, kh, vh, n);
        launch(kKvWrite, (unsigned)((floats + kThreads - 1) / kThreads), 1, args);
    }
    // q and k normed and rotated and the KV write in one launch under rope_kv:0, where every head fits a block and k's and v's rows are dense; otherwise the ops one at a time.
    void norm_rope_kv(Slice q, size_t q_stride, size_t n_head, CSlice q_w, Slice k, CSlice v, size_t kv_stride, size_t n_head_kv, CSlice k_w,
                      const RopeArgs& rope, size_t rows, size_t layer, const KVView* views, size_t n_views) override {
        const size_t dim = 2 * rope.half;
        const Ruled rule = rows && n_views && n_head && n_head_kv && rope.half && kv_stride == size_mul(n_head_kv, dim)
                               ? ask(gpu_plan::Op::rope_kv, kRopeKvPlan, {{kAnyT, kAnyT, kAnyT}, rows, dim, size_add(n_head, n_head_kv), 1})
                               : Ruled{};
        if (rule.pick != gpu_plan::Pick::rope_write)
            return Backend::norm_rope_kv(q, q_stride, n_head, q_w, k, v, kv_stride, n_head_kv, k_w, rope, rows, layer, views, n_views);
        if (!views) throw std::runtime_error(Api::prefix + "KV write without views");
        if (!rope.pos) throw std::runtime_error(Api::prefix + "partial rope without positions");
        const KvTargets t = kv_targets(layer, views, n_views);
        GpuKVStorage<Api>& s = *t.s;
        if (t.rows != rows || !s.holds(layer, n_head_kv, dim)) throw std::runtime_error(Api::prefix + "norm_rope_kv inputs do not match the KV storage");
        span(*q.buffer, q.offset * sizeof(float), size_mul(size_add(size_mul(rows - 1, q_stride), size_mul(n_head, dim)), sizeof(float)));
        for (const CSlice& x : {CSlice(k), v}) span(*x.buffer, x.offset * sizeof(float), size_mul(size_mul(rows, kv_stride), sizeof(float)));
        for (const CSlice& w : {q_w, k_w})
            if (w.buffer) span(*w.buffer, w.offset * sizeof(float), size_mul(dim, sizeof(float)));
        const size_t table = size_mul(size_add(*std::max_element(rope.pos, rope.pos + rows), 1), rope.half * sizeof(float));
        span(*rope.cos.buffer, rope.cos.offset * sizeof(float), table);
        span(*rope.sin.buffer, rope.sin.offset * sizeof(float), table);
        float* qp = f32(q);
        float* kp = f32(k);
        const float* vp = f32(v);
        const float* qw = q_w.buffer ? f32(q_w) : nullptr;
        const float* kw = k_w.buffer ? f32(k_w) : nullptr;
        const float* c = f32(rope.cos);
        const float* sn = f32(rope.sin);
        const unsigned* p = (const unsigned*)pass_arg(rope.pos, rows * sizeof(uint32_t));
        unsigned long long qs = q_stride;
        int nh = (int)n_head, nkv = (int)n_head_kv, hf = (int)rope.half, bt = (int)kBlockTokens, kh = t.k_half, vh = t.v_half;
        float eps = rope.eps;
        void* kc = t.kc;
        void* vc = t.vc;
        const int* bp = t.blocks;
        const int* sp = t.slots;
        const Args args(qp, qs, nh, qw, kp, vp, nkv, kw, hf, eps, c, sn, p, kc, vc, bp, sp, bt, kh, vh);
        launch(took(rule), kNormRopeKv, (unsigned)rows, (unsigned)(n_head + n_head_kv), args);
    }
    // Partial norm-rope on strided Q, dense K (with KV write and device-side auxiliary copy), and optional indexer Q heads in one launch under rope_kv_aux:0 (kernels/f32.gpu, llmx_norm_rope_kv_aux).
    void norm_rope_kv_aux(const NormRopeKvAux& a, size_t rows, size_t layer, const KVView* views, size_t n_views) override {
        const size_t D = a.head_dim, half = a.rope_dim / 2;
        if (!rows || !n_views || !a.n_head || !a.n_head_kv || !D || !a.rope_dim || a.rope_dim % 2 || a.rope_dim > D || a.streams.count != 1 ||
            (a.n_head_iq && (!a.iq_dim || a.rope_dim > a.iq_dim)))
            return Backend::norm_rope_kv_aux(a, rows, layer, views, n_views);
        if (!views) throw std::runtime_error(Api::prefix + "KV write without views");
        if (!a.pos) throw std::runtime_error(Api::prefix + "partial rope without positions");
        const KvTargets t = kv_targets(layer, views, n_views);
        GpuKVStorage<Api>& s = *t.s;
        if (t.rows != rows || !s.holds(layer, a.n_head_kv, D)) throw std::runtime_error(Api::prefix + "norm_rope_kv_aux inputs do not match the KV storage");
        const size_t aux_w = s.auxiliary_width(layer);
        const Ruled rule = ask(gpu_plan::Op::rope_kv_aux, kRopeKvAuxPlan, {{kAnyT, kAnyT, kAnyT}, rows, D, a.n_head_iq ? a.iq_dim : 0, aux_w});
        if (rule.pick != gpu_plan::Pick::rope_write_aux) return Backend::norm_rope_kv_aux(a, rows, layer, views, n_views);
        s.validate_auxiliary(layer, a.auxiliary, rows);
        const size_t q_dst_stride = size_mul(a.n_head, D), kv_stride = size_mul(a.n_head_kv, D), iq_stride = size_mul(a.n_head_iq, a.iq_dim);
        const size_t q_dst_floats = size_mul(rows, q_dst_stride), kv_floats = size_mul(rows, kv_stride), iq_floats = size_mul(rows, iq_stride);
        const size_t q_src_floats = size_add(size_add(size_mul(rows - 1, a.q_src_stride), size_mul(a.n_head - 1, a.q_src_head_stride)), D);
        const bool q_in_place = a.q.buffer == a.q_src.buffer && a.q.offset == a.q_src.offset && a.q_src_stride == q_dst_stride && a.q_src_head_stride == D;
        if ((!q_in_place && overlaps(a.q, q_dst_floats, a.q_src, q_src_floats)) ||
            overlaps(a.q, q_dst_floats, a.k, kv_floats) || overlaps(a.q, q_dst_floats, a.v, kv_floats) ||
            (a.n_head_iq && (overlaps(a.q, q_dst_floats, a.iq, iq_floats) || overlaps(a.k, kv_floats, a.iq, iq_floats) || overlaps(a.v, kv_floats, a.iq, iq_floats))) ||
            (aux_w && (overlaps(a.q, q_dst_floats, a.auxiliary, size_mul(rows, aux_w)) || overlaps(a.k, kv_floats, a.auxiliary, size_mul(rows, aux_w)) ||
                       (a.n_head_iq && overlaps(a.iq, iq_floats, a.auxiliary, size_mul(rows, aux_w))))))
            return Backend::norm_rope_kv_aux(a, rows, layer, views, n_views);
        span(*a.q.buffer, a.q.offset * sizeof(float), size_mul(q_dst_floats, sizeof(float)));
        span(*a.q_src.buffer, a.q_src.offset * sizeof(float), size_mul(q_src_floats, sizeof(float)));
        for (const CSlice& x : {CSlice(a.k), a.v}) span(*x.buffer, x.offset * sizeof(float), size_mul(kv_floats, sizeof(float)));
        for (const CSlice& w : {a.q_w, a.k_w})
            if (w.buffer) span(*w.buffer, w.offset * sizeof(float), size_mul(D, sizeof(float)));
        if (a.n_head_iq) {
            span(*a.iq.buffer, a.iq.offset * sizeof(float), size_mul(iq_floats, sizeof(float)));
            if (a.iq_w.buffer) span(*a.iq_w.buffer, a.iq_w.offset * sizeof(float), size_mul(a.iq_dim, sizeof(float)));
        }
        const size_t table = size_mul(size_add(*std::max_element(a.pos, a.pos + rows), 1), half * sizeof(float));
        span(*a.cos.buffer, a.cos.offset * sizeof(float), table);
        span(*a.sin.buffer, a.sin.offset * sizeof(float), table);
        float* qp = f32(a.q);
        const float* qs = f32(a.q_src);
        unsigned long long qds = q_dst_stride, qss = a.q_src_stride, qsh = a.q_src_head_stride;
        int nh = (int)a.n_head, nkv = (int)a.n_head_kv, niq = (int)a.n_head_iq, idim = (int)a.iq_dim, dm = (int)D, hf = (int)half;
        const float* qw = a.q_w.buffer ? f32(a.q_w) : nullptr;
        float* kp = f32(a.k);
        const float* vp = f32(a.v);
        const float* kw = a.k_w.buffer ? f32(a.k_w) : nullptr;
        float* iqp = a.n_head_iq ? f32(a.iq) : nullptr;
        const float* iqw = a.n_head_iq && a.iq_w.buffer ? f32(a.iq_w) : nullptr;
        float eps = a.eps;
        const float* c = f32(a.cos);
        const float* sn = f32(a.sin);
        const unsigned* p = (const unsigned*)pass_arg(a.pos, rows * sizeof(uint32_t));
        void* kc = t.kc;
        void* vc = t.vc;
        const int* bp = t.blocks;
        const int* sp = t.slots;
        int bt = (int)kBlockTokens, kh = t.k_half, vh = t.v_half;
        float* aux_dst = aux_w ? (float*)as_gpu<Api>(*s.auxiliary_buffer(layer)).data() : nullptr;
        const float* aux_src = aux_w ? f32(a.auxiliary) : nullptr;
        unsigned long long aux_bf = aux_w ? s.auxiliary_block_bytes(layer) / sizeof(float) : 0ull;
        int aw = (int)aux_w;
        const Args args(qp, qs, qds, qss, qsh, nh, qw, kp, vp, nkv, kw, iqp, niq, idim, iqw, dm, hf, eps, c, sn, p, kc, vc, bp, sp, bt, kh, vh, aux_dst, aux_src, aux_bf, aw);
        launch(took(rule), kNormRopeKvAux, (unsigned)rows, (unsigned)(a.n_head + a.n_head_kv + a.n_head_iq), args);
    }
    void attention(CSlice Q, size_t layer, const KVView* views, size_t n_views, Slice out, int n_head, int n_head_kv, int head_dim,
                   const AttentionTerms* terms = nullptr) override {
        attend(Q, layer, views, n_views, out, n_head, n_head_kv, head_dim, true, terms);
    }
    // The gate rewrites the output and writes the twin a product reads, so the attention writes none of its own; attention with terms applies it in its final store.
    void gated_attention(CSlice Q, size_t layer, const KVView* views, size_t n_views, Slice out, int n_head, int n_head_kv, int head_dim, const OutputGate& g,
                         const AttentionTerms* terms = nullptr) override {
        if (attend(Q, layer, views, n_views, out, n_head, n_head_kv, head_dim, false, terms, &g)) return;
        sigmoid_mul(out, out, g.gate, g.rows, (size_t)n_head, (size_t)head_dim, g.stride, g.head_stride, g.runs);
    }
    // Rows of causal views below the tile rows, heads 256 wide, one rope stream and each gate beside its q head in raw, take a launch a row in row order once the call holds one row or a row reaches gated_shared_from.
    // The rule reads a row's own history, so a row has the same bits alone and beside others; views that take the tiles and every other call take the base's four calls.
    void gated_attention_layer(const GatedLayer& in, size_t layer, const KVView* views, size_t n_views, Slice out, int n_head, int n_head_kv, int head_dim, const OutputGate& g) override {
        const auto by_row = [&](const KVView& v) { return v.causal && !v.window && !v.first && (v.extent ? v.extent : v.nq) < dev_.profile.attention_tile_rows; };
        const bool shape = n_views && views && head_dim == 256 && in.streams.count == 1 && in.rope_dim && in.rope_dim % 2 == 0 && in.rope_dim <= (size_t)head_dim && in.pos && in.q_w.buffer &&
                           in.k_w.buffer && n_head > 0 && n_head_kv > 0 && n_head % n_head_kv == 0 && g.gate.buffer == in.raw.buffer && g.gate.offset == in.raw.offset + (size_t)head_dim &&
                           g.stride == 2 * (size_t)n_head * (size_t)head_dim && g.head_stride == 2 * (size_t)head_dim;
        const bool sharable = shape && in.rope_dim == 64 && n_head / n_head_kv >= 2 && n_head / n_head_kv <= 8 && (size_t)n_head_kv <= kDeltaCounters && kernels_[kAttentionGatedShared256] &&
                              dev_.profile.gated_shared_from != SIZE_MAX && dev_.caps.subgroup_size == 64 && storage(views[0]).k_type() == KVType::f16 && storage(views[0]).v_type() == KVType::f16;
        bool rows_go = false, all_by_row = true;
        for (size_t i = 0; shape && i < n_views; ++i) {
            if (!views[i].nq) continue;
            all_by_row = all_by_row && by_row(views[i]);
            rows_go = rows_go || (by_row(views[i]) && (g.rows == 1 || (sharable && views[i].length + views[i].nq >= dev_.profile.gated_shared_from)));
        }
        if (!rows_go) return Backend::gated_attention_layer(in, layer, views, n_views, out, n_head, n_head_kv, head_dim, g);
        GpuKVStorage<Api>& s = storage(views[0]);
        s.validate_auxiliary(layer, CSlice{}, 1);
        if (!s.holds(layer, (size_t)n_head_kv, (size_t)head_dim)) throw std::runtime_error(Api::prefix + "attention outside the KV view");
        const KvTargets t = kv_targets(layer, views, n_views);
        const size_t D = (size_t)head_dim, Hq = (size_t)n_head, Hkv = (size_t)n_head_kv, half = in.rope_dim / 2, floats = Hq * D, rows = g.rows;
        if (t.rows != rows) throw std::runtime_error(Api::prefix + "gated attention rows differ from its views' rows");
        span(*in.raw.buffer, in.raw.offset * sizeof(float), size_mul(size_mul(2 * Hq * D, rows), sizeof(float)));
        span(*in.k.buffer, in.k.offset * sizeof(float), size_mul(size_mul(Hkv * D, rows), sizeof(float)));
        span(*in.v.buffer, in.v.offset * sizeof(float), size_mul(size_mul(Hkv * D, rows), sizeof(float)));
        span(*out.buffer, out.offset * sizeof(float), size_mul(size_mul(floats, rows), sizeof(float)));
        for (const CSlice& w : {in.q_w, in.k_w}) span(*w.buffer, w.offset * sizeof(float), size_mul(D, sizeof(float)));
        const size_t most_pos = *std::max_element(in.pos, in.pos + rows), table_bytes = size_mul(size_add(most_pos, 1), half * sizeof(float));
        span(*in.cos.buffer, in.cos.offset * sizeof(float), table_bytes);
        span(*in.sin.buffer, in.sin.offset * sizeof(float), table_bytes);
        const unsigned* pp = (const unsigned*)pass_arg(in.pos, rows * sizeof(uint32_t));
        const float *raw0 = f32(in.raw), *qw = f32(in.q_w), *kw = f32(in.k_w), *kr0 = f32(in.k), *vp0 = f32(in.v), *c = f32(in.cos), *sn = f32(in.sin);
        float* o = f32(out);
        float eps = in.eps, scale = 1.0f / std::sqrt((float)head_dim);
        int hf = (int)half, hq = n_head, hkv = n_head_kv, bt = (int)kBlockTokens, kh = t.k_half, vh = t.v_half;
        // A view on the base's calls breaks the output into parts, so no twin of the whole is written then.
        StreamTwin tw = all_by_row ? stream_twin(out, rows, floats, g.runs) : StreamTwin{};
        // Sized for the most splits and the shared row's parts and slots, so the pointer stays put as a row's splits grow and whichever kernel it takes.
        const size_t need = std::max(attention_parts_bytes(1, Hq, dev_.profile.attention_split_max_wide, D), sharable ? gated_shared_bytes(Hq) : 0);
        size_t row = 0;
        for (size_t vi = 0; vi < n_views; ++vi) {
            const KVView& view = views[vi];
            if (!view.nq) continue;
            if (!by_row(view)) {
                GatedLayer part = in;
                part.q.offset += row * floats;
                part.raw.offset += row * 2 * floats;
                part.k.offset += row * Hkv * D;
                part.v.offset += row * Hkv * D;
                part.pos += row;
                OutputGate gate = g;
                gate.gate.offset += row * 2 * floats;
                gate.rows = view.nq;
                gate.runs = {};
                Backend::gated_attention_layer(part, layer, &view, 1, {out.buffer, out.offset + row * floats}, n_head, n_head_kv, head_dim, gate);
                row += view.nq;
                continue;
            }
            const size_t used = s.check_view(view, layer, false);
            for (size_t b = 0; b < view.nq; ++b, ++row) {
                // The row's end, its block and slot, then the view's blocks, in one pass argument, so every pointer keeps its place as the table grows a block (runs).
                const size_t at = view.length + b, len = at + 1;
                std::vector<int32_t> table{(int32_t)len, view.blocks[at / kBlockTokens], (int32_t)(at % kBlockTokens)};
                table.insert(table.end(), view.blocks, view.blocks + used);
                const int *ep = (const int*)pass_arg(table.data(), table.size() * sizeof(int32_t)), *target = ep + 1, *tp = ep + 3;
                const float *raw = raw0 + row * 2 * floats, *kr = kr0 + row * Hkv * D, *vp = vp0 + row * Hkv * D;
                const unsigned* pr = pp + row;
                int at_row = (int)row;
                if (sharable && len >= dev_.profile.gated_shared_from) {
                    // Every compute unit takes a block a kv head at every length, so a decode's launch keeps one shape.
                    const size_t units = gated_shared_parts(), slots_at = gated_shared_slots(Hq);
                    if (!parts_ || parts_->size() < need) parts_ = alloc(need, Memory::device);
                    unsigned* counter = block_counters();
                    float *parts = (float*)as_gpu<Api>(*parts_).data(), *slots = parts + slots_at;
                    int np = (int)units;
                    const Args args(raw, qw, kr, vp, kw, eps, c, sn, pr, o, t.kc, t.vc, tp, ep, target, hq, hkv, scale, np, parts, slots, counter, tw.q, tw.d, tw.s, tw.level, tw.map, tw.major, at_row);
                    launch_writing({{o + row * floats, floats}}, kAttentionGatedShared256, u32(size_mul(Hkv, units)), 1, args, 1, 512);
                    continue;
                }
                // The grid takes the splits rounded up to a power of two and the kernels count the length's own splits from the end, so a decode's launches change shape 7 times over a context, not every chunk (runs).
                int chunk = (int)dev_.profile.attention_split_chunk, max_parts = (int)dev_.profile.attention_split_max_wide;
                const size_t splits = attention_splits(D, len);
                size_t pow2 = 1;
                while (pow2 < splits) pow2 *= 2;
                const int width = (int)std::min(pow2, (size_t)max_parts);
                if (width > 1 && (!parts_ || parts_->size() < need)) parts_ = alloc(need, Memory::device);
                float* parts = width > 1 ? (float*)as_gpu<Api>(*parts_).data() : nullptr;
                const int tl = width > 1 ? 0 : tw.level;
                const Args args(raw, qw, kr, vp, kw, eps, c, sn, pr, hf, o, t.kc, t.vc, tp, ep, target, hq, hkv, bt, kh, vh, scale, width, chunk, max_parts, parts, tw.q, tw.d, tw.s, tl, tw.map, tw.major, at_row);
                launch_writing({{o + row * floats, floats}}, kAttentionGated256, (unsigned)(Hq * width), 1, args);
                if (width > 1) {
                    const Args margs(parts, o, ep, chunk, max_parts, raw, tw.q, tw.d, tw.s, tw.level, tw.map, tw.major, at_row, hq);
                    launch_writing({{o + row * floats, floats}}, kAttentionGatedMerge256, (unsigned)Hq, 1, margs);
                }
            }
        }
        if (all_by_row) keep(tw.t, o, size_mul(rows, floats));
    }
    // The shared gated row's parts a kv head, a part a compute unit, at most the 64 lanes its merge holds one in, and its scratch: the parts, then a slot a q head on a 64-byte boundary.
    size_t gated_shared_parts() const { return std::clamp<size_t>(dev_.caps.compute_units, 1, 64); }
    size_t gated_shared_slots(size_t heads) const { return (attention_parts_bytes(1, heads, gated_shared_parts(), 256) / sizeof(float) + 15) / 16 * 16; }
    size_t gated_shared_bytes(size_t heads) const { return size_mul(size_add(gated_shared_slots(heads), size_mul(heads, 256)), sizeof(float)); }
    // Returns whether it applied `gate`, which only attention with terms takes.
    bool attend(CSlice Q, size_t layer, const KVView* views, size_t n_views, Slice out, int n_head, int n_head_kv, int head_dim, bool twin, const AttentionTerms* terms = nullptr,
                const OutputGate* gate = nullptr) {
        if (n_views && !views) throw std::runtime_error(Api::prefix + "attention without views");
        // Terms of neither part are no terms, with the bits of the call without them.
        if (terms && !terms->rank && !terms->rel.buffer && !terms->table.buffer && !terms->sink.buffer) terms = nullptr;
        if (n_head <= 0 || n_head_kv <= 0 || n_head % n_head_kv != 0 || head_dim <= 0 || head_dim > (int)kThreads)
            throw std::runtime_error(Api::prefix + "invalid attention dimensions");
        if (!n_views) return false;
        GpuKVStorage<Api>& s = storage(views[0]);
        if (!s.holds(layer, (size_t)n_head_kv, (size_t)head_dim)) throw std::runtime_error(Api::prefix + "attention outside the KV view");
        // Views whose extent reaches attention_tile_rows, causal of 128- or 256-wide heads or non-causal of 64-wide, take the tile kernel, the rest the chunk kernel, by the view's extent and never by the call's rows.
        const size_t tile_rows = dev_.profile.attention_tile_rows;
        std::vector<int32_t> table, firsts, ends, wide, starts, narrow_rows;
        std::vector<RowRun> runs;   // the views as the rows' runs, for the layout of the twin written beside the output
        int32_t row0 = 0, tiles = 0;
        bool windowed = false;
        for (size_t vi = 0; vi < n_views; ++vi) {
            const KVView& view = views[vi];
            if (&storage(view) != &s) throw std::runtime_error(Api::prefix + "attention over views of different storages");
            const size_t used = s.check_view(view, layer, false);
            const int32_t first = (int32_t)table.size();
            table.insert(table.end(), view.blocks, view.blocks + used);
            const size_t extent = view.extent ? view.extent : view.nq;
            const bool tiled = !terms && !view.window && !view.first && extent >= tile_rows && (view.causal ? head_dim == 128 || head_dim == 256 : head_dim == 64) && view.nq;
            if (tiled) {
                wide.insert(wide.end(), {row0, (int32_t)view.nq, (int32_t)view.length, first, tiles});
                const size_t tq = gpu_shape::attention_tile_queries((unsigned)head_dim);
                tiles += (int32_t)((view.nq + tq - 1) / tq);
            }
            // A windowed row's end is its span, the positions from its start, the later of its window's start and the view's first held position, through its own or a non-causal view's last (CpuBackend::attention).
            for (size_t b = 0; b < view.nq; ++b) {
                if (!tiled) narrow_rows.push_back((int32_t)firsts.size());
                const size_t own = view.length + b + 1, end = view.causal ? own : view.length + view.nq, anchor = view.tail_window && !view.causal ? view.length + view.nq : own, begin = std::max(view.first, view.window && anchor > view.window ? anchor - view.window : 0);
                firsts.push_back(first);
                ends.push_back(tiled ? 0 : (int32_t)(end - begin));
                starts.push_back((int32_t)begin);
                windowed = windowed || begin;
            }
            row0 += (int32_t)view.nq;
            if (view.nq) runs.push_back({(size_t)row0, extent});
        }
        const size_t rows = firsts.size(), nr = narrow_rows.size();
        if (!rows) return false;
        const bool narrow = nr != 0;
        const size_t floats = size_mul(size_mul(rows, (size_t)n_head), (size_t)head_dim);
        span(*Q.buffer, Q.offset * sizeof(float), size_mul(floats, sizeof(float)));
        span(*out.buffer, out.offset * sizeof(float), size_mul(floats, sizeof(float)));
        const float* q = f32(Q);
        float* o = f32(out);
        const void* kc = as_gpu<Api>(*s.k_buffer(layer)).data();
        const void* vc = as_gpu<Api>(*s.v_buffer(layer)).data();
        // The firsts, ends, tile views, under a window the starts, the rows of the per-row kernels and the table in one set, which every layer of the pass reads alike; the table last, so the others keep their places as it grows a block (runs).
        std::vector<int32_t> set(firsts.begin(), firsts.end());
        set.insert(set.end(), ends.begin(), ends.end());
        set.insert(set.end(), wide.begin(), wide.end());
        if (windowed) set.insert(set.end(), starts.begin(), starts.end());
        set.insert(set.end(), narrow_rows.begin(), narrow_rows.end());
        set.insert(set.end(), table.begin(), table.end());
        const int* fp = (const int*)pass_arg(set.data(), set.size() * sizeof(int32_t));
        const int* ep = fp + rows;
        const int* sp = ep + rows + wide.size();
        const int* np = sp + (windowed ? starts.size() : 0);
        const int* tp = np + nr;
        int ratio = n_head / n_head_kv, bt = (int)kBlockTokens;
        int kh = s.k_type() == KVType::f16, vh = s.v_type() == KVType::f16;
        float scale = 1.0f / std::sqrt((float)head_dim);
        if (terms) {
            attend_terms(*terms, views, n_views, ends, out, q, o, kc, vc, tp, fp, ep, windowed ? sp : nullptr, rows, n_head, n_head_kv, head_dim, kh, vh, scale, gate);
            return true;
        }
        if (!wide.empty()) attention_tiles(q, o, kc, vc, tp, ep + rows, (int)(wide.size() / 5), tiles, n_head, n_head_kv, head_dim, kh, vh, scale);
        // Each row's history in chunks of its own, merged in order (kernels/f32.gpu), so its bits do not depend on the call.
        const size_t need = attention_parts_bytes(rows, (size_t)n_head, kChunks, (size_t)head_dim);
        if (!parts_ || parts_->size() < need) parts_ = alloc(need, Memory::device);
        float* pp = (float*)as_gpu<Api>(*parts_).data();
        // Rows of the tile kernel's views were answered above: the per-row kernel and its merge launch over the other rows alone (np), the chunk kernel skips them by their end of 0.
        // Heads 128 and 256 wide take the per-row kernel, its splits chunks of each row's length, as many as the longest row needs (a shorter row's extra splits are empty), within the profile's limit for the width.
        if (narrow && (head_dim == 128 || head_dim == 256)) {
            int longest = 0;
            for (int32_t e : ends) longest = std::max(longest, e);
            int chunk = (int)dev_.profile.attention_split_chunk, nsplit = (int)attention_splits((size_t)head_dim, (size_t)longest);
            int max_parts = (int)(head_dim == 256 ? dev_.profile.attention_split_max_wide : dev_.profile.attention_split_max);
            // The rows the parts held take their splits and merge at once and the rest take turns in them, each row's parts its own, so the turns give one launch's bits (per_row_rows).
            const size_t per_row = attention_parts_bytes(1, (size_t)n_head, (size_t)nsplit, (size_t)head_dim);
            if (nsplit > 1 && (!parts_ || parts_->size() < per_row)) parts_ = alloc(size_mul(per_row, nr), Memory::device);
            const size_t turn = nsplit > 1 ? std::min(nr, parts_->size() / per_row) : nr;
            float* vp = nsplit > 1 ? (float*)as_gpu<Api>(*parts_).data() : nullptr;
            // With no row on the tile kernel, the kernel that writes the output writes the twin the output projection reads beside it.
            const TwinOut t = twin && wide.empty() && !windowed ? twin_out(out, floats, twin_map({runs.data(), runs.size()}, rows, (size_t)n_head * head_dim)) : TwinOut{};
            void* tq = t.q;
            float* td = t.d;
            void* ts = t.s;
            TwinMap map = t.map;
            int tl = !t.q ? 0 : t.int8 ? 2 : 1, none = 0;
            for (size_t r0 = 0; r0 < nr; r0 += turn) {
                const size_t n = std::min(turn, nr - r0);
                const int* rp = np + r0;
                if (windowed) {
                    const Args args(q, o, kc, vc, tp, fp, ep, rp, n_head, n_head_kv, bt, kh, vh, scale, nsplit, chunk, max_parts, vp, sp);
                    launch(head_dim == 256 ? kAttentionVec256Window : kAttentionVecWindow, (unsigned)(n * n_head * nsplit), 1, args);
                } else {
                    const Kernel k = head_dim == 256 ? kAttentionVec256 : kAttentionVec, build = twin_build(k, map);
                    Args args(q, o, kc, vc, tp, fp, ep, rp, n_head, n_head_kv, bt, kh, vh, scale, nsplit, chunk, max_parts, vp, tq, td, ts, nsplit > 1 ? none : tl);
                    if (build != k) args.put(map);
                    launch(build, (unsigned)(n * n_head * nsplit), 1, args);
                }
                if (nsplit > 1) {
                    const Kernel mk = head_dim == 256 ? kAttentionVecMerge256 : kAttentionVecMerge, mbuild = twin_build(mk, map);
                    Args margs(vp, o, rp, n_head, nsplit, tq, td, ts, tl);
                    if (mbuild != mk) margs.put(map);
                    launch(mbuild, (unsigned)(n * n_head), 1, margs);
                }
            }
            keep(t, o, floats);
            return false;
        }
        if (narrow && windowed) {
            const Args args(q, pp, kc, vc, tp, fp, ep, n_head, ratio, n_head_kv, head_dim, bt, kh, vh, scale, sp);
            launch(kAttentionChunkWindow, (unsigned)rows, (unsigned)n_head, args, kChunks);
        } else if (narrow) {
            const Args args(q, pp, kc, vc, tp, fp, ep, n_head, ratio, n_head_kv, head_dim, bt, kh, vh, scale);
            launch(kAttentionChunk, (unsigned)rows, (unsigned)n_head, args, kChunks);
        } else {
            return false;
        }
        const Args merge(pp, o, ep, n_head, head_dim);
        launch(kAttentionMerge, (unsigned)rows, (unsigned)n_head, merge);
        return false;
    }

    // The prompt tile over `nviews` descriptors {row0, nq, length, table offset, first tile}, `tiles` tiles of 32 rows in all, causal or, at 64-wide heads, non-causal; attention and the dense rows of sparse attention share it.
    void attention_tiles(const float* q, float* o, const void* kc, const void* vc, const int* tp, const int* wv, int nviews, int tiles, int n_head, int n_head_kv, int head_dim, int kh,
                         int vh, float scale) {
        const Args args(q, o, kc, vc, tp, wv, nviews, n_head, n_head_kv, (int)kBlockTokens, kh, vh, scale);
        // An f16 cache asks attention_tile's rows: the gfx906 assembly, which stages whole tiles of 8 tokens and so needs blocks of a multiple of 8, then the tiles that stage halves, each with the f32 staging's bits (kernels/f32.gpu).
        static_assert(kBlockTokens % 8 == 0 && kThreads == 256, "llmx_attention_tile256_gfx906 stages 8 tokens a tile in groups of 256 threads");
        const Ruled rule = kh && vh ? plan(gpu_plan::Op::attention_tile, kAttentionRows, {{kAnyT, kAnyT, kAnyT}, 1, (unsigned long long)head_dim}) : Ruled{};
        const Kernel plain = head_dim == 256 ? kAttentionTile256 : head_dim == 64 ? kAttentionTile64 : kAttentionTile;
        const Kernel k = rule.pick == gpu_plan::Pick::attention_tile256_gfx906 ? kAttentionTile256Gfx906 : rule.pick == gpu_plan::Pick::tile256_halves ? kAttentionTile256Halves :
                         rule.pick == gpu_plan::Pick::tile_halves ? kAttentionTileHalves : plain;
        launch(rule, k, (unsigned)(tiles * n_head), 1, args);
    }

    // Attention with terms: every row on attention_terms (kernels/f32.gpu), heads 128 wide three query heads a block where a KV head's group divides by three, else one, and heads 256 wide one.
    // The gate and the twin and the shape by head groups and device are described in docs/src/backends-gpu.md (attention with terms).
    void attend_terms(const AttentionTerms& terms, const KVView* views, size_t n_views, const std::vector<int32_t>& ends, Slice out, const float* q, float* o, const void* kc, const void* vc,
                      const int* tp, const int* fp, const int* ep, const int* sp, size_t rows, int n_head, int n_head_kv, int head_dim, int kh, int vh, float scale, const OutputGate* gate) {
        attention_terms_rows(terms, views, n_views);
        if ((head_dim != 128 && head_dim != 256) || terms.rank > 16)
            throw std::runtime_error(Api::prefix + "attention terms need heads 128 or 256 wide and at most 16 relative values a head");
        const bool wide = head_dim == 256;
        if (terms.rank) {
            span(*terms.rel.buffer, terms.rel.offset * sizeof(float), size_mul(size_mul(size_mul(rows, (size_t)n_head), terms.rank), sizeof(float)));
            span(*terms.table.buffer, terms.table.offset * sizeof(float), size_mul(size_mul(terms.rank, terms.extent), sizeof(float)));
        }
        if (terms.sink.buffer) span(*terms.sink.buffer, terms.sink.offset * sizeof(float), size_mul(size_mul(rows, (size_t)n_head), sizeof(float)));
        const unsigned g = !wide && (n_head / n_head_kv) % 3 == 0 ? 3u : 1u, groups = u32(rows * (size_t)n_head / g), cus = std::max(1u, dev_.caps.compute_units);
        // A row's part budget is its own head groups' and the device's, so its bits do not depend on what shares its call.
        const unsigned parts = std::clamp(cus * 8 / (u32(n_head) / g * (kThreads / 64)), 1u, 16u);
        // Each row's parts follow its own count and do not grow with it (shapes.h terms_parts), so the call takes the most any row needs, from the host's ends (ep is device memory).
        unsigned nsplit = 1;
        for (int32_t e : ends) nsplit = std::max(nsplit, gpu_shape::terms_parts(u32(e), parts, kThreads / 16));
        const size_t need = attention_parts_bytes(rows, (size_t)n_head, nsplit, (size_t)head_dim);
        if (nsplit > 1 && (!parts_ || parts_->size() < need)) parts_ = alloc(need, Memory::device);
        float* pp = nsplit > 1 ? (float*)as_gpu<Api>(*parts_).data() : nullptr;
        if (!terms_counter_ || terms_counter_->size() < size_t(groups) * sizeof(unsigned)) {
            terms_counter_ = alloc(size_t(groups) * sizeof(unsigned), Memory::device);
            hold_fill(as_gpu<Api>(*terms_counter_).data(), size_t(groups) * sizeof(unsigned));
        }
        unsigned* counter = (unsigned*)as_gpu<Api>(*terms_counter_).data();
        const float* rel = terms.rank ? f32(terms.rel) : nullptr;
        const float* table = terms.rank ? f32(terms.table) : nullptr;
        const float* sink = terms.sink.buffer ? f32(terms.sink) : nullptr;
        const Kernel k = wide ? kAttentionTerms256G1 : g == 1 ? kAttentionTermsG1 : kAttentionTermsG3;
        const size_t HD = size_mul((size_t)n_head, (size_t)head_dim);
        const bool gated = gate && gate->gate.buffer && gate->rows == rows;
        const float* gp = nullptr;
        unsigned long long gs = 0, ghs = 0;
        if (gated) {
            const size_t last = size_add(size_add(size_mul(rows - 1, gate->stride), size_mul((size_t)n_head - 1, gate->head_stride)), (size_t)head_dim);
            span(*gate->gate.buffer, gate->gate.offset * sizeof(float), size_mul(last, sizeof(float)));
            gp = f32(gate->gate), gs = gate->stride, ghs = gate->head_stride;
        }
        const StreamTwin t = gated ? stream_twin(out, rows, HD, gate->runs) : StreamTwin{};
        const Args args(q, o, kc, vc, tp, fp, ep, sp, u32(n_head), u32(n_head_kv), u32(kBlockTokens), kh, vh, scale, parts, pp, counter, rel, table, u32(terms.rank), u32(terms.extent), sink,
                        gp, gs, ghs, t.q, t.d, t.s, t.level, t.map, t.major);
        launch(k, u32(rows), u32(n_head) / g, args, nsplit);
        if (gated) keep(t.t, o, size_mul(rows, HD));
        else if (gate && gate->gate.buffer) sigmoid_mul(out, out, gate->gate, gate->rows, (size_t)n_head, (size_t)head_dim, gate->stride, gate->head_stride, gate->runs);
    }

    // Attention over each row's selection slots through the dense bodies' sparse builds, per-row for heads 128 and 256 wide and chunked otherwise.
    // A row's slots are its group's ids, each a power of two of positions (kernels/f32.gpu, slot_token), and its splits follow the slots alone, never the call.
    void sparse_attention(CSlice Q, size_t layer, const KVView* views, size_t n_views, CSlice ids, size_t id_stride, Slice out, int n_head, int n_head_kv,
                          int head_dim, size_t groups, size_t block_size, size_t dense) override {
        sparse_attend(Q, layer, views, n_views, ids, id_stride, out, n_head, n_head_kv, head_dim, groups, block_size, dense, nullptr);
    }
    void gated_sparse_attention(CSlice Q, size_t layer, const KVView* views, size_t n_views, CSlice ids, size_t id_stride, Slice out, int n_head, int n_head_kv,
                                int head_dim, const OutputGate& g, size_t groups, size_t block_size, size_t dense) override {
        if (sparse_attend(Q, layer, views, n_views, ids, id_stride, out, n_head, n_head_kv, head_dim, groups, block_size, dense, &g)) return;
        output_gate(out, (size_t)n_head, (size_t)head_dim, g);
    }
    // Returns whether it applied `g` (in the split merge, when every row takes the sparse split path with nsplit > 1).
    bool sparse_attend(CSlice Q, size_t layer, const KVView* views, size_t n_views, CSlice ids, size_t id_stride, Slice out, int n_head, int n_head_kv,
                       int head_dim, size_t groups, size_t block_size, size_t dense, const OutputGate* g) {
        if (!block_size || (block_size & (block_size - 1))) throw std::runtime_error(Api::prefix + "sparse attention blocks of a size that is not a power of two");
        unsigned shift = 0;
        while ((size_t(1) << shift) < block_size) ++shift;
        if (!n_views) return false;
        if (!views) throw std::runtime_error(Api::prefix + "sparse attention without views");
        if (!id_stride || shift > 16 || id_stride > (size_t)INT32_MAX >> shift || n_head <= 0 || n_head_kv <= 0 || n_head % n_head_kv || head_dim <= 0 ||
            head_dim > (int)kThreads || !groups || size_t(n_head_kv) % groups)
            throw std::runtime_error(Api::prefix + "invalid sparse attention dimensions");
        GpuKVStorage<Api>& s = storage(views[0]);
        if (!s.holds(layer, (size_t)n_head_kv, (size_t)head_dim)) throw std::runtime_error(Api::prefix + "sparse attention outside the KV view");
        // A prompt's rows that see at most `dense` positions take attention's causal tile, as attention would choose it by the view's extent; their end of 0 skips them below.
        std::vector<int32_t> table, firsts, ends, wide;
        int32_t row0 = 0, tiles = 0;
        for (size_t vi = 0; vi < n_views; ++vi) {
            const KVView& view = views[vi];
            if (!view.nq) throw std::runtime_error(Api::prefix + "invalid sparse attention dimensions");
            if (&storage(view) != &s) throw std::runtime_error(Api::prefix + "sparse attention over views of different storages");
            const size_t used = s.check_view(view, layer, false);
            const int32_t first = (int32_t)table.size();
            table.insert(table.end(), view.blocks, view.blocks + used);
            const size_t extent = view.extent ? view.extent : view.nq;
            const bool tiled = dense > view.length && !view.first && extent >= dev_.profile.attention_tile_rows && (head_dim == 128 || head_dim == 256);
            const size_t taken = tiled ? std::min(view.nq, dense - view.length) : 0;
            if (taken) {
                wide.insert(wide.end(), {row0, (int32_t)taken, (int32_t)view.length, first, tiles});
                tiles += (int32_t)((taken + 31) / 32);
            }
            for (size_t b = 0; b < view.nq; ++b) {
                firsts.push_back(first);
                ends.push_back(b < taken ? 0 : (int32_t)(view.length + b + 1));
            }
            row0 += (int32_t)view.nq;
        }
        const size_t rows = firsts.size(), floats = size_mul(size_mul(rows, (size_t)n_head), (size_t)head_dim), selected = size_mul(size_mul(rows, groups), id_stride);
        const size_t slots = id_stride << shift;
        if (!Q.buffer || !ids.buffer || !out.buffer) throw std::runtime_error(Api::prefix + "operand without storage");
        span(*Q.buffer, Q.offset * sizeof(float), size_mul(floats, sizeof(float)));
        span(*ids.buffer, ids.offset * sizeof(float), size_mul(selected, sizeof(uint32_t)));
        span(*out.buffer, out.offset * sizeof(float), size_mul(floats, sizeof(float)));
        if (overlaps(out, floats, Q, floats) || overlaps(out, floats, ids, selected) || out.buffer == s.k_buffer(layer).get() ||
            out.buffer == s.v_buffer(layer).get() || out.buffer == s.auxiliary_buffer(layer).get())
            throw std::runtime_error(Api::prefix + "sparse attention output overlaps an input");
        const float* q = f32(Q);
        float* o = f32(out);
        const unsigned* idp = (const unsigned*)f32(ids);
        const void* kc = as_gpu<Api>(*s.k_buffer(layer)).data();
        const void* vc = as_gpu<Api>(*s.v_buffer(layer)).data();
        // Firsts, ends and the tile views before the table, so their places stay as it grows a block (runs).
        std::vector<int32_t> set(firsts.begin(), firsts.end());
        set.insert(set.end(), ends.begin(), ends.end());
        set.insert(set.end(), wide.begin(), wide.end());
        set.insert(set.end(), table.begin(), table.end());
        const int* fp = (const int*)pass_arg(set.data(), set.size() * sizeof(int32_t));
        const int* ep = fp + rows;
        const int* tp = ep + rows + wide.size();
        int ratio = n_head / n_head_kv, bt = (int)kBlockTokens, kh = s.k_type() == KVType::f16, vh = s.v_type() == KVType::f16, stride = (int)slots, ng = (int)groups;
        float scale = 1.0f / std::sqrt((float)head_dim);
        if (head_dim == 128 || head_dim == 256) {
            // The leading tiled rows are not launched; tiled rows past a sparse one get zeros from the merge (SPARSE) and are written over by the tile after it.
            size_t lead = 0;
            while (lead < rows && !ends[lead]) ++lead;
            const size_t left = rows - lead, per = size_mul(groups, id_stride), at = size_mul(lead, size_mul((size_t)n_head, (size_t)head_dim));
            if (left) {
                const size_t ids_per = sparse_split_ids(slots);
                int chunk = (int)ids_per, nsplit = (int)((slots + ids_per - 1) / ids_per);
                const size_t need = attention_parts_bytes(left, (size_t)n_head, (size_t)nsplit, (size_t)head_dim);
                if (nsplit > 1 && (!parts_ || parts_->size() < need)) parts_ = alloc(need, Memory::device);
                float* vp = nsplit > 1 ? (float*)as_gpu<Api>(*parts_).data() : nullptr;
                const Args args(q + at, o + at, kc, vc, tp, fp + lead, ep + lead, n_head, n_head_kv, bt, kh, vh, scale, nsplit, chunk, vp, idp + size_mul(lead, per), stride, shift, ng);
                // Heads of a KV head share a block, each head its one-head bits (kernels/f32.gpu, sparse_vec_grouped), where the groups fill the compute units, as the Vulkan backend chooses.
                // sparse_vec's rows take the heads a block that fill the units (cols) and, for 256-wide heads whose split holds at most a block's slots, the profile's phased builds (kFills), a thread a slot with the same bits.
                const size_t units = size_t(dev_.caps.compute_units), heads = left * size_t(n_head);
                const auto fills = [&](int g, size_t per_unit) { return ratio % g == 0 && heads / size_t(g) * size_t(nsplit) >= per_unit * units; };
                const bool phased = head_dim == 256 && ids_per <= kThreads && dev_.profile.sparse_phased;
                const int want = phased ? (fills(8, 2 * kSparsePhasedFill) ? 8 : fills(4, kSparsePhasedFill) ? 4 : fills(2, kSparsePhasedFill) ? 2 : 1) : fills(4, 1) ? 4 : 1;
                const Ruled rule = plan(gpu_plan::Op::sparse_vec, kSparseVecRows, {{kAnyT, kAnyT, kAnyT}, left, (unsigned long long)head_dim, ids_per, (unsigned long long)want, (uint16_t)(dev_.profile.sparse_phased ? gpu_plan::kFills : 0)});
                const gpu_plan::Pick p = rule.pick;
                const int hb = p == gpu_plan::Pick::vec_g8_phased ? 8 : p == gpu_plan::Pick::vec_g4_phased || p == gpu_plan::Pick::vec_g4 ? 4 : p == gpu_plan::Pick::vec_g2_phased ? 2 : 1;
                const Kernel k = p == gpu_plan::Pick::vec_g8_phased ? kSparseVec256G8Phased : p == gpu_plan::Pick::vec_g4_phased ? kSparseVec256G4Phased : p == gpu_plan::Pick::vec_g2_phased ? kSparseVec256G2Phased :
                                 p == gpu_plan::Pick::vec_phased ? kSparseVec256Phased : p == gpu_plan::Pick::vec_g4 ? (head_dim == 256 ? kSparseVec256G4 : kSparseVecG4) : head_dim == 256 ? kSparseVec256 : kSparseVec;
                launch(rule, k, (unsigned)(left * (n_head / hb) * nsplit), 1, args);
                if (nsplit > 1) {
                    bool fuse_gate = g && g->gate.buffer && wide.empty() && lead == 0 && g->rows == rows && rows > 0;
                    const size_t glast = fuse_gate ? size_add(size_add(size_mul(rows - 1, g->stride), size_mul((size_t)n_head - 1, g->head_stride)), (size_t)head_dim) : 0;
                    if (fuse_gate && overlaps(out, floats, g->gate, glast)) fuse_gate = false;
                    if (fuse_gate) {
                        span(*g->gate.buffer, g->gate.offset * sizeof(float), size_mul(glast, sizeof(float)));
                        const float* gp = f32(g->gate);
                        unsigned long long gs = g->stride, ghs = g->head_stride;
                        StreamTwin tw = stream_twin(out, rows, size_mul((size_t)n_head, (size_t)head_dim), g->runs);
                        const Args margs(vp, o, n_head, nsplit, gp, gs, ghs, tw.q, tw.d, tw.s, tw.level, tw.map, tw.major);
                        launch_writing({{o, floats}}, head_dim == 256 ? kSparseVecMerge256Gated : kSparseVecMergeGated, (unsigned)(left * n_head), 1, margs);
                        keep(tw.t, o, floats);
                        return true;
                    }
                    const Args margs(vp, o + at, n_head, nsplit);
                    launch(head_dim == 256 ? kSparseVecMerge256 : kSparseVecMerge, (unsigned)(left * n_head), 1, margs);
                }
            }
            if (!wide.empty()) attention_tiles(q, o, kc, vc, tp, ep + rows, (int)(wide.size() / 5), tiles, n_head, n_head_kv, head_dim, kh, vh, scale);
            return false;
        }
        const size_t need = attention_parts_bytes(rows, (size_t)n_head, kChunks, (size_t)head_dim);
        if (!parts_ || parts_->size() < need) parts_ = alloc(need, Memory::device);
        float* pp = (float*)as_gpu<Api>(*parts_).data();
        const Args args(q, pp, kc, vc, tp, fp, ep, n_head, ratio, n_head_kv, head_dim, bt, kh, vh, scale, idp, stride, shift, ng);
        launch(kSparseChunk, (unsigned)rows, (unsigned)n_head, args, kChunks);
        const Args margs(pp, o, ep, n_head, head_dim, stride);
        launch(kSparseMerge, (unsigned)rows, (unsigned)n_head, margs);
        return false;
    }

    // The indexer in Vulkan's design: each view's groups pooled, then at most 16 rows at once scored and selected (docs/src/backends-gpu.md).
    void pool_kv(size_t layer, const KVView* views, size_t n_views, const IndexArgs& index, CSlice key_norm, CSlice cos, CSlice sin, const GroupPositions& positions) override {
        if (!n_views) return;
        const IndexCall c = index_call(layer, views, n_views, index, key_norm, cos, sin, positions, false);
        pool_views(c, views, n_views, index);
    }
    void select_kv(CSlice query, size_t layer, const KVView* views, size_t n_views, Slice ids, const IndexArgs& index, CSlice key_norm, CSlice cos, CSlice sin,
                   const GroupPositions& positions) override {
        if (!n_views) return;
        const IndexCall c = index_call(layer, views, n_views, index, key_norm, cos, sin, positions, true);
        if (!c.rows) return;
        const size_t width = size_mul(index.heads, index.dim), stride = size_add(index.budget, index.compression - 1);
        const size_t queries = size_mul(c.rows, width), outputs = size_mul(c.rows, stride);
        span(*query.buffer, query.offset * sizeof(float), size_mul(queries, sizeof(float)));
        if (!ids.buffer) throw std::runtime_error(Api::prefix + "operand without storage");
        span(*ids.buffer, ids.offset * sizeof(float), size_mul(outputs, sizeof(uint32_t)));
        if (overlaps(ids, outputs, query, queries) || overlaps(ids, outputs, key_norm, index.dim) || overlaps(ids, outputs, cos, c.rope_values) ||
            overlaps(ids, outputs, sin, c.rope_values))
            throw std::runtime_error(Api::prefix + "index selection output overlaps an input");
        if (ids.buffer == c.s->auxiliary_buffer(layer).get() || ids.buffer == c.s->k_buffer(layer).get() || ids.buffer == c.s->v_buffer(layer).get())
            throw std::runtime_error(Api::prefix + "index selection output overlaps KV storage");
        // The scores of the rows one scoring launch takes (score_rows), bounded by the call's longest view.
        const size_t score_bytes = select_score_bytes(c.rows, c.longest, index.compression);
        if (score_bytes && (!scores_ || scores_->size() < score_bytes)) scores_ = alloc(score_bytes, Memory::device);
        const float* q = f32(query);
        unsigned* out = (unsigned*)f32(ids);
        float* sc = score_bytes ? f32(Slice{scores_.get(), 0}) : nullptr;
        unsigned heads = u32(index.heads), dim = u32(index.dim), compression = u32(index.compression), budget = u32(index.budget), ostride = u32(stride), bt = (unsigned)kBlockTokens;
        float* aux = c.aux;
        unsigned long long block_floats = c.block_floats;
        unsigned rows_floats = c.rows_floats;
        float scale = 1.0f / std::sqrt((float)index.dim);
        // The wide form's state for the call's most slices, made before the first launch and zeroed as it is made (alloc); each call's emission clears its histograms.
        size_t most_slices = 0;
        const size_t select_state_from = std::min(dev_.profile.select_wide_from, dev_.profile.select_coop_from);
        for (size_t vi = 0; vi < n_views; ++vi) {
            const size_t count = pooled_groups(views[vi].length + views[vi].nq, views[vi], index.compression);
            if (views[vi].nq && count >= select_state_from) {
                if (count >= dev_.profile.select_wide_from) most_slices = std::max(most_slices, (count + kSelectSlice - 1) / kSelectSlice);
                if (count >= dev_.profile.select_coop_from) most_slices = std::max(most_slices, std::min<size_t>(kSelectCoopMaxSlices, (count + 255) / 256));
            }
        }
        const size_t state_bytes = select_state_bytes(most_slices);
        if (most_slices && (!select_state_ || select_state_->size() < state_bytes)) select_state_ = alloc(state_bytes, Memory::device);
        unsigned* state = most_slices ? (unsigned*)f32(Slice{select_state_.get(), 0}) : nullptr;
        pool_views(c, views, n_views, index);
        const size_t whole = index.whole();
        std::vector<unsigned> all_rows;
        for (size_t vi = 0; vi < n_views; ++vi) {
            const KVView& v = views[vi];
            if (!v.nq) continue;
            const size_t taken = whole + v.first > v.length ? std::min(v.nq, whole + v.first - v.length) : 0;
            for (size_t r = 0; r < taken; ++r) {
                all_rows.push_back(u32(c.row0[vi] + r));
                all_rows.push_back(u32(v.length + r + 1));
                all_rows.push_back(u32(v.first));
            }
        }
        // Every fitting row across all views takes its visible positions in order in one launch; pass_arg deduplicates the descriptor table across layers in a pass.
        if (!all_rows.empty()) {
            const unsigned* rp = (const unsigned*)pass_arg(all_rows.data(), all_rows.size() * sizeof(unsigned));
            const Args args(out, rp, ostride);
            launch(kKvIndexAll, u32(all_rows.size() / 3), 1, args);
        }
        struct BatchView {
            size_t vi, taken, count;
        };
        std::vector<BatchView> narrow_batch, coop_batch, wide_batch;
        // A selection asks its row by its count and the profile's bound for the shared selection (kFills) and the wide one's (kLong); the row is counted where its launch is made (took), not where a view is sorted into a batch.
        const size_t coop_res = kernels_[kKvIndexSelectCoop] ? resident(select_coop_per_cu_, kKvIndexSelectCoop) : 0;
        const auto select_row = [&](size_t rows, size_t count, bool coop, bool wide) {
            const uint16_t flags = (uint16_t)((coop ? gpu_plan::kFills : 0) | (wide ? gpu_plan::kLong : 0));
            return gpu_plan::plan(kSelectKvRows, live_[(size_t)gpu_plan::Op::select_kv], {{kAnyT, kAnyT, kAnyT}, rows, count, 1, 1, flags});
        };
        const auto score_row = [&](size_t rows) { return gpu_plan::plan(kKvScoreRows, live_[(size_t)gpu_plan::Op::kv_scores], {{kAnyT, kAnyT, kAnyT}, rows, dim}); };
        const auto run_single = [&](size_t vi, size_t taken, size_t count, bool wide) {
            const KVView& v = views[vi];
            unsigned groups = u32(count), skip = u32(v.first), slices = u32((count + kSelectSlice - 1) / kSelectSlice);
            const int* blocks = c.blocks + c.first[vi];
            const unsigned* no_desc = nullptr;
            // The scores of as many rows as the score buffer holds in one launch (score_rows), then their selections 16 rows a launch.
            const size_t chunk = score_rows(v.nq - taken, count);
            for (size_t part = taken; part < v.nq; part += chunk) {
                const size_t prows = std::min(chunk, v.nq - part);
                const float* qp = q + (c.row0[vi] + part) * width;
                const unsigned phist = u32(v.length + part);
                const gpu_plan::Choice tile = count ? score_row(prows) : gpu_plan::Choice{};
                if (tile.pick == gpu_plan::Pick::kv_scores_tile) {
                    const Args sargs(qp, aux, sc, blocks, phist, groups, heads, dim, compression, bt, block_floats, rows_floats, scale, skip, u32(prows));
                    launch(took(gpu_plan::Op::kv_scores, tile), kKvIndexScoresTile, u32((count + 31) / 32), u32((prows + 31) / 32), sargs);
                } else if (count) {
                    const Args sargs(qp, aux, sc, blocks, phist, groups, heads, dim, compression, bt, block_floats, rows_floats, scale, skip, no_desc);
                    launch(kKvIndexScores, u32((count + 7) / 8), u32(prows), sargs);
                }
                const gpu_plan::Choice pick = select_row(prows, count, count >= dev_.profile.select_coop_from && prows <= kSelectRows && coop_res / prows >= 2, wide);
                const bool use_coop = pick.pick == gpu_plan::Pick::select_coop;
                if (!use_coop && !wide) {
                    const Args args(sc, out + (c.row0[vi] + part) * stride, phist, groups, compression, budget, ostride, skip, no_desc);
                    launch(kKvIndexSelect, u32(prows), 1, args);
                    continue;
                }
                for (size_t row = part; row < part + prows; row += kSelectRows) {
                    const size_t rows = std::min<size_t>(kSelectRows, part + prows - row);
                    const float* srow = sc + (row - part) * count;
                    unsigned* o = out + (c.row0[vi] + row) * stride;
                    unsigned hist = u32(v.length + row);
                    if (use_coop) {
                        const size_t cs = std::min(std::min<size_t>(kSelectCoopMaxSlices, coop_res / rows), (count + 255) / 256);
                        const unsigned slice_sz = u32((count + cs - 1) / cs);
                        const Args args(srow, o, state, hist, groups, compression, budget, ostride, slice_sz, u32(cs), skip, no_desc);
                        launch(took(gpu_plan::Op::select_kv, pick), kKvIndexSelectCoop, u32(cs), (unsigned)rows, args);
                        continue;
                    }
                    if (pick.pick != gpu_plan::Pick::select_wide) {
                        const Args args(srow, o, hist, groups, compression, budget, ostride, skip, no_desc);
                        launch(kKvIndexSelect, (unsigned)rows, 1, args);
                        continue;
                    }
                    const Ruled wide_rule = took(gpu_plan::Op::select_kv, pick);
                    for (unsigned stage = 0; stage < 5; ++stage) {
                        const Args args(srow, o, state, hist, groups, compression, budget, ostride, stage, slices, skip, no_desc);
                        launch(wide_rule, kKvIndexSelectWide, slices, (unsigned)rows, args);
                    }
                }
            }
        };
        for (size_t vi = 0; vi < n_views; ++vi) {
            const KVView& v = views[vi];
            if (!v.nq) continue;
            const size_t count = pooled_groups(v.length + v.nq, v, index.compression);
            const bool wide = count >= dev_.profile.select_wide_from;
            const size_t taken = whole + v.first > v.length ? std::min(v.nq, whole + v.first - v.length) : 0;
            if (taken >= v.nq) continue;
            const size_t rem = v.nq - taken;
            const gpu_plan::Pick pick = select_row(rem, count, count >= dev_.profile.select_coop_from, wide).pick;
            if (!count || score_row(rem).pick == gpu_plan::Pick::kv_scores_tile) {
                run_single(vi, taken, count, wide);
            } else if (pick == gpu_plan::Pick::select_coop) {
                coop_batch.push_back({vi, taken, count});
            } else if (pick == gpu_plan::Pick::select_wide) {
                wide_batch.push_back({vi, taken, count});
            } else {
                narrow_batch.push_back({vi, taken, count});
            }
        }
        // Batch multi-view non-tiled rows into one scoring and one selection (or one coop launch / five wide stages per chunk), preserving single-view bits.
        enum class Mode { narrow, coop, wide };
        const auto run_batch = [&](const std::vector<BatchView>& batch, Mode mode) {
            if (batch.empty()) return;
            if (batch.size() == 1) {
                run_single(batch[0].vi, batch[0].taken, batch[0].count, mode == Mode::wide);
                return;
            }
            const size_t score_cap = scores_ ? scores_->size() / sizeof(float) : 0;
            const size_t row_cap = mode == Mode::narrow ? SIZE_MAX : mode == Mode::coop ? std::min<size_t>(kSelectRows, coop_res / 2) : kSelectRows;
            std::vector<unsigned> desc;
            size_t score_used = 0, max_count = 0, batch_rows = 0, most_groups = 0;   // most_groups: the largest key groups of a view whose rows the batch holds
            const auto flush = [&] {
                if (!batch_rows) return;
                const unsigned* dp = (const unsigned*)pass_arg(desc.data(), desc.size() * sizeof(unsigned));
                const unsigned z = 0u;
                const Args sargs(q, aux, sc, c.blocks, z, z, heads, dim, compression, bt, block_floats, rows_floats, scale, z, dp);
                launch(kKvIndexScores, u32((max_count + 7) / 8), u32(batch_rows), sargs);
                if (mode == Mode::narrow) {
                    const Args args(sc, out, z, z, compression, budget, ostride, z, dp);
                    launch(kKvIndexSelect, u32(batch_rows), 1, args);
                } else if (mode == Mode::coop) {
                    const size_t max_s = std::min<size_t>(kSelectCoopMaxSlices, coop_res / batch_rows);
                    const size_t cs = std::max<size_t>(2, std::min(max_s, (max_count + 255) / 256));
                    const unsigned slice_sz = u32((max_count + cs - 1) / cs);
                    const Args args(sc, out, state, z, z, compression, budget, ostride, slice_sz, u32(cs), z, dp);
                    launch(took(gpu_plan::Op::select_kv, select_row(batch_rows, most_groups, true, false)), kKvIndexSelectCoop, u32(cs), u32(batch_rows), args);
                } else {
                    const unsigned slices = u32((max_count + kSelectSlice - 1) / kSelectSlice);
                    const Ruled wide_rule = took(gpu_plan::Op::select_kv, select_row(batch_rows, max_count, false, true));
                    for (unsigned stage = 0; stage < 5; ++stage) {
                        const Args args(sc, out, state, z, z, compression, budget, ostride, stage, slices, z, dp);
                        launch(wide_rule, kKvIndexSelectWide, slices, u32(batch_rows), args);
                    }
                }
                desc.clear();
                score_used = max_count = batch_rows = most_groups = 0;
            };
            for (const BatchView& bv : batch) {
                const KVView& v = views[bv.vi];
                for (size_t r = bv.taken; r < v.nq; ++r) {
                    const size_t vis = v.length + r + 1;
                    const size_t rcount = vis > v.first ? (vis - v.first) / index.compression : 0;
                    if (batch_rows && (batch_rows >= row_cap || score_used + rcount > score_cap)) flush();
                    const unsigned row_idx = u32(c.row0[bv.vi] + r);
                    desc.push_back(row_idx);
                    desc.push_back(row_idx);
                    desc.push_back(u32(c.first[bv.vi]));
                    desc.push_back(u32(vis));
                    desc.push_back(u32(v.first));
                    desc.push_back(u32(score_used));
                    score_used += rcount;
                    max_count = std::max(max_count, rcount);
                    most_groups = std::max(most_groups, bv.count);
                    ++batch_rows;
                }
            }
            flush();
        };
        run_batch(narrow_batch, Mode::narrow);
        run_batch(coop_batch, Mode::coop);
        run_batch(wide_batch, Mode::wide);
    }

    DeviceProfile& profile() { return dev_.profile; }
    DeviceCaps& caps() { return dev_.caps; }
    // The shared gated row's scratch for `heads` q heads as the last call left it: its address, 0 before any, its slots' address and its parts a kv head.
    std::array<size_t, 3> gated_shared_scratch(size_t heads) {
        const size_t base = parts_ ? (size_t)as_gpu<Api>(*parts_).data() : 0;
        return {base, base + gated_shared_slots(heads) * sizeof(float), gated_shared_parts()};
    }

    // The gate+up build for a grid: the wide shared build, two rows a wave and four steps a load, where the grid is resident at that build's occupancy, else the lean one.
    // A type's lean build is step_build of its twin's step_up and the wide build the next kernel (kernels/int16.gpu, LLMX_STEP_UP_CN).
    auto step_up_kernel(int lean, unsigned c, size_t grid) {
        const auto l = step_build(static_cast<Kernel>(lean), c), wide = static_cast<Kernel>(l + 1);
        const int slot = lean >= kMoeStepUpQ4K16 ? (kMoeStepDownQ8 - kMoeStepUpQ4K) / 2 + (lean - kMoeStepUpQ4K16) / 2 : (lean - kMoeStepUpQ4K) / 2;
        return grid <= resident(step_up_per_cu_[c][slot], wide) ? wide : l;
    }
    // The device expert cache (ExpertSlots): the f32 module's mark, wave, pull and round kernels, and a ring a device whose reader fills the waves' misses (backends/expert_ring.hpp).
    bool caches_experts() override { return kernels_[kExpertWave] != nullptr; }
    // A cached step: route, mark the picks, then rounds of waves and products, each round's down products kept as parts until one combine in j order (docs/src/backends-gpu.md, expert cache).
    // The waves, pulls, rounds and products run in ExpertRing::run's order, the two ring halves alternating.
    void cached_step(const MoeStep& m, Slice h, Slice y, size_t nin, size_t rows, RowRuns runs, Dtype dtype) {
        const ExpertSlots& c = *m.slots;
        const size_t n_expert = m.router.rows, k = m.k, ff = m.gate.rows, entries = size_mul(rows, k);
        if (n_expert != c.n_expert || c.slots > 0xffff || n_expert > 0xffff || m.gate.weight.scales.buffer || m.up.weight.scales.buffer || m.down.scales.buffer)
            throw std::runtime_error(Api::prefix + "an expert cache step of another expert count, over 65535 slots or experts, or of scaled stacks");
        ExpertRing& ring = ExpertRing::of(ring_, *this, c, Api::prefix);
        has_ring_.store(true, std::memory_order_relaxed);
        constexpr size_t chunk = 65536;
        ExpertStacks st{};
        size_t chunks = 0;
        for (int i = 0; i < 3; ++i) {
            const ExpertSlots::Stack& s = c.stack[i];
            if (s.stride % 16 || !s.host || s.dst->size() < c.slots * s.stride || s.stride > ring.entry(i))
                throw std::runtime_error(Api::prefix + "an expert cache stack off its alignment, outside its allocation or wider than the ring");
            st.ring[i] = (const void*)as_gpu<Api>(ring.entries(i)).device_ptr();
            st.dst[i] = (void*)as_gpu<Api>(*s.dst).data();
            st.stride[i] = s.stride / 16;
            chunks = std::max<size_t>(chunks, (s.stride + chunk - 1) / chunk);
        }
        const ExpertRing::Source src = ExpertRing::source(c, rows);
        if (m.zero) repeat_row(y, *m.zero, rows, nin);
        moe_router(m, h, nin, rows, runs);
        if (!expert_ids_ || expert_ids_->size() < entries * sizeof(unsigned)) expert_ids_ = alloc(entries * sizeof(unsigned), Memory::device);
        unsigned* state = (unsigned*)f32(c.state);
        unsigned* ids = (unsigned*)f32(m.ids);
        unsigned* round_ids = (unsigned*)as_gpu<Api>(*expert_ids_).data();
        uint32_t* xchg = (uint32_t*)as_gpu<Api>(ring.exchange_buffer()).device_ptr();
        const unsigned ne = u32(n_expert), en = u32(entries), sl = u32(c.slots), hw = u32(ring.half()), ch = u32(chunks), fl = u32(c.flags_at());
        const unsigned long long units = chunk / 16;
        launch_writing({{state, c.words()}}, kExpertMark, 1, 1, Args((const unsigned*)ids, state, ne, en, u32(c.age_at()), u32(c.counts_at()), fl));
        const auto wave = [&] {
            const uint64_t seq = ring.next();
            launch_writing({{state, c.words()}}, kExpertWave, 1, 1,
                           Args(state, xchg + ring.half_at(seq), ne, sl, hw, (unsigned long long)seq, u32(c.owner_at()), u32(c.age_at()), u32(c.counts_at()), fl), 1, 64);
            ring.request(submit(), seq, src);
            return seq;
        };
        const auto pull = [&](uint64_t seq) {
            uint32_t* half = xchg + ring.half_at(seq);
            hold_wait((uint64_t*)half, seq);
            launch(kExpertPull, u32(ring.half() * chunks), 3, Args((const unsigned*)half, (unsigned*)xchg + ExpertRing::kFault, st, ch, units, (unsigned long long)seq, (const unsigned*)state + c.counts_at() + 2 + (seq & 1)));
        };
        const size_t out_bytes = moe_out_bytes(entries, nin);
        if (!moe_out_ || moe_out_->size() < out_bytes) moe_out_ = alloc(out_bytes, Memory::device);
        const RowRuns entry_runs = scale_runs(runs, k, *m.scratch);
        const auto round = [&](size_t, bool last) {
            launch_writing({{round_ids, entries}, {state, c.words()}}, kExpertRound, 1, 1,
                           Args((const unsigned*)ids, round_ids, state, (unsigned*)xchg + ExpertRing::kUnplaced, ne, en, fl, u32(last)));
        };
        // A round's products: entries outside it read no expert, so their parts in moe_out_ keep the rounds before, which nothing else writes until the combine.
        const auto products = [&] {
            const Routing routing{Slice{expert_ids_.get(), 0}, m.weights, k, c.slots};
            matmul_experts({m.gate, m.up}, h, nin, rows, routing, runs, dtype);
            silu_mul(m.act, m.gate.out, m.up.out, entries * ff, m.glu, entry_runs);
            routed_parts(m.down, m.act, ff, nin, rows, routing, runs, dtype);
        };
        ExpertRing::run(ring.plan(entries, c), wave, pull, round, products);
        combine_parts(y, nin, rows, Routing{m.ids, m.weights, k, n_expert});
        moe_shared(m, h, y, nin, rows, runs, dtype);
    }
    // A cache's step whose experts are all in slots needs no wave: one lookup after the route gives the fused kernels each pick's slot and the host a word, the step's number above its count of picks outside a slot.
    // The lookup: each entry's slot, or none, for the products, and the step's output saved for a step that is given back.
    const unsigned* look_slots(const Ruled& rule, const ExpertSlots& c, const unsigned* ids, size_t entries, size_t n_expert, const float* y, size_t width) {
        if (!look_hand_) look_hand_ = alloc(sizeof(uint64_t), Memory::host_coherent);
        if (!expert_ids_ || expert_ids_->size() < entries * sizeof(unsigned)) expert_ids_ = alloc(entries * sizeof(unsigned), Memory::device);
        if (!look_y_ || look_y_->size() < width * sizeof(float)) look_y_ = alloc(width * sizeof(float), Memory::device);
        unsigned* out = (unsigned*)as_gpu<Api>(*expert_ids_).data();
        unsigned* state = (unsigned*)f32(c.state);
        float* save = (float*)as_gpu<Api>(*look_y_).data();
        launch_writing(rule, {{out, entries}, {save, width}, {state, c.words()}}, kExpertLook, 1, 1,
                       Args(ids, out, state, (unsigned long long*)as_gpu<Api>(*look_hand_).device_ptr(), y, save, (unsigned)entries, (unsigned)n_expert, (unsigned)width, ++look_seq_, (unsigned)c.age_at(), (unsigned)c.counts_at()));
        return out;
    }
    // Whether the latest lookup found every pick in a slot, counted for the layer either way: the host reads the word from host memory once the device wrote it, with no call of the device.
    // A lookup that does not answer in kGridTimeoutMs fails the step.
    bool look_hit(const MoeStep& m, size_t entries, bool one_row) {
        raise_failed();
        flush();
        const volatile uint64_t* hand = (const volatile uint64_t*)as_gpu<Api>(*look_hand_).data();
        const auto t0 = std::chrono::steady_clock::now();
        uint64_t word = *hand;
        for (size_t spins = 1; (uint32_t)(word >> 32) != look_seq_; word = *hand, ++spins)
            if (spins % 65536 == 0 && std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(kGridTimeoutMs))
                throw std::runtime_error(Api::prefix + "an expert cache step whose lookup did not answer");
        if ((uint32_t)word > entries) throw std::runtime_error(Api::prefix + "an expert cache step whose lookup counts more entries than it has");
        const bool hit = !(uint32_t)word;
        if (ExpertSlots::RingCounts* r = m.slots->counts) {
            (hit ? r->look_steps : r->look_back).fetch_add(1, std::memory_order_relaxed);
            if (hit && one_row) r->one_steps.fetch_add(1, std::memory_order_relaxed);
        }
        return hit;
    }
    // The expert_slots row where a cache's step takes the lookup and the fused kernels: it states kSlotsCover where it expects every row's picks in slots kLookCover of the time (ExpertSlots::cover), since one that does not runs twice.
    // Several rows the expert-grouped kernels take keep the cache's step, since their group table holds experts and not slots.
    Ruled lookup_step(const MoeStep& m, const Ruled& fused, size_t nin, size_t rows, Dtype dtype) const {
        if (!fused.id) return {};
        const uint32_t flags = (dtype == Dtype::int8 ? gpu_plan::kInt8 : 0) | (std::pow(m.slots->cover, (double)rows * (double)m.k) >= gpu_plan::kLookCover ? gpu_plan::kSlotsCover : 0);
        const Ruled look = ask(gpu_plan::Op::expert_slots, kSlotRows, {{(int)m.gate.weight.type, kAnyT, kAnyT}, rows, nin, m.gate.rows, m.k, flags});
        const bool fits = look.pick == gpu_plan::Pick::expert_look && (rows == 1 || step_grouped(m, *m.shared, rows, nin, m.gate.rows, dtype == Dtype::int8).pick != gpu_plan::Pick::moe_grouped_q8);
        return fits ? look : Ruled{};
    }
    // The fused step's row (kMoeStepRows) where it is live and fused_step holds the step, asked and not yet counted.
    Ruled fused_row(const MoeStep& m, CSlice h, size_t nin, size_t rows, RowRuns runs, Dtype dtype) const {
        if (!m.shared) return {};
        const uint32_t flags = dtype == Dtype::int8 ? gpu_plan::kInt8 : 0;
        const Ruled r = ask(gpu_plan::Op::moe_step, kMoeStepRows, {{(int)m.gate.weight.type, (int)m.down.type, (int)m.shared->gate.weight.type}, rows, nin, m.gate.rows, m.k, flags});
        return r.id && fused_step(m, h, nin, rows, runs, dtype) ? r : Ruled{};
    }
    // Where the fused step's row takes a step, it is three launches (docs/src/backends-gpu.md): route with row gate and twin of h, every gate and up with their SiLU, the down with combine and shared down.
    // Each output keeps the bits of the base's ops (Backend::moe_step), which run every other step and every step under --kernels generic.
    void moe_step(const MoeStep& m, Slice h, Slice y, size_t nin, size_t rows, RowRuns runs = {}, Dtype dtype = Dtype::f16) override {
        const bool cached = m.slots != nullptr;
        const Ruled fused = fused_row(m, h, nin, rows, runs, dtype);
        const Ruled look = cached ? lookup_step(m, fused, nin, rows, dtype) : Ruled{};
        if (cached && !look.id) return cached_step(m, h, y, nin, rows, runs, dtype);
        if (!fused.id) return Backend::moe_step(m, h, y, nin, rows, runs, dtype);
        took(fused);
        moe_input(m, h, nin, rows, runs);
        check_runs(rows, runs);
        widen(rows);
        const MoeShared& s = *m.shared;
        // A cache's routed stacks hold its slots, which the products read through the lookup.
        const size_t k = m.k, ff = m.gate.rows, ne = m.router.rows, held = m.slots ? m.slots->slots : ne, entries = size_mul(rows, k);
        const uint32_t gt = m.gate.weight.type;
        span(*h.buffer, h.offset * sizeof(float), size_mul(size_mul(rows, nin), sizeof(float)));
        span(*y.buffer, y.offset * sizeof(float), size_mul(size_mul(rows, nin), sizeof(float)));
        for (const Projection* p : {&m.router, &m.gate, &m.up, &s.gate, &s.up, &s.row_gate}) {
            const bool routed = p == &m.gate || p == &m.up;
            span(*p->out.buffer, p->out.offset * sizeof(float), size_mul(routed ? size_mul(entries, ff) : size_mul(rows, p->rows), sizeof(float)));
            check_weight(p->weight, nin, "moe step matrix");
            span(*p->weight.data.buffer, p->weight.data.offset * sizeof(float), quant::row_bytes(p->weight.type, nin, routed ? size_mul(held, ff) : p->rows));
        }
        check_weight(m.down, ff, "expert matrix");
        check_weight(s.down, ff, "moe step matrix");
        span(*m.down.data.buffer, m.down.data.offset * sizeof(float), quant::row_bytes(m.down.type, ff, size_mul(held, nin)));
        span(*s.down.data.buffer, s.down.data.offset * sizeof(float), quant::row_bytes(s.down.type, ff, nin));
        span(*m.act.buffer, m.act.offset * sizeof(float), size_mul(size_mul(entries, ff), sizeof(float)));
        span(*s.act.buffer, s.act.offset * sizeof(float), size_mul(size_mul(rows, ff), sizeof(float)));
        for (const Slice& r : {m.ids, m.weights}) span(*r.buffer, r.offset * sizeof(float), size_mul(entries, sizeof(float)));
        // The shared act's twin: rows ff-value rows of int8, or int16 at the f16 class, then their block scales from the half.
        const bool int8 = dtype == Dtype::int8;
        const size_t sact_half = step_twin_bytes(rows, ff, int8) / 2;
        if (!step_twin_ || step_twin_->size() < 2 * sact_half) step_twin_ = alloc(2 * sact_half, Memory::device);
        const size_t out_bytes = moe_out_bytes(entries, nin);
        if (!moe_out_ || moe_out_->size() < out_bytes) moe_out_ = alloc(out_bytes, Memory::device);
        const float* x = f32(h);
        // The twin of h unless kept, and the routed act's twin in the other slot, both kept as the base's products keep them.
        const TwinMap hm = twin_map({}, rows, nin), am = twin_map({}, entries, ff);
        const bool h_kept = find_twin(x, rows * nin / 32, int8, hm, false, twin_bytes(hm.total, int8));
        const TwinPlanes ht = twin_planes((uint8_t*)as_gpu<Api>(*twin_[twin_slot_]).data(), hm.total, int8);
        uint8_t* hq = ht.q;
        float* hd = ht.d;
        if (!h_kept) keep_twin({x, rows * nin, int8, hm, twin_slot_});
        float* act = f32(m.act);
        forget_written(act, entries * ff);
        (void)find_twin(act, entries * ff / 32, int8, am, false, twin_bytes(am.total, int8));
        const TwinPlanes at = twin_planes((uint8_t*)as_gpu<Api>(*twin_[twin_slot_]).data(), am.total, int8);
        uint8_t* aq = at.q;
        float* ad = at.d;
        const size_t act_slot = twin_slot_;
        // The shared act's twin, which only the fused down reads, in a buffer of its own: no twin slot is written while the launch writing it reads them.
        uint8_t* sq = (uint8_t*)as_gpu<Api>(*step_twin_).data();
        float* sd = (float*)(sq + sact_half);
        unsigned* ids = (unsigned*)f32(m.ids);
        StepRoute r{bytes(m.router.weight.data), x, f32(m.router.out), nin, ne, bytes(s.row_gate.weight.data), f32(s.row_gate.out), hq, hd, h_kept ? 0 : rows * nin / 32,
                          ids, f32(m.weights), (unsigned)ne, (unsigned)k, m.rule.normalize ? 1 : 0, int8 ? 0u : 1u, step_counter(), (unsigned)rows};
        if (const Ruled grouped = took(step_grouped(m, s, rows, nin, ff, int8)); grouped.pick == gpu_plan::Pick::moe_grouped_q8) {
            const unsigned kGrpChunk = rows <= 16 ? (unsigned)std::min<size_t>(rows, 4) : 8u;
            const unsigned max_groups = rows <= kGrpChunk ? (unsigned)(std::min(ne, entries) + 1)
                                                          : (unsigned)((entries + kGrpChunk - 1) / kGrpChunk + std::min(ne, entries) + (rows + kGrpChunk - 1) / kGrpChunk);
            const size_t tab_bytes = moe_tab_bytes(max_groups, entries);
            if (!moe_tab_ || moe_tab_->size() < tab_bytes) moe_tab_ = alloc(tab_bytes, Memory::device);
            const size_t total_out_bytes = moe_out_bytes(entries + rows, nin);
            if (!moe_out_ || moe_out_->size() < total_out_bytes) moe_out_ = alloc(total_out_bytes, Memory::device);
            moe_group_ = {};
            unsigned* tab = (unsigned*)as_gpu<Api>(*moe_tab_).data();
            unsigned* order = tab + 4ull * max_groups;
            float* mout = (float*)as_gpu<Api>(*moe_out_).data();
            float* shout = mout + entries * nin;
            const uint8_t* rh = kernels_[kMoeStepRouteGBF16] ? exact_half(m.router.weight) : nullptr;
            const uint8_t* gh = rh ? exact_half(s.row_gate.weight) : nullptr;
            if (gh) r.w = rh, r.gw = gh;
            const StepRouteG rg_arg{r, tab, order, max_groups, kGrpChunk};
            launch_step(grouped, gh ? kMoeStepRouteGBF16 : kMoeStepRouteG, (unsigned)(ne / 4 + 1), 1, Args(rg_arg));
            const auto [g_off, g_stride] = window(m.gate, nin);
            const auto [u_off, u_stride] = window(m.up, nin);
            const auto [sg_off, sg_stride] = window(s.gate, nin);
            const auto [su_off, su_stride] = window(s.up, nin);
            (void)sg_stride;
            (void)su_stride;
            const StepUpG ug{bytes(m.gate.weight.data) + g_off, bytes(m.up.weight.data) + u_off, bytes(s.gate.weight.data) + sg_off, bytes(s.up.weight.data) + su_off,
                             hq, hd, tab, order, f32(s.row_gate.out), f32(m.gate.out), f32(m.up.out), act,
                             f32(s.gate.out), f32(s.up.out), f32(s.act), (unsigned long long)g_stride, (unsigned long long)u_stride, (unsigned)ff, (unsigned)k};
            const bool g2 = rows > 64;
            launch_step(grouped, g2 ? kMoeStepUpQ8G2 : kMoeStepUpQ8G, (unsigned)(ff / (g2 ? 32 : 8)), max_groups, Args(ug), kThreads, kGrpChunk * 2304u);
            const StepDownG dg{bytes(m.down.data), bytes(s.down.data), act, f32(s.act), tab, order, mout, shout, (unsigned)ff, (unsigned)nin};
            launch_step(grouped, kMoeStepDownQ8G, (unsigned)(nin / 64), max_groups, Args(dg));
            float* y_ptr = f32(y);
            const float* y0 = m.zero ? (const float*)as_gpu<Api>(*m.zero).data() : y_ptr;
            unsigned long long nr = rows, no = nin, y0s = m.zero ? 0 : nin;
            unsigned kk = (unsigned)k;
            const Args cargs(y_ptr, mout, shout, f32(m.weights), ids, nr, no, kk, y0, y0s);
            launch_step(grouped, kMoeCombine4Shared, (unsigned)((rows * nin + kThreads - 1) / kThreads), 1, cargs);
            record_matrix_path(MatrixPath::block_int8);
            const std::pair<const float*, size_t> written[] = {{f32(m.router.out), rows * ne}, {f32(s.row_gate.out), rows}, {(const float*)ids, entries}, {f32(m.weights), entries},
                                                               {f32(m.gate.out), entries * ff}, {f32(m.up.out), entries * ff}, {f32(s.gate.out), rows * ff}, {f32(s.up.out), rows * ff},
                                                               {f32(s.act), rows * ff}, {y_ptr, rows * nin}};
            for (const auto& [p, n] : written) forget_written(p, n);
            return;
        }
        // The router's and the row gate's types pick the build of their two exact decoders (TypeKernels::step_route), so each build holds its own decoders' registers alone.
        // One row of 256 experts of the F32 pair takes the build without row loops (llmx_moe_step_route_j4), and the route_bf16 row the exact BF16 copies of both (exact_half), with the F32 build's bits.
        const uint8_t* rh = exact_half(m.router.weight);
        const uint8_t* gh = rh ? exact_half(s.row_gate.weight) : nullptr;
        const Ruled route = plan(gpu_plan::Op::moe_route, kRouteRows, {{(int)m.router.weight.type, (int)s.row_gate.weight.type, kAnyT}, rows, nin, ne, 1, 0, (uint8_t)(gh ? kCopyBF16 : 0)});
        const bool j4 = route.pick != gpu_plan::Pick::family, bf16 = route.pick == gpu_plan::Pick::route_bf16;
        if (bf16) r.w = rh, r.gw = gh;
        launch_step(route.id ? route : fused, bf16 ? kMoeStepRouteJ4BF16 : j4 ? kMoeStepRouteJ4 : step_route_kernel(m.router.weight.type, s.row_gate.weight.type), (unsigned)(ne / 4 + 1), 1, Args(r));
        // A cache's products read each entry's slot, and the step is given back if an entry had none (look_slots).
        const unsigned* pick = cached ? look_slots(took(look), *m.slots, ids, entries, ne, f32(y), rows * nin) : ids;
        const TypeKernels& gk = *type_kernels(gt);
        const Projection gu[2] = {m.gate, m.up};
        // The shared expert's rows of h take the first block rows, so the routed entries start rows block rows on.
        RoutedCall gc = routed_call(gu, 2, nin, *gk.twin, pick, k, held);
        gc.first = 0ull - rows;
        // A shared expert of the routed types takes the routed rows' kernels on its dense call (fused_step); a Q8_0 one its half-block rows.
        const bool typed = s.gate.weight.type == gt && gt != quant::GGML_TYPE_Q8_0;
        const Proj sp[2] = {{bytes(s.gate.weight.data), f32(s.gate.out), ff}, {bytes(s.up.weight.data), f32(s.up.out), ff}};
        const RowCall sc = row_call(sp, 2, 0, typed ? *gk.twin : row_form(kQ8Twins, nin, true), nin);
        const StepUp u{gc, hq, hd, nin, act, aq, ad, sc, hq, hd, nin, f32(s.act), f32(s.row_gate.out), sq, sd, (unsigned)rows, typed ? 1u : 0u};
        // Q8_0's gate and up 2048 wide with a Q8_0 shared expert take two rows a wave in one load (docs/src/backends-gpu.md, moe_step).
        const uint16_t step_flags = (uint16_t)((int8 ? gpu_plan::kInt8 : 0) | (typed ? gpu_plan::kTypedShared : 0));
        const Ruled up_rule = plan(gpu_plan::Op::moe_up, kStepUpRows, {{(int)gt, (int)s.gate.weight.type, (int)s.up.weight.type}, rows, nin, ff, 1, step_flags});
        const bool q8n = up_rule.pick == gpu_plan::Pick::moe_up_q8n;
        const Kernel up = q8n ? kMoeStepUpQ8N : step_up_kernel(int8 ? gk.twin->step_up : gk.twin->step_up16, step_chains(*gk.twin, nin), ff / 32 * (entries + rows));
        launch_step(up_rule.id ? up_rule : fused, up, (unsigned)(entries + rows), (unsigned)(ff / 32), Args(u));
        keep_twin({act, entries * ff, int8, am, act_slot});
        const TypeKernels& dk = *type_kernels(m.down.type);
        const Projection dn{m.down, Slice{moe_out_.get(), 0}, nin};
        const RoutedCall dc = routed_call(&dn, 1, ff, *dk.twin, pick, 1, held);
        const Proj sdn{bytes(s.down.data), f32(y), nin};
        const RowCall dsc = row_call(&sdn, 1, 0, typed ? *dk.twin : row_form(kQ8Twins, ff, true), ff);
        const float* y0 = m.zero ? (const float*)as_gpu<Api>(*m.zero).data() : f32(y);
        const StepDown d{dc, aq, ad, ff, f32(m.weights), f32(y), (unsigned)k, typed ? 1u : 0u, dsc, sq, sd, ff, y0, m.zero ? 0 : nin};
        // Q4_K's and Q6_K's one-block rows with a typed shared expert take a thread a row, k + 1 waves a block of 64 output rows (kernels/int16.gpu, down_rows1): a thread holds the block's 8 or 16 lanes, so the cluster is at least those.
        const bool q6 = m.down.type == quant::GGML_TYPE_Q6_K;
        const Kernel down1 = q6 ? kMoeStepDown1Q6K : kMoeStepDown1Q4K;
        const Ruled down = ask(gpu_plan::Op::moe_down, kStepDownRows, {{(int)m.down.type, kAnyT, kAnyT}, rows, ff, nin, (unsigned long long)k, step_flags});
        // The row holds whole blocks of 64 outputs (down_blocks); where the type's cluster at the row's width is another, the family runs and the row is not counted.
        const bool rows1 = down.pick == gpu_plan::Pick::moe_down_rows1 && step_chains(*dk.twin, ff) == 0 && row_cluster(*dk.twin, ff) >= (q6 ? 16u : 8u);
        // Q8_0's rows of at most 8 blocks at most 8 picks with a Q8_0 shared expert take 16 lanes a task, 8 rows a block of 320 threads (kernels/int16.gpu, llmx_moe_step_down_q8_0_p16), with down<Q8_0>'s bits.
        const bool q8p16 = down.pick == gpu_plan::Pick::moe_down_q8p16;
        if (rows1 || q8p16) took(down);
        if (rows1) launch_step(down, down1, (unsigned)rows, (unsigned)(nin / 64), Args(d), (unsigned)(k + 1) * 64);
        else if (q8p16) launch_step(down, kMoeStepDownQ8P16, (unsigned)rows, (unsigned)(nin / 8), Args(d), 320);
        else launch_step(fused, step_build(int8 ? dk.twin->step_down : dk.twin->step_down16, step_chains(*dk.twin, ff)), (unsigned)rows, (unsigned)(nin / 8), Args(d));
        record_matrix_path(int8 ? MatrixPath::block_int8 : MatrixPath::block_int16);
        const std::pair<const float*, size_t> written[] = {{f32(m.router.out), rows * ne}, {f32(s.row_gate.out), rows}, {(const float*)ids, entries}, {f32(m.weights), entries},
                                                           {f32(m.gate.out), entries * ff}, {f32(m.up.out), entries * ff}, {f32(s.gate.out), rows * ff}, {f32(s.up.out), rows * ff},
                                                           {f32(s.act), rows * ff}, {f32(y), rows * nin}};
        for (const auto& [p, n] : written) forget_written(p, n);
        if (!cached || look_hit(m, entries, rows == 1)) return;
        // An entry without a slot: the step's output goes back to what it was, and the cache's step runs in its place, counted as a fallback (look_miss).
        fell_back(Fallback::look_miss, [] { return std::string(); });
        copy(*y.buffer, y.offset * sizeof(float), *look_y_, 0, rows * nin * sizeof(float));
        cached_step(m, h, y, nin, rows, runs, dtype);
    }
    // The fused step kernels' own limits (kernels/f32.gpu mf_route, kernels/int16.gpu gate_up and down): experts, picks, the width of h and the routed width ff.
    static constexpr size_t kStepExperts = 512, kStepPicks = 10, kStepIn = 2560, kStepFf = 640;
    static constexpr size_t kRouteStepExperts = 512;   // kernels/f32.gpu, route_step's keys of eight a lane of 64 or sixteen a lane of 32
    static constexpr size_t kRouteNormIn = 16 * kThreads;   // kernels/f32.gpu, the row route_step's input norm holds in shared memory
    // Whether a step has the shape the fused kernels hold (docs/src/backends-gpu.md, moe_step), h and every output in device memory.
    // One token row's sqrt_softplus or sigmoid router on a device of 64 or 32 lanes runs as one launch, its rows as exact_row gives them, a wave each, and the last block out picking (kernels/f32.gpu, llmx_route_step).
    void moe_router(const MoeStep& m, Slice h, size_t nin, size_t rows, RowRuns runs) override {
        const size_t ne = m.router.rows, k = m.k;
        const uint32_t t = m.router.weight.type;
        const bool sig = m.rule.score == RouteRule::Score::sigmoid;
        if (m.rule.bias_stride || (!sig && m.rule.score != RouteRule::Score::sqrt_softplus) || (sig && !(m.rule.eps >= 0.0f && std::isfinite(m.rule.eps))) || (dev_.caps.subgroup_size != 64 && dev_.caps.subgroup_size != 32) || k > ne ||
            !std::isfinite(m.rule.scale))
            return Backend::moe_router(m, h, nin, rows, runs);
        const Ruled step = ask(gpu_plan::Op::route_step, kRouteStepRows, {{(int)t, kAnyT, kAnyT}, rows, nin, ne, k});
        if (step.pick != gpu_plan::Pick::route_fused) return Backend::moe_router(m, h, nin, rows, runs);
        if (!sig) m.rule.factory_eps(Api::prefix);
        check_weight(m.router.weight, nin, "router matrix");
        span(*m.router.weight.data.buffer, m.router.weight.data.offset * sizeof(float), quant::row_bytes(t, nin, ne));
        floats(h, nin);
        floats(m.router.out, ne);
        for (const Slice& r : {m.ids, m.weights}) floats(r, k);
        if (m.rule.bias.buffer) floats(m.rule.bias, ne);
        float* sc = f32(m.router.out);
        unsigned* id = (unsigned*)f32(m.ids);
        float* w = f32(m.weights);
        const unsigned char* wt = bytes(m.router.weight.data);
        // The input's norm runs in the launch where its row fits the blocks' shared row and h is not its source: every block sums the row and writes its share of h and h's twin.
        const MoeInput* in = m.input;
        const bool held = in && nin <= kRouteNormIn && !overlaps(CSlice(h), nin, in->src, nin);
        if (in && !held) moe_input(m, h, nin, rows, runs);
        float* hd = f32(h);
        const float *x = held ? f32(in->src) : hd, *bias = m.rule.bias.buffer ? f32(m.rule.bias) : nullptr;
        if (held) floats(in->src, nin), floats(in->norm, nin);
        const TwinOut tw = held && nin % 32 == 0 ? twin_out(h, nin, twin_map(runs, 1, nin)) : TwinOut{};
        const float* nw = held ? f32(in->norm) : nullptr;
        float neps = held ? in->eps : 0.0f;
        void* tq = tw.q;
        float* td = tw.d;
        int level = !tw.q ? 0 : tw.int8 ? 2 : 1;
        unsigned long long n = nin;
        unsigned o = (unsigned)ne, kk = (unsigned)k;
        int norm = m.rule.normalize ? 1 : 0;
        float scale = m.rule.scale, eps = m.rule.eps;
        const int score = sig;
        const Args args(wt, x, sc, n, o, bias, id, w, kk, norm, scale, score, eps, step_counter(), nw, neps, hd, tq, td, level);
        const size_t blocks = (ne + rows_per_block_ - 1) / rows_per_block_;
        launch_writing(took(step), {{sc, ne}, {id, k}, {w, k}, {hd, held ? nin : 0}}, t == quant::GGML_TYPE_F32 ? kRouteStepF32 : kRouteStepBF16, u32(blocks), 1, args);
        if (held) keep(tw, hd, nin);
    }

    bool fused_step(const MoeStep& m, CSlice h, size_t nin, size_t rows, RowRuns runs, Dtype dtype) const {
        if (!rows) return false;
        // A prompt's rows, a one-row tail among them, take the base's products, whose tiles the step does not give.
        for (size_t i = 0; i < runs.n; ++i)
            if (runs.runs[i].extent != 1) return false;
        // The int8 class alone; the f16 class keeps the base's ops until its step_up16 builds match them bit for bit (docs/src/backends-gpu.md).
        const bool int8 = dtype == Dtype::int8;
        if (!int8 || dev_.caps.subgroup_size != 64 || !m.shared || !m.shared->row_gate.weight.data.buffer) return false;
        const MoeShared& s = *m.shared;
        // A repacked matrix takes the base's products, which read its layout (proj_of).
        if (!file_rows({m.router.weight.data, s.row_gate.weight.data, m.gate.weight.data, m.up.weight.data, m.down.data, s.gate.weight.data, s.up.weight.data, s.down.data})) return false;
        const size_t ff = m.gate.rows;
        const uint32_t gt = m.gate.weight.type, dt = m.down.type;
        if (m.rule.score != RouteRule::Score::softmax || m.rule.bias.buffer || m.rule.scale != 1.0f || m.glu.limit != 0.0f || m.glu.form != GluForm::silu || s.glu.form != GluForm::silu) return false;
        const size_t ne = m.router.rows;
        if (!ne || ne % 64 || ne > kStepExperts || !m.k || m.k > kStepPicks || !nin || nin % 256 || nin > kStepIn) return false;
        // Whole blocks; a routed Q8_0 down of an odd block count takes the base's quarter layout, which the step's half-block rows do not give, while the shared one takes it in the step (kernels/int16.gpu, q8_quarter_lane).
        if (!ff || ff % 32 || ff > kStepFf || m.up.rows != ff || s.gate.rows != ff || s.up.rows != ff) return false;
        if (dt == quant::GGML_TYPE_Q8_0 && ff / 32 % 2) return false;
        // The router and the row gate in a type with a route decoder (TypeKernels::step_route), each row as the one-row product gives it.
        // Several rows of a type with a half tile take it in the base (product), whose bits exact_row does not give.
        for (const uint32_t t : {m.router.weight.type, s.row_gate.weight.type}) {
            const TypeKernels* tk = type_kernels(t);
            if (!tk || tk->step_route < 0 || (rows > 1 && tk->half != kKernels)) return false;
        }
        if (s.row_gate.rows != 1) return false;
        if (m.up.weight.type != gt) return false;
        const TypeKernels* gk = type_kernels(gt);
        const TypeKernels* dk = type_kernels(dt);
        if (!gk || !gk->twin || !dk || !dk->twin || &row_form(*gk->twin, nin, int8) != gk->twin || &row_form(*dk->twin, ff, int8) != dk->twin) return false;
        // The shared expert in Q8_0, or of the routed lane_row types, whose down stages its act after the k entries' (kernels/int16.gpu, down).
        const bool q8_shared = s.gate.weight.type == quant::GGML_TYPE_Q8_0 && s.up.weight.type == quant::GGML_TYPE_Q8_0 && s.down.type == quant::GGML_TYPE_Q8_0;
        const bool typed = s.gate.weight.type == gt && s.up.weight.type == gt && s.down.type == dt && gk->twin->row_lanes && dk->twin->row_lanes && (m.k + 1) * ff <= kStepPicks * kStepFf;
        // A Q8_0 shared expert's half-block rows have no int16 form, so the f16 class takes the typed one alone.
        if (int8 ? !q8_shared && !typed : !typed) return false;
        const Kernel up = int8 ? gk->twin->step_up : gk->twin->step_up16, down = int8 ? dk->twin->step_down : dk->twin->step_down16;
        // The type's fused builds (TwinKernels step_up, step_down), whose rows take whole blocks on the routed product's cluster, at most the chains a lane of 16 holds (kernels/int16.gpu, lane_row).
        if (up == kKernels || !kernels_[step_build(up, step_chains(*gk->twin, nin))] || (gk->twin->row_lanes && !step_lanes(*gk->twin, nin, kStepIn))) return false;
        if (down == kKernels || !kernels_[step_build(down, step_chains(*dk->twin, ff))] || (dk->twin->row_lanes && !step_lanes(*dk->twin, ff, kStepFf))) return false;
        // Multi-row Q8_0 steps at width 2048 with a Q8_0 shared expert and F32 router and row gate run expert-grouped fused kernels for any row count >= 2.
        const bool grouped_q8 = step_grouped(m, s, rows, nin, ff, int8).pick == gpu_plan::Pick::moe_grouped_q8;
        // Where the base's routed products group the entries and the entries reach the experts, each expert's gate and up rows are read once for several entries, which outweighs the fused step's fewer launches.
        if (const size_t entries = size_mul(rows, m.k); !grouped_q8 && gk->twin->groups(entries, ne, int8) && entries >= ne) return false;
        if (as_gpu<Api>(*h.buffer).host_ptr()) return false;
        for (const Buffer* b : {m.router.out.buffer, m.gate.out.buffer, m.up.out.buffer, m.act.buffer, m.ids.buffer, m.weights.buffer, s.gate.out.buffer, s.up.out.buffer, s.act.buffer,
                                s.row_gate.out.buffer})
            if (as_gpu<Api>(*b).host_ptr()) return false;
        return true;
    }

    // The kernels launched since the last reading, by name, and their counts.
    std::map<std::string, size_t> take_launches() {
        std::map<std::string, size_t> m;
        for (size_t k = 0; k < kKernels; ++k)
            if (launched_[k]) m[kKernelNames[k]] = launched_[k];
        std::fill(std::begin(launched_), std::end(launched_), size_t(0));
        return m;
    }
    // The widest grid of each kernel launched since the last reading, by name.
    std::map<std::string, unsigned> take_grids() {
        std::map<std::string, unsigned> m;
        for (size_t k = 0; k < kKernels; ++k)
            if (grids_[k]) m[kKernelNames[k]] = grids_[k];
        std::fill(std::begin(grids_), std::end(grids_), 0u);
        return m;
    }
    // The kernel plan's record since the last reading (Backend::take_kernel_paths): the live rows, the calls each row took, each row's launches by kernel ("hyper_mix:1 llmx_hc_mix_q8c") and each kind of fallback ("hc_resident").
    backend::KernelPaths take_kernel_paths() override {
        backend::KernelPaths p;
        const auto rule = [](size_t op, size_t i) { return std::string(gpu_plan::kOpNames[op]) + ":" + std::to_string(i); };
        for (size_t op = 0; op < (size_t)gpu_plan::Op::kOps; ++op)
            for (size_t i = 0; i < gpu_plan::kRuleRows; ++i) {
                if (live_[op] >> i & 1) p.live.push_back(rule(op, i));
                if (ruled_[op][i]) p.took[rule(op, i)] = ruled_[op][i], ruled_[op][i] = 0;
            }
        for (size_t id = 0; id < std::size(row_launches_); ++id)
            for (size_t at = 0; at < 9; ++at) {
                if (!row_launches_[id][at]) continue;
                const gpu_plan::Row& r = *rule_row(id);
                p.launches[rule(id / gpu_plan::kRuleRows, id % gpu_plan::kRuleRows) + " " + kKernelNames[(at < 8 ? r.need_kernels[at] : r.built) - 1]] = row_launches_[id][at];
                row_launches_[id][at] = 0;
            }
        for (size_t f = 0; f < std::size(fell_); ++f)
            if (fell_[f]) p.fallbacks[kFallbackNames[f]] = fell_[f], fell_[f] = 0;
        return p;
    }
    std::pair<size_t, size_t> take_runs() override {
        const std::pair<size_t, size_t> r{run_launches_, run_builds_};
        run_launches_ = run_builds_ = 0;
        return r;
    }
    void route_only(std::string build) { route_only_ = std::move(build); }
    // A timing backend sleeps this long between a timed op's start event and its launch: the tests' host that falls behind its device.
    void delay_launches(std::chrono::microseconds delay) { delay_ = delay; }
    // Points each module's grid guard at fault_[1] with no deadline, before any kernel runs, so arm later changes only the timeout (kernels/port.h, GridGuard).
    // The modules of assembly have no grid barrier, and a module none of whose waits reads the guard has dropped it.
    void grid_guards() {
        struct Guard {
            unsigned* fault;
            unsigned long long timeout;
        };
        static_assert(sizeof(Guard) == 16 && offsetof(Guard, timeout) == 8, "the layout of GridGuard (kernels/port.h)");
        int khz = 0;
        Api::check(Api::wall_clock_khz(&khz, dev_.index), "wall_clock_khz");
        khz_ = (uint64_t)khz;
        timeouts_[0] = khz_ * kGridTimeoutMs;
        const Guard g{fault_ + 1, 0};
        for (const typename Api::Module m : {module_, int16_module_, dot_module_}) {
            void* at = nullptr;
            size_t bytes = 0;
            if (m && Api::module_global(&at, &bytes, m, "llmx_grid_guard") == Api::kSuccess && bytes == sizeof g) {
                Api::check(Api::copy_async(at, &g, sizeof g, Api::kToDevice, stream_), "copy_async");
                guards_.push_back(static_cast<char*>(at) + offsetof(Guard, timeout));
            }
        }
        Api::check(Api::stream_sync(stream_), "stream_sync");
    }
    // Copies the armed or the zero timeout into every guard on the stream, in order with the work around it; the host slots are not rewritten while a copy may read them.
    // A grid barrier already waiting when sharing starts keeps the timeout it read.
    void arm(bool on, bool say) {
        for (char* at : guards_) Api::check(Api::copy_async(at, &timeouts_[on ? 0 : 1], sizeof(uint64_t), Api::kToDevice, stream_), "copy_async");
        armed_ = on;
        if (say)
            core::note(on ? "%s%s is shared with another process: grid barriers end at a %u s deadline" : "%s%s is no longer shared: grid barriers wait without a deadline",
                         Api::prefix.c_str(), ordinal().c_str(), kGridTimeoutMs / 1000);
    }
    // Arms or disarms the guards where the last reading of sharing differs from what they hold.
    void follow_share() {
        const bool shared = share_.load(std::memory_order_relaxed) & 1;
        if (shared != armed_) arm(shared, true);
    }
    // The tests' deadline of `ms`, armed at once where the guards hold one.
    void barrier_timeout(unsigned ms) {
        flush();
        Api::check(Api::stream_sync(stream_), "stream_sync");
        timeouts_[0] = khz_ * ms;
        if (armed_) arm(true, false), Api::check(Api::stream_sync(stream_), "stream_sync");
    }
    // The tests' answer to whether the device is shared, which the watch no longer overwrites.
    void device_shared(bool shared) { share_.store(kShareInjected | (int)shared); }
    // The timeout the first guard holds once the queued work and any change of sharing have run, 0 where the modules have no guard.
    uint64_t grid_timeout() {
        flush();
        Api::check(Api::set_device(dev_.index), "set_device");
        follow_share();
        uint64_t got = 0;
        if (!guards_.empty()) Api::check(Api::copy_async(&got, guards_[0], sizeof got, Api::kToHost, stream_), "copy_async");
        Api::check(Api::stream_sync(stream_), "stream_sync");
        return got;
    }
    // Marks the kept twin of the `values` floats at x as their only whole copy, which a striped norm leaves (forget_twins).
    void sole_twin(CSlice X, size_t values) {
        const float* x = f32(X);
        if (!(kept_[0].x == x && kept_[0].values == values) && !(kept_[1].x == x && kept_[1].values == values)) throw std::runtime_error(Api::prefix + "a sole twin must be kept");
        sole_ = {x, values};
    }

private:
    // The F32 module's kernels, then from kRows16x1 the int16 module's, which only read twins.
    enum Kernel { kAdd, kCopy, kSiluMul, kSiluMulTwin16, kSiluMulTwin8, kRmsNorm, kRmsNorm16, kRmsNorm16Twin16, kRmsNorm16Twin8, kRmsNorm32, kRmsNorm32Twin16,
                  kRmsNorm32Twin8, kNormRope, kNormRopeKv, kGather, kGatherQ8, kMatmul, kMatmulQ8, kMatmulQ4K, kGatherQ4K, kMatmulQ5K, kGatherQ5K, kMatmulQ6K,
                  kGatherQ6K, kMatmulQ50, kGatherQ50, kMatmulQ40, kGatherQ40, kMatmulQ41, kGatherQ41, kMatmulQ51, kGatherQ51, kMatmulBF16, kGatherBF16, kMatmulF16, kGatherF16, kMatmulIQ4NL, kGatherIQ4NL, kMatmulMXFP4, kGatherMXFP4, kMatmulNVFP4, kGatherNVFP4, kMatmulQ2K, kGatherQ2K, kMatmulQ3K, kGatherQ3K, kMatmulIQ4XS, kGatherIQ4XS, kMatmulIQ2XXS, kGatherIQ2XXS, kMatmulIQ2XS, kGatherIQ2XS, kMatmulIQ2S, kGatherIQ2S, kMatmulIQ3XXS, kGatherIQ3XXS, kMatmulIQ3S, kGatherIQ3S, kMatmulIQ1S, kGatherIQ1S, kMatmulIQ1M, kGatherIQ1M, kMatmulTQ10, kGatherTQ10, kMatmulTQ20, kGatherTQ20, kMatmulQ10, kGatherQ10, kMatmulQ20, kGatherQ20, kMatmulF8, kGatherF8, kKvWrite, kAttentionChunk, kAttentionTile, kAttentionTile256, kAttentionTileHalves, kAttentionTile256Halves, kAttentionTile256Gfx906, kQ4KTile8Gfx906, kQ4KTTile8Gfx906, kQ8Tile8Gfx906, kPackQ8Tile8, kAttentionTile64, kAttentionMerge, kAttentionVec,
                  kAttentionVecMerge, kTwin16, kTwin8, kSiluMulTwin16Major, kSiluMulTwin8Major, kRmsNorm16Twin16Major, kRmsNorm16Twin8Major,
                  kRmsNorm32Twin16Major, kRmsNorm32Twin8Major, kRmsNormRow64Twin16, kRmsNormRow64Twin8, kRmsNormRow64Twin16Major, kRmsNormRow64Twin8Major, kAttentionVecMajor, kAttentionVecMergeMajor, kTwin16Major, kTwin8Major, kGroupSum, kGroupChain, kGroupShares, kGroupCopies, kGroupArm, kGroupAddCheck, kGroupPush, kGroupTake, kGroupSumNorm8, kGroupSumNorm16, kSigmoidMul, kGatedRmsNorm, kNormRopeStreams, kCausalConvSilu, kGatedDeltaRule, kGatedDeltaRuleShort, kGroupRmsNorm, kSiluScaled, kMixStreams, kInjectStreams, kSignedSqrtGate, kDilatedConvSiluAdd, kKvIndexPool, kKvIndexScores, kKvIndexScoresTile, kKvIndexSelect, kKvIndexSelectWide, kKvIndexSelectCoop, kKvIndexAll, kSparseChunk, kSparseMerge, kSparseVec, kSparseVec256, kSparseVecMerge, kSparseVecMerge256,
                  kAttentionVec256, kAttentionVec256Major, kAttentionVecMerge256, kAttentionVecMerge256Major, kAttentionGated256, kAttentionGatedMerge256, kAttentionGatedShared256, kArgmaxSlices, kArgmaxMerge, kArgmaxPart, kArgmaxPick,
                  kMoeRoute, kMoeCombine, kMoeCombine4, kMoeCombine4Shared, kExpertLook, kMoeGroup, kRoutedExactF32, kRoutedExactQ8, kRoutedExactQ4K, kRoutedExactQ5K, kRoutedExactQ6K, kRoutedExactQ50, kRoutedExactQ40, kRoutedExactQ41, kRoutedExactQ51, kRoutedExactBF16, kRoutedExactF16, kRoutedExactIQ4NL, kRoutedExactMXFP4, kRoutedExactNVFP4, kRoutedExactQ2K, kRoutedExactQ3K, kRoutedExactIQ4XS, kRoutedExactIQ2XXS, kRoutedExactIQ2XS, kRoutedExactIQ2S, kRoutedExactIQ3XXS, kRoutedExactIQ3S, kRoutedExactIQ1S, kRoutedExactIQ1M, kRoutedExactTQ10, kRoutedExactTQ20, kRoutedExactQ10, kRoutedExactQ20, kRoutedExactF8,
                  kRowsExactF32, kRowsExactQ8, kRowsExactQ4K, kRowsExactQ5K, kRowsExactQ6K, kRowsExactQ50, kRowsExactQ40, kRowsExactQ41, kRowsExactQ51, kRowsExactBF16, kRowsExactF16, kRowsExactIQ4NL, kRowsExactMXFP4, kRowsExactNVFP4, kRowsExactQ2K, kRowsExactQ3K, kRowsExactIQ4XS, kRowsExactIQ2XXS, kRowsExactIQ2XS, kRowsExactIQ2S, kRowsExactIQ3XXS, kRowsExactIQ3S, kRowsExactIQ1S, kRowsExactIQ1M, kRowsExactTQ10, kRowsExactTQ20, kRowsExactQ10, kRowsExactQ20, kRowsExactF8, kRowsStagedF32, kRowsStagedBF16, kSparseVecG4, kSparseVec256G4, kSparseVec256G4Phased, kSparseVec256G8Phased, kSparseVec256G2Phased, kSparseVec256Phased, kColsF32, kColsF32Many, kColsBF16, kColsBF16Many, kColsF16, kColsF16Many, kColsF8, kColsF8Many, kMoeStepRoute, kMoeStepRouteF32F16, kMoeStepRouteF32BF16, kMoeStepRouteF16F32, kMoeStepRouteF16F16, kMoeStepRouteF16BF16, kMoeStepRouteBF16F32, kMoeStepRouteBF16F16, kMoeStepRouteBF16BF16, kMoeStepRouteJ4, kMoeStepRouteJ4BF16, kPackBF16Exact, kMoeStepRouteG, kMoeStepRouteGBF16,
                  kHcCoeffsCollapse, kHcExpand, kModelFormatQdq, kTopkRows, kCompressPool, kIndexerScores, kIndexerScoresTile, kIndexerScoresInt, kRawIndexScores, kPoolWrite, kSparseScoresFew16, kSparseValuesFew16, kSparseScoresFew8, kSparseValuesFew8, kSparseScoresFew4, kSparseValuesFew4, kSparseScoresFew2, kSparseValuesFew2, kSparseScoresFew32, kSparseValuesFew16x2, kSparseScoresTile, kSparseValuesTile, kSparseScoresTile32, kSparseValuesTile32, kSparseScoresFew16Terms, kSparseValuesFew16Terms, kSparseScoresFew8Terms, kSparseValuesFew8Terms, kSparseScoresFew4Terms, kSparseValuesFew4Terms, kSparseScoresFew2Terms, kSparseValuesFew2Terms, kSparseScoresFew32Terms, kSparseValuesFew16x2Terms, kSparseScoresTileTerms, kSparseValuesTileTerms, kSparseScoresTile32Terms, kSparseValuesTile32Terms, kRouteBiased, kRouteStepF32, kRouteStepBF16,

                  kNormRopeForm, kDeltaStep, kDeltaStepSplit, kDeltaStepRow, kDeltaStepRowOcc2, kMixRows, kLayerNormRows, kGelu, kAddBias, kCopyRows, kSoftcap, kL2Clip, kL2ClipLanes, kQueryMix, kQueryMix4, kQueryMixRows1, kQueryMixRows2, kQueryMixRows3, kQueryMixRows4, kQueryMixRows5, kQueryMixNorm, kTanhGateMix, kTanhNorm16, kTanhNorm16Twin16, kTanhNorm16Twin8, kNormedGateMix, kNormedGateMixTwin16, kNormedGateMixTwin8, kMatmulGroupF32, kMatmulNormedF32, kConvRing, kConvRingParts, kConvRingSum, kConvRingMix4, kAttentionRelSink, kAttentionRelLanesG3, kAttentionRelLanesG4, kAttentionRelLanesG3Wide, kAttentionRelLanesG4Wide, kRelSinkStore, kAttentionRelTile, kAttentionRelTileG3, kAttentionTermsG1, kAttentionTermsG3, kAttentionTerms256G1, kAttentionChunkWindow, kAttentionVecWindow, kAttentionVec256Window, kUnitRows, kSigmoidGateRows, kMatmulAtIds, kChainPick, kTapWeightedRows, kExpertMark, kExpertWave, kExpertPull, kExpertRound, kSparseVecMergeGated, kSparseVecMerge256Gated, kNormRopeKvAux, kMatmulGroupBF16, kTanhGateAdd, kGroupRmsNormCached, kMixStreamsFour, kInjectStreamsFour,
                  kRows16x1, kRows16x2, kRows16x2r4, kRows16x4, kRows16x4r4, kRows16x8, kRows16x8r4, kRows16x16, kTile16,
                  kRows8x1, kRows8x2, kRows8x2r4, kRows8x4, kRows8x4r4, kRows8x8, kRows8x8r4, kRows8x16, kTile8, kTileReduce,
kHalf8x1, kHalf8x1p, kHalf8x1r2, kHalf8x1s1, kHalf8x1r2s1, kHalf8x1r2s4, kHalf8x1h2, kHalf8x1h3, kHalf8x1h4, kHalf8x1h5, kHalf8x1h6, kHalf8x1h7, kHalf8x1h8, kHalf8x1h9, kHalf8x1h2w, kHalf8x1h3w, kHalf8x1h4w, kHalf8x1h5w, kHalf8x1h6w, kHalf8x1h7w, kHalf8x1h8w, kHalf8x1h9w, kHalf8x1h2Pair, kHalf8x1h3Pair, kHalf8x1h4Pair, kHalf8x1h5Pair, kHalf8x1h6Pair, kHalf8x1h7Pair, kHalf8x1h8Pair, kHalf8x1h9Pair, kHalf8x1h2List, kHalf8x1h3List, kHalf8x1h4List, kHalf8x1h5List, kHalf8x1h6List, kHalf8x1h7List, kHalf8x1h8List, kHalf8x1h9List, kHalf8x2, kHalf8x2r4, kHalf8x4, kHalf8x4r4, kHalf8x8, kHalf8x8r4, kHalf8x16, kHalf8x16r4, kHalf8x16y, kHalf8x16yr4, kHalf8x11, kHalf8x12, kHalf8x13, kHalf8x14, kHalf8x15, kTile16Tall, kTile8Tall, kRouted16, kRouted8, kRoutedHalf8, kRoutedHalf8s1, kGrouped16x2, kGrouped16x4, kGrouped16x8, kGrouped8x2, kGrouped8x4, kGrouped8x8, kGroupedHalf8x2, kGroupedHalf8x4, kGroupedHalf8x8, kRoutedTile16, kRoutedTile8, kRoutedThin16, kRoutedMid16, kRoutedStream16, kRoutedThinMXFP416,
                  kRowsQ4K16x1, kRowsQ4K16x2, kRowsQ4K16x4, kRowsQ4K16x8, kRowsQ4K16x16, kRowsQ4K8x1, kRowsQ4K8x2, kRowsQ4K8x4, kRowsQ4K8x8, kRowsQ4K8x16, kTileQ4K16, kTileQ4K8, kRoutedQ4K16, kRoutedQ4K8, kGroupedQ4K16x2, kGroupedQ4K16x4, kGroupedQ4K16x8, kGroupedQ4K8x2, kGroupedQ4K8x4, kGroupedQ4K8x8, kRoutedTileQ4K16, kRoutedTileQ4K8, kRoutedNarrowQ4K16, kRoutedStream16Q4K8, kRoutedStreamQ4K8, kRoutedMidQ4K16, kRoutedMidQ4K8, kRowsQ5K16x1, kRowsQ5K16x2, kRowsQ5K16x4, kRowsQ5K16x8, kRowsQ5K16x16, kRowsQ5K8x1, kRowsQ5K8x2, kRowsQ5K8x4, kRowsQ5K8x8, kRowsQ5K8x16, kTileQ5K16, kTileQ5K8, kRoutedQ5K16, kRoutedQ5K8, kGroupedQ5K16x2, kGroupedQ5K16x4, kGroupedQ5K16x8, kGroupedQ5K8x2, kGroupedQ5K8x4, kGroupedQ5K8x8, kRoutedTileQ5K16, kRoutedTileQ5K8, kRoutedNarrowQ5K16, kRoutedStream16Q5K8, kRoutedStreamQ5K8, kRoutedMidQ5K16, kRoutedMidQ5K8, kRowsQ6K16x1, kRowsQ6K16x2, kRowsQ6K16x4, kRowsQ6K16x8, kRowsQ6K16x16, kRowsQ6K8x1, kRowsQ6K8x2, kRowsQ6K8x4, kRowsQ6K8x8, kRowsQ6K8x16, kTileQ6K16, kTileQ6K8, kRoutedQ6K16, kRoutedQ6K8, kGroupedQ6K16x2, kGroupedQ6K16x4, kGroupedQ6K16x8, kGroupedQ6K8x2, kGroupedQ6K8x4, kGroupedQ6K8x8, kRoutedTileQ6K16, kRoutedTileQ6K8, kRoutedNarrowQ6K16, kRoutedStream16Q6K8, kRoutedStreamQ6K8, kRoutedMidQ6K16, kRoutedMidQ6K8,
                  kRowsQ5016x1, kRowsQ5016x2, kRowsQ5016x4, kRowsQ5016x8, kRowsQ5016x16, kRowsQ508x1, kRowsQ508x2, kRowsQ508x4, kRowsQ508x8, kRowsQ508x16, kTileQ5016, kTileQ508, kRoutedQ5016, kRoutedQ508, kGroupedQ5016x2, kGroupedQ5016x4, kGroupedQ5016x8, kGroupedQ508x2, kGroupedQ508x4, kGroupedQ508x8, kRoutedTileQ5016, kRoutedTileQ508, kRoutedNarrowQ5016, kRoutedStream16Q508, kRoutedStreamQ508, kRoutedMidQ5016, kRoutedMidQ508, kRowsQ4016x1, kRowsQ4016x2, kRowsQ4016x4, kRowsQ4016x8, kRowsQ4016x16, kRowsQ408x1, kRowsQ408x2, kRowsQ408x4, kRowsQ408x8, kRowsQ408x16, kTileQ4016, kTileQ408, kRoutedQ4016, kRoutedQ408, kGroupedQ4016x2, kGroupedQ4016x4, kGroupedQ4016x8, kGroupedQ408x2, kGroupedQ408x4, kGroupedQ408x8, kRoutedTileQ4016, kRoutedTileQ408, kRoutedNarrowQ4016, kRoutedStream16Q408, kRoutedStreamQ408, kRoutedMidQ4016, kRoutedMidQ408, kRowsQ4116x1, kRowsQ4116x2, kRowsQ4116x4, kRowsQ4116x8, kRowsQ4116x16, kRowsQ418x1, kRowsQ418x2, kRowsQ418x4, kRowsQ418x8, kRowsQ418x16, kTileQ4116, kTileQ418, kRoutedQ4116, kRoutedQ418, kGroupedQ4116x2, kGroupedQ4116x4, kGroupedQ4116x8, kGroupedQ418x2, kGroupedQ418x4, kGroupedQ418x8, kRoutedTileQ4116, kRoutedTileQ418, kRoutedNarrowQ4116, kRoutedStream16Q418, kRoutedStreamQ418, kRoutedMidQ4116, kRoutedMidQ418, kRowsQ5116x1, kRowsQ5116x2, kRowsQ5116x4, kRowsQ5116x8, kRowsQ5116x16, kRowsQ518x1, kRowsQ518x2, kRowsQ518x4, kRowsQ518x8, kRowsQ518x16, kTileQ5116, kTileQ518, kRoutedQ5116, kRoutedQ518, kGroupedQ5116x2, kGroupedQ5116x4, kGroupedQ5116x8, kGroupedQ518x2, kGroupedQ518x4, kGroupedQ518x8, kRoutedTileQ5116, kRoutedTileQ518, kRoutedNarrowQ5116, kRoutedStream16Q518, kRoutedStreamQ518, kRoutedMidQ5116, kRoutedMidQ518, kRowsIQ4NL16x1, kRowsIQ4NL16x2, kRowsIQ4NL16x4, kRowsIQ4NL16x8, kRowsIQ4NL16x16, kRowsIQ4NL8x1, kRowsIQ4NL8x2, kRowsIQ4NL8x4, kRowsIQ4NL8x8, kRowsIQ4NL8x16, kTileIQ4NL16, kTileIQ4NL8, kRoutedIQ4NL16, kRoutedIQ4NL8, kGroupedIQ4NL16x2, kGroupedIQ4NL16x4, kGroupedIQ4NL16x8, kGroupedIQ4NL8x2, kGroupedIQ4NL8x4, kGroupedIQ4NL8x8, kRoutedTileIQ4NL16, kRoutedTileIQ4NL8, kRoutedNarrowIQ4NL16, kRoutedStream16IQ4NL8, kRoutedStreamIQ4NL8, kRoutedMidIQ4NL16, kRoutedMidIQ4NL8, kRowsMXFP416x1, kRowsMXFP416x2, kRowsMXFP416x4, kRowsMXFP416x8, kRowsMXFP416x16, kRowsMXFP48x1, kRowsMXFP48x2, kRowsMXFP48x4, kRowsMXFP48x8, kRowsMXFP48x16, kTileMXFP416, kTileMXFP48, kRoutedMXFP416, kRoutedMXFP48, kGroupedMXFP416x2, kGroupedMXFP416x4, kGroupedMXFP416x8, kGroupedMXFP48x2, kGroupedMXFP48x4, kGroupedMXFP48x8, kRoutedTileMXFP416, kRoutedTileMXFP48, kRoutedNarrowMXFP416, kRoutedStream16MXFP48, kRoutedStreamMXFP48, kRoutedMidMXFP416, kRoutedStream32MXFP48, kQuadRowsMXFP48x1, kQuadRoutedMXFP48, kPlaceRowsQ4K8x1,
                  kRowsQ3K16x1, kRowsQ3K16x2, kRowsQ3K16x4, kRowsQ3K16x8, kRowsQ3K16x16, kRowsQ3K8x1, kRowsQ3K8x2, kRowsQ3K8x4, kRowsQ3K8x8, kRowsQ3K8x16, kTileQ3K16, kTileQ3K8, kRoutedQ3K16, kRoutedQ3K8, kGroupedQ3K16x2, kGroupedQ3K16x4, kGroupedQ3K16x8, kGroupedQ3K8x2, kGroupedQ3K8x4, kGroupedQ3K8x8, kRoutedTileQ3K16, kRoutedTileQ3K8, kRoutedNarrowQ3K16, kRoutedStream16Q3K8, kRoutedStreamQ3K8, kRoutedMidQ3K16, kRoutedMidQ3K8,
                  kRowsQ2K16x1, kRowsQ2K16x2, kRowsQ2K16x4, kRowsQ2K16x8, kRowsQ2K16x16, kRowsQ2K8x1, kRowsQ2K8x2, kRowsQ2K8x4, kRowsQ2K8x8, kRowsQ2K8x16, kTileQ2K16, kTileQ2K8, kRoutedQ2K16, kRoutedQ2K8, kGroupedQ2K16x2, kGroupedQ2K16x4, kGroupedQ2K16x8, kGroupedQ2K8x2, kGroupedQ2K8x4, kGroupedQ2K8x8, kRoutedTileQ2K16, kRoutedTileQ2K8, kRoutedNarrowQ2K16, kRoutedStream16Q2K8, kRoutedStreamQ2K8, kRoutedMidQ2K16, kRoutedMidQ2K8,
                  kRowsIQ4XS16x1, kRowsIQ4XS16x2, kRowsIQ4XS16x4, kRowsIQ4XS16x8, kRowsIQ4XS16x16, kRowsIQ4XS8x1, kRowsIQ4XS8x2, kRowsIQ4XS8x4, kRowsIQ4XS8x8, kRowsIQ4XS8x16, kTileIQ4XS16, kTileIQ4XS8, kRoutedIQ4XS16, kRoutedIQ4XS8, kGroupedIQ4XS16x2, kGroupedIQ4XS16x4, kGroupedIQ4XS16x8, kGroupedIQ4XS8x2, kGroupedIQ4XS8x4, kGroupedIQ4XS8x8, kRoutedTileIQ4XS16, kRoutedTileIQ4XS8, kRoutedNarrowIQ4XS16, kRoutedStream16IQ4XS8, kRoutedStreamIQ4XS8, kRoutedMidIQ4XS16, kRoutedMidIQ4XS8,
                  kRowsIQ2XXS16x1, kRowsIQ2XXS16x2, kRowsIQ2XXS16x4, kRowsIQ2XXS16x8, kRowsIQ2XXS16x16, kRowsIQ2XXS8x1, kRowsIQ2XXS8x2, kRowsIQ2XXS8x4, kRowsIQ2XXS8x8, kRowsIQ2XXS8x16, kTileIQ2XXS16, kTileIQ2XXS8, kRoutedIQ2XXS16, kRoutedIQ2XXS8, kGroupedIQ2XXS16x2, kGroupedIQ2XXS16x4, kGroupedIQ2XXS16x8, kGroupedIQ2XXS8x2, kGroupedIQ2XXS8x4, kGroupedIQ2XXS8x8, kRoutedTileIQ2XXS16, kRoutedTileIQ2XXS8, kRoutedNarrowIQ2XXS16, kRoutedStream16IQ2XXS8, kRoutedStreamIQ2XXS8, kRoutedMidIQ2XXS16, kRoutedMidIQ2XXS8,
                  kRowsIQ2XS16x1, kRowsIQ2XS16x2, kRowsIQ2XS16x4, kRowsIQ2XS16x8, kRowsIQ2XS16x16, kRowsIQ2XS8x1, kRowsIQ2XS8x2, kRowsIQ2XS8x4, kRowsIQ2XS8x8, kRowsIQ2XS8x16, kTileIQ2XS16, kTileIQ2XS8, kRoutedIQ2XS16, kRoutedIQ2XS8, kGroupedIQ2XS16x2, kGroupedIQ2XS16x4, kGroupedIQ2XS16x8, kGroupedIQ2XS8x2, kGroupedIQ2XS8x4, kGroupedIQ2XS8x8, kRoutedTileIQ2XS16, kRoutedTileIQ2XS8, kRoutedNarrowIQ2XS16, kRoutedStream16IQ2XS8, kRoutedStreamIQ2XS8, kRoutedMidIQ2XS16, kRoutedMidIQ2XS8,
                  kRowsIQ3S16x1, kRowsIQ3S16x2, kRowsIQ3S16x4, kRowsIQ3S16x8, kRowsIQ3S16x16, kRowsIQ3S8x1, kRowsIQ3S8x2, kRowsIQ3S8x4, kRowsIQ3S8x8, kRowsIQ3S8x16, kTileIQ3S16, kTileIQ3S8, kRoutedIQ3S16, kRoutedIQ3S8, kGroupedIQ3S16x2, kGroupedIQ3S16x4, kGroupedIQ3S16x8, kGroupedIQ3S8x2, kGroupedIQ3S8x4, kGroupedIQ3S8x8, kRoutedTileIQ3S16, kRoutedTileIQ3S8, kRoutedNarrowIQ3S16, kRoutedStream16IQ3S8, kRoutedStreamIQ3S8, kRoutedMidIQ3S16, kRoutedMidIQ3S8,
                  kRowsIQ2S16x1, kRowsIQ2S16x2, kRowsIQ2S16x4, kRowsIQ2S16x8, kRowsIQ2S16x16, kRowsIQ2S8x1, kRowsIQ2S8x2, kRowsIQ2S8x4, kRowsIQ2S8x8, kRowsIQ2S8x16, kTileIQ2S16, kTileIQ2S8, kRoutedIQ2S16, kRoutedIQ2S8, kGroupedIQ2S16x2, kGroupedIQ2S16x4, kGroupedIQ2S16x8, kGroupedIQ2S8x2, kGroupedIQ2S8x4, kGroupedIQ2S8x8, kRoutedTileIQ2S16, kRoutedTileIQ2S8, kRoutedNarrowIQ2S16, kRoutedStream16IQ2S8, kRoutedStreamIQ2S8, kRoutedMidIQ2S16, kRoutedMidIQ2S8,
                  kRowsIQ3XXS16x1, kRowsIQ3XXS16x2, kRowsIQ3XXS16x4, kRowsIQ3XXS16x8, kRowsIQ3XXS16x16, kRowsIQ3XXS8x1, kRowsIQ3XXS8x2, kRowsIQ3XXS8x4, kRowsIQ3XXS8x8, kRowsIQ3XXS8x16, kTileIQ3XXS16, kTileIQ3XXS8, kRoutedIQ3XXS16, kRoutedIQ3XXS8, kGroupedIQ3XXS16x2, kGroupedIQ3XXS16x4, kGroupedIQ3XXS16x8, kGroupedIQ3XXS8x2, kGroupedIQ3XXS8x4, kGroupedIQ3XXS8x8, kRoutedTileIQ3XXS16, kRoutedTileIQ3XXS8, kRoutedNarrowIQ3XXS16, kRoutedStream16IQ3XXS8, kRoutedStreamIQ3XXS8, kRoutedMidIQ3XXS16, kRoutedMidIQ3XXS8,
                  kRowsIQ1S16x1, kRowsIQ1S16x2, kRowsIQ1S16x4, kRowsIQ1S16x8, kRowsIQ1S16x16, kRowsIQ1S8x1, kRowsIQ1S8x2, kRowsIQ1S8x4, kRowsIQ1S8x8, kRowsIQ1S8x16, kTileIQ1S16, kTileIQ1S8, kRoutedIQ1S16, kRoutedIQ1S8, kGroupedIQ1S16x2, kGroupedIQ1S16x4, kGroupedIQ1S16x8, kGroupedIQ1S8x2, kGroupedIQ1S8x4, kGroupedIQ1S8x8, kRoutedTileIQ1S16, kRoutedTileIQ1S8, kRoutedNarrowIQ1S16, kRoutedStream16IQ1S8, kRoutedStreamIQ1S8, kRoutedMidIQ1S16, kRoutedMidIQ1S8,
                  kRowsIQ1M16x1, kRowsIQ1M16x2, kRowsIQ1M16x4, kRowsIQ1M16x8, kRowsIQ1M16x16, kRowsIQ1M8x1, kRowsIQ1M8x2, kRowsIQ1M8x4, kRowsIQ1M8x8, kRowsIQ1M8x16, kTileIQ1M16, kTileIQ1M8, kRoutedIQ1M16, kRoutedIQ1M8, kGroupedIQ1M16x2, kGroupedIQ1M16x4, kGroupedIQ1M16x8, kGroupedIQ1M8x2, kGroupedIQ1M8x4, kGroupedIQ1M8x8, kRoutedTileIQ1M16, kRoutedTileIQ1M8, kRoutedNarrowIQ1M16, kRoutedStream16IQ1M8, kRoutedStreamIQ1M8, kRoutedMidIQ1M16, kRoutedMidIQ1M8,
                  kRowsQ1016x1, kRowsQ1016x2, kRowsQ1016x4, kRowsQ1016x8, kRowsQ1016x16, kRowsQ108x1, kRowsQ108x2, kRowsQ108x4, kRowsQ108x8, kRowsQ108x16, kTileQ1016, kTileQ108, kRoutedQ1016, kRoutedQ108, kGroupedQ1016x2, kGroupedQ1016x4, kGroupedQ1016x8, kGroupedQ108x2, kGroupedQ108x4, kGroupedQ108x8, kRoutedTileQ1016, kRoutedTileQ108, kRoutedNarrowQ1016, kRoutedStream16Q108, kRoutedStreamQ108, kRoutedMidQ1016, kRoutedMidQ108,
                  kRowsQ2016x1, kRowsQ2016x2, kRowsQ2016x4, kRowsQ2016x8, kRowsQ2016x16, kRowsQ208x1, kRowsQ208x2, kRowsQ208x4, kRowsQ208x8, kRowsQ208x16, kTileQ2016, kTileQ208, kRoutedQ2016, kRoutedQ208, kGroupedQ2016x2, kGroupedQ2016x4, kGroupedQ2016x8, kGroupedQ208x2, kGroupedQ208x4, kGroupedQ208x8, kRoutedTileQ2016, kRoutedTileQ208, kRoutedNarrowQ2016, kRoutedStream16Q208, kRoutedStreamQ208, kRoutedMidQ2016, kRoutedMidQ208,
                  kRowsNVFP416x1, kRowsNVFP416x2, kRowsNVFP416x4, kRowsNVFP416x8, kRowsNVFP416x16, kRowsNVFP48x1, kRowsNVFP48x2, kRowsNVFP48x4, kRowsNVFP48x8, kRowsNVFP48x16, kTileNVFP416, kTileNVFP48, kRoutedNVFP416, kRoutedNVFP48, kGroupedNVFP416x2, kGroupedNVFP416x4, kGroupedNVFP416x8, kGroupedNVFP48x2, kGroupedNVFP48x4, kGroupedNVFP48x8, kRoutedTileNVFP416, kRoutedTileNVFP48, kRoutedNarrowNVFP416, kRoutedStream16NVFP48, kRoutedStreamNVFP48, kRoutedMidNVFP416, kRoutedMidNVFP48,
                  kQuarterQ5016x1, kQuarterQ5016x2, kQuarterQ5016x4, kQuarterQ5016x8, kQuarterQ5016x16, kQuarterRoutedQ5016, kQuarterGroupedQ5016x2, kQuarterGroupedQ5016x4, kQuarterGroupedQ5016x8, kQuarterQ4016x1, kQuarterQ4016x2, kQuarterQ4016x4, kQuarterQ4016x8, kQuarterQ4016x16, kQuarterRoutedQ4016, kQuarterGroupedQ4016x2, kQuarterGroupedQ4016x4, kQuarterGroupedQ4016x8, kQuarterQ4116x1, kQuarterQ4116x2, kQuarterQ4116x4, kQuarterQ4116x8, kQuarterQ4116x16, kQuarterRoutedQ4116, kQuarterGroupedQ4116x2, kQuarterGroupedQ4116x4, kQuarterGroupedQ4116x8, kQuarterQ5116x1, kQuarterQ5116x2, kQuarterQ5116x4, kQuarterQ5116x8, kQuarterQ5116x16, kQuarterRoutedQ5116, kQuarterGroupedQ5116x2, kQuarterGroupedQ5116x4, kQuarterGroupedQ5116x8, kHcMix, kHcMix8, kHcMixQ4K, kHcMix8Q4K, kHcJoinQ4K, kHcEntry, kHcEntryRows, kHcEntryRow, kHcMixQ8, kHcJoinQ8, kHcMixQ8C, kHcWidePrep, kHcWideInjg, kHcWideDown, kHcWideUpMix, kMoeStepUpQ4K, kMoeStepUpQ4KW, kMoeStepUpQ5K, kMoeStepUpQ5KW, kMoeStepUpQ6K, kMoeStepUpQ6KW, kMoeStepUpQ40, kMoeStepUpQ40W, kMoeStepUpQ41, kMoeStepUpQ41W, kMoeStepUpQ50, kMoeStepUpQ50W, kMoeStepUpQ51, kMoeStepUpQ51W, kMoeStepUpQ8, kMoeStepUpQ8W, kMoeStepDownQ8, kMoeStepDownQ4K, kMoeStepDownQ5K, kMoeStepDownQ6K, kMoeStepDownQ40, kMoeStepDownQ41, kMoeStepDownQ50, kMoeStepDownQ51, kMoeStepUpQ4KC2, kMoeStepUpQ4KWC2, kMoeStepUpQ5KC2, kMoeStepUpQ5KWC2, kMoeStepUpQ6KC2, kMoeStepUpQ6KWC2, kMoeStepUpQ40C2, kMoeStepUpQ40WC2, kMoeStepUpQ41C2, kMoeStepUpQ41WC2, kMoeStepUpQ50C2, kMoeStepUpQ50WC2, kMoeStepUpQ51C2, kMoeStepUpQ51WC2, kMoeStepUpQ4KC4, kMoeStepUpQ4KWC4, kMoeStepUpQ5KC4, kMoeStepUpQ5KWC4, kMoeStepUpQ6KC4, kMoeStepUpQ6KWC4, kMoeStepUpQ40C4, kMoeStepUpQ40WC4, kMoeStepUpQ41C4, kMoeStepUpQ41WC4, kMoeStepUpQ50C4, kMoeStepUpQ50WC4, kMoeStepUpQ51C4, kMoeStepUpQ51WC4, kMoeStepDownQ4KC2, kMoeStepDownQ5KC2, kMoeStepDownQ6KC2, kMoeStepDownQ40C2, kMoeStepDownQ41C2, kMoeStepDownQ50C2, kMoeStepDownQ51C2, kMoeStepDownQ4KC4, kMoeStepDownQ5KC4, kMoeStepDownQ6KC4, kMoeStepDownQ40C4, kMoeStepDownQ41C4, kMoeStepDownQ50C4, kMoeStepDownQ51C4, kMoeStepUpQ4K16, kMoeStepUpQ4K16W, kMoeStepUpQ5K16, kMoeStepUpQ5K16W, kMoeStepUpQ6K16, kMoeStepUpQ6K16W, kMoeStepDownQ4K16, kMoeStepDownQ5K16, kMoeStepDownQ6K16, kMoeStepUpQ4K16C2, kMoeStepUpQ4K16WC2, kMoeStepUpQ5K16C2, kMoeStepUpQ5K16WC2, kMoeStepUpQ6K16C2, kMoeStepUpQ6K16WC2, kMoeStepUpQ4K16C4, kMoeStepUpQ4K16WC4, kMoeStepUpQ5K16C4, kMoeStepUpQ5K16WC4, kMoeStepUpQ6K16C4, kMoeStepUpQ6K16WC4, kMoeStepDownQ4K16C2, kMoeStepDownQ5K16C2, kMoeStepDownQ6K16C2, kMoeStepDownQ4K16C4, kMoeStepDownQ5K16C4, kMoeStepDownQ6K16C4, kF16Tile, kF8Tile, kF32Tile, kTallQ4K8, kTallQ5K8, kTallQ6K8, kSquareQ4K8, kSquareQ5K8, kSquareQ6K8, kRows16x1Walk3, kRows16x1Walk5, kRouted16Walk3, kRouted16Walk5, kRouted16Walk3Add, kRouted16Walk5Add, kRows16x1Pair, kRows16x1Walk3Pair, kRows16x1Walk5Pair, kRows16x1Conv, kRows8x1Conv, kRouted16Walk3AddConv, kRouted16Walk5AddConv, kRows16x1Walk2, kRouted16Walk2, kRouted16Walk2Add, kRows16x1Walk2Pair, kRouted16Walk2AddConv, kRouted16Walk3Glu, kRouted16Walk5Glu, kF32TileMix, kBF16Tile, kBF16TileBF16, kBF16Wide, kBF16Cols1, kBF16Cols1Half, kBF16Cols2, kBF16Cols4, kBF16Cols2Wide, kBF16Cols4Wide, kTwinBF16, kRoutedHalf8WalkAdd, kRoutedHalf8WalkAddConv, kRoutedHalf8Walk3Glu, kRows16x1Walk1, kRows16x1Single, kMoeStepDown1Q4K, kMoeStepDown1Q6K, kMoeStepDownQ8P16, kMoeStepUpQ8N, kMoeStepUpQ8G, kMoeStepUpQ8G2, kMoeStepDownQ8G, kRowsQ4KTile8, kPackQ4KTile8, kTileQ4KT8, kTileQ4K16Mat, kRoutedTileQ4K16Mat, kRowsQ4KT8x2, kRowsQ4KT8x4, kRowsQ4KT8x8, kRowsQ4KT8x16, kRowsQ4KT8x1, kRoutedQ8Short, kRoutedQ8Short2, kRoutedQ8Short4, kRoutedQ8Short8, kRoutedQ8Pair, kRows16x16r4, kKernels };
    static constexpr size_t kHcColumns = 8;   // llmx_hc_mix8's columns, hc_mix<8> in kernels/int16.gpu: a mix of more columns launches it once per 8
    static constexpr const char* kKernelNames[kKernels] = {"llmx_add", "llmx_copy", "llmx_silu_mul", "llmx_silu_mul_twin16", "llmx_silu_mul_twin8", "llmx_rms_norm_rows",
                                                           "llmx_rms_norm_16", "llmx_rms_norm_16_twin16", "llmx_rms_norm_16_twin8", "llmx_rms_norm_32",
                                                           "llmx_rms_norm_32_twin16", "llmx_rms_norm_32_twin8", "llmx_norm_rope", "llmx_norm_rope_kv", "llmx_gather",
                                                           "llmx_gather_q8_0", "llmx_matmul_f32", "llmx_matmul_q8_0", "llmx_matmul_q4_k", "llmx_gather_q4_k",
                                                           "llmx_matmul_q5_k", "llmx_gather_q5_k", "llmx_matmul_q6_k", "llmx_gather_q6_k", "llmx_matmul_q5_0",
                                                           "llmx_gather_q5_0", "llmx_matmul_q4_0",
                                                           "llmx_gather_q4_0", "llmx_matmul_q4_1",
                                                           "llmx_gather_q4_1", "llmx_matmul_q5_1", "llmx_gather_q5_1", "llmx_matmul_bf16", "llmx_gather_bf16",
                                                           "llmx_matmul_f16", "llmx_gather_f16",
                                                           "llmx_matmul_iq4_nl", "llmx_gather_iq4_nl", "llmx_matmul_mxfp4", "llmx_gather_mxfp4", "llmx_matmul_nvfp4", "llmx_gather_nvfp4", "llmx_matmul_q2_k", "llmx_gather_q2_k", "llmx_matmul_q3_k", "llmx_gather_q3_k", "llmx_matmul_iq4_xs", "llmx_gather_iq4_xs", "llmx_matmul_iq2_xxs", "llmx_gather_iq2_xxs", "llmx_matmul_iq2_xs", "llmx_gather_iq2_xs", "llmx_matmul_iq2_s", "llmx_gather_iq2_s", "llmx_matmul_iq3_xxs", "llmx_gather_iq3_xxs", "llmx_matmul_iq3_s", "llmx_gather_iq3_s", "llmx_matmul_iq1_s", "llmx_gather_iq1_s", "llmx_matmul_iq1_m", "llmx_gather_iq1_m", "llmx_matmul_tq1_0", "llmx_gather_tq1_0", "llmx_matmul_tq2_0", "llmx_gather_tq2_0", "llmx_matmul_q1_0", "llmx_gather_q1_0", "llmx_matmul_q2_0", "llmx_gather_q2_0", "llmx_matmul_f8_e4m3", "llmx_gather_f8_e4m3", "llmx_kv_write",
                                                           "llmx_attention_chunk", "llmx_attention_tile", "llmx_attention_tile256", "llmx_attention_tile_h", "llmx_attention_tile256_h", "llmx_attention_tile256_gfx906", "llmx_q4_k_tile8_gfx906", "llmx_q4_kt_tile8_gfx906", "llmx_q8_0_tile8_gfx906", "llmx_pack_q8_0_tile8", "llmx_attention_tile64", "llmx_attention_merge", "llmx_attention_vec", "llmx_attention_vec_merge",
                                                           "llmx_twin16", "llmx_twin8", "llmx_silu_mul_twin16_major", "llmx_silu_mul_twin8_major",
                                                           "llmx_rms_norm_16_twin16_major", "llmx_rms_norm_16_twin8_major", "llmx_rms_norm_32_twin16_major",
                                                           "llmx_rms_norm_32_twin8_major", "llmx_rms_norm_row64_twin16", "llmx_rms_norm_row64_twin8", "llmx_rms_norm_row64_twin16_major", "llmx_rms_norm_row64_twin8_major", "llmx_attention_vec_major", "llmx_attention_vec_merge_major",
                                                           "llmx_twin16_major", "llmx_twin8_major", "llmx_group_sum", "llmx_group_chain", "llmx_group_shares", "llmx_group_copies", "llmx_group_arm", "llmx_group_add_check", "llmx_group_push", "llmx_group_take", "llmx_group_sum_norm8", "llmx_group_sum_norm16", "llmx_sigmoid_mul", "llmx_gated_rms_norm", "llmx_norm_rope_streams", "llmx_causal_conv_silu", "llmx_gated_delta_rule", "llmx_gated_delta_rule_short", "llmx_group_rms_norm", "llmx_silu_scaled", "llmx_mix_streams", "llmx_inject_streams", "llmx_signed_sqrt_gate", "llmx_dilated_conv_silu_add", "llmx_kv_index_pool", "llmx_kv_index_scores", "llmx_kv_index_scores_tile", "llmx_kv_index_select", "llmx_kv_index_select_wide", "llmx_kv_index_select_coop", "llmx_kv_index_all", "llmx_sparse_attention_chunk", "llmx_sparse_attention_merge", "llmx_sparse_attention_vec", "llmx_sparse_attention_vec256", "llmx_sparse_attention_vec_merge", "llmx_sparse_attention_vec_merge256", "llmx_attention_vec256", "llmx_attention_vec256_major", "llmx_attention_vec_merge256", "llmx_attention_vec_merge256_major", "llmx_attention_gated256", "llmx_attention_gated_merge256", "llmx_attention_gated_shared256", "llmx_argmax_slices", "llmx_argmax_merge", "llmx_argmax_part", "llmx_argmax_pick", "llmx_moe_route", "llmx_moe_combine", "llmx_moe_combine4", "llmx_moe_combine4_shared", "llmx_expert_look", "llmx_moe_group", "llmx_routed_f32", "llmx_routed_q8_0", "llmx_routed_q4_k", "llmx_routed_q5_k", "llmx_routed_q6_k", "llmx_routed_q5_0", "llmx_routed_q4_0", "llmx_routed_q4_1", "llmx_routed_q5_1", "llmx_routed_bf16", "llmx_routed_f16", "llmx_routed_iq4_nl", "llmx_routed_mxfp4", "llmx_routed_nvfp4", "llmx_routed_q2_k", "llmx_routed_q3_k", "llmx_routed_iq4_xs", "llmx_routed_iq2_xxs", "llmx_routed_iq2_xs", "llmx_routed_iq2_s", "llmx_routed_iq3_xxs", "llmx_routed_iq3_s", "llmx_routed_iq1_s", "llmx_routed_iq1_m", "llmx_routed_tq1_0", "llmx_routed_tq2_0", "llmx_routed_q1_0", "llmx_routed_q2_0", "llmx_routed_f8_e4m3", "llmx_matmul_rows_f32", "llmx_matmul_rows_q8_0", "llmx_matmul_rows_q4_k", "llmx_matmul_rows_q5_k", "llmx_matmul_rows_q6_k", "llmx_matmul_rows_q5_0", "llmx_matmul_rows_q4_0", "llmx_matmul_rows_q4_1", "llmx_matmul_rows_q5_1", "llmx_matmul_rows_bf16", "llmx_matmul_rows_f16", "llmx_matmul_rows_iq4_nl", "llmx_matmul_rows_mxfp4", "llmx_matmul_rows_nvfp4", "llmx_matmul_rows_q2_k", "llmx_matmul_rows_q3_k", "llmx_matmul_rows_iq4_xs", "llmx_matmul_rows_iq2_xxs", "llmx_matmul_rows_iq2_xs", "llmx_matmul_rows_iq2_s", "llmx_matmul_rows_iq3_xxs", "llmx_matmul_rows_iq3_s", "llmx_matmul_rows_iq1_s", "llmx_matmul_rows_iq1_m", "llmx_matmul_rows_tq1_0", "llmx_matmul_rows_tq2_0", "llmx_matmul_rows_q1_0", "llmx_matmul_rows_q2_0", "llmx_matmul_rows_f8_e4m3", "llmx_matmul_rows_staged_f32", "llmx_matmul_rows_staged_bf16", "llmx_sparse_attention_vec_g4", "llmx_sparse_attention_vec256_g4", "llmx_sparse_attention_vec256_g4_phased", "llmx_sparse_attention_vec256_g8_phased", "llmx_sparse_attention_vec256_g2_phased", "llmx_sparse_attention_vec256_phased", "llmx_matmul_cols_few_f32", "llmx_matmul_cols_many_f32", "llmx_matmul_cols_few_bf16", "llmx_matmul_cols_many_bf16", "llmx_matmul_cols_few_f16", "llmx_matmul_cols_many_f16", "llmx_matmul_cols_few_f8_e4m3", "llmx_matmul_cols_many_f8_e4m3", "llmx_moe_step_route", "llmx_moe_step_route_f32_f16", "llmx_moe_step_route_f32_bf16", "llmx_moe_step_route_f16_f32", "llmx_moe_step_route_f16_f16", "llmx_moe_step_route_f16_bf16", "llmx_moe_step_route_bf16_f32", "llmx_moe_step_route_bf16_f16", "llmx_moe_step_route_bf16_bf16", "llmx_moe_step_route_j4", "llmx_moe_step_route_j4_bf16", "llmx_pack_bf16_exact", "llmx_moe_step_route_g", "llmx_moe_step_route_g_bf16", "llmx_hc_coeffs_collapse", "llmx_hc_expand", "llmx_model_format_qdq", "llmx_topk_rows", "llmx_compress_pool", "llmx_indexer_scores", "llmx_indexer_scores_tile", "llmx_indexer_scores_int", "llmx_raw_index_scores", "llmx_pool_write", "llmx_sparse_scores_few16", "llmx_sparse_values_few16", "llmx_sparse_scores_few8", "llmx_sparse_values_few8", "llmx_sparse_scores_few4", "llmx_sparse_values_few4", "llmx_sparse_scores_few2", "llmx_sparse_values_few2", "llmx_sparse_scores_few32", "llmx_sparse_values_few16x2", "llmx_sparse_scores_tile", "llmx_sparse_values_tile", "llmx_sparse_scores_tile32", "llmx_sparse_values_tile32", "llmx_sparse_scores_few16_terms", "llmx_sparse_values_few16_terms", "llmx_sparse_scores_few8_terms", "llmx_sparse_values_few8_terms", "llmx_sparse_scores_few4_terms", "llmx_sparse_values_few4_terms", "llmx_sparse_scores_few2_terms", "llmx_sparse_values_few2_terms", "llmx_sparse_scores_few32_terms", "llmx_sparse_values_few16x2_terms", "llmx_sparse_scores_tile_terms", "llmx_sparse_values_tile_terms", "llmx_sparse_scores_tile32_terms", "llmx_sparse_values_tile32_terms", "llmx_route_biased", "llmx_route_step_f32", "llmx_route_step_bf16", "llmx_norm_rope_form", "llmx_delta_step", "llmx_delta_step_split", "llmx_delta_step_row", "llmx_delta_step_row_occ2", "llmx_mix_rows", "llmx_layer_norm_rows", "llmx_gelu", "llmx_add_bias", "llmx_copy_rows", "llmx_softcap", "llmx_l2_clip", "llmx_l2_clip_lanes", "llmx_query_mix", "llmx_query_mix4", "llmx_query_mix_rows1", "llmx_query_mix_rows2", "llmx_query_mix_rows3", "llmx_query_mix_rows4", "llmx_query_mix_rows5", "llmx_query_mix_norm", "llmx_tanh_gate_mix", "llmx_tanh_norm_16", "llmx_tanh_norm_16_twin16", "llmx_tanh_norm_16_twin8", "llmx_normed_gate_mix", "llmx_normed_gate_mix_twin16", "llmx_normed_gate_mix_twin8", "llmx_matmul_group_f32", "llmx_matmul_normed_f32", "llmx_conv_ring", "llmx_conv_ring_parts", "llmx_conv_ring_sum", "llmx_conv_ring_mix4", "llmx_attention_rel_sink", "llmx_attention_rel_lanes_g3", "llmx_attention_rel_lanes_g4", "llmx_attention_rel_lanes_g3_wide", "llmx_attention_rel_lanes_g4_wide", "llmx_rel_sink_store", "llmx_attention_rel_tile", "llmx_attention_rel_tile_g3", "llmx_attention_terms_g1", "llmx_attention_terms_g3", "llmx_attention_terms256_g1", "llmx_attention_chunk_window", "llmx_attention_vec_window", "llmx_attention_vec256_window", "llmx_unit_rows", "llmx_sigmoid_gate_rows", "llmx_matmul_at_ids", "llmx_chain_pick", "llmx_tap_weighted_rows", "llmx_expert_mark", "llmx_expert_wave", "llmx_expert_pull", "llmx_expert_round", "llmx_sparse_attention_vec_merge_gated", "llmx_sparse_attention_vec_merge256_gated", "llmx_norm_rope_kv_aux", "llmx_matmul_group_bf16", "llmx_tanh_gate_add", "llmx_group_rms_norm_cached", "llmx_mix_streams_four", "llmx_inject_streams_four", "llmx_q8_0_rows16_1",

                                                           "llmx_q8_0_rows16_2", "llmx_q8_0_rows16_2_r4", "llmx_q8_0_rows16_4", "llmx_q8_0_rows16_4_r4",
                                                           "llmx_q8_0_rows16_8", "llmx_q8_0_rows16_8_r4", "llmx_q8_0_rows16_16", "llmx_q8_0_tile16", "llmx_q8_0_rows8_1",
                                                           "llmx_q8_0_rows8_2", "llmx_q8_0_rows8_2_r4", "llmx_q8_0_rows8_4", "llmx_q8_0_rows8_4_r4", "llmx_q8_0_rows8_8",
                                                           "llmx_q8_0_rows8_8_r4", "llmx_q8_0_rows8_16", "llmx_q8_0_tile8", "llmx_tile_reduce", "llmx_q8_0_half8_1", "llmx_q8_0_half8_1p", "llmx_q8_0_half8_1r2", "llmx_q8_0_half8_1s1", "llmx_q8_0_half8_1r2s1", "llmx_q8_0_half8_1r2s4", "llmx_q8_0_half8_1h2", "llmx_q8_0_half8_1h3", "llmx_q8_0_half8_1h4", "llmx_q8_0_half8_1h5", "llmx_q8_0_half8_1h6", "llmx_q8_0_half8_1h7", "llmx_q8_0_half8_1h8", "llmx_q8_0_half8_1h9", "llmx_q8_0_half8_1h2w", "llmx_q8_0_half8_1h3w", "llmx_q8_0_half8_1h4w", "llmx_q8_0_half8_1h5w", "llmx_q8_0_half8_1h6w", "llmx_q8_0_half8_1h7w", "llmx_q8_0_half8_1h8w", "llmx_q8_0_half8_1h9w", "llmx_q8_0_half8_1h2_pair", "llmx_q8_0_half8_1h3_pair", "llmx_q8_0_half8_1h4_pair", "llmx_q8_0_half8_1h5_pair", "llmx_q8_0_half8_1h6_pair", "llmx_q8_0_half8_1h7_pair", "llmx_q8_0_half8_1h8_pair", "llmx_q8_0_half8_1h9_pair", "llmx_q8_0_half8_1h2_list", "llmx_q8_0_half8_1h3_list", "llmx_q8_0_half8_1h4_list", "llmx_q8_0_half8_1h5_list", "llmx_q8_0_half8_1h6_list", "llmx_q8_0_half8_1h7_list", "llmx_q8_0_half8_1h8_list", "llmx_q8_0_half8_1h9_list",
                                                           "llmx_q8_0_half8_2", "llmx_q8_0_half8_2_r4", "llmx_q8_0_half8_4", "llmx_q8_0_half8_4_r4", "llmx_q8_0_half8_8",
"llmx_q8_0_half8_8_r4", "llmx_q8_0_half8_16", "llmx_q8_0_half8_16_r4", "llmx_q8_0_half8_16y", "llmx_q8_0_half8_16y_r4", "llmx_q8_0_half8_11", "llmx_q8_0_half8_12", "llmx_q8_0_half8_13", "llmx_q8_0_half8_14", "llmx_q8_0_half8_15", "llmx_q8_0_tile16_tall", "llmx_q8_0_tile8_tall", "llmx_q8_0_routed16", "llmx_q8_0_routed8", "llmx_q8_0_routed_half8", "llmx_q8_0_routed_half8s1", "llmx_q8_0_routed16_g2", "llmx_q8_0_routed16_g4", "llmx_q8_0_routed16_g8", "llmx_q8_0_routed8_g2", "llmx_q8_0_routed8_g4", "llmx_q8_0_routed8_g8", "llmx_q8_0_routed_half8_g2", "llmx_q8_0_routed_half8_g4", "llmx_q8_0_routed_half8_g8", "llmx_q8_0_routed_tile16", "llmx_q8_0_routed_tile8", "llmx_q8_0_routed_thin16", "llmx_q8_0_routed_mid16", "llmx_q8_0_routed_stream16", "llmx_mxfp4_routed_thin16",
                                                           "llmx_q4_k_rows16_1", "llmx_q4_k_rows16_2", "llmx_q4_k_rows16_4", "llmx_q4_k_rows16_8", "llmx_q4_k_rows16_16", "llmx_q4_k_rows8_1", "llmx_q4_k_rows8_2", "llmx_q4_k_rows8_4", "llmx_q4_k_rows8_8", "llmx_q4_k_rows8_16", "llmx_q4_k_tile16", "llmx_q4_k_tile8", "llmx_q4_k_routed16", "llmx_q4_k_routed8", "llmx_q4_k_routed16_g2", "llmx_q4_k_routed16_g4", "llmx_q4_k_routed16_g8", "llmx_q4_k_routed8_g2", "llmx_q4_k_routed8_g4", "llmx_q4_k_routed8_g8", "llmx_q4_k_routed_tile16", "llmx_q4_k_routed_tile8", "llmx_q4_k_routed_narrow16", "llmx_q4_k_routed_stream16_8", "llmx_q4_k_routed_stream8", "llmx_q4_k_routed_mid16", "llmx_q4_k_routed_mid8", "llmx_q5_k_rows16_1", "llmx_q5_k_rows16_2", "llmx_q5_k_rows16_4", "llmx_q5_k_rows16_8", "llmx_q5_k_rows16_16", "llmx_q5_k_rows8_1", "llmx_q5_k_rows8_2", "llmx_q5_k_rows8_4", "llmx_q5_k_rows8_8", "llmx_q5_k_rows8_16", "llmx_q5_k_tile16", "llmx_q5_k_tile8", "llmx_q5_k_routed16", "llmx_q5_k_routed8", "llmx_q5_k_routed16_g2", "llmx_q5_k_routed16_g4", "llmx_q5_k_routed16_g8", "llmx_q5_k_routed8_g2", "llmx_q5_k_routed8_g4", "llmx_q5_k_routed8_g8", "llmx_q5_k_routed_tile16", "llmx_q5_k_routed_tile8", "llmx_q5_k_routed_narrow16", "llmx_q5_k_routed_stream16_8", "llmx_q5_k_routed_stream8", "llmx_q5_k_routed_mid16", "llmx_q5_k_routed_mid8", "llmx_q6_k_rows16_1", "llmx_q6_k_rows16_2", "llmx_q6_k_rows16_4", "llmx_q6_k_rows16_8", "llmx_q6_k_rows16_16", "llmx_q6_k_rows8_1", "llmx_q6_k_rows8_2", "llmx_q6_k_rows8_4", "llmx_q6_k_rows8_8", "llmx_q6_k_rows8_16", "llmx_q6_k_tile16", "llmx_q6_k_tile8", "llmx_q6_k_routed16", "llmx_q6_k_routed8", "llmx_q6_k_routed16_g2", "llmx_q6_k_routed16_g4", "llmx_q6_k_routed16_g8", "llmx_q6_k_routed8_g2", "llmx_q6_k_routed8_g4", "llmx_q6_k_routed8_g8", "llmx_q6_k_routed_tile16", "llmx_q6_k_routed_tile8", "llmx_q6_k_routed_narrow16", "llmx_q6_k_routed_stream16_8", "llmx_q6_k_routed_stream8", "llmx_q6_k_routed_mid16", "llmx_q6_k_routed_mid8",
                                                           "llmx_q5_0_rows16_1", "llmx_q5_0_rows16_2", "llmx_q5_0_rows16_4", "llmx_q5_0_rows16_8", "llmx_q5_0_rows16_16", "llmx_q5_0_rows8_1", "llmx_q5_0_rows8_2", "llmx_q5_0_rows8_4", "llmx_q5_0_rows8_8", "llmx_q5_0_rows8_16", "llmx_q5_0_tile16", "llmx_q5_0_tile8", "llmx_q5_0_routed16", "llmx_q5_0_routed8", "llmx_q5_0_routed16_g2", "llmx_q5_0_routed16_g4", "llmx_q5_0_routed16_g8", "llmx_q5_0_routed8_g2", "llmx_q5_0_routed8_g4", "llmx_q5_0_routed8_g8", "llmx_q5_0_routed_tile16", "llmx_q5_0_routed_tile8", "llmx_q5_0_routed_narrow16", "llmx_q5_0_routed_stream16_8", "llmx_q5_0_routed_stream8", "llmx_q5_0_routed_mid16", "llmx_q5_0_routed_mid8", "llmx_q4_0_rows16_1", "llmx_q4_0_rows16_2", "llmx_q4_0_rows16_4", "llmx_q4_0_rows16_8", "llmx_q4_0_rows16_16", "llmx_q4_0_rows8_1", "llmx_q4_0_rows8_2", "llmx_q4_0_rows8_4", "llmx_q4_0_rows8_8", "llmx_q4_0_rows8_16", "llmx_q4_0_tile16", "llmx_q4_0_tile8", "llmx_q4_0_routed16", "llmx_q4_0_routed8", "llmx_q4_0_routed16_g2", "llmx_q4_0_routed16_g4", "llmx_q4_0_routed16_g8", "llmx_q4_0_routed8_g2", "llmx_q4_0_routed8_g4", "llmx_q4_0_routed8_g8", "llmx_q4_0_routed_tile16", "llmx_q4_0_routed_tile8", "llmx_q4_0_routed_narrow16", "llmx_q4_0_routed_stream16_8", "llmx_q4_0_routed_stream8", "llmx_q4_0_routed_mid16", "llmx_q4_0_routed_mid8", "llmx_q4_1_rows16_1", "llmx_q4_1_rows16_2", "llmx_q4_1_rows16_4", "llmx_q4_1_rows16_8", "llmx_q4_1_rows16_16", "llmx_q4_1_rows8_1", "llmx_q4_1_rows8_2", "llmx_q4_1_rows8_4", "llmx_q4_1_rows8_8", "llmx_q4_1_rows8_16", "llmx_q4_1_tile16", "llmx_q4_1_tile8", "llmx_q4_1_routed16", "llmx_q4_1_routed8", "llmx_q4_1_routed16_g2", "llmx_q4_1_routed16_g4", "llmx_q4_1_routed16_g8", "llmx_q4_1_routed8_g2", "llmx_q4_1_routed8_g4", "llmx_q4_1_routed8_g8", "llmx_q4_1_routed_tile16", "llmx_q4_1_routed_tile8", "llmx_q4_1_routed_narrow16", "llmx_q4_1_routed_stream16_8", "llmx_q4_1_routed_stream8", "llmx_q4_1_routed_mid16", "llmx_q4_1_routed_mid8", "llmx_q5_1_rows16_1", "llmx_q5_1_rows16_2", "llmx_q5_1_rows16_4", "llmx_q5_1_rows16_8", "llmx_q5_1_rows16_16", "llmx_q5_1_rows8_1", "llmx_q5_1_rows8_2", "llmx_q5_1_rows8_4", "llmx_q5_1_rows8_8", "llmx_q5_1_rows8_16", "llmx_q5_1_tile16", "llmx_q5_1_tile8", "llmx_q5_1_routed16", "llmx_q5_1_routed8", "llmx_q5_1_routed16_g2", "llmx_q5_1_routed16_g4", "llmx_q5_1_routed16_g8", "llmx_q5_1_routed8_g2", "llmx_q5_1_routed8_g4", "llmx_q5_1_routed8_g8", "llmx_q5_1_routed_tile16", "llmx_q5_1_routed_tile8", "llmx_q5_1_routed_narrow16", "llmx_q5_1_routed_stream16_8", "llmx_q5_1_routed_stream8", "llmx_q5_1_routed_mid16", "llmx_q5_1_routed_mid8",
                                                           "llmx_iq4_nl_rows16_1", "llmx_iq4_nl_rows16_2", "llmx_iq4_nl_rows16_4", "llmx_iq4_nl_rows16_8", "llmx_iq4_nl_rows16_16", "llmx_iq4_nl_rows8_1", "llmx_iq4_nl_rows8_2", "llmx_iq4_nl_rows8_4", "llmx_iq4_nl_rows8_8", "llmx_iq4_nl_rows8_16", "llmx_iq4_nl_tile16", "llmx_iq4_nl_tile8", "llmx_iq4_nl_routed16", "llmx_iq4_nl_routed8", "llmx_iq4_nl_routed16_g2", "llmx_iq4_nl_routed16_g4", "llmx_iq4_nl_routed16_g8", "llmx_iq4_nl_routed8_g2", "llmx_iq4_nl_routed8_g4", "llmx_iq4_nl_routed8_g8", "llmx_iq4_nl_routed_tile16", "llmx_iq4_nl_routed_tile8", "llmx_iq4_nl_routed_narrow16", "llmx_iq4_nl_routed_stream16_8", "llmx_iq4_nl_routed_stream8", "llmx_iq4_nl_routed_mid16", "llmx_iq4_nl_routed_mid8", "llmx_mxfp4_rows16_1", "llmx_mxfp4_rows16_2", "llmx_mxfp4_rows16_4", "llmx_mxfp4_rows16_8", "llmx_mxfp4_rows16_16", "llmx_mxfp4_rows8_1", "llmx_mxfp4_rows8_2", "llmx_mxfp4_rows8_4", "llmx_mxfp4_rows8_8", "llmx_mxfp4_rows8_16", "llmx_mxfp4_tile16", "llmx_mxfp4_tile8", "llmx_mxfp4_routed16", "llmx_mxfp4_routed8", "llmx_mxfp4_routed16_g2", "llmx_mxfp4_routed16_g4", "llmx_mxfp4_routed16_g8", "llmx_mxfp4_routed8_g2", "llmx_mxfp4_routed8_g4", "llmx_mxfp4_routed8_g8", "llmx_mxfp4_routed_tile16", "llmx_mxfp4_routed_tile8", "llmx_mxfp4_routed_narrow16", "llmx_mxfp4_routed_stream16_8", "llmx_mxfp4_routed_stream8", "llmx_mxfp4_routed_mid16", "llmx_mxfp4_routed_stream32_8", "llmx_mxfp4_quad_rows8_1", "llmx_mxfp4_quad_routed8", "llmx_q4_k_place8_1",
                                                           "llmx_q3_k_rows16_1", "llmx_q3_k_rows16_2", "llmx_q3_k_rows16_4", "llmx_q3_k_rows16_8", "llmx_q3_k_rows16_16", "llmx_q3_k_rows8_1", "llmx_q3_k_rows8_2", "llmx_q3_k_rows8_4", "llmx_q3_k_rows8_8", "llmx_q3_k_rows8_16", "llmx_q3_k_tile16", "llmx_q3_k_tile8", "llmx_q3_k_routed16", "llmx_q3_k_routed8", "llmx_q3_k_routed16_g2", "llmx_q3_k_routed16_g4", "llmx_q3_k_routed16_g8", "llmx_q3_k_routed8_g2", "llmx_q3_k_routed8_g4", "llmx_q3_k_routed8_g8", "llmx_q3_k_routed_tile16", "llmx_q3_k_routed_tile8", "llmx_q3_k_routed_narrow16", "llmx_q3_k_routed_stream16_8", "llmx_q3_k_routed_stream8", "llmx_q3_k_routed_mid16", "llmx_q3_k_routed_mid8",
                                                           "llmx_q2_k_rows16_1", "llmx_q2_k_rows16_2", "llmx_q2_k_rows16_4", "llmx_q2_k_rows16_8", "llmx_q2_k_rows16_16", "llmx_q2_k_rows8_1", "llmx_q2_k_rows8_2", "llmx_q2_k_rows8_4", "llmx_q2_k_rows8_8", "llmx_q2_k_rows8_16", "llmx_q2_k_tile16", "llmx_q2_k_tile8", "llmx_q2_k_routed16", "llmx_q2_k_routed8", "llmx_q2_k_routed16_g2", "llmx_q2_k_routed16_g4", "llmx_q2_k_routed16_g8", "llmx_q2_k_routed8_g2", "llmx_q2_k_routed8_g4", "llmx_q2_k_routed8_g8", "llmx_q2_k_routed_tile16", "llmx_q2_k_routed_tile8", "llmx_q2_k_routed_narrow16", "llmx_q2_k_routed_stream16_8", "llmx_q2_k_routed_stream8", "llmx_q2_k_routed_mid16", "llmx_q2_k_routed_mid8",
                                                           "llmx_iq4_xs_rows16_1", "llmx_iq4_xs_rows16_2", "llmx_iq4_xs_rows16_4", "llmx_iq4_xs_rows16_8", "llmx_iq4_xs_rows16_16", "llmx_iq4_xs_rows8_1", "llmx_iq4_xs_rows8_2", "llmx_iq4_xs_rows8_4", "llmx_iq4_xs_rows8_8", "llmx_iq4_xs_rows8_16", "llmx_iq4_xs_tile16", "llmx_iq4_xs_tile8", "llmx_iq4_xs_routed16", "llmx_iq4_xs_routed8", "llmx_iq4_xs_routed16_g2", "llmx_iq4_xs_routed16_g4", "llmx_iq4_xs_routed16_g8", "llmx_iq4_xs_routed8_g2", "llmx_iq4_xs_routed8_g4", "llmx_iq4_xs_routed8_g8", "llmx_iq4_xs_routed_tile16", "llmx_iq4_xs_routed_tile8", "llmx_iq4_xs_routed_narrow16", "llmx_iq4_xs_routed_stream16_8", "llmx_iq4_xs_routed_stream8", "llmx_iq4_xs_routed_mid16", "llmx_iq4_xs_routed_mid8",
                                                           "llmx_iq2_xxs_rows16_1", "llmx_iq2_xxs_rows16_2", "llmx_iq2_xxs_rows16_4", "llmx_iq2_xxs_rows16_8", "llmx_iq2_xxs_rows16_16", "llmx_iq2_xxs_rows8_1", "llmx_iq2_xxs_rows8_2", "llmx_iq2_xxs_rows8_4", "llmx_iq2_xxs_rows8_8", "llmx_iq2_xxs_rows8_16", "llmx_iq2_xxs_tile16", "llmx_iq2_xxs_tile8", "llmx_iq2_xxs_routed16", "llmx_iq2_xxs_routed8", "llmx_iq2_xxs_routed16_g2", "llmx_iq2_xxs_routed16_g4", "llmx_iq2_xxs_routed16_g8", "llmx_iq2_xxs_routed8_g2", "llmx_iq2_xxs_routed8_g4", "llmx_iq2_xxs_routed8_g8", "llmx_iq2_xxs_routed_tile16", "llmx_iq2_xxs_routed_tile8", "llmx_iq2_xxs_routed_narrow16", "llmx_iq2_xxs_routed_stream16_8", "llmx_iq2_xxs_routed_stream8", "llmx_iq2_xxs_routed_mid16", "llmx_iq2_xxs_routed_mid8",
                                                           "llmx_iq2_xs_rows16_1", "llmx_iq2_xs_rows16_2", "llmx_iq2_xs_rows16_4", "llmx_iq2_xs_rows16_8", "llmx_iq2_xs_rows16_16", "llmx_iq2_xs_rows8_1", "llmx_iq2_xs_rows8_2", "llmx_iq2_xs_rows8_4", "llmx_iq2_xs_rows8_8", "llmx_iq2_xs_rows8_16", "llmx_iq2_xs_tile16", "llmx_iq2_xs_tile8", "llmx_iq2_xs_routed16", "llmx_iq2_xs_routed8", "llmx_iq2_xs_routed16_g2", "llmx_iq2_xs_routed16_g4", "llmx_iq2_xs_routed16_g8", "llmx_iq2_xs_routed8_g2", "llmx_iq2_xs_routed8_g4", "llmx_iq2_xs_routed8_g8", "llmx_iq2_xs_routed_tile16", "llmx_iq2_xs_routed_tile8", "llmx_iq2_xs_routed_narrow16", "llmx_iq2_xs_routed_stream16_8", "llmx_iq2_xs_routed_stream8", "llmx_iq2_xs_routed_mid16", "llmx_iq2_xs_routed_mid8",
                                                           "llmx_iq3_s_rows16_1", "llmx_iq3_s_rows16_2", "llmx_iq3_s_rows16_4", "llmx_iq3_s_rows16_8", "llmx_iq3_s_rows16_16", "llmx_iq3_s_rows8_1", "llmx_iq3_s_rows8_2", "llmx_iq3_s_rows8_4", "llmx_iq3_s_rows8_8", "llmx_iq3_s_rows8_16", "llmx_iq3_s_tile16", "llmx_iq3_s_tile8", "llmx_iq3_s_routed16", "llmx_iq3_s_routed8", "llmx_iq3_s_routed16_g2", "llmx_iq3_s_routed16_g4", "llmx_iq3_s_routed16_g8", "llmx_iq3_s_routed8_g2", "llmx_iq3_s_routed8_g4", "llmx_iq3_s_routed8_g8", "llmx_iq3_s_routed_tile16", "llmx_iq3_s_routed_tile8", "llmx_iq3_s_routed_narrow16", "llmx_iq3_s_routed_stream16_8", "llmx_iq3_s_routed_stream8", "llmx_iq3_s_routed_mid16", "llmx_iq3_s_routed_mid8",
                                                           "llmx_iq2_s_rows16_1", "llmx_iq2_s_rows16_2", "llmx_iq2_s_rows16_4", "llmx_iq2_s_rows16_8", "llmx_iq2_s_rows16_16", "llmx_iq2_s_rows8_1", "llmx_iq2_s_rows8_2", "llmx_iq2_s_rows8_4", "llmx_iq2_s_rows8_8", "llmx_iq2_s_rows8_16", "llmx_iq2_s_tile16", "llmx_iq2_s_tile8", "llmx_iq2_s_routed16", "llmx_iq2_s_routed8", "llmx_iq2_s_routed16_g2", "llmx_iq2_s_routed16_g4", "llmx_iq2_s_routed16_g8", "llmx_iq2_s_routed8_g2", "llmx_iq2_s_routed8_g4", "llmx_iq2_s_routed8_g8", "llmx_iq2_s_routed_tile16", "llmx_iq2_s_routed_tile8", "llmx_iq2_s_routed_narrow16", "llmx_iq2_s_routed_stream16_8", "llmx_iq2_s_routed_stream8", "llmx_iq2_s_routed_mid16", "llmx_iq2_s_routed_mid8",
                                                           "llmx_iq3_xxs_rows16_1", "llmx_iq3_xxs_rows16_2", "llmx_iq3_xxs_rows16_4", "llmx_iq3_xxs_rows16_8", "llmx_iq3_xxs_rows16_16", "llmx_iq3_xxs_rows8_1", "llmx_iq3_xxs_rows8_2", "llmx_iq3_xxs_rows8_4", "llmx_iq3_xxs_rows8_8", "llmx_iq3_xxs_rows8_16", "llmx_iq3_xxs_tile16", "llmx_iq3_xxs_tile8", "llmx_iq3_xxs_routed16", "llmx_iq3_xxs_routed8", "llmx_iq3_xxs_routed16_g2", "llmx_iq3_xxs_routed16_g4", "llmx_iq3_xxs_routed16_g8", "llmx_iq3_xxs_routed8_g2", "llmx_iq3_xxs_routed8_g4", "llmx_iq3_xxs_routed8_g8", "llmx_iq3_xxs_routed_tile16", "llmx_iq3_xxs_routed_tile8", "llmx_iq3_xxs_routed_narrow16", "llmx_iq3_xxs_routed_stream16_8", "llmx_iq3_xxs_routed_stream8", "llmx_iq3_xxs_routed_mid16", "llmx_iq3_xxs_routed_mid8",
                                                           "llmx_iq1_s_rows16_1", "llmx_iq1_s_rows16_2", "llmx_iq1_s_rows16_4", "llmx_iq1_s_rows16_8", "llmx_iq1_s_rows16_16", "llmx_iq1_s_rows8_1", "llmx_iq1_s_rows8_2", "llmx_iq1_s_rows8_4", "llmx_iq1_s_rows8_8", "llmx_iq1_s_rows8_16", "llmx_iq1_s_tile16", "llmx_iq1_s_tile8", "llmx_iq1_s_routed16", "llmx_iq1_s_routed8", "llmx_iq1_s_routed16_g2", "llmx_iq1_s_routed16_g4", "llmx_iq1_s_routed16_g8", "llmx_iq1_s_routed8_g2", "llmx_iq1_s_routed8_g4", "llmx_iq1_s_routed8_g8", "llmx_iq1_s_routed_tile16", "llmx_iq1_s_routed_tile8", "llmx_iq1_s_routed_narrow16", "llmx_iq1_s_routed_stream16_8", "llmx_iq1_s_routed_stream8", "llmx_iq1_s_routed_mid16", "llmx_iq1_s_routed_mid8",
                                                           "llmx_iq1_m_rows16_1", "llmx_iq1_m_rows16_2", "llmx_iq1_m_rows16_4", "llmx_iq1_m_rows16_8", "llmx_iq1_m_rows16_16", "llmx_iq1_m_rows8_1", "llmx_iq1_m_rows8_2", "llmx_iq1_m_rows8_4", "llmx_iq1_m_rows8_8", "llmx_iq1_m_rows8_16", "llmx_iq1_m_tile16", "llmx_iq1_m_tile8", "llmx_iq1_m_routed16", "llmx_iq1_m_routed8", "llmx_iq1_m_routed16_g2", "llmx_iq1_m_routed16_g4", "llmx_iq1_m_routed16_g8", "llmx_iq1_m_routed8_g2", "llmx_iq1_m_routed8_g4", "llmx_iq1_m_routed8_g8", "llmx_iq1_m_routed_tile16", "llmx_iq1_m_routed_tile8", "llmx_iq1_m_routed_narrow16", "llmx_iq1_m_routed_stream16_8", "llmx_iq1_m_routed_stream8", "llmx_iq1_m_routed_mid16", "llmx_iq1_m_routed_mid8",
                                                           "llmx_q1_0_rows16_1", "llmx_q1_0_rows16_2", "llmx_q1_0_rows16_4", "llmx_q1_0_rows16_8", "llmx_q1_0_rows16_16", "llmx_q1_0_rows8_1", "llmx_q1_0_rows8_2", "llmx_q1_0_rows8_4", "llmx_q1_0_rows8_8", "llmx_q1_0_rows8_16", "llmx_q1_0_tile16", "llmx_q1_0_tile8", "llmx_q1_0_routed16", "llmx_q1_0_routed8", "llmx_q1_0_routed16_g2", "llmx_q1_0_routed16_g4", "llmx_q1_0_routed16_g8", "llmx_q1_0_routed8_g2", "llmx_q1_0_routed8_g4", "llmx_q1_0_routed8_g8", "llmx_q1_0_routed_tile16", "llmx_q1_0_routed_tile8", "llmx_q1_0_routed_narrow16", "llmx_q1_0_routed_stream16_8", "llmx_q1_0_routed_stream8", "llmx_q1_0_routed_mid16", "llmx_q1_0_routed_mid8",
                                                           "llmx_q2_0_rows16_1", "llmx_q2_0_rows16_2", "llmx_q2_0_rows16_4", "llmx_q2_0_rows16_8", "llmx_q2_0_rows16_16", "llmx_q2_0_rows8_1", "llmx_q2_0_rows8_2", "llmx_q2_0_rows8_4", "llmx_q2_0_rows8_8", "llmx_q2_0_rows8_16", "llmx_q2_0_tile16", "llmx_q2_0_tile8", "llmx_q2_0_routed16", "llmx_q2_0_routed8", "llmx_q2_0_routed16_g2", "llmx_q2_0_routed16_g4", "llmx_q2_0_routed16_g8", "llmx_q2_0_routed8_g2", "llmx_q2_0_routed8_g4", "llmx_q2_0_routed8_g8", "llmx_q2_0_routed_tile16", "llmx_q2_0_routed_tile8", "llmx_q2_0_routed_narrow16", "llmx_q2_0_routed_stream16_8", "llmx_q2_0_routed_stream8", "llmx_q2_0_routed_mid16", "llmx_q2_0_routed_mid8",
                                                           "llmx_nvfp4_rows16_1", "llmx_nvfp4_rows16_2", "llmx_nvfp4_rows16_4", "llmx_nvfp4_rows16_8", "llmx_nvfp4_rows16_16", "llmx_nvfp4_rows8_1", "llmx_nvfp4_rows8_2", "llmx_nvfp4_rows8_4", "llmx_nvfp4_rows8_8", "llmx_nvfp4_rows8_16", "llmx_nvfp4_tile16", "llmx_nvfp4_tile8", "llmx_nvfp4_routed16", "llmx_nvfp4_routed8", "llmx_nvfp4_routed16_g2", "llmx_nvfp4_routed16_g4", "llmx_nvfp4_routed16_g8", "llmx_nvfp4_routed8_g2", "llmx_nvfp4_routed8_g4", "llmx_nvfp4_routed8_g8", "llmx_nvfp4_routed_tile16", "llmx_nvfp4_routed_tile8", "llmx_nvfp4_routed_narrow16", "llmx_nvfp4_routed_stream16_8", "llmx_nvfp4_routed_stream8", "llmx_nvfp4_routed_mid16", "llmx_nvfp4_routed_mid8",
                                                           "llmx_q5_0_quarter_rows16_1", "llmx_q5_0_quarter_rows16_2", "llmx_q5_0_quarter_rows16_4", "llmx_q5_0_quarter_rows16_8", "llmx_q5_0_quarter_rows16_16", "llmx_q5_0_quarter_routed16", "llmx_q5_0_quarter_routed16_g2", "llmx_q5_0_quarter_routed16_g4", "llmx_q5_0_quarter_routed16_g8", "llmx_q4_0_quarter_rows16_1", "llmx_q4_0_quarter_rows16_2", "llmx_q4_0_quarter_rows16_4", "llmx_q4_0_quarter_rows16_8", "llmx_q4_0_quarter_rows16_16", "llmx_q4_0_quarter_routed16", "llmx_q4_0_quarter_routed16_g2", "llmx_q4_0_quarter_routed16_g4", "llmx_q4_0_quarter_routed16_g8", "llmx_q4_1_quarter_rows16_1", "llmx_q4_1_quarter_rows16_2", "llmx_q4_1_quarter_rows16_4", "llmx_q4_1_quarter_rows16_8", "llmx_q4_1_quarter_rows16_16", "llmx_q4_1_quarter_routed16", "llmx_q4_1_quarter_routed16_g2", "llmx_q4_1_quarter_routed16_g4", "llmx_q4_1_quarter_routed16_g8", "llmx_q5_1_quarter_rows16_1", "llmx_q5_1_quarter_rows16_2", "llmx_q5_1_quarter_rows16_4", "llmx_q5_1_quarter_rows16_8", "llmx_q5_1_quarter_rows16_16", "llmx_q5_1_quarter_routed16", "llmx_q5_1_quarter_routed16_g2", "llmx_q5_1_quarter_routed16_g4", "llmx_q5_1_quarter_routed16_g8", "llmx_hc_mix", "llmx_hc_mix8", "llmx_hc_mix_q4_k", "llmx_hc_mix8_q4_k", "llmx_hc_join_q4_k", "llmx_hc_entry", "llmx_hc_entry_rows", "llmx_hc_entry_row", "llmx_hc_mix_q8", "llmx_hc_join_q8", "llmx_hc_mix_q8c", "llmx_hc_wide_prep", "llmx_hc_wide_injg", "llmx_hc_wide_down", "llmx_hc_wide_up_mix", "llmx_moe_step_up_q4_k", "llmx_moe_step_up_q4_k_w", "llmx_moe_step_up_q5_k", "llmx_moe_step_up_q5_k_w", "llmx_moe_step_up_q6_k", "llmx_moe_step_up_q6_k_w", "llmx_moe_step_up_q4_0", "llmx_moe_step_up_q4_0_w", "llmx_moe_step_up_q4_1", "llmx_moe_step_up_q4_1_w", "llmx_moe_step_up_q5_0", "llmx_moe_step_up_q5_0_w", "llmx_moe_step_up_q5_1", "llmx_moe_step_up_q5_1_w", "llmx_moe_step_up_q8_0", "llmx_moe_step_up_q8_0_w", "llmx_moe_step_down_q8_0", "llmx_moe_step_down_q4_k", "llmx_moe_step_down_q5_k", "llmx_moe_step_down_q6_k", "llmx_moe_step_down_q4_0", "llmx_moe_step_down_q4_1", "llmx_moe_step_down_q5_0", "llmx_moe_step_down_q5_1", "llmx_moe_step_up_q4_k_c2", "llmx_moe_step_up_q4_k_c2_w", "llmx_moe_step_up_q5_k_c2", "llmx_moe_step_up_q5_k_c2_w", "llmx_moe_step_up_q6_k_c2", "llmx_moe_step_up_q6_k_c2_w", "llmx_moe_step_up_q4_0_c2", "llmx_moe_step_up_q4_0_c2_w", "llmx_moe_step_up_q4_1_c2", "llmx_moe_step_up_q4_1_c2_w", "llmx_moe_step_up_q5_0_c2", "llmx_moe_step_up_q5_0_c2_w", "llmx_moe_step_up_q5_1_c2", "llmx_moe_step_up_q5_1_c2_w", "llmx_moe_step_up_q4_k_c4", "llmx_moe_step_up_q4_k_c4_w", "llmx_moe_step_up_q5_k_c4", "llmx_moe_step_up_q5_k_c4_w", "llmx_moe_step_up_q6_k_c4", "llmx_moe_step_up_q6_k_c4_w", "llmx_moe_step_up_q4_0_c4", "llmx_moe_step_up_q4_0_c4_w", "llmx_moe_step_up_q4_1_c4", "llmx_moe_step_up_q4_1_c4_w", "llmx_moe_step_up_q5_0_c4", "llmx_moe_step_up_q5_0_c4_w", "llmx_moe_step_up_q5_1_c4", "llmx_moe_step_up_q5_1_c4_w", "llmx_moe_step_down_q4_k_c2", "llmx_moe_step_down_q5_k_c2", "llmx_moe_step_down_q6_k_c2", "llmx_moe_step_down_q4_0_c2", "llmx_moe_step_down_q4_1_c2", "llmx_moe_step_down_q5_0_c2", "llmx_moe_step_down_q5_1_c2", "llmx_moe_step_down_q4_k_c4", "llmx_moe_step_down_q5_k_c4", "llmx_moe_step_down_q6_k_c4", "llmx_moe_step_down_q4_0_c4", "llmx_moe_step_down_q4_1_c4", "llmx_moe_step_down_q5_0_c4", "llmx_moe_step_down_q5_1_c4", "llmx_moe_step_up_q4_k16", "llmx_moe_step_up_q4_k16_w", "llmx_moe_step_up_q5_k16", "llmx_moe_step_up_q5_k16_w", "llmx_moe_step_up_q6_k16", "llmx_moe_step_up_q6_k16_w", "llmx_moe_step_down_q4_k16", "llmx_moe_step_down_q5_k16", "llmx_moe_step_down_q6_k16", "llmx_moe_step_up_q4_k16_c2", "llmx_moe_step_up_q4_k16_c2_w", "llmx_moe_step_up_q5_k16_c2", "llmx_moe_step_up_q5_k16_c2_w", "llmx_moe_step_up_q6_k16_c2", "llmx_moe_step_up_q6_k16_c2_w", "llmx_moe_step_up_q4_k16_c4", "llmx_moe_step_up_q4_k16_c4_w", "llmx_moe_step_up_q5_k16_c4", "llmx_moe_step_up_q5_k16_c4_w", "llmx_moe_step_up_q6_k16_c4", "llmx_moe_step_up_q6_k16_c4_w", "llmx_moe_step_down_q4_k16_c2", "llmx_moe_step_down_q5_k16_c2", "llmx_moe_step_down_q6_k16_c2", "llmx_moe_step_down_q4_k16_c4", "llmx_moe_step_down_q5_k16_c4", "llmx_moe_step_down_q6_k16_c4", "llmx_f16_tile", "llmx_f8_e4m3_tile", "llmx_f32_tile", "llmx_q4_k_tile8_tall", "llmx_q5_k_tile8_tall", "llmx_q6_k_tile8_tall", "llmx_q4_k_tile8_square", "llmx_q5_k_tile8_square", "llmx_q6_k_tile8_square", "llmx_q8_0_rows16_1_walk3", "llmx_q8_0_rows16_1_walk5", "llmx_q8_0_routed16_walk3", "llmx_q8_0_routed16_walk5", "llmx_q8_0_routed16_walk3_add", "llmx_q8_0_routed16_walk5_add", "llmx_q8_0_rows16_1_pair", "llmx_q8_0_rows16_1_walk3_pair", "llmx_q8_0_rows16_1_walk5_pair", "llmx_q8_0_rows16_1_conv", "llmx_q8_0_rows8_1_conv", "llmx_q8_0_routed16_walk3_add_conv", "llmx_q8_0_routed16_walk5_add_conv", "llmx_q8_0_rows16_1_walk2", "llmx_q8_0_routed16_walk2", "llmx_q8_0_routed16_walk2_add", "llmx_q8_0_rows16_1_walk2_pair", "llmx_q8_0_routed16_walk2_add_conv", "llmx_q8_0_routed16_walk3_glu", "llmx_q8_0_routed16_walk5_glu", "llmx_f32_tile_mix", "llmx_bf16_tile", "llmx_bf16_tile_bf16", "llmx_bf16_tile_wide", "llmx_bf16_cols1", "llmx_bf16_cols1_half", "llmx_bf16_cols2", "llmx_bf16_cols4", "llmx_bf16_cols2_wide", "llmx_bf16_cols4_wide", "llmx_twin_bf16", "llmx_q8_0_routed_half8_walk_add", "llmx_q8_0_routed_half8_walk_add_conv", "llmx_q8_0_routed_half8_walk3_glu", "llmx_q8_0_rows16_1_walk1", "llmx_q8_0_rows16_1_single", "llmx_moe_step_down1_q4_k", "llmx_moe_step_down1_q6_k", "llmx_moe_step_down_q8_0_p16", "llmx_moe_step_up_q8_0_n", "llmx_moe_step_up_q8_0_g", "llmx_moe_step_up_q8_0_g2", "llmx_moe_step_down_q8_0_g", "llmx_q4_k_tile8_rows", "llmx_q4_k_tile8_pack", "llmx_q4_kt_tile8", "llmx_q4_k_tile16_mat", "llmx_q4_k_routed_tile16_mat", "llmx_q4_kt_rows8_2", "llmx_q4_kt_rows8_4", "llmx_q4_kt_rows8_8", "llmx_q4_kt_rows8_16", "llmx_q4_kt_rows8_1", "llmx_q8_0_routed16_short", "llmx_q8_0_routed16_short_g2", "llmx_q8_0_routed16_short_g4", "llmx_q8_0_routed16_short_g8", "llmx_q8_0_routed16_pair", "llmx_q8_0_rows16_16_r4"};
    // A type's twin kernels by form and columns, with its routed builds' break-evens and tile extents (docs/src/backends-gpu.md, weight types).
    // kKernels marks a build the type lacks.
    struct TwinKernels {
        Kernel two[3][5];
        size_t two_rows[3][5];
        Kernel four[3][5];
        Kernel tile[2], tall[2];
        Kernel routed[3];
        Kernel grouped[3][3];
        Kernel routed_tile[2], routed_narrow[2], routed_mid[2];
        Kernel routed_thin;     // the 16-bit twin's thin build (kernels/int16.gpu): MXFP4's groups of up to kThinRows entries (k_thin), Q8_0's of up to kNarrowRows (q8_0_thin)
        Kernel routed_stream;   // the 8-bit twin's routed stream, groups of up to kStreamRows entries, Q8_0's up to kNarrowRows (kernels/int16.gpu, routed_stream)
        float group_from[2];
        size_t tile_from[2][2];
        size_t block_values;   // a weight block's values
        unsigned row_lanes;    // the row kernel's lane units a weight block (kernels/int16.gpu, KRaw's Lane), 0 where a wave takes a row
        unsigned row_chains;   // the lane units a lane holds, each in an accumulator of its own: 2 for MXFP4 (kernels/int16.gpu, MXFP4Lane), else 1
        bool k45;              // Q4_K or Q5_K, whose rows take at most the profile's k45_row_lanes
        const TwinKernels* quarter;   // the quarter form's row, routed and grouped builds (kernels/int16.gpu, QuarterLane), which row_form may take instead
        bool tile_sums;   // whether the prompt tiles read the twin's half sums: every type's but Q8_0's, whose tile has no min or offset term
        // Which of the 8-bit twin's routed_narrow and routed_mid are streams at 16 and 32 rows, a wave a block (kernels/int16.gpu, routed_stream), rather than tiles.
        enum class Ranges : uint8_t { tiles, narrow, both } ranges = Ranges::tiles;
        bool stream_narrow = false;   // whether the 8-bit stream also takes the groups of routed_narrow[1], one launch for both (kernels/int16.gpu, LLMX_STREAM)
        Kernel square = kKernels;   // the 8-bit tall build at 128 rows a block, which a call of more than kTileRows rows takes (kernels/int16.gpu, LLMX_KSQUARE8)
        Kernel step_up = kKernels, step_down = kKernels;   // the fused moe_step's gate+up, its wide build the next kernel, and its down (kernels/int16.gpu, LLMX_STEP_UP_CN and LLMX_STEP_DOWN_CN, and step_build)
        Kernel step_up16 = kKernels, step_down16 = kKernels;   // the same at the f16 class, on the int16 twin (kernels/int16.gpu, the q4_k16 builds)
        // Whether routed products of entries over n_expert take the grouped builds, whose break-even is group_from.
        constexpr bool groups(size_t entries, size_t n_expert, bool int8) const { return entries && double(entries) >= double(group_from[int8]) * double(n_expert); }
    };
    // Whether a row of n values takes lane_row: one chain a lane unit, on a cluster at most the chains a lane of 16 holds at the widest row max (step_chains).
    bool step_lanes(const TwinKernels& tk, size_t n, size_t max) const {
        const size_t units = max / tk.block_values * tk.row_lanes, chains = units > 32 ? 4 : units > 16 ? 2 : 1;
        return tk.row_lanes && tk.row_chains == 1 && n % tk.block_values == 0 && row_cluster(tk, n) <= 16 * chains;
    }
    // The chain count's build a lane_row row of n values takes, 0, 1 or 2 for one, two or four chains a lane: its routed cluster over 16 lanes (kernels/int16.gpu, LLMX_STEP).
    unsigned step_chains(const TwinKernels& tk, size_t n) const {
        const unsigned cl = tk.row_lanes ? row_cluster(tk, n) : 0;
        return cl > 32 ? 2 : cl > 16 ? 1 : 0;
    }
    // The fused step route's build for a router of type rt and a row gate of type gt, both with a route decoder (fused_step): three builds a router type, one a row gate type.
    static Kernel step_route_kernel(uint32_t rt, uint32_t gt) {
        static_assert(kMoeStepRouteBF16BF16 - kMoeStepRoute == 8, "kernels/f32.gpu has a route build for each pair of the three decoders");
        return static_cast<Kernel>(kMoeStepRoute + 3 * type_kernels(rt)->step_route + type_kernels(gt)->step_route);
    }
    // A one-chain build's build of chain count c: the _c2 and _c4 builds follow the one-chain builds of the lane_row types in their order.
    static Kernel step_build(Kernel k, unsigned c) {
        static_assert(kMoeStepUpQ51WC2 - kMoeStepUpQ4KC2 == kMoeStepUpQ51W - kMoeStepUpQ4K && kMoeStepUpQ51WC4 - kMoeStepUpQ4KC4 == kMoeStepUpQ51W - kMoeStepUpQ4K);
        static_assert(kMoeStepDownQ51C2 - kMoeStepDownQ4KC2 == kMoeStepDownQ51 - kMoeStepDownQ4K && kMoeStepDownQ51C4 - kMoeStepDownQ4KC4 == kMoeStepDownQ51 - kMoeStepDownQ4K);
        static_assert(kMoeStepUpQ6K16WC2 - kMoeStepUpQ4K16C2 == kMoeStepUpQ6K16W - kMoeStepUpQ4K16 && kMoeStepUpQ6K16WC4 - kMoeStepUpQ4K16C4 == kMoeStepUpQ6K16W - kMoeStepUpQ4K16);
        static_assert(kMoeStepDownQ6K16C2 - kMoeStepDownQ4K16C2 == kMoeStepDownQ6K16 - kMoeStepDownQ4K16 && kMoeStepDownQ6K16C4 - kMoeStepDownQ4K16C4 == kMoeStepDownQ6K16 - kMoeStepDownQ4K16);
        if (c == 0) return k;
        // The f16 class's builds (step_up16, step_down16) follow the int8 class's in the same order.
        if (k >= kMoeStepUpQ4K16 && k < kMoeStepDownQ4K16) return static_cast<Kernel>((c == 1 ? kMoeStepUpQ4K16C2 : kMoeStepUpQ4K16C4) + (k - kMoeStepUpQ4K16));
        if (k >= kMoeStepDownQ4K16) return static_cast<Kernel>((c == 1 ? kMoeStepDownQ4K16C2 : kMoeStepDownQ4K16C4) + (k - kMoeStepDownQ4K16));
        if (k < kMoeStepDownQ8) return static_cast<Kernel>((c == 1 ? kMoeStepUpQ4KC2 : kMoeStepUpQ4KC4) + (k - kMoeStepUpQ4K));
        return static_cast<Kernel>((c == 1 ? kMoeStepDownQ4KC2 : kMoeStepDownQ4KC4) + (k - kMoeStepDownQ4K));
    }
    static constexpr auto with_step = [](TwinKernels t, Kernel up, Kernel down) { t.step_up = up, t.step_down = down; return t; };
    static constexpr auto with_step16 = [](TwinKernels t, Kernel up, Kernel down) { t.step_up16 = up, t.step_down16 = down; return t; };
    static constexpr TwinKernels kQ8Twins = with_step(TwinKernels{{{kRows16x1, kRows16x2, kRows16x4, kRows16x8, kRows16x16},
                                          {kRows8x1, kRows8x2, kRows8x4, kRows8x8, kRows8x16},
                                          {kHalf8x1, kHalf8x2, kHalf8x4, kHalf8x8, kHalf8x16}},
                                         {{2, 2, 2, 2, 2}, {2, 2, 2, 2, 4}, {1, 2, 2, 2, 2}},
                                         {{kKernels, kRows16x2r4, kRows16x4r4, kRows16x8r4, kRows16x16r4},
                                          {kKernels, kRows8x2r4, kRows8x4r4, kRows8x8r4, kKernels},
                                          {kKernels, kHalf8x2r4, kHalf8x4r4, kHalf8x8r4, kHalf8x16r4}},
                                         {kTile16, kTile8},
                                         {kTile16Tall, kTile8Tall},
                                         {kRouted16, kRouted8, kRoutedHalf8},
                                         {{kGrouped16x2, kGrouped16x4, kGrouped16x8}, {kGrouped8x2, kGrouped8x4, kGrouped8x8}, {kGroupedHalf8x2, kGroupedHalf8x4, kGroupedHalf8x8}},
                                         {kRoutedTile16, kRoutedTile8},
                                         {kKernels, kKernels},
                                         {kRoutedMid16, kKernels},
                                         kRoutedThin16,
                                         kRoutedStream16,
                                         {1.25f, 0.0f},
                                         {{32, 32}, {32, 32}},
                                         32,
                                         0,
                                         1,
                                         false,
                                         nullptr,
                                         false}, kMoeStepUpQ8, kMoeStepDownQ8);
    // A K-type's twins from its first kernel, its set in LLMX_KTYPE's order (kernels/int16.gpu), which the static_assert below holds.
    static constexpr auto k_twins = [](Kernel first, float group_from16, float group_from8, size_t up_from16, size_t up_from8, size_t down_from16, size_t down_from8, size_t block_values, unsigned row_lanes, bool k45) {
        const auto k = [first](int i) { return static_cast<Kernel>(first + i); };
        return TwinKernels{{{k(0), k(1), k(2), k(3), k(4)}, {k(5), k(6), k(7), k(8), k(9)}, {k(5), k(6), k(7), k(8), k(9)}},
                {{2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}},
                {{kKernels, kKernels, kKernels, kKernels, kKernels}, {kKernels, kKernels, kKernels, kKernels, kKernels}, {kKernels, kKernels, kKernels, kKernels, kKernels}},
                {k(10), k(11)},
                {kKernels, kKernels},
                {k(12), k(13), k(13)},
                {{k(14), k(15), k(16)}, {k(17), k(18), k(19)}, {k(17), k(18), k(19)}},
                {k(20), k(21)},
                {k(22), k(23)},
                {k(25), k(26)},
                kKernels,
                k(24),
                {group_from16, group_from8},
                {{up_from16, up_from8}, {down_from16, down_from8}},
                block_values,
                row_lanes,
                1,
                k45,
                nullptr,
                true,
                TwinKernels::Ranges::narrow};
    };
    // The quarter form of a 32-value type from its first quarter build, in LLMX_KQUARTER's order (kernels/int16.gpu): four lanes a block in the F16 class alone, its tiles the type's own.
    // row_form never takes it in the int8 classes, so those keep the base's builds.
    static constexpr auto quarter_twins = [](const TwinKernels& base, Kernel first, float group_from16) {
        const auto k = [first](int i) { return static_cast<Kernel>(first + i); };
        TwinKernels q = base;
        for (int b = 0; b < 5; ++b) q.two[0][b] = k(b);
        q.routed[0] = k(5);
        for (int b = 0; b < 3; ++b) q.grouped[0][b] = k(6 + b);
        q.group_from[0] = group_from16;
        q.row_lanes = 4;
        q.quarter = nullptr;
        return q;
    };
    // The tall 8-bit builds of the K-quants at 64 and 128 rows, the tensor-core tile that only the CUDA module has (kernels/int16.gpu, k_mma at 128 outputs).
    static constexpr auto with_tall8 = [](TwinKernels t, Kernel k, Kernel square) { t.tall[1] = k, t.square = square; return t; };
    static constexpr auto with_stream_narrow = [](TwinKernels t) { t.stream_narrow = true; return t; };
    static constexpr TwinKernels kQ4KTwins = with_stream_narrow(with_step16(with_step(with_tall8(k_twins(kRowsQ4K16x1, 2.5f, 1.25f, 128, 32, 32, 32, 256, 8, true), kTallQ4K8, kSquareQ4K8), kMoeStepUpQ4K, kMoeStepDownQ4K), kMoeStepUpQ4K16, kMoeStepDownQ4K16)),
                                 kQ5KTwins = with_step16(with_step(with_tall8(k_twins(kRowsQ5K16x1, 2.5f, 1.25f, 128, 32, 32, 32, 256, 8, true), kTallQ5K8, kSquareQ5K8), kMoeStepUpQ5K, kMoeStepDownQ5K), kMoeStepUpQ5K16, kMoeStepDownQ5K16),
                                 kQ6KTwins = with_stream_narrow(with_step16(with_step(with_tall8(k_twins(kRowsQ6K16x1, 1.25f, 1.25f, 128, 32, 32, 32, 256, 16, false), kTallQ6K8, kSquareQ6K8), kMoeStepUpQ6K, kMoeStepDownQ6K), kMoeStepUpQ6K16, kMoeStepDownQ6K16));
    static constexpr TwinKernels kQ50Base = k_twins(kRowsQ5016x1, 1.25f, 1.25f, 128, 32, 32, 32, 32, 1, false), kQ51Base = k_twins(kRowsQ5116x1, 5.0f, 1.25f, 128, 32, 32, 32, 32, 1, false), kIQ4NLTwins = k_twins(kRowsIQ4NL16x1, 0.3125f, 0.3125f, 32, 32, 32, 32, 32, 4, false), kMXFP4Base = k_twins(kRowsMXFP416x1, 0.3125f, 0.3125f, 32, 32, 32, 32, 32, 4, false);
    static constexpr TwinKernels kQ3KTwins = k_twins(kRowsQ3K16x1, 1.25f, 1.25f, 128, 32, 32, 32, 256, 16, false), kQ2KTwins = k_twins(kRowsQ2K16x1, 1.25f, 1.25f, 128, 32, 32, 32, 256, 16, false), kIQ4XSTwins = k_twins(kRowsIQ4XS16x1, 0.3125f, 0.3125f, 32, 32, 32, 32, 256, 32, false);
    static constexpr TwinKernels kIQ2XXSTwins = k_twins(kRowsIQ2XXS16x1, 0.3125f, 0.3125f, 32, 32, 32, 32, 256, 32, false), kIQ2XSTwins = k_twins(kRowsIQ2XS16x1, 0.3125f, 0.3125f, 32, 32, 32, 32, 256, 32, false), kIQ3STwins = k_twins(kRowsIQ3S16x1, 0.3125f, 0.3125f, 32, 32, 32, 32, 256, 32, false);
    static constexpr TwinKernels kIQ2STwins = k_twins(kRowsIQ2S16x1, 0.3125f, 0.3125f, 32, 32, 32, 32, 256, 32, false), kIQ3XXSTwins = k_twins(kRowsIQ3XXS16x1, 0.3125f, 0.3125f, 32, 32, 32, 32, 256, 32, false);
    static_assert(kIQ2STwins.routed_mid[1] == kRoutedMidIQ2S8 && kIQ3XXSTwins.routed_mid[1] == kRoutedMidIQ3XXS8 && kIQ3XXSTwins.routed_narrow[1] == kRoutedStream16IQ3XXS8, "IQ2_S's and IQ3_XXS's kernels follow LLMX_KTYPE's order");
    static constexpr TwinKernels kIQ1STwins = k_twins(kRowsIQ1S16x1, 0.3125f, 0.3125f, 32, 32, 32, 32, 256, 32, false), kIQ1MTwins = k_twins(kRowsIQ1M16x1, 0.3125f, 0.3125f, 32, 32, 32, 32, 256, 32, false);
    static_assert(kIQ1STwins.routed_mid[1] == kRoutedMidIQ1S8 && kIQ1MTwins.routed_mid[1] == kRoutedMidIQ1M8 && kIQ1MTwins.routed_narrow[1] == kRoutedStream16IQ1M8, "IQ1_S's and IQ1_M's kernels follow LLMX_KTYPE's order");
    static constexpr TwinKernels kQ10Twins = k_twins(kRowsQ1016x1, 0.3125f, 0.3125f, 32, 32, 32, 32, 128, 16, false), kQ20Twins = k_twins(kRowsQ2016x1, 0.3125f, 0.3125f, 32, 32, 32, 32, 64, 8, false);
    static_assert(kQ10Twins.routed_mid[1] == kRoutedMidQ108 && kQ20Twins.routed_mid[1] == kRoutedMidQ208 && kQ20Twins.routed_narrow[1] == kRoutedStream16Q208, "Q1_0's and Q2_0's kernels follow LLMX_KTYPE's order");
    static constexpr TwinKernels kNVFP4Twins = k_twins(kRowsNVFP416x1, 0.3125f, 0.3125f, 32, 32, 32, 32, 64, 8, false);
    static_assert(kNVFP4Twins.routed_mid[1] == kRoutedMidNVFP48 && kNVFP4Twins.routed_narrow[1] == kRoutedStream16NVFP48, "NVFP4's kernels follow LLMX_KTYPE's order");
    static_assert(kIQ2XXSTwins.routed_mid[1] == kRoutedMidIQ2XXS8 && kIQ2XSTwins.routed_mid[1] == kRoutedMidIQ2XS8 && kIQ3STwins.routed_mid[1] == kRoutedMidIQ3S8 && kIQ3STwins.routed_narrow[1] == kRoutedStream16IQ3S8, "IQ2_XXS's, IQ2_XS's and IQ3_S's kernels follow LLMX_KTYPE's order");
    static_assert(kQ3KTwins.routed_mid[1] == kRoutedMidQ3K8 && kQ2KTwins.routed_mid[1] == kRoutedMidQ2K8 && kIQ4XSTwins.routed_mid[1] == kRoutedMidIQ4XS8 && kIQ4XSTwins.routed_narrow[1] == kRoutedStream16IQ4XS8, "Q3_K's, Q2_K's and IQ4_XS's kernels follow LLMX_KTYPE's order");
    static constexpr TwinKernels kQ40Base = k_twins(kRowsQ4016x1, 5.0f, 5.0f, 128, 32, 128, 32, 32, 1, false), kQ41Base = k_twins(kRowsQ4116x1, 5.0f, 5.0f, 128, 32, 128, 32, 32, 1, false);
    static constexpr TwinKernels kQ40Quarter = quarter_twins(kQ40Base, kQuarterQ4016x1, 5.0f), kQ41Quarter = quarter_twins(kQ41Base, kQuarterQ4116x1, 2.5f);
    static constexpr TwinKernels kQ50Quarter = quarter_twins(kQ50Base, kQuarterQ5016x1, 1.25f), kQ51Quarter = quarter_twins(kQ51Base, kQuarterQ5116x1, 1.25f);
    static constexpr auto with_quarter = [](TwinKernels t, const TwinKernels* q) { t.quarter = q; return t; };
    static constexpr TwinKernels kQ50Twins = with_step(with_quarter(kQ50Base, &kQ50Quarter), kMoeStepUpQ50, kMoeStepDownQ50), kQ51Twins = with_step(with_quarter(kQ51Base, &kQ51Quarter), kMoeStepUpQ51, kMoeStepDownQ51);
    static constexpr TwinKernels kQ40Twins = with_step(with_quarter(kQ40Base, &kQ40Quarter), kMoeStepUpQ40, kMoeStepDownQ40), kQ41Twins = with_step(with_quarter(kQ41Base, &kQ41Quarter), kMoeStepUpQ41, kMoeStepDownQ41);
    // MXFP4 alone has the thin build, which the narrow tile beat on Q4_K (docs/STATUS.md, DeepSeek-V4.1 ROCm kernels).
    static constexpr TwinKernels kMXFP4Twins = [] { TwinKernels t = kMXFP4Base; t.routed_thin = kRoutedThinMXFP416; t.row_chains = 2; t.ranges = TwinKernels::Ranges::both; return t; }();
    static_assert(kQ6KTwins.tile[1] == kTileQ6K8 && kIQ4NLTwins.routed[1] == kRoutedIQ4NL8 && kIQ4NLTwins.grouped[1][2] == kGroupedIQ4NL8x8 && kIQ4NLTwins.routed_tile[1] == kRoutedTileIQ4NL8 && kIQ4NLTwins.routed_narrow[1] == kRoutedStream16IQ4NL8 && kIQ4NLTwins.routed_mid[1] == kRoutedMidIQ4NL8 && kQ4KTwins.routed_narrow[1] == kRoutedStream16Q4K8 && kQ4KTwins.routed_mid[1] == kRoutedMidQ4K8 && kQ5KTwins.routed_narrow[1] == kRoutedStream16Q5K8 && kQ5KTwins.routed_mid[1] == kRoutedMidQ5K8 && kQ6KTwins.routed_narrow[1] == kRoutedStream16Q6K8 && kQ6KTwins.routed_mid[1] == kRoutedMidQ6K8 && kIQ4NLTwins.routed_stream == kRoutedStreamIQ4NL8 && kMXFP4Twins.routed_stream == kRoutedStreamMXFP48 && kMXFP4Twins.routed_narrow[1] == kRoutedStream16MXFP48 && kMXFP4Twins.routed_mid[1] == kRoutedStream32MXFP48, "a K-type's kernels follow LLMX_KTYPE's order");
    static_assert(kQ41Quarter.two[0][4] == kQuarterQ4116x16 && kQ40Quarter.grouped[0][2] == kQuarterGroupedQ4016x8 && kQ41Twins.tile[1] == kTileQ418 && kQ40Twins.routed_mid[1] == kRoutedMidQ408 && kQ40Twins.routed_narrow[1] == kRoutedStream16Q408 && kQ41Twins.routed_narrow[1] == kRoutedStream16Q418 && kQ41Twins.routed_mid[1] == kRoutedMidQ418 && kQ50Twins.routed_narrow[1] == kRoutedStream16Q508 && kQ50Twins.routed_mid[1] == kRoutedMidQ508 && kQ51Twins.routed_narrow[1] == kRoutedStream16Q518 && kQ51Twins.routed_mid[1] == kRoutedMidQ518, "Q4_0's and Q4_1's kernels follow LLMX_KTYPE's and LLMX_KQUARTER's order");
    static_assert(kQ51Quarter.two[0][4] == kQuarterQ5116x16 && kQ51Quarter.routed[0] == kQuarterRoutedQ5116 && kQ51Quarter.grouped[0][2] == kQuarterGroupedQ5116x8 && kQ51Quarter.two[1][4] == kQ51Base.two[1][4] && kQ51Quarter.tile[1] == kTileQ518, "a quarter form's kernels follow LLMX_KQUARTER's order");
    // Each weight type's kernels, one row a type for every caller (docs/ROCM.md, Owners and boundaries): its exact product, the same over several rows, its embedding, its routed exact product and its twin kernels.
    // A type without twins takes its exact product in every class.
    enum class Scaled : uint8_t { no, factor, grid };
    struct TypeKernels {
        uint32_t type;
        const char* name;
        Kernel exact, rows, embed, routed;
        const TwinKernels* twin;
        Kernel cols;   // the column builds of the exact product, the few-row build and the many-row build after it (exact_columns); kKernels where the type has none
        Kernel half = kKernels;   // the F16 class's prompt tile, which reads the activations rounded to binary16 (half_product); kKernels where the type has none
        Scaled scaled = Scaled::no;   // the scales the exact family takes after its other arguments (kernels/f32.gpu): NVFP4's factors, F8_E4M3's grid and row shift
        size_t outputs = 1;   // the outputs a wave takes in the one-row and routed exact products (kernels/f32.gpu): F8_E4M3's f8_wave takes four
        Kernel wide = kKernels;   // the prompt tile on F32 inputs and sums outside the F32 class, split by the run's extent (half_product); kKernels where the type has none
        Kernel brain = kKernels;   // the BF16 class's prompt tile, which reads the activations rounded to BF16 (half_product at --dtype bf16); kKernels where the type has none
        int step_route = -1;   // the fused step route's index of this type's exact decoder, the builds' order in kernels/f32.gpu (step_route_kernel); -1 where the route has none
    };
    static constexpr TypeKernels kTypes[] = {
        {quant::GGML_TYPE_F32, "F32", kMatmul, kRowsExactF32, kGather, kRoutedExactF32, nullptr, kColsF32, kKernels, Scaled::no, 1, kF32Tile, kKernels, 0},          {quant::GGML_TYPE_Q8_0, "Q8_0", kMatmulQ8, kRowsExactQ8, kGatherQ8, kRoutedExactQ8, &kQ8Twins, kKernels},
        {quant::GGML_TYPE_Q4_K, "Q4_K", kMatmulQ4K, kRowsExactQ4K, kGatherQ4K, kRoutedExactQ4K, &kQ4KTwins, kKernels}, {quant::GGML_TYPE_Q5_K, "Q5_K", kMatmulQ5K, kRowsExactQ5K, kGatherQ5K, kRoutedExactQ5K, &kQ5KTwins, kKernels},
        {quant::GGML_TYPE_Q6_K, "Q6_K", kMatmulQ6K, kRowsExactQ6K, kGatherQ6K, kRoutedExactQ6K, &kQ6KTwins, kKernels}, {quant::GGML_TYPE_Q5_0, "Q5_0", kMatmulQ50, kRowsExactQ50, kGatherQ50, kRoutedExactQ50, &kQ50Twins, kKernels},
        {quant::GGML_TYPE_Q5_1, "Q5_1", kMatmulQ51, kRowsExactQ51, kGatherQ51, kRoutedExactQ51, &kQ51Twins, kKernels},    {quant::GGML_TYPE_BF16, "BF16", kMatmulBF16, kRowsExactBF16, kGatherBF16, kRoutedExactBF16, nullptr, kColsBF16, kBF16Tile, Scaled::no, 1, kBF16Wide, kBF16TileBF16, 2},
        {quant::GGML_TYPE_F16, "F16", kMatmulF16, kRowsExactF16, kGatherF16, kRoutedExactF16, nullptr, kColsF16, kF16Tile, Scaled::no, 1, kKernels, kKernels, 1},
        {quant::GGML_TYPE_Q4_0, "Q4_0", kMatmulQ40, kRowsExactQ40, kGatherQ40, kRoutedExactQ40, &kQ40Twins, kKernels},     {quant::GGML_TYPE_Q4_1, "Q4_1", kMatmulQ41, kRowsExactQ41, kGatherQ41, kRoutedExactQ41, &kQ41Twins, kKernels},
        {quant::GGML_TYPE_IQ4_NL, "IQ4_NL", kMatmulIQ4NL, kRowsExactIQ4NL, kGatherIQ4NL, kRoutedExactIQ4NL, &kIQ4NLTwins, kKernels},
        {quant::GGML_TYPE_MXFP4, "MXFP4", kMatmulMXFP4, kRowsExactMXFP4, kGatherMXFP4, kRoutedExactMXFP4, &kMXFP4Twins, kKernels},
        {quant::GGML_TYPE_NVFP4, "NVFP4", kMatmulNVFP4, kRowsExactNVFP4, kGatherNVFP4, kRoutedExactNVFP4, &kNVFP4Twins, kKernels, kKernels, Scaled::factor},
        {quant::GGML_TYPE_Q2_K, "Q2_K", kMatmulQ2K, kRowsExactQ2K, kGatherQ2K, kRoutedExactQ2K, &kQ2KTwins, kKernels},
        {quant::GGML_TYPE_Q3_K, "Q3_K", kMatmulQ3K, kRowsExactQ3K, kGatherQ3K, kRoutedExactQ3K, &kQ3KTwins, kKernels},
        {quant::GGML_TYPE_IQ4_XS, "IQ4_XS", kMatmulIQ4XS, kRowsExactIQ4XS, kGatherIQ4XS, kRoutedExactIQ4XS, &kIQ4XSTwins, kKernels},
        {quant::GGML_TYPE_IQ2_XXS, "IQ2_XXS", kMatmulIQ2XXS, kRowsExactIQ2XXS, kGatherIQ2XXS, kRoutedExactIQ2XXS, &kIQ2XXSTwins, kKernels},
        {quant::GGML_TYPE_IQ2_XS, "IQ2_XS", kMatmulIQ2XS, kRowsExactIQ2XS, kGatherIQ2XS, kRoutedExactIQ2XS, &kIQ2XSTwins, kKernels},
        {quant::GGML_TYPE_IQ2_S, "IQ2_S", kMatmulIQ2S, kRowsExactIQ2S, kGatherIQ2S, kRoutedExactIQ2S, &kIQ2STwins, kKernels},
        {quant::GGML_TYPE_IQ3_XXS, "IQ3_XXS", kMatmulIQ3XXS, kRowsExactIQ3XXS, kGatherIQ3XXS, kRoutedExactIQ3XXS, &kIQ3XXSTwins, kKernels},
        {quant::GGML_TYPE_IQ3_S, "IQ3_S", kMatmulIQ3S, kRowsExactIQ3S, kGatherIQ3S, kRoutedExactIQ3S, &kIQ3STwins, kKernels},
        {quant::GGML_TYPE_IQ1_S, "IQ1_S", kMatmulIQ1S, kRowsExactIQ1S, kGatherIQ1S, kRoutedExactIQ1S, &kIQ1STwins, kKernels},
        {quant::GGML_TYPE_IQ1_M, "IQ1_M", kMatmulIQ1M, kRowsExactIQ1M, kGatherIQ1M, kRoutedExactIQ1M, &kIQ1MTwins, kKernels},
        {quant::GGML_TYPE_TQ1_0, "TQ1_0", kMatmulTQ10, kRowsExactTQ10, kGatherTQ10, kRoutedExactTQ10, nullptr, kKernels},
        {quant::GGML_TYPE_TQ2_0, "TQ2_0", kMatmulTQ20, kRowsExactTQ20, kGatherTQ20, kRoutedExactTQ20, nullptr, kKernels},
        {quant::GGML_TYPE_Q1_0, "Q1_0", kMatmulQ10, kRowsExactQ10, kGatherQ10, kRoutedExactQ10, &kQ10Twins, kKernels},
        {quant::GGML_TYPE_Q2_0, "Q2_0", kMatmulQ20, kRowsExactQ20, kGatherQ20, kRoutedExactQ20, &kQ20Twins, kKernels},
        {quant::GGML_TYPE_F8_E4M3, "F8_E4M3", kMatmulF8, kRowsExactF8, kGatherF8, kRoutedExactF8, nullptr, kColsF8, kF8Tile, Scaled::grid, 4},
    };
    static_assert(kQ8Twins.routed_stream != kKernels && kQ4KTwins.routed_stream != kKernels && kQ5KTwins.routed_stream != kKernels && kQ6KTwins.routed_stream != kKernels && kQ50Twins.routed_stream != kKernels && kQ40Twins.routed_stream != kKernels && kQ41Twins.routed_stream != kKernels && kQ51Twins.routed_stream != kKernels && kIQ4NLTwins.routed_stream != kKernels && kMXFP4Twins.routed_stream != kKernels, "every twin type has its 8-bit routed stream, since its 8-bit routed tiles leave it the groups of up to kStreamRows entries");
    static_assert(kColsF32Many < kRows16x1 && kColsBF16Many < kRows16x1 && kColsF16Many < kRows16x1 && kAttentionChunkWindow < kRows16x1 && kAttentionVecWindow < kRows16x1 && kAttentionVec256Window < kRows16x1 && kUnitRows < kRows16x1 && kSigmoidGateRows < kRows16x1 && kMatmulAtIds < kRows16x1 && kChainPick < kRows16x1, "the column builds, the window builds and the unit_rows, sigmoid_gate_rows, matmul_at_ids and chain_pick kernels are in kernels/f32.gpu, which the constructor loads for the kernels below kRows16x1");
    static const TypeKernels* type_kernels(uint32_t type) {
        for (const TypeKernels& t : kTypes)
            if (t.type == type) return &t;
        return nullptr;
    }
    static constexpr unsigned kChunks = 16;   // a row's attention chunks at most (kernels/f32.gpu)
    static constexpr unsigned kNormThreads = 1024;   // the held norms' block (kernels/f32.gpu)
    static constexpr size_t kQueryMixHeld = 9 * kThreads;     // the widest row llmx_query_mix_norm holds (kernels/f32.gpu, kQueryMixSteps)
    static constexpr size_t kQueryMixNormItems = 6;          // the most items it mixes
    static constexpr size_t kQueryMixFew = 4;                // the most items a call's llmx_query_mix4 mixes (kernels/f32.gpu)
    static constexpr size_t kQueryMixRowsItems = 5;          // the most items the row form's builds mix (kernels/f32.gpu, llmx_query_mix_rows1 to 5)
    static constexpr size_t kNormPart = 256;        // the values a held norm's part writes, where the measured gain levels off
    static constexpr size_t kColumns = 16;   // the row kernel's columns (kernels/int16.gpu)
    static constexpr size_t kRowsOut = 8, kRowsIn = 8;   // the blocked exact product's outputs and rows a block (kernels/f32.gpu)
    static constexpr size_t kStagedWidth = 2048, kStagedOutBF16 = 12;   // the one width of F32's staged rows build and the outputs a block of BF16's takes (kernels/f32.gpu)
    static constexpr size_t kTileOut = 64, kTileOutTall = 128, kTileRows = 64, kTileRowsTall = 128;   // the prompt tile's outputs, its tall build's, its rows and the K-quants' square build's (kernels/int16.gpu)
    static_assert(kTileRows == 64, "split_tiles_of counts the prompt tile's rows");
    static constexpr unsigned kStreamLanes = 64;   // a routed stream block's lanes, an output each, so its grid is the tile's (kernels/int16.gpu, routed_stream)

    // Pinned host memory in slots, which copies read: a slot is taken again once the ticket that last read it retires.
    struct Ring {
        std::array<BufferPtr, kRingSlots> slots{};
        std::array<Ticket, kRingSlots> tags{};
        std::array<bool, kRingSlots> dirty{};   // read by work launched since the last submission
        size_t slot = 0, used = 0;
        void* take(GpuBackend<Api>& b, size_t bytes) {
            const size_t cap = slots[0]->size();
            if (bytes > cap) throw std::logic_error(Api::prefix + "a ring take wider than a slot");
            bytes = (bytes + 255) & ~size_t(255);
            if (used + bytes > cap) {
                // The next slot waits for the ticket that last covered its readers, and a slot read since the last submission has none yet, so only then does a wrap submit.
                // A stage never fills every slot, so a wrap is not a flush point (docs/src/backends-gpu.md, records).
                slot = (slot + 1) % kRingSlots;
                // Not submit(): a call may hold pass values it took before this wrap.
                if (dirty[slot]) {
                    b.raise_failed();
                    b.record();
                }
                b.wait(tags[slot]);
                used = 0;
            }
            void* p = (uint8_t*)as_gpu<Api>(*slots[slot]).data() + used;
            used += bytes;
            dirty[slot] = true;
            return p;
        }
        // Whether p, a take's start, begins its slot: each slot is its own pinned block, so nothing taken before continues into it, wherever the driver placed the blocks.
        bool starts_slot(const void* p) const { return p == as_gpu<Api>(*slots[slot]).data(); }
        void tag(Ticket t) {
            for (size_t i = 0; i < kRingSlots; ++i)
                if (dirty[i]) tags[i] = t;
            dirty = {};
        }
    };
    // A pass's values in device memory (pass_arg): their bytes, and where they sit until the caller's next submission.
    struct Upload {
        std::vector<uint8_t> bytes;
        const void* at = nullptr;
    };
    static constexpr size_t kUploads = 16;   // sets kept for a later layer to find: attention's, the KV write's, the positions, the conv and delta tables and the ids
    // pass_arg's device memory, taken in order from the start at each submission of the caller and written only by copies on the stream, so it is reused without a wait.
    struct PassBlock {
        BufferPtr buffer;
        std::vector<BufferPtr> outgrown;   // blocks a growth replaced, kept to the end of the submission, whose earlier calls still read them
        size_t used = 0;
        size_t copy = SIZE_MAX, copied = 0;   // the held copy of the sets since the last flush, its index in ops_, and the bytes it spans with their rounding
    };

    // A 32-bit kernel argument, refused past it.
    static unsigned u32(size_t v) {
        if (v > UINT32_MAX) throw std::runtime_error(Api::prefix + "a value past 32 bits");
        return (unsigned)v;
    }
    // An indexer call's views on one storage, checked as the CPU and Vulkan check them before any launch: their blocks in device memory, each view's first block and first row, and the group positions.
    struct IndexCall {
        GpuKVStorage<Api>* s = nullptr;
        float* aux = nullptr;
        const float *w = nullptr, *cs = nullptr, *sn = nullptr;
        const int* blocks = nullptr;
        const unsigned* gpos = nullptr;
        const unsigned char* of = nullptr;
        unsigned streams = 0;
        std::vector<size_t> first, row0, gpos_at;
        size_t rows = 0, longest = 0, max_rows = 0, rope_values = 0;
        unsigned long long block_floats = 0;
        unsigned rows_floats = 0;
    };
    // The groups a view's rows complete, counted from its first held position (pooled_groups).
    static size_t new_groups(const KVView& v, size_t c) { return pooled_groups(size_add(v.length, v.nq), v, c) - pooled_groups(v.length, v, c); }
    IndexCall index_call(size_t layer, const KVView* views, size_t n_views, const IndexArgs& index, CSlice key_norm, CSlice cos, CSlice sin, const GroupPositions& positions,
                         bool selecting) {
        if (!views) throw std::runtime_error(Api::prefix + "index op without views");
        if (!index.dim || index.dim > kThreads || !index.rope_dim || index.rope_dim % 2 || index.rope_dim > index.dim || !index.compression || !std::isfinite(index.eps) ||
            index.eps <= 0 || (selecting && (!index.heads || !index.budget || index.budget % index.compression)))
            throw std::runtime_error(Api::prefix + "invalid index dimensions");
        if (positions.pos && (!positions.streams.count || (positions.streams.count > 1 && !positions.streams.of)))
            throw std::runtime_error(Api::prefix + "invalid group position streams");
        IndexCall c;
        c.s = &storage(views[0]);
        std::vector<int32_t> table;
        for (size_t vi = 0; vi < n_views; ++vi) {
            if (&storage(views[vi]) != c.s) throw std::runtime_error(Api::prefix + "index op over views of different storages");
            const size_t used = c.s->check_view(views[vi], layer, false), visible = size_add(views[vi].length, views[vi].nq);
            u32(visible);
            c.first.push_back(table.size());
            c.row0.push_back(c.rows);
            c.gpos_at.push_back(vi ? c.gpos_at.back() + new_groups(views[vi - 1], index.compression) * positions.streams.count : 0);
            table.insert(table.end(), views[vi].blocks, views[vi].blocks + used);
            c.rows = size_add(c.rows, views[vi].nq);
            c.longest = std::max(c.longest, visible);
            c.max_rows = std::max(c.max_rows, views[vi].nq);
        }
        if (c.s->auxiliary_width(layer) != index.dim || c.s->auxiliary_pool(layer) != index.compression)
            throw std::runtime_error(Api::prefix + "index op differs from the rows and groups its auxiliary blocks keep");
        const auto& auxiliary = c.s->auxiliary_buffer(layer);
        if (!auxiliary) throw std::runtime_error(Api::prefix + "index op without auxiliary key storage");
        c.rope_values = size_mul(c.longest, index.rope_dim / 2);
        for (const auto& [sl, count] : {std::pair<CSlice, size_t>{key_norm, index.dim}, {cos, c.rope_values}, {sin, c.rope_values}}) {
            if (!sl.buffer) throw std::runtime_error(Api::prefix + "operand without storage");
            span(*sl.buffer, sl.offset * sizeof(float), size_mul(count, sizeof(float)));
        }
        c.aux = f32(Slice{auxiliary.get(), 0});
        c.w = f32(key_norm);
        c.cs = f32(cos);
        c.sn = f32(sin);
        c.block_floats = c.s->auxiliary_block_bytes(layer) / sizeof(float);
        c.rows_floats = u32(c.s->auxiliary_rows_bytes(layer) / sizeof(float));
        c.blocks = (const int*)pass_arg(table.data(), table.size() * sizeof(int32_t));
        if (positions.pos) {
            const size_t n = c.gpos_at.back() + new_groups(views[n_views - 1], index.compression) * positions.streams.count;
            c.streams = u32(positions.streams.count);
            c.gpos = (const unsigned*)pass_arg(positions.pos, n * sizeof(uint32_t));
            if (c.streams > 1) c.of = (const unsigned char*)pass_arg(positions.streams.of, index.rope_dim / 2);
        }
        return c;
    }
    // An operand of `count` floats, inside its allocation.
    static void floats(const CSlice& s, size_t count) {
        if (!s.buffer) throw std::runtime_error(Api::prefix + "operand without storage");
        span(*s.buffer, s.offset * sizeof(float), size_mul(count, sizeof(float)));
    }
    void topk_select(Slice ids, CSlice scores, CSlice lens, size_t rows, size_t n, size_t stride, size_t picks, uint32_t offset, unsigned mode, size_t block_size, size_t items) {
        const size_t sn = size_mul(rows, n), idn = size_mul(rows, stride);
        for (const auto& [s, count] : {std::pair<CSlice, size_t>{ids, idn}, {scores, sn}, {lens, rows}}) floats(s, count);
        if (overlaps(ids, idn, scores, sn) || overlaps(ids, idn, lens, rows)) throw std::runtime_error(Api::prefix + "selection output must be disjoint from its inputs");
        unsigned* o = (unsigned*)f32(ids);
        const float* s = f32(scores);
        const unsigned* l = (const unsigned*)f32(lens);
        unsigned nn = u32(n), st = u32(stride), pk = u32(picks), of = offset, md = mode, bs = u32(block_size), it = u32(items);
        // A long row of mode 0 runs as chunks a block and a merge over their picks, the same ids (kernels/f32.gpu, modes 2 and 3).
        const size_t chunk = dev_.profile.topk_chunk, need = mode == 0 ? topk_work_bytes(rows, items, picks) : 0;
        if (need) {
            const size_t chunks = items / chunk, cands = chunks * picks;
            // The fit prices this buffer (scratch_sizes, slot 16); only a selection wider than its widths grows it here.
            if (!topk_work_ || topk_work_->size() < need) topk_work_ = alloc(need, Memory::device);
            unsigned* w = (unsigned*)as_gpu<Api>(*topk_work_).data();
            unsigned two = 2, three = 3, ch = u32(chunk), cn = u32(cands);
            launch(kTopkRows, u32(rows), u32(chunks), Args(w, s, l, nn, pk, pk, of, two, bs, it, (const unsigned*)nullptr, ch));
            launch(kTopkRows, u32(rows), 1, Args(o, s, l, nn, st, pk, of, three, bs, cn, (const unsigned*)w, ch));
            return;
        }
        const Args args(o, s, l, nn, st, pk, of, md, bs, it, (const unsigned*)nullptr, 0u);
        launch(kTopkRows, u32(rows), 1, args);
    }
    // The pooled rows a call's rows read (kernels/f32.gpu, pooled_at): for each row the offset of its view's block ids in the table and its position plus one, then the ids.
    struct PooledTable {
        const float* aux = nullptr;
        const unsigned* rows = nullptr;
        unsigned tokens = 1, width = 0, rows_floats = 0;
        unsigned long long block_floats = 0;
    };
    // With `tokens` the table reads the layer's token rows, which are dim wide, in place of its pooled rows.
    PooledTable pooled_table(size_t layer, const KVView* views, size_t n_views, size_t rows, size_t dim, const char* op, bool tokens) {
        if (!views) throw std::runtime_error(Api::prefix + op + " without views");
        GpuKVStorage<Api>& s = storage(views[0]);
        std::vector<unsigned> tab(size_mul(rows, 2)), blocks;
        size_t r = 0;
        for (size_t vi = 0; vi < n_views; ++vi) {
            if (&storage(views[vi]) != &s) throw std::runtime_error(Api::prefix + op + " over views of different storages");
            const size_t used = s.check_view(views[vi], layer, false);
            const unsigned first = u32(size_add(tab.size(), blocks.size()));
            blocks.insert(blocks.end(), views[vi].blocks, views[vi].blocks + used);
            for (size_t i = 0; i < views[vi].nq; ++i, ++r) {
                if (r == rows) throw std::runtime_error(Api::prefix + op + " views do not cover its rows");
                tab[2 * r] = first;
                tab[2 * r + 1] = u32(size_add(views[vi].length, i + 1));
            }
        }
        if (r != rows) throw std::runtime_error(Api::prefix + op + " views do not cover its rows");
        if (tokens ? s.auxiliary_width(layer) != dim : !s.auxiliary_pool(layer) || s.auxiliary_pool_width(layer) < dim)
            throw std::runtime_error(Api::prefix + op + (tokens ? " reads auxiliary rows its layer does not keep at their width" : " reads pooled rows its layer does not keep"));
        if (!s.auxiliary_buffer(layer)) throw std::runtime_error(Api::prefix + op + " reads an auxiliary plane its layer does not keep");
        tab.insert(tab.end(), blocks.begin(), blocks.end());
        PooledTable t;
        t.aux = f32(CSlice{s.auxiliary_buffer(layer).get(), 0});
        t.rows = (const unsigned*)pass_arg(tab.data(), tab.size() * sizeof(unsigned));
        t.tokens = tokens ? 1u : u32(s.auxiliary_pool(layer));
        t.width = u32(tokens ? dim : s.auxiliary_pool_width(layer));
        t.rows_floats = tokens ? 0u : u32(s.auxiliary_rows_bytes(layer) / sizeof(float));
        t.block_floats = s.auxiliary_block_bytes(layer) / sizeof(float);
        return t;
    }
    // The groups every view's rows complete, pooled into their rows of the auxiliary blocks in one launch, a block a group (kernels/f32.gpu, llmx_kv_index_pool).
    void pool_views(const IndexCall& c, const KVView* views, size_t n_views, const IndexArgs& index) {
        std::vector<unsigned> table;   // a view: the launch's groups up to its end, its first block, its first group's position row, its first group and its first held position
        size_t total = 0;
        for (size_t vi = 0; vi < n_views; ++vi) {
            const size_t fresh = new_groups(views[vi], index.compression);
            if (!fresh) continue;
            total += fresh;
            for (size_t word : {total, c.first[vi], c.gpos ? (size_t)c.gpos_at[vi] : size_t(0), pooled_groups(views[vi].length, views[vi], index.compression), views[vi].first}) table.push_back(u32(word));
        }
        if (!total) return;
        const unsigned* tp = (const unsigned*)pass_arg(table.data(), table.size() * sizeof(unsigned));
        float* aux = c.aux;
        const float *w = c.w, *cs = c.cs, *sn = c.sn;
        const int* blocks = c.blocks;
        const unsigned* gpos = c.gpos;
        const unsigned char* of = c.of;
        unsigned nv = u32(table.size() / 5), dim = u32(index.dim), half = u32(index.rope_dim / 2), compression = u32(index.compression), bt = (unsigned)kBlockTokens;
        unsigned rows_floats = c.rows_floats, streams = c.streams;
        unsigned long long block_floats = c.block_floats;
        float eps = index.eps;
        const Args args(aux, w, cs, sn, blocks, gpos, of, tp, nv, dim, half, compression, bt, block_floats, rows_floats, eps, streams);
        launch(kKvIndexPool, u32(total), 1, args);
    }
    static constexpr size_t kSelectRows = 16, kSelectSlice = 1024, kSelectRowWords = 5124, kSelectBarWords = 16, kSelectCoopMaxSlices = 32;   // a selection's rows at most and the wide/coop state layout (kernels/f32.gpu)

    // Each scratch buffer's bytes for a call, the one formula its grow site and scratch_bytes share (docs/src/backends-gpu.md, Scratch).
    static size_t attention_parts_bytes(size_t rows, size_t heads, size_t parts, size_t dim) {
        return size_mul(size_mul(size_mul(rows, heads), parts), size_mul(dim + 2, sizeof(float)));
    }
    // The per-row kernel's splits of a call whose longest row is `longest` positions, within the profile's limit for the head width.
    size_t attention_splits(size_t dim, size_t longest) const {
        const DeviceProfile& p = dev_.profile;
        const size_t chunk = std::max<size_t>(1, p.attention_split_chunk), most = dim == 256 ? p.attention_split_max_wide : p.attention_split_max;
        return std::min(most, std::max<size_t>(1, (longest + chunk - 1) / chunk));
    }
    // The rows a pass's per-row kernel takes at once, priced (scratch_sizes): its replies and one view short of the prompt tile; more take turns in that buffer (attend).
    size_t per_row_rows(size_t replies) const { return size_add(replies, std::max<size_t>(1, dev_.profile.attention_tile_rows) - 1); }
    // A sparse row's slots a split, doubled from the profile's until the splits fit a block.
    size_t sparse_split_ids(size_t slots) const {
        size_t ids_per = std::max<size_t>(1, dev_.profile.sparse_split_ids);
        while ((slots + ids_per - 1) / ids_per > kThreads) ids_per *= 2;
        return ids_per;
    }
    // The sink's scratch for a chunk of rows of at most 32 MiB: the scores by kept row and head, each tile's maxima, the kept rows and their two counts (kernels/f32.gpu).
    struct SinkLayout {
        size_t chunk, den_at, kept_at, counts_at, need;
    };
    static SinkLayout sink_layout(size_t rows, size_t named, size_t heads) {
        // A row's maxima a head of each tile of kSparseFewWide kept rows, the narrower pair's tile, since a call's last chunk may take that pair.
        const size_t dens = size_mul(heads, std::max<size_t>(1, (named + kSparseFewWide - 1) / kSparseFewWide));
        const size_t row_bytes = size_add(size_mul(size_add(size_mul(named, heads), dens), 4), size_mul(size_add(named, 1), 8));
        const size_t chunk = std::min(rows, std::max<size_t>(1, ((size_t)32 << 20) / row_bytes));
        const size_t pt_bytes = size_mul(size_mul(chunk, named), heads * 4), den_bytes = size_mul(chunk, dens * 4), kept_bytes = size_mul(size_mul(chunk, named), 8);
        const size_t den_at = pt_bytes, kept_at = (den_at + den_bytes + 7) / 8 * 8, counts_at = kept_at + kept_bytes;
        return {chunk, den_at, kept_at, counts_at, counts_at + size_mul(chunk, 8)};
    }
    // The hyper-connection mix's scratch: two barrier counters, each stream's root, the twin's scales and the twin, for a launch's columns.
    struct HcLayout {
        size_t cols, rr_at, nd_at, nq_at, need;
    };
    static HcLayout hc_layout(size_t cols, size_t streams, size_t width) {
        const size_t rr_at = 64, nd_at = rr_at + (cols * streams * sizeof(float) + 15) / 16 * 16,
                     nq_at = nd_at + (cols * width / 32 * sizeof(float) + 15) / 16 * 16;
        return {cols, rr_at, nd_at, nq_at, nq_at + cols * width * sizeof(short)};
    }
    static size_t moe_out_bytes(size_t entries, size_t width) { return size_mul(size_mul(entries, width), sizeof(float)); }
    // The fused moe_step's shared act twin: `rows` ff-value rows of int8, then their block scales from the half.
    static size_t step_twin_bytes(size_t rows, size_t ff, bool int8) { return (int8 ? 2 : 4) * std::max<size_t>(2048, size_mul(rows, ff)); }
    static size_t moe_tab_bytes(size_t groups, size_t entries) { return size_mul(size_add(size_mul(4, groups), entries), sizeof(unsigned)); }
    static size_t tile_partials_bytes(size_t parts, size_t rows, size_t outputs) { return size_mul(size_mul(size_mul(parts, rows), outputs), sizeof(float)); }
    // The rows of `rows` one scoring launch takes against `groups` groups: all of them up to kScoreBytes of scores, never fewer than a selection's 16.
    // kScoreTileRows: the tile scoring kernel's rows a block, the fewest a launch gives it, below which the row kernel is faster (docs/src/backends-gpu.md, Ops).
    static constexpr size_t kScoreBytes = (size_t)64 << 20, kScoreTileRows = 32;
    static size_t score_rows(size_t rows, size_t groups) { return std::min(rows, std::max(kSelectRows, kScoreBytes / std::max<size_t>(1, size_mul(groups, sizeof(float))))); }
    // The indexer's scores of the rows one scoring launch takes, bounded by the call's longest view.
    static size_t select_score_bytes(size_t rows, size_t longest, size_t compression) {
        const size_t row_bytes = size_mul(longest / std::max<size_t>(1, compression), sizeof(float));
        return std::min(size_mul(rows, row_bytes), std::max(size_mul(kSelectRows, row_bytes), kScoreBytes));
    }
    static size_t select_state_bytes(size_t slices) { return size_mul(size_add(kSelectRows * (kSelectRowWords + kSelectBarWords), size_mul(size_mul(kSelectRows, slices), 2)), sizeof(uint32_t)); }
    size_t argmax_parts_bytes(size_t rows, size_t n) const {
        const size_t slice = std::max<size_t>(1, std::min(dev_.profile.argmax_slice, n));
        return size_mul(size_mul(rows, (n + slice - 1) / slice), 2 * sizeof(float));
    }
    // A twin of `blocks` blocks of 32 values: its codes, then a scale a block, then a block's two half sums (TwinPlanes).
    static size_t twin_bytes(size_t blocks, bool int8) { return size_add(size_add(size_mul(blocks, int8 ? 32 : 64), size_mul(blocks, sizeof(float))), size_mul(blocks, int8 ? 4 : 8)); }
    // Where a twin of `total` blocks lies from `base`, each plane indexed by twin block (TwinMap): the codes, the scales, and each block's two half sums as kernels/quant.h's twin_sums writes them.
    struct TwinPlanes {
        uint8_t* q;
        float* d;
        void* s;
    };
    static TwinPlanes twin_planes(uint8_t* base, size_t total, bool int8) {
        float* d = (float*)(base + size_mul(total, int8 ? 32 : 64));
        return {base, d, d + total};
    }
    // The scratch buffers in one order, and what passes of widths `w` grow each to.
    static constexpr size_t kScratchBuffers = 17;
    using ScratchSizes = std::array<size_t, kScratchBuffers>;
    BufferPtr* scratch_buffer(size_t i) {
        BufferPtr* const held[kScratchBuffers] = {&parts_, &sparse_, &moe_out_, &step_counter_, &step_twin_, &moe_tab_, &delta_counter_, &staged_,
                                                  &partials_, &scores_, &argmax_parts_, &select_state_, &hc_scratch_, &twin_[0], &twin_[1], &expert_ids_, &topk_work_};
        return held[i];
    }
    // The candidates a mode-0 selection of `rows` rows keeps between its chunks and their merge (topk_select), 0 where it runs a block a row.
    size_t topk_work_bytes(size_t rows, size_t items, size_t picks) const {
        const size_t chunk = dev_.profile.topk_chunk, chunks = chunk && picks && picks <= chunk ? items / chunk : 0;
        return chunks >= 2 ? size_mul(size_mul(rows, size_mul(chunks, picks)), sizeof(unsigned)) : 0;
    }
    ScratchSizes scratch_sizes(const PassWidths& w) const {
        ScratchSizes z{};
        const size_t R = w.rows, H = w.heads, D = w.head_dim;
        const bool vec = D == 128 || D == 256;
        if (!R) return z;
        size_t parts = 0;
        if (w.dense_attention && H) {
            parts = attention_parts_bytes(R, H, kChunks, D);
            if (vec) parts = std::max(parts, attention_parts_bytes(std::min(R, per_row_rows(w.reply_rows)), H, attention_splits(D, w.context), D));
            if (D == 256 && w.context >= dev_.profile.gated_shared_from) parts = std::max(parts, gated_shared_bytes(H));
        }
        if (w.sparse_ids && H) {
            const size_t ids_per = sparse_split_ids(w.sparse_ids);
            parts = std::max(parts, attention_parts_bytes(R, H, vec ? (w.sparse_ids + ids_per - 1) / ids_per : kChunks, D));
        }
        if (w.relative_attention && H) {
            const size_t most = gpu_shape::rel_parts(u32(std::min<size_t>(w.context, UINT32_MAX)));
            if (most > 1) parts = std::max(parts, attention_parts_bytes(std::min(R, rel_slice_rows(H, most, D)), H, most, D));
        }
        z[0] = parts;
        if (w.sparse_named && H) z[1] = sink_layout(R, w.sparse_named, H).need;
        const size_t entries = size_mul(R, w.routed);
        if (entries) {
            z[2] = moe_out_bytes(w.shared_ff && dot_module_ ? size_add(entries, R) : entries, w.expert_out);
            // The grouped builds take groups of 2 entries at the least, and every entry may be the one of its expert.
            z[5] = moe_tab_bytes(size_add(size_add((entries + 1) / 2, entries), (R + 7) / 8), entries);
            if (w.expert_cache) z[15] = size_mul(entries, sizeof(unsigned));
        }
        if (w.shared_ff && dot_module_) {
            z[3] = 64;
            z[4] = step_twin_bytes(R, w.shared_ff, false);
        }
        z[6] = kDeltaCounters * sizeof(unsigned);
        z[7] = size_mul(size_mul(w.logit_rows, w.vocab), sizeof(float));
        // The drafter's product runs draft_products rows for each pass row and splits at the pass's own rows.
        const size_t draft_rows = size_mul(R, w.draft_products);
        z[8] = tile_partials_bytes(1, 1, std::max(split_partials_most(dev_.profile, dev_.caps, R, w.product_in, w.product_out, kTileOut),
                                                  size_mul(w.draft_products, split_partials_most(dev_.profile, dev_.caps, R, w.draft_in, w.draft_out, kTileOut))));
        if (w.index_compression) {
            const size_t scored = w.context / w.index_compression;
            z[9] = select_score_bytes(R, w.context, w.index_compression);
            if (scored >= std::min(dev_.profile.select_wide_from, dev_.profile.select_coop_from)) z[11] = select_state_bytes(std::max<size_t>((scored + kSelectSlice - 1) / kSelectSlice, kSelectCoopMaxSlices));
        }
        if (w.logit_rows && w.vocab > std::max<size_t>(1, dev_.profile.argmax_slice)) z[10] = argmax_parts_bytes(w.logit_rows, w.vocab);
        if (w.streams) z[12] = hc_layout(std::min(R, size_t(gpu_shape::kHcQ8Rows)), w.streams, w.mix_width).need;
        const size_t topk_items = w.topk_compression ? (w.context + w.topk_compression - 1) / w.topk_compression : w.topk_items;
        z[16] = topk_work_bytes(R, topk_items, w.topk_picks);
        // A twin slot holds a product's rows, a prompt's padded to an odd multiple of 4 in each of the map's regions (twin_map), or a routed call's entries, at the 16-bit class's bytes.
        const size_t pad = TwinMap::kRegions * 7;
        z[13] = z[14] = twin_bytes(std::max({size_mul(size_add(R, pad), w.product_in / 32), size_mul(size_add(entries, pad), w.expert_in / 32), size_mul(size_add(draft_rows, pad), w.draft_in / 32)}), false);
        return z;
    }
    // The bytes hipMalloc takes for `bytes`, at the units probe_memory read: whole words, then its pages.
    size_t alloc_bytes(size_t bytes) const { return units_.rounded((bytes + 3) & ~size_t(3)); }
    // The allocation units from free-memory readings around fresh allocations, and the runtime's private scratch from the kernels' private bytes a lane, read once at construction.
    void probe_memory() {
        const auto taken = [&](size_t bytes, size_t n) -> size_t {
            size_t before = 0, after = 0, total = 0, made = 0;
            std::vector<void*> p(n, nullptr);
            if (Api::mem_info(&before, &total) != Api::kSuccess) return 0;
            while (made < n && Api::malloc(&p[made], bytes) == Api::kSuccess) ++made;
            const bool read = Api::mem_info(&after, &total) == Api::kSuccess;
            for (size_t i = 0; i < made; ++i) free_memory<Api>(p[i], Grave::device);
            return read && made == n && before > after ? (before - after) / n : 0;
        };
        units_.probe(taken);
        int most = 0;
        for (typename Api::Function k : kernels_) {
            int v = 0;
            if (k && Api::function_local_bytes(&v, k) == Api::kSuccess) most = std::max(most, v);
        }
        driver_scratch_ = most > 0 ? alloc_bytes(size_mul(size_mul((size_t)most, dev_.lanes_resident), std::max(1u, dev_.caps.compute_units))) : 0;
    }

    // Where a write's rows land: each row's KV block and token slot, read by the kernels from the pass block (pass_arg).
    struct KvTargets {
        GpuKVStorage<Api>* s = nullptr;
        size_t rows = 0;
        void* kc = nullptr;
        void* vc = nullptr;
        const int* blocks = nullptr;
        const int* slots = nullptr;
        int k_half = 0, v_half = 0;
    };
    KvTargets kv_targets(size_t layer, const KVView* views, size_t n_views) {
        KvTargets t;
        GpuKVStorage<Api>& s = storage(views[0]);
        for (size_t vi = 0; vi < n_views; ++vi) {
            if (&storage(views[vi]) != &s) throw std::runtime_error(Api::prefix + "KV views of different storages in one write");
            s.check_view(views[vi], layer, true);
            t.rows = size_add(t.rows, views[vi].nq);
        }
        t.s = &s;
        if (!t.rows) return t;
        // Each row's block, then each row's slot.
        std::vector<int32_t> targets(2 * t.rows);
        size_t r = 0;
        for (size_t vi = 0; vi < n_views; ++vi)
            for (size_t b = 0; b < views[vi].nq; ++b, ++r) {
                const size_t at = views[vi].length + b;
                targets[r] = views[vi].blocks[at / kBlockTokens];
                targets[t.rows + r] = (int32_t)(at % kBlockTokens);
            }
        t.kc = as_gpu<Api>(*s.k_buffer(layer)).data();
        t.vc = as_gpu<Api>(*s.v_buffer(layer)).data();
        t.blocks = (const int*)pass_arg(targets.data(), targets.size() * sizeof(int32_t));
        t.slots = t.blocks + t.rows;
        t.k_half = s.k_type() == KVType::f16;
        t.v_half = s.v_type() == KVType::f16;
        return t;
    }
    // Host values a kernel reads, copied into the argument ring.
    const void* arg(const void* src, size_t bytes) {
        void* p = args_.take(*this, std::max<size_t>(bytes, 1));
        std::memcpy(p, src, bytes);
        return p;
    }
    // Values a kernel reads, copied into device memory on the stream and found again by their bytes, so kernels do not read them over PCIe (docs/src/backends-gpu.md).
    // Each pass of the same calls puts them at the same places, so its kernels' arguments repeat and their runs launch again (runs).
    const void* pass_arg(const void* src, size_t bytes) {
        bytes = std::max<size_t>(bytes, 1);
        for (const Upload& u : uploads_)
            if (u.at && u.bytes.size() == bytes && !std::memcmp(u.bytes.data(), src, bytes)) return u.at;
        // The host copy first: a wrap of the argument ring records a ticket, which leaves the pass values in place.
        const void* h = arg(src, bytes);
        const size_t take = (bytes + 255) & ~size_t(255);
        if (pass_.used + take > pass_.buffer->size()) {
            // A larger block, its start unused, so the values this submission took before stay where its launches read them, in the old block until the submission ends.
            const size_t grown = std::max(2 * pass_.buffer->size(), size_add(pass_.used, take));
            pass_.outgrown.push_back(std::move(pass_.buffer));
            pass_.buffer = alloc(grown, Memory::device);
            // The new block's zero fill goes with the pass copies, which a flush under runs issues first, so it cannot land after the copies into it.
            if (!ops_.empty() && ops_.back().kind == Held::fill && ops_.back().dst == as_gpu<Api>(*pass_.buffer).data()) ops_.back().pass = true;
        }
        void* d = (uint8_t*)as_gpu<Api>(*pass_.buffer).data() + pass_.used;
        pass_.used += take;
        // Sets taken end to end in both rings since the last flush go by one copy, which grows over each, rather than a copy a set; a set that starts a ring slot starts a copy, as CUDA refuses one copy over two pinned blocks.
        if (pass_.copy < ops_.size() && !args_.starts_slot(h) && (const uint8_t*)ops_[pass_.copy].src + pass_.copied == h && (uint8_t*)ops_[pass_.copy].dst + pass_.copied == d) {
            ops_[pass_.copy].bytes = pass_.copied + bytes;
            pass_.copied += take;
        } else {
            hold_copy(d, h, bytes, Api::kToDevice, "upload");
            const bool held = !ops_.empty() && ops_.back().kind == Held::copy && ops_.back().dst == d;
            if (held) ops_.back().pass = true;
            pass_.copy = held ? ops_.size() - 1 : SIZE_MAX;
            pass_.copied = take;
        }
        Upload& u = uploads_[next_upload_++ % kUploads];
        u.bytes.assign((const uint8_t*)src, (const uint8_t*)src + bytes);
        u.at = d;
        return d;
    }
    static float* f32(Slice s) { return (float*)as_gpu<Api>(*s.buffer).data() + s.offset; }
    static const float* f32(CSlice s) { return (const float*)as_gpu<Api>(*s.buffer).data() + s.offset; }
    // A weight's scales on the device, null without them (check_weight admits them).
    static const float* scales(const WeightView& w) { return w.scales.buffer ? f32(w.scales) : nullptr; }
    // Whether every weight holds the file's rows, as bytes() reads them; a fused build that reads its weights through bytes() takes a call only where they all do.
    static bool file_rows(std::initializer_list<CSlice> weights) {
        return std::none_of(weights.begin(), weights.end(), [](const CSlice& w) { return w.buffer && as_gpu<Api>(*w.buffer).layout; });
    }
    static const uint8_t* bytes(CSlice s) {
        const GpuBuffer<Api>& b = as_gpu<Api>(*s.buffer);
        if (!file_rows({s})) throw std::logic_error(Api::prefix + "a read of a repacked matrix by a kernel that does not know its layout (" + layout_name(b.layout) + ")");
        return (const uint8_t*)b.data() + s.offset * sizeof(float);
    }
    // The weights the products and the embedding read: the types of kTypes, decoded exactly into F32 sums, in whole blocks.
    // A caller passing `experts` takes a scaled type's scales as the CPU's weight_scales admits them, one or one an expert, or a grid at row shift 0 or 7 (check_grid counts it); every other caller refuses scales.
    static const TypeKernels& check_weight(const WeightView& w, size_t nin, const char* what, size_t experts = 0) {
        const TypeKernels* t = type_kernels(w.type);
        if (!t) throw std::runtime_error(std::string(Api::prefix + "an ") + what + " of type " + std::to_string(w.type) + " is not implemented");
        if (!w.scales.buffer && (w.scale_count || w.scales.offset)) throw std::runtime_error(Api::prefix + "a weight scale count without storage");
        if (!w.scales.buffer && t->scaled == Scaled::grid) throw std::runtime_error(std::string(Api::prefix + "an ") + t->name + " " + what + " needs its scale grid");
        if (w.scales.buffer) {
            if (t->scaled == Scaled::no || !experts) throw std::runtime_error(std::string(Api::prefix + "a scaled ") + what + " is not implemented");
            if (t->scaled == Scaled::factor && w.scale_count != 1 && w.scale_count != experts) throw std::runtime_error(Api::prefix + "weight scales neither one nor one an expert");
            if (t->scaled == Scaled::grid && ((w.scale_shift != 0 && w.scale_shift != 7) || !w.scale_count || w.scale_count % experts))
                throw std::runtime_error(Api::prefix + "a scale grid of another row shift or count");
            span(*w.scales.buffer, w.scales.offset * sizeof(float), size_mul(w.scale_count, sizeof(float)));
        }
        if (!w.data.buffer) throw std::runtime_error(std::string(Api::prefix + "an ") + what + " without storage");
        if (nin % quant::storage_type(w.type)->block_size) throw std::runtime_error(std::string(Api::prefix + "a ") + t->name + " " + what + " row ends inside a block");
        return *t;
    }
    // A grid type's scales against `experts` matrices of `nout` rows, one scale per 128 inputs of every 2^shift rows, as the CPU's fp8_scales counts them.
    static void check_grid(const WeightView& w, size_t nin, size_t nout, size_t experts) {
        if (type_kernels(w.type)->scaled == Scaled::grid && w.scale_count != gguf::fp8_grid_count(nin, nout, w.scale_shift, experts))
            throw std::runtime_error(Api::prefix + "a scale grid that does not match its matrices");
    }
    // The scale arguments a scaled type's exact family takes after its others: a factor's pointer, or a grid's pointer and row shift; routed calls add the step between experts' scales.
    static void put_scales(Args& args, const TypeKernels& kinds, const WeightView& w, size_t experts = 0) {
        if (kinds.scaled == Scaled::no) return;
        args.put(scales(w));
        if (experts) args.put((unsigned long long)(kinds.scaled == Scaled::grid ? w.scale_count / experts : w.scale_count == 1 ? 0 : 1));
        if (kinds.scaled == Scaled::grid) args.put((unsigned long long)w.scale_shift);
    }
    GpuKVStorage<Api>& storage(const KVView& v) {
        auto* s = dynamic_cast<GpuKVStorage<Api>*>(v.storage);
        if (!s) throw std::runtime_error(Api::prefix + "a KV view of another backend");
        return *s;
    }
    // A product of a type with twins outside the F32 class reads the activations' twin; every other product reads the activations as they are.
    static bool integer(const WeightView& weight, Dtype dtype) {
        const TypeKernels* t = type_kernels(weight.type);
        // A factor an expert stays on the exact family: the twins take one factor a projection.
        return t && t->twin && (dtype == Dtype::f16 || dtype == Dtype::int8) && !(t->scaled == Scaled::factor && weight.scale_count > 1);
    }
    // A routed call's projections share one kernel, so it takes the twins only when each of them would.
    static bool integer(const Projection* proj, size_t nproj, Dtype dtype) {
        for (size_t p = 0; p < nproj; ++p)
            if (!integer(proj[p].weight, dtype)) return false;
        return true;
    }
    // A cap above 0 softcaps the outputs after the product, a host output in device memory before it is copied over (matmul_logits).
    void product(const WeightView& weight, CSlice X, Slice Y, size_t nin, size_t nout, size_t nbatch, bool accumulate, RowRuns runs, Dtype dtype,
                 float cap = 0.0f) {
        const TypeKernels& kinds = check_weight(weight, nin, "matrix", 1);
        check_grid(weight, nin, nout, 1);
        if (!nin || !nout || !nbatch) return;
        widen(nbatch);
        span(*weight.data.buffer, weight.data.offset * sizeof(float), quant::row_bytes(weight.type, nin, nout));
        span(*X.buffer, X.offset * sizeof(float), size_mul(size_mul(nin, nbatch), sizeof(float)));
        span(*Y.buffer, Y.offset * sizeof(float), size_mul(size_mul(nout, nbatch), sizeof(float)));
        // Kernels write a product a float a row, which over PCIe into pinned host memory took the 0.6B's head 3.3 ms of a token: a host output is formed in device memory and copied over whole.
        if (as_gpu<Api>(*Y.buffer).host_ptr()) {
            const size_t bytes_out = size_mul(size_mul(nout, nbatch), sizeof(float));
            if (!staged_ || staged_->size() < bytes_out) staged_ = alloc(bytes_out, Memory::device);
            if (accumulate) copy(*staged_, 0, *Y.buffer, Y.offset * sizeof(float), bytes_out);
            product(weight, X, {staged_.get(), 0}, nin, nout, nbatch, accumulate, runs, dtype, cap);
            copy(*Y.buffer, Y.offset * sizeof(float), *staged_, 0, bytes_out);
            return;
        }
        if (cap != 0.0f) {
            product(weight, X, Y, nin, nout, nbatch, accumulate, runs, dtype);
            return softcap(Y, size_mul(nout, nbatch), cap);
        }
        if (integer(weight, dtype)) {
            const Proj one[1] = {proj_of(weight, f32(Y), nin, nout, dtype == Dtype::int8)};
            return product_twin(*kinds.twin, one, 1, X, nin, nbatch, accumulate, runs, dtype == Dtype::int8, false);
        }
        const uint8_t* w = bytes(weight.data);
        const float* x = f32(X);
        float* y = f32(Y);
        unsigned long long ni = nin, no = nout;
        int add = accumulate;
        gpu_plan::Choice stood;
        const Kernel tile = prompt_tile(kinds, weight, w, x, nin, nbatch, runs, dtype, &stood);
        if (tile != kKernels) return half_product(kinds, tile, weight, w, x, y, nin, nout, nbatch, add, runs, !as_gpu<Api>(*X.buffer).host_ptr(), took(gpu_plan::Op::prompt_stand_in, stood));
        if (const Ruled cols = on_columns(kinds, nbatch, nin); cols.id) {
            const Proj one[1] = {{w, y, nout}};
            exact_columns(kinds, cols, one, 1, x, nin, nbatch, add, &weight);
        } else if (nbatch > 1) {
            // Several rows take the blocked build, each output the bits of its one-row product (kernels/f32.gpu, exact_rows).
            rows_launch(kinds, weight, w, x, y, ni, no, nbatch, add);
        } else {
            // One row takes a wave an output (kernels/f32.gpu, exact_wave).
            Args args(w, x, y, ni, no, add);
            put_scales(args, kinds, weight);
            const size_t waves = kThreads / dev_.caps.subgroup_size;
            const size_t per = waves * kinds.outputs;
            launch_writing({{y, nout}}, kinds.exact, (unsigned)((nout + per - 1) / per), 1, args);
        }
        // Every product here reads F32 activations, whatever dtype was asked for.
        record_matrix_path(MatrixPath::f32);
    }
    // The tile a call's prompt rows take outside the F32 class, on whole steps of 32 values (half_product), or kKernels where they take none; a fit asks it too, so the launching product counts `row` (took).
    // That is the BF16 tile at bf16, the half tile at f16 and int8, else the type's wide tile on F32 inputs whose weight asks for it (WeightView::wide) or as the plan's stand-in row for a 16-bit tile the module lacks.
    Kernel prompt_tile(const TypeKernels& kinds, const WeightView& weight, const uint8_t* w, const float* x, size_t nin, size_t nbatch, RowRuns runs, Dtype dtype, gpu_plan::Choice* row = nullptr) const {
        // At bf16 one row takes the decode columns' kernel too, so a row's bits never depend on how many rows its call has; a prompt's one-row tail takes its run's tile.
        const bool one = nbatch == 1 && dtype == Dtype::bf16 && kinds.brain == kBF16TileBF16 && kernels_[kBF16TileBF16];
        if ((nbatch < 2 && generated_rows(nbatch, runs) && !one) || dtype == Dtype::f32 || nin % 32 || ((uintptr_t)w | (uintptr_t)x) % 16) return kKernels;
        const Kernel tile = dtype == Dtype::bf16 ? kinds.brain : kinds.half;
        if (tile != kKernels && kernels_[tile]) return tile;
        if (tile == kKernels && !weight.wide) return kKernels;
        if (kinds.wide == kKernels || !kernels_[kinds.wide]) return kKernels;
        // A weight that asks for the wide tile takes it; a stand-in is the plan's row, live under --numerics relaxed, for a call whose longest prompt reaches the profile's stand_in_rows_from.
        if (tile == kKernels) return kinds.wide;
        size_t reach = runs.n ? 0 : nbatch;
        for (size_t r = 0; r < runs.n; ++r) reach = std::max(reach, runs.runs[r].extent);
        const gpu_plan::Choice ch = gpu_plan::plan(kStandInRows, live_[(size_t)gpu_plan::Op::prompt_stand_in], {{(int)weight.type, kAnyT, kAnyT}, reach, nin, 1, 1, stand_in_reach(reach)});
        if (ch.pick != gpu_plan::Pick::wide_stand_in) return kKernels;
        if (row) *row = ch;
        return kinds.wide;
    }
    // Whether a prompt of `extent` rows reaches the profile's stand_in_rows_from, below which the exact product is faster than the stand-in tile (kStandInRows); a call without runs counts as one prompt.
    uint16_t stand_in_reach(size_t extent) const { return extent >= dev_.profile.stand_in_rows_from ? gpu_plan::kStandInReach : 0; }
    // A blocked exact product's launch: the type's staged build where a row of kStagedRows holds the call, else exact_rows, with the same bits.
    // The rows of kStagedWidth inputs, F32's and BF16's below kStagedOutBF16 outputs, also need 16-byte aligned rows and byte offsets within 31 bits.
    void rows_launch(const TypeKernels& kinds, const WeightView& weight, const uint8_t* w, const float* x, float* y, unsigned long long nin, unsigned long long nout, unsigned long long nrows, int add) {
        Args args(w, x, y, nin, nout, nrows, add);
        put_scales(args, kinds, weight);
        const unsigned long long limit = 0x7fffffffull;
        const bool fits = ((uintptr_t)w | (uintptr_t)x) % 16 == 0 && (nrows + kRowsIn) * nin * 4 <= limit && (nout + kRowsOut) * nin * 4 <= limit;
        const Ruled asked = ask(gpu_plan::Op::rows_staged, kStagedRows, {{(int)kinds.type, kAnyT, kAnyT}, nrows, nin, nout});
        const Ruled rule = asked.id && (fits || kStagedRows[asked.rule].nin.lo != kStagedWidth) ? took(asked) : Ruled{};
        const size_t outs = rule.pick == gpu_plan::Pick::staged_bf16 ? kStagedOutBF16 : kRowsOut;
        launch_writing(rule, {{y, size_mul(nout, nrows)}}, rule.id ? (Kernel)(kStagedRows[rule.rule].need_kernels[0] - 1) : kinds.rows, (unsigned)((nout + outs - 1) / outs), (unsigned)((nrows + kRowsIn - 1) / kRowsIn), args);
    }
    // The exact_columns row that takes rows of an exact product on the type's column builds, asked and counted at the launch (exact_columns); past it a call, a prompt's among them, takes the 8-by-8 row block with the same bits.
    Ruled on_columns(const TypeKernels& kinds, size_t rows, size_t nin) const { return ask(gpu_plan::Op::exact_columns, kExactColRows, columns_call((int)kinds.type, rows, nin)); }
    // A column row's call: its rows say kColumnsUpto from two up to the profile's exact_cols_upto (DeviceProfile::exact_on_columns), which a row reads with its rows and width.
    gpu_plan::Call columns_call(int type, size_t rows, size_t nin) const { return {{type, kAnyT, kAnyT}, rows, nin, 1, 1, (uint16_t)(dev_.profile.exact_on_columns(rows) ? gpu_plan::kColumnsUpto : 0)}; }
    // Whether every row of an exact call the column rows hold reaches the column builds, as product and half_product choose: decode columns past any tile but the BF16 tile, whose bits they take, or rows of a call that takes none.
    bool all_columns(const TypeKernels& kinds, const WeightView& weight, const float* x, size_t nin, size_t nbatch, RowRuns runs, Dtype dtype) const {
        const Kernel tile = prompt_tile(kinds, weight, bytes(weight.data), x, nin, nbatch, runs, dtype);
        return tile == kKernels || (generated_rows(nbatch, runs) && tile != kBF16TileBF16);
    }
    // A call's prompt runs on the type's half tile, which rounds the activations to binary16 and sums in F32, or its wide tile on F32 inputs, and its decode columns on the exact product, so a column keeps its bits in any call.
    // The wide tile splits the inner dimension by the run's extent, as the twins' tile does (tile), so adjacent runs share a launch only where their splits agree.
    void half_product(const TypeKernels& kinds, Kernel tile, const WeightView& weight, const uint8_t* w, const float* x, float* y, size_t nin, size_t nout, size_t nbatch, int add, RowRuns runs,
                      bool keep, const Ruled& stood) {
        const RowRun whole[1] = {{nbatch, nbatch == 1 ? size_t(1) : size_t(2)}};
        const RowRuns all = runs.n ? runs : RowRuns{whole, 1};
        unsigned long long ni = nin, no = nout;
        bool tiled = false, exact = false, wide = false;
        // A stand-in leaves a prompt of extent below stand_in_rows_from on the exact product, so a prompt's path follows its own extent, not the call's rows.
        const size_t below = tile == kinds.wide && kinds.half != kKernels ? dev_.profile.stand_in_rows_from : 2;
        const auto on_exact = [&](const RowRun& n) { return runs.n ? n.extent < below : n.extent == 1; };
        size_t begin = 0;
        for (size_t r = 0; r < all.n; ++r) {
            size_t end = all.runs[r].end;
            if (end <= begin || end > nbatch) throw std::runtime_error(Api::prefix + "row runs out of order or past the call");
            const bool column = on_exact(all.runs[r]);
            const size_t tiles = split_tiles_of(all.runs[r].extent);
            const auto same = [&](const RowRun& n) { return on_exact(n) == column && (column || tile != kinds.wide || split_tiles_of(n.extent) == tiles); };
            while (r + 1 < all.n && same(all.runs[r + 1]) && all.runs[r + 1].end > end && all.runs[r + 1].end <= nbatch) end = all.runs[++r].end;
            const size_t rows = end - begin;
            float* yr = y + begin * nout;
            const bool brain = column && tile == kBF16TileBF16;
            if (brain && rows <= kBF16ColsRows) {
                const Proj one[1] = {{w, yr, nout}};
                brain_columns(one, 1, x + begin * nin, keep, nin, rows, add);
                tiled = true;
            } else if (brain) {
                // Columns past the column kernel's rows take the tile, whose bits they have.
                tile_launch(kinds, tile, weight, w, x + begin * nin, yr, nin, nout, rows, add, keep);
                tiled = true;
            } else if (const Ruled cols = column ? on_columns(kinds, rows, nin) : Ruled{}; cols.id) {
                const Proj one[1] = {{w, yr, nout}};
                exact_columns(kinds, cols, one, 1, x + begin * nin, nin, rows, add, &weight);
                exact = true;
            } else if (column) {
                rows_launch(kinds, weight, w, x + begin * nin, yr, ni, no, rows, add);
                exact = true;
            } else if (tile == kinds.wide) {
                TileCall c{};
                const size_t nblk = nin / 32, gx = (nout + kTileOut - 1) / kTileOut;
                const size_t kper = split_blocks(dev_.profile, dev_.caps, gx * tiles, nblk, dev_.profile.float_tile_split_per_cu);
                c.w[0] = w, c.y[0] = yr, c.nout[0] = nout, c.nproj = 1, c.nin = nin, c.nrows = rows, c.add = add, c.kper = (unsigned)kper, c.parts = (unsigned)((nblk + kper - 1) / kper);
                if (c.parts > 1) {
                    const size_t need = tile_partials_bytes(c.parts, rows, nout);
                    if (!partials_ || partials_->size() < need) partials_ = alloc(need, Memory::device);
                    c.partials = (float*)as_gpu<Api>(*partials_).data();
                }
                const Args args(c, x + begin * nin);
                launch_writing(stood, {{yr, size_mul(nout, rows)}}, kinds.wide, (unsigned)gx, (unsigned)((rows + kTileRows - 1) / kTileRows), args, c.parts);
                if (c.parts > 1) {
                    const size_t g = (nout * rows + kThreads - 1) / kThreads;
                    const Args rargs(c, (unsigned)g);
                    launch_writing({{yr, size_mul(nout, rows)}}, kTileReduce, (unsigned)std::min(g, std::max<size_t>(1, resident(reduce_per_cu_, kTileReduce))), 1, rargs);
                }
                wide = true;
            } else {
                tile_launch(kinds, tile, weight, w, x + begin * nin, yr, nin, nout, rows, add, keep);
                tiled = true;
            }
            begin = end;
        }
        if (begin != nbatch) throw std::runtime_error(Api::prefix + "row runs short of the call");
        // The tensor-core tile sums each group of 8 inside the instruction, so it is witnessed apart from the F16 class's IEEE sums and held to its own budget (docs/CUDA.md, BF16 prompt tile).
        if (tiled) record_matrix_path(tile == kBF16TileBF16 ? MatrixPath::bf16_mma : tile == kBF16Tile ? MatrixPath::f16_mma : MatrixPath::f16);
        if (exact || wide) record_matrix_path(MatrixPath::f32);
    }
    void tile_launch(const TypeKernels& kinds, Kernel tile, const WeightView& weight, const uint8_t* w, const float* x, float* y, size_t nin, size_t nout, size_t rows, int add, bool keep) {
        TileCall c{};
        c.w[0] = w, c.y[0] = y, c.nout[0] = nout, c.nproj = 1, c.nin = nin, c.nrows = rows, c.add = add, c.kper = (unsigned)(nin / 32), c.parts = 1;
        // The BF16 tile reads X's BF16 twin over whole blocks of kTileRows rows on kBF16TileThreads threads (kernels/int16.gpu, bf16_tile_twin).
        const bool brain = tile == kBF16TileBF16;
        if (brain) c.xs = brain_twin(x, nin, rows, (unsigned)((rows + kTileRows - 1) / kTileRows * (kTileRows / 8)), keep);
        Args args(c, x);
        put_scales(args, kinds, weight);
        launch_writing({{y, size_mul(nout, rows)}}, tile, (unsigned)((nout + kTileOut - 1) / kTileOut), (unsigned)((rows + kTileRows - 1) / kTileRows), args, 1, brain ? kBF16TileThreads : kThreads);
    }
    // X's `rows` rows as the BF16 twin over `tiles` 8-row tiles (llmx_twin_bf16), made once and, where `keep`, kept for the next product of the same activations at the same tiles.
    const void* brain_twin(const float* x, size_t nin, size_t rows, unsigned tiles, bool keep) {
        const size_t values = size_mul(rows, nin), entries = size_mul(size_mul(nin / 16, tiles), 32);
        for (int i = 0; i < 2; ++i)
            if (kept_[i].x == x && kept_[i].brain && kept_[i].values == values && kept_[i].tiles == tiles) {
                if (i == 1) std::swap(kept_[0], kept_[1]);
                twin_slot_ = kept_[0].slot;
                return as_gpu<Api>(*twin_[twin_slot_]).data();
            }
        twin_slot_ = take_twin_slot(size_mul(entries, 8));
        const void* xs = as_gpu<Api>(*twin_[twin_slot_]).data();
        unsigned long long ni = nin, nr = rows;
        launch_writing({}, kTwinBF16, (unsigned)((entries + kThreads - 1) / kThreads), 1, Args(x, xs, ni, nr, tiles));
        if (keep) keep_twin({x, values, false, {}, twin_slot_, false, false, true, tiles});
        return xs;
    }
    // The most rows llmx_bf16_cols takes, four 8-row tiles, and the threads of its builds' blocks (kernels/int16.gpu, kBf16ColsWarps and kBf16PipeWarps).
    static constexpr size_t kBF16ColsRows = 32;
    static constexpr unsigned kBF16ColsThreads = 512, kBF16PipeThreads = 32, kBF16TileThreads = 128;
    // A projection of a call: its weight rows, its output and their count.
    struct Proj {
        const uint8_t* w;
        float* y;
        size_t nout;
        const float* f = nullptr;   // the weight's F32 factor, NVFP4's
        const uint8_t* tile8 = nullptr;   // the rows' current Q4_K tile copy (tile8_of), null without one
        gpu_plan::RuleId tile8_rule = 0;   // the rule id of the repack row that wrote tile8, which its reads launch under
        const uint8_t* q8_tile = nullptr; // the rows' Q8_0 packed tile copy (q8_tile_of), null without one
    };
    // A repacked Q4_K matrix's lt8 records, null for the file's rows; a layout no build here reads, or a view other than the whole matrix, throws.
    const uint8_t* tile8_of(const WeightView& weight, size_t nin, size_t nout) {
        if (!weight.data.buffer) return nullptr;
        const GpuBuffer<Api>& b = as_gpu<Api>(*weight.data.buffer);
        if (!b.layout) return nullptr;
        if (b.layout != kLayoutLt8 || weight.type != quant::GGML_TYPE_Q4_K || weight.data.offset || b.layout_nin != nin || nout > b.layout_rows)
            throw std::logic_error(Api::prefix + "a product no build reads from a repacked matrix (" + layout_name(b.layout) + ")");
        return (const uint8_t*)b.data();
    }
    // A projection of `weight`: a repacked matrix's records stand for its rows, read only by the int8 builds.
    Proj proj_of(const WeightView& weight, float* y, size_t nin, size_t nout, bool int8) {
        const uint8_t* t = tile8_of(weight, nin, nout);
        if (t && !int8) throw std::logic_error(Api::prefix + "a repacked matrix is read only by the int8 builds");
        return {t ? t : bytes(weight.data), y, nout, scales(weight), t, t ? as_gpu<Api>(*weight.data.buffer).pending_rule : gpu_plan::RuleId(0), int8 ? q8_tile_of(weight, nin, nout) : nullptr};
    }
    // A BF16 decode call of `rows` rows over `blocks` 16-output blocks of `cols` projections, as the bf16_columns rows read it: one tile over 3 and up to 6 blocks a compute unit leaves the full build a second wave of a few blocks (kHalfWave).
    // Two or four tiles take the wide build under one block a compute unit and, at two tiles, from 3 to 4 (a group 3 to 5), where it timed faster (kWideTwin, docs/CUDA.md, BF16 decode columns).
    gpu_plan::Call bf16_call(size_t rows, size_t nin, unsigned long long nout, unsigned long long blocks, size_t cols) const {
        const unsigned long long cus = dev_.caps.compute_units;
        const bool half = rows <= 8 && blocks > 3 * cus && blocks <= 6 * cus, wide = rows > 8 && (blocks < cus || (rows <= 16 && blocks >= 3 * cus && blocks < (cols > 1 ? 5 : 4) * cus));
        return {{(int)quant::GGML_TYPE_BF16, kAnyT, kAnyT}, rows, nin, nout, cols, (half ? gpu_plan::kHalfWave : 0u) | (wide ? gpu_plan::kWideTwin : 0u)};
    }
    // X's `rows` rows for up to kTileProj projections of X on their bf16_columns row: a row of one tile or a wide row is one launch for all projections, a narrow row a launch a projection.
    // With no row, under --kernels generic, each projection takes the BF16 tile, whose bits the rows have.
    void brain_columns(const Proj* proj, size_t n, const float* x, bool keep, size_t nin, size_t rows, int add) {
        if (n > kTileProj) throw std::logic_error(Api::prefix + "more decode column projections than a call holds");
        const unsigned tiles = rows <= 8 ? 1 : rows <= 16 ? 2 : 4;
        unsigned long long ni = nin, nr = rows, outs = 0, blocks = 0;
        for (size_t i = 0; i < n; ++i) outs += proj[i].nout, blocks += (proj[i].nout + 15) / 16;
        const auto kernel_of = [](const Ruled& r) { return (Kernel)(kBF16ColRows[r.rule].need_kernels[0] - 1); };
        const auto on_tile = [&](const Proj& p) { tile_launch(*type_kernels(quant::GGML_TYPE_BF16), kBF16TileBF16, WeightView{quant::GGML_TYPE_BF16, {}}, p.w, x, p.y, nin, p.nout, rows, add, keep); };
        const Ruled whole = ask(gpu_plan::Op::bf16_columns, kBF16ColRows, bf16_call(rows, nin, outs, blocks, n));
        if (!whole.id) {
            for (size_t i = 0; i < n; ++i) on_tile(proj[i]);
            return;
        }
        if (tiles == 1 || whole.pick == gpu_plan::Pick::bf16_twin_wide) {
            // One launch of a 16-output block build for all n projections, each from its own block on, writing only their outputs.
            TileCall c{};
            unsigned at = 0;
            for (size_t i = 0; i < n; ++i) {
                c.w[i] = proj[i].w, c.y[i] = proj[i].y, c.nout[i] = proj[i].nout, c.start[i] = at;
                at += (unsigned)((proj[i].nout + 15) / 16);
            }
            c.nproj = (unsigned)n, c.nin = nin, c.nrows = rows, c.add = add;
            const void* xin = tiles == 1 ? (const void*)x : brain_twin(x, nin, rows, tiles, keep);
            const auto kept = kept_;
            const Kernel k = kernel_of(whole);
            launch(took(whole), k, at, 1, Args(c, xin), 1, k == kBF16Cols1Half ? kBF16ColsThreads / 2 : kBF16ColsThreads);
            kept_ = kept;
            for (size_t i = 0; i < n; ++i) forget_written(proj[i].y, size_mul(proj[i].nout, rows));
            return;
        }
        // A narrow row launches a projection at a time, and a projection whose own blocks take the wide build takes it alone.
        const void* xs = brain_twin(x, nin, rows, tiles, keep);
        const unsigned long long per = kBF16PipeThreads / 32;
        for (size_t i = 0; i < n; ++i) {
            unsigned long long no = proj[i].nout, w16 = (no + 15) / 16;
            const Ruled r = n == 1 ? whole : ask(gpu_plan::Op::bf16_columns, kBF16ColRows, bf16_call(rows, nin, no, w16, 1));
            if (r.pick == gpu_plan::Pick::bf16_twin_wide) {
                brain_columns(proj + i, 1, x, keep, nin, rows, add);
                continue;
            }
            if (!r.id) {
                on_tile(proj[i]);
                continue;
            }
            launch_writing(took(r), {{proj[i].y, size_mul(no, rows)}}, kernel_of(r), (unsigned)((w16 + per - 1) / per), 1, Args(proj[i].w, xs, proj[i].y, ni, no, nr, add), 1, kBF16PipeThreads);
        }
    }
    // The host's copy of the grouped one-row F32 product's call (kernels/f32.gpu, ExactGroup), field for field.
    struct ExactGroup {
        const uint8_t* w[6];
        float* y[6];
        const float* x[6];
        unsigned long long nout[6];
    };
    static_assert(sizeof(ExactGroup) == 192 && offsetof(ExactGroup, x) == 96 && offsetof(ExactGroup, nout) == 144, "ExactGroup is the kernel's layout");
    // The host's copy of the normed products' items (kernels/f32.gpu, NormItems), field for field, and the widest row its shared memory holds.
    struct NormItems {
        const unsigned char* W[3];
        float* Y[3];
        const float *src0[3], *src1[3], *w;
        unsigned groups, dim, split;
        float eps;
        unsigned long long st[3], st2[3];
    };
    static_assert(sizeof(NormItems) == 168 && offsetof(NormItems, eps) == 116 && offsetof(NormItems, st2) == 144, "NormItems is the kernel's layout");
    // The most rows the grouped and normed one-row products take a row a block (exact_group, norm_inside), a verify's; more rows take the products that share weight loads across rows.
    static constexpr size_t kGroupRows = 8;
    static constexpr size_t kNormWidth = 8192;
    static constexpr size_t kNormHeldSteps = 9;   // kernels/f32.gpu, llmx_matmul_normed_f32's held forms
    // The host's copy of the tile kernel's call (kernels/int16.gpu, TileCall), field for field.
    static constexpr size_t kTileProj = 6;   // kernels/int16.gpu, kTileProj
    struct TileCall {
        const uint8_t* w[kTileProj];
        float* y[kTileProj];
        unsigned long long nout[kTileProj];
        unsigned start[kTileProj];
        unsigned nproj, pad0;
        unsigned long long nin, nrows;
        int add;
        unsigned kper, parts, pad1;
        float* partials;
        unsigned xrow, xblock;
        const void* xs;
        const float* f[kTileProj];
    };
    static_assert(sizeof(TileCall) == 280 && offsetof(TileCall, nin) == 176 && offsetof(TileCall, partials) == 208 && offsetof(TileCall, xblock) == 220 && offsetof(TileCall, xs) == 224 && offsetof(TileCall, f) == 232,
                  "TileCall is the kernel's layout");
    // The host's copy of a column call (kernels/f32.gpu, ColsCall), field for field.
    struct ColsCall {
        const uint8_t* w[3];
        float* y[3];
        unsigned long long nout[3];
        unsigned start[4];
    };
    static_assert(sizeof(ColsCall) == 88 && offsetof(ColsCall, nout) == 48 && offsetof(ColsCall, start) == 72, "ColsCall is the kernel's layout");
    // The column builds' shapes (kernels/f32.gpu, LLMX_COLS), the few-row build's then the many-row build's: outputs and rows a wave, waves a block, and the most powers of two of waves that split a block's rows; wave32's, then wave64's.
    struct ColsShape {
        unsigned outputs, rows, waves, split;
    };
    static constexpr ColsShape kColsShapes[2][2] = {{{2, 2, 4, 2}, {4, 2, 8, 3}}, {{2, 4, 4, 2}, {1, 8, 4, 2}}};
    // A grid type's builds (kernels/f32.gpu, f8_cols), which CUDA alone has: every wave of a block takes outputs, and the rows past a wave's take more blocks.
    static constexpr ColsShape kColsGridShapes[2] = {{2, 2, 8, 0}, {1, 4, 8, 0}};
    // Rows of X on a type's column builds for up to three projections of one input in one launch, each output the bits of its one-row product (kernels/f32.gpu, exact_cols), counted under the row that took them.
    // The few-row build takes calls up to its block's rows, the many-row build the rest; a block's waves split the rows by the fewest powers of two that hold them, the others taking more outputs.
    void exact_columns(const TypeKernels& kinds, const Ruled& rule, const Proj* proj, size_t n, const float* x, size_t nin, size_t nbatch, int add, const WeightView* scaled = nullptr) {
        const unsigned wave = dev_.caps.subgroup_size;
        const ColsShape* shapes = kinds.scaled == Scaled::grid ? kColsGridShapes : kColsShapes[wave == 32 ? 0 : 1];
        const bool many = nbatch > (size_t(shapes[0].rows) << shapes[0].split);
        const ColsShape& c = shapes[many];
        unsigned ls = 0;
        while (ls < c.split && (size_t(c.rows) << ls) < nbatch) ++ls;
        const size_t per = size_t(c.waves >> ls) * c.outputs, block_rows = size_t(c.rows) << ls;
        ColsCall call{};
        for (size_t m = 0; m < n; ++m) {
            call.w[m] = proj[m].w, call.y[m] = proj[m].y, call.nout[m] = proj[m].nout;
            call.start[m + 1] = call.start[m] + (unsigned)((proj[m].nout + per - 1) / per);
        }
        for (size_t m = n; m < 3; ++m) call.start[m + 1] = call.start[n];
        unsigned long long ni = nin, nr = nbatch;
        Args args(call, x, ni, nr, ls, add);
        if (scaled) put_scales(args, kinds, *scaled);
        const Proj& p1 = proj[n > 1 ? 1 : 0];
        const Proj& p2 = proj[n > 2 ? 2 : 0];
        launch_writing(took(rule), {{proj[0].y, size_mul(proj[0].nout, nbatch)}, {p1.y, size_mul(p1.nout, nbatch)}, {p2.y, size_mul(p2.nout, nbatch)}}, static_cast<Kernel>(kinds.cols + (many ? 1 : 0)),
                       call.start[3], (unsigned)((nbatch + block_rows - 1) / block_rows), args, 1, c.waves * wave);
    }
    // The host's copy of a routed tile call's groups (kernels/int16.gpu, TileGroups), field for field.
    struct TileGroups {
        const unsigned* tab;
        unsigned long long order0, per, first;
        unsigned long long stride[3];
    };
    static_assert(sizeof(TileGroups) == 56 && offsetof(TileGroups, stride) == 32, "TileGroups is the kernel's layout");
    // The host's copy of the twin's layout (kernels/f32.gpu, TwinMap), field for field.
    struct TwinMap : NoPointers {
        static constexpr unsigned kRegions = 8;
        unsigned regions, blocks, shift, magic_lo, magic_hi;
        unsigned first[kRegions], base[kRegions], pad[kRegions];
        unsigned total;
        bool flat() const { return regions == 1 && !pad[0]; }
        // Two maps of every row row after row lie alike however their values divide into rows.
        bool operator==(const TwinMap& o) const { return flat() && o.flat() ? total == o.total : std::memcmp(this, &o, sizeof(TwinMap)) == 0; }
        // Where row b's block 0 lies, and the blocks from one row to the next and from one block to the next.
        void locate(size_t b, size_t& at, unsigned& row, unsigned& block) const {
            unsigned g = 0;
            for (unsigned i = 1; i < regions; ++i) g = b >= first[i] ? i : g;
            row = pad[g] ? 1 : blocks;
            block = pad[g] ? pad[g] : 1;
            at = base[g] + (b - first[g]) * row;
        }
    };
    static_assert(sizeof(TwinMap) == 120 && offsetof(TwinMap, pad) == 84 && offsetof(TwinMap, total) == 116, "TwinMap is the kernels' layout");
    // The twin's layout from each run's kernel: rows on the row builds (generated rows and short prompts) row after row, a tile prompt's rows block-major and padded to an odd multiple of 4 (docs/src/backends-gpu.md).
    // It moves where a value lies, never the value; without a prompt's run, or past the map's regions, every row lies row after row.
    TwinMap twin_map(RowRuns runs, size_t rows, size_t nin) const {
        TwinMap m{};
        m.blocks = (unsigned)(nin / 32);
        size_t total = 0, begin = 0;
        unsigned n = 0;
        bool major = false;
        for (size_t r = 0; r < runs.n && begin < rows; ++r) {
            const size_t end = std::min(runs.runs[r].end, rows);
            const bool tile = !on_rows(runs.runs[r].extent);
            if (end <= begin) continue;
            if (n && (m.pad[n - 1] != 0) == tile) {
                if (tile) total -= size_t(m.pad[n - 1]) * m.blocks;
            } else {
                if (n == TwinMap::kRegions) {
                    major = false;
                    break;
                }
                m.first[n] = (unsigned)begin;
                m.base[n] = (unsigned)total;
                ++n;
            }
            const size_t height = end - m.first[n - 1];
            m.pad[n - 1] = tile ? (unsigned)((((height + 3) >> 2) | 1) << 2) : 0;
            total += tile ? size_t(m.pad[n - 1]) * m.blocks : (end - begin) * m.blocks;
            major = major || tile;
            begin = end;
        }
        m.regions = n;
        if (!major || begin != rows) {
            m = TwinMap{};
            m.regions = 1;
            m.blocks = (unsigned)(nin / 32);
            total = rows * (nin / 32);
        }
        if (total >= 0x80000000ull || rows * (nin / 32) >= 0x80000000ull) throw std::runtime_error(Api::prefix + "a twin of 2^31 blocks or more");
        m.total = (unsigned)total;
        // A block's row from its number, by a multiply and a shift: with 2^(L-1) < blocks <= 2^L, magic = ceil(2^(32 + L) / blocks) is exact for every block number below 2^32, and a number below 2^31 times it stays below 2^64.
        if (!m.flat() && m.blocks) {
            unsigned l = 0;
            while ((1ull << l) < m.blocks) ++l;
            m.shift = 32 + l;
            const unsigned long long magic = ((1ull << m.shift) + m.blocks - 1) / m.blocks;
            m.magic_lo = (unsigned)magic;
            m.magic_hi = (unsigned)(magic >> 32);
        }
        return m;
    }
    // The host's copy of the row kernel's call (kernels/int16.gpu, RowCall), field for field.
    struct RowCall {
        const uint8_t* w[3];
        float* y[3];
        unsigned long long nout[3];
        unsigned long long start[2];   // projections 1 and 2; projection 0 starts at row 0
        unsigned long long total;
        unsigned nproj;
        unsigned cluster;
        const float* f[3];
    };
    // 128 bytes at most: at 136 ptxas held llmx_q6_k_rows16_8 to 128 registers on sm_86 and spilled (docs/src/backends-gpu.md).
    static_assert(sizeof(RowCall) == 128 && offsetof(RowCall, start) == 72 && offsetof(RowCall, nproj) == 96 && offsetof(RowCall, cluster) == 100 && offsetof(RowCall, f) == 104, "RowCall is the kernel's layout");
    // The host's copy of a list launch's calls (kernels/int16.gpu, RowList): call c from block start[c - 1], an unused call starting at the grid's end.
    static constexpr size_t kListCalls = 4;
    struct RowList {
        RowCall c[kListCalls];
        const void* q[kListCalls];
        const float* dx[kListCalls];
        unsigned start[kListCalls - 1];
    };
    static_assert(sizeof(RowList) == 592 && offsetof(RowList, q) == 512 && offsetof(RowList, dx) == 544 && offsetof(RowList, start) == 576, "RowList is the kernel's layout");
    // The host's copy of the convolution a one-column row kernel's store runs (kernels/int16.gpu, ConvCols): its weights, the view's ring, the output row and the view's length.
    struct ConvStore {
        const float* w;
        float* ring;
        float* out;
        unsigned C, T, R, len;
        float divisor;
        int accumulate;
    };
    static_assert(sizeof(ConvStore) == 48 && offsetof(ConvStore, C) == 24 && offsetof(ConvStore, divisor) == 40, "ConvStore is the kernel's layout");
    // The convolution conv_in_store hands the next product, and whether a launch ran it.
    const ConvStore *conv_store_ = nullptr, *combine_store_ = nullptr;
    bool conv_stored_ = false;
    // The lanes a row takes in the row kernel: a wave for Q8_0, else the power of two covering the row's lane units (kernels/int16.gpu, KRaw's Lane), at most the wave.
    // Q4_K and Q5_K take at most the profile's k45_row_lanes, as the Vulkan row plan has it; the width and type alone decide, so a row keeps its bits in every build.
    unsigned row_cluster(const TwinKernels& tk, size_t nin) const {
        const unsigned wave = dev_.caps.subgroup_size;
        if (!tk.row_lanes) return wave;
        const size_t units = nin / tk.block_values * tk.row_lanes;
        unsigned cl = 1;
        while (cl < wave && cl < units) cl *= 2;
        if (tk.k45) cl = std::min(cl, std::max(8u, (unsigned)dev_.profile.k45_row_lanes));
        // A lane holding several units takes their share of the lanes: MXFP4's row covers at least four units, so its cluster is at least two lanes.
        return cl / tk.row_chains;
    }
    // A row's lane form: in the F16 class the quarter form where its lane units fill the cluster's steps fuller than one lane a block, else one lane (docs/src/backends-gpu.md).
    // The int8 class takes one lane a block at every width, measured faster there; like row_cluster the form reads the row's width, type and class alone, so a dense row and a routed entry keep one order.
    const TwinKernels& row_form(const TwinKernels& tk, size_t nin, bool int8) const {
        if (!tk.quarter || int8) return tk;
        const auto fill = [&](const TwinKernels& f, size_t& span) {
            const size_t units = nin / f.block_values * f.row_lanes, cl = row_cluster(f, nin);
            span = (units + cl - 1) / cl * cl;
            return units;
        };
        size_t one_span, quarter_span;
        const size_t one_units = fill(tk, one_span), quarter_units = fill(*tk.quarter, quarter_span);
        return quarter_units * one_span > one_units * quarter_span ? *tk.quarter : tk;
    }
    // The host's copies of the routed calls (kernels/int16.gpu, RoutedCall, and kernels/f32.gpu, RoutedExact), field for field.
    struct RoutedCall {
        RowCall c;
        unsigned long long stride[3];
        const unsigned* ids;
        unsigned long long first, per, n_expert;
    };
    static_assert(sizeof(RoutedCall) == 184 && offsetof(RoutedCall, ids) == 152 && offsetof(RoutedCall, n_expert) == 176, "RoutedCall is the kernel's layout");
    // The host's copy of llmx_l2_clip's argument (kernels/f32.gpu, ClipArgs), field for field.
    struct ClipItem {
        float* x;
        const float* scale;
        const float* row_scale;
        unsigned long long stride;
        unsigned dim, heads;
        float threshold;
        unsigned pad;
    };
    struct ClipArgs {
        ClipItem item[kClipItems];
        unsigned n, pad;
    };
    static_assert(sizeof(ClipItem) == 48 && offsetof(ClipItem, threshold) == 40 && offsetof(ClipArgs, n) == 48 * kClipItems, "ClipArgs is the kernel's layout");
    // The host's copy of kernels/f32.gpu's ExpertStacks, field for field: each stack's ring entries and slots, and its expert's 16-byte units.
    struct ExpertStacks {
        const void* ring[3];
        void* dst[3];
        unsigned long long stride[3];
    };
    static_assert(sizeof(ExpertStacks) == 72 && offsetof(ExpertStacks, dst) == 24 && offsetof(ExpertStacks, stride) == 48, "kernels/f32.gpu's ExpertStacks");
    // The exchange words the kernels and the reader share (ExpertRing): a half's 64-bit ticket first, so hold_wait reads it in place.
    static_assert(ExpertRing::kAlign % 2 == 0 && ExpertRing::kPairs % 2 == 0 && ExpertRing::kTicket == 0 && ExpertRing::kPulls == 2 && ExpertRing::kTag == 3,
                  "kernels/f32.gpu's llmx_expert_wave and llmx_expert_pull exchange words");
    // The host's copies of the fused moe_step's calls (kernels/f32.gpu, MfRoute, and kernels/int16.gpu, MfGateUpS and MfDown), field for field.
    // The host's copy of llmx_delta_step's argument (kernels/f32.gpu, DeltaStepArgs), field for field.
    struct DeltaStepArgs {
        float* o;
        const float* x;
        const float* cw;
        const float* mixed;
        const uint8_t* wa;
        const uint8_t* wb;
        float* ao;
        float* bo;
        const float* a;
        const float* dt_bias;
        float* st;
        const unsigned* tab;
        const float* z;
        const float* nw;
        unsigned* counter;
        unsigned C, k_heads, v_heads, E;
        unsigned long long slot, carried;
        float scale, eps, neps;
        unsigned pad;
        void* tq;
        float* td;
        void* ts;
        int tlevel, major;
        TwinMap tm;
        unsigned kd, vd;
        const int8_t* xq;
        const float* xd;
        unsigned form, sig;
    };
    static_assert(offsetof(DeltaStepArgs, slot) == 136 && offsetof(DeltaStepArgs, tq) == 168 && offsetof(DeltaStepArgs, tm) == 200 && offsetof(DeltaStepArgs, kd) == 320 &&
                      offsetof(DeltaStepArgs, xq) == 328 && offsetof(DeltaStepArgs, form) == 344 && offsetof(DeltaStepArgs, sig) == 348 && sizeof(DeltaStepArgs) == 352,
                  "DeltaStepArgs is the kernel's layout");
    struct StepRoute {
        const uint8_t* w;
        const float* x;
        float* scores;
        unsigned long long nin, nout;
        const uint8_t* gw;
        float* rg;
        uint8_t* hq;
        float* hd;
        unsigned long long hblocks;
        unsigned* ids;
        float* weights;
        unsigned n_expert, k;
        int normalize;
        unsigned wide;   // h's twin at int16, the f16 class's, rather than int8
        unsigned* counter;
        unsigned rows, pad;
    };
    static_assert(offsetof(StepRoute, rows) == 120 && offsetof(StepRoute, wide) == 108 && offsetof(StepRoute, gw) == 40 && offsetof(StepRoute, ids) == 80 && offsetof(StepRoute, n_expert) == 96 && offsetof(StepRoute, counter) == 112 && sizeof(StepRoute) == 128,
                  "StepRoute is the kernel's layout");
    static_assert(std::has_unique_object_representations_v<StepRoute>, "StepRoute has no padding, so its bytes in a run's key are all set");
    struct StepUp {
        RoutedCall rc;
        const uint8_t* q;
        const float* dx;
        unsigned long long nin;
        float* act;
        uint8_t* aq;
        float* ad;
        RowCall sc;
        const uint8_t* sq;
        const float* sdx;
        unsigned long long snin;
        float* sact;
        const float* rg;
        uint8_t* stq;
        float* std_;
        unsigned rows, typed;
    };
    static_assert(offsetof(StepUp, q) == 184 && offsetof(StepUp, act) == 208 && offsetof(StepUp, sc) == 232 && offsetof(StepUp, sq) == 360 && offsetof(StepUp, sact) == 384 &&
                      offsetof(StepUp, std_) == 408 && sizeof(StepUp) == 424,
                  "StepUp is the kernel's layout");
    struct StepDown {
        RoutedCall rc;
        const uint8_t* aq;
        const float* ad;
        unsigned long long nin;
        const float* weights;
        float* y;
        unsigned k, typed;
        RowCall sc;
        const uint8_t* sq;
        const float* sdx;
        unsigned long long snin;
        const float* y0;
        unsigned long long y0s;
    };
    static_assert(offsetof(StepDown, aq) == 184 && offsetof(StepDown, weights) == 208 && offsetof(StepDown, k) == 224 && offsetof(StepDown, sc) == 232 && offsetof(StepDown, sq) == 360 &&
                      offsetof(StepDown, y0) == 384 && sizeof(StepDown) == 400,
                  "StepDown is the kernel's layout");
    static_assert(std::has_unique_object_representations_v<StepDown>, "StepDown has no padding, so its bytes in a run's key are all set");
    struct StepRouteG {
        StepRoute r;
        unsigned* tab;
        unsigned* order;
        unsigned max_groups, chunk;
    };
    static_assert(offsetof(StepRouteG, tab) == 128 && offsetof(StepRouteG, order) == 136 && offsetof(StepRouteG, max_groups) == 144 && offsetof(StepRouteG, chunk) == 148 &&
                      sizeof(StepRouteG) == 152 && std::has_unique_object_representations_v<StepRouteG>,
                  "StepRouteG matches MfRouteG");
    struct StepUpG {
        const uint8_t* wg;
        const uint8_t* wu;
        const uint8_t* swg;
        const uint8_t* swu;
        const uint8_t* hq;
        const float* hd;
        const unsigned* tab;
        const unsigned* order;
        const float* rg;
        float* g_out;
        float* u_out;
        float* act;
        float* sg_out;
        float* su_out;
        float* sact;
        unsigned long long g_stride;
        unsigned long long u_stride;
        unsigned ff, k;
    };
    static_assert(offsetof(StepUpG, g_stride) == 120 && offsetof(StepUpG, u_stride) == 128 && offsetof(StepUpG, ff) == 136 && offsetof(StepUpG, k) == 140 &&
                      sizeof(StepUpG) == 144 && std::has_unique_object_representations_v<StepUpG>,
                  "StepUpG matches MfUpG");
    struct StepDownG {
        const uint8_t* wd;
        const uint8_t* swd;
        const float* act;
        const float* sact;
        const unsigned* tab;
        const unsigned* order;
        float* moe_out;
        float* sh_out;
        unsigned ff, nin;
    };
    static_assert(offsetof(StepDownG, ff) == 64 && offsetof(StepDownG, nin) == 68 && sizeof(StepDownG) == 72 && std::has_unique_object_representations_v<StepDownG>, "StepDownG matches MfDownG");
    struct RoutedExact {
        const unsigned* ids;
        unsigned long long first, per, n_expert, expert_bytes;
    };
    static_assert(sizeof(RoutedExact) == 40 && offsetof(RoutedExact, expert_bytes) == 32, "RoutedExact is the kernel's layout");
    // A routed call's `nrows` token rows, k entries each, in stretches by kernel: prompt rows from the role's `tile_from` on the routed tile, the rest on the row builds.
    // X holds a row a token, or for the down a row an entry.
    void routed_runs(const Projection* proj, size_t nproj, CSlice X, size_t nin, size_t nrows, const Routing& routing, bool down, RowRuns runs, Dtype dtype) {
        widen(nrows);
        const size_t k = routing.k, per = down ? 1 : k;
        const auto stretch = [&](size_t first, size_t count, bool tile) {
            Projection at[3];
            for (size_t p = 0; p < nproj; ++p) at[p] = proj[p], at[p].out = {proj[p].out.buffer, proj[p].out.offset + first * k * proj[p].rows};
            const Routing r{{routing.ids.buffer, routing.ids.offset + first * k}, routing.weights, k, routing.n_expert};
            const size_t xfirst = per == 1 ? first * k : first, xrows = per == 1 ? count * k : count;
            routed(at, nproj, {X.buffer, X.offset + xfirst * nin}, nin, xrows, count * k, r, per, dtype, tile);
        };
        if (!runs.n) return stretch(0, nrows, false);
        const TypeKernels* kinds = type_kernels(proj[0].weight.type);
        const size_t from = kinds && kinds->twin && integer(proj, nproj, dtype) ? kinds->twin->tile_from[down][dtype == Dtype::int8] : SIZE_MAX;
        for_each_run(nrows, runs, [from](const RowRun& r) { return r.extent >= from; }, stretch);
    }
    // A routed projection's first row's byte offset in its expert's matrix and the matrices' stride, a window of `rows` rows from `first` in matrices of `pitch` rows when given.
    // A factor a projection or an expert scales whole matrices, so a window keeps it; an F8_E4M3 grid's scales follow rows and do not.
    std::pair<size_t, size_t> window(const Projection& p, size_t nin) const {
        const uint32_t t = p.weight.type;
        if (!p.first && !p.pitch) return {0, quant::row_bytes(t, nin, p.rows)};
        if (t == quant::GGML_TYPE_F8_E4M3 || p.first > p.pitch || p.rows > p.pitch - p.first)
            throw std::runtime_error(Api::prefix + "an expert row window outside its matrix, or over an F8_E4M3 grid");
        return {quant::row_bytes(t, nin, p.first), quant::row_bytes(t, nin, p.pitch)};
    }
    // The routed row builds' call over the stacks of `proj`, `per` entries a twin row, from entry 0.
    RoutedCall routed_call(const Projection* proj, size_t nproj, size_t nin, const TwinKernels& rk, const unsigned* ids, size_t per, size_t n_expert) const {
        RoutedCall c{};
        for (size_t p = 0; p < nproj; ++p) {
            c.c.w[p] = bytes(proj[p].weight.data) + window(proj[p], nin).first;
            c.c.y[p] = f32(proj[p].out);
            c.c.nout[p] = proj[p].rows;
            c.c.f[p] = scales(proj[p].weight);
            if (p) c.c.start[p - 1] = c.c.total;
            c.c.total += proj[p].rows;
            c.stride[p] = window(proj[p], nin).second;
        }
        c.c.nproj = (unsigned)nproj;
        c.c.cluster = row_cluster(rk, nin);
        c.ids = ids;
        c.per = per;
        c.n_expert = n_expert;
        return c;
    }
    void routed(const Projection* proj, size_t nproj, CSlice X, size_t nin, size_t xrows, size_t entries, const Routing& routing, size_t per, Dtype dtype, bool tile) {
        const uint32_t type = proj[0].weight.type;
        const TypeKernels& kinds = check_weight(proj[0].weight, nin, "expert matrix", routing.n_expert);
        span(*routing.ids.buffer, routing.ids.offset * sizeof(float), size_mul(entries, sizeof(float)));
        for (size_t p = 0; p < nproj; ++p) {
            if (proj[p].weight.type != type) throw std::runtime_error(Api::prefix + "routed projections of different types");
            check_weight(proj[p].weight, nin, "expert matrix", routing.n_expert);
            check_grid(proj[p].weight, nin, proj[p].rows, routing.n_expert);
            const size_t pitch = proj[p].pitch ? proj[p].pitch : proj[p].rows;
            span(*proj[p].weight.data.buffer, proj[p].weight.data.offset * sizeof(float), quant::row_bytes(type, nin, size_mul(routing.n_expert, pitch)));
            span(*proj[p].out.buffer, proj[p].out.offset * sizeof(float), size_mul(size_mul(entries, proj[p].rows), sizeof(float)));
            if (as_gpu<Api>(*proj[p].out.buffer).host_ptr()) throw std::runtime_error(Api::prefix + "a routed product into host memory");
        }
        const unsigned* ids = (const unsigned*)f32(routing.ids);
        unsigned long long ni = nin;
        if (integer(proj, nproj, dtype)) {
            const bool int8 = dtype == Dtype::int8;
            const int form = !int8 ? 0 : nin / 32 % 2 ? 1 : 2;
            const TwinKernels& rk = row_form(*kinds.twin, nin, int8);
            half_span(form, xrows, nin);
            auto [q, d, xs] = twin_of(X, xrows, nin, int8, twin_map({}, xrows, nin), tile && rk.tile_sums);
            RoutedCall c = routed_call(proj, nproj, nin, rk, ids, per, routing.n_expert);
            const size_t clusters = dev_.caps.subgroup_size / c.c.cluster;
            // A half-block call of at most one entry an expert takes the one-column build an entry, which needs no grouping, where that build fills its steps: one under two spans of blocks, kSteps from four (kernels/int16.gpu).
            const size_t blocks = nin / 32, sub = dev_.caps.subgroup_size;
            const bool one_entry = rk.routed[form] == kRoutedHalf8 && entries <= routing.n_expert && (blocks < sub || blocks >= 2 * sub);
            // The paired build reads two equal projections and at most two entries of one expert.
            const auto pair_rows = [&](bool two) -> Ruled {
                if (rk.routed[form] != kRouted16 || nproj != 2 || c.c.nout[0] != c.c.nout[1]) return {};
                const Ruled r = ask(gpu_plan::Op::routed_rows, kRoutedRows, {{(int)type, (int)type, kAnyT}, entries, nin, c.c.total, 2});
                if (r.pick != gpu_plan::Pick::q8_routed_pair) return {};
                if (two) return r;
                fell_back(Fallback::pair_group, [] { return std::string(); });
                return {};
            };
            if (tile && routing.n_expert <= gpu_shape::kGroupExperts) {
                // A prompt's entries in groups of up to 64 of one expert, each group a block row of the routed tile over its expert's rows (kernels/int16.gpu, TileGroups); the tile never splits, so each entry's sums are its own.
                const unsigned chunk = kTileRows, groups = (unsigned)((entries + chunk - 1) / chunk + std::min(routing.n_expert, entries));
                unsigned* tab = moe_group_tab(ids, (unsigned)entries, (unsigned)routing.n_expert, groups, chunk);
                const size_t nblk = nin / 32;
                if (nblk * kTileOut * 34 + 64 > 0xffffffffull || (xrows * nblk) * 32 * (int8 ? 1 : 2) > 0xffffffffull)
                    throw std::runtime_error(Api::prefix + "a routed tile's rows are too wide for its 32-bit offsets");
                TileCall t{};
                TileGroups tg{tab, 4ull * groups, per, 0, {}};
                size_t gx = 0;
                for (size_t p = 0; p < nproj; ++p) {
                    t.w[p] = c.c.w[p];
                    t.y[p] = c.c.y[p];
                    t.nout[p] = proj[p].rows;
                    t.f[p] = c.c.f[p];
                    t.start[p] = (unsigned)gx;
                    gx += (proj[p].rows + kTileOut - 1) / kTileOut;
                    tg.stride[p] = c.stride[p];
                }
                t.nproj = (unsigned)nproj;
                t.nin = nin;
                t.kper = (unsigned)nblk;
                t.parts = 1;
                t.xrow = (unsigned)nblk;
                t.xblock = 1;
                t.xs = xs;
                // A group runs in one build by its entries: thin or stream up to 8 (Q8_0's to 16), narrow up to 16, a K-type's mid up to 32, the 64-row tile past; a type's 8-bit narrow, or narrow and mid, builds are streams.
                // Where stream_narrow is set the 8-bit stream also runs the narrow range; the other builds' workgroups return at once, and the thin build takes four output tiles a workgroup, a thread an output.
                const Kernel thin = int8 ? kKernels : kinds.twin->routed_thin;
                using Ranges = typename TwinKernels::Ranges;
                const unsigned narrow = int8 && kinds.twin->ranges != Ranges::tiles ? kStreamLanes : kThreads, mid = int8 && kinds.twin->ranges == Ranges::both ? kStreamLanes : kThreads;
                const std::pair<Kernel, unsigned> builds[5] = {{kinds.twin->routed_tile[int8], kThreads}, {kinds.twin->routed_mid[int8], mid}, {int8 && kinds.twin->stream_narrow ? kKernels : kinds.twin->routed_narrow[int8], narrow},
                                                               {thin, kThreads}, {int8 ? kinds.twin->routed_stream : kKernels, kStreamLanes}};
                // A gfx12 device runs the 16-bit Q4_K groups of every size on its matrix unit in place of the generic builds, with their bits (docs/DEVICE-TUNING.md, gfx12 matrix tile).
                const Ruled mat_rule = !int8 && kinds.twin->routed_tile[0] == kRoutedTileQ4K16 && kernels_[kRoutedTileQ4K16Mat] && route_only_.empty()
                    ? plan(gpu_plan::Op::routed_tile, kRoutedTileRows, {{kQ4KT, kAnyT, kAnyT}, entries, nin, gx * kTileOut, nproj}) : Ruled{};
                const bool mat = mat_rule.pick == gpu_plan::Pick::routed_mat_tile;
                for (size_t first = 0; mat && first < groups; first += kGridY) {
                    tg.first = first;
                    const Args args(t, tg, q, d);
                    launch(mat_rule, kRoutedTileQ4K16Mat, (unsigned)gx, (unsigned)std::min<size_t>(kGridY, groups - first), args, 1, kThreads);
                }
                for (const auto& [kernel, threads] : builds)
                    for (size_t first = 0; !mat && kernel != kKernels && first < groups && (route_only_.empty() || std::strstr(kKernelNames[kernel], route_only_.c_str())); first += kGridY) {
                        tg.first = first;
                        const Args args(t, tg, q, d);
                        launch(kernel, (unsigned)(kernel == thin ? (gx + 3) / 4 : gx), (unsigned)std::min<size_t>(kGridY, groups - first), args, 1, threads);
                    }
            } else if (rk.groups(entries, routing.n_expert, int8) && routing.n_expert <= gpu_shape::kGroupExperts && !one_entry) {
                // One expert's entries a group of the narrowest grouped build that holds their average, up to 8, each column the bits of its one-column product.
                const size_t touched = std::min(routing.n_expert, entries), average = (entries + touched - 1) / touched;
                const int width = average <= 2 ? 0 : average <= 4 ? 1 : 2;
                unsigned chunk = 2u << width, groups = (unsigned)((entries + chunk - 1) / chunk + touched);
                unsigned* tab = moe_group_tab(ids, (unsigned)entries, (unsigned)routing.n_expert, groups, chunk);
                unsigned long long order0 = 4ull * groups;
                Ruled rule = pair_rows(width == 0);
                if (rk.routed[form] == kRouted16 && nproj == 1 && per == 1)
                    rule = ask(gpu_plan::Op::routed_rows, kRoutedRows, {{(int)type, kAnyT, kAnyT}, entries, nin, c.c.total});
                const bool pair = rule.pick == gpu_plan::Pick::q8_routed_pair, halves = rule.pick == gpu_plan::Pick::q8_routed_short;
                const Kernel kernel = pair ? kRoutedQ8Pair : halves ? static_cast<Kernel>(kRoutedQ8Short2 + width) : rk.grouped[form][width];
                const size_t wave_rows = 2 * rows_per_block_ * (halves || pair ? 2 : clusters);
                (void)took(rule);
                for (size_t first = 0; first < groups; first += kGridY) {
                    c.first = first;
                    const Args args(c, tab, order0, q, d, ni);
                    launch(rule, kernel, (unsigned)((c.c.total + wave_rows - 1) / wave_rows), (unsigned)std::min<size_t>(kGridY, groups - first), args);
                }
            } else {
                // Calls below the grouped builds' break-even take the one-column build an entry, as do one_entry's; a Q8_0 one asks routed_rows for the walk, the half-block build's single steps and the short rows of one projection an input row.
                (void)pair_rows(false);
                Kernel kernel = rk.routed[form];
                Ruled rule;
                size_t wave_rows = block_rows(kernel, rk.two_rows[form][0], c.c.cluster, ni, size_mul(c.c.total, entries), &rule);
                if (kernel == kRouted16 || kernel == kRoutedHalf8) {
                    const uint32_t flags = (int8 ? gpu_plan::kInt8 : 0) | (outputs(size_mul(c.c.total, entries)) & gpu_plan::kManyOutputs) | (blocks < sub ? gpu_plan::kShortRow : 0);
                    rule = ask(gpu_plan::Op::routed_rows, kRoutedRows, {{(int)type, kAnyT, kAnyT}, entries, nin, c.c.total, 1, flags});
                    if (rule.pick == gpu_plan::Pick::q8_routed_short && (nproj != 1 || per != 1)) rule = {};
                    if (rule.pick == gpu_plan::Pick::q8_routed_short) kernel = kRoutedQ8Short;
                    if (rule.pick == gpu_plan::Pick::q8_step1) kernel = kRoutedHalf8s1;
                    if (rule.pick == gpu_plan::Pick::q8_walk) {
                        const unsigned h = gpu_shape::walk_passes(dev_.caps.subgroup_size, nin);
                        kernel = h == 2 ? kRouted16Walk2 : h == 3 ? kRouted16Walk3 : kRouted16Walk5, wave_rows = walk_rows(size_mul(c.c.total, entries));
                    }
                }
                (void)took(rule);
                for (size_t first = 0; first < entries; first += kGridY) {
                    c.first = first;
                    const Args args(c, q, d, ni);
                    launch(rule, kernel, (unsigned)((c.c.total + wave_rows - 1) / wave_rows), (unsigned)std::min(kGridY, entries - first), args);
                }
            }
            record_matrix_path(int8 ? MatrixPath::block_int8 : MatrixPath::block_int16);
            for (size_t p = 0; p < nproj; ++p) forget_written(c.c.y[p], proj[p].rows * entries);
            return;
        }
        const float* x = f32(X);
        for (size_t p = 0; p < nproj; ++p) {
            const auto [offset, stride] = window(proj[p], nin);
            const uint8_t* w = bytes(proj[p].weight.data) + offset;
            float* y = f32(proj[p].out);
            unsigned long long no = proj[p].rows;
            RoutedExact r{ids, 0, per, routing.n_expert, stride};
            // An entry's outputs a wave each, as the one-row product takes them (kernels/f32.gpu, exact_wave).
            const size_t per = kThreads / dev_.caps.subgroup_size * kinds.outputs;
            for (; r.first < entries; r.first += kGridY) {
                Args args(w, x, y, ni, no, r);
                put_scales(args, kinds, proj[p].weight, routing.n_expert);
                launch_writing({{y, size_mul(proj[p].rows, entries)}}, kinds.routed, (unsigned)((proj[p].rows + per - 1) / per), (unsigned)std::min<size_t>(kGridY, entries - r.first), args);
            }
        }
        record_matrix_path(MatrixPath::f32);
    }
    // Points twin_slot_ at the twin of x's `blocks` blocks under `map`, with its half sums where `sums` asks: true where a kept twin holds it, which becomes the newer, false where a fresh slot waits for its build.
    bool find_twin(const float* x, size_t blocks, bool int8, const TwinMap& map, bool sums, size_t need) {
        want_twin_ = int8 ? 2 : 1;
        for (int i = 0; i < 2; ++i)
            if (serves_whole(kept_[i], x, blocks, int8, map, sums)) {
                if (i == 1) std::swap(kept_[0], kept_[1]);
                twin_slot_ = kept_[0].slot;
                return true;
            }
        if (sole_.x && x < sole_.x + sole_.values && sole_.x < x + blocks * 32)
            throw std::runtime_error(Api::prefix + "a product of a striped norm's output missed its sole twin, the only whole copy of those values");
        twin_slot_ = take_twin_slot(need);
        return false;
    }
    // The twin of X's `rows` rows laid out by `map` (block-int8 for the int8 class), with its half sums where a tile reads it (`sums`), built unless a kept twin holds it.
    TwinPlanes twin_of(CSlice X, size_t rows, size_t nin, bool int8, TwinMap map, bool sums) {
        const size_t blocks = size_mul(rows, nin / 32), need = twin_bytes(map.total, int8);
        const float* x = f32(X);
        // A kept twin of rows lying row after row serves any whole blocks of them, as held_mix keeps one twin of several items' rows.
        for (int i = 0; i < 2; ++i) {
            const Kept& k = kept_[i];
            if (!serves_part(k, x, blocks, int8, map, sums)) continue;
            const size_t at = size_t(x - k.x) / 32;
            if (i == 1) std::swap(kept_[0], kept_[1]);
            twin_slot_ = kept_[0].slot;
            const TwinPlanes t = twin_planes((uint8_t*)as_gpu<Api>(*twin_[twin_slot_]).data(), kept_[0].map.total, int8);
            return {t.q + at * (int8 ? 32 : 64), t.d + at, (float*)((uint8_t*)t.s + at * (int8 ? 4 : 8))};
        }
        if (!find_twin(x, blocks, int8, map, sums, need)) {
            const TwinPlanes t = twin_planes((uint8_t*)as_gpu<Api>(*twin_[twin_slot_]).data(), map.total, int8);
            unsigned long long nb = blocks;
            const Kernel k = int8 ? kTwin8 : kTwin16, build = twin_build(k, map);
            Args args(x, t.q, t.d, sums ? t.s : nullptr, nb);
            if (build != k) args.put(map);
            launch_writing({}, build, (unsigned)((blocks + kThreads / 8 - 1) / (kThreads / 8)), 1, args);
            // Kept for the next product of the same activations, unless the host may write them in place.
            if (!as_gpu<Api>(*X.buffer).host_ptr()) keep_twin({x, blocks * 32, int8, map, twin_slot_, sums});
        }
        return twin_planes((uint8_t*)as_gpu<Api>(*twin_[twin_slot_]).data(), map.total, int8);
    }
    // The half-block builds of up to 8 columns address a column's twin by a 32-bit byte offset from the call's first column (kernels/int16.gpu, q8_0_rows_half); checked before any launch, for every int8 call of that form.
    // The check is conservative: it also refuses calls of that form that keep 64-bit offsets, whose twin would pass 4 GiB only at shapes no model has.
    static void half_span(int form, size_t columns, size_t nin) {
        if (form == 2 && size_mul(columns, nin) > 0xffffffffull) throw std::runtime_error(Api::prefix + "a half-block row call's twin is too wide for its 32-bit offsets");
    }
    // The row kernel's call for the group's projections from column `at`, their output rows one after another.
    RowCall row_call(const Proj* proj, size_t nproj, size_t at, const TwinKernels& rk, size_t nin) const {
        RowCall c{};
        for (size_t pi = 0; pi < nproj; ++pi) {
            c.w[pi] = proj[pi].w;
            c.y[pi] = proj[pi].y + at * proj[pi].nout;
            c.nout[pi] = proj[pi].nout;
            c.f[pi] = proj[pi].f;
            if (pi) c.start[pi - 1] = c.total;
            c.total += proj[pi].nout;
        }
        c.nproj = (unsigned)nproj;
        c.cluster = row_cluster(rk, nin);
        return c;
    }
    // The twin of X, then each run on its kernel: generated rows and prompts below the crossover on the row kernel, kColumns at a time, longer prompts' rows on the tile.
    // Without runs a call is one run, on the row kernel below the crossover and from it on the tile at a split of one column tile, an extent of the crossover itself.
    void product_twin(const TwinKernels& tk, const Proj* proj, size_t nproj, CSlice X, size_t nin, size_t nbatch, bool accumulate, RowRuns runs, bool int8, bool own) {
        widen(nbatch);
        const size_t qsize = int8 ? 1 : 2;
        const RowRun whole[1] = {{nbatch, on_rows(nbatch) ? size_t(1) : std::max<size_t>(2, dev_.profile.prompt_rows_below)}};
        const RowRuns all = runs.n ? runs : RowRuns{whole, 1};
        TwinMap map = twin_map(all, nbatch, nin);
        bool tiles = false;
        for (size_t r = 0; r < all.n; ++r) tiles = tiles || !on_rows(all.runs[r].extent);
        if (tiles) want_sums_ = tk.tile_sums;
        half_span(!int8 ? 0 : nin / 32 % 2 ? 1 : 2, std::min(nbatch, kColumns), nin);
        const auto [q0, d0, s0] = twin_of(X, nbatch, nin, int8, map, tiles && tk.tile_sums);
        unsigned long long ni = nin;
        int add = accumulate;
        size_t begin = 0;
        for (size_t r = 0; r < all.n; ++r) {
            size_t end = all.runs[r].end;
            if (end <= begin || end > nbatch) throw std::runtime_error(Api::prefix + "row runs out of order or past the call");
            // Adjacent runs share launches where both take the same kernel and split, one per sequence otherwise: a decode column, and a tile row, gives the same bits in any call.
            const auto same = [&](const RowRun& a, const RowRun& b) {
                return on_rows(a.extent) == on_rows(b.extent) && (on_rows(a.extent) || split_tiles_of(a.extent) == split_tiles_of(b.extent));
            };
            while (r + 1 < all.n && same(all.runs[r], all.runs[r + 1]) && all.runs[r + 1].end > end && all.runs[r + 1].end <= nbatch) end = all.runs[++r].end;
            for (size_t at = begin; at < end;) {
                // int8 rows of an even block count take the half-block order, on word loads; the F16 class keeps the quarter layout, measured faster for its widened weights (docs/STATUS.md).
                const int form = !int8 ? 0 : nin / 32 % 2 ? 1 : 2;
                const bool columns = on_rows(all.runs[r].extent);
                size_t rows = columns ? std::min(end - at, kColumns) : end - at;
                size_t first = 0;
                unsigned xrow = 0, xblock = 0;
                map.locate(at, first, xrow, xblock);
                Ruled wide_rule;
                if (columns) rows = chunk_columns(row_form(tk, nin, int8), form, map, at, end - at, rows, wide_rule);
                const uint8_t* q = q0 + first * 32 * qsize;
                const float* d = d0 + first;
                const void* xs = (const uint8_t*)s0 + first * 4 * qsize;
                if (columns) {
                    // One launch for each three of the group's projections, their output rows one after another, or one for six where a pair build holds them.
                    const TwinKernels& rk = row_form(tk, nin, int8);
                    if (nproj > 3 && !rows_pair(rk, form, proj, nproj, 3, at, nin, rows, q, d, q, d, ni, add)) {
                        for (size_t p0 = 0; p0 < nproj; p0 += 3) rows_launch(rk, form, row_call(proj + p0, std::min<size_t>(3, nproj - p0), at, rk, nin), nin, rows, q, d, ni, add, false, proj + p0, wide_rule);
                    } else if (nproj <= 3) {
                        rows_launch(rk, form, row_call(proj, nproj, at, rk, nin), nin, rows, q, d, ni, add, nproj == 1, proj, wide_rule);
                    }
                } else {
                    // The split follows the run's extent, its row class, never the rows this call holds; a tile call takes up to kTileProj projections.
                    tile(tk, proj, nproj, q, d, xs, xrow, xblock, at, rows, split_tiles_of(all.runs[r].extent), nin, add, int8, own);
                }
                at += rows;
            }
            begin = end;
        }
        if (begin != nbatch) throw std::runtime_error(Api::prefix + "row runs short of the call");
        record_matrix_path(int8 ? MatrixPath::block_int8 : MatrixPath::block_int16);
        for (size_t pi = 0; pi < nproj; ++pi) forget_written(proj[pi].y, proj[pi].nout * nbatch);
    }
    // The columns one row launch takes from column at, n left in the run: past kColumns the half-block build's every chunk in one launch, its chunk the grid's y (kernels/int16.gpu, llmx_q8_0_half8_16y).
    // A last chunk of 9 to 15 columns goes inside that launch and 1 to 8 keep their narrower build after it (docs/STATUS.md, Dense Q8_0 past 16 columns in one launch).
    size_t chunk_columns(const TwinKernels& rk, int form, const TwinMap& map, size_t at, size_t n, size_t rows, Ruled& rule) const {
        const size_t wide = n / kColumns * kColumns + (n % kColumns > 8 ? n % kColumns : 0);
        // Q8_0's half-block form alone has the chunked build, and its chunks read one contiguous map.
        if (rk.two[form][4] != kHalf8x16) return rows;
        size_t first0 = 0;
        unsigned row0 = 0, block0 = 0;
        map.locate(at, first0, row0, block0);
        for (size_t k = 0; k < wide; k += kColumns) {
            size_t first = 0;
            unsigned row = 0, block = 0;
            map.locate(at + k, first, row, block);
            if (first != first0 + k * map.blocks || row != map.blocks || block != 1) return rows;
        }
        const Ruled taken = plan(gpu_plan::Op::dense_columns, kColumnRows, {{kQ8T, kAnyT, kAnyT}, rows, 1, 1, wide});
        if (taken.pick != gpu_plan::Pick::columns_wide) return rows;
        rule = taken;
        return wide;
    }
    // A row kernel build and the output rows a wave of it takes, R, so a twin load serves that many rows (kernels/int16.gpu).
    struct RowBuild {
        Kernel kernel;
        size_t rows;
        Ruled rule = {};   // the plan's choice where one picked the build (block_rows)
    };
    // The held builds by the row's spans of blocks, two to kHeldSpans, and their walking, pair and list forms (kernels/int16.gpu, q8_0_half_held).
    static constexpr size_t kHeldSpans = 9;
    // A 32-lane wave's held rows stop at five spans (80 blocks), where its six to nine are untimed on a device and its longer rows keep the stepped builds.
    static constexpr size_t kHeldSpans32 = 5;
    static constexpr Kernel kHeld[kHeldSpans - 1] = {kHalf8x1h2, kHalf8x1h3, kHalf8x1h4, kHalf8x1h5, kHalf8x1h6, kHalf8x1h7, kHalf8x1h8, kHalf8x1h9};
    static constexpr Kernel kHeldWalk[kHeldSpans - 1] = {kHalf8x1h2w, kHalf8x1h3w, kHalf8x1h4w, kHalf8x1h5w, kHalf8x1h6w, kHalf8x1h7w, kHalf8x1h8w, kHalf8x1h9w};
    static constexpr Kernel kHeldPair[kHeldSpans - 1] = {kHalf8x1h2Pair, kHalf8x1h3Pair, kHalf8x1h4Pair, kHalf8x1h5Pair, kHalf8x1h6Pair, kHalf8x1h7Pair, kHalf8x1h8Pair, kHalf8x1h9Pair};
    static constexpr Kernel kHeldList[kHeldSpans - 1] = {kHalf8x1h2List, kHalf8x1h3List, kHalf8x1h4List, kHalf8x1h5List, kHalf8x1h6List, kHalf8x1h7List, kHalf8x1h8List, kHalf8x1h9List};
    // The row build of a call of `rows` columns and `total` output rows, and the rows a block of it takes.
    std::pair<RowBuild, size_t> rows_build(const TwinKernels& rk, int form, size_t nin, size_t rows, size_t total) {
        const int build = rows <= 1 ? 0 : rows <= 2 ? 1 : rows <= 4 ? 2 : rows <= 8 ? 3 : 4;
        // A one-column half-block row takes the build the rows_half and rows_steps rows give, each with the one-row build's bits, and the generic kHalf8x1 where none does (kernels/int16.gpu).
        RowBuild rb{kKernels, 0};
        if (rk.two[form][0] == kHalf8x1 && build == 0) {
            const size_t blocks = nin / 32, span = dev_.caps.subgroup_size / 2;
            const uint16_t flags = gpu_plan::kInt8 | (total >= dev_.profile.q8_decode_two_rows_from ? gpu_plan::kTwoRowOutputs : 0) | (blocks >= dev_.profile.q8_decode_four_steps_from ? gpu_plan::kFourStepRow : 0);
            const gpu_plan::Call call{{kQ8T, kAnyT, kAnyT}, 1, nin, total, 1, flags};
            Ruled r = ask(gpu_plan::Op::rows_half, kHalfRows, call);
            if (!r.id) r = ask(gpu_plan::Op::rows_steps, kStepRows, call);
            using gpu_plan::Pick;
            // A held build is the one of the row's spans of blocks.
            rb = r.pick == Pick::q8_held       ? RowBuild{kHeld[(blocks + span - 1) / span - 2], 1, r}
                 : r.pick == Pick::q8_paired    ? RowBuild{kHalf8x1p, 2, r}
                 : r.pick == Pick::q8_two_step1 ? RowBuild{kHalf8x1r2s1, 2, r}
                 : r.pick == Pick::q8_two_step4 ? RowBuild{kHalf8x1r2s4, 2, r}
                 : r.pick == Pick::q8_two_rows  ? RowBuild{kHalf8x1r2, 2, r}
                 : r.pick == Pick::q8_step1     ? RowBuild{kHalf8x1s1, 1, r}
                                                : rb;
        }
        // A Q8_0 call of two columns or more takes the build the rows_columns rows give, the narrowest half build of 11 to 15 columns that holds it or the four-row build, each with the two-row build's bits.
        // The four-row build is asked by its waves at four rows a wave: row_four_waves_per_cu a compute unit, or row_four_waves_narrow for 2- to 4-column int8 half-block builds.
        static constexpr Kernel kHalfWide[5] = {kHalf8x11, kHalf8x12, kHalf8x13, kHalf8x14, kHalf8x15};
        if (rb.kernel == kKernels && build > 0 && rk.two[0][0] == kRows16x1) {
            const uint32_t wpc = (form == 2 && build <= 2) ? dev_.profile.row_four_waves_narrow : dev_.profile.row_four_waves_per_cu;
            const uint16_t flags = (form ? gpu_plan::kInt8 : 0) | (rows_a_cluster(dev_.caps, total, dev_.caps.subgroup_size, 4, wpc) == 4 ? gpu_plan::kFourRowOutputs : 0);
            const Ruled r = ask(gpu_plan::Op::rows_columns, kColumnBuildRows, {{kQ8T, kAnyT, kAnyT}, 1, nin, total, rows, flags});
            if (r.pick == gpu_plan::Pick::q8_half_wide) rb = {kHalfWide[std::max<size_t>(rows, 11) - 11], kQ8Twins.two_rows[2][4], r};
            if (r.pick == gpu_plan::Pick::q8_four_rows) {
                // In the dot module the four-row build addresses up to 2^build columns of 16-bit values with 32-bit offsets.
                constexpr auto fits = [](size_t width, int b) { return width <= 0xffffffffu / (2u << b); };
                static_assert(fits((1u << 30) - 32, 1) && !fits(1u << 30, 1));
                static_assert(fits((1u << 29) - 32, 2) && !fits(1u << 29, 2));
                static_assert(fits((1u << 28) - 32, 3) && !fits(1u << 28, 3));
                if (!form && build <= 3 && dot_module_ && !fits(nin, build))
                    fell_back(Fallback::row_offset, [] { return std::string("Q8_0 columns exceed the buffer offsets, using the two-row product"); });
                else
                    rb = {rk.four[form][build], 4, r};
            }
        }
        if (rb.kernel == kKernels) rb = {rk.two[form][build], rk.two_rows[form][build]};
        const size_t per = block_rows(rb.kernel, rb.rows, row_cluster(rk, nin), nin, total, &rb.rule);
        return {rb, per};
    }
    // One launch of a call's rows on the build its columns and rows take; push, a call of one projection, lets a held build's launch be held for its push (HeldPush).
    // Q4_K's 8-bit row builds on repacked matrices (`tiles`) take their lt8 twins with the same bits, one column on a 32-lane cluster the tile build, 8 rows a block.
    void rows_launch(const TwinKernels& rk, int form, const RowCall& c, size_t nin, size_t rows, const void* q, const float* d, unsigned long long ni, int add, bool push = false,
                     const Proj* tiles = nullptr, const Ruled& wide = {}) {
        auto [rb, per] = rows_build(rk, form, nin, rows, c.total);
        int ncols = (int)rows;
        // The in-place one-column build (block_rows) reads the file rows alone, so a repacked matrix takes the lt8 one-column copy at its own rows a block.
        const bool place = rb.kernel == kPlaceRowsQ4K8x1;
        const Kernel copy = rb.kernel == kRowsQ4K8x1 || place ? (c.cluster == 32 ? kRowsQ4KTile8 : kRowsQ4KT8x1) : rb.kernel >= kRowsQ4K8x2 && rb.kernel <= kRowsQ4K8x16 ? Kernel(kRowsQ4KT8x2 + (rb.kernel - kRowsQ4K8x2)) : kKernels;
        const size_t marked = tiles ? size_t(std::count_if(tiles, tiles + c.nproj, [](const Proj& p) { return p.tile8 != nullptr; })) : 0;
        const size_t held = copy != kKernels && kernels_[copy] ? marked : 0;
        if (marked && !held) throw std::logic_error(Api::prefix + "a row build that does not know a repacked matrix's layout (lt8)");
        if (held == c.nproj) {
            RowCall t = c;
            for (unsigned p = 0; p < c.nproj; ++p) t.w[p] = tiles[p].tile8;
            const size_t tper = copy == kRowsQ4KTile8 ? 8 : place ? rb.rows * rows_per_block_ * (dev_.caps.subgroup_size / c.cluster) : per;
            return launch(Ruled{{}, tiles[0].tile8_rule}, copy, (unsigned)((c.total + tper - 1) / tper), 1, Args(t, q, d, ni, ncols, add));
        }
        // A group of copies and raw rows takes a launch for each kind; a row has its bits in any grouping.
        if (held) {
            for (const bool kind : {true, false}) {
                RowCall s{};
                Proj sp[3];
                for (unsigned p = 0; p < c.nproj; ++p) {
                    if ((tiles[p].tile8 != nullptr) != kind) continue;
                    s.w[s.nproj] = c.w[p], s.y[s.nproj] = c.y[p], s.nout[s.nproj] = c.nout[p], s.f[s.nproj] = c.f[p];
                    if (s.nproj) s.start[s.nproj - 1] = s.total;
                    s.total += c.nout[p];
                    sp[s.nproj++] = tiles[p];
                }
                s.cluster = c.cluster;
                rows_launch(rk, form, s, nin, rows, q, d, ni, add, false, sp, wide);
            }
            return;
        }
        const Ruled conv = conv_store_ && c.nproj == 1 && !add && rows == 1 && (rb.kernel == kRows16x1 || rb.kernel == kRows8x1)
                               ? ask(gpu_plan::Op::conv_rows, kConvRows, {{kQ8T, kAnyT, kAnyT}, 1, nin, c.total, 1, (uint32_t)(form ? gpu_plan::kInt8 : 0)})
                               : Ruled{};
        if (conv.pick == gpu_plan::Pick::q8_conv) {
            launch(took(conv), rb.kernel == kRows16x1 ? kRows16x1Conv : kRows8x1Conv, (unsigned)((c.total + per - 1) / per), 1, Args(c, q, d, ni, ncols, add, *conv_store_));
            conv_stored_ = true;
        } else {
            // At a short input each wave holds its twin in one pass, so it walks four rows; a long input with few outputs gives each row a whole wave.
            if (rb.kernel == kRows16x1) {
                if (const Ruled r = ask(gpu_plan::Op::rows_place, kPlaceRows, {{kQ8T, kAnyT, kAnyT}, 1, nin, c.total, 1, outputs(c.total)}); r.id) {
                    const bool walk = r.pick == gpu_plan::Pick::q8_walk1;
                    rb.kernel = walk ? kRows16x1Walk1 : kRows16x1Single, rb.rule = r;
                    per = (walk ? 4 : 1) * rows_per_block_;
                }
            }
            // A call wider than kColumns (chunk_columns) takes the build's chunked form, its chunks the grid's y.
            const unsigned chunks = (unsigned)((rows + kColumns - 1) / kColumns);
            if (chunks > 1 && rb.kernel != kHalf8x16 && rb.kernel != kHalf8x16r4) throw std::logic_error(Api::prefix + "a row call past kColumns on a build without a chunked form");
            if (chunks > 1) rb.kernel = rb.kernel == kHalf8x16 ? kHalf8x16y : kHalf8x16yr4;
            launch(chunks > 1 ? wide : took(rb.rule), rb.kernel, (unsigned)((c.total + per - 1) / per), rb.kernel == kRows16x16r4 ? 2 : chunks, Args(c, q, d, ni, ncols, add));
        }
        for (size_t i = 0; i < kHeldSpans - 1; ++i)
            if (push && rb.kernel == kHeld[i] && !add && !ops_.empty()) push_ = HeldPush{ops_.size() - 1, i, c.y[0], c.total, nin};
    }
    // The pair build (two calls) or list build (three or four) of one column's `total` summed rows under the rows_pair row that takes them, and the rows a block of it takes; kKernels where no row does.
    // The summed rows' build picks the row's kernel: a held build's spans its pair or list (int16.gpu, LLMX_HELD_PAIR, LLMX_HELD_LIST), the 16-bit row and its walks their pairs (LLMX_PAIR).
    std::tuple<Kernel, size_t, Ruled> calls_build(const TwinKernels& rk, int form, size_t nin, size_t total, size_t calls) {
        const auto [rb, per] = rows_build(rk, form, nin, 1, total);
        size_t held = kHeldSpans - 1;
        for (size_t i = 0; i < kHeldSpans - 1; ++i)
            if (rb.kernel == kHeld[i]) held = i;
        const Kernel pair16 = rb.kernel == kRows16x1 ? kRows16x1Pair : rb.kernel == kRows16x1Walk2 ? kRows16x1Walk2Pair : rb.kernel == kRows16x1Walk3 ? kRows16x1Walk3Pair : rb.kernel == kRows16x1Walk5 ? kRows16x1Walk5Pair : kKernels;
        if (held == kHeldSpans - 1 && pair16 == kKernels) return {kKernels, per, Ruled{}};
        const Ruled r = ask(gpu_plan::Op::rows_pair, kPairRows, {{kQ8T, kAnyT, kAnyT}, 1, nin, total, calls, (uint32_t)(form ? gpu_plan::kInt8 : 0)});
        const Kernel k = held == kHeldSpans - 1 ? (r.pick == gpu_plan::Pick::q8_pair16 ? pair16 : kKernels)
                         : r.pick == gpu_plan::Pick::q8_held_pair ? kHeldPair[held]
                         : r.pick == gpu_plan::Pick::q8_held_list ? kHeldList[held]
                                                                  : kKernels;
        return {k, per, k == kKernels ? Ruled{} : r};
    }
    // Two to six projections of one column in one launch where their summed rows' build has a pair build (int16.gpu, LLMX_PAIR, LLMX_HELD_PAIR): the first `split` and the rest as two calls over the grid's y, the second on twin (qb, db).
    // Every row build keeps the one-row build's bits, so the summed rows choosing the build change no bits; false where no pair build holds the call.
    bool rows_pair(const TwinKernels& rk, int form, const Proj* proj, size_t nproj, size_t split, size_t at, size_t nin, size_t rows, const void* q, const float* d, const void* qb, const float* db,
                   unsigned long long ni, int add) {
        if (rows != 1 || split > 3 || nproj - split > 3) return false;
        const RowCall a = row_call(proj, split, at, rk, nin), b = row_call(proj + split, nproj - split, at, rk, nin);
        const auto [pair, per, rule] = calls_build(rk, form, nin, a.total + b.total, 2);
        if (pair == kKernels) return false;
        int ncols = 1;
        launch(took(rule), pair, (unsigned)((std::max(a.total, b.total) + per - 1) / per), 2, Args(a, b, q, d, ni, ncols, add, qb, db));
        return true;
    }
    // The output rows a block of a one-column or dense row launch takes, R rows a cluster, where MXFP4's one-column 8-bit builds become the quad rows' builds and gpu_shape::kQuadLanes lanes a row by gpu_shape::quad_rows.
    size_t block_rows(Kernel& k, size_t R, unsigned cluster, size_t nin, size_t rows, Ruled* rule = nullptr) {
        // A dense one asks rows_place and a routed one routed_rows, whose mxfp4_quad rows hold the widths quad_rows takes at a 64-lane wave's 32-lane cluster.
        if (k == kRowsMXFP48x1 || k == kRoutedMXFP48) {
            const bool dense = k == kRowsMXFP48x1;
            const gpu_plan::Call call{{kMXFP4T, kAnyT, kAnyT}, 1, nin, rows, 1, gpu_plan::kInt8};
            if (const Ruled quad = dense ? ask(gpu_plan::Op::rows_place, kPlaceRows, call) : ask(gpu_plan::Op::routed_rows, kRoutedRows, call); quad.pick == gpu_plan::Pick::mxfp4_quad) {
                k = dense ? kQuadRowsMXFP48x1 : kQuadRoutedMXFP48;
                if (rule) *rule = quad;
                return kThreads / gpu_shape::kQuadLanes;
            }
        }
        // A one-column 16-bit Q8_0 row rows_place's q8_walk takes walks its rows (walk_rows; int16.gpu, q8_0_walk).
        const gpu_plan::Choice walk = k == kRows16x1 ? gpu_plan::plan(kPlaceRows, live_[(size_t)gpu_plan::Op::rows_place], {{kQ8T, kAnyT, kAnyT}, 1, nin, rows, 1, outputs(rows)}) : gpu_plan::Choice{};
        if (const unsigned h = gpu_shape::walk_passes(dev_.caps.subgroup_size, nin); h && walk.pick == gpu_plan::Pick::q8_walk) {
            if (rule) *rule = named(gpu_plan::Op::rows_place, walk);
            k = h == 2 ? kRows16x1Walk2 : h == 3 ? kRows16x1Walk3 : kRows16x1Walk5;
            return walk_rows(rows);
        }
        // Q4_K's one-column 8-bit calls the regime table gives the in-place build take it at one row a lane set, kThreads / cluster rows a block (kernels/int16.gpu, k45_rows1).
        if (const Ruled place = k == kRowsQ4K8x1 ? ask(gpu_plan::Op::rows_place, kPlaceRows, {{kQ4KT, kAnyT, kAnyT}, 1, nin, rows}) : Ruled{}; place.pick == gpu_plan::Pick::q4_k_place) {
            k = kPlaceRowsQ4K8x1;
            if (rule) *rule = place;
            return rows_per_block_ * (dev_.caps.subgroup_size / cluster);
        }
        return R * rows_per_block_ * (dev_.caps.subgroup_size / cluster);
    }
    // The output rows a block of a walk build takes: eight rows a wave where `rows` still give each compute unit row_walk_waves_per_cu waves, else four.
    size_t walk_rows(size_t rows) const { return (rows / 8 >= size_t(dev_.profile.row_walk_waves_per_cu) * dev_.caps.compute_units ? 8 : 4) * rows_per_block_; }
    // A decode row's output flags (kernel_plan.hpp): many where at four a wave they give each compute unit row_walk_waves_per_cu waves, few at 8 a compute unit or less.
    uint16_t outputs(size_t total) const {
        const size_t units = dev_.caps.compute_units;
        return (total / 4 >= dev_.profile.row_walk_waves_per_cu * units ? gpu_plan::kManyOutputs : 0) | (total <= 8 * units ? gpu_plan::kFewOutputs : 0);
    }
    void generic_kernels(bool on) override { generic_ = on, plan_rows(); }
    void relaxed_numerics(bool on) override { relaxed_ = on, plan_rows(); }
    // The plan's rows, a table an op (kernel_plan.hpp); a needed kernel is written as its id plus one, and each box's measurement is in docs/DEVICE-TUNING.md (Regime table).
    static constexpr int kAnyT = gpu_plan::kAnyType, kF32T = (int)quant::GGML_TYPE_F32, kQ8T = (int)quant::GGML_TYPE_Q8_0, kQ4KT = (int)quant::GGML_TYPE_Q4_K, kQ6KT = (int)quant::GGML_TYPE_Q6_K, kMXFP4T = (int)quant::GGML_TYPE_MXFP4;
    // At 256 inputs one half-wave holds the down row's eight Q8_0 blocks; MXFP4's 8-bit entries take four lanes a row where quad_rows holds their width, with k_rows' bits (kernels/int16.gpu, mxfp4_quad_rows).
    // Then 16-bit Q8_0's walk of 2, 3 or 5 passes on many outputs, int8's half-block build in single steps below a wave's lanes of blocks, and the walks that add the weighted sum (walk_combine), alone or with a convolution in their store.
    static constexpr gpu_plan::Row kRoutedRows[] = {
        {gpu_plan::Pick::q8_routed_short, {kQ8T, kAnyT, kAnyT}, {kRoutedQ8Short + 1, kRoutedQ8Short2 + 1, kRoutedQ8Short4 + 1, kRoutedQ8Short8 + 1}, gpu_plan::kWave64 | gpu_plan::kDotModule | gpu_plan::kSetModule, gpu_plan::kInt8 | gpu_plan::kCombine, 0, {}, {256, 256}, {2048, 2048}},
        {gpu_plan::Pick::mxfp4_quad, {kMXFP4T, kAnyT, kAnyT}, {kQuadRoutedMXFP48 + 1}, gpu_plan::kWave64, gpu_plan::kInt8, gpu_plan::kInt8, {}, {512, 8192}, {}, {}, {}, {}, gpu_plan::Tier::bits, gpu_plan::mxfp4_quad_width},
        {gpu_plan::Pick::q8_walk, {kQ8T, kAnyT, kAnyT}, {kRouted16Walk2 + 1, kRouted16Walk3 + 1, kRouted16Walk5 + 1}, gpu_plan::kWave64, gpu_plan::kInt8 | gpu_plan::kManyOutputs | gpu_plan::kCombine, gpu_plan::kManyOutputs, {}, {513, 2560}, {}, {}, {}, {}, gpu_plan::Tier::bits, gpu_plan::q8_walk_width},
        {gpu_plan::Pick::q8_step1, {kQ8T, kAnyT, kAnyT}, {kRoutedHalf8s1 + 1}, 0, gpu_plan::kInt8 | gpu_plan::kShortRow | gpu_plan::kCombine, gpu_plan::kInt8 | gpu_plan::kShortRow, {}, {}, {}, {}, {}, {}, gpu_plan::Tier::bits, gpu_plan::q8_half_blocks},
        {gpu_plan::Pick::q8_walk_add, {kQ8T, kAnyT, kAnyT}, {kRouted16Walk2Add + 1, kRouted16Walk3Add + 1, kRouted16Walk5Add + 1}, gpu_plan::kWave64, gpu_plan::kInt8 | gpu_plan::kManyOutputs | gpu_plan::kCombine | gpu_plan::kConvStore, gpu_plan::kManyOutputs | gpu_plan::kCombine, {}, {513, 2560}, {}, {}, {}, {}, gpu_plan::Tier::bits, gpu_plan::q8_walk_width},
        {gpu_plan::Pick::q8_walk_add, {kQ8T, kAnyT, kAnyT}, {kRoutedHalf8WalkAdd + 1}, gpu_plan::kWave64, gpu_plan::kInt8 | gpu_plan::kCombine | gpu_plan::kConvStore, gpu_plan::kInt8 | gpu_plan::kCombine, {}, {64, 1024}, {}, {}, {}, {}, gpu_plan::Tier::bits, gpu_plan::q8_half_blocks},
        {gpu_plan::Pick::q8_add_conv, {kQ8T, kAnyT, kAnyT}, {kRouted16Walk2AddConv + 1, kRouted16Walk3AddConv + 1, kRouted16Walk5AddConv + 1}, gpu_plan::kWave64, gpu_plan::kInt8 | gpu_plan::kManyOutputs | gpu_plan::kCombine | gpu_plan::kConvStore, gpu_plan::kManyOutputs | gpu_plan::kCombine | gpu_plan::kConvStore, {}, {513, 2560}, {}, {}, {}, {}, gpu_plan::Tier::bits, gpu_plan::q8_walk_width},
        {gpu_plan::Pick::q8_add_conv, {kQ8T, kAnyT, kAnyT}, {kRoutedHalf8WalkAddConv + 1}, gpu_plan::kWave64, gpu_plan::kInt8 | gpu_plan::kCombine | gpu_plan::kConvStore, gpu_plan::kInt8 | gpu_plan::kCombine | gpu_plan::kConvStore, {}, {64, 1024}, {}, {}, {}, {}, gpu_plan::Tier::bits, gpu_plan::q8_half_blocks},
        {gpu_plan::Pick::q8_routed_pair, {kQ8T, kQ8T, kAnyT}, {kRoutedQ8Pair + 1}, gpu_plan::kWave64 | gpu_plan::kDotModule | gpu_plan::kSetModule, gpu_plan::kInt8 | gpu_plan::kCombine, 0, {}, {2048, 2048}, {512, 512}, {2, 2}},
    };
    // A one-column Q8_0 product a ring convolution reads runs the convolution in its store, the 16-bit or the 8-bit row build's (conv_in_store).
    static constexpr gpu_plan::Row kConvRows[] = {
        {gpu_plan::Pick::q8_conv, {kQ8T, kAnyT, kAnyT}, {kRows16x1Conv + 1, kRows8x1Conv + 1}, 0, 0, 0, {}, {}, {}, {1, 1}},
    };
    // Gate and up of Q8_0 with their GLU in one launch (walk_glu): int8's half-block build up to 96 blocks, then the 16-bit walk of 3 or 5 passes where it takes eight rows a wave.
    static constexpr gpu_plan::Row kGluRows[] = {
        {gpu_plan::Pick::q8_walk_glu, {kQ8T, kQ8T, kAnyT}, {kRoutedHalf8Walk3Glu + 1}, gpu_plan::kWave64, gpu_plan::kInt8, gpu_plan::kInt8, {}, {64, 3072}, {}, {}, {}, {}, gpu_plan::Tier::bits, gpu_plan::q8_half_blocks},
        {gpu_plan::Pick::q8_walk_glu, {kQ8T, kQ8T, kAnyT}, {kRouted16Walk3Glu + 1, kRouted16Walk5Glu + 1}, gpu_plan::kWave64, gpu_plan::kInt8 | gpu_plan::kManyOutputs, gpu_plan::kManyOutputs, {}, {1025, 2560}, {}, {}, {}, {}, gpu_plan::Tier::bits, gpu_plan::q8_walk_width},
    };
    // One token row's router of up to kRouteStepExperts experts and 256 picks in one launch, its norm included, by the router's type (moe_router).
    static constexpr gpu_plan::Row kRouteStepRows[] = {
        {gpu_plan::Pick::route_fused, {kF32T, kAnyT, kAnyT}, {kRouteStepF32 + 1}, 0, 0, 0, {1, 1}, {}, {1, kRouteStepExperts}, {1, 256}},
        {gpu_plan::Pick::route_fused, {(int)quant::GGML_TYPE_BF16, kAnyT, kAnyT}, {kRouteStepBF16 + 1}, 0, 0, 0, {1, 1}, {}, {1, kRouteStepExperts}, {1, 256}},
    };
    // An int8 expert cache's step that expects its picks in slots (lookup_step) looks them up in one launch and gives a step with a pick outside them back to the cache's step.
    static constexpr gpu_plan::Row kSlotRows[] = {
        {gpu_plan::Pick::expert_look, {kAnyT, kAnyT, kAnyT}, {kExpertLook + 1}, gpu_plan::kWave64, gpu_plan::kInt8 | gpu_plan::kSlotsCover, gpu_plan::kInt8 | gpu_plan::kSlotsCover},
    };
    // One decode row: Q4_K's in-place 8-bit rows by the matrix's weights, then 16-bit Q8_0's walk of four rows a wave at a short input, its wave a row at a long one, and its walk builds of 2, 3 or 5 passes between.
    // Last, MXFP4's 8-bit rows at four lanes a row where quad_rows holds their width, with k_rows' bits (kernels/int16.gpu, mxfp4_quad_rows).
    static constexpr gpu_plan::Row kPlaceRows[] = {
        {gpu_plan::Pick::q4_k_place, {kQ4KT, kAnyT, kAnyT}, {kPlaceRowsQ4K8x1 + 1}, 0, 0, 0, {}, {}, {}, {}, {0, gpu_plan::kPlaceValues}},
        {gpu_plan::Pick::q8_walk1, {kQ8T, kAnyT, kAnyT}, {kRows16x1Walk1 + 1}, gpu_plan::kWave64 | gpu_plan::kDotModule, gpu_plan::kInt8 | gpu_plan::kManyOutputs, gpu_plan::kManyOutputs, {}, {0, 512}},
        {gpu_plan::Pick::q8_row_wave, {kQ8T, kAnyT, kAnyT}, {kRows16x1Single + 1}, gpu_plan::kWave64 | gpu_plan::kDotModule, gpu_plan::kInt8 | gpu_plan::kFewOutputs, gpu_plan::kFewOutputs, {}, {4096, ~0ull}},
        {gpu_plan::Pick::q8_walk, {kQ8T, kAnyT, kAnyT}, {kRows16x1Walk2 + 1, kRows16x1Walk3 + 1, kRows16x1Walk5 + 1}, gpu_plan::kWave64, gpu_plan::kInt8 | gpu_plan::kManyOutputs, gpu_plan::kManyOutputs, {}, {513, 2560}, {}, {}, {}, {}, gpu_plan::Tier::bits, gpu_plan::q8_walk_width},
        {gpu_plan::Pick::mxfp4_quad, {kMXFP4T, kAnyT, kAnyT}, {kQuadRowsMXFP48x1 + 1}, gpu_plan::kWave64, gpu_plan::kInt8, gpu_plan::kInt8, {}, {512, 8192}, {}, {}, {}, {}, gpu_plan::Tier::bits, gpu_plan::mxfp4_quad_width},
    };
    // F32's 2048-wide staged rows in the boxes where they beat exact_rows, the band between them losing up to 24%, then BF16's staged rows from a whole block's outputs, or below it at that width.
    static constexpr gpu_plan::Row kStagedRows[] = {
        {gpu_plan::Pick::staged_f32, {kF32T, kAnyT, kAnyT}, {kRowsStagedF32 + 1}, 0, 0, 0, {0, 512}, {2048, 2048}, {}, {}, {}, {0, 3072}},
        {gpu_plan::Pick::staged_f32, {kF32T, kAnyT, kAnyT}, {kRowsStagedF32 + 1}, 0, 0, 0, {}, {2048, 2048}, {0, 256}, {}, {}, {65536, ~0ull}},
        {gpu_plan::Pick::staged_f32, {kF32T, kAnyT, kAnyT}, {kRowsStagedF32 + 1}, 0, 0, 0, {}, {2048, 2048}, {257, ~0ull}, {}, {}, {81920, ~0ull}},
        {gpu_plan::Pick::staged_bf16, {(int)quant::GGML_TYPE_BF16, kAnyT, kAnyT}, {kRowsStagedBF16 + 1}, 0, 0, 0, {}, {256, ~0ull}, {kStagedOutBF16, ~0ull}},
        {gpu_plan::Pick::staged_bf16, {(int)quant::GGML_TYPE_BF16, kAnyT, kAnyT}, {kRowsStagedBF16 + 1}, 0, 0, 0, {}, {2048, 2048}, {0, kStagedOutBF16 - 1}},
    };
    // The gfx906 set's Q4_K prompt tile for one projection, where it timed faster than the generic 8-bit tile: four boxes of file rows, then two of lt8 records, each from 16 rows (docs/DEVICE-TUNING.md, gfx906 kernel set).
    // A group stays generic, as the set launches once a projection, and a group mixing layouts runs a call a layout anyway, each of one projection.
    static constexpr gpu_plan::Row kSetTileRows[] = {
        {gpu_plan::Pick::set_tile, {kQ4KT, kAnyT, kAnyT}, {kQ4KTile8Gfx906 + 1}, gpu_plan::kSetModule, gpu_plan::kInt8, gpu_plan::kInt8, {64, ~0ull}, {0, 2048}, {4096, ~0ull}, {1, 1}},
        {gpu_plan::Pick::set_tile, {kQ4KT, kAnyT, kAnyT}, {kQ4KTile8Gfx906 + 1}, gpu_plan::kSetModule, gpu_plan::kInt8, gpu_plan::kInt8, {128, ~0ull}, {0, 2048}, {1024, 4095}, {1, 1}},
        {gpu_plan::Pick::set_tile, {kQ4KT, kAnyT, kAnyT}, {kQ4KTile8Gfx906 + 1}, gpu_plan::kSetModule, gpu_plan::kInt8, gpu_plan::kInt8, {128, 1023}, {0, 2048}, {0, 1023}, {1, 1}},
        {gpu_plan::Pick::set_tile, {kQ4KT, kAnyT, kAnyT}, {kQ4KTile8Gfx906 + 1}, gpu_plan::kSetModule, gpu_plan::kInt8, gpu_plan::kInt8, {16, 1024}, {2049, 5120}, {4096, ~0ull}, {1, 1}, {0, 1ull << 25}},
        {gpu_plan::Pick::set_tile, {kQ4KT, kAnyT, kAnyT}, {kQ4KTTile8Gfx906 + 1}, gpu_plan::kSetModule, gpu_plan::kInt8, gpu_plan::kInt8, {16, 512}, {0, 2048}, {}, {1, 1}, {}, {}, gpu_plan::Tier::bits, nullptr, kLayoutLt8},
        {gpu_plan::Pick::set_tile, {kQ4KT, kAnyT, kAnyT}, {kQ4KTTile8Gfx906 + 1}, gpu_plan::kSetModule, gpu_plan::kInt8, gpu_plan::kInt8, {16, ~0ull}, {0, 2048}, {1024, ~0ull}, {1, 1}, {}, {0, (1ull << 23) - 1}, gpu_plan::Tier::bits, nullptr, kLayoutLt8},
        // The gfx12 matrix tile takes every call of the 16-bit tile, a group and a split call included (docs/DEVICE-TUNING.md, gfx12 matrix tile).
        // CUDA's wave is 32 lanes too; its kernel is built for gfx1200 and gfx1201 alone, so the loader's list of kernels a build may lack keeps the row off there.
        {gpu_plan::Pick::mat_tile, {kQ4KT, kAnyT, kAnyT}, {kTileQ4K16Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
        {gpu_plan::Pick::set_q8_tile, {kQ8T, kAnyT, kAnyT}, {kQ8Tile8Gfx906 + 1}, gpu_plan::kSetModule, gpu_plan::kInt8, gpu_plan::kInt8, {64, ~0ull}, {256, ~0ull}, {128, ~0ull}, {}, {}, {}, gpu_plan::Tier::bits, nullptr, kCopyQ8T},
    };
    // What an int8 run that keeps copies repacks at load, a call's rows being the matrix's.
    // A Q4_K matrix goes into lt8 where the gfx906 set's code objects hold the pack and every lt8 build, and an F32 router or row gate of the route_bf16 box into rows with a BF16 copy.
    static constexpr gpu_plan::Row kRepackRows[] = {
        {gpu_plan::Pick::lt8_repack, {kQ4KT, kAnyT, kAnyT}, {kPackQ4KTile8 + 1, kRowsQ4KTile8 + 1, kTileQ4KT8 + 1, kRowsQ4KT8x2 + 1, kRowsQ4KT8x4 + 1, kRowsQ4KT8x8 + 1, kRowsQ4KT8x16 + 1, kRowsQ4KT8x1 + 1}, gpu_plan::kSetModule, gpu_plan::kInt8, gpu_plan::kInt8, {}, {}, {}, {}, {}, {}, gpu_plan::Tier::bits, gpu_plan::lt8_whole, kLayoutLt8, gpu_plan::Budget::twin, 7},
        {gpu_plan::Pick::bf16_copy, {kF32T, kAnyT, kAnyT}, {kPackBF16Exact + 1}, 0, gpu_plan::kInt8, gpu_plan::kInt8, {}, {gpu_plan::kRouteBF16In, gpu_plan::kRouteBF16In}, {}, {}, {}, {}, gpu_plan::Tier::bits, gpu_plan::route_copy_rows, kCopyBF16},
        {gpu_plan::Pick::q8_tile_copy, {kQ8T, kAnyT, kAnyT}, {kPackQ8Tile8 + 1, kQ8Tile8Gfx906 + 1}, gpu_plan::kSetModule, gpu_plan::kInt8, gpu_plan::kInt8, {128, ~0ull}, {256, ~0ull}, {}, {}, {}, {}, gpu_plan::Tier::bits, gpu_plan::q8_tile_whole, kCopyQ8T, gpu_plan::Budget::twin, 1},
    };
    // The step's route by its router's and row gate's types: one row of 256 experts, and in the measured box the same build over BF16 copies a load kept.
    static constexpr gpu_plan::Row kRouteRows[] = {
        {gpu_plan::Pick::route_bf16, {kF32T, kF32T, kAnyT}, {kMoeStepRouteJ4BF16 + 1, kMoeStepRouteJ4 + 1, kPackBF16Exact + 1}, gpu_plan::kWave64 | gpu_plan::kDotModule, 0, 0, {1, 1}, {gpu_plan::kRouteBF16In, gpu_plan::kRouteBF16In}, {gpu_plan::kRouteBF16Experts, gpu_plan::kRouteBF16Experts}, {}, {}, {}, gpu_plan::Tier::bits, nullptr, kCopyBF16, gpu_plan::Budget::twin, 1},
        {gpu_plan::Pick::moe_route_j4, {kF32T, kF32T, kAnyT}, {kMoeStepRouteJ4 + 1}, gpu_plan::kWave64, 0, 0, {1, 1}, {}, {256, 256}},
    };
    // The step's gate and up by the experts', the shared gate's and the shared up's types.
    static constexpr gpu_plan::Row kStepUpRows[] = {
        {gpu_plan::Pick::moe_up_q8n, {kQ8T, kQ8T, kQ8T}, {kMoeStepUpQ8N + 1}, gpu_plan::kWave64, gpu_plan::kInt8, gpu_plan::kInt8, {}, {2048, 2048}},
    };
    // The step's down by its type, its width being the feed-forward one and its columns the picks.
    static constexpr gpu_plan::Row kStepDownRows[] = {
        {gpu_plan::Pick::moe_down_rows1, {kQ4KT, kAnyT, kAnyT}, {kMoeStepDown1Q4K + 1}, gpu_plan::kWave64, gpu_plan::kInt8 | gpu_plan::kTypedShared, gpu_plan::kInt8 | gpu_plan::kTypedShared, {}, {256, 256}, {}, {0, 8}, {}, {}, gpu_plan::Tier::bits, gpu_plan::down_blocks},
        {gpu_plan::Pick::moe_down_rows1, {kQ6KT, kAnyT, kAnyT}, {kMoeStepDown1Q6K + 1}, gpu_plan::kWave64, gpu_plan::kInt8 | gpu_plan::kTypedShared, gpu_plan::kInt8 | gpu_plan::kTypedShared, {}, {256, 256}, {}, {0, 8}, {}, {}, gpu_plan::Tier::bits, gpu_plan::down_blocks},
        {gpu_plan::Pick::moe_down_q8p16, {kQ8T, kAnyT, kAnyT}, {kMoeStepDownQ8P16 + 1}, gpu_plan::kWave64, gpu_plan::kInt8 | gpu_plan::kTypedShared, gpu_plan::kInt8, {}, {0, 256}, {}, {0, 8}},
    };
    // The expert-grouped step of several rows by the experts', the shared expert's and the route's types, its outputs being the feed-forward width.
    static constexpr gpu_plan::Row kStepGroupRows[] = {
        {gpu_plan::Pick::moe_grouped_q8, {kQ8T, kQ8T, kF32T}, {kMoeStepRouteG + 1, kMoeCombine4Shared + 1, kMoeStepUpQ8G + 1, kMoeStepUpQ8G2 + 1, kMoeStepDownQ8G + 1}, gpu_plan::kWave64, gpu_plan::kInt8, gpu_plan::kInt8, {2, ~0ull}, {2048, 2048}, {0, 256}, {}, {}, {}, gpu_plan::Tier::bits, nullptr, 0, gpu_plan::Budget::twin, 8, kMoeStepRouteGBF16 + 1},
    };
    // A decode step fused_step holds takes the fused step, whose twin is the base's ops (Backend::moe_step): its types the experts', their down's and the shared gate's, its outputs the feed-forward width and its columns the picks.
    // Its kernels are the builds the plan twin's steps launch under it, the route of an F32 router and row gate and the Q8_0 and Q6_K downs; the route, up, down and grouped rows inside it count their own.
    static constexpr gpu_plan::Row kMoeStepRows[] = {
        {gpu_plan::Pick::step_fused, {kAnyT, kAnyT, kAnyT}, {kMoeStepRoute + 1, kMoeStepDownQ8 + 1, kMoeStepDownQ6KC2 + 1}, gpu_plan::kWave64, gpu_plan::kInt8, gpu_plan::kInt8, {1, ~0ull}, {256, kStepIn}, {32, kStepFf}, {1, kStepPicks}, {}, {}, gpu_plan::Tier::bits, gpu_plan::step_blocks},
    };
    // The gfx906 assembly tile for 256-wide heads, a call's width being its head's.
    static constexpr gpu_plan::Row kAttentionRows[] = {
        {gpu_plan::Pick::attention_tile256_gfx906, {kAnyT, kAnyT, kAnyT}, {kAttentionTile256Gfx906 + 1}, gpu_plan::kTileModule, 0, 0, {}, {256, 256}},
        {gpu_plan::Pick::tile_halves, {kAnyT, kAnyT, kAnyT}, {kAttentionTileHalves + 1}, 0, 0, 0, {}, {128, 128}},
        {gpu_plan::Pick::tile256_halves, {kAnyT, kAnyT, kAnyT}, {kAttentionTile256Halves + 1}, 0, 0, 0, {}, {256, 256}},
    };
    // A hyper-connection mix of generated rows at int8 on a 64-lane wave by its down type, its rows the streams, its width the dim, its outputs the low rank and its columns the rows of one launch; the three Q8_0 builds come and go together.
    // The generic builds take any other mix the fit allows, one column or up to kHcColumns a launch by the down type, so --kernels generic runs the chain of ops in their place.
    static constexpr gpu_plan::Row kHcMixRows[] = {
        {gpu_plan::Pick::hc_wide_q8, {kQ8T, kAnyT, kAnyT}, {kHcWidePrep + 1, kHcWideInjg + 1, kHcWideDown + 1, kHcWideUpMix + 1, kHcMixQ8 + 1, kHcMixQ8C + 1}, gpu_plan::kWave64, gpu_plan::kInject | gpu_plan::kInt8, gpu_plan::kInject | gpu_plan::kInt8, {4, 4}, {0, 2048}, {0, gpu_shape::kHcQ8Low}, {gpu_shape::kHcQ8WideFrom, gpu_shape::kHcQ8Rows}, {}, {}, gpu_plan::Tier::bits, gpu_plan::hc_grid, 0, gpu_plan::Budget::twin, 4},
        {gpu_plan::Pick::hc_mix_q8c, {kQ8T, kAnyT, kAnyT}, {kHcMixQ8C + 1, kHcMixQ8 + 1}, gpu_plan::kWave64, gpu_plan::kInject | gpu_plan::kInt8, gpu_plan::kInject | gpu_plan::kInt8, {4, 4}, {0, 2048}, {0, gpu_shape::kHcQ8Low}, {2, gpu_shape::kHcQ8Rows}, {}, {}, gpu_plan::Tier::bits, gpu_plan::hc_grid, 0, gpu_plan::Budget::twin, 1},
        {gpu_plan::Pick::hc_mix_q8, {kQ8T, kAnyT, kAnyT}, {kHcMixQ8 + 1, kHcMixQ8C + 1}, gpu_plan::kWave64, gpu_plan::kInject | gpu_plan::kInt8, gpu_plan::kInject | gpu_plan::kInt8, {4, 4}, {0, 2048}, {0, gpu_shape::kHcQ8Low}, {1, 1}, {}, {}, gpu_plan::Tier::bits, gpu_plan::hc_grid, 0, gpu_plan::Budget::twin, 1},
        {gpu_plan::Pick::hc_mix, {kQ8T, kAnyT, kAnyT}, {kHcMix + 1}, gpu_plan::kWave64, gpu_plan::kInt8, gpu_plan::kInt8, {}, {}, {}, {1, 1}},
        {gpu_plan::Pick::hc_mix8, {kQ8T, kAnyT, kAnyT}, {kHcMix8 + 1}, gpu_plan::kWave64, gpu_plan::kInt8, gpu_plan::kInt8, {}, {}, {}, {2, kHcColumns}},
        {gpu_plan::Pick::hc_mix_q4k, {kQ4KT, kAnyT, kAnyT}, {kHcMixQ4K + 1}, gpu_plan::kWave64, gpu_plan::kInt8, gpu_plan::kInt8, {}, {}, {}, {1, 1}},
        {gpu_plan::Pick::hc_mix8_q4k, {kQ4KT, kAnyT, kAnyT}, {kHcMix8Q4K + 1}, gpu_plan::kWave64, gpu_plan::kInt8, gpu_plan::kInt8, {}, {}, {}, {2, kHcColumns}},
    };
    // The join a one-column Q8_0 mix runs in its stream blocks, and the Q4_K join of 4 streams, which also takes a pair's sum.
    static constexpr gpu_plan::Row kHcJoinRows[] = {
        {gpu_plan::Pick::hc_join_q8, {kQ8T, kAnyT, kAnyT}, {kHcJoinQ8 + 1, kHcMixQ8 + 1, kHcMixQ8C + 1}, gpu_plan::kWave64, gpu_plan::kInject | gpu_plan::kInt8, gpu_plan::kInject | gpu_plan::kInt8, {4, 4}, {0, 2048}, {0, gpu_shape::kHcQ8Low}, {1, 1}, {}, {}, gpu_plan::Tier::bits, gpu_plan::hc_join_grid, 0, gpu_plan::Budget::twin, 1},
        {gpu_plan::Pick::hc_join_q4k, {kQ4KT, kAnyT, kAnyT}, {kHcJoinQ4K + 1, kHcMixQ4K + 1}, gpu_plan::kWave64, gpu_plan::kInt8, gpu_plan::kInt8, {4, 4}, {}, {}, {1, 1}, {}, {}, gpu_plan::Tier::bits, gpu_plan::hc_join_threads, 0, gpu_plan::Budget::twin, 1},
    };
    // A selection's rows by its count, its width: the shared selection where its slices fill the device from select_coop_from key groups (kFills), at least two slices of 256.
    // Then the wide selection from select_wide_from key groups (kLong).
    static constexpr gpu_plan::Row kSelectKvRows[] = {
        {gpu_plan::Pick::select_coop, {kAnyT, kAnyT, kAnyT}, {kKvIndexSelectCoop + 1}, gpu_plan::kCoopSelect, gpu_plan::kFills, gpu_plan::kFills, {}, {257, ~0ull}},
        {gpu_plan::Pick::select_wide, {kAnyT, kAnyT, kAnyT}, {kKvIndexSelectWide + 1}, 0, gpu_plan::kLong, gpu_plan::kLong},
    };
    // The index score tiles where a tile's work fills the device (indexer_scores, kFills), a call's width being the key dim: the integer tile for FP4 power keys of its one dim, then the tile.
    static constexpr gpu_plan::Row kIndexScoreRows[] = {
        {gpu_plan::Pick::index_int_tile, {kAnyT, kAnyT, kAnyT}, {kIndexerScoresInt + 1}, 0, gpu_plan::kFp4Keys | gpu_plan::kFills, gpu_plan::kFp4Keys | gpu_plan::kFills, {}, {kIndexIntDim, kIndexIntDim}},
        {gpu_plan::Pick::index_tile, {kAnyT, kAnyT, kAnyT}, {kIndexerScoresTile + 1}, 0, gpu_plan::kFills, gpu_plan::kFills},
    };
    // Q8_0's half-block rows' every chunk in one launch past kColumns, from kColumns + 9, the fewest chunk_columns gives a launch.
    static constexpr gpu_plan::Row kColumnRows[] = {
        {gpu_plan::Pick::columns_wide, {kQ8T, kAnyT, kAnyT}, {kHalf8x16y + 1, kHalf8x16yr4 + 1}, 0, 0, 0, {}, {}, {}, {kColumns + 9, ~0ull}},
    };
    // One row's BF16 projections of a shared input in one launch (matmul_group), then up to three exact projections of F32, BF16 or F16 past one row on the type's column builds, as kExactColRows takes one.
    // Two to six F32 projections of up to kGroupRows rows the column builds leave take one launch of the one-row product a row (exact_group).
    static constexpr gpu_plan::Row kDenseGroupRows[] = {
        {gpu_plan::Pick::group_bf16, {(int)quant::GGML_TYPE_BF16, kAnyT, kAnyT}, {kMatmulGroupBF16 + 1}, 0, 0, 0, {1, 1}},
        {gpu_plan::Pick::column_builds, {kF32T, kAnyT, kAnyT}, {kColsF32 + 1, kColsF32Many + 1}, 0, gpu_plan::kColumnsUpto, gpu_plan::kColumnsUpto, {2, ~0ull}, {0, (1ull << 31) - 1}, {}, {1, 3}},
        {gpu_plan::Pick::column_builds, {(int)quant::GGML_TYPE_BF16, kAnyT, kAnyT}, {kColsBF16 + 1, kColsBF16Many + 1}, 0, gpu_plan::kColumnsUpto, gpu_plan::kColumnsUpto, {2, ~0ull}, {0, (1ull << 31) - 1}},
        {gpu_plan::Pick::column_builds, {(int)quant::GGML_TYPE_F16, kAnyT, kAnyT}, {kColsF16 + 1, kColsF16Many + 1}, 0, gpu_plan::kColumnsUpto, gpu_plan::kColumnsUpto, {2, ~0ull}, {0, (1ull << 31) - 1}},
        {gpu_plan::Pick::group_f32, {kF32T, kAnyT, kAnyT}, {kMatmulGroupF32 + 1}, 0, 0, 0, {1, kGroupRows}, {}, {}, {2, 6}},
    };
    // An exact product's rows on its type's column builds, a row a type: the few- or many-row build by the call's rows (exact_columns), from two rows up to exact_cols_upto, units below 2^31 (kernels/f32.gpu, exact_cols).
    // F8_E4M3's builds are in CUDA's module alone, and its group never takes them, as a scaled weight stays out of project_group's launch.
    static constexpr gpu_plan::Row kExactColRows[] = {
        {gpu_plan::Pick::column_builds, {kF32T, kAnyT, kAnyT}, {kColsF32 + 1, kColsF32Many + 1}, 0, gpu_plan::kColumnsUpto, gpu_plan::kColumnsUpto, {2, ~0ull}, {0, (1ull << 31) - 1}},
        {gpu_plan::Pick::column_builds, {(int)quant::GGML_TYPE_BF16, kAnyT, kAnyT}, {kColsBF16 + 1, kColsBF16Many + 1}, 0, gpu_plan::kColumnsUpto, gpu_plan::kColumnsUpto, {2, ~0ull}, {0, (1ull << 31) - 1}},
        {gpu_plan::Pick::column_builds, {(int)quant::GGML_TYPE_F16, kAnyT, kAnyT}, {kColsF16 + 1, kColsF16Many + 1}, 0, gpu_plan::kColumnsUpto, gpu_plan::kColumnsUpto, {2, ~0ull}, {0, (1ull << 31) - 1}},
        {gpu_plan::Pick::column_builds, {(int)quant::GGML_TYPE_F8_E4M3, kAnyT, kAnyT}, {kColsF8 + 1, kColsF8Many + 1}, 0, gpu_plan::kColumnsUpto, gpu_plan::kColumnsUpto, {2, ~0ull}, {0, (1ull << 31) - 1}},
    };
    // The rows --numerics relaxed adds, each another order of the family's sums held to its budget (docs/PRECISION.md, 9b): attention's lanes in the _wide builds, and the wide prompt tile standing in for a 16-bit tile the module lacks.
    static constexpr gpu_plan::Row kLaneRows[] = {
        {gpu_plan::Pick::rel_lanes_wide, {kAnyT, kAnyT, kAnyT}, {kAttentionRelLanesG3Wide + 1, kAttentionRelLanesG4Wide + 1}, 0, 0, 0, {}, {}, {}, {}, {}, {}, gpu_plan::Tier::order, nullptr, 0, gpu_plan::Budget::by_hand},
    };
    // The relative prompt tile by the query heads a kv head serves, a call's width.
    static constexpr gpu_plan::Row kRelTilePlan[] = {
        {gpu_plan::Pick::rel_tile_g3, {kAnyT, kAnyT, kAnyT}, {kAttentionRelTileG3 + 1}, 0, 0, 0, {}, {gpu_shape::kRelTileGroup, gpu_shape::kRelTileGroup}},
    };
    // Single-slice multi-row wide group RMS norm staged in shared memory on 16-byte operands (kFills); one-row decode and narrow head norms keep llmx_group_rms_norm.
    static constexpr gpu_plan::Row kGroupNormRows[] = {
        {gpu_plan::Pick::group_norm_cached, {kAnyT, kAnyT, kAnyT}, {kGroupRmsNormCached + 1}, 0, gpu_plan::kFills, gpu_plan::kFills, {8, ~0ull}, {1024, 2048}, {}, {}, {}, {}, gpu_plan::Tier::bits, gpu_plan::key_quads},
    };
    // Multi-row stream mix four values a thread on 16-byte operands (kFills); one-row decode keeps llmx_mix_streams.
    static constexpr gpu_plan::Row kStreamMixRows[] = {
        {gpu_plan::Pick::stream_mix_four, {kAnyT, kAnyT, kAnyT}, {kMixStreamsFour + 1}, 0, gpu_plan::kFills, gpu_plan::kFills, {8, 65535}, {4, ~0ull}, {}, {}, {}, {}, gpu_plan::Tier::bits, gpu_plan::key_quads},
    };
    // Multi-row stream injection four values a thread on 16-byte operands (kFills); one-row decode keeps llmx_inject_streams.
    static constexpr gpu_plan::Row kStreamInjectRows[] = {
        {gpu_plan::Pick::stream_inject_four, {kAnyT, kAnyT, kAnyT}, {kInjectStreamsFour + 1}, 0, gpu_plan::kFills, gpu_plan::kFills, {8, 65535}, {4, ~0ull}, {}, {}, {}, {}, gpu_plan::Tier::bits, gpu_plan::key_quads},
    };
    static constexpr gpu_plan::Row kStandInRows[] = {
        {gpu_plan::Pick::wide_stand_in, {kAnyT, kAnyT, kAnyT}, {kBF16Wide + 1}, 0, gpu_plan::kStandInReach, gpu_plan::kStandInReach, {}, {}, {}, {}, {}, {}, gpu_plan::Tier::order, nullptr, 0, gpu_plan::Budget::wide_tile},
    };
    // A held norm that writes a twin over at least four rows a compute unit (kFills) in the 64-thread build, a call's width being its values (rms_norm_rows); the held builds are the family's.
    static constexpr gpu_plan::Row kNormRows[] = {
        {gpu_plan::Pick::norm_row64, {kAnyT, kAnyT, kAnyT}, {kRmsNormRow64Twin16 + 1, kRmsNormRow64Twin8 + 1}, 0, gpu_plan::kFills, gpu_plan::kFills, {}, {0, 32 * kThreads}},
    };
    // A clip's segments of lanes where every head is at most 128 wide, a call's width being the widest head rounded up to a power of two, and its blocks fill every compute unit (kFills).
    static constexpr gpu_plan::Row kClipRows[] = {
        {gpu_plan::Pick::l2_lanes, {kAnyT, kAnyT, kAnyT}, {kL2ClipLanes + 1}, 0, gpu_plan::kFills, gpu_plan::kFills, {}, {0, 128}},
    };
    // A query mix's row form, asked an item, its width the values and its outputs the item's held rows, over at least a row a compute unit (kFills).
    static constexpr gpu_plan::Row kQueryRows[] = {
        {gpu_plan::Pick::query_rows, {kAnyT, kAnyT, kAnyT}, {kQueryMixRows1 + 1, kQueryMixRows2 + 1, kQueryMixRows3 + 1, kQueryMixRows4 + 1, kQueryMixRows5 + 1}, 0, gpu_plan::kFills, gpu_plan::kFills, {}, {0, kQueryMixHeld}, {1, kQueryMixRowsItems}},
    };
    // The build of a query mix's other items where each holds at most kQueryMixFew rows, a call's outputs being the most an item holds.
    static constexpr gpu_plan::Row kQueryFewRows[] = {
        {gpu_plan::Pick::query_few, {kAnyT, kAnyT, kAnyT}, {kQueryMix4 + 1}, 0, 0, 0, {}, {}, {0, kQueryMixFew}},
    };
    // The gated delta rule's short build where every view holds at most 8 rows, a call's outputs being the most a view holds.
    static constexpr gpu_plan::Row kDeltaRuleRows[] = {
        {gpu_plan::Pick::delta_short, {kAnyT, kAnyT, kAnyT}, {kGatedDeltaRuleShort + 1}, 0, 0, 0, {}, {}, {0, 8}},
    };
    // The fused delta step's row builds take views of one row at K and V heads of 128 on 64-lane waves with two counters a (view, K head) (delta_call), at two blocks a unit where whole heads pass the units (kPastUnits).
    // Its V split takes views of several rows at V heads of 64 or more in 32-column blocks where the split fills the device and whole heads do not (kFills).
    static constexpr gpu_plan::Row kDeltaStepRows[] = {
        {gpu_plan::Pick::delta_row, {kAnyT, kAnyT, kAnyT}, {kDeltaStepRow + 1}, gpu_plan::kWave64, gpu_plan::kPastUnits, 0, {0, kDeltaCounters / 2}, {kDeltaHead, kDeltaHead}, {kDeltaHead, kDeltaHead}, {1, 1}},
        {gpu_plan::Pick::delta_split, {kAnyT, kAnyT, kAnyT}, {kDeltaStepSplit + 1}, 0, gpu_plan::kFills, gpu_plan::kFills, {}, {}, {64, kDeltaHead}, {2, kDeltaRows}, {}, {}, gpu_plan::Tier::bits, gpu_plan::v_blocks},
        {gpu_plan::Pick::delta_row_two, {kAnyT, kAnyT, kAnyT}, {kDeltaStepRowOcc2 + 1}, gpu_plan::kWave64, gpu_plan::kPastUnits, gpu_plan::kPastUnits, {0, kDeltaCounters / 2}, {kDeltaHead, kDeltaHead}, {kDeltaHead, kDeltaHead}, {1, 1}},
    };
    // The routed combine four outputs a thread, its outputs whole groups of four (quads) and its entries' parts within 32-bit offsets.
    static constexpr gpu_plan::Row kCombineRows[] = {
        {gpu_plan::Pick::combine4, {kAnyT, kAnyT, kAnyT}, {kMoeCombine4 + 1}, 0, 0, 0, {}, {}, {}, {}, {}, {0, (1ull << 32) - 1}, gpu_plan::Tier::bits, gpu_plan::quads},
    };
    // The entry rule's fusions over llmx_hc_entry_row, its one-row build, which mixes the entry's shapes under --kernels generic: a held inject with the mix of its one row, and 2 to kEntryColumns rows a launch.
    static constexpr gpu_plan::Row kHcEntryPlan[] = {
        {gpu_plan::Pick::hc_entry, {kQ8T, kAnyT, kAnyT}, {kHcEntry + 1}, gpu_plan::kWave64, gpu_plan::kInt8, gpu_plan::kInt8, {}, {}, {}, {1, 1}},
        {gpu_plan::Pick::hc_entry_rows, {kQ8T, kAnyT, kAnyT}, {kHcEntryRows + 1}, gpu_plan::kWave64, gpu_plan::kInt8, gpu_plan::kInt8, {}, {}, {}, {2, kEntryColumns}},
    };
    // Gate mix items with their down steps at one row, one launch over the downs, the gate products and the mix with the bits of each apart, a build for a plain out and each twin class.
    static constexpr gpu_plan::Row kGateMixPlan[] = {
        {gpu_plan::Pick::gate_steps, {kF32T, kAnyT, kAnyT}, {kNormedGateMix + 1, kNormedGateMixTwin16 + 1, kNormedGateMixTwin8 + 1}, gpu_plan::kWave64, 0, 0, {1, 3}, {}, {kGateRank, kGateRank}, {1, 1}},
    };
    // A normed query mix of one held row, the mix and a norm a query in one launch with the bits of each apart, a call's outputs being the item's rows and its columns the queries, at most kQueryMixNorms (query_mix_args).
    static constexpr gpu_plan::Row kQueryNormPlan[] = {
        {gpu_plan::Pick::mix_norm, {kAnyT, kAnyT, kAnyT}, {kQueryMixNorm + 1}, 0, 0, 0, {}, {1, kQueryMixHeld}, {1, kQueryMixNormItems}},
    };
    // Up to three grouped norms of up to kGroupRows rows, each into an F32 product, in one launch with the bits of the norm and then the product.
    static constexpr gpu_plan::Row kNormedProductPlan[] = {
        {gpu_plan::Pick::norm_in_product, {kF32T, kAnyT, kAnyT}, {kMatmulNormedF32 + 1}, 0, 0, 0, {1, kGroupRows}, {1, kNormWidth}, {}, {1, 3}},
    };
    // A ring convolution's builds with llmx_conv_ring's bits, a call's rows its longest view, its width the channels, its outputs the mix's queries or 0 and its columns the views.
    // They take a pending whole sum in the launch (kWholeSum), a one-row convolution's mix after it, and a view of kConvPartsFrom rows or more in parts; the sum's twin needs a collective, so backend-rocm's conv_sums holds it.
    static constexpr gpu_plan::Row kConvRingPlan[] = {
        {gpu_plan::Pick::ring_sum, {kAnyT, kAnyT, kAnyT}, {kConvRingSum + 1}, 0, gpu_plan::kWholeSum, gpu_plan::kWholeSum, {}, {}, {0, 0}},
        {gpu_plan::Pick::ring_mix, {kAnyT, kAnyT, kAnyT}, {kConvRingMix4 + 1}, 0, 0, 0, {1, 1}, {}, {1, ~0ull}, {1, 1}},
        {gpu_plan::Pick::ring_parts, {kAnyT, kAnyT, kAnyT}, {kConvRingParts + 1}, 0, gpu_plan::kWholeSum, 0, {kConvPartsFrom, ~0ull}, {}, {0, 0}},
    };
    // A gate mix's wide F32 forget and gain products and the mix in one launch an item with the bits of the products and then the mix, a call's width its rank, its outputs the item width and its columns the items.
    // Prompt runs the tile does not split, the wide weights, one input an item and the mix's form stay the call site's conditions (mix_tile).
    static constexpr gpu_plan::Row kTileMixPlan[] = {
        {gpu_plan::Pick::mix_in_tile, {kF32T, kAnyT, kAnyT}, {kF32TileMix + 1}, 0, 0, 0, {}, {32, ~0ull}, {1, ~0ull}, {1, ~0ull}},
    };
    // A tensor group's striped sum with the next entry norm, a call's rows and width the sum's and its columns the members; the twin's class picks the build (group_sum_norm).
    // Its twin, the sum and then the held norm, needs a collective, so backend-rocm's striped_sums holds it; crossover, widths, transport and the twin's class stay the collective's conditions (collective_core.hpp, sum_norm).
    static constexpr gpu_plan::Row kGroupSumPlan[] = {
        {gpu_plan::Pick::sum_norm, {kAnyT, kAnyT, kAnyT}, {kGroupSumNorm16 + 1, kGroupSumNorm8 + 1}, 0, 0, 0, {}, {}, {}, {2, ~0ull}},
    };
    // BF16 decode rows at bf16 on llmx_bf16_cols, which have the BF16 tile's bits, a call's rows the input rows, its outputs all its projections' and its columns the projections in the launch (bf16_call).
    // One 8-row tile reads F32 X, in the half-width build where kHalfWave says its blocks would leave a second wave; 2 or 4 tiles read the BF16 twin, in the wide build where kWideTwin says it timed faster (docs/CUDA.md, BF16 decode columns).
    static constexpr gpu_plan::Row kBF16ColRows[] = {
        {gpu_plan::Pick::bf16_cols1_half, {(int)quant::GGML_TYPE_BF16, kAnyT, kAnyT}, {kBF16Cols1Half + 1}, 0, gpu_plan::kHalfWave, gpu_plan::kHalfWave, {1, 8}},
        {gpu_plan::Pick::bf16_cols1, {(int)quant::GGML_TYPE_BF16, kAnyT, kAnyT}, {kBF16Cols1 + 1}, 0, 0, 0, {1, 8}},
        {gpu_plan::Pick::bf16_twin_wide, {(int)quant::GGML_TYPE_BF16, kAnyT, kAnyT}, {kBF16Cols2Wide + 1, kTwinBF16 + 1}, 0, gpu_plan::kWideTwin, gpu_plan::kWideTwin, {9, 16}, {}, {}, {}, {}, {}, gpu_plan::Tier::bits, nullptr, 0, gpu_plan::Budget::twin, 1},
        {gpu_plan::Pick::bf16_twin_wide, {(int)quant::GGML_TYPE_BF16, kAnyT, kAnyT}, {kBF16Cols4Wide + 1, kTwinBF16 + 1}, 0, gpu_plan::kWideTwin, gpu_plan::kWideTwin, {17, 32}, {}, {}, {}, {}, {}, gpu_plan::Tier::bits, nullptr, 0, gpu_plan::Budget::twin, 1},
        {gpu_plan::Pick::bf16_twin, {(int)quant::GGML_TYPE_BF16, kAnyT, kAnyT}, {kBF16Cols2 + 1, kTwinBF16 + 1}, 0, 0, 0, {9, 16}, {}, {}, {}, {}, {}, gpu_plan::Tier::bits, nullptr, 0, gpu_plan::Budget::twin, 1},
        {gpu_plan::Pick::bf16_twin, {(int)quant::GGML_TYPE_BF16, kAnyT, kAnyT}, {kBF16Cols4 + 1, kTwinBF16 + 1}, 0, 0, 0, {17, 32}, {}, {}, {}, {}, {}, gpu_plan::Tier::bits, nullptr, 0, gpu_plan::Budget::twin, 1},
    };
    // q's and k's norm-ropes and the KV write in one launch, a block a (row, head) of heads up to a block wide, with the bits of the ops one at a time.
    static constexpr gpu_plan::Row kRopeKvPlan[] = {
        {gpu_plan::Pick::rope_write, {kAnyT, kAnyT, kAnyT}, {kNormRopeKv + 1}, 0, 0, 0, {}, {1, kThreads}},
    };
    // The partial form with strided q, indexer heads and the auxiliary rows, its heads, indexer heads and auxiliary width up to a block wide, with the same bits.
    static constexpr gpu_plan::Row kRopeKvAuxPlan[] = {
        {gpu_plan::Pick::rope_write_aux, {kAnyT, kAnyT, kAnyT}, {kNormRopeKvAux + 1}, 0, 0, 0, {}, {1, kThreads}, {0, kThreads}, {0, kThreads}},
    };
    // The selection's scores of a view's rows by their count and head width: the tile of 32 rows by 32 groups from kScoreTileRows rows of heads up to 128 wide, with the row kernel's bits.
    static constexpr gpu_plan::Row kKvScoreRows[] = {
        {gpu_plan::Pick::kv_scores_tile, {kAnyT, kAnyT, kAnyT}, {kKvIndexScoresTile + 1}, 0, 0, 0, {kScoreTileRows, ~0ull}, {1, 128}},
    };
    // Sparse attention with a sink by its rows, heads, head width and heads a block (cols), each row with its _terms builds: the 32-head tile pair from kSparseWideRows rows, then the few-row pair's scores below them.
    static constexpr gpu_plan::Row kSparseRows[] = {
        {gpu_plan::Pick::sparse_tile32, {kAnyT, kAnyT, kAnyT}, {kSparseScoresTile32 + 1, kSparseValuesTile32 + 1, kSparseScoresTile32Terms + 1, kSparseValuesTile32Terms + 1}, 0, 0, 0, {kSparseWideRows, ~0ull}, {1, kSparseTileHeads32}},
        {gpu_plan::Pick::sparse_few32, {kAnyT, kAnyT, kAnyT}, {kSparseScoresFew32 + 1, kSparseScoresFew32Terms + 1}, 0, 0, 0, {1, kSparseWideRows - 1}, {}, {}, {32, 32}},
        {gpu_plan::Pick::sparse_few16, {kAnyT, kAnyT, kAnyT}, {kSparseScoresFew16 + 1, kSparseScoresFew16Terms + 1}, 0, 0, 0, {1, kSparseWideRows - 1}, {}, {}, {16, 16}},
        {gpu_plan::Pick::sparse_few8, {kAnyT, kAnyT, kAnyT}, {kSparseScoresFew8 + 1, kSparseScoresFew8Terms + 1}, 0, 0, 0, {1, kSparseWideRows - 1}, {}, {}, {8, 8}},
        {gpu_plan::Pick::sparse_few4, {kAnyT, kAnyT, kAnyT}, {kSparseScoresFew4 + 1, kSparseScoresFew4Terms + 1}, 0, 0, 0, {1, kSparseWideRows - 1}, {}, {}, {4, 4}},
    };
    // The few-row pair's values by the same numbers, asked once a call after its scores: two columns a lane where they still fill the units (kFills), then the heads a block; every build keeps the generic pair's bits.
    static constexpr gpu_plan::Row kSparseValueRows[] = {
        {gpu_plan::Pick::sparse_few16x2, {kAnyT, kAnyT, kAnyT}, {kSparseValuesFew16x2 + 1, kSparseValuesFew16x2Terms + 1}, 0, gpu_plan::kFills, gpu_plan::kFills, {1, kSparseWideRows - 1}, {}, {}, {16, 16}},
        {gpu_plan::Pick::values_few16, {kAnyT, kAnyT, kAnyT}, {kSparseValuesFew16 + 1, kSparseValuesFew16Terms + 1}, 0, 0, 0, {1, kSparseWideRows - 1}, {}, {}, {16, 16}},
        {gpu_plan::Pick::values_few8, {kAnyT, kAnyT, kAnyT}, {kSparseValuesFew8 + 1, kSparseValuesFew8Terms + 1}, 0, 0, 0, {1, kSparseWideRows - 1}, {}, {}, {8, 8}},
        {gpu_plan::Pick::values_few4, {kAnyT, kAnyT, kAnyT}, {kSparseValuesFew4 + 1, kSparseValuesFew4Terms + 1}, 0, 0, 0, {1, kSparseWideRows - 1}, {}, {}, {4, 4}},
    };
    // Sparse decode attention by its rows, head width, ids a split and the heads a block that fill the units (cols): the phased builds of 256-wide heads whose split fits a block where the profile takes them (kFills), then four heads a block.
    static constexpr gpu_plan::Row kSparseVecRows[] = {
        {gpu_plan::Pick::vec_g8_phased, {kAnyT, kAnyT, kAnyT}, {kSparseVec256G8Phased + 1}, 0, gpu_plan::kFills, gpu_plan::kFills, {}, {256, 256}, {1, kThreads}, {8, 8}},
        {gpu_plan::Pick::vec_g4_phased, {kAnyT, kAnyT, kAnyT}, {kSparseVec256G4Phased + 1}, 0, gpu_plan::kFills, gpu_plan::kFills, {}, {256, 256}, {1, kThreads}, {4, 4}},
        {gpu_plan::Pick::vec_g2_phased, {kAnyT, kAnyT, kAnyT}, {kSparseVec256G2Phased + 1}, 0, gpu_plan::kFills, gpu_plan::kFills, {}, {256, 256}, {1, kThreads}, {2, 2}},
        {gpu_plan::Pick::vec_phased, {kAnyT, kAnyT, kAnyT}, {kSparseVec256Phased + 1}, 0, gpu_plan::kFills, gpu_plan::kFills, {}, {256, 256}, {1, kThreads}, {1, 1}},
        {gpu_plan::Pick::vec_g4, {kAnyT, kAnyT, kAnyT}, {kSparseVecG4 + 1, kSparseVec256G4 + 1}, 0, 0, 0, {}, {128, 256}, {}, {4, 4}},
    };
    // A one-column int8 Q8_0 half-block row by its spans of half a wave's blocks: the held builds of 2 to kHeldSpans spans (kHeldSpans32 on a 32-lane wave), then a 64-lane wave's halves as two rows up to 16 blocks.
    static constexpr gpu_plan::Row kHalfRows[] = {
        {gpu_plan::Pick::q8_held, {kQ8T, kAnyT, kAnyT}, {kHalf8x1h2 + 1, kHalf8x1h3 + 1, kHalf8x1h4 + 1, kHalf8x1h5 + 1, kHalf8x1h6 + 1, kHalf8x1h7 + 1, kHalf8x1h8 + 1, kHalf8x1h9 + 1}, gpu_plan::kWave64, gpu_plan::kInt8, gpu_plan::kInt8, {}, {1025, kHeldSpans * 1024}},
        {gpu_plan::Pick::q8_held, {kQ8T, kAnyT, kAnyT}, {kHalf8x1h2 + 1, kHalf8x1h3 + 1, kHalf8x1h4 + 1, kHalf8x1h5 + 1}, gpu_plan::kWave32, gpu_plan::kInt8, gpu_plan::kInt8, {}, {513, kHeldSpans32 * 512}},
        {gpu_plan::Pick::q8_paired, {kQ8T, kAnyT, kAnyT}, {kHalf8x1p + 1}, gpu_plan::kWave64, gpu_plan::kInt8, gpu_plan::kInt8, {}, {0, 512}},
    };
    // One column's calls of a group in one launch, a call's columns the calls and its outputs their summed rows: a held build's pair or list, then the 16-bit build's pair, with its walks on a 64-lane wave only.
    // Every call keeps the bits of its own launch, and the summed rows' build picks the kernel (calls_build); the inputs' twins stay the call site's conditions (inputs_list, rows_pair).
    static constexpr gpu_plan::Row kPairRows[] = {
        {gpu_plan::Pick::q8_held_pair, {kQ8T, kAnyT, kAnyT}, {kHalf8x1h2Pair + 1, kHalf8x1h3Pair + 1, kHalf8x1h4Pair + 1, kHalf8x1h5Pair + 1, kHalf8x1h6Pair + 1, kHalf8x1h7Pair + 1, kHalf8x1h8Pair + 1, kHalf8x1h9Pair + 1}, gpu_plan::kWave64, gpu_plan::kInt8, gpu_plan::kInt8, {}, {1025, kHeldSpans * 1024}, {}, {2, 2}, {}, {}, gpu_plan::Tier::bits, gpu_plan::q8_half_blocks},
        {gpu_plan::Pick::q8_held_pair, {kQ8T, kAnyT, kAnyT}, {kHalf8x1h2Pair + 1, kHalf8x1h3Pair + 1, kHalf8x1h4Pair + 1, kHalf8x1h5Pair + 1}, gpu_plan::kWave32, gpu_plan::kInt8, gpu_plan::kInt8, {}, {513, kHeldSpans32 * 512}, {}, {2, 2}, {}, {}, gpu_plan::Tier::bits, gpu_plan::q8_half_blocks},
        {gpu_plan::Pick::q8_held_list, {kQ8T, kAnyT, kAnyT}, {kHalf8x1h2List + 1, kHalf8x1h3List + 1, kHalf8x1h4List + 1, kHalf8x1h5List + 1, kHalf8x1h6List + 1, kHalf8x1h7List + 1, kHalf8x1h8List + 1, kHalf8x1h9List + 1}, gpu_plan::kWave64, gpu_plan::kInt8, gpu_plan::kInt8, {}, {1025, kHeldSpans * 1024}, {}, {3, kListCalls}, {}, {}, gpu_plan::Tier::bits, gpu_plan::q8_half_blocks},
        {gpu_plan::Pick::q8_held_list, {kQ8T, kAnyT, kAnyT}, {kHalf8x1h2List + 1, kHalf8x1h3List + 1, kHalf8x1h4List + 1, kHalf8x1h5List + 1}, gpu_plan::kWave32, gpu_plan::kInt8, gpu_plan::kInt8, {}, {513, kHeldSpans32 * 512}, {}, {3, kListCalls}, {}, {}, gpu_plan::Tier::bits, gpu_plan::q8_half_blocks},
        {gpu_plan::Pick::q8_pair16, {kQ8T, kAnyT, kAnyT}, {kRows16x1Pair + 1, kRows16x1Walk2Pair + 1, kRows16x1Walk3Pair + 1, kRows16x1Walk5Pair + 1}, gpu_plan::kWave64, gpu_plan::kInt8, 0, {}, {}, {}, {2, 2}},
        {gpu_plan::Pick::q8_pair16, {kQ8T, kAnyT, kAnyT}, {kRows16x1Pair + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0, {}, {}, {}, {2, 2}},
    };
    // A tensor group's one-shot sum of exactly the rows a held row launch wrote last, a call's width and outputs the launch's and its columns the members: the held build that pushes its rows to the peers and takes the sum too.
    // It keeps the held build's and llmx_group_sum's bits, its twin needs a collective (backend-rocm held_push), and held_push_members and the one-shot over peer writes stay the collective's conditions (push_rows).
    static constexpr gpu_plan::Row kPushRows[] = {
        {gpu_plan::Pick::q8_held_walk, {kQ8T, kAnyT, kAnyT}, {kHalf8x1h2w + 1, kHalf8x1h3w + 1, kHalf8x1h4w + 1, kHalf8x1h5w + 1, kHalf8x1h6w + 1, kHalf8x1h7w + 1, kHalf8x1h8w + 1, kHalf8x1h9w + 1}, gpu_plan::kWave64, gpu_plan::kInt8, gpu_plan::kInt8, {}, {1025, kHeldSpans * 1024}, {}, {2, ~0ull}},
    };
    // The same row's stepped builds: two rows a wave from the profile's output count, a step at a time under a wave's blocks and four from q8_decode_four_steps_from blocks, then one row a wave a step at a time.
    // Two rows a wave of the plain build are reached only on a 32-lane wave, as the held builds take its widths on 64; a 32-lane row comes first, as its widths are the narrower.
    static constexpr gpu_plan::Row kStepRows[] = {
        {gpu_plan::Pick::q8_two_step1, {kQ8T, kAnyT, kAnyT}, {kHalf8x1r2s1 + 1}, gpu_plan::kWave32, gpu_plan::kInt8 | gpu_plan::kTwoRowOutputs, gpu_plan::kInt8 | gpu_plan::kTwoRowOutputs, {}, {0, 1023}},
        {gpu_plan::Pick::q8_two_step1, {kQ8T, kAnyT, kAnyT}, {kHalf8x1r2s1 + 1}, gpu_plan::kWave64, gpu_plan::kInt8 | gpu_plan::kTwoRowOutputs, gpu_plan::kInt8 | gpu_plan::kTwoRowOutputs, {}, {0, 2047}},
        {gpu_plan::Pick::q8_two_step4, {kQ8T, kAnyT, kAnyT}, {kHalf8x1r2s4 + 1}, 0, gpu_plan::kInt8 | gpu_plan::kTwoRowOutputs | gpu_plan::kFourStepRow, gpu_plan::kInt8 | gpu_plan::kTwoRowOutputs | gpu_plan::kFourStepRow},
        {gpu_plan::Pick::q8_two_rows, {kQ8T, kAnyT, kAnyT}, {kHalf8x1r2 + 1}, gpu_plan::kWave32, gpu_plan::kInt8 | gpu_plan::kTwoRowOutputs, gpu_plan::kInt8 | gpu_plan::kTwoRowOutputs},
        {gpu_plan::Pick::q8_step1, {kQ8T, kAnyT, kAnyT}, {kHalf8x1s1 + 1}, gpu_plan::kWave32, gpu_plan::kInt8 | gpu_plan::kTwoRowOutputs, gpu_plan::kInt8, {}, {0, 1023}},
        {gpu_plan::Pick::q8_step1, {kQ8T, kAnyT, kAnyT}, {kHalf8x1s1 + 1}, gpu_plan::kWave64, gpu_plan::kInt8 | gpu_plan::kTwoRowOutputs, gpu_plan::kInt8, {}, {0, 2047}},
    };
    // A Q8_0 call of 2 to 16 columns, past 16 the chunked build's form: the half form's builds of 11 to 15 columns at 9 to 15, then each form's four-row build where kFourRowOutputs.
    // A half build of 9 or 10 columns would issue its last group's twin loads one at a time, so those take the 11-column build (docs/src/backends-gpu.md).
    static constexpr gpu_plan::Row kColumnBuildRows[] = {
        {gpu_plan::Pick::q8_half_wide, {kQ8T, kAnyT, kAnyT}, {kHalf8x11 + 1, kHalf8x12 + 1, kHalf8x13 + 1, kHalf8x14 + 1, kHalf8x15 + 1}, 0, gpu_plan::kInt8, gpu_plan::kInt8, {}, {}, {}, {9, 15}, {}, {}, gpu_plan::Tier::bits, gpu_plan::q8_half_blocks},
        {gpu_plan::Pick::q8_four_rows, {kQ8T, kAnyT, kAnyT}, {kHalf8x2r4 + 1, kHalf8x4r4 + 1, kHalf8x8r4 + 1, kHalf8x16r4 + 1}, 0, gpu_plan::kInt8 | gpu_plan::kFourRowOutputs, gpu_plan::kInt8 | gpu_plan::kFourRowOutputs, {}, {}, {}, {2, ~0ull}, {}, {}, gpu_plan::Tier::bits, gpu_plan::q8_half_blocks},
        {gpu_plan::Pick::q8_four_rows, {kQ8T, kAnyT, kAnyT}, {kRows8x2r4 + 1, kRows8x4r4 + 1, kRows8x8r4 + 1}, 0, gpu_plan::kInt8 | gpu_plan::kFourRowOutputs, gpu_plan::kInt8 | gpu_plan::kFourRowOutputs, {}, {}, {}, {2, 8}, {}, {}, gpu_plan::Tier::bits, gpu_plan::q8_odd_blocks},
        {gpu_plan::Pick::q8_four_rows, {kQ8T, kAnyT, kAnyT}, {kRows16x2r4 + 1, kRows16x4r4 + 1, kRows16x8r4 + 1}, 0, gpu_plan::kInt8 | gpu_plan::kFourRowOutputs, gpu_plan::kFourRowOutputs, {}, {}, {}, {2, 8}},
        {gpu_plan::Pick::q8_four_rows, {kQ8T, kAnyT, kAnyT}, {kRows16x16r4 + 1}, gpu_plan::kWave64, gpu_plan::kInt8 | gpu_plan::kFourRowOutputs, gpu_plan::kFourRowOutputs, {}, {}, {}, {9, 16}},
    };
    // One table with its op, which a table must be sound to be (gpu_plan::sound).
    template <const auto& Rows, class F>
    static void table(gpu_plan::Op op, F& f) {
        static_assert(gpu_plan::sound(Rows));
        f(op, Rows);
    }
    // Every table with its op, the one list plan_rows and row_of walk.
    template <class F>
    static void tables(F&& f) {
        table<kPlaceRows>(gpu_plan::Op::rows_place, f), table<kStagedRows>(gpu_plan::Op::rows_staged, f), table<kSetTileRows>(gpu_plan::Op::prompt_tile, f), table<kRepackRows>(gpu_plan::Op::repack, f);
        table<kRouteRows>(gpu_plan::Op::moe_route, f), table<kStepUpRows>(gpu_plan::Op::moe_up, f), table<kStepDownRows>(gpu_plan::Op::moe_down, f), table<kStepGroupRows>(gpu_plan::Op::moe_grouped, f), table<kMoeStepRows>(gpu_plan::Op::moe_step, f);
        table<kAttentionRows>(gpu_plan::Op::attention_tile, f), table<kHcMixRows>(gpu_plan::Op::hyper_mix, f), table<kHcJoinRows>(gpu_plan::Op::hyper_join, f), table<kSelectKvRows>(gpu_plan::Op::select_kv, f);
        table<kIndexScoreRows>(gpu_plan::Op::index_scores, f), table<kColumnRows>(gpu_plan::Op::dense_columns, f), table<kDenseGroupRows>(gpu_plan::Op::dense_group, f), table<kLaneRows>(gpu_plan::Op::attention_lanes, f);
        table<kStandInRows>(gpu_plan::Op::prompt_stand_in, f), table<kRoutedRows>(gpu_plan::Op::routed_rows, f), table<kKvScoreRows>(gpu_plan::Op::kv_scores, f);
        table<kSparseRows>(gpu_plan::Op::sparse_rows, f), table<kSparseValueRows>(gpu_plan::Op::sparse_values, f), table<kSparseVecRows>(gpu_plan::Op::sparse_vec, f);
        table<kHalfRows>(gpu_plan::Op::rows_half, f), table<kStepRows>(gpu_plan::Op::rows_steps, f), table<kColumnBuildRows>(gpu_plan::Op::rows_columns, f), table<kExactColRows>(gpu_plan::Op::exact_columns, f), table<kRoutedTileRows>(gpu_plan::Op::routed_tile, f);
        table<kConvRows>(gpu_plan::Op::conv_rows, f), table<kGluRows>(gpu_plan::Op::routed_glu, f), table<kRouteStepRows>(gpu_plan::Op::route_step, f), table<kSlotRows>(gpu_plan::Op::expert_slots, f);
        table<kNormRows>(gpu_plan::Op::norm_rows, f), table<kClipRows>(gpu_plan::Op::clip_rows, f), table<kQueryRows>(gpu_plan::Op::query_mix_rows, f), table<kQueryFewRows>(gpu_plan::Op::query_mix_few, f);
        table<kDeltaRuleRows>(gpu_plan::Op::delta_rule, f), table<kDeltaStepRows>(gpu_plan::Op::delta_step, f);
        table<kCombineRows>(gpu_plan::Op::moe_combine, f), table<kHcEntryPlan>(gpu_plan::Op::hyper_entry, f), table<kGateMixPlan>(gpu_plan::Op::gate_mix, f), table<kQueryNormPlan>(gpu_plan::Op::query_norm, f), table<kNormedProductPlan>(gpu_plan::Op::normed_product, f);
        table<kRopeKvPlan>(gpu_plan::Op::rope_kv, f), table<kRopeKvAuxPlan>(gpu_plan::Op::rope_kv_aux, f), table<kConvRingPlan>(gpu_plan::Op::conv_ring, f), table<kGroupSumPlan>(gpu_plan::Op::group_sum, f),
        table<kTileMixPlan>(gpu_plan::Op::tile_mix, f), table<kPairRows>(gpu_plan::Op::rows_pair, f);
        table<kBF16ColRows>(gpu_plan::Op::bf16_columns, f), table<kPushRows>(gpu_plan::Op::rows_push, f);
        table<kRelTilePlan>(gpu_plan::Op::rel_tile, f);
        table<kGroupNormRows>(gpu_plan::Op::group_norm, f), table<kStreamMixRows>(gpu_plan::Op::stream_mix, f), table<kStreamInjectRows>(gpu_plan::Op::stream_inject, f);
    }
    // The gfx12 matrix tile for a prompt's routed Q4_K groups at 16-bit activations, any number of projections (docs/DEVICE-TUNING.md, gfx12 matrix tile).
    static constexpr gpu_plan::Row kRoutedTileRows[] = {
        {gpu_plan::Pick::routed_mat_tile, {kQ4KT, kAnyT, kAnyT}, {kRoutedTileQ4K16Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
    };
    // Each table's live rows, a bit each, among those whose modules, wave size, profile and kernels this backend has: the rows of the family's bits unless --kernels generic, and the rows of another order under --numerics relaxed.
    // A repack row is live only where a live row of another table reads the layout it writes, so no load writes a layout nothing reads.
    void plan_rows() {
        const bool coop = dev_.profile.select_coop_from != ~size_t(0) && kernels_[kKvIndexSelectCoop] && resident(select_coop_per_cu_, kKvIndexSelectCoop) >= 2;
        uint32_t reads_layout = 0;
        tables([&](gpu_plan::Op op, const auto& rows) {
            uint64_t live = 0;
            for (size_t i = 0; i < std::size(rows); ++i) {
                const gpu_plan::Row& r = rows[i];
                bool ok = (r.tier == gpu_plan::Tier::bits ? !generic_ : relaxed_) && (!(r.needs & gpu_plan::kWave64) || dev_.caps.subgroup_size == 64) && (!(r.needs & gpu_plan::kWave32) || dev_.caps.subgroup_size == 32) && (!(r.needs & gpu_plan::kDotModule) || dot_module_) &&
                          (!(r.needs & gpu_plan::kTileModule) || tile_module_) && (!(r.needs & gpu_plan::kSetModule) || set_module_) && (!(r.needs & gpu_plan::kCoopSelect) || coop);
                for (const uint16_t k : r.need_kernels) ok = ok && (!k || kernels_[k - 1]);
                if (!ok) continue;
                live |= 1ull << i;
                if (op != gpu_plan::Op::repack) reads_layout |= 1u << r.layout;
            }
            live_[(size_t)op] = live;
        });
        if (!(live_[(size_t)gpu_plan::Op::conv_ring] & 1)) conv_sums_ = false;
        uint64_t& repack = live_[(size_t)gpu_plan::Op::repack];
        for (size_t i = 0; i < std::size(kRepackRows); ++i)
            if (!(reads_layout >> kRepackRows[i].layout & 1)) repack &= ~(1ull << i);
    }
    template <size_t N>
    Ruled plan(gpu_plan::Op op, const gpu_plan::Row (&rows)[N], const gpu_plan::Call& c) const {
        return took(ask(op, rows, c));
    }
    // The row that would take a call, with its rule id, counted only once the call commits to it (took), so a probe that leaves it is never counted.
    template <size_t N>
    Ruled ask(gpu_plan::Op op, const gpu_plan::Row (&rows)[N], const gpu_plan::Call& c) const {
        return named(op, gpu_plan::plan(rows, live_[(size_t)op], c));
    }
    static Ruled named(gpu_plan::Op op, gpu_plan::Choice ch) { return {ch, ch.rule == 0xff ? gpu_plan::RuleId(0) : gpu_plan::RuleId((size_t)op * gpu_plan::kRuleRows + ch.rule + 1)}; }
    // Counts the row that took a call.
    Ruled took(const Ruled& r) const {
        if (r.id) ++ruled_[(r.id - 1) / gpu_plan::kRuleRows][(r.id - 1) % gpu_plan::kRuleRows];
        return r;
    }
    Ruled took(gpu_plan::Op op, gpu_plan::Choice ch) const { return took(named(op, ch)); }
    // The kinds of fallback no plan row chose, where a set or fused op that would take a call cannot; each kind's first says its line once, naming the set or op, the tensor type and the reason, and take_kernel_paths counts every one.
    // look_miss, an expert lookup that gives its step back, says no line: its row expects one in four steps at most, and the cache's look_back counts it too.
    enum class Fallback : uint8_t { set_row_major, set_wide, hc_resident, repack_memory, copy_memory, look_miss, conv_resident, pair_group, row_offset, kKinds };
    static constexpr const char* kFallbackNames[] = {"set_row_major", "set_wide", "hc_resident", "repack_memory", "copy_memory", "look_miss", "conv_resident", "pair_group", "row_offset"};
    static_assert(std::size(kFallbackNames) == (size_t)Fallback::kKinds);
    // `line` gives the kind's line, which is built only the first time; a kind whose line is empty says none.
    template <class Line>
    void fell_back(Fallback f, const Line& line) {
        if (!(said_ >> (unsigned)f & 1))
            if (const std::string l = line(); !l.empty()) core::note("%s%s", std::string(Api::prefix).c_str(), l.c_str());
        said_ |= 1u << (unsigned)f;
        ++fell_[(size_t)f];
    }
    // Each rule id's row, less one, for rule_of and take_kernel_paths.
    static const gpu_plan::Row* rule_row(size_t id) {
        static const auto rows = [] {
            std::array<const gpu_plan::Row*, (size_t)gpu_plan::Op::kOps * gpu_plan::kRuleRows> w{};
            tables([&](gpu_plan::Op op, const auto& rs) {
                for (size_t i = 0; i < std::size(rs); ++i) w[(size_t)op * gpu_plan::kRuleRows + i] = &rs[i];
            });
            return w;
        }();
        return rows[id];
    }
    // The rule id a launch of kernel k records and k's place among its row's kernels: the choice the launch names where its row launches k, else 0 the family, which launches a row's kernels too.
    static std::pair<gpu_plan::RuleId, uint8_t> rule_of(Kernel k, const Ruled& r) {
        const int at = r.id ? gpu_plan::launches(*rule_row(r.id - 1), k) : -1;
        return at < 0 ? std::pair<gpu_plan::RuleId, uint8_t>{0, 0} : std::pair<gpu_plan::RuleId, uint8_t>{r.id, (uint8_t)at};
    }
    // The expert-grouped step's choice, which fused_step and moe_step both ask: the type of the experts' gate and down, of the shared expert's three and of the router and row gate where each group agrees.
    template <class Moe, class Shared>
    Ruled step_grouped(const Moe& m, const Shared& s, size_t rows, size_t nin, size_t ff, bool int8) const {
        const auto same = [](uint32_t a, uint32_t b, uint32_t c) { return a == b && b == c ? (int)a : gpu_plan::kMixedTypes; };
        const gpu_plan::Call c{{same(m.gate.weight.type, m.down.type, m.down.type), same(s.gate.weight.type, s.up.weight.type, s.down.type), same(m.router.weight.type, s.row_gate.weight.type, s.row_gate.weight.type)},
                               rows, nin, ff, 1, (uint16_t)(int8 ? gpu_plan::kInt8 : 0)};
        return ask(gpu_plan::Op::moe_grouped, kStepGroupRows, c);
    }
    // The prompt tile's call as kSetTileRows reads it: the rows, the width, the widest projection's outputs and the projections, at the class and layout the tile runs in.
    static gpu_plan::Call tile_call(int type, const Proj* proj, size_t nproj, size_t rows, size_t nin, bool int8, bool lt8) {
        const size_t widest = std::max_element(proj, proj + nproj, [](const Proj& a, const Proj& b) { return a.nout < b.nout; })->nout;
        return {{type, kAnyT, kAnyT}, rows, nin, widest, nproj, (uint16_t)(int8 ? gpu_plan::kInt8 : 0), (uint8_t)(lt8 ? kLayoutLt8 : 0)};
    }
    // The gfx906 set's Q4_K tile (rocm/sets/gfx906) in place of the generic 8-bit tile on a call the generic tile runs unsplit, one launch a projection over the whole inner dimension.
    bool q8_tile8_gfx906(const Proj* proj, size_t nproj, const uint8_t* q, const float* d, unsigned xrow, unsigned xblock, size_t at, size_t rows, size_t nblk, int add) {
        if (!kernels_[kQ8Tile8Gfx906] || rows < 16) return false;
        size_t widest = 0;
        bool wide = (uint64_t)xblock * 32ull > 0xffffffffull;
        for (size_t pi = 0; pi < nproj; ++pi) {
            if (!proj[pi].q8_tile || proj[pi].nout < 128 || proj[pi].nout % 128 != 0) return false;
            widest = std::max(widest, proj[pi].nout);
            if (rows * proj[pi].nout * 4 > 0xffffffffull) wide = true;
        }
        const Ruled tile_rule = ask(gpu_plan::Op::prompt_tile, kSetTileRows, {{kQ8T, kAnyT, kAnyT}, rows, nblk * 32, widest, nproj, gpu_plan::kInt8, kCopyQ8T});
        if (tile_rule.pick != gpu_plan::Pick::set_q8_tile) return false;
        if (xrow != 1) return fell_back(Fallback::set_row_major, [] { return std::string("the gfx906 set's Q8_0 tile runs the generic tile: the twin is row-major"); }), false;
        if (wide) return fell_back(Fallback::set_wide, [] { return std::string("the gfx906 set's Q8_0 tile runs the generic tile: a weight or output is too wide for its 32-bit offsets"); }), false;
        took(tile_rule);
        const unsigned gy = (unsigned)((rows + 15) / 16);
        for (size_t pi = 0; pi < nproj; ++pi) {
            const unsigned gx = (unsigned)(proj[pi].nout / 128);
            launch(tile_rule, kQ8Tile8Gfx906, gx, gy,
                   Args(proj[pi].q8_tile, q, d, proj[pi].y + at * proj[pi].nout, u32(nblk), u32(proj[pi].nout), u32(rows), xblock, u32(add), gx, gy), 1, 64);
        }
        return true;
    }
    // False where it cannot run: silently on a device without the set or a shape no row of it holds, which the generic tile takes by choice, and each other kind of reason reported on stderr once.
    bool q4k_tile8_gfx906(const Proj* proj, size_t nproj, const uint8_t* q, const float* d, const void* xs, unsigned xrow, unsigned xblock, size_t at, size_t rows, size_t nblk, int add, bool lt8) {
        const size_t nsb = nblk / 8, widest = std::max_element(proj, proj + nproj, [](const Proj& a, const Proj& b) { return a.nout < b.nout; })->nout;
        // A repacked call's kernel reads lt8 records, 8 rows a tile at the tile stride nsb * 1184 (docs/src/backends-gpu.md, Q4_K repack).
        const Kernel k = lt8 ? kQ4KTTile8Gfx906 : kQ4KTile8Gfx906;
        const size_t stride = lt8 ? nsb * 1184 : nsb * 144, span = lt8 ? (widest + 7) / 8 * stride : widest * stride;
        // The kernel's offsets: a weight's in 32 bits, its rows' stride in 24 (v_mul_u32_u24) and the output's in 32.
        const bool wide = span > 0xffffffffull || stride >= (1u << 24) || rows * widest * 4 > 0xffffffffull;
        // A shape the set's tile does not win is the generic tile's by choice, not a fallback (kSetTileRows).
        const Ruled tile_rule = ask(gpu_plan::Op::prompt_tile, kSetTileRows, tile_call(kQ4KT, proj, nproj, rows, nblk * 32, true, lt8));
        if (tile_rule.pick != gpu_plan::Pick::set_tile) return false;
        if (xrow != 1) return fell_back(Fallback::set_row_major, [] { return std::string("the gfx906 set's Q4_K tile runs the generic tile: the twin is row-major"); }), false;
        if (wide) return fell_back(Fallback::set_wide, [] { return std::string("the gfx906 set's Q4_K tile runs the generic tile: a weight or output is too wide for its 32-bit offsets"); }), false;
        took(tile_rule);
        // -0 starts a sum the tile writes whole, as the generic tile's does.
        const unsigned tinit = add ? 0u : 0x80000000u;
        for (size_t pi = 0; pi < nproj; ++pi)
            launch(tile_rule, k, (unsigned)((proj[pi].nout + 63) / 64), (unsigned)((rows + 15) / 16),
                   Args(lt8 ? proj[pi].tile8 : proj[pi].w, q, d, xs, proj[pi].y + at * proj[pi].nout, u32(nsb), u32(proj[pi].nout), u32(rows), u32(stride), xblock, tinit, u32(add)), 1, 64);
        return true;
    }
    // Projections with Q4_K tile copies take the copy's build and the others the raw rows', a call for each kind at the whole group's split (`group_kper`), so a row keeps the group's parts and bits.
    void tile(const TwinKernels& tk, const Proj* proj, size_t nproj, const uint8_t* q, const float* d, const void* xs, unsigned xrow, unsigned xblock, size_t at, size_t rows, size_t tiles, size_t nin,
              int add, bool int8, bool own, size_t group_kper = 0) {
        const size_t nblk = nin / 32;
        size_t own_kper[kTileProj] = {};
        for (size_t pi = 0; own && pi < nproj; ++pi) own_kper[pi] = split_blocks(dev_.profile, dev_.caps, (proj[pi].nout + kTileOut - 1) / kTileOut * tiles, nblk);
        if (own && std::any_of(own_kper, own_kper + nproj, [&](size_t k) { return k != own_kper[0]; })) {
            bool taken[kTileProj] = {};
            for (size_t a = 0; a < nproj; ++a) {
                Proj same[kTileProj];
                size_t n = 0;
                for (size_t b = a; b < nproj && !taken[a]; ++b)
                    if (!taken[b] && own_kper[b] == own_kper[a]) same[n++] = proj[b], taken[b] = b != a;
                if (n) tile(tk, same, n, q, d, xs, xrow, xblock, at, rows, tiles, nin, add, int8, true, group_kper);
                taken[a] = true;
            }
            return;
        }
        // The tall build where the profile's tile_rows_for takes the tallest height; the split stays the 64-output build's, so both builds give the same bits.
        size_t outputs = 0, gx64 = 0;
        for (size_t pi = 0; pi < nproj; ++pi) {
            outputs += proj[pi].nout;
            gx64 += (proj[pi].nout + kTileOut - 1) / kTileOut;
        }
        const size_t tall_from = int8 ? dev_.profile.qtile_tall_from_8bit : dev_.profile.qtile_tall_from;
        // A gfx12 device runs the 16-bit Q4_K tile on its matrix unit, with the same grid, parts and bits (docs/DEVICE-TUNING.md, gfx12 matrix tile).
        const Ruled mat_rule = ask(gpu_plan::Op::prompt_tile, kSetTileRows, tile_call(tk.tile[0] == kTileQ4K16 ? kQ4KT : kAnyT, proj, nproj, rows, nin, int8, false));
        const bool mat = mat_rule.pick == gpu_plan::Pick::mat_tile;
        const bool tall = !mat && tk.tall[int8] != kKernels && (tk.tall[int8] < kTallQ4K8 || Api::int8_tensor_tiles) && tile_rows_for(dev_.caps, dev_.profile, kTileOut, kTileOut, kTileOutTall, outputs, tiles, nin, tall_from, int8) == kTileOutTall;
        // A call of more than kTileRows rows takes the K-quants' square build, whose 128 rows read each weight half as often; the 64-row build keeps shorter calls from running half-empty blocks.
        const bool square = tall && int8 && tk.square != kKernels && rows > kTileRows;
        const size_t per = tall ? kTileOutTall : kTileOut, trows = square ? kTileRowsTall : kTileRows;
        const size_t kper = group_kper ? group_kper : own ? own_kper[0] : split_blocks(dev_.profile, dev_.caps, gx64 * tiles, nblk);
        const size_t marked = size_t(std::count_if(proj, proj + nproj, [](const Proj& p) { return p.tile8 != nullptr; }));
        const size_t held = int8 && !tall && tk.tile[1] == kTileQ4K8 && kernels_[kTileQ4KT8] ? marked : 0;
        if (marked && !held) throw std::logic_error(Api::prefix + "a prompt tile that does not know a repacked matrix's layout (lt8)");
        if (held && held < nproj) {
            for (const bool kind : {true, false}) {
                Proj sp[kTileProj];
                size_t n = 0;
                for (size_t pi = 0; pi < nproj; ++pi)
                    if ((proj[pi].tile8 != nullptr) == kind) sp[n++] = proj[pi];
                tile(tk, sp, n, q, d, xs, xrow, xblock, at, rows, tiles, nin, add, int8, own, kper);
            }
            return;
        }
        const size_t q8_held = live_[(size_t)gpu_plan::Op::prompt_tile] && int8 && !square && tk.tile[1] == kTile8 && kernels_[kQ8Tile8Gfx906]
                               ? size_t(std::count_if(proj, proj + nproj, [](const Proj& p) { return p.q8_tile != nullptr; })) : 0;
        if (q8_held && q8_held < nproj) {
            for (const bool kind : {true, false}) {
                Proj sp[kTileProj];
                size_t n = 0;
                for (size_t pi = 0; pi < nproj; ++pi)
                    if ((proj[pi].q8_tile != nullptr) == kind) sp[n++] = proj[pi];
                tile(tk, sp, n, q, d, xs, xrow, xblock, at, rows, tiles, nin, add, int8, own, kper);
            }
            return;
        }
        // The tile addresses a workgroup's weights and twin by 32-bit offsets off its first output and row, a Q8_0 block's 34 bytes bounding every twin type's bytes for 32 values.
        if ((nin / 32) * per * 34 + 64 > 0xffffffffull || (trows * xrow + (nin / 32) * xblock) * 32 * (int8 ? 1 : 2) > 0xffffffffull)
            throw std::runtime_error(Api::prefix + "a prompt tile's rows are too wide for its 32-bit offsets");
        TileCall c{};
        size_t gx = 0;
        for (size_t pi = 0; pi < nproj; ++pi) {
            c.w[pi] = held ? proj[pi].tile8 : proj[pi].w;
            c.y[pi] = proj[pi].y + at * proj[pi].nout;
            c.nout[pi] = proj[pi].nout;
            c.f[pi] = proj[pi].f;
            c.start[pi] = (unsigned)gx;
            gx += (proj[pi].nout + per - 1) / per;
        }
        c.nproj = (unsigned)nproj;
        c.nin = nin;
        c.nrows = rows;
        c.add = add;
        c.xrow = xrow;
        c.xblock = xblock;
        c.xs = xs;
        c.kper = (unsigned)kper;
        c.parts = (unsigned)((nblk + kper - 1) / kper);
        // A split call stays on the generic split, which the model timed faster at every split shape (docs/DEVICE-TUNING.md, gfx906 kernel set).
        // A call whose every matrix is repacked takes the set's lt8 tile, with the file-row tile's loop and bits.
        if (live_[(size_t)gpu_plan::Op::prompt_tile] && (!held || held == nproj) && int8 && !square && c.parts == 1 && tk.tile[1] == kTileQ4K8 && q4k_tile8_gfx906(proj, nproj, q, d, xs, xrow, xblock, at, rows, nblk, add, held != 0)) return;
        if (live_[(size_t)gpu_plan::Op::prompt_tile] && int8 && !square && c.parts == 1 && tk.tile[1] == kTile8 && q8_tile8_gfx906(proj, nproj, q, d, xrow, xblock, at, rows, nblk, add)) return;
        if (c.parts > 1) {
            const size_t need = tile_partials_bytes(c.parts, rows, outputs);
            if (!partials_ || partials_->size() < need) partials_ = alloc(need, Memory::device);
            c.partials = (float*)as_gpu<Api>(*partials_).data();
        }
        const Args args(c, q, d);
        if (mat) launch(took(mat_rule), kTileQ4K16Mat, (unsigned)gx, (unsigned)((rows + trows - 1) / trows), args, c.parts);
        else launch(held ? Ruled{{}, proj[0].tile8_rule} : Ruled{}, held ? kTileQ4KT8 : square ? tk.square : tall ? tk.tall[int8] : tk.tile[int8], (unsigned)gx, (unsigned)((rows + trows - 1) / trows), args, c.parts);
        if (c.parts > 1) {
            size_t g = 0;
            for (size_t pi = 0; pi < nproj; ++pi) {
                c.start[pi] = (unsigned)g;
                g += (proj[pi].nout * rows + kThreads - 1) / kThreads;
            }
            const Args rargs(c, (unsigned)g);
            launch(kTileReduce, (unsigned)std::min(g, std::max<size_t>(1, resident(reduce_per_cu_, kTileReduce))), 1, rargs);
        }
    }
    // Rows `ids` of a table through the type's gather kernel, ids on the device; an id of `nrows` or more gives a zero row.
    void gather(Kernel k, Slice dst, const void* table, size_t width, const unsigned* ids, size_t count, size_t nrows, const TypeKernels* kinds = nullptr, const WeightView* weight = nullptr) {
        span(*dst.buffer, dst.offset * sizeof(float), size_mul(size_mul(count, width), sizeof(float)));
        float* d = f32(dst);
        unsigned long long w = width;
        unsigned nr = (unsigned)std::min<size_t>(nrows, UINT32_MAX);
        // A launch holds kGridY rows, so more go in several, each row by its own id as in one launch.
        const unsigned gx = (unsigned)((width + kThreads - 1) / kThreads);
        for (size_t at = 0; at < count; at += kGridY) {
            Args args(d + at * width, table, ids + at, w, nr);
            if (kinds) put_scales(args, *kinds, *weight);
            launch(k, gx, (unsigned)std::min(kGridY, count - at), args);
        }
    }
    // Where a producer writes the twin of its output of `values` floats: once a product has read a twin, in that class, for an output of whole blocks in device memory.
    struct TwinOut {
        void* q = nullptr;
        float* d = nullptr;
        void* s = nullptr;
        bool int8 = false;
        TwinMap map{};
        size_t slot = 0;
    };
    // Its rows lie as `map` lays them out (TwinMap), the layout the product's own runs give; the twin takes the half sums too, flat or mapped, where the last tiled product read them.
    TwinOut twin_out(Slice dst, size_t values, const TwinMap& map) { return twin_out(dst, values, map, want_twin_ | (want_sums_ ? 4 : 0)); }
    // The same at an explicit level, the class (1 block-int16, 2 block-int8) plus 4 for the half sums, 0 for none.
    TwinOut twin_out(Slice dst, size_t values, const TwinMap& map, int level) {
        forget_sole(f32(dst), values);
        if (!(level & 3) || values % 32 || as_gpu<Api>(*dst.buffer).host_ptr()) return {};
        const bool int8 = (level & 3) == 2;
        const size_t slot = take_twin_slot(twin_bytes(map.total, int8));
        const TwinPlanes t = twin_planes((uint8_t*)as_gpu<Api>(*twin_[slot]).data(), map.total, int8);
        return {t.q, t.d, !(level & 4) ? nullptr : t.s, int8, map, slot};
    }
    // A twin producer's build for `m`: the map-free one where every row lies row after row or no twin is written, the one reading the map otherwise (kernels/f32.gpu, _major).
    // The callers pass the map as the last argument only to the build that declares it.
    static Kernel twin_build(Kernel k, const TwinMap& m) {
        if (!m.regions || m.flat()) return k;
        switch (k) {
        case kSiluMulTwin16: return kSiluMulTwin16Major;
        case kSiluMulTwin8: return kSiluMulTwin8Major;
        case kRmsNorm16Twin16: return kRmsNorm16Twin16Major;
        case kRmsNorm16Twin8: return kRmsNorm16Twin8Major;
        case kRmsNorm32Twin16: return kRmsNorm32Twin16Major;
        case kRmsNorm32Twin8: return kRmsNorm32Twin8Major;
        case kRmsNormRow64Twin16: return kRmsNormRow64Twin16Major;
        case kRmsNormRow64Twin8: return kRmsNormRow64Twin8Major;
        case kAttentionVec: return kAttentionVecMajor;
        case kAttentionVecMerge: return kAttentionVecMergeMajor;
        case kAttentionVec256: return kAttentionVec256Major;
        case kAttentionVecMerge256: return kAttentionVecMerge256Major;
        case kTwin16: return kTwin16Major;
        case kTwin8: return kTwin8Major;
        default: return k;
        }
    }
    // A row's mHC coefficients where pre is given and its collapse and norm with pre_in into dst where dst is given, in one launch whose roles run side by side (kernels/f32.gpu, llmx_hc_coeffs_collapse).
    void hc_launch(const Slice* pre, Slice post, Slice comb, CSlice mixes, CSlice stream, CSlice scale, CSlice base, float hc_eps, size_t iters, const Slice* dst, CSlice pre_in,
                   CSlice w, size_t rows, size_t hc, size_t dim, float eps) {
        if (pre && (!hc || hc > 16 || !dim || !iters || !std::isfinite(eps) || eps < 0.0f || !std::isfinite(hc_eps) || hc_eps < 0.0f))
            throw std::runtime_error(Api::prefix + "invalid mHC coefficient dimensions or epsilon");
        if (dst && (!hc || !dim || !std::isfinite(eps) || eps <= 0.0f)) throw std::runtime_error(Api::prefix + "invalid mHC collapse dimensions or epsilon");
        if (!rows) return;
        const size_t mix = size_mul(hc + 2, hc), n = size_mul(rows, hc), nc = size_mul(n, hc), mn = size_mul(rows, mix), xn = size_mul(rows, size_mul(hc, dim)), dn = size_mul(rows, dim);
        floats(stream, xn);
        float *a = nullptr, *b = nullptr, *c = nullptr, *o = nullptr;
        const float *m = nullptr, *sc = nullptr, *bs = nullptr, *p = nullptr, *wp = nullptr;
        if (pre) {
            for (const auto& [s, count] : {std::pair<CSlice, size_t>{*pre, n}, {post, n}, {comb, nc}, {mixes, mn}, {scale, 3}, {base, mix}}) floats(s, count);
            for (const auto& [o, on] : {std::pair<CSlice, size_t>{*pre, n}, {post, n}, {comb, nc}})
                if (overlaps(o, on, mixes, mn) || overlaps(o, on, stream, xn) || overlaps(o, on, scale, 3) || overlaps(o, on, base, mix) || (dst && overlaps(o, on, pre_in, n)))
                    throw std::runtime_error(Api::prefix + "mHC coefficient outputs overlap their inputs");
            if (overlaps(*pre, n, post, n) || overlaps(*pre, n, comb, nc) || overlaps(post, n, comb, nc)) throw std::runtime_error(Api::prefix + "mHC coefficient outputs must be disjoint");
            a = f32(*pre), b = f32(post), c = f32(comb), m = f32(mixes), sc = f32(scale), bs = f32(base);
            u32(size_mul(hc, dim));
        }
        if (dst) {
            for (const auto& [s, count] : {std::pair<CSlice, size_t>{*dst, dn}, {pre_in, n}, {w, dim}}) floats(s, count);
            if (overlaps(*dst, dn, stream, xn) || overlaps(*dst, dn, pre_in, n) || overlaps(*dst, dn, w, dim) ||
                (pre && (overlaps(*dst, dn, *pre, n) || overlaps(*dst, dn, post, n) || overlaps(*dst, dn, comb, nc) || overlaps(*dst, dn, mixes, mn) || overlaps(*dst, dn, scale, 3) || overlaps(*dst, dn, base, mix))))
                throw std::runtime_error(Api::prefix + "mHC collapse output must be disjoint from its inputs");
            o = f32(*dst), p = f32(pre_in), wp = f32(w);
        }
        const float* x = f32(stream);
        unsigned h = u32(hc), d = u32(dim), it = u32(iters), collapses = dst ? u32(rows) : 0u, blocks = u32((pre ? rows : 0) + collapses);
        // The output's twin beside it where a product reads one next, as rms_norm_rows writes it.
        StreamTwin t = dst ? stream_twin(*dst, rows, dim, {}, dim % 32 == 0) : StreamTwin{};
        const Args args(a, b, c, m, x, sc, bs, it, hc_eps, o, p, wp, h, d, eps, t.q, t.d, t.s, t.level, t.map, t.major, collapses);
        if (dst) launch_writing({{o, dn}}, kHcCoeffsCollapse, blocks, 1, args, 1, 1024);   // kernels/f32.gpu, kCollapseThreads
        else launch(kHcCoeffsCollapse, blocks, 1, args);
        if (dst) keep(t.t, o, dn);
    }
    void keep(const TwinOut& t, const float* x, size_t values) {
        if (t.q) keep_twin({x, values, t.int8, t.map, t.slot, t.s != nullptr});
    }
    // A stream or gate op's twin of its `rows` rows `width` wide, written where a product reads one next and each row is whole blocks (kernels/f32.gpu, twin_at): where it goes, its level, its map and whether the map is read.
    struct StreamTwin {
        TwinOut t;
        void* q;
        float* d;
        void* s;
        int level, major;
        TwinMap map;
    };
    StreamTwin stream_twin(Slice dst, size_t rows, size_t width, RowRuns runs, bool whole = true) {
        const TwinOut t = whole && width % 32 == 0 ? twin_out(dst, size_mul(rows, width), twin_map(runs, rows, width)) : TwinOut{};
        return {t, t.q, t.d, t.s, !t.q ? 0 : t.int8 ? 2 : 1, t.q && t.map.regions && !t.map.flat() ? 1 : 0, t.map};
    }
    // A twin kept in its slot, which a product of the same activations reads instead of making its own; a launch or copy writing its input, any other launch, a write or an allocation forgets it.
    struct Kept {
        const float* x = nullptr;
        size_t values = 0;
        bool int8 = false;
        TwinMap map{};
        size_t slot = 0;
        bool sums = false;   // whether it holds the half sums a tile reads
        bool parts = false;  // whether whole blocks of it serve a product, as held_mix's row-after-row twin of several items does
        bool brain = false;   // whether it is the BF16 twin llmx_bf16_cols reads (brain_twin) rather than a block twin
        unsigned tiles = 0;   // the BF16 twin's 8-row tiles
    };
    // Whether kept twin k is the twin of x's `blocks` blocks under `map`, or holds them as whole blocks of a parts twin (held_mix's).
    static bool serves_whole(const Kept& k, const float* x, size_t blocks, bool int8, const TwinMap& map, bool sums) {
        return k.x == x && !k.brain && k.values == blocks * 32 && k.int8 == int8 && k.map == map && (k.sums || !sums);
    }
    static bool serves_part(const Kept& k, const float* x, size_t blocks, bool int8, const TwinMap& map, bool sums) {
        const bool linear = (!map.regions || map.flat()) && (!k.map.regions || k.map.flat());
        return k.x && k.parts && linear && k.int8 == int8 && (!sums || k.sums) && x >= k.x && x + blocks * 32 <= k.x + k.values && (x - k.x) % 32 == 0 && !(x == k.x && k.values == blocks * 32);
    }
    // Whether a kept twin serves x's `blocks` blocks, so twin_of builds none.
    bool twin_kept(const float* x, size_t blocks, bool int8, const TwinMap& map) const {
        for (const Kept& k : kept_)
            if (serves_whole(k, x, blocks, int8, map, false) || serves_part(k, x, blocks, int8, map, false)) return true;
        return false;
    }
    // The one owner of forgetting kept twins: forget_written drops each whose input the `n` floats written at y meet, keeping the newer first, and forget_twins drops both.
    // Groups `ids` into `moe_tab_` once per unchanged (ids, entries, n_expert, groups, chunk) key, so consecutive routed calls (e.g. gate+up then down) reuse the table.
    struct MoeGroupKey {
        const unsigned* ids = nullptr;
        unsigned entries = 0, n_expert = 0, groups = 0, chunk = 0;
        const unsigned* tab = nullptr;
        size_t tab_floats = 0;
    };
    MoeGroupKey moe_group_{};
    unsigned* moe_group_tab(const unsigned* ids, unsigned entries, unsigned n_expert, unsigned groups, unsigned chunk) {
        const size_t tab_bytes = moe_tab_bytes(groups, entries), tab_floats = tab_bytes / sizeof(float);
        if (!moe_tab_ || moe_tab_->size() < tab_bytes) {
            moe_tab_ = alloc(tab_bytes, Memory::device);
            moe_group_ = {};
        }
        unsigned* tab = (unsigned*)as_gpu<Api>(*moe_tab_).data();
        if (moe_group_.ids == ids && moe_group_.entries == entries && moe_group_.n_expert == n_expert &&
            moe_group_.groups == groups && moe_group_.chunk == chunk && moe_group_.tab == tab)
            return tab;
        const Args gargs(ids, tab, entries, n_expert, groups, chunk);
        launch_writing({{tab, tab_floats}}, kMoeGroup, n_expert, 1, gargs);
        moe_group_ = {ids, entries, n_expert, groups, chunk, tab, tab_floats};
        return tab;
    }
    void forget_written(const float* y, size_t n) {
        forget_sole(y, n);
        if (moe_group_.ids) {
            const float* idp = (const float*)moe_group_.ids;
            const float* tbp = (const float*)moe_group_.tab;
            if ((y < idp + moe_group_.entries && idp < y + n) || (tbp && y < tbp + moe_group_.tab_floats && tbp < y + n))
                moe_group_ = {};
        }
        for (Kept& k : kept_)
            if (k.x && y < k.x + k.values && k.x < y + n) k = {};
        if (!kept_[0].x) std::swap(kept_[0], kept_[1]);
    }
    void forget_twins() {
        moe_group_ = {};
        const Kept h = is_sole(kept_[0]) ? kept_[0] : is_sole(kept_[1]) ? kept_[1] : Kept{};
        kept_ = {h, Kept{}};
    }
    // A sole twin is the only whole copy of its values, which a striped norm leaves as stripes (docs/TENSOR-SPLIT.md, section 4.3): only a write into them drops it, and a product missing it throws (find_twin).
    // sole_twin marks one; forget_sole releases it where the `n` floats at y meet its values.
    bool is_sole(const Kept& k) const { return k.x && k.x == sole_.x && k.values == sole_.values; }
    void forget_sole(const float* y, size_t n) {
        if (!sole_.x || !(y < sole_.x + sole_.values && sole_.x < y + n)) return;
        for (Kept& k : kept_)
            if (is_sole(k)) k = {};
        if (!kept_[0].x) std::swap(kept_[0], kept_[1]);
        sole_ = {};
    }
    // The slot a new twin goes into, the one not holding the newer kept twin unless the older is sole, grown to `need` bytes; a twin kept there is dropped, and the choice follows the op sequence alone.
    size_t take_twin_slot(size_t need) {
        size_t slot = kept_[0].x ? 1 - kept_[0].slot : 0;
        if (is_sole(kept_[1]) && kept_[1].slot == slot) {
            slot = kept_[0].slot;
            kept_ = {kept_[1], Kept{}};
        }
        if (kept_[1].x && kept_[1].slot == slot) kept_[1] = {};
        if (!twin_[slot] || twin_[slot]->size() < need) {
            // A fresh twin buffer is no kept twin's input, so the twin kept in the other slot stays.
            const auto kept = kept_;
            const auto mg = moe_group_;
            twin_[slot] = alloc(need, Memory::device);
            kept_ = kept;
            moe_group_ = mg;
        }
        return slot;
    }
    void keep_twin(const Kept& k) {
        forget_sole(k.x, k.values);
        if (!is_sole(kept_[1])) kept_[1] = kept_[0];
        kept_[0] = k;
    }
    // A launch that writes only `writes`, an exact product's or a router's outputs: it keeps the twin a later product may read unless one of them meets its input.
    void launch_writing(std::initializer_list<std::pair<const void*, size_t>> writes, Kernel k, unsigned gx, unsigned gy, const Args& args, unsigned gz = 1, unsigned threads = kThreads,
                        unsigned shared = 0) {
        launch_writing(Ruled{}, writes, k, gx, gy, args, gz, threads, shared);
    }
    void launch_writing(const Ruled& rule, std::initializer_list<std::pair<const void*, size_t>> writes, Kernel k, unsigned gx, unsigned gy, const Args& args, unsigned gz = 1,
                        unsigned threads = kThreads, unsigned shared = 0) {
        const auto kept = kept_;
        const auto mg = moe_group_;
        launch(rule, k, gx, gy, args, gz, threads, shared);
        kept_ = kept;
        moe_group_ = mg;
        for (const auto& [y, n] : writes) forget_written((const float*)y, n);
    }
    void launch(Kernel k, unsigned gx, unsigned gy, const Args& args, unsigned gz = 1, unsigned threads = kThreads, unsigned shared = 0, bool alone = false) {
        launch(Ruled{}, k, gx, gy, args, gz, threads, shared, alone);
    }
    // A launch under a plan's choice, which the record of the paths counts under its row where that row launches k (rule_of).
    void launch(const Ruled& rule, Kernel k, unsigned gx, unsigned gy, const Args& args, unsigned gz = 1, unsigned threads = kThreads, unsigned shared = 0, bool alone = false) {
        raise_failed();
        // Any kernel but a product may write a kept twin's input; the gfx906 set's tiles are products in the F32 module's range.
        if (k < kRows16x1 && k != kQ4KTile8Gfx906 && k != kQ4KTTile8Gfx906 && k != kQ8Tile8Gfx906 && k != kPackQ8Tile8) forget_twins();
        issue(kernels_[k], gx, gy, gz, threads, args, kKernelNames[k], shared, alone || positional(k), rule_of(k, rule));
        ++launched_[k];
        grids_[k] = std::max(grids_[k], gx);
    }
    // Kernels whose arguments or grid follow the decode position: a ring slot, the count of pooled groups or the first row an index pool writes, so no two tokens' runs share an exec (docs/src/backends-gpu.md, Runs).
    static constexpr bool positional(Kernel k) {
        return k == kCompressPool || k == kIndexerScores || k == kIndexerScoresTile || k == kIndexerScoresInt || k == kTopkRows || k == kKvIndexPool ||
               k == kKvIndexScores || k == kKvIndexScoresTile || k == kKvIndexSelect || k == kKvIndexSelectWide || k == kKvIndexSelectCoop;
    }
    // A fused step's launch, which writes only the outputs moe_step forgets after it.
    void launch_step(const Ruled& rule, Kernel k, unsigned gx, unsigned gy, const Args& args, unsigned threads = kThreads, unsigned shared = 0) {
        raise_failed();
        issue(kernels_[k], gx, gy, 1, threads, args, kKernelNames[k], shared, false, rule_of(k, rule));
        ++launched_[k];
    }
    // A launch or copy refused as it is enqueued throws at once; the stream is still the caller's.
    void launch_check(typename Api::Error e, const char* what) {
        Api::check(e, what);
        opened_ = true;
    }
    // The first asynchronous failure, kept as the cause every later read or launch throws.
    void remember(typename Api::Error e, const char* where) noexcept {
        if (host_ring_) host_ring_->abandon(), beside_ring_->abandon();
        std::lock_guard<std::mutex> lk(failed_mu_);
        if (failed_.empty()) failed_ = Api::prefix + where + " failed on the device with " + Api::error_name(e);
    }
    // Whether the device reported an asynchronous failure, which a collective's wait cancels its sum for.
    bool device_failed() noexcept {
        std::lock_guard<std::mutex> lk(failed_mu_);
        return !failed_.empty();
    }
    // A group sum that gave up on this device (fault_[0]) throws once, at the next call that checks; the collective's later sums take the conservative path, so the backend goes on.
    // A grid barrier past its deadline (fault_[1]) fails the backend for good, since its kernel left the barrier counters open.
    void raise_failed() {
        {
            std::lock_guard<std::mutex> lk(failed_mu_);
            if (!failed_.empty()) throw std::runtime_error(failed_);
        }
        if (host_load(fault_ + 1)) {
            if (host_ring_) host_ring_->abandon(), beside_ring_->abandon();
            std::lock_guard<std::mutex> lk(failed_mu_);
            if (failed_.empty())
                failed_ = Api::prefix + "a grid barrier on " + ordinal() + " waited past its deadline with its blocks never all resident; another process may share the device's compute units";
            throw std::runtime_error(failed_);
        }
        if (!host_load(fault_)) return;
        const unsigned f = host_exchange(fault_, 0u);
        if (f == kSumRefused) throw std::runtime_error(Api::prefix + "a held tensor group sum's launch on " + ordinal() + " was refused; the group's later sums take the conservative path");
        if (f) throw std::runtime_error(Api::prefix + "a tensor group's sum on " + ordinal() + " gave up waiting for its peers; the group's later sums take the conservative path");
    }
    static constexpr unsigned kSumRefused = 2;   // fault_ where a swallowed flush lost a held sum's launch on this member (flush_quiet); a kernel that gave up stores 1
    // A group sum's kernel, launched without raise_failed: the collective checks every member before it launches any, so no member waits for a peer whose launch threw.
    // A stream `beside` the member's takes the launch at once rather than held with the member's operations.
    void group_launch(GpuSumForm form, unsigned blocks, const Args& args, typename Api::Stream beside = nullptr) {
        forget_twins();
        const Kernel k = form == GpuSumForm::chain || form == GpuSumForm::wrap ? kGroupChain : form == GpuSumForm::shares || form == GpuSumForm::draws ? kGroupShares : form == GpuSumForm::copies ? kGroupCopies : kGroupSum;
        ++launched_[k];
        if (!beside) return issue(kernels_[k], blocks, 1, 1, kThreads, args, kKernelNames[k]);
        Args a = args;
        launch_check(Api::launch(kernels_[k], blocks, 1, 1, kThreads, 0, beside, a.bytes, a.size), kKernelNames[k]);
    }
    // A one-shot's push alone, whose take the collective then hands the member as its pending join (pend_take).
    void group_push(unsigned blocks, const Args& args) {
        issue(kernels_[kGroupPush], blocks, 1, 1, kThreads, args, kKernelNames[kGroupPush]);
        ++launched_[kGroupPush];
    }
    // The twin a striped norm into dst writes for the products that read it: the class their dtype gives, plus 4 where a prompt layout's tiled reader takes the half sums (twin_out).
    // 0 where it writes none: a reader takes the activations as they are and would read the stripes, a tiled reader needs half sums a flat map does not hold, or no runs give product_twin's map (collective_core.hpp, sum_norm).
    int sum_norm_twin(Slice dst, size_t rows, size_t width, RowRuns runs, const std::vector<WeightView>& readers, Dtype dtype) const {
        if (width % 32 || as_gpu<Api>(*dst.buffer).host_ptr() || readers.empty() || !runs.n) return 0;
        bool sums = false, tiles = false;
        for (const WeightView& r : readers) {
            if (!integer(r, dtype)) return 0;
            sums = sums || type_kernels(r.type)->twin->tile_sums;
        }
        for (size_t r = 0; r < runs.n; ++r) tiles = tiles || !on_rows(runs.runs[r].extent);
        const bool flat = twin_map(runs, rows, width).flat();
        if (sums && tiles && flat) return 0;
        return (dtype == Dtype::int8 ? 2 : 1) | (sums && !flat ? 4 : 0);
    }
    // A striped sum's kernel (kernels/f32.gpu, group_sum_norm) under `rule`, its twin at `level` (sum_norm_twin) appended to `args` and kept as the sole whole copy of dst's rows; a gather writes neither and names no row.
    void group_sum_norm(unsigned blocks, Args args, Slice dst, size_t rows, size_t width, RowRuns runs, int level, const Ruled& rule) {
        forget_twins();
        const size_t n = size_mul(rows, width);
        TwinOut t;
        if (dst.buffer) {
            forget_written(f32(dst), n);
            t = twin_out(dst, n, twin_map(runs, rows, width), level);
            if (!t.q) throw std::logic_error(Api::prefix + "a striped norm without a twin");
        }
        args.put(t.q);
        args.put(t.d);
        args.put(t.s);
        args.put(t.map);
        const Kernel k = t.int8 ? kGroupSumNorm8 : kGroupSumNorm16;
        ++launched_[k];
        issue(kernels_[k], blocks, 1, 1, kThreads, args, kKernelNames[k], 0, false, rule_of(k, rule));
        if (!dst.buffer) return;
        keep(t, f32(dst), n);
        sole_twin(CSlice(dst), n);
    }
    // The tail a walking held build takes after the held build's arguments (kernels/int16.gpu, GroupTail).
    struct GroupTail {
        const void* peers;
        unsigned* tiles;
        unsigned long long half_at, cap;
        int members, rank;
        unsigned tile;
        unsigned takes;
        float* out;
        unsigned long long timeout, tick;
        unsigned takers;
        int replace;
    };
    static_assert(offsetof(GroupTail, half_at) == 16 && offsetof(GroupTail, tile) == 40 && offsetof(GroupTail, out) == 48 && offsetof(GroupTail, takers) == 72 && sizeof(GroupTail) == 80,
                  "GroupTail mirrors the kernel's argument");
    static_assert(std::has_unique_object_representations_v<GroupTail>, "GroupTail has no padding, so its bytes in a run's key are all set");
    // The last held Q8_0 row launch of one projection that replaces its rows, which a sum of exactly those rows may turn into its walking build (push_rows): its op, its place in kHeld and its call.
    struct HeldPush {
        size_t op, held;
        const float* y;
        unsigned long long n, nin;
    };
    std::optional<HeldPush> push_;
    static constexpr unsigned kWalkTakers = 2;   // blocks of a walk that only take the sum; 2 and 4 measured alike at 27B tw4 and 1 slower (docs/DEVICE-TUNING.md)
    // False unless the last held operation is the held row launch writing own's n rows and nothing else and rows_push takes the sum; that launch then becomes its walking build (kernels/int16.gpu, q8_0_half_walk).
    // The walk pushes the rows as the tail says and takes the sum too, so the collective launches nothing more, and the record moves the held row's call and launch to the walk's row.
    bool push_rows(const float* own, size_t n, GroupTail t) {
        if (!push_ || pending_ || push_->op + 1 != ops_.size() || push_->y != own || push_->n != n) return false;
        if ((uint32_t)t.members < dev_.profile.held_push_members) return false;
        Held& op = ops_.back();
        if (op.at + op.size != op_bytes_.size()) return false;
        const Ruled r = ask(gpu_plan::Op::rows_push, kPushRows, {{kQ8T, kAnyT, kAnyT}, 1, push_->nin, n, (unsigned long long)t.members, gpu_plan::kInt8});
        if (r.pick != gpu_plan::Pick::q8_held_walk) return false;
        Args a;
        std::memcpy(a.bytes, op_bytes_.data() + op.at, op.size);
        a.size = op.size;
        a.put(t);
        op_bytes_.resize(op.at + a.size);
        std::memcpy(op_bytes_.data() + op.at, a.bytes, a.size);
        op.size = a.size;
        // A walk launches its takers before the held build's blocks.
        const Kernel k = kHeldWalk[push_->held];
        op.gx += t.takers;
        const auto drop = [](size_t& count) { count -= count != 0; };
        if (op.rule) drop(ruled_[(op.rule - 1) / gpu_plan::kRuleRows][(op.rule - 1) % gpu_plan::kRuleRows]), drop(row_launches_[op.rule - 1][op.slot]);
        drop(launched_[kHeld[push_->held]]);
        const auto [rule, slot] = rule_of(k, took(r));
        op.f = kernels_[k], op.rule = rule, op.slot = slot;
        ++row_launches_[rule - 1][slot];
        op.name = kKernelNames[k];
        ++launched_[k];
        push_.reset();
        return true;
    }
    // A fast collective's staging armed at join (kernels/f32.gpu, llmx_group_arm).
    void group_arm(void* stage, size_t words) {
        const unsigned long long w = words;
        issue(kernels_[kGroupArm], (unsigned)std::min<size_t>(1024, (words + kThreads - 1) / kThreads), 1, 1, kThreads, Args(stage, w), "llmx_group_arm");
    }
    // The probe's check of this device's add against sanitized operands, np * np threads in one block (kernels/f32.gpu, llmx_group_add_check).
    void group_add_check(const Buffer& patterns, int np, Buffer& differ) {
        issue(kernels_[kGroupAddCheck], 1, 1, 1, (unsigned)(np * np), Args(f32(CSlice{&patterns, 0}), np, f32(Slice{&differ, 0})), "llmx_group_add_check");
    }

    // A stream operation held until the next flush, which issues them in order: a kernel with its packed arguments, a copy, a zero fill, or a wait for or write of a 64-bit word, `bytes` its value (docs/src/backends-gpu.md, records).
    struct Held {
        enum Kind : uint8_t { kernel, copy, fill, wait_word, write_word, wait_event, wait_peer, record } kind;
        typename Api::Function f;
        unsigned gx, gy, gz, threads;
        const char* name;
        size_t at, size;   // a kernel's argument bytes in op_bytes_
        void* dst;
        const void* src;
        size_t bytes;   // a copy's or fill's bytes, a wait's or write's value, a kernel's dynamic shared memory
        typename Api::CopyKind dir;
        bool head = false;   // a kernel of the output head's products (matmul_logits)
        bool alone = false;   // a kernel whose arguments carry a decode position, which a run never holds (positional)
        bool pass = false;    // a copy of pass values into places no earlier operation of the submission reads, which a flush under runs issues first (pass_arg)
        gpu_plan::RuleId rule = 0;     // a kernel's row (rule_of), its op times kRuleRows plus the row's place plus one, 0 the family; no part of a run's key
        uint8_t slot = 0;     // the kernel's place among the row's own (gpu_plan::launches)
    };
    void hold(const Held& op) {
        materialize();
        if (op.kind == Held::kernel && op.rule) ++row_launches_[op.rule - 1][op.slot];
        ops_.push_back(op);
        opened_ = true;
        // A whole sum the collective held stays held with the work around it, which the group's flush issues on every member together (held_sums).
        if (flush_held_) {
            flush_held_ = false;
            if (!sum_held_) return flush();
        }
        // A device with nothing left running starts on the first few, rather than waiting while the host records a whole chunk; it is asked once a submission, at the first few, so a short one asks nothing.
        // Under graph runs every decode submission flushes at the first few, so a pass's runs are cut alike; between the members' launches of one held sum nothing flushes (docs/src/backends-gpu.md, Held sums).
        if (in_sum_) return;
        if (ops_.size() >= kFirstChunk && !asked_) {
            asked_ = true;
            if (runs_on() || done(compute_last_)) return flush_chunk();
        }
        if (ops_.size() >= dev_.profile.dispatch_chunk) flush_chunk();
    }
    // A flush to keep the device busy, which leaves the open host ring slot filling so it goes out whole.
    void flush_chunk() {
        const bool was = keep_slot_;
        keep_slot_ = true;
        try {
            flush();
        } catch (...) {
            keep_slot_ = was;
            throw;
        }
        keep_slot_ = was;
    }
    bool chunk_full() const { return ops_.size() >= dev_.profile.dispatch_chunk; }
    void issue(typename Api::Function f, unsigned gx, unsigned gy, unsigned gz, unsigned threads, const Args& args, const char* name, unsigned shared = 0, bool alone = false,
               std::pair<gpu_plan::RuleId, uint8_t> rule = {}) {
        // A held inject goes first, since its hold may flush and empty op_bytes_ under an offset taken before it.
        materialize();
        const size_t at = (op_bytes_.size() + 15) & ~size_t(15);
        size_t size = args.size, slots_at = 0;
        void* slots[gpu_shape::kSeenSlots];
        if constexpr (Api::seen_args)
            if (args.named) {
                // The slots follow the arguments at a pointer's alignment, as Args::put would lay them out, with the gap left zero by the resize.
                slots_at = (args.size + 7) & ~size_t(7);
                size = slots_at + sizeof slots;
                if (size > Args::kBytes) throw std::logic_error("gpu: kernel arguments past their buffer");
                graves_->seen.name(args.bytes, args.size, slots, gpu_shape::kSeenSlots);
            }
        op_bytes_.resize(at + size);
        std::memcpy(op_bytes_.data() + at, args.bytes, args.size);
        if (slots_at) std::memcpy(op_bytes_.data() + at + slots_at, slots, sizeof slots);
        hold({Held::kernel, f, gx, gy, gz, threads, name, at, size, nullptr, nullptr, shared, Api::kAnyCopy, head_, alone, false, rule.first, rule.second});
    }
    // A copy named by what kernel_times calls it: an upload from host memory, a readback to it, or a copy on the device.
    void hold_copy(void* dst, const void* src, size_t bytes, typename Api::CopyKind dir, const char* name) { hold({Held::copy, nullptr, 0, 0, 0, 0, name, 0, 0, dst, src, bytes, dir}); }
    void hold_fill(void* dst, size_t bytes) { hold({Held::fill, nullptr, 0, 0, 0, 0, "zero_async", 0, 0, dst, nullptr, bytes, Api::kAnyCopy}); }
    // The stream waits until *word is at least `value`, or writes `value` there once the work before it is done.
    void hold_wait(uint64_t* word, uint64_t value) { hold({Held::wait_word, nullptr, 0, 0, 0, 0, "wait_word", 0, 0, word, nullptr, value, Api::kAnyCopy}); }
    void hold_write(uint64_t* word, uint64_t value) { hold({Held::write_word, nullptr, 0, 0, 0, 0, "write_word", 0, 0, word, nullptr, value, Api::kAnyCopy}); }
    // The stream waits for the work before the event's last record when this is flushed, on another stream of this device.
    void hold_wait_event(typename Api::Event event) { hold({Held::wait_event, nullptr, 0, 0, 0, 0, "stream_wait_event", 0, 0, (void*)event, nullptr, 0, Api::kAnyCopy}); }
    // A handoff's marks where stream words do not cross devices: the stream waits for another device's event, as for a word, or records one once the work before it is done.
    void hold_wait_peer(typename Api::Event event) { hold({Held::wait_peer, nullptr, 0, 0, 0, 0, "wait_peer", 0, 0, (void*)event, nullptr, 0, Api::kAnyCopy}); }
    void hold_record(typename Api::Event event) { hold({Held::record, nullptr, 0, 0, 0, 0, "record", 0, 0, (void*)event, nullptr, 0, Api::kAnyCopy}); }
    // The next host ring slot, its use's wait held before the device touches it: the host's copy-out of its last use, or the host's fill of this one.
    void open_slot(bool to_plain) {
        // A pending take launches first, so a launch that throws leaves no slot open without its wait.
        materialize();
        HostRing<Api>& r = ring();
        const size_t k = r.next;
        r.next = (r.next + 1) % kRingSlots;
        const uint64_t use = ++r.uses[k];
        r.job = {};
        r.job.kind = to_plain ? HostJob::to_plain : HostJob::from_plain;
        r.job.slot = k;
        r.job.use = use;
        r.open = true;
        r.used = 0;
        hold_wait(to_plain ? r.free_word(k) : r.ready_word(k), to_plain ? use - 1 : use);
    }
    // The open slot's job goes to the host before its word is held, so a stream that reaches the word never waits on a job not yet queued.
    void close_slot() {
        HostRing<Api>& r = ring();
        if (!r.open) return;
        // A pending take launches first, so the write below is held once the job is queued (a refused flush settles it, settle_ring).
        materialize();
        // The launch may have flushed, which closed the slot.
        if (!r.open) return;
        r.open = false;
        const bool to_plain = r.job.kind == HostJob::to_plain;
        const size_t k = r.job.slot;
        const uint64_t use = r.job.use;
        r.last = r.push(std::move(r.job));
        hold_write(to_plain ? r.ready_word(k) : r.free_word(k), use);
    }
    // A copy between a plain buffer and device-side memory in slot-sized pieces, which the ring's threads copy on the host.
    void ring_copy(bool to_plain, const GpuBuffer<Api>& plain, size_t plain_off, uint8_t* device, size_t bytes) {
        HostRing<Api>& r = ring();
        r.check();
        const HostJob::Kind kind = to_plain ? HostJob::to_plain : HostJob::from_plain;
        for (size_t done = 0; done < bytes;) {
            if (r.open && (r.job.kind != kind || r.used == kHostSlotBytes)) close_slot();
            // A hold may flush, and a flush may close the slot, so the slot is checked again after its wait and the piece joins the job before its copy is held.
            if (!r.open) {
                open_slot(to_plain);
                continue;
            }
            const size_t m = std::min(bytes - done, kHostSlotBytes - r.used);
            uint8_t* const at = r.slot(r.job.slot) + r.used;
            r.job.pieces.push_back({plain.plain_memory(), plain_off + done, r.used, m});
            r.used += m;
            if (to_plain) hold_copy(at, device + done, m, Api::kAnyCopy, "readback");
            else hold_copy(device + done, at, m, Api::kAnyCopy, "upload");
            done += m;
        }
    }
    // A refused launch drops the held operations after it: the ring words among them, and the open slot's, go to the stream behind what it took, so the ring's jobs end and later copies go on.
    void settle_ring(const std::vector<Held>& ops, size_t from) noexcept {
        HostRing<Api>& r = ring();
        const typename Api::Stream s = beside_open_ ? host_stream_ : stream_;
        try {
            for (size_t k = from; k < ops.size(); ++k)
                if (ops[k].kind == Held::write_word) settle_word(r, s, ops[k].dst, ops[k].bytes);
            if (r.open) {
                r.open = false;
                const bool to_plain = r.job.kind == HostJob::to_plain;
                const size_t k = r.job.slot;
                const uint64_t use = r.job.use;
                r.last = r.push(std::move(r.job));
                settle_word(r, s, to_plain ? r.ready_word(k) : r.free_word(k), use);
            }
        } catch (...) {
            host_ring_->abandon();
            beside_ring_->abandon();
        }
    }
    // A slot towards the device is free again only after the wait for its fill.
    void settle_word(HostRing<Api>& r, typename Api::Stream s, void* word, uint64_t use) {
        size_t k;
        bool ready;
        if (!r.slot_of(word, k, ready)) return;
        if (!ready) Api::check(Api::wait_word(s, r.ready_word(k), use), "wait_word");
        Api::check(Api::write_word(s, word, use), "write_word");
    }
    // Issues the held operations in order; one HIP refuses throws naming it, and those after it are dropped with it.
    // While some member of a tensor group holds a sum's kernels, a flush of any member issues every member's held operations in member order, so no device waits in a sum on a launch the host still holds.
    void flush() {
        // A slot towards the device closes at every flush, since the device waits for its fill.
        if (host_ring_ && (!keep_slot_ || ring().job.kind == HostJob::from_plain)) close_slot();
        if (!group_ || group_flush_ || !held_sums()) return flush_own();
        // No free runs until every member's part is on its stream (sum_fence); a timing backend never holds a sum, so its own gate never nests in this one.
        sum_fence().gate_enter();
        for (GpuBackend<Api>* b : *group_) b->group_flush_ = true;
        struct Clear {
            const std::vector<GpuBackend<Api>*>& g;
            ~Clear() {
                for (GpuBackend<Api>* b : g) b->group_flush_ = false;
                sum_fence().gate_leave();
            }
        } clear{*group_};
        // A member whose launch throws leaves its peers' held sums to go out anyway, so they do not wait for a launch the host keeps.
        const bool group_asked = asked_;
        std::exception_ptr failed;
        for (GpuBackend<Api>* b : *group_) {
            if (group_asked && !b->ops_.empty()) b->asked_ = true;
            try {
                b->flush_own(b == this);
            } catch (...) {
                if (!failed) failed = std::current_exception();
            }
        }
        if (failed) std::rethrow_exception(failed);
    }
    // flush for the callers that cannot throw: a member whose held sum's launch failed in it throws once at its next checked call (raise_failed), as a sum that gave up does.
    void flush_quiet() noexcept {
        try {
            flush();
        } catch (...) {
            if (!group_) return;
            for (GpuBackend<Api>* b : *group_)
                if (b->lost_) {
                    b->lost_ = false;
                    host_store(b->fault_, kSumRefused);
                }
        }
    }
    bool held_sums() const {
        for (const GpuBackend<Api>* b : *group_)
            if (b->sum_held_) return true;
        return false;
    }
    // Whether `ops` hold a kernel this backend has not issued before, which notes them all as issued.
    bool first_launch(const std::vector<Held>& ops) {
        bool first = false;
        for (const Held& op : ops)
            if (op.kind == Held::kernel) first |= issued_.insert(op.f).second;
        return first;
    }
    // Whether this submission launches its kernels in graph runs: a decode submission of a backend that does not time each kernel.
    bool runs_on() const { return Api::kRunGraphs && !timing_ && !wide(); }
    // A call of more rows than a decode step holds makes the submission a prompt's, which launches no runs.
    static constexpr size_t kRunRows = 8;
    void widen(size_t rows) {
        wide_ |= rows > kRunRows;
        rows_ = true;
    }
    // An embedding's ids are several a row where a model keeps streams or hashed heads, so more of them than kRunRows make the submission a prompt's only until a product or step names its rows.
    void gathered(size_t ids) { ids_ |= ids > kRunRows; }
    bool wide() const { return wide_ || (ids_ && !rows_); }
    // A peer in the group's flush keeps its pending take for its own next launch, which may fold it (llmx_hc_entry), unless the take is a whole sum, which goes with its peers'.
    void flush_own(bool own = true) {
        if (own || (pending_ && pending_->take && pending_->take->whole)) materialize();
        push_.reset();
        pass_.copy = SIZE_MAX;
        lost_ = false;
        unsigned* const sum = sum_held_ ? sum_status_ : nullptr;
        unsigned* const cancel = sum_held_ ? sum_cancel_ : nullptr;
        size_t sum_end = sum_held_ ? sum_end_ : 0;
        sum_held_ = false;
        if (ops_.empty()) return;
        std::vector<Held> ops;
        std::vector<uint8_t> bytes;
        ops.swap(ops_);
        bytes.swap(op_bytes_);
        // Pass copies go first, so they do not cut the runs of the kernels around them; those after the sum move it later.
        if (runs_on()) {
            sum_end += (size_t)std::count_if(ops.begin() + (std::ptrdiff_t)std::min(sum_end, ops.size()), ops.end(), [](const Held& o) { return o.pass; });
            std::stable_partition(ops.begin(), ops.end(), [](const Held& o) { return o.pass; });
        }
        unsigned* const take = take_status_;
        take_status_ = nullptr;
        // The host's time in the launches, also where one throws.
        struct Timed {
            double& ms;
            std::chrono::steady_clock::time_point from;
            ~Timed() { ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count(); }
        } timed_launches{launch_ms_, std::chrono::steady_clock::now()};
        // A timing backend's stream waits behind its gate word until the host has issued the whole chunk, so a host behind its device shows as idle before the chunk's first op rather than inside one (docs/src/backends-gpu.md).
        // A chunk holding a kernel's first launch goes out ungated: on gfx1201 the first launch of a kernel that keeps scratch memory never returned while its stream waited behind the gate (docs/src/backends-gpu.md).
        uint64_t* const gate = timing_ && !first_launch(ops) ? (uint64_t*)as_gpu<Api>(*gate_).data() : nullptr;
        // Where an event recorded behind running work may carry an early time, the flush before this one ends first, so this one's starts are its own; the time the host takes to issue it then shows as idle.
        if (gate && Api::early_stamps && !timed_.empty()) Api::check(Api::event_sync(timed_event(2 * timed_.size() - 1)), "event_sync");
        if (gate) gate_fence().gate_enter();
        size_t i = 0;
        try {
            // HIP finds a module's function through the calling thread's device, which another backend's call may have changed; a refusal settles the ring words like a refused launch.
            Api::check(Api::set_device(dev_.index), "set_device");
            follow_share();
            if constexpr (Api::kStreamPackets) pace(true);
            if (gate) {
                if (!started_ && !beside_open_) waited_ = true;
                Api::check(Api::wait_word(stream_, as_gpu<Api>(*gate_).device_ptr(), ++gated_), "wait_word");
            }
            for (; i < ops.size(); ++i) {
                const Held& op = ops[i];
                // A gated stream runs nothing until the chunk is out, so no wait for it comes inside one.
                if constexpr (Api::kStreamPackets) pace(!gate);
                // A submission's busy time starts at its first operation after its waits on other devices (busy_ms).
                const bool peer = op.kind == Held::wait_word || op.kind == Held::wait_peer;
                if (!started_ && !beside_open_ && peer) waited_ = true;
                if (!started_ && !beside_open_ && !peer && op.kind != Held::wait_event) {
                    start();
                    started_ = true;
                }
                // A timing backend times each kernel, so its kernels launch one at a time.
                if constexpr (Api::kRunGraphs) {
                    if (op.kind == Held::kernel && !op.alone && !timing_ && !wide()) {
                        size_t end = i + 1;
                        while (end < ops.size() && ops[end].kind == Held::kernel && !ops[end].alone) ++end;
                        if (end - i >= kMinRun) {
                            packets_ += end - i;
                            run(ops, i, end, bytes);
                            i = end - 1;
                            continue;
                        }
                    }
                }
                const bool timed = timing_ && !beside_open_ && op.kind <= Held::fill && timed_.size() < kTimedOps;
                if (timing_ && !beside_open_ && op.kind <= Held::fill && !timed) ++untimed_;
                if (timed) Api::check(Api::event_record(timed_event(2 * timed_.size()), stream_), "event_record");
                if (timed && delay_.count()) std::this_thread::sleep_for(delay_);
                packets_ += (op.kind == Held::kernel ? 1 : kOpPackets) + (timed ? 2 : 0);
                if (op.kind == Held::kernel) {
                    launch_one(op, bytes);
                } else if (op.kind == Held::copy) {
                    launch_check(Api::copy_async(op.dst, op.src, op.bytes, op.dir, beside_open_ ? host_stream_ : stream_), "copy_async");
                } else if (op.kind == Held::wait_word) {
                    launch_check(Api::wait_word(beside_open_ ? host_stream_ : stream_, op.dst, op.bytes), op.name);
                } else if (op.kind == Held::write_word) {
                    launch_check(Api::write_word(beside_open_ ? host_stream_ : stream_, op.dst, op.bytes), op.name);
                } else if (op.kind == Held::wait_event) {
                    launch_check(Api::stream_wait_event(stream_, (typename Api::Event)op.dst), op.name);
                } else if (op.kind == Held::wait_peer) {
                    launch_check(Api::stream_wait_event(beside_open_ ? host_stream_ : stream_, (typename Api::Event)op.dst), op.name);
                } else if (op.kind == Held::record) {
                    launch_check(Api::event_record((typename Api::Event)op.dst, beside_open_ ? host_stream_ : stream_), op.name);
                } else {
                    launch_check(Api::zero_async(op.dst, op.bytes, stream_), op.name);
                }
                if (timed) {
                    Api::check(Api::event_record(timed_event(2 * timed_.size() + 1), stream_), "event_record");
                    timed_.push_back({op.kind == Held::fill ? "fill" : op.name, op.head, op.kind == Held::kernel});
                }
            }
        } catch (...) {
            if (host_ring_) settle_ring(ops, i);
            if (gate) host_store(gate, gated_), gate_fence().gate_leave();
            if (take) host_store(take, 1u);
            // A failure at or before the held sum's last launch leaves the sum without this member: its launched peers stop waiting now (the cancel word) and the group turns conservative.
            if (sum && i < sum_end) {
                host_store(sum, 1u);
                host_store(cancel, 1u);
                lost_ = true;
            }
            throw;
        }
        if (gate) host_store(gate, gated_), gate_fence().gate_leave();
        // The vectors keep their capacity for the next records.
        ops.clear();
        bytes.clear();
        ops_.swap(ops);
        bytes.swap(op_bytes_);
    }
    // Packets in flight (docs/src/backends-gpu.md, Packets in flight): the stream's packets are counted as issued, and every kMarkEvery of them an event marks how far the device has come.
    // A kernel is one packet and an event one; a copy, a fill or a word counts as kOpPackets, since the runtime may take several for it.
    static constexpr size_t kMarkEvery = 1024, kMarks = 16, kOpPackets = 4;
    std::array<typename Api::Event, kMarks> marks_{};
    std::array<uint64_t, kMarks> mark_at_{};   // packets_ when each mark was recorded
    uint64_t packets_ = 0, packets_done_ = 0, packets_marked_ = 0;   // issued, known done by a mark, and at the last mark
    size_t mark_first_ = 0, mark_next_ = 0;   // the oldest mark not known done and the next to record
    // Records a due mark, and with `wait` holds the host while more than half the runtime's ring is in flight, until the oldest marks are done; the device keeps thousands of packets queued throughout.
    void pace(bool wait) {
        if (packets_ - packets_marked_ >= kMarkEvery && mark_next_ - mark_first_ < kMarks) {
            typename Api::Event& e = marks_[mark_next_ % kMarks];
            if (!e) Api::check(Api::event_create(&e, false), "event_create");
            Api::check(Api::event_record(e, stream_), "event_record");
            mark_at_[mark_next_++ % kMarks] = packets_marked_ = ++packets_;
        }
        while (wait && packets_ - packets_done_ > Api::kStreamPackets / 2 && mark_first_ != mark_next_) {
            Api::check(Api::event_sync(marks_[mark_first_ % kMarks]), "event_sync");
            packets_done_ = mark_at_[mark_first_++ % kMarks];
        }
    }
    // A timing backend's i-th timing event of the reading interval, made the first time an interval reaches it and kept for the next.
    typename Api::Event timed_event(size_t i) {
        while (timed_events_.size() <= i) {
            typename Api::Event e{};
            Api::check(Api::event_create(&e, true), "event_create");
            timed_events_.push_back(e);
        }
        return timed_events_[i];
    }
    // The stream every collective of this backend sends its lanes' sums on (`beside`) or its copies' copies on, made the first time one asks.
    // One of each a backend, however many collectives it joins, keeps a device at four hardware queues with HIP's null stream, one to each compute pipe, since two sums waiting on one pipe can starve each other (docs/src/backends-gpu.md).
    typename Api::Stream sum_stream(bool copies) {
        typename Api::Stream& s = copies ? copy_stream_ : beside_stream_;
        if (!s) {
            Api::check(Api::set_device(dev_.index), "set_device");
            Api::check(Api::stream_create(&s), "stream_create");
        }
        return s;
    }
    // Runs (docs/src/backends-gpu.md, Runs): where a graph's kernel arguments live in device memory (Api::kRunGraphs), kMinRun or more held kernels in a row launch as one graph exec.
    // A run seen once before builds an exec kept among the kRuns last launched; a full cache admits one only if it came back sooner than its least recently launched exec.
    struct Run {
        std::vector<uint8_t> key;   // each kernel's function, grid, block, shared bytes and argument bytes, in order
        uint64_t hash;
        void* exec = nullptr;
        size_t launched = 0;   // run_calls_ at its last launch
    };
    static constexpr size_t kMinRun = 8, kRuns = 64, kSeen = 1024;   // from where a graph launch's fixed cost is repaid (docs/STATUS.md, ROCm kernel arguments in device memory)
    static constexpr size_t kRunBytes = size_t(2) << 20;   // device memory HIP takes an exec, its arguments in a page of their own (measured on an MI50)
    std::list<Run> runs_;   // the most recently launched first
    std::unordered_multimap<uint64_t, typename std::list<Run>::iterator> run_index_;
    std::vector<uint8_t> run_key_;
    // Runs seen without an exec, by their key's hash: run_calls_ when last seen, the newest kSeen in the first map and the kSeen before them in the second, so runs of one pass never displace each other.
    std::unordered_map<uint64_t, size_t> run_seen_, run_seen_before_;
    size_t run_calls_ = 0;   // every run issued, as an exec or one kernel at a time
    std::vector<void*> retired_runs_;   // execs evicted since the last ticket
    size_t run_launches_ = 0, run_builds_ = 0;   // since take_runs last read them
    void launch_one(const Held& op, std::vector<uint8_t>& bytes) {
        launch_check(Api::launch(op.f, op.gx, op.gy, op.gz, op.threads, (unsigned)op.bytes, stream_, bytes.data() + op.at, op.size), op.name);
    }
    void run(const std::vector<Held>& ops, size_t from, size_t to, std::vector<uint8_t>& bytes) {
        ++run_calls_;
        run_key_.clear();
        auto put = [&](const void* p, size_t n) { run_key_.insert(run_key_.end(), (const uint8_t*)p, (const uint8_t*)p + n); };
        for (size_t i = from; i < to; ++i) {
            const Held& op = ops[i];
            const unsigned head[6] = {op.gx, op.gy, op.gz, op.threads, (unsigned)op.bytes, (unsigned)op.size};
            put(&op.f, sizeof op.f);
            put(head, sizeof head);
            put(bytes.data() + op.at, op.size);
        }
        // FNV-1a over 64-bit words, then a mix so both halves depend on every word; the key compare below keeps a lookup exact.
        uint64_t h = 1469598103934665603ull;
        size_t k = 0;
        for (; k + 8 <= run_key_.size(); k += 8) {
            uint64_t w;
            std::memcpy(&w, run_key_.data() + k, 8);
            h = (h ^ w) * 1099511628211ull;
        }
        for (; k < run_key_.size(); ++k) h = (h ^ run_key_[k]) * 1099511628211ull;
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdull;
        h ^= h >> 33;
        auto it = runs_.end();
        for (auto [a, b] = run_index_.equal_range(h); a != b; ++a)
            if (a->second->key == run_key_) {
                it = a->second;
                break;
            }
        if (it == runs_.end()) {
            // Runs issued one kernel at a time age the execs too, so those a prompt left behind give way to a decode's, which comes back every pass.
            const auto last = run_seen_.find(h);
            const auto before = last == run_seen_.end() ? run_seen_before_.find(h) : run_seen_before_.end();
            const bool seen = last != run_seen_.end() || before != run_seen_before_.end();
            const size_t away = !seen ? 0 : run_calls_ - (last != run_seen_.end() ? last->second : before->second);
            if (last != run_seen_.end()) {
                last->second = run_calls_;
            } else {
                if (run_seen_.size() >= kSeen) {
                    run_seen_before_.swap(run_seen_);
                    run_seen_.clear();
                }
                run_seen_.emplace(h, run_calls_);
            }
            if (!seen || (runs_.size() >= kRuns && away >= run_calls_ - runs_.back().launched)) {
                for (size_t i = from; i < to; ++i) launch_one(ops[i], bytes);
                return;
            }
        }
        if (it == runs_.end()) {
            std::vector<typename Api::RunNode> nodes;
            for (size_t i = from; i < to; ++i) {
                const Held& op = ops[i];
                nodes.push_back({op.f, op.gx, op.gy, op.gz, op.threads, (unsigned)op.bytes, bytes.data() + op.at, op.size});
            }
            void* exec = nullptr;
            launch_check(Api::run_build(&exec, nodes.data(), nodes.size()), ops[from].name);
            runs_.push_front({run_key_, h, exec});
            run_index_.emplace(h, runs_.begin());
            ++run_builds_;
            if (runs_.size() > kRuns) {
                // The least recently launched exec goes once the work recorded before it is done.
                const Run& old = runs_.back();
                for (auto [a, b] = run_index_.equal_range(old.hash); a != b; ++a)
                    if (a->second == std::prev(runs_.end())) {
                        run_index_.erase(a);
                        break;
                    }
                // To the graves at the next ticket: a flush may run under the graves' lock (~GpuBuffer).
                retired_runs_.push_back(old.exec);
                runs_.pop_back();
            }
            it = runs_.begin();
        } else if (it != runs_.begin()) {
            runs_.splice(runs_.begin(), runs_, it);
        }
        launch_check(Api::run_launch(it->exec, stream_), ops[from].name);
        it->launched = run_calls_;
        ++run_launches_;
    }
    template <class> friend class GpuCollective;
    template <class> friend class GpuHandoff;

    typename Api::Device dev_;
    std::shared_ptr<Graves<Api>> graves_ = std::make_shared<Graves<Api>>();   // before every buffer member, so it outlives them
    typename Api::Stream stream_ = nullptr;
    typename Api::Stream beside_stream_ = nullptr, copy_stream_ = nullptr;   // sum_stream's, null until a collective asks
    double launch_ms_ = 0;   // the host's time in flush's launches (host_times)
    typename Api::Module module_ = nullptr, int16_module_ = nullptr, dot_module_ = nullptr, tile_module_ = nullptr, set_module_ = nullptr;
    bool generic_ = false;   // --kernels generic: no row of the plan is live, so every op runs its type family on the file's rows
    uint64_t live_[(size_t)gpu_plan::Op::kOps] = {};  // each op's live rows, a bit a row (plan_rows)
    mutable size_t ruled_[(size_t)gpu_plan::Op::kOps][gpu_plan::kRuleRows] = {};  // the calls each row took since take_kernel_paths last read them
    size_t row_launches_[(size_t)gpu_plan::Op::kOps * gpu_plan::kRuleRows][9] = {};  // the launches each row took since take_kernel_paths last read them, by the kernel's place among its own (gpu_plan::launches)
    bool relaxed_ = false;   // --numerics relaxed: the plan's rows of another order are live (kLaneRows, kStandInRows)
    unsigned said_ = 0;  // the fallback kinds already said, a bit each (fell_back)
    size_t fell_[(size_t)Fallback::kKinds] = {};  // the fallbacks of each kind since take_kernel_paths last read them
    BufferPtr parts_;  // attention's chunk partials, grown as calls need
    BufferPtr sparse_;  // sparse attention's scratch rows, grown as calls need
    std::vector<size_t> sparse_named_;   // each layer's rows named by its last sparse attention
    // Two twin slots, each the twin of a product's activations or of a producer's output, grown as calls need, so the routed act's twin leaves the mixed streams' for the shared expert (Vulkan's twins, at the count that pattern needs).
    std::array<BufferPtr, 2> twin_{};
    std::array<Kept, 2> kept_{};   // the newer first
    struct {
        const float* x = nullptr;
        size_t values = 0;
    } sole_;   // the values whose kept twin is their only whole copy (sole_twin)
    size_t twin_slot_ = 0;   // the slot of the twin the last product read
    BufferPtr moe_out_;   // a routed down projection's slots before they join the residual
    BufferPtr expert_ids_;  // a cached step's round: each entry's slot, or none
    // The device's expert ring (cached_step, ExpertRing::of).
    std::unique_ptr<ExpertRing> ring_;
    BufferPtr look_hand_;      // the word a cache step's lookup answers in: the step's number above its count of picks outside a slot
    unsigned look_seq_ = 0;    // the latest such step
    BufferPtr look_y_;         // a one-row-form step's output before its products, which a step that is given back returns to
    std::atomic<bool> has_ring_{false};
    std::unique_ptr<HostRing<Api>> host_ring_, beside_ring_;   // move Memory::host buffers for the main stream and the beside window, made with the backend so no later call pins memory
    HostRing<Api>& ring() { return beside_open_ ? *beside_ring_ : *host_ring_; }
    bool keep_slot_ = false;   // a chunk flush leaves the open host ring slot filling
    BufferPtr delta_counter_;   // llmx_delta_step's (view, K head), llmx_delta_step_row's two a (view, K head) and llmx_attention_rel_sink's (row, head group) counters, zero between launches
    unsigned* block_counters() {
        if (!delta_counter_) {
            delta_counter_ = alloc(kDeltaCounters * sizeof(unsigned), Memory::device);
            hold_fill(as_gpu<Api>(*delta_counter_).data(), kDeltaCounters * sizeof(unsigned));
        }
        return (unsigned*)as_gpu<Api>(*delta_counter_).data();
    }
    BufferPtr terms_counter_;   // attention_terms' finished parts a (row, head group), zero between launches
    BufferPtr step_counter_, step_twin_;   // the fused launches' finished blocks (moe_step's route, moe_router), zero between launches, and the fused moe_step's shared act's twin
    unsigned* step_counter() {
        if (!step_counter_) {
            step_counter_ = alloc(4 * 64, Memory::device);
            hold_fill(as_gpu<Api>(*step_counter_).data(), 4 * 64);
        }
        return (unsigned*)as_gpu<Api>(*step_counter_).data();
    }
    // llmx_conv_ring_mix4's grid barrier, the last word of step_counter's, which no other launch takes.
    unsigned* conv_mix_bar() { return step_counter() + 15; }
    int step_up_per_cu_[3][(kMoeStepDownQ8 - kMoeStepUpQ4K) / 2 + (kMoeStepDownQ4K16 - kMoeStepUpQ4K16) / 2] = {{-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1}, {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1}, {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1}};   // the wide gate+up builds' resident workgroups a compute unit, by chain count and one-chain lean build, found at their first step
    int reduce_per_cu_ = -1;   // the tile reduce's resident workgroups a compute unit, found at its first launch, which caps its grid
    BufferPtr moe_tab_;   // a grouped routed call's groups and entries (kernels/f32.gpu, llmx_moe_group)
    int want_twin_ = 0;   // the class of the last twin a product read, 1 block-int16 and 2 block-int8, which producers write; 0 before any
    bool want_sums_ = true;   // whether the last product with prompt tiles read the half sums (TwinKernels::tile_sums), which producers then write
    BufferPtr staged_;   // a product bound for host memory, formed here first
    BufferPtr partials_;   // the parts of a split tile call, grown as calls need
    BufferPtr scores_;   // the indexer's scores of 16 rows at most, grown as calls need
    BufferPtr dot_rows_;   // matmul_at_ids's gathered head rows, grown as calls need
    BufferPtr argmax_parts_;   // argmax_rows' slice maxima and ids, grown as calls need
    BufferPtr select_state_;   // the wide selection's histograms and slice counts, zero between calls
    AllocationUnits units_;   // hipMalloc's pages (probe_memory)
    size_t driver_scratch_ = 0;   // the runtime's private scratch for the kernels that spill, taken at their first launch
    size_t rows_per_block_ = kThreads / dev_.caps.subgroup_size;   // the row kernel's output rows a block, a wave each
    std::array<typename Api::Function, kKernels> kernels_{};
    std::array<typename Api::Event, kEvents> events_{};
    std::array<std::atomic<uint32_t>, kEvents> syncing_{};   // per event slot, the threads in its synchronise (done, record)
    std::array<std::atomic<Ticket>, kEvents> slot_ticket_{};   // per event slot, the ticket recorded in it, 0 while record reuses it
    std::array<typename Api::Event, kEvents> starts_{};   // each ticket's first operation after its cross-device waits, timed against events_ (busy_ms)
    Ring args_, stage_;   // the argument ring and the staging ring
    PassBlock pass_;
    std::array<Upload, kUploads> uploads_{};
    size_t next_upload_ = 0;
    TicketLedger tickets_;
    typename Api::Stream host_stream_ = nullptr;   // the stream of the copies between begin_beside and submit_beside, made at the first
    typename Api::Event fork_ = nullptr;             // recorded on the main stream where a beside copy begins, which that stream's earlier work precedes
    bool beside_open_ = false, beside_opened_ = false;
    std::array<std::atomic<uint64_t>, kEvents> ring_seq_{};   // per event slot, the host ring job its ticket covers
    std::array<std::atomic<uint64_t>, kEvents> main_seq_{};   // per beside event slot, the main ring job queued before its window, which its ticket also covers
    uint64_t beside_main_seq_ = 0;                            // the main ring's last job when the open beside window began
    std::array<std::atomic<bool>, kEvents> beside_slot_{};   // per event slot, whether its ticket is on the beside stream; read by any thread that asks done()
    Ticket compute_last_ = 0, beside_last_ = 0;      // the last ticket of each stream
    bool opened_ = false;
    bool started_ = false;   // the open ticket's start event is recorded
    bool waited_ = false;    // the open ticket waits on another device before its first operation
    std::array<bool, kEvents> chained_{};   // per event slot, its ticket starts at the previous ticket's end event rather than its own start (start)
    static constexpr size_t kFirstChunk = 32;
    bool beside_asked_ = false;   // asked_ of the main submission open across a beside window
    bool asked_ = false;   // the open submission asked at kFirstChunk held whether its device had nothing running
    bool wide_ = false;   // the open submission holds a product or step of more than one row, which launches no runs (docs/src/backends-gpu.md, Runs)
    bool ids_ = false, rows_ = false;   // an embedding gathered more ids than kRunRows; a product or step named the submission's rows (wide)
    const std::vector<GpuBackend<Api>*>* group_ = nullptr;   // the members of the collective whose sum this member last held, in order (flush)
    bool sum_held_ = false;   // a sum's kernels are held here and not yet issued
    bool group_flush_ = false;   // the group's flush is issuing the members' operations
    unsigned* sum_status_ = nullptr;   // the held sum's status word in its collective, set where its launch fails so the group turns conservative
    unsigned* sum_cancel_ = nullptr;   // the collective's cancel word, set there too so launched peers stop waiting
    size_t sum_end_ = 0;   // ops_ held up to the held sum's last launch on this member
    bool lost_ = false;   // the last flush's failure left the held sum without this member (flush_quiet)
    bool in_sum_ = false;   // the collective is holding one sum's launches on its members (hold)
    std::vector<Held> ops_;   // the stream operations held since the last flush
    std::vector<uint8_t> op_bytes_;   // their kernels' arguments
    const bool timing_;   // made for diagnostics, so flush times its kernels, copies and fills (kernel_times)
    bool head_ = false;   // on a timing backend, the products being issued are the output head's
    std::set<typename Api::Function> issued_;   // on a timing backend, the kernels a flush has issued (first_launch)
    struct TimedOp {
        const char* name;
        bool head, kernel;
    };
    // A reading times the first kTimedOps ops of its interval, each between a start and an end event, which bounds the events a long interval takes.
    static constexpr size_t kTimedOps = 4096;
    std::vector<TimedOp> timed_;   // the ops timed since the last reading
    size_t untimed_ = 0;   // the ops past kTimedOps since the last reading
    BufferPtr gate_;   // a timing backend's gate word in host memory, which each flush's stream waits on until the host sets it to gated_
    uint64_t gated_ = 0;
    std::vector<typename Api::Event> timed_events_;   // their start and end events, two an op
    size_t launched_[kKernels] = {};   // launches of each kernel since rocm_take_launches last read them
    unsigned grids_[kKernels] = {};    // the widest grid of each kernel that launch() issued since rocm_take_grids last read them
    std::string route_only_;   // rocm_route_only's filter of the routed tile builds, empty for all of them
    std::chrono::microseconds delay_{0};   // delay_launches' sleep before each timed launch
    std::mutex failed_mu_;
    std::string failed_;
    unsigned* fault_ = nullptr;   // host words: [0] a group sum's kernel sets where it gave up waiting (kernels/f32.gpu, llmx_group_sum), [1] a grid barrier past its deadline
    uint64_t* timeouts_ = nullptr;   // after fault_ in its allocation: [0] the armed grid barrier timeout in wall-clock ticks, [1] zero, the sources of arm's copies
    uint64_t khz_ = 0;   // the device's wall clock
    std::vector<char*> guards_;   // each module's llmx_grid_guard timeout on the device
    static constexpr int kShareInjected = 2;   // share_'s bit for a test's answer, which the watch leaves alone
    std::atomic<int> share_{0};   // bit 0: the last reading of whether another process shares the device, which the Graves thread updates
    bool armed_ = false;   // whether the guards hold the deadline, as last copied on the stream
    std::map<std::vector<int>, GroupPath> group_paths_;   // per group of device indices led by this backend
    std::map<std::pair<std::vector<const Backend*>, size_t>, std::vector<size_t>> picks_;   // member_order's permutation by listing and width, asked once
    unsigned summed_by_ = 0;   // transport_bit of each transport a timed group of this device picked, which collective_bytes_per_row counts
    // The backends of this kind `members` names, this one first, with their device indices, refused as join refuses them.
    std::vector<GpuBackend<Api>*> group_of(const std::vector<Backend*>& members, std::vector<int>& ids);
    // This backend's path for the group of `ids`, probed and reported on stderr the first time the group is named.
    GroupPath& group_path(const std::vector<GpuBackend<Api>*>& group, const std::vector<int>& ids);
    // Records the transports `path` picks on every member of `group`, and reports the times its timing gave on stderr, where it gave any.
    static void timed_group(const std::vector<GpuBackend<Api>*>& group, const std::vector<int>& ids, const GroupPath& path, const std::string& times);
};

template <class Api>
GpuKVStorage<Api>::GpuKVStorage(GpuBackend<Api>& owner, const std::vector<KVShape>& shapes, size_t max_tokens, KVType kt, KVType vt,
                             const std::vector<size_t>& auxiliary_widths, const std::vector<AuxiliaryPool>& auxiliary_pools)
    : BlockKVStorage(owner, Api::name, kBlockTokens, shapes, max_tokens, kt, vt, auxiliary_widths, auxiliary_pools) {}

// Dropping the old buffer is enough: its memory waits in the graves for the copies recorded before.
template <class Api>
void GpuKVStorage<Api>::retire(const BufferPtr&) {}

} // namespace
} // namespace backend

#include "backends/gpu/collective_core.hpp"
