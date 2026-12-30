#pragma once
// The memory of a GPU backend's buffers: registered host ranges, live allocations, the graves that free it, and GpuBuffer.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>
#include "backends/backend.hpp"
#include "backends/gpu/fences.hpp"
#include "core/nap.hpp"
#include "core/notes.hpp"

namespace backend {
namespace {

// What a grave holds: device memory, pinned host memory, or a graph exec of a kernel run (runs).
enum class Grave : uint8_t { device, host, run };

// Held by an exec's destroy and shared by the builds, neither waiting for the other: a build that meets a destroy launches its run one kernel at a time, and a destroy that meets a build waits in the graves for the next ticket.
// HIP frees a destroyed exec before it takes the address off its list of valid ones, so an exec built in between at that address would be refused at every launch (docs/src/backends-gpu.md, Runs).
template <class Api>
std::shared_mutex& exec_destroy() {
    static std::shared_mutex m;
    return m;
}

// False where `wait` is not set and a build holds the lock, the exec left as it was.
template <class Api>
bool destroy_run(void* exec, bool wait = true) {
    std::unique_lock<std::shared_mutex> lock(exec_destroy<Api>(), std::defer_lock);
    if (wait) lock.lock();
    else if (!lock.try_lock()) return false;
    (void)Api::run_destroy(exec);
    return true;
}

// A free that fails has nothing left to act on; false only for an exec's destroy that `wait` lets give way to a build.
template <class Api>
bool free_memory(void* p, Grave g, bool wait = true) {
    const Fenced fenced;
    if (g == Grave::run) {
        if constexpr (Api::kRunGraphs) return destroy_run<Api>(p, wait);
        else return (void)wait, true;
    }
    (void)(g == Grave::host ? Api::host_free(p) : Api::free(p));
    return true;
}
template <class Api>
void sync_stream(typename Api::Stream s) {
    const Fenced fenced(false);
    (void)Api::stream_sync(s);
}

// Pulls read a tier's frames in place, and waves copy slots back into them, where a kernel may take any host address and a frame can be locked for it.
template <class Api>
inline constexpr bool kPins = Api::frames_in_place && !Api::seen_args;

// Host memory wrap_host registered with HIP, which registers an address once for every device and drops it at one unregister however often it was registered: each view counts, and the last one dropped unregisters it.
// HIP keys a registration by address, so one that outlived the caller's memory would be taken for the next memory mapped there, its pages long gone.
struct Registrations {
    std::mutex m;
    struct Span {
        size_t bytes, views;
        bool locked;   // for the devices' kernels and copy engines alone, at the host's address (Api::lock_host), so HIP does not know it
    };
    std::map<void*, Span> held;   // by address, with no view while it is let go
    std::condition_variable gone;   // an address left `held`
};
inline Registrations& registrations() {
    static Registrations r;
    return r;
}

// Registers `bytes` at `memory` or counts one more view of a registration of the same span; false where the runtime refuses it or another span holds the address.
// With `lock_only` the range is locked past HIP, whose unregister waits for every stream of the device; its owner alone keeps it until no work reads it.
template <class Api>
bool register_host(void* memory, size_t bytes, bool lock_only = false) {
    Registrations& r = registrations();
    std::unique_lock<std::mutex> lock(r.m);
    auto it = r.held.find(memory);
    for (; it != r.held.end() && !it->second.views; it = r.held.find(memory)) r.gone.wait(lock);
    if (it != r.held.end()) {
        if (it->second.bytes != bytes || it->second.locked != lock_only) return false;
        ++it->second.views;
        return true;
    }
    // The entry comes first, so a failed insertion leaves no registration behind.
    const auto made = r.held.emplace(memory, Registrations::Span{bytes, 1, lock_only}).first;
    bool taken = false;
    if constexpr (kPins<Api>) taken = lock_only && Api::lock_host(memory, bytes);
    if (taken || (!lock_only && Api::host_register(memory, bytes) == Api::kSuccess)) return true;
    r.held.erase(made);
    return false;
}

template <class Api>
void unregister_host(void* memory) {
    Registrations& r = registrations();
    std::unique_lock<std::mutex> lock(r.m);
    const auto it = r.held.find(memory);
    if (it == r.held.end() || --it->second.views) return;
    const bool locked = it->second.locked;
    // HIP's call waits for the streams of the device it was registered on, so it runs outside the lock, which other addresses' registrations take.
    lock.unlock();
    if (locked) {
        if constexpr (kPins<Api>) Api::unlock_host(memory);
    } else {
        const Fenced fenced;
        (void)Api::host_unregister(memory);
    }
    lock.lock();
    r.held.erase(it);
    r.gone.notify_all();
}

// Where the current device sees `bytes` at `memory`, which may start inside a registration that must cover them all; null where none does, or where only an engine can copy them and `engine` is false.
template <class Api>
void* host_address(const void* memory, size_t bytes, bool engine) {
    Registrations& r = registrations();
    std::lock_guard<std::mutex> lock(r.m);
    auto it = r.held.upper_bound(const_cast<void*>(memory));
    if (it == r.held.begin()) return nullptr;
    --it;
    const size_t at = size_t((const uint8_t*)memory - (const uint8_t*)it->first);
    if (at > it->second.bytes || bytes > it->second.bytes - at) return nullptr;
    if (it->second.locked) return engine ? const_cast<void*>(memory) : nullptr;
    void* seen = nullptr;
    return Api::host_device_pointer(&seen, const_cast<void*>(memory)) == Api::kSuccess ? seen : nullptr;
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

// Whether a group of this process mapped its members' memory for each other (group_access); from then on the driver counts freed memory late (Graves::counted).
template <class Api>
inline std::atomic<bool> memory_mapped{false};

// Memory of dropped buffers, freed once the work recorded before the drop is done, since hipFree does not wait for a launch or copy still queued that names it.
// The backend's own thread frees it: hipFree waits for every stream of the device, so a recording or waiting thread that freed would stop feeding its device until all the work queued after the drop had run (docs/src/backends-gpu.md).
template <class Api>
struct Graves {
    struct Drop {
        Ticket ticket;
        void* ptr;
        Grave kind;
        size_t bytes;
        size_t pages = 0;   // device memory of its own pages (own_pages), side copies and weights included
    };
    std::mutex m;
    std::condition_variable wake;
    std::vector<Drop> held;                                         // the ticket that covers the drop, the memory and its tracked device bytes
    size_t frees = 0;   // the rounds of the thread that freed device memory of any kind (free_rounds)
    size_t freeing = 0, freeing_bytes = 0;                          // graves the thread has taken and not yet freed, and their tracked bytes
    size_t due = 0;                                                 // what the driver's free figure comes to once it has counted the latest frees (counted)
    typename Api::Clock::time_point due_by{};                       // when it has, kCountedWithin after the last free
    AllocationUnits units;                                          // hipMalloc's pages (GpuBackend::probe_memory)
    size_t allocated = 0;                                           // the own pages of every device allocation made, so that one made while the thread frees is in `due`
    size_t allocating = 0, begun = 0;                               // the allocations of own pages under way, and those begun so far (figure)
    size_t live_device = 0, peak_device = 0;                        // live non-side-copy device bytes and the most needed at once (made), so repacks preserve dropped pass-arena headroom
    const TicketLedger* tickets = nullptr;                          // null once the backend has drained its stream, when a drop frees at once
    typename Api::Stream stream = nullptr;                                   // the backend's stream, null once it is drained
    typename Api::Stream beside = nullptr;                                   // its beside stream once made, whose copies a drop also waits for
    std::function<void()> flush;                                    // issues the backend's held stream operations, before a drop waits for its stream
    std::function<void(Ticket)> await;                              // waits for a recorded ticket's work, without waiting for what was issued after it
    std::function<void()> watch;                                    // reads whether another process shares the device and how long its driver stopped the queues, at most once a second
    std::string card;                                               // the backend's device as its list names it, for a refused allocation's message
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
            for (const Drop& r : ready) freeing_bytes += r.bytes;
            const std::function<void(Ticket)> w = stream ? await : nullptr;
            const typename Api::Stream b = beside;
            const bool defer = tickets && !stop;   // a drained or ending backend waits for the builds instead
            lock.unlock();
            if (w) w(upto);   // polls the ticket's event and looks at the copies under their mutex, so outside the fences (Fenced)
            if (b) sync_stream<Api>(b);
            size_t freed = 0, pages = 0, before = 0;
            bool gone = false;
            if (memory_mapped<Api>)
                for (const Drop& r : ready) pages += r.pages;
            size_t made = 0;
            if (pages && !figure(before, made)) pages = 0;
            std::vector<Drop> later;
            for (const Drop& r : ready) {
                if (!free_memory<Api>(r.ptr, r.kind, !defer)) {
                    later.push_back(r);
                    continue;
                }
                freed += r.bytes;
                gone = gone || r.kind == Grave::device;
            }
            lock.lock();
            // An exec whose destroy met a build goes at the next ticket, so this thread never waits for a build.
            for (Drop& r : later) {
                r.ticket = tickets ? tickets->last() + 1 : 0;
                held.push_back(r);
            }
            live_device = live_device > freed ? live_device - freed : 0;
            frees += gone;
            if (pages) {
                const auto now = Api::Clock::now();
                due = std::max(now < due_by ? due : 0, before - std::min(before, allocated - made)) + pages, due_by = now + kCountedWithin;
            }
            freeing = 0, freeing_bytes = 0;
            wake.notify_all();
        }
    }
    // Counts a fresh device allocation of `bytes` tracked bytes, 0 for a side copy, and `pages` own pages. The peak leaves out what settle() would give back, so it does not grow with how long the device takes to free dropped rows.
    void made(size_t bytes, size_t pages) {
        std::lock_guard<std::mutex> lock(m);
        allocated += pages, due -= std::min(due, pages);
        if (!bytes) return;
        live_device = size_add(live_device, bytes);
        const Ticket last = tickets ? tickets->last() : ~Ticket(0);
        size_t back = freeing_bytes;
        for (const Drop& g : held)
            if (g.ticket <= last) back += g.bytes;
        peak_device = std::max(peak_device, live_device > back ? live_device - back : 0);
    }
    // A ticket was recorded: the graves it covers are ready for the thread.
    void recorded() {
        std::lock_guard<std::mutex> lock(m);
        if (!held.empty()) wake.notify_all();
    }
    // A count that moves whenever dropped device memory has been freed, so a refused size is worth asking for again.
    size_t free_rounds() {
        std::lock_guard<std::mutex> lock(m);
        return frees;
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
    // The driver's free figure and `allocated` as of one moment, false where the driver gives none.
    // An allocation beside the reading may be in the one and not yet in the other, so the reading is taken again once it is made; a pair still torn after kCountedWithin takes that allocation off twice, so `due` is too low, never too high.
    bool figure(size_t& free, size_t& made) {
        std::unique_lock<std::mutex> lock(m);
        const auto until = Api::Clock::now() + kCountedWithin;
        for (size_t total = 0;;) {
            wake.wait_until(lock, until, [&] { return !allocating; });
            made = allocated;
            const size_t seen = begun;
            lock.unlock();
            if (Api::mem_info(&free, &total) != Api::kSuccess) return false;
            lock.lock();
            if ((!allocating && begun == seen) || Api::Clock::now() >= until) return true;
        }
    }
    // Held around an allocation of own pages and its entry in `allocated`; null for any other.
    struct Making {
        Graves* g;
        explicit Making(Graves* graves) : g(graves) {
            if (!g) return;
            std::lock_guard<std::mutex> lock(g->m);
            ++g->allocating, ++g->begun;
        }
        ~Making() {
            if (!g) return;
            std::lock_guard<std::mutex> lock(g->m);
            --g->allocating;
            g->wake.notify_all();
        }
        Making(const Making&) = delete;
        Making& operator=(const Making&) = delete;
    };
    // Reads the driver's figure for the calling thread's device into `free` until it has the memory just freed; false where nothing was.
    // Only where peers map memory does the driver count it, and give it to an allocation, some time after the free returned, so nothing is due before; kCountedWithin ends the wait, since another process may have taken it.
    bool counted(size_t& free) {
        std::unique_lock<std::mutex> lock(m);
        if (Api::Clock::now() >= due_by) return false;
        for (size_t now = 0, total = 0; free < due && Api::Clock::now() < due_by; free = now) {
            lock.unlock();
            core::nap(std::chrono::microseconds(50));
            const bool read = Api::mem_info(&now, &total) == Api::kSuccess;
            lock.lock();
            if (!read) break;
        }
        const size_t missing = free < due ? due - free : 0;
        due = 0, due_by = {};
        lock.unlock();
        if (missing) core::note_detail("%sthe driver does not count %.1f MiB of the memory just freed after %d ms", Api::prefix.c_str(), double(missing) / 1048576.0, int(kCountedWithin.count()));
        return true;
    }
    // The device memory an allocation of `words` bytes takes and its free gives back; 0 under a large page, since the runtime may place such a buffer among others, whose pages stay when it goes.
    size_t own_pages(size_t words) const { return words <= AllocationUnits::kLargeFrom || words < units.large_unit ? 0 : units.rounded(words); }
    static constexpr std::chrono::milliseconds kCountedWithin{100};
    // Whether a drop waits for a ticket not yet recorded.
    bool unrecorded() {
        std::lock_guard<std::mutex> lock(m);
        const Ticket last = tickets ? tickets->last() : ~Ticket(0);
        return std::any_of(held.begin(), held.end(), [&](const Drop& g) { return g.ticket > last; });
    }
    // What the peak needs beside the live bytes. Memory just being freed counts as gone, since a reading of the device's free memory may hold it already.
    size_t peak_drop() {
        std::lock_guard<std::mutex> lock(m);
        const size_t live = live_device > freeing_bytes ? live_device - freeing_bytes : 0;
        return peak_device > live ? peak_device - live : 0;
    }
};

// The refusal (AllocationRefused) with the runtime's reason, as the fit's recut and the passes' retries catch it.
class DeviceOutOfMemory final : public AllocationRefused {
    std::string what_;
public:
    DeviceOutOfMemory(std::string what, bool on_device) : AllocationRefused(on_device), what_(std::move(what)) {}
    const char* what() const noexcept override { return what_.c_str(); }
};

// Device memory from hipMalloc, pinned host memory the device reads in place (Memory::host_visible, coherent for Memory::host_coherent), or the caller's host memory registered with HIP (wrap_host).
// Dropped, HIP's memory goes to the backend's graves, while the caller's is unregistered at once, once the stream's copies naming it retire, since the caller may free it as soon as the view is gone (Backend::wrap_host).
template <class Api>
class GpuBuffer final : public Buffer, public std::enable_shared_from_this<GpuBuffer<Api>> {
    // `bytes` asked of `card`, or of the host for it; a refusal by the card states its free memory.
    static void taken(typename Api::Error e, bool host, size_t bytes, const std::string& card) {
        const char* const what = host ? "host_malloc" : "malloc";
        if (e != Api::kOutOfMemory) return Api::check(e, what);
        try {
            Api::check(e, what);
        } catch (const std::runtime_error& r) {
            std::string why = std::string(r.what()) + ": " + (host ? "the host, for " : "") + card + ", was asked for " + std::to_string(bytes) + " bytes";
            size_t free = 0, total = 0;
            if (!host && Api::mem_info(&free, &total) == Api::kSuccess) {
                why += " with " + std::to_string(free) + " of " + std::to_string(total) + " bytes free";
                if (!Api::counts_others) why += ", not counting what other programs hold there";
            }
            throw DeviceOutOfMemory(why, !host);
        }
    }
public:
    GpuBuffer(size_t bytes, bool host, std::shared_ptr<Graves<Api>> graves, bool coherent = false, size_t tracked = 0)
        : size_(bytes), host_(host), coherent_(coherent), graves_(std::move(graves)) {
        if (!bytes) return;
        // Whole words: the prompt tile reads a Q8_0 quarter as aligned words, the last of which may run past a buffer's final block.
        const size_t words = (bytes + 3) & ~size_t(3), pages = host ? 0 : graves_->own_pages(words);
        const typename Graves<Api>::Making making(pages ? graves_.get() : nullptr);
        if (!host) core::commit_hold().give(core::device_commit(words));
        taken(host ? Api::host_malloc(&p_, words, coherent) : Api::malloc(&p_, words), host, words, graves_->card);
        device_ = p_;
        if (host) Api::check(Api::host_device_pointer(&device_, p_), "host_device_pointer");
        if constexpr (Api::seen_args) graves_->seen.add(device_, words);
        if (!host) {
            tracked_ = tracked, pages_ = pages;
            graves_->made(tracked_, pages_);
        }
    }
    // A view of memory register_host holds a count of.
    GpuBuffer(void* memory, size_t bytes, void* device, std::shared_ptr<Graves<Api>> graves)
        : p_(memory), device_(device), size_(bytes), host_(true), registered_(true), graves_(std::move(graves)) {
        if constexpr (Api::seen_args) graves_->seen.add(device_, bytes);
    }
    // `bytes` of device memory from byte `off` of `whole`, which goes once its last part does.
    GpuBuffer(std::shared_ptr<GpuBuffer<Api>> whole, size_t off, size_t bytes)
        : p_(static_cast<uint8_t*>(whole->p_) + off), device_(static_cast<uint8_t*>(whole->device_) + off), size_(bytes), host_(false), graves_(whole->graves_), whole_(std::move(whole)) {}
    // Plain process memory (Memory::host), zero from calloc, so a large block faults on a ring thread rather than the caller; a drop with copies queued frees it after them.
    explicit GpuBuffer(size_t bytes) : size_(bytes), host_(true) {
        if (!bytes) return;
        uint8_t* p = static_cast<uint8_t*>(std::calloc(bytes, 1));
        if (!p) throw std::runtime_error(Api::prefix + "out of host memory for " + std::to_string(bytes) + " plain bytes");
        plain_.reset(p, [](uint8_t* q) { std::free(q); });
    }
    ~GpuBuffer() override {
        if (!p_ || whole_) return;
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
                graves_->held.push_back({graves_->tickets->last() + 1, p_, host_ ? Grave::host : Grave::device, tracked_, pages_});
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
    bool coherent() const { return coherent_; }
    // Whether the backend whose graves these are made this memory.
    bool of(const std::shared_ptr<Graves<Api>>& g) const { return p_ && graves_ == g; }
    // Device memory that holds the bytes written into it and nothing made of them, no repack and no count of a load's writes.
    bool bare() const { return !host_ && !(layout || half || q8_tile || tracks); }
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
        std::swap(pages_, o.pages_);
        std::swap(whole_, o.whole_);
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
    size_t size_, tracked_ = 0, pages_ = 0;
    bool host_, coherent_ = false, registered_ = false;
    std::shared_ptr<Graves<Api>> graves_;
    std::shared_ptr<uint8_t> plain_;
    std::shared_ptr<GpuBuffer<Api>> whole_;
};

} // namespace
} // namespace backend
