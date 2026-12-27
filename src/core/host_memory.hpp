#pragma once
#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "core/cgroup.hpp"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <mach/mach.h>
#include <mach/vm_page_size.h>
#endif
#endif

// What memory this process can still take, as its operating system and its memory limits give it now, the page its memory comes in, and pages the process owns (docs/src/core-host_memory.md).

namespace core {

// The size of a page of memory, which the operating system maps files and moves memory in.
// It throws when the operating system gives no positive size, since every use steps or multiplies by it.
inline size_t page_size() {
    static const size_t page = [] {
#if defined(_WIN32)
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        const long long size = si.dwPageSize;
#else
        const long long size = sysconf(_SC_PAGESIZE);
#endif
        if (size <= 0) throw std::runtime_error("cannot read the size of a memory page");
        return (size_t)size;
    }();
    return page;
}

// Bytes of physical memory the whole host has available without swapping: Windows' available memory, Linux's MemAvailable (free memory plus reclaimable page cache), the same from macOS's page counts; nothing when it cannot be read.
inline std::optional<size_t> system_memory_available() {
#if defined(_WIN32)
    MEMORYSTATUSEX s{};
    s.dwLength = sizeof(s);
    if (GlobalMemoryStatusEx(&s)) return (size_t)s.ullAvailPhys;
    return std::nullopt;
#elif defined(__APPLE__)
    static const mach_port_t host = mach_host_self();
    vm_statistics64_data_t s{};
    mach_msg_type_number_t n = HOST_VM_INFO64_COUNT;
    if (host_statistics64(host, HOST_VM_INFO64, (host_info64_t)&s, &n) != KERN_SUCCESS) return std::nullopt;
    // Pages read ahead of use count as free and as the file cache's, so they are taken off once.
    const uint64_t pages = uint64_t(s.free_count) + s.external_page_count + s.purgeable_count;
    return size_t(pages - std::min<uint64_t>(pages, s.speculative_count)) * vm_kernel_page_size;
#else
    std::FILE* f = std::fopen("/proc/meminfo", "r");
    if (f) {
        char line[256];
        unsigned long long kb = 0;
        bool found = false;
        while (!found && std::fgets(line, sizeof line, f))
            found = std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1;
        std::fclose(f);
        if (found) return (size_t)kb * 1024;
    }
#if defined(_SC_AVPHYS_PAGES)
    const long pages = sysconf(_SC_AVPHYS_PAGES);
    if (pages > 0) return (size_t)pages * page_size();
#endif
    return std::nullopt;
#endif
}

namespace detail {

// The one decimal number a small file's text holds; nothing when it holds anything else.
inline std::optional<uint64_t> file_number(std::string_view text) {
    std::string_view f[1];
    if (fields(text, f, 1) != 1) return std::nullopt;
    return number(f[0]);
}

// A limit less what is charged against it, 0 past it.
inline size_t memory_room(uint64_t limit, uint64_t used) { return (size_t)(limit > used ? limit - used : 0); }

// The value on the line of a memory.stat text that `key` starts; nothing when no line does or its value is not one decimal number.
inline std::optional<uint64_t> stat_value(std::string_view stat, std::string_view key) {
    std::optional<uint64_t> value;
    bool found = false;
    each_line(stat, [&](std::string_view line) {
        std::string_view f[2];
        const size_t n = fields(line, f, 2);
        if (found || !n || f[0] != key) return;
        found = true;
        if (n == 2) value = number(f[1]);
    });
    return value;
}

// A cgroup's limit less its working set, 0 past the limit: its usage less its clean file pages (memory.stat's active and inactive file less dirty and writeback), which the kernel reclaims before it would kill the process.
// `keys` names active, inactive, dirty and writeback in that order; a key memory.stat lacks or gives malformed counts 0, so without memory.stat the usage stands whole.
inline std::optional<size_t> cgroup_room(std::optional<uint64_t> limit, std::optional<uint64_t> usage, std::string_view stat, const std::string_view (&keys)[4]) {
    if (!limit || !usage) return std::nullopt;
    const auto at = [&](int i) { return stat_value(stat, keys[i]).value_or(0); };
    const uint64_t lru = at(0) + at(1), pinned = at(2) + at(3), clean = lru > pinned ? lru - pinned : 0;
    return memory_room(*limit, *usage > clean ? *usage - clean : 0);
}

}  // namespace detail

// Bytes a cgroup v2 memory.max text leaves over its memory.current and memory.stat texts: the limit less the working set, 0 past the limit; nothing for "max" or a text it cannot read.
inline std::optional<size_t> cgroup_v2_memory_room(std::string_view memory_max, std::string_view memory_current, std::string_view memory_stat) {
    return detail::cgroup_room(detail::file_number(memory_max), detail::file_number(memory_current), memory_stat, {"active_file", "inactive_file", "file_dirty", "file_writeback"});
}

// Bytes a cgroup v1 memory.limit_in_bytes text leaves over its memory.usage_in_bytes and memory.stat texts the same way, with the total_ keys, which cover the cgroups under it; nothing for a limit of 2^62 bytes or more, v1's no limit.
inline std::optional<size_t> cgroup_v1_memory_room(std::string_view limit_in_bytes, std::string_view usage_in_bytes, std::string_view memory_stat) {
    const auto limit = detail::file_number(limit_in_bytes);
    if (limit && *limit >= (uint64_t(1) << 62)) return std::nullopt;
    return detail::cgroup_room(limit, detail::file_number(usage_in_bytes), memory_stat, {"total_active_file", "total_inactive_file", "total_dirty", "total_writeback"});
}

// Bytes the cgroup memory limits over a process leave it, the fewest, from its /proc/self/cgroup and /proc/self/mountinfo texts and `read`, which gives a file's text or nothing.
// A limit on any cgroup above the process's holds it too, so each is read up to its mount's point with its own memory.stat; a cgroup whose limit or usage cannot be read is passed over.
template <class Read>
std::optional<size_t> cgroup_memory_room(std::string_view proc_self_cgroup, std::string_view mountinfo, Read&& read) {
    std::optional<size_t> fewest;
    const auto take = [&](std::optional<size_t> n) { if (n && (!fewest || *n < *fewest)) fewest = n; };
    const auto stat = [&](const std::string& dir) { return read(dir + "/memory.stat").value_or(std::string()); };
    for (const auto& dir : cgroup_v2_directories(proc_self_cgroup, mountinfo)) {
        const auto max = read(dir + "/memory.max");
        if (!max) continue;
        if (const auto current = read(dir + "/memory.current")) take(cgroup_v2_memory_room(*max, *current, stat(dir)));
    }
    for (const auto& dir : cgroup_v1_directories(proc_self_cgroup, mountinfo, "memory")) {
        const auto limit = read(dir + "/memory.limit_in_bytes");
        if (!limit) continue;
        if (const auto usage = read(dir + "/memory.usage_in_bytes")) take(cgroup_v1_memory_room(*limit, *usage, stat(dir)));
    }
    return fewest;
}

// Bytes this process's cgroup memory limits leave it, on Linux; nothing elsewhere, without a limit or when the files cannot be read.
inline std::optional<size_t> cgroup_memory_room() {
#if defined(__linux__)
    const auto cgroup = detail::read_text("/proc/self/cgroup"), mountinfo = detail::read_text("/proc/self/mountinfo");
    if (!cgroup || !mountinfo) return std::nullopt;
    return cgroup_memory_room(*cgroup, *mountinfo, detail::read_text);
#else
    return std::nullopt;
#endif
}

// A job object's memory limit flags that job_memory_room reads, with the values Windows gives them.
inline constexpr uint32_t job_limit_process_memory = 0x100, job_limit_job_memory = 0x200;
#if defined(_WIN32)
static_assert(job_limit_process_memory == JOB_OBJECT_LIMIT_PROCESS_MEMORY && job_limit_job_memory == JOB_OBJECT_LIMIT_JOB_MEMORY);
#endif

// Bytes a job object's memory limits leave a process: `process_limit` less `process_commit` with the process memory limit flag, `job_limit` less `job_commit` with the job's, the fewer when both, 0 past a limit; nothing without either flag.
inline std::optional<size_t> job_memory_room(uint32_t limit_flags, uint64_t process_limit, uint64_t process_commit, uint64_t job_limit, uint64_t job_commit) {
    std::optional<size_t> fewest;
    const auto take = [&](size_t n) { if (!fewest || n < *fewest) fewest = n; };
    if (limit_flags & job_limit_process_memory) take(detail::memory_room(process_limit, process_commit));
    if (limit_flags & job_limit_job_memory) take(detail::memory_room(job_limit, job_commit));
    return fewest;
}

// Bytes the memory limits of this process's own job object leave it, on Windows; nothing elsewhere, outside a job or without a memory limit.
// A limit whose commit cannot be read is passed over.
inline std::optional<size_t> job_memory_room() {
#if defined(_WIN32)
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    if (!QueryInformationJobObject(nullptr, JobObjectExtendedLimitInformation, &limits, sizeof limits, nullptr)) return std::nullopt;
    uint32_t flags = limits.BasicLimitInformation.LimitFlags & (job_limit_process_memory | job_limit_job_memory);
    PROCESS_MEMORY_COUNTERS process{};
    if ((flags & job_limit_process_memory) && !GetProcessMemoryInfo(GetCurrentProcess(), &process, sizeof process)) flags &= ~job_limit_process_memory;
    JOBOBJECT_LIMIT_VIOLATION_INFORMATION job{};
    if ((flags & job_limit_job_memory) && !QueryInformationJobObject(nullptr, JobObjectLimitViolationInformation, &job, sizeof job, nullptr))
        flags &= ~job_limit_job_memory;
    return job_memory_room(flags, limits.ProcessMemoryLimit, process.PagefileUsage, limits.JobMemoryLimit, job.JobMemory);
#else
    return std::nullopt;
#endif
}

// Bytes this process's memory limits leave it: its cgroup memory limits on Linux, its job object's memory limits on Windows.
inline std::optional<size_t> memory_limit_room() {
#if defined(_WIN32)
    return job_memory_room();
#else
    return cgroup_memory_room();
#endif
}

// What a process can still take: the fewer of the host's available memory and the room its memory limits leave, each only when it was read; nothing when neither was.
inline std::optional<size_t> host_memory_available(std::optional<size_t> host, std::optional<size_t> room) {
    if (host && room) return *host < *room ? host : room;
    return host ? host : room;
}

// Bytes of memory this process can still take without swapping or passing a memory limit, read now (docs/src/core-host_memory.md).
inline std::optional<size_t> host_memory_available() { return host_memory_available(system_memory_available(), memory_limit_room()); }

// The host memory a fit leaves free of the `free` bytes it read, for page tables, allocator overhead and kernel workspaces, and for host memory taken after the fit: a twentieth.
inline size_t host_reserve(size_t free) { return free / 20; }

// Bytes the system can still commit, the commit limit less the commit charge, on Windows, where a GPU driver charges device memory to it as well (docs/src/core-host_memory.md); nothing elsewhere.
inline std::optional<size_t> commit_room() {
#if defined(_WIN32)
    MEMORYSTATUSEX s{};
    s.dwLength = sizeof(s);
    if (GlobalMemoryStatusEx(&s)) return (size_t)s.ullAvailPageFile;
#endif
    return std::nullopt;
}

// The commit `bytes` of device memory take where commit_room() states a room: the driver charges up to a twentieth past the allocations (measured, docs/src/core-host_memory.md).
inline size_t device_commit(size_t bytes) { return bytes > SIZE_MAX - bytes / 20 ? SIZE_MAX : bytes + bytes / 20; }

// What of a commit room a load may take: the room less what a fit leaves of any host figure (host_reserve), since a GPU driver can fail a start while the system grows its page file.
inline size_t commit_usable(size_t room) { return room - host_reserve(room); }

// A room of which commit_usable leaves at least `bytes`.
inline size_t commit_for(size_t bytes) { return bytes > SIZE_MAX - bytes / 19 - 1 ? SIZE_MAX : bytes + bytes / 19 + 1; }

// Takes up to `bytes` of commit from a system that has `left()` of it and, asked for more, grows or refuses the ask whole; gives what it took.
// All of it is one ask, since Windows grows its page file by 20 GiB for one in about 0.1 s and for 1 GiB pieces in more than 1 s (measured); a refused ask is halved past what is left, down to `piece`.
template <class Left, class Take>
size_t take_commit(size_t bytes, size_t piece, const Left& left, const Take& take) {
    size_t taken = 0, past = bytes;
    while (taken < bytes) {
        const size_t have = left(), rest = bytes - taken, n = rest > have && rest - have > past ? have + past : rest;
        if (take(taken, n)) taken += n;
        else if (n <= have || past <= piece) break;
        else past = std::max(piece, (n - have) / 2);
    }
    return taken;
}

// System commit this process holds ahead of a load's device memory, so that Windows grows its page file before a device is filled and not meanwhile (docs/src/core-host_memory.md); it holds nothing elsewhere.
class CommitHold {
  public:
    CommitHold() = default;
    CommitHold(const CommitHold&) = delete;
    CommitHold& operator=(const CommitHold&) = delete;
    ~CommitHold() { drop(); }
    size_t held() const { return held_.load(std::memory_order_acquire); }
    // Holds `bytes` and gives them, a larger hold staying; where the system refuses some, gives the whole room, of which it leaves other programs host_reserve.
    size_t hold(size_t bytes) {
#if defined(_WIN32)
        std::lock_guard<std::mutex> lock(mutex_);
        if (bytes <= held()) return held();
        shrink(0);
        bytes = whole(bytes);
        base_ = (char*)VirtualAlloc(nullptr, bytes, MEM_RESERVE, PAGE_READWRITE);
        const auto left = [] { return commit_room().value_or(0); };
        const auto take = [&](size_t at, size_t n) { return VirtualAlloc(base_ + at, n, MEM_COMMIT, PAGE_READWRITE) != nullptr; };
        if (base_) held_.store(take_commit(bytes, kPiece, left, take), std::memory_order_release);
        if (held() == bytes) return bytes;
        // Refused some: it holds the room but for what others keep of it.
        const size_t room = held() + left(), keep = std::min(bytes, (room - host_reserve(room)) / kGrain * kGrain);
        if (keep < held()) shrink(keep);
        else if (base_ && keep > held() && take(held(), keep - held())) held_.store(keep, std::memory_order_release);
        return room;
#else
        (void)bytes;
        return 0;
#endif
    }
    // Gives back `bytes`, which an allocation is about to take, or what is left of the hold.
    void give(size_t bytes) {
#if defined(_WIN32)
        if (!held() || !bytes) return;
        std::lock_guard<std::mutex> lock(mutex_);
        shrink(held() - std::min(held(), whole(bytes)));
#else
        (void)bytes;
#endif
    }
    void drop() { give(SIZE_MAX); }

  private:
#if defined(_WIN32)
    static constexpr size_t kPiece = size_t(1) << 30, kGrain = size_t(64) << 10;
    static size_t whole(size_t bytes) { return bytes > SIZE_MAX - kGrain ? SIZE_MAX / kGrain * kGrain : (bytes + kGrain - 1) / kGrain * kGrain; }
    void shrink(size_t to) {
        if (base_ && to < held()) VirtualFree(base_ + to, held() - to, MEM_DECOMMIT);
        if (base_ && !to) VirtualFree(base_, 0, MEM_RELEASE), base_ = nullptr;
        held_.store(to, std::memory_order_release);
    }
    std::mutex mutex_;
    char* base_ = nullptr;
#endif
    std::atomic<size_t> held_{0};
};

// The process's one hold, which the fit takes, every device allocation takes its bytes from and the loader drops.
inline CommitHold& commit_hold() {
    static CommitHold hold;
    return hold;
}

// The memory mappings the system lets a process have, Linux's vm.max_map_count, past which every mmap and mprotect that needs one more fails; SIZE_MAX where it states none.
inline size_t mappings_allowed() {
#if defined(__linux__)
    if (const auto text = detail::read_text("/proc/sys/vm/max_map_count"))
        if (const unsigned long long n = std::strtoull(text->c_str(), nullptr, 10)) return (size_t)n;
#endif
    return SIZE_MAX;
}

// Asks for large pages behind the whole blocks of them inside `bytes` from `p`, a page's start, before anything touches the range, and gives whether the system took the request; false where it has no such call.
// It is a request: a block the system has no large page for comes in small ones, which large_page_bytes tells (docs/src/core-host_memory.md).
inline bool ask_large_pages(void* p, size_t bytes) {
#if defined(__linux__)
    return madvise(p, bytes, MADV_HUGEPAGE) == 0;
#else
    (void)p, (void)bytes;
    return false;
#endif
}

// Bytes in large pages over the mappings of a /proc/self/smaps text that start inside [first, last).
inline size_t large_page_bytes(std::string_view smaps, uint64_t first, uint64_t last) {
    size_t kb = 0;
    bool inside = false;
    detail::each_line(smaps, [&](std::string_view line) {
        std::string_view f[3];
        const size_t n = detail::fields(line, f, 3);
        if (!n) return;
        if (f[0].back() != ':') {   // a mapping's first line, "start-end mode ..."; the lines on it start with a name and a colon
            uint64_t start = 0;
            const char* const end = f[0].data() + f[0].size();
            const auto r = std::from_chars(f[0].data(), end, start, 16);
            inside = r.ec == std::errc() && r.ptr != end && *r.ptr == '-' && start >= first && start < last;
        } else if (inside && n == 3 && f[0] == "AnonHugePages:") {
            kb += size_t(detail::number(f[1]).value_or(0));
        }
    });
    return kb * 1024;
}

// The same for this process's mappings that start inside `bytes` from `p`, read now; nothing where the system does not tell. The kernel walks every mapping of the process for it, so it is for a report and not for a pass.
inline std::optional<size_t> large_page_bytes(const void* p, size_t bytes) {
#if defined(__linux__)
    if (const auto smaps = detail::read_text("/proc/self/smaps")) return large_page_bytes(*smaps, uint64_t(uintptr_t(p)), uint64_t(uintptr_t(p)) + bytes);
#else
    (void)p, (void)bytes;
#endif
    return std::nullopt;
}

// Page-aligned memory the process owns, rounded up to whole pages and given back when it goes.
// A read into it can go around the file cache, and a device copies out of it as out of any host memory (docs/src/core-host_memory.md).
class HostPages {
public:
    HostPages() = default;
    explicit HostPages(size_t bytes) : size_(whole_pages(bytes)) {
        if (!size_) return;
#if defined(_WIN32)
        data_ = (uint8_t*)VirtualAlloc(nullptr, size_, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
#else
        void* p = mmap(nullptr, size_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        data_ = p == MAP_FAILED ? nullptr : (uint8_t*)p;
#endif
        if (!data_) throw std::runtime_error("cannot allocate " + std::to_string(size_) + " bytes of host pages");
    }
    ~HostPages() { release(); }
    HostPages(HostPages&& o) noexcept : data_(std::exchange(o.data_, nullptr)), size_(std::exchange(o.size_, 0)) {}
    HostPages& operator=(HostPages&& o) noexcept {
        if (this != &o) {
            release();
            data_ = std::exchange(o.data_, nullptr);
            size_ = std::exchange(o.size_, 0);
        }
        return *this;
    }
    HostPages(const HostPages&) = delete;
    HostPages& operator=(const HostPages&) = delete;

    uint8_t* data() const { return data_; }
    size_t size() const { return size_; }

    // `bytes` of address space, rounded up to whole pages, with no memory behind it until commit gives some: a layout whose parts are filled one by one, such as the direct load's copy of the weights a host reads.
    static HostPages reserved(size_t bytes) {
        HostPages p;
        p.size_ = whole_pages(bytes);
        if (!p.size_) return p;
#if defined(_WIN32)
        p.data_ = (uint8_t*)VirtualAlloc(nullptr, p.size_, MEM_RESERVE, PAGE_NOACCESS);
#else
        void* q = mmap(nullptr, p.size_, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        p.data_ = q == MAP_FAILED ? nullptr : (uint8_t*)q;
#endif
        if (!p.data_) throw std::runtime_error("cannot reserve " + std::to_string(p.size_) + " bytes of address space");
        return p;
    }

    // Give memory to the whole pages covering `bytes` from `offset`, which must lie inside; committing a page twice is harmless.
    void commit(size_t offset, size_t bytes) {
        if (!bytes) return;
        if (offset > size_ || bytes > size_ - offset) throw std::logic_error("host pages: commit outside the range");
        const size_t page = page_size(), lo = offset / page * page, hi = (offset + bytes + page - 1) / page * page;
#if defined(_WIN32)
        const bool ok = VirtualAlloc(data_ + lo, hi - lo, MEM_COMMIT, PAGE_READWRITE) != nullptr;
#else
        const bool ok = mprotect(data_ + lo, hi - lo, PROT_READ | PROT_WRITE) == 0;
#endif
        if (!ok) throw std::runtime_error("cannot commit " + std::to_string(hi - lo) + " bytes of host pages");
    }

    // Fault in the pages covering `bytes` from `offset` ahead of a direct read into them, which faults them one at a time on its own; elsewhere and on kernels without it, a no-op.
    void populate(size_t offset, size_t bytes) {
        if (offset > size_ || bytes > size_ - offset) throw std::logic_error("host pages: populate outside the range");
#if defined(__linux__)
        const size_t page = page_size(), lo = offset / page * page, hi = (offset + bytes + page - 1) / page * page;
        constexpr int populate_write = 23;  // MADV_POPULATE_WRITE, Linux 5.14
        if (hi > lo) madvise(data_ + lo, hi - lo, populate_write);
#endif
    }

    // Take back the memory of the whole pages inside `bytes` from `offset`, keeping the address space reserved; a page the range covers only in part keeps its memory.
    void decommit(size_t offset, size_t bytes) {
        if (offset > size_ || bytes > size_ - offset) throw std::logic_error("host pages: decommit outside the range");
        const size_t page = page_size(), lo = (offset + page - 1) / page * page, hi = (offset + bytes) / page * page;
        if (hi <= lo) return;
#if defined(_WIN32)
        VirtualFree(data_ + lo, hi - lo, MEM_DECOMMIT);
#else
        // A fresh mapping in place of madvise and mprotect, whose notices stop the queues of every device with the range registered until it is mapped again; an unmap takes the range off the device (docs/src/core-host_memory.md).
        if (mmap(data_ + lo, hi - lo, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED, -1, 0) != MAP_FAILED) return;
        // Refused where the process has no mapping left to split off: the access goes first, since a GPU driver faults the pages of a registered range in again as soon as they go, even after it was unregistered.
        mprotect(data_ + lo, hi - lo, PROT_NONE);
        madvise(data_ + lo, hi - lo, MADV_DONTNEED);
#endif
    }

    // `bytes` rounded up to whole pages; a size past the largest whole number of pages a size_t holds has no such rounding and is refused as a length no object can have, as a container refuses one past its max_size, rather than wrapped to 0.
    static size_t whole_pages(size_t bytes) {
        const size_t page = page_size();
        if (bytes > SIZE_MAX - (page - 1)) throw std::length_error("host pages: " + std::to_string(bytes) + " bytes cannot be rounded up to whole pages");
        return (bytes + page - 1) / page * page;
    }

private:
    void release() noexcept {
        if (!data_) return;
#if defined(_WIN32)
        VirtualFree(data_, 0, MEM_RELEASE);
#else
        munmap(data_, size_);
#endif
        data_ = nullptr;
    }

    uint8_t* data_ = nullptr;
    size_t size_ = 0;
};

} // namespace core
