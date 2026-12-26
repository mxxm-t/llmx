#pragma once
// A file read at given offsets into the caller's memory, by several threads at once, through the file cache or around it (docs/src/format-file_reader.md).
// The loader streams weights through it in large reads in file order, where a mapping would fault them in a page at a time.
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>

#include "core/host_memory.hpp"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/syscall.h>
#include <sys/uio.h>
#include <sys/vfs.h>
#endif
#endif

namespace format {

// Memory the system reads no file into directly, as a device's mapped memory, though a copy into it works.
struct MemoryRefused : std::runtime_error {
    using std::runtime_error::runtime_error;
};
// A file whose file system does not take direct reads.
struct DirectUnavailable : std::runtime_error {
    using std::runtime_error::runtime_error;
};

#if defined(__linux__)
// struct statx as the kernel lays it out (include/uapi/linux/stat.h), so the direct-I/O alignment is read whatever the C library's headers declare.
struct KernelStatx {
    uint32_t mask, blksize;
    uint64_t attributes;
    uint32_t nlink, uid, gid;
    uint16_t mode, spare0;
    uint64_t ino, size, blocks, attributes_mask;
    uint8_t times[4 * 16];
    uint32_t rdev_major, rdev_minor, dev_major, dev_minor;
    uint64_t mnt_id;
    uint32_t dio_mem_align, dio_offset_align;
    uint64_t spare[12];
};
static_assert(offsetof(KernelStatx, dio_mem_align) == 152 && sizeof(KernelStatx) == 256, "struct statx layout");
#endif

// The most bytes ZFS caches (c_max of its arcstats), or none where the system does not say.
inline std::optional<size_t> zfs_cache_bytes() {
    std::ifstream stats("/proc/spl/kstat/zfs/arcstats");
    for (std::string line; std::getline(stats, line);) {
        unsigned long long value = 0;
        if (std::sscanf(line.c_str(), "c_max %*u %llu", &value) == 1) return size_t(value);
    }
    return std::nullopt;
}

// Whether a load of `bytes` in large reads is quicker around the file cache from a file in blocks of `block`: ZFS spends more time on a record of a few KiB than the disk does, and less of it around its cache.
// A load that cache can hold goes through it, since the next one is then read from memory (docs/src/format-file_reader.md).
inline bool quicker_around(bool zfs, size_t block, size_t bytes, std::optional<size_t> cache) {
    return zfs && block && block <= 8192 && cache && bytes > *cache;
}

// Whether reads of `bytes` in all go around the file cache where they may: when they are more than the host's available memory, which would evict them before they are used, or used again.
inline bool reads_around(size_t bytes, std::optional<size_t> available) { return available && bytes > *available; }

// quicker_around for the file at `path`; a file the system says nothing about is read through the cache.
inline bool quicker_around(const std::string& path, size_t bytes) {
#if defined(__linux__)
    struct stat st {};
    struct statfs fs {};
    return stat(path.c_str(), &st) == 0 && statfs(path.c_str(), &fs) == 0 && quicker_around((uint32_t)fs.f_type == 0x2fc12fc1u, (size_t)st.st_blksize, bytes, zfs_cache_bytes());
#else
    (void)path, (void)bytes;
    return false;
#endif
}

#if defined(_WIN32)
// The unit direct I/O on an open file starts and ends on, at least a page; 0 where the file system does not report its sector sizes.
inline size_t direct_granule(HANDLE file) {
    FILE_STORAGE_INFO info{};
    if (!GetFileInformationByHandleEx(file, FileStorageInfo, &info, sizeof(info))) return 0;
    return std::max({core::page_size(), (size_t)info.LogicalBytesPerSector, (size_t)info.PhysicalBytesPerSectorForPerformance});
}
#elif defined(__linux__)
// The unit direct I/O on an open file starts and ends on, at least a page, from statx (Linux 6.1 on).
// 0 where statx gives none, since the file system's own rules are unknown then, or where memory must be aligned past a page.
inline size_t direct_granule(int file) {
    KernelStatx sx{};
    const long rc = syscall(SYS_statx, file, "", AT_EMPTY_PATH, 0x00002000u /* STATX_DIOALIGN */, &sx);
    if (rc != 0 || !(sx.mask & 0x00002000u) || !sx.dio_mem_align || !sx.dio_offset_align || sx.dio_mem_align > core::page_size()) return 0;
    return std::max(core::page_size(), (size_t)sx.dio_offset_align);
}
#endif

class FileReader {
public:
    // With `direct`, reads go around the file cache, start and end on granule() and land on a page; a file system that does not take them throws DirectUnavailable.
    explicit FileReader(const std::string& path, bool direct = false) : path_(path), direct_(direct) {
#if defined(_WIN32)
        const std::wstring wide = std::filesystem::u8path(path).wstring();
        const DWORD flags = FILE_FLAG_OVERLAPPED | (direct ? FILE_FLAG_NO_BUFFERING : FILE_FLAG_SEQUENTIAL_SCAN);
        file_ = CreateFileW(wide.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, flags, nullptr);
        if (file_ == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open file: " + path);
        LARGE_INTEGER size;
        if (!GetFileSizeEx(file_, &size)) { close(); throw std::runtime_error("cannot size file: " + path); }
        size_ = (uint64_t)size.QuadPart;
        granule_ = core::page_size();
        if (direct) {
            granule_ = direct_granule(file_);
            if (!granule_) {
                close();
                throw DirectUnavailable(path + " does not report its sector sizes");
            }
            // One aligned read proves the file takes unbuffered reads before anything depends on it; any failure closes the handle.
            try {
                core::HostPages probe(granule_);
                read_some(0, probe.data(), granule_);
            } catch (const std::exception&) {
                close();
                throw DirectUnavailable(path + " refused an unbuffered read");
            }
        }
#else
        int mode = O_RDONLY | O_CLOEXEC;
#if defined(__linux__)
        if (direct) mode |= O_DIRECT;
#else
        if (direct) throw DirectUnavailable(path + ": direct reads are not implemented on this system");
#endif
        fd_ = ::open(path.c_str(), mode);
        if (fd_ < 0) {
            if (direct && errno == EINVAL) throw DirectUnavailable(path + " is on a file system that does not take direct reads");
            throw std::runtime_error("cannot open file: " + path);
        }
        struct stat st {};
        if (fstat(fd_, &st) != 0) { close(); throw std::runtime_error("cannot size file: " + path); }
        size_ = (uint64_t)st.st_size;
        granule_ = std::max(core::page_size(), st.st_blksize > 0 ? (size_t)st.st_blksize : size_t(0));
#if defined(__linux__)
        if (direct) {
            granule_ = direct_granule(fd_);
            if (!granule_) {
                close();
                throw DirectUnavailable(path + " is on a file system that does not take direct reads");
            }
        }
#endif
#if defined(POSIX_FADV_SEQUENTIAL)
        if (!direct) posix_fadvise(fd_, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
#endif
    }
    ~FileReader() { close(); }
    FileReader(const FileReader&) = delete;
    FileReader& operator=(const FileReader&) = delete;

    const std::string& path() const { return path_; }
    uint64_t size() const { return size_; }
    bool direct() const { return direct_; }
    // The unit a read starts and ends on: for buffered reads the larger of the page and the file's block size, which is the recordsize on ZFS; for direct reads the alignment the file system requires, at least a page.
    size_t granule() const { return granule_; }

    // Waits, of 1, 2, 4 and so on to 512 ms, for resources a read of one granule still lacks before it fails.
    static constexpr int kResourceWaits = 10;
    // Direct reads in a row that end inside their first granule, before the end of the file, that a read takes before it gives what it has.
    static constexpr int kShortReads = 4;
    // Test hook: called before each system read with its offset and length; a nonzero return is taken as that read's system error and nothing is read.
    std::function<unsigned long(uint64_t offset, size_t bytes)> fault;
    // Test hook: the `gives` of every reader opened while it is set, for the readers a load opens itself.
    static inline std::function<size_t(uint64_t offset, uint8_t* dst, size_t bytes)> gives_next;
    // Test hook: the most bytes a system read of `bytes` at `offset` into `dst` gives, as one the system cut short; it may overwrite what it withholds, which the read has already written.
    std::function<size_t(uint64_t offset, uint8_t* dst, size_t bytes)> gives = gives_next;
    // The system reads of this process that gave fewer bytes than were asked and the file has there, for a check of what it read (tools/slot_check.hpp).
    static uint64_t cut_reads() { return cut_reads_.load(std::memory_order_relaxed); }

    // Read up to `bytes` from `offset` into `dst` and return how many were read, fewer only at the end of the file, or throw MemoryRefused where the system refuses the read into this memory.
    // A direct read must start and end on granule() and land on a page; one that does not is a caller's error, since some file systems would serve it through their cache instead of refusing it.
    size_t read(uint64_t offset, void* dst, size_t bytes) const {
        if (direct_ && (offset % granule_ || bytes % granule_ || (uintptr_t)dst % core::page_size()))
            throw std::logic_error("direct read of " + path_ + " not on its alignment");
        size_t done = 0;
        for (int stuck = 0; done < bytes;) {
            size_t n = read_some(offset + done, (uint8_t*)dst + done, bytes - done);
            if (gives) n = std::min(n, gives(offset + done, (uint8_t*)dst + done, bytes - done));
            if (n < bytes - done && n < size_t(1) << 30 && offset + done + n < size_) cut_reads_.fetch_add(1, std::memory_order_relaxed);
            if (!n) break;
            done += n;
            stuck = n < granule_ ? stuck + 1 : 0;
            if (!direct_ || done % granule_ == 0) continue;
            // A direct read can be cut short inside a granule before the end of the file too (docs/src/format-file_reader.md), so the next starts again on that granule; a file that lost its end since it was opened stops there.
            if (offset + done >= size_ || stuck == kShortReads) break;
            done = done / granule_ * granule_;
        }
        return done;
    }

    struct Part {
        uint8_t* to;
        size_t bytes;
    };
    // Reads from `offset` into `n` parts of memory one after another in one system call, each part on a direct read's alignment, and returns the bytes read.
    // Those are 0 where the system has no such call or refuses this one, so a caller that got too few reads the span through `read`, which says what is wrong.
    size_t read_parts(uint64_t offset, const Part* parts, size_t n) const {
#if defined(__linux__)
        struct iovec to[4];
        size_t bytes = 0;
        if (n > 4) throw std::logic_error("a read of more than 4 parts of " + path_);
        for (size_t i = 0; i < n; ++i) to[i] = {parts[i].to, parts[i].bytes}, bytes += parts[i].bytes;
        if (fault && fault(offset, bytes)) return 0;
        const ssize_t got = preadv(fd_, to, (int)n, (off_t)offset);
        if (got < 0) return 0;
        size_t done = gives ? 0 : (size_t)got;
        // The hook sees one span of memory at a time and ends the read in the first part it cuts.
        for (size_t i = 0, left = (size_t)got; gives && i < n; ++i) {
            const size_t in = std::min(left, parts[i].bytes), given = std::min(in, gives(offset + done, parts[i].to, parts[i].bytes));
            done += given, left -= in;
            if (given < parts[i].bytes) break;
        }
        if (done < bytes && offset + done < size_) cut_reads_.fetch_add(1, std::memory_order_relaxed);
        return done;
#else
        (void)offset, (void)parts, (void)n;
        return 0;
#endif
    }

private:
    // One call's worth, 0 at the end of the file.
    size_t read_some(uint64_t offset, uint8_t* dst, size_t bytes) const {
#if defined(_WIN32)
        DWORD want = (DWORD)std::min(bytes, size_t(1) << 30);
        for (int waits = 0;;) {
            DWORD got = 0;
            DWORD err = fault ? (DWORD)fault(offset, want) : ERROR_SUCCESS;
            if (err == ERROR_SUCCESS) err = system_read(offset, dst, want, got);
            if (err == ERROR_SUCCESS) return got;
            if (err == ERROR_HANDLE_EOF) return 0;
            if (err != ERROR_NO_SYSTEM_RESOURCES && err != ERROR_WORKING_SET_QUOTA) fail(offset, want, err);
            // The system could not lock the buffer for this length: retry shorter on the granule down to one, then wait a bounded time for the resources.
            if (want > granule_) want = (DWORD)std::max(granule_, want / 2 / granule_ * granule_);
            else if (waits < kResourceWaits) std::this_thread::sleep_for(std::chrono::milliseconds(1 << waits++));
            else fail(offset, want, err);
        }
#else
        // At most 1 GiB a call, which every direct granule divides: systems cap or refuse larger counts.
        const size_t want = std::min(bytes, size_t(1) << 30);
        for (;;) {
            const int injected = fault ? (int)fault(offset, want) : 0;
            if (injected) fail(offset, want, (unsigned long)injected);
            const ssize_t n = pread(fd_, dst, want, (off_t)offset);
            if (n >= 0) return (size_t)n;
            if (errno != EINTR) fail(offset, want, errno);
        }
#endif
    }

#if defined(_WIN32)
    // One ReadFile of `want` bytes, its error code returned; each call waits on its own event, since the handle's own signal is shared by every read in flight on it.
    DWORD system_read(uint64_t offset, uint8_t* dst, DWORD want, DWORD& got) const {
        OVERLAPPED ov{};
        ov.Offset = (DWORD)offset;
        ov.OffsetHigh = (DWORD)(offset >> 32);
        ov.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (!ov.hEvent) return GetLastError();
        BOOL ok = ReadFile(file_, dst, want, nullptr, &ov);
        DWORD err = ok ? ERROR_SUCCESS : GetLastError();
        if (ok || err == ERROR_IO_PENDING) {
            ok = GetOverlappedResult(file_, &ov, &got, TRUE);
            err = ok ? ERROR_SUCCESS : GetLastError();
        }
        CloseHandle(ov.hEvent);
        return err;
    }
#endif

    // A read the system refused, with its error code: GetLastError's on Windows, errno elsewhere.
    [[noreturn]] void fail(uint64_t offset, size_t bytes, unsigned long code) const {
        const std::string what = "cannot read file: " + path_ + ": " + std::to_string(bytes) + " bytes at offset " + std::to_string(offset) + ": " + std::system_category().message((int)code) + " (error " + std::to_string(code) + ")";
#if defined(_WIN32)
        const bool memory = code == ERROR_NOACCESS;
#else
        const bool memory = code == EFAULT;
#endif
        if (direct_ && memory) throw MemoryRefused(what);
        throw std::runtime_error(what);
    }

    void close() {
#if defined(_WIN32)
        if (file_ != INVALID_HANDLE_VALUE) CloseHandle(file_);
        file_ = INVALID_HANDLE_VALUE;
#else
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1;
#endif
    }

    static inline std::atomic<uint64_t> cut_reads_{0};
    std::string path_;
    bool direct_ = false;
    uint64_t size_ = 0;
    size_t granule_ = 0;
#if defined(_WIN32)
    HANDLE file_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif
};

// `bytes` at `offset` read into `dst` through `window`, `capacity` bytes on a page holding at least a granule, a chunk the window holds at a time, so a direct reader reads any span; a failure's text starts with `what`.
inline void read_aligned(const FileReader& reader, uint64_t offset, uint8_t* dst, size_t bytes, uint8_t* window, size_t capacity, const char* what) {
    const size_t g = reader.granule();
    size_t done = 0;
    while (done < bytes) {
        const uint64_t at = offset + done;
        const uint64_t aligned = at / g * g;
        const size_t lead = size_t(at - aligned);
        const size_t room = capacity > lead ? capacity - lead : 0;
        const size_t take = std::min(bytes - done, room);
        if (!take) throw std::logic_error(std::string(what) + ": I/O window cannot hold one aligned chunk");
        const size_t request = (lead + take + g - 1) / g * g;
        const size_t got = reader.read(aligned, window, request);
        if (got < lead || got - lead < take) throw std::runtime_error(std::string(what) + ": short file read");
        std::memcpy(dst + done, window + lead, take);
        done += take;
    }
}

} // namespace format
