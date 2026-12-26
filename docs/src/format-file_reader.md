# `src/format/file_reader.hpp` - a file read at given offsets

`format::FileReader(path, direct = false)` opens a file for reading at offsets into the caller's memory, by several threads at once, through the file cache or, with `direct`, around it; the loader streams through it, in large reads in file order, every weight a copying backend takes in `auto` and `direct` and, in `direct`, a host's own ([load](inference-load.md)), where a mapping would fault them in a page at a time inside the upload's copy.

- `read(offset, dst, bytes)` reads up to `bytes` from `offset` and returns how many it read, fewer only at the end of the file; a read at or past the end returns 0. A read the system refuses throws `std::runtime_error` naming the file, the length and offset of the call, and the system's text and code (`GetLastError` on Windows, `errno` elsewhere).
- `fault` is a test hook: when set, it is called before each system read with its offset and length, and a nonzero return is taken as that read's system error, with nothing read.
- `size()` is the file's size when it was opened, and `path()` its UTF-8 path.
- `granule()` is the unit a read starts and ends on: for buffered reads the larger of the page (`core::page_size`) and the file's block size (`st_blksize`), which on ZFS is the dataset's recordsize, and the page on Windows; for direct reads the alignment the file system requires, at least a page.
- `direct()` says which it reads. A direct read must start and end on `granule()` and land on a page; one that does not throws `std::logic_error`, since ZFS 2.4 serves a misaligned direct request through its cache rather than refusing it. A read rounded up past the end comes back short by what the file lacks.
- `DirectUnavailable`, a `std::runtime_error`, is what opening for direct reads throws where the file system does not take them.

On Linux and macOS it opens the file `O_RDONLY | O_CLOEXEC`, advises sequential access where `posix_fadvise` exists unless the reads go around the cache the advice is for, and reads with `pread` in a loop that retries on `EINTR`, so reads at different offsets share the descriptor safely. One call reads at most 1 GiB, a multiple of every granule, since Linux cuts a larger request short at a length a direct read cannot take and macOS refuses one over 2 GiB.
`read_parts` reads one span into several parts of memory in one `preadv` on Linux, and gives 0 elsewhere or where the system refuses it, so its caller falls back on `read` for the whole span.
A direct read can also come back short in the middle of the file: on a ZFS pool one of 3145728 bytes gave 2098464 (2026-12-22, measured with preadv from a script), so `read` starts again on the granule the short one ended in, and gives what it has only at the end of the file or after `kShortReads` reads in a row that end inside their first granule.
`cut_reads` counts such reads, buffered ones too, over the whole process: a compare a system read and an atomic add for one cut short.
On Windows it opens the file from its UTF-8 path with `CreateFileW` (`FILE_SHARE_READ`, `FILE_FLAG_SEQUENTIAL_SCAN | FILE_FLAG_OVERLAPPED`) and reads with `ReadFile` on an `OVERLAPPED` at the offset, each call with its own event, since the handle's own signal is shared by every read in flight on it; `GetOverlappedResult` waits for it, and `ERROR_HANDLE_EOF` is the end of the file. One call reads at most 1 GiB, and `read` loops.
A read refused for lack of system resources (`ERROR_NO_SYSTEM_RESOURCES` 1450, `ERROR_WORKING_SET_QUOTA` 1453), which Windows returns when it cannot lock the buffer's pages for the transfer while the system is at its commit limit, is tried again at the same offset at half the length, rounded down to the granule, down to one granule; a read of one granule still refused waits 1, 2, 4 and so on to 512 ms between `kResourceWaits` (10) more tries, about a second in all, and then fails naming the code. Every other error fails at once.

`direct_granule(file)` gives the unit direct I/O on an open file takes, 0 where the file system gives none; `FileReader` and `FileWriter` both ask it.
Direct reads on Linux open the file `O_DIRECT` and read the alignment from `statx(STATX_DIOALIGN)`, called by raw syscall with the kernel's struct layout (`KernelStatx`) whatever the C library declares; a kernel without it (before 6.1), a file system that reports no alignment (ZFS with `direct=disabled`) or one that refuses `O_DIRECT`, and a memory alignment above a page, are refused. The granule is the larger of the page and the offset alignment, the recordsize on ZFS.
On Windows direct reads open the file `FILE_FLAG_NO_BUFFERING`, take the granule from the larger of the page and the logical and physical sector sizes `GetFileInformationByHandleEx(FileStorageInfo)` reports, and make one aligned probe read at open, whose failure refuses them. Other systems refuse direct reads.

`reads_around(bytes, available)` says whether reads of `bytes` in all go around the file cache where they may, which they do when they are more than the host's available memory, since they would be evicted before they were used, or used again; with no figure for the memory they do not. The loader's `auto` and a model's read queue ([read_queue](format-read_queue.md)) go by it.

`quicker_around(path, bytes)` says whether a load of `bytes` in large reads is quicker around the file cache, which the loader's `auto` goes by: on Linux a file on ZFS in records of 8 KiB or less, where the load is more than the most ZFS caches (`zfs_cache_bytes`, `c_max` of `/proc/spl/kstat/zfs/arcstats`), and nothing elsewhere.
A load the cache can hold stays in it, because such a file read again comes from memory about twice as fast as around the cache (the table's first row); one it cannot hold pushes its own start out and is never read again from memory.
The other file systems (ext4, XFS, Btrfs, NTFS, APFS) and ZFS at 16 KiB records or more keep their way.
Measured 2026-12-13, 8 MiB reads on 16 threads into fresh host memory, medians in GiB/s, the host at a load of 27 to 60 on 16 threads:

| Storage, ZFS on Linux | Through the cache, cold | Through the cache, again | Around it |
|---|---|---|---|
| 4 KiB records, six SATA SSDs | 0.35 | 0.80 | 0.44 (32 threads 0.57) |
| 16 KiB records, the same pool | 1.0 | 2.0 | 1.0 |
| 128 KiB records, an NVMe drive | 1.8 | 4.5 | 1.7 |
| 1 MiB records, six SATA SSDs | 2.0 | 4.5 | 1.5 |

A read of 4 KiB records costs 5 to 9 s of kernel time a GiB whichever way it goes, where one of 1 MiB records costs 1 s, so the record size and not the disk sets its speed.
On Windows 11 with an NVMe drive a 19.7 GiB model's reads take 2.9 s either way cold and 1.6 s from the cache, so the cache stays the default there.

`read_aligned(reader, offset, dst, bytes, window, capacity, what)` reads any span through an aligned window a page holds, a chunk the window takes at a time, so a direct reader reads a span off its granule; `WeightRows` reads a direct table's rows through it and the loader a source role's bytes (docs/src/inference-load.md).

Buffered reads go through the operating system's file cache, so a model read once is served from it again while the host has room; `tests/file_reader.cpp` (CTest `file-reader`) checks the reads on a file of several granules, the short read at the end, empty and tiny files, and concurrent readers; where the file system takes direct reads, aligned ranges, a read rounded up past the end short by what the file lacks, and misaligned requests refused, and where it does not, a refusal naming the file.
