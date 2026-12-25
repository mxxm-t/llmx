# `src/core/host_memory.hpp` - the host memory a process can still take, the page size and owned pages

`core::host_memory_available()` returns the bytes of memory this process can still take without swapping or passing a memory limit, read now: the fewer of the host's available memory and the room the process's memory limits leave, each only when it could be read, and nothing (`std::nullopt`) when neither could (`host_memory_available(host, room)` combines the two).
A container run with `--memory 8g` on a host with 26 GiB available is given what is left of its 8 GiB; outside a limit it is the host's figure.

`core::host_reserve(free)` is the host memory a fit leaves free of the `free` bytes it read, a twentieth, for page tables, allocator overhead, kernel workspaces and host memory taken after the fit: the CPU backend's `memory_kept`, the host share an automatic lookup table leaves (`host_kept`, twice it) and the reserve a model's host pool keeps (`Model::host_admits`).

- The host's available memory, `system_memory_available()`: `GlobalMemoryStatusEx`'s available physical memory on Windows, `MemAvailable` from `/proc/meminfo` on Linux (free memory plus page cache the kernel can reclaim), falling back to available pages from `sysconf`, and on macOS the pages `host_statistics64` counts as free, as the file cache's and as purgeable, less the ones read ahead of use (`speculative_count`), which it counts as free and in the file cache.
  macOS answers a program a few fresh counts a second and repeats the last one beyond them, so a figure there can be up to a second old.
  Without a figure nothing cuts a cache to the host's memory: a `chat` on a model with a context of 2^30 tokens held all of it and wrote its position tables, 32 GiB, for as long as it was let run.
- The room the memory limits leave, `memory_limit_room()`: the cgroup memory limits on Linux (`cgroup_memory_room`) and the job object's memory limits on Windows (`job_memory_room`), below; nothing without a limit or when it cannot be read.

The CPU backend reports it as `memory_available()`, which a placement over several devices is fitted against (`docs/MULTI-DEVICE.md`); `infer::place_model` passes it to the fit as the host's free memory, and `infer::load_model` leaves a payload larger than it unread rather than reading its pages twice, reads around the file cache in `auto` when the bytes it streams are more than it, and refuses a direct load whose host reads more weights in place than it ([load](inference-load.md)). Weights on the host read the mapped file in place, so they are not what this bounds, except in a direct load, where they are the loader's own copy; caches, activations and anything else a loader materializes are. The figure is a moment's reading on a machine with other work, not a reservation.

## The cgroup memory limits (Linux)

`cgroup_memory_room(proc_self_cgroup, mountinfo, read)` reads the limits in the process's own cgroup and in each above it up to its mount's point, which [cgroup](core-cgroup.md) finds from the text of `/proc/self/cgroup` and `/proc/self/mountinfo`, through `read`, which gives a file's text or nothing; `cgroup_memory_room()` passes the real files and reader, and returns nothing off Linux.
Each cgroup's room is its limit less its working set, 0 when the working set is past the limit, and the fewest over every cgroup read wins, since a limit on a parent holds every cgroup under it.
The working set is the usage less the clean pages on the file LRUs the cgroup's own `memory.stat` gives, its active and inactive file pages less its dirty and writeback ones, 0 when those are more than the usage.
A cgroup's usage counts the page cache charged to it, and the kernel deactivates and reclaims its clean file pages, active ones included, before it would kill the process, so they are available in the sense `MemAvailable` counts the host's reclaimable cache available: a model file read once or several times in a container leaves the next load, or the loader's copy decision, what the limit leaves beside the process's own memory, where the limit less the usage would leave almost nothing.

- cgroup v2 (`cgroup_v2_memory_room`): `memory.max` less the working set (`memory.current` less `active_file` and `inactive_file`, plus `file_dirty` and `file_writeback`), where "max" is no limit;
- cgroup v1 (`cgroup_v1_memory_room`), in the hierarchy mounted with the `memory` controller: `memory.limit_in_bytes` less the working set (`memory.usage_in_bytes` less `total_active_file` and `total_inactive_file`, plus `total_dirty` and `total_writeback`, which count the cgroups under it as the usage does), where a limit of 2^62 bytes or more is no limit, since v1 writes none as the largest signed 64-bit value rounded down to a page (9223372036854771712 with 4 KiB pages).

A key `memory.stat` lacks or gives as anything but one decimal number counts 0, so a missing `memory.stat` leaves the usage whole, the limit less the usage; shmem, which `file` counts but the anon LRUs hold, stays in the working set.
A limit or usage that is not one decimal number, a limit without its usage and a cgroup whose files are missing are passed over, so a limit that cannot be read changes nothing, and with none read the host's figure stands.
Active file pages count as room: in a 4 GiB container a 2.5 GB model mapped and read three times left 3133435904 active and no inactive file bytes, which the room once counted as used (about 1 GiB left), and the kernel then gave 3.3 GB of anonymous memory without a kill, leaving 49152 active file bytes. `memory.high`, which throttles rather than kills, and swap limits are not read.

## The job object's memory limits (Windows)

`job_memory_room()` asks `QueryInformationJobObject` for the extended limits of the process's own job; a job it is nested in is not read.
With the process memory limit flag (`job_limit_process_memory`, `JOB_OBJECT_LIMIT_PROCESS_MEMORY`) the room is the process memory limit less the process's commit charge (`GetProcessMemoryInfo`'s `PagefileUsage`); with the job memory limit flag (`job_limit_job_memory`, `JOB_OBJECT_LIMIT_JOB_MEMORY`) it is the job memory limit less the job's committed memory (`JobObjectLimitViolationInformation`'s `JobMemory`); with both, the fewer.
Both limits bound committed memory, not physical memory, so beside the host's available physical memory the fewer of the two is what a process can take; a limit whose commit cannot be read is passed over.
`job_memory_room(limit_flags, process_limit, process_commit, job_limit, job_commit)` reads the fields, 0 past a limit and nothing without either flag.

`tests/host_memory.cpp` (CTest `host-memory`) holds the file texts, the walk over a file system held in a map, the job's fields and the combination, and prints what this process can take, the host's figure and its limits' room.

## The commit room (Windows)

`commit_room()` is `GlobalMemoryStatusEx`'s `ullAvailPageFile`, the commit limit less the commit charge, on Windows, and nothing elsewhere, where memory is overcommitted.
It is read apart from `host_memory_available()` because on Windows a GPU driver charges a device's memory to the system commit without taking physical memory: on one R9700 a HIP load of 20.02 GiB of device memory raised the commit charge by 20.8 GiB and a Vulkan load of the same model by 21.6 GiB, with the available physical memory unchanged (docs/R9700.md, 4. Platform notes).
A system-managed page file can raise the limit later, so the room is the least the system will commit.
A load that needs more makes Windows grow the page file while the devices are filled, and a HIP program can then fail with `hipErrorLaunchFailure`, on one full R9700 as on two (issue 2956, docs/STATUS.md).
`device_commit(bytes)` is what device memory takes of the room: the bytes and a twentieth, since the driver charges 3 to 4% past the allocations (31.9 GiB for 30.95 on one R9700 under HIP).
`CommitHold` holds commit on the host and gives it back in parts. `take_commit` asks for all of it at once, for which Windows grows its page file by 20 GiB in 81 to 87 ms (medians, 120 runs), where pieces of 1 GiB took 1.07 to 1.43 s for 18 GiB (3 runs, both measured on the R9700 PC without GPU work).
A refused ask is halved past what is left, down to 1 GiB, and other programs keep a twentieth of the room; `commit_hold()` is the process's one.
A larger ask lets go of the smaller hold first, since one ask is one range. That is safe because it comes before a build, when no device allocation of the load is under way: if another program takes the commit in between, or Windows takes the page file back, the ask grows it again or is refused and leaves the twentieth.
The fit asks it for what a load lacks (`commit_for`), so Windows grows its page file while only that call waits; each device allocation then gives back its own bytes just before the driver takes them, since Windows shrinks the page file again once commit is returned.
Windows may grow the page file for a split that is then not taken, as where a later place for a lookup table is refused or devices with all their memory free give another split; `keep_device_commit` cuts the hold to the chosen split, and the grown page file stays until Windows shrinks it.
A buffer the backend makes gives its bytes back so (`GpuBuffer`, `VulkanBuffer`). The areas of a tensor group's sums, the memory probe and a copy ring's counter come from the driver directly and give nothing back: a group's area for passes of 2048 rows of 4096 is about 200 MiB a card (calculated), which the twentieth held past the share covers.

`commit_usable(room)` is what a load may take of it: the room less `host_reserve`, the twentieth a fit leaves of any host figure.

## Mappings

`mappings_allowed()` is Linux's `vm.max_map_count`, the mappings a process may have, read from `/proc/sys/vm/max_map_count`; `SIZE_MAX` elsewhere or where it cannot be read.
Past it every `mmap`, and an `mprotect` that splits a mapping, fails for the whole process, so an owner of many mappings takes a part of them (`ExpertTier::kFrameMappings`, docs/src/backends-expert_tier.md).

## The page size and owned pages

`core::page_size()` is the size of a page of memory (`GetSystemInfo`'s `dwPageSize` on Windows, `sysconf(_SC_PAGESIZE)` elsewhere), read once; it throws when the operating system gives no positive size, since every use steps or multiplies by it. `format::MappedFile::drop` releases whole pages of it, and `gguf::warm` touches tensor bytes at page-sized intervals, which need not touch the last page of an unaligned tensor.

`core::HostPages(bytes)` is page-aligned memory the process owns, rounded up to whole pages (`VirtualAlloc` on Windows, an anonymous private `mmap` elsewhere) and given back when it goes; it moves and does not copy, and an allocation the operating system refuses throws. A size past the largest whole number of pages a `size_t` holds cannot be rounded up, and it and `reserved` refuse it with a `std::length_error` naming the size rather than wrap it to an empty object. The loader's read ring is up to four of them, fewer when a load has fewer pieces to read (`infer::detail::stream`), since a read aligned to the page, and to the file system's block beyond it, is what a file system serves whole and what a read around the file cache needs.

`HostPages::populate(offset, bytes)` faults in the whole pages covering a range ahead of a direct read into them, which would otherwise fault them one at a time (`madvise(MADV_POPULATE_WRITE)` on Linux, whose result is ignored, since a kernel without it leaves the read to fault the pages itself; a no-op elsewhere); a range outside the pages is a `std::logic_error`. A host lookup table populates each chunk just before its read (`docs/src/model-weight_rows.md`).

`HostPages::reserved(bytes)` is address space with no memory behind it (`VirtualAlloc(MEM_RESERVE)`, or an anonymous `PROT_NONE` mapping with `MAP_NORESERVE`); `commit(offset, bytes)` gives memory to the whole pages covering a range of it (`MEM_COMMIT`, or `mprotect` to read and write), harmlessly again over pages already committed, and `decommit(offset, bytes)` takes the memory of the whole pages inside a range back, keeping the address space (`MEM_DECOMMIT`, or a fresh `PROT_NONE` mapping over the range by one `mmap(MAP_FIXED)`). A range outside the reservation is a `std::logic_error`.
On an MI50 `madvise` and `mprotect` over 32 registered frames of 2.6 MB stopped the process's queues for 87 to 90 ms and again for 44 to 55 ms as the frames were filled anew; the fresh mapping stops them for 11 to 12 ms and not again, since the kernel takes an unmapped range off the device in place of stopping every queue (measured on renderD137, 2026-12-22).
The mapping does not wait for a device, so a caller gives back only memory no device still reads.
Where the system refuses the mapping, `mprotect` takes the access and then `madvise(MADV_DONTNEED)` the memory.
The access goes first, since a GPU driver writes to host memory registered with it on its own: with the calls the other way round, amdgpu faulted 58 to 96% of a frame's memory in again before its access was gone, also after `hipHostUnregister`, and nothing took it back (measured on an MI50, Linux 6.17).
With the access gone first none stayed, and a frame of 18 MB took 2 to 6 ms to give back instead of 9 to 13.
A direct load lays a copy of each file out this way for the weights the CPU reads in place, committing only the ranges it reads into and giving back after the reads the pages that hold none of those weights, so each weight keeps the address offset within its page that a mapping would give it.
`core::ask_large_pages(p, bytes)` asks for large pages behind the whole blocks of them inside a range nothing has touched yet (`madvise(MADV_HUGEPAGE)` on Linux, 2 MiB on x86), and gives false where the system refuses or has no such call, as Windows and macOS.
A request binds nothing: the kernel gives a block a large page when it is first touched, where its setting allows it and it finds free memory in one piece, and small pages else, and a block the range covers only in part always takes small ones, so no memory is added.
`core::large_page_bytes(p, bytes)` tells what came of it, the large pages of the mappings that start inside a range from `/proc/self/smaps`; the kernel walks all the process's mappings for it, so only an exit line asks.
`tests/file_reader.cpp` (CTest `file-reader`) checks the large pages read from a mapping text, owned pages and their moves, and a reservation's rounding, a size past the largest whole number of pages a `size_t` holds refused by name by both and the largest that rounds refused by the operating system, commits that start and end inside a page and repeat, commits outside it refused, a decommit that keeps the pages it covers only in part, and on Linux, while the kernel writes to the range, one that leaves no memory by the range's `Rss` and `Swap` and a range taken again at once that keeps what is put there.
