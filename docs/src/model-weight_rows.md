# `src/model/weight_rows.hpp` - bounded immutable weight rows

`infer::WeightRows` reads selected rows from a table's file without mapping or reading the entire
table. It retains its parts (`WeightRows::Part`), each a shared `format::FileReader` and a checked file span of whole rows, in row order: one for a table stored whole, one for each shard of a table a directory stores in parts (`hf::join`).
A read is split at the parts' boundaries (`read_span`), each piece read from its own part.
Row size comes from the existing quantization storage description; reads
preserve the stored bytes without dequantizing them.

`Scratch` reserves raw row storage, sorting indices and a request remap before a read; `Scratch::host_bytes` is what one of so many rows takes on the host, which the fit prices a pass's lookups by.
A file source owns its readers, one set a table: `kReadThreads - 1` threads, started at its first read, and for direct reads an aligned window of a granule for each of the `kReadThreads` readers. A table reads for one scratch at a time.
`host_bytes` is the table's own host bytes, its store or its whole table and those windows, `kReadThreads` granules for a direct source and none otherwise, which the fit counts once for the table (`LookupMemory::io_bytes`). A scratch's capacity limits the number of requested
rows, including duplicates. Physical page allocations round up to whole pages.
Concurrent reads use separate scratch objects. Scratch is compatible only with
the same row layout.

`hold` gives the table a store of its hot rows within a number of host bytes, before its first read, or none for 0 (docs/CACHE-PLAN.md, section 9); placement gives it its share (`hold_rows` in [place](model-place.md)).
The store packs its rows a slot each in an arena of host pages committed as slots fill, finds them through an open-addressing index of {row id, slot} at load 3/4, which grows with the arena, the old and the new one side by side while the entries go over, with linear probing and backward-shift deletion, and gives up a slot by CLOCK, one reference byte a slot; `store_taken` is what of `store_bytes` it has taken so far, its index and the rows written, not the pages given ahead of them, and `store_step` the most it takes at once from there, the next slots' pages and the index's next, wider copy.
`store_bytes_for` is what a store of so many slots takes in all, each part in whole pages, `store_slots_within` the most slots a size holds, and `store_bytes` the table's store.
`hold_all` holds the whole table in place of a store, before its first read (`--lookup-storage host`), and a later `hold` sets a store in its place, so a table shared by several placements holds what the last one chose; the fit gives up stores with `hold(0)` only where one is held.
`read_all` reads it into ordinary host pages (`core::HostPages`) on threads of its own, `kWholeChunk` bytes rounded up to the granule a reader at a time, through the reader the loader passes for each part, holding the readers' mutex only to check and to publish; the loader starts it once the device weights' stream has chosen its read mode, reads it direct when the stream reads around the file cache, and waits for it as the load ends (`docs/src/inference-load.md`).
A direct reader reads straight into the table's pages, each part into a region whose first page carries the part's offset within the granule, so no window is needed, and the parts after the first then move down to follow the one before (a table of one part moves nothing); each chunk's pages are populated (`HostPages::populate`) just before its read, which a microbenchmark of the 21.76 GB Qwen4 table on four CPUs measured at 15.1 and 8.6 s against 22.1 and 16.8 s for a direct read faulting its pages itself. Populating before a buffered read, or the whole buffer at once, was slower.
A whole table counts its bytes and two granules of alignment slack; it has no windows.
From then on every row is copied from memory and none read from the file, and a `start` before it throws.
A `start` whose distinct rows come to at most `kInlineBytes` (64 KiB), a decode step's few rows, copies them on the calling thread with no task and no readers, which on a loaded host cost more than the copy; a larger read, a prompt chunk's, is dealt to the readers as a file table's is.
The memory is never registered with a device: a host table registered with the devices let the kernel's page moves stop them (docs/STATUS-2026-12.md, Lookup tables in host memory).

A read is `start` then `finish`, which a stage calls apart, across the layers before the one that uses the rows.
`start` validates the request before changing output, sorts and deduplicates row IDs with packed 64-bit `(row_id, pos)` keys, and reads contiguous runs together.
When a hot-row store is held, no background prefetch is active, and the unique rows fit in `kInlineBytes`, `start` checks the store inline on the calling thread and returns immediately on a full hit without waking a worker or touching `io_m`.
Otherwise it queues the read on a persistent per-table foreground worker thread, avoiding per-read thread creation.
Lock order is strictly `io_m` then `store_m`: the foreground read and each background prefetch batch both publish newly read rows into the store under `store_m` before releasing `io_m`, so a foreground read arriving behind an active prefetch sees every prefetched row without re-reading it.
A separate short `wait_m` mutex guards `io_cv` notifications (never held across file I/O) so `prefetch(ids, count)` and `cancel_prefetch()` never block callers behind active foreground reads.
Advisory background `prefetch(ids, count)` warms the hot-row store on a single-slot worker in `kPrefetchBatch`-span batches, yielding between batches whenever a foreground `start` is active (`Model::prefetch_lookups` invokes it one prompt slice ahead from admission and pass formation, `Model::prefetch_draft_seeds` invokes it in `Model::draft_begin` for the known seed tokens so file-backed reads overlap with the drafter chain, and `cancel_lookup_prefetch` cancels it on request cancellation or prompt stop).
`finish` waits for the read and returns the rows, rethrowing its failure; a `start` over a read never finished waits for that read and drops it, and a `Scratch` destroyed with a read in flight waits for it. Its result holds unique rows in
ascending ID order and a remap restoring the original request order and
duplicates. Buffered reads land in the row storage directly. Direct reads align their file ranges and use their reader's aligned
window, in chunks of a granule, including when a tensor starts inside a granule or a row exceeds the
window. A rounded read beyond EOF succeeds only if every requested byte exists.

The returned pointers borrow scratch and remain valid only until its next start,
move or destruction. An I/O failure throws without returning a result; it may
have overwritten scratch, so an earlier result must not be consumed after a
failed read. Invalid IDs, incompatible scratch and capacity refusals occur
before row output is touched. An empty request returns an empty result.

The `weight-rows` CTest fixture checks raw Q8_0 rows of width 160, request order,
duplicates, shape and extent refusals, unaligned spans, rows larger than the
read window, concurrent reads, and direct I/O where the filesystem supports it.
It checks a read started ahead against the file's rows, `finish` without a start refused, a start that fails after its checks leaving `finish` refusing, a start over an abandoned read, a scratch dropped with its read in flight, and a table of 600 rows read at every third row and some twice, more runs than readers.
On POSIX it truncates an open source and requires a short-read failure, at `finish` for a read started ahead.
The store's checks: its real bytes and the slots a size holds; a held table's rows; and on POSIX, rewriting the file between reads, a held row read from memory, the store kept to its slots with a read's own rows kept and older ones given up by CLOCK, every row read from the file once it holds none, and nothing published by a read that failed.
A table of three parts, two in one file with bytes between them and one in another, buffered and direct, read across the parts' boundaries from the files and whole by `read_all`, and a table whose parts miss rows refused.
A whole table's checks, buffered and direct: its bytes counted once, a read before `read_all` refused, `hold(0)` replacing it, its rows over three chunks from an unaligned offset, reads at the most rows within `kInlineBytes` and one more, and on POSIX its rows from memory after the file is rewritten.

## Runtime integration

An explicit `TensorView::row_source` connects this reader to model execution.
The layer declares a mixer gather role and requested rows per token in
`LayerPlan::lookup`; its architecture fills IDs through `lookup_ids`. The
runtime validates the original tensor/source geometry, skips full-table
adoption, and fits bounded packed backend storage, reader scratch and remap
arrays. An external row source requires an unsharded gather role; a tensor
group shares the host read and replicates the requested packed rows.

The runtime's `start_lookup` and `finish_lookup`, used by single-device and tensor-group stages,
start the read once on the group's first member as the pass is formed (`start_lookups`), check its ids as the stage begins and finish it before the layer, upload the unique packed rows
to each member, and supply shared remapped IDs through `PreparedLookup`. Existing
backend embedding decodes those rows in request order. Backend writes consume
the host bytes before returning, and backend storage follows the execution
context's ticket lifetime. File-backed GPU stages use the server's recorder
outside its scheduler lock; the read runs on the table's readers while that thread records the layers before it.

A source retains its reader; Scratch never owns the source. The
ordinary GGUF loader constructs bounded sources from declared tensor spans, or a joined table's parts' spans, buffered readers in `auto` and `mapped` and direct ones in `direct`, and
applies the placement residency policy. Its store is the table's only cross-pass row cache; it shares no misses between concurrent reads and reads no further ahead than its own stage. Addressing stays in the architecture and
decoding in the backend; immutable table rows use no conversation-cache policy, only the share of the host budget placement gives them.
