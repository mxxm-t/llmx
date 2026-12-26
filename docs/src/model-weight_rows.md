# `src/model/weight_rows.hpp` - bounded immutable weight rows

`infer::WeightRows` reads selected rows from a table's file without mapping or reading the entire
table. It retains its parts (`WeightRows::Part`), each a shared `format::FileReader` and a checked file span of whole rows, in row order: one for a table stored whole, one for each shard of a table a directory stores in parts (`hf::join`).
A read is split at the parts' boundaries (`read_span`), each piece read from its own part.
Row size comes from the existing quantization storage description; reads
preserve the stored bytes without dequantizing them.

`Scratch` reserves raw row storage, sorting indices and a request remap before a read; `Scratch::host_bytes` is what one of so many rows takes on the host, which the fit prices a pass's lookups by.
The tables of one model read on one set of threads (`WeightRows::Threads`, which the loader makes and hands to each table; a table given none has its own), started at the first read, beside each table's own readers, one for long reads and one for short ones.
A read of more than `kShortRows` rows takes its turn as `start` is called and the threads serve the earliest turn first ([job_threads](core-job_threads.md)). A pass starts its layers' reads in layer order, so the rows the first lookup layer waits for get every read the depth below allows, a later layer's reads take what they leave, and a background `prefetch` begins a batch only while no table has a `start` under way; the batch, at most `kPrefetchBatch` spans, then goes first, as it holds its table's `io_m`.
A read of `kShortRows` rows or fewer goes first as well, so a reply's rows do not wait for a long prompt's, on another table or on the same one, whose short reads have a reader thread of their own; it may take all `kReadThreads` threads, of which long reads hold only as many as their depth (`Threads::Long`).
A read is dealt in up to `kReadParts` parts, neighbours in the file together, and a long one asks after every read whether to let its thread go (`JobThreads::asked`), so an earlier turn that arrives late, or a demand read, waits for at most the one read each thread has under way.
How many reads are kept under way is measured in each long read (`ReadDepth`), since it follows the disk and the CPUs: `kEach` reads a thread, `kSample` at least, at each depth give what a read takes there, and the depth divided by that is the rate. The first long read starts with one read under way; a later one starts at the calm depth below and goes on at half of what the disk served at once before. From there it doubles, up to `kMostReadThreads`, for as long as that makes the rows come at least a tenth faster.
The first doubling that does not is taken back and tried again after `kRest` times as many reads, so one disturbance does not leave a read shallow. The time of the reads is what counts, not the time between two of them, so a pause changes nothing.
The rate times what a read takes at the first depth, about as long as one alone, is the number of reads the disk serves at once (Little's law), however many wait behind them.
While a decode step waits for an expert from the disk (`format::ReadQueue::demanded`, which `Model` hands to the tables with `give_way`), the long reads of every table keep together to an eighth of that number (`ReadDepth::calm`), about that share of the disk, so another request's prompt does not lengthen a reply's token by much more. Reads held so are not measured.
The rows of a pass that holds a reply's row (`Pass::replies`) do not give way: that reply waits for them as it does for the experts, which may be its own pass's. A prompt's own waits for experts hold no rows back either, since the same prompt needs the rows too.
A disk that serves more reads at once, such as NVMe, is read deeper, while one at its limit, or a host whose CPUs are, keeps a short queue in front of a reply's rows. A table reads for one long scratch at a time, and beside it for one short one.
A thread that reads directly keeps an aligned window of a granule for as long as it lives.
`host_bytes` is the table's own host bytes, its store or its whole table, which the fit counts once for the table (`LookupMemory::io_bytes`); `shared_bytes` is the read windows of its set of threads, the shared ones and each table's own three at the largest granule of the set's tables, since any of them may take any table's reads, which it counts for the first table of each set. A scratch's capacity limits the number of requested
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
Lock order is strictly `io_m` then `store_m`: a long read and each background prefetch batch publish newly read rows into the store under `store_m` before releasing `io_m`, so a long read arriving behind an active prefetch sees every prefetched row without re-reading it. A short read takes only `store_m`: it does not wait for a long read of its table, and may read again a row that a prefetch batch under way is reading.
A `prefetch` supersedes the one before it, except one that has not ended and reads all the rows asked for, which goes on alone: a prompt that starts before the read its load asked for has ended (`docs/src/inference-load.md`) keeps the rest of that read as its slices ask for their own rows.
A separate short `wait_m` mutex guards `io_cv` notifications (never held across file I/O) so `prefetch(ids, count)` and `cancel_prefetch()` never block callers behind active foreground reads.
Advisory background `prefetch(ids, count)` warms the hot-row store on a single-slot worker in `kPrefetchBatch`-span batches, yielding between batches whenever a foreground `start` is active (`Model::prefetch_lookups` invokes it one prompt slice ahead from admission and pass formation, and for a command's whole prompt as its model loads, up to the rows one prefetch reads (`prefetch_most`: half the store's slots, without bound where the store has room for the whole table and gives no row up), `Model::prefetch_draft_seeds` invokes it in `Model::draft_begin` for the known seed tokens so file-backed reads overlap with the drafter chain, and `cancel_lookup_prefetch` cancels it on request cancellation or prompt stop).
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
It checks a read started ahead against the file's rows, `finish` without a start refused, a start that fails after its checks leaving `finish` refusing, a start over an abandoned read, a scratch dropped with its read in flight, a table of 600 rows read at every third row and some twice, more runs than readers, two tables on one set of threads read at once, a short read of one table beside a long one of the other, with and without a prefetch batch under way, the depth `ReadDepth` reaches at simulated disks and after a slow measurement, and a long read that keeps to the calm depth beside a demanded read, but for the rows of a reply's pass, and leaves the other threads to a job behind it.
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
