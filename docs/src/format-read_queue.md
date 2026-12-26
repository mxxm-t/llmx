# `src/format/read_queue.hpp` - one queue of file reads beside the passes

`format::ReadQueue` is the one owner of the reads of a model's files that run beside its passes, so they share the disk at the depth it is fastest at, what a decode step waits for goes before a prompt's reads, and both go before what is read on a guess.
A `Model` with a host tier of experts makes one (`Model::make_tier`); its clients are the file reads of a ring's waves ([expert_ring](backends-expert_ring.md)) and the tier's reads ahead ([expert_tier](backends-expert_tier.md)).

- `ReadQueue(demand, prompt, piece, around, forecast)` starts a thread for each piece its classes may have under way, so a prompt's reads never hold the threads a decode step's pull needs.
- `submit(class, file, at, to, len, done, brief, worth)` queues a read into the caller's memory and returns its id at once; the queue owns no buffer.
  The read is cut into pieces of `piece`, `kPiece` (4 MiB) by default, and each thread reads one piece at a time.
  With `brief`, a read's pieces while its class is `forecast` are `piece` over that class's depth, in whole blocks of the file's system and at least one, since a disk reads a block whole; all the class may have under way are then one piece together, as long as a block is no larger than that share.
  Once raised it goes on in whole pieces.
  `done(ok)` runs once on a queue thread after the last piece, outside the queue's lock, and may submit; `ok` is false where a piece failed, the read was dropped or the queue ended first.
  A read past its file's end and an empty one are refused.
- A piece is taken from the first class that has one left, `demand`, `prompt`, `next`, the pulls of a step whose wave before still reads, then `forecast`, and within a class from the oldest read; while the `demand` reads with pieces left have their depth under way, no `prompt` piece starts beside them.
  Among forecasts of known worth it is the one that saves the most a byte (What a forecast's read is worth, below), chosen again at every piece; one of no known worth, as the prompt's stream submits, goes by age.
  A long read ahead therefore gives way to a demand read between its pieces.
- One thread is woken a piece: `submit` wakes one, and a thread that takes a piece wakes the next while there is another to start, so idle threads do not run beside the pass for one read.
- `raise(id, class)` gives a read a higher class for the pieces it has left, as when a pull wants an expert a read ahead is bringing; its wait counts from then on, since no pass waited for it before.
- `cancel(id)` drops the pieces a read of class `prompt`, as an aborted request's, or `forecast` has not started and ends it with `done(false)` once those under way return; it returns false for a `demand` read or a read with nothing left to drop.
- `value(id, worth)` gives a queued forecast its worth from there on, `saving(worth, len)` is what the rule gives a read not yet submitted, and `vain(tags)` names the queued ones that would no longer save time, for the caller to cancel.
- `free_ns()` is the free clock, `pulls()` the times a read of a higher class came while none was there, and `expect_pulls(per_ns)` takes how often that is, measured by the caller over its passes; when pulls come more rarely it wakes the queue, since a forecast may be worth its read again.
- A class keeps its thread through a read's `done`, which may copy, so the other class's threads stay free.
- `wait(id)` returns once the read's `done` has returned; not for that `done` itself. `wait(id, go_on)` calls `go_on` meanwhile, without the queue's lock, for as long as it says there is more to do (`core::wait_beside`).
- `link()` is the disk link's clock ([link_clock](core-link_clock.md)), on which every piece counts; a reader of the same files outside the queue counts on it too.
  `counts()` gives the bytes dropped unread, those read of reads that a cancel or a failure ended (`vain`) and the bytes read around the cache (Around the file cache, below).
- The destructor ends the reads still queued with `done(false)` after the pieces under way return.

## What a forecast's read is worth

A read on a guess has a `Worth`: the chance that a pass needs it, and when that pass comes to it.
Of the time it takes to read what is left of it, it saves

`chance x min(1, time until it is due / time to read it) - 1/2 x min(1, pulls a second x time the class's pieces are under way)`

The second term is what it costs the pulls: one that comes while the class's pieces are under way waits for all of them, half their time on average.
A read is taken only where the sum is above 0.
The disk's rate is the queue's own, over about its last 64 pieces; until one is measured the disk counts as fast enough, and until the caller has measured how often pulls come, none is expected.
Pulls are taken to come evenly, though they come at the start of a layer's step.

Times are on the free clock, which stands while a pull's or a prompt's read is queued or under way: no forecast's piece starts then, and the pass that waits comes no nearer to its next layer.

## Around the file cache

A queue made with `around`, the default, reads a file's pieces around the file cache where its file system takes direct reads; without it they are read through the file given.
`Model::make_tier` asks for it where the experts' bytes are more than the host's available memory (`format::reads_around`, [file_reader](format-file_reader.md)), the rule a load goes by: such experts would only pass through the cache, while a file it can hold serves an expert let go and read again from memory.
Around the cache, the queue opens a direct `FileReader` of the file's path at its first read, and reads through the file given where the system refuses one.
The pieces of a direct read are cut on the piece grid from the read's first granule, so only a read's two ends are off the granule.
Whole granules go straight into the caller's memory where that memory is as far into its page as the read's offset is into its granule; the two ends, and a read whose memory is out of step, come through the reading thread's window, a piece and two granules of pages.
On Linux the two ends and the granules between them are one read call (`FileReader::read_parts`).
Where the system has no such call, and where it gives less than all of them, a piece with an end off the granule comes whole through the window, one read and one copy in place of three reads one after another.
Memory the system reads no file into directly, as a ring's entries in memory mapped from a Vulkan device, refuses such a read (`MemoryRefused`: `EFAULT` on Linux, `ERROR_NOACCESS` on Windows), and that piece then comes through the window whole.
`counts()` gives the bytes read around the cache as `direct` and those of them copied from a window as `copied`, which the `expert links:` disk line prints.

## Depth

A class starts a piece while fewer than its depth of its own are under way: `demand`, the pull a decode step waits on, up to `kDemand`, 4 pieces or 16 MiB, and `prompt` up to `kPrompt`, 12 pieces or 48 MiB, 64 MiB together as the disk link's record of 2026-12-20 in docs/MOE-OFFLOAD.md measured it fastest at.
`forecast`, the tier's reads ahead of a pass, goes up to `kForecast`, 4 pieces: 16 MiB for the prompt's stream, and one piece in all, 4 MiB, for a reply's forecasts, whose reads are `brief`.
A forecast may be wrong, so what a pull finds under way before its own read is kept small, and a cancel ends sooner. MEASURED in a replay of DeepSeek-V4.1-Flash's picks over a modelled disk (2026-12-22), 100 tokens, two runs: with half the names right 6.24 and 6.26 tok/s at 1 MiB against 5.86 and 5.84 at 4 MiB, with all right 8.18 against 8.25 and 8.26.
`next` starts one only while those under way of `demand`, `prompt` and itself together are fewer than the deeper of the two, so it fills what they leave of the disk.
`raise` moves the pieces under way of a `next` read to the class it gives, so they count against that depth at once.
A forecast's stay the forecasts': a decode step that joins one has its own depth left for the experts nobody guessed.
The piece size and the depths are constants of the code, not flags; the constructor takes them so the tests can make a small queue.
`depth(class)` gives a class's, which the tier's read-ahead admission counts on ([expert_tier](backends-expert_tier.md)).
`demanded()` is the number of `demand` reads that have not ended, which readers of the same disk outside the queue give way to: a model's lookup tables hold their long reads to a few while it is not 0 ([weight_rows](model-weight_rows.md)). `Counts::took_ns` adds each read's time from its submit to its end by class, which `generate --verbose` prints as a mean.
