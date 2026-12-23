# `src/format/read_queue.hpp` - one queue of file reads beside the passes

`format::ReadQueue` is the one owner of the reads of a model's files that run beside its passes, so they share the disk at the depth it is fastest at and what a decode step waits for goes before a prompt's reads.
A `Model` with a host tier of experts makes one (`Model::make_tier`), and its client is the file reads of a ring's waves ([expert_ring](backends-expert_ring.md), [expert_tier](backends-expert_tier.md)).

- `ReadQueue(demand, prompt, piece, around)` starts a thread for each piece its two classes may have under way, `demand` and `prompt` of them, so a prompt's reads never hold the threads a decode step's pull needs.
- `submit(class, file, at, to, len, done)` queues a read into the caller's memory and returns its id at once; the queue owns no buffer.
  The read is cut into pieces of `piece`, `kPiece` (4 MiB) by default, and each thread reads one piece at a time.
  `done(ok)` runs once on a queue thread after the last piece, outside the queue's lock, and may submit; `ok` is false where a piece failed or the queue ended first.
  A read past its file's end and an empty one are refused.
- A piece is taken from the first class that has one left, `demand` before `prompt`, and within a class from the oldest read; while the `demand` reads with pieces left have their depth under way, no `prompt` piece starts beside them.
- One thread is woken a piece: `submit` wakes one, and a thread that takes a piece wakes the next while there is another to start, so idle threads do not run beside the pass for one read.
- A class keeps its thread through a read's `done`, which may copy, so the other class's threads stay free.
- `wait(id)` returns once the read's `done` has returned; not for that `done` itself.
- `link()` is the disk link's clock ([link_clock](core-link_clock.md)), on which every piece counts; a reader of the same files outside the queue counts on it too.
  `counts()` gives the bytes read around the cache (Around the file cache, below).
- The destructor ends the reads still queued with `done(false)` after the pieces under way return.

## Around the file cache

A queue made with `around`, the default, reads a file's pieces around the file cache where its file system takes direct reads; without it they are read through the file given.
`Model::make_tier` asks for it where the experts' bytes are more than the host's available memory (`format::reads_around`, [file_reader](format-file_reader.md)), the rule a load goes by: such experts would only pass through the cache, while a file it can hold serves an expert let go and read again from memory.
Around the cache, the queue opens a direct `FileReader` of the file's path at its first read, and reads through the file given where the system refuses one.
The pieces of a direct read are cut on the piece grid from the read's first granule, so only a read's two ends are off the granule.
Whole granules go straight into the caller's memory where that memory is as far into its page as the read's offset is into its granule; the two ends, and a read whose memory is out of step, come through the reading thread's window, a piece and two granules of pages.
`counts()` gives the bytes read around the cache as `direct` and those of them copied from a window as `copied`, which the `expert links:` disk line prints.

## Depth

A class starts a piece while fewer than its depth of its own are under way: `demand`, the pull a decode step waits on, up to `kDemand`, 4 pieces or 16 MiB, and `prompt` up to `kPrompt`, 12 pieces or 48 MiB, 64 MiB together as the disk link's record of 2026-12-20 in docs/MOE-OFFLOAD.md measured it fastest at.
The piece size and the depths are constants of the code, not flags; the constructor takes them so the tests can make a small queue.
