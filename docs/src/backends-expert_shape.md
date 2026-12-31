# `src/backends/expert_shape.hpp` - where an expert's bytes lie

`ExpertShape` is the one owner of a cached expert's geometry: how many stacks it has, how many bytes each takes in a slot and in the ring, where each starts in the expert's host frame, and which bytes of the stored expert a device holds.
`ExpertSlots::shape()` makes it ([backend](backends-backend.md)), and the ring, the host's tier, both GPU backends' pulls and the runtime's home and load loops read it from there; none of them adds strides up itself.

- `stacks`, `stride[i]`: the gate, the up and the down matrix in that order, up to the last one the expert has. A stack with a stride of 0 is absent.
- `at[i]`, `end`, `bytes`: where the stored stack i starts in the frame, the frame's end and the strides' sum. Every start is padded to 16 bytes, the unit a pull and a slot copy move.
  A stack read from its file starts as far into a page of the frame as its first expert does in the file (the constructor's `phase`, `kAny` without a file), so a direct read lands in it without a copy.
  The frame holds each stack whole, as the file stores it, so `at` and `end` are the same for every member of a tensor group and one frame serves them all; a member's entry is `part[i]` of the stack at `at[i]`.
- `whole()`: whether every stack's entry is the stored expert whole, which no member's is; a ring copies guesses ahead only for such a shape.
- `stored()`: the expert as the file and the frame hold it, whole stacks with no part, which is the shape the host's tier is given for a layer.
- `part[i]`: the bytes of a stored expert of `whole` that the slots hold, as runs of `run` bytes, the r-th from byte `from + r * pitch`. A gate or an up cut by rows is one run, a down cut by columns is a run a row. Without a part (`whole` 0) it is the stored expert.
- `runs(i, pos, len, f)` calls `f(byte of the stored expert, byte of the entry, bytes)` for any piece of an entry, in order; a piece may start and end inside a run. An entry of one run is one call.

`kExpertTurns` (63) is the most requests whose picks a layer counts apart, each in a row behind the shared row 0 ([expert_tier](backends-expert_tier.md), One need).
`ExpertNeed` carries the needs of a layer's experts to the device at a close: `words`, one an expert, and `open`, the requests with rows recorded and not yet heard, each with the weight that its own count of an expert adds to that word, modulo 2^32.
The close's first kernel adds what those requests count to the words and leaves none open, so its waves and its lend read one word an expert however many requests run.
The device then ranks by the same needs whichever of its counts the tier had heard; `most(n_expert)` is the words it takes at most.

The constructor refuses a run of 0 bytes, a stride that is not a whole number of runs, a pitch below the run, a last run past the stored expert and a stack past the last address.
A stack whose part has several runs is read from its file whole and its runs copied out: a tier's frame takes one read a stored stack, whatever the group's width, and a piece read alone (`ExpertRing::copy_expert`) one read from its first run to its last.
CTest `expert-tier` checks it (`shares_cover_an_expert`).
