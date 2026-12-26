# `src/backends/expert_stage.hpp` - guessed experts copied ahead of their step

`ExpertStage` copies the experts the host tier's planner guesses ([backends-expert_tier](backends-expert_tier.md), Guesses) to the device before the step that may pick them, so that step's pull has less to bring over the link.
It belongs to a device's expert ring ([backends-expert_ring](backends-expert_ring.md)), whose reader makes every copy, through the backend's one copy call `Backend::land`; a backend without it (`lands()` false) gets no stage and its layers no guesses.
- `Mail` is where the planner leaves the newest guess and the reader takes it. A guess not yet taken gives way to the next one, its hold ending there.
  The tier's receiver and the stage both hold it, so either may go first: the tier hands over an empty guess as it goes, and the stage closes the mail.
- `send(tier, layer, pass, half, bytes, after, counts)` is one turn of the reader's wait for the first wave of a pass's step of up to `kRows` rows: it takes a guess only for that step, and sends its next piece of `kPiece` (1 MiB) where none is under way.
  One piece at a time bounds what a demand copy can find ahead of it on the link, and a guess that turns out wrong ends within one piece.
  A newer guess of another expert for the same step takes the place of the one being sent: that one's landed bytes count as wrong, and the new one goes from its first byte. A newer guess of the same expert changes nothing.
  The ring calls it only once the pull before the step has ended, so a guess never shares the link with a demand copy.
- The bytes go to the staging buffer of the step's ring half, two buffers of one expert each. The pull that read a half's buffer has ended before the half's next wave is waited for, so its next guess may write it.
- A newer guess for the step being sent ends the older one once its piece in flight has landed, and the older one's landed bytes count as unused (`ahead_wrong`, `ahead_unused`).
- `meet(tier, layer, pass, counts, take)` is the step's first wave: the pieces that have landed by then count, the one under way does not, and no more are sent.
  Where the wave pulls the guessed expert, its entry word gets `kInStage` and the half's staged word the landed length, and the pull copies that first part from the staging buffer and the rest from the frame.
  A demand copy therefore never waits for a guess, and a guess that landed in part still saves that part.
- The frame stays held until the guess's last piece has landed, whether the guess was right or not; `settle`, which the ring's `drain` and its end call, waits for that piece.
  The reader has ended by the ring's end, so `settle` itself looks after the copies while it waits (`Backend::copies_go_on`): the word of a copy that failed is stored only by such a look.
- A copy the backend refuses issued nothing: the guess ends with what had landed and is not tried again.
- Each piece's word has a value of its own and is compared for equality, so a word left from an earlier copy never counts for a later one.
- `ExpertSlots::RingCounts` takes the guesses begun, refused, used whole or in part and wrong, and the bytes used, landed in vain and still under way at the wave, which `--verbose` prints as the `expert guesses:` line.

CTest `expert-tier-ring` checks the stage and the ring over a fake device whose copies land when the test says so (`stage_counts_what_landed`, `ring_copies_guess_ahead`).
