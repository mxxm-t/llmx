# Sequence history, state checkpoints and speculative decoding

To draft with a model, see [Faster replies](FASTER-REPLIES.md); this page is the design record.
The design approved by the user on 2026-09-30 gives one owner to sequence-history re-entry, recurrent-state checkpoints and speculative decoding. Those owners, hybrid prefix reuse, lookup drafting and embedded MTP are implemented; the current paths and remaining work are described below and recorded in STATUS.
The original motivation was hybrid prefix reuse, the qwen35 plan's step 8c ([QWEN35](QWEN35.md), [STATUS-2026-09](STATUS-2026-09.md)): before it landed, follow-up chat turns read the whole conversation again.
The speculative decoding plan the user approved on 2026-09-26 is taken as input; section 3 says what it keeps and what changes, and section 4 what the user's mx-llama.cpp history teaches.
The rules every part keeps: output is byte-identical with every feature here on and off, greedy and seeded, alone and among other requests, on one device and on a layer split; kernels follow a row's class, never the batch; one owner per rule ([ARCHITECTURE](ARCHITECTURE.md), Each concern has one owner).

## 1. One owner of a sequence's history

**What a history is.**
A `Sequence` holds a committed length L and, in every storage its model keeps, what the rows [0, L) left there.
The storage kinds, each declared by a module's plan (`LayerPlan::cache`), and each shortened and shared its own way:

| kind | holds | exact re-entry points | who has it |
|---|---|---|---|
| paged KV | a row per position, in blocks | every length | qwen3, qwen3moe, qwen35's full-attention layers, the MTP layer (section 3) |
| window cache | paged KV kept only for the last W rows | every length within the window | DFlash drafters |
| recurrent state | one fixed-size state a slot, the state after the last row read | 0, a checkpoint, or a row inside a mark | qwen35's linear-attention layers |
| ring and compressor tails | the last rows, kept by committed length with k_max headroom | every length within the headroom | DeepSeek V4.x (its own plan) and its DSpark drafter's stages (section 9) |

**The owner** is the model runtime (`model/runtime.hpp`, its history operations in `model/history.hpp`, and `model/kv_cache.hpp`): `infer::Model` and `infer::Sequence`.
The server and the CLI ask for the operations below and never touch a block, a slot or a storage; the module declares its cache kinds and names no operation.

**The operations**, each one call on `Model`:

| operation | call | paged KV | recurrent state | cost |
|---|---|---|---|---|
| extend | a pass's commit (today) | rows appended | updated in the live slot | the pass |
| checkpoint at p | an entry ending at p with `BatchEntry::keep` | nothing: rows below L are never rewritten | the entry writes its state into a free slot (StateView `dst`), which becomes the checkpoint at p; the next pass reads it (`src`) and writes the live slot | no copy, no host wait |
| fork at p | `fork(src, p)` | whole blocks below p shared, as today | the fork's first pass reads src's checkpoint at p in place and writes the fork's own live slot | no copy |
| mark (from step 3) | `mark(seq)` | nothing | the live slot is kept as the mark at L; later passes write a fresh slot and save their recurrent inputs, up to k_max + 1 rows | no copy |
| retract to L | `retract(seq, L)`, returns the length reached | blocks past L returned | inside a mark's saved rows: the recurrence rerun from the mark over them into the live slot, enqueued before the next pass; else its checkpoint at or below L, else 0 | KV free; state: a rerun of at most k_max + 1 rows, or the caller's recompute |
| reset | `reset(seq)` (today) | every block returned | the live slot, the mark and every checkpoint returned | none |

- `retract` is the only call that shortens a history, for every caller: a rejected draft, a donor trimmed at park, a failed pass, a paused request.
  It returns the longest length at or below L that every storage holds exactly, and the caller recomputes the rest in the row classes that first computed it, as the exact resume already does ([SERVER](SERVER.md), An exact resume).
  On a model that keeps no state it always reaches L.
- `fork(src, p)` takes a p that is whole blocks in every storage and, on a model that keeps a state, a checkpoint of src; the scheduler picks p from the sequence's checkpoint (`Model::checkpoint`).
- A failed pass drains every device's pending work, then retracts each of its sequences to where it began: KV reaches that length, but the live state it wrote is gone, so a stateful sequence reaches its mark or its latest checkpoint, and 0 when it has neither, every storage made coherent at that one length.
  The pass reports the length reached, and the caller recomputes from there to its committed history without sampling, as a resume does; a call refused before it runs changes nothing.
  That replaces the rule that a failed pass leaves a state lost until a reset (the qwen35 plan's decision 6), since a checkpoint or a mark is never a slot a pass writes.
- A checkpoint's or a mark's slot is read-only once taken, counted by reference like a shared block (a fork reading it holds one), and returned only after the tickets of every pass that read it have retired, the rule blocks and state slots already keep.
- Refused, with nothing changed: a sequence in flight; a fork or a checkpoint at a position that is not whole blocks in every storage; a fork of a stateful sequence where it has no checkpoint; a second mark; `keep` in a verify entry.

**Exactness.**
Within a row class, a recurrent row's output and the state after it depend only on the state before it and the row's inputs ([QWEN35](QWEN35.md), Row classes), and a checkpoint position is whole blocks in every storage (the model refuses block sizes that do not nest, so today a multiple of the largest) and a multiple of the chunk grid's 64, so it lies on the grid.
So a history continued from a checkpoint, a fork or a rerun from a mark gives the bits of the history never stopped, provided its rows [0, p) were computed in the classes the new request would compute them in.
**Row classes have one owner:** `Model::row_class(extent)`, the tuple, over every op and stage the rows pass through, of the arithmetic each dispatch owner chooses for that extent with the loaded model's types, widths and effective per-device types: the matmul and attention kernels by `RowRun` extent, the recurrence's form, and the streamed path by `Placement::stream_from`.
Two classes are equal only where every element is proved the same arithmetic; a backend name or a matrix-path label is not enough, since two paths can both report f32 and sum in another order, and anything not proved equal is a separate class.
A fork, a take-back and a restore take only the longest prefix whose recorded classes all equal the new request's, since a changed row changes every state after it; two prompts past every threshold share rows, and a prompt's rows and a reply's decode rows share none unless their classes are proved equal (decision 4).

**On a layer split** each device's `StateStorage` holds its own layers' part of every slot, at the same slot index on every device, and each stage's KV storage its own blocks.
A checkpoint named in a pass is valid once the pass's last stage has run (`end_pass`), and `abort_pass` returns its slot; once phase 4 gives a sequence per-storage progress, it is valid once every stage has passed p.
Nothing crosses between devices: every stage writes and reads only its own part.

**Slots.** One slot pool per model, each slot live, a checkpoint or a mark by use.
`ModelOptions::state_slots` live slots and `ModelOptions::checkpoint_slots` more, fitted at load and never grown, are counted apart, so admission never waits on a live slot: when a live slot becomes a checkpoint (`Model::keep`), it moves to the checkpoint side only where that side has room, and the live side has one more to give.
A sequence holds one checkpoint at most, a newer one replacing it, which is all prefix reuse needs; a mark (step 3) is a slot of its own.

## 2. Checkpoint storage and policy

**Where.** On the device, as more slots of each state storage beside the live ones, so a restore or a fork reads a checkpoint in place.
A host tier behind it keeps what the device slots cannot (Host tier, below, step 2b): a 27B checkpoint crosses in 13 to 31 ms at 5 to 12 GB/s, against about 4 s of recompute per 1000 tokens.

**Size.** A checkpoint is one sequence's state, F32, plus the KV blocks of [0, p) it pins, which the ledger already counts as the donor's blocks:

| model | state per checkpoint | KV per token (f16) |
|---|---|---|
| Qwen3.5-0.8B, 2B | 19.3 MiB | 12 KiB |
| Qwen3.5-4B, 9B | 50.3 MiB | 32 KiB |
| Qwen3.6-27B, Qwen3.8-27B | 149.6 MiB | 64 KiB, plus 4 KiB with MTP |
| Qwen3.6-35B-A3B | 62.8 MiB | 20 KiB |
| Qwen3.5-122B-A10B | 149.1 MiB | 24 KiB |

**How many.** `serve --state-checkpoints N` sets the checkpoint slots; by default the fit gives the fewer of `--max-seqs` and what fits in a quarter of the room left after the weights, the activations and the live slots, for example about 4 for the 27B Q8_0 at 16 live slots on one MI50; 0 turns checkpoints off, and an explicit N the devices cannot hold is refused before anything is allocated.
`chat` keeps one (two slots); `generate`, `logits`, `perplexity` and `bench` keep none.
**The fit (8a)** counts the live and checkpoint slots on every stage that holds state layers before the KV budget, so the budget is what they leave, and the startup line gives live slots, checkpoint slots, KV tokens and the KV tokens the checkpoints cost; a drafter's marks, saved rows and their copies per pass slot come after the budget and never lower it, taking room only from the automatic checkpoint slots, never from a count given by number (section 3).

**Where a checkpoint goes.** Batch assembly is the one owner, one checkpoint a request at first:
- c = the largest position that is whole blocks in every storage at or below min(S, E - 1), E the prompt's length and S its stable prefix: the tokens of the conversation rendered without the generation prompt (`chat::ChatFormat::render` with `add_generation_prompt` false, taken only as far as those ids really prefix the prompt's ids after rendering and tokenization) for a chat request, the whole prompt for a text.
- On the Qwen 3.5 and 3.6 templates the next turn drops the reply's reasoning and diverges right after the assistant header, so its prompt starts with S; on the 3.8 templates with `reasoning_content` passed back it keeps the whole reply, still after S, and the reply's rows are decode rows, which the new prompt's class does not share anyway.
- No checkpoint when c is 0 or at or below the fork the request started from.
- The slice that reaches c carries `keep` with c's row (`BatchEntry::keep_rows`) and goes on past it in the same pass; where a pass keeps no state inside a slice (`Model::keeps_inside`) it ends at c, and the prompt goes on in the next pass.
- Message-boundary checkpoints come with the host tier (below); every-N checkpoints stay a later option, kept only on a measured gain.
- The reference server cuts a prompt 4 + ubatch and 4 tokens before its end and keeps up to 32 host copies a slot, 256 tokens apart (section 4, lesson 23); S is where the next turn actually diverges, whatever the template, and eviction goes by donor age, never by spacing (lesson 17).

**Prefix reuse for a model that keeps a state.**
A donor is its KV blocks of [0, c), its checkpoint at c, its tokens and the row classes of [0, c).
At finish such a request retracts to its latest checkpoint, returning its live slot and the rows past c, and one with no checkpoint is released as today.
`Cache::served` takes, for each donor, its largest checkpoint at or below the matched tokens (whole blocks, never the last token) over rows whose classes are equal, and the request forks there and computes the rest.
A paused request takes its own donor back whole where it survives: its live slot, at its full length, becomes that donor's checkpoint without a copy when the checkpoint side has a free slot; otherwise it keeps its prompt checkpoint and the resume recomputes from there, not from 0.

**Eviction.** `make_room` stays the one owner, over KV blocks and checkpoint slots together, the slots as one more pool whose unit is a slot.
A request's checkpoint is optional: it takes a free slot, else the oldest donor goes with its blocks, else it is skipped; nothing is paused for one, and an active request's checkpoint is never taken.
On a model that keeps a state, a donor without a checkpoint cannot be continued, whatever KV blocks it holds, so a donor whose checkpoint is taken is dropped with its blocks.
`/v1/health` gives the checkpoints held (`reuse.device.now.state_checkpoints`) and, in `reuse.since_start.forks`, the requests that started from a shared history.

**Host tier (step 2b, agreed with the other developer and approved by the user 2026-10-01).**
The device keeps each conversation's latest checkpoint, forked in place; host memory keeps what the device cannot, so an edited earlier message and more conversations than the device slots hold are resumed rather than recomputed.
- **Write-back:** a donor's checkpoint and KV blocks are copied to host memory as the device evicts it (built so in part a, since copying every finished donor would copy the many that are never evicted), and a donor promoted from host memory and evicted again copies nothing.
  The copy is enqueued on the device's own stream and not waited for: whatever reuses the source blocks and slot is recorded later on that stream, so it runs after the copy, and the host memory is not released until the copy's ticket retires; a separate transfer queue or thread comes only if measured to overlap.
- **Promotion:** `Cache::served` searches both tiers by tokens and row classes; a host hit uploads the state and the blocks the request needs into free device slots and blocks before its first pass (27B: 149.6 MiB of state and 64 KiB a token, about 70 ms for an 8k conversation at 10 GB/s, against about 32 s of recompute).
- **Message-boundary checkpoints:** a state-only checkpoint, held on the host, at each user message's start where that start is a token prefix of the final rendered prompt, checked by tokens and row classes rather than assumed, since rendering a prefix can rewrite earlier tokens, and only at whole-block positions; its KV is a prefix of the donor's own blocks and is never stored twice.
  As built (part b): the state is the re-prefill job's checkpoint (Idle re-prefill, below), which already sits where the next user message starts, whole blocks, in the token prefix `chat::stable_prefix` checked, copied to host memory alone as the job completes, so no staging slots are needed; a conversation keeps four, its first and newest among them, in the room the copies leave, every one with a disk tier, whose older boundaries the host tier's room sends to disk, and an edited or regenerated message forks the one before it with the blocks of a later history of the same conversation whose tokens and row classes below it are the boundary's (`Model::fork` with a state).
  A request that reads past the start of its last user message without a boundary there, as a regenerate or an edit of an earlier message whose boundary is gone does, keeps one at the whole block below that start: the chat routes find the start by rendering the conversation before that message with two different user messages after it, the text both renders and the prompt share counted in the prompt's tokens without encoding anything again, and the slice that reaches it keeps the state, which goes to host memory as a job's does once its pass retires, so the next edit of the same message forks it.
  A request whose last user message starts no further than what it forked, a long message holding a pasted text and its question among them, keeps that boundary `kTailTokens` (1024) before its prompt's end instead, only in room no entry holds and first to go until a request forks it, so a follow-up that rewrites up to about a thousand tokens of the message's end reads that and a block again rather than the whole message. That covers every request whose last user message's start is unknown or at its prompt's start, the raw routes `/v1/generate` and `/v1/completions`, a first chat turn of one user message and a turn after a tool's result among them, so on a model that keeps a state each such prompt longer than about 1.1k tokens ends a slice there and copies a state to host memory after its first token.
- **Owners:** the scheduler decides which donor is kept, written back, promoted or dropped, through `make_room` over device blocks, device slots and host bytes, by donor age in every tier, a re-prefill job's donor superseding its conversation's earlier ones, which go first and are never written back, so a conversation holds one full copy in each tier, and a host copy of a conversation that came back kept against one of a conversation that did not, so users taking turns over more conversations than the tier holds do not each evict the next one needed; `Model` and the backends' storages own the snapshot, copy and restore, so the scheduler never sees a KV or state layout.
- **Bounds:** `--host-cache-bytes` caps the tier, by default `--max-seqs` histories at the most one request may hold within half of `core::host_memory_available` after loading; the cap counts pending copies and staging, admission to the tier is checked against the host's current headroom, and old entries are evicted before a new one waits.
  A copy that fails or is cancelled leaves a valid device donor or no entry, never a partly written host entry that a request could hit.
- **Every model:** for qwen3 and qwen3moe the tier is KV prefix offload, the same entries without a state.
- **Owner identity:** the tier belongs to one loaded `Model`, and an entry is restored only through it, which fixes the weights, the architecture, the placement, each device's resolved dtype, the cache types and the KV and state layouts; row classes do not carry the dtype, so no entry is ever matched across models, and reloading or replacing the model drops every entry.
  Copies keep the storages' bytes as they are, never converted to an activation dtype.
- **Publication:** a written-back entry can be hit as soon as its copies are enqueued, since a promotion's copies out of it are enqueued after them on the same device's stream and so run after them; a promotion that fails releases what it took on the devices and leaves the host entry valid.
- **Exactness:** a copy keeps the bytes and the row classes, so a resumed or promoted history gives the CLI's bits.
- **Below it:** a disk tier keeps what the host tier lets go, through host memory both ways ([DISK-TIER](design/DISK-TIER.md)).
  Tests: a host round trip of KV and state on every placement, mixed ones included; promotion beside a pass in flight; eviction and cancellation while a copy is pending; injected host allocation and transfer failures, at write-back and at promotion; and a model of another dtype or placement on the same backends refused every entry.
- **Two parts:** (a) whole-donor write-back and promotion, for every model; (b) the message-boundary checkpoints, on a model that keeps a state, after (a) has been measured.

**Idle re-prefill (step 2c, agreed with the other developer and approved by the user 2026-10-01).**
A reply's rows are decode rows, which a follow-up's prompt class does not share, so a follow-up that keeps the reply reads it again (about 140 tokens a turn in step 2's comparison, reasoning off).
- When a request finishes and the next turn's render keeps its reply, the scheduler queues an idle job: fork the donor at its checkpoint, feed the reply and the closing tokens the next render adds as prompt rows, and keep a checkpoint at the new stable prefix, replacing the donor's once the job completes; the old donor stays until then.
- A second trigger, while the reply is generated (agreed with the other developer 2026-10-01, at the user's request for exact reuse without idle time): chunks of the reply's accepted tokens, never drafts, are fed the same way on the shadow fork in passes with room under the round's existing budget, so under load or with clients that answer at once most of the reply is read by its end; only a token prefix the next turn's render is known to keep (reasoning removed where the client leaves it out, closing tokens rewritten) is fed, and where that prefix cannot be established the idle trigger alone acts.
  The shadow's state slot, its KV blocks for the reply span and its copies in flight are charged to the admission and budget owner before a chunk is scheduled, a chunk is bounded and cancelled at a pass boundary, and spare rows are not taken as spare latency: the per-token and tail latency of every active request is measured with the chunk size.
- Only where `Model::row_class` is one class over every extent the next prompt can have, from the history's length up, the streamed transition (`Placement::stream_from`) included; elsewhere the job is not queued.
- Idle only: it takes passes no request wants and is cancelled at the next pass boundary when a request needs its slot or rows; a submitted pass is not preempted, so a new request's wait on it is measured and bounded; a cancellation or an error leaves the old donor and no leaked slot.
- Owners: the scheduler decides and cancels; `Model` forks, extends and keeps as today; no new storage kind.

## 3. Speculative decoding on top

**Kept from the 2026-09-26 plan:**
- Every drafter is a proposer; the verify, the acceptance rule, the rollback, the scheduler integration, the loader path and the flags are shared.
- **Verify:** a request with k drafts is one entry [last pick, d1 ... dk], k + 1 rows, `want_logits` and `every_logits`, extent 1, so every row takes the decode kernels; k = 0 is today's decode entry.
- **Acceptance** (`infer::accept`, decided with the qwen35 plan's question 11): row i is sampled with the request's own sampler and generator exactly as without drafts, and draft d(i+1) is kept only if it equals that pick; so ids, logprobs, the end cause and the number of draws equal the run without drafts, greedy and seeded.
- **Proposers draft deterministically**, argmax with ties to the lowest id, and never touch a request's generator.
  A draft model's argmax passes over the end token, as a draw under `--ignore-eos` does, since a pick of the end token ends the reply whatever was drafted.
- **A drafter never changes the target's history**: its KV budget and `token_limit` are the same with it loaded, and its forks and donors follow the same rules; it fits in the room the no-drafter fit leaves, or is refused at load with the numbers. Amended 2026-10-04 at step 6 (agreed with a developer): the no-drafter fit, its automatic checkpoint slots included, fixes the budget, and the drafter and a mark may take room from those automatic slots, the most that still fit staying, never more than without the drafter, so prefix reuse may hold fewer checkpoints with a drafter; a checkpoint count given by number is held, or the drafter refused. Amended 2026-10-17 for a server without `--kv-tokens` only (docs/CACHE-PLAN.md, section 7): its automatic budget is sized with the drafter and its first mark in the fit, on every model, and the checkpoint rule applies to that budget, so it is smaller than the budget the fit would give without drafting; a budget given by `--kv-tokens` keeps the rule above. Amended 2026-11-10 for a budget the devices do not hold whole even without drafting, such as a command's at a context past their memory: it is cut with the drafter and its first mark in the fit, as the automatic budget is, so the split moves layers off the head's device rather than refusing the drafter; a budget they hold whole keeps the rule above. Amended 2026-12-24 for a budget nobody gave, a command's without `--kv-tokens` (issue 2394): where the devices hold the model's context alone but not beside the drafter, the automatic checkpoint slots give way first and then the budget is cut to the most whole blocks that fit with the drafter and its first mark, of which the checkpoints then take their usual share, and `chat` and `generate` with an image, whose budget is the context, print both sizes; a budget given by `--kv-tokens`, or set by the histories a command needs whole, keeps the rule above. Where a device refuses memory its reading had promised, a budget given by `--kv-tokens` is cut after all, with or without a drafter, and the log gives both sizes.
- **MTP rows indexed by the token they read:** the MTP layer is one more attention layer in the target's KV storage, with the target's length, blocks, forks and retract, and the row reading h(i-1) and t(i) at index i.
- **Flags:** `--drafter` as a list of sources tried in order, `off`, `lookup`, `embedded`, `PATH`, `lookup,embedded` or `lookup,PATH`, and `--draft-max N` on `generate`, `chat`, `serve` and `bench --model`, off by default, honoured on every backend or refused, and `--draft-max` without a drafter, or with `--drafter off`, is a usage error; no request field.
- **A request that waits for room does not stop the drafts; one that waits for a seat does.** Until 2026-10-08 a pass took no draft while anything was queued or paused, so the request holding the pool ran at its plain rate for as long as another waited for it to end. The half kept is the measured one: with every seat taken and requests queued for one, drafts cost output on a layer split of three (`docs/STATUS.md` has both measurements).
- **A draft never ends a request.** A request drafts only on a sequence a pass has fed (`Model::can_draft`): one resumed by a fork of its whole history decodes at once, before any pass has given its sequence a live state on a model that keeps one, and drafts from the pass after. A draft that fails costs its pass the drafts, is counted (`/v1/health`, `drafting.since_start.failed`) and logged with its reason. Where the failed draft shared its pass's first stage, the pass is undone and the round planned again without drafts, and the request that drafted asks the drafter for no more in that reply: it goes on at plain speed, drafting from its own text alone, since a fault that stays would take its history back at every round.
- **A draft position's chance follows the verifies that reached it** (`spec::Acceptance::keeps`): the chance of keeping the drafts up to a position is the product of each position's chance given every draft before it was kept, counted over the verifies that kept every draft before it, and a position no verify has reached goes on at the decay measured before it.
  A share over the verifies that fed the position counted an early miss at every later position and nothing past a draft's depth, which held production's drafts at 8 (`docs/STATUS-2026-10.md`, Draft positions priced by the verifies that reached them).
  Each verify weighs 0.99 of the next in those counts, so a position set by a few early verifies, which nothing feeds again once it is priced out, goes back to the chance measured before it as later verifies arrive; the counts `/v1/health` reports by source stay whole.
- **A chance promises no more than the verifies keep** (`spec::DraftPolicy::plan`): each draft a plan takes is promised its chance, and a verify's kept drafts are weighed against the promise of the drafts it fed (`spec::Acceptance::promise`), each verify weighing 31/32 of the next.
  A plan multiplies its chances by what its requests' verifies kept of what they were promised, with 16 drafts kept as promised beside them, at most one, so drafts priced from a long record stop within a few passes once their verifies keep less than it says.
  On Qwen3.8-27B Q8_0 with DFlash2 and four chat requests over two MI50s at tensor width 2, a burst of 20 verifies whose first-draft chance rose from 0.84 to 0.97 kept 3.07 drafts a request where 3.0 paid (`docs/STATUS-2026-12.md`, Drafting with several requests).
- **Both `generate` and the server draft only where their rounds pay** (`spec::DraftPolicy`): one owner times plain steps, verifies, chains and coupled device-fed rounds (each per-width cell falling to any faster round at once and rising an eighth of the way to a slower one, so an early stall does not hold a price while a rest takes few verifies), and calls `draft_depths` on those times and each request's acceptance. While no verify is measured a source drafts at most 7, a record of fewer than 2 verifies at least 2, so a new match bucket is measured, unless the server's record already has the source, and for one decoder no depth goes past twice the widest verify measured, where the cost is drawn and not measured.
  Whatever the price says, a verify takes at most 7 drafts until its request has kept a whole one and then at most twice what the last kept, so a request that copies nothing pays little for a server whose other requests copy; and a lone request's source rests the span first, so two missed verifies at a cold start do not end drafting for a short reply (issue 1548), and once the probes after a rest did not pay either it rests until the probes after the rest take at most 2% of the time, at most 512 tokens, where a verify costs several plain steps as on a mixture of experts; beside other requests a source that does not pay rests up to that share at once.
  It times four plain steps after the prompt and one wherever 256 tokens passed without one, so drafting that pays still sees the plain step it is priced against.
  Where the model feeds (`Model::feeds`), both `generate` (`Model::step_ahead`) and `serve` (`Scheduler::form_fed`) run rounds known to be plain (`DraftPolicy::plain_next`: a rest or a timed step due) a pass ahead through `Model::fed_pass`, as a decode without drafts does, `serve` also those the price rule takes no draft in when asked a pass ahead for all the pass's requests (`Scheduler::holds`; docs/SERVER.md, Fed decode), and only a step with a pass ahead of it is timed, from the id before, so the plain cell is what a rest's steps cost; the step that starts such a run is not timed, so a refresh after a verify takes two plain steps.
  Where no depth beats a plain step but the line from the plain step to the narrowest verify measured says a narrower depth would, a source that has never paid first verifies half that verify's drafts until their width is measured, and halves again while that still holds, since a depth narrower than any measured verify is priced at the narrowest's cost; a source that drafts verifies the width that line says pays better once to measure it, so one measured only at its full width still takes fewer drafts where its deeper ones are seldom kept.
  A request alone weighs its first draft's chance with one verify at one half and each later draft's with four at the chance before it, as a request beside others weighs its own, so a depth it stopped feeding after a few misses returns toward the depth before it as those verifies age, rather than holding those misses while easier text follows (issue 1458).
  Those width probes count in the reported drafts but stay out of the acceptance estimate, and a source that has paid rests as below, so a drafter that pays at its width is not held to narrower verifies in a poor stretch, which cost DFlash2 at `--draft-max 63` a quarter of its speed (`docs/STATUS-2026-12.md`, Price per-source draft depth with Laplace single-request prior and clean post-rest wakeup).
  Where no depth beats a plain step the source clears its decayed counts and rests for a span of 16 tokens, which doubles at each further loss up to 512, or longer where its two probes would take more than 2 percent of a lone request's time, at most 512 tokens there, or half a percent beside others (docs/SERVER.md, Drafts), then verifies twice at min(cap, 7) to measure again; a depth that pays sets the span back to 16. In the server such a rest is priced at the pass's requests, decoding or waiting for their prompt, and ends without probes in a pass of fewer (docs/SERVER.md, Drafts).
  In the server the verifies after a rest are weighed with the record of the server's requests at the weight of one verify (`kSinglePrior`), so two probes kept whole bring a request's drafts back beside others that keep theirs, and the span it rests is shorter where that record keeps more than half of its first drafts: twice the chance that a first draft is dropped, at most all of it.
  On two MI50s at tensor width 2, int8, a verify of seven DFlash2 drafts beside Qwen4-35B-A3B costs about 26 ms against a plain step of 8.3 ms, so those drafts pay above about 3.1 tokens a round.
  A narrower verify can cost much less: beside the same model on a layer split, with the DFly2 drafter, a plain step took about 10 ms and verifies of 1, 3 and 7 drafts about 16, 22 and 36 ms, and `--draft-max 3` decoded at 129.8 tok/s where `--draft-max 7`, timing only 8-row verifies, backed off to 100.0 against 100.6 plain (`docs/STATUS-2026-12.md`, Price per-source draft depth with Laplace single-request prior and clean post-rest wakeup).
  The server feeds its price-table curve as an overlay into the same `spec::DraftPolicy` alongside its decoder count, stall factor and column/mark share-out.
- **Drafts never stall, pause or evict anything**; a request drafts only where `spec::draft_length` (one owner, over the pass cost model) finds a gain.
- **Not doing:** the ratio test, relaxed or typical acceptance, trees, a drafter lowering a KV budget the devices hold whole, cross-request n-gram pools, drafting while the request's verify is in flight, speculation in `logits` or `perplexity`.

**The proposer interface** (`inference/spec.hpp`):

```
class Proposer {
    virtual Reads reads() const = 0;             // nothing, the committed tokens, the target's final rows, or rows entering listed layers
    virtual size_t block() const;                // the most drafts one chain gives, unbounded unless the drafter bounds it (section 9)
    virtual size_t fit(size_t k, size_t left) const; // the most drafts up to k whose chain's rows fit in the positions left after the history
    virtual void draft(const Req& r, size_t k, std::vector<uint32_t>& out) = 0;
    virtual void settle(const Req& r, size_t kept) = 0;   // its own history retracted to the kept tokens
};
```

- **Lookup:** the request's own tokens, on the host, no storage.
- **Draft model:** a second `Model`; its sequence goes through that model's own mark and retract, so a hybrid draft model (Qwen3.5-0.8B for the 27B) rolls back as the target does.
- **In-model drafters** (MTP, DFlash, DSpark): a model-layer `Drafter` computes its context rows inside the target's pass into storages of the same `Sequence` (the MTP layer, window caches), so the target's retract covers them; its draft pass returns ids only.
- **A new kind** (an EAGLE-style head, a DeepSeek MTP) is one proposer class and, if it reads target rows, one `Drafter`; nothing else changes.

**One round**, the same in `generate` and in the scheduler:
1. `mark(seq)` at L0, where the model keeps a state (on a KV-only model it is a no-op).
2. The proposer drafts d1 ... dk; the verify entry runs.
3. `infer::accept` samples row i (the history after x0, the last pick, and d1 ... di) for i = 0, 1, ... in order, one draw a sampled row as without drafts, emits each pick y_i, and goes on only while the request has not ended and y_i = d(i+1); no row after the one that ended the request or missed its draft is sampled.
4. `retract(seq, n)`, n being the history the run without drafts would hold at that point: L0 + 1 for x0, plus one for each draft kept and fed, a draft that is an end token or completes a stop text never counted, and the final pick fed or not by the caller's own rule, as today; KV blocks past n are returned and the state rerun from the mark over the kept saved rows, or, when every fed row was kept, the mark's slot returned and nothing rerun.
5. `settle` on the proposer.

**A draft longer than a pass** (`spec::kMaxDrafts`, 1023): a verify pass feeds at most the model's mark rows, `spec::kVerifyRows` (64) unless a command asks fewer, which bound the mark's saved inputs, the drafter's chain rows and the pass's logits rows, so the fit counts them and no pass holds 1024 rows of the vocabulary.
`generate` verifies a longer draft in passes of that many rows, each its own mark and retract: a pass takes the rest only where every draft before it was kept and its pick is the rest's first draft, which it feeds as its last pick, so the rows sampled, the picks, the draws, the last pick and the bonus token are those of one verify of the whole draft, and a miss in a pass ends the draft there.
Its passes count as one verify in the request's record (`spec::Record::verified`), so positions past a pass are priced as one draft's.
A proposer on the model's devices drafts at most one pass, its chain's rows being the mark's, and at most its block (section 9); lookup drafts up to `--draft-max`.
**A verify of plain argmax draws** (`infer::plain_argmax`: temperature 0, no penalty and no id masked by `ignore_eos`): its rows are needed only as their argmax, so `generate` asks the pass for that (`BatchEntry::argmax`), and on one output device that is not the CPU the head writes its logits rows into device memory and `argmax_rows` copies only their ids to the host (`Model::argmax_id`).
A row whose largest logit is not finite or that holds a NaN gives no id and is read back and drawn as before (`infer::accept_ids`), so every pick is the one `accept` gives on the rows; on a 248320-token vocabulary this removes the host's draw of 0.094 ms a row from a 64-row verify, as profiled in `docs/STATUS.md`.
The server verifies at most 63 drafts a request a pass (`kDraftRows`) and drafts again after it, so its mark rows follow that and not `--draft-max`.
A model whose entries layers keep rings (`Cache::entries`) takes a mark of at most their headroom, the rows a rewind by length undoes, so `generate` verifies a longer draft in passes of that many rows less one and the server drafts no more a pass; a headroom under 2 rows refuses the mark.

The saved inputs cover the conv's raw rows and the recurrence's inputs of every linear-attention layer on every stage, so the rerun restores both parts of the state; it reads only the kept mark and the saved inputs and writes only the live slot, so it is exact, as the per-token recurrence gives the same bits for the same state and inputs, and it can be retried.

**Rules of the round,** each from a failure the reference fork met (section 4):
- `retract` takes effect when it is called, in the ledger, the slot roles and the KV lengths; a second retract composes with it, and nothing is armed for a later pass (lesson 5).
- The kept rows end at the first end token or stop text among them, and retract takes that count, never the draft's; tests put an end token and a stop text at the first draft, at each later one and at the pick after them (lesson 8).
- Rows recomputed after a retract are history: they are committed, never sampled or verified again (lesson 7).
- A proposer's state for a request (the lookup index, the MTP block's last h) is keyed by the sequence and follows its reset, fork and retract (lesson 14).
- A draft whose best logit or whose inputs are not finite ends drafting for that request until its reset, and acceptance is counted per request and gated, since a wrong drafter shows only as low acceptance (lesson 13).
- A request drafting nothing runs today's decode entry, with no mark and no saved rows (lesson 11).

**The scheduler:** retract runs right after a pass's logits are read, in the same round, before `park`, `pause` or any fork, so no rule is needed for a pending restore.
A mark takes a slot only from free ones; a request without one drafts nothing that round.
Draft rows count in the pass's ubatch budget; the logits rows become max_seqs + draft_rows a pass slot, `draft_rows` being 64 or `--draft-max` a request where that is less (`Scheduler::draft_rows`), draft rows in flight capped at it; `Request::kRowsWaiting` becomes at least k_max + 1; a draft pass runs per drafter device, in that device's formation order, and is retired like a stage.
A request is in at most one pass at a time, so with passes in flight its next draft waits for its verify.

**A verify fed on the device:** where an embedded drafter runs on the one device, of width 1, that embeds and holds the head, and no layer reads ids on the host (`Model::feeds_drafts`), both `generate` (`Model::draft_verify`) and a single-stage `serve` pass carrying one chained request hand the draft, the mark and the verify to the model whole (`Model::draft_round`).
The verify is recorded behind the chain, its rows embedded from the drafter's ids on the device through the fed runs the server's fed decode uses (`Pass::fed`), and the host reads the drafts only once the verify is queued, so the device does not idle while the host reads them and records the verify.
Its rows are the drafts asked for; a draft outside the vocabulary embeds a zero row, and acceptance stops before it, the later rows retracted as any missed draft's.
Tensor groups, a drafter on other devices, multi-request chains and threaded stages feed the verify from the host.

**What changed from the 2026-09-26 plan, and why:**
- **The verify-slot pool and the qwen35 restore become the mark,** from the one slot pool: one owner and one fit count for live slots, checkpoints and marks, instead of a pool per purpose.
- **`Model::retract` returns the length it reached,** so one call serves a rejected draft, a donor trimmed to its checkpoint, a failed pass and a pause, and a caller recomputes the rest by the exact resume's rule.
- **A fork of a stateful sequence reads the checkpoint in place,** where the plan copied one; a checkpoint is written by the pass that reaches it, with no copy and no kernel change.
- **A failed pass goes back to the latest checkpoint or mark** instead of always losing the state.
- **Order:** 8c first, as production needs it and it builds the owner; the verify then covers qwen35 from its first step, since retract already restores a state; MTP comes before draft models and sidecars, as the gain the user asked for next; the reference measurement (the old step 0) runs beside steps 1 to 4 and gates only their speed criteria.

## 4. Lessons from mx-llama.cpp (read 2026-09-30)

The user's gfx906 fork of llama.cpp built MTP, draft models, DFlash, DSpark, recurrent rollback and context checkpoints, and measured them on the same cards.
Read, not copied: each lesson below is taken as a rule or a gate, and llmx implements its own design.
Sources are commits of that fork, its notes (`tp-notes/research/`, at 2993afb7d1) and its development log for Qwen3.8-Flash-Next MTP.

| # | lesson | taken as | source |
|---|---|---|---|
| 1 | Verify rows computed by kernels chosen by the verify's width changed greedy output; verifying drafts that were all rejected reproduced it | verify rows are extent 1; synthetic all-rejected proposers are a standing test | f49ed86916; `qwen36-mtp-tensor-tps2.md`; 35B-A3B at 4 drafts in `mtp-deferred-prefill-default.md` |
| 2 | Restoring inside a multi-token verify changed the trajectory where the verify ran the recurrence otherwise than decode | the rerun and the verify run the decode's per-token recurrence | b4c3674d38 |
| 3 | Rollback tests that restored to the prefill boundary passed broken code; a generation-cycle test (decode, roll back from the new tail, replay, compare, repeat) failed from its first cycle | generation cycles, several sequences at once and the serving gate in steps 2 and 3 | development log, "bounded recurrent rollback - SOLVED" (2026-08-30); 93697608e |
| 4 | Every writer of recurrent state must share the reader's slot mapping, and every place a sequence is made, copied, kept or dropped must carry it; converting a subset desynchronised silently | slot roles live in `Sequence` and change only in `Model`'s history calls; kernels touch only their `StateView` slots | the same entry; 340504803, 968ca8e84 |
| 5 | A rollback armed for a later pass was overwritten by a second rewind, and output degraded later (a 728-character run of spaces) | `retract` takes effect at once | 432efe7705, 39a560407b |
| 6 | A failed decode left the snapshot ring advanced past unwritten state | slot roles commit at `end_pass`, and `abort_pass` restores them | ca51c15651, e5c09d548d |
| 7 | Replayed tokens after a checkpoint restore were verified again; batch-dependent logits on Vulkan rejected them and the request looped on one position | recomputed rows are never sampled again | 4b1f6f811c, a4770544b5 |
| 8 | Accepted drafts past an end token entered rollback and the statistics | kept rows end at the first end token or stop text | 31d304b92f |
| 9 | Speculative checkpoints serialized to the host took about 600 ms of an 825 ms round (6.2 t/s against 32.4 without drafts); on the device, 41.5 t/s | checkpoints and marks are device slots | 175b66c51f, 82bacc5475 |
| 10 | Per-token snapshots beat restoring and decoding again: Flash-Next MTP 29.8 to 42.4 t/s on a layer split | a rejected draft never runs the model again; decision 5 weighs rerun against snapshots | 7c5afc123d, 2ca450b71c |
| 11 | Rollback support slowed plain decode with no drafts (37.7 to 33.7 t/s with 4 snapshot rows forced) until single-token steps took the normal path | no mark without drafts; the k = 0 gate | `qwen36-mtp-adaptive-disable.md`, `qwen36-mtp-recurrent-single-token-fastpath.md` |
| 12 | Mirroring prompt rows to the MTP context through the host took 47.4 s of a 100 KB prompt; deferring them gained 15 to 28 percent of prefill | MTP context rows computed inside the target's pass | `mtp-runtime-recommendations.md`, `qwen36-mtp-process-timing.md`, `mtp-deferred-prefill-default.md` |
| 13 | Hidden rows read from the wrong device were garbage (about -2.7e36) or NaN on long prompts, and acceptance collapsed with no error | drafter inputs are the pass's own rows; a non-finite draft stops drafting; acceptance gated | `qwen36-mtp-tensor-split-mirrored-read.md`, `qwen36-mtp-adaptive-disable.md` |
| 14 | The MTP drafter had no reset, so a request's first drafts continued the previous request's hidden state | drafter state is the sequence's, reset, forked and retracted with it | development log, 2026-08-30 06:45; fc6b4a2ae2 |
| 15 | A drafter's checkpoint and the target's ended at different positions on reuse | in-model drafter storages are the same `Sequence`; a draft model's sequence forks or restarts beside it | 79a4eb0567 |
| 16 | A final-prompt snapshot made an identical prompt fast (12.6 to 2.0 s), but a divergent prompt then missed its uncached control | reuse only at a checkpoint over class-equal rows | `docs/development/staged-sequence-major-research.md` at d0b080eadc |
| 17 | Spacing eviction dropped the near-end checkpoint the next request resumed from | one checkpoint at S; eviction by donor age | 89722330a4 |
| 18 | Context checkpoints of DeepSeek V4's cache crashed a tensor split; with them off, drafting served | every storage kind's checkpoint, fork and retract tested on each placement it runs on | development log, 2026-09-14 23:22 |
| 19 | On DeepSeek V4.1 each verify row cost about 20 ms and acceptance fell 0.55, 0.27, 0.14 by position; one draft broke even | `draft_length` prices each row by the pass cost model and drafts 0 where it does not pay | development log, 2026-09-13 (DSpark n1 to n3) |
| 20 | Qwen3.6-27B-MTP Q8_0: 0.83 of drafts kept at 2 (+62 percent) and 0.70 at 4 (+72) on a layer split, +9 on a tensor split; 6 drafts slower, 8 changed output; 35B-A3B flat to +1.4; Q4_1 not exact | step 4 on the dense 27B first; the default depth from measurement | `qwen36-27b-mtp-path-matrix.md`, `qwen36-mtp-draft-depth-sweep.md`, `qwen36-a3b-mtp.md` |
| 21 | Adaptive depth was neutral with a draft model and cut 35B-A3B MTP from 57.3 to 32.2 t/s; disabling after one miss was too eager | one acceptance average a request, no fast adaptation | `adaptive-spec-depth.md` (6183cea399), `mtp-runtime-recommendations.md` |
| 22 | A graph whose shape followed the number of snapshots cost prefill 2.5 times (421 against 1047 t/s) | a checkpoint changes no kernel or dispatch shape, only a `StateView` slot | 2e740434ea |
| 23 | The reference server checkpoints 4 + ubatch and 4 tokens before a prompt's end, host-resident | S from the template, device slots | `tools/server/server-context.cpp` (`checkpoint_offsets`) |
| 24 | The MTP block's carried h started as stale bytes, so repeated requests drafted differently (228/140 against 226/141 drafted/kept) until it was zeroed at position 0; a zero h at any later position cut acceptance from 0.518 to 0.328 | the carried row lives in the slot pool and follows every history call; only a sequence's first row reads a zero h (section 7) | 017a5d3f8f, a186706304, 7393b6c88e |

## 5. Original order of work (2026-09-30)

Each step is a branch off main, landed as at most two commits, with every command byte-identical to main where the step's feature is off, and `llmx-split-check` bit-identical on the splits it runs.

| # | branch | brings | gate |
|---|---|---|---|
| 1 | `fix/server-row-class` | `Model::row_class`; `best_donor`, first admissions and take-backs compare classes by it, for every model (SERVER, Open gaps, closed) | `server-resume` and `server-passes-cpu` unchanged; a follow-up turn's ids equal `generate` on its full prompt, on Qwen3-0.6B and 8B Q8_0, CPU, one MI50 and a split; `tools/server_mix_check.py` |
| 2 | `feat/qwen35-checkpoints` (8c) | section 1's checkpoint, fork, retract to a checkpoint and failed-pass rules over KV and states (no mark yet), the one slot pool, `--state-checkpoints` and the fit, section 2's policy in the scheduler, `chat`'s checkpoint | `arch-qwen35`: a fork at a checkpoint equals a fresh sequence fed the same tokens bit for bit, alone and beside others, and over four CPU stages; retract and a failed pass back to a checkpoint; generation cycles that decode, retract from the new tail and continue, equal to never retracting, with four sequences at once (lesson 3); `server-resume`, `server-passes` and `server-passes-cpu` with hybrid donors; the `qwen35` component: a six-turn conversation, every turn's ids equal to `generate` on its full prompt, reused tokens growing each turn; `tools/server_mix_check.py` on Qwen3.5-0.8B, 9B and Qwen3.6-27B Q8_0 on one MI50 and the Radeon VII (0.8B and 9B); the use: time to first token of each turn of a 27B conversation reaching 8k tokens, against main, and the KV budget each fits |
| 2b | `feat/host-cache`, in two parts | section 2's host tier: (a) write-back, promotion, `--host-cache-bytes`, its owners and bounds; (b) message-boundary checkpoints | the exactness tests of the host tier above; per-turn time to first token, prompt tokens re-read, host bytes held and bytes transferred, and the inter-token latency of unrelated active requests, against main and the reference server with its checkpoints on, on Qwen3.8-27B Q8_0: a conversation reaching about 8k tokens, the same with an edited earlier message, and more conversations than the device tier holds |
| 2c | `feat/idle-reprefill` | section 2's idle re-prefill, both triggers | a follow-up continuing from re-prefilled rows equal to `generate` on its full prompt, bit for bit, on one device, a split and a placement with streamed experts; the job cancelled at every pass boundary; follow-up time to first token and tokens read with reasoning off against main and the reference server, and unrelated requests' inter-token latency while jobs run |
| 3 | `feat/spec-verify` | multi-row `step`, `mark` and the saved-row rerun, `infer::accept`, `spec::Proposer`, lookup, `spec::draft_length`, the round in `generate` and `chat`, `--drafter off\|lookup`, `--draft-max`, test-only synthetic proposers; qwen3, qwen3moe and qwen35 targets | the 2026-09-26 plan's step 1 gates, plus the hybrid fixture: synthetic proposers rejecting at j = 0, 1, 2 and k, every token and logprob equal to the run without drafts, greedy and seeded, on the CPU, one MI50 and the Radeon VII; drafts past an end token and a second retract before a pass (lessons 5 and 8); retracts repeated at intermediate positions of a long generation; a rerun that fails, injected |
| 4 | `feat/qwen35-mtp` | the embedded MTP proposer as section 7 plans it: the MTP layer indexed by token, its context rows in the target's pass, its carried row in the slot pool, the on-device draft chain, the output device on a split, `--drafter embedded` | section 7's gates: the 2026-09-26 plan's step 4 gates (identity on and off, a loaded drafter at k = 0 giving the logits of none, decode within 3 percent and pp512 and pp16384 within 2 percent at k = 0, acceptance within the margin of the exact reference build on Qwen3.6-27B-MTP and Qwen3.8-27B Q8_0), plus the history calls carrying the MTP rows, the assembled tiny reference and a long-context cell |
| 5 | `feat/spec-server` | steps 3 and 4 in the scheduler (section 3), after the layer split's final gate; the host tier (`Model::save_host`, `restore_host`) carrying an embedded drafter's carried row with the checkpoint slot it sits beside, which step 4 left to it, so a history promoted back drafts as one never evicted | `server-spec` CTest, `tools/server_mix_check.py` drafts on against off at P = 1 and P = S, `tools/server_load.py` at 1 to 64 users |
| 6 | `feat/spec-drafters` | sidecar sources, `spec::pair`, draft models, `llmx-drafter-pack` | the 2026-09-26 plan's step 2 gates |
| 7 | `feat/spec-dflash2`, then DSpark, then qwen4exp MTP | as the 2026-09-26 plan's steps 5 to 7 | theirs |

Step 2 is the first user of sections 1 and 2 and nothing in it is specific to chat; step 3 adds the mark with its first caller, and steps 3 to 7 reuse the owner otherwise unchanged.

## 6. Decisions (2026-09-30)

Each recommendation was agreed with a developer on 2026-09-30, with its clarifications written in, and the user approved them all that day ("design is settled, start").

1. **Checkpoint position.** At the largest block boundary at or below the stable prefix, a position whole in every storage, recomputing at most one of the largest blocks (64 tokens on Vulkan, 128 on the CPU; an estimated 0.2 s on the 27B), or at the exact position with a new op copying the partial KV block.
   **Recommendation:** the block boundary; the exact position only if a measurement shows the block matters.
2. **Checkpoint slots and flag** (the qwen35 plan's question 7). `--state-checkpoints N`, by default the fewer of `--max-seqs` and what fits in a quarter of the room after the live slots, 0 for none.
   **Recommendation:** approve, with that name.
3. **How a checkpoint is written.** The slice reaching c ends at c and its state goes into the checkpoint slot, at most one more pass boundary a request and no kernel change, or an in-kernel store at a named row with no cut.
   **Recommendation:** the cut, on the recurrence's global chunk grid, gated on time to first token; the named row only if the extra boundary measures there.
4. **A previous reply's rows on a follow-up turn** (step 1). The reply was computed as decode rows (extent 1) and the next turn's prompt holds the same tokens as prompt rows, which the kernels may compute otherwise (on Vulkan the row kernel against the tile past its crossover, on the CPU the decode dots against the prompt dots).
   - A, one rule: a fork never crosses classes, so a follow-up recomputes the reply's rows as prompt rows, about 1.3 s per 1000 reply tokens on the 8B on one MI50, and every server follow-up equals the CLI bit for bit.
   - B, today's reuse: fork the reply's rows by tokens; free, but a follow-up differs from the CLI in its last bits and can flip a greedy token (lesson 16 is that failure).
   - C, the class function decides: a fork takes the longest prefix of a reply's rows whose complete class (section 1) is proved equal to the prompt's, and recomputes the rest. No current model has decode and prompt classes proved equal, so C acts as A for replies until a backend proves one; it then becomes free with no scheduler change. Tests hold the threshold edges (a short prompt below a tile crossover) and per-device type overrides.
   - Scope: the Qwen3 and Qwen 3.5 and 3.6 templates drop a reply's reasoning, so a thinking reply's rows are never reused under any option; the cost falls on replies without reasoning and on text continuations. A hybrid model's checkpoint sits at S, before the reply, under every option.
   **Recommendation:** C, conservative: classes are separate unless proved equal; B is rejected, since its speed does not buy the exactness it gives up.
5. **Partial rollback of a recurrent state.** A rerun of the recurrence alone from the mark over saved inputs (at most k_max + 1 rows, about 16 MB of saved inputs a sequence on the 27B at k = 3, an estimated, unmeasured 1 to 2 ms a rejected round there, mostly reading and writing the 149.6 MiB state once), or a state snapshot after every verify row, (k_max + 1) x 149.6 MiB a drafting sequence on the 27B (748 MiB at k = 4). mx-llama.cpp's snapshot ring won against restoring and decoding the whole model again (lesson 10); the rerun does not decode the model again either.
   **Recommendation:** the rerun first; if it measures above 5 percent of a decode step, the alternatives are measured, never an inexact path taken. Marks, saved rows and their copies per pass slot are counted in the drafter's fit after the KV budget.
6. **Host tier for checkpoints.** **Recommendation:** not in step 2; measured once step 2 shows how often device slots evict a donor that a later turn wanted.
7. **Order.** 8c first (steps 1 and 2: checkpoint, fork and retract to a checkpoint only), then the verify with lookup and the mark (step 3), then the idle re-prefill (2c) and the host tier's whole-donor part (2b a), then qwen35 MTP in the CLI (step 4), the message-boundary checkpoints (2b b) after the host tier's own measurement without holding step 4, then speculation in the server after the layer split's final gate.
   **Recommendation:** approve; if MTP should reach the server before that gate, step 5 runs on today's round at one pass in flight and the gate reruns once passes in flight land.
8. **The rest of the 2026-09-26 recommendations** (its questions 3 to 6 and 8 to 19: the `draft.` namespace, gate thresholds, the Radeon VII gate, the reference builds, the V4.1 DSpark file and placement, drafter rows under reuse, drafter memory, DFlash, DeepSeek and qwen4exp MTP, the single-user comparison, draft models on the server, coupled drafting, the `--drafter` default); its question 17, the verify-slot pool, is replaced by the mark.
   **Recommendation:** carry them over as approved, each step checking again the assumptions it relies on; they are decisions, not measurements revalidated today.

## 7. Step 4: the embedded MTP proposer

Proposed on 2026-10-01 for review with a developer and the user's approval: how step 4 builds MTP for qwen35 on sections 1 to 3 and on step 3's code, changing none of their decisions.
Sources: the MTP block in [QWEN35](QWEN35.md); the user's mx-llama.cpp history (section 4, lesson 24 and the notes cited below, at `test/best-stack-mtp-20260902`, f2a54df595); vLLM's `vllm/model_executor/models/qwen3_5_mtp.py` and its EAGLE-family proposer `vllm/v1/spec_decode/llm_base_proposer.py` (main at 08e03df9, read 2026-10-01); and the GGUF headers of the MTP files on the Linux MI50 machine.

**The files.**
Qwen3.6-27B-MTP Q8_0 and Q4_1 and Qwen3.8-27B Q8_0 and UD-Q8_K_XL each hold one block, `blk.64`, of 15 tensors: `nextn.eh_proj` [10240, 5120], the three `nextn.` norms, and a full-attention layer with a dense FFN under the decoder layers' names; none has `nextn.embed_tokens` or `nextn.shared_head_head`, so the block reads the target's `token_embd` and `output`.
The Q4_1 file's block is Q8_0 throughout; the UD-Q8_K_XL's `eh_proj`, `attn_q`, `attn_k` and `attn_v` are BF16; the Qwen3.6-35B-A3B-MTP files' block is MoE with a BF16 router and shared-expert gate.
At Q8_0 the block's matrices take 430 MiB and the head 1.26 GiB, so a draft step reads about 1.68 GiB, 6.3 percent of a 27B decode step's weights; a context row reads only `eh_proj`, `attn_k` and `attn_v`, 63.75 MiB a pass, about 0.23 percent of a decode step and of a prompt row's multiply-adds; the MTP layer's KV is 4 KiB a token at f16.

**What a row computes.**
Row j of the MTP layer reads h(j-1), the target's row after `output_norm`, and t(j), at the target's rotary position j.
- A **context row**, one for every row a target pass feeds: u = `eh_proj` [RMSNorm(e(t(j)); `enorm`), RMSNorm(h(j-1); `hnorm`)], then `attn_norm`, K and V with the k norm and the partial rope, written into the MTP layer's KV row j.
  Attention, the FFN and the head are skipped: K and V depend on the layer's input alone, and nothing reads a context row's output (the user's history's KV-only replay, fa9c6ee0f2; vLLM pads with such rows).
- A **draft row**: the whole block, attention over the MTP rows 0 to j, the FFN, `nextn.shared_head_norm`, the target's head and the argmax, ties to the lowest id.
  Draft step m > 1 reads the previous draft as t and the previous draft row's output after `shared_head_norm` as h (vLLM's `propose` loop; the user's history after upstream 166fe29492).
- Row 0 reads a zero h (decision 1), as the user's history does since 017a5d3f8f.

**Owners**, each once:

| concern | owner |
|---|---|
| the block's metadata and refusals | `qwen35::read_config`, as today (one block at most) |
| the block's roles, planned only when a drafter is asked for | `Qwen35::plan` given the request, filling `ModelPlan::drafter`, a `LayerPlan` of `Part::draft` roles whose cache is KV and which carries one row a slot |
| the block's math | `Qwen35::draft_rows` (context rows) and `Qwen35::draft` (one draft row for each drafting sequence); the two norms, the concatenation and `eh_proj` in `blocks::nextn_input` beside the other shared pieces |
| the contract | `Architecture::draft_rows` and `Architecture::draft`, none by default; `Part::draft` |
| the MTP layer's KV | one more KV layer in the output device's storage, with the target's block table, length, fork, retract and budget |
| the carried row | E floats a slot on the output device, at the slot indices the state storages use, read at a pass's src slot and written at its dst slot; a sequence with no history reads a zero h whatever its slot holds, NaN included, as the state ops read a zero state; the h rows a mark saves sit in the mark's saved buffer, allocated, counted and released with the state layers' saved inputs by the same owner |
| context rows in a pass | `Model::draft_context` behind the last stage's submission, on the output device, so the head and its argmax wait for none of them; with the block loaded the final norm runs over every row the pass feeds into `draft_h`; its cost and the off and k = 0 byte identity are in the k = 0 gate |
| the draft chain | `Model::draft(seq, last, k, out)` in `model/history.hpp`, beside the other history operations |
| the proposer | `spec::Embedded` in `inference/spec.hpp`, whose `draft` calls `Model::draft` with the history's last token |
| two new ops | `Backend::argmax_rows` (ties to the lowest id, an id past the vocabulary where the best logit is not finite) and `Backend::embed` reading ids from a device buffer, on the CPU and Vulkan, refused at load by name where a backend lacks them; an invalid id is handled on the device: `embed` writes a zero row for it and never reads the table there, and `argmax_rows` gives an invalid id for every later step of that request, so one request's invalid draft neither reads out of bounds nor touches another request's rows |
| loading and the fit | `PlacementRequest::drafter` through `place_model` and `plan_model`, the placement deciding where the block's roles sit and the proposer none; the fit counts the block, an embedding copy only where no copy of `token_embd` is resident on the output device already (a tied head or the embedding there is reused, never adopted or counted twice), the MTP KV, the carried rows and the mark's saved h rows after the KV budget, or refuses with the numbers |
| the flag | `--drafter embedded` in `infer::spec::Drafts` (`inference/drafts.hpp`, filled by `cli/main.cpp`) on `generate` and `chat`, and on `bench --model`, which loads the block and runs its context rows without drafting (the k = 0 gate); a file without an MTP block refused, naming the file |

The round (`infer::generate`), `infer::accept`, `spec::draft_length`, `spec::Acceptance`, `Model::mark`, `Model::retract` and `Model::rerun` are step 3's and gain no MTP code; a proposer's own reads, its blocking and its settling stay deferred, since the MTP proposer keeps nothing of its own.

**One round**, history L, the carried row holding h(L-1), last pick y:
1. `mark(seq)`, as in step 3.
2. `Model::draft(seq, y, k, out)`: one submission on the output device takes the KV blocks of positions L to L + k - 1 in its storage and commits no length; draft row L reads the carried row and y, row L + m - 1 the previous row's normed output and draft m - 1; `argmax_rows` writes each draft id on the device and `embed` reads it for the next step; the host reads k ids once and keeps those before the first invalid one.
   The blocks it takes are taken and returned through the KV cache's owner like a pass's, so a failed draft, an allocation failure among them included, returns them though no length was committed.
   The rows it wrote lie past the committed length and are overwritten by the verify before anything reads them.
3. The verify, `Model::step([y, d1 ... dk])`: after the last stage, the context rows L to L + k, row L from the carried row and y, row L + i from the pass's h(L + i - 1) and d(i); the pass writes h(L + k) into the dst slot's carried row and, under the mark, saves the pass's h rows as `LayerPlan::saved` inputs.
4. `infer::accept`, then `retract(seq, n)`: the MTP rows past n go with the target's blocks, and the rerun that restores the recurrent state also copies h(n-1) from the saved rows into the live slot's carried row.

A round drafting nothing, a plain decode step and every prompt slice compute their context rows the same way, the first from the carried row, so the MTP layer always holds every row its tokens determine, as vLLM keeps its drafter's KV in step at K = 0.

**Rollback and reuse need no MTP code.**
The MTP KV is the target's storage, so retract, fork, reset and a failed pass treat it as one more layer.
The carried row is a slot's, so a checkpoint at c carries h(c-1), a fork at c reads it, a mark's rerun restores it, a failed pass returns to the mark's or the checkpoint's, and a reset returns it; lessons 14, 15 and 24 are the failures this rules out.
A failed draft pass changes no committed length, and the round's retract to L returns its blocks and the mark.

**On a layer split** the block runs on the output device, the last stage's on a pipelined split: the target's normed rows, the head and the carried row are there, so nothing crosses for drafting (lesson 13).
`token_embd` is adopted there too where the embedding sits on another device, 1.26 GiB on the 27B Q8_0, counted by the fit (decision 5).
The draft chain is one submission on that device; in the CLI the other stages wait for it, and in the server (step 5) passes in flight use them.

**Row classes.**
A context row takes its entry's extent, so a prompt's MTP rows are prompt rows and a reply's are decode rows, and a fork shares a donor's MTP rows under the rule that already shares its target rows (section 1); the block's matmuls choose kernels by extent as every op does.
Draft rows are extent 1 and never history.

**Gates**, beside the 2026-09-26 plan's step 4 gates in section 5:
- Identity: tokens and logprobs with `--drafter embedded` equal to `--drafter off`, greedy and seeded, through `generate` and `chat`, on the CPU, one MI50, a two-MI50 split and the Radeon VII (tiny fixtures there, since a 27B does not fit), on Qwen3.6-27B-MTP Q8_0 and Q4_1 and Qwen3.8-27B Q8_0; with the block loaded at k = 0, the logits of no drafter bit for bit.
- History: on the tiny MTP fixture, the drafts and draft logits of a sequence forked at a checkpoint, of one retracted at every position of a generation cycle, of a reset one and of one continued after a failed pass equal those of a fresh sequence fed the same tokens, bit for bit, alone and beside others and over four CPU stages; a first pass whose slot holds NaN reads a zero h; a draft past the vocabulary or not finite ends drafting for its request.
- The two ops: NaN, infinity, an invalid id and ties in one request's row beside a valid request, which drafts as it does alone, the invalid one reading no table row; a draft's block reservation failing, part way through a block and at an allocation, returning every block it took.
- The block's math: the tiny fixture's draft logits at steps 1 and 2 against the assembled HF reference (decision 7), within the F32 bounds, from prompts of one and two tokens, so row 0 and the first carried row are both reached, and from longer ones.
- Acceptance: per position at `--draft-max` 1 and 3 on a fixed prompt set, within the margin of the reference build (decision 8), on Qwen3.6-27B-MTP Q8_0 and Qwen3.8-27B Q8_0, with the counts and denominators of every position kept; a draft length above 1 is what checks the h of step 2.
- Rollback: the user's history found rollback the main cost of MTP, so a round's rollback is timed on its own on the 27B Q8_0 on one MI50 and a two-MI50 split: a partial rejection (the mark's rerun of every state layer over the kept rows, the MTP rows' retract and the carried row's copy) at most 2 percent of a decode step, a full acceptance and the mark itself no measurable cost; timed as completed work, queued device execution and synchronization included, not host submission alone, against a decode step at the same placement, precision and clocks, at every rejection position with the kept prefix's length recorded, so a cheap short rerun cannot stand for the long one; if the rerun misses, it runs as one submission over every state layer, fused inside the mark's saved-state and rerun owner with its failure and history checks kept, before step 4 merges.
- Speed and memory: decode at the default depth against off and against the reference build with its MTP, on one MI50 and a two-MI50 split, with the memory the block takes; at k = 0 decode within 3 percent and pp512 and pp16384 within 2 percent; and one cell after a 16k-token prompt, since vLLM reports acceptance falling with context and decode slower with MTP from 16K (its issue 47602, Qwen3.6-27B: 0.935, 0.829, 0.715 by position at 2K against 0.721, 0.512, 0.395 at 30K; decode +129 percent at 2K, -14 percent at 16K).
- The use: a measured decode gain on the dense 27B, or it does not merge.

**Decisions**, each with options and a recommendation:
1. **Row 0**, which has no h(-1).
   - A: a zero h, attended like any row, as the user's history does; no kernel change; the acceptance gate's reference computes the same function.
   - B: a first row in the attention view, so the MTP layer attends rows 1 to j as vLLM's does; a bound in the CPU attention and the three Vulkan attention kernels.
   **Recommendation:** A; B only if the acceptance gate misses at short prompts.
2. **Rotary position** of row j: the target's j (the user's history), or j - 1 (vLLM, and the qwen35 plan's earlier text); rope is relative, so the scores differ only in rounding.
   **Recommendation:** j, reusing the pass's positions with no shifted list; this replaces "rotary position i - 1" in the qwen35 plan.
3. **The carried row.**
   - A: a row a slot on the output device, carried by the slot pool's history calls.
   - B: a row a sequence outside the pool, with its own reset, fork, checkpoint and retract code, which is how lessons 14, 15 and 24 happened.
   - C: none, recomputing the row before a fork as vLLM recomputes the last block on a prefix hit (its issue 38182: the hit rate fell from about 92 to 71 percent), which a model that keeps a state cannot do without a checkpoint a block earlier.
   **Recommendation:** A.
4. **The draft chain.**
   - A: one submission of k steps on the device, with `argmax_rows` and `embed` from device ids.
   - B: a host loop, one wait a step; the user's history measured about 12.3 ms a call of up to four steps on six MI50s, and an h fetch of 46.6 ms against 3.2 ms of draft decode on a tensor split.
   **Recommendation:** A, as the 2026-09-26 plan approved.
5. **The embedding on a split's output device.**
   - A: `token_embd` adopted there as well, counted by the fit.
   - B: embedding rows crossing with the residual for context rows, and a host lookup and upload for every draft step.
   **Recommendation:** A.
   A block drafter's stage 0 apart from the head takes A only beside the head; between the embedding's device and the head's it reads the embedding's table there instead, its rows crossing to it (section 9), so a ten-device split fits DeepSeek-V4.1-Flash with DSpark.
6. **Depth.**
   One `--draft-max` default for every drafter, 3 today; the user's history found the 27B Q8_0's best at 2 to 4 on a layer split (+52.6 to +89.6 percent, 0.867, 0.676 and 0.511 kept by position at 3) and output changes at 8 from its kernels, which extent-1 verifies rule out here.
   **Recommendation:** sweep 1 to 4 on the 27B Q8_0 on one MI50 and a split and keep one default, chosen from the workloads' tradeoff with every depth's results kept; a default per drafter only if the evidence asks for it.
7. **The assembled tiny MTP reference** (the qwen35 plan's question 11): HF drops `mtp.*`, so HF's own full-attention `Qwen3_5DecoderLayer`, with the fc, the three norms and the head written around it in the reference environment, run on the tiny fixture with an MTP block.
   It is labelled an assembled HF reference, not HF's own MTP; its packages, code and fixture are pinned, and it holds each convention on its own: the concatenation's order, the target's h after `output_norm`, the h of step 2 after `shared_head_norm` and the rotary position; step 1 alone does not qualify the chain.
   **Recommendation:** approve; it is the only check of the block's math against an external reference.
8. **The acceptance reference build**: the user's mx-llama.cpp family at `test/best-stack-mtp-20260902` (f2a54df595), which holds the post-norm h (166fe29492) and the zero carrier at position 0 (017a5d3f8f); the June notes' figures used the pre-norm h and are history.
   Before measuring, the exact commit, build, flags, model files and prompts are frozen and recorded, and no other reference is chosen after a miss.
   **Recommendation:** approve, the margin read as 5 percentage points of acceptance at each position, with counts and denominators kept.
9. **Scope.**
   Step 4 is the CLI and the dense qwen35 files; the qwen35moe block runs through the same code with the MoE FFN and is gated once the 16-bit branch reads its BF16 router (the user's history measured the 35B-A3B flat to +1.4 percent on a layer split); the server is step 5; the sidecar form the qwen35 plan's step 9 named moves to step 6 with the other sidecar sources.
   None of the three is marked supported from the shared code alone, only once its own gate passes.
   **Recommendation:** approve.

A developer reviewed this section at 26c40e54 on 2026-10-01, agreed with the owners and the nine recommendations, and asked for the amendments now written in: invalid drafts handled on the device before the next embedding read, the draft's blocks returned through the cache's owner on failure, a resident embedding reused, the carried row's saved rows with the other saved state, one- and two-token prompts and each convention held by the assembled reference, and the reference build frozen before measuring with the margin in percentage points.
The user approved it on 2026-10-02 ("Mtp is yes if xdev accepted").

## 8. Lookup ahead of a model drafter

Agreed in design on 2026-10-11 and 2026-10-12 from the lookup match profile and the draft cost profile (`docs/STATUS.md`), the owner having approved building it: where a request's own history already holds what comes next, that is the draft, and the model drafter is not run that round.

**The rule** (`spec::lookup_first`, the one owner; `infer::generate` and `Scheduler::propose` call it and hold no match rule of their own):
- A proposer that runs a model, the embedded drafter or a draft model, stands behind lookup where the commands make it so (`Proposer::after_lookup`, which `Drafts::attach` sets and nothing else), that is where `--drafter` lists `lookup` first (`lookup,embedded`, `lookup,PATH`); `embedded` and `PATH` alone draft from the model only, `--drafter lookup` drafts by the same rule and, where no match convinces, from the latest occurrence of the last three tokens, and `--drafter off` drafts nothing.
- One depth a pass serves both sources (`spec::draft_depths`): a draft of the history is cut to the depth the price gives its request, its rows priced like any and its chances from lookup's own record, with no chain charged.
- Each round, for each drafting request: if the last `Lookup::kConvincing` tokens of its history, its prompt and its reply so far, occur earlier in that history, the tokens after the occurrence whose match runs back furthest, the latest of equal ones, are its draft (in a 44k-token file copied back, the latest repeat of eight tokens often continues elsewhere: an offline replay of one took 839 verifies with the latest occurrence and 729 with the furthest), up to the count `spec::draft_length` allows, and the request is left out of the proposer's batch; an occurrence that reaches the history's end goes on into its own draft, as a repeating run does.
- Otherwise the proposer drafts for it as before.
- The verify, `infer::accept`, the mark and the retract are those of section 3, so ids, draws, log-probabilities and ends are those of the run without drafts whatever was drafted.

**An acceptance a source** (`spec::Record`): a verify counts in the acceptance of the source that drafted it, so a resting proposer does not stop a history that convinces, and lookup's misses never rest the proposer; the tokens one source's verifies generate count down the other's rest.
The history's own drafts keep four acceptances, by the length of the match at the draft's start (`match_bucket`): 8 to 15 tokens, 16 to 31, 32 to 127 and 128 or more, the match found by extending the eight-token occurrence backwards in the same walk; each prices and rests apart, weighed in the server with the server's acceptance of the same bucket.
An unpriced history bucket starts with the estimates of the nearest shorter match that has priced drafts (`spec::Record::seed`).
For example, the first match of 128 or more tokens can use the estimates for matches of 32 to 127 tokens.
The request and the server count the shorter match's drafts only in their original bucket.
On the match profile's 30 prompts on Qwen3.8-27B Q8_0 (greedy, 400 tokens, kept shares computed from the replies' ids, 2026-10-23), a match of 8 to 11 tokens kept its 16th draft 0.25 of the time and one of 32 or more 0.82; modelled for a request alone at the measured verify costs, the three gave code edits 77.7 tokens a second at a cap of 31 against 71.3 with one acceptance (docs/STATUS.md).
Until 2026-10-30 the buckets ended at 32 or more, the walk going back no further: on production's Qwen3.8-Flash-Next 2x2 one 225k-token chat's reply kept that bucket's drafts 0.996 to 1.0 a position and drafted to 63, and the same chat sampled again kept them about 0.97 and stopped at 12 to 26, the price being right for the mix. On a Qwen3.6-27B-MTP Q4_1 code edit, matches of 32 to 127 tokens kept their 63rd draft 0.69 of the time, of 128 to 511 0.94 and of 512 or more 0.96 (docs/STATUS.md), so a verbatim copy now prices apart from a short coincidence, and the two long ranges, which price alike, share one acceptance.
The price (`spec::draft_depths`) charges a chain's steps only for requests whose drafts a chain gives.
A block drafter's chains are charged once whatever their depth, as a pass of several requests measures them: eight DFlash2 chains on Qwen3.8-27B took 27.7 ms for one draft each and 45.0 for five, which five steps of one priced at 88.4 (docs/STATUS.md).

**The constant** is in tokens, so it means the same on any hardware: `kConvincing` is 8.
Over 10338 reply positions of 30 prompts in six kinds (Qwen3.5-4B Q4_K_M, greedy), a match of 8 or more was wrong at its first token 4 percent of the time, of 3 or more 16 percent and of 1 or more 45 percent; it covered 79 percent of the positions of code edits and under 3 percent of prose.
What hardware changes is what a skipped chain saves, not whether the rule loses: the draft it puts in a chain's place is kept more often than the model drafter's first position.

**Not built:** a kept source position after a hit (the scan is one backward walk of the history, measured before any cursor is added); a deeper default `--draft-max`, which on production's Qwen3.8-Flash-Next gained 60 percent on code edits at 15 while Qwen3.8-27B Q8_0 on one MI50 slowed its chat kinds by 4 to 9 percent there against 3, even with `generate` priced as the server and depths only at the plateau ends of the decode builds, both measured on 2026-10-24 and not built (docs/STATUS.md); a lookup continuation after a model draft and a probe after a refused one (the next step, measured first); candidates verified as a tree; lookup across requests, since one user's text must never shape another's timing.

## 9. A drafter of a block: DSpark

DeepSeek-V4.1's DSpark ([DEEPSEEK4](DEEPSEEK4.md), section 4.7) is an embedded drafter whose one call gives a block of drafts a sequence, read from the layers' taps rather than from the target's final rows, and whose cache is a window ring in a state slot.
It drafts through the round of section 3 and the embedded proposer (`spec::Embedded`) unchanged; what it adds to the runtime is general to any drafter of its kind.

- **A block a call.** `ModelPlan::draft_block` is the most drafts one call gives, 0 for one; `Model::draft` keeps its loop of calls, each giving that many drafts a sequence, so an MTP chain runs as before while a block drafter fills its block in one call.
  The ids and logits keep their layout, draft i of sequence p at row i * R + p, and `DraftStep` gives a call its count (`ids`) and that stride; the chain's rows, positions and buffers and the fit round k up to whole calls (`draft_calls`, `Model::draft_span`).
- **The bound it defines.** `spec::Proposer::block` is the most drafts one chain gives, the embedded proposer's from `Model::draft_block`, unbounded for every other proposer and for a drafter of one draft a call; `spec::draft_length` takes it as one more bound beside the pass's columns, so a block drafter never asks past its block while an MTP chain keeps the bound of the pass's mark rows.
  A draft of the history ahead of the proposer (section 8), and the rest of a long draft in `generate`, take no block bound.
- **The rows a chain writes.** An embedded drafter's chain writes its rows after the history (`Model::draft_span`): k rounded up to whole calls of its block, each with its anchor row, or for DSpine, which cuts its block to the chain, k and the anchor; a batch's chain takes its longest ask's rows for every ask, so the scheduler leaves out of the chain an ask whose room cannot hold them, and that ask decodes plainly in that pass. `spec::Proposer::fit` (`Model::draft_fit`) lowers a count from `spec::draft_length` to the most whose rows fit in the positions the history leaves, so near the end of the context a DSpine chain drafts fewer and a whole DFlash block that no longer fits drafts none, rather than the chain being refused.
- **Its cache.** A drafter whose plan keeps entries takes one more state layer on the head's device instead of a KV layer, so slots, checkpoints, forks, parking and the host and disk tiers cover it as they cover a trunk layer's; `settle_cache` gives it the plan's cache type with the layers'.
  A draft call reads the slot the history's last stage left and writes its rows past the history into the live slot, which the verify writes again, and takes no KV rows.
- **A prompt's context rows inside the window.** A drafter whose drafts read only the context rows of the last `ModelPlan::draft_window` positions, DSpark's window rings, has `Model::prefill` clear `BatchEntry::context` on a prompt's slices that end that far or more before the prompt's end and before its kept state, and a pass of such slices alone runs no context call.
  With stages apart, each context call puts a device-side wait for the head's last stage into the stages' streams ahead of the next slices' trunk work there, which cost DeepSeek-V4.1 on ten MI50s about half its prompt rate; the last slices still run it, behind every slice's trunk work. The server's prompt slices keep every row.
- **No carried row.** `carries_row` holds where the drafter's context rows read the target's normed row before each row (`ModelPlan::draft_h` nonzero), as MTP's do (section 7); the carried row, the zero row, the rows a mark saves, the rerun's restore of them and the fit's count follow it, and a model whose drafter carries none may rewind its entries by length as it does without a drafter.
- **Taps.** The context rows read the streams entering the tap layers, which a tap layer's mixer writes into a plane of an arena slot a tap; that slot is carried (`ModelPlan::Carried`) from the layer after the first tap, the first before which its rows are written, so a layer split carries it only across the crossings that follow.
- **Pairing.** The target's registry entry normalizes every drafter file (`normalize_drafter`), so DeepSeek-V4.1's rewrites a `dflash` sidecar into the target's blocks, and the pairing admits the drafter's own keys under the architecture's `nextn.` prefix, which `join_blocks` carries into the joined header.
- **On a tensor group** a block drafter's call runs in parts: `ModelPlan::draft_sums` parts that each end in a sublayer's partial rows, which the group sums over the call's rows, then a part a draft that ends in each member's candidate, which the group picks from, so each draft's input is the pick before it.
- **Stages apart from the head.** A drafter that declares stages (`LayerPlan::stages`) has each placed by the split's one fit (docs/src/model-layer_split.md), whole beside the head whenever it fits there, and the runtime runs each where the fit put it (`Placement::draft_device`): a stage's roles on the stage's device, the rest with the head.
  The gather of the embedding table stage 0 reads first runs on stage 0's device where it sits beside the head or the embedding, or where a tensor group splits the table, the fit counting a copy beside the head apart from the embedding and where the table is split; a stage 0 between them holds none, and the embedding's device gathers its rows, which cross to it (`Model::draft_table_device`, decision 5 of section 7).
  Each device holding a stage keeps one more state layer of the drafter's shape, written only in its stages' rings, under the slot ids every device shares.
  A context call runs its first part on the head's devices, whose rows (`ModelPlan::draft_rows_x`) cross once to each other device holding stages, then each stage's part there; a draft call runs its parts in spans of one device each, the step's rows (the residual and `ModelPlan::draft_carried`) crossing where the device changes, and each step's last picks crossing from the head as the next step's input ids (`ModelPlan::draft_ids`) on the device that gathers stage 0's rows, the first step's written there; where that is the embedding's device, the gathered rows (`ModelPlan::draft_rows_x`) cross on to stage 0's, all of it queued on the devices behind the crossings.
  Every crossing is the pass's own, a copy into the sender's handoff buffer and a take behind a device-side wait where the backend serves it, otherwise the host's wait for an already submitted sender and its write, as a CPU device takes it; nothing waits on the host that one device would not.
  While stages sit apart, or a device runs several stages, each device's recording takes a lock of its own (`Model::Recording`), after the context lock where both are, around each span that records and submits and never across a wait for another thread: a stage's thread, the chain on the head stage's thread and the stage items on that device record there one at a time, which needs a pipelined split, or one whose stages record off their own devices only on a device that runs no mixer, head or drafter table, as on the CPU that holds the experts under `--cpu-moe`.
  A chain on the head's devices holds their locks from its first id write to its submit, since a copy item of the first stage on those devices records there from that stage's thread.

## 10. The drafting set

Every drafter is measured on the same three prompts, whatever it is: an MTP head, a DSpark block, a DFlash drafter, a draft model or the history's lookup, on every model it drafts for.
The prompts are fixture files in `tests/data/drafting`, kept byte for byte (their `.gitattributes` turns off line-ending conversion), and `tools/drafting_set.py` holds the SHA-256 of each and refuses a file that differs:

| Prompt | File | The request | Qwen3 tokens | SHA-256 |
|---|---|---|---:|---|
| hard | `hard.txt` | write the next section of an encyclopedia article, given its opening: lines 15 to 28 of `tests/data/wiki.test.raw`, the start of the Du Fu article of the wikitext-2 raw test split; the reply is new text, hard to predict | 1366 | `1e7ae9363da5c59f9fe43a4372f9804b60fe6fe27d46071eac6e934683d6c78c` |
| medium | `medium.txt` | explain, in steps, how a bike-share system rebalances its stations, from operations notes in the prompt; the reply is new prose that partly restates the notes | 1081 | `6ff3b2e04b925c523bfe205fb035ca1fbd60cc6cb7eca9c7ef4f6c087a4f70b6` |
| easy | `easy.txt` | rename one variable throughout a 110-line Python file and reply with the whole file; most of the reply repeats the prompt | 989 | `8c17d07b675dfbb60ae4c3534f08fda800a63022921b96e93c4e998576e57173` |

Each prompt is one user message through the model's chat template, as a user sends it; the token counts are Qwen3's tokenizer and template, Qwen3.6's give 1363, 1095 and 1065, and other families give other counts of the same bytes.
Each renders through the chat template of every family llmx runs, `qwen3`, `qwen35`, `qwen4exp`, `deepseek4` and `minimax`, and raw, checked on 2026-11-17 with each family's template from its GGUF file; the raw path (`--path raw`) is for a model without a template, and results name the path they used.
A template that reasons first, as Qwen3's and Qwen3.8's do by default, puts its reasoning in the reply, as it does for a user, so the results are the model's as it runs.
Every run decodes greedily up to 512 tokens and stops at the end of text, so a reply is the text a user gets; both arms generate the same tokens, which the driver checks.
Raw, the article's opening was a poor hard prompt: Qwen3-0.6B continued it greedily into a loop of one repeated sentence after about 200 tokens, which a lookup drafter predicts perfectly, so the hard prompt asks for new text instead.

The hard prompt's article text is wikitext-2 (Merity, Xiong, Bradbury and Socher, "Pointer Sentinel Mixture Models", 2016), drawn from Wikipedia and licensed CC BY-SA 3.0 as the whole corpus in `tests/data/wiki.test.raw` is; the slice keeps that license and this attribution, apart from the MIT license of llmx's own code.
The requests, the medium prompt's notes and the easy prompt's file were written for llmx and are under its license.

**The driver.** `python tools/drafting_set.py --exe build/llmx --model M.gguf --drafter lookup,embedded --draft-max 3 --repeats 2 --json out.json` runs each prompt with drafts off and with the drafter given, as fresh greedy `llmx generate` runs alternating off, on, on, off; `generate` flags given after a `--`, such as the device and the dtype, go to both arms.
Each run's stderr goes on to the driver's, so the sum forms a tensor group timed and the fit stay beside the result.
For each prompt it prints one table: prefill and decode tok/s of each arm, medians over the repeats; the drafts fed and kept and the acceptance, kept over fed, from the `drafts kept:` and `own drafts kept:` lines of `--verbose`; the tokens a decode pass gives, the tokens after the first over the passes that gave them, which is 1 without drafts; and whether every run's greedy ids equal the first run's without drafts, the correctness witness, a difference failing the run.
Development runs may take one prompt (`--prompts easy`); final and gate results report all three.

**The rule.** A drafter must not lower prefill: the drafting arm's prefill tok/s stays level with drafts off, beyond the spread of repeated arms, on all three prompts.
A prefill change must not lower drafting decode: a change to the prompt path is measured with the drafter on as well, and its decode tok/s on the three prompts stays level with main's.

## 11. DFlash drafters beside a qwen35 model: DSpine

A DFlash drafter is a small dense model that drafts a block of tokens in one call from the hidden states of a few target layers; DSpine (Zhang et al., arXiv 2609.36173) adds causal attention inside the block, a code bridge after every layer and a serial refinement of the last bridge write.
The first file is Qwen3.8-27B-DSpine-b16 (`dflash` architecture, 5 layers, block 16, window 8192), drafting for Qwen3.8-27B (`qwen35`, which also carries an MTP block); the official code is the reference (github.com/Tencent/DSpine, its dspine_mlx model, bridge and propose modules).
The drafter runs beside a qwen35-family model on one device or the CPU, as the plan reviewed on 2026-11-22 laid it out, and whole on a tensor group's first member ("On a tensor group", below); the state is in docs/STATUS.md, DSpine drafters for qwen35.

**The math, as the reference computes it.**
- Context rows: the residual entering target layers 2, 17, 32, 47 and 62 (`dflash.target_layers`, the outputs of HF layers 1, 16, 31, 46 and 61) side by side, through `fc` (5 x 5120 to 5120) and `enc.output_norm`; each drafter layer keeps K = k_norm(W_k c) roped at the row's position and V = W_v c.
- A draft call: the block is the last token then `tokenizer.ggml.mask_token_id` at the next B - 1 positions, embedded with the target's `token_embd`; each of the 5 qwen3 layers attends to the context rows of the last 8192 positions before each query and to the block causally.
- The code bridge after layer l: `raw` the layer's output, `rms` its root mean square, codes, the unit-length `read_l(raw / rms)` times sqrt(C), with row 0 replaced by the anchor's codebook row times sqrt(C), then `[q|s|v] = codes . [gate; pred_gate; prev]`, `msg_t = sigmoid(q_t + s_{t-1} + b) * v_{t-1}` and `out_t = raw_t + rms_t * write_l(msg_t)` for t >= 1; the next layer's input norm, or the final norm, follows.
- Drafts: the target's output head over rows 1 to B - 1 and their top 16 ids; then for row t and each predecessor candidate j (the anchor for row 1, row t - 1's candidates after it) the last write again with the exact code of j.
  Greedy scores are `head_k . (norm_w * (raw_t + rms_t * write_5(msg_tj)))`, the final norm being a positive scale per j that leaves the argmax alone, and the chain starts from predecessor 0 and takes each row's best candidate given the one before.
- Causal attention in the block means a block of B rows gives the same first rows as a longer one, so a call of fewer drafts is a prefix.
  A chain therefore runs a block of its longest ask's drafts and the anchor row (`Model::draft_begin`), not the file's `block_size` rows.

**Where it lives.** `src/model/arch/dflash.hpp`, beside `blocks.hpp`, owns the sidecar's checks and configuration (`check_sidecar`, `normalize_beside`, `read_config`) and its graph, `dflash::Drafter`: the roles, the context rows and the block call with its bridge (`plan`, `rows`, `draft`) over the target's roles and arena. `qwen35`'s three drafter overrides (`plan_drafter`, `draft_rows`, `draft`) call them when the paired drafter is a DFlash sidecar and not the file's MTP block; qwen35 itself writes the taps and marks its tap layers (`plan_dflash`).
DSpark's stages are DeepSeek trunk blocks and stay in `deepseek4`; the generic head of its sidecar check (the `dflash.` keys equal to the target's but its own, the mask token required) is `dflash::check_sidecar`, which DSpark calls.

**Pairing.** qwen35's registry entry gains a `normalize_drafter` that rewrites a `dflash` sidecar's tensors under a `dflash.` namespace and its keys under `qwen35.dflash.`, and `pair` returns the joined kind for it before the test for MTP blocks.
One embedded drafter of each kind: an MTP file beside a file that carries MTP stays refused, a DFlash file beside a joined one is refused, and a DFlash file beside the file's MTP block takes the plan's one drafter, the MTP block's roles left unplanned; without `--drafter PATH` the file's MTP drafts as before.

**Its cache.** Five KV layers rather than a window ring in a state slot: about 168 MB a sequence at f16 for the 8192 window would be copied by every mark, checkpoint and fork, where KV is paged and owned by the history, and a rewind is a truncation.
The drafter's K and V take 8 heads of 128, as wide a position as the target's 4 of 256, so a tensor group member's share fits the plan's KV shape; the runtime gains a drafter plan of several KV layers (`ModelPlan::draft_kv_layers`) and a window on `KVView` (`KVView::window`, each row's own bound, since the reference masks per query and the block's rows share one view), read by the CPU backend behind `Op::attention_window`.
The rows a verify feeds past the kept ones are written again by the next pass's context rows, as the MTP block's are, and a draft call's block rows sit past the history's length and are never kept.

**On a tensor group.** The drafter runs whole on the group's first member at a draft width of 1 (`Model::draft_members`, `drafts_whole` in `src/model/architecture.hpp`): its weights, its head and its KV layers are held there alone, and a draft call takes no sum.
Its taps need no crossing, since the group's sums leave the residual whole on every member; the first member holds a whole copy of the head beside its share of the target's.
Not chosen first: the five layers sharded as the target's dense layers are, ten sums a call, with the head's vocabulary rows split and the top candidates picked across members.

**Ops.** The block's ops are `topk_rows`, `matmul_at_ids` (the dot of each row with listed rows of a weight, `scores[r][k] = x[r] . W[id[r][k]]`), `unit_rows`, `sigmoid_gate_rows` and `chain_pick`, each named by what it computes and none with a part form for a group yet; the predecessor codes are `embed_ids` on the codebook and the rest are existing matmuls.
The official precomputed tables (`TG`, `TSV`, products of the head and codebook with the bridge matrices) are not used: they are a second, derived precision path of about 1.5 GB.
The chain walk over the 15 x 16 x 16 scores is `chain_pick`.

**Gates.** Greedy output identical to drafting off on CPU, one device and the tensor group of four MI50s at int8, then the drafting set (section 10) against plain, lookup and the embedded MTP on Qwen3.8-27B Q8_0.
Correctness of the drafter is held by a numpy port of the reference code over the original BF16 weights, fed the same tap rows, giving the top 16 and the drafts per row; the tap index is checked against HF hidden states.

**DFlash2 (plan table step 7).** Qwen3.8-27B-DFlash2 (`dflash`, 5 layers, block 8, window 2048, taps 6, 20, 34, 48 and 62) runs through the same owner with three differences, chosen by its `dflash.selector_rank`.
- Attention inside the block is non-causal: each block row sees every block row and the context positions above its own minus the window, the window still counted from the row's own position (`KVView::window` on a non-causal view).
  A DFlash2 sidecar with `dflash.attention.causal` true attends causally inside the block instead, each block row seeing the block rows up to its own; one with a `dflash.logit_scale` other than 1, or a `dflash.rope.dimension_count` short of a head, is refused.
- A dynamic two-tap convolution within the block around each attention and feed-forward: `dyn = conv_proj(x_norm)` gives a coefficient per 16 channels, tap and side, and side s maps row r to the sum over taps t <= r of `(base[s][t] + dyn[r][s][t]) * in[r - t]`; side 0 feeds q, k and v (or the feed-forward), side 1 the attention output (or the feed-forward output) before the residual add (`Backend::tap_weighted_rows`).
- No code bridge: a selector of rank 256 scores, for each draft row, its head's top 16 after each of the previous row's (the anchor for the first) as `(prev[i] * gate) . next[j] + logit[j]`, `gate = selector_hidden . h` of the final-normed row, which `matmul_at_ids` computes with a weight row a group and the candidate's logit added, and `chain_pick` walks.
The reference's walk can also stop below a probability floor; llmx drafts the whole block.
The block's ops and the non-causal window run on the CPU, the GPU core (ROCm and CUDA) and Vulkan, whose window builds read a non-causal row through the block's last row.

**DFlash.** z-lab's DFlash drafters (github.com/z-lab/dflash, `dflash/model.py`; Qwen3.6-35B-A3B-DFlash, 6 layers, block 16, window 4096 on the first five layers, taps 2, 7, 12, 17, 23, 28, 33 and 38) run through DFlash2's block without its convolution and selector: each draft is the argmax of the target's head over its final-normed row (`argmax_rows`).
- Each layer attends as its type gives it, the drafter's views carrying the first layer's causality and window and a layer that differs attending through copies that carry its own (`KVView::causal`, `KVView::window`); a layer over all positions makes every prompt row a context row (`ModelPlan::draft_window` 0).
- The converted GGUF has no `attention.causal`, and z-lab's code makes a layer of a config without `is_causal` causal over its window and non-causal over all positions, so llmx reads the five windowed layers as causal and the last as non-causal; the code the checkpoint shipped with (April 2026) ran every layer non-causal without a window, which a file with `dflash.attention.causal` false gives.
- A non-causal windowed row of the reference also sees no block row a window or more ahead, which llmx's view does not cut; the two differ only for a block longer than the window.

**Beside qwen4exp.** Qwen4-35B-A3B's causal DFlash2 sidecar (5 windowed layers, `target_layers` 20 to 36 counted as qwen4exp's 0-based decoder layers) pairs with a qwen4exp file through the same `normalize_beside` and drafts through the same `dflash::Drafter`, in place of the file's MTP block ([qwen4exp](src/model-arch-qwen4exp.md)); the state is in docs/STATUS.md, DFlash2 for Qwen4.
- qwen4exp's residual is four hyper-connection streams, so its tap is not the residual: it is the attention-side mix of the streams entering the tap layer, the one row of the model's width that the layer's attention or GDN block reads, which the mixer copies into the layer's plane after its injection.
- The drafter's rope follows the target's three tables (two of rope and one fixed zero row), and the sidecar's own `context_length` is ignored, the target's context bounding the drafter's.
- `tests/fixture_dspine.py` holds the mix of llmx's streams to the HF reference's captured mixed input and writes the golden `tests/data/qwen4exp_dflash2c.json` beside the tiny qwen4exp HF reference; on the real files the drafted ids equal the plain ones at tensor width 2 (docs/STATUS.md has the timing).

## 12. DFly2: a DFlash drafter of DeepSeek-V4.1 with a correction

DFly2 (AngelSpec, `dfly2` = DSpark without its Markov head) drafts a block of 6 for DeepSeek-V4.1-Flash: 3 trunk-shaped stages over the mask token's rows, then a correction that runs serially over the drafts before the target's head.
The files are DeepSeek-V4.1-Flash-DFly2-MXFP4-Q8_0.gguf and -BF16.gguf, a `dflash` sidecar like DSpark's; llmx pairs them with the target and drafts with them on the CPU and on devices, on one device or a layer split.

**The math, as `tools/dfly2_reference.py` computes it** (numpy, float64, checked against AngelSpec e02ea36's torch modules to 2.5e-6 with the same drafts).
- The block: slot 0 holds the anchor y, slots 1 to 5 the mask token (`tokenizer.ggml.mask_token_id`, 128799), at positions anchor to anchor + 5; slot k predicts the token k after the anchor, and drafts come from slots 1 to 5.
  Slot 0 alone adds `fusion.gate * fusion.eh_proj([fusion.enorm(E(y)); fusion.hnorm(h)])`, h the target's final-normed row before the anchor.
- Each stage is a trunk block with the window alone, its mHC of 4 copies in a shifted order: the attention reads the copies collapsed by the previous sublayer's pre weights (the block input first), the feed-forward the post-attention copies collapsed by the attention's pre weights; the last collapse goes through `output_norm`.
  Every norm's epsilon is 1e-20, the rope DeepSeek-V4.1's YaRN over the last 64 channels at base 160000.
- Stage i attends, non-causally over the 6 block rows, to the context of target layer `dflash.target_kv_layers[i]` (28, 32 and 36): that layer's window rows, then the compressed latents of its KV source at the layer's picks, the block's latent rows appended; the output is DeepSeek-V4.1's grouped low-rank projection.
- The correction of slot k: `x = [corr.hidden_norm(h_k); corr.embed_norm(E(prev_k))]`, prev_0 and prev_1 the anchor and prev_k the draft before; `h_k' = h_k + SwiGLU(x) + read(x)`, where the read sums sparse attention over the last stage's context without the block rows and a gated causal read of the block's keys of slots 0 to k (`corr.block_rel_bias`, `corr.block_sinks`, a tanh gate of x through `corr.block_gate.weight` plus `corr.block_gate_bias.weight` at k), then the grouped output; the target's head reads h' directly.

**The file.** Keys as DSpark's sidecar, plus `dflash.kind` `dfly2`, `dflash.attention.causal` false and `dflash.target_kv_layers` and `dflash.target_index_layers`, one target layer a stage; stages under `blk.0` to `blk.2` with the trunk's names, and globals `output_norm`, `fusion.*` and `corr.*`.
**Pairing.** `deepseek4::normalize_drafter` joins it as DSpark's: the stages become blocks 40 to 42 under `nextn_predict_layers`, the fusion globals go to the first stage's `nextn.` names and `output_norm` and `corr.*` to the last's, and `nextn.kind` and `nextn.target_layers` (the KV layers) carry the rest.
The converter writes the stages' expert width again as `dflash.feed_forward_length`, which must be the target's `expert_feed_forward_length`, and the drafter's rope base as `dflash.rope.freq_base`, which must be the target's `attention.compress_rope_freq_base`: the stages read the target's compressed layers' KV in the compressed rope, and their queries, block keys and the correction take the same rope.
It refuses a sidecar of another kind, DFly2 keys without the kind, causal block attention, KV and index layers that differ, a count of target layers other than the stages', a target layer without compressed latents, either restated key at another value, `dflash.hyper_connection.single_pass` not true, `dflash.sample_from_anchor` true or absent (slot 0 holds the anchor and is not drafted), `dflash.has_confidence_head` true, a global it does not know, and every other key it shares with the target at another value.
A sequence that reads d drafts (`--draft-max`) runs only correction passes 0 to d - 1 and their head reads, since pass j reads only the anchor and the drafts before j.

**Placement.** On a layer split each stage runs on the device that runs its target layer (`Footprint::drafter_pairs`), reading that layer's ring and picks where they are kept, while the fusion and the correction run on the head's device, which reads the carried rows and must run the last target layer, which the correction reads.
A pass carries the target layers' picks (`pair_planes`) to the head with its rows; a draft's fusion runs on the head and its rows cross with their streams' coefficients and picks to stage 0's device and on through the stages' devices (`ModelPlan::draft_carried`), and its last stage's rows cross back to the head for the correction.
A tensor group does not run it yet: its plan says so (`ModelPlan::draft_groups`), and `shard::check_plan` refuses the pair at load, before any output.
The fit skips stage rounds that move the last target layer off the head's device and refuses a split where it is not there, naming the layer and `--layer-shares`; the search still charges the stages to the head while it picks the layer counts, and the final check charges each device its own stages (docs/STATUS.md).
The suite's `deepseek4` component holds the reference to `tests/data/deepseek41_dfly2.json`, whose case 4 has a least draft margin of 0.6 for paths in lower precision beside case 0's 0.047, and checks the pairing and its refusals on the tiny trunk (docs/TESTS.md).

**Qwen4.** A DFly2 sidecar of Qwen4-35B-A3B drafts a block of 8, the anchor and 7 drafts, through 4 stages, each reading the picked K/V of one sparse-attention layer of the target beside the block's own rows, then the correction.
`qwen4exp::normalize_dfly2` joins it as DeepSeek's sidecar joins, and `read_config` takes a target's `attention.recurrent_layers` of its own layers alone, which `block_count` outgrows once the stages join.
Correction pass j reads row j through `[corr.hidden_norm(h); corr.embed_norm(E(prev))]`, adds its SwiGLU, the read of its target layer's picks and `tanh` of the block gate times a read over the block's own keys with a place bias and a sink a head (`tanh_gate_add`), and the target's head over row j + 1 gives draft j.
CTest `qwen4exp-dfly2` holds it to `tests/data/qwen4exp_dfly2.txt`, which `tools/qwen4exp_dfly2_reference.py` computes in float64.
It drafts on the CPU and on ROCm, on one device or a layer split with each stage beside its target layer; Vulkan refuses `tanh_gate_add`, and a tensor group refuses the drafter at its first draft call.

## 13. Drafting on the command line

`--drafter lookup` drafts the tokens that followed the latest earlier occurrence of the last three tokens, else two, else one, of the prompt and the reply so far, and verifies the last token and up to `--draft-max` drafts in passes of generated tokens of up to 64 rows, a pass taking the rest of a draft only where every draft before it was kept (section 3).
Each row is sampled as the token without drafts would be, so the text, the ids and every draw are the same as with `--drafter off`, greedy or seeded; drafts that match save passes, which pays where the reply repeats its prompt or itself, and a reply whose drafts kept average below half a draft a verify drafts nothing for its next 16 tokens, then tries again.
On a model that keeps a recurrent state a verify keeps the state it started from in a slot of its own, and a rejected draft runs the state's update again over the rows it keeps.
`--drafter embedded` drafts with the MTP block a qwen35, qwen4exp or nemochonk file carries after its layers (section 7): the model is loaded with the block on the device of its head, every pass writes the block's cache rows for the tokens it feeds, and each round's drafts are one chain of the block's rows on that device; a file without the block is refused by name.
The text, the ids and every draw are those of `--drafter off` here too.
`--drafter` is a list of sources tried in the order given, comma-separated, and one rule reads every value: `off` alone drafts nothing; `lookup` is the history's lookup; `embedded` is the MTP block of the model's file; anything else is a drafter file beside the model.
A drafter that runs a model, `embedded` or a file, drafts alone as `--drafter embedded` or `--drafter PATH`, and stands behind the reply's own history as `--drafter lookup,embedded` or `--drafter lookup,PATH`: where the last 8 tokens of the prompt and the reply so far occur earlier in them, the tokens that followed are the round's drafts and the drafter is not run that round, which pays where a reply repeats its prompt or itself and changes nothing elsewhere (section 8).
Each of the two rests on its own kept drafts, so one that misses does not stop the other.
`lookup,embedded` is the usual form for a model whose file carries the block: measured on Qwen3.8-27B Q8_0, on one MI50 and on a tensor group of two, it lost nothing beyond the spread on any kind of reply and gained 17.3 and 21.4 percent on code edits (docs/STATUS.md), figures for those cards and that model; `embedded` alone measures the drafter by itself, or serves where a reply's own history is known to mislead.
Every rule of the list is a usage error where the line is read, before a model file is: an empty entry, a source twice, `off` beside another source, two sources that run a model (`embedded,PATH`), and lookup behind a model drafter (`embedded,lookup`, which is `lookup,embedded`), the last refused because the history's own draft is the only thing that goes ahead of a model drafter.
A drafter file whose path holds a comma cannot be named, as a `--device` entry cannot.
Whether a file holds MTP blocks or is a draft model is known only once it is read, so it changes nothing in the list, and `serve` refuses a draft model by name after loading it.
`--drafter PATH` names a drafter file beside the model, which must pair with it before any byte of either is read (step 6): the same tokenizer (tokens, token types, merges, pre-tokenizer and end of text), and for the kind of drafter it is, its widths and blocks; a file that does not pair is refused, naming both files and both values.
A file of the model's MTP blocks, as `llmx-drafter-pack split` writes one from a file that embeds them, drafts as `embedded` does, the same drafts bit for bit; a draft model, a model of its own with the same tokenizer such as Qwen3-0.6B for Qwen3-8B or Qwen3.5-0.8B for Qwen3.6-27B, is loaded on the same devices once the model has taken its room and drafts greedily on its own history, one pass to catch up and then a token a step; a DFlash-family sidecar (a DSpine, DFlash2 or DFlash file beside a qwen35-family model) drafts a block of tokens from the target's layer rows, on a single device or the CPU, and whole on a tensor group's first member (11. DFlash drafters beside a qwen35 model: DSpine).
With `--verbose`, a line after the ids gives the drafts kept and fed at each draft position, as `drafts kept: 7/10 4/8 ...`.
The counts include drafts used to measure a width.
When a model drafter runs alongside history lookup, `own drafts kept` gives the history counts separately.
With `embedded` or a drafter file beside the model on one device, `generate` queues each verify behind the drafter's chain and feeds it the drafts on the device, reading them only once the verify is queued, and `--verbose` counts those verifies as `verifies fed on the device: N` (section 3).
A verify costs more than a step, and on a device its cost steps where its rows cross a build of the Q8_0 decode kernel, which is built for 1, 2, 4, 8, 16 and 32 columns and takes the narrowest that holds a pass's rows: on an MI50 the kernel's time rises by about 30 percent from a verify of 4 rows (depth 3) to one of 5 (depth 4), which takes the 8-column build, and by about 60 percent from 8 rows to 9 (depth 8), which takes the 16-column build, so depth 4 can give fewer tokens a second than depth 3 and depth 8 than depth 7.
`generate` and `chat` time a plain step and their verifies and draft each verify to the depth within `--draft-max` that pays for its round, resting drafts that do not (section 3), and the default stays 3; the server prices each pass by its rows and drafts only where that gains (docs/SERVER.md, Drafts). docs/STATUS.md has the measurements.
