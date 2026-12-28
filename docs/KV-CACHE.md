# Paged KV cache

Design for the KV cache that the multi-user server (ROADMAP #7) and the device
execution model (ROADMAP #4a) both use. The design agreed on 2026-09-20 is
implemented, including backend-owned CPU/Vulkan storage, sequence forks and
server prefix reuse. The historical block-size screening below selected 128
tokens for the CPU; Vulkan uses 64. The contract conditions remain recorded
in their sections below.

## Why change

Before this design, `HostKVCache` held one sequence per model as a
contiguous, head-major, capacity-strided F32 array per layer, growing by
doubling and copying. That is correct and fast for one chat. Serving many
sequences from it would cost more than it should:

- Each sequence needs its own capacity reservation and its own growth copies,
  and the reservations fragment as sequences come and go.
- A shared prompt prefix is stored once per sequence, or copied on fork.
- The layout is a CPU decision that the attention op receives as raw pointers
  plus a stride, so a GPU backend would inherit it.

Contiguous caches can serve; the point is that paging makes the sharing and
reuse cases cheap by construction, at an indirection cost that is measured
below rather than assumed.

vLLM answers all three with paging: uniform blocks, a per-sequence block
table, refcounts for sharing. llama.cpp keeps a flat cell array with a
sequence set per cell and defragments it. Paging is the structure chosen
here because it makes sharing and reuse a refcount. The open question was its
cost on CPU, where decode attention is memory bound and about a fifth of a
token.

## Measured before deciding

`paged_attn_bench.cpp` (build: `cl /O2 /arch:AVX2 /EHsc`) runs decode
attention for one layer over a pool of KV sets larger than cache and with
shuffled block tables, so it measures cold memory and real indirection rather
than a sequentially allocated best case. Seven paired repeats per cell, one
thread, 2026-09-20 on the Ryzen 7 5800X; each cell is the median paired
ratio of paged over contiguous ms/step. The source, the raw output and
commands, the source and binary hashes and the activity monitor summary are
in `docs/benchmarks/kv-paging-20260920/`; the kept source differs from the
measured one, commit `0173ee6`, only in its comments. System CPU during the
run averaged 12.7% of 16 logical CPUs (one busy thread is 6.25%), so other
activity was present and every sample is kept.

| Block tokens | 0.6B shape (16/8 heads) n_past 256 / 840 / 2048 | 8B shape (32/8 heads) 256 / 840 / 2048 |
|---|---|---|
| 16 | +29.2% / +24.6% / +32.6% | +25.5% / +25.9% / +29.4% |
| 32 | +15.3% / +15.4% / +17.2% | +16.4% / +13.3% / +13.4% |
| 64 | +9.0% / +6.1% / +11.5% | +7.6% / +8.3% / +10.2% |
| 128 | +9.8% / +6.0% / +6.5% | +4.7% / +5.2% / +6.2% |
| 256 | +0.9% / +3.3% / +1.5% | +3.2% / +2.6% / +2.5% |

Contiguous baselines run 0.11 to 1.9 ms/step across the cells. Per-repeat
spread at 64 and 128 reaches 20 points, so those two are not separated from
each other; 16 and 32 are separated from everything, and 256 is the cheapest
in every cell.

vLLM's default of 16 is a GPU answer. On CPU the block must be large enough
that per-block setup and the loss of hardware prefetch across block edges are
amortized over the vectorized inner loop. 64, 128 and 256 go to the
real-model screening; 16 and 32 do not. This is isolated attention with a
cold cache, not an end-to-end decode cost; the evaluation section covers what
still has to be measured.

Memory waste pulls the other way. On 0.6B (28 layers, 8 KV heads, head_dim
128, F32 K and V) one token costs 224 KiB. A sequence's partially filled last
block is private, so the worst-case tail waste per sequence is 13.8 MiB at 64
tokens, 27.8 MiB at 128 and 55.8 MiB at 256. With many short sequences
resident, that is the number that bounds concurrency, not indirection cost.

## Decision: paged, with a logical/physical split

The cache is two things with different owners.

**Logical view, owned by `model/`, identical on every backend.** Which
positions a sequence holds and in what order, the block table that maps
logical block index to physical block id, refcounts, and the free list. This
is bookkeeping and has no layout in it.

**Physical storage, owned by the backend.** Block size in tokens, byte layout
inside a block, dtype, and where the memory lives. The CPU wants large blocks
with each KV head contiguous inside the block. A GPU wants something
else: vLLM interleaves for coalesced loads and uses small blocks because its
attention is massively parallel. Neither number belongs in the model layer.

The rule that keeps the split honest: the model layer never computes a byte
offset into KV storage. It hands the backend a block table and a length, and
the backend maps those to bytes however it likes.

### Logical side

```
BlockPool     free list (O(1) alloc/release), refcount per block,
              block budget as the constructor limit; a placed model backs the
              whole budget at load (fitted_kv), a model made directly grows
              its storage on demand up to it
KVSequence    ordered physical block ids, valid length;
              append allocates a block when length % block_tokens == 0;
              fork at a whole-block length shares the blocks below it
              (refcount+1) and copies nothing
```

`model/kv_cache.hpp` also holds a model's recurrent state slots (`SlotPool`,
`StateSlot`): a sequence takes one once its pass is accepted and planned,
and releases it at reset. A model that keeps a state can fork at its source's
retained checkpoint, provided the fork also ends on whole KV blocks. Its first
pass reads that checkpoint's state in place; forks elsewhere are refused
(`Model::fork` in `model/history.hpp`).

Both own what they hold: neither is copyable, the pool is not movable either
because sequences hold its address and it is configured in place while idle,
a sequence returns its blocks when destroyed or when another is moved
into it, a move transfers them, and every
bookkeeping vector is reserved to the budget so alloc, release, abort and
reset never allocate.
Every backend's storage derives from `BlockKVStorage` (`src/backends/kv_storage.hpp`), which grows it by copying the history into exact-size buffers, all layers before any is published, at least doubling what is backed up to the budget, and reports the capacity it retains.
A failed step restores history and length; capacity the backend grew for the attempt may stay retained, within the budget.

`KVSequence` replaces the per-model position bookkeeping. `Model` keeps one
`Sequence`, which holds a `KVSequence` for each storage, and the server
keeps one `Sequence` per request. The budget is a token count that
the backend rounds up to whole blocks of every KV layer's K, V and optional auxiliary plane, the
model context by default; a device whose layers keep only a recurrent
state has no KV storage. Every model command takes it as `--kv-tokens`; for `llmx serve` it is
the pool's total token budget, by default what the devices' free memory holds, whose exhaustion behaviour is admission and growth: a
request that does not fit waits or is refused, and an uncapped request's growth can pause an uncapped request admitted after it, which later resumes from its history (`docs/SERVER.md`).

`length` is the logically committed history: the model advances it after
submitting the stage that writes its K, V and any auxiliary rows. The sequence keeps that work's
ticket; commitment does not mean the device has retired it. A forward pass
appends `batch` tokens with `kv_write` after
allocating the blocks they need; query `b` of the batch attends through
`length + b`. If allocation or the write fails, the sequence's block list and
`length` are unchanged and any blocks allocated for the attempt are released,
so a failed step leaves the previous history valid.

### Backend contract

```
KVLayout   { block_tokens }                      a constant per backend
KVStorage  handle from kv_alloc; owns the physical blocks of one cache
KVView     { storage, blocks, n_blocks, length, nq, extent }
           one sequence's history, its nq rows of the current pass and
           their extent, which a device chooses its kernels by
kv_alloc(layers, n_head_kv, head_dim, max_tokens, k_type, v_type,
         auxiliary_widths = {}, auxiliary_pools = {},
         layer_shapes = {}) -> KVStorage
                                                 grows on demand
kv_write(layer, views, n_views, k, v, auxiliary = {})
                                                 model -> storage, rows in view order
attention(Q, layer, views, n_views, out, n_head, n_head_kv, head_dim)
```

A view names its storage: block ids are only meaningful inside one
`KVStorage`, and a process may hold several caches (two models, or two
pools). The budget crosses the seam in tokens: only the backend knows what
a block costs in bytes, so a byte budget, when the server needs one,
converts inside the backend. Storage reports retained bytes and, separately,
the peak held across successful growth copies; a failed growth attempt is
not counted. The completed [DEVICE-EXECUTION](DEVICE-EXECUTION.md) migration
uses backend-owned buffers on CPU, Vulkan and ROCm under this contract. Public
attention calls use storage views; host pointers and physical offsets remain
backend implementation details.

`auxiliary_widths` is empty for a K and V layout alone, or has one F32 row width per layer.
`kv_write` takes an optional token-major `[rows, width]` F32 input, required for a layer with auxiliary storage and refused for a layer without it.
The backend validates all views and source spans before it writes K, V or auxiliary data.
The auxiliary plane follows the same physical block IDs as K and V, so the sequence, block table, growth and release still have one owner.
Tensor-group members each retain the full auxiliary row under the shared block IDs.
Qwen4Exp keeps its raw indexer keys in this plane, and with a pool of its compression the pooled key of each complete group after a block's token rows (`auxiliary_pools`, a group size and a row width per layer), written once as the group completes.
An entries layer (`Cache::entries`, docs/DEEPSEEK4.md section 4.3) keeps pooled rows alone, in a storage of no heads.
`layer_shapes` gives a layer heads and a width of its own, as a drafter's KV layers beside its target's need: a layer's blocks hold its own `[kv_head][token][head_dim]`, a block's bytes are the sum over its layers, and the block ids stay one table for every layer.

### CPU physical layout

Per layer, K and V pools of `n_blocks * block_tokens * n_head_kv * head_dim` elements of each side's cache type, f16 by default or f32, plus an optional F32 auxiliary pool of `n_blocks * (block_tokens * auxiliary_width + block_tokens / pool.tokens * pool.width)` elements, each block's token rows then, with a pool, one row a group.
All three planes use the same block ids.
Inside a K or V block the order is `[kv_head][token][head_dim]`, so each head's history within a
block is contiguous and the existing dot and weighted-value loops run
unchanged inside a block. Attention walks blocks in
table order, which is the form the benchmark measured. The softmax stays one
global pass over the scores and the value accumulation stays token-ordered
across block boundaries; there are no per-block partial reductions, so the
arithmetic and its reduction order are those of the contiguous path.
`block_tokens` is 128, from the screening below.

### Lifetime and reuse

A physical block returns to the free list when its refcount reaches zero
**and** the backend has retired every submission that read it. On the eager
CPU backend the second condition is always already true. Under the async
contract of DEVICE-EXECUTION it is a wait on the ticket of the last pass
that touched the sequence, which `Model::reset` takes before returning
blocks; refcounts alone must never free device memory a
kernel may still be reading. The same rule holds the view's block table
and its `KVStorage` alive until retirement, not only the blocks.

A fork takes a whole number of blocks and shares them read-only; it
allocates and copies nothing, and appends into fresh blocks. A write to a
shared block is a design error and is checked, not handled: `prepare`
refuses to append into a block another sequence holds, which is what a
history truncated into a shared block would do. A fork that ended inside a
block would need that block copied, a backend op since only the backend
knows a block's layout; nothing forks there, since prefix reuse shares
whole blocks only.

### Prefix sharing

Sharing is by full immutable blocks only. The server (`docs/SERVER.md`
step 4) keeps finished requests' histories as donors, at most `max_seqs`
of them for the one model it serves, and finds the one sharing the
longest run of full blocks with a new prompt by comparing token ids;
it forks the donor at those blocks and appends into fresh ones.
A donor also keeps how each stretch of its rows was computed, the extent its pass gave it, since a device's kernels and a streamed layer's path follow it: a paused request resumes by taking back the donor its pause left, whole, when nothing evicted it, and otherwise by forking only rows computed the way its own were and recomputing the rest in the same classes, so it continues bit for bit as it would have unpaused.
At that scale a hash buys nothing. An index that outlives a process,
spans models or holds many more entries would key a block on the hash of
(model identity including revision and the effective RoPE and position
configuration, dtype and layout id, block position range, chain hash of
all token ids up to and including this block, adapter state), and a hash
hit would still be a candidate, not a match: the actual token prefix and
the identity fields are compared before two sequences alias a block.

## The KV budget (`--kv-tokens`)

`--kv-tokens` is the KV pool's total token budget, shared by every request of a server, rounded up to whole KV blocks (128 tokens on the CPU, 64 on a GPU).
Without it a server's pool is every whole block the devices' free memory holds beside the weights, a pass's activations, a recurrent state for each of the `--max-seqs` requests, the state checkpoints and an embedded drafter with its first mark; on the CPU, or over devices among which one's free memory is the host's or unknown, it is the model's context, and the start line says why.
Beside experts on the CPU with a routing profile or `--expert-cache`, the pool is sized by need: 8192 tokens for each of the `--max-seqs` requests (the model's context where that is fewer) and at least 32768 in all, and the experts' slots take the rest; only where every layer has a slot for each expert, or the SIZE's cap, does the pool take what the slots leave.
A server whose prompts are longer than that names its pool with `--kv-tokens`.
A model with lookup tables places them first, under `auto` or `device` storage: each table goes to the devices where it fits beside a pool of the model's context or 8192 tokens, whichever is fewer, else to its file, and the pool then takes what the tables leave; the `lookup table` load line names that floor.
Under `auto` a table on the devices then moves to host memory where the host holds it and keeping it on the devices would leave the layer split uneven, as above, and the pool fills again; the load line gives both splits, as `device` does when it keeps a table there.
Either budget is also held so that no one KV buffer passes the largest allocation a device states, such as a Vulkan driver's `maxMemoryAllocationSize`.
The default follows the free memory at start, so a server beside other work on its devices gets another pool at each start; `--kv-tokens` fixes it.
It also waits at start, about 5 s, for that memory to stay level, which a server given `--kv-tokens` the devices hold does not.
The server fits the budget as it loads: where the devices cannot hold a given `--kv-tokens` beside all that, it takes the most whole blocks they hold, and it backs the whole budget at load, so no request grows the cache; a model that leaves no room for one block is refused before the server serves.
Every other model command takes `--kv-tokens` with the same meaning and fits its budget the same way, by default the model's context, the sequences `bench --model` holds or the prompt and `-n` tokens of `generate` without an image, and backs it whole at load, so no pass grows the cache past what the devices hold.
A budget given below those sequences or that prompt and reply grows to hold them, and where the devices hold fewer tokens than they take, the command is refused with both counts rather than run on a smaller cache.
A drafter fits beside the budget and never changes it (docs/SPECULATIVE.md), so where the devices hold a model's whole context and no drafter beside it, a command with a drafter runs with a smaller `--kv-tokens`.
A `generate` with an image, `chat`, `logits` or `perplexity` run given a budget below its prompt plus `-n` ends at the pass that runs out, with `KV cache: block budget exhausted; the run needs more tokens than --kv-tokens gives`.
A budget the devices hold is taken at once; one the fit cuts first waits for their free memory to settle, about 5 s on a device and up to 30 s on the CPU, whose free memory moves between reads.
On the CPU the backed cache is the operating system's zero pages, so it takes memory only as passes fill it.
Over several devices the server first prints what each device was given, as `bench --model` does, and the fit reads the devices' free memory only once it has risen no further for five seconds, or after thirty, so a server restarted on cards its predecessor held places its layers as on idle cards; a command placing a split by free memory, without `--layer-shares`, waits the same only where its first reading does not hold the whole request, gives another split or other expert slots than idle cards would or leaves room for only part of the repacked weights, so on idle cards that hold them all it starts at once (`docs/src/model-place.md`).

## Cache types (`--cache-type-k`, `--cache-type-v`)

Each side of the KV cache is stored as `f16`, the default, or `f32`, chosen separately because keys feed every attention score while values are averaged under the softmax, so values tolerate less precision first.
An f16 side is written with round-to-nearest and read back exactly as stored, so what differs between the types is the stored precision, not the arithmetic.
The flags mean the same thing on every backend (`generate`, `chat`, `logits`, `perplexity`, `serve` and `bench --model` all take them); a backend that cannot store a type refuses it rather than substituting.
`f16` halves the cache, which is what a long context on a small card needs: Qwen3-8B at a 16k context does not fit a 16 GB card with an f32 cache.
It is the default because it costs nothing the correctness gate can see (the perplexity delta against the reference implementation is 0.001254 on the 8B Q8_0 excerpt against f32's 0.001374, both well inside a 0.01 bound) and because a decode step reads the whole cache, so a 512-token generation on Qwen3-0.6B runs 6 percent faster.
Pass `f32` on both sides to store the cache exactly.

## Out of scope

- Quantized KV, a separate change with its own HF gate. F16 storage came
  as one and is the default (`docs/CLI.md`, KV cache types).
- Scheduler, admission, continuous batching across sequences.
- A prefix index beyond the server's donor list.
- Any change to attention arithmetic or reduction order.

## Evaluation before implementation

The microbenchmark chose the candidates. The default is chosen on real
models, each candidate against the contiguous baseline, following the measurement rules of AGENTS.md, Principles:

- Candidates: 64, 128 and 256, each against the contiguous baseline.
- Workloads: decode, prefill, and follow-up turns; Qwen3-0.6B and Qwen3-8B
  Q8_0; lengths that straddle block boundaries (63, 64, 65, 127, 128, 129,
  255, 256, 257 and a long prompt) so the partial-tail path is exercised.
- Growth: allocation and growth cost per token against the doubling copy.
- Memory: allocated versus used bytes per sequence, at each length.
- Method: `tools/ab_runner.py`, A/A first, interleaved arms, paired ratios,
  all samples kept, activity monitoring in every arm, raw commands and binary
  identities recorded under `docs/benchmarks/`.

The default is the complete tradeoff of latency, allocated versus used
bytes and growth cost, not the attention column alone. A contiguous path
survives only if the paged form loses beyond noise on the primary decode
workload.

### Screening result (2026-09-20)

Eight frozen plans in `docs/benchmarks/kv-block-screen-20260920/` (plan,
samples, report and a per-run monitor summary each; raw monitors archived
locally). Base is contiguous main b46994c; candidates are ec0747d built
with 64, 128 and 256. Qwen3-0.6B Q8_0 with 7 pairs and Qwen3-8B Q8_0 with 5
pairs, 6 threads, 32 decoded tokens, prompts of 50, 105, 247 and 841 tokens
so decode crosses the 64, 128 and 256 boundaries. Cells are the paired
median change against base, prefill / decode; F is a cell that failed the
runner's frozen rule (mean or median below -3%, or baseline wins at the
binomial threshold). System CPU during runs averaged 32% to 59% against the
benchmark's own 37.5%, so background activity was present; every sample is
kept.

| Plan | tokens | 64 pp / tg | 128 pp / tg | 256 pp / tg |
|---|---|---|---|---|
| 0.6B | 50 | -7.8% F / +0.7% | +0.5% / +2.3% | -11.0% F / -0.3% |
| 0.6B | 105 | +5.0% / +0.3% | -1.3% / +0.3% | +1.3% / +3.5% |
| 0.6B | 247 | -6.5% F / -2.0% | -2.7% / -0.8% | +2.4% / -2.6% |
| 0.6B | 841 | -3.3% F / -2.2% | +0.1% / +0.2% | -0.6% / -1.4% |
| 8B | 50 | -1.0% F / -0.5% | -2.0% / -1.2% | -6.2% F / -1.4% |
| 8B | 105 | +0.2% / -0.8% | -1.2% / -0.8% | -0.5% / -1.8% |
| 8B | 247 | -4.0% F / +2.4% | -1.9% / +0.6% | -0.1% / +1.6% |
| 8B | 841 | -2.8% / +2.2% | -3.9% F / -3.6% F | -2.8% / +0.9% |

Memory at the end of a run, from `generate --verbose`:

| Plan | 64 alloc / peak / used | 128 alloc / peak / used | 256 alloc / peak / used |
|---|---|---|---|
| 0.6B, 82 tokens | 28 / 42 / 18 MiB | 28 / 28 / 18 MiB | 56 / 56 / 18 MiB |
| 8B, 82 tokens | 36 / 54 / 23 MiB | 36 / 36 / 23 MiB | 72 / 72 / 23 MiB |
| 0.6B, 873 tokens | 224 / 336 / 191 MiB | same | same |
| 8B, 873 tokens | 288 / 432 / 246 MiB | same | same |

This is an internal comparison of paged against the contiguous cache it
replaces. The external mx-llama.cpp floor is the separate matched gate in
ROADMAP #8 and was re-run on the paged runtime; see below.

An A/A calibration run afterwards (see STATUS-2026-09) found that 0.6B prefill moves
3.53% by median on identical code, so per-cell prefill differences below
about 4% in the table above carry no weight. The pattern across plans and
the memory figures below, which are counted rather than timed, are what the
decision rests on.

Decision: **128**. 64 fails prefill in five of eight plans and never wins.
128 and 256 are not separable on decode; 256 fails prefill on both
50-token plans and backs twice the memory for a short sequence, which is the
figure that bounds server concurrency. 128's one failing cell (8B, 841
tokens, 4 of 5 pairs) is noted and not explained; it is the first thing to
re-measure when the contiguous path is deleted or the copying growth is
replaced. The `LLMX_KV_BLOCK` knob is deleted with this decision, per
AGENTS: a temporary A/B knob goes once it has answered its question.

### Matched mx-llama.cpp gate on the paged runtime (2026-09-20)

`tools/compare_cpu.py` as in [ASSETS](ASSETS.md): pinned 215-token excerpt
plus 32 forced tokens, 6 threads, 8 alternating pairs, llmx arm from
`0c0dec7`, reference mx `5542318e74`. Evidence in
`docs/benchmarks/kv-mx-20260920/`.

| Model | Phase | llmx paged | mx | Paired median | llmx wins |
|---|---|---:|---:|---:|---:|
| 0.6B Q8_0 | prefill | 464.92 | 259.21 | +79.8% | 8/8 |
| 0.6B Q8_0 | decode | 43.56 | 41.62 | -0.2% | 3/8 |
| 8B Q8_0 | prefill | 37.34 | 20.58 | +82.7% | 8/8 |
| 8B Q8_0 | decode | 3.89 | 4.02 | -3.5% | 2/8 |

System CPU averaged 55% in both runs against the benchmark's own 37.5%, with
peaks near 98%, so other work was present throughout; all samples are kept
and the alternating pairs put that load on both arms.

Prefill clears the floor on both models. 8B decode is under it by about
1.5% when the comparison is repeated on a quiet machine; see the
2026-09-21 blocks in [STATUS-2026-09](STATUS-2026-09.md), which also record that the first
run of this comparison was slowed by background load and overstated the
deficit. The
screening above shows paging did not move decode against the contiguous
cache, and contiguous llmx was already at or slightly under mx on 8B decode
in the base release table, so this gap is the decode bandwidth question in
STATUS, not a cost of the cache. It is recorded here rather than claimed
either way.

## Order of work

| # | Step | Gate |
|---|---|---|
| 1 | `BlockPool`, `KVSequence`, paged host storage, view-form `attention`; one sequence, same outputs (**done**) | HF gate unchanged; A/B vs contiguous picks `block_tokens` |
| 2 | Fork at whole blocks, refcount release, `kv-cache` CTest extended (**done**; the tail copy planned here was not built, and a fork inside a block is refused) | Distinct values across shared and private blocks; a forked sequence continues exactly as a fresh one fed the same history |
| 3 | Storage on `Buffer`, completion-gated release (**done**) | DEVICE-EXECUTION step 5, no CPU regression |
| 4 | Prefix reuse, per-request sequences (**done**) | With the server, ROADMAP #7: `docs/SERVER.md` step 4 |

## Agreement record

The reviewing developer agreed the direction on 2026-09-20 with six conditions, all accepted
and folded into the sections above: 64 stays in the real-model screening;
the raw-pointer overload goes only after every caller migrates; the byte
budget is a limit that storage grows toward, with no CLI flag yet; views
name their storage and `length` has a defined meaning and failure rule;
softmax and value accumulation keep the contiguous arithmetic across blocks
and async retirement holds tables and storage as well as blocks; a hash hit
is verified against the actual prefix and model identity.
