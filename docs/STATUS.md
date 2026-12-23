# llmx - Development Status

This page holds the status table, the active feature blocks and the working rules.
The records, each change's block as it landed or was measured and each landing stack's record, are in a file a month: [2026-09](STATUS-2026-09.md), [2026-10](STATUS-2026-10.md), [2026-11](STATUS-2026-11.md), [2026-12](STATUS-2026-12.md).

## Status table

| Feature                                  | Status   |
|------------------------------------------|----------|
| A pass reads the bytes a copy engine landed | Done: cached steps land experts with it; backend-rocm's `landed_reads` holds it, by hand on an MI50, since no hosted runner has the card. |
| Kernel plan, F1 to F12 (`docs/src/backends-kernel_plan.md`) | Done; the plan's follow-up issues are open (Kernel plan: follow-ups, below) |
| CLI/server load path (issue 1347) | Done: steps 1 to 3 landed with land-20261217b (blocks in [STATUS-2026-12](STATUS-2026-12.md)) |
| CLI names no concrete backend (issue 1354) | Done: landed with land-20261217b (block in [STATUS-2026-12](STATUS-2026-12.md)) |
| The experts' tier leaves a server's host budget once (issue 2197) | Done: the tier's room adds back what evicted prefixes and lookup rows have taken of `--host-cache-bytes`; `kv-cache` and `weight-rows` check it. No speed measured |
| CPU busy-time ring read from another thread (issue 1834) | Done: landed with land-20261219d (block in [STATUS-2026-12](STATUS-2026-12.md)) |
| [Edit an attachment in the workspace](../tools/chat_ui/README.md#conversations) | Done. The text viewer opens an unsaved editor copy. Chrome checked an ordinary chat, phone layout, explicit Save, exact line endings, draft and message preservation, and temporary-chat behavior. The change lands by fast-forward after workspace checks. |
| [Chat reading layout and navigation](../tools/chat_ui/README.md#conversations) | Done on `0ce9374a2`. Chrome checked the transcript, tools, branches, keyboard navigation and 200% zoom. Prose and code shared a 288 to 621 px reading width across seven viewports from 320 to 1440 px. [Workspace checks](https://github.com/mxxm-t/llmx/actions/runs/44894464007). |
| [Find and reuse a sent attachment](../tools/chat_ui/README.md#conversations) | Done on `fa8197474`. Files are listed by turn on the selected branch. Chrome checked text and image reuse, both versions of a filename, conflict handling, focus and zero server writes. [Workspace checks](https://github.com/mxxm-t/llmx/actions/runs/44894464007). |
| [Inspect attachments before and after sending](../tools/chat_ui/README.md#conversations) | Done on `6cc5e11e7`, with original-size images on `ee9ebca2a`. Chrome checked literal text, filename search, original PNG and JPEG downloads, keyboard panning, refit on resize and draft preservation at 320 and 1440 px. [Windows and Linux checks on main](https://github.com/mxxm-t/llmx/actions/runs/44893046406). |
| Mobile Files-tab browser check | Fixed on `374bd4402`. During the switch to phone layout the tab moved 24 px. The test waits for stable bounds, clicks and verifies selection. [Original Windows failure](https://github.com/mxxm-t/llmx/actions/runs/44895022962), [passing Windows and Linux checks on main](https://github.com/mxxm-t/llmx/actions/runs/44896386862). |
| [Workspace editor and draft attachments](STATUS-2026-11.md#workspace-editor-and-draft-attachments-2026-11-21-done) | Done on `977570511`. |
| [Chat composition, grouped tool replies and saved project files](../tools/chat_ui/README.md) | Done on `b90125aa7`. Chrome checked 320, 390 and 1440 px in both themes. [Windows and Linux companion checks](https://github.com/mxxm-t/llmx/actions/runs/44822701326) passed. |
| [Saved-chat reply status and refresh focus](benchmarks/companion-status-focus-20261118.md) | Done |
| [Companion browser failure evidence](benchmarks/companion-status-focus-20261118.md) | Done |
| [Companion Workspace tool links](benchmarks/chat-workspace-links-20261118.md) | Done |
| [Companion navigation clarity](benchmarks/chat-navigation-clarity-20261118.md) | Done |
| [Companion drawer keyboard access](benchmarks/chat-drawer-keyboard-20261118.md) | Done |
| Companion compose-state preservation and Retry return | Done |
| Workspace pending Save/Open ownership and keyboard exit | Done |
| Tool approval scope and argument visibility | Done |
| Streamed Markdown block preservation | Done |
| Layered restructure                      | Done     |
| Build config (config.hpp + CMake + build.bat) | Done |
| Test suite (roundtrip / perf / tokenizer)| Done     |
| Native server wave submission synchronization | Done |
| Server consistency tool: fresh phases and matched cache selection | Done (main `83b943a`, seven hosted jobs passed) |
| Perf `bench` command                     | Done     |
| CPU backend optimization                 | Done     |
| Early backend weight-type refusal and per-layer stream fallback | Done (main `737e082`, six hosted jobs passed) |
| CPU tiny-activation range repair | Done; measured CLI Q5 decode cost retained in its record in [STATUS-2026-09](STATUS-2026-09.md) |
| Disk tier under the host tier (docs/design/DISK-TIER.md) | Done; steps 1 to 6 on main, measured in its record in [STATUS-2026-10](STATUS-2026-10.md); since 2026-10-08 its files are what each turn changed, its fault cases and counters built (records there) |
| Another build's disk entries adopted and proved (`--disk-cache-adopt`) | Done (record in [STATUS-2026-10](STATUS-2026-10.md)): a 29465-token chat back in 5.5 s under another build, against 93.9 s read again |
| A message boundary where a request's last user message starts | Done at `109784d3` (record in [STATUS-2026-10](STATUS-2026-10.md)) |
| Vulkan allocation failure ownership | Done |
| Vulkan attention width and mixed-cache validation | Done |
| More quant formats (Q4_0/Q4_1/Q4_K/Q5_K/Q6_K read) | Done |
| Vulkan row-repair instruction checks | Done; applicable hosted checks and MI50/Radeon ISA plus attention integration pass. Runtime arithmetic and numerical limits are unchanged. [Gate record](benchmarks/q2-k-isa-device-checkpoint-20261104.json); lands by fast-forward. |
| Read-only Q2_0 CPU/Vulkan inference | Done; qualification, measured tradeoffs and hosted retry are recorded in [STATUS-2026-11](STATUS-2026-11.md) |
| Activation dtype: resolution, CPU/Vulkan conformance, reporting and fallback | Done; qualified F16 default, explicit F32 and BF16 emulation, with the gates and retained speed gaps in the 2026-10-02 record in [STATUS-2026-10](STATUS-2026-10.md) |
| CPU fit reserve beyond payload buffers | Done; test-first repair, startup under the same 8 GiB limit and integrated server coverage recorded in [STATUS-2026-10](STATUS-2026-10.md) |
| Quantization coverage: F16/BF16, MXFP4, IQ4, Q3_K, Q2_K | CPU/Vulkan read support is complete; the [weight type table](MODELS.md#weight-types) separates inference support from writers. Recorded Vulkan/ROCm performance gaps remain open. |
| More model architectures (Llama, ...)    | Planned  |
| Qwen 3.5, 3.6 and 3.8 (`qwen35`, `qwen35moe`) | CPU/Vulkan text inference and serving are implemented, including state checkpoints, prefix reuse and tensor groups; on ROCm `qwen35` is checked against HF on Qwen3.5-0.8B Q4_K_M and `qwen35moe`: their tiny HF fixtures pass on rocm:0 (STATUS, ROCm step 3) and no real model of theirs has been checked there. Model-specific qualification, remaining performance cells and later work stay in the dated Qwen records and [QWEN35](QWEN35.md). |
| Image input ([VISION](VISION.md)) | CPU/Vulkan encoder, CLI prompts, compatible chat routes, media-aware cache identity and paced encoding are implemented. Model-specific qualification and performance records remain in the dated image blocks of the records from [STATUS-2026-10](STATUS-2026-10.md) on. |
| Qwen3.8-Flash-Next (`qwen4exp`) | Done (first support), decode speed gate open (record of 2026-10-19 in [STATUS-2026-10](STATUS-2026-10.md)); on ROCm checked against HF on the UD-Q4_K_XL at f32 over four MI50s, as a layer split and as two groups of two ([ROCM](ROCM.md), Scope on main, 2026-11-05) |
| MiniMax-M3.1 (`minimax-m3`) | In progress (CPU math held to HF on tiny fixtures; block "MiniMax-M3.1" in [STATUS-2026-11](STATUS-2026-11.md)) |
| Mistral 5 Flash Preview on the Mistral 5 module | In progress: runs on the CPU, held at F32 to the file reference on its MXFP4 file; devices left (block below) |
| Mistral 5 Nano (`nemochonk`) | In progress: the trunk and its MTP drafter run on the CPU, held to the tiny goldens and, on the CPU at F32, to the file reference on the Nano MXFP4 file ([NEMOCHONK](NEMOCHONK.md)); the drafter on the real file and devices next (block "Mistral 5 Nano" above); on tensor groups and staged groups too ([TENSOR-SPLIT](TENSOR-SPLIT.md)), with the chat-template 16k row against the canonical file-exact reference open (issue 2041) |
| Architecture modules: one runtime, a module per architecture, one registry | Done: merged at `3e73ffb` (record in [STATUS-2026-09](STATUS-2026-09.md)); the CPU timing on a quiet host follows |
| More formats (safetensors, ...)          | In progress: safetensors directories, branch formats/safetensors; AWQ, branch formats/quant-awq; GPTQ, branch formats/quant-gptq; compressed-tensors int, branch formats/quant-compressed; FP8 E4M3 on the CPU, branch formats/quant-fp8 (blocks in [STATUS-2026-11](STATUS-2026-11.md)) |
| JSON syntax and Unicode validation      | Done |
| GGUF reader size and tensor extent validation | Done |
| Checked conversion output publication | Done: merged at `4b0ec6a5`; checked write/close before replacement |
| JSON quantize tensor validation | Done |
| Q4_0 finite-input packing | Done: merged at `99572401`; tiny-scale reciprocal overflow handled |
| Qwen model construction validation | Done |
| Paged KV cache (block pool, backend-owned blocks) | Done |
| Device execution model (ROADMAP #4a)     | Done     |
| Execution model: tickets, batched views, placement (`docs/EXECUTION.md`) | Done: steps 1 to 7, step 7 being the server, see the server row; `--device` lists select a layer split (multi-device row) |
| KV cache fork (KV-CACHE step 2)          | Done     |
| Multi-device split (per-layer, per-tensor) | Implemented on CPU, Vulkan and ROCm: layer splits selected by `--device`, tensor groups selected by `--tensor-width`, and staged tensor groups, with pipelined prompts, passes in flight and the server service rule. Model-specific support and remaining speed gates are tracked in the active tensor-model block, the same-topology speed row and dated records. The separate output-head split was measured and rejected; its results remain historical. ROCm coverage follows its dated implementation records from [STATUS-2026-10](STATUS-2026-10.md) on. |
| GPU backends (Vulkan first to write, ROCm first-class) | Vulkan implemented and the recorded dense-model device gate passed on both platforms (forty-seventh checkpoint, in [STATUS-2026-09](STATUS-2026-09.md)): Radeon VII decode 102-115% and prefill 109-455% of the same-card reference Vulkan build; one MI50 decode 102-115% and prefill 102-267%. These are dated gate results, not new measurements from this documentation review. ROCm is implemented on Linux and runs on the MI50 ([ROCM](ROCM.md), Scope on main, 2026-11-05), and builds on Windows as an experimental zip whose greedy ids match the CPU on a Radeon VII and an R9700 (STATUS-2026-12.md, ROCm on Windows): `qwen3`, `qwen35` and `qwen4exp` checked against HF on it, `qwen3moe` and `qwen35moe`: their tiny HF fixtures pass on rocm:0 (STATUS, ROCm step 3) and no real model of theirs has been checked there, F32, BF16, Q8_0, Q4_K, Q5_K, Q6_K, Q5_0, Q5_1 and IQ4_NL weights, `--dtype` f16, f32 and int8, layer and tensor splits, the server and the embedded drafter; the other weight types, the image encoder's ops and the speed gates remain, as the dated ROCm records from [STATUS-2026-10](STATUS-2026-10.md) on give them. |
| Multi-node / cluster                     | Planned  |
| Two-row decode builds for the Q4 and K-quant rows | Done: merged at `b5cc467a` (record in [STATUS-2026-09](STATUS-2026-09.md)) |
| Q8_0 decode by two-wide 16-bit dots | Done (record in [STATUS-2026-10](STATUS-2026-10.md)): bit-identical, 10 to 21 percent at 3 to 9 sequences on an MI50; lands by fast-forward |
| A lone prompt read by every stage (phase 4) | Done (record in [STATUS-2026-10](STATUS-2026-10.md)) |
| The 16-bit prompt tile on the MI50 (option C step 1) | Measured, no gain in the shader alone (record in [STATUS-2026-10](STATUS-2026-10.md)); the repacked Q8_0 layout recorded as the lever |
| `--dtype int8` at every row count (option C step 2) | Done at `c8b2ac8d` (record in [STATUS-2026-10](STATUS-2026-10.md)) |
| The attention tile addresses its staged words directly | Done (record in [STATUS-2026-10](STATUS-2026-10.md)): bit-identical, 10.5 percent of the tile on an MI50; lands by fast-forward |
| The 8-bit twin block-major where the tile reads it | Done (record in [STATUS-2026-10](STATUS-2026-10.md)): bit-identical, int8 prompts 1 percent faster on Q8_0 and 3 on Q4_K_M on an MI50; lands by fast-forward |
| Qwen3-8B Q8_0 int8 prompts against the reference fork | Open (record in [STATUS-2026-10](STATUS-2026-10.md)): level at pp512, 7 and 13 percent behind at pp2048 and pp4096, which is attention; the 8-bit tile shape not built |
| Tensor split against the reference, same topology (record in [STATUS-2026-10](STATUS-2026-10.md)) | Historical open speed cells at `--dtype int8` on Qwen3-32B Q8_0 and MI50s, each shape against the reference's own, figures in the record `Llmx against the reference in the same topology`: one user in every tensor shape, and a group of four at 1 and 4 users (record "Drafting depth" in [STATUS-2026-10](STATUS-2026-10.md): 31.0 and 30.2 tok/s at one user on a group of four against the reference's 43.5 and 43.7, and 27.8 and 28.4 on a group of two against 30.5 and 30.6), recovery a backend whose submissions do not go through the kernel per sum (the ROCm backend now being implemented; its qualification is recorded in the records from [STATUS-2026-10](STATUS-2026-10.md) on, and the kernel route is closed); a group of two at 64 users, recovery not yet named; inter-token p99 at 32 users on short prompts, recovery assembly by predicted stage time (phase 3, step 9). The hybrid models and the embedded drafter have open cells of their own in their records. The K-quant mixture-of-experts files run under a tensor width with covering blocks and have open cells of their own at int8, in the routed experts' record. |
| Grouped `/v1/health`, `/v1/live`, grouped help pages and `docs/design/OPERATING.md` | Done (record in [STATUS-2026-10](STATUS-2026-10.md)): one shape, no copy of the flat fields; lands by fast-forward |
| Tool calling on the chat routes | Implemented: tool conversations, request tools, parsed and streamed calls, and `parallel_tool_calls` false. Constrained decoding for required or named tool choices remains unsupported; qualification is recorded in the dated tool-call blocks of [STATUS-2026-10](STATUS-2026-10.md). |
| Multi-user server                        | Done (`docs/SERVER.md` steps 1 to 12 merged, 13 and 14 on `feat/split-sampling`; later split work is tracked in the multi-device row): `llmx serve`, correctness gates pass on both backends, throughput on one MI50 with Qwen3-8B Q8_0 132 and 174 percent of the reference server at 1 and 16 users and 85 percent at 4, in phase 3 step 2's gate (short of the wide margin `docs/SERVER.md` gates on), prefix reuse through fork, a second execution context measured and not added, since the next pass's tokens come from the one before, the OpenAI-compatible routes |
| A generating request served beside a prompt | Replaced by the service rule (block of the serving rework, step 2, in [STATUS-2026-10](STATUS-2026-10.md)): one formation rule on every placement, no setting |
| Chat follow-up cache validation          | Done |
| Correctness baseline vs HF reference     | In Progress |
| Pinned HF reference generation           | Done |
| Optional Qwen3-8B HF consumer             | Done |
| HF fixed-excerpt PPL baseline            | Done     |
| Performance floor vs mx-llama.cpp        | In Progress |
| Matched CPU comparison thread selection | Done |
| Perplexity text-file input (-f/--file)    | Done     |
| Chunked corpus perplexity               | Done     |
| F32 embedding/matrix inference          | Done |
| CPU attention in backend (ROADMAP #4a)  | Done |
| CPU row streaming / parallel prefill   | Done |
| CPU attention value accumulation      | Done |
| CPU grouped projections              | Done |
| CPU Q8 activation precision and batched float decode | Done (`36350ca`) |
| MI50 prompt activations at 16 bits | Done (`ef3b9428`); its speed gate stays open, the accumulating dots merged at `5bb4596f` and five prompt cells left ([STATUS-2026-09](STATUS-2026-09.md), MI50 prompt speed at 16 bits) |
| CPU Q8 scale / load scheduling       | Done |
| Head-major CPU KV storage             | Done |
| CPU worker exception safety           | Done |
| CPU worker cost profile                 | Done |
| CPU ordered prefill reductions          | Done |
| Backend-owned prefill placement | Done (main `3c5d4b9`, five hosted jobs green) |
| CLI thread settings, including batched/per-token perplexity | Done |
| Automatic build identification          | Done (main `9511a4a`) |
| Focused CLI help and complete current option coverage | Done (2026-09-24 checkpoint) |
| Live generation and loading progress     | Done |
| Live aggregate-throughput counters in `/v1/health` | Done (API `982362408c997b9ee52c5efacfecc83101dd7c0d` and dashboard `250d3bcc` landed on both mains; hosted CI run 38973950982 passed 7/7; deployed; [evidence](benchmarks/health-dashboard-20261016.json)) |
| Read-only health dashboard with live charts | Done (`250d3bcc` landed on both mains; hosted CI run 38973950982 passed 7/7; deployed; [evidence](benchmarks/health-dashboard-20261016.json)) |
| Runtime health device topology | Done; lands by fast-forward with code checkpoint `f0d8266e6`; production update pending |
| Model loading and teardown buffer lifetime | Done (2026-09-25 checkpoint) |
| CPU zero-byte transfer and zero-thread hint contracts | Done (2026-09-25 checkpoint) |
| GitHub CPU CI                          | Done     |
| HF fixture download retries and CI cache | Done |
| Hosted numeric/path portability repair | Done (five jobs green at `851d375`) |
| HF model download and sharded GGUF (ROADMAP #9a) | Done (included in main; five hosted jobs passed at `7e195ff`) |
| HF native formats (ROADMAP #9b)          | Planned  |
| HF Hub kernels (additional, after #4a)   | Planned  |
| Documentation consistency review | Done; the 2026-11-04 refresh reviews all 158 Markdown pages by role and corrects current capabilities, flags and status. Docs and dead-code checks pass. [Review record](benchmarks/documentation-review-20261104.json); lands by fast-forward. The earlier review merged at `5869385b` with six hosted jobs passing. |
| Shared device-versus-CPU numerical gate | Done (main `c6a91bf`) |
| Required device types in the test runner | Done (main `56172ea`) |
| Vulkan finite activation repair | On main at `99020607`; its block records the exact-head hosted run as still owed |
| Dead-code and stale-docs checks in every job | Done (merged at `75450ea`, record in [STATUS-2026-09](STATUS-2026-09.md)); the listed findings cleaned up on `cleanup/known-findings` (2026-10-06, its record in [STATUS-2026-10](STATUS-2026-10.md)) |
| Grid barriers end at a deadline instead of hanging | Gated, lands by fast-forward (block "Grid barriers end at a deadline" in [STATUS-2026-12](STATUS-2026-12.md)) |
| `--cpu-moe` slots in free card memory (issues 2071, 2072) | Ready to stack on fix/cpu-moe-auto-slots, PR 2078 (block below) |

`Done` denotes implemented and validated functionality in this release tree.
The earlier runtime base `08351b0` was published on both main remotes. Its initial five-check
hosted run `35512421834` passed ordinary Ubuntu and required HF, but failed
Windows reference-generator path spelling, UBSan exact scalar-tail comparison,
and macOS JSON subnormal conversion. Repair `851d375` passed all five jobs in
[run 35512954742](https://github.com/mxxm-t/llmx/actions/runs/35512954742):
Windows, macOS Intel, Linux, Linux UBSan and required HF. The repair changes
JSON conversion plus test portability, preserving inference kernels and bounds.
Evidence is in `docs/benchmarks/ci-portability-20260920.json`; prior four-check
passes at `b266650` and `9511a4a` cover those smaller releases.
See [CI](CI.md) for the precise workflow scope and local reproduction commands.

## Active feature blocks

### Each expert once a layer: the open layer (2026-12-22)

**Goal.** A layer that a held prompt runs in several steps borrows its pool's slots for them by least need, so each of its experts is copied to the card once a layer and not once a step, and gives them back at its last holder's close.

**Done.**
- `ExpertTier::lend_to` and `give_back` choose which slots move and are the only owner of that; the tier keeps one record a pool slot, so an expert whose slot was lent or returned is still copied back when a pull overwrites it ([expert_tier](src/backends-expert_tier.md), Open layers).
- `Backend::expert_lend` writes a move in one launch on the queue that runs the pool's waves, and `Model::lend_layer` calls it around a held layer's steps; a failed pass gives its layers back (`roll_back`), and a fault leaves the lists as the tier has them.
- CTest `expert-tier` passes 1376 checks (Windows, CPU). The `expert lend:` exit line counts the lends.
- On the step bench (one MI50) the open layer at 4096-row steps runs one layer's routed experts 1.97 times as fast at 16384 rows and 2.83 times at 32768.

**Left.**
- The lend's twins and a prompt's step over a scattered view on one card, ROCm (`step`) and Vulkan (`--routing`).
- DeepSeek-V4.1-Flash on 4 MI50s with 40 GB of host memory: prompt and reply tok/s with and without the open layer, and the pulls of the reply's first 64 tokens, since a lender comes back with its least needed experts gone from the card.
- The gain is refuted under 1.05 times at a 17k prompt with under 1.25 times at 28k, or with a slower reply.

**Gotchas.** A slot moves only after its last consumer on the device's queue; the order the host records in is no proof.
A wave recorded before a lend may reach the reader after it, so each step carries its pool's serial (`ExpertWave::serial`).

### A failed read empties a whole pool (2026-12-22)

- **Goal:** after a read that fails, no expert computes with another expert's weights.
- **Done:** a ring's fault empties the map of every layer of the pool and the tier's record of it (`ExpertRing::raise`, `ExpertTier::empty_pool`). Before, a layer that had not run yet kept its load's map over slots without owners, and its first pull could seat a second expert in a mapped slot, without an error. Main has no shared pools and no such fault.
  A write that fails while the pool is emptied leaves the ring faulted, so the next check empties it again; main can go on over a half-emptied cache there, after two failures in a row.
  A lend of the pool's room that is taken back after a fault returns its slots empty.
- **Covered by:** CTest `expert-tier` (`fault_empties_unserved_layer`, `fault_during_reset`, `fault_empties_lent_room`) and on a device `moe::check_pool_fault` (docs/TESTS.md).
  Measured on one MI50 before room lending came in: `backend-rocm step` passes with the fix on 8adc35a54 and 72ac7b86d, and without it all 8 of the second layer's steps after the failed read give other bits.
- **Left:** `backend-rocm step` on this head, with and without the fix.
- **Gotchas:** state a pool gains a layer that names a slot must be emptied in the same place.

### Where a prompt's seconds go: card time (2026-12-22)

- **Goal:** one table a phase, the same for prompt and reply, that names every second of an offloaded pass.
- **Done:** `Model::time_cards` and `card_time_report` (`generate --verbose`), the ring reader's `pull_wait_ns`, `empty_wait_ns`, `after_ns` and `rest_pulled`, the disk link's average reads at once, the host's waits for lookup rows.
  Nothing waits for it inside a pass; `device_ms` is read between phases alone.
  `gpu-core` and `expert-tier` hold the counts.
- **Left:** one 17k DeepSeek cell with it.
- **Gotchas:** copies beside a round's products or behind a step's last wave fall in the rest, bounded by their experts' count; a reply step has at most two waves, so all its copies do.
  Waves that move experts at a layer's close are in no count but the card's busy time, so in the rest.

### A prompt's rows take fewer expert slots (2026-12-22)

- **Goal:** a card holds as many experts as before prompts held their rows. DeepSeek-V4.1-Flash-1214 at int8 on four MI50s holds 5260 slots with `--kv-tokens 20480` where main 56dedb985 holds 5960 (measured).
- **Done, step A:** one arena lays the mixer's, the experts' and the head's rows over each other (`ModelPlan::ffn_slots`, `arena_offsets`, `arena_floats`), the collapsed rows are a step's, and the division's remainder goes out as slots.
  `cached_slots` prices the position slots at the KV budget; before, a server's joined rows were charged 1048576 index scores a row.
  About 70 slots a card there (computed, not measured).
- **Measured:** with the open layer and early landing beside it, 5392 slots against the tree's 5260 before them and main's 5960, at 744 prompt tokens and 256 reply tokens in a 20 GiB container (figures under the open layer, above).
- **Left:** step B, the next block.
- **Gotchas:** the layout rests on the plan's contract that each kind is written and read inside one call. A drafter's plan clears `ffn_slots`.

### A prompt's rows in lent expert slots, step B (2026-12-22)

- **Goal:** a card keeps no memory for good for a long prompt's rows, so replies have those bytes as expert slots; DeepSeek-V4.1-Flash-1214 at int8 on four MI50s with `--kv-tokens 20480` holds at least main's 5960 experts.
- **Done:** `Placement::lends`, one condition for the fit and the model (`lends_rows`); `lay_rows`, `Model::open_room` and `close_room`; the tier's `lend_room`; slots dealt so that a pool's last ones are of every layer (`deal_slots`); a failed pass leaves its lends to nobody (`ExpertTier::disown`), and the next pass on the device or the undo returns them (`Model::take_back`).
  Before this block the DeepSeek tree lost an open layer's slots and a kept scratch set when a prompt over several cards failed; main has neither.
- **Measured** on four MI50s in a 20 GiB container, int8, `--kv-tokens 20480`, taken at a9bc4e9cf, before the rebase, in one cell but for main's 17k run, which is from an earlier cell with the disk busier.
  Ids equal main's at 744 and at 17k in every run; the container's peak was 18.3 GiB with rows lent and 19.4 with main:

  | prompt | arm | experts on the cards | prompt tok/s | reply tok/s | read from disk, GiB |
  |---|---|---|---|---|---|
  | 744 | main 56dedb985 | 5960 | 18.38 | 4.37 | not counted |
  | 744 | rows lent, steps of a ubatch, two runs | 6104 | 17.89, 17.68 | 5.22, 5.16 | 115.2, 115.4 |
  | 744 | rows lent, wider steps (dropped) | 5774 | 15.75 | 4.68 | 124.3 |
  | 16965 | main 56dedb985, the earlier cell | 5960 | 23.43 | 2.90 | not counted |
  | 16965 | rows lent, steps of a ubatch | 6104 | 145.62 | 3.24 | 223.0 |
  | 16965 | rows lent, wider steps (dropped) | 5774 | 132.12 | 2.48 | 234.6 |
- **On one MI50 and over two** the fixture with eight experts of 128 rows a layer gives the logits and greedy ids of every expert on the card for prompts of 60, 150 and 230 tokens with half, six and seven of the experts in slots, 18 of 18 runs on each placement with the rows in lent slots.
- **Left:** a cell of the rebased head with its base, until which the faster reply above is the whole tree's against main and not step B's.
- **Gotchas:** a wave recorded before a room was lent may reach the reader after it, so a wiped slot names no expert until a pull newer than the lend.
  A tensor group, a stage that records on two devices, and experts in host memory lend nothing and keep their rows in the arena.

### One need for the host's expert tier, part one (2026-12-22, on main b203829fc)

- **Goal:** one need ranks where an expert is kept, on a card, in host memory or only in its file; one read queue with its own threads for a decode step's pulls; one thread woken a piece; nothing on main slower, greedy ids equal, a gain where there is one.
- **Done:** `ExpertTier` ranks by one need (`give`), a card resident's included, and an expert that leaves a card is let go as on main; frames lay out an expert's stacks where `ExpertShape` puts them (below).
  No wave copies a slot back: the copy back this branch had, with its queue and wait calls on a slot stream of its own, the tier's mirror of the slots and the rule that let a stable card resident go first, is removed, since into pageable frames it made decode slower (table below), and its redesign, by DMA into registered frames with no host wait, is issue 2126 (review of 2026-12-22, below).
  `format::ReadQueue` serves every file read of a wave, `demand` before `prompt` with threads of each class's own, around the file cache where the experts are more than the host's memory; `core::LinkClock` counts the disk and copy links on the `expert links:` exit lines and the server's `links`.
  Native `expert-tier` and `read-queue`, `backend-rocm`'s step under a host tier (no expert that left a slot held), `moe::check_reply_need` on every backend, `moe` and `server` cover it (docs/TESTS.md).
  Measured (Qwen3.6-35B-A3B Q4_K_M, `--cpu-moe --expert-cache 3gb --expert-host 18gb`, 128 tokens after 751, one MI50 on ROCm, renderD137, ids equal in every run): decode per round over main b203829fc, median.

  | cell | arm | tg tok/s median [min-max] | tg / main | file reads |
  |---|---|---|---|---|
  | r4, file cached, 8 rounds | no copy back (fbe01cecd, this change's behaviour) | 15.06 [14.44-15.97] | 0.993 | 749 |
  | | copy back into pageable frames (73fa85285) | 12.65 [12.40-16.18] | 0.859 | 433 |
  | | copy back into registered frames (43b203aa0) | 14.28 [11.91-14.69] | 0.924 | 433 |
  | | main | 15.16 [13.86-17.46] | 1 | 1135 |
  | | layout control (243dfc9bf) | 15.48 [14.15-20.11] | 1.058 | 1135 |
  | r5, file on the pool, 4 rounds, shared disk, noisy | no copy back | 13.32 [2.52-14.84] | 1.888 | - |
  | | copy back into pageable frames | 13.67 [10.35-14.14] | 1.605 | - |
  | | copy back into registered frames | 10.83 [8.38-14.48] | 2.054 | - |
  | | main | 7.46 [4.06-12.34] | 1 | - |

  Into pageable frames HIP copies the slots back synchronously on the reader's thread (about 0.49 ms an expert, calculated); registered frames still wait 290 ms on the DMA in r4, and a kept leaver takes a resident's frame (3538 let go against 749). r5's copy-back arms are inside its noise, the no-copy-back arm's 2.52 of its first round included, so no gain of a copy back is claimed.
  Part one alone on main 56dedb985 (6567836b1): greedy ids and logits equal main's on Qwen3-0.6B (CPU, f16, int8) and Qwen3.6-35B-A3B at int8 with the host's tier, and on the setup of the table over 8 rounds the prompt reads at 343.0 against 328.8 tok/s (1.046 paired) and decode runs at 17.67 against 16.89 (1.076), beside a layout control at 1.060 and 1.026, so it is not slower and no gain is claimed.
- **Left:** it lands with this tree and not alone (PR 1965), so the gates of AGENTS.md run once at the tree's landing head, the device runs of `moe::check_reply_need` and the step under a host tier among them; the DeepSeek-V4.1-Flash 40G cell on four MI50s must not be slower than main.
  The copy back by DMA into registered frames with no host wait, ordered by a device event, with a keep-reuse counter and timed on a cached and a disk cell, is issue 2126; a single copy of an expert across card and host (PR 2093) is its step after the copy back's. The planner, forecasts and reads ahead are part two (PR 2083), and held layers PR 2063, on branches of their own.
- **Gotchas:** need, the read class and the `decode` pick counts come from `BatchEntry::reply`, which only the code dispatching a generated token or a verify sets, never from rows or extent (a one-token prompt and a replayed slice have extent 1); the runs carry it in the call (`RowRun::reply`), not `ExpertSlots`.
  A step with any reply row reads first; its mark ORs `kExpertReply` into the experts reply rows picked (every entry, or up to 4 stretches; a step of more stretches adds no need and counts `reply_cut`), and the wave writes it as the pair's second word, which `take` reads as the pull's need before the reader writes the ring entry there; the one-row counters stay as they were.
  A serve pass holds one reply stretch, as `Scheduler::form` adds its decode and verify entries before any prompt slice; the cut serves direct callers alone. Every copy of a run keeps the flag, a tensor group's cut parts (`Model::cut_parts`) included, which `placement`'s `reply_runs_cut` holds.
  A prompt's pull takes a free frame and pushes no expert out: a rule that gave it no frame left free frames unused, and one that let it take a card resident's frame could push out what decode needs (review of 2026-12-21).
  For issue 2126 (reviews of 2026-12-22): a slot copy back cannot wait on the device behind copies that wait for the step, since the step waits for the reader's ticket, so it needs a stream of its own at the device's highest priority, opened at construction in the order the backend opens its streams where the loaded model fixes that a copy back runs, never lazily at the first copy, which cost 8-62 ms in a probe and can reorder the queues.
  The copy back is ordered by a device event, not a pull kernel spinning on a word, which risks forward progress on gfx906; a per-wave event was withdrawn in review (one reader per ring).

### The host tier's record of each card slot's expert (2026-12-22)

**Goal.** The host's expert tier knows which expert each card slot holds, on every backend whose cached layers have a host tier, so its readers (PR 2083's forecasts and guesses, PR 2126's copy back) share one record instead of each carrying it.

**Done.**
- `ExpertTier` keeps a record a layer, by slot the expert and by expert the layer's pull count when it came in, started by `add_layer`, moved by `take`, rewritten by `reseat` from `Model::restore_homes` and emptied by `ExpertRing::raise`; `seated(layer, expert)` reads it, and `warm_ranked` reads it in place of the load's card flags ([backends-expert_tier](src/backends-expert_tier.md), One need).
- `expert-tier`'s `slot_record_follows_cards`, which fails on part one; with the change `expert-tier` passes 89 checks (MSVC, Windows) and `dead-code` passes.
- A ring's state reaches its tier only while the tier's `alive()` has not expired, since something else may hold a state buffer after its tier goes; a state buffer serves one layer of one tier for its life ([backends-expert_ring](src/backends-expert_ring.md)).
- `gpu-core` raises a ring fault over four cached layers on the fake device: the two whose states live have their records emptied, one whose state buffer went keeps its record, and one whose tier went is not reached (passes, MSVC, Windows).

**Left.**
- The card gates of a tier change: `expert-tier`, `placement` and `backend-rocm step` on an MI50, byte identity against main on the CPU and a card, then the landing gates.
- PR 2083 and PR 2126 stack on it, drop their own copies of the record and read this one; it lands in the stack of its first live reader, not alone.
- A check that a warm-up's `Model::restore_homes` leaves `seated` equal to the homes: no model test has a host tier yet, so it comes with the first reader's model test.

**Gotchas.** `reseat` needs no wave in flight: `restore_homes` runs between passes and `raise` after the device is idle.

### Where a cached expert's bytes lie: ExpertShape (2026-12-22)

- **Goal:** one owner of where a cached expert's bytes lie in a slot, in the ring and in the host's frame (`ExpertShape`, [expert_shape](src/backends-expert_shape.md)), so every stack's direct file read lands in place and a tensor group member's share and an expert of two stacks read the same layout; nothing slower, greedy ids equal.
- **Done:** `ExpertSlots::shape()` makes it, and the ring's reader, the host's tier and the runtime's home, load and refill loops read it in place of adding strides up; each stack starts in the frame as far into a page as it does in its file, a stack whose stored expert is not whole pages takes no page phase, and the tier's lead and extra page are gone.
  Native `expert-tier`, `backend-rocm`'s step (a tier of whole-page stacks after file leads of 1, 3 and 2 KiB, read at each stack's offset), `moe` and `server` cover it (docs/TESTS.md).
- **Left:** the gates of AGENTS.md at the landing head; `ExpertSlots::Stack::part` and `frame_at` have no caller until a tensor group member's share is set (PR 1648).
- **Gotchas:** a test that adds strides up instead of reading `shape.at` passes on a contiguous frame and fails on a padded one; the step's tier case failed on such an oracle, not on the cache (review of 2026-12-22), so the tests read every stack at its shape offset.
  A stack that is not whole pages takes no phase, since a phase there would grow the frame by a page for a read that cannot land in place anyway.

### The expert ring's reader leaves a reused half alone (2026-12-21, issues 2089 and 2048)

- **Goal:** the reader of a wave that took nothing counts it once and reads none of the wave two after it, which the device may write into the same half once the empty wave's own ticket is there.
- **Done:** expert-tier's `empty_wave_leaves_reused_half`, failing on main (the reader copied the later wave's pull), then `ExpertRing::fill` reading the half's ticket after the pulls (`self_ticketed`): the device writes a later wave's words after the empty wave's ticket, so pulls seen without it are the wave's own.
  No kernel changes: ROCm, CUDA and Vulkan write the empty wave's ticket after its tag as before.
- **Left:** CTest and the suite on an MI50, byte identity of Qwen4-35B-A3B and DS-1214 with the expert cache against main, the wave counts of two runs of one command equal, one timing round, the hosted run; PR 2077's `await_tag` takes the same ticket once it rebases on this.
- **Gotchas:** pulls stay bit-safe on main, since the later wave's own fill rewrites the entries before its ticket; the cost was copies and counts of pulls that were not the wave's.

### The expert ring's reader goes by the wave's tag on Windows ROCm (2026-12-21)

- **Goal:** a cached step ends on Windows ROCm however fast the host recorded it: the reader waited for the wave's event, which read not ready behind the pull that waits for the reader.
- **Done:** expert-tier's `late_ticket_fills`, failing on main, then `Api::batched_events` (ROCm on Windows alone), `ExpertRing::Source::by_tag` and `await_tag`; `llmx_expert_wave` stores its tag last, with release.
  A ticket's wait on a device with an expert ring naps with `core::poll` too, where Windows rounded its 50 us sleep up to 15.6 ms. Traced on an R9700: wave 6's tag was written and its event read not ready until the run was ended.
- **Left:** `llmx-backend-rocm-test step` on the R9700, CTest and the suite on an MI50, `rocm-isa`, Qwen3-0.6B ids and one timing round against main, the hosted run.
- **Gotchas:** the hang needs the Windows runtime, so no hosted runner shows it on a device; `llmx-backend-rocm-test expert-frames 9000` shows it there.

### Host memory for plain copies only where a server keeps a host cache (2026-12-22)
- **Goal:** no device pins memory a command never uses. Each ROCm or CUDA backend pinned 256 MiB for its two host rings when it was made, 1 GiB of a 20 GiB container over four MI50s (measured), and only a server's host cache moves anything through them.
- **Done:** a ring's slots are pinned by `Backend::ready_plain`, which the load calls for a server whose host cache is on, or by the first copy that takes the ring.
- **Tests:** gpu-core-host-ring counts the slots before and after `ready_plain` and at a first copy without it.
- **Left:** a card's suite with the server component, and the cell of the block below.

### A frame the host's expert tier gives back frees its memory (2026-12-22)
- **Goal:** the tier gets the memory of the frames it gives back. On ROCm on Linux most of it stayed taken, so the tier saw no more room and gave back further frames.
- **Done:** `core::HostPages::decommit` takes the access before the memory, since the driver faults a registered frame's pages in again in between ([core-host_memory](src/core-host_memory.md)).
  Measured on DeepSeek-V4.1-Flash-1214 MXFP4 int8, four MI50s, a 20 GiB container, a prompt of 17k tokens, before the change: 164 frames given back still held 2.87 GiB, and the tier ended with 290 experts in 5.08 GiB.
- **Tests:** file-reader's decommit under the kernel's writes, in the hosted workflow on Linux. On the base it fails in 5 runs of 5, with 7,517 to 8,951 of 51,200 pages left.
- **Left:** the same cell with the change: ids, the tier's size, prompt and reply.

### Large pages for the host tier's frames (2026-12-22)
- **Goal:** the frames of `ExpertTier` are registered for the devices sooner, since the driver's work for a frame grows with its pages and the devices, so more experts are read in place early in a session.
- **Done:** `core::ask_large_pages` at each commit of a frame, shared with a tensor group's host memory, and `core::large_page_bytes`, whose figure ends the `expert tier:` line; where the system gives no large pages the frames stay on small ones.
  A registration by `hipHostRegister` takes 11.72 ms a frame of 18.8 MB for four MI50s on 4 KiB pages and 2.05 on 2 MiB pages (280 frames, measured outside llmx).
- **Tests:** expert-tier's `frames_ask_large_pages` and file-reader's mapping text, both in the hosted workflow.
- **Left:** the effect on DeepSeek-V4.1-Flash-1214 is not measured yet. A cell over four MI50s compares prompt, reply and peak memory with the tree without it, and the change comes out, as one commit, if it loses beyond main's own spread.
- **Gotchas:** the request must follow each commit, as a decommit leaves a fresh mapping; a frame's last, partial 2 MiB block stays on small pages.

### Expert pulls copied beside a device's work: Backend::land (2026-12-22, issue 2080, on the DeepSeek offload tree c43685850)
- **Goal:** a missing expert's bytes go from its registered frame in host memory to its slot by the card's copy engine while the card computes, each stack as soon as it is there, in place of a kernel that reads the frame on the compute stream.
- **Done:** `Backend::land` and `lands` for ROCm on Linux (docs/src/backends-backend.md, Copies beside the work; docs/ROCM.md, Streams), and their one caller, `ExpertRing::Landing` (docs/src/backends-expert_ring.md); `ExpertRing::run` gives each wave `land`, false where products recorded after it still read its slots.
  A pull that cannot land reads its frame in place, counted by its reason in the exit line and under `pulls`.
- **Tests:** gpu-core's `land_checks`, backend-rocm's `land_copies`, `streams_check` and `expert-frames`, expert-tier's `ring_lands_frames`, placement's `expert_schedule`, moe's path counts.
  The hosted workflow runs all but backend-rocm's, which need a card.
- **Left:** the card runs of this head and the DeepSeek-V4.1-Flash cell on four MI50s; an earlier build, 0f76e6c86, gave equal ids on Qwen3.6-35B-A3B with an expert cache. Then landing the pulls beside copies back, once both directions name signals (CopyRing).
- **Gotchas:** a piece's `hold` is the caller's until the word has come; the call takes it only where a failed copy may still run.
  `land` takes the ticket of the last submission on its destinations and refuses while it is not `done`, since a word a kernel stored does not free them.
  Early calls and the ticket's call rely on one engine running its copies in order.
  A copy that depends on an HSA signal waits for the runtime's host side, 2.8 to 4.9 ms at p90 even idle, so the engine's ring order and not a signal puts the word after its data.
  The Radeon VII cannot run `land`: ROCm on Windows has `lands` false.

### Expert pulls read in place from the host's tier (2026-12-21)
- **Goal:** a device expert cache's pull reads an expert the host's tier holds from its frame at its host address, with no host copy into the ring, the bits unchanged, and every pull counted by the path it took.
- **Done:** the failing tests (expert-tier's `device_reads_frames_in_place` and `ring_holds_frames_a_half`, backend-rocm's `expert_frames`), then the change: `Backend::pin_frame`, `ExpertTier::registrar(kind, make)`, the one owner of frame registration, which keeps the first in-place device's kind and `pin_frame`, refuses and counts a device of another kind (`Counts::other_kind`) and starts the thread beside the reader that makes every registration (in place of a maker each `take` carried), `pinned` and `release`, `ExpertRing::Held` and `Paths`, `kInFrame` entry words read by `llmx_expert_pull`, `RingCounts` `in_frame`, `no_frame`, `late`, `unpinned` and `no_place` on the stderr expert cache line and in the `matrix-paths` record's `pulls`, and the time the tier's thread spent making registrations, refused ones included, and giving a shrink's frames back, on the `expert tier:` line.
  The load's view of the whole tier (`Model::home_stacks`) is a local of the load and goes before its first pass, so frame 0's registration is not blocked by it; backend-rocm's test reads a warm expert in frame 0 after such a view.
- **Left:** backend-rocm's `expert_frames` on two MI50s, card 1 reading frames registered through card 0 at 0.8 or more of its own pinned rate; the gates for device code (CTest and the suite on an MI50, byte identity against main on DS-1214 and Qwen4-35B-A3B with the expert cache, `rocm_isa.py` on `llmx_expert_pull`, a timing round against main with the five counts, the Radeon VII check, one Windows ROCm run with `no_place == pulled`, docs and dead-code, the hosted run).
- **Gotchas:** CUDA reads every pull through the ring (`frames_in_place` false, counted `no_place`) until a rented card has run it; a step served by the lookup alone keeps up to `2 * kHalf` frames a card held until the device's next fill or `sync`.
  A shrink's drop of a registration runs on the tier's givers (`ExpertTier::give`): `hipHostUnregister` spins until the device's streams drain, and on the reader's thread or under the tier's mutex it deadlocked with the pull waiting on the reader's next ticket, which backend-rocm's forced shrinks showed 5 of 5 on an MI50 and expert-tier's `drop_waits_beside_the_reader` holds on the CPU.
  The same thread makes every registration, asked for at the frame's commit and answered beside the reader, as a registration may wait on the process's registrations; the reader copies a frame's pulls until then (`late`), reads a fill in place where its registration ended during the file read, and the thread registers the load's frames when it has nothing queued; the tier reserves the thread's queue and its frame lists when it is made, so nothing on the reader or in a shrink allocates.
  The change opens no stream and copies nothing back, so backend-rocm's `expert_frames` is a runtime witness of the stream rule for it: two highest-priority streams copy from the device into registered frames while a pull waits on the reader, at four hardware queues with more streams open than queues.
  What it shows: on an MI50 both copies' submits and events end while the pull waits and the step's last ticket stays outstanding, so a highest-priority copy into a registered frame neither waits behind the pull nor ends it.
  What it does not show: the four plain streams' copies also ended while the pull waited, 4 of 4, so they did not queue behind it, and the hazard of a plain stream's copy waiting behind the pull on a queue they share was not reproduced; the check holds the rule, it does not prove the hazard exists on this runtime.

### A layer's close keeps its most needed experts (2026-12-22)
- **Goal:** the DeepSeek reply after a 17k prompt under a 40 GB host is no slower than main's 3.63 tok/s, with the prompt gain kept; without this the tree gave 2.88 and with room lending 3.24, since a layer gave its borrowed slots back with its most needed experts in them.
- **Depends on:** room lending and the count of picks on the card, which ranks the experts; they land together.
- **Done:** `ExpertLend::need` and `ExpertTier::needs`, the close's waves (`ExpertRing::close`, `llmx_expert_keep`, `expert_keep.comp`) whose pulls copy from slot to slot, `lend_to` taking a layer's slots last while such waves are under way, and counts: `expert close:` and the pulls of the first and last 32 one-row steps under `--verbose`.
  An expert that loses its slot goes without a copy back where it is needed no more than the least needed one the tier alone keeps, and a close after a fault moves nothing.
  The tests: expert-tier `close_keeps_needed_experts`, `close_copies_needed_experts` and `close_beside_others`, gpu-core's refused and faulted closes, `lend_run` with `keep` on both GPU backends, arch-deepseek4 `held_lend`.
- **Left:** the device tests, the 20 GiB cell against main at 17k + 128 and 744 + 256, the copies back a close waits for, and as a change of its own fewer slots left empty after a prompt.
- **Gotchas:** copying 120 experts of 13 MB from slot to slot takes 4.8 ms on one MI50, but a close's wave also waits for the copies back of the experts it replaces.

### Copy back and one copy in the host's expert tier, issues 2126 and 2093 (2026-12-22)
- **Goal:** where a device reads tier frames in place, a wave copies the slot of an expert a pull takes off its card into a registered frame of lower need by DMA, before the pull overwrites it, with no host wait on the pass and the bits unchanged.
  2093 on top: an expert has one copy across its card and host memory (docs/src/backends-expert_tier.md, One copy and Prompt passes).
- **Depends on:** issue 2126, which this tree holds; both land with it.
- **Done:** the failing tests: expert-tier copy back, backend-rocm `expert_copy_back` on frames 1 KiB in, and the gpu-core mirrored fake for the ticket's address.
  The change: `Backend::ready_frames` (the load's call, which also registers the tier's frames beside the load), `queue_expert_slots` at `ExpertShape` offsets, `ticket_expert_slots` through `device_ptr()` and `wait_expert_slots`; `ExpertTier::registered`, `Counts::left/kept/lost/stranded/back_syncs/seated/met_filling` with a count for each cause a leaver got no frame, and `Held::strand`.
  2081's backend-rocm check "the tier holds no expert that left a slot" now reads held == kept, since the tier case calls `ready_frames` as the load does.
  2093: `ExpertTier::Rank`, `bind`, `end_pass`, a flight for every prompt pass, whose own layer no leaver takes from; a held step no longer takes the slot lookup, which skipped the wave that closes its layer.
  An expert's need counts every row that picked it, card hits and prompt rows too: the mark and lookup kernels add to a count in the layer's state and store it in a host table the tier reads.
  MEASURED: the mark at 4096 rows of 6 picks takes 74.0 us in place of 39.2 on one MI50, at one row 6.5 in place of 4.0. MSVC: expert-tier passes 1420 checks. MEASURED on one MI50 at 80952155c: expert-tier, gpu-core and `expert-frames 2` pass; `backend-rocm step` failed in `check_reply_need` alone, whose counts did not know copy back, corrected and not rerun.
- **Done:** a prompt's leavers leave the frames of the layer the pass is at to its next waves. Before that a 744-token prompt of DeepSeek-V4.1-Flash-1214 MXFP4 on four MI50s with 40 GiB of host experts was served 568 pulls from host memory, against main's 1455; the count after it is still to be measured on the cards.
- **Done:** what a prompt leaves for its reply. A prompt's row adds kPick over the root of the rows its prompt runs (`RowRun::prompt`), each prompt of a step by its own, so a long prompt does not outweigh the replies beside it; a prompt's last step at a layer (`RowRun::ends`) takes one round more and leaves its most picked experts in the slots, whose ages follow their picks.
  CALCULATED, a replay of recorded DeepSeek-V4.1-Flash routes on 12 texts, disk reads a token over a reply's first 64 tokens after 744 prompt rows: 27.1 with the slots chosen and aged as before, 16.5 with this change, both at the root weight; over tokens 0 to 255 no text of the 12 reads more, the least gain being 6%.
  CALCULATED, the same replay for two users, 12 pairs, disk reads a token after the second one's prompt, both replies together: 46.6 after 4096 prompt rows against 48.0 with the slots chosen as before and 53.7 with every row at full weight; 45.3 after 744 rows against 47.4 and 45.2.
  Against the slots chosen as before no user reads over 1% more, and the prompt reads 0.5% more, its one round more; against full weight the worst pair reads 3% more after 4096 rows and 10% more after 744, where a short prompt's own reply weighs less beside a running one.
  An earlier figure of 18% for the worst pair was a fault of the replay, which gave the second user another text's prompt.
  CALCULATED, one user, 744 prompt rows, pulls a token over a reply's first 256 with 5260 and 5960 slots: 25.4 and 21.5 as before, 20.0 and 15.9 with this change, 7.4 and 5.0 for a choice that knows the reply; slots kept by decayed need instead of age are worse at the start and at best 6% better after token 256.
- **Done:** a fault of the change's own Vulkan mark, found by the wave twin: it read a push constant array at each lane's own index, which Vulkan does not allow, and RADV gave a subgroup of 64 its first lane's weight, so a step of several stretches weighed up to 63 entries by their neighbour's. It reads one stretch at a time now. READ from the code objects of all targets against the tree's: only the mark, wave, look and round kernels change, none with a spill or scratch; the wave grows from 888 to 1864 instructions on gfx906 and the lookup from 189 to 259, its count of picks.
- **Left:** backend-rocm `expert-frames 2` on two MI50s, CTest and the suite at the head that lands; from the tree's DeepSeek run, the experts still held twice (`N also on a card`) against 1602 of 2284 before, the pulls that met a frame still filling, and the leavers by cause, `with no registered frame` near 0.
  A device that refuses part of the frames leaves those with the load's experts; the Vulkan copy back is issue 2177.
- **Gotchas:** a positional `Frame` initialiser set `kept` where `back` was meant once the chain added `kept`, so `registered` sets `back` by name.
  `take`'s `pass` comes before `backs`, so a call that means `backs` passes `pass` 0.

### The mHC step of a DeepSeek reply in one launch (2026-12-22)

- **Goal:** a reply row's `hc_expand`, F32 mixes product and `hc_coeffs_collapse` between two sublayers as one `llmx_hc_step` launch with their bits, on 64-lane waves (`docs/src/backends-gpu.md`, The mHC step).
- **Done:** the kernel, its plan row `hyper_step:0`, the held expansion and product in the GPU backend, `hc_step_bits` in `backend-rocm`, the spill check in `rocm-isa` and the docs.
  The kernel alone, on one MI50 over 9 rotated rounds of 160 steps, takes 16.2 us against 38.0 us for the three with warm caches, and 28.3 against 51.0 us with other data read between steps, with equal bits.
  In the model, DeepSeek-V4.1-Flash cut to 20 layers at int8 on one MI50, 4 rotated rounds on the offload tree: reply 35.09 against 33.13 tok/s (+5.9%), prompt of 744 tokens 493.6 against 493.5 tok/s, the same 96 greedy tokens.
- **Left:** `backend-rocm` and `rocm-isa` on this head, two cards by layers and at tensor width 2, and review of the merge.
- **Gotchas:** an earlier form that left the expansion out gained nothing in the model.

### A server's replies beside a prompt held in lent slots (2026-12-22, with the held prompts)
- **Goal:** a server's widest pass takes no device memory its plan does not count.
- **Done:** the plan asked whether the expert slots hold a prompt's rows alone, while a server's pass has a row a decoding request and its drafts beside them. Where those rows needed a slot more than the device lends, the pass made its arena over every row. `lends_rows` now asks for both, and `Model::ensure` refuses a pass past what the slots hold in place of growing the arena.
- MEASURED on the small DeepSeek file on the CPU (`held_beside`): 136 held rows and one reply took an arena of 233792 bytes where the plan counted 43072; with the change the device lends for up to 132 rows there, and every pass keeps the counted arena.
- **Left:** no run on a real model has shown the fault, which needs held rows that fill the lent slots to the last one.
- **Gotchas:** main without lent slots counts these rows and does not have the fault.

### DeepSeek-V4.1-Flash-1214 real-file gate (branch docs/dsv41-real-file-gate, docs only, issue 1214)

- **Goal:** the 1214 file's correctness gate as decided on 2026-12-15: Part A, the layered check with float64 per-op bounds, and Part B, llmx against the reference's own one-ulp noise with limits frozen before llmx is scored (docs/DEEPSEEK4.md section 5 item 3, docs/PRECISION.md, Released files whose reference parts from itself).
- **Done:** the rule, the prompts, the frozen limits and the run of 2026-12-16, which failed Part A on issues 1495 and 1518; and the run on main 56dedb985 of 2026-12-22 with those fixes and 1572's, where Part B passes and Part A has four rows over in one op, the attention's input (docs/DEEPSEEK4.md section 5.1).
- **Left:** the four rows, for which no fault of llmx is found and no bound is changed; the project owner's decision whether a rounding-only op's reference error is its worst over a fixed list of F32 orders; the commands in docs/TESTS.md once the reference tool's calibration, scorer and op replay land.
- **Gotchas:** a flip found by pushing an input by 1e-5 relative is within reach of almost every attention row over its bound, so a row is excused only when the op meets its bound with llmx's own codes forced; a compiler change alone moves llmx's largest logit error from 4.89 to 3.28.

### Mistral 5 (nemochonk) on Vulkan (2026-12-19, branch feat/mistral5-vulkan on main 7ca86c23b)

- **Goal:** run the four `nemochonk` ops (`Op::delta_product`, `Op::norm_gate_first`, `Op::clamped_relu_sq`, `Op::logit_bias_routing`) and `KVView::first` masking in `indexer_scores` and `sparse_attention` on the Vulkan backend while keeping all 449 existing `main` SPIR-V modules byte-identical and recording the Qwen4 QSA MTP (`draft_first = 1`) move onto the `_first` sparse builds (issue 1839, [NEMOCHONK](NEMOCHONK.md)).
- **Done:** dedicated Vulkan shader builds for `delta_product` and `delta_product_short` (`LLMX_PRODUCT`, skipping `q` staging on intermediate substeps and sharing `delta_rule:0`), `clamped_relu_sq` (with its `LLMX_PRESERVE_F32` twin and flat 16-bit activation twin when `n % 32 == 0`), `gated_rms_norm_first` (`LLMX_GATE_FIRST`), `route_biased_logit` (`LLMX_LOGIT_BIAS`), `indexer_scores_first` and `indexer_scores_tile_first` (`LLMX_INDEX_FIRST`, sharing `index_scores:0` with no batch tile bypass), and all 24 `sparse_attention*_first` builds (`LLMX_SPARSE_FIRST`, selected per view so `first == 0` views stay on the unchanged builds). `views.glsl` keeps `VIEW_WORDS = 6u` and stores `KVView::first` in slot 5 (unused by all existing shaders). Commit 1 (`c83850fac`) adds `check_sparse_first` (including f16 KV, mixed `first == 0` / `first != 0` calls for both `sparse_attention` and `indexer_scores`, and a filling-tile `KVView::first` case held bit-exact against the row kernel), `KVView::first` coverage in `tests/plan_twins.hpp`, an isolated single-call mixed-view split witness, and a full 24-build `_first` sparse matrix check with 31 new kernel launch witnesses in `tests/backend_vulkan.cpp`; verified RED on one MI50 under RADV (`vulkan: no delta product or decay floor (Op::delta_product)`).
  - **Compiled code (hand check on one MI50 under RADV; no hosted runner has a Vulkan GPU):** 449 of 449 `main` SPIR-V modules (`generated/vulkan/*.inc`) are byte-identical (`CHANGED=0`, `ADDED=32`); `llmx-backend-vulkan-test --isa` against `main` shows 602 of 602 common MI50 RADV ISA dumps byte-identical; all 32 added pipelines (`clamped_relu_sq` float-preserving, `delta_product`, `delta_product_short`, `gated_rms_norm_first` + `_x8`, `indexer_scores_first`, `indexer_scores_tile_first`, `route_biased_logit`, and all 24 `sparse_attention*_first` builds across `f32`/`k16`/`v16`/`kv16` and `d64`/`d128`/`d256`/`g2`/`g3`/`g4`) compile with 0 spilled SGPRs, 0 spilled VGPRs and 0 scratch.
  - **Correctness:** full `llmx-backend-vulkan-test` passes (`3,125` `check_write_sets` bindings, `7,217,119` `nemochonk` values across `976` bit-exact runs with the isolated single-call mixed-view split and all 31 new builds witnessed, `140,180,155` total kernel outputs, `plan_twins` PASS incl. `delta_rule:0`, `index_scores:0`, and `sparse_vec:0..3` (all 12 plain and 12 `_first` grouped builds held bit-exact to `--kernels generic`)); `tests/run_tests.py --only nemochonk --device vulkan:0 --require-tools` passes (`flash` max logit `2.64e-6`, NLL `1.48e-6`, 47 MTP rows `1.90e-6`; `nano` max logit `2.10e-6`, NLL `1.16e-6`, 47 MTP rows `1.47e-6`, bounds `2e-5` / `1e-5`); ROCm `llmx-backend-rocm-test plan` passes on one MI50 (`117` of `138` rows ran, `122` live, `196` kernels over `302` calls) and `llmx-backend-rocm-test nemochonk` passes (`6,612,447` values, `976` bit-exact runs); CUDA `llmx-backend-cuda-test` builds cleanly (`LLMX_CUDA_ARCHS=80`, build-only, runtime unrun on this AMD host); `dead-code` and `docs` pass.
  - **Qwen4 QSA MTP (`draft_first = 1`) on Vulkan:** Qwen4's QSA MTP drafter now routes through `sparse_attention_vec_d256_kv16_first` on Vulkan (matching CPU `view.first` masking), while the trunk stays on unchanged `sparse_attention_vec_d256_kv16`. Measured on 2 MI50s under Vulkan (`Qwen4-35B-A3B-Q8_0` + `Qwen4-35B-A3B-MTP-Q8_0.gguf`, `--tensor-width 2 --dtype int8 --draft-max 2`, warm, default clocks): greedy `-n 256 --temp 0 --ignore-eos` on a clean 2-MI50 pair matches 256 of 256 token IDs identically across `M` (`drafts kept: 82/109 60/109` in both rounds) and `H` (`81/107 60/107`, `80/108 59/108`; `drafts kept` varies from run to run with the time-priced `DraftPolicy` in both arms, and in the 3-round runs `C` and `H` swap those counts, while greedy IDs are equal). In 3 rotated rounds (`M C H | H C M | C H M` against `main` and a `vulkan_attention.hpp` layout-perturbed control `C`, host loadavg 30 to 50 recorded in every arm), end-to-end `generate` runs showed no difference outside the host-load noise band (`M 64.96-84.93`, `C 64.27-89.90`, `H 73.18-91.67 tok/s`), while profiled MTP `draft chain 1` total device time is `M 0.9515` / `C 0.9456 (-0.62%)` / `H 0.9491 ms (-0.25%)` on `vulkan:0` (`sparse_attention` `0.09936 -> 0.10112 ms`, `+1.76 us`) and `M 0.8133` / `C 0.8093 (-0.49%)` / `H 0.8120 ms (-0.16%)` on `vulkan:1` (`0.09392 -> 0.09680 ms`, `+2.88 us`); `draft chain 2` total is `M 1.7642` / `C 1.7544 (-0.55%)` / `H 1.7562 ms (-0.45%)` on `vulkan:0` and `M 1.6061` / `C 1.6038 (-0.14%)` / `H 1.5968 ms (-0.58%)` on `vulkan:1` (all inside `C`'s band).
- **Left:** the change is gated and lands by fast-forward with land-20261220-m5v, whose record in [STATUS-2026-12](STATUS-2026-12.md) gives the Radeon VII `--isa` comparison and the timing round with its 16k-context Qwen4 MTP cell. Left: the CUDA runtime check on an NVIDIA card, and the real Mistral 5 Nano and Flash files on Vulkan held to their references and timed; the Nano MXFP4 file over four MI50s under Vulkan gives ROCm main's 64 greedy tokens after a 1983-token prompt, at 4.3 tok/s decode against ROCm's 31.7 (the record).
- **Gotchas:** Vulkan MI50 RADV tests (`llmx-backend-vulkan-test`, `--isa`, `tests/run_tests.py --only nemochonk --device vulkan:0 --require-tools`, and 2-MI50 Qwen4 QSA MTP) must be run by hand because no hosted runner has a Vulkan GPU; `attention_vec.comp` `LLMX_SPARSE_FIRST` uses `fallback = first_pos < visible ? first_pos : visible - 1u` so empty selection slots always load a held block even when `first_pos >= visible`.

### A held pass keeps the head's streams for its logits rows (2026-12-20)

- **Goal:** a held row on DeepSeek-V4.1-Flash takes less of a card, so a 17k prompt on four MI50s with RAM and disk is one pass (design: one held pass a prompt, each layer's experts read once). Layer: model (the arena in `Model::ensure`, the pricing in `held_bytes`), owner: the held pass.
- **Done:** `ModelPlan::head_slots` names the slots the head alone writes, DeepSeek-V4.1's gathered streams and their pre; a held context sizes them to the logits rows and `held_bytes` charges them at `PlacementRequest::logit_rows`. By the plan's widths a held row past the ubatch goes from about 278 KB to 196 KB there (4 x 5120 + 4 floats less), computed and not measured on a card.
  `Model::prefill` now names the step rows when it sizes its chunk, so the first held prompt no longer grows the arena made at the load with the step slots at every held row.
  `held_steps` (`llmx-arch-deepseek4-test --gguf`) fails on the base, a 1024-row held pass's arena 4602496 bytes against 3538576, and passes here with both cases, 8271 checks on the CPU build on Windows; `llmx-placement-test` passes its 1381; `docs` and `dead-code` pass.
- **Left:** the handoff rows, 86 KB of the row, are the next block's (perf/held-handoff-host). Then the feed-forward steps ordered per expert, the server joining queued prompts and the stream ahead. The ROCm build, the four-MI50 p16k cell (pulls, GB read, prefill, decode, ids against main), byte identity and the device suite have not run.
- **Gotchas:** a drafter's plan clears `head_slots`, since DSpark and DFly2 stage a pass's rows in the head's slot. A pass that wants more logits rows than its held context was sized for grows the arena, as any larger pass does.

### A held row's handoff and index rows leave a card whose host-visible buffers are host memory (2026-12-20, PR 1961)

- **Goal:** the second part of the held row's cost on DeepSeek-V4.1-Flash over MI50s: ROCm's handoff buffers are pinned host memory, yet `held_bytes` charged their rows to the card. Layers: backends (the fact, `Backend::visible_on_host`) and model (`held_bytes` and `held_host` in `place.hpp`, their one owner; the tier's room in `Model::make_tier`). No second path: the fit reads one more fact of the device.
- **Done:** `Backend::visible_on_host()` is true on the GPU core (ROCm and CUDA, pinned host memory) and false elsewhere, Vulkan's host-visible buffers being device memory; `budgets_for` carries it as `DeviceBudget::visible_on_host`. On such a device `held_bytes` leaves the handoff and index rows out, and `held_host` gives what they take of the host beyond the ubatch's: each device's index rows and a sending device's handoff buffers, as `Model::ensure` makes them. `cached_slots` keeps the held rows inside what the split leaves the host, `Placement::held_host` is named in the plan's `held rows` line, and the host's tier reads its room less that until a context holds the held rows, so its load does not fill memory the buffers take next.
  By the plan's widths a held row on an MI50 goes from about 196 KB to about 110 KB (4 x 5120 + carried floats of handoff and the index rows less), computed and not measured on a card.
  `placement`'s `held_rows_leave_host_buffers` fails on the base (30102 rows held with and without the fact) and passes here, 34402 against 30102 on its fixture; `llmx-placement-test` passes its 1382 checks and `llmx-arch-deepseek4-test --gguf` its 8271 on the CPU build on Windows.
- **Left:** the handoff buffers stay at the held rows, about 1.47 GB each at 17k rows, of pinned host memory (9 to 12 GB over four cards by the counts, not measured). H2 takes them back to the ubatch's: a held pass crosses a ubatch at a time through the fitted buffer under the Handoff's device-side order, after a check that one Handoff takes repeated cycles in one submission on ROCm and Vulkan. The ROCm build, the four-MI50 p16k cell (held rows, pulls, GB read, prefill, decode, ids against main), byte identity, the device suite and the Radeon VII check have not run.
- **Gotchas:** the index rows are host memory on every backend (`Scratch::indices`), and stay charged to a device without the fact as before, which only overstates its held row by `index_width` words.

### A held pass crosses a stage boundary 16 MiB at a time (2026-12-22)

- **Goal:** the pinned handoff buffers of a split give their RAM to the host's expert tier. Layer: model, in the crossing's one owner (`ensure` in `passes.hpp`, `cache_slots` in `place.hpp`).
- **Done:** where a held pass crosses a buffer at a time, a buffer holds 16 MiB of rows (`kCrossingBytes`, `crossing_rows`) and not a ubatch's, but always the replies' set. About 2.25 GiB less in `generate` for DeepSeek-V4.1-Flash on four cards (calculated). `held_crossing`, `held_two_slices` and `placement` hold it.
- **Done:** a server's sender has one wide buffer of the fitted rows beside the small ones (`Placement::wide_rows`), so a prompt's pass of more rows than a small one holds leaves its card as its stage ends, as with a ubatch's buffers, and keeps no scratch set from the next prompt; `prompts_cross_wide` and `backend-rocm handoffs` (`Handoff::clear`) hold it. Where the two together take no less, the buffers stay a ubatch's.
- **Left:** DeepSeek ids, prompt and reply against sizing alone; a 17k prompt with 16 MiB chunks against a ubatch's; 4 requests of 512 to 2048 prompt tokens beside running replies, first token and reply speed, against sizing alone.

### The host's expert tier is sized as the load fills it (2026-12-22)

- **Goal:** on a machine with little RAM every byte that can hold an expert holds one, for prompt and reply; first, no expert is read at the load only to be given back. Layer: model, in the tier's owner (`warm_tier` in `runtime.hpp`) and the row store (`weight_rows.hpp`).
- **Done:** `warm_tier` makes each device's ring (`Backend::ready_frames`) before it reads the room, and only a server's passes, made after the load, are still left out of it (`Placement::passes_host`); a lookup table's row store grows its index with its rows, which took 2 x 256 MiB at the load in a 20 GiB container (calculated); the `host:` line names the passes, the staging and the lookup rows apart. `tier_sized_as_filled` and `store_growth_checks` hold them.
  The lookup rows' stores are not left out of the room: their bound is a quarter of the host's free memory, and a prompt of 17k tokens fills about 0.1 GiB of it (calculated), so the tier would hold gigabytes less for a whole session.
  A run long enough to fill them takes that quarter, or the rows of 1.5M tokens where that is less, from the tier's frames: each pass has the tier read the room again, at most once a second, also where no expert is pulled, and `tier_beside_growing_store` holds it.
  The reserve, 4 GiB until now, is a twentieth of the host's free memory, at most 4 GiB, or what the row stores may take at once or the host's other uses take and return time after time, where one of these is more (`tier_reserve_for`, `Model::tier_room`, `HostSwing`; `swing_moves_no_expert` and `tier_beside_growing_store` hold it): a 20 GiB container leaves 1 GiB, where three 17k-token runs of DeepSeek-V4.1-Flash took at most 342 MiB in two seconds after the load (measured, 10 samples a second).
  The largest step a store takes at once is its index doubling, 256 MiB for each of DeepSeek-V4.1-Flash's two tables at 5 GiB of stores (calculated), inside the reserve in a container of that size; on a smaller host that step is left free in the reserve's place.
- **Left:** DeepSeek-V4.1-Flash on four MI50s in a 20 GiB container before and after: equal ids, frames given back, disk experts a token, prompt and reply; then the smaller reserve; the recorded `host:` lines in docs/SEVERAL-GPUS.md and docs/EXPERT-OFFLOAD.md keep the older wording until those runs are repeated.
- **Gotchas:** about 4.3 GiB of a 744-token run and 8.2 of a 17k one beside the tier have no name yet; traces of both are queued.

### Replies run beside a held prompt of several slices (2026-12-22)

- **Goal:** a reply or a short prompt beside a long prompt read in several held slices waits for steps, never for a slice's whole stage.
- **Done:** a slice forms only once the slice before it has left the first stage's scratch set (`Model::first_stage_kept`), and `take_chunks` starts a round as it gives the set back (`ExecContext::freed`); `joiner_beside_held` of `llmx-arch-deepseek4-test --gguf` holds both over devices of unequal speed.
  Measured on the fakes, second device four times slower: at most 12 (2 devices) and 6 (4 devices) of its steps between two passes of a reply before, 2 and 2 after; the first device's last slice begins with 12 and 8 of the slow device's steps left before, 21 and 10 after.
- **Left:** the serve run on four MI50s before and after, and the landing checks.
- **Gotchas:** devices of equal speed do not show the fault, as a slice there hardly waits for the set.

### A short prompt joins a held prompt (2026-12-21, PR 2063)

- **Goal:** a short prompt sent while a long held prompt is read gets its first token without waiting for that prompt's end. Layers: the model keeps the scratch and the turns, the scheduler forms and posts the pass.
- **Done:** `Placement::join_rows` keeps a joiner's rows in the replies' scratch set (`cached_slots`, `join_bytes`); `Scheduler::joins` and `Recorder::takes_urgent` decide which prompt goes between a held pass's steps; a held pass is paced at every stage and its first stage has a thread (docs/SERVER.md, The round).
  A device's scratch turns moved from `Device::recording` to `Device::turns`, since a held step keeps the recording lock while it waits for its experts; replies beside a held prompt gain from it too.
  A prompt too long to join is never the plan's quick prompt while a pass is held, which no pass then carried.
  `joiner_beside_held` (`llmx-arch-deepseek4-test --gguf`), with joiners sent at each of two stages and at the last two of four, fails on the base, where a joiner's pass never forms beside the held one, and passes here on the Windows CPU build with 9163 checks, `llmx-server-passes-test` with 122905542; a 4-token joiner's queue and first token took 663 ms there before the first stage had a thread and 16 ms after.
  A joiner's stage is recorded by the held stage's own thread between two of its groups, on the device's one stream, so the backend's per-device scratch is never shared by two passes at once.
  The docs and dead-code components pass on the ROCm build.
  On 2026-12-22 the chain under it was restacked onto part one 57286f785 (PR 1965), with the tier's hold lifecycle moved into 1973's change; the figures above were taken before the restack.
- **Left:** at the restacked head, the ROCm build's deepseek4 and server components and CTest on two MI50s, the join width's sweep (`kJoinRows` 128, 512 and 2048) and the DeepSeek-V4.1-Flash serve cell on four MI50s at 40G.
- **Gotchas:** a prompt's own pass behind a held one takes a pass slot until the held one leaves its stage, so with fewer slots than stages plus one a joiner waits for a slot.

### A paced held pass yields after each feed-forward step (2026-12-21, PR 2023)

- **Goal:** a reply that joins a held prompt waits for one feed-forward step of the layer the prompt is at, not for all of them.
- **Done:** `Model::single_record` (model layer, the pass recorder, its one owner) returns from a paced call after each feed-forward step but a layer's last and resumes the layer at `Pass::step` with its mixer recorded once; `begin` clears it. No second path: an unpaced pass records as before.
  `held_late_join` (`llmx-arch-deepseek4-test --gguf`) fails on the base with 4 steps in one of 8 calls and passes here, 32 calls of at most one step, 8292 checks on the Windows CPU build.
- **Left:** the ROCm build, the suite's `deepseek4` and `server` components on MI50s, byte identity of a held prompt's ids against the base, and a four-card cell with a reply joining a 17k held prompt. None run yet.
- **Gotchas:** with a tier that holds a layer's experts for a held pass, a reply's wave now runs between two steps of that layer, so the hold must be the pass's own and not end at the next wave that is not held.

### A held pass is charged its lookup staging (2026-12-21, PR 1973)

- **Goal:** a held pass on a model with lookup tables (DeepSeek-V4.1-Flash's Engram tables) fits what it allocates: `Model::ensure` makes each device's lookup staging over every held row, and the fit priced it at the fitted rows only. Layer: model, in the fit's owners (`split_layers` in `layer_split.hpp`, `cached_slots` and `held_host` in `place.hpp`); no second path.
- **Done:** `split_layers` records what it prices: `LayerSplit::Stage::lookup_rows`, each of the stage's lookup layers' staging on the device a row, and `LayerSplit::lookups`, the layers whose rows and ids a pass in flight keeps on the host. `cached_slots` adds `held_lookups` to `held_bytes`, each buffer's growth past the ubatch as the device allocates it, and `held_host` the growth of `lookup_pass_bytes` for the passes in flight.
  One owner prices a pass's scratch, `WeightRows::Scratch::host_bytes` beside the constructor: whole pages of rows and 45 bytes of arrays a row, where the fit and the held charge both counted 24, so the fitted rows' host count rises by 21 bytes a lookup row a pass. `Stage::operator==` and `LayerSplit::operator==` compare the new fields.
  `held_lookups_priced_as_allocated` fails on the base, 6312 bytes against 8486 at 1024-byte rows, and passes here.
  `held_rows_price_lookups` (`llmx-placement-test`) fails on the base, 0 bytes against 819200, and passes here; 1383 checks on the CPU build on Windows.
- **Left:** `llmx-placement-test` and `llmx-arch-deepseek4-test` on two MI50s, the `docs` and `dead-code` components, and the DS-1214 held rows line before and after (the held rows drop by the lookup share; not measured). The charge takes every pass in flight at the held rows, as the split counts them, though one pass holds rows at a time: an upper bound.
- **Gotchas:** staging a ubatch of lookup rows at a time would take the cost away instead of charging it; not built.

### A held pass crosses a stage boundary a ubatch at a time (2026-12-21, PR 1964)

- **Goal:** H2 of the held row on DeepSeek-V4.1-Flash over MI50s: the handoff buffers back at the ubatch's rows, about 1.47 GB each of pinned host memory less at 17k rows by the counts. Layer: model, in the crossing's one owner (`send`, `receive` and `ensure` in `passes.hpp`, `held_host` in `place.hpp`); the server's `advance` asks one question of the model. No second path for the buffers: a pass of no more rows than a buffer holds sends as before.
- **Done:** where passes hold rows on a pipelined split whose devices run one stage each and whose every crossing a Handoff orders (`Model::chunked`), `ensure` makes the handoff buffers a ubatch of rows, a held pass leaves its rows in its scratch set at the end of a stage (`Pass::stays`), and the next stage's `take_chunks` crosses them a buffer at a time, each chunk a `send` and a `receive` the Handoff orders on the devices. That stage's thread takes the sender's recording lock, then its own, never both; the pass keeps the sender's scratch set (`keep_turn`) until the last chunk's send is recorded, and the scheduler leaves a stage whose set another pass keeps for a later round (`Model::stage_held`). `held_host` leaves a sending device's handoff buffers out by the same rule read from the split (`crosses_in_chunks`). Vulkan has no Handoff and keeps whole-row buffers, as does a split with a CPU, stage rounds or a crossing inside a stage.
  The held pass meets the host tier's held layers, whose lifecycle enters with this change as its first caller; it sat in 1965's WIP 9a7076bbb before the chain was restacked onto part one 57286f785 (docs/src/backends-expert_tier.md, Held layers).
  `begin` numbers the pass (`Pass::held_by`), its slotted steps name the number and stand open and then last (`MoeStep::pass`, `MoeStep::held`), the ring's reader closes a layer after its last step's last wave (`ExpertTier::close`), and `roll_back` calls `ExpertTier::end_holds`, which throws nothing: it marks the pass's flight, the count of its waves in a ring, ended, so its late waves hold nothing, and the flight goes with the pass's own last wave (`wave_queued`, `wave_filled`).
  `held_steps` holds the marks; `expert-tier` holds the tier, with the old held tests ported onto part one's fixture and two more: `rolled_back_pass_leaves_other_hold`, two passes at a layer where one rolls back before its last step and the other keeps its hold until its own last wave, and `ended_pass_by_its_own_waves`, one pass ended with two waves queued beside another that keeps its hold, still ended after its first wave fills and forgotten after its second; the `expert held:` line counts the late waves, and the tests end with no flight left (`counts().flights`).
  `arch-deepseek4`'s `held_crossing` fails on the base (54 takes of at most 262144 bytes against a ubatch's 22272) and `placement`'s `held_rows_leave_host_buffers` too (2201600 bytes of host memory with and without the handoffs); both pass here on the CPU build on Windows, `llmx-arch-deepseek4-test --gguf` its 8278 checks and `llmx-placement-test` its 1382. `backend-rocm handoffs` with 8 chunks through one buffer and no submission between them passed on two MI50s (renderD132 and renderD133) at fa53a8a6e, the probe this change's test commit carries.
  A prompt longer than the held rows on such a split hung in `Model::prefill`: `run_chunks` recorded the second slice's first stage while the first slice kept that device's scratch set, and the stage waited on it with the first slice's next stage still to come.
  `run_chunks` now reads `Model::stage_held` at dispatch, after the round's earlier stages, and leaves such a stage for a later round as the scheduler does.
  `arch-deepseek4`'s `held_two_slices` (a 512-row prompt and one half a ubatch past the held rows, two held slices each at 416 held rows) fails on the base, its watchdog ending the 512-row prefill after 300 s, and passes here, with 240 ordered takes for the 512 rows and one device's bits; suite `deepseek4` passes on the CPU build on Windows.
- **Left:** not built or run on a device. The ROCm build, the suite's `deepseek4` and `server` components on MI50s, and the four-MI50 p16k cells against main (held rows, pulls, GB read, prefill, decode, ids) are queued or owed; CTest, the suites, `server-passes-cpu` with a pass in flight behind a held pass, TSan and the timing round against main wait for the head that lands.
- **Gotchas:** the sender's queue waits at each chunk for the reader's take of the one before, so a device behind a held pass's crossing starts its next work only as the next device drains it; one held pass alone loses nothing, since its stages run one after another, and the cost with a second pass or a decoding request in flight is not measured. The fit reads the rule from every used device of the list and the model from the crossings it has, a subset, so the model never keeps more than the fit counted.

### Held passes run the feed-forward in steps (2026-12-20, PR 1942)

- **Goal:** a 17k prompt on DeepSeek-V4.1-Flash over four MI50s with RAM and disk runs as one held pass, so each layer's experts are read from disk once for the prompt, about 183 GB against 798 GB.
- **Design:** the arena's rows past the ubatch were 510 KB a row there, 344 KB of it the experts' gate, up and act rows, and the scratch another 338 KB, both bound by a feed-forward call's rows and not by the pass's.
  `ModelPlan::step_slots` names the slots one call writes and reads, `Placement::step_rows` the rows a feed-forward step takes, and a held pass past them runs each layer's feed-forward in steps (`Pass::steps`), the layer loop outside the steps.
  `cached_slots` fits the held rows first at steps of a ubatch, then the step rows in what the share has left; layer: model (place, passes), owner: the held pass of PR 1649.
- **Done:** the change and the amended `held_rows_take_priced_scratch`.
  `prompt_moe_step_per_layer` runs the Qwen3-MoE fixture's 20-row prompt on devices that price a routed row's scratch, one device and a layer split: one held pass, each layer in two or more slotted steps of whole ubatches, logits equal to every expert resident.
  `llmx-arch-deepseek4-test --gguf` (`held_steps`) reads 256 rows over slots for half the experts as one held pass in one step a layer and in 4 steps of 64 rows, the prompt's logits and 8 decode steps with the bits of a slot for every expert, which covers the step slots.
  Both fail on the base and pass here on the CPU build on Windows (placement 1381 checks, arch-deepseek4 8267).
- **Left:** the ROCm build and the four-MI50 cells s1, m4, s2 against main (bytes read, prefill and decode a request, md5 equal, other-disk share); the 4k and 8k prompts, whose steps drop from 4096 rows to 2048 where the held rows take the share; Qwen3-MoE byte identity on a device against the base; the docs and dead-code components; the squash into the failing test and the change.
- **Gotchas:** a held pass past the step rows with an entry whose streamed layers run on the device is refused (`Model::begin`), since `ffn_split` is not cut into steps; no configuration reaches it, as `--expert-cache` refuses `--moe-stream-from` and only a partial expert cache holds rows.
  The fit takes held rows before step rows, which is unmeasured where every expert is in host memory and a larger step saved pulls (PR 1649's cells).

### Held prompt rows under a server's automatic KV budget (2026-12-20, PR 1873)

- **Goal:** `serve` without `--kv-tokens` holds a long prompt's rows under a partial expert cache, as `generate` and a server with `--kv-tokens` do, through the same owner (`cached_slots`, `Model::prefill_batch`) (issue 1764).
- **Done:** layer `model`, owner `model/place.hpp`.
  `cached_slots` no longer leaves out an automatic budget, so its held rows take the eighth (`kHeldShare`) of the room the slots have beyond one a layer, as under a budget given by number; `passes_hold` is the one statement of which passes may hold.
  Over PR 1873 the pool is sized by need and the slots take the rest up to the cap, so no slots are kept for a profile's hot experts; `fitted_kv` bisects up to `slots_beside_held` of the cap, one more for every seven, so where the slots reach the cap the eighth the held rows take comes from the pool and not from the slots `--expert-cache` names.
  The failing test is `kv_auto_pool_by_need` (0 held rows on the base); with the change `llmx-placement-test` passes its 1381 checks on the CPU build on Windows, and without `slots_beside_held` its capped case keeps 12 of the 16 slots named.
- **Left:** the measurement on four MI50s with a 40 GiB host tier and disk (DeepSeek-V4.1-Flash-1214 MXFP4, six real requests, main against the change with and without `--kv-tokens`: prompt bytes read, prefill and decode tok/s, greedy ids), queued as cells `af`, `am`, `m2` and `h1`; then CTest, the suite on a device and the hosted run at the head that lands, after PR 1649.
- **Gotchas:** the held rows stay bound by the eighth of the room, about 4096 rows on an MI50 of this model, so a 17k prompt still runs in slices; holding it whole needs the arena lent by the slots (PR 1938) and a feed-forward step whose scratch does not grow with the rows.

### Pooled card slots for a held pass (2026-12-21)

**Goal.** A layer a held pass is working on borrows its card's other cached layers' expert slots while it is open and gives as many back at its close, so a long prompt stops swapping experts through one layer's few slots. Depends on the block above.

**Done.**
- (a) `ExpertSlots::view`, the slots a layer may use now, beside `slots`, its pool's; `ExpertRing::plan` plans over `usable()`, and every view is its pool today, so nothing changes. CTest `expert-tier` (`plan_takes_view`).
- (b) pools, no lend: a device's partial layers of one expert count and stride share one slot buffer a stack and one state buffer, their states in layer order, then the pool's one owner word a slot (tag << 16 | expert + 1) and one age a slot; the map holds pool slots, and `llmx_expert_wave` and `expert_wave.comp` scan the layer's list of pool slots (ascending, the identity list from `base` until a lend). The state's owner and age sections per layer are gone; mark, pull, round and look keep their text with the new offsets. `backend-rocm` `expert_look_bits` runs the step as the second layer of a pool of two.

- (b2) the wave keeps each lane's keys: a view of at most 64 * `kWaveHeld` slots is scanned once a wave, as a take changes only its own slot's key, in `llmx_expert_wave` and `expert_wave.comp` alike. (b)'s list load alone cost 7 to 8% a wave on one MI50; with the keys held, 2-miss steps, 64-want waves of ring 8 and of ring 64 take 19.2, 27.2 and 142.9 us at p50 against e4ed21b50's module's 20.2, 35.7 and 221.8 us, the same slots, maps, ages and counts in every cell (source microbenchmark beside both modules, 133 slots).

- (b3) Vulkan's `moe_group.comp` builds its histogram 1024 experts at a time, so a cached layer routed over more than 1024 pool slots is grouped whole (it was cut at 1024, and Qwen4-35B-A3B's ids differed at 27 and 32 slots a layer); a call of 1024 experts or fewer takes one block with the same sums, and `routed_call` refuses more than 65535. `backend-vulkan` `check_routed_past_group_block` fails without it. The wave count is a separate follow-up.
- (b4) No choice of a routed kernel reads the pool's size: `Backend::Routing` names each entry's own expert, their count and the most a round holds, and `llmx_moe_group` and `moe_group.comp` group by expert and write the slot, so (b3)'s blocks of 1024 are gone. On ROCm a card's pool of more than 1024 slots had sent every prompt from the routed tile to the one-column decode kernel, which changed DeepSeek-V4.1-Flash-1214's text and slowed its prompt. `check_pool_steps` and `check_group_views` hold it on both backends, and reply rows over more than 1024 experts run ungrouped and are counted as `expert_group`.
- (b) gates on one MI50 under Vulkan, main 14b008f5e (m14), base e4ed21b50 (bv1), head 0c7d50991: greedy ids equal in every cell (Qwen3.6-35B-A3B Q4_K_M on the device and with `--cpu-moe --expert-cache 3gb`, Qwen4-35B-A3B Q8_0 at int8 with `--cpu-moe` at 27, 28 and 32 slots a layer, the last over 1280 pool slots, against the base and main at 4gb). `moe_group` compiled: VGPRs 16 to 12, no spill or scratch, LDS and occupancy unchanged, 29 more instructions for the block loop. Timing, 3 rotated rounds on Qwen3.6-35B-A3B Q4_K_M, medians head / base / main: pp512 1329.9 / 1329.9 / 1329.5 tok/s, tg128 126.8 / 128.4 / 125.9, pp16384 980.8 / 980.9 / 980.8, tg32 at 16384 106.9 / 107.2 / 108.0, and with the 3gb expert cache prompt 263.4 / 267.2 / 276.0 and decode 9.9 / 10.1 / 10.5 (host load 28 to 41 throughout, round 3's cached decode slowed in every arm). The cached prompt's -1.4% against the base did not repeat: in 5 more rotated rounds with a layout control (the base with one unused function in `expert_ring.hpp`), medians head / base / control / main are 269.1 / 269.5 / 265.5 / 276.2 tok/s prompt and 16.5 / 16.4 / 16.6 / 20.6 decode, ids equal in all 20 runs; the cached cell's 2% prompt and 20% decode deficit against main is the base's, not this step's. The full `backend-vulkan` run passes on the MI50 with its 194 entries routed over 1280 experts, and on the Radeon VII under Windows CTest passes 134 of 134 with the focused `backend-vulkan` and `expert-tier` runs and the landing gate's ids on Qwen3-0.6B Q8_0 and Qwen3-30B-A3B Q4_K_M with `--cpu-moe --expert-cache 4gb` equal to main's.
- (b) restacked on 9a7076bbb, one MI50 under Vulkan: the full `backend-vulkan` run passes, and greedy ids equal the new base's on Qwen3.6-35B-A3B Q4_K_M on the device and at a 3gb cache, and on Qwen4-35B-A3B Q8_0 at int8 with pools of 1000, 1080 and 1120 slots. Medians base / head over 4 rotated rounds on Qwen3.6-35B-A3B Q4_K_M: pp512 1321.6 / 1322.1 tok/s, tg128 128.5 / 129.5, cached 3gb prompt 269.3 / 272.4 and decode 17.8 / 17.5 (-1.4%). Open: a matched Qwen4-35B-A3B Q8_0 round with experts read from the disk; the ids runs there were not interleaved and had other slot counts, so their times compare nothing.

**Left.**
- (c) the tier's pool, lend by need, the hold rule and return by count, with a host reference wave in `tests/expert_tier.cpp`, failing test first; (d) the wave kernels with view scan, rank word and lender patch, held to that twin, with the compiled-code check of mark, pull, round, look and the products; (e) the cell against main.
- The one-MI50 `llmx_expert_wave` microbenchmark: 133 slots, range views 133 and 384 of 1327, a set view over 1327 and the lender patch on a 64-slot take.

**Gotchas.** The host learns a wave's slots only at `ExpertTier::take`, after the device ran it, so a lender's map entry for a taken slot is cleared on the device, by the slot's owner word, in the wave that takes it.

### Mistral 5 Nano on ROCm and CUDA (2026-12-19, branch feat/mistral5-rocm on main 40879be86)

- **Goal:** run Mistral 5 Nano (Preview) (`nemochonk`) and its MTP drafter on ROCm and CUDA through the GPU core, held to the CPU twins, the tiny fixtures, and the Nano file reference, then follow with Flash ROCm, gfx906 speed optimization, replicated-KV tensor split, and Vulkan on separate branches. Design in [NEMOCHONK](NEMOCHONK.md).
- **Done:** the four ops the GPU core lacked: `Op::delta_product` as `llmx_gated_delta_product` and `llmx_gated_delta_product_short`, `Op::norm_gate_first` as `llmx_gated_rms_norm_first`, `Op::clamped_relu_sq` as `llmx_clamped_relu_sq`, and `Op::logit_bias_routing` as `llmx_route_biased_logit` expanded beside `llmx_route_biased` so `llmx_route_biased` and the qwen35 builds keep identical compiled code (`docs/src/backends-gpu.md`, `docs/KERNELS.md`). `indexer_scores` and `sparse_attention` honour `KVView::first` for the MTP drafter (`ModelPlan::draft_first`) without changing any fast-path kernel in `tests/data/rocm_rows.tsv`. `tests/nemochonk_checks.hpp` holds all four ops to the CPU in `backend-rocm` and `backend-cuda` (`docs/TESTS.md`), `tests/nemochonk.py` probes the MTP block on the configured device, and `tests/data/expected_skips.txt` removes the ROCm refusal skip.
- **Gates:** C1 fails RED on MI50 (`backend-rocm nemochonk` throws `Op::delta_product`). C2 passes `gpu-core`, `gpu-port`, `cuda-driver`, `cuda-sass` (all NVIDIA targets), `rocm-isa` (all 9 AMD targets), `rocm-isa-loops`, 36/36 9-target `isadiff` (`llmx_gated_delta_rule`, `llmx_gated_delta_rule_short`, `llmx_route_biased`, `llmx_gated_rms_norm` 100% SAME), `dead-code`, and `docs`. On one MI50, C2 passes `backend-rocm nemochonk` (6,331,037 values, 976 runs bit-exact), `backend-rocm qwen35` (9,008,752 values, 488 runs bit-exact), and the Python `nemochonk` suite with `--require-tools` (`flash` trunk max logit 3.64e-6 / NLL 9.89e-7, 47 MTP rows 1.71e-6; `nano` trunk max logit 2.40e-6 / NLL 1.46e-6, 47 MTP rows 1.81e-6; bound 2e-5). Whole-model Nano 95B-A7B MXFP4 on 4 MI50s (`--dtype f32`, layer split) passes all 5 file-reference rows (709/709 top-1 agree, 5/5 top-5 overlap at every position, window NLL error 9.80e-8 to 5.90e-7 against 0.02, 33,891x to 204,019x headroom; `wiki-2304` sparse 512/512 top-1, max logit 1.27e-3, 1 tie followed, 0 beyond margin), and 4-MI50 vs CPU greedy generation (default `f16` / `block-int16`) matches 128/128 token IDs identically (64/64 + 64/64; 33.27 and 37.64 tok/s ROCm vs 0.82 and 0.83 tok/s CPU).
- **Left:** lands by fast-forward; Flash 9-card ROCm gate (issue 1837), gfx906 speed optimization (issue 1838), replicated-KV tensor split and parallel serve (issue 1836), and Vulkan (issue 1839) follow on separate branches.
- **Gotchas:** the delta product's decay floor uses a `<` select matching the CPU's `std::max` so a NaN exponent stays NaN; `llmx_clamped_relu_sq` uses device `tanhf` and is checked to a bound against the CPU rather than bit identity; `llmx_gated_delta_product` and `llmx_gated_delta_product_short` park the write-back pointer in VGPR lanes on wave64 targets (`sgpr_spill` 2-3, zero scratch and zero vector spill); enabling `LLMX_DEVICE` in `tests/nemochonk.py` caught GPU `indexer_scores` and `sparse_attention` ignoring `KVView::first` (1.18 error on Flash MTP, fixed to 1.71e-6).

### Photo search with Bing Visual Search and TinEye (2026-12-19, branch feat/photo-bing-tineye on main 3432a0662)

- **Goal:** two reverse image engines that take an upload with no account and no paid API, beside Yandex Images, in the browser service Google Lens already uses, within the same 25 s route, block detection and two-hour pause, with English results.
- **Done:** `search_image_bing` sends the photo to Bing Visual Search alone and `search_image_tineye` to TinEye alone; both need the browser service and are offered only with it.
  `page_matches` opens the engine's own upload page in a new tab (Bing's with `mkt=en-US`, `setlang=en` and `cc=US`), puts the photo in the page's file input as a user's pick does and reads the results page: Bing's visual match cards, whose click-through addresses carry the page base64 encoded, and TinEye's match links with the matching file's name and size.
  TinEye's page loads Google's analytics, so the tab opens in a fresh browser context whose proxy is `browser-proxy`, proxy.py with `--no-google`: every request of the context, its frames', dedicated and service workers' and redirects' included, goes through it, and it refuses Google's names as proxy.py lists them, `google.com` and `google.` with every country ending Google search is served under, the `.google` and `.goog` top-level domains and Google's other domains, each with every name under it, so no request reaches Google by one of those names, and none carries the profile's cookies.
  The context keeps the engines' cookies and history in memory and is disposed when the search ends, and the browser takes `--force-webrtc-ip-handling-policy=disable_non_proxied_udp`, so WebRTC cannot leave beside the proxy.
  A captcha frame, a "verify you are human" or "just a few more steps" page, or Bing's `/turing/` address before the upload, after it or while the rows are read is the refusal that pauses the engine for two hours; each gets 14 s and 2 s for its tab to close, and the longest route is still Google Lens then Yandex Images, 25 s.
  One owner reads and polls a tab for every browser engine: `browser_tab` yields a `Tab` whose `page` reads the address and the captcha markers once, names verification pages, Google's `/sorry` and `enablejs` on a Google host and Bing's `/turing/` on a Bing host, and leaves the rest to the engine's classifier of the address, and whose `poll` and `wait` retry every 0.5 s to the deadline; Google Lens, Bing Visual Search and TinEye only classify and call it, and `photo_file` builds the photo for both page scripts.
  The tests use rows recorded from one live upload to each engine (`docker/deploy/test_photo_rows.json`), rerun on the saved result pages with their scripts and network off, so no test uploads anything.
- **Left:** lands by fast-forward; feat/lens-direct-upload stays apart until a live Google Lens upload reaches results.
- **Gates:** tools and docs only, no runtime code. On Windows test_stack.py runs 32 with 9 Linux-only skips and the Chat tests 185 with 1 skip, both without failure, and the docs and dead-code components pass; on Linux test_stack.py runs 41 without a skip or failure in a browser container without network, the real-browser checks included.
  Two earlier Chat runs during a build on the same machine each failed one browser test waiting for its password dialog, `test_download_saved_project_in_chrome` and `test_attachment_photo_search`, which pass 3 of 3 alone and whose files this branch leaves unchanged.
  The whole test_stack.py passed 5 of 5 runs on Windows while a build ran on the same machine, with no headless browser left after them; `test_upload_pages_reach_no_google_host_in_a_real_browser` waits for the page to offer its upload, which it does once its service worker is active, and ends on the browser's error page of the refused redirect, its 60 s deadline only a bound against a hang.
  With the proxy's refusal taken out, the redirect, both frames, the frame's image, the worker and the service worker reached the test's site from all seven Google names.
  Rebased onto main 3432a0662 for its landing, with the Google host rule of `challenge` kept from the read page change: on Windows test_stack.py runs 32 with 9 Linux-only skips, the Chat tests run 185 with 1 skip, and docs and dead-code pass; an earlier run on main c47130758 had `test_optional_features_in_chrome` fail once waiting for its password dialog, which passes 3 of 3 alone. On Linux test_stack.py passes 41 with 2 skips on the host and 41 with 6 skips in a browser container, where one full run lost the browser's DevTools connection in `test_upload_pages_reach_no_google_host_in_a_real_browser`, which then passed 3 of 3 alone and in a second full run.
- **Gotchas:** without uploading, both upload pages opened through the proxy in a fresh context from an MI50 machine on 2026-12-19 and offered their file input in 1.5 s (Bing) and 1.1 s (TinEye), while the proxy refused `www.google.com`, `www.googletagmanager.com` and `content-autofill.googleapis.com`.
  The proxy matches names only, so a page that fetched a Google server by its IP address, or by a name outside the list such as a site Google hosts for someone else, would pass it, without the profile's cookies, which the fresh context does not hold.
  The browser may still look up a name a page hints at, such as a `dns-prefetch` link, through Docker's resolver, which tells the resolver the name but opens no connection.
  One upload of a photo of a Samsung 32 GB DDR4 RDIMM from an MI50 machine to each engine on 2026-12-19, from the Playwright 1.60 Chromium under Xvfb driven by the standard-library DevTools client, with Google's addresses blocked in the tab.
  Bing at 19:40 UTC: no captcha, an English results page (`bing.com/search?q=Samsung+Ddr4+Server+Memory&bcid=...`) 1.6 s after the photo was picked and complete at 2.6 s, after 2.4 s for the upload page; Bing's own script resized the photo to 800 by 242 before posting it to `/images/kblob`, and the first matches were memory listings on amazon.com.au, aliexpress.com, mbpc.gg, ebay.com and newegg.com.
  TinEye at 19:40 UTC: no captcha, 246 results on an English page 4.1 s after the pick (its upload page took 2.7 s); TinEye's invisible Cloudflare Turnstile ran by itself, and a refusal there is an HTTP 429 that makes the page ask for a visible one.
  TinEye's matches are copies of the same picture, mostly eBay listings for this photo, and carry no page titles, so a match is titled by its site.
  One upload of that photo to each engine through `browser-proxy` from an MI50 machine on 2026-12-19 at 21:36 UTC, as the photo service makes it (`upload` in a child process, the tab in a fresh context whose proxy is `browser-proxy`), with the browser on a network whose only way out was the proxy, met no captcha.
  Bing Visual Search found 12 matches in 7.8 s, the first three `Amazon.in: Buy SAMSUNG 32GB M393A4K40CB2-CTD8Q DDR4-2666 ECC RDIMM 2Rx4 ...`, `Samsung M474A1G43EB1-CTD 8GB DDR4-2666 PC4-21300 ECC Dual Rank x8 CL19 ...` and `M321raga0b20-Cwk 128GB DDR5 4800 Ecc 3ds Rdimm Server Memory - 2026 ...`; TinEye found 8 in 3.6 s, titled by their sites, `ebay.ca`, `ebay.ie`, `pr.ebay.com` and `prom.ua`.
  The proxy was asked for 13 names: it refused `www.google.com`, `www.googletagmanager.com` and `content-autofill.googleapis.com` and connected to Bing's and TinEye's own hosts, `challenges.cloudflare.com` for TinEye's Turnstile, and `login.live.com` and `login.microsoftonline.com`, which Bing's page loads.
  Bing and TinEye change their pages' markup without notice; the row scripts then read no rows and the search reports no matches rather than wrong ones.

### Web search reads result pages in the Chat stack (2026-12-19, branch feat/chat-read-page on main 6d8944113)

- **Goal:** with web search on, the model can open a result page and read its text to check details such as prices and specifications, from a browser that cannot reach anything but the public internet, and the status line shows which site is being read.
- **Done:** `search.py` offers `read_page` beside the search tools when its second argument names the `reader` service's DevTools address, and marks it with `_meta["llmx.chat/enabledWith"]: "search_web"`; Chat lists it as `enabled_with` its sibling's Chat name, shows no setting for it, names it under web search and offers it whenever web search is selected.
  A read refuses a non-public address before the browser opens it, opens the page in a fresh browser context with downloads denied, waits until its text stops growing, takes the main text up to 16000 characters and removes the context, all within 20 s, three reads at a time.
  The `reader` service is a headless Chromium from the Playwright image with its profile in tmpfs, whose DevTools port a forwarder offers to the search service's address alone and whose only way out is `reader-proxy`; `docker/deploy/proxy.py` resolves each name once, refuses it when any address is not public, connects to the checked address on ports 80 and 443, refuses a private tunnel with 403 and a private plain request with no answer, and serves only the reader's address.
  A page that ends at a refused address, the browser's error page included, is not read, so a redirect to a private address fails at the proxy and again at the end.
  The early check refuses private, loopback, link-local, site-local, reserved and unspecified addresses, requires IPv6 to be global unicast outside the special-purpose blocks (`2001::/23`, `2001:db8::/32`, `2002::/16`, `3fff::/20`) with no zone and no IPv4 address inside, and reads an IPv4 host in the short, octal, hex and decimal forms a browser takes, such as `127.1`, `0x7f.1` and `2130706433`, after decoding percent escapes and international names and lowercasing the host.
  The page scripts run in an isolated world made per call with `Page.createIsolatedWorld`, so a page cannot redefine what they call, they cut every string they return, and `read_page` takes DevTools messages up to 1 MiB, closing the connection without reading a larger one, so a hostile page cannot run the 128 MiB search service out of memory.
  Google Lens counts a move to Google's verification page, `/sorry` or `/sorry/...` on a Google host, as a refusal also when it lands while the results' links are read or breaks that read, since the tab's address is read again after the links, so the two-hour pause starts; before, such a late move read the verification page's links or failed as unavailable without a pause.
  docker/README.md says that `read_page` opens addresses the model writes on sites it picks, so a page can steer it into sending chat details to a site, that turning web search on is the consent, and how to keep it off.
  The status line reads `Reading <host>...` while a page loads, and a finished read shows `page read in N s`.
  The DevTools client moved from `photo.py` to `search.py`, which both use; the chat image copies `proxy.py`, and `compose.build.yaml` builds `reader-proxy` too.
  Three review points of the photo search branch go with it: a running photo search names its whole route, `Google Lens or Yandex Images`, since it may fall back inside the call; Google Lens makes its tab inside the block that closes the connection, as `read_page` makes its context; and `upload` ends a Google Lens process 1 s (`REAP`) after its tab grace rather than when the grace ends, which keeps the worst route at 26 s, inside Chat's 30 s.
  Yandex Images is asked in English, by the maintainers' request: `lang=en` on the upload and results addresses, put back on a redirect that drops it, and `Accept-Language: en-US,en;q=0.9` on every request.
  One upload of a photo of a Samsung 32 GB DDR4 RDIMM from an MI50 machine on 2026-12-19 at 17:37 UTC got an English results page (`lang="en"`, title "Yandex Images") with 12 rows, 10 with English titles and 2 in their sites' languages, a Polish shop's and a Russian one's; a second upload with the region set to the USA (`lr=84`) gave the same 12 rows, so the region is not set.
  The reader is a browser service of its own rather than a Playwright `run-server`, whose protocol needs the Playwright client library, and it keeps page loads apart from the Google Lens profile.
- **Left:** lands by fast-forward; reader-proxy still reaches the Docker host's own public address and relays plain HTTP keep-alive to the first upstream (issue 1856).
- **Gates:** tools, Compose and docs only, no runtime code.
  On Windows the Chat tests run 185 with 1 skip and `test_stack.py` 29 with 9 Linux-only skips, both without failure, the photo search browser test with the page read included, and the docs and dead-code components pass.
  On Linux `test_stack.py` passes 38 with 1 skip on the host and 38 with 6 skips in a browser container at 4f98a1373, before the rebase onto main and the review's three small fixes, its real-browser extraction and hostile page checks included; the Chat tests run 186 in that container, where five browser tests fail, the four that also time out on main there and `test_image_search_tool_results`, whose image results check this branch does not change and which, run alone, fails the screenshot of the base too (1 of 5 on the base, 2 of 10 on this branch).
  A smoke of `up.sh` on an MI50 machine from a directory holding only `compose.yaml` and `up.sh` started the stack, `reader` and `reader-proxy` included, in 3 s, and Chat offered `read_page` with web search; `example.com` and an English Wikipedia article were read in 1.3 to 1.9 s, and a redirect to `example.com` was followed and read.
  Loopback, link-local, private addresses and ports other than 80 and 443 were refused before the browser, names resolving to private addresses were refused at the proxy, and redirects to them were not read; the proxy tunnelled `example.com:443` and answered private addresses and port 22 with 403.
  The Docker host's connections to the reader and the proxy closed without an answer, Chat could not reach the reader's DevTools, the reader had no direct way out, and no page was left open.
- **Gotchas:** the published `chat` image holds `proxy.py` only from the first nightly after this lands, so `up.sh` without `--build` needs that image.
  The reader adds the Playwright image and a browser of up to 1 GiB to every start of the stack, since the search service always starts.

### Mistral 5 Flash (Preview) on the CPU (2026-12-18, branch feat/mistral5-flash on main 17a123622)

- **Goal:** Mistral 5 Flash Preview (mistralai/NemoChonk-Flash-422B-A24B-Preview, 422.1B total, 24.1B active, GGUF architecture `nemochonk`) runs as a second model of the `nemochonk` module ([NEMOCHONK](NEMOCHONK.md), section 9), with no module of its own, and passes the gates of `docs/ADDING-AN-ARCHITECTURE.md` (Gates) for a family member larger than the host.
- **Done:** the diff of Flash against Nano, read from both checkpoints' `params.json`, every safetensors header and both GGUF headers.
  Same architecture: the same tensor kinds and GGUF types, the same tokenizer (`tekken.json` byte-identical), chat template and vision encoder; sizes and layer layout come from metadata (Flash 5632 wide, 52 blocks of 40 Gated DeltaProduct mixers and 12 sparse-attention layers, 36 routed and 4 dense FFNs, 32 attention heads, 8 indexer heads, 40 recurrent heads, experts 7168 by a 1536 latent).
  Three switches differ, each a value Nano's file holds on the other side, so the module reads them from metadata and the tiny fixture covers both sides:
  1. Router bias space: Flash adds the load-balancing bias to the router logits before the top-k (`nemochonk.router_bias_space = logit`), Nano to the sigmoid scores (`score`); the weights are the sigmoid scores, renormalised and scaled, in both.
  2. Decay lower bound: Flash clamps each recurrent layer's log decay at -20 (`nemochonk.ssm.decay_min`), a key Nano's file does not have, which means no clamp.
  3. The MTP block has no shortcut MoE in Flash (no `ffn_pre_exp_norm` in its block 52), so its routed input is the normed FFN input rather than the shortcut norm of the residual before attention.
  The checkpoint's trunk is BF16 with no FP8 scales, where Nano's carries MXFP8 weight scales; its routed experts are MXFP4 in both.
  The gate file is `tools/nemochonk_convert.py`'s MXFP4 conversion of the checkpoint, one file of 255.1 GB whose tensors and metadata equal ggml-org's three-shard MXFP4 file (NEMOCHONK, section 9).
  `RouteFollower`, in `tools/qwen4exp_file_reference.py`, takes the router's bias space, so `tools/nemochonk_file_reference.py` follows llmx's picks on a logit-space file; `MARGIN_ULPS` is frozen per space, 768 ulps for `logit`, twice the 384 ulps of llmx's largest router deviation over the first 64 ids of `wiki-2304`, with no pick differing, before the gate's rows were run (NEMOCHONK, section 7).
  The real file, `tools/nemochonk_file_reference.py run --routes` against llmx-route-probe of a CPU build of bf55c834f (`llmx 0.3.0+gbf55c834fa25 numerics cd649ebc133ea92a`, sha256 `f0dee75fdc7f2b202f744d61e035289ec7bd5e94ca78ad300c995b6f98266a3c`; route probe `1c9e261024e440a298e39440a53fecfa278bba3ffc7a60991a695fa5c36e2480`) at `--dtype f32` with f32 caches, mapped weights and ubatch 512, on Nano's five rows, at the file-exact bounds stated before the run (`tests/baseline_qwen35.py`, `FILE_EXACT_BOUNDS`: window NLL 0.02, top-5 overlap 5 at the last position, no pick beyond the margin):

  | row | positions | max logit error | max target NLL error | window NLL error / bound / headroom | window mean NLL, reference / llmx | top-1 | picks followed / beyond | largest router deviation |
  |---|---|---|---|---|---|---|---|---|
  | raw-capital | [0, 13) | 1.14e-5 | 4.27e-6 | 9.48e-7 / 0.02 / 21100x | 2.629909 / 2.629909 | 13 of 13 | 0 / 0 | 384 ulps |
  | raw-digits | [0, 27) | 3.36e-5 | 5.65e-6 | 1.47e-7 / 0.02 / 136000x | 3.882641 / 3.882641 | 27 of 27 | 0 / 0 | 256 ulps |
  | chat-math | [0, 29) | 7.80e-5 | 1.15e-5 | 3.33e-7 / 0.02 / 60100x | 6.932300 / 6.932300 | 29 of 29 | 0 / 0 | 512 ulps |
  | wiki-128 | [0, 128) | 2.72e-5 | 1.64e-5 | 3.90e-7 / 0.02 / 51300x | 1.168042 / 1.168042 | 128 of 128 | 0 / 0 | 512 ulps |
  | wiki-2304 | [1792, 2304) | 3.81e-5 | 3.29e-5 | 2.68e-8 / 0.02 / 747000x | 0.371020 / 0.371020 | 512 of 512 | 2 / 0 | 1.26e-3 (10528 ulps) |

  Every row passes, with top-5 overlap 5 at every position; the two followed picks, layer 9 at position 954 and layer 4 at position 1609, are 2 ulps from the k-th logit plus bias, and the largest deviation comes after the first of them and changed no other pick.
  On `wiki-2304` the reference made 3072 indexer cuts, the 256 positions from 2048 in each of the 12 sparse layers, and keeping every key would move their attention output by up to 0.0546; its least indexer margin is 1.67e-6, so no cut fell inside a run of equal scores.
  The reference took 3302 s for the four short rows (peak RSS 20.0 GB) and 5747 s with `wiki-2304` (23.7 GB) on a CPU build machine at 24 threads and the lowest priority; llmx-route-probe took 37 to 873 s a row.
- **Left:**
  - Placement on 32 GiB MI50s, after the module's Nano device gates: the text model holds 228.6 GiB of weights on the cards (6.1 GiB more with the MTP block), so the target is nine cards at about 26.4 GiB each; eight would hold about 29.7 GiB each, and six would leave about 43 GiB of experts to the host tier.
    The KV cache is about 15 KiB a token (12 attention layers of one 256-wide KV head and a 128-wide indexer key) and the recurrent state about 52 MiB a sequence.
  - Device identity, the 16k long-context check and the speed cells; the MTP drafter's acceptance on the file.
- **Gotchas:** a Nano-only check reaches one side of each switch above; the fixtures and tests name the side they ran.
- **Gates:** on a CPU build machine, with a build of a8656e858 (`llmx 0.3.0+ga8656e858a8d`), which differs from the landing commit in this record and in `tools/nemochonk_convert.py` and `tools/pixtral_vision_reference.py` printing their help before they import numpy and torch: CTest `ctest-cpu` passes 103 of 103 and every CPU suite component passes; greedy ids and the last 16 logits equal main 17a123622's in 20 of 20 CPU cells (Qwen3-0.6B Q8_0 and Qwen3.5-0.8B Q4_K_M, 600- and 2000-token and short prompts, 4 and 3 threads, f32); and `docs` and `dead-code` pass.
  The change touches no device code and no CPU kernel, so no device gate or timing round runs; the Flash file's HF gate is the table above.
  The change lands by fast-forward.

### Mistral 5 Nano (2026-12-18, branch feat/mistral5-nano on main f2a961323)

- **Goal:** run Mistral 5 Nano (Preview) (`nemochonk`, the GGUF files converted from `mistralai/NemoChonk-Nano-95B-A7B-Preview`) on the CPU, Vulkan and ROCm, held to a reference written from the publisher's math; then its MTP drafter and its vision tower; and write llmx's own GGUF files of it. Design in [NEMOCHONK](NEMOCHONK.md).
- **Done:** step 1, the design: the checkpoint's tensors, types and sizes read from its headers (63.28 GB, MXFP4 experts and a BF16 trunk); the forward pass of the GDP, sparse MQA, latent MoE, wide residual and MTP parts read from the publisher's reference implementation; the `nemochonk` GGUF convention read from the headers of the MXFP4 and `mmproj` files on the Hub; what llmx reuses and what is new (NEMOCHONK, section 6).
  Step 2, the tiny reference: `tools/nemochonk_reference.py`, F32 torch from the publisher's math on the GGUF convention, and `tests/fixture_nemochonk.py`, fixtures `nano` and `flash` covering both sides of the three switches (router bias space, decay bound, MTP shortcut), goldens in `tests/data/nemochonk_reference.json` (docs/ASSETS.md, The nemochonk tiny reference). The maintainer approved this reference as the gate's on 2026-12-18.
  `docs` and `dead-code` pass on 942d5679e, the file reference's commit, with a fresh Windows build.
  Step 3, the `tekken-num3` pretokenizer (`pretokenize_tekken`, docs/src/tokenizer-tokenizer.md): `tests/tokenizer.py` holds it to mistral_common 1.13.1's ids for the 168 texts of `tests/data/baseline_tokenizer_nemochonk.json` (docs/ASSETS.md, The nemochonk tokenizer reference), 16 of which the o200k split gets wrong; a development check of 600 seeded random texts of up to 600 characters of digits in several scripts, cased letters, marks, punctuation, contractions and whitespace, tokenized with the Nano file's whole vocabulary, gave mistral_common's ids for every one.
  The chat template of the Nano MXFP4 file is pinned in `tests/data/baseline_chat_template.json` with its renders by transformers 5.17.0, and a case of reasoning effort `max` is added for every template; CTest `chat-template` renders all 42 cases of it as the reference does, the efforts `xhigh` and `off` raising its own error, and its end tokens, written only after replies, leave the message ends to the renders, as `MessageEnds` reads them.
  Step 4, the reader: `src/model/arch/nemochonk/config.hpp` reads the `nemochonk.*` keys, each layer's kind from the per-layer arrays and the MTP blocks after them, with the refusals of docs/src/model-arch-nemochonk.md; CTest `arch-nemochonk` holds it to both fixtures' keys, and it reads every key of the Nano MXFP4 file's header but `rope.freq_base`, which the model does not use.
  Step 5's ops: the three-step DeltaProduct as `StateShape::steps` of `gated_delta_rule`, with Flash's decay floor as its `decay_floor` (`Op::delta_product`), the gate before the norm as `NormGate::silu_first` (`Op::norm_gate_first`) with each head's own dim of `ssm_norm`, `clamped_relu_sq`, and Flash's router as `RouteRule::sigmoid_logit_bias` (`Op::logit_bias_routing`), CPU only; the wide residual's fixed read and write run on deepseek4's `hc_collapse_norm` and `hc_expand` with the layer's weights repeated per row by `repeat_row`. CTest `nemochonk-ops` holds them to double references from the math, and `qwen35-ops` passes unchanged.
  Step 5's math on the CPU: `src/model/arch/nemochonk/model.hpp` runs the trunk through the registry (docs/src/model-arch-nemochonk.md), the Householder steps read from `attn_k`'s rows; CTest `arch-nemochonk` holds its plan of both fixtures and its refusals.
  The suite's `nemochonk` component at `--dtype f32` with f32 caches, over the golden's 48 ids whole at four lengths, token by token, at ubatch 1, 3 and 16 and at 1 and 3 threads:

  | fixture | max logit error | max NLL error | bound (logit / NLL) | mean NLL, llmx / reference | greedy ids (teacher-forced) |
  |---|---|---|---|---|---|
  | nano | 3.07e-6 | 1.88e-6 | 2e-5 / 1e-5 | 5.689674448 / 5.689674518 | 16 of 16 |
  | flash | 4.15e-6 | 1.85e-6 | 2e-5 / 1e-5 | 5.573176681 / 5.573176570 | 16 of 16 |

  Headroom is 4.8x on the worst logit cell. The component skips under a tensor width above 1, another cache type, and on a device, which refuses the file at load (`tests/data/expected_skips.txt` lists the rocm gates until the device step).
  The MTP drafter on the CPU: `plan_drafter`, `draft_rows` and `draft` run the MTP block as `--drafter embedded` (docs/src/model-arch-nemochonk.md), its KV from position 1 (`ModelPlan::draft_first`), which the CPU's `indexer_scores` and `sparse_attention` now honour, and its routed input the shortcut where the block carries `ffn_pre_exp_norm`.
  `llmx-decode-probe` gained `prompt_ids`, `dtype` and `draft_from` forced; the `nemochonk` component holds the 47 draft rows of each fixture, drafted from each golden id after the ids before it, to the golden's `mtp_logits`:

  | fixture | routed input | max MTP logit error | bound | drafted vs plain greedy ids |
  |---|---|---|---|---|
  | nano | shortcut, `rms(x, ffn_pre_exp_norm)` | 2.39e-6 | 2e-5 | equal, greedy and seeded, `--draft-max` 1, 4, 8, 16 |
  | flash | ffn-normed residual | 1.71e-6 | 2e-5 | equal, greedy and seeded, `--draft-max` 1, 4, 8, 16 |

  Headroom is 8.4x on the worst cell; attending the block's position 0 instead puts the rows 0.43 (nano) and 1.18 (flash) off, so the check reaches the position-1 start. CTest `arch-nemochonk` holds the drafter's plan and its shortcut bit to `ffn_pre_exp_norm` for both fixtures, and the trunk's logits are unchanged by the shared helpers.
  On the random fixtures no draft is kept, so generate's kept-draft path is reached only by the real file.
  Step 6, the real file: `tools/nemochonk_file_reference.py run` on the Nano MXFP4 file (docs/ASSETS.md, The nemochonk tiny reference), each row alone in a container capped at 64 GB on a CPU build machine, 24 threads at the lowest priority; raw rows start with BOS 1, and the chat row is the template's render with reasoning effort `low`:

  | row | ids | wall time | peak RSS | mean NLL | least router margin | top-1 after the last id |
  |---|---|---|---|---|---|---|
  | raw-capital, `The capital of France is Paris. The capital of Germany is` | 13 | 162 s | 7.81 GB | 2.520977 | 3.77e-6 | ` Berlin` (19639) |
  | raw-digits, a sentence of numbers | 27 | 284 s | 7.87 GB | 3.836981 | 8.45e-6 | ` What` (8217) |
  | chat-math, `What is 17 times 23? Answer with the number only.` | 29 | 260 s | 8.15 GB | 6.968482 | 4.92e-6 | `[THINK]` (34) |
  | wiki-128, the start of `tests/data/wiki.test.raw` | 128 | 476 s | 12.85 GB | 2.307694 | 7.15e-7 | ` Jac` (20335) |

  No row passed the indexer's top-k of 2048, so none reached the sparse path, and the least router margin, 7.2e-7, is below what F32 can order.
  llmx on the same file against it: llmx-route-probe of a CPU build of 9560ef796 (`llmx 0.3.0+g9560ef7968ef numerics a3b819de772defde`, sha256 `edcdee2dfa36fe4f2db347e5f16b409b960ed38400680204f4209e555f4a819c`; route probe `48c0860316e831e4e65b93ecb194bbb130dc1b7698d0f571063e6095924b433d`) at `--dtype f32` with f32 caches, mapped weights and ubatch 512, on the four rows above and `wiki-2304`, BOS 1 and the first 2303 ids llmx's tokenizer gives the start of `tests/data/wiki.test.raw` (its first 128 are `wiki-128`), past the indexer's top-k of 2048.
  The reference reran each row following llmx's picks at `MARGIN_ULPS` 304, frozen first from the router's largest deviation over the first 64 ids of that row, 152 ulps with no pick differing ([NEMOCHONK](NEMOCHONK.md), 7. Precision and references); `compare` holds llmx's rows to it at the file-exact bounds stated before the run (`tests/baseline_qwen35.py`, `FILE_EXACT_BOUNDS`: window NLL 0.02, top-5 overlap 5 at the last position, no pick beyond the margin):

  | row | positions | max logit error | max target NLL error | window NLL error / bound / headroom | mean NLL, reference / llmx | top-1 | picks followed / beyond | largest router score deviation |
  |---|---|---|---|---|---|---|---|---|
  | raw-capital | [0, 13) | 1.62e-5 | 2.85e-6 | 1.05e-6 / 0.02 / 19100x | 2.520977 / 2.520976 | 13 of 13 | 0 / 0 | 112 ulps |
  | raw-digits | [0, 27) | 2.09e-5 | 6.59e-6 | 9.62e-7 / 0.02 / 20800x | 3.836981 / 3.836982 | 27 of 27 | 0 / 0 | 404 ulps |
  | chat-math | [0, 29) | 3.48e-5 | 1.42e-5 | 3.64e-7 / 0.02 / 54900x | 6.968482 / 6.968483 | 29 of 29 | 0 / 0 | 156 ulps |
  | wiki-128 | [0, 128) | 1.93e-5 | 5.73e-6 | 1.94e-7 / 0.02 / 103000x | 2.307694 / 2.307694 | 128 of 128 | 0 / 0 | 322 ulps |
  | wiki-2304 | [1792, 2304) | 7.92e-5 | 9.17e-6 | 1.34e-7 / 0.02 / 149000x | 1.827504 / 1.827504 | 512 of 512 | 1 / 0 | 7.13e-4 (40994 ulps) |

  Every row passes, with top-5 overlap 5 at every position; the one followed pick is layer 33 at position 890, 10 ulps from the k-th score.
  On `wiki-2304` the reference made 2048 indexer cuts, the 256 positions from 2048 in each of the 8 sparse layers, and keeping every key would move their attention output by up to 0.103: the witness that the selection acts, which llmx matches there as closely as before position 2048 (largest logit error 6.8e-5 before 2047, 7.9e-5 from it, median 1.5e-5 and 1.4e-5).
  Its least indexer margin is 0.0: an indexer score is a weighted sum of relu terms, and 158 of layer 22's 256 sparse positions cut inside a run of up to 703 keys scoring exactly 0.
  The row's first run, with torch's topk choosing among them, gave a largest logit error of 4.17e-3 (at position 2140) and a window NLL error of 2.39e-7; the reference now keeps the lower keys of such a tie, llmx's order, which leaves the tiny goldens byte for byte, and the table is that rerun's.
  The router's largest score deviation, 7.13e-4 at position 983 in layer 34 and growing from layer 20, is in the dense part of the row and changed no pick; a probe of the row's first 1100 ids puts llmx's top-20 logits there 1.2e-3 from the reference's, against a median of 1.3e-5 over positions 900 to 1099, a local amplification of F32 rounding to keep in mind for the device gates.
  The margin's sizing row deviated by at most 152 ulps, below the 404 and 322 of `raw-digits` and `wiki-128`; the margin bounds only where a pick may be followed, on the reference's own scores, so a larger deviation can only fail a row, and no differing pick came near it.
  The reference took 612 s for the four short rows together (peak RSS 14.1 GB) and 1470 to 2122 s for `wiki-2304` (7.5 GB, its experts held as exact BF16); llmx-route-probe took 16 to 136 s a row.
  The Pixtral vision tower (`src/model/arch/pixtral_vision.hpp`, NEMOCHONK section 8): mistral_common 1.13's preprocessing in `image/` (the longest side, the white matte, which leaves an RGB file's tRNS key alone as mistral_common does, and cv2's float cubic resize), the `[IMG_BREAK]` and `[IMG_END]` rows read from the text model's file, and the tower on the CPU; the `vision` component holds the tiny tower to `tools/pixtral_vision_reference.py`'s float64 golden for six images at 2.68e-7 of the row scale against 1e-5, and the Nano mmproj measured at most 3.4e-5 of a row against float64 up to a 1120-row image by hand, below torch float32's 4.7e-5; `vision` passes on one MI50 under ROCm (worst 2.39e-7) and Vulkan (2.38e-7) at 78eb29bd8.
- **Left:** in order, each with its gate (`docs/ADDING-AN-ARCHITECTURE.md`, The order of the work):
  1. The real file: llmx's CPU F32 path against the layered reference on the MXFP4 file is done (step 6 above); left are a second opinion from another runtime and the MTP drafter's acceptance on the file.
  2. Devices, ROCm first and then Vulkan: the new ops, device identity against the CPU and speed, and the drafter's start at position 1 in the device `indexer_scores` and `sparse_attention`; the device skip in `tests/data/expected_skips.txt` goes with it.
  3. The template's tool calls (`[TOOL_CALLS]name[ARGS]{...}`, tool format `none` today) and its reasoning (`[THINK]...[/THINK]`) read back from a reply, with the server's reasoning split; and the BOS: the file sets `tokenizer.ggml.add_bos_token`, which llmx does not read, so a raw prompt starts without `<s>` while the template writes it.
  The Pixtral tower's image rows on the text model.
- **Gates:** the landing commit on main f2a961323 differs from the gated build 6f38b904d in tests, docs and one CPU change: `tools/gen_baseline.py` writes the nemochonk tokenizer golden, `common.arch_fixtures` gives the `flags` component a nemochonk fixture, and the `server` checks render the pinned templates on a model whose end of text is the fixture's `eos_token` and hold tools refused under the Nano template (`NO_TOOL_FORMAT`); and the CPU `gated_delta_rule` runs one step with no floor as `delta_rows<false>` and `delta_rule_head<false>`, with the step count a compile-time 1.
  That CPU change is for speed alone: in 6f38b904d qwen35's rule ran the steps loop, with a division a token in each column block, the decay select and the conditional store, 460 instructions against main's 409; in a build of 536fe956f `delta_rule_head<false>` has main's instructions and jump offsets but one compare that loads its operand first, and at Qwen3.5-0.8B's shape (16 heads of 128 by 128) the rule's output and state bits equal main's, at one thread 3915 against main's 3859 ns a head and token at 1 token and 4038 against 4099 at 512, level with 6f38b904d's 3864 and 4115, over 40 interleaved rounds on a loaded CPU build machine.
  On a CPU build machine, with a build of 536fe956f, which differs from the landing commit in one comment and this record: CTest `ctest-cpu` and every CPU suite component but `docs` pass, `docs` failing only on that comment; greedy ids and the last 16 logits equal main's in 20 of 20 CPU cells (Qwen3-0.6B Q8_0 and Qwen3.5-0.8B Q4_K_M, 600- and 2000-token and short prompts, 4 and 3 threads, f32); and `docs` and `dead-code` pass on the landing commit.
  The ROCm and Vulkan host code's refusals of the new ops: CTest `backend-rocm` on one MI50, the Vulkan CTest on an MI50 and `backend-vulkan` on a Radeon VII pass on 6f38b904d, and the card-free CUDA CTest (`gpu-port`, `gpu-core`, `cuda-driver`, `cuda-sass`) passes there; they carry, since the CPU change touches no device code and keeps the CPU rule's bits.
  Qwen3.5-0.8B Q4_K_M on a CPU build machine at 4 threads pinned to its 4 idlest CPUs, 4 rotated rounds of main (`llmx 0.3.0+gf2a961323fa0`), a build of 536fe956f (`llmx 0.3.0+g536fe956f87a`) and a layout control, 6f38b904d with a never-true check in the CPU `gated_delta_rule` (`llmx 0.3.0+gac651029d7dc`), the host's load sampled every 5 s (1-minute load 9.7 to 28.9 of 48 threads, median 17.7; busy 19 to 53%, median 31.5%), medians in tok/s:

  | cell | main | landing head | layout control | head vs main | control vs main |
  |---|---|---|---|---|---|
  | pp512 | 117.54 | 122.97 | 118.83 | +4.6% | +1.1% |
  | tg64 at depth 512 | 16.50 | 18.89 | 18.33 | +14.5% | +11.1% |
  | pp2048 | 102.84 | 107.95 | 103.70 | +5.0% | +0.8% |
  | tg32 at depth 2048 | 17.24 | 17.86 | 15.46 | +3.6% | -10.3% |

  The head is level with main or faster in every cell, and no cell loses beyond the control's band of -10.3 to +11.1%; earlier rounds of 6f38b904d against main, with the host 57 to 92% busy, spread up to 3x within an arm and read nothing.
  The change lands by fast-forward.
- **Gotchas:**
  - The checkpoint is 63.28 GB, not a 190 GB BF16 checkpoint; the routed experts are MXFP4 as trained and stored.
  - The publisher's default serving rounds the trunk to MXFP8 at load and quantizes activations to MXFP8; the BF16 masters with F32 activations are the exact reference, and MXFP8 is never the default.
  - The MoE reads the streams before its layer's mixer; with experts on the host that row crosses with the residual, a runtime addition of its own.
  - The GDP output gate multiplies before the norm, the opposite of qwen35's.
  - The routed experts are MXFP4, whose default execution dtype is not f32, so the exact comparisons pass `--dtype f32`; at the default the flash fixture's one-token logits are 4.5e-5 from the reference's.
  - The Nano MXFP4 file's stream weights were checked against the checkpoint on all 40 layers, bit for bit: `hc_*_read` is sigmoid(read logit) and `hc_*_write` 2 sigmoid(write logit), the BF16 logit widened and the sigmoid taken in F32 by torch's vectorized path (its scalar path and float64 miss by 1 to 2 ulp, a BF16 sigmoid by about 3e-3), and `hc_*_mix` is diag(1 - 0.1 sigmoid(-retention logit)) with every off-diagonal entry +0; a converter that recomputes them takes the sigmoid the same way.
  - The file's routed experts are the checkpoint's MXFP4 bits (layer 3, experts 0 and 511, up and down: every scale byte, code and decoded value equal), with no transpose and code 8 (-0) kept as stored; `w1` is `ffn_up_exps`, `w2` `ffn_down_exps`, and a dense sublayer's ffn connection sits under its own checkpoint index while an `E`'s sits under its mixer's.

### A failed expert wave ends its request (2026-12-22, PR 2178)

- **Goal:** a wave of the expert cache that fails ends its request with an error; on ROCm and CUDA it left the pull's stream waiting for a ticket for ever, which hung the process.
- **Done:** the ring's reader gives a wave that never ran a failed ticket, and a failed ticket is marked by bit 62 (`Backend::kLandFailed`), since CUDA documents its stream wait as a signed comparison, which the top bit used before never passes.
  A failed wave faults the ring itself, and a faulted ring takes no wave until the cache starts over. `gpu-core` holds all of it over the fake Api, whose word wait now compares as CUDA documents.
  Measured on one MI50 under ROCm 7.2.1, a stream wait passes a word with bit 63 or bit 62 set, so the top bit held up CUDA alone, by its documentation.
- **Left:** the applicable landing gates. No machine here has an NVIDIA card, so nothing runs this on CUDA: `gpu-core` covers the comparison, the ticket and the reader, which the backends share, and the pull kernel is the ROCm one's source, which the `moe` component runs on an MI50.
- **Gotchas:** a half tagged with a later wave is normal, since a wave that took nothing writes its own ticket, and must not get one.

### Kernel plan: follow-ups

- **Goal:** every backend chooses each faster kernel by a row of the kernel plan, with the generic path as its twin (`docs/src/backends-kernel_plan.md`).
- **Done:** F1 to F12 landed; their blocks are the records headed Kernel plan in [STATUS-2026-12](STATUS-2026-12.md), F10 step 4 was decided as no row (issue 1343), and F11 is the plan's description in that page.
- **Left:** issue 1519, `llmx_hc_entry_row` takes a row (since PR 1681 its check reads the shape line); issues 1184 and 1745, a fusion or a fold set by what ran before (PR 1746 for 1184); on the R9700 issue 1631, the paired tile's spill (issue 1421, a matrix attention tile with the split tile's bits, is a measured null: docs/DEVICE-TUNING.md, A matrix prompt attention tile with the split tile's bits on the R9700); issue 1423, `rows_staged:3` to `rows_staged:5` without a model caller; issue 1494, the attention tile's row counts in `shapes.glsl`; issue 1329, the gfx942 spill.
- **Gotchas:** a build of the generic body at another block count is the op's own blocking and no row; a row is chosen from what is constant for the loaded model on the device, never from what ran before.

### Scoped correctness coverage and remaining HF work

- **Goal:** keep independent HF ground truth and extend coverage where the roadmap requires it.
- **Done:** exact tokenizer fixtures; tiny tied/untied F32 full logits and NLL; real Q8_0, Q4_0, Q5_K_M and Q4_K_M ranking and excerpt PPL; HF/Jinja2 follow-up chat fixtures; pinned reference generation and strict consumers. The real 8B consumer, now 41 checks with each NLL case scored batched and per token, passed 41 of 41 on one MI50 at `a2b732f` and in both Q8_0 decode orders at the half-block order's merge; its earlier 37-check form passed 37/37 on Windows and Linux with frozen bounds. Real 0.6B F32/Q8 1,943-token plus 32-step continuation checks are archived in ASSETS.
- **Left:** broader full-corpus, maximum-context and per-layer references, plus prospective numerical bounds for any new lossy kernels. Short 8B rankings/excerpts are not deep-context validation.
- **Gotchas:** self-consistency is supplementary. Exact comparison against another llmx path cannot replace HF. Model construction validation does not establish finite weights, arbitrary token-ID safety, request budgets or failed-session recovery.

### A generating request beside a prompt: the service rule and remaining qualification

- **Goal:** a request already generating is served while prompts are read, on every placement, without a number for the user to choose.
- **Done:** the service rule on every placement (the serving rework, steps 0 to 2, records of 2026-10-27 and 2026-10-29 in [STATUS-2026-10](STATUS-2026-10.md)). Replies run at the measured reading-speed objective where the stages' prices allow it; prompts take bounded chunks. A layer split continues a prompt in consecutive passes at consecutive stages, with S + 1 passes in flight by default. The former pacing modes, fixed share, `--generating-share` and `--no-pacing` were removed.
- **Left:** the current rule's open performance cells remain in the serving rework's dated gate records in [STATUS-2026-10](STATUS-2026-10.md) and [STATUS-2026-11](STATUS-2026-11.md). The earlier pacing record of 2026-10-12 also retains qualification questions that this review does not close: the embedded-drafter prompt's 1.74 times main's read time, gaps above target and longer first-token waits at 64 users, an unexplained 8.1 s pause after a prompt, a resumed request's second overlap, a late hold at a grant, the delay between a grant's offer and take-up, and unmeasured Radeon VII pieces and gaps. These describe the former implementation; they are not new measurements or established defects of the service rule.
- **Gotchas:** the reply objective is 8 tokens a second with a 500 ms maximum step gap, not a guaranteed rate. The health record reports where the replies' pass leaves no prompt budget. Historical pacing prices, the half-share floor, `RideRun` and apart-pass accounting belong to the dated records, not the current rule.

### The tensor split on every model the layer split serves

- **Goal:** `--tensor-width N` runs each family the layer split runs, with its gates: the hybrid qwen35 models (Qwen 3.5, 3.6 and 3.8), then an embedded drafter over a group, then routed experts (qwen3moe, qwen35moe); the plan's steps 5, 6 and 8 (`docs/TENSOR-SPLIT.md`, section 6).
- **Done:** the hybrid models (branch feat/tp-qwen35, its record in [STATUS-2026-10](STATUS-2026-10.md)): a linear-attention layer on each member over its K heads and the V heads that read them, each member keeping the recurrent state of those heads under the slot ids the group shares, so checkpoints, marks, the rerun after a retract, the host tier's copies and drafting by lookup run over a group. The embedded drafter (branch feat/tp-spec, its record in [STATUS-2026-10](STATUS-2026-10.md)): each member its shards of the MTP block and the head whole for a draft row, with no join of the members' argmax. Routed experts (branch feat/tp-moe, its record in [STATUS-2026-10](STATUS-2026-10.md)): each member its share of every expert's hidden rows beside the whole router. Covering blocks (branch feat/tp-moe-cover, its record in [STATUS-2026-10](STATUS-2026-10.md)): the K-quant files whose expert width does not split on whole blocks.
- **Left:** the join of the members' argmax in `Collective` if a draft row's head shows in a profile; the open speed cells of each record.
- **Gotchas:** a member's activation slots keep one device's widths, so its arena is larger than it needs by the share it does not use; the fit counts it as allocated.

### Drafting: combined proposers, and what a draft costs by phase

- **Goal:** more tokens a pass with the output of the run without drafts, greedy and seeded, on every placement: lookup first where a request's own history convinces, the model drafter otherwise, a lookup tail after a model draft, and generic draft models in the server; each step built only on a measured gain ([SPECULATIVE](SPECULATIVE.md), sections 3 and 7).
- **Done:** `argmax_rows` reduces a long row in slices (branch perf/argmax-rows, its record in [STATUS-2026-10](STATUS-2026-10.md)). A reply's own history drafted ahead of a model drafter, an acceptance record a source (branch feat/lookup-first, its record in [STATUS-2026-10](STATUS-2026-10.md)). Step 1, the timing split (branch perf/draft-timing): `bench --model --drafter embedded` times a chain and a verify at each draft count to `--draft-max`, `--profile` gives each of them by kernel with the output head's products on lines of their own and reads every listed Vulkan device, and `serve --timing` gives the scheduler thread's time in the chains and in the verifies' retracts.
Longer history drafts, match-length acceptance buckets and measured pass pricing are implemented (records of 2026-10-24, 2026-10-30 and 2026-10-31 in [STATUS-2026-10](STATUS-2026-10.md)). The CLI accepts up to 1023 drafts, verified in passes of at most 64 rows; the server accepts up to 63 drafts in one verify. MTP blocks in a sidecar file are supported in the server.
- **Left:** generic draft models in the server, their histories found by tokens inside `spec::DraftModel` and caught up in bounded pieces outside the price; a block drafter, for which a file exists (a `dflash` drafter of Qwen3.8-27B), as a new architecture module with its reference named first. Measured and not built: a lookup tail after a model draft and a lookup probe after a refused one, a reduced draft head, a five- or six-column decode build, and a draft row's logits in device memory (0.02 ms a row for the argmax against 0.08 on an MI50, under half a percent of a round, the head's product the same in either memory).
- **Gotchas:** the head's line and a profile of several devices need a Vulkan device, which no hosted runner has, so they are checked by hand with `llmx bench --model FILE --device vulkan:0 --drafter embedded --profile` on one device and with two devices under `--tensor-width 2`; the hosted suite holds the `bench: draft` lines on the CPU. What the head's override costs a backend that times nothing is read from the gate's timing round against main (one branch a head call), and that it changes no output from the identity run on a device.

## Working rules and ownership

Current feature ownership and timing reservations are recorded in the shared
collaboration log outside this repository. Confirm ownership there before
starting work; historical branch names in the records are not active assignments. Builds and tests
may run in parallel when no timing reservation is active. During development a step runs only its build, focused test and microbenchmarks; the full gates run once at the head that lands (AGENTS.md, Merge gates). Keep every planned
performance sample, record ordinary machine activity, and report missing
telemetry honestly. GitHub receives main and the `gate/<name>` branches whose hosted run checks a stack before it merges (`docs/CI.md`); feature work stays on its branch until its gates pass.

A branch opens its block at the head of the active feature blocks, as a `###` block, and keeps it current while it is open.
When it lands, its block moves, as a `##` block, to the head of its month's file with the blocks of the other branches of its stack, and the stack's record goes right below them.
