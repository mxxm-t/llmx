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
| A pass formed beside a held pass on a model with lookup tables (issue 2313, branch fix/lookup-start-room) | In review: the ids a pass starts reading name no arena rows; `arch-deepseek4 --held-room` holds it under ThreadSanitizer |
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
| MXFP4's two routed orders of sums held to the host's bits (PR 2191, tests alone) | Done: `llmx_mxfp4_routed_tile8`, `llmx_mxfp4_quad_routed8` and their f16 twins each give the bits of their own order of sums on the host, on one MI50 over random and DeepSeek-V4.1-Flash-1214 weights, so they differ in rounding alone; the figures are in [TESTS](TESTS.md) (`experts_tile`). CUDA shares the test and has not run it. |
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
| `moe`'s five-frame check holds in every order of a step's reads (issue 2345) | Done, tests only: main's check failed in 10 of 50 runs on an MI50, as it asked that the forecast's reads came before the step's own. The repaired one passed 100 of 100 there under ROCm, half of them beside 8 busy processes and over the programs of main and of PR 2292. The whole component passed 3 of 3 under ROCm and 3 of 3 under Vulkan with PR 2292's programs, and once on the CPU with a build of this change; `expert-tier`, whose new case forces the three orders, `docs` and `dead-code` pass. The change lands by fast-forward |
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

### A tensor group survives a timed sum that gives up (2026-12-23, on main 1d8771f2d)

- **Goal:** a start whose group timing meets a late member goes on, as the code means it to, instead of ending with "a tensor group's sum gave up waiting".
- **Done:** `GpuCollective::timed` clears the members' fault words of its own sums, `timed_collective` times the group once more for both callers, and the give-up line names every member that gave up. `gpu-core` and `backend-rocm` plant the give-ups; a refused launch is told apart and never timed again. The first case fails on main.
- **Measured (2026-12-23, MI50s, group timing at 8 rows of 2560 floats beside a second process that opens a group on the same two cards):** main ended 4 of 814 openings with the error; this change with the queue watches and the copy rule went on in both of its 2 give-ups of 1031, and the sums checked after 36 openings, those two among them, were exact. With a peer's launch held back 31 s, `llmx serve` on two cards times the group once more, or takes peer pulls after a second give-up, and replies with main's text. One of 97 starts beside such a process gave up twice by itself, took the pulls after 63 s and gave the same text.
- **Left:** the landing gates. Two groups on the same cards can still stop each other's sums for 30 s, also after the timing, where the call that meets it fails (issue 2349).
- **Gotchas:** a give-up beside another process names both cards: each member's kernel waited. The first server start this was found on had no second process that is known of, and its cause stays open.

### ROCm: the runtime's thread sleeps through a reply (2026-12-23, on main 1d8771f2d)

- **Goal:** on Linux a reply on a ROCm card no longer keeps a processor busy in the HIP runtime, with no patched runtime, no flag and no reply slower.
- **Done:** `QueueWatches` keeps apart the two watches ROCr registers for every hardware queue ([ROCM](ROCM.md#queue-watches)), and `QueueWatches::open` makes all of a device's queues as a backend opens it, so none comes while graphs run. `rocm-watches` holds it over a model, backend-rocm's `graph_waits` on a card.
- **Measured (2026-12-23, MI50s):** `graph_waits` fails on main and passes here. Qwen3.5-4B Q4_K_M, main 1d8771f2d -> this change alone: one card, one request, 1608 -> 1609 prompt and 120.8 -> 121.8 reply tok/s; two cards at tensor width 2, 2680 -> 2678 and 172.4 -> 173.1. It takes 42 MB more a card and no load time.
- **Measured beside a second process that opens a group on the same two cards:** starts of `llmx serve` that failed after 30 s: 38 of 130 without this change, 0 of 131 with it. GUESS: main makes a hardware queue while sums wait on each other, and here every queue is there before.
- **Left:** the landing gates; four cards and Qwen3.8-27B.
- **Gotchas:** a copy by HIP's engine behind unfinished work still polls. `GPU_MAX_HW_QUEUES` above 4 lets a queue come late.

### ROCm: a host copy behind a card's work leaves the processor alone (2026-12-23, on main 1d8771f2d)

- **Goal:** on gfx90x under Linux a copy between a card and host memory that waits for the card's work keeps no processor core busy (issue 1777).
- **Done:** such a copy on the main stream runs as `llmx_copy_host` ([GPU backends](src/backends-gpu.md#copies-behind-work)); an idle stream and the stream beside keep the engine. backend-rocm's `host_copies` holds it on a card, `gpu-core` on the fake device.
- **Measured (2026-12-23, MI50s, Qwen3.5-4B Q4_K_M, `llmx serve`, 2048-token prompts, 128-token replies, medians of 8 rounds, equal texts), main 1d8771f2d -> this change with the queue watches and the group timing's repair:**

| Cards | Requests | Prompt tok/s | Reply tok/s of a request | Processor cores busy |
|---|---|---|---|---|
| 1 | 1 | 1630 -> 1633 | 121.7 -> 122.1 | 1.15 -> 0.38 |
| 1 | 4 | 617 -> 618 | 73.9 -> 74.0 | 1.13 -> 0.21 |
| 2, tensor width 2 | 1 | 2714 -> 2727 | 170.3 -> 170.8 | 1.56 -> 0.90 |
| 2, tensor width 2 | 4 | 979 -> 993 | 105.8 -> 106.0 | 1.23 -> 0.41 |

- **Left:** the landing gates; four cards, Qwen3.8-27B and DeepSeek offload are not measured.
- **Gotchas:** the kernel stands last in `f32.gpu`, since in the middle it moves the kernels behind it ([DEVICE-TUNING](DEVICE-TUNING.md)).

### Counts of drafts by position (issue 2325)

- **Goal:** Count each draft fed and each draft kept once in verbose replies and server health.
- **Done:** Counted width probes separately from the chooser's samples and kept history counts local to each bucket. The new sampler test failed on 1d8771f2d and passes with the fix. In a separate CPU scheduler check with four simultaneous requests on one and two stages, the requests kept 365 of 713 drafts. The server reported 503 of 863 before the fix and 365 of 713 after. A replay of 20,000 simulated rounds gave the same decisions as main.
- **Left:** Review and landing checks.
- **Gotchas:** Width probes must not teach the chooser. A longer history match borrows estimates from a shorter one, but has no drafts of its own until it runs.

### The activation twin's shift and rounding and the K decode, written once (2026-12-22, branch refactor/twin-round, issue 1356)

- **Goal:** the GPU kernels write the twin's rounding rule and the Q4_K and Q5_K decode once (structure review issue 1356, steps 2 and 4).
- **Done:** `twin_shift` and `twin_round` in `kernels/quant.h`, which `twin_code` and `twin_pack4_i8` call; `k45_codes` and `k45_scales` in `kernels/int16.gpu`, which `K45Lane`, `K45Raw` and the pair rows' `KPair45` call.
  On b70e355d0 no ROCm code object changes by a byte on 13 targets, and on 8 CUDA targets every function gives a text of the base there or on f18585c74 ([DEVICE-TUNING](DEVICE-TUNING.md)).
- **Left:** the gates of the head that lands (AGENTS.md, Merge gates); a stack that changes `int16.gpu`, `int16_moe_step.h` or `quant.h` beside it compares the code objects again.
- **Gotchas:** `twin_code8` keeps the same operations written out, since the shared call changes the code of two mHC kernels on gfx90a, gfx942 and gfx950.
  Q4_K's decodes over a repacked record (`K4T8Lane`, `K4T8Raw`), whose scales and mins come from one word, and the gfx12 matrix tile keep their own text.

### The image id as text in a pass computed in parts (2026-12-23, issue 2329, branch fix/image-id-in-parts)

- **Goal:** a DeepSeek-V4.1 file with vision gives the same bits however a pass is cut, also where its text holds the image token's id without an image.
- **Done:** a part's Engram read the runs of image ids over the whole pass and added rows past its own, garbage into later rows, silent or a NaN at the indexer's top-k; `Model::narrow` left the marks at the pass's first row. A step now carries its own rows' marks alone and the runs are gone. `arch-deepseek4` holds a held pass (`held_steps`) and a pass a tensor group cuts (`cut_passes`) to the whole pass's bits.
- **Left:** the gates of the landing.
- **Gotchas:** passes with real images are neither held nor cut, so only the id as text reaches it.
  Inkling2's plan names an image id too, but no layer of it reads the marks.

### Text after an image in a pass computed in parts (2026-12-23, issue 2333, branch fix/held-group-positions)

- **Goal:** Qwen4-35B-A3B and Qwen3.8-Flash-Next give the same text after an image however the pass that reads it is cut.
- **Done:** a held pass's second and later parts pooled and picked their index keys at the first part's group positions, silently, and the wrong keys stayed in the cache; `cut_parts` now counts the groups completed before each part and `Model::narrow` moves `Step::group_pos` past them.
  `llmx-qwen4exp-model-test` reads text after images as one held pass of two histories and holds its group positions and logits to passes of a ubatch (docs/TESTS.md).
- **Left:** the gates of the landing.
- **Gotchas:** it needs an image in the history, experts partly on the cards, one card a stage, no drafter and more text than a ubatch in one pass; main has it since 4f270a668 and no release does, so `CHANGELOG.md` has no line.
  Of a step's fields that go by row or position, `narrow` moves the residual, slots, rows and runs, views, states, positions, group positions, image marks, scratch indices, lookup ids and token histories; ids a device holds move in the embedding's own call, and marks' saved rows, second runs and an embedded drafter's rows are never in a held pass.
  A tensor group still cuts no pass whose history holds an image (`Model::cut_row`), a matter of speed alone.

### A disk read holding the last blocks ends no request (2026-12-23, branch fix/growth-waits-for-room on the stack 762faa9d8, issue 2305)

**Goal:** a reply that grows while a read from disk straight into the devices holds the last free blocks waits for them. Until now the round formed no pass, took that for a broken rule and ended every active request with an error.

**Done:** the read stops for the step, a waiting request's too where nothing else gives the room; the round waits for blocks that come back with no pass, a stopped read's or an evicted donor's copy; past the wait's bound the one request ends alone (docs/SERVER.md, What it needs). The new `server-resume` cases fail on main.

**Gates:** CTest (135 of 135) and every suite component on the CPU pass, and Qwen3-0.6B Q8_0's replies equal main's; reviewed.

**Left:** the server component on an MI50, on Vulkan and ROCm, and the hosted run of the stack that lands it.

**Gotchas:** it needs a stored conversation larger than the host cache or a device that copies beside its passes, a reply without `max_tokens`, a full pool and nothing else in flight. A step that only waits for a request in flight to be paused keeps a waiting request's read.

### A nearly full context is served to its end (2026-12-23, branch feat/context-room on fix/growth-waits-for-room, issue 2294)

**Goal:** under `--context-overflow refuse` any prompt that leaves one token is served and its reply ends at the limit with `length`, as vLLM and llama.cpp do; a client that sends no `max_tokens` was refused once less than an eighth of the limit was free.

**Done:** `Scheduler::prompt_room` stays the one rule and reads the policy, which the scheduler takes as it is made; a cap past the room is taken as no cap, so it reserves blocks as it grows; `shift` keeps its rule; `infer::generate` ends at the context too, where the CLI stopped with an error.

**Gates:** CTest (135 of 135) and every suite component on the CPU pass, and Qwen3-0.6B Q8_0's replies equal main's; reviewed.

**Left:** the server component on an MI50, on Vulkan and ROCm, and the hosted run of the stack that lands it.

**Gotchas:** the chat companion's retry reads the texts of the refusals under `shift`, which are unchanged. A `--kv-tokens` below the prompt plus `-n` is still refused by `generate` before the load, as two flags that contradict each other. A prompt that leaves only a few tokens still asks for a 256-token step on admission and may wait for it, never for longer than the pool stays held, since the step is cut at the whole pool.

### DeepSeek offload: what the tree has left (2026-12-22, on main with the tree)

- **Goal:** DeepSeek-V4.1-Flash and other mixtures larger than their cards run fast from host memory and disk on any machine, prompt and reply alike ([MoE offload](MOE-OFFLOAD.md)).
- **Done:** the tree landed as three states, each built and card-tested: held prompts, one owner of the experts in host memory, landings by the copy engine and one queue of disk reads; then host memory measured as the load fills it and the hyper-connections between two sublayers in one launch; then forecasts and two waves of reads at once.
  The blocks its parts were written under, with what was measured of each, are in [STATUS-2026-12](STATUS-2026-12.md).
- **Measured (2026-12-23, equal text in every run):** DeepSeek-V4.1-Flash-1214 MXFP4 at int8 over four MI50s as a layer split, 256 tokens out, in a 20 GiB container beside 16 GiB of ZFS cache, tok/s against main 9f448c018 before the three states:

  | prompt | runs an arm | prompt, main | prompt, tree | reply, main | reply, tree |
  |---|---|---|---|---|---|
  | code chat, 311 tokens | 2 | 7.42, 7.49 | 8.01, 7.82 (+6%) | 2.94, 2.98 | 4.83, 4.74 (+62%) |
  | 744 tokens | 1 | 18.66 | 20.42 (+9%) | 4.34 | 7.75 (+79%) |

  Qwen3.6-35B-A3B Q4_K_M at int8 on one MI50, its experts in host memory behind `--cpu-moe --expert-cache 6G`, 4098 tokens in and 48 out, medians of 3 runs an arm, equal ids: the prompt 945 on main and 1322 on the tree (+40%), the reply 31.1 and 43.6 (+41%).
  An older run of 2026-12-22 had among its cards one that was later found to give wrong results, so its figures only show the direction until they are measured again: a short chat read at 4.22 on main and 4.97 on the tree and replied at 3.88 and 5.37, and a prompt of 17k tokens read at 31.62 and 163.38 and replied at 3.66 and 5.15.
- **Left:**
  - The queue's depth, piece size and room beside a reply learned from the disk in place of constants measured on one pool (issue 2207).
  - A tensor group's members hold their own share of an expert and land it (`ExpertSlots::Stack::part` and `frame_at` have no other caller until then, PR 1648).
  - Copies of the likely next expert ahead of a step free their place sooner, and experts are ranked by one need for prompt and reply (issue 2223).
  - A log line for a device that can give nothing up (issue 2230); a `.routes` file found beside a model must not ask for every slot (issue 2241).
  - A server's pass that fills the lent slots to the last one with a held prompt and its replies has run on the small file alone (`held_beside`, on the CPU): 136 held rows and one reply took 233792 bytes where the plan counted 43072 until `lends_rows` asked for both, which lends for up to 132 rows there.
  - ROCm `frames_in_place` and `lands` are measured on gfx906 alone and on for every AMD card; nothing has run the pulls on an NVIDIA card.
- **Gotchas:** a run on fewer experts in memory reads the disk in every step, so two arms compare only in one state of the disk, with equal ids, and with the peak of the whole process beside the speed.
  On Vulkan the system refuses a direct read into the expert ring's mapped memory (`EFAULT`, seen on one MI50 under RADV on ZFS, and again on this tree), and `ReadQueue` takes that piece through its window (issue 2259). `read-queue` holds it through the reader's fault hook; a device test with expert stacks of 544 KB reaches the system's own refusal on that card (the record of land-20261223d), and the suite's smaller stacks do not.

### One owner for what an op asks of its call, first ops (2026-12-22, branch refactor/op-checks on refactor/shared-load-steps, issue 1355)

- **Goal:** the checks that follow from an op's contract are written once, not in the CPU backend, the GPU core and Vulkan each (structure review issue 1355).
- **Done:** `src/backends/op_checks.hpp` ([op_checks](src/backends-op_checks.md)) holds 29 ops' checks, which the three call before they record or compute; each backend keeps its own words (`Refusals`) and its own kernels' limits.
  `tests/op_refusals.hpp` sends the same bad calls to all of them.
- **Changed:** a call that is wrong in one way is refused in main's words, but for an argmax over no ids on the CPU, which main took and which now gets the CPU's id text.
  Newly refused, each already refused by at least one other backend: runs that end before a call's rows for the scaled SiLU, the stream mix and the signed square-root gate on the CPU and the GPU core; a row mix of no width or no taps and a clamped squared ReLU partly over its input on the CPU and, for the clamp, the GPU core; an argmax over 2^32 - 1 ids on the CPU and the GPU core.
  The core's fused mHC launch now also refuses a norm weight over the coefficients it writes, which main's took while the launch read it beside those writes.
  No caller in the tree makes such a call.
  Second step, ten ops (gathered rows, layer norm, the two model format ops, top-k rows, candidate blocks, compressor pooling, code messages, grouped row dots, chain pick): some refusals now read alike where the backends' words differed, and the CPU refuses a layer norm whose epsilon is negative or not finite, as the GPU backends did.
- **Checked:** all 132 CTest entries on the CPU before the fused launch's refusal was added (28 device entries skip there); on the code with it, `gpu-core`, `backend-errors`, `docs` and `dead-code`.
  `backend-rocm` and `backend-vulkan` pass on one MI50, each refusing the 49 bad calls. `gpu-core`'s new check is the only one that fails on the code before the fix.
  Qwen4-35B-A3B Q8_0 at int8 on two MI50s, two runs an arm with the base as the layout control, gives main's 256 greedy tokens plain and with its DFly2 drafter.
  Decode in tok/s, both runs, main / base / this change:

  | cell | main 56dedb985 | base | this change |
  |---|---|---|---|
  | serve, 1 request | 100.7, 101.1 | 100.9, 101.0 | 101.1, 101.0 |
  | serve, 4 requests in all | 262.0, 266.0 | 260.1, 286.2 | 264.4, 286.9 |
  | generate, plain | 112.0, 104.4 | 109.1, 111.1 | 107.1, 110.7 |

  Drafted decode swung from 112.8 to 140.4 tok/s on one prompt over all arms, so it settles nothing about speed.
- **Left:** the gates of the head that lands (AGENTS.md, Merge gates). The ops outside the header check what a backend's own storage or kernel table holds, so they stay with it ([op_checks](src/backends-op_checks.md)); the expert ops belong to integ/ds-offload.
  The second step's CTest and device checks are open.
- **Gotchas:** the 16-stream bound of the mHC ops is the GPU kernels', so the CPU takes more.

### A wrong state from another build's files ends no request (2026-12-23, issue 2334, PR 2336)

- **Goal:** under `--disk-cache-adopt proved`, a pass that fails over history restored from another build's files gives that proof up, and its requests go on.
- **Done:** `Scheduler::fail_pass` ends the proof (`Cache::unprove`) and has the pass formed again without the restored rows, where it ended every request of the pass with the error.
  `Scheduler::history_failed` ends it too where the copy of a restore under the proof fails, which was made again without end while it kept failing.
  `Scheduler::continues` forms no pass past a proof's next comparison: over a layer split the passes ran past it, so no proof there ever ended equal and every such prompt was read again.
  The count of rows computed again took every overlapping pass of a prompt but its first for one; a pass now counts its own rows wherever a later one is in flight.
  `server-resume` proves a path over two devices with no row counted as computed again, and fails one pass that a proving request shares with a reply, and the copies of a restore under a proof.
- **Left:** the gates of the landing.
- **Gotchas:** the files stay unproved, since the failure may have another cause; they go once this build's own entry for the path is written.

### DeepSeek-V4.1-Flash-1214 real-file gate (branch docs/dsv41-real-file-gate, docs only, issue 1214)

- **Goal:** the 1214 file's correctness gate as decided on 2026-12-15: Part A, the layered check with float64 per-op bounds, and Part B, llmx against the reference's own one-ulp noise with limits frozen before llmx is scored (docs/DEEPSEEK4.md section 5 item 3, docs/PRECISION.md, Released files whose reference parts from itself).
- **Done:** the rule, the prompts, the frozen limits and the run of 2026-12-16, which failed Part A on issues 1495 and 1518; and the run on main 56dedb985 of 2026-12-22 with those fixes and 1572's, where Part B passes and Part A has four rows over in one op, the attention's input (docs/DEEPSEEK4.md section 5.1).
- **Left:** the four rows, for which no fault of llmx is found and no bound is changed; the project owner's decision whether a rounding-only op's reference error is its worst over a fixed list of F32 orders; the commands in docs/TESTS.md once the reference tool's calibration, scorer and op replay land.
- **Gotchas:** a flip found by pushing an input by 1e-5 relative is within reach of almost every attention row over its bound, so a row is excused only when the op meets its bound with llmx's own codes forced; a compiler change alone moves llmx's largest logit error from 4.89 to 3.28.

### The R9700's prompt attention on the matrix unit on ROCm under relaxed numerics (2026-12-21, branch perf/r9700-rocm-attention-mma, PR 2066)

- **Goal:** `--numerics relaxed` on ROCm reads long prompts at the Vulkan matrix tile's speed or better on the R9700; the default and `--kernels generic` keep their tiles and bits.
- **Done:** `llmx_attention_tile_mma` in `kernels/wave64.gpu`, the plan's row `attention_tile:0` (`Tier::order`, `Budget::by_hand`), an R9700 HIP profile that sets `attention_matrix`, `attention_tiles::check_matrix` and a `gpu-core` case. PRECISION has the error by input and DEVICE-TUNING the kernel's times and the exact tile's null results.
  - Baselines before the change (Qwen3-8B Q8_0, f16, one R9700, `--ubatch 2048`, prompt tok/s at 16080 and 1963 tokens): Vulkan relaxed 2465 and 3264 (1 round), Vulkan default 1882 and 3110, ROCm default 1829 and 3401 (2 rounds each).
  - **7c6344b98, the change before its rebase (hand check on the R9700, no hosted runner has the card):** backend-rocm's `tiles` and the whole test pass on card 0700 at the frozen bounds; the product's outputs equal the shuffle build's and the permlane experiment's bit for bit on all 29 bench cases, the 65472-token tails included (33341440 outputs each, 0 differ).
  - Compiled code: `llmx_attention_tile_mma` on gfx1200 and gfx1201 has 191 VGPRs with no spill or scratch, 1671 instructions on gfx1201 (`tests/data/rocm_rows.tsv`), float instructions of the shuffle build's kind and count, and no `s_nop` waits of the shuffles; `llmx_attention_tile_h` is unchanged.
  - Its 24 one-signed means at the same run, relaxed / default:

    | keys | queries | seed 0 | seed 1 | seed 2 |
    |---|---|---|---|---|
    | 16384 | 40 | 8.53e-9 / 4.31e-8 | 1.39e-8 / -9.09e-8 | -9.45e-8 / -8.83e-8 |
    | 16384 | one repeated | 8.71e-7 / 1.33e-6 | 4.48e-7 / 6.28e-7 | 5.14e-8 / 2.65e-8 |
    | 65536 | 40 | -2.32e-7 / -3.19e-7 | 7.56e-8 / 7.48e-8 | -9.48e-8 / -1.08e-7 |
    | 65536 | one repeated | -8.93e-7 / -1.9e-6 | 9.29e-7 / 6.12e-7 | -5.61e-7 / -1.05e-6 |

    The largest relaxed mean is 0.34 of the limit after 16384 tokens and 0.18 after 65536.
  - **HF under relaxed (hand check, card 0700, build of 7c6344b98, 2026-12-22):** `tests/baseline.py` on Qwen3-0.6B and `tests/baseline_8b.py` pass at the F32 class's bounds, and the 16k raw and chat sequences of both models have 0 misses, the tile witnessed in each; PRECISION has the table, the headroom and the teacher-forced differences against `--kernels generic`.
  - **Default path timing (card 0300, 3 rotated rounds, 2026-12-22):** Qwen3-8B Q8_0 at f16, prompt tok/s at the median, the change's default against its base 54c827e99: 1839.8 against 1838.5 at 16080 tokens (+0.07%) and 3420.6 against 3429.8 at 1963 (-0.27%); a layout control (the base with an unused member) gave +0.56% and +0.09%, so -0.27% at 1963 is beside the control's spread, not inside it; greedy ids equal in all 24 runs; other processes on the box took over 20 CPU seconds in 8 of the 24 runs, all kept.
  - **Timing round (card 0300, 4 rotated rounds, 2026-12-22, 480aade74 against main 6833d2f0f):** relaxed reads 506, 1963 and 16080 tokens at 3796.9, 3579.6 and 2697.1 tok/s against main's 3559.5, 3345.3 and 1767.3, replies are level, and greedy ids are equal in all arms. DEVICE-TUNING has the table with the default and `--kernels generic`.
- **Left:** the landing gates.
- **Gotchas:** the unit cuts below the value it adds to, so an output chained through it loses more with every key step; the outputs therefore join by IEEE adds, and `check_matrix` fails if they are chained again.
  - The first one-signed check, that the mean error must not grow from 16384 to 65536 tokens, failed on both tiles, -2.38e-7 for the relaxed tile and -3.19e-7 for the exact one, so it was ill-posed rather than a fault of the unit; a limit that took the 40 rows as independent replaced it, and on review the rows of a case now count as one sample over three seeds and a repeated query (TESTS.md, backend-rocm).
  - The one-signed limit is frozen at 2.547e-6 after 16384 tokens and 5.088e-6 after 65536 before the leaner loop runs the check; its 24 means at 0ad84091f's code (`backend-rocm tiles` on card 0700, tree 2fe4a6876, which differs from 0ad84091f in TESTS and STATUS only), mean away from zero, relaxed / default:

    | keys | queries | seed 0 | seed 1 | seed 2 |
    |---|---|---|---|---|
    | 16384 | 40 | 2.4e-9 / 4.31e-8 | 1.02e-8 / -9.09e-8 | -8.98e-8 / -8.83e-8 |
    | 16384 | one repeated | 8.04e-7 / 1.33e-6 | 4.52e-7 / 6.28e-7 | 5.87e-8 / 2.65e-8 |
    | 65536 | 40 | -2.38e-7 / -3.19e-7 | 6.48e-8 / 7.48e-8 | -9.42e-8 / -1.08e-7 |
    | 65536 | one repeated | -8.87e-7 / -1.9e-6 | 7.73e-7 / 6.12e-7 | -5.58e-7 / -1.05e-6 |

    The largest is 0.32 / 0.52 of the limit after 16384 tokens and 0.17 / 0.37 after 65536, so the default tile at its worst has 1.9x headroom.

### The end of a reply keeps its order (issue 2283, 2026-12-23, branch fix/reply-end-order on main 1de993eb0)

- **Goal:** a compatible reply that ends on part of a stop text followed by an unfinished character gives the two in order.
- **Done:** the last text of a reply was the unfinished character's and the held text's sum in one expression, whose order C++ leaves open. GCC builds took the held text first, so "Done #" cut inside an emoji with the stop text "###" ended "U+FFFD #". It is two statements now.
- **Covered by:** the `server` component (`check_reply_end`), which the hosted run runs.
- **Left:** the gates of the head that lands.
- **Gotchas:** Clang builds never showed it, so the test fails on the unrepaired code only where the compiler takes the right operand first.

### Mistral 5 Nano in a KV pool under top_k (2026-12-23, branch fix/nemochonk-short-pool on main 1d8771f2d, issue 2299)

- **Goal:** a KV pool that covers fewer positions than the indexer's `top_k`, 2048 on the Nano, runs and gives a larger pool's bits.
- **Done:** `ModelPlan::PositionSlot::least` keeps the index scores' slot `top_k` floats a row wide. The arena then takes at most 2048 floats a row more, 4 MiB at a ubatch of 512, and only where the pool is under `top_k`. deepseek4 scores and picks at the positions its rows see, which its slot covers, and declares no least.
- **Left:** the CPU suite, the component on ROCm and Vulkan, byte identity and a timing round against main on the Nano, and the hosted run.
- **Gotchas:** a stride of the visible positions, as deepseek4 passes, would change the split of `sparse_attention` on ROCm and CUDA for heads other than 128 and 256 wide, so a row's sums would follow the other rows of its pass. Without the floor a pass can also end wrong with no error: where the scores stop inside `index_lens`, a score of exactly 0 reads as a row with no keys. On the CPU with the 300-key fixture, 8 of 12 prompts of 250 tokens at ubatch 292 in a 256-token pool did.

### Mistral 5 (nemochonk) on Vulkan (2026-12-19, branch feat/mistral5-vulkan on main 7ca86c23b)

- **Goal:** run the four `nemochonk` ops (`Op::delta_product`, `Op::norm_gate_first`, `Op::clamped_relu_sq`, `Op::logit_bias_routing`) and `KVView::first` masking in `indexer_scores` and `sparse_attention` on the Vulkan backend while keeping all 449 existing `main` SPIR-V modules byte-identical and recording the Qwen4 QSA MTP (`draft_first = 1`) move onto the `_first` sparse builds (issue 1839, [NEMOCHONK](NEMOCHONK.md)).
- **Done:** dedicated Vulkan shader builds for `delta_product` and `delta_product_short` (`LLMX_PRODUCT`, skipping `q` staging on intermediate substeps and sharing `delta_rule:0`), `clamped_relu_sq` (with its `LLMX_PRESERVE_F32` twin and flat 16-bit activation twin when `n % 32 == 0`), `gated_rms_norm_first` (`LLMX_GATE_FIRST`), `route_biased_logit` (`LLMX_LOGIT_BIAS`), `indexer_scores_first` and `indexer_scores_tile_first` (`LLMX_INDEX_FIRST`, sharing `index_scores:0` with no batch tile bypass), and all 24 `sparse_attention*_first` builds (`LLMX_SPARSE_FIRST`, selected per view so `first == 0` views stay on the unchanged builds). `views.glsl` keeps `VIEW_WORDS = 6u` and stores `KVView::first` in slot 5 (unused by all existing shaders). Commit 1 (`c83850fac`) adds `check_sparse_first` (including f16 KV, mixed `first == 0` / `first != 0` calls for both `sparse_attention` and `indexer_scores`, and a filling-tile `KVView::first` case held bit-exact against the row kernel), `KVView::first` coverage in `tests/plan_twins.hpp`, an isolated single-call mixed-view split witness, and a full 24-build `_first` sparse matrix check with 31 new kernel launch witnesses in `tests/backend_vulkan.cpp`; verified RED on one MI50 under RADV (`vulkan: no delta product or decay floor (Op::delta_product)`).
  - **Compiled code (hand check on one MI50 under RADV; no hosted runner has a Vulkan GPU):** 449 of 449 `main` SPIR-V modules (`generated/vulkan/*.inc`) are byte-identical (`CHANGED=0`, `ADDED=32`); `llmx-backend-vulkan-test --isa` against `main` shows 602 of 602 common MI50 RADV ISA dumps byte-identical; all 32 added pipelines (`clamped_relu_sq` float-preserving, `delta_product`, `delta_product_short`, `gated_rms_norm_first` + `_x8`, `indexer_scores_first`, `indexer_scores_tile_first`, `route_biased_logit`, and all 24 `sparse_attention*_first` builds across `f32`/`k16`/`v16`/`kv16` and `d64`/`d128`/`d256`/`g2`/`g3`/`g4`) compile with 0 spilled SGPRs, 0 spilled VGPRs and 0 scratch.
  - **Correctness:** full `llmx-backend-vulkan-test` passes (`3,125` `check_write_sets` bindings, `7,217,119` `nemochonk` values across `976` bit-exact runs with the isolated single-call mixed-view split and all 31 new builds witnessed, `140,180,155` total kernel outputs, `plan_twins` PASS incl. `delta_rule:0`, `index_scores:0`, and `sparse_vec:0..3` (all 12 plain and 12 `_first` grouped builds held bit-exact to `--kernels generic`)); `tests/run_tests.py --only nemochonk --device vulkan:0 --require-tools` passes (`flash` max logit `2.64e-6`, NLL `1.48e-6`, 47 MTP rows `1.90e-6`; `nano` max logit `2.10e-6`, NLL `1.16e-6`, 47 MTP rows `1.47e-6`, bounds `2e-5` / `1e-5`); ROCm `llmx-backend-rocm-test plan` passes on one MI50 (`117` of `138` rows ran, `122` live, `196` kernels over `302` calls) and `llmx-backend-rocm-test nemochonk` passes (`6,612,447` values, `976` bit-exact runs); CUDA `llmx-backend-cuda-test` builds cleanly (`LLMX_CUDA_ARCHS=80`, build-only, runtime unrun on this AMD host); `dead-code` and `docs` pass.
  - **Qwen4 QSA MTP (`draft_first = 1`) on Vulkan:** Qwen4's QSA MTP drafter now routes through `sparse_attention_vec_d256_kv16_first` on Vulkan (matching CPU `view.first` masking), while the trunk stays on unchanged `sparse_attention_vec_d256_kv16`. Measured on 2 MI50s under Vulkan (`Qwen4-35B-A3B-Q8_0` + `Qwen4-35B-A3B-MTP-Q8_0.gguf`, `--tensor-width 2 --dtype int8 --draft-max 2`, warm, default clocks): greedy `-n 256 --temp 0 --ignore-eos` on a clean 2-MI50 pair matches 256 of 256 token IDs identically across `M` (`drafts kept: 82/109 60/109` in both rounds) and `H` (`81/107 60/107`, `80/108 59/108`; `drafts kept` varies from run to run with the time-priced `DraftPolicy` in both arms, and in the 3-round runs `C` and `H` swap those counts, while greedy IDs are equal). In 3 rotated rounds (`M C H | H C M | C H M` against `main` and a `vulkan_attention.hpp` layout-perturbed control `C`, host loadavg 30 to 50 recorded in every arm), end-to-end `generate` runs showed no difference outside the host-load noise band (`M 64.96-84.93`, `C 64.27-89.90`, `H 73.18-91.67 tok/s`), while profiled MTP `draft chain 1` total device time is `M 0.9515` / `C 0.9456 (-0.62%)` / `H 0.9491 ms (-0.25%)` on `vulkan:0` (`sparse_attention` `0.09936 -> 0.10112 ms`, `+1.76 us`) and `M 0.8133` / `C 0.8093 (-0.49%)` / `H 0.8120 ms (-0.16%)` on `vulkan:1` (`0.09392 -> 0.09680 ms`, `+2.88 us`); `draft chain 2` total is `M 1.7642` / `C 1.7544 (-0.55%)` / `H 1.7562 ms (-0.45%)` on `vulkan:0` and `M 1.6061` / `C 1.6038 (-0.14%)` / `H 1.5968 ms (-0.58%)` on `vulkan:1` (all inside `C`'s band).
- **Left:** the change is gated and lands by fast-forward with land-20261220-m5v, whose record in [STATUS-2026-12](STATUS-2026-12.md) gives the Radeon VII `--isa` comparison and the timing round with its 16k-context Qwen4 MTP cell. Left: the CUDA runtime check on an NVIDIA card, and the real Mistral 5 Nano and Flash files on Vulkan held to their references and timed; the Nano MXFP4 file over four MI50s under Vulkan gives ROCm main's 64 greedy tokens after a 1983-token prompt, at 4.3 tok/s decode against ROCm's 31.7 (the record).
- **Gotchas:** Vulkan MI50 RADV tests (`llmx-backend-vulkan-test`, `--isa`, `tests/run_tests.py --only nemochonk --device vulkan:0 --require-tools`, and 2-MI50 Qwen4 QSA MTP) must be run by hand because no hosted runner has a Vulkan GPU; `attention_vec.comp` `LLMX_SPARSE_FIRST` uses `fallback = first_pos < visible ? first_pos : visible - 1u` so empty selection slots always load a held block even when `first_pos >= visible`.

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

### gfx12 matrix tiles store sixteen bytes at a time (2026-12-22, branch perf/r9700-mat-tile-stores on main 4d7289166)

- **Goal:** faster prompts on the R9700 from whole-line output stores in the three matrix tiles, with the same bits and no slower reply.
- **Done:** `mat_store` in `kernels/int16_q4k_tiles.h` writes a thread's eight outputs of a row through `quad_store`; `backend-rocm mat` passes on one R9700 under Windows, bits equal to `--kernels generic`; Qwen3-8B Q8_0 prompts read 1.1 to 3.2% faster and Q4_K_M ones 0.5 to 1.2%, replies level (docs/DEVICE-TUNING.md, gfx12 matrix tiles: sixteen-byte stores); `rocm-isa` holds the stores.
- **Checks:** at 22603fd60, whose code this commit keeps, gpu-core, `rocm-isa` on every ROCm target, `docs` and `dead-code` pass; against main only the three tiles' instructions differ, on gfx1200 and gfx1201, with no spill or scratch.
- **Left:** the landing stack's gates.
- **Gotchas:** no hosted runner has a gfx12 card, so `mat` is run by hand.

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
