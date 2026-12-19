# llmx - Development Status

This page holds the status table, the active feature blocks and the working rules.
The records, each change's block as it landed or was measured and each landing stack's record, are in a file a month: [2026-09](STATUS-2026-09.md), [2026-10](STATUS-2026-10.md), [2026-11](STATUS-2026-11.md), [2026-12](STATUS-2026-12.md).

## Status table

| Feature                                  | Status   |
|------------------------------------------|----------|
| Kernel plan, F1 to F12 (`docs/src/backends-kernel_plan.md`) | Done; the plan's follow-up issues are open (Kernel plan: follow-ups, below) |
| CLI/server load path (issue 1347) | Done: steps 1 to 3 landed with land-20261217b (blocks in [STATUS-2026-12](STATUS-2026-12.md)) |
| CLI names no concrete backend (issue 1354) | Done: landed with land-20261217b (block in [STATUS-2026-12](STATUS-2026-12.md)) |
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
| Mistral 5 Nano (`nemochonk`) | In progress: the trunk and its MTP drafter run on the CPU, held to the tiny goldens and, on the CPU at F32, to the file reference on the Nano MXFP4 file ([NEMOCHONK](NEMOCHONK.md)); the drafter on the real file and devices next (block "Mistral 5 Nano" above) |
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

### Mistral 5 Nano on ROCm and CUDA (2026-12-19, branch feat/mistral5-rocm on main 40879be86)

- **Goal:** run Mistral 5 Nano (Preview) (`nemochonk`) and its MTP drafter on ROCm and CUDA through the GPU core, held to the CPU twins, the tiny fixtures, and the Nano file reference, then follow with Flash ROCm, gfx906 speed optimization, replicated-KV tensor split, and Vulkan on separate branches. Design in [NEMOCHONK](NEMOCHONK.md).
- **Done:** the four ops the GPU core lacked: `Op::delta_product` as `llmx_gated_delta_product` and `llmx_gated_delta_product_short`, `Op::norm_gate_first` as `llmx_gated_rms_norm_first`, `Op::clamped_relu_sq` as `llmx_clamped_relu_sq`, and `Op::logit_bias_routing` as `llmx_route_biased_logit` expanded beside `llmx_route_biased` so `llmx_route_biased` and the qwen35 builds keep identical compiled code (`docs/src/backends-gpu.md`, `docs/KERNELS.md`). `indexer_scores` and `sparse_attention` honour `KVView::first` for the MTP drafter (`ModelPlan::draft_first`) without changing any fast-path kernel in `tests/data/rocm_rows.tsv`. `tests/nemochonk_checks.hpp` holds all four ops to the CPU in `backend-rocm` and `backend-cuda` (`docs/TESTS.md`), `tests/nemochonk.py` probes the MTP block on the configured device, and `tests/data/expected_skips.txt` removes the ROCm refusal skip.
- **Gates:** C1 fails RED on MI50 (`backend-rocm nemochonk` throws `Op::delta_product`). C2 passes `gpu-core`, `gpu-port`, `cuda-driver`, `cuda-sass` (all NVIDIA targets), `rocm-isa` (all 9 AMD targets), `rocm-isa-loops`, 36/36 9-target `isadiff` (`llmx_gated_delta_rule`, `llmx_gated_delta_rule_short`, `llmx_route_biased`, `llmx_gated_rms_norm` 100% SAME), `dead-code`, and `docs`. On one MI50, C2 passes `backend-rocm nemochonk` (6,331,037 values, 976 runs bit-exact), `backend-rocm qwen35` (9,008,752 values, 488 runs bit-exact), and the Python `nemochonk` suite with `--require-tools` (`flash` trunk max logit 3.64e-6 / NLL 9.89e-7, 47 MTP rows 1.71e-6; `nano` trunk max logit 2.40e-6 / NLL 1.46e-6, 47 MTP rows 1.81e-6; bound 2e-5). Whole-model Nano 95B-A7B MXFP4 on 4 MI50s (`--dtype f32`, layer split) passes all 5 file-reference rows (709/709 top-1 agree, 5/5 top-5 overlap at every position, window NLL error 9.80e-8 to 5.90e-7 against 0.02, 33,891x to 204,019x headroom; `wiki-2304` sparse 512/512 top-1, max logit 1.27e-3, 1 tie followed, 0 beyond margin), and 4-MI50 vs CPU greedy generation (default `f16` / `block-int16`) matches 128/128 token IDs identically (64/64 + 64/64; 33.27 and 37.64 tok/s ROCm vs 0.82 and 0.83 tok/s CPU).
- **Left:** lands by fast-forward; Flash 9-card ROCm gate (issue 1837), gfx906 speed optimization (issue 1838), replicated-KV tensor split and parallel serve (issue 1836), and Vulkan (issue 1839) follow on separate branches.
- **Gotchas:** the delta product's decay floor uses a `<` select matching the CPU's `std::max` so a NaN exponent stays NaN; `llmx_clamped_relu_sq` uses device `tanhf` and is checked to a bound against the CPU rather than bit identity; `llmx_gated_delta_product` and `llmx_gated_delta_product_short` park the write-back pointer in VGPR lanes on wave64 targets (`sgpr_spill` 2-3, zero scratch and zero vector spill); enabling `LLMX_DEVICE` in `tests/nemochonk.py` caught GPU `indexer_scores` and `sparse_attention` ignoring `KVView::first` (1.18 error on Flash MTP, fixed to 1.71e-6).

### Vulkan's wide float tile without BF16 builds (2026-12-19, branch refactor/vulkan-wide-bf16-gone on main f2a961323, issue 1423)
- **Goal:** remove `rows_staged:3` to `rows_staged:5` and the six `matmul_tile_wide` builds with `LLMX_BF16` they launched, since no model reaches them: they took only unsplit products at most 32 wide at `--dtype bf16`, and the narrowest float products of the models llmx loads are wider (Qwen4's hyper-connection low rank and DFlash2's selector rank 256, Inkling-2's gate rank 64, read from the files).
- **Done:** the three plan rows and `kWideBF16In`, their kernel ids and builds, the shader's `LLMX_BF16` branches and `matrix_input`, `wide_tile`'s dtype and its unfolded bf16 dispatch; `backend-vulkan`'s plan twins and live list hold `rows_staged:0` to `:2`, whose out-of-box cases still show a bf16 call refused, and `vulkan-quantization`'s wide tile check runs F32 inputs; TESTS and the backend page follow.
  At `--dtype bf16` such a product now runs on the float tile, whose bits the wide tile's builds gave, so no output changes.
- **Left:** nothing; the Radeon VII check runs at the landing.
- **Gates:** Vulkan builds of this change and main f2a961323, built the same way: of main's 446 SPIR-V modules the six BF16 wide tile builds are gone and 434 are byte-identical, and the six other `matmul_tile_wide` builds differ only in id numbering and the order of declarations (with canonical ids their function bodies are equal in order with ids masked, and their declarations equal as a set). On an MI50 under RADV the driver's code of every kernel equals main's: of main's 605 kernel dumps the three wide BF16 ones are gone, and the three wide tiles' dumps differ only in the hash of their SPIR-V source; and `backend-vulkan` and `vulkan-quantization` pass. `dead-code` and `docs` pass.

### The prompt attention tile's rows in shapes.glsl (2026-12-19, branch refactor/vulkan-attention-rows on main f2a961323, issue 1494)
- **Goal:** the two row counts of `shaders/attention_tile.comp` that the host copied, `kAttentionTileRows` and `kAttentionTileRowsOne`, are written once, the last of issue 1352 step 2's host copies of shader numbers.
- **Done:** `shaders/shapes.glsl` defines `LLMX_VK_ATTN_TILE_ROWS` (32, a tile's query rows, `TQ` and the 256-wide build's `WG_ROWS`) and `LLMX_VK_ATTN_PAIRED_ROWS` (64, the paired 128-wide build's `WG_ROWS`); the shader includes it in place of its literals and the two host constants read them.
- **Left:** nothing; the Radeon VII check runs at the landing.
- **Gates:** shader include and host constants. Vulkan builds of this change and main f2a961323, built the same way: all 446 SPIR-V modules are byte-identical, so the driver compiles the same code for every kernel. On an MI50 under RADV `backend-vulkan` and `vulkan-quantization` pass. `dead-code` and `docs` pass.

### Ring convolution sums chosen at join (2026-12-18, branch fix/conv-ring-at-join on main f2a961323, issue 1184)

- **Goal:** a tensor group's sum in place that a ring convolution reads runs in the convolution's launch (`conv_ring:0`, `llmx_conv_ring_sum`, or `conv_ring:1` with the mix) from the first sum after load, chosen from what is constant for the loaded model on its devices and not from what ran before (AGENTS.md, Principles), as ruled on issue 1183, item 10.
- **Done:** `Backend::join` takes `conv_reads`, which the model gives where a layer or the drafter issues `Op::depthwise_conv_ring` (`has_ring_convs`), today Inkling-2. `GpuCollective::sum_in_place` holds a sum whole where it was joined for them and every member's plan takes `conv_ring:0`, so `--kernels generic` still runs the chain. The members' `summed_out_` and `conv_sums_`, which a first unfused convolution set and which outlived their collective, are gone. On main the first sum of the first pass ran as `llmx_group_sum` then `llmx_conv_ring`, and every later one fused, with equal bits. gpu-core runs two rounds over a fake collective and requires the same launches and record in both, and backend-rocm `conv_sums` drops its teaching round.
- **Left:** nothing; it lands by fast-forward with the wave after land-20261218c.
- **Gates:** built on a CPU build machine for ROCm, Vulkan and CPU (rc 0) at the code head and the CPU CTest passed 101 of 101; `llmx-gpu-core-test` and `llmx-backend-rocm-test` on two MI50s ran 0 FAIL, and the test commit fails on main's code. `matrix-paths` on Inkling-2-Mini Q8_0 at int8, tensor width 2, shows `conv_ring:1` running `llmx_conv_ring_mix4` 588 times in both main and the fix and `conv_ring:0` running `llmx_conv_ring_sum` 742 and 714 times, with no `llmx_group_sum` first-sum round left, and greedy ids equal to main's under the default and `--kernels generic`. `dead-code` passed and `docs` found only the two findings of this change's own text, fixed in it. Timing, 4 rounds alternated over main f2a961323 and the fix on two MI50s (medians, tok/s, main / fix): pp512 2123.81 / 2119.65 (-0.20%), tg128 96.87 / 97.07 (+0.21%), pp512 at depth 15872 1375.74 / 1376.89 (+0.08%), tg64 at depth 16384 84.75 / 83.28 (-1.7%, one fix run at 54.05 and the other three 82.95 to 84.38 against main's 84.25 to 85.02). The conv_ring launch counts are equal in both arms, so the steady state is unchanged; a same-text layout control ran in the earlier 3-round timing on the previous base (pp512 2120.68 against 2122.85) and not in this round.
- **Gotchas:** a collective joined without `conv_reads` (the CPU and Vulkan ignore it, and the group probe and the fit's trial join pass none) never holds a sum for a convolution.

### Count mapped 64-thread RMS norm launches (2026-12-19, branch fix/count-mapped-norm-launches on main f2a961323)

- **Goal:** the GPU kernel report names every kernel a 64-thread RMS norm launches under the `norm_rows:0` row, the mapped (`_major`) builds beside the flat ones.
- **Done:** the row lists `llmx_rms_norm_row64_twin16_major` and `llmx_rms_norm_row64_twin8_major` beside the two flat builds, all four in the f32 module, so where the row is live does not change; `tests/data/kernel_ops.txt` drops the mapped builds' own shape line.
  `backend-rocm`'s norms check of the plan twins runs flat and prompt-mapped calls (`RowRuns`) at both activation widths.
  On Qwen3.8-Flash-Next Q8_0 main reported three norm calls and no launches on the last device, where the profiler recorded the mapped kernel; on an MI50 the norms check at the test commit counts four calls and two launches at 2048 and 8192 values.
- **Left:** nothing.
- **Gotchas:** a row launches one kernel a call, so its list names every build its calls can launch, across layouts and activation widths.
- **Gates:** host table code, no kernel source changed. On an MI50, gfx906 ROCm builds of the test commit and this change on main f2a961323: `backend-rocm plan` fails on the test commit (`norm_rows:0` counts 4 calls but launches its kernels 2 times at 2048 and 8192 values) and passes here, and `gpu-core` passes. The gfx906 code objects of all five modules are byte-identical between the two builds, and against an all-targets build of main every gfx906 kernel of the f32 and int16 modules has the same size. `dead-code` and `docs` pass.

### The twin's rounding from one owner (2026-12-19, branch refactor/twin-code on main f2a961323, issue 1356 step 2)
- **Goal:** the activation twin's rounding written once: `twin_value` and the int16 module's `twin_code8` round through one `twin_code<QT, L>`, same operations in the same order.
- **Done:** `twin_code` in `kernels/quant.h` gives the code, the shifted amax and the shift; `twin_value` stores it behind its zero branch and the other producers take it. `twin_code8` in `int16.gpu` keeps main's text, since through `twin_code` it changes `llmx_hc_mix_q8c` and `llmx_hc_wide_prep` on gfx90a, gfx942 and gfx950 (variants V1 to V8 and their jobs in docs/DEVICE-TUNING.md). `twin_pack4_i8` keeps its hoisted form. The code objects of f32 and int16 on 13 ROCm targets and int16dot on gfx906 are unchanged against main per kernel (27 of 27 bundles, 0 compile failures).
- **Gates:** `docs` and `dead-code` pass; CPU ids against main f2a961323 are 4 of 4 SAME (Qwen3-0.6B Q8_0 600-token generate, short generate, logits; two-turn chat on Qwen3.5-0.8B).
- **Left:** cuda-sass, CTest and the hosted run; the plan stops at `twin_code8`.
- **Gotchas:** the excluded site is a different schedule on gfx90a, gfx942 and gfx950, targets with no card in the pool to time it on.

### The few-row sparse pair's head rules in the GPU core (2026-12-19, branch refactor/sparse-few-core on main f2a961323, issue 1355 step 4)
- **Goal:** structure review issue 1355, the last single-backend helpers of `device_profile.hpp` go to the backend that reads them.
- **Done:** `sparse_few_heads` and `sparse_few_two` move unchanged from `backends/device_profile.hpp` to `backends/gpu/gpu_backend.hpp`, the GPU core's header its tests name; only the GPU core picks those builds, by its `kSparseFew*` constants, and `tests/deepseek4_checks.hpp` and `tests/plan_twins.hpp`, which every device backend's test compiles, include it. `tile_from_for` stays in `device_profile.hpp`, since tests/backend_vulkan.cpp calls it and vulkan_matmul.hpp is private to the Vulkan translation unit. No output byte changes.
- **Left:** gates: ROCm and CPU builds with CTest, byte identity against main on the CPU and gfx906, the suite on an MI50, one timing round against main with a control perturbed in gpu_backend.hpp, the hosted run. Step 3 of the issue moves with the F10 and F12 changes that touch each op family.
- **Gotchas:** `backend_core.hpp` is no home for them: the Vulkan and CUDA tests compile the shared checks without the core, so the names must sit in a header those tests reach.

### DFly2 sidecar join from one owner (2026-12-19, branch refactor/dfly2-join on main f2a961323, issue 1353)
- **Goal:** the sidecar stage join that DeepSeek-V4.1's `normalize_drafter` and qwen4exp's `normalize_dfly2` each wrote out, written once.
- **Done:** `dflash::StageJoin` in `model/arch/dflash.hpp` builds the joined header (the sidecar's keys outside `dflash.`, the target's, the architecture and the joined counts), copies a hook's `nextn.` keys, renames the stage and global tensors and moves both into the sidecar once the hook's checks pass.
  Both hooks keep their own checks, key copies and global maps, in the same order, so every refusal and every joined header and tensor name is unchanged.
  No output byte changes.
- **Left:** gates: CTest, the CPU suite, the deepseek4 component with `LLMX_DFLY2_PAIR`, Qwen3-0.6B byte identity against main, the hosted run.
- **Gotchas:** none.

### Backends hand out their KV storage as a BlockKVStorage (2026-12-19, branch refactor/kv-storage-handout on main 522782ac2, issue 1354)
- **Goal:** the model reads a backend's KV blocks without a downcast, `BlockKVStorage` being the one `KVStorage` (structure review issue 1354, UPPER-13 and VULKAN-11).
- **Done:** `Backend::kv_alloc` returns `std::unique_ptr<BlockKVStorage>`, declared ahead in `backends/backend.hpp`, and the model's per-device storage holds one, so `model/history.hpp` has none of its 16 casts and neither of its two refusals of a storage that cannot be copied to host memory, which no backend could reach. No output byte changes.
- **Gates:** Vulkan build and CTest 130 of 130 pass; the CUDA build and CTest pass; the ROCm build passes and the card test passes on one MI50 (GPU core and backend-rocm, nothing skipped); Qwen3-0.6B and Qwen3.5-0.8B ids against main on the CPU, 4 of 4 SAME; `docs` and `dead-code` pass.
- **Left:** the hosted run; the suite on a device and one timing round are not run, since the change moves no kernel and no output byte.
- **Gotchas:** the tests' casts of a `kv_alloc` result they hold as a `KVStorage` stay; they compile against either type.

### The model reaches the backends through backend.hpp and devices.hpp (2026-12-19, branch refactor/model-backend-seams on main 522782ac2, issue 1354)
- **Goal:** the model layer names no concrete backend, and the argmax-on-device rule is written once (structure review issue 1354, LOWER-5 and UPPER-9).
- **Done:** `core::host_reserve` in `core/host_memory.hpp` is the host share the CPU backend keeps, the lookup tables leave and the host pool holds back; `make_cpu_backend` lives in `backends/devices.hpp`, which `model/place.hpp` and `model/runtime.hpp` include in place of `cpu/cpu_backend.hpp`; `backend::argmax_on_device` is the fit's and `Model::argmax_devices`' one predicate. No output byte changes.
- **Left:** gates: CTest with the host-fit tests, the CPU suite, byte identity on the CPU and a device against main, the suite on a device, one timing round, the hosted run. The KV storage half of issue 1354 is its own branch.
- **Gotchas:** none.

### Load-time helpers from one owner: block sizes, UTF-8 decode, checked sizes (2026-12-19, branch refactor/model-format-sizes on main 522782ac2, issue 1353)
- **Goal:** the last load-time helpers of structure review issue 1353 written once: DeepSeek-V4.1's storage block sizes, the UTF-8 code point decode and the checked size sum and product.
- **Done:** `backends/backend.hpp` includes `quant/model_formats.hpp`, and `format_block_values` and `format_block_bytes` return its constants; the CPU's `model_format_qdq` takes its block from `format_block_values`.
  `utf8::decode` in `core/utf8.hpp` is the one code point decode, which the tokenizer's pretokenizer, the NFC normalizer and the chat template renderer call in place of their own loops.
  `core::checked_add` and `core::checked_mul` in the new `core/checked.hpp` are the one overflow check of a size sum and product, which the GGUF reader's pair and the backends' `size_add` and `size_mul` call with their own messages.
  No output byte changes.
- **Left:** gates: CTest, the CPU suite, Qwen3-0.6B byte identity against main, a tokenizer timing against main, the hosted run. The DFly2 sidecar join of issue 1353 is its own branch.
- **Gotchas:** none.

### Jinja renderer in its own header (2026-12-19, branch refactor/jinja-header on main 4d5477dac, issue 1359 split 1)
- **Goal:** `chat::jj`, 2,800 of `inference/chat.hpp`'s 3,890 lines, in a header of its own, as issue 1359 asks for the template language.
- **Done:** `src/inference/jinja.hpp` holds `chat::jj` and the template's two errors, `chat::Refused` and `chat::TemplateError`, byte for byte as they were; `chat.hpp` includes it and keeps the chat formats, the reply splits and the conversation renders.
  Names and namespaces are unchanged, so no caller changes; `docs/src/inference-jinja.md` takes the language's section from `docs/src/inference-chat.md`, and `cmake/numerics-sources.txt` names the new file out of the fingerprint as it names `chat.hpp`.
- **Left:** gates: CTest, the CPU suite, Qwen3-0.6B byte identity against main on the CPU and an MI50, a timing round against main with a layout control perturbed in `chat.hpp`, the hosted run.
- **Gotchas:** none.

### Every target reads the build's config.hpp and links its backends through one library (2026-12-19, branch refactor/test-cmake on main f2a961323, issue 1360)
- **Goal:** structure review issue 1360, SUPPORT-13: the generated include directory is named once, ahead of `src/`, so no test reads the checked-in fallback `src/config.hpp`.
- **Done:** the `LLMX_TARGETS` loop in `CMakeLists.txt` puts `generated/` before every other include directory of each target; the 48 per-target `generated` entries of `cmake/tests.cmake` and the `llmx` executable's own line go. The tests that named only `src/` read the build's version, numerics and backend flags through `server/api.hpp`, `backends/devices.hpp` and `server/disk_tier.hpp`. Every CTest name, command and timeout is unchanged. SUPPORT-8: the INTERFACE library `llmx-backends` in `CMakeLists.txt` links every backend library the build has, and `llmx`, the 22 tests and tools that wrote out the Vulkan, ROCm and CUDA links, `llmx-multi-device-bench` and `llmx-backend-cuda-test` link it in one line. Six tests that reach `backends/devices.hpp` and linked no backend (`cli-output`, `image-cache`, `draft-policy-parity`, `draft-round-parity`, `arch-deepseek4`, `qwen4exp-dfly2`) link it too, since they now read the backend flags and a device build left `make_rocm_backend` undefined in `llmx-cli-output-test`. The tests of one backend's own feature (`q2-k`, the IQ tests, `backend-vulkan`, `backend-rocm` and the like) keep their single link. `docs/BUILD.md` names the library.
- **Left:** gates: the Vulkan, ROCm and CUDA builds with CTest, the CPU suite, the Windows build with CTest, the hosted run.
- **Gotchas:** none.

### Qwen4-35B-A3B image F16 budget (2026-12-18, branch prec/qwen4-image-f16-budget on main f2a961323)

- **Goal:** issue 1750's follow-up, approved by the owner on 2026-12-18: a frozen limit for image chat on the default path of the released Q8_0 with `mmproj-BF16.gguf`, calibrated from HF rounded as the cards round, and llmx scored against it.
  It was calibrated on feat/qwen4-vision (PR 1737), which has since landed.
- **Done:** 16 inputs (ten scikit-image photographs, six synthetic text images, each a three-turn conversation) and their 32 HF arms, file-exact F32 and rounded, on a CPU machine (docs/PRECISION.md, Qwen4-35B-A3B image F16 budget); the tool's own run on `text` equals the unrounded arm bit for bit.
  Limits frozen on 2026-12-18 at 15:16 UTC, before llmx ran on any of these inputs: 18 misses, RMS(e) 1.423203 and absolute mean(e) 0.151167 per input.
  `tools/depth_gate.py` reads a record with `rows_per_input` and holds `--rows` of any of its inputs against that input's canonical arm; `reference-consumer` derives the committed limits again from the arms and holds the per-input reading on a tiny record.
  llmx 0.3.0+g5ebb8a876e34, built from PR 1737's change before it landed, on ROCm over two MI50s at tensor width 2 passes all 16 inputs on the default path, matrix paths `f32` and `block-int16` on both devices: at most 9 misses (`hubble`), RMS(e) 0.7400 and absolute mean(e) 0.0872 (`retina`) against 18, 1.423203 and 0.151167 (docs/PRECISION.md, Qwen4-35B-A3B image F16 budget, Scores).
  The same build at `--dtype f32` with F32 caches keeps every top-1 of file-exact HF on 13 inputs with NLL errors of at most 3.2e-4, and leaves it on `text`, `coffee` and `table` (7, 1 and 0 top-1, RMS(e) 0.488, 0.182 and 0.024), with no indexer cut in the HF arms; the three are F32 router near-ties, and with llmx's picks followed there every top-1 holds with NLL errors of at most 6.4e-4 (issue 1815).
  The scores were taken at that build before this branch moved onto main f2a961323; this branch changes no runtime code.
- **Left:** nothing.
- **Gotchas:** the rounded arm's spread differs tenfold between inputs (RMS 0.06 on `slide`, 0.71 on `hubble`), so one set of limits is loose for the inputs that move least; the record keeps each input's values.
  The HF arms take 8 to 70 minutes each at 4 threads, depending on the host's load, and read the model from its pool path without a copy.

### The Qwen4-MoE file reference follows llmx's router picks at ties (2026-12-19, branch fix/qwen4-ref-route-ties on main f2a961323, issue 1815)

- **Goal:** the Qwen4-35B-A3B image arms' F32 mismatch with file-exact HF on `text` and `coffee` is explained and the reference made able to judge such inputs (issue 1815).
- **Done:** the mismatch is a router near-tie, not an llmx error.
  On `text`, everything up to layer 0's router matches HF within 1.1e-5 relative, and there, at image row 42, HF's 8th and 9th experts are 1 F32 ulp apart in router logit, 8 ulps of HF's k-th softmax score, and llmx's CPU and ROCm F32 paths alike take the other one; the row is 4.6% off at layer 1 and the difference reaches every later row.
  `coffee` and `table` differ the same way, at near-ties of 21 to 532 ulps of HF's k-th score from row 135 and row 136 on.
  `tools/qwen4exp_file_reference.py` now owns `RouteFollower` and `read_routes`, which the MiniMax and Inkling2 references import from it, and `--routes FILE` takes llmx's pick of a Qwen4-MoE router where HF's own scores cannot order the experts (docs/ASSETS.md, File-exact Qwen4Exp HF companion).
  Its margin, 26240 ulps, is twice the largest deviation of llmx's CPU F32 router scores from HF's over the `slide` and `chelsea` image prompts, 13120 ulps on `slide` and 9476 on `chelsea`, neither with a differing pick, measured before any followed run and frozen.
  With llmx's CPU F32 routes followed, HF takes 1 pick on `text`, 3 on `coffee` and 1 on `table`, none beyond the margin, and llmx f32 (ROCm, two MI50s at tensor width 2, and the CPU) keeps every top-1 on all three, 121, 112 and 120 rows, against 7 and 1 misses before; the largest NLL errors are 7.7e-5 on `text`, 5.0e-4 (ROCm) and 6.4e-4 (CPU) on `coffee` and 5.3e-5 on `table`, against 2.06, 1.15 and 0.23 before, the other 13 image inputs reaching 3.2e-4.
- **Left:** nothing.
- **Gates:** in the HF reference image, `tests/reference_qwen4exp_file.py`'s two new cases fail at the test commit, which lacks `RouteFollower` and the routes argument, and pass at the fix, with its other cases and `tests/reference_minimax_file.py`'s `Rows`; `PinnedHFAdapters` needs the Qwen4Exp environment, which that image does not have.
  Tools and docs only, no runtime code; `docs` and `dead-code` run with the landing.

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

### Kernel plan: follow-ups

- **Goal:** every backend chooses each faster kernel by a row of the kernel plan, with the generic path as its twin (`docs/src/backends-kernel_plan.md`).
- **Done:** F1 to F12 landed; their blocks are the records headed Kernel plan in [STATUS-2026-12](STATUS-2026-12.md), F10 step 4 was decided as no row (issue 1343), and F11 is the plan's description in that page.
- **Left:** issue 1519, `llmx_hc_entry_row` takes a row (since PR 1681 its check reads the shape line); issues 1184 and 1745, a fusion or a fold set by what ran before (PR 1746 for 1184); on the R9700 issues 1421, an exact matrix attention tile, and 1631, the paired tile's spill; issue 1423, `rows_staged:3` to `rows_staged:5` without a model caller; issue 1494, the attention tile's row counts in `shapes.glsl`; issue 1329, the gfx942 spill.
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
