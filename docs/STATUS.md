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

### Exact Vulkan tiled prompt attention on R9700 and MI50 (2026-12-16, branch perf/vk-exact-attn-tile, PR 1551, rebased 2026-12-18 onto fix/r9700-exact-attention, PR 1744, issue 1421)

- **Goal:** bring the exact split prompt tile (`Tier::bits`) on the R9700 close to the matrix tile's speed, so PR 1744 can make it the R9700 default, without changing MI50 or Radeon VII bits or speed.
- **Done:** layer backends, owner `wide_attention` in `vulkan_attention.hpp` and the attention tile shader.
  `shaders/attention_tile_lanes.comp` and `attention_tile_lanes_rows.glsl` hold PR 1551's tile, which a profile setting `attention_tile_lanes` (the R9700) takes in place of `attention_tile.comp`'s modules (`lanes_module`, `lanes_tile`, `kernel_module`) and which the packed build always is; `attention_tile.comp` and its rows are main's bytes, and a profile without the flag gets main's specialization constants, so the MI50 and Radeon VII run main's SPIR-V.
  The lanes tile has subgroup reductions (`subgroupShuffleXor`, `subgroupQuadBroadcast`) in place of `shared float ps` and its barrier, `vec4` Q and O, `(KV head, part)`-outer workgroup order, a rolled `xquant_word` epilogue, and rows a lane as specialization constant 9 (2 at 256 lanes, or 4 at 128 where `attention_tile_per_thread` is 4) in place of 1407's `PAIR`.
  `attention_tile_kv16_packed` (`LLMX_PACKED_LDS`, 8 KiB `uvec2` staging) is the paired build of its own plan row, `attention_tile:5`, live under the need `kPackedTile` where `packed_tile_staging` holds, `attention_tile_packed_lds` under `exact_forms`, while `attention_tile:4` needs `kUnpackedTile`, so the plan twin holds each row to the builds it launches on every profile and `--kernels generic` never stages packed; PR 1551 as written also staged unpaired calls packed, under the generic path too.
  Explicit `fma()` only under specialization constant 18 `FMA_FORMS`, set from `exact_forms` (the R9700 alone); PR 1551 as written made every device's phase one one fma chain, which changed MI50 bits.
  The R9700 profile takes 4 rows a lane, packed staging and `attention_tile_part` 4096.
  `vulkan-lifetime`'s `tile_split_cap_checks` runs over f32 and f16 K and V, drops the tile's pipelines for each rows-a-lane setting and checks which build ran; PR 1551's version read an f32 cache, so its packed arm never launched, and its cached pipeline kept the first rows-a-lane setting; where the profile has no exact forms it also runs both tile modules, which must give the same bytes.
  The dead-code `shader` check takes a module tabled outside `kKernels` (`lanes_module`) as embedded.
- **Measured (2026-12-18, at c6e374444 and e6d15ee85, main 273be7ac9):** the logits of Qwen3-0.6B and Qwen3-8B Q8_0 by default, under `--kernels generic` and with f32 cache sides equal main's byte for byte on one MI50 and on the Radeon VII, and `vulkan-lifetime --queue` and `backend-vulkan` pass on both; on one MI50, pp512 over 3 rotated rounds, Qwen3-0.6B reads 8980.9 and 1463.9 tok/s at depth 0 and 16384 against main's 8985.8 and 1465.9 and a layout control's 8966.9 and 1464.5, and Qwen3-8B 857.4 and 373.0 against 857.4 and 373.1 and 856.7 and 373.1, level within the control.
- **Measured on the R9700 (2026-12-18, AMD Vulkan driver, `bench -p 512 -n 16 --repeats 3`, `--device vulkan:1`, means of 2 rotated rounds):** pp512 tok/s against the base 4a7708dd8, whose default takes the matrix tile, and PR 1744 alone, the exact split tile before this change.
  Qwen3-0.6B Q8_0 at depth 0 25252 against 27721 and 24049, at depth 16384 3872 against 6836 and 1846; Qwen3-8B Q8_0 at depth 0 3603 against 3673 and 3469, at depth 16384 1249 against 1802 and 593.
  So the exact default reads 2.10 and 2.11 times PR 1744's at depth 16384 and 1.04 to 1.05 times at depth 0, and stays 1.9 to 43.4% below the matrix tile; `--numerics relaxed` reads 27557, 6825, 3662 and 1802, level with the base, a layout control of the base 27547, 6814, 3662 and 1794, and decode is level in every arm.
- **R9700 checks (2026-12-18):** `backend-vulkan --device 1` and `vulkan-lifetime --tile-split 1` pass, with `attention_tile:1` to `:3` and `:5` live and `:4` not; in the driver's code the default row's build `attention_tile_kv16_packed_paired` has no scratch and reaches v222, while `attention_tile_paired`, `attention_tile_k16_paired` and `attention_tile_v16_paired`, the paired builds over an f32 side, each keep 13 scratch stores and 13 loads (issue 1631).
- **Left:** the scratch of the three paired builds over an f32 side on the R9700 (issue 1631); the R9700 HF and long-context checks PR 1744 needs; this branch sits on the landing stack of PR 1481 and lands after it.
- **Gotchas:** the figures in `docs/DEVICE-TUNING.md` and `docs/VULKAN.md` for this tile are PR 1551's at f1b822c4d, measured before the rebase.
  At 4737c6168 the packed builds shared `attention_tile:4` with the unpacked ones, so backend-vulkan's plan twin failed on the MI50, where the row never launched them; the lifetime test runs its device checks only with `--queue`.
  On the Radeon VII's Windows AMD driver, without exact forms, the packed build gave 14693 outputs of the lifetime tile check up to 1.9e-6 apart from the unpacked build in both tile modules, while the lanes module gave main's bytes in every unpacked arm over f32 and f16; on one MI50 under RADV d's packed and unpacked builds gave the same bytes; hence `packed_tile_staging` requires exact forms.
  On one MI50 the restructured tile without fma (the MI50's form) read 1336.7 against main's 1451.6 tok/s at Qwen3-0.6B pp512 depth 16384 (-7.9%, one round), hence the lanes split.

### The wide hyper-connection mix in three launches (2026-12-18, branch perf/hc-wide-three on main 93a4a11c5, issue 1250)

- **Goal:** cut the cost of Qwen4's hyper-connection mix at the verify passes of MTP drafting (issue 1250), with the chain's bits.
- **Done:** `llmx_hc_wide_injg` goes and the first blocks of `llmx_hc_wide_down` compute the inject gates, so the wide build (`hyper_mix:0`, 16 to 128 columns) is three launches; `llmx_hc_wide_down` has a build for a width of 2048 and `llmx_hc_wide_up_mix` one for a low rank of 256 beside the generic ones, with the same order of sums.
  The ROCm row table, the kernel list, the twin check's launch count and the docs follow; measured results are in docs/DEVICE-TUNING.md (The wide hyper-connection mix in three launches).
- **Gates:** compiled code on 13 targets (ROCm 7.2.1) against main: every f32, set and tile256 kernel byte-identical, in int16 and int16dot only the three wide kernels change; on gfx906 `llmx_hc_wide_down` 85 -> 99 VGPRs and `llmx_hc_wide_up_mix` 59 -> 61, both at 2 waves a SIMD as before, no scratch or spill on any target; rocm-isa, rocm-isa-loops, docs and dead-code pass.
  Qwen4-35B-A3B Q8_0 at int8 and tensor width 2 on two MI50s, bench P512 G32 with the MTP drafter at draft-max 23, three rotated rounds against main and a layout control, greedy ids equal in all 9 runs: verify of 16, 20 and 24 rows 25.14, 30.75 and 34.83 ms against main's 26.92, 32.86 and 36.93 (-6.6, -6.4 and -5.7%) and the control's -5.5, -4.6 and -4.4%; 2 to 15 rows, pp512 and tg32 inside the control's own move.
  On two MI50s the all-target build's backend-rocm and gpu-core pass, the plan twin `hyper_mix:0` launching `llmx_hc_wide_prep`, `llmx_hc_wide_down` and `llmx_hc_wide_up_mix` with the chain's bits at 16 to 129 rows; the profile of the timing runs shows the three launches at 16 or more verify rows and no `llmx_hc_wide_injg`.
  Left for the landing: the suite on a device, timing against main at the stacked head and the hosted run.
- **Left:** the mix's growth of about 0.34 ms a row from 4 to 12 rows, in `llmx_hc_mix_q8c`, which this does not touch (issue 1250 stays open for it).
- **Gotchas:** at serving with 8 requests verify passes rarely reach 16 rows, and starting the wide build at 8 rows lost 1.9 to 2.4% there (measured on b3c314c04), so its start stays at 16.

### Two steps of down loads in `llmx_hc_mix_q8c` (2026-12-18, branch perf/hc-q8c-down-batch on main 93a4a11c5, issue 1250 part 2)

- **Goal:** cut the per-column cost of `llmx_hc_mix_q8c`, about 4.4 us a column on an MI50, which MTP verify and parallel requests pay in every layer, with the same bits.
- **Done:** layer backends, owner `GpuBackend::hyper_mix` and its kernel `hc_mix_q8c` (`src/backends/gpu/kernels/int16.gpu`), no second path: a down wave issues two steps' loads of a column pair before their products, the twin of the low values and the up reductions run level by level, and `__launch_bounds__(kThreads, 3)` keeps 3 blocks a compute unit (`docs/DEVICE-TUNING.md`, Two steps of down loads in `llmx_hc_mix_q8c` on MI50s).
  `rocm-isa`'s size row of `llmx_hc_mix_q8c` takes the new counts.
- **Gates:** compiled code of every module on 13 targets against main: only `llmx_hc_mix_q8c` changes, 5194 to 5488 instructions on gfx906 int16 (5196 to 5490 int16dot), VGPRs 79 to 84 on gfx906, 79 to 83 on gfx908 and 77 to 107 on gfx90a, gfx942 and gfx950, no scratch and no vector spill, scalar spills unchanged at 15 (14 on gfx942 and gfx950); `rocm-isa` passes.
  On one MI50 at Qwen4-35B-A3B's shape every output's bytes equal the base's at 2 to 15 columns, and a launch takes 26.56, 31.84, 46.24, 59.20 and 73.60 us at p50 at 2, 4, 8, 12 and 15 columns against 26.72, 34.24, 51.20, 67.36 and 84.64.
  CTest backend-rocm passes on two MI50s, `twins` (`hyper_mix_bits` at 2 to 15 columns, with the twin's bits) and the whole test.
  Greedy text of Qwen4-35B-A3B Q8_0 at int8 over two MI50s at tensor width 2 equals main's in 8 cells, two prompts plain and with MTP draft-max 3, 7 and 14.
  A bench of that model in 3 rounds rotated over main, a layout control (main with an unused copy of `llmx_hc_wide_injg`) and this change: an MTP verify after 512 tokens of 4, 8, 12 and 15 rows takes 10.58, 15.18, 20.25 and 23.86 ms against main's 10.76, 15.62, 20.84 and 24.76 (-1.7 to -3.6%, the control -0.6 to +2.1%), and of 8 rows after 16384 tokens 16.85 against 17.51 (-3.8%); plain decode reads 154.1 against 153.6 tok/s after 512 tokens and 153.6 against 153.5 after 16384.
  Verify of 2 rows after 16384 tokens read +4.2% in that run, the control +3.8%, under host IO load; 4 more rounds of the 16384-token cell at MTP draft-max 3 give 9.47, 10.81 and 11.17 ms for 2, 3 and 4 rows against main's 9.50, 10.91 and 11.47 (-0.3, -1.0 and -2.6%), plain decode 152.2 against 152.3 tok/s, and MTP decode 193.5 against 195.7 tok/s at the median, its rounds 177 to 197 against 192 to 197.
  docs and dead-code pass on the rig.
- **Left:** the remaining 3.6 us a column is not yet placed (issue 1250).
- **Gotchas:** four steps at once need 106 VGPRs, leave 2 blocks a compute unit and lose from 8 columns as the grid shrinks; an LDS-staged pair needs 92 VGPRs at its smallest and spills under the 84 cap.

### The cached expert step's frame in ExpertRing (2026-12-18, branch refactor/expert-step-frame on main 93a4a11c5, issue 1355 step 2)

- **Goal:** the cached expert step's glue that the GPU core and Vulkan each wrote (the first refusal, the stack checks, the products, the run, the combine and the shared expert) has one owner, `ExpertRing`, the backends keeping their launches and routing (structure review VULKAN-2).
- **Done:** `ExpertRing::check_step`, `stacks` and `finish` (backends/expert_ring.hpp) and `kChunk`; `cached_step` of the GPU core and of Vulkan call them in the order each recorded before, so every recorded launch is the same.
- **Left:** nothing before landing. Step 3 of the issue (one `check_*` an op) rides with the Vulkan and CPU plans' next change of each family.
- **Gotchas:** the Vulkan stack check used `bytes_from(CSlice(dst, 0))`, which throws on a stack without storage; `stacks` reads `dst->size()` as the core did, and no caller makes a stack without storage.
- **Gates:** GPU host code, at code head 9bd0941d7 on main 93a4a11c5; main, this branch and a layout control (main with a never-taken branch in both `cached_step`) built alike from exported trees on Linux.
  ROCm gfx906 build of every target, CTest 116/116 on an MI50 (`backend-rocm` and its modes ran); Vulkan build of every target, CTest 129/129 on an MI50; the suite on `rocm:0` 56 PASS, 1 SKIP (baseline: fixture absent), its `moe` expert cache checks included.
  Byte identity against main on Qwen3.6-35B-A3B Q4_K_M with `--cpu-moe --expert-cache 4gb`, generate after 602- and 2385-token prompts, `-n 64`: equal on `rocm:0` and `vulkan:0` on an MI50, the cache pulling 10388 to 20456 experts a run.
  Radeon VII (Windows, Vulkan): builds of main and the branch, the suite's `moe` component passes on both with its expert cache lines, greedy ids equal to main on Qwen3.5-0.8B and Qwen3-0.6B; CTest 129/130 under `-j 4`, `vulkan-lifetime` failing on its hold latency, which passes 3 of 3 alone on the branch and 3 of 3 on main.
  Timing on one MI50 with a timing lane, the same generate after 2385 tokens with `-n 128`, a warm run and 3 rounds of main, branch, control in mirrored order, medians of 6: ROCm prompt 482.6 / 498.1 / 526.5 tok/s and decode 13.52 / 14.46 / 14.47 (branch +3.2% and +7.0%, control +9.1% and +7.0%); Vulkan prompt 414.8 / 412.0 / 387.3 and decode 13.00 / 13.44 / 12.27 (branch -0.7% and +3.4%, control -6.6% and -5.6%); the step reads its experts from host memory, whose spread puts every arm within the control's band.

### A fit with the host alone takes its first reading (2026-12-17, branch fix/cpu-settle on main 273be7ac9, issue 1617)

- **Goal:** a placement whose backends are the CPU alone and whose host room falls short of the whole request takes its first reading, where it reread the free memory for at least 5 s and up to 30 s on a busy host.
- **Done:** `settle` (`model/place.hpp`) waits only where a device reports its free memory (`reports_device_memory`, which `level_first` also asks); host memory comes back at once. load-progress expects a CPU-only fit of 2^34 KV tokens, more than host memory holds, to fall short in under 2 s; on main it fails after 6.6 s.
- **Left:** CTest and the CPU suite; Qwen3-0.6B byte identity against main on the CPU.
- **Gotchas:** test backends that play a device (`CopyingBackend`) say they are not the CPU and still wait, so the test uses a real CPU backend; `--cpu-moe` on the CPU alone is refused before the fit, and the wait rereads only what the backends report as free, not the host room.

### Arguments as UTF-8 and the block floor, one owner each (2026-12-18, branch refactor/utf8-args-block-floor on main 93a4a11c5, issue 1360)

- **Goal:** issue 1360's SUPPORT-9 and UPPER-4: the Windows argument conversion and the rounding of a token count to whole cache blocks each have one owner.
- **Done:** `core::Utf8Args` (`src/core/args.hpp`) replaces the CLI's `utf8_argv` and the `wmain` shims of `tools/model_logits.cpp` and `tools/route_probe.cpp`, and every tool's `main` constructs one, so the tools read non-ASCII arguments on Windows as the CLI does; the `wmain` line leaves `tests/data/known_findings.txt`.
  `Model::block_floor(tokens)` rounds down to whole blocks of `kv_block_tokens()` for the chat command's kept state, the server's host cache default and turn line, and the cache's donor trim, checkpoint and message boundary, which each wrote the division themselves.
- **Left:** nothing before landing.
- **Gotchas:** none.
- **Gates:** CLI, server and tool host code, Windows-specific in part, at code head 75d3e6e55 on main 93a4a11c5.
  Windows (MSVC Release, every target): build passes, CTest 101/101, suite 57 PASS.
  Linux (CPU build of every target): CTest 100/100, suite 56 PASS and 1 SKIP with `--require-tools --no-perf-floor`.
  Byte identity against main on the CPU: Qwen3-0.6B Q8_0 generate after a 591-token prompt and a short one, its logits, and the two-turn Qwen3.5-0.8B Q4_K_M chat are equal.
  On an MI50 through Vulkan the suite's `server` component passes; `docs` and `dead-code` pass on a fresh repository at the head.

### The R9700's default prompt attention takes the exact split tile (2026-12-18, branch fix/r9700-exact-attention on kplan/vulkan-prec, issues 1421 and 1631)

- **Goal:** by default and under `--kernels generic` an R9700 under Vulkan gives the split tile's bits for 128-wide prompt attention over f16 K and V, and the matrix tile `attention_tile_mma`, whose sums are of another order, runs under `--numerics relaxed` alone (issue 1421); the paired tile it then runs by default stops spilling on the R9700 (issue 1631).
- **Done:** layer backends, owner the Vulkan plan table `kAttentionRows` in `vulkan_backend.cpp` and `wide_attention` in `vulkan_attention.hpp`.
  `attention_tile:0` is the matrix build, a `Tier::order` row with the pick `coop_attention`, the need `kMatrixAttention` (a device with the matrix product whose profile sets `attention_matrix`) and `Budget::by_hand` (the R9700 measurement in `docs/PRECISION.md`), taking a 128-wide f16/f16 call without `kInt8` at any size; the paired rows move to `attention_tile:1` to `:4`, and `kNoMatrixAttention` goes, so `:4` pairs f16/f16 prompts on the R9700 too.
  `wide_attention` asks the table once with the call's sides, `kFills` and `kInt8`, so no default or generic path on any device takes the matrix tile (read); `backend-vulkan`'s `check_matrix_attention` holds it.
- **Measured on the R9700 (2026-12-18):** `backend-vulkan --device 1` fails at the test commit on the plan's paired rows and passes with PR 1551 on top, whose block holds the timing and the compiled-code reading.
- **Left:** the R9700 HF and long-context checks of the exact default; the branch lands with PR 1551 after PR 1481.
- **Gotchas:** a matrix tile with the split tile's bits is not possible on gfx1201 (no F32 matrix input, the hardware's own sum order; issue 1421), so the exact default is the split tile.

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
- **Left:** in order, each with its gate (`docs/ADDING-AN-ARCHITECTURE.md`, The order of the work):
  1. The real file: llmx's CPU F32 path against the layered reference on the MXFP4 file is done (step 6 above); left are a second opinion from another runtime and the MTP drafter's acceptance on the file.
  2. Devices, ROCm first and then Vulkan: the new ops, device identity against the CPU and speed, and the drafter's start at position 1 in the device `indexer_scores` and `sparse_attention`; the device skip in `tests/data/expected_skips.txt` goes with it.
  3. The template's tool calls (`[TOOL_CALLS]name[ARGS]{...}`, tool format `none` today) and its reasoning (`[THINK]...[/THINK]`) read back from a reply, with the server's reasoning split; and the BOS: the file sets `tokenizer.ggml.add_bos_token`, which llmx does not read, so a raw prompt starts without `<s>` while the template writes it.
  The Pixtral vision tower and the converter from the consolidated checkpoint belong to another stream now.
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
