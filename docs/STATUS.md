# llmx - Development Status

This page holds the status table, the active feature blocks and the working rules.
The records, each change's block as it landed or was measured and each landing stack's record, are in a file a month: [2026-09](STATUS-2026-09.md), [2026-10](STATUS-2026-10.md), [2026-11](STATUS-2026-11.md), [2026-12](STATUS-2026-12.md).

## Status table

| Feature                                  | Status   |
|------------------------------------------|----------|
| Inputs past binary16's range at int8 (issue 2768) | Done: the half tiles form such a row's sums again from its F32 inputs, behind a loop that is no longer than without it on any ROCm or CUDA target ([DEVICE-TUNING](DEVICE-TUNING.md)), and `half_range` passes on an MI50. Measured there on ordinary int8 prompts, F16 weights are level with main and F8_E4M3 weights 0.3 to 0.6% slower, at three places of the kernels; the one launch behind a repair is 8 to 10% slower, as any launch after a long wait of the host is on main. Left: `half_range` and a timing on an NVIDIA card, where neither has run. It is held by `half_range` in backend-rocm and backend-cuda, by hand on an MI50 and an NVIDIA card, since no hosted runner has either. Vulkan's F8_E4M3 tile at int8 still rounds its inputs to binary16. |
| A prompt chunk that fails takes no other request with it (issue 2955) | Done: a pass that fails as it is formed has the round planned again (`form_round`), and `server-passes-cpu`'s `failed_chunk` holds it on one device and on a split, on hosted runners. |
| A pass reads the bytes a copy engine landed | Done: cached steps land experts with it; backend-rocm's `landed_reads` holds it, by hand on an MI50, since no hosted runner has the card. |
| Kernel placement in the ROCm modules (issue 2439) | Done, no remedy built: a control gives main's host code a change's modules (`graft`, `tools/rocm_module_layout.py`; [DEVICE-TUNING](DEVICE-TUNING.md), Telling a small model's loss from its kernels' places); the change that adds kernels for streamed experts has no host cost by it; neither other kernels' code nor the launched descriptors' place and the module's size, alone or together, makes a page slower; the cause is open. `compare` tells a distance to constants from another instruction on every target the ROCm build has (issue 2566) |
| Split checks whose second stage held no layers (issue 2546) | Done: tensor-split gives its two groups of two an equal share of the layers each, and it and `split` fail when a stage holds none (`common.check_stages`); the dense, qwen3moe, qwen35, qwen35moe and qwen4exp fixtures pass with layers on both groups, so no fault of llmx was behind it |
| Kernel plan, F1 to F12 (`docs/src/backends-kernel_plan.md`) | Done; the plan's follow-up issues are open (Kernel plan: follow-ups, below) |
| A merged GGUF that says `split.count` 0 (issue 3130) | Done: `detail::split_info` reads it as a set of one, so the file loads whole, and `info` and a file `llmx-drafter-pack` writes from it hold no split keys; CTest `gguf-shards` holds it, and the suite's `reference-generator` holds the same reading in `tools/qwen4exp_file_reference.py`. |
| Free host memory on macOS (issue 2372) | Done: `core::system_memory_available()` reads the page counts, so a cache and the experts' tier are fitted there as on Linux; CTest `host-memory` and the suite's `cli` hold it in the hosted macOS job. |
| `dead_code.py --linked` names the file that defines a `constexpr` function (issue 1399) | Done: `source_of` takes a definition, not a call in an initializer list, so the two listed Vulkan build id findings go; the suite's `dead-code` self-test holds it. |
| Questions beside slow replies (issues 2255 and 2699) | Done: `service_layout` gives a waiting question its slice in every round the replies' gap allows, and a price already ruled out is not learned; `server-passes`, `server-passes-cpu` and `server-resume` hold it |
| Chats past `--disk-cache-max-age` in host memory (issue 2671) | Done: they are not written again, rank as ones whose going loses nothing, and no request waits for them; `server-resume` holds it |
| Vulkan buffers dropped while the host is out of memory (PR 2578) | Done: a dropped buffer has its place among the held ones from the start; `vulkan-lifetime` holds it on Mesa's software device in the hosted Vulkan job |
| Starts of `--cpu-moe --expert-cache` that end with "size overflows" (issue 2878) | Repaired: `AllocationUnits::probe` holds the small unit to the large one, and a size refusal names its operands; `placement` holds it on hosted runners, and 8 of 8 starts of DeepSeek-V4.1-Flash on four MI50s pass placement, where main failed 3 of 4 |
| Allocation units read on Vulkan differ from start to start (issue 2904) | Repaired: `probe_units` reads the process's own `heapUsage` in place of free memory, which page tables and late frees move; `vulkan-buffer` holds it on a fake driver, `vulkan-lifetime` on a device, which no hosted runner has. Measured on MI50s under RADV: the device check fails 24 of 24 lines before the change and passes 24 of 24 after it, and 16 starts of Qwen3-0.6B Q8_0, 8 before and 8 after, give the same greedy ids. With both units forced, one card serves Qwen3.8-27B Q8_0 with 3072 KV tokens at 2 MiB, the top of what starts read before, and 19840 at 4 KiB, what they read now; DeepSeek-V4.1-Flash MXFP4 on four cards holds 5643 and 5740 of 15360 experts, and 5740 in both starts that read the unit themselves. Not measured: AMD's Windows driver and NVIDIA's |
| Vulkan device tests on Windows and over three cards (issues 2845, 2846, 2847, 2859, 2875) | Done, tests only: `vulkan-quantization`, `vulkan-sum` and `vulkan-lifetime --queue` pass twice on two R9700s under Windows (2026-12-25), and `vulkan-lifetime --queue` passes over two, three and four MI50s, where its check of a failed second exchange takes three cards; both run by hand, since no hosted job has a device |
| A refused Vulkan tagged route says why (issue 1186) | Done: one note names the device and each capability it lacks, on the dma-buf route too; `vulkan-sum` holds it, passed by hand on two MI50s, since no hosted runner has a device. |
| A start whose warm-up meets a late tensor group sum (issue 2351) | Done: `llmx serve --tensor-width` runs the warm-up again on a group joined anew, and after a second give-up on the slow path. `server-passes-cpu`, `gpu-core`, `backend-rocm` and `backend-vulkan` plant it; greedy text of Qwen3-0.6B Q8_0 equals main's on the CPU, one MI50 and two at width 2. Landed with land-20261225 |
| Host copies of a history whose hand-over a stage refuses (issue 2240) | Done: a part never begun leaves the copy's count, and a refused hand-over pauses the growth of kept copies for 30 s. `arch-qwen35` and `server-resume` plant both; `server-passes-cpu` under ThreadSanitizer reports nothing, and the greedy text equals main's as above. Landed with land-20261225 |
| A tensor group's sum that gives up while requests are served (issue 2440) | Step 1 done: the active requests end with an error in place of wrong text, and no history holds rows of the sum; steps 2 to 4 are open (block below) |
| CLI/server load path (issue 1347) | Done: steps 1 to 3 landed with land-20261217b (blocks in [STATUS-2026-12](STATUS-2026-12.md)) |
| CLI names no concrete backend (issue 1354) | Done: landed with land-20261217b (block in [STATUS-2026-12](STATUS-2026-12.md)) |
| The experts' tier leaves a server's host budget once (issue 2197) | Done: the tier's room adds back what evicted prefixes and lookup rows have taken of `--host-cache-bytes`; `kv-cache` and `weight-rows` check it. No speed measured |
| A chat pushed off a device keeps its last use (issue 2820) | Done: `Cache::write_back` gives a host copy and its file the later of their own and the donor's last use, so `--disk-cache-max-age` runs on; `server-resume-cache` holds the copy (`disk_age_copy`) and the file, with the copy made as the donor leaves and with the copy there already (`disk_age_files`), on CPU backends |
| Memory freed on cards that map each other's memory (issue 2253) | Done: a reading of free memory and a refused allocation wait until the driver counts what was just freed (`Graves::counted`); `gpu-core` holds it on the fake device, and backend-rocm's `q4k_repack_in_place` and `small_drops_counted` read it on two MI50s by hand, since no hosted runner has the cards. On f6dfe6c96, backend-rocm passes whole on two MI50s and `gpu-core`, `rocm-isa`, `docs` and `dead-code` on the build machine, and the gfx906 kernel modules are the base's bytes. Qwen3.5-9B Q4_K_M at int8 on two MI50s at tensor width 2, before the rebase, median tok/s against e7f868eaa: prompt of 17858 tokens 2281.7 -> 2279.2, reply 145.4 -> 145.3, ids equal ([DEVICE-TUNING](DEVICE-TUNING.md)). A reading waits only once a group has mapped its members' memory: on an R9700 under Windows, where nothing is mapped and small drops give no pages back, every reading of `small_drops_count` had waited the whole 100 ms, and at e97a098d5 `gpu-core` and two runs of `backend-rocm` pass there. |
| A DeepSeek-V4.1 drafter shares the experts' rows with the mixer's as the trunk does (issue 2435) | Done; `arch-deepseek4` holds the drafted plan's arena and its window ids, record in [STATUS-2026-12](STATUS-2026-12.md) |
| Narrower mixer parts of a held pass where experts are read from their file (PR 2541) | Not landed: on DeepSeek-V4.1-Flash-1214 at int8 over four MI50s, one user, the summed prompt takes 208.4 -> 205.3 s in one order and 196.7 -> 202.6 s in the other, and the reply after 1858 tokens is 0.5% and 1.5% slower; figures and what a new try needs in [DEVICE-TUNING](DEVICE-TUNING.md), The width of a held pass's mixer parts. |
| A pass formed beside a held pass on a model with lookup tables (issue 2313) | Done, landed with land-20261223q: the ids a pass starts reading name no arena rows; `arch-deepseek4 --held-room` holds it under ThreadSanitizer |
| Short Q8_0 prompts on CUDA compute every output (issue 1996) | Done: record in [STATUS-2026-12](STATUS-2026-12.md); `gpu-core` holds the workgroup count on hosted runners, and `backend-cuda` is run by hand on a rented card, since no hosted runner has one |
| Two replies under a partial expert cache over two devices (issue 2317, branch fix/reply-forms-beside-pass) | In review: a stage leaves the scheduler's thread where a request waits to form its pass, so the two passes run beside each other. On two emulated cards with 10 ms a feed-forward step, main against the change, one reply generates 12.3 and 12.3 tok/s, two 12.6 and 24.2 in all, four 25.1 and 48.0; `arch-deepseek4`'s `replies_beside` holds it. No figure on a card yet: 1, 2 and 4 replies of Qwen3.6-35B-A3B Q8_0 on two MI50s and of DeepSeek-V4.1 on four are prepared |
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
| Host copies on Windows with ROCm (`launch_copy`) | Done; kernels make every copy the backend holds there, so a chat back from host memory answers as before |
| Written files never replace the files they are made from (`format::OutputFile`) | Done; `quantize`, `dequantize`, `route-profile` and `llmx-drafter-pack` refuse such an output by file identity |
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
| Mistral 5 Nano (`nemochonk`) | In progress: the trunk and its MTP drafter run on the CPU, held to the tiny goldens and, on the CPU at F32, to the file reference on the Nano MXFP4 file ([NEMOCHONK](NEMOCHONK.md)); the drafter on the real file and devices next (block "Mistral 5 Nano" above); on tensor groups and staged groups too ([TENSOR-SPLIT](TENSOR-SPLIT.md)), held at 16,384 tokens on ROCm to the file reference on a raw and a chat input ([PRECISION](PRECISION.md), Mistral 5 Nano 16k depth scores) |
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
| A default KV budget is cut where a card refuses an allocation of the load (issue 2406) | In Progress: the load's part; scoring's logits rows come with PR 2493, and two device buffers the first pass makes on two R9700s are not yet priced |
| Grid barriers end at a deadline instead of hanging | Gated, lands by fast-forward (block "Grid barriers end at a deadline" in [STATUS-2026-12](STATUS-2026-12.md)) |
| `moe`'s five-frame check holds in every order of a step's reads (issue 2345) | Done, tests only: main's check failed in 10 of 50 runs on an MI50, as it asked that the forecast's reads came before the step's own. The repaired one passed 100 of 100 there under ROCm, half of them beside 8 busy processes and over the programs of main and of PR 2292. The whole component passed 3 of 3 under ROCm and 3 of 3 under Vulkan with PR 2292's programs, and once on the CPU with a build of this change; `expert-tier`, whose new case forces the three orders, `docs` and `dead-code` pass. The change lands by fast-forward |
| The server tests' harness refuses a failed request and an empty comparison (issue 2488) | Done, tests only: `collect` returned a failed request's tokens without a look at its end and `same` took two replies without a token as equal, so a prompt that failed in both arms passed; `server-passes-cpu` plants both |
| Vulkan with several llmx processes on one card at once (issue 2832) | Open, on main: wrong logits on the small NVFP4 test models, in 7 of 291 runs; one process alone is right; the first embedding's token ids can be overwritten before the card reads them (cause found by reading, matched on one saved run), and the repair is a change of its own (record of land-20261227 in [STATUS-2026-12](STATUS-2026-12.md)) |
| `vulkan-lifetime`, `vulkan-quantization` and `vulkan-sum` on two cards and under Windows (issues 2834 to 2837) | Open, on main: read as faults of the tests; their repair passes on two MI50s and has not run on the R9700s (same record) |
| `server-resume`'s request that cannot grow beside a prompt still read waits for each pass's price | Done, tests only: a chunk formed before the service record's thread had put a price in owed the replies nothing, so on a busy machine the prompt was read before the reply ran short ("0 passes sat out", red in two of the builds of 26 December). With that thread held back 0.2, 1 and 3 ms a measurement main's case failed in 3, 10 and 10 of 10 runs and the repaired one in none of 30, and two planted faults of the rule fail it in 5 of 5 runs each. The server's own first chunks without a price are issue 2987. |
| `vulkan-scratch` and `backend-rocm-scratch` read the memory after every pass (issue 2947) | Done, tests only: growth past half of the one-row control fails, a second fitted run decides, and a failure names its reason |
| A struct's field left out of an initializer (issue 2244) | Done: it fails the GCC and Clang builds, `-Werror=missing-field-initializers`, which the hosted Linux and macOS jobs hold; MSVC has no such warning |
| A group sum that gave up is told by one word (issue 2483) | Done: the collective's status word; `backend-rocm` passes on two MI50s |
| The server's request in a file of its own (issue 1359) | Done: `src/server/request.hpp`, the last split of the issue ([page](src/server.md)) |
| A command's first lookup rows read beside the weights (PR 2538) | Done: `load_model`'s `history` names the prompt; `weight-rows` and `llmx-qwen4exp-model-test` hold it |
| A waiting prompt without a price (issue 2933) | Done: its rows count at the dearest price of those waiting; `server-passes` holds it |
| `backend-rocm`'s expert tier case fits a small temporary folder (issue 2857) | Done, tests only: it wrote three files of 1.6 GB in all without a look at the write, and in a folder of 1 GiB its step ended as "experts unread"; the files now end behind the experts whose bytes are set, 150 MB, and a failed write is named |
| `gpu-core`'s prompt tile grids run on operands nobody zeroes (issue 2775) | Done, tests only: in 8 runs in turn with main's on 4 CPUs of a busy build machine the test took 5.1 to 12.9 s against main's 12.6 to 76.6, where CTest's limit is 60; all 63902 lines are equal and a planted wrong grid fails in both |
| Heavy tests compiled in a group: the pilot | Done: four tests that share the runtime and the server harness compile as `tests/group_drafting.cpp`, 178 to 186 CPU seconds in place of 614 to 665 (record in [STATUS-2026-12](STATUS-2026-12.md)) |
| `cuda-sass` on four targets side by side | Done: 212 to 248 s in place of 724 s; no hosted job builds the CUDA kernels, so it is run by hand (record in [STATUS-2026-12](STATUS-2026-12.md)) |
| The linked check behind the environment's compile cache | Done: 310 s in place of 831 s with the cache filled (record in [STATUS-2026-12](STATUS-2026-12.md)) |
| Mistral 5 converter: hosted check, shards, licence keys | Done: component `nemochonk-convert` (record in [STATUS-2026-12](STATUS-2026-12.md)); the 16k rows are open (issue 2041) |
| The experts in device slots against the model's file (issue 2286) | Done: `llmx-model-logits` with a SLOTS table; `load-progress` plants a changed byte (record in [STATUS-2026-12](STATUS-2026-12.md)) |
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

### What a card copies to guess the next card's experts comes off its slots (issue 2876)

- **Goal:** the placement charges every device buffer the load makes for expert guesses across a device boundary, which main makes and charges nowhere.
- **Done:** `GuessShape::copies` (`backends/backend.hpp`) gives the bytes to `guess_bytes` (`model/place.hpp`) and to `Model::foresee_experts` alike; the charge is the costliest four later layers elsewhere behind each run of a device's layers, since the slots decide which layers a guess passes, and the load copies nothing past it (`Placement::guess_room`). A device with no room for them beside its fewest slots makes none, and the host guesses those layers. A tensor group takes no experts on the CPU, so it has no tier and guesses none. Calculated for DeepSeek-V4.1-Flash with BF16 routers: 4281876 bytes a layer, four layers a boundary, 16.3 MiB on each card but the last, less than one expert of its MXFP4 file (18800640 bytes). No other architecture guesses on a device, so Qwen4-35B-A3B is charged nothing.
- **Left:** PR 2810 rounds F32 routers and adds the guess to qwen35moe: on this branch it sets `LayerPlan::guess` there, and what it charges for the routers goes into `guess_bytes`.
- **Gotchas:** the charge is above what the load copies where the later layers' routers differ in type or fewer than four of those layers miss an expert, which costs a card at most the slots those bytes would hold, one on DeepSeek-V4.1-Flash. On four cards of 32 GB each card's ten layers miss far more than four layers' experts there, so the charge is what the load copies.

### Prompt attention keeps an unseen inf or NaN out of a row (2026-12-24, on the landing stack train/20261225 as one change with PR 2291, issue 2266, PR 2280)

- **Goal:** a row of a prompt gives the same result whatever tokens after it, or before its window, the cache holds in its block, on ROCm, CUDA and Vulkan.
- **Done:** on ROCm and CUDA the shared tile template (128 and 256 wide, f16 and f32 caches), the gfx906 assembly tile and both relative tiles, and the matrix tile of `--numerics relaxed` (`llmx_attention_tile_mma`); on Vulkan `attention_tile` and `attention_tile_lanes` in every build and the relative tile; tests on all of them.
- **Measured:** backend-rocm and backend-vulkan, each whole on one MI50, pass, and backend-cuda on one RTX 3090 has no failure that main lacks; speeds are in docs/DEVICE-TUNING.md (Prompt attention for calls of few rows).
- **Left:** backend-rocm's `tiles` on an R9700 at this head, whose second run differs from the one that passed there (e48fa49a7); Vulkan's matrix tile of `--numerics relaxed` keeps main's code, since the repair tried there gave NaN for every prompt on an R9700 under Windows (issue 2416).
- **Gotchas:** the keys never leaked, since a masked score is set to -inf by selection; the shared tile and ROCm's matrix tile run main's loop and only a block, or a wave, whose outputs hold an inf or NaN (the matrix tile: a NaN) runs again, with an inf or NaN of a token after some rows held out and added to the rows that see it, since a test in the loop cost 1 to 8% on the matrix tile and 5% on an MI50's shared tile, while the gfx906 assembly skips its token and adds the zeros of finite ones where a sum is exactly -0, the relative tiles and Vulkan's tiles skip every unseen token; a tile of finite values still adds main's 0 * x, which can turn a sum of exactly -0 into +0 and changes no other bit, so an inf after a row can still change the sign of a zero in it; a check with a weight of 0 alone would also excuse a seen token whose weight underflows.

### Prompt attention for calls of few rows (2026-12-24, one change with PR 2280, issue 2256, PR 2291)

- **Goal:** a short new turn behind a long chat uses the whole card.
- **Done:** `llmx_attention_tile_h_few` on gfx9 and gfx12 and `llmx_attention_tile_h_mid` on gfx12, picked in the kernel plan by the call's blocks a compute unit; bits equal to the full tile's from 33 to 98 rows; on one R9700 (ROCm, f16) Qwen3-8B Q8_0 reads a turn of 16 tokens after 16000 at 110.5 -> 244.4 tok/s, one of 192 at 872.1 -> 984.7 and a 16080-token prompt at 1848.2 -> 1898.8, its reply at 52.6 -> 52.5 (docs/DEVICE-TUNING.md, Prompt attention for calls of few rows).
- **Measured:** on one MI50 at f16 Qwen3-8B Q8_0 reads 16 new tokens after 16000 at 68.0 -> 83.5 tok/s and 40 after 2000 at 321.1 -> 338.7, and 256 tokens with no history at 879.0 -> 877.8; its reply after 16080 is 33.56 -> 33.60 and that of Qwen3.6-35B-A3B Q4_K_M after 2005 is 114.2 -> 113.4, with equal ids.
- **Left:** a control run that tells code placement from spread in the mixture model's reply; on an R9700 `tiles` at this head and the short turns under `--numerics relaxed`.
- **Gotchas:** the limits count units as the runtime reports them, 32 on an R9700; a change of the block shape is timed at the 2048 rows of a full pass too; of gfx9 only the MI50 is measured, so gfx90a and gfx942 take its limit with equal bits and a time nobody read.

### An expert cache's fault names its cause (2026-12-26, branch fix/ring-fault-cause on main f4275474b, issue 2880)

- **Goal:** a request that ends in "an expert cache pull found its experts unread" says why.
- **Done:** the reader keeps the error of the first wave it fails, and the fault tells a failed read, a wait that ended too early and too many picks apart; `moe::check_pool_fault` holds the first and `gpu-core` all three texts. The server writes the text to stderr and answers a client with its fixed message (`failure_json`), so the file's path stays on the host.
- **Left:** the Vulkan wait's 2 s bound itself, the next change of issue 2880.

### Wrong bytes in an expert slot (2026-12-26, branch fix/slot-check-origin on main f4275474b, issues 2286 and 2498)

- **Goal:** find why a slot once held 224 bytes that are not its expert's, and repair it.
- **Done:** the slot check of `llmx-model-logits` prints what tells the source of wrong bytes, and `file-reader`, `read-queue`, `load-progress` and `expert-tier` read with system reads cut short whose withheld bytes are spoiled ([TESTS](TESTS.md)).
  `expert-tier` also has copies back that land late, and `backend-rocm` holds a copy back to the ticket of the kernel that wrote its slot.
- **Left:** the cause.
- **Gotchas:** a read the system cuts short has already written what it withholds, so a test that only clips the count passes without the retry.

### The fused MoE step of Q8_0 experts at f16 (branch fused17/q8-step16 on fused13/f16-step-g4, issue 2869)

- **Goal:** Qwen4-35B-A3B Q8_0 at the default f16 replies through the fused step's three launches on ROCm gfx906, as it does at int8, with the bits of the base's ops.
- **Done:** `llmx_moe_step_up_q8_0_walk4`, `llmx_moe_step_down_q8_0_walk1` and `_walk1_short`, whose rows take the one-column walk of kernels/int16.gpu, so their bits are the base's 16-bit rows' (`docs/src/backends-gpu.md`, moe_step). `fused_step` takes Q8_0 experts with a Q8_0 shared one at f16 where h is 2048 wide and the down at most 512.
  Before the builds, the base's launches took 96.7 us a step of one row at a feed-forward width of 512 and 72.9 at 256 on one MI50, and the int8 step saved 20.7 and 29.2 us over its own base (measured, Q8_0 throughout, 8 of 256 experts).
  The step takes 49.8 us in place of 72.9 at 256 and 73.8 in place of 98.8 at 512 for one row on one MI50, and wins at every count timed, from 1 to 39 rows (`docs/DEVICE-TUNING.md`, The fused MoE step of Q8_0 experts at f16).
  Q8_0 experts in expert slots at f16 take the lookup and the same builds, which `backend-rocm` checks by the kernels' names and the bits at one and three rows (`docs/TESTS.md`).
  `gpu-core` and `rocm-isa` pass on every ROCm target, and `backend-rocm`'s step tests pass on one MI50 and fail at the test commit for the missing launches alone.
  Qwen4-35B-A3B Q8_0 at f16 and tensor width 2 on two MI50s gives the base's logits byte for byte at c9dee5ea79: a 243-token prompt in batches and one token at a time, and 64 greedy tokens; a 48-token reply took both new kernels in all 1880 steps of each card.
  There `serve` replies to one user at 107.5 tok/s in place of 97.3, to 2, 4 and 8 users at 166.6, 267.0 and 350.4 in place of 147.7, 239.4 and 324.6, and after a 17458-token prompt at 100.7 in place of 90.9, with equal texts and prompts within 0.6% (measured, base 2a4ca6eb77, four servers an arm).
- **Left:** a down block of 32 rows from 8 rows of 512 values on, which takes 3.2 to 7.1% off a step there but loses 5% at 2 rows, and one row loop for the walk builds, which changes their compiled code (issue 2996).
- **Gotchas:** the half-block order of the int8 builds does not give the 16-bit rows' bits. A K-quant expert with a Q8_0 shared one, and h of 2560 values, stay refused at f16.

### The fused MoE step at f16 (2026-12-25, branch fused6/f16-step, PR 2570, issue 2443)

- **Goal:** a decode step of Qwen3.6-35B-A3B at the default f16 runs as the fused step's three launches on ROCm gfx906, with the bits of the base's ops, and replies faster.
- **Done:** `fused_step` takes f16 with a shared expert of the routed types, an expert cache's lookup with it, and asks `integer` for every matrix, so f32 and bf16 keep the base's products.
  The fused step's limit on rows, until now asked at int8 alone, holds at f16 too: the base takes a step whose rows times picks reach the gate type's grouped break-even times the experts, 2.5 at f16 and 1.25 at int8, so from 80 rows on for this model at f16, and its bits are the same on either side.
  A decode step it refuses counts the fallback `fused_step` with its reason; a 64-lane card without the dot module has no build of the f16 kernels and says so.
  At f16 a one-block Q4_K or Q5_K down, the 256 values a card holds of this model at tensor width 2, takes `llmx_moe_step_down1_q4_k16` or `_q5_k16`, a team of 8 lanes a row (`docs/DEVICE-TUNING.md`, The fused MoE step at f16).
  At f16 a Q6_K down of 512 inputs with a Q6_K shared expert, two blocks a row, takes `llmx_moe_step_down_q6_k16_512`, the same reader with its width fixed at compile time (PR 2571, `docs/DEVICE-TUNING.md`, Two Q6_K blocks in the down projection).
- **Measured:** Qwen3.6-35B-A3B Q4_K_M, `serve`, ROCm, f16, base -> change, medians in tok/s, the arms in turn, replies equal in every cell.
  One MI50 at aaff718f9 against 6e3ab9a24, five servers an arm; its row of 2 users, and two MI50s, at 973a0546e, the same kernels, against 1288ecf92, three servers an arm.

  | users | one MI50, prompt | one MI50, reply | two MI50s at width 2, prompt | two MI50s at width 2, reply |
  |---|---|---|---|---|
  | 1 | 1401.5 -> 1393.3 | 118.6 -> 142.9 | 1958.9 -> 1957.2 | 141.1 -> 174.9 |
  | 2 | 1229.5 -> 1228.2 | 167.1 -> 199.0 | 1731.6 -> 1727.9 | 214.7 -> 254.2 |
  | 4 | 934.9 -> 930.9 | 224.5 -> 257.7 | 1336.4 -> 1318.0 | 309.0 -> 357.9 |
  | 8 | 775.3 -> 768.9 | 243.6 -> 274.4 | 1061.7 -> 1060.5 | 375.7 -> 405.6 |
  | 1, a 16k prompt | 1195.3 -> 1190.5 | 111.2 -> 132.0 | 1785.2 -> 1784.4 | 134.0 -> 161.9 |

  Every reply cell's arms lie apart. The prompts of 4 and 8 users on one card read 0.4% and 0.8% slower at the median of 15 runs an arm, where 6 runs had shown 1.4%.
  Most of the spread is arrival: a 4-user text reads at about 840 or about 1000 tok/s in either arm, as the first pass takes one prompt (first token at 640 ms) or two (960 ms).
  Between runs that start alike the change is 0.7 to 1.3% slower: the last of 8 users gets its first token about 70 ms later, 5.52 s in place of 5.45 s for one text, while the others get 16% more reply tokens.
  On two cards one of the change's six 4-user runs read at 1166 tok/s in place of about 1355, which moves that median; its first tokens were not recorded.
  One prompt alone is 0.4 to 0.6% slower on one card and level on two; its kernels are the base's but for their distances to constants, and the cause was not looked for.
- **Checked** at aaff718f9, the same source on 6e3ab9a24: the ROCm build with CTest, `backend-rocm step` and `plan` on one MI50, the plan's `moe_down:7`, `8` and `9` against their twins among them, and on Qwen3.6-35B-A3B Q4_K_M on one MI50 at f16 the logits, equal to the base's bit for bit batched, per token and greedy (mean NLL error against HF 0.040 of 0.13).
  At f16 one card launches `moe_step:0` with `moe_down:9`, with no fallback, and two cards at tensor width 2 launched it with `moe_down:7` at 973a0546e; int8 launches what the base does, with its ids.
  The whole `backend-rocm` passes on two MI50s at aaff718f9; one earlier run threw in the expert tier's case because its container's `/tmp` held 1 GiB, as the base does there (issue 2857).
- **Qwen4-35B-A3B Q4_K_M takes the step too.** With two new f16 paths on at once its logits on two cards once differed from main's by up to 5.6e-4 after 15 prompt tokens (`docs/STATUS-2026-12.md`), and the cause was never found; the other path, the hyper-connection f16 builds, has left the source.
  Now its logits equal the base's bit for bit at aaff718f9, batched, per token and over 64 greedy tokens: on one MI50 after 243 prompt tokens, and on two at width 2 after 15, the case the difference was seen in.
  The programs of 973a0546e gave the same on one card after 15 and on two after 243.
  Every decode step took `moe_step:0`, with no `fused_step` refusal: 1880 of 1880 on each of two cards, with `moe_down:7`, and 10200 of 10200 on one, with `moe_down:9`.
- **Qwen4-35B-A3B Q4_K_M replies faster too:** one MI50, `serve`, f16, one user, 568 prompt and 256 reply tokens, aaff718f9 against 6e3ab9a24, six servers an arm in turn, 7 requests each, medians and ranges in tok/s, every text equal (measured).

  | requests | an arm | prompt | reply |
  |---|---|---|---|
  | all | 42 | not one figure: new and repeated texts | 79.66 (78.07 to 79.96) -> 90.16 (86.88 to 90.46) |
  | new texts | 18 | 1239.4 (1232.6 to 1244.5) -> 1237.8 (1236.5 to 1242.2) | 79.14 (78.07 to 79.96) -> 89.62 (86.88 to 90.37) |
  | waits for lookup rows of at most 2 ms | 19 | all but one a repeated text, 512 tokens reused | 79.83 (78.23 to 79.91) -> 90.31 (89.47 to 90.46) |

  By round, over the three new texts, the reply gains 13.9, 13.0, 12.8, 13.8, 13.3 and 11.8%.
  The lookup table was read from the model's file in both arms, and three of the four slowest replies of each arm had waited 42 to 89 ms for its rows.
  Other jobs ran on the host all the time, which was 24 to 60% busy during the replies in both arms; the card ran at its default clocks, which were not recorded.
  An earlier run of two replies an arm on another MI50 had read 77.83 and 79.69 tok/s for main and 68.08 and 89.28 for the change; its log shows the same launches, no fallback and equal ids for both replies of the change, so the slow one did not miss the fused step, and its cause was not found.
- **Compiled code:** against 6e3ab9a24 gfx906 gains three kernels of 773 to 843 instructions and no other kernel of any of the 13 targets changes but in its distances to constants; `rocm_rows.tsv` holds the three and their plan rows.
- **Left:** the cause of the prompt loss above (issue 2829).
- **Gotchas:** the row limit reads the gate type's break-even alone, so from 40 rows at 8 of 256 experts the base groups a Q6_K down while the fused step still runs.
  The two-block Q6_K down keeps two chains and the row's cluster of 32; the 256-input Q6_K down and the int8 calls take their existing builds.

### Expert places while replies run (2026-12-24, landed with land-20261225, PR 2474)

- **Goal:** the memory a wide prompt pass needs holds experts while no such pass runs, so replies read fewer experts from disk.
- **Done:** a layer's lookup rows lie over the rest of its mixer's in the arena (`ModelPlan::lookup_slots`).
  DeepSeek-V4.1-Flash's arena goes from 836 to 545 KB a row, calculated: 710 MiB a card at a 2048-row pass and a 512-row reply set, about 39 experts of 18.8 MB, and the 157 slots measured are 39 a card.
  With DeepSeek-V4.1-Flash MXFP4 over four MI50s the fit gives 6158 expert slots in place of 6001, and every request of the runs below read fewer bytes from disk, the same bytes in all three runs of an arm.
- **Measured** (`llmx serve`, ROCm, int8, layer split, one user, a 20 GiB container beside 16 GiB of file cache, base 7a18238fe, three runs an arm in the order base-new, new-base, base-new, texts equal):

  | prompt | read from disk, prompt + reply, GiB | prompt tok/s, base | prompt tok/s, new | reply tok/s, base | reply tok/s, new |
  |---|---|---|---|---|---|
  | 311 | 86.0 + 75.4 -> 83.1 + 71.7 | 7.23, 7.40, 7.53 | 7.75, 7.66, 7.60 | 5.68, 5.76, 5.80 | 6.01, 6.02, 5.76 |
  | 783 | 123.7 + 45.8 -> 121.0 + 44.7 | 11.84, 12.16, 12.40 | 12.57, 12.48, 12.13 | 4.33, 4.35, 4.42 | 4.47, 4.41, 4.25 |
  | 1858 | 204.2 + 33.4 -> 199.2 + 32.0 | 17.16, 17.64, 17.88 | 18.40, 18.22, 17.90 | 5.57, 4.74, 5.63 | 5.90, 5.78, 5.60 |

  Other programs read the pool beside two of the runs: 7.5 percent of the disks' reads in the base's 4.74 cell, and 3.9 to 8.7 percent in the third run of the new arm, which gains nothing there.
  The reads fall by 2.2 to 3.4 percent in prompts and 2.4 to 4.9 percent in replies.
  One of the 18 cells of the new arm, the reply of 4.25 tok/s after 783 tokens, lies 1.8 percent under the lowest base run, with 7.8 percent of the disks' reads taken by other programs; every other cell is at or above the lowest base run.
  No speed gain is claimed, since the third run shows none and the disk's own rate moved between 1.78 and 1.86 GB/s over the runs.
- **Gates:** the `deepseek4` component at 873027047, whose sources differ from this commit's in `tests/arch_deepseek4.cpp` and the docs alone, passes on ROCm and Vulkan on one MI50 at int8 and f32, on two at tensor width 2 on ROCm at both and on Vulkan at f32 with the group sums frame of PR 2484.
  On Vulkan at int8 and tensor width 2 it passed in its second run; the first ended at a tagged sum that gave up, which base 7a18238fe does as well (7 of 40 runs, 5 of 40 here, and main gave 3 wrong results; issue 2487, repaired in land-20261225).
  On four MI50s (ROCm, int8, layer split, experts read from the file) the logits of the last 8 rows of a 5000-row text, the 200 highest of each row, are those of base 7a18238fe to the 6 decimals printed, and the base repeats itself so.
- **Not covered:** more than one user, and whether a 4726-token prompt with the automatic host tier fits a 20 GiB container, for the base or for this change (issue 2478).
- **Left:** the arena below a ubatch (branch spark17/parts) and the scratch in lent slots; the experts of the slots a prompt borrows kept by need.
- **Gotchas:** a slot belongs in `lookup_slots` only where the mixer writes none of its other slots before the lookup is done.

### The end net: a prompt's picks say which experts its reply needs (2026-12-23, PR 2292)
- **Goal:** the experts a reply needs stay on the card and in host memory as its prompt ends, chosen by a small net over the prompt's own picks, with a prompt no slower ([MOE-OFFLOAD](MOE-OFFLOAD.md), The end net).
- **Depends on:** the ranking by running requests (Experts ranked by what the running requests pick, below), whose rows its answers join, and the route head file.
- **Done:** the file's reader and refusals, `llmx_expert_seen`, `llmx_expert_hidden`, `llmx_expert_answer` and `llmx_expert_expect` with their Vulkan twins, the sets by prompt, docs. The answers have rows of their own beside the picks and leave with their request ([expert_tier](src/backends-expert_tier.md), One need). A later turn's prompt joins the counts of its history's prompts. By replay (calculated, four cards, answer weight 32) of 48 raw code texts cut 8 rows before their end, replies run at 6.03 tok/s against 5.81 without the net and none is over 2% slower, where the net over the new rows alone gave 5.91 and made five slower; on one card one of 48 texts cut at 16 rows is still 2.8% slower under a near twin of the rule. 31 recorded chats of two questions gain nothing by it, 6.28 tok/s with either on four cards and 1.59 on one, against 5.90 and 1.57 without the net. A form before counted them as picks, so forecasts were judged by experts no row picked.
- **Checked:** expert-tier on the CPU; nine changes to the join each fail a check. On one MI50 the ROCm step, expert-frames and twins tests and the Vulkan routing test pass on 88e93f0f7, which also held two changes that are not in this one. An ask's time on the card is in [DEVICE-TUNING](DEVICE-TUNING.md), The end net's ask.
  By replay alone (calculated, DeepSeek-V4.1-Flash's recorded picks, 923 experts in host memory, requests one after another), against the ranking of main: 64 new prompts read 2413 experts from disk in place of 2512 and their replies run at 5.89 tok/s in place of 4.49; the ranking by requests without a net gives 2247 and 5.00. 63 texts held out of the training give 2025 in place of 2099 and 6.12 in place of 4.71.
  By replay of 135 texts that no net was trained on and no rule was tuned on (calculated, the 40 GB case, new prompts, main, then the ranking by requests, then that with the net): on four cards replies to text and chats run at 4.63, 5.03 and 5.42 tok/s and to raw code at 5.12, 5.25 and 5.66, on one card at 1.80, 1.79 and 1.86 and at 1.61, 1.61 and 1.65; their prompts read 2369, 1368 and 1368 experts from disk on four cards for text and chats, 2595, 2383 and 2383 for code.
  Follow-up prompts read 332, 240 and 204 experts on four cards for text and chats and 449, 401 and 192 for code, and their replies run at 4.68, 5.07 and 5.30 tok/s and at 5.13, 5.28 and 5.63; on one card at 1.73, 1.78 and 1.83 and at 1.59, 1.62 and 1.64, with as many reads in every version.
  Those texts have 55 to 656 tokens and most of their chats are maths, so they say nothing of long prompts. No text replies over 2% slower with the net than on main. One older code text of a follow-up replies at 9.25, 9.01 and 8.75 tok/s, and one of 68 follow-up chats reads over 10% more experts for its prompt than on main, 95 or about 0.9 s.
  A device test starts every set of counts on random words and NaN and places its runs with `place_in_prompt`, two of its cases resuming a prompt at row 96. On a Radeon VII under Windows the Vulkan one passes, 11 cases within 0.15%, and fails without either half of what `place_in_prompt` says of a set begun amid a prompt; on an MI50 the ROCm step, expert-frames, twins and land tests and the Vulkan routing test pass (ec2985340).
- **Measured before the join:** DeepSeek-V4.1-Flash-1214 at int8 over four MI50s in the 40 GB case, 256 reply tokens, one run each, same texts, the ranking without and with the net, both with a prompt's forecast free to take any frame: a chat of 548 tokens reads its prompt at 11.67 and 11.73 tok/s and replies at 5.06 and 6.26, a German text of 666 at 15.03 and 14.56, and 7.20 and 7.29, a code text of 744 at 21.26 and 20.39, and 7.54 and 7.47.
  A text that goes on from its prompt gains little, since the prompt's own counts already say most of what the net does. By replay, holding exactly what the net names, at no cost, would add 1.6% over 215 texts, so neither reading its names early nor weighing the next prompt's part higher is worth a path of its own.
- **Order of work on the card:** the counts and the asks follow a step's first wave where it has more, so they run while that wave's experts come from the host.
- **Measured (2026-12-23, equal text in every run):** DeepSeek-V4.1-Flash-1214 MXFP4 at int8 over four MI50s as a layer split, `llmx serve` in a 20 GiB container beside 16 GiB of ZFS cache (peak 19.7 GiB), five new texts one after another on one server, tok/s in round 1 / round 2, the second in mirrored order; the first reply has 256 tokens, the others 128.
  Main is 1d8771f2d with a version 1 profile; the ranking (PR 2287, on main d3d66929e) and the net have a version 2 profile of the same texts, so main to the ranking is the program and the profile together.

  | text, prompt tokens | prompt, main | prompt, ranking | prompt, with the net | reply, main | reply, ranking | reply, with the net |
  |---|---|---|---|---|---|---|
  | code chat, 311 | 5.56 / 5.43 | 7.19 / 7.29 | 7.23 / 7.26 | 5.07 / 5.07 | 5.12 / 5.26 | 5.72 / 5.69 |
  | German text, 666 | 12.34 / 11.91 | 12.07 / 12.11 | 12.64 / 12.27 | 5.13 / 4.93 | 5.62 / 5.71 | 6.25 / 6.26 |
  | short chat, 139 | 4.03 / 3.97 | 4.10 / 4.12 | 4.22 / 4.29 | 5.50 / 5.51 | 5.59 / 5.58 | 6.14 / 6.13 |
  | chat with structured data, 783 | 12.65 / 12.78 | 13.06 / 13.33 | 13.19 / 13.34 | 3.62 / 3.72 | 3.82 / 3.90 | 4.18 / 4.18 |
  | chat with code to repair, 548 | 8.74 / 9.16 | 8.89 / 9.05 | 8.92 / 8.95 | 3.61 / 3.69 | 3.75 / 3.77 | 4.18 / 4.17 |
  | all five, tokens over time | 9.10 / 9.09 | 9.64 / 9.76 | 9.81 / 9.81 | 4.53 / 4.55 | 4.70 / 4.77 | 5.21 / 5.20 |

  The disks run at 1.8 to 2.2 GB/s in every 5 s of every prompt, near the most their controller gives, so a prompt is as fast as its bytes from disk are few.
  The code chat is the first text after the load and the only one that starts on the experts the profile places: the ranking reads 24486 pieces for its prompt where main reads 32627, and 0 to 3% fewer for the later ones.
  Without a profile, one run each, that first prompt reads 116.5 GB on main and with the ranking and the net alike, at 5.32 and 5.05 tok/s, where it reads 114.0 GB on main with its profile and 92.3 GB in the ranking with its own: the gain needs the version 2 profile, and the program alone brings none.
  All five texts then run at 9.19 tok/s on main and 8.98 with the ranking and the net in the prompt, one run each, and at 4.53 and 5.08 in the reply, so the gain of the ranking and the net together in a reply needs no profile; the ranking alone, with neither file, is level with main (Experts ranked by what the running requests pick, below).
  The version 1 profile was not run with the ranking.
  The replay's new prompts above each start on a server just loaded, so their gain in the prompt holds for a first request alone (issue 2357).
- **Left:** the same figures on one card.
- **Checked once for the whole offload wave** (PRs 2287, 2335 and 2292), at its stacked heads and not for each PR: the Radeon VII at 2c3a266a3 and byte identity against main at ab159cf66 pass, both in the record of land-20261225 ([STATUS-2026-12](STATUS-2026-12.md)).
  The Radeon VII under Windows runs CTest `backend-vulkan`, then `llmx-backend-vulkan-test --deepseek4` and `--routing`.
  Byte identity against main runs on the CPU and on one MI50 with Qwen3-0.6B Q8_0 and Qwen3.6-35B-A3B Q4_K_M: `llmx-model-logits` over 160 tokens, whose three captures hold every logit, and the ids of 64 greedy tokens, the second model also with `--cpu-moe --expert-cache 6G`, the path the wave changes; DeepSeek's own ids come from the table.
  After them raw texts, a 16k prompt, four chats and the server with four requests. A recording of 70 new texts, long ones and seven kinds of chats among them, is prepared for the limits frozen on 23 December.
- **Gotchas:** a tensor group refuses the file at the load. The net reads the rows its history's prompts ran while the request kept its row of picks, so a prefix another request ran is not in its counts, nor are the replies between. A chat's next message takes its counts over where no other request has had their row since; else it has an empty set, and the net reads the rows it runs again and the new ones, as the figures above for new rows alone do. A reply read again after a pause ends its history as a prompt but is not asked again: a request keeps its first answer (`RowRun::answered`), while its picks count again as they do without the net.

### A request waits for a donor's write no longer than it is worth (issues 2431 and 2432)

- **Goal:** a request that needs the room of a history not yet on disk waits neither longer than computing that history again takes nor for a disk that stands still.
- **Done:** `Cache::waits_for_room` works its end out anew each round through `room_wait_ms` and `standstill_ms` (step 8 of [CACHE-PLAN](CACHE-PLAN.md)): within the cost of the rows the next turn would compute again, a write is waited for until nothing has reached the disk for the longest of 5 s, a tenth of that cost and four chunks at the measured rate, a last flush 1.5 times its bytes, all from the store's last move. `cache-scenario` has the cheap history, the write and the flush that stand still, and flushes of 6 s that lose nothing; `disk-store` holds that a file's flush that ended counts as a move before its directory's.
- **Left:** a timing of the waiting request's first token and of the history's next turn. PR 2511's tests give their waits `DiskOptions::wait` and then take `DiskRoot::wait_long`.
- **Gotchas:** a tiny model's history costs milliseconds, so a test that needs the wait gives `DiskOptions::wait` and `recompute_row_ms` together (`DiskRoot::wait_long`).

### Reply rows place their twin in 32 bits (2026-12-25, branch perf/reply-lane-reads on main e0b9b4593, issue 2543)

- **Goal:** the int8 replies of several users decode faster on gfx906: the row builds of `k_rows` spend fewer instructions a block, with the same bits.
- **Done:** the cause, the change and the compiled counts ([device tuning](DEVICE-TUNING.md), Reply rows' twin addresses); every build takes the shortest place but where that costs its type a wave at its columns (`twin_place`), so 359 builds change, all with a shorter block loop and none with fewer waves (read); `rocm-isa` holds the Q4_K and MXFP4 builds to the loads and 27 others to their waves; the host refuses a call whose twin passes 4 GiB (`twin_span`).
- **Left:** `call` in every build against the rule, by the figures of the landing record ([STATUS-2026-12](STATUS-2026-12.md)); the two arms not taken yet.
- **Gotchas:** only the gfx906 dot module changes. Q8_0 runs none of these builds, so its serving is a control.

### A landed wave's words in device memory (perf/expert-pull-near, issue 2453)

- **Goal:** `llmx_expert_pull` reads no host memory for the experts the copy engine has landed.
- **Done:** `ExpertRing::Landed`, `Landing::finish`'s last piece, the pull's parameter `told`, and `Backend::land` taking a piece from the buffer its word stands in; a reset whose write of that copy throws leaves the ring faulted (`fault_at_told`).
- **Speed (2026-12-25, on main bbef1d333):** Qwen3.6-35B-A3B Q4_K_M at f16 with 8 GB of slots, ROCm, one MI50, medians: 1, 2, 4 and 8 replies at once 56.4, 62.0, 71.6 and 72.1 -> 56.3, 63.4, 73.7 and 73.3 tok/s, a prompt of 15811 tokens 1176 -> 1180 tok/s and prompts of about 2200 tokens level, texts equal; a prompt of 2219 tokens beside 4 replies reads at 52.2 -> 47.9 tok/s while they write at 44.0 -> 47.6 ([figures](DEVICE-TUNING.md#a-landed-waves-words-in-device-memory-2026-12-24-perfexpert-pull-near-on-c2bd01709)).
- **Checked:** on main bbef1d333 `expert-tier`, `placement` and `gpu-core` pass in a ROCm build, and two MI50s under ROCm pass moe and `expert-frames`; with perf/expert-one-wave on top the ROCm and the Vulkan build pass every test that needs no card and the moe component, two MI50s under ROCm pass moe, `expert-frames` and `backend-rocm`, and one MI50 under Vulkan passes moe and `backend-vulkan`.
- **Left:** the scheduler's price of a pass that pulls experts (issue 2910, on main too), by which the replies take more than their half of the time beside a prompt.
- **Test repaired (issue 2893):** `backend-rocm` gave the first landing of a half's words ticket 0, so the zeros of the fresh buffer could go over them, in about 1 of 7 runs on two MI50s; it now waits for them. The ring's own landing of these words follows the wave's ticket, which is behind the zeros (read).
- **Test repaired (issue 2893):** the same check could stand still: the buffers of its half of 8 were freed while its next pull held the stream, `hipFree` waited for that stream and the check's next launch for `hipFree`, seen in the stacks of runs on two MI50s; it now settles those drops first. The ring does not meet this where a copy engine makes its landings: a pull is recorded only once its wave is submitted and the reader has its request, and the reader's own calls return while `hipFree` or `hipHostFree` waits for the held stream, the query of a wave still pending included (160 rounds on one MI50, issue 2931).
- **Open, on main too (issue 2934):** without copy engines (`HSA_ENABLE_SDMA=0`) a landing does not come while the main stream is held, a free beside it or not, so `backend-rocm` `queues` fails there on three MI50s; the cause is not known, and no model was run that way.
- **Open, on main too (issue 2893):** `ExpertStage` gives the first guess after a load ticket 0, so the zeros of its staging buffers could go over that guess (read, not seen in a run); this change does not widen it, and PR 2278 replaces the stage.
- **Gotchas:** a block that copies must read the ticket in the exchange before its pair, or a failed ticket beside fresh words copies; `land` refuses a piece in any pinned allocation other than its word's, since only registered memory is in the table it asks.

### A slice's size is not refused for one slow pass (2026-12-25, issue 2447, on PR 2321's branch)

- **Goal:** a prompt cut into chunks beside replies is read in the largest slice that fits the gap, also where that size's first pass was slow.
- **Done:** a size past the gap is read again until it has three measures, whose least is its price (`server::kSliceTries`, `SlicePrice::stands`); `server-passes` holds it.
  With a first pass of each size 1.4 times as slow as the later ones, 200 rounds come to 80 rows, where they stayed at 48.
  `server-spec`'s bound on a chunk beside a reply off a pipelined split prices a whole ubatch three times first, since a size measured once is read again there.
- **Measured (2026-12-25):** Qwen3.6-35B-A3B Q4_K_M at int8 under ROCm on one MI50, 8 GB of expert slots and the other experts in host memory, `--drafter lookup`, since a server with a drafter holds no prompt's pass, the stack below this change 81533f27d -> this change 8d2b24f38, medians of 4 runs each in rotated order, 8 for 4 and 4 more users.
  Most chunks of a prompt beside replies are of 112 to 144 rows before and of 176 to 192 after, by the price tables of `/v1/health`.

  | users | prompt tok/s | reply tok/s of all together | mean first token s | mean time of a request s |
  |---|---|---|---|---|
  | 4 replies of 512 tokens, one prompt of 1678 rows beside them | 88 -> 117 | 46.7 -> 46.1 | 19.0 -> 14.4 | 36.1 -> 35.0 |
  | 4, 1.5 s apart, 630 rows and 128 tokens | 394 -> 404 | 45.3 -> 44.8 | 2.80 -> 2.69 | 8.2 -> 8.3 |
  | 4 and 4 more 0.3 s later, 630 rows and 128 tokens | 271 -> 292 | 49.8 -> 51.9 | 9.26 -> 9.19 | - |

  Beside four replies the rates and the first token are the long prompt's, with the reply rate of the four while it is read.
  Its first token is sooner in every run, 17.7 to 20.0 against 13.1 to 16.3 s.
  The last row is level and not a gain: in groups of the same texts the prompt goes 229 -> 209, 333 -> 279, 267 -> 329 and 267 -> 350 tok/s, since which prompts share a pass differs from run to run.
  There the last reply is done after 16.1 -> 15.9 s, and each single reply writes 24.6 -> 23.5 tok/s.
- **Left:** the hosted run.
- **Gotchas:** each size past the gap costs the replies at most two more long steps, once a row class and depth band.

### A long prompt is read whole beside replies, which go between its waves (2026-12-24, PR 2321, with PR 2319, on PR 2375)

- **Goal:** a prompt sent while replies run is read about as fast as alone, and no reply waits for a step of it.
- **Done:** a slice of any length beside replies is the slice it is alone (`Scheduler::holds_beside`), where main cuts it into chunks that each load their layers' experts again; `ExpertRing::run` pauses between two waves or two rounds for a waiting pass, on ROCm and Vulkan, and the prompt keeps its share of the device ([SERVER](SERVER.md), The round).
  A pass let in between two waves runs after the work queued before it, such as its history's restore, as one between two groups does (`Scheduler::record`).
  The stage's thread waits between waves only while a pass is expected, with the newest wave submitted, and a prompt alone is recorded as before.
  The service rule lays out no chunks where a prompt is read whole (`Scheduler::held_layout`).
  The prompt's share holds between two layers as between two waves (`Model::share_met`), and a prompt's pass forms after a lap of the replies' at a first stage they keep busy (`prompt_due`): with emulated waves on the CPU backend, 720 rows beside three replies whose passes always wait took 25.9 s against 14.3 s alone.
  Three replies slower than the prompt's layers on one emulated device keep it waiting until they end without `prompt_due`: 22.5 s against 8.6 s with it.
  Beside a prompt read whole the replies go in the passes of the shortest lap by the measured prices (`held_passes`), not one a decode column, which on ROCm is one a reply, and they keep them until its last slice has left the last stage.
  Two replies' passes run on two cards at once by PR 2319, which this change carries.
  Only a model that feeds has a fed pass formed in its second slot (`feeds_`): before that check, requests on Qwen3.6-35B-A3B with its experts in host memory on one MI50 ended with "a fed pass on a model that takes no fed passes" (46 in 8 runs), and `arch-deepseek4` now holds it.
  On two emulated cards on a PC, medians of 3 runs, 720 rows beside replies of 40 tokens each; "even" is a pass that costs the same for any number of rows, "by the row" one that costs by its rows, and "PR 2263" the service rule that this change now finds in the tree it stands on:

  | Replies, cost of a pass | Tree | Prompt read after | Replies while it is read | All ended after |
  |---|---|---|---|---|
  | 3, even | main 1d8771f2d | 58.9 s | 2.0 tok/s | 59.4 s |
  | 3, even | PR 2263 | 21.1 s | 5.7 tok/s | 21.6 s |
  | 3, even | this branch | 5.2 s | 4.9 tok/s | 21.7 s |
  | 7, even | main 1d8771f2d | not within 120 s | 2.1 tok/s | not within 120 s |
  | 7, even | PR 2263 | 21.4 s | 13.1 tok/s | 22.0 s |
  | 7, even | this branch | 5.3 s | 10.6 tok/s | 21.4 s |
  | 3, by the row | main 1d8771f2d | 30.6 s | 3.9 tok/s | 30.9 s |
  | 3, by the row | main and PR 2319 | 16.9 s | 7.1 tok/s | 17.1 s |
  | 3, by the row | PR 2263 | 22.4 s | 5.4 tok/s | 22.6 s |
  | 3, by the row | this branch | 4.6 s | 4.4 tok/s | 21.2 s |
  | 7, by the row | main 1d8771f2d | 70.0 s | 4.0 tok/s | 70.2 s |
  | 7, by the row | main and PR 2319 | 36.3 s | 7.7 tok/s | 36.6 s |
  | 7, by the row | PR 2263 | 50.0 s | 5.6 tok/s | 50.2 s |
  | 7, by the row | this branch | 7.7 s | 5.4 tok/s | 37.9 s |

  Where a pass costs by its rows, three replies end later than on main with PR 2319 alone (21.2 against 17.1 s): the prompt is read first, and the replies without a prompt go two and one a pass, as on main, 6.0 tok/s, where one a pass gives 8.0.
  One device whose experts miss keeps a second pass for the replies (`Model::lets_in`): 720 rows beside three replies took 44.3 s there against 18.8 s alone.
  On one MI50 at int8, `serve` of a cut DeepSeek model (40 layers of 20 experts, mostly zero weights, 4 GiB of experts on the card and 1 GiB on the host, files in RAM), main 1d8771f2d against this branch, one run each with equal text; a real model's layers hold more experts, so its ratio is lower:

  | Prompt | | main | this branch |
  |---|---|---|---|
  | 535 tokens beside one reply | experts loaded for it | 20303 | 1190 |
  | | read after | 104.3 s, 5.1 tok/s | 12.3 s, 43.5 tok/s |
  | | the reply meanwhile | 1.06 tok/s | 0.85 tok/s |
  | 592 tokens beside four replies | experts loaded for it | 7178 by 150 s | 1173 |
  | | read after | not within 150 s | 10.6 s, 55.8 tok/s |
  | | each reply meanwhile | 1.45 tok/s | 0.81 tok/s |
  | 744 tokens alone | experts loaded for it | 1200 | 1200 |

  Beside a held prompt a reply keeps the share the rule gives it, half: 0.85 of the 1.65 tok/s it writes without a prompt, and 0.81 of 1.55 beside three others.
  The prompt is read so much sooner that the reply writes more over the same time: by these rates 163 tokens in the 104 s main takes, against main's 111.
  On Qwen3.6-35B-A3B Q4_K_M at int8 under ROCm on one MI50, 8 GB of expert slots and the other experts in host memory, main bbef1d333 -> 81533f27d, 8 users 0.1 s apart with 630 rows and 128 tokens each, medians of 6 and 5 runs in rotated order with equal text (2026-12-25): prompts 227 -> 272 tok/s and replies 47.3 -> 45.2 tok/s of all together, mean first token 9.7 -> 9.5 s and the latest 21.6 -> 17.8 s, mean time of a request 19.8 -> 21.0 s, the last one done after 24.9 s on both.

- **Checked:** `wave_twin::paused` and the other twins on one MI50, F16 and int8; `server-spec --flash-only` and `server-passes-cpu` under the thread sanitizer, no report.
- **Left:** `arch-deepseek4` under the thread sanitizer, and serve before and after on four MI50s and on one: prompt and reply speed, the longest gap, equal text.
- **Gotchas:** the pause's kernels have no hosted run, since only a GPU backend keeps an expert cache; the emulated figures are a PC's, taken at 74d992628 with PR 2319's first head, and no speed of a card.
  A slice on a fast machine can leave a device while the replies' one pass is on the other, so `arch-deepseek4` has the emulated prompt stand there until that pass comes, and fails where one waits past the prompt's equal share.

### A chat prompt is read in one pass (2026-12-24, issue 2362, PR 2375)

- **Goal:** a prompt whose state is kept inside it, as a chat's is at its tail, loads each expert outside the card once and not once a pass.
- **Done:** each layer's mixer is cut at the kept rows and its feed-forward runs once over all of them ([Passes](src/model-passes.md)).
- **Measured (2026-12-25), one user's chat:** Qwen3.6-35B-A3B Q4_K_M at int8 under ROCm on one MI50, 8 GB of expert slots and the other experts in host memory, 256 reply tokens a turn, main bbef1d333 -> 81533f27d, this change with PR 2321 on it.
  Each figure is the mean of two chats' medians, over 4 runs of main and 3 of the change.

  | turn, new rows | prompt tok/s | first token s | reply tok/s | whole request s |
  |---|---|---|---|---|
  | 1, 8000 | 1311 -> 1656 | 6.13 -> 4.84 | 69.2 -> 70.6 | 9.83 -> 8.45 |
  | 2, 1500 | 607 -> 901 | 2.73 -> 1.83 | 67.8 -> 68.7 | 6.55 -> 5.60 |
  | 3, 1000 | 482 -> 766 | 2.48 -> 1.55 | 66.6 -> 72.2 | 6.34 -> 5.13 |
  | 4, 2000 | 653 -> 870 | 3.34 -> 2.50 | 63.5 -> 67.9 | 7.42 -> 6.27 |

- **Slower (2026-12-25, issue 2722):** one user's reply after a long prompt loses 0.06 to 0.19 s once, in its first 16 tokens, on documents as on joined texts.
  The same model, card and slots, 256 reply tokens, main bbef1d333 -> 76f92cea4, which holds this change with PRs 2321, 2533 and 2534 on it, medians of 6 rounds with equal text:

  | prompt | rows | prompt tok/s | first token s | tokens 2 to 17, ms | reply tok/s | whole request s |
  |---|---|---|---|---|---|---|
  | notes on a server | 11700 | 1412 -> 1670 | 8.29 -> 7.01 | 256 -> 373 | 69.6 -> 66.3 | 11.94 -> 10.84 |
  | a source file | 10707 | 1364 -> 1633 | 7.85 -> 6.56 | 299 -> 359 | 66.7 -> 65.6 | 11.67 -> 10.44 |
  | notes on tuning | 16022 | 1410 -> 1596 | 11.37 -> 10.04 | 318 -> 389 | 69.2 -> 67.3 | 15.07 -> 13.81 |
  | an article | 13395 | 1395 -> 1627 | 9.60 -> 8.23 | 288 -> 394 | 61.8 -> 59.4 | 13.74 -> 12.53 |
  | joined texts | 16000 | 1390 -> 1591 | 11.51 -> 10.06 | 283 -> 468 | 67.6 -> 65.0 | 15.27 -> 13.97 |

  The first token comes 1.3 to 1.5 s sooner and the whole request ends 1.1 to 1.3 s sooner by the medians, and sooner in every round; tokens 2 to 17 and the reply's rate are worse in every round.
  The loss is this change's and not PR 2533's: joined texts of 16000 rows reply at 67.8 tok/s on main, 64.3 at 81533f27d and 64.5 at 76f92cea4, medians of 6 runs each.
  PR 2375 alone, without PR 2321, loses it too: tokens 2 to 17 take 260 -> 364, 312 -> 374, 329 -> 375, 292 -> 412 and 298 -> 465 ms in the table's order and its prompts read at 14 to 22% more tok/s, medians of 4 rounds.
  Main reads such a prompt in two passes, and its last pass of 1024 rows fills every layer's slots again; the one pass gives the slots its rows lay in back empty (read in the code), so the reply pulls 350 to 1020 experts more.
  Each of those costs the reply 0.11 to 0.19 ms, about the time of its load over the link, and from the reply's 17th token on both arms write at the same rate within 2%, so the loss does not grow with the reply.
- **Slower for several users without PR 2533 (issue 2382):** four prompts sent in the same moment gave their first token after 5.8 s at the mean, not 4.2, and were all done after 15.2 s, not 14.7 (2026-12-23, main 1d8771f2d, the same model and card, 3 runs each); a prompt that comes just too late is read in small pieces beside the replies that began sooner.
- **Left:** lands together with PR 2533, which repairs that; the gates of the head that lands; DeepSeek-V4.1-Flash's 16965-token prompt on four MI50s; issue 2722, the experts a reply finds on the card after a long prompt, of which PR 2807 on top of this stack repairs a part.
- **Gotchas:** a prompt under `--tensor-width` 2 or 4, or of a model whose own drafter is loaded, is still read in two or three passes (issue 2373).

### Several users beside a prompt read whole (2026-12-24, issue 2382, on PRs 2321 and 2375 and offload part 1)

- **Goal:** with experts in host memory, prompts and replies of several users share the device so that no expert is loaded once a prompt and no user waits for minutes.
- **Done:** prompts that wait together beside replies are read in one held pass where their rows fit in one.
  Prompts that come behind a held pass wait for it, join it or have it end at its next layer, whichever costs all requests the least time in sum by the server's own measured prices (`server::enter`, issue 2537).
  The passes let in beside a held one get a share of the device (`Scheduler::beside_share`).
  That share gives the replies half of their own rate, by the measured prices of their pass alone and beside a held one, and leaves the prompt at least a quarter; replies that verify drafts, and replies with no price yet, get half of the device.
  Every prompt sent after a reply's own last prompt pass formed is held to that share (`Request::read_at_`), and an idle server's first pass takes the prompts already on their way with it (`Scheduler::Coming`).
  A server whose replies verify `lookup` drafts holds its prompts too, its verify passes within a ubatch.
  So does one with an MTP block, whose context rows run a part at a time (`Model::draft_context`) and whose chains run between two layers of the held pass; a server with a block drafter holds none.
  A held pass takes only rows whose expert slots the replies do not pick themselves (`Model::pass_rows`), and the last 16 rows of a prompt count as its reply's rows in the experts' need.
  An idle job's pass ends at its next layer for a request that waits, a chat's short prompt included.
- **Checked:** `arch-deepseek4` whole under the address sanitizer at 9e85f3762, no report.
  A job's slice due on the CPU stage in the round that asks it to end computes 0 held steps there; with that check taken out it computes the slice's 32 (`arch-deepseek4`, two emulated cards and the CPU).
- **Measured (2026-12-25):** Qwen3.6-35B-A3B Q4_K_M at int8 under ROCm on one MI50, 8 GB of expert slots and the other experts in host memory, prompts of 630 rows and replies of 128 tokens unless named, the same texts in every arm and every reply's text equal.
  Each cell is main bbef1d333 -> 81533f27d, PRs 2375 and 2321 without this change -> 76f92cea4, with this change and PR 2534.
  Rows marked quiet are medians of 4 runs an arm in rotated order while no other job disturbed the host's memory, a reply's expert load taking 0.346 to 0.375 ms on each of the 12 servers; the other rows are medians of 2 to 6 runs.
  Done first, median and last are when the first, the median and the last user's reply is complete.

  | users | prompt tok/s | reply of all tok/s | each reply tok/s | first word mean s | first word worst s | done first s | done median s | done last s |
  |---|---|---|---|---|---|---|---|---|
  | 1 | 494 -> 680 -> 686 | 70.9 -> 70.5 -> 72.0 | 70.3 -> 70.0 -> 71.4 | 1.28 -> 0.93 -> 0.92 | 1.28 -> 0.93 -> 0.92 | 3.08 -> 2.74 -> 2.70 | 3.08 -> 2.74 -> 2.70 | 3.08 -> 2.74 -> 2.70 |
  | 2 at once (quiet) | 559 -> 353 -> 944 | 71.4 -> 55.4 -> 78.4 | 37.1 -> 42.0 -> 38.9 | 2.12 -> 2.56 -> 1.33 | 2.26 -> 3.58 -> 1.34 | 5.58 -> 5.15 -> 4.60 | 5.59 -> 5.64 -> 4.60 | 5.60 -> 6.16 -> 4.60 |
  | 4 at once | 626 -> 517 -> 1270 | 82.9 -> 65.5 -> 95.9 | 24.7 -> 24.8 -> 23.8 | 3.00 -> 3.57 -> 1.98 | 4.03 -> 5.09 -> 1.98 | 7.72 -> 6.76 -> 7.32 | 7.95 -> 9.03 -> 7.33 | 8.45 -> 9.37 -> 7.33 |
  | 8 at once | 620 -> 335 -> 1609 | 80.2 -> 55.3 -> 99.9 | 13.4 -> 13.5 -> 12.4 | 5.51 -> 7.87 -> 3.13 | 8.13 -> 15.1 -> 3.13 | 13.2 -> 9.78 -> 13.4 | 15.0 -> 18.4 -> 13.4 | 16.1 -> 20.2 -> 13.4 |
  | 4, 0.1 s apart (quiet) | 444 -> 303 -> 1010 | 52.8 -> 44.1 -> 60.8 | 16.7 -> 16.5 -> 15.1 | 3.78 -> 4.89 -> 2.34 | 5.38 -> 8.01 -> 2.49 | 10.7 -> 9.84 -> 10.9 | 11.3 -> 12.8 -> 10.9 | 12.3 -> 13.9 -> 10.9 |
  | 8, 0.1 s apart | 227 -> 272 -> 1286 | 47.3 -> 45.2 -> 64.9 | 10.8 -> 10.9 -> 8.05 | 9.72 -> 9.53 -> 3.57 | 21.6 -> 17.8 -> 3.92 | 15.3 -> 11.3 -> 19.7 | 20.5 -> 23.0 -> 19.7 | 24.9 -> 24.9 -> 19.7 |
  | 4, 1.5 s apart (quiet) | 271 -> 382 -> 376 | 50.0 -> 59.5 -> 58.7 | 38.6 -> 35.2 -> 35.6 | 2.92 -> 1.65 -> 1.72 | 4.79 -> 2.10 -> 2.20 | 3.59 -> 4.13 -> 4.02 | 10.1 -> 8.52 -> 8.53 | 11.4 -> 9.56 -> 9.61 |
  | 8, 1.5 s apart | 337 -> 360 -> 371 | 54.8 -> 59.0 -> 60.2 | 26.0 -> 18.2 -> 20.4 | 4.85 -> 2.30 -> 2.56 | 8.82 -> 3.50 -> 4.41 | 3.54 -> 4.10 -> 4.32 | 16.3 -> 16.4 -> 15.9 | 19.9 -> 18.3 -> 18.1 |
  | 7, one more 0.3 s later | 567 -> 356 -> 1468 | 84.7 -> 58.7 -> 107 | 15.7 -> 14.2 -> 13.2 | 5.96 -> 7.39 -> 3.39 | 8.59 -> 13.9 -> 3.43 | 11.7 -> 9.18 -> 13.0 | 14.4 -> 17.2 -> 13.0 | 15.5 -> 19.1 -> 13.0 |
  | 4, 4 more 0.3 s later | 660 -> 436 -> 1474 | 89.6 -> 65.9 -> 112 | 15.5 -> 14.0 -> 13.9 | 5.09 -> 5.87 -> 3.27 | 7.33 -> 11.3 -> 3.42 | 11.5 -> 7.57 -> 12.6 | 13.6 -> 15.1 -> 12.6 | 14.6 -> 17.1 -> 12.6 |
  | 4, 0.1 s apart, replies of 1 token (quiet) | 823 -> 575 -> 875 | - -> - -> - | - -> - -> - | 2.82 -> 2.94 -> 2.09 | 2.96 -> 4.38 -> 2.68 | 2.69 -> 1.91 -> 1.61 | 3.06 -> 3.04 -> 2.24 | 3.06 -> 4.38 -> 2.88 |
  | 8, 0.1 s apart, replies of 1 token | 970 -> 539 -> 1184 | - -> - -> - | - -> - -> - | 4.40 -> 5.61 -> 3.22 | 4.77 -> 9.35 -> 4.06 | 3.27 -> 2.23 -> 1.57 | 4.87 -> 6.18 -> 4.25 | 5.20 -> 9.35 -> 4.26 |
  | 4 replies of 512 tokens, a 1678-row prompt beside them (quiet) | 62.7 -> 415 -> 415 | 37.9 -> 37.8 -> 37.9 | 11.7 -> 13.1 -> 13.2 | 6.41 -> 2.01 -> 1.46 | 26.8 -> 4.05 -> 4.04 | 44.7 -> 40.0 -> 39.4 | 45.4 -> 40.9 -> 39.4 | 50.9 -> 42.9 -> 41.7 |
  | 1, 16000 rows, 128 tokens (quiet) | 1379 -> 1599 -> 1604 | 63.1 -> 60.8 -> 61.0 | 62.6 -> 60.3 -> 60.5 | 11.6 -> 10.0 -> 9.97 | 11.6 -> 10.0 -> 9.97 | 13.7 -> 12.1 -> 12.1 | 13.7 -> 12.1 -> 12.1 | 13.7 -> 12.1 -> 12.1 |
  | 1 with 16000 rows, 1 with 100 near its end (quiet) | 1269 -> 1346 -> 1376 | 57.8 -> 43.3 -> 48.2 | 31.8 -> 28.5 -> 30.5 | 7.12 -> 6.42 -> 6.37 | 12.0 -> 12.0 -> 11.0 | 16.2 -> 15.3 -> 14.8 | 16.4 -> 15.5 -> 15.1 | 16.5 -> 15.8 -> 15.4 |
  | 1, 16000 rows, 256 tokens | 1393 -> 1594 -> 1607 | 68.1 -> 64.5 -> 64.7 | 67.8 -> 64.3 -> 64.5 | 11.5 -> 10.0 -> 9.95 | 11.5 -> 10.0 -> 9.95 | 15.2 -> 14.0 -> 13.9 | 15.2 -> 14.0 -> 13.9 | 15.2 -> 14.0 -> 13.9 |

- **Measured (2026-12-26) for the whole stack on the tree it lands on:** 2f0063a2c -> 5e8b049b9, which holds PRs 2375, 2321, 2673 and this change, the same model at int8 under ROCm on two MI50s, medians of the rounds in turned order with every reply's text equal: 14 rounds from 11 jobs for the host rows, 8 rounds from 4 jobs for the cards rows, and 4 rounds from 2 jobs for the cards rows marked 4r.
  Prompts have 630 rows and replies 128 tokens unless named; beside the prompt of 1678 rows the replies' rate is what the four of them write until its first token.
  "Host" is 8 GB of expert slots with the other experts in host memory, "cards" the whole model on the cards.

  | users | experts | prompt tok/s | reply of all tok/s | each reply tok/s | first word mean s | request mean s |
  |---|---|---|---|---|---|---|
  | 1 | host | 580 -> 650 | 61.1 -> 64.4 | 60.6 -> 63.9 | 1.09 -> 0.97 | 3.19 -> 2.97 |
  | 4 at once | host | 743 -> 1186 | 80.7 -> 122 | 27.2 -> 30.3 | 2.53 -> 2.11 | 7.35 -> 6.20 |
  | 4, 0.1 s apart | host | 663 -> 993 | 66.3 -> 98.4 | 21.7 -> 24.5 | 2.66 -> 2.39 | 8.62 -> 7.57 |
  | 4, 1.5 s apart | host | 366 -> 422 | 61.5 -> 76.3 | 29.5 -> 50.8 | 1.84 -> 1.39 | 6.70 -> 3.99 |
  | 4 replies of 512 tokens, a 1678-row prompt beside them | host | 585 -> 566 | 16.9 -> 53.9 | 4.2 -> 13.5 | 2.87 -> 2.97 | 30.1 -> 27.3 |
  | 1, 16000 rows | host | 1444 -> 1610 | 59.6 -> 59.1 | 59.2 -> 58.7 | 11.1 -> 9.94 | 13.3 -> 12.2 |
  | 1 with 16000 rows, 1 with 100 near its end | host | 1405 -> 1546 | 87.8 -> 89.3 | 47.4 -> 50.9 | 6.28 -> 5.73 | 8.96 -> 8.22 |
  | 1 (4r) | cards | 2288 -> 2611 | 135.1 -> 134.4 | 134.0 -> 133.3 | 0.28 -> 0.24 | 1.22 -> 1.19 |
  | 4 at once | cards | 2868 -> 3103 | 319 -> 319 | 93.2 -> 90.3 | 0.69 -> 0.61 | 2.08 -> 2.01 |
  | 4, 0.1 s apart | cards | 2449 -> 3154 | 258 -> 289 | 85.7 -> 87.3 | 0.51 -> 0.38 | 2.04 -> 1.85 |
  | 4, 1.5 s apart (4r) | cards | 528 -> 529 | 94.3 -> 94.0 | 133.4 -> 133.3 | 0.28 -> 0.26 | 1.23 -> 1.22 |
  | 4 replies of 512 tokens, a 1678-row prompt beside them (4r) | cards | 2304 -> 2398 | 90.6 -> 71.5 | 22.7 -> 17.9 | 0.73 -> 0.70 | 6.59 -> 6.61 |
  | 1, 16000 rows | cards | 2925 -> 2922 | 125.9 -> 125.8 | 124.9 -> 124.8 | 5.47 -> 5.48 | 6.49 -> 6.50 |
  | 1 with 16000 rows, 1 with 100 near its end | cards | 2852 -> 2887 | 199 -> 208 | 117 -> 119 | 3.02 -> 3.01 | 4.12 -> 4.07 |

  Slower with the whole model on the cards: while a 1678-row prompt is read beside four replies, the replies write at 90.6 -> 71.5 tok/s together, in 4 of 4 rounds, and their longest gap goes from 167 to 182 ms.
  That lasts the 0.7 s of the prompt, about 4 tokens a reply; over their whole length the replies write at 310.9 -> 309.7 tok/s.
  The arm without this change has the same, 71.9 tok/s, so it comes from the changes below this one.
  Slower with experts in host memory: the prompt beside four replies has its first word later in 9 of 14 rounds, while those replies' longest gap falls from 572 to 102 ms at the median.
  After 16000 rows the reply's first 16 gaps take 336 -> 366 ms, in 13 of 14 rounds, as issue 2722 has it, and PR 2375 alone has the same, 340 -> 362 ms; the tokens after them are not slower.
  With 100 rows beside the 16000, the replies fell to 73.8 and 74.9 tok/s in the two rounds of one job, where every token of both replies was slower alike, 43 to 44 tok/s a reply in place of 50 to 52.
  The same shape of job run a third time gives 89.0 and 87.3 -> 89.9 and 90.9 tok/s, so the loss was that job's and not the program's.
- **Which PR gives what (2026-12-26):** the same model and two MI50s with experts in host memory, medians of 4 rounds from 4 jobs in turned order, texts equal: 2f0063a2c / with PR 2375 / with PRs 2321 and 2673 too / with this change too.
  A step counts as slower where its median is worse, and it is worse in at least 3 of 4 rounds by more than two builds of the same code differ; the rule was written before the runs.

  | users | prompt tok/s | reply of all tok/s | each reply tok/s | first word mean s | longest gap ms |
  |---|---|---|---|---|---|
  | 1 | 580 / 656 / 656 / 652 | 61.1 / 64.5 / 64.3 / 65.1 | 60.6 / 64.0 / 63.8 / 64.6 | 1.09 / 0.96 / 0.96 / 0.97 | 69 / 30 / 30 / 30 |
  | 4 at once | 740 / 1237 / 933 / 1188 | 79.5 / 99.8 / 98.6 / 124 | 26.6 / 28.4 / 28.1 / 30.8 | 2.54 / 1.75 / 2.30 / 2.10 | 1241 / 903 / 451 / 70 |
  | 4, 0.1 s apart | 659 / 533 / 688 / 994 | 65.5 / 58.3 / 70.1 / 98.6 | 21.6 / 19.6 / 21.7 / 24.5 | 2.67 / 2.72 / 2.61 / 2.39 | 1353 / 630 / 1017 / 74 |
  | 4, 1.5 s apart | 370 / 462 / 423 / 421 | 61.9 / 73.3 / 73.8 / 76.2 | 29.4 / 33.3 / 42.9 / 51.1 | 1.80 / 1.01 / 1.31 / 1.39 | 260 / 471 / 770 / 50 |
  | 4 replies, a 1678-row prompt beside them | 591 / 716 / 569 / 567 | 16.6 / 14.2 / 54.3 / 54.0 | 4.2 / 3.6 / 13.6 / 13.5 | 2.84 / 2.35 / 2.95 / 2.96 | 586 / 633 / 221 / 94 |
  | 1, 16000 rows | 1448 / 1627 / 1628 / 1605 | 59.8 / 59.7 / 58.9 / 58.9 | 59.4 / 59.3 / 58.5 / 58.4 | 11.1 / 9.83 / 9.83 / 9.97 | 28 / 50 / 51 / 50 |
  | 1 with 16000 rows, 1 with 100 near its end | 1407 / 1557 / 1554 / 1552 | 88.3 / 78.4 / 78.0 / 90.2 | 47.7 / 45.1 / 47.4 / 51.6 | 6.29 / 5.52 / 5.53 / 5.64 | 171 / 395 / 351 / 58 |

  PR 2375 gives one user's prompt its speed, and alone it slows the replies of users 0.1 s apart and those beside a long prompt.
  PRs 2321 and 2673 keep the replies beside a long prompt going, 14.2 -> 54.3 tok/s, and take 716 -> 569 tok/s from that prompt; prompts sent at once fall from 1237 to 933 tok/s, in 3 of 4 rounds, until this change.
  This change gives users who come together theirs, 70.1 -> 98.6 tok/s for 4 users 0.1 s apart, and takes the longest gap of every cell with several users under 100 ms.
  It costs a single prompt of 16000 rows 1628 -> 1605 tok/s, in 3 of 4 rounds.
  With 100 rows beside those 16000 the replies' first 16 gaps take 311 -> 422 ms, in 4 of 4 rounds (2f0063a2c 586), and the first word comes after 5.53 -> 5.64 s at the mean.
  With the whole model on the cards it is slower than the step below it in two cells: 4 prompts sent at once are read at 3138 -> 3060 tok/s, in 3 of 4 rounds (2f0063a2c 2864), and beside the prompt of 16000 rows with a user of 100 near its end the replies write at 254 -> 207 tok/s together, in 4 of 4 rounds, each at 129 -> 119, and the last is done after 6.50 -> 6.59 s; 2f0063a2c gives 194 tok/s, 116 and 6.70 s there.
- **PRs 2375 and 2321 without this change are slower than main for users who come together:** 2 at once have their prompts read at 559 -> 353 tok/s, 8 at once at 620 -> 335, so they land with it only.
- **Slower than main:** each reply's own rate where four or more users write at once, 10.8 -> 8.05 tok/s with 8 users 0.1 s apart and 26.0 -> 20.4 with 8 users 1.5 s apart, since all of them write from the start.
  With 8 users 0.1 s apart the first user is done after 15.3 -> 19.7 s, since all end together, and the median one after 20.5 -> 19.7 s.
  A user with 100 rows who comes near the end of a prompt of 16000 leaves the two replies at 57.8 -> 48.2 tok/s together, each at 31.8 -> 30.5, and both are done sooner, the last after 16.5 -> 15.4 s.
- **Slower than without this change:** the last of 8 users who come 1.5 s apart has its first word after 3.50 -> 4.41 s.
- **One run of five was slow:** 4 users 0.1 s apart had the first reply done after 15.9 s in place of 10.9; an expert load took 0.448 ms on that server and 0.346 on the others, and none of the 4 quiet runs repeats it, 10.9 to 11.0 s.
- **Beside another server:** a second server that streams its own experts on another MI50, on the same PCIe root complex or on another one, changes nothing for 4 users 0.1 s apart: each reply writes at 15.1, 15.2 and 15.1 tok/s alone, near and far, and the last is done after 10.9 s in all three, medians of 3 runs each.
  One of these nine servers was slow from its first request, which read at 151 tok/s in place of 525 to 530, and priced a prompt's wave at 2.11 ms in place of 1.19 to 1.23.
  It read the first user's prompt apart from the other three, so the first word came after 1.0 to 4.6 s in place of 2.2 to 2.5, each reply wrote at 22.9 tok/s in place of 15.1, and the last was done after 10.94 s in place of 10.88.
- **One user:** a chat of four turns is level with the stack below in every turn, and what it gains over main is PR 2375's.
  After a prompt of 16000 rows a reply of 128 tokens writes at 62.6 -> 60.5 tok/s and is done after 13.7 -> 12.1 s.
  The loss lies in the reply's first 16 tokens, 316 -> 410 ms, and is PR 2375's (issue 2722).
- **DeepSeek-V4.1-Flash-1214 MXFP4 from disk (2026-12-25):** int8 under ROCm on four MI50s, layer split, 200 GB of expert slots asked for, a container of 20 GB, prompts of 300 rows and replies of 64 tokens, the same three programs, medians.

  | users | runs | prompt tok/s | reply of all tok/s | each reply tok/s | first word mean s | first word worst s | done first s | done median s | done last s |
  |---|---|---|---|---|---|---|---|---|---|
  | 4, 1.5 s apart | 3/3/3 | 8.56 -> 8.43 -> 8.56 | 2.45 -> 2.02 -> 3.25 | 1.25 -> 0.89 -> 1.30 | 117 -> 105 -> 120 | 136 -> 142 -> 136 | 176 -> 185 -> 164 | 181 -> 186 -> 174 | 183 -> 188 -> 178 |
  | 3+1 | 3/3/3 | 10.7 -> 9.87 -> 11.3 | 5.67 -> 2.47 -> 4.54 | 1.41 -> 1.02 -> 1.44 | 99.5 -> 92.3 -> 89.5 | 110 -> 122 -> 104 | 141 -> 158 -> 130 | 141 -> 159 -> 132 | 143 -> 161 -> 136 |
  | one | 3/3/3 | 8.49 -> 9.69 -> 10.0 | 3.33 -> 3.39 -> 3.43 | 3.27 -> 3.33 -> 3.37 | 35.3 -> 30.9 -> 29.9 | 35.3 -> 30.9 -> 29.9 | 54.6 -> 49.8 -> 48.6 | 54.6 -> 49.8 -> 48.6 | 54.6 -> 49.8 -> 48.6 |

- **DeepSeek, better than main in all 3 runs, the runs of the two not overlapping:** 4 users 1.5 s apart write at 2.41 to 2.48 -> 3.08 to 3.27 tok/s in all and have the first reply done after 171 to 177 -> 158 to 167 s.
  With 3 users at once and one 2 s later the first word comes after 93.5 to 102 -> 69.0 to 90.2 s on average, the first reply is done after 137 to 154 -> 111 to 130 s and the last after 138 to 160 -> 113 to 136 s.
  One user's prompt reads at 8.23 to 8.75 -> 9.57 to 10.1 tok/s and the reply is done after 52.8 to 55.7 -> 48.1 to 50.4 s, which the stack without this change gives too in 2 of its 3 runs.
- **DeepSeek, inside the spread and no gain:** the prompt rate of 4 users 1.5 s apart, 8.51 to 8.81 -> 8.29 to 8.87 tok/s, and when the median and the last of them are done, 178 to 185 -> 172 to 183 s for the last.
  With 3 and 1 users the prompt rate, 9.64 to 12.2 -> 11.3 to 15.6 tok/s, and the replies' rate in all, whose median falls 5.67 -> 4.54 tok/s while main's own runs lie at 2.33, 5.67 and 5.67 and this change's at 4.53, 4.54 and 5.59.
  Each reply's own rate is level: 1.22 to 1.26 -> 1.27 to 1.30 tok/s, 1.41 to 1.50 -> 1.42 to 1.44 and, for one user, 3.27 to 3.41 -> 3.30 to 3.45.
- **DeepSeek, slower:** 4 users 1.5 s apart have their first word after 113 to 118 -> 115 to 123 s on average, 2 to 5 s later in each of the 3 runs, and after 99.2 to 108 s without this change.
- **Left:** the gates at the head that lands, the replies' 254 -> 207 tok/s beside a prompt of 16000 rows with the whole model on the cards, and a test for the order in which replies that are owed time go before a prompt that is due.
- **Gotchas:** a cell of the price table needs three passes at its width before it has a price, so a prompt sent right behind the replies' first tokens is read with the replies at half of the device.
  The replies pay for the prompt: beside one of 17k tokens a reply writes about a quarter slower than on main, and its first word comes in about a third of the time.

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
  - Copies of the likely next expert ahead of a step free their place sooner (issue 2223).
  - A log line for a device that can give nothing up (issue 2230); a `.routes` file found beside a model must not ask for every slot (issue 2241).
  - A server's pass that fills the lent slots to the last one with a held prompt and its replies has run on the small file alone (`held_beside`, on the CPU): 136 held rows and one reply took 233792 bytes where the plan counted 43072 until `lends_rows` asked for both, which lends for up to 132 rows there.
  - ROCm `frames_in_place` and `lands` are measured on gfx906 alone and on for every AMD card; nothing has run the pulls on an NVIDIA card.
- **Gotchas:** a run on fewer experts in memory reads the disk in every step, so two arms compare only in one state of the disk, with equal ids, and with the peak of the whole process beside the speed.
  On Vulkan the system refuses a direct read into the expert ring's mapped memory (`EFAULT`, seen on one MI50 under RADV on ZFS, and again on this tree), and `ReadQueue` takes that piece through its window (issue 2259). `read-queue` holds it through the reader's fault hook; a device test with expert stacks of 544 KB reaches the system's own refusal on that card (the record of land-20261223d), and the suite's smaller stacks do not.

### The Vulkan matrix tiles at 16k (2026-12-25, branch docs/tile-16k-record, issue 2505)

- **Goal:** the Q8_0 tile and the dense Q4_K tile, defaults on an R9700 under Vulkan, are held at 16k tokens to limits of their own path against file-exact HF, on raw text and on a sampled chat reply of Qwen4-35B-A3B's released files.
- **Done:** both files are within every limit on every input, and the tiles stay defaults by the gate they landed under ([PRECISION](PRECISION.md), The Vulkan matrix tiles at 16k, gives the rule, the limits and the scores).
  Each file's limits were computed from HF arms that round exactly what the tiles' path rounds, and committed before the probed runs were scored; the runs were taken on R9700s at main e0b9b4593, with every product counted by its path.
  The least headroom is on Q8_0's chat mean, -0.04406 of 0.06263.
  `cal16_round.py` rounds the arms, `chat_reply.py` samples the chat reply, and `reference-consumer` derives every limit again from the arms.
  On prompts of 2,005 and 16,323 tokens the tiles read 16 to 30% faster than the float tile ([DEVICE-TUNING](DEVICE-TUNING.md), The default matrix tiles against the float tile on the R9700).
- **Checks:** a change of tests, tools and docs, so no runtime gate; it lands by fast-forward.
  No hosted runner has an R9700, so the runs against the limits are a hand check ([TESTS](TESTS.md), Real-model checks by hand).
- **Left:** a chat input made as [PRECISION](PRECISION.md), The chat input of the 16k check, asks, for this path and the default one: HF reads this block's sampled reply at 0.15 and 0.17 of the raw input's mean NLL, under the 0.5 asked for, so it is a record and no qualified chat check.
  Q8_0's logit error and both of Q4_K's calibrated errors are larger than plain F16's, so neither tile meets all of Calibrated defaults.
- **Gotchas:** HF's sums depend on its thread count: at 8 threads no target of Q4_K_M's `raw` keeps the NLL it has at 6.

### The 16k chat input of Qwen4-35B-A3B (2026-12-26, branch fix/chat-prompt-generation-tag, issue 2939)

- **Goal:** a chat input made as [PRECISION](PRECISION.md), The chat input of the 16k check, asks, on which the matrix tiles' path and the default path are then held.
- **Done:** `tools/chat_depth_input.py` failed on Qwen4's template, whose `{% generation %}` tag jinja2 does not know, and now renders the tag's body as Transformers does; `reference-consumer` holds it to a text Transformers 5.26.0.dev0 rendered.
  Both prompts were tried on the released Q8_0 file and neither qualifies.
  All 8 seeds of prompt 0 end before id 16,383, and the reference reads prompt 1's fit reply at a mean NLL of 1.0066 against 2.4088 on the raw input, 0.418 where the band asks for 0.5 to 2.
- **Checks:** a change of a tool, its test and docs, so no runtime gate; the test runs on every hosted job that runs the suite with `--require-tools`, which install jinja2 for it; without jinja2 it is skipped, or fails under that flag and under `--gate`, as numpy's checks do.
- **Left:** the input stays "not qualified"; what follows is decided on issue 2939.

### A failed expert load ends the requests it touched (issue 3035, PR 3038, branch fix/expert-fault-owner)

- **Goal:** no reply and no kept history holds rows computed from experts that never came, and a request whose rows are whole goes on.
- **Done:** `Backend::faults` counts a device's ring faults apart from the ring, `Model::rows_lost` asks it beside the lost sums at every width and on every device of a pass, `Model::whole` tells a sequence whose rows are proved, and `Scheduler::recover` is the one place that ends or spares a request; `server-passes-cpu`, `expert-tier` and `gpu-core` plant it.
  On the server stack a pass that reads such rows alone neither ends for the prompts behind it nor is joined (`Scheduler::enters`), which `arch-deepseek4` plants, and the cause of a fault that `settle_rows` empties is named on stderr.
  On MI50s `backend-vulkan`, `backend-rocm` and the suite's `server` component pass on both backends, on one card and on a split of two by layers, and Qwen3-0.6B Q8_0 gives main's greedy ids on the CPU, Vulkan and ROCm.
  A probe outside the tree (PR 3038) makes one expert load come 2.6 s late in a server on Vulkan, with the synthetic routed model on MI50s, 90 loads in turn:

  | Program | Cards | Requests ended with an error | Of them requests the late load was not for | Replies that ended as if right with other ids |
  |---|---|---|---|---|
  | the change | 1 | 0 | 0 | 0 |
  | the change | 2 by layers | 0 | 0 | 0 |
  | the server stack without it | 2 by layers | 82 | 40 | 14 |

- **Left:** the timing round against main on Qwen3.6-35B-A3B with experts in host memory, whose table goes into PR 3038 and the landing's record.
  PR 2322's late loads read a history again at `recover` in place of the error.
- **Gotchas:** a fork with a state of its own from host memory counts as unproved until its first row is read, so behind a fault such a request reads its unproved rows again alone, as a prompt whose chunks retired unread does; only a request whose pass alone faults ends, or a job that lost rows. A prompt's chunk is proved as a later one ends, so its last few chunks are read again and not the prompt. No test has a fault beside a restore from host memory that is still landing (issue 3086). A failed submission on an earlier stage's device is still asked of the output device alone (issue 3052).

### A tensor group's sum that gives up while requests are served (issue 2440, step 1 landed with land-20261225)

- **Goal:** no reply and no kept history holds rows of a sum that gave up; first with an error, then by reading again.
- **Done:** step 1: `Collective::gave_up` is true for good on the CPU's stand-in, ROCm, CUDA and Vulkan, `Model::rows_lost` compares it where rows are read or kept, and the scheduler ends the active requests with an error; a history kept before its last slice is done stays unchecked, with its copies, until that slice is done, and no pass waits for it; `server-passes-cpu`, `gpu-core`, `backend-rocm` and `backend-vulkan` plant it.
  - `given_up_then_cancelled` cancels from inside the planted sum: its cancel from another thread came too late 12 times in 12 on the hosted Intel macOS runner, and its sums lay before the first whole block, where no history is kept.
- **Left:** step 2 (active requests read again from row 0 without an error), step 3 (what is left of copies in host memory and on disk) and step 4 (the group joined anew).
  Reply speed lost on Vulkan tensor groups with the stack that holds step 1, cause open (issue 2502): one user on four cards 202.3 -> 197.2 tok/s and 8 users on two cards 670.3 -> 654.4 tok/s, in the record of land-20261225 ([STATUS-2026-12](STATUS-2026-12.md)).
- **Gotchas:** room taken from a history whose slice is still queued waits for that slice, as on main (`Model::reset`).

### Experts ranked by what the running requests pick (2026-12-22, issue 2223, PR 2287)

- **Goal:** the experts on the cards and in host memory are those the next steps need, so a mixture larger than both reads fewer from the disk, prompt and reply alike.
- **Done:** each running request's picks count apart (`ExpertTier::Turn`), from its prompt to its end, on the host and in the cards' tables; an expert's need is each request's share of its picks plus the chance that the next request picks it, over the rows of replies that pass between two requests' ends, which starts from a routing profile's texts (version 2 of the file) and learns from each request that ends, one without a reply too ([expert_tier](src/backends-expert_tier.md), One need).
  A profile of version 1 is still read, and the load says in one line that it lacks its texts.
  A chat's next message in `chat` and `serve` starts from a quarter of the picks of the request it goes on from, ended or running (issue 2314), and a running request counts in the next request's chance as its end will leave it, so a reply leaves the frames of its chat's rare experts alone.
- **Checked:** expert-tier and placement on the CPU, and `backend-rocm`'s step, expert-frames, twins and land on one MI50; every one of 24 faults planted in the ranking on the host, and those planted in the cards' tables on Vulkan and ROCm, fails a test.
  The device test passes on one MI50 under Vulkan too.
  Of the compiled `f32` kernels only `llmx_expert_mark`, `llmx_expert_look`, `llmx_expert_lend` and `llmx_expert_keep` differ from main's, and none spills or takes scratch (PR 2287 gives the instruction counts).
  `placement` runs its short build with 6 unstated slots a layer in place of 5: with each request's row of picks in a layer's state the plan that holds half of the experts takes 207744 bytes in place of 179552, and the build 5 slots a layer short keeps 15 slots instead of 8, too many to cut a held pass's rows (measured).
  On NVIDIA targets sm_70 to sm_120 the four keep no local memory and spill nothing, where `llmx_expert_mark` had a stack of 72 bytes.
  `Model::reset` lets the ended request's picks go, so a repeat of `bench`, a window of `perplexity` or a new prompt on a used sequence starts as a new history (`arch-deepseek4`, which failed before it).
  In the server a request that pauses and reads its history again stays the one request it was; before that repair three requests with one pause counted as four (`arch-deepseek4`, measured).
  A request ends only by its caller and starts where its history runs none; no row says any more that one begins (`Model::begin`, `Model::reread`). The server's three callers of `Model::reread`, a failed restore and a disk proof that fails or restores its base, are held by `arch-deepseek4` (issue 2330).
  That test fails with any one of its rules taken out: the picks of a running request, of a paused one, the same images, and an idle job that takes and keeps none; `chat-template` fails where a first message "hi" would name the chat of "hi there".
- **By replay alone (calculated, DeepSeek-V4.1-Flash, 923 experts in host memory, four cards, no card has run it), a chat's second message, main -> this change with a profile of version 2:** 28 prose texts read their prompt from disk with 247 -> 165 experts and reply at 6.27 -> 6.78 tok/s, 68 chat texts 368 -> 271 and 4.24 -> 4.60, 39 code texts 449 -> 401 and 5.13 -> 5.28; a profile of version 1 is level with main.
  One case is slower: on a fresh server, chat A, then chat B, then A again. That prompt reads 3025 -> 3192 experts (+5.5%, at worst +21%; one card +3.0%) and replies 10% faster.
  Prompt and reply together, 31 chats on four cards at 9.5 ms a prompt read and 11.5 ms a reply read: a reply of 64 tokens 41.4 -> 41.9 s (worst chat +9.5%), of 128 tokens 54.1 -> 53.4 s (+4.6%), of 256 tokens 79.5 -> 76.5 s (+2.0%, 1.3 s, 3 of 31 chats slower). On one card at 11.5 ms a read 256 tokens take 259 -> 234 s and no chat is slower.
- **With no file given it is level with main** (measured, DeepSeek-V4.1-Flash-1214 MXFP4 at int8, four MI50s over ROCm as a layer split, a 20 GiB container beside 16 GiB of ZFS cache, `llmx serve`, three new texts one after another, two rounds each, 24 December), main -> this ranking alone:

  | text (prompt, reply tokens) | prompt tok/s | reply tok/s | first word s |
  |---|---|---|---|
  | code chat (311, 128) | 5.32 -> 5.27 | 4.43 -> 4.43 | 58.4 -> 59.0 |
  | German prose (666, 64) | 12.20 -> 12.28 | 4.82 -> 4.98 | 54.6 -> 54.2 |
  | long chat (3944, 64) | 24.75 -> 25.53 | 3.85 -> 3.69 | 159.3 -> 154.6 |
  | all three, seconds | 272.3 -> 267.8 | 58.1 -> 58.4 | |

  Up to 2048 rows a prompt is one step, which leaves the experts it picked most on the card in both, so both pull the same experts, 6196 and 5974 in the prompts and 2915 and 1139 in the replies.
  The long chat's reply is a small real loss: its cards pull 1572 and 1570 experts on main and 1617 and 1637 here, while its prompt pulls 16898 and 16896 against 16293 and 16281.
  Main's counts outlast a request, so a reply like the ones before it finds its experts still there; here a request that ended leaves only its part of the next one's chance.
- **Left:** a chat with a long prompt after other texts, with no file given, against main on the cards, which decides whether this ranking is the default there; the speed on one card and a second mixture; a rule without a fitted number for a chat that comes back after another (issue 2323).
- **Gotchas:** requests past the 63 with a row of picks of their own share row 0; a held prompt's picks count from its first row.
  At a close the picks the host has not heard yet (issue 2324) add their request's share but not their part of the next request's chance, which needs a kernel change.
  Without copy back, the mean of pulls has not seen the next reply's after a long reply that pulled nothing, so that one's experts get frames only after some ten rows of pulls.

### DeepSeek-V4.1-Flash-1214 real-file gate (branch docs/dsv41-real-file-gate, docs only, issue 1214)

- **Goal:** the 1214 file's correctness gate as decided on 2026-12-15: Part A, the layered check with float64 per-op bounds, and Part B, llmx against the reference's own one-ulp noise with limits frozen before llmx is scored (docs/DEEPSEEK4.md section 5 item 3, docs/PRECISION.md, Released files whose reference parts from itself).
- **Done:** the rule, the prompts, the frozen limits and the run of 2026-12-16, which failed Part A on issues 1495 and 1518; and the run on main 56dedb985 of 2026-12-22 with those fixes and 1572's, where Part B passes and Part A has four rows over in one op, the attention's input (docs/DEEPSEEK4.md section 5.1).
- **Left:** the four rows, for which no fault of llmx is found and no bound is changed; the project owner's decision whether a rounding-only op's reference error is its worst over a fixed list of F32 orders; the commands in docs/TESTS.md once the reference tool's calibration, scorer and op replay land.
- **Gotchas:** a flip found by pushing an input by 1e-5 relative is within reach of almost every attention row over its bound, so a row is excused only when the op meets its bound with llmx's own codes forced; a compiler change alone moves llmx's largest logit error from 4.89 to 3.28.

### Mistral 5 reads images (2026-12-25, branch nemotools/stack on the landing stack, issue 2519)

- **Goal:** the `nemochonk` text model takes the Pixtral tower's rows, held to the reference over whole prompts with images.
- **Done:** `ModelPlan::text_position_images` under the vocabulary's `[IMG]` ([VISION](VISION.md), section 14); the reference's prompts with images (`tools/nemochonk_reference.py --images`), whose ids equal mistral_common 1.13.1's; the `nemochonk` component's image checks; `--image-rows` in the file reference.
  The server finds each image's run by its rows (`Api::render_starts`), so two images side by side stay two for reuse and for a cut to the context; before, a follow-up of such a turn reused nothing.
  The component also runs the image prompts over two CPU backends as a layer split, as a tensor group of two and as two stages of groups, held to the same bounds.
  On the published Nano file on the CPU at f32, one question about `photo-300x200.png` (122 positions) is within 3.35e-3 of the file reference's logits, its top-1 at 122 of 122, and the reply's first 48 tokens, still reasoning, describe the picture rightly.
  A model on device backends alone had dropped where its tensors lie in the file, so the encoder's break rows could not be read and every Mistral 5 image was refused on a card; `GGUFModel::release_payload` now keeps the places (found on a Radeon VII through Vulkan, CTest `gguf-shards`).
  On the Radeon VII through Vulkan the `nemochonk` (its image checks included), `image`, `vision` and `chat` components pass on the tiny files; the Nano file has not run on a card.
  The CPU suite passes on Linux (57 components, `baseline` skipped without its model).
  The published Nano file describes the same photo rightly through `serve` on the CPU ([IMAGES](IMAGES.md), Through the server).
- **Left:** int8 and f16 on MI50s, the same question with its error against the reference; the drafter's acceptance after an image.
- **Gotchas:** the MTP block reads `[IMG]`'s embedding at every image row, and the file's template keeps a text before its image where mistral_common puts the image first ([NEMOCHONK](NEMOCHONK.md), The vision tower).
  A plan with `text_position_images` never feeds picked ids on the device (`passes.hpp`, `history.hpp`), so a later `embeds_fed` for Nano would be off for every file; the condition should then ask whether the sequence holds images.

### Mistral 5 tool calls and reasoning in serve (2026-12-25, branch nemotools/stack on the landing stack, issue 2520)

- **Goal:** `serve` takes tools for Mistral 5, reads its calls, and gives its reasoning apart from the reply.
- **Done:** `ToolFormat::bracket` and `chat::Brackets` in `src/inference/chat.hpp`, chosen from the template's text; tags are read by token, and a request's control-token text is plain (`ModelPlan::literal_text`), both as mistral_common 1.13.1 does. The template's renders equal its encoder's text on the ten conversations compared.
  A think token after a reply's first call is dropped, as mistral_common drops it, and a template that splits a message at `[/THINK]` answers 400 to a request holding that text (docs/SERVER.md).
  Beside a picture, an `[IMG]` typed in the question, in a call and in its result reads as text (component `nemochonk`).
  The whole `server` component passes on the Radeon VII through Vulkan, its three checks that send signals skipped on Windows.
  The published Nano file calls a tool through `serve` on the CPU and answers from its result ([API](API.md), Tool calls).
- **Left:** the same tool call and the server component on MI50s.
- **Gotchas:** on `/v1/chat` a client's text has lost its tokens, so a tag it spells is read as the tag; mistral_common asks for call ids of nine letters or digits, which the template does not render, so llmx keeps its own ids.

### Even layer split with all experts on the CPU (2026-12-25, branch fix/split-host-experts-even, issue 2072)

- **Goal:** `--cpu-moe` without expert slots gives every card its share of the layers, as it does with slots.
- **Done:** `split_layers` ranks a split by the most on-card expert layers of any device and then by the most layers of any device, before drafters and bytes, in two searches where the host runs experts, and a dense layer no longer counts as an on-card expert layer (`Footprint::off_card`).
  Before, a drafter beside the head or a few dense layers in front let one card take most of the layers.
  `placement` (`host_ffn_balances_on_card`) holds both cases and fails on main.
- **Left:** one timing round on four MI50s with `--cpu-moe --expert-cache 0` against the base. No gain is expected on equal cards, whose stages run in turn; it shows that nothing got slower.
- **Gotchas:** cards with expert slots, the default where they fit, were even before and do not change.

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

### DSpark's head over the drafts asked for (2026-12-25, branch draftahead6/head-rows on perf/draft-price-fastest)

- **Goal:** a DSpark draft of DeepSeek-V4.1-Flash costs what the drafts asked for cost: the output head ran over all 5 rows of the block at every `--draft-max`.
- **Done:** the head, its gather and the Markov picks run over the longest chain's rows a sequence; the block's stages run whole as before, and the other drafters' code is unchanged.
  `dspark_head` (`llmx-arch-deepseek4-test --dspark`, run by the suite's `deepseek4` component; CTest alone does not reach it) drafts at every pair of chain lengths, one sequence and two together, and holds the head's rows and the drafts to the whole block's.
  It fails on the old code (`chains of 1 and 0 drafts run the head over 5 rows`) and passes on the new one, 16782 checks.
- **Left:** the time of a draft (12.5 ms measured before, about 7 ms calculated), the text and tok/s of generate and of 1 and 4 served requests on MI50s, one DFlash or MTP drafter for no slowdown, review and landing.
- **Gotchas:** a batch runs the head over its longest chain for every sequence.
  A chain now takes longer the deeper it is: one request's price holds a chain's time for each depth, while several requests' holds one time for a block at the depths taken lately (`PassCost::block`).

### The suite's components beside each other (2026-12-25, branch suitepar1/jobs on suitepar2/server-ms, main f4275474b)

- **Goal:** the whole suite in a fraction of its serial time on one machine, with every component, verdict and skip kept.
- **Done:** `run_tests.py --jobs N` runs each component in a process with a temporary directory and, on Linux, a share of the CPUs of its own, N at once and the longest first, default 1 (docs/TESTS.md, The skip rule).
  A run without exactly its own verdict, or with an exit status other than the verdict's, fails; `perf` with its floors runs alone and a tensor width above 1 is refused.
  The `skips` component holds the runs, their verdicts, the lone run, the temporary directories and the stop.
- **Gate (tests only, CPU, a four-CPU container on a busy host, no models):** at dabe9beb0, the same tests before the rebase, `--jobs 4` ran the 59 components in two jobs, since the first ended at its time limit after a 45 minute build.
  57 passed, `baseline` skipped without its model, and `deepseek4` failed once at its one-minute wait for a server's files on disk; run again with its files in memory it passed in 712 s, and its C++ test passed on disk and in memory.
  The 41 components of the second job took 723 s against 1835 s added up, with `deepseek4` alone 720 s of it, at a host load of 72 to 96; a planted failure of `version` ended the run red.
- **Left:** moving `tools/landing_gate.py --shards` onto `--jobs`, which would balance its parts by what each really takes.

### Vulkan replies under --profile by queue (2026-12-26, branch fix/vulkan-queue-plan-flip on main f4275474b, issue 3077)

- **Goal:** explain two starts of 41 on an MI50 that replied 17% slower for their whole life.
- **Done:** the loss is the cost of the timestamps of `bench --profile` on the compute family's queue, 3.0 us a launch against 0.3 on the graphics family's; without the flag every queue plan replies at the same rate on Qwen3-0.6B Q8_0, Qwen3-0.6B-FP8 and Qwen3-8B Q8_0.
  docs/DEVICE-TUNING.md (What --profile costs on each Vulkan queue) has the table and the past records it touches, docs/VULKAN.md the rule. No code changes, and the queue plan's limits stay.
- **Left:** the cost of the stamps in a tensor group or a layer split, and of the profile on ROCm, is not measured.
- **Gotchas:** two profiled runs compare only where their `queue:` lines agree.

### Kernel plan: follow-ups

- **Goal:** every backend chooses each faster kernel by a row of the kernel plan, with the generic path as its twin (`docs/src/backends-kernel_plan.md`).
- **Done:** F1 to F12 landed; their blocks are the records headed Kernel plan in [STATUS-2026-12](STATUS-2026-12.md), F10 step 4 was decided as no row (issue 1343), and F11 is the plan's description in that page.
- **Left:** issue 1519, `llmx_hc_entry_row` takes a row (since PR 1681 its check reads the shape line); issues 1184 and 1745, a fusion or a fold set by what ran before (PR 1746 for 1184); issue 1423, `rows_staged:3` to `rows_staged:5` without a model caller; issue 1494, the attention tile's row counts in `shapes.glsl`; issue 1329, the gfx942 spill.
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
