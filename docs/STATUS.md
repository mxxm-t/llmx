# llmx - Development Status

This page holds the status table, the active feature blocks and the working rules.
The records, each change's block as it landed or was measured and each landing stack's record, are in a file a month: [2026-09](STATUS-2026-09.md), [2026-10](STATUS-2026-10.md), [2026-11](STATUS-2026-11.md), [2026-12](STATUS-2026-12.md).

## Status table

| Feature                                  | Status   |
|------------------------------------------|----------|
| A reserved context makes its argmax rows ahead, not in `begin_pass` beside a recording stage (issue 4527) | Built; left: the two-card count of calls on a card another thread owns, the landing gates |
| `--phases` of `bench` runs only the phases it names (issue 4433) | Done; one timing check on a card is open (issue 4446, block below) |
| The four-head sparse builds merge two heads between two barriers (issue 3379) | Built, and timed on one MI50 and one RTX 4090 (The four-head sparse builds merge two heads between two barriers, below) |
| A proved history's room takes no only copy (PR 4349, issue 4347) | Done ([record](STATUS-2026-12.md)) |
| A picture is encoded once (PR 3252, issue 3251) | Done ([record](STATUS-2026-12.md)) |
| ROCm on Windows loads without the wait for settled memory (PR 2560, issue 2535) | Done ([record](STATUS-2026-12.md)) |
| Q8_0's thin routed kernel stays inside its weight (PR 4145, issue 4135) | Done ([record](STATUS-2026-12.md)) |
| The routed stream's private words may be read back at any type (PR 4030, issue 4006) | Done ([record](STATUS-2026-12.md)) |
| Busy times of slots taken while they are read (PR 4318, issue 4317) | Done ([record](STATUS-2026-12.md)) |
| `rocm-isa` fails an argument request outside a kernel's own body (PR 4365, issue 4362) | Done, a test only ([record](STATUS-2026-12.md)) |
| A tensor group's graph execs are not counted twice in the fit (PR 4307, issue 4271) | Done ([record](STATUS-2026-12.md)) |
| A stage with a group's time gone is not timed short (PR 4316, issue 4314) | Done ([record](STATUS-2026-12.md)) |
| The fused MoE step for IQ2 experts (PR 4260, issue 1271) | Done for one row; 2 to 8 rows are issue 4286 ([record](STATUS-2026-12.md)) |
| Kernels of a mixture-of-experts pass ask for all their argument lines at once (PR 4015, issue 3914) | Done ([record](STATUS-2026-12.md)) |
| `rocm-isa` fails a kernel that loads past its arguments (PR 4213, issue 4080) | Done, a test only ([record](STATUS-2026-12.md)) |
| The BF16 router step on 32-lane waves (PR 3892, issue 3448) | Done ([record](STATUS-2026-12.md)) |
| Q4_K and Q6_K rows of 3 to 8 columns on MI50 (PR 2957) | Done ([record](STATUS-2026-12.md)) |
| A found `.routes` file leaves the slots as they are (PR 4330, issue 2241) | Done ([record](STATUS-2026-12.md)) |
| `backend-rocm` compares the 256-wide prompt tile of 32 rows on an R9700 (issue 4361) | Done ([record](STATUS-2026-12.md)) |
| backend-rocm's landed reads hold on a card whose queues the driver stops (issue 4328) | Done, a test only ([record](STATUS-2026-12.md)) |
| A prompt is read beside two replies on two stages (PR 3016, issue 3014) | Done ([record](STATUS-2026-12.md)) |
| A Q4_K block's term is rounded one way on Vulkan (PR 2559, issue 2557) | Done ([record](STATUS-2026-12.md)) |
| Vulkan buffers at offsets every device allows (PR 2522, issue 2180) | Done ([record](STATUS-2026-12.md)) |
| Copy rings close behind the fences and with no call listed (PR 3567, issues 3158 and 3167) | Done ([record](STATUS-2026-12.md)) |
| Q8_0 grouped row precision (PR 3805, issues 1171 and 1199) | Done ([record](STATUS-2026-12.md)) |
| Prompt attention of 256-wide heads on an R9700 (PR 3761, issue 3755) | Done ([record](STATUS-2026-12.md)) |
| The matrix unit for 256-wide prompt heads on an R9700, under `--numerics relaxed` (PR 3877, issue 3755) | Done ([record](STATUS-2026-12.md)) |
| Vulkan's paired prompt tile tests a token once a row (PR 3543, issue 3467) | Done ([record](STATUS-2026-12.md)) |
| IQ1_M's routed prompt streams stay inside their weight block (PR 4028, issue 4099) | Done ([record](STATUS-2026-12.md)) |
| A tagged sum and its close without host memory (PR 4058, issue 3283) | Done ([record](STATUS-2026-12.md)) |
| A layout's score counts its chunk passes once (PR 3025, issue 2476) | Done ([record](STATUS-2026-12.md)) |
| Three replies beside a prompt read whole mostly keep one way of going (PR 3998) | Done ([record](STATUS-2026-12.md)) |
| A prompt's last rows go in the next chunk's turn (PR 2932, issue 2919) | Done ([record](STATUS-2026-12.md)) |
| Prompts of every integer weight type on the gfx12 matrix unit (PR 2668, issue 2273) | Done ([record](STATUS-2026-12.md)) |
| Q8_0's expert prompts on the gfx12 matrix unit (PR 4207, issue 2352) | Done ([record](STATUS-2026-12.md)) |
| A KV budget that narrows the prompt passes is said (PR 4254, issue 3674) | Done ([record](STATUS-2026-12.md)) |
| The split merge takes its last splits in one step (issue 3851) | Done on gfx906; the other targets are issue 3936 ([record](STATUS-2026-12.md)) |
| A cancelled write to the disk cache flushes nothing (issue 3994) | Done ([record](STATUS-2026-12.md)) |
| The cache types in the matrix-paths line (issue 3873) | Done ([record](STATUS-2026-12.md)) |
| The packed Q4_K step's shared activation is compared with the generic step's (PR 4043, issue 1532) | Done ([record](STATUS-2026-12.md)) |
| Decode attention over 2048 tokens launches a split of every head before the next split (issue 3532) | Done on gfx906; the other targets are issue 3968 ([record](STATUS-2026-12.md)) |
| Shared arrays declared at the width they are read at (PR 4032, issue 4006) | Done ([record](STATUS-2026-12.md)) |
| Q4_K and Q5_1 expert prompts in byte planes on the MI50 (issue 1496) | Done on gfx906 ([record](STATUS-2026-12.md)) |
| The exact row block builds a loop for each count of prompt rows (issue 3237) | Done ([record](STATUS-2026-12.md)) |
| The held rows' host memory in the commit a Windows load asks for (issue 4171) | Done; not run on Windows, where two cards on ROCm would show it ([record](STATUS-2026-12.md)) |
| The module layout tool compares programs of different module counts (issue 4003) | Done, tools only ([record](STATUS-2026-12.md)) |
| A pull's quant with a dash, and a model beside its vision encoder (issue 4054) | Done ([record](STATUS-2026-12.md)) |
| A Mistral 5 image after its texts, in the publisher's order (issue 2528) | Done ([record](STATUS-2026-12.md)) |
| A route head's device buffers in the fit (issue 3858) | Done ([record](STATUS-2026-12.md)) |
| Vulkan cuts a wide dispatch by push constant in one place (issue 3714) | Done ([record](STATUS-2026-12.md)) |
| Launches no plan row decided are in the kernel record (issue 3820) | Done; the CUDA plan twin has not run on a card ([record](STATUS-2026-12.md)) |
| The shared gated row waits for its scalar cache invalidate on gfx12 (issues 3900 and 1962) | Done ([record](STATUS-2026-12.md)) |
| A start on cards another process uses (issue 2980) | Done on ROCm under Linux; the refusal has not met a second llmx on a card, which needs the owner's word (issue 2312); Vulkan, CUDA and Windows are issue 2994 ([record](STATUS-2026-12.md)) |
| A refused take of a tensor group's sum told as what it is (issue 3759) | Done ([record](STATUS-2026-12.md)) |
| The linked check and a failed resume say more (issues 2261 and 2383) | Done, tests only; the cause of issue 2383 is not known, so it stays open ([record](STATUS-2026-12.md)) |
| A tensor group's sums under Mesa's submit thread (issue 3840) | Done: the group sums by fences; checked by hand on MI50s ([record](STATUS-2026-12.md)) |
| A softmax router of one row in one launch (issue 1271) | Done on ROCm; the issue's other parts stay open ([record](STATUS-2026-12.md)) |
| The shared gated row reads its parts' heads and its gate in whole loads (issue 3395) | Done; the issue's other items stay open ([record](STATUS-2026-12.md)) |
| The padded copies of F32 matrices on Vulkan are in the fit again (issue 3987) | Done ([record](STATUS-2026-12.md)) |
| `placement` removes its files as it reads (issue 2734) | Done, tests only ([record](STATUS-2026-12.md)) |
| A tagged batch given up behind a pending one (issue 3757) | Done: it waits for the member's batch before it signals from the host; checked by hand on MI50s ([record](STATUS-2026-12.md)) |
| A tagged sum whose recording throws (issue 2677) | Done: its collective stays listed and the chunk flush goes on again; checked by hand on MI50s ([record](STATUS-2026-12.md)) |
| A copy ring shut by a refused stream says so (issue 2990, point 2) | Done; point 1, two backends of one process on one card, is open ([record](STATUS-2026-12.md)) |
| Four small faults (issues 2355, 3078, 3250 and 3663) | Done ([record](STATUS-2026-12.md)) |
| A copy still being made gives its host memory to a better one (issue 3169) | Done ([record](STATUS-2026-12.md)) |
| Q4_K prompt group boundaries in the ROCm plan test (issue 1532) | Done, tests only; the issue stays open ([record](STATUS-2026-12.md)) |
| Execs retired without host memory (issue 3283, place 1 of 4) | Done on ROCm and CUDA ([record](STATUS-2026-12.md)) |
| A Vulkan ticket given up without host memory (issue 3283) | Done: the room for it is made before a ticket is taken ([record](STATUS-2026-12.md)) |
| One name for a device in every message (issue 3193) | Done: notes, refusals and `/v1/health` name a device as `--device` does ([record](STATUS-2026-12.md)) |
| `backend-rocm`'s test builds with ROCm's clang (issue 3482) | Done, checked by hand, since no hosted job builds it so ([record](STATUS-2026-12.md)) |
| Q8_0 held row dispatch at each span boundary (issue 1532) | Done, tests only; the issue stays open ([record](STATUS-2026-12.md)) |
| A failed stage while a prompt's slices are in flight before and after it (issue 3882) | Done: the request ends alone and the server goes on ([record](STATUS-2026-12.md)) |
| Keys and values on different memory channels (issue 3634) | Done: on an MI50 with ROCm a layer's values lie half a channel period past its keys; Vulkan is not measured ([record](STATUS-2026-12.md)) |
| A shorter split search over many devices (issue 3586) | Done: sets of devices and runs of layers that cannot win are left out ([record](STATUS-2026-12.md)) |
| Experts on the host start without the wait for settled memory (issue 2535) | Done where memory coming back could not change the plan; repacks that fit only in part (issue 3739) still wait ([record](STATUS-2026-12.md)) |
| The commit of expert slots and copies on Windows (issue 3718) | Done: a load asks for what fills the devices after the fit too ([record](STATUS-2026-12.md)) |
| Lists of a pass wider than a slot of the argument ring (issue 3684) | Done on ROCm and CUDA ([record](STATUS-2026-12.md)) |
| Launches of a row each past 65535 rows (issue 3688) | Done on ROCm and CUDA ([record](STATUS-2026-12.md)) |
| One cut for the routed products' launches past 65535 rows (issue 3700) | Done on ROCm and CUDA; index scores of more rows are refused by name ([record](STATUS-2026-12.md)) |
| Vulkan dispatches past the device's workgroup counts (issue 3693) | Done: a larger dispatch is cut into pieces ([record](STATUS-2026-12.md)) |
| A wait on a device that does not end is told (issue 3106) | Done: a log line after 120 s, and `/v1/health` answers 503 until it ends ([record](STATUS-2026-12.md)) |
| DeepSeek-V4.1's Engram tables in Q8_0 and Q6_K (issue 1318) | Done, tests only ([record](STATUS-2026-12.md)) |
| Windows starts that failed on full cards (issue 2956) | Done: the fit asks the system for the commit a load lacks before the cards are filled and gives it back allocation by allocation; the default cache stays whole ([record](STATUS-2026-12.md)) |
| The wait for settled memory beside lookup tables (issues 2535 and 2554) | Done: tables and split are planned at the first reading and at empty devices, and the fit waits only where the two differ; a server's automatic KV budget and repacks that fit only in part (issue 3739) still wait ([record](STATUS-2026-12.md)) |
| `backend-cuda` on cards before sm_80 and on wide ones (issue 3678) | Done, tests only: no FAIL line on an RTX 2080 Ti, 4090 and 5090 ([record](STATUS-2026-12.md)) |
| Output that cannot be written (issue 3702) | Done: every command ends with status 1 and one error line when standard output took none or only part of its text ([record](STATUS-2026-12.md)) |
| The `server` component's check of the connection limit under load (issue 3791) | Repaired, tests only: the readiness poll's place could still count while the check opened its 18 connections, so the 18th was refused and the next client found a free place, in 13 of 18897 starts on a loaded machine; the check now replaces what is refused until the server holds 18 |
| The test servers' ports (issue 3795) | Repaired, tests only: every server a test starts listens on `--port 0` and the test reads the port from the server's own log, where `common.free_port` found one, closed it and handed it on, so another program could take it first; 4 of 43371 starts under load failed to bind. On the old tests a port taken in between gives the failed bind 3 times of 3, or another test's server in place of the test's own; two servers at once now hold two ports. `server`, `chat`, `cli` and `flags` pass on the CPU; the hosted run covers Windows. |
| GGUF files that write all four axes (issue 3857) | Repaired: the reader drops trailing axes of one past the second, so ggml-org's Q8_0 file of Mistral 5 Nano, whose expert stacks are `[768, 4096, 512, 1]`, no longer stops as an incompatible tensor layout; `gguf-validation`, `arch-nemochonk` and component `nemochonk` hold it |
| Vector registers parked in accumulator registers (issue 3670) | Done, tests only: `rocm-isa` counts them as spilled on gfx908, gfx90a, gfx942 and gfx950, where the compiler's spill counts leave them out; two held kernels park some on gfx908 today, `llmx_attention_rel_tile` 2 and `llmx_hc_mix_q8c` 3, and stay listed until they are repaired |
| CTests `weight-rows` and `rocm-isa` at their limits on busy machines (issue 3640) | Repaired, tests only: 120 s and 1200 s in place of 30 and 600; alone they take 14 and 289 s, and beside a load of 75 to 98 both ran out of time with no wrong value |
| `rocm-isa` reads all 13 ROCm targets (issue 3661) | Done, a test only: gfx1101, gfx1102, gfx1150 and gfx1200 and their rows are held too; each target is read in a process of its own and each code object once, so 13 targets take 160 s in 4 processors of the build machine at a load of 47 to 52, where the form before took 740 s at a load of 42 to 56 and 1362 s at 82, past the 1200 s limit |
| server-resume's prompt cancelled before its state (issue 4396) | Repaired, tests only: the prompt is cancelled as its first pass retires, on the scheduler's thread, so a test thread that runs late no longer lets it read on to its state |
| server-resume's failing proof beside a reply (issue 2485) | Done, tests only: the reply beside the proof writes until the proof has ended, so a pass holds both whatever the machine's speed |
| The proxy test's refused connections on Windows (issue 3449) | Repaired, test only: `docker/deploy/test_stack.py` takes an abort or a reset without a byte before it as the proxy's refusal, as Windows reports a close over unread bytes; an answer still fails |
| A block drafter's candidate rows in the fit (issue 3715) | Repaired on ROCm, CUDA and Vulkan: the head rows `matmul_at_ids` gathers for a DSpine or DFlash2 drafter were made after the start on cards the fit had filled; they are priced now for every sequence with a mark, 320 KiB each with Qwen3.8-27B's DSpine and at most 16 MiB, and further sequences take turns ([GPU backend](src/backends-gpu.md)). Checked by `gpu-core` and `placement` on fake devices; the device checks `dspine ops` run with the landing's card suites |
| The `placement` test's own waits (issue 3556) | Repaired: its fits read their fake devices' memory without the 250 ms between two reads, of which the main thread slept 107.2 s in a run of 144.2 s; reads, checks and the 240 s limit are unchanged |
| Comments and pages that name a file its function has left (issue 3446) | Done, no change of code: after the file splits of issue 1359 the comments, the assertion texts and the pages name the file a body stands in now, and `ffn_on_host` is defined in `model/place_request.hpp`, which declares and calls it |
| The gated delta rule without its always-false flag (issue 3401) | Done, no change of results: a block's first token takes its decay and `m` without a test in `delta_rule.comp`, since `have_m` was cleared at the end of every block and set nowhere else. `gated_delta_rule` of `kernels/f32_streams.h` lost it too, with no change of code: the ROCm code objects of all 13 targets and the CUDA kernels of all 8 are those of the base |
| Compiled kernels of a change held to main's by one tool (issue 3498) | Done, tools and tests only: `tools/code_compare.py` compares generated SPIR-V, where an empty list fails, and CUDA kernels compiled from two commits ([tests](TESTS.md)); `code-compare` holds its planted cases in the suite. cicc reads one process number in every run, since it writes the number into int16's symbol names on sm_70 and sm_75, where main's two texts of one state differed and the unit was VOID |
| One owner for the small copies in `kernels/int16.gpu` (issue 3401) | Done, no change of results: `row_of` finds a routed call's row on plain rows and on tile copies, `RowProj` holds the projection's pick for it and for the planar MXFP4 quad rows, and Q4_0 and IQ4_NL load their 18-byte block through `NibbleRaw` ([page](src/backends-gpu.md)). The routed streams of Q4_0 and Q5_0 share `HalvesDecode`, with every ROCm code object that of the base. Every ROCm code object is that of the base. On CUDA `llmx_q4_k_place8_1` has the base's instructions in another order or other registers on sm_70, 75, 80, 100 and 120, and a few prompt tiles differ from compile to compile, which the base's do as well |
| Qwen 3.5 files with merged tensor pairs (issue 3442) | Done: `blocks::merged_runs` ([page](src/model-arch-blocks.md)) reads `attn_qkv_gate` and `ssm_beta_alpha` for qwen35, qwen35moe, qwen4exp and sensenova_loop, with a split file's bits; the suite's `qwen35` and `tensor-split` hold it on hosted runners. The merged rows of two public files, a 0.8B in BF16 and a 4B in F16 whose value heads are tiled, are those of their Hugging Face safetensors in the order read here. On MI50s over ROCm the two components pass, `tensor-split` at width 2, and Qwen3.5-0.8B gives equal logits, 128 greedy ids and kernel records from a split file on the program before the change, the split file and the merged file. Its Q8_0 file on one MI50 at f16 reads a 2048-token prompt at 9988.9, 9972.5 and 9980.1 tok/s and replies at 424.7, 422.9 and 423.5 (before, split, merged). A 16384-token prompt read at 6936.1, 6764.6 and 6937.1 in the first run, where split missed its line of -2.0% with -2.47% for a cause not known, and at 6642.5, 6648.4 and 6639.1, then 6606.9, 6591.0 and 6589.1, in a repeat of two blocks with the disk held, which pass. The repeat missed its line of 1.0% scatter in the second block (split 1.10%, merged 1.28%); the reviewer counts the cell as passed, since the scatter is common to all three arms. No Vulkan card run was made: the landing wave runs `qwen35` and `tensor-split` on one MI50 with its own Vulkan program. |
| One owner for the mixers Qwen 3.5 and Qwen4 share (issue 3401) | Done, no change of behaviour: `arch/qwen_mixers.hpp` ([page](src/model-arch-qwen_mixers.md)) holds the keys, tensors, tensor-group split and Hugging Face names both modules repeated; `arch-qwen35`, `arch-qwen4exp` and `tensor-split` reach them |
| One owner for curl's status and body reads, the direct I/O unit and the end of a copy to host memory | Done: `read_curl` ([hub](src/hub.md)), `direct_granule` ([reader](src/format-file_reader.md)) and `Model::hand_out` ([histories](src/model-history.md)) replace two copies each; a range of blocks copied through a `Defer` now carries its images as the page says, which nothing read yet; `hub-transport`, `format-output` and `image-prompt` hold them |
| One owner for the operand and overlap checks of both sparse attentions (issue 3414) | Done, no change of results: `op_checks.hpp` ([page](src/backends-op_checks.md)) checks the sizes, views, allocations and overlaps the CPU, the GPU core and Vulkan each repeated, and each backend keeps the limits of its own kernels. The answers that differed are one: bad sizes are refused without views too, a view of no rows is refused on Vulkan, and an offset whose bytes wrap is refused on ROCm and CUDA, and in the sink form on Vulkan too. `backend-errors` and `gpu-core` hold them, and `backend-rocm` and `backend-vulkan` on a card: each refuses 125 bad calls and passes on one MI50, as does `sparse-attention`, and the test commit fails on the CPU, the GPU core and Vulkan. The compiled kernels of ROCm, CUDA and Vulkan are byte equal to the base's |
| Vulkan's integer tile reads MXFP4 weights from the file's bytes (issue 3357) | Done ([record](STATUS-2026-12.md)): no weight copy in a pass and 256 MiB less scratch a card on integer-tile devices; Qwen3-0.6B MXFP4 at f16 on one MI50 reads a prompt of 2716 tokens at 5456.0 tok/s, before 5329.2, with equal texts |
| One owner for checks and steps the backends repeated (issue 3401) | Done, no change of results: the tail convolution's and sparse attention's checks stand in `op_checks.hpp`, the gate mix's and the convolution list's steps in `Backend`, the plan record's rows in `kernel_plan.hpp` and the submit of one timeline value in `vulkan_queue.hpp`. One refusal went: Vulkan no longer refuses a sparse attention of no rows whose tail or gate form has no buffer, as no other backend did |
| One owner for what the vision towers read and check alike | Done; the one change is that the Pixtral tower refuses an `image_std` of zero as the others do: `arch/vision_tower.hpp` ([page](src/model-arch-vision_tower.md)) holds what four modules repeated; `arch-qwen3vl-vision` and the suite's `vision` hold the refusals and the rows |
| CTest `gpu-core` at its 60 s limit on busy machines (issue 3559) | Done, tests only: no hang in 305 runs; the fake device cleared 64 MiB of pinned blocks for every device a check makes, and now gives such pages back untouched ([tests](TESTS.md)), with every size and check as before: on a loaded host processor time fell from 17.8 to 3.4 s, peak memory from 1413 to 266 MiB and the runs over 60 s from 16 to 0 of 45 (medians, old and new beside each other) |
| CTest `gpu-core` blind to a halved device clear and to a repack budget never applied (issue 3605) | Done, tests only: the fake device hands out memory that is not zero, new buffers must read as zeros to the last byte, and matrices alike are repacked under budgets around their price ([tests](TESTS.md)); of 14 planted faults the old test told 2 and the new one tells 13, the last, a second clear of a group's host memory, changing no byte; processor time 4.2 s before and after (medians of 58 runs each beside the other) |
| Hosted checks near their time limits (issue 3276) | Done, tests only: the CPU jobs run CTest, the suite and `build.bat`'s checks in jobs beside each other, and `arch-deepseek4 --gguf` runs in four parts, its long case of cut passes as four; a CTest that takes 70% of its limit is a warning on the run ([CI](CI.md)); the same for a whole job and for a suite component is left |
| The hosted HF and macOS jobs in less time (issue 4256) | Done, tests only: the HF job builds `llmx-suite` in place of all 113 programs and is two jobs, `baseline` with the two checks on the Q8_0 and every other component; the Mac's `deepseek4` component has a job of its own; and `ctests` leaves the suite's programs to the `suite` job (`llmx-outside-suite`). Measured, run 52604036441 before and 52656553178 after: HF 111 min to 48 and 48, macOS suite 73 to 34 and 35, macOS CTest 65 to 58 ([CI](CI.md)) |
| The suite job's program list held to the tests (issue 3259) | Done, tests only: `dead-code`'s `program` check fails on a program a suite component names that `llmx-suite` does not build, and on one it builds that none names ([tests](TESTS.md)), so it is seen in seconds and not in a hosted run |
| The prompt tiles' other Vulkan modules held to the module checks (issue 4294) | Done, tests only: `vulkan-float-controls` takes the 8 modules of `lanes_module` and the 4 of `run_tests_module` beside every kernel's own, so their form for buffers bound below their data (`place_module`), their float controls and their exact forms are checked without a device ([tests](TESTS.md)) |
| Names Windows' headers define refused in the sources (issue 4297) | Done, tests only: `dead-code`'s `windows` check fails on `near`, `far`, `ERROR` and the like in the C++, and on `min(`, `max(`, `small` and `hyper` where a source has read their macro, which stopped the Windows build of two landings ([tests](TESTS.md)). Its one finding was `tests/prefill_placement.cpp`, which read the whole `windows.h` before `backend.hpp`'s `small`, in a template that test never makes; it defines `WIN32_LEAN_AND_MEAN` now |
| The Vulkan tile split check runs both shader sources on a device with exact forms (issue 4283) | Done, tests only: there `attention_tile.comp` and `attention_tile_lanes.comp` round differently, so `vulkan-lifetime` holds each to its own first run, whichever the profile takes; before, only the profile's ran. The call is also cut into pieces of two tiles: a piece of one never reaches the paired rows of `attention_tile.comp`, so no cut ran them before ([tests](TESTS.md)) |
| CTests `http` and `hub-transport` on a Windows PC whose network path joins HTTP chunks (issue 2353) | Done, tests only, no fault of llmx: on that PC three chunks written back to back reach the client as one, from a plain socket without llmx's code too, and no byte is lost. `http` now has its client read each chunk before the next is written and compares the body alone of a stream written back to back. An urgent byte arrives there as normal data, so its handler reads to the client's end before it closes; that `serve` closes without doing so is issue 3383. The 43 handles come once, when `CreateProcessW` is first given a missing program and Windows loads `combase.dll`, and none come with 10 more; `hub-transport` counts from after that launch. A server that holds its chunks back, a thread handle left open and a pipe left open by a refused launch each fail them there. |
| A note behind the unfinished `Loading tensor data: N%` (issue 3854) | Done: `cli::PercentLine` owns the plain progress row and is the notes' live line during a load; `cli-output` holds a note between two percents to a row of its own |
| One rounding for a Q2_K block's term on Vulkan (issue 2558) | Done: `k23_term` is `precise`, as `k45_term` is ([kernel notes](VULKAN.md)), and `vulkan-float-controls` holds its modules too. On one MI50 (RADV) Qwen3-0.6B Q2_K gives main's bytes at f16 and f32, through the row kernel and the tile, and `q2-k` at f16 is within 0.00005 of HF; no speed was measured, as RADV compiles the same expressions, spills and instruction counts as before |
| A pass's slots on the device's own alignment (issue 2525) | Done: `Backend::slice_alignment` gives the bytes an arena's slots start on, 64 or a Vulkan device's coarser storage alignment, and the fit prices the same; no card of the pool is coarser than 64. Left on the issue: the shifted module against the old copy, and the load on a 16-byte card, both untimed |
| BF16 prompts of any length on the MI50 (issue 3105) | Done: a build for each count of 1 to 8 rows in a prompt's last block; Qwen3-8B reads 14 tokens at 120 to 226 tok/s on one MI50 ([tuning](DEVICE-TUNING.md)) |
| `gpu-core` under ThreadSanitizer (issue 3342) | Done, no report and no failed check: the fake device takes its locks, and the wait for freed memory goes by `Api::Clock` |
| Every compiled target waits for the build's own facts (issue 3476) | Done: CTest `build-info-order` holds it, and the generated `config.hpp` has no fallback |
| The lower side of a read's bound (issue 3325) | Done, test only: `server-resume` holds a read past the time its rows take to at least half of that time, on a CPU backend that sleeps 1 ms a row ([tests](TESTS.md)); it stands on PR 3182's change |
| Replies lost when a client sends more than its request (issue 3383) | Done: `http::Lingering` closes every connection of `serve`, the sending side first and what the client still sends dropped until it pauses for 2 s, takes longer than a body may (issue 3664) or has sent 64 MiB, on its one thread as fast as it comes, so no place or connection thread waits; CTest `http` and the suite's `server` hold it on hosted runners ([server](SERVER.md)) |
| The expert tier's directed cases as three CTests (issue 3356) | Done, tests only: `expert-tier`, cut at its 60 s on a hosted Windows runner with a slow disk, runs as `expert-tier`, `expert-tier-waves` and `expert-tier-ring` side by side ([tests](TESTS.md)), each with 180 s, and names each case as it starts; every case and check is kept. `late_copies_back_hold_the_file`, the longest, made a reader with its threads and 1 MB of ring for every wave and now uses them again; the swing cases' 5.7 s are waits between the budget's readings. No case writes a file of more than 9 MB, so none got smaller. |
| Random sequences against the expert tier's record (issue 2498) | Done: CTest `expert-tier-random` ([tests](TESTS.md)) runs 62 fixed seeds in about 5 s; 16 planted faults of the kinds the tier has had are each found, one of them by no directed check. It found one fault, now repaired: a pass's room that the device refused named an expert again in the slot a close had moved it out of, so a later pull there counted it off its card. 3000 more seeds of 400 steps ran clean on Windows. |
| A row of logits with a NaN or nothing finite (issue 3332) | Done: the sampler refuses it by name, and `generate` and the request end with an error ([record](STATUS-2026-12.md)) |
| A NaN in the integer index kernels (issue 3950) | Done ([record](STATUS-2026-12.md)) |
| A prompt's own state beside paused cache jobs (issue 3247) | Done: `Cache::state_room` has one job give its checkpoint slot back for each slot the pass that keeps the state does not find; `server-resume` holds it. Measured on 29 Dec with Qwen3.8-27B Q8_0 at int8 with MTP on one R9700 through ROCm on Windows, `serve` with 14336 KV tokens and 4 checkpoint slots, 4 requests at once, 9 of the 13 prompts sent before, medians of 3 rounds, main e3d9fb647e against the change on it: replies 29.0 to 40.6 tok/s, prompt tokens read 12309 to 4885 of 19029, the 8142-token prompt's first token 66.57 to 0.64 s, and no reply differs. Another program hung on that card in all six runs, so the ratio of 1.40 counts and the tok/s are not to be set beside other days'. The cost: the longest wait of a short prompt went from 10.2 to 13.2 s. On one MI50 through Vulkan (main e9bec27eb0) nothing was gained, since main kept the state there; nor is anything where every prompt is new. |
| A cache job counted as started and not as there (issue 4306) | Repaired: the round sets the figures of the jobs now under the lock that counted the start, so no reading of `/v1/health` falls between; `server-resume` holds it. |
| A kept copy beside paused cache jobs (issue 4173) | Repaired: a request whose copy in host memory or message boundary lacks only a checkpoint slot has one paused job give its slot, where it read its whole prompt before; `server-resume` holds it. Measured on 31 Dec with Qwen3.8-27B Q8_0 at int8 with MTP on one R9700 through ROCm on Windows, `serve` with 6 seats, 2 checkpoint slots and 14336 KV tokens, a state the client makes: two paused jobs hold both slots, a seat is free and a 3200-token reply runs. Medians of 5 rounds of 3 chats with next turns of 2352 to 3076 tokens, PR 3249's f57455c432 against this change on it (744d1ad8a4): the next turn's first token 22.52 to 0.52 s, 0 to 2304 to 3008 of its tokens reused, the running reply 47.6 to 56.8 tok/s, and none of the 15 replies differs. Both programs also printed a line for each pass, a test's addition that changes no decision. Two earlier starts gave no figure (8 seats did not fit the card; the client missed the state). With 4 requests at once and 5 seats the state was never met, and there the change is level, 50.4 tok/s in both. A job in a pass keeps its slot, so the prompt is then read whole (issue 4192). |
| A history streamed from disk beside paused cache jobs (issue 4183) | Repaired: a read from disk straight to the devices that lacks only a checkpoint slot has one paused job give its slot, where it was refused and the prompt read whole; `server-resume` holds it. |
| A prompt's checkpoint that found no slot is said (issue 3989) | Repaired: `serve` logs it and counts it as `checkpoint_not_kept`; `server-resume` holds it. |
| Inputs past binary16's range at int8 (issue 2768) | Done: the half tiles form such a row's sums again from its F32 inputs, behind a loop that is no longer than without it on any ROCm or CUDA target ([DEVICE-TUNING](DEVICE-TUNING.md)), and `half_range` passes on an MI50. Measured there on ordinary int8 prompts, F16 weights are level with main and F8_E4M3 weights 0.3 to 0.6% slower, at three places of the kernels; the one launch behind a repair is 8 to 10% slower, as any launch after a long wait of the host is on main. Left: `half_range` and a timing on an NVIDIA card, where neither has run. It is held by `half_range` in backend-rocm and backend-cuda, by hand on an MI50 and an NVIDIA card, since no hosted runner has either. Vulkan's F8_E4M3 tile at int8 still rounds its inputs to binary16. |
| A prompt chunk that fails takes no other request with it (issue 2955) | Done: a pass that fails as it is formed has the round planned again (`form_round`), and `server-passes-cpu`'s `failed_chunk` holds it on one device and on a split, on hosted runners. |
| A read-ahead job's pass ends for a waiting request at any stage (issue 2482) | Done: such a pass that still pulls experts ends whichever device of a layer split it is at, and at once between two ([SERVER](SERVER.md), The service rule); `arch-deepseek4 --gguf` holds it on one device and at the last of two. On landing J the `server` component passed on an MI50 and ThreadSanitizer reported nothing. Its gain in tok/s on cards is not measured: in the card run of issue 4040 all weights were on the cards and no pass was ended |
| A stderr that takes nothing (issue 3064) | Done: `serve` queues its lines and a thread of its own writes them; `server` and `notes` hold it on hosted runners (record in [STATUS-2026-12](STATUS-2026-12.md)) |
| Signals to llmx as process 1 of a container (issue 3073) | Done: SIGTERM and SIGINT end any command there with 128 plus the signal, by a handler `main` sets for process 1 alone, and `serve` sets its own once it serves; `server` holds it for a server that loads, and the second SIGTERM for one that serves, where the machine gives a process namespace. The build containers give none and a hosted runner may not, so the component runs by hand on the rig in a container that does (`--security-opt seccomp=unconfined`). |

| `backend-rocm-sixteen` without copy engines (issue 2964) | Done, test only: its ranks share one card, where an upload above 16 KiB could stand behind another rank's sum, so each sequence's uploads end before its sums start ([ROCM](ROCM.md), Streams); by hand on an MI50, since no hosted runner has the card. |
| CPU dispatches on a busy host (issue 2800) | Done: the caller runs the parts no worker has begun; two CPU backends in one test program gain, a mixture with its experts on the CPU and a quiet Windows CPU are level ([record](STATUS-2026-12.md)) |
| The `deepseek4` component on a busy machine (issue 2860) | Done, tests only: each part of its `--gguf` run, which waits for the disk, may take an hour in place of 600 s, and a program that it or `common.run_process` ends at its limit fails with its last lines. |
| A read into a host frame is one call (PR 3145) | Done: a piece read around the file cache whose memory is in step with its pages took up to three reads one after another, its two ends apart, and now takes one `preadv` on Linux. MEASURED 2026-12-26 on the rig's system disk (ZFS, 128 KiB granule, 627 KiB a read): alone 1.45 ms before and 0.80 ms after, against 0.85 ms through the window, and seven at once 3.33 and 3.14 ms. `read-queue` counts the calls. |
| A pass reads the bytes a copy engine landed | Done: cached steps land experts with it; backend-rocm's `landed_reads` holds it, by hand on an MI50, since no hosted runner has the card. |
| `CpuBackend` objects on the tests' stacks (issue 4272) | Done: the counters of the kernel rows are one heap block a backend, 65,864 bytes an object before and 3,408 after (measured); `vision-ops` refuses to compile with one above 16 KiB |
| Kernel placement in the ROCm modules (issue 2439) | In progress: places alone move a reply by up to 8% on Qwen3-0.6B Q8_0 and 1.3% on Qwen4-35B-A3B Q8_0, and a block of kernels built into the modules did not land, since it slowed Qwen4 (block below); open is PR 3329, which places a step's kernels at load; a control gives main's host code a change's modules (`graft`, `tools/rocm_module_layout.py`; [DEVICE-TUNING](DEVICE-TUNING.md), Telling a small model's loss from its kernels' places); the change that adds kernels for streamed experts has no host cost by it; neither the launched descriptors' place nor the module's size, alone or together, makes a page slower. A reply step larger than the 32 KB instruction cache, Qwen3.6-35B-A3B's, gets no placement: the map of the cache fails its frozen test there, and no layout tried gave more than 1.3%, picked afterwards (issue 3756). `compare` tells a distance to constants from another instruction on every target the ROCm build has (issue 2566). `place` makes each kernel its copies lie over enter an illegal instruction, so a run that launches one stops and gives no result: a timing arm had a copy inside `llmx_rms_norm_16`, which its profile did not list |
| Range splits of the large host files (issue 1359) | Done: `server/cache_room.hpp`, `cache_disk.hpp` and `cache_donors.hpp`, `model/place_request.hpp` and `place_experts.hpp`, `cli/flags.hpp` and `usage.hpp`, `gpu/host_words.hpp`, `fences.hpp`, `device_memory.hpp` and `host_ring.hpp` hold whole definitions moved unchanged, each included where they stood. The Windows build's compiled code is the same by function before and after the splits: 9 objects, none changed. |
| Bodies of `GpuBackend` by concern (issue 1359) | Done: `gpu/repack_core.hpp`, `product_core.hpp`, `row_ops_core.hpp`, `hyper_core.hpp`, `attention_core.hpp`, `index_core.hpp` and `expert_core.hpp` hold 227 member bodies moved unchanged ([backends-gpu](src/backends-gpu.md)); the class keeps their declarations. The Windows build's compiled code is the same by function before and after the splits: 9 objects, none changed. |
| Split checks whose second stage held no layers (issue 2546) | Done: tensor-split gives its two groups of two an equal share of the layers each, and it and `split` fail when a stage holds none (`common.check_stages`); the dense, qwen3moe, qwen35, qwen35moe and qwen4exp fixtures pass with layers on both groups, so no fault of llmx was behind it |
| Sparse attention values tiles without scratch on gfx906 (issue 2530) | Null, no code changed: five bodies keep main's bits and none passes the timing rule on native rows; F32 rows reach the tiles only by flag or beside several DFly2 requests ([DEVICE-TUNING](DEVICE-TUNING.md), Bodies for the sparse values tiles without scratch on one MI50) |
| Kernel plan, F1 to F12 (`docs/src/backends-kernel_plan.md`) | Done; the plan's follow-up issues are open (Kernel plan: follow-ups, below) |
| A merged GGUF that says `split.count` 0 (issue 3130) | Done: `detail::split_info` reads it as a set of one, so the file loads whole, and `info` and a file `llmx-drafter-pack` writes from it hold no split keys; CTest `gguf-shards` holds it, and the suite's `reference-generator` holds the same reading in `tools/qwen4exp_file_reference.py`. |
| Free host memory on macOS (issue 2372) | Done: `core::system_memory_available()` reads the page counts, so a cache and the experts' tier are fitted there as on Linux; CTest `host-memory` and the suite's `cli` hold it in the hosted macOS job. |
| `dead_code.py --linked` places a function by its namespace and its own body | Done, tests only: a constructor nobody wrote is no longer booked on the class of the same name in another namespace, a `constexpr` function named in a macro call is found where it is defined, and a member whose body stands in another file than its class is left to the name check that lists it. The nine findings the split of the model and tier files brought were these three faults, and no product code changes; the suite's `dead-code` self-test holds each. A function with a braced default in its parameters, as `format::cached_file_sha256`, is found at its definition too (issue 3462). |
| `dead_code.py --linked` leaves out what is local to a const, volatile or reference-qualified member function (issue 3297) | Done, tests only: the qualifiers are read behind the function's own parameters, so a function that only takes such a class as a parameter is still reported; the suite's `dead-code` self-test holds both over planted symbols, and the unfixed check fails it. |
| `dead_code.py --linked` names the file that defines a `constexpr` function (issue 1399) | Done: `source_of` takes a definition, not a call in an initializer list, so the two listed Vulkan build id findings go; the suite's `dead-code` self-test holds it. |
| Questions beside slow replies (issues 2255 and 2699) | Done: `service_layout` gives a waiting question its slice in every round the replies' gap allows, and a price already ruled out is not learned; `server-passes`, `server-passes-cpu` and `server-resume` hold it |
| Settings page buttons move as Chat loads (issue 3647) | Done: `/api/config` filled the cards above Conversation settings, and the warning of an unreachable server came above the page, so a press aimed before either arrived missed the button. Cards of a fixed size now stand first and the warning has a place of its own; `test_chat_browser_history` holds the configuration back and presses at 1440 and 320 px with the model server up and down, in the chat-workspace workflow |
| Chat tests behind SQLite's flushes (issue 2544) | Done, tests only: their databases open with `synchronous` off (`tools/chat_ui/test_no_flush.py`), and `test_no_flush` holds it in the chat-workspace workflow |
| Liveness past the connection limit (issue 3106) | Done: `/v1/live` answers 200 also where more connections wait than the server holds, as beside a stopped device, so what restarts a dead process does not take a full server for one; `server` holds it; 3106 stays open for the driver calls that block without a word |
| Chat review points of 14 December (issue 1177) | Done: live rates follow the running request's model, the waiting banner names the reason, a failed cleanup of a temporary summary no longer replaces its outcome, and the history search returns whole exchanges under a line naming their order; held by `test_chat_request_context_meter`, `test_model_startup_recovery`, `test_compact_context_in_chrome`, `test_server` and `test_engine`. Left in the issue: photo search limits per account, and a fixed set of recall phrasings on a small model |
| Chat's refusals on Windows (issue 3923) | Done: the server reads what is left of a refused request's body, for at most 2 s (`REFUSED_BODY_SECONDS`), before it closes, since closing over unread bytes resets the connection and Windows then drops the answer; a refused body that takes longer still ends in a reset; `test_workspace_http` holds it on every system, and the Windows side runs in the hosted chat-workspace workflow alone |
| Chats past `--disk-cache-max-age` in host memory (issue 2671) | Done: they are not written again, rank as ones whose going loses nothing, and no request waits for them; `server-resume` holds it |
| A failed queue call of a Vulkan tensor group comes at the next hand-over (issue 3269) | Done: a job's failed tickets are given up once its failure is recorded, not before, and in order, on the queue thread or, with no memory to queue the job, behind its last one, and a ticket is taken after the last allocation that can fail, so a recovery no longer waits for a ticket nobody settles; `vulkan-buffer` holds the order without a card, `vulkan-lifetime` the late call, the recovery, a sum that cannot be prepared and copies that run out of memory on two cards or more, by hand since no hosted runner has a device |
| Vulkan buffers dropped while the host is out of memory (PR 2578) | Done: a dropped buffer has its place among the held ones from the start; `vulkan-lifetime` holds it on Mesa's software device in the hosted Vulkan job |
| Starts of `--cpu-moe --expert-cache` that end with "size overflows" (issue 2878) | Repaired: `AllocationUnits::probe` holds the small unit to the large one, and a size refusal names its operands; `placement` holds it on hosted runners, and 8 of 8 starts of DeepSeek-V4.1-Flash on four MI50s pass placement, where main failed 3 of 4 |
| Allocation units read on Vulkan differ from start to start (issue 2904) | Repaired: `probe_units` reads the process's own `heapUsage` in place of free memory, which page tables and late frees move; `vulkan-buffer` holds it on a fake driver, `vulkan-lifetime` on a device, which no hosted runner has. Measured on MI50s under RADV: the device check fails 24 of 24 lines before the change and passes 24 of 24 after it, and 16 starts of Qwen3-0.6B Q8_0, 8 before and 8 after, give the same greedy ids. With both units forced, one card serves Qwen3.8-27B Q8_0 with 3072 KV tokens at 2 MiB, the top of what starts read before, and 19840 at 4 KiB, what they read now; DeepSeek-V4.1-Flash MXFP4 on four cards holds 5643 and 5740 of 15360 experts, and 5740 in both starts that read the unit themselves. Not measured: AMD's Windows driver and NVIDIA's |
| The expert cache's count of waves, and rounds that move nothing (issue 3289) | Repaired: `~Model` waits for each device's reader before it prints the counts, and a prompt's last step plans no round past those that bring every expert. `arch-qwen35`, `expert-tier` and `placement` hold both on hosted runners; `moe` on a device has no hosted runner and is run by hand |
| Allocation units on ROCm and CUDA beside another process (issue 3123) | Repaired: on Linux the probe counts the 2 MiB pages its own allocations lie in, in place of the fall of the whole card's free memory; `gpu-core` holds it on a fake device beside a process that takes or gives back memory. Measured on one MI50, HIP 7.2.1, 300 readings beside a program that allocates 8 MiB in a loop: the old reading gave no small unit in 57 and none or a wrong large one in 50, 7 of them a unit of 4 MiB with no line; a program that only holds memory changes nothing. A lost small unit counts every buffer to 1 MiB as 2 MiB, one of 4 MiB every larger buffer up to 2 MiB too high, so the fit leaves card memory unused, and a drop may wait 100 ms for memory that never comes. The page count was compared with the free figure on that MI50 alone. Of 12 starts of Qwen3-0.6B Q8_0 beside such a program 4 misread a unit before the change and none after it, with the same greedy text in all, by hand, since no hosted runner has a card. Not measured: CUDA, and whether HIP's free figure on Windows, which stays in use there, counts this process alone |
| Router copies on 32-lane waves (issue 3518) | Done but for one check: a load at int8 keeps the BF16 copy of a fused step's router and row gate only where `route_bf16` can read it, on 64-lane waves with the dot module; an R9700 kept 1 MiB for each layer unread (calculated). `gpu-core` holds it on hosted runners. Left: `backend-rocm` on an R9700, which now runs past `timed_sums` under Windows |
| Vulkan device tests on Windows and over three cards (issues 2845, 2846, 2847, 2859, 2875) | Done, tests only: `vulkan-quantization`, `vulkan-sum` and `vulkan-lifetime --queue` pass twice on two R9700s under Windows (2026-12-25), and `vulkan-lifetime --queue` passes over two, three and four MI50s, where its check of a failed second exchange takes three cards; both run by hand, since no hosted job has a device |
| A second Vulkan backend's frees beside a tensor group's sum (issue 2500) | Done: every device of the process on one card shares the gate that holds them; `vulkan-buffer` holds it on hosted runners and `vulkan-sum` by hand on two MI50s (record in [STATUS-2026-12](STATUS-2026-12.md)) |
| A refused Vulkan tagged route says why (issue 1186) | Done: one note names the device and each capability it lacks, on the dma-buf route too; `vulkan-sum` holds it, passed by hand on two MI50s, since no hosted runner has a device. |
| A start whose warm-up meets a late tensor group sum (issue 2351) | Done: `llmx serve --tensor-width` runs the warm-up again on a group joined anew, and after a second give-up on the slow path. `server-passes-cpu`, `gpu-core`, `backend-rocm` and `backend-vulkan` plant it; greedy text of Qwen3-0.6B Q8_0 equals main's on the CPU, one MI50 and two at width 2. Landed with land-20261225 |
| Host copies of a history whose hand-over a stage refuses (issue 2240) | Done: a part never begun leaves the copy's count, and a refused hand-over pauses the growth of kept copies for 30 s. `arch-qwen35` and `server-resume` plant both; `server-passes-cpu` under ThreadSanitizer reports nothing, and the greedy text equals main's as above. Landed with land-20261225 |
| A sum of members that time their work keeps other threads' frees out (issue 2916) | Done: `gpu-core` holds it, and `backend-rocm` `timed_sums` on two, three and four devices; at tensor widths 2 and 4 no speed without `--profile` is a loss (record in [STATUS-2026-12](STATUS-2026-12.md)) |
| A tensor group's sum that gives up while requests are served (issue 2440) | Steps 1, 2 and 4 done: no history holds rows of the sum, and the active requests read the rows not known to be whole again, none ending with an error; step 4: the group joins anew while serving (block below) |
| CLI/server load path (issue 1347) | Done: steps 1 to 3 landed with land-20261217b (blocks in [STATUS-2026-12](STATUS-2026-12.md)) |
| Top-k rows as a three-pass radix select (PR 1676) | Done ([record](STATUS-2026-12.md)). Kernel time on one MI50 on main 273be7ac9: 118.07 to 47.15 us for a 17k chunked selection, and no slower cell among 18. Qwen3.8-27B Q8_0 at int8 on two MI50s, tensor width 2, replies at 77.13 -> 78.32 tok/s with DSpine and 76.35 -> 77.02 with DFlash2, with equal ids (measured 2026-12-18). The `deepseek4` and `types` device checks also pass on one RTX 4090 at 7cd4d388cc (2026-12-29). With PRs 2957, 3962 and 1725, on models that launch none of the changed kernels (int8, one user, equal texts, measured 2026-12-29 and 30): Qwen4-35B-A3B Q8_0 on two MI50s at tensor width 2 replies at 153.73 -> 154.51 tok/s, level, the difference likely where the code lies; Qwen3.6-35B-A3B IQ2_XXS on one MI50 at 117.99 -> 117.75 tok/s in one run and 119.03 -> 118.63 in a second, both undecided, as the base against itself spread over the 0.7% limit, and likely about 0.4% slower in the second. |
| CLI names no concrete backend (issue 1354) | Done: landed with land-20261217b (block in [STATUS-2026-12](STATUS-2026-12.md)) |
| The experts' tier leaves a server's host budget once (issue 2197) | Done: the tier's room adds back what evicted prefixes and lookup rows have taken of `--host-cache-bytes`; `kv-cache` and `weight-rows` check it. No speed measured |
| A chat pushed off a device keeps its last use (issue 2820) | Done: `Cache::write_back` gives a host copy and its file the later of their own and the donor's last use, so `--disk-cache-max-age` runs on; `server-resume-cache` holds the copy (`disk_age_copy`) and the file, with the copy made as the donor leaves and with the copy there already (`disk_age_files`), on CPU backends |
| Memory freed on cards that map each other's memory (issue 2253) | Done: a reading of free memory and a refused allocation wait until the driver counts what was just freed (`Graves::counted`); `gpu-core` holds it on the fake device, and backend-rocm's `q4k_repack_in_place` and `small_drops_counted` read it on two MI50s by hand, since no hosted runner has the cards. On f6dfe6c96, backend-rocm passes whole on two MI50s and `gpu-core`, `rocm-isa`, `docs` and `dead-code` on the build machine, and the gfx906 kernel modules are the base's bytes. Qwen3.5-9B Q4_K_M at int8 on two MI50s at tensor width 2, before the rebase, median tok/s against e7f868eaa: prompt of 17858 tokens 2281.7 -> 2279.2, reply 145.4 -> 145.3, ids equal ([DEVICE-TUNING](DEVICE-TUNING.md)). A reading waits only once a group has mapped its members' memory: on an R9700 under Windows, where nothing is mapped and small drops give no pages back, every reading of `small_drops_count` had waited the whole 100 ms, and at e97a098d5 `gpu-core` and two runs of `backend-rocm` pass there. |
| A DeepSeek-V4.1 drafter shares the experts' rows with the mixer's as the trunk does (issue 2435) | Done; `arch-deepseek4` holds the drafted plan's arena and its window ids, record in [STATUS-2026-12](STATUS-2026-12.md) |
| Narrower mixer parts of a held pass where experts are read from their file (PR 2541) | Not landed: on DeepSeek-V4.1-Flash-1214 at int8 over four MI50s, one user, the summed prompt takes 208.4 -> 205.3 s in one order and 196.7 -> 202.6 s in the other, and the reply after 1858 tokens is 0.5% and 1.5% slower; figures and what a new try needs in [DEVICE-TUNING](DEVICE-TUNING.md), The width of a held pass's mixer parts. |
| A DeepSeek-V4.1 drafter beside experts read from the disk (issue 2252) | Open, nothing landed: in the same expert room replies run at 5.39 tok/s with DSpark and 5.49 without, so its memory is the cost, and sharing the embedding table lost 2.6% of prompt time (PR 2692); on main second runs beside a drafter come first (issue 2398); figures in [DEVICE-TUNING](DEVICE-TUNING.md), A block drafter beside experts read from the disk. |
| A pass formed beside a held pass on a model with lookup tables (issue 2313) | Done, landed with land-20261223q: the ids a pass starts reading name no arena rows; `arch-deepseek4 --held-room` holds it under ThreadSanitizer |
| Prompts sent together as the last request leaves (issue 3479) | Done: the round that leaves the server idle leaves a prompt that came in it to the next one, which waits for those on their way, so one pass reads them; a paused request still resumes in that round. `arch-deepseek4 --held` holds both; the red arms show the race, and the issue closes with the hosted run of the landing. No speed measured |
| Short Q8_0 prompts on CUDA compute every output (issue 1996) | Done: record in [STATUS-2026-12](STATUS-2026-12.md); `gpu-core` holds the workgroup count on hosted runners, and `backend-cuda` is run by hand on a rented card, since no hosted runner has one |
| A failed pass takes an older one with it | Done: a pass counts as fed by the abandoned one only where it began after it (record in [STATUS-2026-12](STATUS-2026-12.md)) |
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
| Fewer starts of llmx in the suite (issue 3011) | Done for the HF fixture checks: `common.check_hf_fixture` runs its commands in one process ([TESTS](TESTS.md#several-commands-in-one-process)). On an MI50 the components `q5-0`, `iq4-nl`, `iq1` and `tq1-0` take 264 s of processor time together in place of 362 s, one round measured at head 873e672868, before the tool linked llmx's own object, with the same result lines and no skip; Windows and macOS keep a process a command. The `cli` component holds it on hosted runners; the figures are by hand, since no hosted runner has the card. |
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
| Mistral 5 Nano's 16k limits at `--dtype int8` (issue 3352) | Limits frozen from the reference arms alone for raw16k and chatS0 ([PRECISION](PRECISION.md)), held by `reference-consumer`. chat1 was unfit, so int8 is not qualified at 16k for this file. Left: the scores of the runs on both inputs |
| Mistral 5 tool calls and reasoning in `serve` (issue 2520) | Done: calls and reasoning are read from the reply by token; components `nemochonk` and `server` hold it (record in [STATUS-2026-12](STATUS-2026-12.md)) |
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
| Vulkan split tile parts priced at their full size (issue 2406) | Landed: `split_scratch_bytes`, `PassWidths::mxfp4`, a four-way call's sharing and their tests; calculated for Qwen3-8B at 512 rows and f16 KV, the price rises from 16 to 64 MiB on an R9700 (339 KV tokens less of an automatic budget) and from 15 to 30 on an MI50 or a Radeon VII (105 less); the reported command on two R9700s is still to run |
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
| Imported host memory on Vulkan is of a coherent type (issue 3022) | Done: `VulkanBuffer` refuses a type the backend would have to flush or invalidate, and the caller goes through staging. `vulkan-buffer` holds it on a fake device: its four import cases fail without the change and pass with it. No driver in use was seen to offer such a type first, and on the MI50s every cached type is coherent, so the same type is chosen there. On one MI50 under Vulkan the suite passes (46 of 47 components, `baseline` skipped), and Qwen3.6-35B-A3B Q4_K_M at f16, one user, 9385 prompt and 512 reply tokens, is level with main f4275474b2 over 10 rounds: prompt 1030.80 -> 1024.82 tok/s (-0.27% +- 0.40), reply 107.56 -> 107.73 tok/s (+0.11% +- 0.19), one text. On two R9700s under Windows, where a tensor group exchanges through imported host memory, `vulkan-lifetime --queue`, `vulkan-buffer` and `vulkan-sum` pass with the change on landing group 2's tree, the first three times out of three. On main f4275474b2's own tests `vulkan-lifetime --queue` fails there at `collective_in_flight` with and without the change, since that test follows file descriptors, which the Windows exchange does not have; group 2 holds the repaired test. |
| Dead-code and stale-docs checks in every job | Done (merged at `75450ea`, record in [STATUS-2026-09](STATUS-2026-09.md)); the listed findings cleaned up on `cleanup/known-findings` (2026-10-06, its record in [STATUS-2026-10](STATUS-2026-10.md)) |
| A default KV budget is cut where a card refuses an allocation of the load (issue 2406) | In Progress: the load's part; scoring's logits rows come with PR 2493, and two device buffers the first pass makes on two R9700s are not yet priced |
| A given `--kv-tokens` is cut where a card refuses an allocation of the load (issue 3916) | Repaired: `build_fitted` builds again with fewer tokens for a budget given by number as for a default one; one of two R9700s under Windows gives a process 29.3 GiB where its driver states 30.96. Checked by `placement` (`kv_default_refused`) |
| Grid barriers end at a deadline instead of hanging | Gated, lands by fast-forward (block "Grid barriers end at a deadline" in [STATUS-2026-12](STATUS-2026-12.md)) |
| `moe`'s five-frame check holds in every order of a step's reads (issue 2345) | Done, tests only: main's check failed in 10 of 50 runs on an MI50, as it asked that the forecast's reads came before the step's own. The repaired one passed 100 of 100 there under ROCm, half of them beside 8 busy processes and over the programs of main and of PR 2292. The whole component passed 3 of 3 under ROCm and 3 of 3 under Vulkan with PR 2292's programs, and once on the CPU with a build of this change; `expert-tier`, whose new case forces the three orders, `docs` and `dead-code` pass. The change lands by fast-forward |
| The server tests' harness refuses a failed request and an empty comparison (issue 2488) | Done, tests only: `collect` returned a failed request's tokens without a look at its end and `same` took two replies without a token as equal, so a prompt that failed in both arms passed; `server-passes-cpu` plants both |
| Vulkan with several llmx processes on one card at once (issue 2832) | Done: a dispatch copies its host words itself; with programs of 25 Dec 2026 on the NVFP4 test models, 800 runs beside other processes gave no wrong output where main's gave 354 ([record](STATUS-2026-12.md)) |
| `vulkan-lifetime`, `vulkan-quantization` and `vulkan-sum` on two cards and under Windows (issues 2834 to 2837) | Open, on main: read as faults of the tests; their repair passes on two MI50s and has not run on the R9700s (same record) |
| The name check takes a call's parentheses for no cast (issue 1359) | Done, tests only: `__launch_bounds__(T) name(` in a kernel fragment counted as a cast to `core/json.hpp`'s enum `T` and hid that enum's unused values; a parenthesised name is now a cast only where no other name stands before it ([tests](TESTS.md)) |
| `server-resume`'s request that cannot grow beside a prompt still read waits for each pass's price | Done, tests only: a chunk formed before the service record's thread had put a price in owed the replies nothing, so on a busy machine the prompt was read before the reply ran short ("0 passes sat out", red in two of the builds of 26 December). With that thread held back 0.2, 1 and 3 ms a measurement main's case failed in 3, 10 and 10 of 10 runs and the repaired one in none of 30, and two planted faults of the rule fail it in 5 of 5 runs each. The server's own first chunks without a price are issue 2987. |
| `vulkan-scratch` and `backend-rocm-scratch` read the memory after every pass (issue 2947) | Done, tests only: growth past half of the one-row control fails, a second fitted run decides, and a failure names its reason |
| `backend-rocm`'s gated run check no longer depends on how long HIP takes to destroy a graph exec (part of issue 2735) | Done, test only: each step ends the destroy it caused before the next step builds, so the check counts builds, and every step must launch or build both its runs. How long a chain of destroys holds a decode run off is no longer tested, so the issue stays open |
| A struct's field left out of an initializer (issue 2244) | Done: it fails the GCC and Clang builds, `-Werror=missing-field-initializers`, which the hosted Linux and macOS jobs hold; MSVC has no such warning |
| A narrowing conversion in braces (issue 3250) | Done: it fails every build, `-Werror=narrowing` with GCC and Clang and `/we4838` with MSVC, which the hosted jobs hold |
| A group sum that gave up is told by one word (issue 2483) | Done: the collective's status word; `backend-rocm` passes on two MI50s |
| f32.gpu in fragments (issue 1359) | Done: 24 files `kernels/f32_*.h`, every ROCm code object the bytes of the single file's, the CUDA token streams and the PTX of sm_75 and sm_86 equal ([page](src/backends-gpu.md)) |
| int16.gpu in fragments (issue 1359) | Done: 9 files `kernels/int16_*.h`, every ROCm code object the bytes of the single file's, the CUDA token streams equal; no hash of the CUDA module decides, since nvcc gives a few tile kernels another PTX from run to run on one file ([page](src/backends-gpu.md)) |
| Scheduler bodies by concern (issue 1359) | Done: `scheduler_rounds.hpp`, `scheduler_drafts.hpp`, `scheduler_stages.hpp`, `scheduler_recovery.hpp` and `scheduler_room.hpp` hold member bodies of `Scheduler` moved unchanged, included after the class ([page](src/server.md)). |
| Expert tier and image bodies by concern (issue 1359) | Done: `backends/expert_forecast.hpp` and `expert_stream.hpp` hold member bodies of `ExpertTier`, `server/cache_encode.hpp` those of `Cache` for images, moved unchanged and included after their class ([tier](src/backends-expert_tier.md), [server](src/server.md)). |
| The model runtime's bodies in files by concern (issue 1359) | Done, moves only: `model/expert_homes.hpp`, `model/reports.hpp` and `model/resolve.hpp` hold bodies `Model` declares in `model/runtime.hpp` ([page](src/model-runtime.md)) |
| The CPU backend in files by concern (issue 1359) | Done, moves only: `backends/cpu/storage.hpp` holds the buffers and KV storage, and `worker_pool.hpp`, `products.hpp`, `row_dots.hpp`, `row_ops.hpp`, `streams.hpp`, `attention.hpp`, `index.hpp`, `delta.hpp` and `experts.hpp` hold bodies `CpuBackend` declares ([page](src/backends-cpu.md)). |
| The Vulkan backend in files by concern (issue 1359) | Done, moves only: `backends/vulkan/vulkan_submitter.hpp` holds the class of a tensor group's queue thread, and `vulkan_submissions.hpp`, `vulkan_copies.hpp`, `vulkan_records.hpp`, `vulkan_row_ops.hpp`, `vulkan_streams.hpp`, `vulkan_formats.hpp`, `vulkan_index.hpp`, `vulkan_recurrent.hpp` and `vulkan_commands.hpp` hold bodies `VulkanBackend` declares, `vulkan_attention.hpp` two more ([page](src/backends-vulkan.md)). |
| The server's request in a file of its own (issue 1359) | Done: `src/server/request.hpp`, the last split of the issue ([page](src/server.md)) |
| A command's first lookup rows read beside the weights (PR 2538) | Done: `load_model`'s `history` names the prompt; `weight-rows` and `llmx-qwen4exp-model-test` hold it |
| Queues the driver stops, in the log and the health (issue 3710) | Done: `HeldQueues` and `KfdHolds` count and tell them ([record](STATUS-2026-12.md)); the repair that ends the stops is a change of its own |
| A waiting prompt without a price (issue 2933) | Done: its rows count at the dearest price of those waiting; `server-passes` holds it |
| `backend-rocm`'s expert tier case fits a small temporary folder (issue 2857) | Done, tests only: it wrote three files of 1.6 GB in all without a look at the write, and in a folder of 1 GiB its step ended as "experts unread"; the files now end behind the experts whose bytes are set, 150 MB, and a failed write is named |
| `gpu-core`'s prompt tile grids run on operands nobody zeroes (issue 2775) | Done, tests only: in 8 runs in turn with main's on 4 CPUs of a busy build machine the test took 5.1 to 12.9 s against main's 12.6 to 76.6, where CTest's limit is 60; all 63902 lines are equal and a planted wrong grid fails in both |
| Heavy tests compiled in a group: the pilot | Done: four tests that share the runtime and the server harness compile as `tests/group_drafting.cpp`, 178 to 186 CPU seconds in place of 614 to 665 (record in [STATUS-2026-12](STATUS-2026-12.md)) |
| `cuda-sass` on four targets side by side | Done: 212 to 248 s in place of 724 s; no hosted job builds the CUDA kernels, so it is run by hand (record in [STATUS-2026-12](STATUS-2026-12.md)) |
| Several users with experts in host memory (PRs 2375, 2321, 2673 and 2533, with 2959 and 3038; issues 2362, 2382, 2447, 2515 and 2537) | Done: prompts that wait together are read in one held pass, replies keep half of their own rate beside it (record in [STATUS-2026-12](STATUS-2026-12.md)); open are issues 2722 and 3078 |
| The linked check behind the environment's compile cache | Done: 310 s in place of 831 s with the cache filled (record in [STATUS-2026-12](STATUS-2026-12.md)) |
| Mistral 5 converter: hosted check, shards, licence keys | Done: component `nemochonk-convert` (record in [STATUS-2026-12](STATUS-2026-12.md)); the 16k rows are open (issue 2041) |
| `flags` reads a server's log once it holds a line for every reply (issue 3310) | Done, test only: the log is written by a thread of its own since issue 3064, so a comparison could miss the last request's line |
| The experts in device slots against the model's file (issue 2286) | Done: `llmx-model-logits` with a SLOTS table; `load-progress` plants a changed byte (record in [STATUS-2026-12](STATUS-2026-12.md)) |
| `--cpu-moe` slots in free card memory (PR 2078, issue 2071) | Done, landed with land-20261222n (record in [STATUS-2026-12](STATUS-2026-12.md)) |
| Even layer split with all experts on the CPU (PR 2219, issue 2072) | Done: 10/10/10/10 layers on four MI50s in place of 13/26/1/0, the same texts; its speed is not measured (record in [STATUS-2026-12](STATUS-2026-12.md)) |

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

### A DeepSeek-V4.1 reference with four output groups (2026-12-29, branch orphan9/ds-four-groups, issue 4010)

- **Goal:** tensor groups of width 4 are held to DeepSeek's own code on the tiny model, whose first golden has two output groups and so stops at width 2.
- **Done:** `tools/deepseek4_reference.py --groups` and its golden `tests/data/deepseek41_groups_reference.json`; `arch-deepseek4 --groups` holds the file to it at widths 1, 2 and 4 on the CPU, and the `deepseek4` component runs its gate on it under `--tensor-width 4` where it skipped. The weights are drawn from nine seeds, one for the parameters outside the layers and one a layer, which `--groups --search` takes in turn so that no selection is a near tie and no value coded to FP8 or FP4 lies near a code's edge (docs/ASSETS.md, The deepseek41 tiny reference).
- **Tests:** `reference-generator` holds the golden to the generator's pins as it does the first; no bound changes and nothing under `src/` does.
- **Cards:** at F32 with landing M's ROCm program (30 and 31 December 2026), the component's gate on the four-group file gives logits within 1.3e-6 of the reference (bound 2e-5) and each target's NLL within 8.94e-7 on one MI50 and 9.14e-7 on four at `--tensor-width 4` (bound 1e-5). On one MI50 no value coded to FP8 or FP4 takes another code than in DeepSeek's code, and before coding they are at most 2.5e-6 apart (2.6e-6 on the CPU), at prompts of 1, 128 and 200 tokens.
- **Left:** experts in host memory on a group, which `place_model` refuses until PR 2608 lands and that PR then holds to this golden.
- **Gotchas:** the CLI refuses one CPU listed twice, so on the CPU width 4 runs in the C++ test alone.

### A new commit compiles one unit (2026-12-29, branch fix/revision-one-unit, issue 4155)

- **Goal:** the commit's revision was text in 18 of the 113 units of a CPU build, among them the largest, so each new commit compiled them again although their code was the same.
- **Done:** `src/core/build_id.cpp` alone reads `llmx-build-info.hpp` (the revision, the numerics fingerprint, the flags and the shader compiler's version), in CMake and in `build.bat`, and `build-info-order` names any other source that does. The texts of `--version`, `/v1/health` and the disk tier are the same but for the fingerprint's value, which moves once with this landing, as `src`, `CMakeLists.txt` and `build.bat` are among its sources.
- **Measured (4fdb979330 on landing J 2a073e3f17, Linux, 4 threads):** after an empty commit, and with a changed tracked file, `src/core/build_id.cpp` alone compiles; every program is linked again, 112 of them in 52 s, of which 18 use the unit. `--version` follows the commit and the dirty mark, the two-source build in one call names itself the same, and CTest `build-info-order`, `disk-store`, `cli-output` and `server-auth` and the suite's `version` and `server` pass.
  The time of an empty commit's build, one run each beside the host's other builds (load 54 with the change, 40 without): 14 s, 1 unit compiled and 112 programs linked, against 969 s on landing J, 61 units of which the build cache missed 18, and 65 programs linked (job buildq30-rev-two, 2026-12-30).
  The links to every program are 14 of those seconds at most, so no list of the programs that use the unit is kept.
- **Left:** the Windows builds of both routes, which the hosted run gives.
- **Gotchas:** a compile of `src/cli/main.cpp` by hand needs `src/core/build_id.cpp` and its header too. The fingerprint is read there as well, so a change of a shader alone compiles no other C++ unit for its sake.

### bench --phases (2026-12-31, branch feat/bench-phases on landing N's 88463179f6, issue 4433)

- **Goal:** a timing that reads one phase of `bench --model` does not pay for the others. With four users after 16000 tokens (Qwen3-8B Q8_0, int8, one MI50) a process takes 427 s, and the replies a prompt-and-fixed-decode table never reads are about 45% of it.
- **Done:** `--phases pp,tg,tg-forced,rollback,draft-phase` in any choice; a phase left out is not warmed up, timed or profiled. Without the flag nothing changes. The load keeps room for every phase, so the cache and the placement are the same either way. A named phase that cannot run says why. Without a `tg` reply the record of paths waits for the last phase, so `pp,tg-forced` names the decode's kernels too. Tests: `cli` (names, refusals, the one record of paths), `qwen35` (the drafter's two phases alone and skipped), `flags`.
- **Gates:** CTest (112 of 112) and the CPU suite (59 passed, `baseline` skipped without its models) at df7f025f33, from which this head differs in this file alone. `cli` is red on the base, `cli` and `qwen35` on the code before the review. Without the flag the output equals the base's but for its figures in 7 forms, and Qwen3-0.6B Q8_0 on the CPU gives the base's tokens and logits.
- **Left:** the hosted run, and the timing check issue 4446 holds: whether a phase run alone gives the figure it gives beside the others, on Qwen3-8B Q8_0 at int8 on one MI50 (card run `benchphase1-phases`, pass line `phases bad=0`, then its table). SAME for every phase adds one exception to docs/CLI.md, an older full run of a dense model whole in the memory of one card. DIFFERENT or NOT JUDGED anywhere changes nothing there. A crash, a phase left out without its line, or a record of paths that lacks a kernel the whole bench shows for that phase is a fault of the flag and gets an urgent issue.
- **Gotchas:** in a full run `pp` is timed after a warm-up reply and `tg-forced` after the replies, so a table compares arms taken with the same `--phases` only, and one whose base program lacks the flag runs all arms in full. With `tg` among the phases `matrix-paths:` names `pp` and `tg`, not `tg-forced`.

### A free beside the trial for a copy stream (2026-12-30, branch fix/trial-free-fence on landing N's candidate 88463179f6, issue 3566)

- **Goal:** without copy engines on ROCm, a load does not hang where another thread frees memory on the card while a backend tries streams for its copies.
- **Done:** measured on one MI50 with ROCm 7.2.1: a free that begins after the first stream waits can hold the lock of a stream that shares its hardware queue, and the next wait on that stream then stood 1.4 s, until the word was stored. The trial holds the gate fence while its streams wait (`Gated`), which keeps such calls out, and `QueueWatches::open`, which a second backend runs as it opens, ends its streams under `Fenced`.
- **Tests:** `rocm-watches` holds a second backend's open to the fence without a card; `backend-rocm-stream-trial` holds a free on another thread to it, by hand on two MI50s with HSA_ENABLE_SDMA=0, since no hosted runner has a card. A second open beside a real trial is held by `rocm-watches` alone.
- **Measured:** `rocm-watches` fails on the test commit and passes with the change. `backend-rocm-stream-trial` on two MI50s with ROCm 7.2.1, 5 runs of each in turn: the test commit fails in all 5 because the free reached HIP while the trial's streams waited, and the change passes in all 5. No model's load was seen to hang; the 1.4 s above are from a probe of HIP alone.
- **Left:** the landing, whose gates run the whole CTest with ROCm on.

### The expert tier asks for no large pages (2026-12-30, branch fix/tier-whole-blocks on landing N's 88463179f6, issues 3393 and 3903)

- **Goal:** the host's expert tier never makes the kernel move memory to build large pages, since that stops the queues of every program with a card on the machine.
- **Done:** a commit of a frame asks for nothing (`expert_tier.hpp`, `fresh`); a frame still starts a 2 MiB block of its own, which has its own reason ([expert tier](src/backends-expert_tier.md), Giving frames back); a tensor group's host memory still asks, since small pages cut its stores about fivefold. CTest `expert-tier` reads the flags of a frame's mapping.
- **Measured against its parent (ROCm):** DeepSeek-V4.1-Flash-1214 MXFP4 at int8, experts on the host, layer split over four MI50s, 744 prompt and 128 reply tokens, 351dc18481 and its parent 75a360993a from one build job, 31 Dec, one round of 4 starts each in the order MBBMBMMB, no start removed, reply tokens equal in all. The rule was frozen before the round: slower means that all 4 starts lie on the worse side and the medians differ by more than 3%.

  | Median (lowest to highest) | parent | this change | change | by the rule |
  |---|---|---|---|---|
  | load, s | 70.28 (70.24 to 70.94) | 70.31 (69.91 to 74.35) | +0.0% | same |
  | prompt, s | 95.89 (85.82 to 102.40) | 57.58 (55.27 to 60.67) | -39.9% | faster |
  | first token from the start, s | 166.48 (156.12 to 172.65) | 130.11 (125.18 to 130.58) | -21.8% | faster |
  | reply, tok/s | 9.35 (9.23 to 9.67) | 9.53 (8.97 to 9.58) | +1.9% | same |
  | queues stood, s | 44.71 (36.13 to 50.80) | 2.75 (0.00 to 7.91) | -93.8% | faster |

- **How far the round reaches:** the gain is about the time the queues no longer stand, and that time changes from run to run: in the earlier run below the parent's way had a median of 4.36 s and read the prompt as fast as without large pages. Other programs ran on the machine's other cards. The kernel's fragmentation score was under 90 as each start began, and passed 90 during all 4 starts of the parent and 2 of this change. A test of the ROCm backend on another card ran beside the last start, one of this change; without that start the prompt and first token are still 37.6% and 21.6% shorter. The change was rebased since, with no source file of the programs changed.
- **Measured earlier, against large pages off:** the same model and setup, medians of 4 starts: main's way (landing J), then large pages off for the whole process, which is not yet this change: load 68.05 and 70.06 s, prompt 56.80 and 57.05 s, first token 124.74 and 127.16 s, reply 9.83 and 9.75 tok/s, queues stood 4.36 (2.12 to 99.70) and 0 s.
- **Not chosen, and not refuted:** asking only while whole blocks lie free, this change's earlier form. In the same run it read the prompt in 55.79 s and its queues stood 0 s, but it was not faster than main by the rule frozen before it. The run that should say whether it gains over never asking ended without a verdict, for too few whole blocks lay free. A new measurement needs a rule of its own; the scripts are kept with the pull request.
- **Left:** the landing's gates, its device checks among them.
- **Gotchas:** the driver registers a frame page by page, so on small pages a frame of 18.8 MB takes 11.72 ms for four cards against 2.05. Measured under the setting `madvise` of `/sys/kernel/mm/transparent_hugepage/enabled` alone; under `always` the system may still give large pages by itself.

### The four-head sparse builds merge two heads between two barriers (2026-12-29, branch perf/sparse-g4-late, issue 3379)

- **Goal:** the four-head sparse attention builds wait at fewer barriers, with the bits they had.
- **Done:** `sparse_vec_grouped` merges two heads between two barriers and stores after the last one. Kernel alone on one MI50, 20 cells, none lost: 128 wide 2.3 to 4.5% faster, 256 wide 1.4 to 3.4%; on one RTX 4090 none lost either, 128 wide 2.7% faster on the mean ([DEVICE-TUNING](DEVICE-TUNING.md)).
  rocm-isa fails on the test commit alone, and backend-rocm holds the 128-wide build to its one-head bits over two splits.
- **Left:** nothing but the landing's gates.
- **Gotchas:** MiniMax-M3 alone runs the 128-wide build and no model runs the 256-wide one, so no tok/s is claimed.
  Byte identity against main on MiniMax-M3 was not run: no file of its weights is on the test machines, and `backend-rocm`'s comparison with the one-head bits stands in its place.

### Argument reads across branches on gfx906 (2026-12-31, branch test/isa-arg-paths-n-20196, issue 4415)

- **Goal:** catch a late argument line when a wave skips the first vector load in the listing.
- **Done:** the branch at instruction 8 of the pooled write on cc804c76cf skips the load at 38. The first request for line 0 follows at 81, after the wait at 2.
  Four planted cases failed on 88463179f6. The check now follows both arms to their first vector loads, keeping the lines read and the copies of the argument address apart.
  The planted cases pass in a Linux container. All 14 listed kernels pass on the saved gfx906 code of landing N.
  The check catches the two late reads on cc804c76cf. The three step_pair kernels fail on N and pass on cd0a1bd8e0 as expected (PR 4391).
- **Left:** run the landing checks after the joins with PRs 4401 and 4391.
- **Gotchas:** the check follows direct branches without deciding their conditions. The check on the length of the arguments still follows text order.

### MXFP4 float tiles keep an F32 sum of small products (issues 3976 and 3867, PR 3885, branch perf/vk-mxfp4-keep-f32-sum)

- **Goal:** a prompt of an MXFP4 mixture on Vulkan does not sum an expert's outputs a second time in double because of one tiny input.
- **Read:** in the sampled experts of Mistral 5 Nano's layers 3 and 4, 12.4% and 8.1% of the up matrix's rows hold a scale byte below 96, dead neurons, and near none from layer 15 on. The activation squares such a neuron to about 2^-120, and one of them flags every output of its entry in the down product. Measured on the kernel alone (one R9700, invented weights, 512 experts of 4096 -> 768, 2048 rows): 14.65 ms without such inputs, 1259 with them, 14.54 with them under this change.
- **Done:** an output flagged only because its products can fall below the normal floats keeps its F32 sum from 2^-80 on ([backends-vulkan](src/backends-vulkan.md)). It is a change of bits on the default path in the same precision, held to the unchanged F32 bounds. `check_routed_mxfp4_narrow` expects it.
- **Read on MI50s (Vulkan, Mesa RADV):** `--routed` is red on the test commit and green on the change; `--isa` passes, and only the six MXFP4 float tiles of the 669 kernels differ from the base's, none with a spill or scratch. Mistral 5 Nano's BF16 file (`ggml-org`, MXFP4) over four cards in a layer split at `--dtype f32` with F32 K and V, against the frozen `f32` limits of `nemochonk-nano-16k-depth-20261224`:

  | 16k input | top-1 misses, limit | RMS error, limit | mean error, limit |
  |---|---|---|---|
  | raw | 0, 0 | 0.01885, 0.03587 | 0.00108, 0.00300 |
  | chat | 0, 0 | 0.01215, 0.02333 | 0.00020, 0.00172 |

  The test commit's raw input reads 0.01886 and 0.00109. `matmul_tile_mxfp4_narrow` launched on all four cards. Both rows were read at the first form of this change, 1774afda5a; the raw one, read again at 2c51642dad, whose code this is, gives the same score to its last digit.
- **Read, a loss and its repair:** 1774afda5a cost BF16 replies 0.3% in all 5 rounds (38.23 -> 38.13 tok/s; f16 replies 246.4 -> 249.7), and it was work, not code layout: 3 more instructions in the narrow tile's block loop and 61 behind it. Now the row's range holds what a flag a block did, and one range check of the sum's bits the four tests an output had, with the same outputs summed wide; the loop has 1338 instructions where the base has 1510.

  Qwen3.6-35B-A3B cut to 8 layers, MXFP4, one MI50, prompt of 2782 tokens, 200 out, tok/s, medians of 5 rounds, the text equal in every run:

  | dtype | prompt, before -> after | reply, before -> after |
  |---|---|---|
  | bf16 | 1876 -> 1938 (+2.6 to +4.9%) | 38.15 -> 38.45 (0.0 to +1.4%) |
  | f16 | 2589 -> 2585 (-4.2 to +2.3%, one round -26%) | 244.6 -> 245.2 (-1.9 to +3.5%) |

  Kernel time of `matmul_tile_mxfp4_narrow_bf16`, device clock, one MI50, `bench` with 2048 prompt and 128 reply tokens, medians of 6 rotated rounds:

  | build | prompt | reply |
  |---|---:|---:|
  | before the change (test commit) | 248.2 ms | 534.5 ms |
  | 1774afda5a | 249.6 ms | 538.2 ms |
  | this change | 233.5 ms | 509.1 ms |
  | layout controls, the test commit with a store no call reaches | 248.0 and 247.2 ms | 533.6 and 535.4 ms |
- **Read on two R9700s (Vulkan, Windows driver, the test commit 34b04a7569 and the change 2c51642dad, whose float tile shaders and check are this commit's to the byte):** `--routed` is red on the test commit and green on the change. Mistral 5 Nano over both cards in a layer split, against the frozen limits of `nemochonk-nano-16k-depth-20261224` and, for the Q8_0 file, `nemochonk-nano-q8-16k-depth-20261229`; every row launched `matmul_tile_mxfp4_tall` on both cards, and the types of K and V are read from the attention kernels each card launched:

  | file, dtype, K and V | 16k input | top-1 misses, limit | RMS error, limit | mean error, limit |
  |---|---|---|---|---|
  | BF16, f32, F32 | raw | 0, 0 | 0.01886, 0.03587 | 0.00111, 0.00300 |
  | BF16, f32, F32 | chat | 0, 0 | 0.00262, 0.02333 | 0.00000, 0.00172 |
  | BF16, default, F16 | raw | 1, 2 | 0.01681, 0.03407 | 0.00075, 0.00188 |
  | Q8_0, default, F16 | raw | 0, 4 | 0.02352, 0.07806 | 0.00131, 0.00396 |

  The test commit's BF16 raw row at the default reads 0 misses, 0.01718 and 0.00064. The one miss of the change is at row 16205, between two tokens 0.13 apart in the reference.
- **Read, the prompt's kernels on two R9700s:** `bench --profile` with 2048 prompt tokens on Mistral 5 Nano's files at the default dtype, f16, over both cards in a layer split, device time of the pass; the bench's ids are fixed, so this is a view of the kernels and no model speed. The BF16 file at the default slices has one run a build; the Q8_0 file has two, in the order before, after, after, before; with `--ubatch 512` each has one. No build ran beside any of them; what else the PC did was not recorded.

  | file, slices | build | bench prompt | card 0, all kernels | card 0, MXFP4 tiles | card 1, all kernels | card 1, MXFP4 tiles | slices |
  |---|---|---:|---:|---:|---:|---:|---:|
  | BF16, default | before the change (test commit) | 504 tok/s | 3741 ms | 3086 ms | 1872 ms | 1213 ms | 3 |
  | BF16, default | this change | 1206 tok/s | 1451 ms | 732 ms | 1354 ms | 637 ms | 5 |
  | Q8_0, default | before the change (test commit) | 553, 545 tok/s | 3428, 3477 ms | 3025, 3073 ms | 1537, 1621 ms | 1141, 1213 ms | 3 |
  | Q8_0, default | this change | 1565, 1546 tok/s | 1125, 1128 ms | 716, 718 ms | 1013, 1030 ms | 612, 624 ms | 5 |
  | BF16, `--ubatch 512` | before the change (test commit) | 640 tok/s | 2966 ms | 2248 ms | 1830 ms | 1108 ms | 5 |
  | BF16, `--ubatch 512` | this change | 1181 tok/s | 1493 ms | 756 ms | 1533 ms | 741 ms | 5 |
  | Q8_0, `--ubatch 512` | before the change (test commit) | 741 tok/s | 2565 ms | 2164 ms | 1459 ms | 1054 ms | 5 |
  | Q8_0, `--ubatch 512` | this change | 1529 tok/s | 1192 ms | 770 ms | 1062 ms | 646 ms | 6 |

  The gain has two parts, since slices follow the measured cost of each stage: at 3 slices the build before the change also takes the tall tile, at 5 or 6 every routed call takes the narrow one. On the BF16 file the shorter slices alone take the build before the change from 504 to 640 tok/s, and at 5 slices and the narrow tile in both builds the change of the tile takes 640 to 1181. On the Q8_0 file the shorter slices give 549 to 741; the tile's part has no pair at one slice count there under `--ubatch 512`, 5 against 6.
  The narrow tile takes no scratch in either build (236 VGPRs before the change, 235 under it), nor does the tall one (111 before, 115 under it).
  The narrow tile was not scored against HF on R9700s: `--routed` holds it there, and the 16k rows on four MI50s launched it.
- **Gotchas:** the experts of a synthetic bench hold no dead neurons, so such a bench shows no gain.

### A split product call runs in turns where the card has no room for its parts (2026-12-30, branch fix/split-product-turns on landing N's 88463179f6, issues 3701 and 4341)

- **Goal:** a prompt pass on a full card does not fail on the buffer a split tile call keeps its parts in, and the fit prices that buffer for calls of more than three matrices.
- **Cause (read):** `product_twin` joins short prompts into one call, whose parts can need more than the fit priced, and a call of more than three matrices splits each matrix by itself, into more parts than the price of all outputs together.
  Calculated at 60 compute units: 2048 inputs into 2048, 2048, 512 and 512 outputs at 64 rows need 10.5 MB against 9.1 priced, and 4096 into four of 1024 at 2048 rows 134 against 62.
  Issue 3701 has the failed requests: 15 to 46 a server with a drafter and named shares that fill the last card.
- **Done:** a refused larger buffer makes the call run in turns through the one it has (`split_turn`), on ROCm and CUDA. Layer plans name their calls of more than three matrices (`LayerPlan::product_groups`), and `split_partials_group` prices them at a member's outputs.
  The tests are `gpu-core`, `backend-rocm split_turns` and the architecture tests of Inkling2, MiniMax M3 and NemoChonk, which also compare the calls sent with the calls named (`docs/TESTS.md`).
  On two MI50s (30 Dec 2026, programs of 6f599cd0fc and 9c95d5857d, whose source and tests are the two commits' here) `split_turns` passes: 16 calls in turns, Q8_0 at int8 and f16, F32 and Q4_K at int8 in 13, 13, 7 and 3 turns, give the whole call's bits, and a tensor group with one member in turns gives its sums. On the test commit all 16 calls and the group fail with hipErrorOutOfMemory.
  `gpu-core` holds the 128-row build of CUDA's modules at 7 turns by count and kernel, on the CPU stand-in.
  On MI50s over ROCm at f16 (31 Dec 2026, programs of 278d329c13 and f5bc2cf5b1, the same change before its rebase; the rule was frozen before the first run):
  - Full cards: Qwen4-35B-A3B Q8_0 served over two MI50s as a layer split with its MTP drafter at `--max-seqs 32`, 16 and then 32 users, two servers for each of two layer shares. The base lost 73 requests at shares 20,20 and 78 at 21,19 to hipErrorOutOfMemory, the change none, and each of its four servers took turns.
  - All replies together there ran from 10.0% below to 3.8% above the base in the seven pairs of cells with failures, which is no like-for-like speed: the users of a failed request go on to other questions, and at 16 users the base read 4675 prompt rows in the counted 35 s against 7694.
    In the one pair without a failure (21,19, 16 users), with the same prompt rows read and 32 requests finished in both, it was 378.9 tok/s before and 384.1 after, one run each. At 32 users the change finished 32 requests in the 35 s and the base 18 to 28.
  - Ordinary path: Qwen3-0.6B Q8_0 and Qwen3.6-35B-A3B Q4_K_M on one MI50 at prompts of 100, 512 and 16000 tokens are level in 12 of 12 phases over four rounds (0.9987 to 1.0024 of the base, limit 0.99) with equal replies. At 16000 tokens the 35B goes from 1661.1 to 1663.4 tok/s in the prompt and from 136.4 to 136.5 in decode.
  - The suite on one MI50: 59 components pass and `baseline` is skipped, as its files were not there. Its first part passed in its third whole run. In the first the container's `/tmp` refused to start programs, which failed `cli` and `code-compare`; in the second one `flags` case met the line on queues the driver stopped, which the repair of issue 4373, laid over the tree for the third, leaves out.
- **Left:** the landing's CTest with `backend-rocm` on a device, its CPU suite with the real models, and the hosted run. The bits of turns on a CUDA card are issue 4384, for the next rental, and Vulkan's turns are issue 4369.
- **Gotchas:** the price is one prompt's: eight prompts of 64 tokens joined in a pass need 83.9 MB in the first shape against 14.7 priced (calculated), and turns take that over.
  Not known yet: how often a full card asks again for a refused size under `serve` (the log names the first turn alone), what that wait costs a reply, and the time of a call in turns, for which the base has no answer.
  No test holds that the plan row of a matrix tile counts once for a call in turns, and the drafter's list of NemoChonk is not compared with its calls.

### A new server's health may name a stop of the card's queues (2026-12-31, branch fix/fresh-health-held-queues, issue 4431)

- **Goal:** the suite's server component on a ROCm card does not go red by chance on `held_queues.since_start`, which counts the driver's stops from the moment the process opens the card.
- **Done:** `assert_fresh` holds that field to its form, on ROCm devices alone, prints the device and the ms where the time is above 0, and holds every other `since_start` number to 0 as before. Planted healths hold all three, and fail on the old rule.
- **Gotchas:** the system's memory is not the only cause: llmx's own requests for large pages make the driver stop the queues too (issue 3903). Neither the health nor this check can tell the two apart, so the check does not hold llmx's own stops; the printed line is where they are seen.
- **Checked:** the server component whole on one MI50 under ROCm, green with this change; the CPU, red before it and green with it.
- **Left:** the landing.

### NVIDIA's own Vulkan driver keeps the prompt tile with a test a run (2026-12-31, branch perf/nvidia-tile-run-tests on main 4cb48478f3, issue 3861)

- **Goal:** a prompt on an NVIDIA card under Vulkan gets back the time the paired tile's new form (PR 3543) costs it there.
- **Done:** `profile_for` clears `attention_tile_row_tests` for AMD's and NVIDIA's own drivers by Vulkan's driver id, which `DeviceCaps::driver_id` carries, where it read AMD's name before; every other driver keeps its module. `vulkan-buffer` holds the choice for 8 drivers, NVK among them, on 4 devices, and fails on the test's commit for NVIDIA's id alone.
- **Measured:** the paired call alone on one RTX A4000, Vulkan, driver 595.112.07, f16 keys and values: the form with a test a row is 2.3 to 6.1% slower in all 20 cells, 0 words apart (docs/DEVICE-TUNING.md, Vulkan's paired prompt tile). No model was timed there.
- **Checked on a card:** `vulkan-lifetime --queue` on an R9700 under AMD's Windows driver ends with 0 and reads "driver id 1, AMD proprietary driver" (built on landing N's 88463179f6, with this change's `src` and `tests`).
- **Left:** landing. Intel cards, an R9700 under RADV and Mesa's NVK stay untimed (issue 4436).

### Few-column tiles at bf16 on Vulkan (2026-12-30, branch perf/vulkan-bf16-few-columns, issue 3189, PR 4333)

- **Goal:** a reply at `--dtype bf16` on Vulkan costs its own columns, not the 64 of the prompt tile.
- **Cause (read):** at bf16 every product takes the float tile, which computes 64 columns whatever the call asks, so a reply token pays for 63 columns nobody reads.
- **Done:** `shaders/matmul_tile_cols.comp` in builds of 1, 2, 4 and 8 columns for Q8_0, Q4_K, Q5_K, Q6_K and BF16 weights, the rows `rows_columns:0` to `rows_columns:4` of the Vulkan plan, whose twin is the float tile under `--kernels generic` ([backend page](src/backends-vulkan.md)); the plan twin holds each build's bits over outputs overwritten first.
- **Measured on the product**, c54436b8d on main 97d6dad42, one R9700, Windows Vulkan driver: 770 products, 641 on the few-column tile, each with the 64-column tile's bits and none slower ([DEVICE-TUNING](DEVICE-TUNING.md), Few-column tiles at bf16 on Vulkan). No model was timed there.
- **Measured on the product**, main 97d6dad42 -> c54436b8d, one MI50, Vulkan under RADV, Qwen3-8B Q8_0 at bf16, no split: replies 6.56 -> 35.08 tok/s after 512 tokens and 6.36 -> 29.16 after 16384, two requests at once 12.62 -> 63.51 in all, prompts level (394.1 -> 396.6 and 306.6 -> 306.7), texts main's; the same 770 products, 641 on the few-column tile, bits equal, none slower.
  The base it lands on differs in 171 of 515 SPIR-V modules, attention among them, but in none of the 49 files of the few-column tile, the reduce step and the bf16 products; the landing's timing run below measures the model there.
- **Kept in the record:** that run ended "cols bad=3". The weight dispatch check still named the 64-column tile (repaired in the test commit), and the two arms that have to fail did so at an earlier check than the rule named; they ran again by a rule of the exact text, "red bad=0". The landing checks on the MI50 ended "check bad=2", since one part of their rule read the list of kernels a device could take as launches; its stand-in is "texts bad=0". The Windows run ended "WIN rc=1" by the same dispatch check, with its two float-control checks green; the repaired test alone then ended "WIN2 rc=0". The run of the whole repaired test on an MI50 ended "f32c-check bad=2", since its script looked for the dispatch count on the wrong line; the test itself ended with 0 and printed the count.
- **Landing checks green** on landing N 88463179f, head 5273b5b54, whose `src/` is this head's: the Vulkan suite on one MI50 (one component skipped, `baseline`, for want of its model), values at every storage offset alignment, 7 texts and every launch count.
- **Timed on its base** (measured 2026-12-31, landing N 88463179f -> 5273b5b54, one MI50, Vulkan under RADV, Qwen3-8B Q8_0, no split, four runs a side in turn, tok/s after 512 and 16384 tokens): at bf16 replies 6.57 -> 35.09 and 6.36 -> 29.16, prompts 394.5 -> 397.8 and 306.5 -> 306.5; at f16 replies 77.20 -> 77.26 and 54.14 -> 54.12, prompts 845.0 -> 846.2 and 517.7 -> 517.5.
- **`backend-vulkan` whole and green** with this head's `src/` and `tests/`: on one MI50 (RADV) and on the R9700 PC (Windows Vulkan driver).
- **Bench programs:** the R9700's was built on that PC from 154f17d16 (c54436b8d and the bench, not for main), sha256 424292088e26fb28; the MI50 run's comes from build job rowblock10-bench at c54436b8d, sha256 7e1e78c59333de1a, and its other programs from job rowblock7-build.
  Both give K-quant weights 768 inputs where the others have 640, so an odd K part is checked with Q8_0 and BF16 weights only.
- **Left:** the landing gates. After it the same for `--dtype f32` (PR 4377), and a form that reads weights by four neighbouring lanes.
- **Gotchas:** devices with 32-lane subgroups keep the float tile. The other quantized types keep it too.

### The hosted Linux ROCm build in two jobs (2026-12-31, branch ci/rocm-build-two-parts on main 4cb48478f3, issue 3925)

- **Goal:** the hosted Linux ROCm build, 60 to 94 minutes and the last job to end in most runs, takes about half as long without a check less.
- **Done:** two jobs share the programs and the 13 GPU targets, and `.github/test_ci_scope.py` holds every target to one of them, both program groups and each part's checks (docs/CI.md, The Linux ROCm build cut in two). Hosted run 53003815624 passed with all 18 jobs; the two took 27 and 35 minutes.
- **Left:** lands by fast-forward; then the Vulkan job, the longest of that run with 78 minutes, cut the same way (issue 4293, point 2).
- **Gotchas:** no job of this workflow links one binary with all 13 targets before a landing, so a landing's own ROCm build keeps the default list; the nightly build after it has them all too.

### What a kernel's place costs, and the synthetic model's wide heads (2026-12-28, branch pageshift11/keepers, issue 2439)

- **Goal:** keep what the block of a reply step's kernels (PR 3172, not landed) found: the kernel its lists missed, the figures, and the tests that do not need the block.
- **Done:** [DEVICE-TUNING](DEVICE-TUNING.md), Telling a small model's loss from its kernels' places, has the missing kernel, the block's gain on Qwen3-0.6B Q8_0 (451.8 to 485.5 reply tok/s on one MI50) and its loss on Qwen4-35B-A3B Q8_0 (141.71 to 139.78 on two at tensor width 2), taken apart in 12 arms.
  `synthetic_model` writes `attn_q` and `attn_output` at the width of the heads together, which the loader refused for Qwen3-0.6B's shape; `model-validation` holds it, and `prefill-scope` holds the extent by which a device tells a reply's step, and a verify of drafts, from a prompt.
  No kernel, no shader and no path of a loaded model changes; `llmx bench` without a model keeps its shape, whose heads are as wide as its embedding.
- **Left:** nothing in this change. PR 3329 places a step's kernels at load without moving any in the modules, for steps of at most 32 KB on one card; it leaves a tensor group's where they are, so Qwen4 at tensor width 2 keeps depending on main's places (issue 3756).

### The flags component leaves out the line on queues the driver stopped (2026-12-31, branch fix/flags-held-queues-note, issue 4373)

- **Goal:** the suite on a card does not go red by chance on the line PR 3779 added, which comes when the system moves memory.
- **Done:** `common.strip_device_notes` leaves it out beside the notes on a card's neighbours, for `common.run_process`, `common.run_cases` and the flags component's own runs. Planted runs in the words of the source hold it, and hold that any other line about the queues stays. Two runs with the same lines in another order are reported as that.
- **Left:** the flags component on an MI50, which the landing's suite runs.

### MXFP4 rows of zeros on Vulkan (issue 3036, branch perf/mxfp4-zero-blocks, on PR 3034)

- **Goal:** an f16 or int8 reply of an MXFP4 mixture runs its experts at the kernel's own speed.
- **Cause (read, then measured):** a block of zeros is stored with scale byte 0, and that scale marked its row as unsafe, so the row was summed again in double, one value after another. In the measured Qwen3.6-35B-A3B file 41.4% of the gate and up blocks of layer 0 are such blocks, 1.6% in layer 1, under 1% in each later layer of the 8 checked.
- **The file (measured by counting blocks):** no vendor's MXFP4 of this model was at hand, so our own script wrote it from the Q4_K_M file. The zero rows are the model's own: in the first 8 experts of layer 0 the Q8_0 file has the same 1593 of 4096. Sampled MXFP4 files of gpt-oss-120b and NemoChonk-Nano-95B-A7B hold no zero block, nor do DeepSeek-V4.1-Flash's sampled experts, so those models gain nothing.
- **Done:** the row kernels mark a subnormal scale only where the block's integer sum is not zero, the float tiles a scale outside the range only where the block holds a nonzero code, and the integer tile's copy gives such a block scale 0. `mxfp4-vulkan` holds a row's bits to those at an ordinary scale byte; it fails on the test commit and passes with the change on an MI50.
- **Measured, tok/s** on one MI50 (Vulkan, RADV), MXFP4 files, one user, `generate` on real prompts with 200 reply tokens in a timing lane, medians of 3 to 12 rounds in rotated order, one text a cell, the kernel group's code (fe80121a86) -> PRs 2680, 3034 and this change together:

| file, dtype | prompt tokens | prompt tok/s | reply tok/s |
|---|---|---|---|
| 8 layers of Qwen3.6-35B-A3B, f16 | 2782 | 1051 -> 2503 | 96.6 -> 243.1 |
| the same, f16 | 15854 | 1198 -> 3487 | 94.4 -> 226.8 |
| the same, int8 | 2782 | 987 -> 2291 | 95.4 -> 241.7 |
| the same, bf16 | 2782 | 676 -> 1876 | 21.5 -> 38.2 |
| the same, f32 | 2782 | 900 -> 1893 | 43.2 -> 43.1 |
| the same, f16, shader cache filled | 2782 | 1219 -> 4539 | 109.1 -> 338.3 |
| 4 layers of it without a block of zeros, f16 | 2782 | 8711 -> 8742 | 464.6 -> 468.2 |
| the same, f16 | 15854 | 7716 -> 7737 | 443.2 -> 444.3 |
| the same, int8 | 2782 | 9626 -> 9654 | 496.8 -> 495.5 |
| the same, bf16 | 2782 | 4945 -> 6736 | 49.1 -> 53.6 |
| the same, f32 | 2782 | 6531 -> 6551 | 59.0 -> 59.0 |
| Qwen3-0.6B, f16 | 2716 | 5245 -> 5323 | 271.7 -> 271.6 |
| the same, f16, empty shader cache | 2716 | 3443 -> 3489 | 235.4 -> 235.9 |
| the same, f16 | about 15800 | 2504 -> 2519 | 156.9 -> 156.8 |
| the same, int8 | 2716 | 5244 -> 5319 | 271.9 -> 271.8 |
| Qwen3-0.6B, bf16 | 2716 | 2455 -> 2449 | 43.1 -> 43.8 |
| Qwen3-0.6B, f32 | 2716 | 2365 -> 2390 | 91.2 -> 91.2 |

- The first five rows and Qwen3-0.6B's bf16 and f32 rows start each run with an empty shader cache, so their prompts include compile time; the others have each program's own filled cache unless the row says otherwise.
  Qwen3-0.6B's f16 and int8 rows and the row with 4539 ran the final weight copy, all others the change's first form, which differs in that copy alone, and f32 and bf16 never run it.
- The 4-layer file is layers 4 to 7 with each row of zeros replaced, so its rows show what a mixture without such blocks gets; there the 16-column tile takes 177.4 -> 176.3 ms of the prompt.
- **Measured, `serve`**, the same card type and file in a timing lane, 2048 prompt and 200 reply tokens a request, two rounds an arm, every reply complete; reply tok/s of all users over the whole run, and the median time to the first word:

| dtype, users | reply tok/s | first word |
|---|---|---|
| f16, 1 | 62.5, 62.9 -> 196, 185 | 1.34 -> 0.44, 0.51 s |
| f16, 4 | 69.6, 69.5 -> 218, 219 | 4.9 -> 1.67 s |
| int8, 1 | 63.9, 63.7 -> 210, 203 | 1.30, 1.29 -> 0.39, 0.42 s |
| int8, 4 | 71.6, 71.7 -> 240, 240 | 4.8 -> 1.50 s |

- The `serve` runs are of an earlier head of this branch, whose tiles found a block of zeros another way, against PR 3034's code.
- **An ordinary file lost about 1% of its prompt to the weight copy** (Qwen3-0.6B, fe80121a86 -> this change's first form, cold shader cache, 12 rounds): 3336 -> 3301 tok/s at f16 and 3384 -> 3341 at int8, replies level. Its f16 and int8 prompts run the integer tile on a copy of the weights that every pass makes again; the test for a block of zeros read the block's 16 bytes once more in each wave, and `copy_mxfp4` went from 18.76 to 23.75 ms of a 510 ms prompt with every other kernel level.
- The copy now gives a block to one thread, which reads its 17 bytes as five words, tests and widens a word's eight codes at once and writes all nine words.
- Its arithmetic works on the eight codes of a word at once, a nibble each (`fp4_magnitudes` in `qdecode.glsl`, beside `fp4_value`, which the integer tile now uses on the file's own blocks, issue 3357), since a first form that widened four codes at a time took 72 vector registers in place of 48 and 12 waves in place of 16 on gfx1201 at wave32.
- **The copy alone** (one MI50, Vulkan, the 196 matrices of Qwen3-0.6B, a barrier after each, 40 rounds in turned order, twice): 2.37 ms for PR 3034's copy, 3.16 for this change's first form, 1.89 for five words with four codes at a time and 1.90 for this one. A loop over the four words that the compiler does not unroll takes 4.46.
  Every block equals a CPU copy's, except that PR 3034's copy keeps the scale of a block of zeros by design, so it differs in the 9514 such blocks the check plants and in no other.
- On an R9700 under Windows (AMD's driver 26.12.1, the quieter of two cards) the same four take 1.47, 1.60, 1.15 and 1.11 ms, and the driver gives them 17, 18, 43 and 23 vector registers; it does not say which wave size it picked.
- The copy's code (RADV, PR 3034's copy -> this one): 48 vector registers and 16 waves on gfx1201, navi31 and navi21 at wave32, as before, 24 and 10 on vega20, no spill; 151 to 172 instructions for a block's nine words where the older one had 120 to 160 for one word. RADV takes wave64 for it on gfx1201 unless `RADV_PERFTEST=cswave32` is set.
- **An ordinary file no longer pays:** with the final copy the four Qwen3-0.6B prompts at f16 and int8 above are ahead of the kernel group in 10 to 12 of 12 rounds, where the first form was behind in 12 of 12 with a filled cache (5245 -> 5197 at f16, 5244 -> 5194 at int8, 2504 -> 2492 at 15,800 tokens), and every reply is level.
  The copy takes 18.7 ms of a 2782-token `bench --profile` prompt before, 23.7 with the first form and 11.2 now.
  Issue 3357 asks for a copy that is kept, since the weights do not change between passes.
- Device time in `bench --profile` runs of the earlier head: the experts take 7.7, 6.9 -> 0.40, 0.39 ms a reply token at f16, 7.2, 6.5 -> 0.40, 0.52 at int8, 10.6, 11.1 -> 4.6, 4.5 at bf16 and 3.2, 3.1 -> 3.2, 3.1 at f32, whose row kernel this change leaves as it was; the tile takes 2.03 to 2.13 -> 0.35 s of the prompt at all four.
- The zero rows sit in the first layers, so the gain is a fixed time a token and a smaller share of all 40 layers, which no file here holds in MXFP4.
- **Compiled code** of this head (RADV's compiler, vega20, navi21, navi31 and gfx1201, wave32 and wave64, 98 builds of the changed modules and the f32 rows): vector registers, waves, spills and scratch are PR 3034's in every one, none spills, and the f32 row kernels and the integer tile are the same code. On Vega 20 the 64-column tile has 9 or 10 more instructions than PR 3034's and the 16-column one 20 fewer. The weight copy was rewritten after that comparison.
- **HF** (measured on one MI50 with the final shaders, 6e83f7957d, Qwen3-0.6B MXFP4 at f16, `tests/baseline_mxfp4.py`): the figures are PR 3034's to the last printed digit. Against HF on the file's own weights the largest top-10 logit error is 0.00588 with top-1 6 of 6, the NLL differs by at most 0.000237 of the 0.010 allowed over the whole text and by at most 0.000286 of 0.020 in windows.
- **Checks of the final shaders** (6e83f7957d, one MI50, Vulkan): the whole `backend-vulkan` test passes with `--isa`, `mxfp4-vulkan` passes 1315 cases with every code read back at every place and byte offset, and of the suite's 47 components 46 pass and `baseline` is skipped, `nvfp4` among the passed (issue 2832).
  The rebase onto the wave of 27 Dec left every shader and Vulkan file of this change as it was, so these and the timings carry over.
- **Checks on the wave of 27 Dec** (d722a6cd48, on af5ce6fc06): CTest and the CPU suite pass, with the device tests and `baseline` skipped there; what came after is docs alone.
- **Left:** the card suites and the hosted run of the wave this lands in.

### The gated sparse merges call merge_sums (2026-12-28, branch perf/gated-merge-one-owner on wave E ab9fd5f2c, issue 3395, PR 3619)
- **Goal:** `llmx_sparse_attention_vec_merge_gated` and `llmx_sparse_attention_vec_merge256_gated`, Qwen4's decode merges, load four splits' values before they wait, through `merge_sums`, the one owner of the split merge, in place of a merge of their own that waits for every split.
- **Done:** the change and its failing test (rocm-isa asks both kernels for 4 loads in flight; `gated_sparse_attention_bits` runs 6 and 9 splits). Kernel alone on one MI50, all 32 cells below main's four copies at two addresses, with main's bits, the output cleared before each check ([DEVICE-TUNING](DEVICE-TUNING.md)). That comparison with main's program is the independent proof of the bits, since both sides of the backend test now go through `merge_sums`. On an RTX 3090 that form was up to 3.4% slower than main's at 2 splits, so under CUDA both kernels keep main's own (`GPU_MERGE_EACH` in `port.h`), held by `cuda-sass`. 32-lane waves keep main's form by the same switch: on an R9700 the forms with `merge_sums` win at 8 splits and more and lose cold elsewhere, and gfx10 and gfx11 are not measured.
- **Measured:** Qwen4-35B-A3B Q8_0 at int8 on two MI50s (ROCm, tensor width 2, one request, 256 tokens replied, median of 6 rounds, main's program twice) is level with main and its greedy ids are main's: after about 2k tokens the prompt reads at 3562.22 -> 3564.45 tok/s and the reply at 143.94 -> 144.41, after about 16k at 3262.02 -> 3265.01 and 138.16 -> 138.44. One of the change's six replies after 16k ran at 132.96, main's slowest at 137.84. The profile of both cards lists `llmx_sparse_attention_vec_merge256_gated`. The gain of 0.1 to 0.3% is inside the rounds' spread, so CHANGELOG has no line.
  `gated_sparse_attention_bits` passes on an MI50, and all 358 F32 kernels have main's machine code on each of the eight CUDA targets. `backend-cuda` runs that test from here on; it passed on the RTX 3090 with the form before.
- **Compiled code (READ, 13 ROCm targets):** no kernel changes but these two, and on the 32-lane targets they are main's; none spills.
- **Left:** nothing here. A shared kernel edit on the way there asks for the CUDA comparison again. On the R9700 a second form lost too, cold at 2 to 5 and at 8 splits (docs/DEVICE-TUNING.md), so 32-lane waves keep main's form, which `rocm-isa` holds to no exchange before the first barrier; a kernel of its own from 9 splits on was faster alone, by too little, as calculated, to show in a model; no model round was run (issue 3830).
- **Gotchas:** no form with more splits in flight passed for the dense merge, so `merge_sums` is unchanged. The 128-wide kernel changes too: 2, 5, 9 and 16 splits take 3.79, 3.86, 4.33 and 4.77 us on one MI50 against 4.54, 5.65, 7.16 and 9.31, kernel alone.

### A reply keeps its place beside a prompt's last chunks (issue 3339, branch fix/last-chunk-reply-place)

- **Goal:** on a split no running reply waits out a whole chunk once a prompt's last chunk is formed.
- **Done:** `passes_in_flight` takes the clients' chunk passes in flight (`Scheduler::chunks_in_flight`) and gives the replies one place beside them, where the round fell back to a pass a stage and two chunks over two stages left none; a prompt read with no reply running takes no such place.
  Keeping the replies packed until those chunks retire was tried beside it and left out (PR 3340).
- **Tests:** `server-passes-cpu` `last_chunk` holds it in the scheduler, that the last chunk still gets its turns included; `server-passes` holds the rule by hand and in its replays.
- **Measured:** `serve`, ROCm, Qwen3.8-27B Q8_0, no drafter, six servers an arm in turn, medians, landing J 2a073e3f17 against this change on it (7adcf68310); every line of the rule frozen before the runs is met in both cells (PR 3340).

  | Cards, prompt beside replies | longest wait past the last chunk, s | prompt's first word, s | replies, tok/s |
  |---|---|---|---|
  | 4 MI50, two stages of width 2, 2048 beside 1, first question | 0.126 -> 0.058 | 4.440 -> 4.480 (+0.9%) | 19.84 -> 20.31 |
  | the same, second question | 0.122 -> 0.058 | 3.885 -> 3.920 (+0.9%) | 20.82 -> 21.23 |
  | 2 MI50, layer split, 2048 beside 4, first question | 0.174 -> 0.171 | 7.760 -> 7.835 (+1.0%) | 17.04 -> 17.80 |
  | the same, second question | 0.514 -> 0.478 | 5.615 -> 5.645 (+0.5%) | 16.02 -> 16.47 |
  | 2 MI50, layer split, 8192 beside 1 | 0.493 -> 0.433 | 19.885 -> 20.065 (+0.9%) | 3.21 -> 3.39 |

  On two cards a gain is claimed for the first question alone, whose median lies below every value of the base.
  One of the six servers with this change had a reply wait 2.07 s at that question, against at most 1.12 s in the base: two 512-row chunks were formed 10 ms apart before the replies' pass came back, while the prompt still had rows left, where this change's limit is the base's.
- **Left:** the server component on one MI50, then the landing.
  The cells ran on landing J and do not hold the figures of a later main; what landed since does not take the place away (READ).
  A short prompt beside another prompt or behind a ride (2919) needs a replies' pass that carries a prompt's rows, and 0 of the 8034 passes of the 24 servers did.
  The turn rule of issue 3014 (`leaves_turns`) refuses only a second replies' pass, and this place is always the first one's.
  A reply still waits behind the jobs' passes in flight as before, since those count for no place.
- **Gotchas:** PR 3016 keeps a second replies' pass from a chunk's stage by the stages' prices (`leaves_turns`) and leaves this limit as it was; the two rules hold beside each other.
  PR 3171's test has the same `Lasting` stage, so whichever lands second keeps one of the two.

### The code prefetch is no write to memory for the compiler (2026-12-31, branch perf/prefetch-reads-only on main 4cb48478f, issue 4001, PR 4002)
- **Goal:** kernels that read their own code ahead keep the scalar loads they would have without that read.
- **Done:** `GPU_CODE_PREFETCH_AT` in `port.h` takes the pc by an `asm` without `volatile`, which the compiler took for a write to memory. `rocm-isa` counts the lane reads of five kernels (`LANE_READS`), red without the change.
- **Three kernels keep `volatile`:** `llmx_conv_ring_sum`, `llmx_conv_ring_mix4` and `llmx_delta_product_step` pass it to the macro, since without it they spill more scalar registers on gfx90a, gfx942, gfx950 or the 32-lane targets (`conv_ring_sum` on gfx942 115 -> 130). `rocm-isa` holds their counts (`SCALAR_SPILLS`); issue 4020 has the timing left to do.
- **Two more keep it for their speed:** without it `llmx_moe_step_up_q8_0_walk4` took 9.896 -> 9.982, 11.528 -> 11.671 and 15.727 -> 15.931 ms (0.9, 1.5 and 1.3% more, medians by round) at 1, 2 and 4 sequences of Qwen4-35B-A3B Q8_0 at f16, and `llmx_moe_step_up_q8_0_n` 19.465 -> 19.703 ms (1.0% more) at 1 sequence at int8, on two MI50s at tensor width 2. Both change alike and in nothing else of weight: the entry's expert number is read by `s_load_dword` in one wait with an argument load, and the last arguments are asked for behind that wait. `rocm-isa` holds the wait (`ENTRY_WAITS`).
- **Two more keep it untimed:** `llmx_moe_step_down_iq2_s_q6_k` and `llmx_moe_step_down_iq3_s_q6_k` (`step_pair.gpu`, gfx906 alone), new on main since the first compare. Without it their argument loads move and merge, with one wait fewer and other scalar registers for 89 of 1804 instructions, which is more than the compare's frozen rule lets move; nobody has timed them, so they keep main's code.
- **Compiled code (READ, gfx906, against main 4cb48478f):** 130 kernels change, counted per module file: in 108 instructions before the first loads change places alone, and 20 of the other 22 have 1 to 5 vector loads fewer. None has more vector loads, vector registers, spills or scratch; some have up to 3 more scalar registers. `llmx_q4_k_routed_tile8` goes from 30 lane reads to 3. `rocm-isa-loops` holds `llmx_delta_step` at its new count, 44 dword loads for 46; its hot loop stays.
- **CUDA:** the macros place nothing there, and no shared header gains or loses a line, so the preprocessed units are byte equal to the base's, line markers included, and `tools/code_compare.py cuda` compiles nothing.
- **Other targets (READ):** on all 13 targets no kernel has more vector registers, spills, scratch or shared memory than main. 27 kernels change on gfx942 and 7 on gfx1201, by the same rule as on gfx906, and the kernels that keep `volatile` have main's code on all three.
- **Measured, tok/s:** Qwen3.6-35B-A3B Q4_K_M at int8 on one MI50, ROCm, `generate` on real prompts, one build with main's kernels against the same with this change's, 8 rounds, equal ids: a 2k prompt reads at 2773.23 -> 2817.23 tok/s (+1.56%), a 16k prompt at 1974.48 -> 1997.26 (+1.12%), and the replies are level (147.22 -> 147.10 and 140.03 -> 140.02).
- **Measured, device time on MI50s, on an older main:** `llmx_q4_k_routed_tile8`, 11.8% of that model's prompt of 256, 16.50 -> 15.02 ms (9% less). No other kernel whose loads changed is slower, and no gain is claimed for one: Qwen4-35B-A3B Q8_0 at int8 and f16 and Inkling-2-Mini UD-Q4_K_XL at int8, two MI50s at tensor width 2, 1, 2 and 4 sequences. `llmx_moe_step_up_mxfp4` alone at int8, 5120 in, feed-forward 2304 169.809 -> 169.648 us and 1152 94.909 -> 95.024 us, the same bits.
- **Checked:** `rocm-isa` and `rocm-isa-loops` pass on all modules, and `rocm-isa` fails on main's by the five lane reads alone. The whole `llmx-backend-rocm-test` passes on an MI50. That test and the model round ran with the modules from before `llmx_moe_step_down_iq2_s_q6_k` and `llmx_moe_step_down_iq3_s_q6_k` took `volatile` back; every other kernel is the same code. CTest and the suite passed on an MI50 on an older main.
- **Left:** CTest and the suite run on the landing's head.
- **Gotchas:** a non-volatile `asm` may be moved or dropped when its result is unused; the prefetch's own load is volatile and holds it. `rocm-isa` holds its place before the first load for `llmx_delta_step` and `llmx_hc_mix_q8c` alone. The loads that turn scalar go through the scalar cache, so they may read only what is finished before the launch. An added comment line in a shared header moves CUDA's line markers, and cicc does not repeat its own text, so its PTX is then no longer byte equal (docs/TESTS.md, Compiled-code compare).

### The held checks of `arch-deepseek4` count the scheduler's decisions (issue 2272)

- **Goal:** the four checks of the replies' share beside a held prompt go red for a fault of the scheduler alone, and not on a machine with too few free processors.
- **Done:** `--held` counts on the planted card's own planned times, with a held step that stands until a replies' pass waits; `--held-strict` keeps the bounds on what the steps really took (`docs/TESTS.md`). No source under `src/` changes.
  On one device the prompt beside replies slower than its layers has its first slice within 4 of their passes from its sending and is read within 7 from there, and one more for each stage the planted card stood; the bound of 20 tokens of each reply counted those stands and the 20 to 29 tokens before the sending too (issue 3369).
- **Measured (CPU):** the eight counted cases find nothing in 20 runs with free processors and in 20 beside 12 busy loops on the runs' 4 processors.
  A replies' pass posted late fails all eight in 2 runs each way; the replies' share at a quarter and the prompt's time doubled each fail the cases `docs/TESTS.md` names, in 1 free and 2 loaded runs.
  `--held-strict` passes 4 runs with free processors, fails with a 70 ms pause before every eighth replies' pass, and beside the busy loops fails 2 of 4 runs with nothing planted.
  A long prompt's slices alone over devices of unequal speed are judged by order too (issue 3464): the slow card stands in a slice's last step until the first has begun its last step of the next, and `--held-strict` keeps the count of steps left. That count went red on the hosted Intel Mac in 2 of the 6 finished runs from 173e21b4e3 to 5d58af305c with no fault planted.
  In 5 prompts each over 2 and 4 devices the order holds free, twice beside 12 busy loops on 4 processors and on 1 processor beside 2, and a slice formed only once the slow device has run the one before fails every prompt in all three.
  A slice formed 700 ms late passes `--held` and fails `--held-strict` in 1 of 5 prompts over 2 devices and 5 of 5 over 4; with nothing planted 21 and 10 steps are left there. The Mac's 6 steps left did not come up in 88 prompts of the old count, free or loaded, so what delays it there is not known.
- **Left:** the pass that reads the short prompt in the slow-device case is outside the count until issue 3243 is repaired; the change that lands second takes out `to_come < all` in the test and the sentence in `docs/TESTS.md` that excepts it.
- **Gotchas:** a pass late by time alone shows only in `--held-strict`, so each landing that touches the scheduler runs it with free processors or at a high CPU weight.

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
  `expert-tier-waves` also has copies back that land late, and `backend-rocm` holds a copy back to the ticket of the kernel that wrote its slot.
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
- **Left:** nothing. The down block of 32 rows behind a row limit, which takes 3.3 to 7.2% off a step from 8 rows of 512 values on, is closed without landing by its frozen rule (issue 2996, docs/DEVICE-TUNING.md).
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
- **Open, on main too (issue 2893):** `ExpertStage` gives the first guess after a load ticket 0, so the zeros of its staging buffers could go over that guess (read, not seen in a run); this change does not widen it, and PR 2278 replaces the stage.
- **Gotchas:** a block that copies must read the ticket in the exchange before its pair, or a failed ticket beside fresh words copies; `land` refuses a piece in any pinned allocation other than its word's, since only registered memory is in the table it asks.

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
  - A log line for a device that can give nothing up (issue 2230).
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
- **Second try (2026-12-27):** prompts 2 and 3, which end in a reply people wrote, are refused too, at 0.417 and 0.482 of the raw input's median window where 0.5 is the least ([PRECISION](PRECISION.md), Qwen4-35B-A3B 16k depth limits).
  The protocol was fixed before their ids existed and draws no further prompt; no limit was made and llmx read neither.
- **Left:** the input stays "not qualified"; another way needs a new protocol and the project owner's word (issue 2939).

### A tensor group's sum that gives up while requests are served (issue 2440, step 1 landed with land-20261225)

- **Goal:** no reply and no kept history holds rows of a sum that gave up, and no request ends for one.
- **Done:** step 1: `Collective::gave_up` is true for good on the CPU's stand-in, ROCm, CUDA and Vulkan, `Model::rows_lost` compares it where rows are read or kept, and no reply is given out on such rows; a history kept before its last slice is done stays unchecked, with its copies, until that slice is done, and no pass waits for it; `server-passes-cpu`, `gpu-core`, `backend-rocm` and `backend-vulkan` plant it.
  - `given_up_then_cancelled` cancels from inside the planted sum: its cancel from another thread came too late 12 times in 12 on the hosted Intel macOS runner, and its sums lay before the first whole block, where no history is kept.
- **Done:** step 2: `Scheduler::recover` treats a lost sum as an expert that never came, but reads the rows again beside the other requests; a warm-up whose sum gave up runs once more on the group joined anew, and a third run is no longer needed.
  A message boundary a request still holds for its first token goes with its lost rows (`Cache::drop_unchecked`), behind an expert's fault too, where it was kept before; `held_boundary_behind_lost_rows` plants both.
  Step 3 is covered by the unchecked histories of step 1 (issue 2452), copies in host memory and on disk included.
- **Done:** step 4: `Scheduler::recover` joins the group anew (`Scheduler::settle_sums`), a second loss within an hour leaves it on the slow path, and it joins anew once that hour is over, under load as well (`Scheduler::rejoins`); `joined_anew_in_serving`, `joined_anew_under_load`, `joined_anew_behind_copy`, `drained_in_every_context` and `warm_after_give_up` hold it.
- **Measured:** two losses planted while two requests decode, Qwen3.8-27B Q8_0 at int8 on two MI50s at tensor width 2, two runs of a bench build of an older head whose wait after a loss is 40 s and not an hour, on a rig other jobs used: in both runs the group joins anew after each loss, the second time under load, and the 88 and 79 texts of 6 prompts are equal per prompt.
  Both requests together decode at 81.1 and 81.9 tok/s before a loss, 74.3 and 75.1 on the slow path and 80.9 and 81.6 after the join.
  In the second run the join falls into a 16896-token prompt sent 4 s before it is due, and the longest pause of a running reply there is 527 ms, against 749 ms beside such a prompt before a loss, 497 ms beside a shorter one on the slow path and 592 ms after the join, so the join adds no pause longer than those a prompt's passes make anyway.
  A third run, of a bench build on the finished change, decodes both requests at 81.9 tok/s before a loss, 74.8 on the slow path and 82.2 after the join, and its 79 texts of 6 prompts are equal per prompt.
  There the longest pause is 523 ms where the join falls into the 16896-token prompt, against 745 ms beside such a prompt before a loss.
- **Left:** reply speed lost on Vulkan tensor groups with the stack that holds step 1, cause open (issue 2502): one user on four cards 202.3 -> 197.2 tok/s and 8 users on two cards 670.3 -> 654.4 tok/s, in the record of land-20261225 ([STATUS-2026-12](STATUS-2026-12.md)).
- **Gotchas:** room taken from a history whose slice is still queued waits for that slice, as on main (`Model::reset`).

### A start that outlasts a driver's stop (2026-12-29, branch fix/start-outlasts-stop, issue 4017)

- **Goal:** a start does not end because the driver kept the process's queues stopped for 10 s, and a dead copy engine is still told.
- **Done:** a copy ring's first copy is given up only after 10 s in which the device ran its main stream (`CopyRing::await_first`, `docs/src/backends-gpu.md`, Copy rings), or after 120 s in one piece in which it ran nothing; `gpu-core-copies` holds a stop of 13 s, a dead engine and a device that runs nothing.
- **Checked:** the held start on an MI50, where the old limit of 10 s ended 2 of 4 held starts and this change none of 15; the suite and `backend-rocm` on one MI50 at the head of the stack up to issue 2440, where `flags` and `server` were red by the driver's queue stops alone (repairs in PRs 4390 and 4432) and both passed whole with those repairs.
- **Left:** the landing.
- **Gotchas:** `evicted_ms` grows only once the queues go on, so it cannot tell a stop that still lasts.

### A copy ring that moves without holding the lock (2026-12-30, branch fix/ring-move-lets-go, issue 4371)

- **Goal:** a copy that never ends is told after about 10 s while a kernel's copy ring moves to another stream too, and no landing stands at the lock meanwhile. It lands directly behind fix/copies-outlast-stop (issue 4252).
- **Done:** `move_ring` waits with the lock free, and a direction whose ring found a call made meanwhile takes no more until it has moved, counted as `moving` (`docs/src/backends-gpu.md`, Copy rings). `gpu-core-copies` holds the dead copy, landings and copies back asked for without a pause, and a move beside copies back that stand still.
- **Checked, CPU only:** `gpu-core-copies` passes three times of three, and `gpu-core` and `gpu-core-host-ring` pass.
  On the code before the change `gpu-core-copies` fails in six checks: the dead copy is not told by the copies the other way and comes too late, and landings and copies back are held up and not counted as turned away.
  Its check of a move beside copies back that stand still passes there too, and fails alone where the witness still goes to the ring that is to move.
- **Checked on an MI50:** the suite and `backend-rocm`, as for issue 4017 above.
- **Left:** the landing.
- **Gotchas:** where a load moves the ring to the device before the ring back is open, a dead copy is still told by the wall clock, after 120 s.

### A running backend that outlasts a driver's stop (2026-12-30, branch fix/copies-outlast-stop, issue 4252)

- **Goal:** a stop of the process's queues does not fail a backend that runs, and a dead copy engine is still told. It lands directly behind fix/start-outlasts-stop (issue 4017).
- **Done:** a direction whose copies stand still for 1 s has the other direction's ring show by 8-byte copies whether the device runs; 10 s of that fail the backend, and 120 s by the wall clock where nothing shows it (`docs/src/backends-gpu.md`, Copy rings). `gpu-core-copies` holds stops of 13 s, dead engines, a long call and the move of a ring.
- **Checked:** the suite and `backend-rocm` on an MI50, as for issue 4017 above.
- **Left:** the landing.
- **Gotchas:** without the ring back to host memory, which opens only for expert frames there, a dead engine is told after 120 s instead of 10.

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
  On the Radeon VII through Vulkan the `nemochonk` (its image checks included), `image`, `vision` and `chat` components pass on the tiny files.
  On four MI50s under ROCm (28 December, program 51ac1c28ed0d, layer split) the published Nano MXFP4 file answers the same question at `f16` within 0.151 of the file reference's logits, its top-1 at 122 of 122; at `int8`, the opt-in below the default precision, the largest error is 6.75 and the top-1 is 109 of 122, which no bound judges: this file has none for `int8` yet, so it is a measurement and no pass (Left).
  Through `serve` there, a follow-up of a 637-token first prompt with two pictures reuses 576 tokens, and its 64-token reply equals a fresh server's.
  That program is older than main's merged router and stream calls; the run has not been repeated since.
  The CPU suite passes on Linux (57 components, `baseline` skipped without its model).
  The published Nano file describes the same photo rightly through `serve` on the CPU ([IMAGES](IMAGES.md), Through the server).
- **Left:** a bound for `int8` on this file, and whether `int8` errs more on a prompt with a picture than on one without; the drafter's acceptance after an image.
- **Gotchas:** the MTP block reads `[IMG]`'s embedding at every image row, and the file's template keeps a text before its image where mistral_common puts the image first ([NEMOCHONK](NEMOCHONK.md), The vision tower).
  A plan with `text_position_images` never feeds picked ids on the device (`passes.hpp`, `history.hpp`), so a later `embeds_fed` for Nano would be off for every file; the condition should then ask whether the sequence holds images.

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
  The 20 second and two-hour limits are shared by every account, as docker/README.md says; whether each account gets its own is the owner's choice (issue 1191).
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
  A plain HTTP connection carries one request: the proxy checks one address, so it closes the connection when bytes follow that request's body, also where the site ignores `Connection: close` (issue 1856).
- **Left:** lands by fast-forward; a port the router forwards back to the Docker host is still reached, as docker/README.md says, and the refusal of near addresses is not measured over IPv6.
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

### Mistral 5 Nano's delta product in one launch (2026-12-25, branch perf/nemochonk-delta-launch)

- **Goal:** the conv, the delta product and the gated norm of a decoded row run as one launch in place of three, with main's bits; the idea is AGY's, from V13.
- **Done:** `Backend::delta_step` takes products that already ran (`DeltaStep::projected`; without it a step that lacks a matrix is refused), `nemochonk` calls it, and the GPU backends serve it with `llmx_delta_product_step` (the plan row `delta_product_step:0`); the plan twins compare output and state with the three launches bit for bit.
  Under `--kernels generic` no row of the plan is live, so the conv, the delta rule and the norm run as three general kernels; `backend-rocm nemochonk` (`delta_paths`) and the `nemochonk` component on ROCm hold which path ran and its bits.
  Compiled alone on gfx906 it takes 166 VGPRs with no spill, 1854 instructions and 588 in the row loop, where its first form took 185 with 16 spilled SGPRs, 2166 and 1149; on gfx942 172 with none against 187 with 35.
  On one MI50 `backend-rocm nemochonk`, the plan and the twins pass at badd21ac6, and the launch beats the three at 1 to 8 rows a view, 12.8 us against 21.2 at one row of 6 heads (docs/DEVICE-TUNING.md), so `kDeltaProductViewRows` is 8, where the bench stopped and not where the three launches win (issue 2981).
  All 13 ROCm targets build, `rocm-isa` and `rocm-isa-loops` pass, and `rocm_rows.tsv` has the kernel and its plan row.
  On four MI50s every logit row, the greedy ids and 8 mixed requests of Nano MXFP4 equal main 92ca042bd's, and one user's reply goes from 90.4 to 94.6 tok/s (docs/DEVICE-TUNING.md).
  Over six starts a program a 2048-token prompt reads at 879.3 -> 881.2 tok/s and the reply after it goes from 90.2 to 94.4.
  This change lands by fast-forward together with PRs 2514, 2761 and 2789 and the test repair 3290 on 10c657614, where ROCm CTest passes 126 of 126 (15 skip without a card) and CPU and Vulkan CTest 138 of 138 (28 skip without a card).
  The landing timing has Qwen4-35B-A3B Q8_0 at int8 on two MI50s at tensor width 2 under ROCm 7.2.1, one user, 1901 + 256 tokens, 32 and 16 fresh starts, the code below this group (a54f67c65, one file in two arms) -> the four together: reply 144.22 -> 144.09 tok/s (-0.10%, 95% -0.19 to +0.06), prompt 3567.31 -> 3566.41 (-0.01%, 95% -0.06 to +0.03), so nothing is slower there and nothing faster.
  PR 2514 alone replies there at 144.70 tok/s, 0.42% above the four together; a run that moved only the kernel modules puts such a step on where the kernels lie in memory (+0.38% of +0.40%, 16 of 16 rounds) and shows none for their code (issues 2439 and 3239).
  On landing group 4 (1fb7c650c), group 4 -> the four together, one user, ROCm, medians of fresh starts: the same cell at f16 replies at 101.40 -> 101.50 tok/s and reads at 2572.45 -> 2573.36.
  Two earlier runs of the Q8_0 cell compared group 4 with the four together before the restack, 1901 + 256 tokens, group 4's file in two arms, and neither is a pass.
  The first, 6 starts an arm on 26 December, was judged a loss: reply 144.09 and 144.34 -> 142.48 tok/s, prompt 3594.22 and 3595.87 -> 3582.99.
  The second, a diagnosis of 6 starts an arm with 5 repeats each on 27 December, did not reproduce it: reply 145.71 and 146.08 -> 145.89 tok/s, prompt 3564.38 and 3563.91 -> 3564.61, forced reply 155.16 and 155.23 -> 154.99.
  In the second run PR 2514 alone replied at 146.67 tok/s, faster than every other arm in all 6 rounds, which the first run does not show.
  Mistral 5 Nano MXFP4 at int8 on four MI50s at tensor width 4, 2048 + 128 tokens: reply 77.85 -> 94.70 tok/s, prompt 852.40 -> 902.70. The greedy ids are equal in every arm.
- **Left:** one body of at most 128 VGPRs past 60 blocks (issue 2952) and more than 8 rows a view (issue 2981) follow it.
- **Gotchas:** it stands on perf/nemochonk-exact-parts. The slot `conv` is not written by the one launch, so a retract's rerun writes it in its own conv phase first.

### Three streams' expansion and collapse (2026-12-25, branch perf/nemochonk-exact-parts)

- **Goal:** Mistral 5's hyper-connection steps, three streams wide, take less time with main's bits; the second part of AGY's branch V13, whose kernels these are.
- **Done:** `llmx_hc_expand3` and `llmx_hc_collapse_norm` with the plan rows `hyper_expand:0` and `hyper_norm:0`, both on by default, and a staged collapse writes its output once. `stream_rows` and the plan twins compare them with the general kernels bit for bit.
  AGY's build for a few rows at 1024 lanes is left out, since with the second write gone the general kernel does the same work; its fast norms change the order of sums and stay with the relaxed work.
  All 13 ROCm targets build, neither kernel has scratch or a spill on the nine `rocm-isa` reads, and `rocm_rows.tsv` has both.
  The CUDA build and its tests pass, and on four MI50s every logit row, the greedy ids and 8 mixed requests of Nano MXFP4 equal main 92ca042bd's.
  MEASURED there (Nano MXFP4 at int8 on four MI50s at tensor width 4, `llmx serve`, exact numerics, 256 + 128 tokens unless a prompt length is named, two starts a program in mirrored order), 660f94051 against 87f4f6de7, which is this change and the router in one launch together: one user's reply 83.8 -> 90.4 tok/s, after a 16000-token prompt 69.9 -> 71.1.
  Replies of 2, 4 and 8 users, 59.3 -> 60.7, 44.3 -> 44.4 and 24.4 -> 24.3 each, and the prompts, 877.8 -> 896.0 at 2048 tokens, stay inside the spread of the runs or of two starts.
- **Left:** the crossover at 8 rows measured.
- **Gotchas:** four blocks of the norm share a compute unit's 64 KB only up to 3840 values, so wider rows keep the general kernel. The change stands on PR 2514 and on the router in one launch.

### Mistral 5 Nano faster with the same bits (2026-12-25, branch perf/nemochonk-exact-squash on train 92ca042bd)

- **Goal:** the parts of AGY's branch feat/v12-unified that keep every bit, on by default: Mistral 5 Nano on two and four MI50s replies and reads faster, and DeepSeek-V4.1 gains where it shares them.
- **Done:** a tensor group sums only the floats a part wrote (`LayerPlan::partial`) and nothing after a feed-forward part that splits no role, and `shard::check_plan` refuses a width over a part that would lose its rows so.
  The latent is raised straight into the summed shared expert, one row's projections write the delta product's raw row, `hc_collapse_norm` and `hc_expand` read one weight row for every row (`HcWeights::shared`), and `tanh_exact` takes 2^-m from its exponent.
  At int8 a resident layer's MXFP4 expert stacks that no fused step reads are packed in planar fours (`docs/src/backends-gpu.md`), and layer norms and gate-first norms of at most 256 values run on one wave.
  Decode rows from the file rows' break-even on (16 rows at 10 of 512 experts) read an expert once for up to four of them, as main groups file rows.
  The new kernels stand last in their files, so main's keep their code pages (docs/DEVICE-TUNING.md, MXFP4 experts in planar fours on gfx906).
  Checked on the build machine at 93bde0608: all 13 ROCm targets build, `rocm-isa` and `rocm-isa-loops` pass with `rocm_rows.tsv` written there, every planar kernel has scratch 0, and all 1030 kernels of main's gfx906 dot module keep their page and their instructions but for table offsets.
  The planar pack and readers are built for 64-lane targets alone, so the CUDA modules hold none; the stream of 8 rows had spilled 16 bytes on sm_86 there.
  Built so at d5ef4a22d, all 13 targets pass `rocm-isa` with the three rows `rocm_rows.tsv` now gives to the 64-lane targets alone, and the gfx906 modules keep the bytes they had with the pack built everywhere.
  These checks ran on main e0b9b4593; on two MI50s of that base the byte tests, the suite at tensor width 2 and 256 greedy ids of Qwen4-35B-A3B Q8_0 pass, and the rebase changes no kernel of this branch.
  Rebased on landing group 4's head 1fb7c650c, whose fused MoE steps at f16 came beside it, no line of either is lost, and a decode step that a packed down keeps from the fused pair is counted as refused, as that head counts every such step.
  There every unit of the CPU, Vulkan, CUDA and ROCm builds passes the compile check; the builds with their tests and the card runs of that base pass: ROCm CTest 126 of 126 (15 skip without a card), CPU and Vulkan CTest 138 of 138 (28 skip without a card) with the CPU suite, the device test on two MI50s, and on one MI50 each the Vulkan suite (58 components pass, 1 skipped) and the ROCm suite (58 components pass, 1 skipped).
  Every kernel of group 4 was compared with the stack's on every target: no int8 or int16 kernel differs in an opcode, and on gfx906 only the tanh, `hc_expand` and `hc_coeffs_collapse` kernels do, all meant.
  DeepSeek-V4.1-Flash on four MI50s gives landing group 4's greedy ids with the four PRs together (744 + 64 tokens, one run).
  The BF16 copy of the router goes to PR 2761, whose router call is the first to read it.
- **Left:** `llmx_hc_expand` at fixed 3 and 4 streams, `llmx_hc_collapse_norm` at 256 lanes, the clamped squared ReLU four values a lane; speed against main, Nano on two cards and Flash on eight, 1 to 64 users.
  On four MI50s at 660f94051 every logit row, the greedy ids and 8 mixed requests of Nano MXFP4 equal main 92ca042bd's, with the pack made and read (`repack:6`, `routed_rows:12`).
  There one user's reply goes from 77.6 to 83.8 tok/s and a 2048-token prompt from 827.7 to 877.8, and 8 users' replies from 21.4 to 24.4 each (docs/DEVICE-TUNING.md, MXFP4 experts in planar fours on gfx906).
  The pack's own share over six starts a program is 862.0 -> 868.8 tok/s on that prompt and 83.8 -> 83.9 on the reply, its slowest and its fastest start both ahead on the prompt, so its mark stays.
  The grouped planar readers start at the file rows' break-even, which is not theirs: at 16 users two entries a launch take about 8% more instructions than one for about 12% fewer expert reads (CALCULATED), so 16 and 24 users are also timed with the one-entry reader held (`rocm_planar_entries_alone`) and the break-even is set from that.
- **Gotchas:** until 2026-12-26 the module never marked its expert stacks: `add_role` filled `Role` by position and set `first_row` where it meant `repack`, so no run before then read an expert in planar fours, the timings included; `arch-nemochonk` now holds the mark.
  The sum before the latent is raised holds its rows packed at the narrower width from the made width's first row.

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

### server-passes-cpu in four CTest parts (2026-12-30, branch tests/server-passes-parts on main b1311bbef, issue 4355)

**Goal**: the longest CTest entry of a landing, 423 s in one place, runs as four parts beside each other with no check dropped.
**Done**: the cases are one list with a part each, `short_newcomer`'s four situations and `given_up_in_serving`'s ten layouts are cases of their own, and CTest runs `--part 1/4` to `4/4`; docs/TESTS.md says what holds the parts together.
**Left**: the CTest times of the next landing's run, before and after.
**Gotchas**: a branch that adds a case to the former `main` adds one entry to `entries` in its place.

### The nightly release keeps its files when GitHub fails (2026-12-31, branch fix/nightly-keeps-files on main 4cb48478f3, issue 4476)

- **Goal:** a nightly update that GitHub answers with HTTP 500 is tried again, and a red one leaves no file of the public release missing.
- **Cause, read in the logs of runs 52841112335 and 52984077205:** `gh release upload --clobber` takes the old file away before the new one is there and was tried once, and so was each image copy.
- **Done:** `docker/release/nightly.sh` uploads the new files beside the old ones, gives them their names once all are there, deletes an old file only after that and is green only when every file is held with its size and SHA-256; the workflow tries it 5 times, and `images.sh` tries each tag and copy 5 times, both with the pauses of the signing ([RELEASE](RELEASE.md#the-nightly-channel)).
  `release.yml` takes the image copies from the same script; its draft is created whole and replaces no file, so it stays as it is.
- **Gates:** `.github/test_nightly_release.py` passes 11 of 11 against a stand-in for GitHub and docker, and on main 9 of the 11 fail.
- **Left:** the rename of a file on the release has not run against GitHub itself; the first nightly run after the landing shows it.

### Kernel plan: follow-ups

- **Goal:** every backend chooses each faster kernel by a row of the kernel plan, with the generic path as its twin (`docs/src/backends-kernel_plan.md`).
- **Done:** F1 to F12 landed; their blocks are the records headed Kernel plan in [STATUS-2026-12](STATUS-2026-12.md), F10 step 4 was decided as no row (issue 1343), and F11 is the plan's description in that page.
- **Left:** nothing is being built. `llmx_attention_gated_shared256` keeps its own order of sums and its line in `tests/data/known_findings.txt`: the forms with the split's bits were slower than it on the MI50 (98 of 112 cells) and on the R9700 (13 of 16 lengths) (issue 3395). The relative prompt tiles no longer spill on gfx90a, gfx942 and gfx950 (issue 1329), read in the compiled code; their speed there is not timed, since the test pool has no such card.
  `llmx_hc_mix_q8c` runs 5 to 15 columns on two teams of blocks (issue 1250): Qwen4-35B-A3B Q8_0 at int8 serves 12 users 1.0 to 1.9% faster over four rounds on two MI50s, and 1, 4 and 8 users level ([device tuning](DEVICE-TUNING.md#two-teams-of-down-and-up-blocks-in-llmx_hc_mix_q8c-on-one-mi50-2026-12-25-issue-1250)).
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
