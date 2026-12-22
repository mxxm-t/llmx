# Changelog

What changed in each release of llmx, newest first, in the style of [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Unreleased lists what is on `main` and not yet in a release; the nightly pre-release's notes show it.
Each release's notes on the [releases page](https://github.com/mxxm-t/llmx/releases) are its section here.

Each entry is one short line that links the doc explaining it; reasons, flags and figures belong there ([RELEASE](docs/RELEASE.md#the-changelog)).

## [Unreleased]

### Added

- A DeepSeek-V4.1 reply no longer uploads its window's row numbers in every layer ([DeepSeek-V4.1](docs/src/model-arch-deepseek4.md)).
- Mistral 5 Flash (Preview) runs on the CPU ([NEMOCHONK](docs/NEMOCHONK.md#9-mistral-5-flash-preview)).
- Mistral 5 Nano (Preview) runs on the CPU and on ROCm and CUDA GPUs, with its MTP drafter ([NEMOCHONK](docs/NEMOCHONK.md)).
- Mistral 5 runs on tensor groups and stages of groups, its MTP drafter included ([NEMOCHONK](docs/NEMOCHONK.md#10-tensor-split)).
- Qwen4-35B-A3B reads images with Unsloth's `mmproj-BF16.gguf` ([Images](docs/IMAGES.md#which-models)).
- [Photo search](docker/README.md#optional-photo-search) uses Google Lens in a browser, falls back to Yandex Images and asks no consent once enabled.
- Chat's status line names a running [search](tools/chat_ui/README.md#photo-search) and counts its seconds.
- [Photo search](docker/README.md#optional-photo-search) asks Yandex Images for its English site.
- [Photo search](docker/README.md#optional-photo-search) offers Bing Visual Search and TinEye in English, with requests to Google's names refused.
- Web search in the deployment can [read a result page](docker/README.md#reading-pages) in a browser that reaches only public addresses.
- Chat sends a [searched photo](tools/chat_ui/README.md#photo-search) to a model that reads images and tells a text-only model it cannot see it.
- [Chat](tools/chat_ui/README.md#reply-limits-and-context) shows summary progress and can find the first or last matching exchange in the original chat.
- [Chat](tools/chat_ui/README.md#reply-limits-and-context) compares prompt tokens and shows the percentage saved before and after compaction.
- [Chat](tools/chat_ui/README.md#reply-limits-and-context) can search the original branch for short excerpts when you enable the tool in a compacted chat.
- Chat updates context, reply statistics and branch totals during generation ([Chat](tools/chat_ui/README.md#reply-limits-and-context)).
- Chat conversation settings offer [thinking controls](tools/chat_ui/README.md#thinking) supported by the loaded model's chat template.
- Chat supports optional [separate user accounts](tools/chat_ui/README.md#multi-user-accounts) with private conversations and saved files.
- Deploy llmx with Chat, web and image search and HTTPS in one command from two downloaded files ([Deploy](docker/README.md)).
- [Compact a chat](tools/chat_ui/README.md) in one click or review the summary first. The original conversation stays available.
- A reference page for the server's HTTP routes, fields, replies and errors ([API](docs/API.md)).
- User pages for running a server and keeping conversations ([SERVING](docs/SERVING.md), [CONVERSATION-CACHE](docs/CONVERSATION-CACHE.md)).
- User pages for installing llmx, a first run and choosing a model file ([INSTALL](docs/INSTALL.md), [USAGE](docs/USAGE.md), [MODELS](docs/MODELS.md)).
- User pages for GPUs, several GPUs and MoE offload ([GPUS](docs/GPUS.md), [SEVERAL-GPUS](docs/SEVERAL-GPUS.md), [EXPERT-OFFLOAD](docs/EXPERT-OFFLOAD.md)).
- A user page for choosing `--dtype`, with what `int8` gives up ([Precision](docs/DTYPES.md)).
- User pages for drafting ([Faster replies](docs/FASTER-REPLIES.md)) and for image input ([Images](docs/IMAGES.md)).
- User pages for the browser chat ([Chat UI](docs/CHAT-UI.md)), speed ([Tuning](docs/TUNING.md)) and errors ([Troubleshooting](docs/TROUBLESHOOTING.md)).
- Short option spellings are available across the CLI, with canonical long names and retained compatibility aliases ([usage](docs/CLI.md#option-reference)).
- `--expert-cache` without a profile fills its slots at load: 20% faster long prompts on four MI50s ([MoE offload](docs/MOE-OFFLOAD.md#expert-homes)).
- `/v1/health` shows how a MoE model's experts fit and how often they are copied ([server](docs/SERVER.md#protocol)).
- A load warns when the device expert slots hold under half of a routing profile's picks ([MoE offload](docs/MOE-OFFLOAD.md)).
- With a routing profile (`llmx route-profile`), `--n-cpu-moe` layers run on the cards from the first token ([expert homes](docs/MOE-OFFLOAD.md#expert-homes)).
- Inkling-2-Mini drafts with its DSpark drafter (`--drafter FILE`) on the CPU, ROCm and Vulkan ([speculative decoding](docs/SPECULATIVE.md)).
- Monitor shows [expert cache activity](tools/health_dashboard/README.md), per-card capacity and a warning when the estimated decode hit rate is low.
- llmx reads Qwen's FP8 Qwen4 MoE Hugging Face directory directly, with no conversion ([Qwen4 files](docs/QWEN38-FLASH.md)).
- Vulkan tensor groups run on Windows: two cards sum through host memory both import, with no fence on decode ([tensor split](docs/TENSOR-SPLIT.md)).
- Chat renders DeepSeek-V4.1-Flash-1214's own template as its `encoding.py` does ([chat](docs/src/inference-chat.md)).
- Serve reads DeepSeek-V4.1-Flash-1214's DSML tool calls, several to a reply, whole and streamed ([tool calls](docs/SERVER.md#tool-calls)).

### Changed

- ROCm on MI50 uses a wider tile for [F32 prompt products](docs/KERNELS.md) with 2560 inputs and 512 outputs from 65 rows onward.
- `--cpu-moe` and `--n-cpu-moe` give their experts slots in free card memory by default ([MoE offload](docs/EXPERT-OFFLOAD.md#expert-slots-on-the-card)).
- Mistral 5 Nano decodes 3.4 to 4.1% faster on one request at default precision on MI50s ([device tuning](docs/DEVICE-TUNING.md)).
- GPU F16 prompt matmuls use a pipelined 64x64 tile and a 128x64 tall tile with identical bits ([GPU backends](docs/src/backends-gpu.md)).
- ROCm on an R9700 reads 16k-token Qwen3-8B prompts about 9% faster ([device tuning](docs/DEVICE-TUNING.md)).
- ROCm on an R9700 reads 16k-token Qwen3-8B prompts a further 7.6% faster ([device tuning](docs/DEVICE-TUNING.md)).
- Flash-Next Q8_0 with MTP checks four drafts about 2% faster at `--dtype int8` on MI50s ([GPU kernels](docs/src/backends-gpu.md)).
- ROCm on an R9700 reads Qwen3-8B Q4_K_M prompts about 1% faster ([device tuning](docs/DEVICE-TUNING.md)).
- Qwen3.6-35B-A3B decodes about 2% faster with ROCm on an R9700, with the same results ([device tuning](docs/DEVICE-TUNING.md)).
- Qwen3.6-35B-A3B decodes a further 3% faster after 2k-token prompts and 11% after 16k with ROCm on an R9700 ([device tuning](docs/DEVICE-TUNING.md)).
- Qwen3.6-35B-A3B decodes another 2% faster with ROCm on an R9700, its experts routed faster with the same results ([device tuning](docs/DEVICE-TUNING.md)).
- Q8_0 prompts at the default f16 read about 2.5 times faster on an RTX 3090, with the same results ([CUDA](docs/CUDA.md)).
- Q4_K_M prompts at the default f16 read about 2.6 times faster on an RTX 3090, with the same results ([CUDA](docs/CUDA.md)).
- Servers with offloaded MoE experts size the KV pool by need; DeepSeek-V4.1-Flash decodes 32 to 51% faster ([MoE offload](docs/MOE-OFFLOAD.md#expert-homes)).
- Such a server holds 8192 tokens a request unless `--kv-tokens` names its pool ([CLI](docs/CLI.md)).
- Qwen4-35B-A3B verifies 16 or more drafted rows about 6% faster on MI50s ([device tuning](docs/DEVICE-TUNING.md)).
- Qwen4-35B-A3B Q8_0 verifies MTP drafts of 4 to 15 tokens 1.7 to 3.6% faster on two MI50s ([device tuning](docs/DEVICE-TUNING.md)).
- A lone request keeps drafting after two misses at its start; Flash-Next with MTP decodes 12% faster from a cold start ([speculative](docs/SPECULATIVE.md)).
- `docker/up.sh` replaces the plain `docker/compose.yaml` setup and keeps its conversations ([Deploy](docker/README.md#earlier-installations)).
- A release's chat image is tagged `X.Y.Z-chat` like its other images, in place of `chat-X.Y.Z` ([Release](docs/RELEASE.md#the-images)).
- Flash-Next with MTP decodes about 4 to 6% faster at `--dtype int8` on MI50s ([measurements](docs/DEVICE-TUNING.md)).
- A lone request drafts deeper again after a few missed drafts; Qwen3.8-27B with DFlash2 decodes 2.4% faster on two MI50s ([speculative](docs/SPECULATIVE.md)).
- A Vulkan server builds its long-prompt and wide-decode kernels before serving, so first requests skip those builds ([Warm-up](docs/SERVER.md#warm-up)).
- A model with streamed experts reads a long prompt's experts a third less, so DeepSeek-V4.1-Flash answers sooner ([slicing](docs/src/model-slicing.md)).
- A short request arriving during a long prompt gets its first token 4.6 to 7.5% sooner on two MI50s ([server](docs/SERVER.md#the-round)).
- ROCm: Qwen4-35B-A3B Q8_0 decodes 8 rows 2.6% faster and serves 4 requests 12.9% faster on two MI50s ([GPU backend](docs/src/backends-gpu.md)).
- Server admission pins waiting requests' matched cache holders so concurrent promotions evict idle donors first ([Server](docs/src/server.md)).
- Prompt stream mix, inject and wide group RMSNorm use 16-byte GPU fast paths, speeding Qwen4-35B-A3B prompts by 1.2-2.1% on MI50 ([ROCm](docs/ROCM.md)).
- Windows keeps prompt workers on separate physical cores at any `--threads` count that fits, not only 6 ([device tuning](docs/DEVICE-TUNING.md)).
- MoE experts read from disk stay in host memory, the most pulled first; `--expert-host` caps it ([MoE offload](docs/MOE-OFFLOAD.md#expert-homes)).
- [ROCm](docs/DEVICE-TUNING.md#q5_1-routed-int8-prefill-on-gfx906) processes small Q5_1 expert groups in one INT8 prefill launch on MI50.
- Vulkan notes once when `--numerics relaxed` changes nothing on a device ([Vulkan](docs/VULKAN.md#selection-and-reporting)).
- Inkling-2-Mini reads 16k-token prompts 0.8% faster on two MI50s ([device tuning](docs/DEVICE-TUNING.md)).
- Qwen3.8-27B Q8_0 decodes 1.7% faster over four MI50s at tensor width 4 ([device tuning](docs/DEVICE-TUNING.md)).
- ROCm decode no longer slows when unrelated kernels change; Qwen3-8B is 0.5% faster on MI50 ([GPU backend](docs/src/backends-gpu.md#kernel-placement)).
- The server warms its passes before it serves, so its first request no longer waits for a Vulkan device's kernel builds ([SERVER](docs/SERVER.md#warm-up)).
- Qwen4-35B Q8_0 served 16 requests 5.9% faster on two MI50s with grouped expert and wide decode kernels ([measurements](docs/DEVICE-TUNING.md)).
- ROCm speeds up Q8_0 decode at two to eight columns on MI50 while keeping all 16 activation bits ([timings](docs/DEVICE-TUNING.md)).
- On Linux a Vulkan tensor group replies about a third faster, its small sums into a residual taking the tagged route ([tensor split](docs/TENSOR-SPLIT.md)).
- The usage guide walks through the common tasks; every command and flag is on a new page ([USAGE](docs/USAGE.md), [CLI](docs/CLI.md)).
- Vectorized `llmx_gated_delta_rule` LDS staging with `float4` and fused its output/state ILP loop for faster hybrid prompts ([ROCm](docs/ROCM.md)).
- Prompt KV index selection uses a 3-pass LDS radix histogram, wave-scanned prefix sums and single-launch chunks ([ROCm](docs/ROCM.md)).
- Tensor-group kernel-form sums and `sum_norm` stay held in chunks past 8 rows, cutting multi-user `sum_wait_ms` by 87-93% ([ROCm](docs/ROCM.md)).
- With no `--ubatch`, Qwen4-35B-A3B reads prompts of 2k tokens and more 9 to 11% faster on two MI50s ([device tuning](docs/DEVICE-TUNING.md)).
- Cold first prompts of MoE models with expert slots read about 2.5x faster on one MI50 ([expert homes](docs/MOE-OFFLOAD.md#expert-homes)).
- ROCm and CUDA waits poll with backoff instead of spinning a host thread, with or without `--expert-cache` ([GPU](docs/src/backends-gpu.md#host-waits)).
- The new [console layout](docs/CLI.md#interactive-console-output) groups results in tables. Scripts keep the same redirected output.
- Model loading and `pull` show live progress. Verbose output lists kernel paths ([console](docs/CLI.md#interactive-console-output)).
- GPU MoE grouping caches `moe_tab_` across routed calls on unchanged ids and uses wave-ballot placement in `llmx_moe_group` ([GPU](docs/src/backends-gpu.md)).
- ROCm: Q8_0 prompt tiles use a repacked 128x16 gfx906 fast path, and load-time repacks/copies never shrink pass rows or KV ([ROCm](docs/src/backends-rocm.md)).
- The `matrix-paths` line names each ROCm, CUDA and Vulkan device's kernel plan rows, their launches and fallbacks ([CLI](docs/CLI.md#precision)).
- `--kernels generic` also turns off Vulkan's specialized kernels ([kernel plan](docs/src/backends-vulkan.md#kernel-plan)).
- `--kernels generic` also turns off Vulkan's paired Q8_0 decode build ([kernel plan](docs/src/backends-vulkan.md#kernel-plan)).
- DeepSeek-V4.1-Flash decodes 1.5% faster after a 17k prompt on gfx906, from an integer indexer kernel ([GPU backend](docs/src/backends-gpu.md)).
- `--kernels generic` also turns off the CPU's fast paths, and `matrix-paths` names them ([kernel plan](docs/src/backends-cpu.md#kernel-plan)).
- `--kernels generic` also turns off the fused MoE decode step on ROCm ([kernel selection](docs/src/backends-gpu.md#kernel-selection)).
- `--kernels generic` also turns off Vulkan's wide float tile and indexer scores tile ([kernel plan](docs/src/backends-vulkan.md#kernel-plan)).
- `--kernels generic` also turns off Vulkan's fused routed decode step ([kernel plan](docs/src/backends-vulkan.md#kernel-plan)).
- `matrix-paths` counts the Vulkan routed steps that could not take the fused step under `fallbacks`, by reason ([matrix-paths](docs/CLI.md)).
- `--kernels generic` also turns off Vulkan's paired prompt attention tile and grouped decode heads ([kernel plan](docs/src/backends-vulkan.md#kernel-plan)).
- `--kernels generic` also turns off Vulkan's grouped heads in sparse decode attention ([kernel plan](docs/src/backends-vulkan.md#kernel-plan)).
- `matrix-paths` names the R9700's `--numerics relaxed` matrix tiles as kernel plan rows ([kernel plan](docs/src/backends-vulkan.md#kernel-plan)).
- R9700 Vulkan prompt attention is exact by default; `--numerics relaxed` keeps the matrix unit ([precision](docs/PRECISION.md)).
- Qwen4-35B-A3B Q8_0 serves 4 and 8 requests about 2% faster on two MI50s ([GPU backend](docs/src/backends-gpu.md)).
- Qwen4-35B-A3B Q8_0 decodes 8 sequences of 4k to 8k tokens about 11% faster on two MI50s ([GPU backend](docs/src/backends-gpu.md)).
- `serve` on one device starts short prompts about 3 s sooner, and 4 running replies slow by 2% ([service rule](docs/SERVER.md#the-service-rule)).
- ROCm: Qwen4 mixes the hyper-connection columns of parallel Q8_0 requests faster on MI50s ([GPU backend](docs/src/backends-gpu.md)).
- Models and lookup tables too large for the ZFS cache load faster from datasets with 4 KiB records ([loading](docs/CLI.md)).
- `--tensor-width` loads take less host CPU time: the cards gather their weight columns themselves ([loading](docs/src/inference-load.md)).
- `serve --n-cpu-moe` on several devices starts short prompts sent together about a quarter sooner ([service rule](docs/SERVER.md#the-service-rule)).
- ROCm on an R9700 reads Q4_K prompts 71 to 89% faster, on the card's matrix unit ([device tuning](docs/DEVICE-TUNING.md)).
- ROCm on an R9700 reads Q4_K mixture-of-experts prompts 53 to 60% faster ([device tuning](docs/DEVICE-TUNING.md)).
- ROCm on an R9700 reads Q8_0 prompts 55 to 144% faster, on the card's matrix unit ([device tuning](docs/DEVICE-TUNING.md)).
- ROCm on an R9700 reads Qwen3-8B Q8_0 prompts a further 3 to 8% faster ([device tuning](docs/DEVICE-TUNING.md)).
- ROCm on an R9700 reads long prompts faster: Qwen3-8B Q8_0 63% at 16k tokens and 15% at 2k ([device tuning](docs/DEVICE-TUNING.md)).
- ROCm on an R9700 reads Q8_0 prompts a further 9 to 32% faster: Qwen3-8B 32% at 2k tokens and 16% at 16k ([device tuning](docs/DEVICE-TUNING.md)).
- ROCm on an R9700 decodes Qwen3.6-35B-A3B Q4_K_M 2.4% faster, with the same output ([device tuning](docs/DEVICE-TUNING.md)).
- DeepSeek-V4.1-Flash decodes 5.0% faster on ten MI50s, 4.1% over a layout control, after a 1793-token prompt ([device tuning](docs/DEVICE-TUNING.md)).
- Qwen4-35B-A3B Q8_0 decodes 3.6% faster on two MI50s after a 1k prompt, with the same output ([device tuning](docs/DEVICE-TUNING.md)).
- Inkling-2-Mini sums long prompts more precisely on ROCm and CUDA, at 4.1% slower 16k prompts ([GPU kernels](docs/src/backends-gpu.md)).
- Qwen4-35B-A3B decodes about 25% faster at int8 on two RTX 3090s, with CUDA graph runs ([GPU backends](docs/src/backends-gpu.md)).
- Qwen3.8-Flash-Next serving 4 requests decodes 3% faster on four MI50s, with the same bits ([GPU backends](docs/src/backends-gpu.md)).
- Multi-device `--n-cpu-moe` splits balance on-card expert layers, freeing room on binding devices ([split](docs/src/model-layer_split.md)).
- A routing profile makes `--n-cpu-moe` give the tokens of no CPU layer, as its experts run on the cards ([expert homes](docs/MOE-OFFLOAD.md#expert-homes)).
- With a routing profile, `--cpu-moe` decodes about 9% faster on four MI50s, skipping the host where it can ([the lookup](docs/MOE-OFFLOAD.md#the-lookup)).
- Drafting with `--cpu-moe` and a routing profile decodes 17 to 21% faster on Qwen3.8-Flash-Next ([lookup](docs/MOE-OFFLOAD.md#the-lookup)).
- `generate` and `serve` choose draft depth, rests and round prices by one rule ([speculative](docs/SPECULATIVE.md)).
- `--lookup-storage auto` puts lookup tables in host memory first, saving GPU memory ([usage](docs/CLI.md#bounded-lookup-tables---lookup-storage)).
- `--numerics relaxed` reads Qwen4-35B-A3B Q4_K_M prompts 27 to 31% faster on an R9700 under Vulkan ([tuning](docs/DEVICE-TUNING.md)).
- `--numerics relaxed` reads Q6_K prompts on an R9700's matrix unit, 8 to 30% faster ([tuning](docs/DEVICE-TUNING.md)).
- Prompts on an R9700 under Vulkan read in passes of 2048 tokens, about 41% faster at 16k on one card ([device tuning](docs/DEVICE-TUNING.md)).
- A layer split over two R9700s reads prompts in passes of 1024 rows, 16k prompts 2.5 to 4% faster ([device tuning](docs/DEVICE-TUNING.md)).
- `serve` takes `--draft-max` up to 1023 as `generate` does, verifying a longer draft over several passes ([server drafts](docs/SERVER.md#drafts)).
- Grouped Q8_0 MoE steps split gate+up to 8 channels a block with inline down quantization on ROCm ([backends-gpu](docs/src/backends-gpu.md)).
- Qwen4 Q8_0 at f16 decodes about 3% faster on two MI50s ([TP2](docs/DEVICE-TUNING.md#expert-down-rows-at-tensor-width-two)).
- Inkling-2-Mini decodes 6.3% faster after a 16k-token prompt on two MI50s, with the same output ([GPU kernels](docs/src/backends-gpu.md)).
- Qwen4-35B-A3B Q8_0 multi-column `serve` and MTP-3 decode run 3 to 5% faster on two MI50s at int8 ([GPU kernels](docs/src/backends-gpu.md)).
- MI50 keeps 2-row Q8_0 half8 builds up to 32 waves/CU at 2-4 columns for faster concurrent decode ([device profile](docs/src/backends-device_profile.md)).
- `generate` with `--n-cpu-moe` over several devices reads a 17k-token prompt 19.5% faster ([MULTI-DEVICE](docs/MULTI-DEVICE.md#placement-and-balance)).
- BF16 exact prompt products on MI50 run ~20% faster with identical bits ([GPU backend](docs/src/backends-gpu.md)).
- `--kernels generic` now turns off every specialized GPU kernel, not only the gfx906 set ([kernel selection](docs/src/backends-gpu.md#kernel-selection)).
- A single-request `serve` reaches its first token 23% to 30% sooner on Qwen3.8-27B Q8_0 over four MI50s ([split](docs/MULTI-DEVICE.md#placement-and-balance)).
- Lookup at `--draft-max 63` decodes 19% and DFlash2 3% faster on Qwen4-35B-A3B Q8_0 over two MI50s ([speculative](docs/SPECULATIVE.md)).
- `bench --model` times the path `generate` runs, with a prompt `--file` and any drafter ([usage](docs/CLI.md)).
- Qwen4 with MTP reads 8k and 16k prompts 28% to 30% faster on two MI50s, keeping 2048-row prefill ([qwen4exp](docs/src/model-arch-qwen4exp.md)).
- Multi-row Q8_0 MoE decode reads exact BF16 router and gate copies on MI50 with identical bits ([GPU backend](docs/src/backends-gpu.md)).
- FP8 (F8_E4M3) files on CUDA decode 2 to 4 requests at once 2 to 4 times faster, with the same bits per row ([timings](docs/DEVICE-TUNING.md)).
- `--stop` can be given up to 16 times, and the reply ends at the first text met ([CLI](docs/CLI.md)).
- `generate` and the server end a reply in one place and never feed its last token ([reply](docs/src/inference-reply.md)).
- `generate`'s `tg` rate at its limit counts N tokens over N-1 steps, with no change in speed ([reply](docs/src/inference-reply.md)).
- Out-of-memory warnings for GPU weight repacks and BF16 copies print once, not once a matrix ([kernel selection](docs/src/backends-gpu.md#kernel-selection)).
- `serve` keeps the next step queued on the card while a drafter rests, as `generate` does ([server](docs/SERVER.md)).
- `serve` queues a lone request's draft and its check together, with no host wait between them ([speculative](docs/SPECULATIVE.md)).
- `bench --model --seqs N` times the server's own batched path, with `--file` and `--drafter lookup` ([usage](docs/CLI.md)).
- `/v1/health`, `generate --verbose` and `bench --model` say whether lookup tables sit on the device, in host memory or in the file ([usage](docs/CLI.md)).
- `--lookup-storage file` reads a draft's first lookup rows while the drafter runs ([weight rows](docs/src/model-weight_rows.md)).
- Splits read prompts up to 52% faster with `--cpu-moe` and a routing profile ([offload](docs/MOE-OFFLOAD.md#expert-homes)).
- Two ROCm cards on Windows cross on the cards: short prompts read up to 15% faster, 4k and 16k prompts 2% slower ([ROCm](docs/ROCM.md#windows)).
- Exact Vulkan tiled prompt attention reads prompts 2.1x faster on the R9700 at 16k depth ([tuning](docs/DEVICE-TUNING.md)).

### Fixed
- A direct file read that the system cuts short goes on instead of failing with "short file read" ([file reader](docs/src/format-file_reader.md)).
- `serve` on a ROCm device no longer risks a crash at its start when clients poll it while it loads ([ROCM](docs/ROCM.md#first-call)).
- `serve` with drafts on a hybrid model split over devices ends a request when a device fails, instead of hanging ([history](docs/src/model-history.md)).
- `llmx serve` no longer holds a request for 15 s when the disk cache is full ([conversation cache](docs/CONVERSATION-CACHE.md)).
- [ROCm on Windows](docs/ROCM.md#windows) starts the expert cache lookup before waiting for its answer on Radeon VII.
- Vulkan keeps small stream gate values that could turn into zero on an MI50 ([Vulkan](docs/VULKAN.md#kernel-notes)).
- `--cpu-moe` loads with too little card memory for slots wait for it once, not up to three times ([MoE offload](docs/MOE-OFFLOAD.md#slots-by-default)).
- The `--verbose` expert cache line counts every wave, and an empty wave no longer reads a later wave's pulls ([Expert ring](docs/src/backends-expert_ring.md)).
- `llmx pull` takes the model, not its MTP or other drafter file, when both match the quant ([CLI](docs/CLI.md#llmx-pull)).
- `--expert-cache` empties its slots again if clearing them after a failed read fails too ([expert ring](docs/src/backends-expert_ring.md)).
- `--expert-cache` with room for every expert in host memory keeps the cards' experts there too ([MoE offload](docs/MOE-OFFLOAD.md#expert-homes)).
- ROCm on gfx906 without its kernel set now runs the short and paired Q8_0 MoE expert kernels ([backends-gpu](docs/src/backends-gpu.md#kernel-selection)).
- A ROCm tensor group's prompt no longer gives up after 30 s when a buffer is freed during a sum ([tensor split](docs/TENSOR-SPLIT.md)).
- `serve` on ROCm no longer answers requests with an error after a rare refused launch, `hipErrorInvalidValue` ([backends-gpu](docs/src/backends-gpu.md)).

- Tool parameters given as a `$ref` into their schema's `$defs` keep their types in function-format calls ([SERVER](docs/SERVER.md#tool-calls)).
- Two servers started at once on one `--disk-cache` root both start ([DISK-TIER](docs/design/DISK-TIER.md)).
- Vulkan no longer loses the device when a context is dropped before its pass is read ([Vulkan](docs/src/backends-vulkan.md#dropped-buffers)).
- DeepSeek-V4.1 on the CPU sums its hyper-connection squares as precisely as the reference ([DEEPSEEK4](docs/DEEPSEEK4.md#45-numerics)).
- DeepSeek-V4.1 on the CPU sums its Engram gate's dots as precisely as the reference ([DEEPSEEK4](docs/DEEPSEEK4.md#45-numerics)).
- Multi-request `serve` drafting keeps accurate verify prices and wakes waiting-prompt rests ([server drafts](docs/SERVER.md#drafts)).
- A model that does not fit whole on a host with no GPU is placed or refused at once instead of after up to 30 s ([place](docs/src/model-place.md)).
- The CPU's float prompt matmul sums wide rows more precisely, as the reference does ([CPU backend](docs/src/backends-cpu.md)).
- The [GPU kernel report](docs/src/backends-gpu.md) now counts mapped 64-thread RMS norm launches.
- A layer split over two ROCm cards on Windows gives the right text; its crossings go through the host there ([ROCm](docs/ROCM.md#windows)).
- A layer split over two ROCm cards on Windows gives the right text ([ROCm](docs/ROCM.md#windows)).
- A draft model (`--drafter FILE`) no longer drafts the end token, so under `--ignore-eos` its drafts are kept ([SPECULATIVE](docs/SPECULATIVE.md)).
- `llmx pull` retries a connection or TLS error after the Hub's redirect instead of failing the file ([pull](docs/src/hub.md)).
- The server's `too many connections` 503 comes in the error shape of the route asked, so OpenAI-compatible clients can read it ([API](docs/API.md#errors)).
- The server answers a known path asked with the wrong method 405 with `Allow`, and refuses a `stop` that is not text with 400 ([API](docs/API.md)).
- Chat logins no longer sign other accounts out or hold up other requests ([Chat](tools/chat_ui/README.md#storage-and-deployment)).
- On Windows the automatic KV budget beside lookup tables stays within what the system can commit ([CLI](docs/CLI.md#bounded-lookup-tables---lookup-storage)).
- ROCm serving keeps more KV tokens, most with a drafter: prompt rows no longer reserve attention scratch ([GPU backend](docs/src/backends-gpu.md)).
- The [Chat](tools/chat_ui/README.md) live status now lines up with the reply on wide screens.
- DeepSeek-V4.1-Flash-1214 reads control-token text in a request as plain text ([DeepSeek-V4.1](docs/DEEPSEEK4.md#46-tokenizer-and-chat)).
- ROCm on Windows no longer reads back a stale output, at about 2% of decode speed ([GPU backend](docs/src/backends-gpu.md#seen-allocations)).
- A drafted row's attention with terms on ROCm and CUDA no longer depends on its call's other rows ([GPU backend](docs/src/backends-gpu.md)).
- Load messages no longer run into the progress line; group sum timings need `--verbose` ([output](docs/CLI.md#interactive-console-output)).
- The chat UI model selector ends a long name with an ellipsis, and the generating dot is no longer its own animated layer ([chat UI](tools/chat_ui/README.md)).
- Chat reconnects when the model finishes starting and keeps your unsent draft ([Chat](tools/chat_ui/README.md)).
- Qwen4 prompts with `--ubatch` above 4096 on one ROCm card no longer fail in the lookup gather ([GPU backend](docs/src/backends-gpu.md)).
- Loads on Windows near the commit limit retry a refused read in smaller pieces ([file reader](docs/src/format-file_reader.md)).
- A ROCm or CUDA build with tests configures without Python ([build](docs/BUILD.md#requirements-on-every-platform)).
- On Windows `--lookup-storage auto` counts the commit that device memory takes too ([CLI](docs/CLI.md#bounded-lookup-tables---lookup-storage)).
- `--cpu-moe` with a profile gives every card layers: 18% faster long prompts on four MI50s ([split](docs/src/model-layer_split.md)).
- With `--expert-cache`, a failed submission or expert read ends its request instead of hanging ([expert ring](docs/src/backends-expert_ring.md)).
- A Vulkan device that cannot keep an expert cache refuses `--expert-cache` at load instead of at each request ([Vulkan backend](docs/src/backends-vulkan.md)).
- A model with a routing profile loads about 5 times faster from a cold disk ([expert homes](docs/MOE-OFFLOAD.md#expert-homes)).
- `/v1/models` gives as `context_length` what a request can hold on this server, not the model file's context ([usage](docs/CLI.md#llmx-serve)).
- `bench --profile` on Windows ROCm counts no host stall as an op's time and says which short ops it cannot measure ([usage](docs/CLI.md)).
- A MoE model with a routing profile reads long prompts about 20% faster on one MI50 ([expert homes](docs/MOE-OFFLOAD.md#expert-homes)).
- `serve` with a routing profile and no `--kv-tokens` leaves the hot experts their card memory ([expert homes](docs/MOE-OFFLOAD.md#expert-homes)).
- `--expert-cache` and `--expert-profile` work on an R9700 under Windows with Vulkan ([Vulkan backend](docs/src/backends-vulkan.md)).
- `serve` with experts on the CPU beside several cards reads a long prompt in wider slices while no other request waits ([server](docs/SERVER.md)).
- `--expert-profile` with `--load-mode direct` loads instead of crashing ([expert homes](docs/MOE-OFFLOAD.md#expert-homes)).
- One card keeps as many experts as it holds beside a lookup table in host memory ([expert homes](docs/MOE-OFFLOAD.md#expert-homes)).
- A routing profile or `--expert-cache` takes a smaller prompt chunk where 2048 tokens do not fit, instead of refusing the model ([usage](docs/CLI.md)).
- A kept disk cache no longer passes between servers of other `--numerics` or with and without an expert cache ([disk tier](docs/design/DISK-TIER.md)).
- On a PC short of RAM, a lookup table no longer takes the card's room from the experts ([usage](docs/CLI.md#bounded-lookup-tables---lookup-storage)).
- A lookup table kept in host memory leaves a tenth of it free for the system ([usage](docs/CLI.md#bounded-lookup-tables---lookup-storage)).
- `generate` on two tensor groups of NVIDIA cards no longer stops with `CUDA_ERROR_INVALID_VALUE` on driver 615 ([CUDA](docs/CUDA.md#stream-words)).
- Offloaded experts with a routing profile and an MTP drafter no longer run out of GPU memory in a prompt ([GPU backend](docs/src/backends-gpu.md)).
- ROCm on Windows copies a conversation back from host memory without sleeping a 15.6 ms timer tick at a time ([GPU backends](docs/src/backends-gpu.md)).
- ROCm with HIP 7.1 to 7.2.1 no longer hangs on a long prompt at `--ubatch` 8 or less on a card other processes use ([GPU backends](docs/src/backends-gpu.md)).
- Drafting now helps several requests at once on every backend, not only a request alone ([server drafts](docs/SERVER.md#drafts)).
- Models that keep a state, as Qwen3.8 27B, can draft for up to 32 requests at once, not one ([server drafts](docs/SERVER.md#drafts)).
- `--drafter lookup` copies from the longest earlier match and keeps more drafts ([speculative](docs/SPECULATIVE.md#8-lookup-ahead-of-a-model-drafter)).
- A drafter no longer stops fed passes for requests whose drafts do not pay ([fed decode](docs/SERVER.md#fed-decode)).
- A request that stopped drafting retries at half a percent of its time, and a stale plain price is measured again ([server drafts](docs/SERVER.md#drafts)).
- Two R9700s under Windows keep 230 MiB free for their driver and no longer run out of memory ([Vulkan backend](docs/src/backends-vulkan.md)).
- Windows ROCm configure searches TheRock's sibling `_rocm_sdk_core` beside `HIP_PATH` when `_rocm_sdk_devel` lacks `lib\llvm\bin` ([build](docs/BUILD.md)).
- A drafter file that repeats the model's embedding and head reuses them, saving 0.63 GiB on the head card ([load](docs/src/inference-load.md)).
- A DFlash drafter beside a model with no recurrent layers drafts instead of failing at its first draft ([SPECULATIVE](docs/SPECULATIVE.md)).
- Per-kernel timing no longer hangs on an R9700 at int8 ([GPU backends](docs/src/backends-gpu.md)).
- A GPU wait another process blocks now fails after 30 s with an error instead of hanging ([GPU backends](docs/src/backends-gpu.md#grid-barrier-deadline)).
- Qwen4 files no longer NFC-normalize prompt text, so accented text tokenizes as Qwen's tokenizer does ([Qwen4 files](docs/QWEN38-FLASH.md#14-qwen4-files)).
- `serve` reads a waiting prompt beside replies slower than 8 tokens a second, not one chunk each 10 s ([SERVER](docs/SERVER.md#the-service-rule)).
### Changed

- `serve` and `generate` share the model's one `SlicePeriods` record for pipelined prompt slicing ([slicing](docs/src/model-slicing.md)).
## [0.3.0] - 2026-12-10

### Added

- `--numerics relaxed` runs BF16 prompts up to 2.3x faster on ROCm; the default `exact` keeps exact F32 sums ([precision](docs/PRECISION.md)).
- Qwen4's updated official MTP head loads as published; about 1.5x decode on code ([Qwen4 files](docs/QWEN38-FLASH.md#14-qwen4-files)).
- MI50 runs its gfx906 kernel set by default with the same results, and `--kernels generic` turns it off ([CLI](docs/CLI.md)).
- At int8 on MI50, Qwen4 Q4_K matrices are repacked in place for faster decode ([Q4_K repack](docs/src/backends-gpu.md#q4_k-repack)).
- `--lookup-storage host` keeps a model's lookup tables in host memory and copies each pass's rows to the GPUs, freeing their memory ([usage](docs/CLI.md)).
- `llmx pull` resumes an interrupted download, splits its slowest range across idle streams and shows live progress ([pull](docs/CLI.md#llmx-pull)).
- Qwen4 and Qwen4-MoE models run as `qwen4exp`, from files with their projection pairs split or merged ([Qwen4 files](docs/QWEN38-FLASH.md#14-qwen4-files)).
- `serve` and `chat` run on Qwen4 files: the chat renderer takes Jinja's `sort` filter ([chat renderer](docs/src/inference-chat.md)).
- A DFlash2 drafter drafts beside a Qwen4 model, and `generate` and `chat` draft only as deep as pays ([speculative decoding](docs/SPECULATIVE.md)).
- An experimental Windows ROCm zip runs llmx on the AMD driver's HIP runtime ([build](docs/BUILD.md#the-rocm-backend-on-windows)).
- Inkling-2-Mini runs on the CPU, Vulkan and ROCm ([Inkling-2](docs/INKLING2.md)).
- SenseNova-Loop-9B runs on the CPU, with Vulkan and ROCm in development ([SenseNova-Loop](docs/SENSENOVA.md)).
- Inkling-2-Mini reads images with `--mmproj` on the CPU, Vulkan and ROCm ([vision](docs/VISION.md#12-inkling-2-inkling2v)).
- Faster Q8_0 prompts on Vulkan cooperative-matrix devices ([device tuning](docs/DEVICE-TUNING.md#r9700-tuning-results-2026-11-28)).
- Faster Q4_K prompts on the R9700 under Vulkan, 35 to 49% on Qwen4-35B-A3B ([device tuning](docs/DEVICE-TUNING.md#r9700-tuning-results-2026-11-28)).
- A `rocm10` release image runs llmx on the ROCm 10.2 runtime ([ROCm](docs/ROCM.md)).
- A DFly2 drafter drafts beside Qwen4-35B-A3B on the CPU and ROCm ([speculative decoding](docs/SPECULATIVE.md)).
- A DFly2 drafter (`--drafter FILE`) drafts beside DeepSeek-V4.1-Flash, not yet faster than plain decoding ([speculative decoding](docs/SPECULATIVE.md)).
- A DSpine drafter (`--drafter FILE`) drafts a block beside a Qwen 3.5-family model, on a tensor group too ([speculative decoding](docs/SPECULATIVE.md)).
- A DFlash2 drafter (`--drafter FILE`) drafts beside a Qwen 3.5-family model on the CPU, ROCm and Vulkan ([speculative decoding](docs/SPECULATIVE.md)).
- A DFlash drafter (`--drafter FILE`), such as z-lab's for Qwen3.6-35B-A3B, drafts beside a Qwen 3.5-family model ([speculative decoding](docs/SPECULATIVE.md)).
- The server reads tool calls in the Inkling-2-Mini chat format and streams reasoning apart from the answer ([tool calls](docs/SERVER.md#tool-calls)).
- MiniMax-M3.1-Flash runs on the CPU, with Vulkan and ROCm in development ([MiniMax](docs/MINIMAX.md)).
- `--expert-cache SIZE` keeps hot CPU-held MoE experts on the device ([usage](docs/CLI.md#expert-offload---n-cpu-moe-n---cpu-moe)).

### Changed

- Qwen4-35B-A3B Q8_0 decodes 3% faster at 2k to 17k tokens on two MI50s ([GPU](docs/src/backends-gpu.md)).
- Qwen4-35B-A3B Q8_0 with its MTP drafter decodes one request 9 to 11% faster on two MI50s ([GPU](docs/src/backends-gpu.md)).
- Qwen4-35B-A3B Q8_0 `serve` decodes one request about 4% faster on two MI50s at int8 ([GPU kernels](docs/src/backends-gpu.md)).
- `--lookup-storage auto` moves a lookup table to host memory where it would unbalance the layer split ([split](docs/MULTI-DEVICE.md#placement-and-balance)).
- `--lookup-storage auto` keeps a table the GPUs cannot hold in host memory where it fits ([usage](docs/CLI.md)).
- Qwen4-35B-A3B Q8_0 decodes 7 to 13% faster at 2k to 16k and prompts 17 to 21% faster at 8k to 16k on two MI50s ([GPU kernels](docs/src/backends-gpu.md)).
- Flash-Next decodes 15 to 17% faster on four MI50s at `--tensor-width 4` ([GPU kernels](docs/src/backends-gpu.md)).
- File-backed lookup tables split store and I/O locks and prefetch the next prompt slice ahead ([weight rows](docs/src/model-weight_rows.md)).
- `serve` over four MI50s decodes four requests 16 to 22% faster on Qwen4, Qwen3.8-Flash-Next and Qwen3.8-27B ([stage rounds](docs/MULTI-DEVICE.md)).
- While `serve` reads a long prompt, replies decode about 2.7x faster; its first token comes about 30% later ([SERVER](docs/SERVER.md#the-service-rule)).
- Qwen4-35B-A3B decodes up to about 2% faster at int8 on two MI50s ([GPU kernels](docs/src/backends-gpu.md)).
- Qwen4-35B-A3B Q8_0 decodes 5 to 10% faster at int8 on two MI50s ([GPU kernels](docs/src/backends-gpu.md)).
- Qwen4-35B-A3B prompts of 269 and 512 tokens read 11 to 27% faster on two MI50s at tensor width 2 ([tensor split](docs/TENSOR-SPLIT.md)).
- Short Qwen4-35B-A3B Q8_0 prompts on MI50 recover by gating staged F32 row products to winning boxes ([GPU kernels](docs/src/backends-gpu.md)).
- Qwen4-35B-A3B reads prompts faster after a long context on two MI50s at int8, about 15% at 16k tokens ([GPU kernels](docs/src/backends-gpu.md)).
- Linear-attention prefill on ROCm removes `llmx_gated_delta_rule` spills (+1.5 to 1.8% on long Qwen4 prompts) ([GPU kernels](docs/src/backends-gpu.md)).
- Qwen4-35B-A3B Q8_0 decodes 4 parallel requests about 10% faster at int8 on two MI50s ([GPU kernels](docs/src/backends-gpu.md)).
- Qwen4-35B-A3B reads prompts after a long context about 18% faster again on two MI50s at int8 ([GPU kernels](docs/src/backends-gpu.md)).
- Qwen4-35B-A3B Q8_0 decodes 3.8 to 7.8% faster on two MI50s at int8 via fused QSA ops and decode graph caching ([GPU kernels](docs/src/backends-gpu.md)).
- Qwen4-35B-A3B prompts of 1500 to 2048 tokens read 11 to 17% faster at int8 on two MI50s over ROCm ([GPU kernels](docs/src/backends-gpu.md)).
- Qwen4-35B-A3B Q4_K_M prompts read up to 5% faster on two MI50s at `--dtype int8` ([GPU kernels](docs/src/backends-gpu.md)).
- Qwen4-35B-A3B Q8_0 decodes about 3% faster on two MI50s at `--dtype int8` ([GPU kernels](docs/src/backends-gpu.md)).
- Qwen4-35B-A3B Q8_0 decodes about 6% faster again on two MI50s at `--dtype int8` ([GPU kernels](docs/src/backends-gpu.md)).
- Serving Qwen4-35B-A3B Q8_0 on two MI50s reads prompts about 36% faster ([plain host memory](docs/src/backends-gpu.md)).
- Qwen4-35B-A3B Q4_K_M decodes about 36% faster on two MI50s, and Qwen3.6-35B-A3B Q4_K_M about 23% ([GPU kernels](docs/src/backends-gpu.md)).
- Qwen4-35B-A3B Q4_K_M prompts read 2 to 4.5% faster at int8 on two MI50s over ROCm, with wider routed expert stores ([kernel](docs/src/backends-gpu.md)).
- Qwen4-35B-A3B Q8_0 prompts read 6 to 8% faster at int8 on two MI50s over ROCm ([kernel](docs/src/backends-gpu.md)).
- Qwen4-35B-A3B Q4_K_M prompts read 0.3 to 0.9% slower at int8 on two MI50s over ROCm; the cause is being traced ([status](docs/STATUS.md)).
- Qwen4-35B-A3B Q4_K_M decodes up to about 2% faster at int8 on two MI50s over ROCm ([GPU kernels](docs/src/backends-gpu.md)).
- Long prompts over four MI50s read in larger passes by default, about 1 to 5% faster ([placement](docs/src/model-place.md)).
- Inkling-2-Mini decodes about 6% faster on two MI50s (96.6 to 102.8 tok/s) and 5% on four ([kernel](docs/src/backends-gpu.md)).
- On gfx906, the ROCm dot kernel for small Q8_0 expert groups skips padded prompt entries ([GPU kernels](docs/src/backends-gpu.md)).
- A tensor group keeps a lookup table on its cards, whole or split by rows, in place of reading it from the file ([TENSOR-SPLIT](docs/TENSOR-SPLIT.md)).
- `--lookup-storage auto` tries the devices again at the default prompt chunk before it reads a table from its file ([usage](docs/CLI.md)).
- ROCm decodes Qwen4 and DeepSeek-V4.1 in graph runs again, which an embedding of several ids a row had turned off ([Runs](docs/src/backends-gpu.md)).
- Inkling-2-Mini encodes a 1080p image on one MI50 under ROCm in 1.83 s, not 12.29 s, 1 s less with `--numerics relaxed` ([tuning](docs/DEVICE-TUNING.md)).
- Prompts at 16k context on the MI50 (gfx906) run about 2% faster on ROCm ([kernel](docs/src/backends-gpu.md)).
- ROCm decode of Qwen 3.5-family models on MI50 is up to 1% faster, with earlier products in the delta step ([DEVICE-TUNING](docs/DEVICE-TUNING.md)).
- On MI50, small Q4_K expert groups do less work during prompt processing ([GPU kernels](docs/src/backends-gpu.md)).
- Flash groups two Q8 projections during single-token generation ([model](docs/QWEN38-FLASH.md)).
- Flash-Next decodes faster on MI50 when its stream projections use Q8_0 weights ([GPU kernels](docs/src/backends-gpu.md#kernel-notes)).
- Qwen3.8-27B int8 decode on four MI50s is about 1.4% faster, with a one-row delta step kernel ([kernel](docs/src/backends-gpu.md)).
- On the MI50 and MI60, ROCm reads each cached key once for all query heads in long Qwen 3.5-family decodes ([kernel](docs/src/backends-gpu.md)).
- Prompts on the Radeon AI PRO R9700 under the AMD Vulkan driver take the tile kernel at its measured crossovers ([Vulkan](docs/VULKAN.md)).
- `--cpu-moe` decodes faster, as the CPU MoE step reads each expert once ([result](docs/results/2026-11-30-cpu-moe-decode.md)).
- CPU MoE steps no longer wait for pool workers a busy host has not scheduled yet ([CPU backend](docs/src/backends-cpu.md)).
- Faster CPU decode of Q5_1 weights ([DEVICE-TUNING](docs/DEVICE-TUNING.md)).
- Faster ROCm prompt attention on MI50: up to 2.8x at 256-wide heads (Qwen3.8-27B), about 10% at 128-wide ([DEVICE-TUNING](docs/DEVICE-TUNING.md)).
- ROCm prompt attention over the default f16 cache is about 1.45x faster again on MI50 ([GPU backends](docs/src/backends-gpu.md)).
- ROCm tensor groups of four MI50s run Qwen3.6-27B prompts about 4.7% faster, hiding more of each cut part's sum ([tensor split](docs/TENSOR-SPLIT.md)).
- Decode sums at tensor width 2 on ROCm take beside their push, about 0.7% faster on two MI50s ([DEVICE-TUNING](docs/DEVICE-TUNING.md)).
- Faster int8 decode of 27B Q8_0 on two MI50s ([result](docs/results/2026-11-30-27b-int8-decode.md)).
- Faster int8 decode at four MI50s: the held Q8_0 build takes the tensor group's sum itself ([DEVICE-TUNING](docs/DEVICE-TUNING.md)).
- ROCm tensor groups on MI50 run prompt passes of 32 to 127 rows faster by fusing each sum with the next norm ([tensor split](docs/TENSOR-SPLIT.md)).
- A command split over several idle devices starts at once, not after a five-second wait for their free memory ([placement](docs/src/model-place.md)).
- Qwen 3.5-family prompts run faster on ROCm through a quicker linear-attention delta rule ([GPU backends](docs/src/backends-gpu.md#kernel-notes)).
- ROCm tensor groups on MI50 sum prompt-sized parts faster ([GPU backends](docs/src/backends-gpu.md)).
- Activation twins, and prompt RMS norms that write one, run faster on ROCm ([device tuning](docs/DEVICE-TUNING.md#measured-prefill-facts-with-sources)).
- ROCm decode launches its kernels in graph runs, tensor-group sums included ([ROCm](docs/ROCM.md#execution-and-graph-strategy)).
- On CUDA and ROCm the server copies evicted KV to host memory beside decode, about 2% faster at 16 streams ([server](docs/src/server.md)).
- A tensor width that does not divide a model's vocabulary splits the head's rows unevenly instead of refusing ([TENSOR-SPLIT](docs/TENSOR-SPLIT.md)).
- Greedy server requests, `ignore_eos` ones too, take their tokens from the device's argmax ([server](docs/SERVER.md#device-argmax)).
- Greedy `generate` and a server on a tensor group queue the next decode step before reading the last one ([generate](docs/src/inference-generate.md)).
- Experts on the CPU decode in the three-dispatch MoE step whatever their weight types ([CPU backend](docs/src/backends-cpu.md)).
- A server round mixing a prompt with decoding spends no attention launches on the prompt's rows on CUDA and ROCm ([GPU backends](docs/src/backends-gpu.md)).
- A server on one device queues the next greedy decode step on the device before the host reads the last one ([server](docs/SERVER.md#fed-decode)).
- `generate` with a drafter on one device feeds each verify its drafts on the device ([speculative decoding](docs/SPECULATIVE.md)).
- Vulkan fuses the MoE decode step per product, so Q8_0, Q5_K and BF16-shared Qwen3.5/3.6 MoE files take it ([Vulkan backend](docs/src/backends-vulkan.md)).
- Several sequences of BF16, F16 and F32 weights decode faster on CUDA, and 2 to 4 on MI50s ([GPU backends](docs/src/backends-gpu.md)).
- Batched CUDA decode of BF16, F16 and F32 weights takes a faster column geometry, q/k/v and gate/up one launch each ([GPU backends](docs/src/backends-gpu.md)).
- The Docker Hub page is set from the tree at each release, and its quick start serves with a key file ([releases](docs/RELEASE.md)).
- Qwen 3.5-family linear-attention layers run one fused GPU step at every type, f16 included ([GPU backends](docs/src/backends-gpu.md)).
- BF16 files run their prompts on TF32 tensor cores with CUDA, in the F16 precision class ([CUDA](docs/CUDA.md#bf16-prompt-tile)).
- `--dtype bf16` runs BF16 files' prompts on BF16 tensor cores with CUDA ([CUDA](docs/CUDA.md#bf16-prompt-tile)).
- `--dtype bf16` decodes BF16 files on BF16 tensor cores with CUDA, with the prompt's bits ([CUDA](docs/CUDA.md#bf16-decode-columns)).
- Qwen3.6-27B decodes faster with ROCm on four MI50s as one tensor group at `--dtype int8` ([tensor split](docs/TENSOR-SPLIT.md)).
- Qwen3.5 and Qwen3.6 decode each full attention layer in one ROCm launch ([kernel notes](docs/src/backends-gpu.md)).
- ROCm and CUDA tensor groups sum one part of a prompt beside the other part's work, batched prompts included ([tensor split](docs/TENSOR-SPLIT.md)).
- DeepSeek-V4.1 decodes short contexts faster by skipping its indexer ([DeepSeek-V4.1](docs/src/model-arch-deepseek4.md)).
- Q8_0 int8 decode of 9 or 10 sequences at once is faster on ROCm ([ROCm](docs/ROCM.md)).
- Qwen3.6-35B-A3B and other MoE files with K-quant downs decode faster on an MI50 with ROCm ([kernel notes](docs/src/backends-gpu.md)).
- `--verbose` placement lines call their weights figure an estimate of device memory, given per member for a tensor group ([usage](docs/CLI.md)).
- `logits --verbose` and the `experts:` placement line show `--per-token`, `--cpu-moe` and `--moe-stream-from` at work ([usage](docs/CLI.md#llmx-logits)).
- `serve` reports its cache types, threads and load mode at start and in `/v1/health` ([usage](docs/CLI.md#llmx-serve)).
- Inkling-2-Mini decodes 8 to 14% faster on two and four MI50s, its tensor-group sums now inside graph runs ([GPU backends](docs/src/backends-gpu.md)).
- Qwen3.8-27B Q8_0 at `--dtype int8` runs prompts 2 to 8% and decode 3 to 8% faster on two and four MI50s ([DEVICE-TUNING](docs/DEVICE-TUNING.md)).
- Qwen3-0.6B Q8_0 decodes about 10% faster on one MI50 ([DEVICE-TUNING](docs/DEVICE-TUNING.md)).

### Fixed

- Drafting with MTP at a wide `--draft-max` keeps its best draft length on a busy host ([drafting](docs/src/inference-spec.md)).
- Mistral 5's activation function gives the same bits on the CPU and on ROCm and CUDA GPUs ([core-tanh](docs/src/core-tanh.md)).
- The expert cache no longer hangs on Windows ROCm when the experts a step needs are already in host memory ([ROCm](docs/ROCM.md#windows)).
- Inkling-2-Mini on ROCm gives its earlier tokens again, 9% slower at 16k; `--numerics relaxed` keeps the speed ([precision](docs/PRECISION.md)).
- `llmx logits` reserves KV for its prompt, not the whole context, which ran Qwen3-8B out of memory on a Radeon VII ([CLI](docs/src/cli-main.md)).
- A request paused inside a block on a hybrid model and evicted to host memory comes back without recomputing its history ([Server](docs/SERVER.md)).
- `serve` drafting no longer switches itself off after a slow pass ([server](docs/SERVER.md)).
- A DeepSeek-V4.1 DFly2 sidecar on a tensor group is refused at load, before any output, not at the first draft ([CLI](docs/CLI.md)).
- Loading a Hugging Face directory with assembled tensors no longer registers 16 copies of its largest one ([loader](docs/src/inference-load.md)).
- `bench --model --seqs N` no longer runs out of device memory at long prompts ([CLI](docs/src/cli-main.md)).
- An idle `serve` no longer holds its lock while it takes host cache memory ahead, which kept new requests waiting up to 42 s ([server](docs/src/server.md)).
- Decode over two R9700 cards on Windows no longer runs at the idle clock ([Vulkan backend](docs/src/backends-vulkan.md)).
- `serve` without `--kv-tokens` places lookup tables on the devices before sizing the KV pool, which keeps at least 8192 tokens ([serve](docs/CLI.md)).
- GGUFs with norms or tables in BF16 or F16, such as ggml-org's Qwen4, load ([Qwen4 files](docs/QWEN38-FLASH.md#14-qwen4-files)).
- Qwen4-MoE files without a gate key take the released model's sigmoid gate ([Qwen4 files](docs/QWEN38-FLASH.md#14-qwen4-files)).
- Qwen4-MoE PLE hashes that wrap int64 now match HF instead of refusing ([math](docs/QWEN38-FLASH.md#13-reference-math-that-must-remain-exact)).
- Expert routing on the Radeon AI PRO R9700 gives a row with a NaN or infinite score no experts, not expert 0 ([Vulkan backend](docs/src/backends-vulkan.md)).
- Vulkan decode attention gives a row the same result before and after its history reaches 2048 tokens, on any driver ([Vulkan](docs/VULKAN.md)).
- Two-card Vulkan decode on AMD Windows drivers no longer stalls on a missed hold release ([Vulkan backend](docs/src/backends-vulkan.md)).
- Inkling-2-Mini-UD-Q4_K_XL loads on one GPU and no longer gives NaN on two ([GPU backends](docs/src/backends-gpu.md)).
- ROCm decode builds every graph run it sees twice, where runs of one pass could keep each other from ever building ([GPU backends](docs/src/backends-gpu.md)).
- A ROCm tensor group's prompt no longer stalls 30 seconds and gives up when a device allocation is refused ([GPU backends](docs/src/backends-gpu.md)).
- CUDA no longer refuses a pass whose values cross the end of a pinned buffer ([GPU backends](docs/src/backends-gpu.md)).
- `generate` and `chat` with a block drafter run to the end of the context ([speculative decoding](docs/SPECULATIVE.md)).
- In a memory-limited container, a model read earlier no longer takes room from the next load ([host memory](docs/src/core-host_memory.md)).
- `serve` with a block drafter keeps a batch's drafts when one request nears its context's end ([speculative decoding](docs/SPECULATIVE.md)).
- Qwen, MiniMax and SenseNova-Loop files with `attention.sliding_window` are refused at load ([registry](docs/src/model-arch-registry.md)).
- `--drafter embedded` loads Qwen3.6-35B-A3B-MTP, whose MTP block stores its shared expert's gate in BF16 ([Qwen3.5](docs/QWEN35.md)).
- `--cpu-moe` and `--n-cpu-moe` refuse a host without room for their experts, by flag name ([usage](docs/CLI.md#expert-offload---n-cpu-moe-n---cpu-moe)).
- ROCm tensor-group prompts no longer stall 30 s and fail when an allocation is refused during a sum ([GPU backends](docs/src/backends-gpu.md)).
- On ROCm and CUDA a prompt's last row alone in a chunk takes the product it takes in a wider chunk ([GPU core](docs/src/backends-gpu.md)).
- `bench --profile` on ROCm and CUDA no longer books the host's launch time into decode kernels, and says how many ops it timed ([usage](docs/CLI.md)).
- Small split Vulkan float-weight products no longer overflow to infinity, and add to their output as unsplit ones do ([Vulkan](docs/VULKAN.md#kernel-notes)).
- GPU tensor groups no longer stall for 30 s and give up a sum when device memory is freed during lane sums ([GPU backends](docs/src/backends-gpu.md)).
- A GPU tensor group keeps each device at four hardware queues however many sum collectives are open ([GPU backends](docs/src/backends-gpu.md)).
- `serve` with an automatic KV budget no longer runs a nearly empty GPU out of memory after loading ([placement](docs/src/model-place.md)).
- `--yarn` now reaches a DFlash or DSpine drafter's rope, as it reaches the target ([usage](docs/CLI.md)).
- `--lookup-storage` without lookup tables and `--cpu-moe` or `--n-cpu-moe` with the CPU alone are refused, not ignored ([usage](docs/CLI.md)).
- `serve` refuses disk cache flags without `--disk-cache-bytes` and `--state-checkpoints` without recurrent layers ([usage](docs/CLI.md#llmx-serve)).
- MiniMax-M3.1 GGUF files load as published: llmx reads their `minimax-m2` tokenizer ([tokenizer](docs/src/tokenizer-tokenizer.md)).
- The automatic KV budget on Vulkan no longer asks for one buffer past the driver's largest allocation ([usage](docs/CLI.md)).
- DeepSeek-V4.1 on a tensor group of two or more devices gives the right logits on prompts of 128 tokens or more ([tensor split](docs/TENSOR-SPLIT.md)).
- GELU on Vulkan, ROCm and CUDA keeps its precision for negative inputs, as image encoders need ([GPU backends](docs/src/backends-gpu.md)).
- `--mmproj` no longer runs a card out of memory: the fit leaves room for the vision encoder before the KV ([vision](docs/VISION.md)).
- Qwen3.8-Flash-Next's MTP drafts after an image use the image's positions, as the model's layers do ([vision](docs/VISION.md)).
- Monitor shows the current request count and labels older detail rows when requests arrive or finish between snapshots.
- A tensor group no longer hangs when one of its cards fails; its sums give up after 30 seconds ([tensor split](docs/TENSOR-SPLIT.md)).
- A load that keeps `--moe-stream-from` or `--expert-cache` layers on the host says why in one line ([usage](docs/CLI.md)).
- Vulkan prompt products over float weights sum in 256-input blocks, so long F32 rows stay near float32 rounding ([Vulkan](docs/VULKAN.md#kernel-notes)).
- Vulkan prompts over F16 weights run faster and no longer lose the device on long calls ([Vulkan](docs/VULKAN.md#kernel-notes)).
- MiniMax-M3 files whose indexer block size is not a power of two are refused at load, not mid-pass ([MiniMax](docs/MINIMAX.md)).
- Attention on the CPU and Vulkan sums its values by blocks, so a 1080p image meets its HF bound ([precision](docs/PRECISION.md#attention-value-sums)).
- `--verbose`'s kv line counts every card of a tensor group and names recurrent state bytes ([usage](docs/CLI.md)).
- `--draft-max` without `--drafter` is refused instead of ignored ([speculative decoding](docs/SPECULATIVE.md)).
- `--threads` and `--threads-batch` on a placement with nothing on the CPU now say they change nothing ([usage](docs/CLI.md)).
- Chat templates that use Jinja's `float` filter, such as Inkling-2-Mini's, render ([chat templates](docs/src/inference-chat.md)).
- MiniMax-M3.1's attention runs on Vulkan with `--cpu-moe` instead of failing ([MiniMax](docs/MINIMAX.md)).
- DeepSeek-V4.1-Flash with its DSpark drafter fits the ten-card layer split ([speculative decoding](docs/SPECULATIVE.md)).
- A pipelined prompt is no longer cut into one-row slices after its stages grow faster ([slicing](docs/src/model-slicing.md)).

## [0.2.1] - 2026-11-23

### Added

- The chat companion shows web and video search results in its tool activity ([chat companion](tools/chat_ui/README.md#tools)).
- A changelog, `CHANGELOG.md`, whose sections are the release notes ([RELEASE](docs/RELEASE.md#the-changelog)).
- `docker/compose.yaml` runs the server and the chat companion together ([Install](docs/INSTALL.md#docker)).
- Release archives hold the chat companion and health dashboard, and a `chat-X.Y.Z` image runs them ([RELEASE](docs/RELEASE.md#what-a-release-holds)).
- A nightly pre-release is rebuilt from every push to `main` ([RELEASE](docs/RELEASE.md#the-nightly-channel)).

### Changed

- The README drops its speed table until it is measured again; `llmx bench --model FILE` times your machine ([README](README.md#how-fast-is-it)).
- The default reply length is stated: 64 tokens in terminal chat and the native API, uncapped on OpenAI routes ([README](README.md#quick-start)).

### Fixed

- A follow-up turn that sends back the reply's reasoning now reuses the kept conversation ([README](README.md#conversation-cache)).
- The Docker and server examples now pass `--api-key-file` or `--no-auth`, which the server requires ([CLI](docs/CLI.md#llmx-serve)).
- The health dashboard and chat Monitor mark capacity as the last sample once the server stops answering ([dashboard](tools/health_dashboard/README.md)).
- The dashboard's model details say whether the server is starting, loading, failed or silent ([dashboard](tools/health_dashboard/README.md)).

## [0.2.0] - 2026-11-22

The first release.

### Added

- Downloads: a Linux tarball, a Windows zip and signed `SHA256SUMS` ([RELEASE](docs/RELEASE.md#what-a-release-holds)).
- Docker images `0.2.0-vulkan` and `0.2.0-rocm7`, signed with cosign ([RELEASE](docs/RELEASE.md#the-images)).
- CPU, Vulkan and ROCm backends; CUDA builds from source only ([GPUs](docs/GPUS.md#which-backend)).
- Qwen3, Qwen3.5, Qwen3.6, Qwen3.8, Qwen3.8-Flash-Next and DeepSeek-V4.1-Flash models ([README](README.md#models)).
- GGUF and safetensors files, and `llmx pull` to download from Hugging Face ([CLI](docs/CLI.md#llmx-pull)).
- Weight formats from `F32` to the `IQ` and `TQ` families ([Models](docs/MODELS.md#weight-types)).
- `--dtype` picks the matrix-product precision: `f16`, `f32`, `bf16` or `int8` ([Precision](docs/DTYPES.md)).
- Commands `generate`, `chat`, `serve`, `pull`, `quantize` and `bench` ([CLI](docs/CLI.md)).
- A server for the OpenAI API with tool calls, started with `--api-key-file` or `--no-auth` ([CLI](docs/CLI.md#llmx-serve)).
- A conversation cache in GPU memory, system RAM and on disk, so follow-up turns skip old text ([README](README.md#conversation-cache)).
- One model over several devices, with expert offload and tensor split ([MULTI-DEVICE](docs/MULTI-DEVICE.md)).
- Drafting with `--drafter` for faster replies ([SPECULATIVE](docs/SPECULATIVE.md)).
- Image input with `--mmproj` ([VISION](docs/VISION.md)).
- `--load-mode direct` reads weights around the file cache ([CLI](docs/CLI.md#reading-the-weights---load-mode)).
- The chat companion and the health dashboard are in the source tree ([chat companion](tools/chat_ui/README.md)).
- llmx is MIT licensed ([README](README.md#license)).
