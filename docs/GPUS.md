# GPUs

llmx runs a model on a GPU through one of two backends: Vulkan, for AMD and NVIDIA cards on Windows and Linux, and ROCm, for AMD cards on Linux and, as an experimental build, on Windows.
You choose the GPU with `--device`, and llmx never moves to the CPU by itself: a GPU it cannot use is an error with the reason.
This page says which backend to take, how to run on it, how to see what ran and how fast, and what to do when it fails.
To install the driver a GPU needs, see [Install](INSTALL.md#what-a-gpu-needs); for one model on several GPUs, see [Several GPUs](SEVERAL-GPUS.md).

## Which backend

| Backend | GPUs | Systems | In the downloads |
|---|---|---|---|
| Vulkan (`vulkan:N`) | AMD and NVIDIA GPUs with Vulkan 1.2 | Windows, Linux | Every archive and the `vulkan` image |
| ROCm (`rocm:N`) | AMD GPUs from the MI50 (gfx906) on | Linux; Windows experimental | The Linux archive, the Windows `-rocm` zip, the `rocm7` and `rocm10` images |
| CUDA (`cuda:N`) | NVIDIA GPUs | Linux | None: in development, built from source |

On an AMD card both run the same models and give close speeds (How fast, below), so take the one your system already has: Vulkan needs only the display driver, ROCm its own runtime.
On an NVIDIA card take Vulkan.

The ROCm kernels are built for every AMD architecture from the MI50 on, but only the MI50 (gfx906) has run them on Linux; the Windows build has run on a Radeon VII and an R9700.
CUDA runs the `qwen3`, `qwen3moe`, `qwen35`, `qwen35moe` and `deepseek41` families, and has run on an RTX 3060 and 3090; no CUDA command on this page was run, since the machine the examples come from has no NVIDIA card.
How to build each backend, and for other architectures, is in [BUILD](BUILD.md#gpu-architectures).

## Run a model on a GPU

Add `--device` to any command that runs a model.
Through Vulkan:

```sh
./llmx generate Qwen3-14B-Q8_0.gguf "The capital of France is" -n 64 --temp 0 --device vulkan:0
```

```text
dtype: auto -> f16 (model declares bf16); vulkan:0 native: f16 (NVFP4 tile inputs, F8_E4M3), block-int16 (quantized rows and eligible tiles; TQ1_0/TQ2_0/IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ3_XXS/IQ2_S/IQ3_S/IQ4_NL/IQ4_XS rows on lookup-dot profiles), f32 (TQ1_0/TQ2_0/IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ3_XXS/IQ2_S/IQ3_S/IQ4_NL/IQ4_XS fallback, other products, routers)
pp: 5 tok, 383 ms, 13.06 tok/s
 Paris. What is the capital of the United States of America? The capital of the United States of America is Washington, D.C. It is a federal district and the seat of the U.S. government, home to important landmarks like the White House, the Capitol, and the Supreme Court. While it's not part
tg: 64 tok, 1490 ms, 42.95 tok/s
```

Through ROCm:

```sh
./llmx generate Qwen3-14B-Q8_0.gguf "The capital of France is" -n 64 --temp 0 --device rocm:0
```

```text
dtype: auto -> f16 (model declares bf16); rocm:0 native: f16 (F16/F8_E4M3 tile inputs), block-int16 (Q8_0/Q4_K/Q5_K/Q6_K/Q5_0/Q5_1/Q4_0/Q4_1/IQ4_NL/MXFP4/NVFP4/Q2_K/Q3_K/IQ4_XS/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ1_S/IQ1_M/Q1_0/Q2_0 rows, and tiles on the 16-bit dot), f32 (F32 weights, BF16/F16/TQ1_0/TQ2_0/F8_E4M3 rows)
pp: 5 tok, 48 ms, 105.05 tok/s
 Paris. What is the capital of the United States of America? The capital of the United States of America is Washington, D.C. It is a federal district and the seat of the U.S. government, home to important landmarks like the White House, the Capitol, and the Supreme Court. While it's not part
tg: 64 tok, 1500 ms, 42.68 tok/s
```

Run on 2026-12-14 on Linux with one AMD Instinct MI50 (32 GB), llmx `0.3.0+g042e6c4a1824`, in the 0.3.0 `vulkan` and `rocm7` images.
The first line names the device and what its matrix products compute in for each weight type: here `block-int16` for the Q8_0 weights ([Precision](DTYPES.md)).
The same text comes out of both, and out of the CPU.
The first prompt of a process also prepares the GPU's kernels, so a five-token prompt's `pp:` figure is no measure of speed, most of all on Vulkan; `llmx bench` warms up first (How fast, below).

## See what ran

`--verbose` adds the load, the passes and the paths the products took:

```sh
./llmx generate Qwen3-14B-Q8_0.gguf "The capital of France is" -n 16 --temp 0 --device rocm:0 --verbose
```

```text
Reading model metadata...
Loading tensor data: 100%
Preparing model...
dtype: auto -> f16 (model declares bf16); rocm:0 native: f16 (F16/F8_E4M3 tile inputs), block-int16 (Q8_0/Q4_K/Q5_K/Q6_K/Q5_0/Q5_1/Q4_0/Q4_1/IQ4_NL/MXFP4/NVFP4/Q2_K/Q3_K/IQ4_XS/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ1_S/IQ1_M/Q1_0/Q2_0 rows, and tiles on the 16-bit dot), f32 (F32 weights, BF16/F16/TQ1_0/TQ2_0/F8_E4M3 rows)
load: auto, 14.62 GiB read from 1 file buffered; construct 0.02 s, read 9.18 s, upload 1.98 s (14.61 GiB copied from the reads), waiting for reads 7.49 s
threads: prefill 0
Processing 5 prompt tokens...
prefill: 1 slices
threads: decode 0
Generating...
prompt tokens: 5
pp: 5 tok, 48 ms, 104.58 tok/s
 Paris. What is the capital of the United States of America? The capital of
tg: 16 tok, 376 ms, 42.56 tok/s
kv: allocated 10485760 bytes, peak 10485760 bytes, used 3276800 bytes
ahead: 14 passes recorded ahead, 0 abandoned
ids: 12095,13,3555,374,279,6722,315,279,3639,4180,315,5159,30,576,6722,315
matrix-paths: {"dtype":"f16","devices":[["block-int16"]],"kernels":[{"live":["rows_place:0","rows_place:1","rows_place:2","rows_place:3","rows_place:4","rows_staged:0","rows_staged:1","rows_staged:2","rows_staged:3","rows_staged:4","prompt_tile:0","prompt_tile:1","prompt_tile:2","prompt_tile:3","prompt_tile:4","prompt_tile:5","repack:0","repack:1","moe_route:0","moe_route:1","moe_up:0","moe_down:0","moe_down:1","moe_down:2","moe_grouped:0","attention_tile:0","attention_tile:1","attention_tile:2","hyper_mix:0","hyper_mix:1","hyper_mix:2","hyper_join:0","select_kv:0","select_kv:1","index_scores:0","index_scores:1","dense_columns:0","dense_group:0","dense_group:1","dense_group:2","dense_group:3","routed_rows:0","routed_rows:1","routed_rows:2","routed_rows:3","routed_rows:4","routed_rows:5","routed_rows:6","routed_rows:7","kv_scores:0","sparse_rows:0","sparse_rows:1","sparse_rows:2","sparse_rows:3","sparse_rows:4","sparse_values:0","sparse_values:1","sparse_values:2","sparse_values:3","sparse_vec:0","sparse_vec:1","sparse_vec:2","sparse_vec:3","sparse_vec:4","rows_half:0","rows_half:2","rows_steps:1","rows_steps:2","rows_steps:5","rows_columns:0","rows_columns:1","rows_columns:2","rows_columns:3","exact_columns:0","exact_columns:1","exact_columns:2","conv_rows:0","routed_glu:0","routed_glu:1","route_step:0","route_step:1","expert_slots:0"],"took":{"rows_columns:3":160},"launches":{"rows_columns:3 llmx_q8_0_rows16_8_r4":160},"fallbacks":{}}]}
```

Same machine and version as above.
`load:` says the 14.62 GiB of weights were read from the file and copied to the card, which took about 11 seconds here.
`threads: prefill 0` and `decode 0` mean no CPU workers ran: the whole model is on the GPU.
`kv:` is the memory the conversation took on the card, and `matrix-paths` names the kernels the products ran.

## How fast

`llmx bench` warms up, then times a prompt and a reply three times each:

```sh
./llmx bench --model Qwen3-14B-Q8_0.gguf -p 512 -n 128 --device rocm:0
```

```text
dtype: auto -> f16 (model declares bf16); rocm:0 native: f16 (F16/F8_E4M3 tile inputs), block-int16 (Q8_0/Q4_K/Q5_K/Q6_K/Q5_0/Q5_1/Q4_0/Q4_1/IQ4_NL/MXFP4/NVFP4/Q2_K/Q3_K/IQ4_XS/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ1_S/IQ1_M/Q1_0/Q2_0 rows, and tiles on the 16-bit dot), f32 (F32 weights, BF16/F16/TQ1_0/TQ2_0/F8_E4M3 rows)
load: auto, 14.62 GiB read from 1 file buffered; construct 0.02 s, read 5.30 s, upload 1.08 s (14.61 GiB copied from the reads), waiting for reads 4.40 s
bench: pp-synthetic512    520.08 +- 0.41 tok/s  (3 runs)
bench: pp-synthetic512 slices 1 (520.54 tok/s), 1 (519.75 tok/s), 1 (519.94 tok/s)
bench: tg128 @ d512     41.04 +- 0.01 tok/s  (3 runs)
matrix-paths: {"dtype":"f16","devices":[["block-int16"]],"kernels":[{"live":["rows_place:0","rows_place:1","rows_place:2","rows_place:3","rows_place:4","rows_staged:0","rows_staged:1","rows_staged:2","rows_staged:3","rows_staged:4","prompt_tile:0","prompt_tile:1","prompt_tile:2","prompt_tile:3","prompt_tile:4","prompt_tile:5","repack:0","repack:1","moe_route:0","moe_route:1","moe_up:0","moe_down:0","moe_down:1","moe_down:2","moe_grouped:0","attention_tile:0","attention_tile:1","attention_tile:2","hyper_mix:0","hyper_mix:1","hyper_mix:2","hyper_join:0","select_kv:0","select_kv:1","index_scores:0","index_scores:1","dense_columns:0","dense_group:0","dense_group:1","dense_group:2","dense_group:3","routed_rows:0","routed_rows:1","routed_rows:2","routed_rows:3","routed_rows:4","routed_rows:5","routed_rows:6","routed_rows:7","kv_scores:0","sparse_rows:0","sparse_rows:1","sparse_rows:2","sparse_rows:3","sparse_rows:4","sparse_values:0","sparse_values:1","sparse_values:2","sparse_values:3","sparse_vec:0","sparse_vec:1","sparse_vec:2","sparse_vec:3","sparse_vec:4","rows_half:0","rows_half:2","rows_steps:1","rows_steps:2","rows_steps:5","rows_columns:0","rows_columns:1","rows_columns:2","rows_columns:3","exact_columns:0","exact_columns:1","exact_columns:2","conv_rows:0","routed_glu:0","routed_glu:1","route_step:0","route_step:1","expert_slots:0"],"took":{"attention_tile:1":320},"launches":{"attention_tile:1 llmx_attention_tile_h":320},"fallbacks":{}}]}
bench: pp-synthetic, tg-forced and draft-phase run fixed ids, not a text: kernel views, not a model speed
bench: tg-forced128     41.80 +- 0.53 tok/s  (3 runs)
```

```sh
./llmx bench --model Qwen3-14B-Q8_0.gguf -p 512 -n 128 --device vulkan:0
```

```text
queue: vulkan:0 family 1 full one 1.000 mixed 1.000; family 1 matched one 0.999 mixed 1.001; family 0 full one 1.459 mixed untimed; family 0 matched one 1.025 mixed 0.716; chose family 0 matched, probe 105.2 ms
dtype: auto -> f16 (model declares bf16); vulkan:0 native: f16 (NVFP4 tile inputs, F8_E4M3), block-int16 (quantized rows and eligible tiles; TQ1_0/TQ2_0/IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ3_XXS/IQ2_S/IQ3_S/IQ4_NL/IQ4_XS rows on lookup-dot profiles), f32 (TQ1_0/TQ2_0/IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ3_XXS/IQ2_S/IQ3_S/IQ4_NL/IQ4_XS fallback, other products, routers)
load: auto, 14.62 GiB read from 1 file buffered; construct 0.04 s, read 8.27 s, upload 1.14 s (14.61 GiB copied from the reads), waiting for reads 7.23 s
matrix-paths: {"dtype":"f16","devices":[["block-int16"]],"kernels":[{"live":[],"took":{},"launches":{},"fallbacks":{}}]}
bench: pp-synthetic512    480.43 +- 0.31 tok/s  (3 runs)
bench: pp-synthetic512 slices 1 (480.78 tok/s), 1 (480.32 tok/s), 1 (480.20 tok/s)
bench: tg128 @ d512     42.75 +- 0.03 tok/s  (3 runs)
bench: pp-synthetic, tg-forced and draft-phase run fixed ids, not a text: kernel views, not a model speed
bench: tg-forced128     42.79 +- 0.21 tok/s  (3 runs)
```

Same machine and version as above.
`pp-synthetic512` reads a 512-token prompt, and `tg128 @ d512` writes 128 tokens after it, the speed a user sees in a reply.
On this card and model the two backends are within 8% of each other:

| Qwen3-14B Q8_0, one MI50 | Prompt, 512 tokens | Reply, 128 tokens |
|---|---|---|
| ROCm | 520.1 tok/s | 41.0 tok/s |
| Vulkan | 480.4 tok/s | 42.8 tok/s |

The `tg-forced` lines step fixed tokens through the model and are a view of the kernels, not a speed to quote.
The Vulkan backend also times its queues at the start (`queue:`) and picks the faster arrangement.
Measured speeds for more models and several cards are in the [0.3.0 benchmark record](benchmarks/release-0.3.0.md).

## Choose the card

`vulkan:0` is the first GPU the Vulkan loader lists, as `vulkaninfo --summary` prints them, and `rocm:0` the first the ROCm runtime sees, as `rocminfo` lists them; the two numberings can differ.
On Linux, Mesa lists its software device `llvmpipe` after the GPUs, and llmx refuses it:

```sh
./llmx generate Qwen3-14B-Q8_0.gguf "Hi" -n 4 --device vulkan:1
```

```text
error: vulkan: llvmpipe (LLVM 19.1.7, 256 bits) has subgroups narrower than 32 lanes
```

Same machine and version, in a container given one MI50, so `vulkan:1` is `llvmpipe`.
In Docker, `--device /dev/dri` passes every card; to give a container one card, pass its render node alone, such as `--device /dev/dri/renderD128`, and it becomes `vulkan:0` and `rocm:0` there.

## Options

| Flag | Default | Use it when |
|---|---|---|
| `--device D` | `cpu` | Run on a GPU: `vulkan:0`, `rocm:0`, `cuda:0`; a comma-separated list splits the model over several ([Several GPUs](SEVERAL-GPUS.md)). |
| `--dtype T` | `auto` | Trade exactness for speed, such as `int8` on an MI50 ([Precision](DTYPES.md)). |
| `--kv-tokens N` | the model's context | Leave GPU memory free: the conversation memory is backed at load. |
| `--kernels generic` | `default` | Check a result against the generic kernels, which every card runs; `default` takes the faster kernels a card has for many shapes, with the same bits ([KERNELS](KERNELS.md)). |
| `--verbose` | off | See the load, the passes and the kernel paths. |

On a GPU `--threads` does nothing, unless the experts of a mixture-of-experts model run on the CPU beside it ([MoE offload](EXPERT-OFFLOAD.md)).
Every flag is in [CLI](CLI.md).

## Common problems

| What you see | What it means | What to do |
|---|---|---|
| `error: placement: the model does not fit the devices' free memory even without its KV, ...` | The weights alone are larger than the card's free memory. | Split it over several GPUs ([Several GPUs](SEVERAL-GPUS.md)), keep a mixture-of-experts model's experts on the CPU ([MoE offload](EXPERT-OFFLOAD.md)), or take a smaller file ([Models](MODELS.md)). |
| `error: vulkan: llvmpipe (...) has subgroups narrower than 32 lanes` | Vulkan sees no GPU at that number, only Mesa's software device. | Pick the GPU's number; if there is none, install its driver and, on Linux, join the `render` group. |
| `error: rocm: no device 7 (1 seen)`, `error: vulkan: no device at index 7 of 2` | The number is past the devices the runtime lists. | Count from 0 (Choose the card, above). |
| `error: --device vulkan: this build has no Vulkan backend (LLMX_HAS_BACKEND_VULKAN)` | The binary was built without that backend. | Use a release download, or build with the backend ([BUILD](BUILD.md)). |
| The first reply of a process starts slowly | The GPU's kernels are prepared on first use. | Measure with `llmx bench`, which warms up; a server pays this once. |
| Other messages about drivers and runtimes | | See [Install](INSTALL.md#common-problems). |

The first message is from Qwen3.5-35B-A3B UD-Q8_K_XL (36 GiB) on one MI50, and the others from the runs above and the 0.3.0 release files.

Next: [Several GPUs](SEVERAL-GPUS.md), one model over two to sixteen cards.
