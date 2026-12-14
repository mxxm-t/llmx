# GPUs

llmx runs a model on a GPU through one of two backends: Vulkan, for AMD and NVIDIA cards on Windows and Linux, and ROCm, for AMD cards on Linux.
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
pp: 5 tok, 526 ms, 9.51 tok/s
 Paris. What is the capital of the United States of America? The capital of the United States of America is Washington, D.C. It is a federal district and the seat of the U.S. government, home to important landmarks like the White House, the Capitol, and the Supreme Court. While it's not part
tg: 64 tok, 1465 ms, 43.69 tok/s
```

Through ROCm:

```sh
./llmx generate Qwen3-14B-Q8_0.gguf "The capital of France is" -n 64 --temp 0 --device rocm:0
```

```text
dtype: auto -> f16 (model declares bf16); rocm:0 native: f16 (F16/F8_E4M3 tile inputs), block-int16 (Q8_0/Q4_K/Q5_K/Q6_K/Q5_0/Q5_1/Q4_0/Q4_1/IQ4_NL/MXFP4/NVFP4/Q2_K/Q3_K/IQ4_XS/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ1_S/IQ1_M/Q1_0/Q2_0 rows, and tiles on the 16-bit dot), f32 (F32 weights, BF16/F16/TQ1_0/TQ2_0/F8_E4M3 rows)
pp: 5 tok, 48 ms, 104.03 tok/s
 Paris. What is the capital of the United States of America? The capital of the United States of America is Washington, D.C. It is a federal district and the seat of the U.S. government, home to important landmarks like the White House, the Capitol, and the Supreme Court. While it's not part
tg: 64 tok, 1530 ms, 41.83 tok/s
```

Run on 2026-12-14 on Linux with one AMD Instinct MI50 (32 GB), llmx 0.3.0 (`f9effbcde`), in the 0.3.0 `vulkan` and `rocm7` images.
The first line names the device and what its matrix products compute in for each weight type: here `block-int16` for the Q8_0 weights ([PRECISION](PRECISION.md)).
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
load: auto, 14.62 GiB read from 1 file buffered; construct 0.01 s, read 6.71 s, upload 0.25 s (14.61 GiB copied from the reads), waiting for reads 6.45 s
threads: prefill 0
Processing 5 prompt tokens...
prompt tokens: 5
pp: 5 tok, 48 ms, 104.98 tok/s
prefill: 1 slices
threads: decode 0
Generating...
 Paris. What is the capital of the United States of America? The capital of
tg: 16 tok, 362 ms, 44.18 tok/s
kv: allocated 10485760 bytes, peak 10485760 bytes, used 3276800 bytes
ahead: 14 passes recorded ahead, 0 abandoned
ids: 12095,13,3555,374,279,6722,315,279,3639,4180,315,5159,30,576,6722,315
matrix-paths: {"dtype":"f16","devices":[["block-int16"]]}
```

Same machine and version as above.
`load:` says the 14.62 GiB of weights were read from the file and copied to the card, which took about 7 seconds here.
`threads: prefill 0` and `decode 0` mean no CPU workers ran: the whole model is on the GPU.
`kv:` is the memory the conversation took on the card, and `matrix-paths` names the kernels the products ran.

## How fast

`llmx bench` warms up, then times a prompt and a reply three times each:

```sh
./llmx bench --model Qwen3-14B-Q8_0.gguf -p 512 -n 128 --device rocm:0
```

```text
dtype: auto -> f16 (model declares bf16); rocm:0 native: f16 (F16/F8_E4M3 tile inputs), block-int16 (Q8_0/Q4_K/Q5_K/Q6_K/Q5_0/Q5_1/Q4_0/Q4_1/IQ4_NL/MXFP4/NVFP4/Q2_K/Q3_K/IQ4_XS/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ1_S/IQ1_M/Q1_0/Q2_0 rows, and tiles on the 16-bit dot), f32 (F32 weights, BF16/F16/TQ1_0/TQ2_0/F8_E4M3 rows)
load: auto, 14.62 GiB read from 1 file buffered; construct 0.02 s, read 14.60 s, upload 0.71 s (14.61 GiB copied from the reads), waiting for reads 13.89 s
matrix-paths: {"dtype":"f16","devices":[["block-int16"]]}
bench: pp-synthetic512    511.18 +- 0.29 tok/s  (3 runs)
bench: pp-synthetic512 slices 1 (511.40 tok/s), 1 (511.29 tok/s), 1 (510.84 tok/s)
bench: tg128 @ d512     41.67 +- 0.01 tok/s  (3 runs)
bench: pp-synthetic, tg-forced and draft-phase run fixed ids, not a text: kernel views, not a model speed
bench: tg-forced128     41.68 +- 0.27 tok/s  (3 runs)
```

```sh
./llmx bench --model Qwen3-14B-Q8_0.gguf -p 512 -n 128 --device vulkan:0
```

```text
queue: vulkan:0 family 1 full one 1.000 mixed 1.000; family 1 matched one 0.993 mixed 0.999; family 0 full one 1.514 mixed untimed; family 0 matched one 1.051 mixed 0.770; chose family 0 matched, probe 71.7 ms
dtype: auto -> f16 (model declares bf16); vulkan:0 native: f16 (NVFP4 tile inputs, F8_E4M3), block-int16 (quantized rows and eligible tiles; TQ1_0/TQ2_0/IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ3_XXS/IQ2_S/IQ3_S/IQ4_NL/IQ4_XS rows on lookup-dot profiles), f32 (TQ1_0/TQ2_0/IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ3_XXS/IQ2_S/IQ3_S/IQ4_NL/IQ4_XS fallback, other products, routers)
load: auto, 14.62 GiB read from 1 file buffered; construct 0.04 s, read 4.13 s, upload 1.24 s (14.61 GiB copied from the reads), waiting for reads 3.01 s
bench: pp-synthetic512    490.18 +- 0.47 tok/s  (3 runs)
bench: pp-synthetic512 slices 1 (490.64 tok/s), 1 (489.70 tok/s), 1 (490.21 tok/s)
bench: tg128 @ d512     41.85 +- 1.23 tok/s  (3 runs)
matrix-paths: {"dtype":"f16","devices":[["block-int16"]]}
bench: pp-synthetic, tg-forced and draft-phase run fixed ids, not a text: kernel views, not a model speed
bench: tg-forced128     37.82 +- 0.09 tok/s  (3 runs)
```

Same machine and version as above.
`pp-synthetic512` reads a 512-token prompt, and `tg128 @ d512` writes 128 tokens after it, the speed a user sees in a reply.
On this card and model the two backends are within 4% of each other:

| Qwen3-14B Q8_0, one MI50 | Prompt, 512 tokens | Reply, 128 tokens |
|---|---|---|
| ROCm | 511.2 tok/s | 41.7 tok/s |
| Vulkan | 490.2 tok/s | 41.9 tok/s |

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
| `--dtype T` | `auto` | Trade exactness for speed, such as `int8` on an MI50 ([PRECISION](PRECISION.md)). |
| `--kv-tokens N` | the model's context | Leave GPU memory free: the conversation memory is backed at load. |
| `--kernels generic` | `default` | Check a result against the generic kernels, which every card runs; `default` takes a card's own kernel set where it has one, with the same bits. |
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
