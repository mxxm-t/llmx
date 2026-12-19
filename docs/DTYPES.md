# Precision

`--dtype` sets the precision of the inputs of a model's matrix products, which do most of its work.
The weights in the file are never changed, and every sum is F32.
The default, `auto`, suits almost every run; this page shows what each value does, what it costs or gains, and what `int8` gives up.

## See which precision ran

Every model command prints one `dtype:` line before it loads, as in the first run on the CPU ([First run](USAGE.md)):

```text
dtype: auto -> f16 (model declares bf16); cpu native: block-int16 (Q4/Q5/Q6/MXFP4 decode, wide K-quant and routed Q4/Q5/Q6 prompts), f16 (F8_E4M3), f32 (other products, routers)
```

It reads: `auto` was asked and `f16` runs; the model's file declares `bf16`; then, for each device, whether it runs that value `native`, `emulated` or as a `fallback` to a wider one, and the forms its products take.
`block-int16` holds the inputs as 16-bit integers in blocks of 32 with a scale each, the form `f16` takes for quantized weights.

## Choose another

`--dtype f32` runs every product on F32 inputs.
With the model from [First run](USAGE.md) in `$model`, on the CPU:

```sh
./llmx generate "$model" "The capital of France is" -n 16 --temp 0 --dtype f32
```

```text
dtype: f32 -> f32 (model declares bf16); cpu native: f32
pp: 5 tok, 38 ms, 130.03 tok/s
 Paris. The capital of France is also the capital of the Republic of France.
tg: 16 tok, 418 ms, 38.32 tok/s
```

A value a device does not have runs the next wider one, and the line says so with a warning.
The CPU has no 8-bit form:

```sh
./llmx generate "$model" "The capital of France is" -n 16 --temp 0 --dtype int8
```

```text
dtype: int8 -> f16 (model declares bf16); cpu fallback to f16: block-int16 (Q4/Q5/Q6/MXFP4 decode, wide K-quant and routed Q4/Q5/Q6 prompts), f16 (F8_E4M3), f32 (other products, routers) (warning: emulated or wider fallback)
pp: 5 tok, 35 ms, 144.27 tok/s
 Paris. The capital of France is also the capital of the Republic of France.
tg: 16 tok, 405 ms, 39.54 tok/s
```

Run on 2026-12-14 on Windows with a Ryzen 7 5800X, llmx 0.3.0 (`bd8fc268e`), with Qwen3-0.6B Q8_0.

On an MI50 through ROCm, `int8` runs as asked:

```sh
./llmx generate Qwen3-14B-Q8_0.gguf "The capital of France is" -n 64 --temp 0 --device rocm:0 --dtype int8
```

```text
dtype: int8 -> int8 (model declares bf16); rocm:0 native: f16 (F16/F8_E4M3 tile inputs), block-int8 (Q8_0/Q4_K/Q5_K/Q6_K/Q5_0/Q5_1/Q4_0/Q4_1/IQ4_NL/MXFP4/NVFP4/Q2_K/Q3_K/IQ4_XS/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ1_S/IQ1_M/Q1_0/Q2_0 rows, and tiles on the 8-bit dot), f32 (F32 weights, BF16/F16/TQ1_0/TQ2_0/F8_E4M3 rows)
pp: 5 tok, 29 ms, 173.51 tok/s
 Paris. What is the capital of the United States of America? The capital of the United States of America is Washington, D.C. It is a federal district and the seat of the U.S. government, home to important landmarks like the White House, the Capitol, and the Supreme Court. While it's not part
tg: 64 tok, 1259 ms, 50.82 tok/s
```

`bf16` on the same card runs `f32`, the next wider form ROCm has:

```sh
./llmx generate Qwen3-14B-Q8_0.gguf "The capital of France is" -n 16 --temp 0 --device rocm:0 --dtype bf16
```

```text
dtype: bf16 -> f32 (model declares bf16); rocm:0 fallback to f32: f32 (warning: emulated or wider fallback)
pp: 5 tok, 207 ms, 24.20 tok/s
 Paris. What is the capital of the United States of America? The capital of
tg: 16 tok, 2143 ms, 7.47 tok/s
```

Through Vulkan, the card emulates `bf16` exactly, rounding the inputs to BF16 and widening them to F32 in the kernel:

```sh
./llmx generate Qwen3-14B-Q8_0.gguf "The capital of France is" -n 16 --temp 0 --device vulkan:0 --dtype bf16
```

```text
dtype: bf16 -> bf16 (model declares bf16); vulkan:0 emulated: bf16 (matrix inputs), f32 (routers) (warning: emulated or wider fallback)
pp: 5 tok, 719 ms, 6.96 tok/s
 Paris. What is the capital of the United States of America? The capital of
tg: 16 tok, 4201 ms, 3.81 tok/s
```

Both run slower than the default, and `bf16` gains nothing over `f16` on these cards.

Run on 2026-12-14 on Linux with one AMD Instinct MI50 (32 GB), llmx `0.3.0+g042e6c4a1824`, in the 0.3.0 `rocm7` and `vulkan` images.

## How fast

`int8` is a speed option for cards with a fast 8-bit integer dot product, such as the MI50.
`llmx bench` on Qwen3-14B Q8_0, a 512-token prompt and a 128-token reply on one MI50:

```sh
./llmx bench --model Qwen3-14B-Q8_0.gguf -p 512 -n 128 --device rocm:0 --dtype int8
```

| Qwen3-14B Q8_0, one MI50 | Prompt, 512 tokens | Reply, 128 tokens |
|---|---|---|
| ROCm, `f16` (the default) | 511.3 tok/s | 41.5 +- 0.0 tok/s |
| ROCm, `int8` | 797.5 tok/s | 48.9 +- 0.0 tok/s |
| Vulkan, `f16` (the default) | 486.1 tok/s | 42.9 +- 0.0 tok/s |
| Vulkan, `int8` | 774.0 tok/s | 43.8 +- 0.0 tok/s |

Here `int8` read the prompt about 1.6 times as fast as `f16` through ROCm and replied 18 percent faster.
Each row is the median of three runs of its command on the same machine and version as above, taken with `llmx 0.3.0+g042e6c4a1824`, one MI50 at a time.
The host ran other jobs, logged every 5 seconds over the twelve runs: a load average of 18 to 31 on its 16 threads, 3 to 11 threads busy, and processes other than llmx using 0.7 to 1.8 threads on average and at most 3.1, so take the rows as a rough order.
Measured speeds for more models are in the [0.3.0 benchmark record](benchmarks/release-0.3.0.md).

## What each value does

| `--dtype` | CPU | Vulkan | ROCm | CUDA (in development) |
|---|---|---|---|---|
| `auto` (default) | `f16` | `f16` | `f16` | `f16` |
| `f32`, `f16` | Supported | Supported | Supported | Supported |
| `bf16` | Supported | Supported on most devices | Runs `f32` | Emulated: BF16 files' prompts on BF16 tensor cores from sm_80, the rest `f32` |
| `int8` | Runs `f16` | Supported on devices that prefer the integer dot product, such as the MI50 | Supported | Supported |

`--dtype` does not touch the rest of the pass: attention, norms, the routers of mixture-of-experts models and the recurrent state compute in F32 under every value.
The KV cache stores `f16` by default, or `f32` with `--cache-type-k f32 --cache-type-v f32`, and reads back exactly what it stored.

## What `int8` gives up

`auto` never chooses `int8`: it is below the default precision, and it gives up some agreement with the reference for its speed.
On the checks llmx is held to, measured on an MI50:

- Rankings near a tie can turn: Qwen3-0.6B Q4_0 keeps 3 of the reference's top five tokens after "The capital of France is", where the check asks for 4 and `f16` passes.
- A mixture-of-experts model picks other experts more often: in 9 to 17 percent of its token-layer routings against 1 to 1.5 percent under `f16`, and its top token then differs from `f16`'s at 6 to 8 of 512 positions.
- After 16384 tokens of context, Qwen3.5-9B Q4_K_M chose another token than the reference at 4 or 5 of 512 positions of raw text, where `f16` chose the reference's token at every one.

Every perplexity check of those files passes under `int8`.

## Reordered sums

`--numerics relaxed` lets some prompt kernels add their sums in another order, which can be faster but no longer gives the same bits as `exact`, the default.
It is an opt-in with its own error budget against the reference; today it reaches reordered prompt tiles and, on an R9700 through Vulkan, routed Q4_K and all Q6_K prompts on the matrix unit.

## Options

| Option | Default | What it does |
|---|---|---|
| `--dtype T` | `auto` | Inputs of the matrix products: `auto`, `f16`, `bf16`, `f32` or `int8`. |
| `--numerics WHICH` | `exact` | `exact` keeps the reference order of sums bit for bit; `relaxed` allows the reordered prompt kernels above. |
| `--cache-type-k T`, `--cache-type-v T` | `f16` | Key and value cache: `f16` or `f32`; `native` where the model declares a format. |

`serve` takes the same options; [CLI](CLI.md#precision) has the full table of what each value covers.

## Common problems

| What you see | What it means | What to do |
|---|---|---|
| `error: --dtype: expected auto, f16, bf16, f32 or int8`, with the help page | The value is misspelt; the command exits with status 2. | Give one of the five values. |
| `(warning: emulated or wider fallback)` after the `dtype:` line | A device lacks the value and runs the next wider form, or an exact emulation. | Nothing, if the result is what you want; the run is correct, at the wider form's speed. |

The first message is from `llmx generate Qwen3-0.6B-Q8_0.gguf Hi -n 4 --dtype fp16`, run on 2026-12-19 on Windows with a Ryzen 7 5800X, llmx 0.3.0+g020d2ccf2e1b; it exits with status 2.

How the precision rules were set and how each path is held to them is in the design record [PRECISION](PRECISION.md).

Next: [Serving](SERVING.md), to run the model as an API for apps and users.
