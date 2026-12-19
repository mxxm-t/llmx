# Lookup-table storage and generic kernels on MI50s, 2026-12-14 and 2026-12-17

The runs behind the `--lookup-storage` and `--kernels` parts of [Tuning](../TUNING.md#lookup-tables---lookup-storage), with their commands and output as `bench` printed them.
Each figure is one load; the record has no host load figures for these runs.

## `--lookup-storage file` against `auto`

Two AMD Instinct MI50s (32 GB each) through ROCm, llmx 0.3.0+gf9effbcde, 2026-12-17.
Qwen4-35B-A3B Q8_0 at `--dtype int8` and tensor width 2 keeps its 20.27 GiB table in system memory under `auto`, and reads it from the file under `file`:

```sh
./llmx bench --model Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf --device rocm:0,rocm:1 --tensor-width 2 --dtype int8 -p 512 -n 128
./llmx bench --model Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf --device rocm:0,rocm:1 --tensor-width 2 --dtype int8 -p 512 -n 128 --lookup-storage file
```

```text
host: logits, tables and staging 20.29 GiB
load: auto, 34.76 GiB read from 2 files buffered; construct 0.32 s, read 50.79 s, upload 8.10 s (35.49 GiB copied from the reads), waiting for reads 44.62 s
load: 20.27 GiB of lookup tables read into host memory in 32.41 s
bench: pp-synthetic512   2626.97 +- 7.14 tok/s  (3 runs)
bench: tg128 @ d512    150.92 +- 1.69 tok/s  (3 runs)
bench: lookup storage: layer 1=host

host: logits, tables and staging 3.42 GiB
load: auto, 34.76 GiB read from 2 files buffered; construct 0.31 s, read 33.50 s, upload 1.77 s (35.49 GiB copied from the reads), waiting for reads 31.73 s
bench: pp-synthetic512   2629.48 +- 3.87 tok/s  (3 runs)
bench: tg128 @ d512    151.88 +- 0.20 tok/s  (3 runs)
bench: lookup storage: layer 1=file
```

The `host:` lines give 20.29 - 3.42 = 16.87 GiB less system memory under `file`, and the `load:` lines a read 50.79 - 33.50 = 17.29 s shorter.

## `--kernels generic`

One AMD Instinct MI50 (32 GB) through ROCm, llmx 0.3.0+g042e6c4a1824 in the 0.3.0 `rocm7` image, 2026-12-14, the build of the default run in [Tuning](../TUNING.md#measure-one-reply-llmx-bench):

```sh
./llmx bench --model Qwen3.5-9B-Q4_K_M.gguf --device rocm:0 -p 2048 -n 128 --kernels generic
```

```text
dtype: auto -> f16 (model declares bf16); rocm:0 native: f16 (F16/F8_E4M3 tile inputs), block-int16 (Q8_0/Q4_K/Q5_K/Q6_K/Q5_0/Q5_1/Q4_0/Q4_1/IQ4_NL/MXFP4/NVFP4/Q2_K/Q3_K/IQ4_XS/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ1_S/IQ1_M/Q1_0/Q2_0 rows, and tiles on the 16-bit dot), f32 (F32 weights, BF16/F16/TQ1_0/TQ2_0/F8_E4M3 rows)
load: auto, 5.23 GiB read from 1 file buffered; construct 0.01 s, read 2.60 s, upload 0.22 s (5.23 GiB copied from the reads), waiting for reads 2.38 s
matrix-paths: {"dtype":"f16","devices":[["block-int16"]],"kernels":[{"live":[],"took":{},"launches":{},"fallbacks":{}}]}
bench: pp-synthetic2048    954.12 +- 0.45 tok/s  (3 runs)
bench: pp-synthetic2048 slices 1 (954.63 tok/s), 1 (953.94 tok/s), 1 (953.79 tok/s)
bench: tg128 @ d2048     89.27 +- 0.17 tok/s  (3 runs)
bench: pp-synthetic, tg-forced and draft-phase run fixed ids, not a text: kernel views, not a model speed
bench: tg-forced128     90.95 +- 0.14 tok/s  (3 runs)
```
