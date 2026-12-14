# Several GPUs

A model too large for one card runs over several: list the cards in `--device`, and llmx shares the model out by what each card has free.
It can share a model two ways: a layer split, where each card runs some of the layers, and a tensor group, where every card runs a share of every layer.
This page shows both on two cards, how fast each was, which to take, and what to do when a split is refused.
For one card, see [GPUs](GPUS.md); for a mixture-of-experts model that is too large even for all your cards, see [MoE offload](EXPERT-OFFLOAD.md).

## Two ways to split

| | Layer split | Tensor group |
|---|---|---|
| Flags | `--device A,B,...` | `--device A,B,...` and `--tensor-width N` |
| What each card runs | Its own layers, one card after the other | A share of every layer, all cards at once |
| Cards | Any mix: Vulkan, ROCm and the CPU in one list | Cards of one backend: Vulkan on Linux and Windows, ROCm on Linux |
| Good for | A model larger than one card, and many users at once | The fastest reply for one or a few users |
| Cost | A request's reply runs at about one card's speed | The cards sum their shares twice a layer |

The two combine: `--device rocm:0,rocm:1,rocm:2,rocm:3 --tensor-width 2` makes two groups of two cards, and the groups split the layers between them.

## A model too large for one card

Qwen3.5-35B-A3B UD-Q8_K_XL is a 36 GiB file, larger than one 32 GB MI50:

```sh
./llmx generate Qwen3.5-35B-A3B-UD-Q8_K_XL.gguf "The capital of France is" -n 32 --temp 0 --device rocm:0
```

```text
error: placement: the model does not fit the devices' free memory even without its KV, which stayed level for five seconds (split: the model does not fit: no placement of its 40 layers fits the devices' free memory and the host's (a smaller cache budget or more devices leave more room))
```

Listed with a second card, it runs as a layer split:

```sh
./llmx generate Qwen3.5-35B-A3B-UD-Q8_K_XL.gguf "The capital of France is" -n 32 --temp 0 --device rocm:0,rocm:1 --verbose
```

```text
Reading model metadata...
Loading tensor data: 100%
Preparing model...
dtype: auto -> f16 (model declares bf16); rocm:0 native: f16 (F16/F8_E4M3 tile inputs), block-int16 (Q8_0/Q4_K/Q5_K/Q6_K/Q5_0/Q5_1/Q4_0/Q4_1/IQ4_NL/MXFP4/NVFP4/Q2_K/Q3_K/IQ4_XS/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ1_S/IQ1_M/Q1_0/Q2_0 rows, and tiles on the 16-bit dot), f32 (F32 weights, BF16/F16/TQ1_0/TQ2_0/F8_E4M3 rows); rocm:1 native: f16 (F16/F8_E4M3 tile inputs), block-int16 (Q8_0/Q4_K/Q5_K/Q6_K/Q5_0/Q5_1/Q4_0/Q4_1/IQ4_NL/MXFP4/NVFP4/Q2_K/Q3_K/IQ4_XS/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ1_S/IQ1_M/Q1_0/Q2_0 rows, and tiles on the 16-bit dot), f32 (F32 weights, BF16/F16/TQ1_0/TQ2_0/F8_E4M3 rows)
rocm:0: layers 0-3,8-11,16-19,24-27,32-35, weight memory 18.24 GiB estimated, cache 0.06 GiB, activations and scratch 1.27 GiB, 31.77 GiB free
rocm:1: layers 4-7,12-15,20-23,28-31,36-39, weight memory 17.80 GiB estimated, cache 0.06 GiB, activations and scratch 1.27 GiB, 31.77 GiB free
host: logits, tables and staging 0.31 GiB
load: auto, 36.03 GiB read from 1 file direct; construct 0.10 s, read 7.09 s, upload 2.82 s (36.03 GiB copied from the reads), waiting for reads 7.30 s
threads: prefill 0
Processing 5 prompt tokens...
prefill: 1 slices
threads: decode 0
Generating...
prompt tokens: 5
pp: 5 tok, 53 ms, 95.11 tok/s
 Paris.
The capital of France is Paris.
The capital of France is Paris.
The capital of France is Paris.
The capital of France is
tg: 32 tok, 358 ms, 89.43 tok/s
kv: allocated 1310720 bytes, peak 1310720 bytes, used 737280 bytes, recurrent state 65863680 bytes f32
ahead: 0 passes recorded ahead, 0 abandoned
ids: 11751,13,198,760,6511,314,9338,369,11751,13,198,760,6511,314,9338,369,11751,13,198,760,6511,314,9338,369,11751,13,198,760,6511,314,9338,369
matrix-paths: {"dtype":"f16","devices":[["f32","block-int16"],["f32","block-int16"]]}
```

Run on 2026-12-14 on Linux with two AMD Instinct MI50 (32 GB) cards, llmx 0.3.0 (`f9effbcde`), in the 0.3.0 `rocm7` image.
The `rocm:0:` and `rocm:1:` lines are the placement: the layers each card runs, the memory its weights, conversation memory (`cache`) and working buffers take, and what it had free.
Both cards hold about half the weights.
For one request on ROCm, each card takes its layers in runs of four, in turn, so the slices of a long prompt keep both cards busy at once; a server, and every Vulkan split, gives each card one run of layers.
The output is the same either way.
`matrix-paths` goes to the error stream, so in a terminal it can land inside the reply's text, as here.

## A tensor group

`--tensor-width 2` makes the two cards one group that runs every layer together:

```sh
./llmx generate Qwen3.5-35B-A3B-UD-Q8_K_XL.gguf "The capital of France is" -n 32 --temp 0 --device rocm:0,rocm:1 --tensor-width 2 --verbose
```

```text
tensor group rocm:0+rocm:1 under pci0000:c0
Reading model metadata...
rocm: tensor groups 0+1 take devices 0+1, 6.157 ms of sums of 16777216 floats in all against 6.157 as listed; 1 groups timed in 766 ms
rocm: tensor group of devices 0, 1 sums by peer writes or host writes
rocm: tensor group of devices 0, 1 timed its sums in place, ms by transport one-shot, chain, wrap, shares, draws under peer writes, and pulls under host writes: 16777216 floats peer writes 8.702 8.046 7.778 6.147, host writes 21.830 19.696 23.251 8.119: peer writes draws of 24 blocks, 6.111, from 8648522 floats; 8388608 floats peer writes 4.195 4.026 4.055 3.080, host writes 10.965 10.491 12.613 4.845: peer writes draws; 4194304 floats peer writes 2.072 2.076 1.995 1.552, host writes 5.041 5.744 6.570 2.050: peer writes draws; 2097152 floats peer writes 1.049 1.040 1.016 0.797, host writes 2.743 2.556 3.266 1.017: peer writes draws; 1048576 floats peer writes 0.525 0.542 0.504 0.409, host writes 1.350 1.252 1.642 0.952: peer writes draws; 524288 floats peer writes 0.271 0.284 0.263 0.224, host writes 0.640 0.558 0.757 0.414: peer writes draws; 262144 floats peer writes 0.139 0.149 0.138 0.126, host writes 0.337 0.290 0.397 0.169: peer writes draws, from 170467 floats; 131072 floats peer writes 0.073 0.083 0.072 0.076, host writes 0.194 0.139 0.238 0.088: peer writes shares of 45 blocks, 0.070, from 94339 floats; 65536 floats peer writes 0.038 0.063 0.039 0.052, host writes 0.129 0.104 0.118 0.052: peer writes one-shot, from 43360 floats; 32768 floats peer writes 0.024 0.062 0.025 0.040, host writes 0.061 0.084 0.045 0.056: peer writes one-shot of 24 blocks, 0.023, from 27774 floats; 16384 floats peer writes 0.016 0.066 0.018 0.039, host writes 0.031 0.083 0.027 0.052: peer writes one-shot; 8192 floats peer writes 0.013 0.045 0.019 0.029, host writes 0.021 0.056 0.019 0.061: peer writes one-shot; 4096 floats peer writes 0.011 0.029 0.016 0.025, host writes 0.013 0.038 0.019 0.048: peer writes one-shot
Loading tensor data: 100%
Preparing model...
dtype: auto -> f16 (model declares bf16); rocm:0 native: f16 (F16/F8_E4M3 tile inputs), block-int16 (Q8_0/Q4_K/Q5_K/Q6_K/Q5_0/Q5_1/Q4_0/Q4_1/IQ4_NL/MXFP4/NVFP4/Q2_K/Q3_K/IQ4_XS/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ1_S/IQ1_M/Q1_0/Q2_0 rows, and tiles on the 16-bit dot), f32 (F32 weights, BF16/F16/TQ1_0/TQ2_0/F8_E4M3 rows); rocm:1 native: f16 (F16/F8_E4M3 tile inputs), block-int16 (Q8_0/Q4_K/Q5_K/Q6_K/Q5_0/Q5_1/Q4_0/Q4_1/IQ4_NL/MXFP4/NVFP4/Q2_K/Q3_K/IQ4_XS/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ1_S/IQ1_M/Q1_0/Q2_0 rows, and tiles on the 16-bit dot), f32 (F32 weights, BF16/F16/TQ1_0/TQ2_0/F8_E4M3 rows)
rocm:0+rocm:1: layers 0-39, per member: weight memory 18.54 GiB estimated, cache 0.06 GiB, activations and scratch 4.06 GiB, 31.43 GiB free
host: logits, tables and staging 0.00 GiB
load: auto, 36.03 GiB read from 1 file direct; construct 6.05 s, read 5.43 s, upload 3.02 s (36.59 GiB copied from the reads), waiting for reads 3.85 s
threads: prefill 0
Processing 5 prompt tokens...
prompt tokens: 5
pp: 5 tok, 34 ms, 146.58 tok/s
 Parisprefill: 1 slices
threads: decode 0
Generating...
.
The capital of France is Paris.
The capital of France is Paris.
The capital of France is Paris.
The capital of Francematrix-paths: {"dtype":"f16","devices":[["f32","block-int16"],["f32","block-int16"]]}
 is
tg: 32 tok, 266 ms, 120.13 tok/s
kv: allocated 1310720 bytes, peak 1310720 bytes, used 737280 bytes, recurrent state 65863680 bytes f32
ahead: 0 passes recorded ahead, 0 abandoned
ids: 11751,13,198,760,6511,314,9338,369,11751,13,198,760,6511,314,9338,369,11751,13,198,760,6511,314,9338,369,11751,13,198,760,6511,314,9338,369
```

Same machine and version as above.
The first line names the group and the PCI root its cards sit under.
A ROCm group times its sums at the start, to choose which cards form each group and how they send their sums to each other; the `rocm:` lines report that timing, and without `--verbose` only the line saying how the group sums is printed.
The placement has one line for the group, with each card's share: here every card holds 18.54 GiB, half of each layer.
The reply came at 120.1 tokens a second against the layer split's 89.4.

A group adds up the cards' partial results in a fixed order, so it gives the same output on every run and however requests are batched together, but not always the bits one card or another width gives.

## Which is faster

`llmx bench` on the same model and cards, through each backend:

```sh
./llmx bench --model Qwen3.5-35B-A3B-UD-Q8_K_XL.gguf -p 512 -n 128 --device rocm:0,rocm:1
```

```text
dtype: auto -> f16 (model declares bf16); rocm:0 native: f16 (F16/F8_E4M3 tile inputs), block-int16 (Q8_0/Q4_K/Q5_K/Q6_K/Q5_0/Q5_1/Q4_0/Q4_1/IQ4_NL/MXFP4/NVFP4/Q2_K/Q3_K/IQ4_XS/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ1_S/IQ1_M/Q1_0/Q2_0 rows, and tiles on the 16-bit dot), f32 (F32 weights, BF16/F16/TQ1_0/TQ2_0/F8_E4M3 rows); rocm:1 native: f16 (F16/F8_E4M3 tile inputs), block-int16 (Q8_0/Q4_K/Q5_K/Q6_K/Q5_0/Q5_1/Q4_0/Q4_1/IQ4_NL/MXFP4/NVFP4/Q2_K/Q3_K/IQ4_XS/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ1_S/IQ1_M/Q1_0/Q2_0 rows, and tiles on the 16-bit dot), f32 (F32 weights, BF16/F16/TQ1_0/TQ2_0/F8_E4M3 rows)
rocm:0: layers 0-3,8-11,16-19,24-27,32-35, weight memory 18.24 GiB estimated, cache 0.06 GiB, activations and scratch 1.39 GiB, 31.77 GiB free
rocm:1: layers 4-7,12-15,20-23,28-31,36-39, weight memory 17.80 GiB estimated, cache 0.06 GiB, activations and scratch 1.39 GiB, 31.77 GiB free
host: logits, tables and staging 0.31 GiB
load: auto, 36.03 GiB read from 1 file direct; construct 0.10 s, read 4.65 s, upload 2.55 s (36.03 GiB copied from the reads), waiting for reads 3.24 s
bench: pp-synthetic512   1241.92 +- 3.62 tok/s  (3 runs)
bench: pp-synthetic512 slices 2 (1245.87 tok/s), 2 (1238.76 tok/s), 2 (1241.14 tok/s)
bench: tg128 @ d512     87.97 +- 0.49 tok/s  (3 runs)
matrix-paths: {"dtype":"f16","devices":[["f32","block-int16"],["f32","block-int16"]]}
bench: pp-synthetic, tg-forced and draft-phase run fixed ids, not a text: kernel views, not a model speed
bench: tg-forced128     90.17 +- 1.01 tok/s  (3 runs)
```

```sh
./llmx bench --model Qwen3.5-35B-A3B-UD-Q8_K_XL.gguf -p 512 -n 128 --device rocm:0,rocm:1 --tensor-width 2
```

```text
tensor group rocm:0+rocm:1 under pci0000:c0
rocm: tensor group of devices 0, 1 sums by peer writes or host writes
dtype: auto -> f16 (model declares bf16); rocm:0 native: f16 (F16/F8_E4M3 tile inputs), block-int16 (Q8_0/Q4_K/Q5_K/Q6_K/Q5_0/Q5_1/Q4_0/Q4_1/IQ4_NL/MXFP4/NVFP4/Q2_K/Q3_K/IQ4_XS/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ1_S/IQ1_M/Q1_0/Q2_0 rows, and tiles on the 16-bit dot), f32 (F32 weights, BF16/F16/TQ1_0/TQ2_0/F8_E4M3 rows); rocm:1 native: f16 (F16/F8_E4M3 tile inputs), block-int16 (Q8_0/Q4_K/Q5_K/Q6_K/Q5_0/Q5_1/Q4_0/Q4_1/IQ4_NL/MXFP4/NVFP4/Q2_K/Q3_K/IQ4_XS/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ1_S/IQ1_M/Q1_0/Q2_0 rows, and tiles on the 16-bit dot), f32 (F32 weights, BF16/F16/TQ1_0/TQ2_0/F8_E4M3 rows)
rocm:0+rocm:1: layers 0-39, per member: weight memory 18.54 GiB estimated, cache 0.06 GiB, activations and scratch 4.32 GiB, 31.42 GiB free
host: logits, tables and staging 0.00 GiB
load: auto, 36.03 GiB read from 1 file direct; construct 6.03 s, read 4.06 s, upload 2.59 s (36.59 GiB copied from the reads), waiting for reads 1.74 s
bench: pp-synthetic512   1209.75 +- 0.37 tok/s  (3 runs)
bench: pp-synthetic512 slices 1 (1209.44 tok/s), 1 (1209.64 tok/s), 1 (1210.16 tok/s)
bench: tg128 @ d512    131.54 +- 0.03 tok/s  (3 runs)
matrix-paths: {"dtype":"f16","devices":[["f32","block-int16"],["f32","block-int16"]]}
bench: pp-synthetic, tg-forced and draft-phase run fixed ids, not a text: kernel views, not a model speed
bench: tg-forced128    133.26 +- 0.04 tok/s  (3 runs)
```

The Vulkan runs (`--device vulkan:0,vulkan:1`, the same commands otherwise) gave:

| Qwen3.5-35B-A3B UD-Q8_K_XL, two MI50 | Prompt, 512 tokens | Reply, 128 tokens |
|---|---|---|
| ROCm, layer split | 1241.9 tok/s | 88.0 +- 0.5 tok/s |
| ROCm, tensor group of 2 | 1209.8 tok/s | 131.5 +- 0.0 tok/s |
| Vulkan, layer split | 996.6 tok/s | 83.0 +- 2.8 tok/s |
| Vulkan, tensor group of 2 | 1362.2 tok/s | 41.7 +- 1.0 tok/s |

Same machine and version as above, in the 0.3.0 `rocm7` and `vulkan` images.
The machine was running other jobs on its CPU and other cards at the time, with a load average of 28 to 43 on its 16 threads; take the figures as a rough order, not a measurement to quote.
On ROCm the group wrote the reply faster and read the prompt about as fast as the layer split; on Vulkan it read the prompt faster and wrote the reply slower.
Over more cards the difference grows: on four MI50s with ROCm, Qwen3.8-Flash-Next UD-Q4_K_XL replied at 84.0 tokens a second as one group of four against 58.3 as a layer split, and read a 2,049-token prompt at 2208.3 against 2307.9 ([0.3.0 benchmark record](benchmarks/release-0.3.0.md)).
Your cards, links and model decide it, so run `llmx bench` both ways.

A layer split gains its speed from many users: while one card runs a request's layers, the other runs another request's, and `llmx serve` keeps a batch in flight on every card ([Serving](SERVING.md)).
For one request at a time, a card waits while the other works, and an AMD card at its automatic clock level slows down in those gaps.
llmx does not change a machine's power settings; on Linux, `rocm-smi -d 2 3 --setperflevel high` holds cards 2 and 3 at full clock, and `--setperflevel auto` returns them.

## The CPU in a split

The CPU can take part of a layer split, holding its layers in system memory.
`--layer-shares` sets each device's share of the layers in place of the fit, here three quarters on the card:

```sh
./llmx generate Qwen3-14B-Q8_0.gguf "The capital of France is" -n 32 --temp 0 --device rocm:0,cpu --layer-shares 3,1 --verbose
```

```text
Reading model metadata...
Loading tensor data: 100%
Preparing model...
dtype: auto -> f16 (model declares bf16); rocm:0 native: f16 (F16/F8_E4M3 tile inputs), block-int16 (Q8_0/Q4_K/Q5_K/Q6_K/Q5_0/Q5_1/Q4_0/Q4_1/IQ4_NL/MXFP4/NVFP4/Q2_K/Q3_K/IQ4_XS/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ1_S/IQ1_M/Q1_0/Q2_0 rows, and tiles on the 16-bit dot), f32 (F32 weights, BF16/F16/TQ1_0/TQ2_0/F8_E4M3 rows); cpu native: block-int16 (Q4/Q5/Q6/MXFP4 decode, wide K-quant and routed Q4/Q5/Q6 prompts), f16 (F8_E4M3), f32 (other products, routers)
rocm:0: layers 0-29, weight memory 10.85 GiB estimated, cache 0.01 GiB, activations and scratch 0.53 GiB, 31.77 GiB free
cpu: layers 30-39, weight memory 0.00 GiB estimated, cache 0.00 GiB, activations and scratch 1.34 GiB, 23.50 GiB free
host: logits, tables and staging 0.02 GiB
load: auto, 10.58 GiB read from 1 file buffered; construct 0.03 s, read 9.80 s, upload 0.81 s (10.58 GiB copied from the reads), waiting for reads 8.99 s
threads: prefill 16
Processing 5 prompt tokens...
prefill: 1 slices
threads: decode 16
Generating...
prompt tokens: 5
pp: 5 tok, 1249 ms, 4.00 tok/s
 Paris. What is the capital of the United States of America? The capital of the United States of America is Washington, D.C. It is a federal district
tg: 32 tok, 11076 ms, 2.89 tok/s
kv: allocated 20971520 bytes, peak 20971520 bytes, used 5898240 bytes
ahead: 0 passes recorded ahead, 0 abandoned
ids: 12095,13,3555,374,279,6722,315,279,3639,4180,315,5159,30,576,6722,315,279,3639,4180,315,5159,374,6515,11,422,727,13,1084,374,264,6775,9290
matrix-paths: {"dtype":"f16","devices":[["block-int16"],["f32"]]}
```

Same machine and version as above, with one MI50 and the host's AMD EPYC 7262 (8 cores, 16 threads).
The CPU reads its layers from the model file in place, so its weight memory counts as 0.
Its layers run at the CPU's speed: the reply came at 2.9 tokens a second here, against 44.2 on the card alone ([GPUs](GPUS.md)), with the host running other jobs too.
So a split with the CPU is for a model that would not fit otherwise, and without `--layer-shares` the fit gives the CPU only the layers the cards cannot hold.
A mixture-of-experts model can instead keep only its experts on the CPU ([MoE offload](EXPERT-OFFLOAD.md)).

## Options

| Flag | Default | Use it when |
|---|---|---|
| `--device A,B,...` | `cpu` | Split a model over several devices, in the order listed; each device is listed once. |
| `--tensor-width N` | `1` | Make groups of `N` cards that run every layer together, at most 16; the list must be whole groups. |
| `--layer-shares A,B,...` | the fit | Set each device's share of the layers, one whole number a device or a group, such as `3,1`; the fit still checks it. |
| `--verbose` | off | See the placement: each device's layers and memory. |

`serve`, `bench`, `chat`, `logits` and `perplexity` take the same flags as `generate`.
Every flag is in [CLI](CLI.md) (Several devices).

## Common problems

| What you see | What it means | What to do |
|---|---|---|
| `error: placement: the model does not fit the devices' free memory even without its KV, ...` | The weights are larger than the listed devices' free memory. | Add a card, add `cpu` to the list, or take a smaller file ([Models](MODELS.md)). |
| `error: --tensor-width 2 needs a device list of whole groups: 1 devices listed` | A group needs `N` devices. | List `N` devices for each group. |
| `error: split: 3 layer shares for 2 devices` | `--layer-shares` takes one number per device, or per group with `--tensor-width`. | Give as many shares as devices or groups. |
| `error: --cpu-moe: not with a tensor split` | Experts on the CPU do not run beside a tensor group. | Use a layer split, `--device rocm:0,rocm:1 --cpu-moe` ([MoE offload](EXPERT-OFFLOAD.md)). |
| One request replies no faster on two cards than on one | A layer split runs one card at a time for a single request. | Use a tensor group, or hold the clocks high (Which is faster, above). |

The messages are from the runs above.

Next: [MoE offload](EXPERT-OFFLOAD.md), a mixture-of-experts model larger than your cards.
How the splits are built is in the design records [MULTI-DEVICE](MULTI-DEVICE.md) and [TENSOR-SPLIT](TENSOR-SPLIT.md).
