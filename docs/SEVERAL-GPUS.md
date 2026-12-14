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
load: auto, 36.03 GiB read from 1 file direct; construct 0.11 s, read 10.43 s, upload 3.05 s (36.03 GiB copied from the reads), waiting for reads 13.32 s
threads: prefill 0
Processing 5 prompt tokens...
prefill: 1 slices
threads: decode 0
Generating...
prompt tokens: 5
pp: 5 tok, 50 ms, 100.58 tok/s
 Paris.
The capital of France is Paris.
The capital of France is Paris.
The capital of France is Paris.
The capital of France ismatrix-paths: {"dtype":"f16","devices":[["f32","block-int16"],["f32","block-int16"]],"kernels":[{"live":["rows_place:0","rows_place:1","rows_place:2","rows_place:3","rows_place:4","rows_staged:0","rows_staged:1","rows_staged:2","rows_staged:3","rows_staged:4","prompt_tile:0","prompt_tile:1","prompt_tile:2","prompt_tile:3","prompt_tile:4","prompt_tile:5","repack:0","repack:1","moe_route:0","moe_route:1","moe_up:0","moe_down:0","moe_down:1","moe_down:2","moe_grouped:0","attention_tile:0","attention_tile:1","attention_tile:2","hyper_mix:0","hyper_mix:1","hyper_mix:2","hyper_join:0","select_kv:0","select_kv:1","index_scores:0","index_scores:1","dense_columns:0","dense_group:0","dense_group:1","dense_group:2","dense_group:3","routed_rows:0","routed_rows:1","routed_rows:2","routed_rows:3","routed_rows:4","routed_rows:5","routed_rows:6","routed_rows:7","kv_scores:0","sparse_rows:0","sparse_rows:1","sparse_rows:2","sparse_rows:3","sparse_rows:4","sparse_values:0","sparse_values:1","sparse_values:2","sparse_values:3","sparse_vec:0","sparse_vec:1","sparse_vec:2","sparse_vec:3","sparse_vec:4","rows_half:0","rows_half:2","rows_steps:1","rows_steps:2","rows_steps:5","rows_columns:0","rows_columns:1","rows_columns:2","rows_columns:3","exact_columns:0","exact_columns:1","exact_columns:2","conv_rows:0","routed_glu:0","routed_glu:1","route_step:0","route_step:1","expert_slots:0"],"took":{"dense_group:0":1240,"rows_staged:0":40,"rows_staged:3":155},"launches":{"dense_group:0 llmx_matmul_group_bf16":1240,"rows_staged:0 llmx_matmul_rows_staged_f32":40,"rows_staged:3 llmx_matmul_rows_staged_bf16":155},"fallbacks":{}},{"live":["rows_place:0","rows_place:1","rows_place:2","rows_place:3","rows_place:4","rows_staged:0","rows_staged:1","rows_staged:2","rows_staged:3","rows_staged:4","prompt_tile:0","prompt_tile:1","prompt_tile:2","prompt_tile:3","prompt_tile:4","prompt_tile:5","repack:0","repack:1","moe_route:0","moe_route:1","moe_up:0","moe_down:0","moe_down:1","moe_down:2","moe_grouped:0","attention_tile:0","attention_tile:1","attention_tile:2","hyper_mix:0","hyper_mix:1","hyper_mix:2","hyper_join:0","select_kv:0","select_kv:1","index_scores:0","index_scores:1","dense_columns:0","dense_group:0","dense_group:1","dense_group:2","dense_group:3","routed_rows:0","routed_rows:1","routed_rows:2","routed_rows:3","routed_rows:4","routed_rows:5","routed_rows:6","routed_rows:7","kv_scores:0","sparse_rows:0","sparse_rows:1","sparse_rows:2","sparse_rows:3","sparse_rows:4","sparse_values:0","sparse_values:1","sparse_values:2","sparse_values:3","sparse_vec:0","sparse_vec:1","sparse_vec:2","sparse_vec:3","sparse_vec:4","rows_half:0","rows_half:2","rows_steps:1","rows_steps:2","rows_steps:5","rows_columns:0","rows_columns:1","rows_columns:2","rows_columns:3","exact_columns:0","exact_columns:1","exact_columns:2","conv_rows:0","routed_glu:0","routed_glu:1","route_step:0","route_step:1","expert_slots:0"],"took":{"dense_group:0":1240,"rows_staged:0":40,"rows_staged:3":155},"launches":{"dense_group:0 llmx_matmul_group_bf16":1240,"rows_staged:0 llmx_matmul_rows_staged_f32":40,"rows_staged:3 llmx_matmul_rows_staged_bf16":155},"fallbacks":{}}]}

tg: 32 tok, 365 ms, 87.72 tok/s
kv: allocated 1310720 bytes, peak 1310720 bytes, used 737280 bytes, recurrent state 65863680 bytes f32
ahead: 0 passes recorded ahead, 0 abandoned
ids: 11751,13,198,760,6511,314,9338,369,11751,13,198,760,6511,314,9338,369,11751,13,198,760,6511,314,9338,369,11751,13,198,760,6511,314,9338,369
```

Run on 2026-12-14 on Linux with two AMD Instinct MI50 (32 GB) cards, llmx `0.3.0+g042e6c4a1824`, in the 0.3.0 `rocm7` image.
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
tensor group rocm:0+rocm:1 under pci0000:80
Reading model metadata...
rocm: tensor groups 0+1 take devices 0+1, 6.096 ms of sums of 16777216 floats in all against 6.096 as listed; 1 groups timed in 765 ms
rocm: tensor group of devices 0, 1 sums by peer writes or host writes
rocm: tensor group of devices 0, 1 timed its sums in place, ms by transport one-shot, chain, wrap, shares, draws under peer writes, and pulls under host writes: 16777216 floats peer writes 8.715 8.267 7.914 6.115, host writes 25.835 23.732 28.312 7.838: peer writes draws of 24 blocks, 6.048, from 10059603 floats; 8388608 floats peer writes 4.164 4.064 4.066 3.053, host writes 11.701 11.185 14.346 4.545: peer writes draws; 4194304 floats peer writes 2.090 2.108 1.977 1.538, host writes 5.855 5.572 7.129 1.984: peer writes draws; 2097152 floats peer writes 1.041 1.062 0.969 0.793, host writes 2.922 2.793 3.532 1.038: peer writes draws; 1048576 floats peer writes 0.521 0.516 0.509 0.405, host writes 1.531 1.375 1.783 0.584: peer writes draws; 524288 floats peer writes 0.272 0.278 0.262 0.221, host writes 0.767 0.715 0.894 0.397: peer writes draws, from 279758 floats; 262144 floats peer writes 0.139 0.148 0.133 0.123, host writes 0.406 0.384 0.465 0.140: peer writes draws of 16 blocks, 0.121; 131072 floats peer writes 0.072 0.081 0.070 0.075, host writes 0.235 0.161 0.274 0.080: peer writes draws of 16 blocks, 0.069, from 117595 floats; 65536 floats peer writes 0.037 0.061 0.038 0.048, host writes 0.144 0.102 0.126 0.050: peer writes one-shot, from 34021 floats; 32768 floats peer writes 0.022 0.060 0.023 0.038, host writes 0.066 0.086 0.052 0.035: peer writes one-shot of 24 blocks, 0.022; 16384 floats peer writes 0.015 0.060 0.016 0.037, host writes 0.036 0.082 0.037 0.036: peer writes one-shot; 8192 floats peer writes 0.011 0.041 0.015 0.027, host writes 0.020 0.056 0.018 0.038: peer writes one-shot; 4096 floats peer writes 0.010 0.028 0.014 0.024, host writes 0.013 0.037 0.017 0.028: peer writes one-shot
Loading tensor data: 100%
Preparing model...
dtype: auto -> f16 (model declares bf16); rocm:0 native: f16 (F16/F8_E4M3 tile inputs), block-int16 (Q8_0/Q4_K/Q5_K/Q6_K/Q5_0/Q5_1/Q4_0/Q4_1/IQ4_NL/MXFP4/NVFP4/Q2_K/Q3_K/IQ4_XS/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ1_S/IQ1_M/Q1_0/Q2_0 rows, and tiles on the 16-bit dot), f32 (F32 weights, BF16/F16/TQ1_0/TQ2_0/F8_E4M3 rows); rocm:1 native: f16 (F16/F8_E4M3 tile inputs), block-int16 (Q8_0/Q4_K/Q5_K/Q6_K/Q5_0/Q5_1/Q4_0/Q4_1/IQ4_NL/MXFP4/NVFP4/Q2_K/Q3_K/IQ4_XS/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ1_S/IQ1_M/Q1_0/Q2_0 rows, and tiles on the 16-bit dot), f32 (F32 weights, BF16/F16/TQ1_0/TQ2_0/F8_E4M3 rows)
rocm:0+rocm:1: layers 0-39, per member: weight memory 18.54 GiB estimated, cache 0.06 GiB, activations and scratch 4.06 GiB, 31.43 GiB free
host: logits, tables and staging 0.00 GiB
load: auto, 36.03 GiB read from 1 file direct; construct 6.61 s, read 4.54 s, upload 2.20 s (36.59 GiB copied from the reads), waiting for reads 3.51 s
threads: prefill 0
Processing 5 prompt tokens...
prompt tokens: 5
pp: 5 tok, 32 ms, 154.85 tok/s
 Parisprefill: 1 slices
threads: decode 0
Generating...
.
The capital of France is Paris.
The capital of France is Paris.
The capital of France is Paris.
The capital of France ismatrix-paths: {"dtype":"f16","devices":[["f32","block-int16"],["f32","block-int16"]],"kernels":[{"live":["rows_place:0","rows_place:1","rows_place:2","rows_place:3","rows_place:4","rows_staged:0","rows_staged:1","rows_staged:2","rows_staged:3","rows_staged:4","prompt_tile:0","prompt_tile:1","prompt_tile:2","prompt_tile:3","prompt_tile:4","prompt_tile:5","repack:0","repack:1","moe_route:0","moe_route:1","moe_up:0","moe_down:0","moe_down:1","moe_down:2","moe_grouped:0","attention_tile:0","attention_tile:1","attention_tile:2","hyper_mix:0","hyper_mix:1","hyper_mix:2","hyper_join:0","select_kv:0","select_kv:1","index_scores:0","index_scores:1","dense_columns:0","dense_group:0","dense_group:1","dense_group:2","dense_group:3","routed_rows:0","routed_rows:1","routed_rows:2","routed_rows:3","routed_rows:4","routed_rows:5","routed_rows:6","routed_rows:7","kv_scores:0","sparse_rows:0","sparse_rows:1","sparse_rows:2","sparse_rows:3","sparse_rows:4","sparse_values:0","sparse_values:1","sparse_values:2","sparse_values:3","sparse_vec:0","sparse_vec:1","sparse_vec:2","sparse_vec:3","sparse_vec:4","rows_half:0","rows_half:2","rows_steps:1","rows_steps:2","rows_steps:5","rows_columns:0","rows_columns:1","rows_columns:2","rows_columns:3","exact_columns:0","exact_columns:1","exact_columns:2","conv_rows:0","routed_glu:0","routed_glu:1","route_step:0","route_step:1","expert_slots:0"],"took":{"dense_group:0":2480,"routed_rows:0":1280,"rows_staged:0":80,"rows_staged:3":310},"launches":{"dense_group:0 llmx_matmul_group_bf16":2480,"routed_rows:0 llmx_q8_0_routed16_short":1280,"rows_staged:0 llmx_matmul_rows_staged_f32":80,"rows_staged:3 llmx_matmul_rows_staged_bf16":310},"fallbacks":{}},{"live":["rows_place:0","rows_place:1","rows_place:2","rows_place:3","rows_place:4","rows_staged:0","rows_staged:1","rows_staged:2","rows_staged:3","rows_staged:4","prompt_tile:0","prompt_tile:1","prompt_tile:2","prompt_tile:3","prompt_tile:4","prompt_tile:5","repack:0","repack:1","moe_route:0","moe_route:1","moe_up:0","moe_down:0","moe_down:1","moe_down:2","moe_grouped:0","attention_tile:0","attention_tile:1","attention_tile:2","hyper_mix:0","hyper_mix:1","hyper_mix:2","hyper_join:0","select_kv:0","select_kv:1","index_scores:0","index_scores:1","dense_columns:0","dense_group:0","dense_group:1","dense_group:2","dense_group:3","routed_rows:0","routed_rows:1","routed_rows:2","routed_rows:3","routed_rows:4","routed_rows:5","routed_rows:6","routed_rows:7","kv_scores:0","sparse_rows:0","sparse_rows:1","sparse_rows:2","sparse_rows:3","sparse_rows:4","sparse_values:0","sparse_values:1","sparse_values:2","sparse_values:3","sparse_vec:0","sparse_vec:1","sparse_vec:2","sparse_vec:3","sparse_vec:4","rows_half:0","rows_half:2","rows_steps:1","rows_steps:2","rows_steps:5","rows_columns:0","rows_columns:1","rows_columns:2","rows_columns:3","exact_columns:0","exact_columns:1","exact_columns:2","conv_rows:0","routed_glu:0","routed_glu:1","route_step:0","route_step:1","expert_slots:0"],"took":{"dense_group:0":2480,"routed_rows:0":1280,"rows_staged:0":80,"rows_staged:3":310},"launches":{"dense_group:0 llmx_matmul_group_bf16":2480,"routed_rows:0 llmx_q8_0_routed16_short":1280,"rows_staged:0 llmx_matmul_rows_staged_f32":80,"rows_staged:3 llmx_matmul_rows_staged_bf16":310},"fallbacks":{}}]}

tg: 32 tok, 250 ms, 128.09 tok/s
kv: allocated 1310720 bytes, peak 1310720 bytes, used 737280 bytes, recurrent state 65863680 bytes f32
ahead: 0 passes recorded ahead, 0 abandoned
ids: 11751,13,198,760,6511,314,9338,369,11751,13,198,760,6511,314,9338,369,11751,13,198,760,6511,314,9338,369,11751,13,198,760,6511,314,9338,369
```

Same machine and version as above.
The first line names the group and the PCI root its cards sit under.
A ROCm group times its sums at the start, to choose which cards form each group and how they send their sums to each other; the `rocm:` lines report that timing, and without `--verbose` only the line saying how the group sums is printed.
The placement has one line for the group, with each card's share: here every card holds 18.54 GiB, half of each layer.
The reply came at 128.1 tokens a second against the layer split's 87.7.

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
load: auto, 36.03 GiB read from 1 file direct; construct 0.11 s, read 3.82 s, upload 2.38 s (36.03 GiB copied from the reads), waiting for reads 2.64 s
bench: pp-synthetic512   1245.14 +- 2.28 tok/s  (3 runs)
bench: pp-synthetic512 slices 2 (1247.65 tok/s), 2 (1244.54 tok/s), 2 (1243.22 tok/s)
bench: tg128 @ d512     83.63 +- 5.18 tok/s  (3 runs)
matrix-paths: {"dtype":"f16","devices":[["f32","block-int16"],["f32","block-int16"]],"kernels":[{"live":["rows_place:0","rows_place:1","rows_place:2","rows_place:3","rows_place:4","rows_staged:0","rows_staged:1","rows_staged:2","rows_staged:3","rows_staged:4","prompt_tile:0","prompt_tile:1","prompt_tile:2","prompt_tile:3","prompt_tile:4","prompt_tile:5","repack:0","repack:1","moe_route:0","moe_route:1","moe_up:0","moe_down:0","moe_down:1","moe_down:2","moe_grouped:0","attention_tile:0","attention_tile:1","attention_tile:2","hyper_mix:0","hyper_mix:1","hyper_mix:2","hyper_join:0","select_kv:0","select_kv:1","index_scores:0","index_scores:1","dense_columns:0","dense_group:0","dense_group:1","dense_group:2","dense_group:3","routed_rows:0","routed_rows:1","routed_rows:2","routed_rows:3","routed_rows:4","routed_rows:5","routed_rows:6","routed_rows:7","kv_scores:0","sparse_rows:0","sparse_rows:1","sparse_rows:2","sparse_rows:3","sparse_rows:4","sparse_values:0","sparse_values:1","sparse_values:2","sparse_values:3","sparse_vec:0","sparse_vec:1","sparse_vec:2","sparse_vec:3","sparse_vec:4","rows_half:0","rows_half:2","rows_steps:1","rows_steps:2","rows_steps:5","rows_columns:0","rows_columns:1","rows_columns:2","rows_columns:3","exact_columns:0","exact_columns:1","exact_columns:2","conv_rows:0","routed_glu:0","routed_glu:1","route_step:0","route_step:1","expert_slots:0"],"took":{"attention_tile:0":95,"dense_group:0":20320,"rows_staged:0":380,"rows_staged:1":280,"rows_staged:3":2945},"launches":{"attention_tile:0 llmx_attention_tile256_gfx906":95,"dense_group:0 llmx_matmul_group_bf16":20320,"rows_staged:0 llmx_matmul_rows_staged_f32":380,"rows_staged:1 llmx_matmul_rows_staged_f32":280,"rows_staged:3 llmx_matmul_rows_staged_bf16":2945},"fallbacks":{}},{"live":["rows_place:0","rows_place:1","rows_place:2","rows_place:3","rows_place:4","rows_staged:0","rows_staged:1","rows_staged:2","rows_staged:3","rows_staged:4","prompt_tile:0","prompt_tile:1","prompt_tile:2","prompt_tile:3","prompt_tile:4","prompt_tile:5","repack:0","repack:1","moe_route:0","moe_route:1","moe_up:0","moe_down:0","moe_down:1","moe_down:2","moe_grouped:0","attention_tile:0","attention_tile:1","attention_tile:2","hyper_mix:0","hyper_mix:1","hyper_mix:2","hyper_join:0","select_kv:0","select_kv:1","index_scores:0","index_scores:1","dense_columns:0","dense_group:0","dense_group:1","dense_group:2","dense_group:3","routed_rows:0","routed_rows:1","routed_rows:2","routed_rows:3","routed_rows:4","routed_rows:5","routed_rows:6","routed_rows:7","kv_scores:0","sparse_rows:0","sparse_rows:1","sparse_rows:2","sparse_rows:3","sparse_rows:4","sparse_values:0","sparse_values:1","sparse_values:2","sparse_values:3","sparse_vec:0","sparse_vec:1","sparse_vec:2","sparse_vec:3","sparse_vec:4","rows_half:0","rows_half:2","rows_steps:1","rows_steps:2","rows_steps:5","rows_columns:0","rows_columns:1","rows_columns:2","rows_columns:3","exact_columns:0","exact_columns:1","exact_columns:2","conv_rows:0","routed_glu:0","routed_glu:1","route_step:0","route_step:1","expert_slots:0"],"took":{"attention_tile:0":95,"dense_group:0":20320,"rows_staged:0":380,"rows_staged:1":280,"rows_staged:3":2945},"launches":{"attention_tile:0 llmx_attention_tile256_gfx906":95,"dense_group:0 llmx_matmul_group_bf16":20320,"rows_staged:0 llmx_matmul_rows_staged_f32":380,"rows_staged:1 llmx_matmul_rows_staged_f32":280,"rows_staged:3 llmx_matmul_rows_staged_bf16":2945},"fallbacks":{}}]}
bench: pp-synthetic, tg-forced and draft-phase run fixed ids, not a text: kernel views, not a model speed
bench: tg-forced128     88.01 +- 1.47 tok/s  (3 runs)
```

```sh
./llmx bench --model Qwen3.5-35B-A3B-UD-Q8_K_XL.gguf -p 512 -n 128 --device rocm:0,rocm:1 --tensor-width 2
```

```text
tensor group rocm:0+rocm:1 under pci0000:80
rocm: tensor group of devices 0, 1 sums by peer writes or host writes
dtype: auto -> f16 (model declares bf16); rocm:0 native: f16 (F16/F8_E4M3 tile inputs), block-int16 (Q8_0/Q4_K/Q5_K/Q6_K/Q5_0/Q5_1/Q4_0/Q4_1/IQ4_NL/MXFP4/NVFP4/Q2_K/Q3_K/IQ4_XS/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ1_S/IQ1_M/Q1_0/Q2_0 rows, and tiles on the 16-bit dot), f32 (F32 weights, BF16/F16/TQ1_0/TQ2_0/F8_E4M3 rows); rocm:1 native: f16 (F16/F8_E4M3 tile inputs), block-int16 (Q8_0/Q4_K/Q5_K/Q6_K/Q5_0/Q5_1/Q4_0/Q4_1/IQ4_NL/MXFP4/NVFP4/Q2_K/Q3_K/IQ4_XS/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ1_S/IQ1_M/Q1_0/Q2_0 rows, and tiles on the 16-bit dot), f32 (F32 weights, BF16/F16/TQ1_0/TQ2_0/F8_E4M3 rows)
rocm:0+rocm:1: layers 0-39, per member: weight memory 18.54 GiB estimated, cache 0.06 GiB, activations and scratch 4.32 GiB, 31.43 GiB free
host: logits, tables and staging 0.00 GiB
load: auto, 36.03 GiB read from 1 file direct; construct 6.44 s, read 5.69 s, upload 2.74 s (36.59 GiB copied from the reads), waiting for reads 5.94 s
matrix-paths: {"dtype":"f16","devices":[["f32","block-int16"],["f32","block-int16"]],"kernels":[{"live":["rows_place:0","rows_place:1","rows_place:2","rows_place:3","rows_place:4","rows_staged:0","rows_staged:1","rows_staged:2","rows_staged:3","rows_staged:4","prompt_tile:0","prompt_tile:1","prompt_tile:2","prompt_tile:3","prompt_tile:4","prompt_tile:5","repack:0","repack:1","moe_route:0","moe_route:1","moe_up:0","moe_down:0","moe_down:1","moe_down:2","moe_grouped:0","attention_tile:0","attention_tile:1","attention_tile:2","hyper_mix:0","hyper_mix:1","hyper_mix:2","hyper_join:0","select_kv:0","select_kv:1","index_scores:0","index_scores:1","dense_columns:0","dense_group:0","dense_group:1","dense_group:2","dense_group:3","routed_rows:0","routed_rows:1","routed_rows:2","routed_rows:3","routed_rows:4","routed_rows:5","routed_rows:6","routed_rows:7","kv_scores:0","sparse_rows:0","sparse_rows:1","sparse_rows:2","sparse_rows:3","sparse_rows:4","sparse_values:0","sparse_values:1","sparse_values:2","sparse_values:3","sparse_vec:0","sparse_vec:1","sparse_vec:2","sparse_vec:3","sparse_vec:4","rows_half:0","rows_half:2","rows_steps:1","rows_steps:2","rows_steps:5","rows_columns:0","rows_columns:1","rows_columns:2","rows_columns:3","exact_columns:0","exact_columns:1","exact_columns:2","conv_rows:0","routed_glu:0","routed_glu:1","route_step:0","route_step:1","expert_slots:0"],"took":{"attention_tile:0":80,"dense_group:0":40640,"routed_rows:0":20320,"rows_staged:0":320,"rows_staged:1":320,"rows_staged:3":2480},"launches":{"attention_tile:0 llmx_attention_tile256_gfx906":80,"dense_group:0 llmx_matmul_group_bf16":40640,"routed_rows:0 llmx_q8_0_routed16_short":20320,"rows_staged:0 llmx_matmul_rows_staged_f32":320,"rows_staged:1 llmx_matmul_rows_staged_f32":320,"rows_staged:3 llmx_matmul_rows_staged_bf16":2480},"fallbacks":{}},{"live":["rows_place:0","rows_place:1","rows_place:2","rows_place:3","rows_place:4","rows_staged:0","rows_staged:1","rows_staged:2","rows_staged:3","rows_staged:4","prompt_tile:0","prompt_tile:1","prompt_tile:2","prompt_tile:3","prompt_tile:4","prompt_tile:5","repack:0","repack:1","moe_route:0","moe_route:1","moe_up:0","moe_down:0","moe_down:1","moe_down:2","moe_grouped:0","attention_tile:0","attention_tile:1","attention_tile:2","hyper_mix:0","hyper_mix:1","hyper_mix:2","hyper_join:0","select_kv:0","select_kv:1","index_scores:0","index_scores:1","dense_columns:0","dense_group:0","dense_group:1","dense_group:2","dense_group:3","routed_rows:0","routed_rows:1","routed_rows:2","routed_rows:3","routed_rows:4","routed_rows:5","routed_rows:6","routed_rows:7","kv_scores:0","sparse_rows:0","sparse_rows:1","sparse_rows:2","sparse_rows:3","sparse_rows:4","sparse_values:0","sparse_values:1","sparse_values:2","sparse_values:3","sparse_vec:0","sparse_vec:1","sparse_vec:2","sparse_vec:3","sparse_vec:4","rows_half:0","rows_half:2","rows_steps:1","rows_steps:2","rows_steps:5","rows_columns:0","rows_columns:1","rows_columns:2","rows_columns:3","exact_columns:0","exact_columns:1","exact_columns:2","conv_rows:0","routed_glu:0","routed_glu:1","route_step:0","route_step:1","expert_slots:0"],"took":{"attention_tile:0":80,"dense_group:0":40640,"routed_rows:0":20320,"rows_staged:0":320,"rows_staged:1":320,"rows_staged:3":2480},"launches":{"attention_tile:0 llmx_attention_tile256_gfx906":80,"dense_group:0 llmx_matmul_group_bf16":40640,"routed_rows:0 llmx_q8_0_routed16_short":20320,"rows_staged:0 llmx_matmul_rows_staged_f32":320,"rows_staged:1 llmx_matmul_rows_staged_f32":320,"rows_staged:3 llmx_matmul_rows_staged_bf16":2480},"fallbacks":{}}]}
bench: pp-synthetic512   1208.54 +- 0.56 tok/s  (3 runs)
bench: pp-synthetic512 slices 1 (1208.19 tok/s), 1 (1208.24 tok/s), 1 (1209.19 tok/s)
bench: tg128 @ d512    124.57 +- 5.99 tok/s  (3 runs)
bench: pp-synthetic, tg-forced and draft-phase run fixed ids, not a text: kernel views, not a model speed
bench: tg-forced128    127.08 +- 9.88 tok/s  (3 runs)
```

The Vulkan runs (`--device vulkan:0,vulkan:1`, the same commands otherwise) gave:

| Qwen3.5-35B-A3B UD-Q8_K_XL, two MI50 | Prompt, 512 tokens | Reply, 128 tokens |
|---|---|---|
| ROCm, layer split | 1245.1 tok/s | 83.6 +- 5.2 tok/s |
| ROCm, tensor group of 2 | 1208.5 tok/s | 124.6 +- 6.0 tok/s |
| Vulkan, layer split | 985.0 tok/s | 96.4 tok/s |
| Vulkan, tensor group of 2 | 1380.2 tok/s | 88.1 tok/s |

The ROCm rows are the runs above, in the 0.3.0 `rocm7` image, while the machine was running other jobs on its CPU and other cards, with a load average of 28 to 43 on its 16 threads, and the load of their later run was not recorded; take them as a rough order, not a measurement to quote.
The Vulkan rows are from a build of the 0.3.0 release commit, which prints `llmx 0.3.0+g38aa58b5c205 numerics c2487a66583726df`, on the same machine and cards, and its `bench` prints them as `pp512` and `tg128`: its reply starts from an empty conversation, where the ROCm runs reply after the prompt (`tg128 @ d512`).
Each Vulkan row is the mean of two `bench` runs of three, in a container held to four CPUs of its own while other jobs ran on the machine's other CPUs and cards at a load average of 23 to 29; a row's two runs differ by up to 0.8% in the prompt and 6% in the reply.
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
cpu: layers 30-39, weight memory 0.00 GiB estimated, cache 0.00 GiB, activations and scratch 2.54 GiB, 47.49 GiB free
host: logits, tables and staging 0.02 GiB
load: auto, 10.58 GiB read from 1 file buffered; construct 0.01 s, read 3.98 s, upload 0.57 s (10.58 GiB copied from the reads), waiting for reads 3.43 s
threads: prefill 8
Processing 5 prompt tokens...
prefill: 1 slices
threads: decode 8
Generating...
prompt tokens: 5
pp: 5 tok, 552 ms, 9.06 tok/s
 Paris. What is the capital of the United States of America? The capital of the United States of America is Washington, D.C. It is a federal district
tg: 32 tok, 5049 ms, 6.34 tok/s
kv: allocated 20971520 bytes, peak 20971520 bytes, used 5898240 bytes
ahead: 0 passes recorded ahead, 0 abandoned
ids: 12095,13,3555,374,279,6722,315,279,3639,4180,315,5159,30,576,6722,315,279,3639,4180,315,5159,374,6515,11,422,727,13,1084,374,264,6775,9290
matrix-paths: {"dtype":"f16","devices":[["block-int16"],["f32"]],"kernels":[{"live":["rows_place:0","rows_place:1","rows_place:2","rows_place:3","rows_place:4","rows_staged:0","rows_staged:1","rows_staged:2","rows_staged:3","rows_staged:4","prompt_tile:0","prompt_tile:1","prompt_tile:2","prompt_tile:3","prompt_tile:4","prompt_tile:5","repack:0","repack:1","moe_route:0","moe_route:1","moe_up:0","moe_down:0","moe_down:1","moe_down:2","moe_grouped:0","attention_tile:0","attention_tile:1","attention_tile:2","hyper_mix:0","hyper_mix:1","hyper_mix:2","hyper_join:0","select_kv:0","select_kv:1","index_scores:0","index_scores:1","dense_columns:0","dense_group:0","dense_group:1","dense_group:2","dense_group:3","routed_rows:0","routed_rows:1","routed_rows:2","routed_rows:3","routed_rows:4","routed_rows:5","routed_rows:6","routed_rows:7","kv_scores:0","sparse_rows:0","sparse_rows:1","sparse_rows:2","sparse_rows:3","sparse_rows:4","sparse_values:0","sparse_values:1","sparse_values:2","sparse_values:3","sparse_vec:0","sparse_vec:1","sparse_vec:2","sparse_vec:3","sparse_vec:4","rows_half:0","rows_half:2","rows_steps:1","rows_steps:2","rows_steps:5","rows_columns:0","rows_columns:1","rows_columns:2","rows_columns:3","exact_columns:0","exact_columns:1","exact_columns:2","conv_rows:0","routed_glu:0","routed_glu:1","route_step:0","route_step:1","expert_slots:0"],"took":{"rows_columns:3":120},"launches":{"rows_columns:3 llmx_q8_0_rows16_8_r4":120},"fallbacks":{}},{"live":[],"took":{},"launches":{},"fallbacks":{}}]}
```

Same machine and version as above, with one MI50 and the host's AMD EPYC 7262 (8 cores, 16 threads).
The CPU reads its layers from the model file in place, so its weight memory counts as 0.
Its layers run at the CPU's speed: the reply came at 6.3 tokens a second here, against 42.6 on the card alone ([GPUs](GPUS.md)), with the host running other jobs too.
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
