# Qwen3.8-Flash-Next Q8_0 over four MI50s with experts on the CPU, 2026-12-14

The runs behind the four-GPU part of [MoE offload](../EXPERT-OFFLOAD.md#a-larger-model-over-four-gpus).
Four AMD Instinct MI50s (32 GB each) and an AMD EPYC 7262 (8 cores, 16 threads, 125 GiB of memory), llmx 0.3.0+gcdaafae01e58 as `--version` printed, built from source and run in a ROCm 7.2.1 container held to 4 of the CPU's 16 threads and to 48 GiB of memory.

## The `generate` output

```sh
./llmx generate Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf 'The capital of France is' -n 32 --temp 0 --device rocm:0,rocm:1,rocm:2,rocm:3 --n-cpu-moe 2 --verbose
```

```text
Reading model metadata...
lookup table per_layer_token_embd.weight: file (host memory does not hold it: ...)
Loading tensor data: 100%
Preparing model...
dtype: auto -> f16 (model declares bf16); cpu native: block-int16 (Q4/Q5/Q6/MXFP4 decode, wide K-quant and routed Q4/Q5/Q6 prompts), f16 (F8_E4M3), f32 (other products, routers); rocm:0 native: ...
rocm:0: layers 0-12, weight memory 29.14 GiB estimated, cache 0.04 GiB, activations and scratch 0.53 GiB, 31.77 GiB free
rocm:1: layers 13-24, weight memory 30.91 GiB estimated, cache 0.04 GiB, activations and scratch 0.53 GiB, 31.77 GiB free
rocm:2: layers 25-36, weight memory 30.91 GiB estimated, cache 0.04 GiB, activations and scratch 0.53 GiB, 31.77 GiB free
rocm:3: layers 37-47, weight memory 28.97 GiB estimated, cache 0.03 GiB, activations and scratch 0.53 GiB, 31.77 GiB free
host: logits, tables and staging 9.30 GiB
experts: the feed-forward blocks of 2 routed layers on the CPU
load: auto, 119.62 GiB read from 4 files direct; construct 0.05 s, read 202.47 s, upload 4.56 s (119.61 GiB copied from the reads), waiting for reads 197.89 s
threads: prefill 4
Processing 5 prompt tokens...
prefill: 1 slices
threads: decode 4
Generating...
prompt tokens: 5
pp: 5 tok, 124 ms, 40.33 tok/s
 Paris. Paris is a city. Therefore, what is Paris?

<think>
The user is asking a simple logical question based on the premises provided. Let mematrix-paths: {"dtype":"f16","devices":[["f32"],["f32","block-int16"],["f32","block-int16"],["f32","block-int16"],["f32","block-int16"]],"kernels":[...]}
tg: 32 tok, 1026 ms, 31.17 tok/s
kv: allocated 2064384 bytes, peak 2064384 bytes, used 1161216 bytes, recurrent state 118038528 bytes f32
lookup storage: layer 1=file
lookup reads: kept 32, restarted 0, late 0
ahead: 0 passes recorded ahead, 0 abandoned
ids: 11751,13,11751,369,264,3177,13,14833,11,1092,369,11751,30,271,248068,198,760,1156,369,9859,264,4145,19214,3296,3018,383,279,32800,3766,13,6558,728
```

The output is trimmed only where a line runs on, at `...`.

## Routing profiles

A routing profile made with `llmx route-profile Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf --file cal.txt --out fn.routes --device rocm:0,rocm:1,rocm:2,rocm:3 --n-cpu-moe 2` gives the 2 layers' experts slots on the cards.
The same `generate` with `--expert-profile fn.routes` gave the same ids, though its 32 tokens came at 6.65 tokens a second against 31.17 without the profile, and its load printed:

```text
expert homes: 414 experts of 2 of those layers in device slots from the load, 81.2% of the routing profile's picks
```

`llmx bench` with `--cpu-moe --expert-profile fn.routes` on the same cards printed at load:

```text
expert homes: 23592 experts of 48 of those layers in device slots from the load, 100.0% of the routing profile's picks
```

and at exit `expert cache: 40 layers whole in slots ran as layers on their device`, so 40 of the 48 layers ran as if no expert had left the cards.

## Speed

| Qwen3.8-Flash-Next Q8_0 on four MI50s, layer split | Prompt, 512 tokens | Reply, 128 tokens |
|---|---|---|
| `--cpu-moe --expert-profile fn.routes` | 747.0 +- 0.2 tok/s | 47.9 +- 0.1 tok/s |
| `--n-cpu-moe 2 --expert-profile fn.routes` | 620.7 +- 46.2 tok/s | 38.5 +- 0.3 tok/s |
| `--n-cpu-moe 2 --expert-profile fn.routes --dtype int8` | 772.2 +- 66.1 tok/s | 44.8 +- 0.1 tok/s |
| `--n-cpu-moe 2` | 288.3 +- 1.4 tok/s | 37.9 +- 0.2 tok/s |

Measured with `llmx bench --model Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf -p 512 -n 128 --device rocm:0,rocm:1,rocm:2,rocm:3` and the flags in each row, 3 rounds each, on the machine and version above, with 4 of the CPU's 16 threads for the experts kept there.
The machine was running other jobs on its CPU, a load average of 23 to 44 during these rows, and nothing else ran on the four cards.
Without a profile, the 2 layers' experts on the CPU hold the prompt to 288 tokens a second.
With one, `--cpu-moe` was the fastest: its slots held 99.2% of the experts the routers picked and 40 layers ran whole on their cards, where with `--n-cpu-moe 2` the 2 layers' slots held 76.8% and the others were copied to the cards as tokens picked them.
With `--dtype int8` on the second row's flags, the 2 layers' slots held 81.0% of the picks and the prompt and reply came 24% and 16% above the f16 row's, from a later session with a host load average of 24 to 37.
Over a 16,384-token prompt (`-p 16384 -n 128`, the second row's flags, f16, 3 rounds, the same version and machine), the prompt was read at 1050.8 +- 30.6 tok/s and the reply written at 45.99 +- 0.11 tok/s after it, with 59.0% of the picks found in the slots.

