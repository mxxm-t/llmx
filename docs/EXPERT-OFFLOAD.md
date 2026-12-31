# MoE offload

A mixture-of-experts model, such as Qwen3-30B-A3B or Qwen3.5-35B-A3B, keeps most of its weights in its experts, and each token uses only a few of them.
llmx can keep those experts in system memory and run the rest of the model on the GPU, so a model larger than your GPU's memory still runs on it.
This page shows how, how to keep more of the experts on the card, how fast each way was, and what to do when it fails.
For a model that fits your cards when split over them, see [Several GPUs](SEVERAL-GPUS.md), which is faster.

## Experts on the CPU

Qwen3.5-35B-A3B UD-Q8_K_XL is a 36 GiB file, larger than one 32 GB MI50 ([Several GPUs](SEVERAL-GPUS.md#a-model-too-large-for-one-card)).
`--cpu-moe` keeps the experts of every layer off the card, and `--expert-cache 0` gives them no slots there (Expert slots on the card, below), so every one runs on the CPU:

```sh
./llmx generate Qwen3.5-35B-A3B-UD-Q8_K_XL.gguf "The capital of France is" -n 32 --temp 0 --device rocm:0 --cpu-moe --expert-cache 0 --verbose
```

```text
Reading model metadata...
Loading tensor data: 100%
Preparing model...
dtype: auto -> f16 (model declares bf16); cpu native: block-int16 (Q4/Q5/Q6/MXFP4 decode, wide K-quant and routed Q4/Q5/Q6 prompts), f16 (F8_E4M3), f32 (other products, routers); rocm:0 native: f16 (F16/F8_E4M3 tile inputs), block-int16 (Q8_0/Q4_K/Q5_K/Q6_K/Q5_0/Q5_1/Q4_0/Q4_1/IQ4_NL/MXFP4/NVFP4/Q2_K/Q3_K/IQ4_XS/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ1_S/IQ1_M/Q1_0/Q2_0 rows, and tiles on the 16-bit dot), f32 (F32 weights, BF16/F16/TQ1_0/TQ2_0/F8_E4M3 rows)
experts: the feed-forward blocks of 40 routed layers on the CPU
load: auto, 3.88 GiB read from 1 file buffered; construct 0.03 s, read 3.91 s, upload 0.35 s (3.84 GiB copied from the reads), waiting for reads 3.58 s
threads: prefill 16
Processing 5 prompt tokens...
prefill: 1 slices
threads: decode 16
Generating...
prompt tokens: 5
pp: 5 tok, 842 ms, 5.94 tok/s
 Paris.
The capital of France is Paris.
The capital of France is Paris.
The capital of France is Paris.
The capital of France is
tg: 32 tok, 4819 ms, 6.64 tok/s
kv: allocated 1310720 bytes, peak 1310720 bytes, used 737280 bytes, recurrent state 65863680 bytes f32
ahead: 0 passes recorded ahead, 0 abandoned
ids: 11751,13,198,760,6511,314,9338,369,11751,13,198,760,6511,314,9338,369,11751,13,198,760,6511,314,9338,369,11751,13,198,760,6511,314,9338,369
matrix-paths: {"dtype":"f16","devices":[["f32"],["f32","block-int16"]],"kernels":[{"live":[],"took":{},"launches":{},"fallbacks":{}},{"live":["rows_place:0","rows_place:1","rows_place:2","rows_place:3","rows_place:4","rows_staged:0","rows_staged:1","rows_staged:2","rows_staged:3","rows_staged:4","prompt_tile:0","prompt_tile:1","prompt_tile:2","prompt_tile:3","prompt_tile:4","prompt_tile:5","repack:0","repack:1","moe_route:0","moe_route:1","moe_up:0","moe_down:0","moe_down:1","moe_down:2","moe_grouped:0","attention_tile:0","attention_tile:1","attention_tile:2","hyper_mix:0","hyper_mix:1","hyper_mix:2","hyper_join:0","select_kv:0","select_kv:1","index_scores:0","index_scores:1","dense_columns:0","dense_group:0","dense_group:1","dense_group:2","dense_group:3","routed_rows:0","routed_rows:1","routed_rows:2","routed_rows:3","routed_rows:4","routed_rows:5","routed_rows:6","routed_rows:7","kv_scores:0","sparse_rows:0","sparse_rows:1","sparse_rows:2","sparse_rows:3","sparse_rows:4","sparse_values:0","sparse_values:1","sparse_values:2","sparse_values:3","sparse_vec:0","sparse_vec:1","sparse_vec:2","sparse_vec:3","sparse_vec:4","rows_half:0","rows_half:2","rows_steps:1","rows_steps:2","rows_steps:5","rows_columns:0","rows_columns:1","rows_columns:2","rows_columns:3","exact_columns:0","exact_columns:1","exact_columns:2","conv_rows:0","routed_glu:0","routed_glu:1","route_step:0","route_step:1","expert_slots:0"],"took":{"dense_group:0":1240,"rows_staged:3":190},"launches":{"dense_group:0 llmx_matmul_group_bf16":1240,"rows_staged:3 llmx_matmul_rows_staged_bf16":190},"fallbacks":{}}]}
```

Run on 2026-12-14 on Linux with one AMD Instinct MI50 (32 GB) and an AMD EPYC 7262 (8 cores, 16 threads, 125 GiB of memory), llmx `0.3.0+g042e6c4a1824`, in the 0.3.0 `rocm7` image, and the machine's load while the runs were made is logged under How fast.
`experts:` says the experts of all 40 layers run on the CPU.
Only the rest of the model, 3.88 GiB, was copied to the card; the CPU reads the experts from the model file in place, so the host needs the memory for them, and a host without it is refused at load.
`threads: decode 16` is the CPU workers that run the experts; `--threads` sets them.
The reply is the one two cards gave for the whole model on the GPUs ([Several GPUs](SEVERAL-GPUS.md#a-model-too-large-for-one-card)), at a fraction of the speed, since every token's experts now run on the CPU (How fast, below).

## Only some layers

`--n-cpu-moe N` keeps the experts of the first `N` layers off the card, and the rest of the model on the card; with `--expert-cache 0`, as here, those experts run on the CPU.
Take the smallest `N` that fits: each layer more on the card is faster.

```sh
./llmx generate Qwen3.5-35B-A3B-UD-Q8_K_XL.gguf "The capital of France is" -n 32 --temp 0 --device rocm:0 --n-cpu-moe 8 --expert-cache 0 --verbose
```

```text
Reading model metadata...
Loading tensor data: 100%
Preparing model...
dtype: auto -> f16 (model declares bf16); cpu native: block-int16 (Q4/Q5/Q6/MXFP4 decode, wide K-quant and routed Q4/Q5/Q6 prompts), f16 (F8_E4M3), f32 (other products, routers); rocm:0 native: f16 (F16/F8_E4M3 tile inputs), block-int16 (Q8_0/Q4_K/Q5_K/Q6_K/Q5_0/Q5_1/Q4_0/Q4_1/IQ4_NL/MXFP4/NVFP4/Q2_K/Q3_K/IQ4_XS/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ1_S/IQ1_M/Q1_0/Q2_0 rows, and tiles on the 16-bit dot), f32 (F32 weights, BF16/F16/TQ1_0/TQ2_0/F8_E4M3 rows)
experts: the feed-forward blocks of 8 routed layers on the CPU
load: auto, 29.60 GiB read from 1 file buffered; construct 0.03 s, read 3.28 s, upload 2.42 s (29.60 GiB copied from the reads), waiting for reads 1.73 s
threads: prefill 16
Processing 5 prompt tokens...
prompt tokens: 5
pp: 5 tok, 316 ms, 15.81 tok/s
prefill: 1 slices
threads: decode 16
Generating...
 Paris.
The capital of France is Paris.
The capital of France is Paris.
The capital of France is Paris.
The capital of France is
tg: 32 tok, 1714 ms, 18.67 tok/s
kv: allocated 1310720 bytes, peak 1310720 bytes, used 737280 bytes, recurrent state 65863680 bytes f32
ahead: 0 passes recorded ahead, 0 abandoned
ids: 11751,13,198,760,6511,314,9338,369,11751,13,198,760,6511,314,9338,369,11751,13,198,760,6511,314,9338,369,11751,13,198,760,6511,314,9338,369
matrix-paths: {"dtype":"f16","devices":[["f32"],["f32","block-int16"]],"kernels":[{"live":[],"took":{},"launches":{},"fallbacks":{}},{"live":["rows_place:0","rows_place:1","rows_place:2","rows_place:3","rows_place:4","rows_staged:0","rows_staged:1","rows_staged:2","rows_staged:3","rows_staged:4","prompt_tile:0","prompt_tile:1","prompt_tile:2","prompt_tile:3","prompt_tile:4","prompt_tile:5","repack:0","repack:1","moe_route:0","moe_route:1","moe_up:0","moe_down:0","moe_down:1","moe_down:2","moe_grouped:0","attention_tile:0","attention_tile:1","attention_tile:2","hyper_mix:0","hyper_mix:1","hyper_mix:2","hyper_join:0","select_kv:0","select_kv:1","index_scores:0","index_scores:1","dense_columns:0","dense_group:0","dense_group:1","dense_group:2","dense_group:3","routed_rows:0","routed_rows:1","routed_rows:2","routed_rows:3","routed_rows:4","routed_rows:5","routed_rows:6","routed_rows:7","kv_scores:0","sparse_rows:0","sparse_rows:1","sparse_rows:2","sparse_rows:3","sparse_rows:4","sparse_values:0","sparse_values:1","sparse_values:2","sparse_values:3","sparse_vec:0","sparse_vec:1","sparse_vec:2","sparse_vec:3","sparse_vec:4","rows_half:0","rows_half:2","rows_steps:1","rows_steps:2","rows_steps:5","rows_columns:0","rows_columns:1","rows_columns:2","rows_columns:3","exact_columns:0","exact_columns:1","exact_columns:2","conv_rows:0","routed_glu:0","routed_glu:1","route_step:0","route_step:1","expert_slots:0"],"took":{"dense_group:0":2232,"rows_staged:0":64,"rows_staged:3":286},"launches":{"dense_group:0 llmx_matmul_group_bf16":2232,"rows_staged:0 llmx_matmul_rows_staged_f32":64,"rows_staged:3 llmx_matmul_rows_staged_bf16":286},"fallbacks":{}}]}
```

Same machine and version as above.
With the experts of 8 layers on the CPU, 29.60 GiB of the model went to the card, and the reply came at 18.7 tokens a second against 6.6 with all 40 layers' experts on the CPU.
Two layers are too few for this card: `--n-cpu-moe 2` is refused with the placement error under Common problems.

## Expert slots on the card

The experts kept on the CPU get slots in the card's free memory by themselves: what the layers and the conversation memory leave, if that holds at least a token's experts in each layer.
`--expert-cache SIZE` caps the slots at SIZE in all, and `--expert-cache 0` gives them none, so every expert stays on the CPU.
Under ROCm on Windows they take slots by themselves only where every expert of those layers fits, since a part of them in slots replied about ten times slower there than none on an R9700 (issue 2129); a smaller `--expert-cache` is for diagnosis only on that system.
The load fills the slots, whole layers first; a token's experts that are in slots run on the card, and the others are first copied into slots from the model file or system memory, in place of the least recently used.
The reply is the same, token for token, whatever the slots hold, since the card computes every expert in a slot as it computes the whole model; with every expert on the CPU it can differ, as the CPU sums in another order.

On the machine above, `llmx bench --model Qwen3.5-35B-A3B-UD-Q8_K_XL.gguf -p 512 -n 128 --device rocm:0 --cpu-moe --expert-cache 12gb` gave every layer 96 slots, and by the end of the run 87.9% of the experts the routers picked were already in a slot.
The reply came at 36.8 tokens a second, against 4.2 with the same experts on the CPU and no slots (How fast, below).
Some Vulkan cards keep no expert slots; on them `--expert-cache` and a routing profile are refused at load.

## A routing profile

A routing profile counts how often a model's routers pick each expert over a text.
With one, the experts kept on the CPU get slots on the card filled with the most picked experts from the load, and the slots take the card's free memory without `--expert-cache`.
`llmx route-profile` writes it:

```sh
./llmx route-profile Qwen3.5-35B-A3B-UD-Q8_K_XL.gguf --file cal.txt --out q35.routes --device rocm:0,rocm:1
```

```text
dtype: auto -> f16 (model declares bf16); rocm:0 native: f16 (F16/F8_E4M3 tile inputs), block-int16 (Q8_0/Q4_K/Q5_K/Q6_K/Q5_0/Q5_1/Q4_0/Q4_1/IQ4_NL/MXFP4/NVFP4/Q2_K/Q3_K/IQ4_XS/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ1_S/IQ1_M/Q1_0/Q2_0 rows, and tiles on the 16-bit dot), f32 (F32 weights, BF16/F16/TQ1_0/TQ2_0/F8_E4M3 rows); rocm:1 native: f16 (F16/F8_E4M3 tile inputs), block-int16 (Q8_0/Q4_K/Q5_K/Q6_K/Q5_0/Q5_1/Q4_0/Q4_1/IQ4_NL/MXFP4/NVFP4/Q2_K/Q3_K/IQ4_XS/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ1_S/IQ1_M/Q1_0/Q2_0 rows, and tiles on the 16-bit dot), f32 (F32 weights, BF16/F16/TQ1_0/TQ2_0/F8_E4M3 rows)
routed layers: 40
experts a layer: 256
picks a token: 8
tokens: 3660
routers: 35a35f90864b405bcc2a0372054e594f5000216aa65188c5cf9489bd046b509a
profile: q35.routes
```

Same machine and version as above; `cal.txt` is an English request followed by a Markdown design document, 3,660 tokens as the profile counts them, and the profile can be made on any devices the model runs on.
The profile is tied to the model's routers (`routers:`), so another model's profile is refused.
Then add `--expert-profile q35.routes` to the command that runs the model.
On one MI50, `generate` with `--cpu-moe --expert-profile q35.routes --verbose` gave the same reply as above at 62.1 tokens a second, against 6.6 with every expert on the CPU in the run above, and its load printed:

```text
expert homes: 8320 experts of 40 of those layers in device slots from the load, 99.8% of the routing profile's picks
```

So the slots held 99.8% of the picks the profile counted, and the experts left over stay in system memory, copied to a slot when a token picks one.
Where system memory has room for all of them, the load reads them in with the slots'; otherwise it keeps those that tokens pick most as it reads them, and the `expert tier:` line at exit says how many it holds and how many copies it served (`--expert-host SIZE` caps that memory).
At exit, a run with slots prints a line for each layer's slots, its hit rate and the time spent copying, and one line for all of them.
Without `--expert-profile`, a load takes the model's own profile if it sits beside the model file as `<model file>.routes`.
That file picks the experts for the slots a load takes by default; only `--expert-profile` asks for slots where the default leaves the experts on the CPU.
Which profile you take changes only which experts start in slots, never the output: every expert runs on the card, with the bits it gives when the whole model is there.
Without slots the experts run on the CPU instead, whose sums can differ from the card's in the last bits.

## A larger model over four GPUs

Qwen3.8-Flash-Next Q8_0 comes as six files of 175.3 GiB in all, more than four 32 GB MI50s hold.
On all four cards alone, with a layer split, the load is refused:

```sh
./llmx generate Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf 'Hi' -n 4 --device rocm:0,rocm:1,rocm:2,rocm:3
```

```text
error: placement: the model does not fit the devices' free memory even without its KV, which stayed level for five seconds (split: the model does not fit: no placement of its 48 layers fits the devices' free memory and the host's (a smaller cache budget or more devices leave more room))
```

`--n-cpu-moe 1` is refused with the same message, and `--cpu-moe` for the host's memory, since the experts of all 48 layers, 129.2 GB, are more than the 125 GiB machine holds beside everything else:

```text
error: --cpu-moe: the host holds 129186816000 of the model's 129186816000 expert bytes and 0 bytes of expert-cache rings, but has 49588768768 bytes free; give the CPU fewer layers or add devices
```

`--n-cpu-moe 2` fits:

```sh
./llmx generate Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf 'The capital of France is' -n 32 --temp 0 --device rocm:0,rocm:1,rocm:2,rocm:3 --n-cpu-moe 2 --verbose
```

```text
...
rocm:0: layers 0-12, weight memory 29.14 GiB estimated, cache 0.04 GiB, activations and scratch 0.53 GiB, 31.77 GiB free
rocm:1: layers 13-24, weight memory 30.91 GiB estimated, cache 0.04 GiB, activations and scratch 0.53 GiB, 31.77 GiB free
rocm:2: layers 25-36, weight memory 30.91 GiB estimated, cache 0.04 GiB, activations and scratch 0.53 GiB, 31.77 GiB free
rocm:3: layers 37-47, weight memory 28.97 GiB estimated, cache 0.03 GiB, activations and scratch 0.53 GiB, 31.77 GiB free
host: logits, tables and staging 9.30 GiB
experts: the feed-forward blocks of 2 routed layers on the CPU
load: auto, 119.62 GiB read from 4 files direct; construct 0.05 s, read 202.47 s, upload 4.56 s (119.61 GiB copied from the reads), waiting for reads 197.89 s
...
tg: 32 tok, 1026 ms, 31.17 tok/s
...
lookup storage: layer 1=file
...
```

Run on 2026-12-14 on Linux with four AMD Instinct MI50s (32 GB each) and an AMD EPYC 7262 (8 cores, 16 threads, 125 GiB of memory), llmx 0.3.0+gcdaafae01e58 as `--version` printed, built from source and run in a ROCm 7.2.1 container held to 4 of the CPU's 16 threads and to 48 GiB of memory, which is why the refusal above found 49.6 GB free.
The output is shortened at `...`; the [benchmark record](benchmarks/moe-offload-flash-next-20261214.md) gives it with fewer cuts.
Each card took 11 to 13 of the 48 layers, 29 to 31 GiB of weights, and the experts of 2 layers stayed on the CPU.
The model's per-layer token table stays in the file, and each token reads its rows from there (`lookup storage: layer 1=file`).
Reading the 119.62 GiB from disk took 202 s of the load.

A routing profile (A routing profile, above) gives the experts kept on the CPU slots on the cards, and with one `--cpu-moe` is no longer refused: the slots take the cards' memory left beside the rest of the model, and only the experts left over need the host.
With `--cpu-moe --expert-profile fn.routes`, a profile made with the flags of this run, the slots held all of the profile's picks, 40 of the 48 layers ran as if no expert had left the cards, and it was the fastest of these setups (How fast, below).

## Experts read from the disk

Where the experts are more than the memory left on the cards and in the host, llmx reads the missing ones from the model file while it runs, and in prompts most of the time can go there.
The file system decides how much more than an expert each of those reads fetches, since the disk is read in whole blocks of it:

- **ext4, XFS and NTFS** use blocks of 4 KiB, so there is nothing to set.
- **ZFS** reads whole records, 128 KiB unless the dataset was given larger ones. Records of 1 MiB, often advised for large files, make every expert cost more: a sixth more bytes for DeepSeek-V4.1-Flash, and nearly twice the bytes for a model whose experts are as small as Qwen3.6-35B-A3B's.

`stat -c %o MODEL.gguf` prints the block size of a file on Linux.
If it prints 1048576 on ZFS, put the model on a dataset of smaller records:

```sh
zfs create -o recordsize=128K POOL/experts
cp --reflink=never MODEL.gguf /POOL/experts/
stat -c %o /POOL/experts/MODEL.gguf
```

A file keeps the records it was written with, so changing `recordsize` does nothing for a model already there: it has to be copied, or downloaded again into the new dataset, and the last command should print 131072.
The copy needs the model's size in free space until the old file is removed.
On a pool of SATA SSDs this cut the disk time of DeepSeek-V4.1-Flash's expert reads by about 10% in a prompt's reads and 5% in a reply's, measured on the reads alone and not yet as tokens a second ([the record](DEVICE-TUNING.md#expert-reads-by-the-size-of-the-file-systems-records-2026-12-22)).
Spinning disks were not measured.
A model whose experts all fit in memory gains nothing from this.

## How fast

| Qwen3.5-35B-A3B UD-Q8_K_XL | Prompt, 512 tokens | Reply, 128 tokens |
|---|---|---|
| Two MI50s, layer split, nothing on the CPU ([Several GPUs](SEVERAL-GPUS.md#which-is-faster)) | 1219.2 +- 11.3 tok/s | 79.1 +- 1.0 tok/s |
| One MI50, `--cpu-moe --expert-profile q35.routes` | 720.7 +- 6.1 tok/s | 73.9 +- 2.3 tok/s |
| One MI50, `--cpu-moe --expert-cache 12gb` | 225.2 +- 12.4 tok/s | 36.8 +- 9.3 tok/s |
| One MI50, `--n-cpu-moe 8 --expert-cache 0` | 99.0 +- 17.6 tok/s | 21.9 +- 1.2 tok/s |
| One MI50 through Vulkan, `--n-cpu-moe 8 --expert-cache 0` | 121.2 +- 16.6 tok/s | 19.7 +- 2.9 tok/s |
| One MI50, `--cpu-moe --expert-cache 0` | 14.0 +- 0.4 tok/s | 4.2 +- 0.7 tok/s |

Measured with llmx `0.3.0+g042e6c4a1824` and `llmx bench --model Qwen3.5-35B-A3B-UD-Q8_K_XL.gguf -p 512 -n 128` and the flags in each row, on the machine above, through ROCm unless the row says Vulkan.
The machine was running other jobs on its CPU at the time, logged every 5 seconds: a load average of 21 to 46 on its 16 threads over the six runs, 4 to 15 threads busy, and processes other than llmx using 0.4 to 1.5 threads on average and at most 2.7, compiler jobs among them.
Every row ran on the same machine in turn, and the rows with experts on the CPU carry that load and its spread, so take them as a rough order.
The first row is this page's own run of the split; [Several GPUs](SEVERAL-GPUS.md#which-is-faster) shows its own.
With a routing profile, one card wrote the reply at 93% of two cards' speed, since nearly every expert a token picks was already on the card.
Without one, the fewer layers' experts on the CPU, the faster: take the smallest `--n-cpu-moe` that fits, and leave the slots their default.

The default slots, measured on 2026-12-22 on one MI50 through ROCm with Qwen3.6-35B-A3B Q4_K_M (a 559-token prompt, 128 tokens, medians of 4 rounds): `--cpu-moe` alone put all 10,240 experts in slots and ran as the whole model on the card, 1683.1 tok/s for the prompt and 118.7 for the reply against 1683.6 and 118.6 without the flag, where `--cpu-moe --expert-cache 0` gave 31.9 and 14.3.
With `--kv-tokens 786432` beside them the slots held 6,568 experts and the reply came at 63.8 tok/s; `--expert-cache 8gb` gave 37.3 and `2gb` 18.4.

On the four MI50s above, Qwen3.8-Flash-Next Q8_0 with `--cpu-moe --expert-profile fn.routes` read a 512-token prompt at 747.0 tok/s and wrote the reply at 47.9 tok/s, against 288.3 and 37.9 with `--n-cpu-moe 2` and no profile.
The other setups, `--dtype int8` and a 16,384-token prompt are in the [benchmark record](benchmarks/moe-offload-flash-next-20261214.md).

## Options

| Flag | Default | Use it when |
|---|---|---|
| `--cpu-moe` | off | Keep the experts of every layer on the CPU. |
| `--n-cpu-moe N` | `0` | Keep the experts of the first `N` layers on the CPU; take the smallest `N` that fits. |
| `--expert-cache SIZE` | the card's free memory | Cap those experts' slots on the card at SIZE, such as `12gb`; `0` keeps them all on the CPU. |
| `--expert-profile PATH` | the model's `.routes` file, if any | Fill the slots with the most picked experts from the start. |
| `--expert-host SIZE` | what the host may still take, less a twentieth of it (at most 4 GiB) | Cap the host memory that keeps the experts read from the file, the most pulled first. |
| `--moe-stream-from N` | `0`, never | Copy those experts to the card for each prompt of at least `N` tokens, which pays only for long prompts; not with `--expert-cache`. |
| `--threads N` | `0`, the CPUs llmx may use | Set the CPU workers that run the experts. |

`llmx route-profile MODEL --file TEXT` writes a routing profile; `serve`, `chat`, `bench`, `logits` and `perplexity` take the same flags as `generate`.
Every flag is in [CLI](CLI.md) (Expert offload).

## Common problems

| What you see | What it means | What to do |
|---|---|---|
| `error: placement: the model does not fit the devices' free memory even without its KV, ...` | The layers left on the card do not fit it. | Keep more layers' experts on the CPU, up to `--cpu-moe`. |
| `error: --cpu-moe: the host holds ... expert bytes ..., but has ... bytes free; give the CPU fewer layers or add devices` | The experts kept on the CPU need more memory than the host has free. | Keep fewer layers' experts on the CPU with `--n-cpu-moe`, or add a routing profile, whose slots on the cards leave fewer experts for the host. |
| `error: --cpu-moe: a tensor group runs the experts it leaves on the CPU through device slots, and ...` | With `--tensor-width` the cards run those experts through expert slots alone, and the reason after "and" leaves them none. | Leave `--expert-cache 0` out, give the slots a size with `--expert-cache`, or use a layer split, `--device rocm:0,rocm:1 --cpu-moe`. |
| The reply is slow | The experts without a slot run on the CPU or are copied to the card for each token, since the card's free memory held few. | Use the smallest `--n-cpu-moe`, add a routing profile, or split the model over more cards. |

The first message is from the run with `--n-cpu-moe 2` on one MI50 and the second from `--cpu-moe` on four MI50s (A larger model over four GPUs, above); the third is quoted from the code, as no run above meets it.

How expert homes, slots and the host tier are built is in the design record [MOE-OFFLOAD](MOE-OFFLOAD.md).

Next: [Precision](DTYPES.md), which `--dtype` to use.
