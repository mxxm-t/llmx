# Tuning

llmx chooses its settings from the hardware: how many CPU threads, how many prompt tokens go through one pass, how the weights are read and where a model's lookup table lives.
This page shows how to measure what a setup gives, for one user and for many, and which settings to try, with what each changed on a CPU and on a GPU.
The settings that change speed the most have their own pages: the precision ([Precision](DTYPES.md)), a drafter ([Faster replies](FASTER-REPLIES.md)) and more cards ([Several GPUs](SEVERAL-GPUS.md)).

## Measure one reply: `llmx bench`

`llmx bench --model` runs a model the way `generate` does, after a warm-up, and gives the speed of reading a prompt and of writing a reply:

```sh
./llmx bench --model Qwen3-0.6B-Q8_0.gguf -p 512 -n 128
```

```text
dtype: auto -> f16 (model declares bf16); cpu native: block-int16 (Q4/Q5/Q6/MXFP4 decode, wide K-quant and routed Q4/Q5/Q6 prompts), f16 (F8_E4M3), f32 (other products, routers)
load: auto; construct 0.00 s
bench: pp-synthetic512    342.18 +- 40.67 tok/s  (3 runs)
bench: pp-synthetic512 slices 1 (297.02 tok/s), 1 (353.60 tok/s), 1 (375.92 tok/s)
bench: tg128 @ d512     34.12 +- 2.20 tok/s  (3 runs)
matrix-paths: {"dtype":"f16","devices":[["f32"]],"kernels":[{"live":[],"took":{},"launches":{},"fallbacks":{}}]}
bench: pp-synthetic, tg-forced and draft-phase run fixed ids, not a text: kernel views, not a model speed
bench: tg-forced128     38.34 +- 1.57 tok/s  (3 runs)
```

- `pp-synthetic512` is the prompt speed: 512 prompt tokens, read 3 times (`-r` changes it), as the mean and its spread.
  The `slices` line says each prompt went through in one pass.
- `tg128 @ d512` is the reply speed: 128 tokens written after the 512-token prompt.
  This is the figure a user feels while a reply streams.
- `tg-forced128`, after the line that says so, is a view of the kernels on fixed tokens, not a model speed.
- `dtype:` and `matrix-paths:` say what precision and kernels ran, and `load:` how the weights were read (Reading the weights, below).

Without `-p` and `-n`, the prompt and the reply are 64 tokens each.
`--file PATH` reads the prompt from your own text, and `--depth N` measures after a history of `N` tokens, as a long chat has.

Run on 2026-12-14 on Windows with a Ryzen 7 5800X (8 cores, 16 threads), llmx `0.3.0+gcdaafae01e58`, apart from the rounds of the tables of CPU threads and Prompt chunk, which `bd8fc268e` ran.
Other programs used the PC at 6 to 91% of its CPU through the runs on this page, so the CPU figures move by several percent between runs; compare settings within one session and run each more than once.

On a GPU, the same command with `--device`:

```sh
./llmx bench --model Qwen3.5-9B-Q4_K_M.gguf --device rocm:0 -p 2048 -n 128
```

```text
dtype: auto -> f16 (model declares bf16); rocm:0 native: f16 (F16/F8_E4M3 tile inputs), block-int16 (Q8_0/Q4_K/Q5_K/Q6_K/Q5_0/Q5_1/Q4_0/Q4_1/IQ4_NL/MXFP4/NVFP4/Q2_K/Q3_K/IQ4_XS/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ1_S/IQ1_M/Q1_0/Q2_0 rows, and tiles on the 16-bit dot), f32 (F32 weights, BF16/F16/TQ1_0/TQ2_0/F8_E4M3 rows)
load: auto, 5.23 GiB read from 1 file buffered; construct 0.01 s, read 4.70 s, upload 0.27 s (5.23 GiB copied from the reads), waiting for reads 4.44 s
bench: pp-synthetic2048    954.69 +- 7.38 tok/s  (3 runs)
bench: pp-synthetic2048 slices 1 (962.17 tok/s), 1 (954.50 tok/s), 1 (947.41 tok/s)
bench: tg128 @ d2048     87.77 +- 0.29 tok/s  (3 runs)
matrix-paths: {"dtype":"f16","devices":[["block-int16"]],"kernels":[{"live":["rows_place:0","rows_place:1","rows_place:2","rows_place:3","rows_place:4","rows_staged:0","rows_staged:1","rows_staged:2","rows_staged:3","rows_staged:4","prompt_tile:0","prompt_tile:1","prompt_tile:2","prompt_tile:3","prompt_tile:4","prompt_tile:5","repack:0","repack:1","moe_route:0","moe_route:1","moe_up:0","moe_down:0","moe_down:1","moe_down:2","moe_grouped:0","attention_tile:0","attention_tile:1","attention_tile:2","hyper_mix:0","hyper_mix:1","hyper_mix:2","hyper_join:0","select_kv:0","select_kv:1","index_scores:0","index_scores:1","dense_columns:0","dense_group:0","dense_group:1","dense_group:2","dense_group:3","routed_rows:0","routed_rows:1","routed_rows:2","routed_rows:3","routed_rows:4","routed_rows:5","routed_rows:6","routed_rows:7","kv_scores:0","sparse_rows:0","sparse_rows:1","sparse_rows:2","sparse_rows:3","sparse_rows:4","sparse_values:0","sparse_values:1","sparse_values:2","sparse_values:3","sparse_vec:0","sparse_vec:1","sparse_vec:2","sparse_vec:3","sparse_vec:4","rows_half:0","rows_half:2","rows_steps:1","rows_steps:2","rows_steps:5","rows_columns:0","rows_columns:1","rows_columns:2","rows_columns:3","exact_columns:0","exact_columns:1","exact_columns:2","conv_rows:0","routed_glu:0","routed_glu:1","route_step:0","route_step:1","expert_slots:0"],"took":{"attention_tile:0":64},"launches":{"attention_tile:0 llmx_attention_tile256_gfx906":64},"fallbacks":{}}]}
bench: pp-synthetic, tg-forced and draft-phase run fixed ids, not a text: kernel views, not a model speed
bench: tg-forced128     88.73 +- 0.19 tok/s  (3 runs)
```

Run on 2026-12-14 on Linux with one AMD Instinct MI50 (32 GB), with llmx `0.3.0+g042e6c4a1824` in the 0.3.0 `rocm7` image.
No other process used the card; the host ran other jobs, logged every 5 seconds: for the two `bench` runs a load average of 19 to 21 on its 16 threads, with 5 to 9 threads busy and other processes using 1.5 threads on average and at most 3.1, and for the `server_load.py` runs a load average of 32 to 36, with 6 to 13 threads busy and other processes using 10.5 threads on average and at most 12.3.
The GPU runs on this page are single runs on that card, a rough guide; the release's measured speeds are in the [0.3.0 benchmark record](benchmarks/release-0.3.0.md).

## Measure many users: `tools/server_load.py`

`tools/server_load.py` sends streaming requests to a running server, first from 1 user, then from more at once, and prints one row per level.
It needs Python alone.
Against a server of the same model on the same card, started as `./llmx serve Qwen3.5-9B-Q4_K_M.gguf --device rocm:0 --host 0.0.0.0 --no-auth` in a container (`--host 0.0.0.0` lets the published port reach it):

```sh
python3 tools/server_load.py --url http://127.0.0.1:8080 --concurrency 1 2 4 8 16 --input-len 512 --output-len 128
```

```text
workload: prompts of 512 tokens; 128 tokens a reply, end of text ignored; greedy; seed 0
prompts: counted by the server's tokenize route: every word one token, 0 more a prompt
api         conc     tok/s    req/s   ttft p50   ttft p99    itl p50    itl p99 all tok/s  ttft mean   ttft p90  tpot mean   tpot p50   tpot p99    e2e p50    e2e p99     in    out  done fail short reused
llmx           1      61.6     0.48    596.9 ms    596.9 ms    11.41 ms    20.42 ms     307.8    596.9 ms    596.9 ms    11.67 ms    11.67 ms    11.67 ms   2078.7 ms   2078.7 ms  512.0  128.0     1    0     0    0.0
llmx           2      82.0     0.64   1095.8 ms   1153.7 ms    15.38 ms    29.77 ms     409.9   1095.8 ms   1143.1 ms    15.93 ms    15.93 ms    16.36 ms   3118.7 ms   3121.8 ms  512.0  128.0     2    0     0    0.0
llmx           4      85.2     0.67   1750.6 ms   3681.1 ms    22.32 ms   123.86 ms     426.2   2065.6 ms   3310.4 ms    26.66 ms    28.53 ms    31.58 ms   5373.8 ms   5993.9 ms  512.0  128.0     4    0     0    0.0
llmx           8      80.5     0.63   4367.9 ms   8864.7 ms    41.51 ms   467.30 ms     402.6   4560.8 ms   8040.2 ms    50.49 ms    55.69 ms    60.10 ms  11655.8 ms  12703.8 ms  512.0  128.0     8    0     0    0.0
llmx          16      83.7     0.65  12566.0 ms  19259.4 ms    44.40 ms   467.22 ms     418.3  11129.7 ms  18644.8 ms    56.87 ms    51.00 ms    78.84 ms  19343.7 ms  24469.3 ms  512.0  128.0    16    0     0    0.0
```

Each request sends its own 512-token prompt and gets exactly 128 tokens back, and every level runs twice; the row is the better round.
The columns to read first:

| Column | What it is |
|---|---|
| `tok/s` | Output tokens a second over all users. |
| `ttft p50`, `p99` | Time to the first token, at the median and for the slowest request in a hundred. |
| `itl p50`, `p99` | Time between two tokens of a reply, which a user sees as the reply's pace. |
| `all tok/s` | Prompt and output tokens a second together. |
| `done`, `fail` | Requests that finished and that failed; a failed one prints its reason below the table. |

Here one user got 128 tokens in 2.1 s.
With 2 users the card wrote 82.0 tokens a second in all, and from 4 users on it stayed near that while the time to the first token grew with every user.
With short prompts in place of `--input-len`, the same server wrote 65.4 tok/s for 1 user, 156.6 for 4 and 170.1 for 8.
So what a server gives depends on the prompts: measure with prompts as long as your users send; `--input-len-range LO:HI` mixes lengths, and `--rate R` sends requests at a fixed rate in place of fixed users.
For such a level, start the server with `--max-queue` at least `--num-prompts`, since it refuses requests past its queue.
Every flag is in [CLI](CLI.md#serving-load-toolsserver_loadpy).

## CPU threads

Without `--threads`, llmx starts one worker for each CPU the process may use, up to 64, and fewer in a container limited to fewer CPUs.
Reading a prompt and writing a reply can each be faster at another count.
On the PC above, three rounds of `bench` at the automatic 16 threads and at `--threads 8`:

| `--threads` | Prompt, tok/s | Reply, tok/s |
|---|---|---|
| automatic (16) | 429.42, 425.84, 447.78 | 35.51, 38.68, 36.81 |
| 8 | 320.26, 332.03, 338.93 | 39.99, 40.45, 42.43 |

The prompt was faster on all 16 threads and the reply on the 8 cores.
`generate`, `chat` and `perplexity` take both: `--threads` for the reply and `--threads-batch` (`-tb`) for the prompt, and `--verbose` prints the count each phase used:

```sh
./llmx generate Qwen3-0.6B-Q8_0.gguf --file prose.txt -n 128 --temp 0 --threads 8 --threads-batch 16 --verbose
```

```text
Reading model metadata...
Loading tensor data: 100%
Preparing model...
dtype: auto -> f16 (model declares bf16); cpu native: block-int16 (Q4/Q5/Q6/MXFP4 decode, wide K-quant and routed Q4/Q5/Q6 prompts), f16 (F8_E4M3), f32 (other products, routers)
load: auto; construct 0.00 s
threads: prefill 16
Processing 19 prompt tokens...
prompt tokens: 19
pp: 19 tok, 63 ms, 303.70 tok/s
prefill: 1 slices
threads: decode 8
Generating...
Hash tables are data structures that store and retrieve data from a set of indexed positions. Each position in the hash table can store a value. The hash function maps the key to an index in the hash table. The hash table is implemented using a linked list to store the values. The hash function is a simple one, such as the one that maps the key to the index in the hash table. The hash table is implemented using a linked list to store the values. The hash function is a simple one, such as the one that maps the key to the index in the hash table. The hash table is implemented using a linked list to
tg: 128 tok, 2888 ms, 44.32 tok/s
kv: allocated 29360128 bytes, peak 29360128 bytes, used 16744448 bytes
ahead: 0 passes recorded ahead, 0 abandoned
ids: 6370,12632,525,821,14389,429,3553,323,17179,821,504,264,738,315,30581,9892,13,8886,2309,304,279,5175,1965,646,3553,264,897,13,576,5175,729,14043,279,1376,311,458,1922,304,279,5175,1965,13,576,5175,1965,374,11537,1667,264,10592,1140,311,3553,279,2750,13,576,5175,729,374,264,4285,825,11,1741,438,279,825,429,14043,279,1376,311,279,1922,304,279,5175,1965,13,576,5175,1965,374,11537,1667,264,10592,1140,311,3553,279,2750,13,576,5175,729,374,264,4285,825,11,1741,438,279,825,429,14043,279,1376,311,279,1922,304,279,5175,1965,13,576,5175,1965,374,11537,1667,264,10592,1140,311
matrix-paths: {"dtype":"f16","devices":[["f32"]],"kernels":[{"live":[],"took":{},"launches":{},"fallbacks":{}}]}
```

`prose.txt` is the one-line prompt of [Faster replies](FASTER-REPLIES.md#the-prompts).
`bench` and `serve` take `--threads` alone, for both phases, so measure each count with `bench` and give the pair to `generate` or `chat`, and to `serve` the count that suits its users: long prompts or long replies.
On a GPU that runs every layer, the CPU runs no part of the model and the thread counts change nothing.

## Prompt chunk: `--ubatch`

`--ubatch` is how many prompt tokens go through one pass.
Without it, a command reads up to 512 tokens a pass on the CPU, and on an MI50 through ROCm up to 8192, so the 2048-token prompt above went through in one pass.
Smaller chunks read a prompt slower:

| Device | `--ubatch` | Passes a prompt | Prompt, tok/s |
|---|---|---|---|
| CPU, 512 tokens | default (512) | 1 | 429.42, 425.84, 447.78 |
| CPU, 512 tokens | 64 | 8 | 369.47, 361.31, 393.66 |
| MI50, 2048 tokens | default | 1 | 962.17, 954.50, 947.41 |
| MI50, 2048 tokens | 512 | 4 | 933.66, 933.41, 933.21 |

The server keeps 512 unless it is given, since it reads prompts in slices between the steps of the replies it is writing.
A smaller `--ubatch` there shortens the pause running replies see while a long prompt arrives, and a larger one reads prompts faster.
Change it only for prompts much longer than 512 tokens, and measure with `server_load.py` both ways.

## Reading the weights: `--load-mode`

`--load-mode` says how the weights come off the disk; the model is the same, bit for bit, in every mode.

| Mode | What it does | Use it when |
|---|---|---|
| `auto` (default) | On a GPU, reads the file in large reads on several threads while the card copies; on the CPU, maps the file. | Almost always. |
| `mapped` | Maps the file and copies what a GPU takes out of the mapping. | Comparing a slow load against `auto`. |
| `direct` | Reads around the system's file cache, into llmx's own memory. | A cold start from a disk whose mapped reads are slow, such as ZFS. |

`bench` always prints how the load went:

```sh
./llmx bench --model Qwen3-0.6B-Q8_0.gguf -p 512 -n 128 --load-mode direct
```

```text
dtype: auto -> f16 (model declares bf16); cpu native: block-int16 (Q4/Q5/Q6/MXFP4 decode, wide K-quant and routed Q4/Q5/Q6 prompts), f16 (F8_E4M3), f32 (other products, routers)
load: direct, 0.59 GiB read from 1 file direct; construct 0.00 s, read 0.10 s, upload 0.00 s, waiting for reads 0.09 s
bench: pp-synthetic512    383.57 +- 23.55 tok/s  (3 runs)
bench: pp-synthetic512 slices 1 (387.64 tok/s), 1 (404.82 tok/s), 1 (358.25 tok/s)
bench: tg128 @ d512     15.40 +- 2.75 tok/s  (3 runs)
matrix-paths: {"dtype":"f16","devices":[["f32"]],"kernels":[{"live":[],"took":{},"launches":{},"fallbacks":{}}]}
bench: pp-synthetic, tg-forced and draft-phase run fixed ids, not a text: kernel views, not a model speed
bench: tg-forced128     13.51 +- 1.11 tok/s  (3 runs)
```

The `load:` line gives the bytes read and where the time went.
On the shared host above, the loads of the same 5.23 GiB file read for 2.60 to 2.93 s, as its disk and file cache allowed, and uploaded to the card in 0.22 to 0.45 s.
A start that is slow in `read` is waiting for the disk; one slow in `upload` is waiting for the card.

## Lookup tables: `--lookup-storage`

Qwen3.8-Flash-Next and Qwen4 files carry a large lookup table beside their layers, read a few rows at a time.
`--lookup-storage` says where it lives:

| Storage | Where the table is | Use it when |
|---|---|---|
| `auto` (default) | In system memory where it fits with a tenth to spare, else on the cards where it fits beside the cache, else read from the file. | Almost always. |
| `device` | On the cards that run its layers; the cache shrinks to make room, and the load is refused where it cannot fit. | The cards have room to spare. |
| `host` | In system memory, read from the file once at load; each pass copies its rows to the cards. | The cards' memory should go to the cache, and the system memory holds the table. |
| `file` | Read from the model file, only the rows each pass needs. | Neither the cards nor the system memory have room for it. |

With `--verbose`, and always in `bench --model`, a line after the `load:` line gives a table read into system memory and how long reading it took.
On two MI50s, Qwen4-35B-A3B Q8_0 at `--dtype int8` and tensor width 2 keeps its 20.27 GiB table in system memory under `auto`, and reads it from the file under `file`:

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

Here the table read from the file costs neither prompt nor reply speed, takes 16.87 GiB less system memory and reads the files 17.29 s sooner, so `file` is the choice where system memory is short; the figures are one load each (llmx 0.3.0+gf9effbcde, ROCm, 2026-12-17).
A model without a table refuses the setting:

```sh
./llmx bench --model Qwen3-0.6B-Q8_0.gguf -p 512 -n 128 --lookup-storage host
```

```text
error: --lookup-storage host: the model has no lookup tables
```

How `auto` chooses, and what each storage costs, is in [CLI](CLI.md#bounded-lookup-tables---lookup-storage).

## Kernels: `--kernels`

On a GPU llmx runs faster kernels for many shapes, listed in [KERNELS](KERNELS.md) for ROCm and CUDA, which give the same bits as the generic kernels every card has.
`--kernels generic` runs the generic ones, to check a problem against the reference:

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

Here the default read the prompt at 954.69 tok/s and wrote at 87.77, against 954.12 and 89.27 with the generic kernels, on different cards at different times, so the few percent between them is the spread of single runs on a shared host and not a difference in the kernels.
Keep the default; there is nothing to tune.
`--numerics relaxed` allows kernels that add in another order where a device has them, which are not bit for bit the same; it is off by default ([Precision](DTYPES.md)).

## Options

| Flag | Default | Use it when |
|---|---|---|
| `--threads N`, `-t N` | one a usable CPU, up to 64 | The CPU writes replies faster at another count. |
| `--threads-batch N`, `-tb N` | `--threads` | The CPU reads prompts faster at another count (`generate`, `chat`, `perplexity`). |
| `--ubatch N` | 512 on the CPU and in `serve`; up to 8192 on an MI50 | Long prompts in a server: larger reads them faster, smaller keeps replies smooth. |
| `--load-mode auto\|mapped\|direct` | `auto` | Slow cold starts from ZFS: `direct`. |
| `--lookup-storage auto\|device\|file\|host` | `auto` | A model with a lookup table: keep the cards' memory for the cache with `file` or `host`. |
| `--kernels default\|generic` | `default` | Checking a problem against the generic kernels. |
| `--numerics exact\|relaxed` | `exact` | Trying the reordered kernels, which are not bit for bit the same. |

## Common problems

| What you see | What it means | What to do |
|---|---|---|
| `error: unknown flag: --threads-batch` from `bench` | `bench` sets one thread count for both phases. | Measure each count with `--threads`, then give `generate` or `chat` both. |
| The figures differ from run to run | Other programs share the CPU, or the card is still warming up. | Run each setting several times in one session, and `-r` more repeats; compare figures only within one session. |
| `bench` is fast but users see slow replies | `bench` measures one request; a server shares the card among all of them. | Measure with `server_load.py` at your users' count and prompt length. |

Next: [Troubleshooting](TROUBLESHOOTING.md), for messages and what to do about them.
Every flag is described in [CLI](CLI.md).
