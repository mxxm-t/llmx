# llmx - Usage

This page walks through the common tasks, one command each.
Every command and flag is listed in [CLI](CLI.md); the server's HTTP routes are in [API](API.md).
Run `llmx --help`, or `llmx <command> --help`, for the same lists in the terminal.

## Install and first run

Download the archive for your system from the [releases page](https://github.com/mxxm-t/llmx/releases), or build it ([BUILD](BUILD.md)).
The CPU must be x86-64 with AVX2, FMA and F16C.
A GPU needs only its driver.
Every archive runs Vulkan GPUs; for ROCm take the Linux archive or, on Windows, `windows-x64-rocm.zip` ([RELEASE](RELEASE.md)).

```sh
model=$(./llmx pull Qwen/Qwen3-0.6B-GGUF:Q8_0)
./llmx chat "$model" -n 512
```

`pull` downloads the file and prints its path, so the second line can use it.
On Windows, in PowerShell:

```powershell
$model = .\llmx.exe pull Qwen/Qwen3-0.6B-GGUF:Q8_0
.\llmx.exe chat "$model" -n 512
```

A model is a GGUF file, the first shard of a GGUF set, or a Hugging Face model directory ([CLI](CLI.md), Global conventions).

## Generate text

```sh
./llmx generate model.gguf "The capital of France is" -n 64
```

The prompt is raw text, and the reply streams as it is generated.
Timing lines `pp:` and `tg:` follow it.
Add `--chat` to send the prompt as one user message through the model's chat template.
Use `--file prompt.txt` in place of the prompt for a long one.

Sampling defaults are temperature 0.8, top-k 40 and top-p 0.95.
`--temp 0` is greedy and gives the same text on every run.
`--seed N` makes a sampled run repeatable.
Details: [CLI](CLI.md), `llmx generate`.

## Chat in the terminal

```sh
./llmx chat model.gguf --temp 0 -n 256
```

Type a line and press Enter; each line continues the same conversation.
`--system "..."` sets the system message.
Press Ctrl+C to exit; a new process starts a new conversation.
Details: [CLI](CLI.md), `llmx chat`.

## Run on a GPU

```sh
./llmx chat model.gguf --device vulkan:0
./llmx chat model.gguf --device rocm:0
```

`--device cpu` is the default.
`vulkan:N` needs a Vulkan build, `rocm:N` a ROCm build ([VULKAN](VULKAN.md), [ROCM](ROCM.md)).
A build without the backend says so; it never falls back silently.
Details: [CLI](CLI.md), Device selection.

## Choose the precision

```sh
./llmx generate model.gguf "Hello" --dtype int8 --device vulkan:0
```

`--dtype auto`, the default, picks F16 on the supported CPU and GPUs.
`int8` is faster on some devices and less exact; it is never chosen for you.
The weights stay exact in every mode.
Details: [CLI](CLI.md), Precision, and [PRECISION](PRECISION.md).

## Serve an API

```sh
./llmx serve model.gguf --device vulkan:0 --no-auth
```

The server listens on `127.0.0.1:8080` and speaks the OpenAI chat and completion routes.
A UI or SDK written for such a server connects unchanged.
`--no-auth` is for a local test; otherwise give keys with `--api-key-file PATH` ([SERVER](SERVER.md), Authentication).

In a second terminal:

```sh
curl -N -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"Hi"}],"stream":true}' http://127.0.0.1:8080/v1/chat/completions
```

`--max-seqs` sets how many requests decode at once (default 16).
`--ctx-size` sets the most tokens one request may hold.
`/v1/health` shows the server's state and counters.

Routes and fields: [API](API.md).
Flags: [CLI](CLI.md), `llmx serve`.
How the server schedules requests: [SERVER](SERVER.md).
Running it for others: [SERVING](SERVING.md).

## Keep conversations between requests

```sh
./llmx serve model.gguf --host-cache-bytes 8g --disk-cache-bytes 100g --disk-cache-keep
```

A finished request's history stays on the device, then in host memory, then on disk, so a follow-up turn skips what it already read.
`--disk-cache-keep` keeps the disk entries for the next server.
Details: [CONVERSATION-CACHE](CONVERSATION-CACHE.md) and [CLI](CLI.md), `llmx serve`.

## Several devices

```sh
./llmx generate model.gguf "Hello" --device vulkan:0,vulkan:1
./llmx generate model.gguf "Hello" --device rocm:0,rocm:1 --tensor-width 2
```

A list of devices splits the model by layers, fitted to each device's free memory.
`--layer-shares 3,1` sets the proportions yourself.
`--tensor-width 2` splits every layer across pairs of devices instead.
Take a list alone to fit a model larger than one device; add `--tensor-width` for speed, on Vulkan or ROCm devices.
`N` in `vulkan:N` counts from 0 over the devices the Vulkan loader lists, in the order `vulkaninfo --summary` prints them, and in `rocm:N` over the devices the HIP runtime sees.
Details: [CLI](CLI.md), Several devices, and [MULTI-DEVICE](MULTI-DEVICE.md).

## Large mixture-of-experts models

```sh
./llmx generate Qwen3-30B-A3B-Q4_K_M.gguf "Hello" --device vulkan:0 --n-cpu-moe 12
```

This is for a model larger than the GPU's memory, which the load otherwise refuses as not fitting.
`--n-cpu-moe N` keeps the experts of the first `N` routed layers in host memory and runs them on the CPU.
`--cpu-moe` does that for every routed layer.
Everything else stays on the device.
Raise `N` until the load fits; `--cpu-moe` is the most it can offload.
It works over a device list too, but not with `--tensor-width`.

Once the experts are offloaded, slots on the device can run them there instead:

```sh
./llmx route-profile model.gguf --file corpus.txt
./llmx serve model.gguf --device rocm:0 --cpu-moe --expert-cache 8g
```

`route-profile` counts which experts a text picks and writes `model.routes` beside the model.
A load finds that file and fills the device slots with the most picked experts.
Details: [CLI](CLI.md), Expert offload, and [MOE-OFFLOAD](MOE-OFFLOAD.md).

## Faster decoding with drafts

```sh
./llmx generate model.gguf "Hello" --drafter lookup,embedded
```

A drafter proposes several tokens and one pass checks them.
The text is the same as without it.
`lookup` drafts from the text so far, `embedded` from the MTP block a file carries.
A drafter file beside the model works too.
Details: [CLI](CLI.md), `llmx generate`, and [SPECULATIVE](SPECULATIVE.md).

## Long prompts and memory

```sh
./llmx serve model.gguf --kv-tokens 131072 --cache-type-k f16 --cache-type-v f16
```

`--kv-tokens` is the KV cache's size in tokens; by default it fits the free memory.
The cache is stored as f16 unless you ask for `f32`.
`--yarn 4 --yarn-original-ctx 32k` stretches a Qwen3 model to 131072 tokens.
Details: [CLI](CLI.md), KV cache types and Rope scaling.

## Download models

```sh
./llmx pull Qwen/Qwen3-8B-GGUF:Q8_0
./llmx pull Qwen/Qwen3-0.6B
```

With a quant, `pull` fetches the matching GGUF file or shard set.
Without one, it fetches a safetensors model directory.
An interrupted pull resumes, and `HF_TOKEN` gives access to a gated model.
Details: [CLI](CLI.md), `llmx pull`.

## Inspect and convert files

```sh
./llmx info model.gguf
./llmx tokenize model.gguf "Hello world"
./llmx quantize model.json model.bin out.gguf q4_0
./llmx dequantize in.gguf out.json out.bin
```

`info` prints the metadata and tensors without loading the weights.
`quantize` writes Q8_0 or Q4_0 from raw F32 tensors; `dequantize` writes them back.
Details: [CLI](CLI.md), `llmx info` and `llmx quantize`.

## Measure speed and quality

```sh
./llmx bench --model model.gguf --device vulkan:0 -p 512 -n 128
./llmx perplexity model.gguf --file corpus.txt --ctx-size 512
```

`bench --model` times the prompt and decode rates of the path `generate` runs.
`perplexity` scores a text under the model.
`tools/server_load.py` measures a running server under load.
Details: [CLI](CLI.md), `llmx bench` with a model, `llmx perplexity` and Serving load.
