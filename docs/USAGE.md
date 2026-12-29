# First run

This page takes you from an unpacked llmx to a conversation with a model in the terminal.
It downloads a small model, chats with it, generates from a prompt, and then points to the page for each next step.
To get llmx itself, see [Install](INSTALL.md).

## Download a model

```sh
model=$(./llmx pull Qwen/Qwen3-0.6B-GGUF:Q8_0)
```

On Windows, in PowerShell:

```powershell
$model = .\llmx.exe pull Qwen/Qwen3-0.6B-GGUF:Q8_0
```

```text
Resolving Qwen/Qwen3-0.6B-GGUF at main
Resolved commit 23749fefcc72300e3a2ad315e1317431b06b590a
Checking Qwen3-0.6B-Q8_0.gguf
Downloading Qwen3-0.6B-Q8_0.gguf (4 streams)
Qwen3-0.6B-Q8_0.gguf 328.3 MB of 639.4 MB (51.3%), 33.0 MB/s, ETA 0:09, 4 of 4 streams
Qwen3-0.6B-Q8_0.gguf 616.2 MB of 639.4 MB (96.4%), 25.7 MB/s, ETA 0:01, 4 of 4 streams
Verifying Qwen3-0.6B-Q8_0.gguf
Downloaded Qwen3-0.6B-Q8_0.gguf: 639.4 MB in 0:24, 27.0 MB/s average
Ready Qwen3-0.6B-Q8_0.gguf
```

`Qwen/Qwen3-0.6B-GGUF` is the Hugging Face repository and `Q8_0` the file in it; [Models](MODELS.md) says which file to take for your model and memory.
The progress goes to stderr, and the file's path alone to stdout, which is why `model=$(...)` catches it.
The file lands under `~/.cache/llmx` (`--cache-dir` moves it), a second `pull` of it checks the file and prints `Cached`, and an interrupted one resumes.

Everywhere below, a model is the path of a GGUF file, the first shard of a split GGUF, or a Hugging Face model directory.

## Chat in the terminal

```sh
./llmx chat "$model" --temp 0 -n 256
```

Type a line and press Enter; each line continues the same conversation.
Press Ctrl+C to quit; a new process starts a new conversation.
Here two lines were typed, `Name the capital of France in one word. /no_think` and `And of Italy? /no_think`:

```text
dtype: auto -> f16 (model declares bf16); cpu native: block-int16 (Q4/Q5/Q6/MXFP4 decode, wide K-quant and routed Q4/Q5/Q6 prompts), f16 (F8_E4M3), f32 (other products, routers)
Chat ready (type your message; Ctrl+C to quit)
<think>

</think>

France's capital is **Paris**.
<think>

</think>

Italy's capital is **Rome**.
```

Run on 2026-12-14 on an AMD Ryzen 7 5800X (CPU only), Windows 10, llmx 0.3.0 (`bd8fc268e`), with the two lines given on stdin and the output written to a file.
In a terminal the lines you type stay on screen and each reply is labelled.

The first line is the precision llmx chose ([CLI](CLI.md#precision)).
Qwen3 models think before they answer: `/no_think` at the end of a message turns that off for the turn, and the empty `<think>` block is what is left of it.
Without it the model writes its reasoning first, so give it a larger `-n`.

## Generate from a prompt

```sh
./llmx generate "$model" "The capital of France is" -n 32 --temp 0
```

```text
dtype: auto -> f16 (model declares bf16); cpu native: block-int16 (Q4/Q5/Q6/MXFP4 decode, wide K-quant and routed Q4/Q5/Q6 prompts), f16 (F8_E4M3), f32 (other products, routers)
pp: 5 tok, 36 ms, 139.42 tok/s
 Paris. The capital of France is also the capital of the Republic of France. The capital of France is also the capital of the European Union. The capital of
tg: 32 tok, 769 ms, 41.60 tok/s
```

Same machine and version as above, output written to a file.
`generate` continues raw text, so the model carries on the sentence until `-n` tokens.
`pp:` is the prompt, read at 139 tokens a second, and `tg:` the reply, written at 42.
Add `--chat` to send the prompt as one user message through the model's chat template, as `chat` does.
For a long prompt, `--file prompt.txt` takes it from a file.

## Run it on a GPU

Add `--device` with the GPU's backend and number.
Through Vulkan, with the same two lines typed:

```sh
./llmx chat "$model" --temp 0 -n 256 --device vulkan:0
```

```text
dtype: auto -> f16 (model declares bf16); vulkan:0 native: f16 (NVFP4 tile inputs, F8_E4M3), block-int16 (quantized rows and eligible tiles; TQ1_0/TQ2_0/IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ3_XXS/IQ2_S/IQ3_S/IQ4_NL/IQ4_XS rows on lookup-dot profiles), f32 (TQ1_0/TQ2_0/IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ3_XXS/IQ2_S/IQ3_S/IQ4_NL/IQ4_XS fallback, other products, routers)
Chat ready (type your message; Ctrl+C to quit)
<think>

</think>

France's capital is **Paris**.
<think>

</think>

Italy's capital is **Rome**.
```

Through ROCm:

```sh
./llmx chat "$model" --temp 0 -n 256 --device rocm:0
```

```text
dtype: auto -> f16 (model declares bf16); rocm:0 native: f16 (F16/F8_E4M3 tile inputs), block-int16 (Q8_0/Q4_K/Q5_K/Q6_K/Q5_0/Q5_1/Q4_0/Q4_1/IQ4_NL/MXFP4/NVFP4/Q2_K/Q3_K/IQ4_XS/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ1_S/IQ1_M/Q1_0/Q2_0 rows, and tiles on the 16-bit dot), f32 (F32 weights, BF16/F16/TQ1_0/TQ2_0/F8_E4M3 rows)
Chat ready (type your message; Ctrl+C to quit)
<think>

</think>

France's capital is **Paris**.
<think>

</think>

Italy's capital is **Rome**.
```

Run on 2026-12-14 on Linux with one AMD Instinct MI50, with the 0.3.0 release binary in the 0.3.0 `vulkan` and `rocm7` images.
The first line now names the device and what its products compute in, and the replies are the CPU's.
`vulkan:0` is the first GPU the Vulkan driver lists, `rocm:0` the first the ROCm runtime sees.
Without `--device` llmx runs on the CPU, and it never moves to the CPU by itself when a GPU fails: it stops with the reason.
What a GPU needs is in [Install](INSTALL.md#what-a-gpu-needs); choosing and checking a GPU is in [GPUs](GPUS.md).

## Options

These work for both `chat` and `generate`.

| Flag | Default | Use it when |
|---|---|---|
| `-n N`, `--max-tokens N` | 64 | Longer replies; a thinking model needs several hundred. |
| `--temp F` | 0.8 | `0` gives the same reply on every run. |
| `--seed N` | 0, a fixed state | Repeat a sampled run with another seed. |
| `--top-k N`, `--top-p F`, `--min-p F` | 40, 0.95, 0 | Narrow or widen sampling. |
| `--stop TEXT` | none | End the reply at a text; repeat it for several. |
| `--system TEXT` (`chat`) | `You are a helpful assistant.` | Give the assistant a role. |
| `--chat` (`generate`) | off | Send the prompt as a user message, not raw text. |
| `--device D` | `cpu` | Run on a GPU: `vulkan:0`, `rocm:0`. |
| `--threads N` | 0, as many as the CPU allows | Leave cores free for other work. |
| `--kv-tokens N` | the model's context | Less memory for a model with a long context. |
| `--verbose` | off | See the prompt's token count, its progress and execution details. |

`llmx chat --help` and `llmx generate --help` list the rest; every flag is in [CLI](CLI.md).

## Common problems

| What you see | What it means | What to do |
|---|---|---|
| `error: cannot open file: Qwen3-0.6B-Q8.gguf` | No file at that path. | Check the path; `pull` prints where it saved the model. |
| `error: not a GGUF file (bad magic)` | The path is not a model file, or the download is incomplete. | Give the `.gguf` file; run `pull` again to resume a download. |
| `error: pull: no GGUF file matches quant Q2_K` | The repository has no file of that type. | Look at the repository's files on Hugging Face and pick one it has. |
| `error: pull: ambiguous quant; select a file with --file:` | The repository has more than one model file of that type, or no model and several vision encoder or drafter files; those beside one model are left out on their own ([CLI](CLI.md#llmx-pull)). | Add `--file` with one of the names listed. |
| `error: inference: unsupported metadata general.architecture` | llmx does not run this model family. | See the families it runs in [Models](MODELS.md). |
| `error: --device vulkan: this build has no Vulkan backend (LLMX_HAS_BACKEND_VULKAN)` | The binary was built without Vulkan, such as with `build.bat`. | Use a release download, or build with `-DLLMX_HAS_BACKEND_VULKAN=ON` ([BUILD](BUILD.md)). |
| The reply stops mid-sentence | It reached `-n`, 64 tokens by default. | Raise `-n`. |
| The reply is only a long `<think>` block | A thinking model used the tokens on its reasoning. | Raise `-n`, or end the message with `/no_think` on Qwen3. |

Each message above is from a CPU build of `bd8fc268e` on Windows; more GPU messages are in [Install](INSTALL.md#common-problems).

## Where to go next

| To | Start with | Read |
|---|---|---|
| Pick a model and file that fits | `./llmx info "$model"` | [Models](MODELS.md) |
| Serve an API for apps and users | `./llmx serve "$model" --no-auth` | [Serving](SERVING.md) |
| Keep conversations between requests and restarts | `--host-cache-bytes`, `--disk-cache-keep` | [Conversation cache](CONVERSATION-CACHE.md) |
| Choose a GPU and see how fast it runs | `--device vulkan:0`, `./llmx bench --model "$model" --device rocm:0` | [GPUs](GPUS.md) |
| Run one model on several GPUs | `--device rocm:0,rocm:1`, `--tensor-width 2` | [Several GPUs](SEVERAL-GPUS.md) |
| Run a mixture-of-experts model larger than the GPU | `--cpu-moe`, `--n-cpu-moe N` | [MoE offload](EXPERT-OFFLOAD.md) |
| Trade exactness for speed | `--dtype int8` | [PRECISION](PRECISION.md) |
| Get the same text faster with drafts | `--drafter lookup` | [Faster replies](FASTER-REPLIES.md) |
| Send images to a model that reads them | `--mmproj FILE --image PATH` | [Images](IMAGES.md) |
| Measure speed and quality | `./llmx bench --model "$model"`, `./llmx perplexity` | [CLI](CLI.md#llmx-bench-with-a-model) |
| Look up any command or flag | `./llmx --help` | [CLI](CLI.md) |
