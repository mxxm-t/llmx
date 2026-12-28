# Models

llmx runs a model from a GGUF file, or from a Hugging Face safetensors directory of a dense Qwen3 or Qwen 3.5 model.
This page says which model families run on which device, which file of a model to download, how to see what a file holds, and what the messages mean when a file does not run.

## See what a file holds

`llmx info` reads a file's header, not its weights, so it answers at once even for a large model:

```sh
./llmx info "$model" > info.txt
head -11 info.txt
awk '/^Tensor list/ {t = 1; next} t {print $1}' info.txt | sort | uniq -c
```

```text
File: C:\llmx-kv\models\models--Qwen--Qwen3-0.6B-GGUF\snapshots\23749fefcc72300e3a2ad315e1317431b06b590a\Qwen3-0.6B-Q8_0.gguf
Tensors: 310
Metadata: 28 entries
  general.architecture = "qwen3"
  general.type = "model"
  general.name = "Qwen3 0.6B Instruct"
  general.finetune = "Instruct"
  general.basename = "Qwen3"
  general.size_label = "0.6B"
  qwen3.block_count = 28
  qwen3.context_length = 40960
    113 F32
    197 Q8_0
```

Run on 2026-12-14 on Windows, llmx 0.3.0 (`bd8fc268e`), on the file [First run](USAGE.md) downloads.
`general.architecture` is the family, which the table below looks up, and `context_length` the longest conversation the model was trained for.
The counts are the weight types the file holds: here 197 matrices in Q8_0 and 113 small tensors, the norms, in F32.
Each type must be one the device runs (Weight types, below).

## Model families

| Architecture | Models | CPU | Vulkan | ROCm | `llmx serve` |
|---|---|---|---|---|---|
| `qwen3` | Qwen3 0.6B to 32B | Supported | Supported | Supported | Supported |
| `qwen3moe` | Qwen3-30B-A3B | Supported | Supported | Supported | Supported |
| `qwen35` | Qwen3.5 0.8B to 9B, Qwen3.6-27B, Qwen3.8-27B | Supported | Supported | Supported | Supported |
| `qwen35moe` | Qwen3.6-35B-A3B | Supported | Supported | Supported | Supported |
| `qwen4exp` | Qwen3.8-Flash-Next, Qwen4 and Qwen4-MoE such as Qwen4-35B-A3B | In development | Supported | Supported | Supported |
| `deepseek41` | DeepSeek-V4.1-Flash-1017 | In development | Supported | Supported | Supported |
| `inkling2_loop` | Inkling-2-Mini | Supported | Supported | Supported | Supported |
| `minimax-m3` | MiniMax-M3.1-Flash | Supported | In development | In development | Supported |
| `sensenova_loop` | SenseNova-Loop-9B | Supported | In development | In development | Untested |
| `nemochonk` | Mistral 5 Nano (Preview), Mistral 5 Flash (Preview) | Supported | In development | Supported (Nano) | Untested |

CUDA is in development for the first four families, `deepseek41` and Mistral 5 Nano ([CUDA](CUDA.md)).
Every family serves follow-up turns from the [conversation cache](CONVERSATION-CACHE.md).
Image input (`--mmproj`) works with `qwen35`, `qwen35moe`, `qwen4exp` and Inkling-2-Mini on the CPU, Vulkan and ROCm, with Mistral 5 Nano and Flash where their text runs, the published Nano file measured on the CPU and on four MI50s under ROCm and a tiny test model on the CPU and through Vulkan on a Radeon VII, and with DeepSeek-V4.1-Flash's `-vl` files on Vulkan and ROCm ([Images](IMAGES.md)).

## Which file to download

A model's GGUF repository on Hugging Face holds the same model at several weight types, one file or one shard set each.
`llmx pull OWNER/REPO:TYPE` takes the one you name, and `llmx pull OWNER/REPO` without a type takes the safetensors directory.

| Type in the file name | Memory per billion parameters | Use it when |
|---|---|---|
| `BF16`, `F16` | about 2 GB | You want the model exactly as trained and have the memory. |
| `Q8_0` | about 1.1 GB | You want results very close to BF16 at about half the memory. A good first choice. |
| `Q6_K`, `Q5_K_M` | about 0.8 and 0.7 GB | Close to Q8_0 in a little less memory. |
| `Q4_K_M` | about 0.6 GB | The model does not fit at Q8_0; quality drops a little. |
| `Q3_K`, `Q2_K`, `IQ` types | less | Only to fit a very large model; quality drops clearly. |

The weights take at least the file's size in device memory, and the conversation memory (KV) comes on top; `llmx serve` gives it what is left by default.
When a model does not fit, use a smaller type, add GPUs to `--device` ([Several GPUs](SEVERAL-GPUS.md)), or for a mixture-of-experts model keep its experts in system memory with `--cpu-moe` ([MoE offload](EXPERT-OFFLOAD.md)).
`--dtype` picks the precision llmx computes in, apart from the file's type ([Precision](DTYPES.md)).

## Notes by family

- **Qwen3, Qwen 3.5, Qwen3.6, Qwen3.8-27B:** the GGUF files Qwen and the usual converters publish run as they are, and so do the safetensors directories of the dense models, plain or quantized by AWQ, GPTQ, compressed-tensors or FP8.
  Qwen 3.5 files that carry an MTP block draft with it under `--drafter embedded` ([Faster replies](FASTER-REPLIES.md)).
- **Qwen3.8-Flash-Next and Qwen4:** Qwen4-35B-A3B files made for llmx are at [mxxm-t/Qwen4-35B-A3B-GGUF](https://huggingface.co/mxxm-t/Qwen4-35B-A3B-GGUF), `llmx pull mxxm-t/Qwen4-35B-A3B-GGUF:Q4_K_M`.
  These models carry a large lookup table, and the load chooses whether it lives on the GPUs, in system memory or in the file, read row by row (`--lookup-storage`, [CLI](CLI.md#bounded-lookup-tables---lookup-storage)).
  Qwen4-35B-A3B drafts with the MTP head Unsloth publishes beside its files, given as `--drafter FILE`.
  Qwen4-35B-A3B reads images with the `mmproj-BF16.gguf` Unsloth publishes beside its files, given as `--mmproj FILE` ([Images](IMAGES.md)).
- **DeepSeek-V4.1-Flash-1017:** Unsloth's files store their Engram table as MXFP8, a type llmx does not read, and are refused.
  Its DFly2 drafter is at [mxxm-t/DeepSeek-V4.1-Flash-DFly2-GGUF](https://huggingface.co/mxxm-t/DeepSeek-V4.1-Flash-DFly2-GGUF).
- **Inkling-2-Mini:** the files in Unsloth's `Mainline_Support` folder and ggml-org's Q8_0 file run; Unsloth's root-folder layout is refused.
- **MiniMax-M3.1-Flash:** Unsloth's files run as published; it has no tensor split (`--tensor-width` above 1 is refused) and no image input.
- **SenseNova-Loop-9B:** the GGUF files of `sensenova/SenseNova-Loop-9B-GGUF` run on the CPU; its safetensors directory does not load.
- **Mistral 5 Nano and Flash (Preview):** ggml-org's MXFP4 files run: Nano's one file (`ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF`) on the CPU and ROCm, and Flash's three shards (`ggml-org/NemoChonk-Flash-422B-A24B-Preview-GGUF`) on the CPU.
  `serve` reads their tool calls and their reasoning ([SERVER](SERVER.md), Tool calls).
  Nano's file carries an MTP block, which drafts under `--drafter embedded` ([Faster replies](FASTER-REPLIES.md)).
  On Vulkan, Nano's file runs over four MI50s with the same greedy text as on ROCm, but far slower, and it is not yet held to its reference there.

## Weight types

| Weight type | CPU | Vulkan | ROCm | CUDA (in development) |
|---|---|---|---|---|
| `F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q4_K`, `Q5_0`, `Q5_1`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_NL`, `MXFP4` | Supported | Supported | Supported | Supported |
| `NVFP4`, `Q1_0`, `Q2_0`, `Q2_K`, `Q3_K`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS` | Supported | Supported | Supported | Supported |
| `TQ1_0`, `TQ2_0` | Supported | Supported | Supported | Supported |
| `F8_E4M3` (FP8 directories and files) | Supported | Supported | Supported | Supported |

A file named `Q4_K_M` or `Q5_K_M` mixes K types from the table, and `UD-` files mix several.
A weight a device cannot run is refused at load, never moved to the CPU by itself.
On Vulkan, MXFP4 needs a device with double-precision support ([VULKAN](VULKAN.md)).
ROCm runs the `TQ` types at exact F32 for every `--dtype`.
`llmx quantize` writes Q8_0 and Q4_0 from raw F32 tensors ([CLI](CLI.md#llmx-quantize)).

## Options

| Flag | Default | Use it when |
|---|---|---|
| `--lookup-storage auto\|device\|file\|host` | `auto` | A model with a lookup table, such as Qwen3.8-Flash-Next and Qwen4: choose where the table lives. |
| `--load-mode auto\|mapped\|direct` | `auto` | `direct` can load a large model faster from some file systems ([CLI](CLI.md#reading-the-weights---load-mode)). |
| `--chat-template-file PATH` | the file's template | The file's chat template is wrong or missing. |
| `--mmproj PATH` | none | Send images to a model that reads them ([Images](IMAGES.md)). |
| `--drafter FILE` | none | Draft with a drafter file made for the model ([Faster replies](FASTER-REPLIES.md)). |

## Common problems

| What you see | What it means | What to do |
|---|---|---|
| `error: inference: unsupported metadata general.architecture` | The file's family is not one in the table above. | Check `general.architecture` with `llmx info`; pick a supported model. |
| `inference: PART needs tensor NAME of type TYPE, which the backend of device N does not support` | That GPU backend cannot run one of the file's weight types. | Take another type of the same model, or another device (Weight types, above). |
| `GGUF: tensor NAME has unsupported tensor type N` | The file holds a weight type llmx does not read at all. | Take another file of the model. |
| `error: pull: no GGUF file matches quant Q2_K` | The repository has no file of that type. | Look at the repository's file list and name a type it has. |
| `placement: the model does not fit the devices' free memory even without its KV, ...` | The weights alone are larger than the devices' memory. | A smaller type, more GPUs, or `--cpu-moe` ([Serving](SERVING.md#common-problems)). |

The `error:` lines are from a CPU build of `bd8fc268e` on Windows; the others are quoted from the code, with the names it fills in shown in capitals.

Next: [GPUs](GPUS.md), to run the model on a graphics card.
