# llmx - command line reference

This page lists every command and every flag of the `llmx` binary.
For a task-by-task guide with copy-ready commands, start with [USAGE](USAGE.md).
The HTTP routes of `llmx serve` are in [API](API.md).

All commands take the form `llmx <command> [args...] [flags...]`.
Run `llmx --help` for the grouped command overview, or `llmx <command> --help` for that command's options, defaults and example.
`-h` is equivalent.
Help needs no model, device or network connection.

```powershell
.\llmx.exe --help
.\llmx.exe chat --help
.\llmx.exe serve --help
```

Each command's section ends with the flags it takes; the [Option reference](#option-reference) gives each flag's short form, default and meaning once.

## Global conventions

Here, model commands are `generate`, `chat`, `logits`, `perplexity`, `route-profile`, `serve` and `bench --model`.
Spelling pairs are interchangeable.
The older `--p`, `--n` and `--r` spellings remain accepted by `bench` for prompt tokens, decode tokens and repeats; the preferred spellings are `-p`/`--prompt-tokens`, `-n`/`--decode-tokens` and `-r`/`--repeats`.
The former sampler spellings `--topk` and `--topp` also remain accepted as aliases for `--top-k` and `--top-p`.

- A model file is a GGUF v3 container (see `docs/src/format-gguf.md`).
  `generate`, `chat`, `logits`, `perplexity`, `bench --model`, `serve`, `info`, `tokenize` and `detokenize` also take a Hugging Face model directory (`config.json`, `*.safetensors` with or without `model.safetensors.index.json`, `tokenizer.json`, `tokenizer_config.json`), read as the GGUF file the converter writes from it would be; today dense Qwen3 and dense Qwen 3.5 and 3.6 (`Qwen3_5ForConditionalGeneration`, its text model only, the vision tower left unread) in F32, F16 or BF16 (`docs/src/inference-directory.md`).
  `quantize` and `dequantize`, a `--drafter` file and an `--mmproj` file stay GGUF only.
- Every command that reads a model's tokenizer refuses a file that names a `tokenizer.ggml.model` other than `gpt2` or a `tokenizer.ggml.pre` other than `qwen2`, `qwen35`, `joyai-llm`, `minimax-m2` or `inkling2`, the byte-level BPE with Qwen2, Qwen3.5, DeepSeek-V4.1, MiniMax-M3.1 and o200k (Inkling-2) pretokenization that llmx implements.
  A key the file omits is not checked.
- Text arguments containing spaces must be quoted so they arrive as one argv element (`"The capital of France is"`).
- Token ids in `detokenize` and in a `logits --then-ids` file are separated by commas or any whitespace.
  Any other character, or an id outside the vocabulary, is refused.
- `--threads` omitted or zero takes the CPU backend's automatic count, including in `bench` and `serve`: the CPUs the process may use, from its hardware threads, its affinity and its CPU quota ([Threads](#threads-generation-vs-prefill)).
  Specify a positive count for matched performance comparisons.

Explicit help exits successfully and prints to stdout.
Running without arguments prints the overview and exits with status 1.
Help is recognized immediately after the command, without other arguments.
Positional text remains text in commands such as `tokenize`, `logits` and `perplexity`; `generate` still rejects unrecognized arguments beginning with a dash.

A usage error prints the command's page on stderr, or the overview for `--help` or `--version` followed by anything, then `error:` and the reason, and exits with status 2.
That is a missing or extra argument, an unknown flag, a flag without its value, a number out of its form or range, or a flag or argument the command would ignore or overwrite, and it includes `serve` and `pull` without arguments.
A flag that takes a value is given once: a repeat in either spelling is refused.
A switch may repeat in the same spelling, but mixing its short and long spelling is refused.
So are `--cpu-moe` and `--n-cpu-moe` together.
An empty value that would read as the flag not given is refused as well: `--stop`, `--then-ids`, `--layer-shares`, `bench --model`, `pull --file` and `pull --cache-dir`.
Numbers are decimal and within the flag's range, and a whole number is digits only, with no sign, space, base prefix or fraction.
An unknown command prints `unknown command:` and exits with status 2.
Any other failure, such as a file that cannot be read, prints `error:` and exits with status 1.

A `SIZE` is a whole number of bytes, or a number followed by one unit, in powers of 1024 and in any case: `b`, `k` (`kb`, `kib`), `m` (`mb`, `mib`), `g` (`gb`, `gib`) or `t` (`tb`, `tib`).
So `4g`, `4gb`, `4GiB`, `4096mb` and `4294967296` are the same size.
A decimal fraction is read exactly and only after a unit, and the result must be a whole number of bytes: `1.5g` is taken, `0.1g` and a bare `1.5` are refused, as are a sign, a space, a hexadecimal or exponent form, two units and an unknown one, and a size that does not fit 64 bits (`--host-cache-bytes` also refuses one past the machine's address space).
A `TIME` takes its own units, `s`, `m`, `h` or `d` in lowercase, since `M` and `m` would differ, and no fraction.
A count of tokens (`-n`, `--ctx-size`, `--kv-tokens`, `--ubatch`, `--moe-stream-from`, `--last`, and `-p`/`--prompt-tokens`, `-n`/`--decode-tokens` and `--depth` of `bench`) is a whole number, or a number followed by `k` (1024) or `m` (1048576) in any case, with a fraction after a suffix only when it comes out whole: `--ctx-size 256k` is 262144 tokens.
Each flag's own range still holds after the suffix.

## Option reference

This is the complete option list, as the help pages give it.
Each row gives the long spelling with its value, the short one, the default, what the flag does and the commands that take it; model commands are those Global conventions names (above).

`-h`, `--help` works on every command and on the overview, and `-V`, `--version` on the overview alone (`llmx --version`).

### Model execution and placement

| Flag | Short | Default | What it does | Commands |
|---|---|---|---|---|
| `--device D` | `-d` | cpu | cpu (default), or vulkan:N, rocm:N or cuda:N when built with them. Several, comma separated, split the model by layers over them in that order, fitted to their free memory | model commands |
| `--dtype T` | `-dt` | auto | Matmul inputs: auto (default), f16, bf16, f32 or int8. Emulation or a wider fallback is reported per device | model commands |
| `--yarn F` | `-y` | none | Rope scaled by YaRN at factor F over the trained length; the model context becomes F times that length | model commands |
| `--yarn-original-ctx N` | `-yoc` | the file's declared one, else its context | The trained length --yarn scales, 32k = 32768 | model commands |
| `--layer-shares A,B` | `-ls` | fitted to free memory | With several devices, their proportions of the layers | model commands |
| `--tensor-width N` | `-tw` | 1 | Devices each layer is split across: the listed devices form groups of N, the stages of the layer split | model commands |
| `--threads N` | `-t` | 0 | CPU workers. 0 takes the fewest of the hardware threads and the CPUs the affinity and the CPU quota allow, at most 64 | model commands |
| `--threads-batch N` | `-tb` | `--threads` | CPU prefill workers. Default follows --threads | `chat`, `generate`, `perplexity`, `route-profile` |
| `--ubatch N` | `-ub` | the widest the devices read faster, where memory allows, else 512, 2048 or the widest that fits with --expert-cache | Prompt tokens read in one pass. A longer prompt is read in slices | model commands |
| `--kv-tokens N` | `-kv` | the model context; for serve, what the devices' free memory holds | Tokens of conversation memory (KV cache), in whole blocks, backed at load. A server's requests share them | model commands |
| `--cache-type-k T` | `-ctk` | f16 | Key cache: f16 (default) or f32; native, the model's declared format, where one is declared, which is then the default | model commands |
| `--cache-type-v T` | `-ctv` | f16 | Value cache: f16 (default) or f32; native, the model's declared format, where one is declared, which is then the default | model commands |
| `--n-cpu-moe N` | `-ncm` | 0 | Keep the experts of the first N mixture-of-experts layers on the CPU | model commands |
| `--cpu-moe` | `-cm` | off | Keep the experts of all mixture-of-experts layers on the CPU | model commands |
| `--moe-stream-from N` | `-msf` | 0 | Copy those experts to the device for a prompt of at least N tokens. Use 0 to disable this. Generated tokens and one-token prompts stay on CPU. | model commands |
| `--expert-cache SIZE` | `-ec` | 0, none; not with --moe-stream-from | Most device bytes for slots of those experts, 4gb = 4 GiB, each layer taking what its device has room for: a step pulls a missing expert from the file or host memory and runs on the device. | model commands |
| `--expert-profile PATH` | `-ep` | the model's own .routes file beside it, if any | Routing profile (llmx route-profile) whose most picked experts of those layers fill their devices' room from the load. | model commands |
| `--lookup-storage S` | `-lks` | auto | Bounded lookup tables: auto, device, file or host. Device keeps the whole table on the devices, giving up KV room if it must. File reads each pass's rows from the model file. Host holds the whole table in host memory and copies each pass's rows from it. Auto tries host memory, then device memory, then the file. If all devices use host memory in place, auto tries device first. Independent of --load-mode. | model commands |
| `--load-mode M` | `-lm` | auto | How weights are read: auto, mapped or direct | model commands |
| `--kernels K` | `-k` | default | default or generic: generic runs the generic kernels on every device in place of its kernel set, the reference; both give the same bits | model commands |
| `--numerics WHICH` | `-num` | exact | exact or relaxed: exact (default) keeps the reference sum order bit for bit; relaxed enables reordered prompt tiles with their own frozen HF budget and, on an R9700 under Vulkan, routed Q4_K and all Q6_K prompts on the matrix unit | model commands |
| `--ctx-size N` | `-c` | serve/perplexity: model context; route-profile: 4096 | `serve`: Tokens one request may hold, prompt and reply, at most the model's context; `perplexity`: Window tokens; `route-profile`: Tokens a window, each read from an empty history | `serve`, `perplexity`, `route-profile` |

### Input, templates and images

| Flag | Short | Default | What it does | Commands |
|---|---|---|---|---|
| `--chat-template-file PATH` | `-ctf` | the model's | `chat`: Chat template file that replaces the model's own; `generate`, `logits`: Chat template file that replaces the model's own, with --chat; `serve`: Chat template file that replaces the model's own on the chat routes | `chat`, `generate`, `serve`, `logits` |
| `--file PATH` | `-f` | none | `generate`: UTF-8 prompt file, immediately after the model; `pull`: Choose a file when several match the quant; `logits`, `perplexity`, `route-profile`: UTF-8 input file, immediately after the model; `bench`: Prompt text: its first --depth tokens are the history, then the next --prompt-tokens tokens, or the rest, are the prompt | `generate`, `pull`, `logits`, `perplexity`, `route-profile`, `bench` |
| `--chat` | `-ch` | off | `generate`: Send the prompt as one user message through the model's chat template; `logits`: Read the text as one user message through the model's chat template | `generate`, `logits` |
| `--mmproj PATH` | `-mm` | none | `generate`, `logits`: Vision encoder file of the model's images, with --chat and --image; `serve`: Vision encoder file of the model's images | `generate`, `serve`, `logits` |
| `--image PATH` | `-im` | none | Images, comma-separated, placed before the text of the one user message | `generate`, `logits` |
| `--image-max-tokens N` | `-imt` | the encoder's | Most tokens of a resized image, 4k = 4096 | `generate`, `serve`, `logits` |

### Generation and sampling

| Flag | Short | Default | What it does | Commands |
|---|---|---|---|---|
| `--max-tokens N` | `-n` | 64 | Maximum generated tokens per turn | `chat`, `generate` |
| `--stop TEXT` | `-st` | none | Stop when generated text contains TEXT. Repeat for more texts | `chat`, `generate` |
| `--ignore-eos` | `-ie` | off | Never end at the end-of-text token. Run to -n or --stop | `chat`, `generate` |
| `--system TEXT` | `-sys` | You are a helpful assistant. | System message | `chat` |
| `--temp F` | `-te` | 0.8 | Temperature. 0 is greedy | `chat`, `generate` |
| `--top-k N` (also `--topk`) | `-tk` | 40 | Top-k sampling | `chat`, `generate` |
| `--top-p F` (also `--topp`) | `-tp` | 0.95 | Nucleus sampling | `chat`, `generate` |
| `--penalty F` | `-rp` | 1 | Repetition penalty | `chat`, `generate` |
| `--presence-penalty F` | `-pres` | 0 | Subtracted from the score of every token already generated, -2 to 2 | `chat`, `generate` |
| `--frequency-penalty F` | `-fp` | 0 | Subtracted from a generated token's score once for each time, -2 to 2 | `chat`, `generate` |
| `--min-p F` | `-mp` | 0 | Drop tokens less likely than F times the likeliest, after --top-k and --top-p | `chat`, `generate` |
| `--seed N` | `-s` | 0 | RNG seed. 0 keeps the fixed default state | `chat`, `generate` |
| `--drafter D` | `-dr` | off | `chat`, `generate`: Propose several tokens and check them in one pass: off, or sources tried in the order given, comma-separated: lookup (the tokens that followed the last ones earlier), embedded (the MTP block the file carries) or a drafter file beside the model (its MTP blocks or a draft model). One that runs a model comes last: embedded alone, or lookup,embedded to take the reply's own history first; `serve`: Propose several tokens and check them in one pass, where measured to help: off, or sources tried in the order given, comma-separated: lookup (the tokens that followed the last ones earlier), embedded (the MTP block the file carries) or a file of MTP blocks beside the model. One that runs a model comes last: embedded alone, or lookup,embedded; `bench`: Draft the tg reply as generate drafts; with embedded or MTP blocks, also time a rollback and a draft's phases | `chat`, `generate`, `serve`, `bench` |
| `--draft-max N` | `-dm` | 3 | `chat`, `generate`, `serve`: Most drafted tokens a draft holds, checked up to 63 a pass, 1 to 1023; needs --drafter; `bench`: Most drafts per verify, 1 to 1023 | `chat`, `generate`, `serve`, `bench` |

### Diagnostics and analysis

| Flag | Short | Default | What it does | Commands |
|---|---|---|---|---|
| `--verbose` | `-v` | off | `chat`: Show the prompt token count, its slices, progress and execution details; `generate`: Show the prompt token count, its slices, progress and execution details, and the generated ids; `logits`: Show the reading phase's worker count and a split's plan; `perplexity`: Show scoring phase, actual worker count and each window's NLL; `route-profile`: Show the worker count and a split's plan; `bench`: Each timed repetition's graph runs launched and built | `chat`, `generate`, `logits`, `perplexity`, `route-profile`, `bench` |
| `--top N` | `-top` | 10 | Number of logits to print | `logits` |
| `--then-ids PATH` | `-ti` | none | Append these token IDs, comma or whitespace separated | `logits` |
| `--last N` | `-l` | none | Print each of the last N positions, one per line | `logits` |
| `--per-token` | `-pt` | off | `logits`: Read every token through decode steps. Default uses batched passes; `perplexity`: Score through decode. Default uses batched passes | `logits`, `perplexity` |
| `--chunks N` | `-ck` | all | Maximum windows | `perplexity` |
| `--out PATH` | `-o` | the model's path with .routes | The profile's file | `route-profile` |

### Server

| Flag | Short | Default | What it does | Commands |
|---|---|---|---|---|
| `--host H` | `-ho` | 127.0.0.1 | Listen address | `serve` |
| `--port N` | `-po` | 8080 | Listen port. 0 picks a free one | `serve` |
| `--api-key-file PATH` | `-akf` | none | Admit requests that send Authorization: Bearer KEY with a key of PATH, one a line of at least 16 characters, blank lines and # comments skipped | `serve` |
| `--no-auth` | `-na` | off | Serve every client, with a warning; bodies must then be application/json. One of the two is required; /v1/live needs no key either way | `serve` |
| `--timing` | `-tim` | off | Time the rounds and each device's work for /v1/health. This slows serving | `serve` |
| `--max-seqs N` | `-ms` | 16 | Requests served at once | `serve` |
| `--max-queue N` | `-mq` | 64 | Requests waiting for a place, paused ones not counted. More get a 503, as do connections not yet admitted past the seats, the queue and 16 more | `serve` |
| `--passes N` | `-pa` | one more than the stages of a layer split, else 1, and 1 where an uneven split's expert cache misses experts | Batches the devices work on at once. Above 1 needs the model split over several devices | `serve` |
| `--host-cache-bytes SIZE` | `-hcb` | half the free host memory, the prefixes taking room for --max-seqs full histories, none when every cache is on the CPU | Host memory for a lookup table's hot rows and the prefixes the devices evict, the rows taking first, at most half. A value of 0 keeps neither | `serve` |
| `--disk-cache-bytes SIZE` | `-dcb` | 0, none | Disk for what the host cache drops. Needs a host cache. The other --disk-cache flags need it | `serve` |
| `--disk-cache-dir PATH` | `-dcd` | <home>/.cache/llmx/kv | Where the disk cache lives | `serve` |
| `--disk-cache-floor SIZE` | `-dcf` | the larger of 16 GiB and a twentieth of the disk | Free space the disk keeps after every write | `serve` |
| `--disk-cache-keep` | `-dck` | off | Write what memory holds to disk while idle and at a clean exit, and keep it for the next server. The exit takes 20 s or more, and prints its bound | `serve` |
| `--disk-cache-max-age TIME` | `-dcma` | 24h | Delete entries unused for longer than TIME: seconds, or a number followed by s, m, h or d. Use 0 for no limit | `serve` |
| `--disk-cache-adopt WHICH` | `-dca` | exact | Which kept entries a server takes over: exact, those of its own build, or proved, also another build's of the same model and placement, each compared at its first use with what this build computes and deleted where it differs. The comparison covers a conversation's first block and its last stretch, not the rows between | `serve` |
| `--context-overflow HOW` | `-co` | refuse | What to do when a prompt does not fit: refuse with a 413 and its numbers (default), or shift, which drops the oldest turns to half the context, also as a reply without max_tokens reaches it, so the reply goes on. Use shift for chat front ends that do not manage their own context | `serve` |
| `--state-checkpoints N` | `-sc` | fitted, up to --max-seqs | Saved conversation states for models with recurrent layers (Qwen 3.5), so a follow-up turn skips re-reading its prompt; a count above 0 is refused on a model without them | `serve` |

### Hugging Face download

| Flag | Short | Default | What it does | Commands |
|---|---|---|---|---|
| `--revision REF` | `-rev` | main | Branch, tag or commit SHA | `pull` |
| `--cache-dir PATH` | `-cd` | <home>/.cache/llmx | Cache root | `pull` |
| `--parallel N` | `-par` | 4 | Streams per file, 1..16 | `pull` |

### Benchmark

| Flag | Short | Default | What it does | Commands |
|---|---|---|---|---|
| `--prompt-tokens N` (also `--p`) | `-p` | 64 | Prompt tokens | `bench` |
| `--decode-tokens N` (also `--n`) | `-n` | 64 | Decode tokens | `bench` |
| `--size N` | `-sz` | 1024 | Synthetic matrix width, multiple of 32 | `bench` |
| `--iters N` | `-i` | 5 | Synthetic kernel repetitions | `bench` |
| `--model PATH` | `-m` | none | Benchmark this model instead of synthetic weights | `bench` |
| `--repeats N` (also `--r`) | `-r` | 3 | Real-model repetitions | `bench` |
| `--seqs N` | `-sq` | 1 | Concurrent replies for batched decode | `bench` |
| `--depth N` | `-dep` | 0 | History of N tokens, filled untimed, that each test runs after. It counts toward --moe-stream-from's prompt length. | `bench` |
| `--profile` | `-prof` | off | Real-model kernel timing on Vulkan, ROCm and CUDA devices, and statistics on Vulkan | `bench` |

## Interactive console output

Each output stream selects its layout independently.
On a terminal, `generate` streams the reply on stdout and follows it with prompt and generation timing.
`chat` shows a prompt when reading from a terminal and labels each reply.
Loading and generation progress go to stderr.
One live row follows metadata, placement, weight transfer and preparation in the order they run.
The transfer shows the percentage, bytes read and total size up to five times per second.
Longer reads also show the average rate and estimated time remaining when space permits.
A successful load leaves a summary of the weight payload and transfer time.
On an interactive terminal, `--verbose` shows the resolved kernel paths for every device, including native precision paths.
Chat shows how many new prompt tokens it is processing.
Generation shows the prompt rate before the first reply token.
`bench` shows tables with units and labels fixed-token measurements.
Narrow terminals show the table values under each row's label.
For `bench --seqs`, use `--verbose` or redirect stderr to see individual request records alongside the batch summary.
`info` summarizes large metadata arrays and long text values on a terminal.
For example, the vocabulary appears as a count.
Use `llmx info model.gguf > info.txt` to save the complete list.

`serve` reports its listening address on stderr as soon as the socket opens.
The startup summary shows the device, cache and request limits, how the shared KV pool budget was chosen, the pass limit and sampling workers.
It ends with `Ready for requests` after the inference routes are published.
Completed requests show prompt, reused and generated token counts, queue time, first-token latency, decode rate and the finish reason.
They also show preparation time, steps and mean time per pass.
Draft counts, pauses and cache restore costs appear when applicable.
As a client, use `/v1/health` to check readiness.

Redirected streams keep their existing records, including the `pp:` and `tg:` lines around a generated reply and the `bench:` measurement lines.
Token IDs, logits and the path printed by `pull` keep the same stdout format in both modes.
Use `logits --verbose` to see the matrix paths in a terminal.
`--verbose` adds diagnostic details on commands that accept it.
Warnings and errors remain on stderr.

## `llmx --version`

```text
llmx --version
```

Print the release, the build identifier and the numerics fingerprint, for example `llmx 0.1.0+g0123456789ab numerics 3fa9c1d2e07b4a15`.
The fingerprint changes only when a source that can change a result's bits does (`docs/BUILD.md`, The build identifier).
It takes nothing after it.
Tracked changes add `.dirty`; untracked files are excluded.
CMake and the plain Windows build refresh this identifier on each build, including after commits without reconfiguration.
A source archive or unavailable Git reports `+unknown`.
The usage banner shows the same version.
Builds do not create commits/tags, change the release number, or embed timestamps.

## Precision

Commands that load a model accept `--dtype auto|f16|bf16|f32|int8` (default `auto`) and print one `dtype:` record to stderr.
It gives the request, resolved policy, architecture default and each device's native, emulated or wider fallback implementation, with a warning for emulation or fallback.
The same record appears in `/v1/health` as `dtype`, with `requested`, `declared`, `effective` and `devices`; each device has `device`, `how`, `paths` and its own `effective` dtype.
`paths` groups possible matrix families by activation form, including retained F32 operations; it describes the implementation, not which paths a particular request executed.
A mixed run retains the requested policy at the top level and lists the wider dtype each device that falls back runs; when all devices run one dtype, that is the top-level effective dtype.

On the supported AVX2 CPU, MI50 and Radeon VII paths, `auto` selects F16.
The Qwen architectures declare BF16, but these backends prefer their supported F16 policy because they do not implement BF16 natively.
Explicit `f32` keeps original F32 matrix inputs.
Explicit `bf16` rounds inputs to BF16 and widens for F32 arithmetic on the CPU and on Vulkan devices that preserve F32 denormals, signed zeros, infinities and NaNs; on CUDA it runs BF16 weights' prompts on BF16 tensor cores and every other product in F32 ([CUDA](CUDA.md#bf16-prompt-tile)); otherwise it reports F32 fallback.
F16 uses qualifying block-int16 kernels or documented wider F32 products, not a conversion of the whole model to half precision.
NVFP4 Vulkan tiles may round inputs to F16 on capable devices and accumulate in F32; otherwise they use F32 inputs.
Weights remain exact, and norms, softmax, rope, recurrent state, residuals and routers retain their F32 operations.
Dtype is independent of the KV cache storage flags and weight storage.
F16/BF16 weight matrices widen exactly into the CPU and Vulkan float product paths.
Weights keep their compact storage through loading.
Qualification and landing status are recorded in STATUS.

Explicit `int8` rounds the inputs of every quantized matrix product, the output head included, to 8-bit integers per block of 32, prompts and generated tokens alike, for speed below the default precision; `auto` never chooses it.
Products without an 8-bit build, F32 weights and MXFP4, take their F16 form.
It runs on a Vulkan device that prefers the integer dot product, the MI50 under Mesa; elsewhere, on the CPU and the Radeon VII, the device runs `f16` and the record warns, naming it.
Its budget is in `docs/PRECISION.md`.

| `--dtype` | quantized-weight products, the output head included, at every row count | F32-weight products | routers | attention and KV cache |
|---|---|---|---|---|
| `auto` | the preferred common dtype: `f16` on the MI50, the Radeon VII and an AVX2 CPU | as that dtype | F32 | outside `--dtype` |
| `f32` | F32 inputs | F32 | F32 | outside `--dtype` |
| `f16` | F16 or wider: blocks of 32 scaled to 16-bit integers, or F32 | F32 | F32 | outside `--dtype` |
| `bf16` | inputs rounded to BF16, widened to F32 | rounded to BF16 | F32 | outside `--dtype` |
| `int8` | blocks of 32 scaled to 8-bit integers; MXFP4 on Vulkan, which has no 8-bit build of it, as `f16` | as `f16` | F32 | outside `--dtype` |

`logits`, `perplexity` and model `bench` write one `matrix-paths:` JSON record after computation when stderr is redirected or `--verbose` is set.
This record contains the effective `dtype` and a `devices` list of the matrix paths actually dispatched.
The correctness tools use it to select their precision bound; the startup capability description is not execution evidence.
Numerical stdout is unchanged.

## Rope scaling

A file that declares YaRN (`rope.scaling.type` `yarn` with its factor and `rope.scaling.original_context_length` under the architecture's prefix) runs it as declared, at the context the file gives; a Hugging Face directory's `rope_scaling` of type `yarn` is read into the same keys, and its `attention_factor`, `mscale` and `mscale_all_dim` are refused by name.
`--yarn F` makes the rope YaRN at factor F (a number above 1) on any model llmx runs, replacing a declared factor, and the model context becomes floor(F x L0), L0 being `--yarn-original-ctx N` (a token count, `32k` = 32768), else the file's declared original length, else the file's context; `--yarn-original-ctx` is refused without `--yarn`, and past the file's context.
`--ctx-size` keeps its rule, at most the model context, and never changes the rope.
`--yarn` applies to every model a command loads, a draft model beside it and a DFlash or DSpine sidecar's drafter included.
A model with no rope, Inkling-2, refuses both flags.
YaRN changes only the rope tables: each pair's frequency is blended between the plain and the interpolated one along HF's ramp (`beta_fast` 32 and `beta_slow` 1, or the file's `rope.scaling.yarn_beta_fast` and `yarn_beta_slow`), and the tables are scaled by HF's attention factor 0.1 ln(F) + 1; no kernel changes, and the vision encoder's rope is not scaled.
DeepSeek-V4.1 declares YaRN on its compressed layers only and scales no table by an attention factor, as its reference does; `--yarn` replaces those layers' factor and original length, and its window layers keep the unscaled rope.
YaRN applies at every position, as in HF, so it changes outputs at short context too.
A load where YaRN is on prints one `rope:` line to stderr beside `dtype:`, with the factor, the original length, the context, the attention factor and what the file declares, and a warning where YaRN is forced on a model that does not declare it, whose quality is measured, not assumed.
`/v1/health` gives the same as `rope` (`docs/SERVER.md`), and a server's disk tier keys its entries on a scaled rope, so a history saved under one rope is never read under another.
Example: Qwen3 files give a context of 40960, and the vendor documents YaRN at factor 4 over 32768, which `--yarn 4 --yarn-original-ctx 32k` gives, a context of 131072.
HF reads such a config with `max_position_embeddings` 131072; transformers versions that recompute the factor as `max_position_embeddings / original_max_position_embeddings` read the vendor's 40960 as factor 1.25.
A file's `rope.scaling.attn_factor`, `yarn_ext_factor`, `yarn_attn_factor` and `yarn_log_multiplier`, whose meaning differs between writers, are refused by name.

## `llmx pull`

```text
llmx pull <owner/repo>:<quant> [flags...]
llmx pull <owner/repo> [flags...]
```

Download a GGUF model from Hugging Face and print its absolute local path on stdout.
Status goes to stderr.
For example:

```powershell
$model = .\llmx.exe pull Qwen/Qwen3-0.6B-GGUF:Q8_0 --parallel 4
.\llmx.exe chat "$model" --threads 6 --temp 0 -n 256
```

The command requires curl 8.4 or newer for HTTPS.
There is no Python runtime or linked TLS library.
`HF_TOKEN` supplies a credential for private/gated models; access must already be granted by the repository owner.
Tokens are passed to curl through stdin and omitted from its arguments, environment and diagnostics.
HTTPS redirects retain certificate checks and strip authorization on a change of origin.
Normal curl proxy and CA environment settings remain supported.

Without a quant, `pull` fetches a safetensors model directory and prints the snapshot directory, which the model commands take as a Hugging Face model directory (Global conventions, above).
It chooses from the repository's file list alone, at its root: `config.json`, `tokenizer.json` and `tokenizer_config.json`, `chat_template.jinja` where present, and `model.safetensors` alone or `model.safetensors.index.json` with every `model-NNNNN-of-NNNNN.safetensors` shard.
A repository without `config.json`, `tokenizer.json` or `tokenizer_config.json`, with its weights only in `.bin` files, with an incomplete shard set or with another `.safetensors` file at its root is refused, naming the file; whether the index names exactly each shard's tensors is checked as the directory loads.
`--file` chooses among a quant's GGUF files, so it is refused without one.

| Flag | Meaning |
|---|---|
| `--revision <ref>` | Branch, tag or full commit SHA; default `main`. Metadata resolves it to a SHA before downloading. |
| `--file <name>` | Exact repository-relative file when several models match the quant. Selecting any shard downloads the entire set. |
| `--cache-dir <path>` | Cache root; default `<home>/.cache/llmx`. |
| `--parallel N` | Maximum streams per file, from 1 to 16; default 4. Files of 8 MiB and more download as byte-range chunks over these streams. |

Quant matching is case insensitive and uses the filename's quant suffix.
Ambiguous matches and incomplete shard sets fail with an error.
Files smaller than 8 MiB take one plain request.
A larger file is cut into chunks of at most 64 MiB, and at least 8 MiB where that gives up to 16 chunks, and its streams take the chunks from one queue.
The chunks depend on the file size alone, never on `--parallel`.
Once the queue is empty, a stream with nothing left to take splits the largest range still downloading, if at least 2 MiB of it is left: it takes the second half from that offset, and the stream that held it stops at the split, so the end of a file does not wait on one slow connection.
A server must honor ranges with exact HTTP 206 responses; an ignored or mismatched range fails, rather than assembling incorrect bytes.

The cache layout is `<cache>/models--<owner>--<repo>/snapshots/<commit-sha>/<repository-file>`.
Every pull refreshes revision metadata.
Cache hits are verified against the published size and SHA256 for LFS files, or Git blob SHA1 for ordinary files.
Existing verified bytes are reused.
Corrupt entries are replaced only after a complete verified replacement is available.
There is no offline mode.

Up to five attempts retry transient network/HTTP failures, including HTTP 429, with bounded backoff and numeric Retry-After delays up to 60 seconds.
Longer server waits fail with an instruction to retry later, rather than retry early.
A retried chunk continues from the bytes it already holds.

An interrupted pull resumes.
The pieces of a file of 8 MiB or more, each a file named by the offset it starts at, are kept in `<cache>/.partial/<sha256>` when a pull fails, is stopped with Ctrl+C or is killed.
Running the same pull again, with any `--parallel`, prints `Resuming <file>: <size> of <size> present, N streams` and downloads only the missing bytes.
The joined file is checked against the published SHA256 before it is published; if it fails, the folder is removed and the error says to run the pull again, which then starts that file afresh.
The folder is removed when its file is published.
Two pulls of the same file at once share that folder; do not run them.

While a file downloads, the terminal updates one line about once a second.
It shows the percentage and, as space allows, the bytes received, total size, speed over the last five seconds, estimated time left and active streams.
Resumed bytes count toward completion.
Only newly received bytes contribute to speed.
Redirecting stderr writes a plain record every 10 seconds, including the file name, stream counts and any resumed bytes.
A finished file prints `Downloaded <file>: <size> in m:ss, <rate> average`, the average counting only the bytes fetched by this run, and the bytes resumed where there were any.
Progress goes to standard error.
Standard output holds only the downloaded path.

The pieces are joined and hashed in bounded memory before atomic per-file publication, each piece removed once joined, so disk use stays near the file's size plus one piece.
Temporary metadata and small files are removed on ordinary failure.
A killed pull may leave its `.pull-*` directory in the cache; the next pull removes every such directory whose run has ended.
An llmx older than this one keeps no lock in its `.pull-*` directory, so a pull that starts while an older llmx is still pulling into the same cache can remove that run's directory under it, failing the older run; do not mix versions on one cache at once.
A stream stopped at a split ends when curl notices it; on a server that has stalled that can take up to 60 seconds, curl's own limit for a stalled transfer.
Completed shards remain reusable if a later shard fails.

All GGUF commands accept the first `-00001-of-0000N.gguf` shard and discover the siblings beside it.
Loading validates all shard metadata and tensor extents, then reads the weights as `--load-mode` says (below).
In `mapped` mode every shard is mapped; `auto` also maps the files when a host backend reads weights in place, so host weights can exceed available RAM; with `direct` those weights are copied into memory of the process's own, and a model whose CPU weights are more than the host has available is refused.
A shard whose size changed in between is refused in every mode.
A loaded model's mapped files must not change while it runs: a file truncated or rewritten under the mapping is not detected and can end the process.
The first shard may contain metadata only.
Successful download does not establish that llmx implements the model's architecture, tokenizer or tensor types; current runtime coverage still applies.

Flags ([Option reference](#option-reference)): `--file`, `--revision`, `--cache-dir`, `--parallel`.

## `llmx quantize`

```text
llmx quantize <model.json> <model.bin> <out.gguf> [q8_0|q4_0]
```

Convert a raw float32 model into a quantized GGUF file.

- `model.json` is UTF-8 JSON; escaped Unicode tensor names are decoded to UTF-8.
  Invalid JSON syntax/Unicode is rejected.
  See `docs/src/core-json.md` for parser limits.
  The conversion command validates tensor dimensions separately.
- `model.json` describes the tensor names and shapes; `model.bin` holds each tensor's float32 data concatenated in the same order (row-major, with the fastest-varying dimension first).
- The optional last argument selects the output quant type: `q8_0` (default) or `q4_0`.
- Every tensor's fastest-varying dimension must be divisible by 32 (the block size for both Q8_0 and Q4_0), so each quantized row contains whole blocks.
- A tensor has one to four dimensions.
  Each parsed dimension must be a positive integer at most `2^53-1`, within the JSON parser's consecutive integer range.
  Products, total byte sizes and allocation limits are checked; `model.bin` must contain exactly the described float32 data.
  Invalid shapes or payload lengths fail before creating or replacing the output.
  An empty tensor list is supported with an empty binary input.
- The output is a GGUF v3 file with all tensors quantized to the chosen type.
  Writes and close must succeed before it replaces the destination; failures name the path and preserve an existing destination during preparation.
  Output paths must be absent or regular files, not symbolic links or devices.
  Replacement needs space beside an existing file and write access to its parent directory.

`model.json` schema:

```json
{
  "name": "MyModel",
  "tensors": [
    { "name": "tok_embeddings.weight", "shape": [512, 256] },
    { "name": "norm.weight",           "shape": [256] }
  ]
}
```

`shape[0]` is the fastest-varying dimension (maps to GGUF `ne[0]`).

Conversion uses hidden `.llmx-output-*` staging directories beside its outputs.
An interrupted process can leave one behind; remove that directory only after confirming its conversion has stopped.
These writes do not guarantee durability across power loss.

## `llmx dequantize`

```text
llmx dequantize <in.gguf> <out.json> <out.bin>
```

Read a GGUF containing F32 or types with an implemented decoder and write the tensors as raw float32.
Produces tensor descriptions in `out.json` plus the concatenated float32 data in `out.bin`.
JSON output escapes path and tensor-name quotes, backslashes and control characters, preserving UTF-8 tensor names.
Reusing this output with `quantize` requires the shape rules above: GGUF can also hold scalar, zero-sized or F32 tensors whose rows do not contain whole quantization blocks.
The registry decoder types, in family order, are F32, F16, BF16; Q1_0, Q2_0, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0; Q2_K, Q3_K, Q4_K, Q5_K, Q6_K; IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ2_S, IQ3_S, IQ4_NL, IQ4_XS; TQ1_0, TQ2_0; MXFP4; and NVFP4.
`quantize` writes only Q4_0 and Q8_0; the other formats have no quantize writer.
The support matrix is in the [README](../README.md#quantization-types).
Q1_0 read support is implemented; its qualification is recorded in [Q1](Q1.md) and [STATUS](STATUS.md).
Q2_0 read support is qualified on CPU and Vulkan; STATUS records its checks and performance tradeoffs.
F16 and BF16 are widened exactly; `quantize` does not write either format.
IQ3_XXS has a read-only decoder and CPU/Vulkan inference support.
Model and performance qualification are recorded in [STATUS](STATUS.md).
IQ2_S has read-only CPU/Vulkan inference support.
Its released-model qualification and measured prefill/decode tradeoff are recorded in [STATUS](STATUS.md); there is no IQ2_S quantize writer.
IQ3_S has read-only CPU/Vulkan inference support; the recorded scope and evidence are in [STATUS](STATUS.md).
IQ4_XS has read-only CPU and Vulkan support through the shared IQ4 decoder and product families.
Local format, operator, tiny/released-file HF, selected split and 16K checks are complete; the narrowly approved split-MoE F32 fixture exception and evidence are recorded in STATUS and PRECISION.

IQ4_NL is read-only on the CPU and supported Vulkan profiles.
The published implementation uses block-int16 signed-lookup rows on lookup-dot profiles and tiles where the device prefers integer tiles, with wider F32 otherwise and the existing rounded-input tile under BF16; Radeon VII keeps F32 prompt tiles after its measured integer-tile regression.
The 0.6B file-exact checks include CPU, MI50 and Radeon coverage.
Remaining speed work, original-weight quality approval and exclusion of IQ4_NL real files from the hosted HF download gate are recorded in STATUS.
A known storage layout without a decoder is refused by tensor name before mapping the payload or allocating decoded buffers; existing output files remain unchanged.

Both raw outputs are prepared and closed successfully before either is published.
Their paths must name different files, each absent or regular.
Publication replaces JSON then binary; if the second rename fails, the error names its path and the first complete replacement may remain.
The pair is not a transaction and is not guaranteed durable across power loss.

## `llmx info`

```text
llmx info <in.gguf>
```

Inspect a GGUF file without running inference.
Prints:

- file path, tensor count, metadata entry count
- every metadata key/value (typed dump); for a directory, the keys it is read into

- the tensor list: type, name, shape, element count, and on-disk byte size

The reader validates field lengths, tensor sizes, alignment, file extents and unique tensor names from the file's headers alone: `info`, `tokenize` and `detokenize` never read or map the tensor data, and do not hold the file while they run.
These commands accept all 35 known storage layouts, including types without inference kernels; unknown and removed type IDs are refused.
Successful `info` output does not establish decoder or backend support, valid model configuration, required tensor shapes/names or metadata string encoding.

## `llmx tokenize`

```text
llmx tokenize <in.gguf> "<text>"
```

Encode `text` with the model's tokenizer and print the resulting token ids as a comma-separated list on one line.

## `llmx detokenize`

```text
llmx detokenize <in.gguf> <id1,id2,...>
```

Decode a comma- or whitespace-separated list of token ids back into text and print it.

## `llmx logits`

```text
llmx logits <in.gguf> ("<text>" | --file <path> | -f <path>) [flags...]
```

`--dtype` selects activation precision (Precision, above).
`--yarn` and `--yarn-original-ctx` scale the rope (Rope scaling, above).

Print the top-N next-token logits for `text`, one `id value` pair per line after a `tokens:` header.
The list is most likely first, a tie going to the lower id.
`--top` defaults to 10.
`--file <path>` (`-f`) in place of the text reads it from a UTF-8 file, as `perplexity` does, for a text longer than a command line holds.
`--chat` reads the text as `generate --chat` reads its prompt, one user message through the model's chat template, and `--mmproj`, `--image` and `--image-max-tokens` read images into it as `generate` does, `--per-token` included, and `--chat-template-file` replaces the model's template (Chat template file, above).
`--then-ids F` appends the token ids in `F`, separated by commas or whitespace, after the text's tokens, so a generated reply is read as the tokens it was.
`--last N` prints each of the last `N` positions instead, one line of its position followed by its top-N `id value` pairs, from the batched passes a prompt takes; `tools/long_context_check.py` reads a device's reply this way.
That tool takes `--dtype auto|f16|bf16|f32` to select the same request for prompt sizing, both fresh generations and both backends' scoring passes.
`--per-token` reads every token one at a time through decode steps, the path a generated token takes, instead of the batched passes a prompt takes, as `perplexity --per-token` does; on a device the two paths run different kernels, so a reply's `--then-ids` read this way gives the logits its decode steps gave.
`--verbose` prints on stderr what each device of a split was given, then the phase the text is read in and its worker count, `threads: prefill N`, or `threads: decode N` with `--per-token`.
`--top` and `--last` are at least 1.

This exists for the correctness gate.
Comparing llmx against a reference through sampled text hides everything except argmax flips, so `tests/baseline.py` uses this to compare the ranking directly against a full-precision reference (`docs/ROADMAP.md` #8).

F32 models support direct numerical comparison under the HF fixture bounds.
Quantized models add weight error, so comparisons need quantization-specific bounds on values and NLL as well as rankings.
Close rankings can change; matching the top token alone does not establish numerical correctness.

Flags ([Option reference](#option-reference)): `--chat-template-file`, `--verbose`, `--device`, `--dtype`, `--yarn`, `--yarn-original-ctx`, `--layer-shares`, `--tensor-width`, `--threads`, `--ubatch`, `--kv-tokens`, `--cache-type-k`, `--cache-type-v`, `--n-cpu-moe`, `--cpu-moe`, `--moe-stream-from`, `--expert-cache`, `--expert-profile`, `--lookup-storage`, `--load-mode`, `--kernels`, `--numerics`, `--file`, `--chat`, `--mmproj`, `--image`, `--image-max-tokens`, `--top`, `--then-ids`, `--last`, `--per-token`.

## `llmx perplexity`

```text
llmx perplexity <in.gguf> ("<text>" | --file <path> | -f <path>) [flags...]
```

`--dtype` selects activation precision (Precision, above).
`--yarn` and `--yarn-original-ctx` scale the rope (Rope scaling, above).

Compute the loss-based perplexity of `text` under the model.

To read text from disk instead, use `llmx perplexity <in.gguf> --file <path>` (`-f` is an alias).
Put the input immediately after the model and any remaining flags after the input.
Choose one source: inline text or one file.

```
llmx perplexity model.gguf --file "corpus.txt" --ctx-size 512 --chunks 4 --threads 6
```

- Files must contain UTF-8 text without a BOM.
  Bytes, including CRLF/LF line endings, are preserved; no trimming or newline conversion is performed.
- Tokenize the entire input once, without adding BOS/EOS, then split into disjoint windows.
  Each window resets the model's history (its KV cache, and a qwen35 model's recurrent state) and RoPE positions.
- Score every token after the first in each window.
  Include a partial last window if it has at least two tokens; a final singleton has no target.
- Aggregate the sum of negative log probabilities divided by the total number of scored targets, then exponentiate.
  Do not average window perplexities.
- The default window is the model's context length; all windows are evaluated unless `--chunks` limits them.
  Input shorter than one window keeps its previous continuous-sequence score.
  The whole text and token list stay in RAM.
- Requires at least 2 tokens.
- Prints input `tokens`, `used tokens` in evaluated windows (including each window's first token), `scored tokens`, `chunks`, `context size`, `mean NLL` and `perplexity`.
  Unused suffixes and singleton tails appear in input tokens but not used/scored tokens.
- The summary prints `mean NLL` to nine decimals.
- With `--verbose`, a line for each window comes first, in order: `chunk K: scored N, mean NLL X`, its scored targets and their mean NLL to nine decimals, so two builds can be compared window by window.

By default a window goes through the model in batched passes of up to `--ubatch` tokens, the way a prompt does, with logits taken for every position; the output head then runs once per pass over all of its rows.
`--per-token` scores the same targets one token at a time instead, which is the path generation takes after the prompt.
On a device the two paths use different kernels, so a score from each checks different code; they agree to within the rounding of their reductions.
This all-target window policy differs from scoring modes elsewhere that exclude a warmup half-window; compare scores only with identical input bytes, token IDs, window boundaries and target selection.

`-c`, `--ctx-size N` is the tokens per window, from 2 through the model's context length.
`--chunks N` is the most windows to evaluate, a positive integer; by default all are.
`--per-token` scores one token at a time, the decode path, instead of in batched passes.
`--verbose` shows the scoring phase and the actual worker count on stderr, and each window's scored tokens and mean NLL on stdout.
`-tb`, `--threads-batch N` sets the threads for batched passes (omitted or 0: `--threads`); it is refused with `--per-token`, which scores on `--threads`.

Flags ([Option reference](#option-reference)): `--verbose`, `--device`, `--dtype`, `--yarn`, `--yarn-original-ctx`, `--layer-shares`, `--tensor-width`, `--threads`, `--threads-batch`, `--ubatch`, `--kv-tokens`, `--cache-type-k`, `--cache-type-v`, `--n-cpu-moe`, `--cpu-moe`, `--moe-stream-from`, `--expert-cache`, `--expert-profile`, `--lookup-storage`, `--load-mode`, `--kernels`, `--numerics`, `--file`, `--ctx-size`, `--per-token`, `--chunks`.

## `llmx route-profile`

```
llmx route-profile <model.gguf> --file <path> [--out PATH] [--ctx-size N] [options]
```

Counts how often each expert of each routed layer is picked over a text and writes the counts as the model's routing profile, `<model>.routes` beside it or the file `--out` names.
The text is read in windows of `--ctx-size` tokens (default 4096, at most the model's context), each from an empty history, through the batched passes a prompt takes, on the devices the shared execution options name.
The file holds one line of JSON (the version, the SHA-256 of the model's router tensors, the routed layers, the experts a layer, the picks a token, the tokens counted and the text's SHA-256) and then each routed layer's counts as little-endian u32; it holds no text and no token ids.
`--verbose` shows the worker count and a split's plan.
A load reads it for Expert homes, below, and [MOE-OFFLOAD](MOE-OFFLOAD.md) describes the format and its checks.

Flags ([Option reference](#option-reference)): `--verbose`, `--device`, `--dtype`, `--yarn`, `--yarn-original-ctx`, `--layer-shares`, `--tensor-width`, `--threads`, `--threads-batch`, `--ubatch`, `--kv-tokens`, `--cache-type-k`, `--cache-type-v`, `--n-cpu-moe`, `--cpu-moe`, `--moe-stream-from`, `--expert-cache`, `--expert-profile`, `--lookup-storage`, `--load-mode`, `--kernels`, `--numerics`, `--file`, `--ctx-size`, `--out`.

## Threads: generation vs prefill

With `--threads` omitted or 0 the count is automatic, the fewest of:

- the hardware threads;
- the CPUs the process's affinity allows: `sched_getaffinity` on Linux; on Windows the process affinity mask when the process's threads lie in one processor group, and every processor of their groups when they span several;
- the CPUs its CPU quota allows, rounded up: on Linux its cgroup CPU quota, `cpu.max` on cgroup v2 and `cpu.cfs_quota_us` over `cpu.cfs_period_us` on v1, in the process's own cgroup and each above it that its cgroup mount shows; on Windows the CPU rate hard cap of its job object, which a process-isolated container's `--cpus` sets.

It is at least 1 and at most 64, and a quota or affinity that cannot be read changes nothing.
So a container limited to 6 CPUs on a 16-thread host starts 6 workers rather than 16 workers sharing 6 CPUs of quota, and one limited to 1.5 CPUs starts 2.

For `generate` and `chat`, `--threads` is the CPU worker count for **decode** and `--threads-batch` / `-tb` is the count for **prefill**, defaulting to `--threads`.
`-tb` is the short form of `--threads-batch` and `-t` of `--threads`.

Prefill and decode can favor different counts.
Measure the chosen model and hardware; the matched thread-scaling tables in ASSETS record the tested cases.
An omitted or zero `-tb` uses the resolved decode count.
After every prefill, the runtime restores that count, including automatic selection and follow-up chat turns.
`--verbose` reports each phase's actual count on stderr.
`bench` without `--model` prints its resolved count on stdout.
Perplexity uses the batch count for batched scoring and the decode count with `--per-token`, which refuses `-tb`; its `--verbose` output reports the selected phase and actual count on stderr.
Changing counts recreates the CPU pool.

On supported Windows topology, six-worker prefill automatically places workers on separate physical cores and checks restoration of their original affinity before decode.
Other configurations use the normal scheduler.
See the [placement policy and limits](src/backends-cpu-placement.md).

On a GPU backend these flags retain their CPU-worker meaning; they do not select GPU workgroup sizes or launch dimensions.
`--ubatch` controls prompt tokens per forward pass across backends.

## Device selection (`--device`)

`--device cpu` is the default.
`--device vulkan:N` runs the model on Vulkan device `N`, counted as the loader lists them, in a build configured with `-DLLMX_HAS_BACKEND_VULKAN=ON` (`docs/VULKAN.md`); a build without it says so rather than falling back.
`--device rocm:N` runs it on HIP device `N`, as the ROCm runtime numbers them, in a Linux build configured with `-DLLMX_HAS_BACKEND_ROCM=ON` (`docs/ROCM.md`); a build without it, or a machine without the ROCm runtime or the device, says so the same way.
`--device cuda:N` runs it on CUDA device `N`, the driver's ordinal, in a Linux build configured with `-DLLMX_HAS_BACKEND_CUDA=ON` (`docs/CUDA.md`), which is in development: the suite's synthetic dense qwen3 models ran on an RTX 3060 at `--dtype f32` within the HF bounds, and no released model, other dtype or qwen35 model has run on CUDA yet.
The ROCm backend reads F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q4_K, Q5_K, Q6_K, Q5_0, Q5_1, IQ4_NL, MXFP4, NVFP4, Q2_K, Q3_K, IQ4_XS, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S, IQ1_M, TQ1_0, TQ2_0, Q1_0 and Q2_0 weights, and every other weight type is refused as the model loads.
`generate`, `chat`, `logits`, `perplexity`, `serve` and `bench` take the flag.
A model whose layers need an op the device's backend lacks is refused as it loads, naming the op; every op the `qwen3` and `qwen35` files need runs on a Vulkan device, and every op the text architectures need runs on a ROCm device but `mixed_experts`, which a routed layer whose gate and up differ in type needs and Vulkan lacks too; the image encoder's ops run on both, so `--mmproj` takes either.
On a device `--threads` and `--threads-batch` do nothing and `--verbose` reports 0 threads, unless experts run on the CPU beside it (below), and a positive count given there is noted once on stderr; `--ubatch` keeps its meaning.

## Several devices (`--device A,B,...`, `--layer-shares`)

A comma-separated `--device` list runs the model as a layer split over the devices in the order listed: the first runs the embedding and the first layers, the last runs the final layers and the head, and the residual stream crosses once at each boundary per pass.
Each device's layers are fitted to the memory it reports free, counting its layers' weights, their cache, KV for the whole `--ctx-size` budget (the model context by default, or what `bench --seqs` holds when that is more) or a linear-attention layer's recurrent state for each sequence decoding at once, the embedding and head where they sit, one pass of activations and a reserve for kernel scratch.
Devices that hold weights in their own memory share the layers as evenly as that allows; the CPU, which reads its weights in place, from the mapped file or with `--load-mode direct` from its own copy, takes only the layers the others cannot hold.
A model that does not fit is refused: the fit names the model's layer count, and with `--layer-shares` the error names the device, the layers it was given, the memory they need and the memory it has free.
`--verbose` prints what each device was given: its layers, its weight memory, its cache, and its activations and scratch.
The weight memory is the fit's estimate, not a measurement and not the file's bytes: each tensor as the device allocates it, rounded up to its allocation unit, so a small model's figure on a GPU can be well above its file; a tied embedding and head table counts on both the first and the last device of a layer split, which each hold a copy; and a device that reads its weights in place, such as the CPU, counts only what it copies.
A tensor group's line gives each figure per member.
The CPU reports what the process can still take of the host's memory: the host's available memory, or less where a container's cgroup or a job object's memory limit leaves less; the loader's "available memory" below is the same figure.

```powershell
.\llmx.exe generate Qwen3-32B-Q8_0.gguf "The capital of France is" --device vulkan:0,vulkan:1 --verbose
.\llmx.exe chat Qwen3-30B-A3B-Q4_K_M.gguf --device vulkan:0,cpu
```

`--layer-shares A,B,...` overrides the fit with each device's proportion of the layers, one whole number per listed device: `1,1` halves the layers, `3,1` gives the first device three quarters; the fit is still checked.
A device may be listed once.
Expert offload (`--n-cpu-moe`, `--cpu-moe`) works over a list too (Expert offload, below), and is refused where the CPU is one of several listed devices.
`bench` without `--model` measures the first device listed.
`--profile` takes Vulkan, ROCm and CUDA devices, one or a list, and is refused where a listed device is the CPU.
Every command that takes `--device` takes a list.

### Tensor split (`--tensor-width N`)

`--tensor-width N` splits a layer's heads and hidden rows across a group of `N` devices, the listed devices forming groups of `N`; 1, the default, is the layer split alone.
What a group runs, how it sums and what it refuses is in [MULTI-DEVICE](MULTI-DEVICE.md) (Tensor groups on the command line).

## Expert offload (`--n-cpu-moe N`, `--cpu-moe`)

With expert offload, a mixture-of-experts model (`qwen3moe`, such as Qwen3-30B-A3B) larger than the device's memory keeps its experts in host memory: `--n-cpu-moe N` runs the routed feed-forward block of the first `N` routed layers on the CPU, `--cpu-moe` that of every routed layer.
Attention, dense feed-forward blocks, the embedding table and the output head stay on the `--device`, and the residual stream crosses to the CPU and back once per offloaded layer.
`--threads` then sets the CPU's workers.
With `--verbose` the placement's lines end with `experts: the feed-forward blocks of N routed layers on the CPU`, and with `--moe-stream-from` the least prompt length streamed to the device.
With `--device cpu` alone, where the experts already run, `--cpu-moe` and a nonzero `--n-cpu-moe` are refused, naming the flag (`--n-cpu-moe 0` asks for none and is taken), and a model without routed layers refuses them on every device, the CPU included, naming the flag given.

`generate`, `chat`, `logits`, `perplexity`, `serve` and `bench --model` take them.
For example, Qwen3-30B-A3B Q4_K_M fits a 16 GB card with twelve layers' experts on the CPU:

```powershell
.\llmx.exe generate Qwen3-30B-A3B-Q4_K_M.gguf "The capital of France is" --device vulkan:0 --n-cpu-moe 12
```

A long prompt makes those layers the bottleneck: its tokens between them use nearly every expert, and the work grows with the prompt.
The CPU meets a prompt's rows with each expert's weights unpacked once for all of them, which is usually fast enough.
`--moe-stream-from N` (default 0, never) runs such a layer on the device instead for a prompt of at least `N` tokens, its experts copied there once per pass of up to `--ubatch` tokens (Physical batch, below).
A layer whose streamed weights include a type or an op the device cannot execute stays on the CPU, and the load says so on stderr, as `streamed experts: the device lacks X, so these layers run their experts on the host: L, ...`; eligible layers still stream, and `--expert-cache` keeps such a layer home the same way.
A weight type unsupported by its assigned home backend is refused at load, before weight adoption or model buffer allocation.
A tensor no model role uses is also refused if none of the selected backends supports its type.
The copy is a fixed cost per pass, about 0.9 s for twelve Q8_0 layers over the MI50's link and 3 s for thirty over the Radeon VII's, so it pays only for long prompts: on the MI50 with twelve Q8_0 layers on the CPU, 512 tokens prefill at 411 tok/s streamed against 311 on the CPU, while at 247 the CPU is ahead (268 against 223); on the Radeon VII the two meet at about 512.
`512` suits a machine that mostly reads long documents.
The count is the whole prompt's length, a reused conversation prefix included, so every row a prompt computes takes the same path in every slice, alone or beside other requests, and whether or not a server had part of it cached.
A server forks a cached prefix only where it took the path the new prompt takes, so the reply equals `generate`'s.
A short follow-up in a long chat therefore streams too and pays the copy, and `serve` makes that copy inside the pass that carries every other request's next token, so it delays every request sharing that pass, not only the follow-up.
With `bench --depth` the depth counts toward the length as well.
Generated tokens never stream, and neither does a one-token prompt, so `1` streams the prompts `2` does.
The device holds one layer's experts for this (about 640 MB for Qwen3-30B-A3B Q8_0).
Without `--n-cpu-moe` or `--cpu-moe` there are no experts on the CPU to stream, so a nonzero `--moe-stream-from` is refused, as it is beside `--expert-cache`, whose slots already run a prompt's experts on the device.

The experts the host holds and the expert cache's rings stay in host memory for the model's life, so a host without room for both is refused before any split is tried, naming the flag, as `--cpu-moe: the host holds X of the model's Y expert bytes and R bytes of expert-cache rings, but has Z bytes free; give the CPU fewer layers or add devices`.
Under `--expert-cache` with any load mode but `direct` the CPU reads its experts from the file, and they do not count against that room.
Over a `--device` list the same first `N` routed layers keep their experts on the CPU, whichever device runs their attention, and the fit gives each device its layers by what it holds without those experts, so the device with them takes more layers.
A prompt then runs through the devices one after another rather than in chunks that overlap, and a server keeps one pass in flight.

### Expert slots (`--expert-cache SIZE`)

`--expert-cache SIZE` is the most device bytes for slots of the offloaded experts on Vulkan, ROCm or CUDA devices (default 0, none), spread evenly over the cached layers.
Each layer keeps slots on its device, as many as the room its device has left after the split gives, at most this cap.
A step pulls its missing experts into the slots from the stacks' files or host memory and runs its experts on the device, in rounds where it picks more than the slots hold.
Without `--ubatch` a prompt pass then takes 2048 tokens where they fit, else 1024 or 512.
It does not run over tensor groups.
It is refused with `--moe-stream-from`, since the cache already runs a prompt's experts on the device, with the CPU as a device, for expert stacks with a scale companion, and for a layer of more than 65535 experts.

### Expert homes (`--expert-profile PATH`)

`--expert-profile PATH` names the routing profile (`llmx route-profile`) whose most picked experts of the offloaded layers fill their devices' slots from the load; by default it is the model's own `.routes` file beside it, if any.
How homes are chosen, fitted and reported is in [MOE-OFFLOAD](MOE-OFFLOAD.md) (Expert homes on the command line).

## KV cache types (`--cache-type-k`, `--cache-type-v`)

Each side of the KV cache is stored as `f16`, the default, or `f32`, chosen separately, or as `native` where the model declares a format, which is its default there.
Why `f16` is the default, and what it costs, is in [KV-CACHE](KV-CACHE.md) (Cache types).

`native` stores the cache in the format the model declares for it, and only a model that declares one takes it.
DeepSeek-V4.1 declares its window rows as FP8 with a power-of-two scale per 32 values (528 bytes a row) and its stored entries as FP4 with an E4M3 scale per 16 values beside MXFP4 index keys (356 bytes a pooled row), and there `native` is the default.
Every value read back is the bits the model's own rounding gives, so `native` and `f32` give identical outputs, and `f16` is refused on such a model; both sides take the same type there, since its layers keep no separate keys and values ([DEEPSEEK4](DEEPSEEK4.md), section 4.3).

## Reading the weights (`--load-mode`)

Every command that runs a model takes `--load-mode`, which says how the weights are read from the file; it means the same on every backend.

- `auto` (the default) fits and constructs the model before streaming the weights a device copies, so a placement that does not fit fails before those reads.
  Weight storage is reserved at construction; execution scratch and physical KV backing grow as needed.
  The loader reads copied weights in large reads, in file order, on up to eight reader threads while earlier uploads proceed.
  The reads go through the operating system's file cache, so a model loaded again is served from it while the host has room; when the weights a device copies are more than the host's available memory, and the file system takes direct reads, they go around the cache.
  They also go around it from ZFS records of 8 KiB or less when the load is larger than the most ZFS caches (`c_max` of its arcstats), since the way through the cache then costs more than the disk's read and no later load finds the files there; a smaller load goes through the cache, which the next one is read from.
  Every other file system is read as before.
  When a host backend reads weights in place, each file is mapped as a whole; the loader warms the tensors that host reads after the uploads, when the host has room for them.
  The progress starts once the model is built and reaches 100% after the last upload.
  On the CPU alone it uses mapped weights and warms their payload after construction.
- `mapped` maps each whole file, warms its tensor payload before placement when the host has room for it, and copies each weight a device takes out of the mapping.
- `direct` reads every weight around the file cache and maps nothing: those a device copies as `auto` streams them, and those the CPU reads into memory of its own laid out as the file, in the same pass.
  It is refused, before the model is built, where a file's file system does not take direct reads, with the reason: on Linux that needs 6.1 or later and a file system that reports the alignment, on Windows a volume that reports its sector sizes and takes an unbuffered read, and macOS and other systems have no direct reads.
  After the model is built, before a byte is read, it is refused when the weights the CPU reads are more than the host's available memory, or when the system will not commit the memory for them.
  On the CPU, a cold load from a file system whose mapped reads are slow, ZFS among them, is several times faster with `direct`: Qwen3-8B on six cores loads in about 6.4 s against about 22 s in `auto`.
  Warm, `auto`'s mapping is faster (about 2.3 s against 6.1), and `direct`'s copy is the process's own memory, which the host cannot reclaim or share with another process as it can a mapped file's pages.

All three give the same model, bit for bit.
With `--verbose`, and always with `bench --model`, a line after the split's plan gives the mode and where the load's time went: building the model, and for a streamed load the files read through the cache and around it, the reads, the uploads, the bytes the devices copied straight out of the reads where they can read host memory in place, and the uploads' waits for a read; a second line gives the lookup tables read into host memory and how long that took beside the weights.

## Bounded lookup tables (`--lookup-storage`)

Every model command accepts `--lookup-storage auto|device|file|host` for the immutable lookup tables an architecture declares; a model without such tables refuses `device`, `file` and `host`, which would place nothing.
`device` keeps the whole table on the devices that run its layers; where it fits only with less KV room the KV budget is cut to fit, and where it does not fit at all the load is refused.
`file` reads each pass's rows from the model file on the table's own reader threads and uploads only those packed rows: buffered reads in `--load-mode auto` and `mapped`, and direct reads in `direct`.
Lookup reads do not use a mapping or keep the whole table in host memory.
`auto` holds the table in host memory, as `host` does, where the host's free memory less `--host-cache-bytes` and a tenth kept free holds it; otherwise it keeps the table on the devices where it fits beside the fitted KV budget, and otherwise reads it from the file.
The tenth is for what the process and the system take while the model runs; without it a table that just fit could end the process for lack of memory.
With experts in device slots (`--expert-cache`, `--expert-profile`) a table on the devices takes slots from them, so `auto` reads it from its file instead where its rows are fewer bytes a generated token than the experts that would lose their slots, by the routing profile's picks or, without a profile, by the share of experts with a slot; the load line gives both counts.
Host memory comes first because a table there leaves the devices their memory for layers and KV, so the layer split stays as even as without the table and the KV budget whole; its rows cost a copy to the devices each pass, which on Qwen4-35B-A3B Q8_0 over two MI50s left decode level and read prompts about 0.6% slower than a copy on the devices.
Where every device's memory is the host's (the CPU, or a device that reads host memory in place), a table on the devices is already in host memory and read in place, so `auto` tries the devices first there, since holding it in host memory as `host` does would only add a copy each pass.
Each llmx process holds its own whole table, counted against the free memory at its load, so a second process loading the same model sees that much less and may keep its table on the devices or read it from the file.
Host memory for a whole table is counted against the memory the host can still take at load (inside a container, what its memory limit leaves), not against `--host-cache-bytes`, whose rule of at most half for hot rows applies only to a table read from its file; `auto` leaves the `--host-cache-bytes` given for evicted prefixes beside the table, and `host` does not read it at all.
`host` holds the whole table in ordinary host memory, read from the file once at load and counted against the host's free memory, and copies each pass's rows from it to the devices as `file` does from the file, so the devices keep their memory for weights and KV and no row is read from the file after the load.
The memory is never registered with a device, so the kernel can move its pages without stopping the devices.
A host without room for the table refuses the load, naming the storage.
On ZFS a table held in host memory loads several times faster from a dataset with `recordsize=1M` than from one with 4 KiB records, which only a table read row by row from its file (`file`) has a use for.
On a tensor group (`--tensor-width` above 1) a table kept on the devices is a whole copy on each member where that fits and is otherwise split by rows, each member holding a share, so `auto` keeps a table on the group that no single member holds; the load prints each table's storage (`lookup table NAME: file`, `host`, `device` or `device, rows split over the tensor group`), `generate --verbose` and `bench --model` print `lookup storage: layer L=STORAGE` from the model's topology, and `serve` reports the same `device`, `host` or `file` storage in `/v1/health` under `topology.lookups`.
Before `auto` reads a table from its file it tries the devices again at the default prompt chunk where the backends prefer a larger one, and the load line then gives the reason in parentheses, as it does for every table `auto` places: why host memory did or did not hold it, and for a table read from its file the KV budget the devices were short of.
File-backed lookup reads run asynchronously within each stage.
A table read from its file keeps its hot rows in host memory, a row found there copied from memory and never read from the file: its share of the one host budget (`--host-cache-bytes`, or half the free host memory without it), at most half of it, by the bytes a token each table reads, and at most the rows of 1.5M tokens (about 2.4 GiB for Qwen3.8-Flash-Next) and every row the table has; CLOCK replacement gives up unreferenced rows first.
`0` keeps none.
A table on the devices keeps none.

## Physical batch (`--ubatch`)

`--ubatch` is how many prompt tokens go through **one forward pass** of the graph.
It sets the matmul width and the size of the prefill scratch buffers, and it only affects prompt processing; generation is one token at a time.

It is the physical batch, not a logical batch. llmx has no logical batch flag: in the CLI there is one sequence and no queue, so the prompt is the batch.
`llmx serve` merges tokens from different sequences into one pass.
Its `--ubatch` budgets prompt and replay work beside the selected decode rows, so a pass can hold up to `--ubatch` plus `--max-seqs` rows (`docs/SERVER.md`).

Without `--ubatch`, a command other than `serve` takes the widest chunk its devices read faster at which the whole request still fits, and 512 otherwise.
On MI50s under ROCm, one card or a tensor group, that is 8192 rows, then 4096, then 2048 (`docs/DEVICE-TUNING.md`, Prompt pass width on the MI50); a layer split and an R9700 keep their own chunk, and the CPU and other devices 512.
A larger chunk never costs KV tokens, checkpoints, marks, a drafter or a lookup table's place on the devices, and a prompt shorter than the chunk is read in one pass of its own length.
With `--expert-cache` the chunk follows the rule above, 2048, 1024 or 512 rows, so the cache keeps the slots it has without the wider pass.
`serve` keeps 512 unless `--ubatch` is given.

For a CLI prompt, scratch grows to the smaller of `--ubatch` and that prompt.
The server reserves its pass capacity at startup, including decode rows.

How `--ubatch` trades a decoding request's longest wait against output while serving is in [SERVER](SERVER.md) (The pass width while serving).

## Chat template file (`--chat-template-file`)

`--chat-template-file PATH` gives `generate --chat`, `logits --chat`, `chat` and `serve` a chat template in place of the one the model carries, for a GGUF file and a Hugging Face directory alike.
The file's text, which must be UTF-8 and not empty, replaces the model's `tokenizer.chat_template` as it loads, before the chat format is built, so every render, the server's routes and `/v1/tokenize` included, reads it as if the model carried it.
Where the model carries a template of its own, the command says so on stderr in one line, `chat template: PATH replaces the template the model carries`.
A template the renderer refuses stops the command as a stored one does, and `generate` and `logits` without `--chat`, which render no template, refuse the flag.
A draft model beside the model (`--drafter`) keeps its own.

## Kernels and numerics (`--kernels`, `--numerics`)

`--kernels default|generic`: by default each device runs its kernel set where it has one (on gfx906 a Q4_K prompt tile, and at int8 Q4_K matrices repacked in place) and the generic kernels elsewhere.
`generic` runs the generic kernels and the file's weight layouts on every device, the reference.
Both give the same bits; a fallback other than a shape the set leaves to the generic kernels is reported once on stderr (`docs/src/backends-rocm.md`).

`--numerics exact|relaxed` (default `exact`): `exact` keeps the reference sum order bit for bit on every model.
`relaxed` enables reordered prompt tiles, each with its own frozen HF budget (such as the BF16 wide stand-in tile on ROCm and CUDA below sm_80), Inkling attention lanes in another F32 sum order, which have no frozen budget, and on an R9700 under Vulkan the routed Q4_K experts' and every Q6_K matrix's f16 prompts on the matrix unit, which round their inputs to binary16 (`docs/PRECISION.md`, section 9b).
The disk cache keeps the entries of the two modes apart on a device that has both.

## `llmx generate`

```text
llmx generate <in.gguf> ("<prompt>" | --file <path>) [flags...]
```

`--dtype` selects activation precision (Precision, above).
`--yarn` and `--yarn-original-ctx` scale the rope (Rope scaling, above).

Prompt-process `prompt`, then autoregressively generate tokens until eos or `--max-tokens`.
Streams generated text as tokens arrive, reasoning included.
`--file <path>` (`-f`) in place of the prompt reads it from a UTF-8 file, as `logits` and `perplexity` read their text, for a prompt longer than a command line holds.
The prompt is raw text unless `--chat` is given, which sends it as one user message through the model's `tokenizer.chat_template` with the assistant's header after it and no system message, as `/v1/chat` renders a conversation of that one message; a template the renderer refuses stops the command, as it stops `chat`.
`--mmproj F --image A[,B...]`, with `--chat`, reads images into the one user message, before its text: `F` is the vision encoder file beside the model (an `mmproj` GGUF), each image a PNG or JPEG file, and each is decoded, resized as the encoder's processor resizes it, encoded on the device of the model's embedding and placed among the prompt's positions as the model's own processor places it (docs/VISION.md, section 4).
`--image-max-tokens N` bounds the tokens a resized image takes, by default at the encoder's bound; it is a count of tokens, so it takes the suffixes `--ctx-size` takes (4k is 4096), and each encoder turns it into its own resize bound, an encoder whose images always take more being refused at start.
For an `inkling2v` encoder N bounds an image's 40 px tokens, 4096 by default and at most, and an image past it is refused, since Inkling-2's processor never resizes (docs/VISION.md, section 12).
For a `deepseek41v` encoder N bounds an image's whole block, its markers included (h * (w + 1) + 2 rows, 1024 by default, 4 to 4096), and an image the bound leaves thinner than 3 patches a side is padded to whole tokens, as the official processor pads it (docs/VISION.md, section 11).
The three flags go together and with `--chat`; an image file whose name holds a comma cannot be named, as a `--device` entry cannot.
A model whose architecture places no image rows, an encoder whose rows are not the embedding's width, a vocabulary without the token the encoder's template marks an image with, and a text whose own image tokens make the prompt mark more images than were given are refused by name.
The encoder runs on the device of the model's embedding, the CPU or a Vulkan device.
With `--drafter` the lookup drafts from the prompt's text and never from an image's rows, and the embedded drafter places its rows after an image as the model does, so the output is the same either way (docs/VISION.md, section 5).
Stop matching retains the matching token in output, including any suffix within that token, as before.

Generate and chat show model-loading percentages and processing/generating phases on stderr when it is a terminal, or when `--verbose` is set.
Loading percentages exclude metadata and padding.
In `mapped` mode they count payload warming before placement; an oversized payload is not warmed and goes straight from 0 to complete.
In `auto` and `direct`, progress starts after construction and counts streamed tensors and any host-weight warming.
The processing message reports the prompt token count before prefill begins, not a token-by-token completion percentage.
Redirected stderr still carries the dtype report; progress is hidden unless `--verbose` is set.
Text continues to stream when stdout is redirected.

Prints `pp:` (prompt-processing) and `tg:` (text-generation) timing lines: `N tok, <ms>, <tok/s>`.

`--seed` is a decimal whole number up to 2^64 - 1, so a leading zero does not make it octal and a `0x` prefix is refused.
`--temp` and `--top-k` are at least 0, `--top-p` is 0 to 1, `--penalty` is at least 1, `--presence-penalty` and `--frequency-penalty` are -2 to 2 and `--min-p` is 0 to 1, the ranges the server takes for the same settings.
The penalties act on a token's score before the temperature, in this order: `--penalty` divides a generated token's positive score or multiplies a negative one, once however often it was generated; `--presence-penalty` then subtracts its value once for a generated token, and `--frequency-penalty` its value once for each time the token was generated, as the compatible APIs define them.
A negative value favors repeats.
`--min-p` is applied last: of the tokens `--top-k` and then `--top-p` keep, those whose probability at the temperature is less than F times the likeliest token's are dropped, so a flat distribution keeps many tokens and a peaked one few.
At 0, 0 and 0 the three change nothing, and a run is byte-identical to one without them.
A sampled token is drawn from the tokens `--top-k` and `--top-p` keep, ranked by score with a tie going to the lower id, so a `--seed` gives the same tokens on every run and through the server with the same settings.
`--top-k 0` ranks only the best tokens, 64 at first and more as the `--top-p` nucleus needs them, and with `--top-p 1` ranks none: the draw walks every token in id order.
`--ignore-eos` takes the end-of-text token out of every draw, greedy included, so the reply runs to `-n` unless a `--stop` match ends it first; the server's `ignore_eos` is the same rule, and the two give the same tokens for the same settings.
The model's context still bounds the reply: a `-n` up to what the prompt leaves of it runs to `-n`, and past that the command stops with the context error, as it does without the option, where the server refuses such a request before it starts.
`--drafter lookup` drafts the tokens that followed the latest earlier occurrence of the last three tokens, else two, else one, of the prompt and the reply so far, and verifies the last token and up to `--draft-max` drafts in passes of generated tokens of up to 64 rows, a pass taking the rest of a draft only where every draft before it was kept (docs/SPECULATIVE.md, section 3).
Each row is sampled as the token without drafts would be, so the text, the ids and every draw are the same as with `--drafter off`, greedy or seeded; drafts that match save passes, which pays where the reply repeats its prompt or itself, and a reply whose drafts kept average below half a draft a verify drafts nothing for its next 16 tokens, then tries again.
On a model that keeps a recurrent state a verify keeps the state it started from in a slot of its own, and a rejected draft runs the state's update again over the rows it keeps.
`--drafter embedded` drafts with the MTP block a qwen35 or qwen4exp file carries after its layers (docs/SPECULATIVE.md, section 7): the model is loaded with the block on the device of its head, every pass writes the block's cache rows for the tokens it feeds, and each round's drafts are one chain of the block's rows on that device; a file without the block is refused by name.
The text, the ids and every draw are those of `--drafter off` here too.
`--drafter` is a list of sources tried in the order given, comma-separated, and one rule reads every value: `off` alone drafts nothing; `lookup` is the history's lookup; `embedded` is the MTP block of the model's file; anything else is a drafter file beside the model.
A drafter that runs a model, `embedded` or a file, drafts alone as `--drafter embedded` or `--drafter PATH`, and stands behind the reply's own history as `--drafter lookup,embedded` or `--drafter lookup,PATH`: where the last 8 tokens of the prompt and the reply so far occur earlier in them, the tokens that followed are the round's drafts and the drafter is not run that round, which pays where a reply repeats its prompt or itself and changes nothing elsewhere (docs/SPECULATIVE.md, section 8).
Each of the two rests on its own kept drafts, so one that misses does not stop the other.
`lookup,embedded` is the usual form for a model whose file carries the block: measured on Qwen3.8-27B Q8_0, on one MI50 and on a tensor group of two, it lost nothing beyond the spread on any kind of reply and gained 17.3 and 21.4 percent on code edits (docs/STATUS.md), figures for those cards and that model; `embedded` alone measures the drafter by itself, or serves where a reply's own history is known to mislead.
`embedded` and a file once stood behind the history's own draft by themselves; `lookup,embedded` and `lookup,PATH` give that, and `embedded` alone is the drafter alone.
Every rule of the list is a usage error where the line is read, before a model file is: an empty entry, a source twice, `off` beside another source, two sources that run a model (`embedded,PATH`), and lookup behind a model drafter (`embedded,lookup`, which is `lookup,embedded`), the last refused because the history's own draft is the only thing that goes ahead of a model drafter.
A drafter file whose path holds a comma cannot be named, as a `--device` entry cannot.
Whether a file holds MTP blocks or is a draft model is known only once it is read, so it changes nothing in the list, and `serve` refuses a draft model by name after loading it.
`--drafter PATH` names a drafter file beside the model, which must pair with it before any byte of either is read (docs/SPECULATIVE.md, step 6): the same tokenizer (tokens, token types, merges, pre-tokenizer and end of text), and for the kind of drafter it is, its widths and blocks; a file that does not pair is refused, naming both files and both values.
A file of the model's MTP blocks, as `llmx-drafter-pack split` writes one from a file that embeds them, drafts as `embedded` does, the same drafts bit for bit; a draft model, a model of its own with the same tokenizer such as Qwen3-0.6B for Qwen3-8B or Qwen3.5-0.8B for Qwen3.6-27B, is loaded on the same devices once the model has taken its room and drafts greedily on its own history, one pass to catch up and then a token a step; a DFlash-family sidecar (a DSpine, DFlash2 or DFlash file beside a qwen35-family model) drafts a block of tokens from the target's layer rows, on a single device or the CPU, and whole on a tensor group's first member (docs/SPECULATIVE.md, 11. DFlash drafters beside a qwen35 model: DSpine).
With `--verbose`, a line after the ids gives the drafts kept and fed at each draft position, as `drafts kept: 7/10 4/8 ...`.
With `embedded` or a drafter file beside the model on one device, `generate` queues each verify behind the drafter's chain and feeds it the drafts on the device, reading them only once the verify is queued, and `--verbose` counts those verifies as `verifies fed on the device: N` (docs/SPECULATIVE.md, section 3).
A verify costs more than a step, and on a device its cost steps where its rows cross a build of the Q8_0 decode kernel, which is built for 1, 2, 4, 8, 16 and 32 columns and takes the narrowest that holds a pass's rows: on an MI50 the kernel's time rises by about 30 percent from a verify of 4 rows (depth 3) to one of 5 (depth 4), which takes the 8-column build, and by about 60 percent from 8 rows to 9 (depth 8), which takes the 16-column build, so depth 4 can give fewer tokens a second than depth 3 and depth 8 than depth 7.
`generate` and `chat` time a plain step and their verifies and draft each verify to the depth within `--draft-max` that pays for its round, resting drafts that do not (docs/SPECULATIVE.md, section 3), and the default stays 3; the server prices each pass by its rows and drafts only where that gains (docs/SERVER.md, Drafts). docs/STATUS.md has the measurements.

`--stop TEXT` stops generating once decoded output contains the text, at most 256 bytes; repeat it for more texts, at most 16, and the reply ends at the first met.
`--drafter` takes `off`, or sources tried in the order given, comma-separated: `lookup`, `embedded` or a drafter file beside the model, as `lookup,embedded`.
`--draft-max N` (default 3) is the most drafts a draft holds, verified up to 63 a pass, or fewer where the model's rings hold fewer rows of headroom, 1 to 1023; it is refused without `--drafter`.

`--verbose` prints:

- the prompt-token and thread counts and the loading and processing status;
- KV allocated, peak and used bytes (a tensor group's over all its members) and, for a model that keeps one, its recurrent state bytes, all F32, as `recurrent state N bytes f32`;
- lookup layers' row reads kept, restarted and late (`lookup reads:`, where a table is read from the file);
- after `tg:`, the generated token ids as `ids: a,b,...`, which `logits --then-ids` reads back;
- with a drafter, the drafts kept by position as `drafts kept:` and, for drafts the history gave ahead of a drafter, `own drafts kept:`;
- for a Vulkan tensor group, its sums by route as `group sums: tagged N, fenced M`, with `, no gate` where its receivers do not run in the members' streams.

Flags ([Option reference](#option-reference)): `--chat-template-file`, `--max-tokens`, `--stop`, `--ignore-eos`, `--verbose`, `--temp`, `--top-k`, `--top-p`, `--penalty`, `--presence-penalty`, `--frequency-penalty`, `--min-p`, `--seed`, `--drafter`, `--draft-max`, `--device`, `--dtype`, `--yarn`, `--yarn-original-ctx`, `--layer-shares`, `--tensor-width`, `--threads`, `--threads-batch`, `--ubatch`, `--kv-tokens`, `--cache-type-k`, `--cache-type-v`, `--n-cpu-moe`, `--cpu-moe`, `--moe-stream-from`, `--expert-cache`, `--expert-profile`, `--lookup-storage`, `--load-mode`, `--kernels`, `--numerics`, `--file`, `--chat`, `--mmproj`, `--image`, `--image-max-tokens`.

## `llmx chat`

```text
llmx chat <in.gguf> [--system "<text>"] [flags...]
```

`--dtype` selects activation precision (Precision, above).
`--yarn` and `--yarn-original-ctx` scale the rope (Rope scaling, above).

Interactive chat loop reading lines from stdin.
Uses the model's `tokenizer.chat_template` to format the conversation, rendered byte for byte as the Jinja template language defines it (`docs/src/inference-chat.md` lists what the renderer takes).
Supports the same sampling and drafting flags as `generate`, plus `--system` to set the system message (default: `You are a helpful assistant.`), and `--chat-template-file` to replace the model's template (Chat template file, above).
Messages come only from stdin, so a positional argument after the model is refused.
A template that uses a part of the template language the renderer does not take is refused, with the reason, before the first turn; `generate` without `--chat` still runs on that file.
A template can also refuse a conversation itself, and that ends the command with the template's message.
Each reply is kept in the history as the model wrote it, except under a template that reads `reasoning_content` and does not split a reply at `</think>` itself, such as the Qwen 3.8 ones: there the reply after its `</think>` is kept as the content and the reasoning before it as `reasoning_content`, which is the only way those templates show earlier reasoning.

Each input line is a follow-up in the same conversation.
The runtime renders the complete conversation with its assistant-generation header and reuses KV only when the cached token IDs are an exact prefix; on a model that keeps a recurrent state it keeps a checkpoint at the stable prefix boundary and retracts to it when the template rewrites earlier turns and the prompt's row class matches, otherwise it rebuilds the cache.
This single-conversation rule is the CLI's own and does not use the server's multi-conversation cache.
The template supplies turn-ending tokens; chat does not insert an extra EOS.
With `--ignore-eos` every reply runs to `-n` tokens, and the next rendered turn closes it as it closes any other.
An empty rendered prompt is an error.
History must fit the model context; automatic truncation and concurrent conversations are not implemented.

For a quick follow-up check, keep one chat process open:

```powershell
.\llmx.exe chat "model.gguf" --threads 6 --temp 0 -n 256
```

Enter `My name is Ada. Remember it.`, wait for the reply, then enter `What is my name?`.
Each line continues the same conversation; starting a new process starts a new history.
Press Ctrl+C to exit.

Flags ([Option reference](#option-reference)): `--chat-template-file`, `--max-tokens`, `--stop`, `--ignore-eos`, `--system`, `--verbose`, `--temp`, `--top-k`, `--top-p`, `--penalty`, `--presence-penalty`, `--frequency-penalty`, `--min-p`, `--seed`, `--drafter`, `--draft-max`, `--device`, `--dtype`, `--yarn`, `--yarn-original-ctx`, `--layer-shares`, `--tensor-width`, `--threads`, `--threads-batch`, `--ubatch`, `--kv-tokens`, `--cache-type-k`, `--cache-type-v`, `--n-cpu-moe`, `--cpu-moe`, `--moe-stream-from`, `--expert-cache`, `--expert-profile`, `--lookup-storage`, `--load-mode`, `--kernels`, `--numerics`.

## `llmx bench`

```text
llmx bench [flags...]
```

`--dtype` selects activation precision only with `--model` (Precision, above), and `--yarn` and `--yarn-original-ctx` scale the rope only with it (Rope scaling, above); the synthetic benchmark refuses all three.

Micro-benchmark of the backend hot paths, plus end-to-end TPS:

- `matmul`: Q8_0 matvec on an `N x N` matrix (`--size`, default 1024), timed after one untimed call so that one-time setup stays out.
  Reports ms and GFLOPS.
- `rms_norm`: RMSNorm on `N` elements.
- `norm_rope`: per-head RMS norm followed by rotary position embedding on one row of `N` floats, the op the model runs.
- End-to-end: prompt-process `--p` tokens (default 64) into a reset KV cache by repeated single-token `step()` calls and report pp tok/s, then decode `--n` tokens (default 64) over the warm cache and report tg tok/s; the whole run goes once untimed first, so neither figure counts the model's one-time setup on its backend (its cache's first growth, kernels made on first use, a device leaving its idle clocks), which the first repetition of `bench --model` still shows.

This is the command `tests/perf.py` uses as the perf-regression gate.
Its pp metric does not measure batched `Model::prefill`; use the matched real-model comparison below for that path.

| Flag            | Meaning                                      | Default |
|-----------------|----------------------------------------------|---------|
| `--size N`      | hot-path vector/matrix size (multiple of 32) | 1024    |
| `--iters N`     | repetitions for hot-path timing              | 5       |
| `--threads N`   | CPU worker count (0 = auto)                  | 0       |
| `-p`, `--prompt-tokens N` | tokens to prompt-process for the TPS gate    | 64      |
| `-n`, `--decode-tokens N` | tokens to decode for the TPS gate            | 64      |

Flags ([Option reference](#option-reference)): `--verbose`, `--drafter`, `--draft-max`, `--device`, `--dtype`, `--yarn`, `--yarn-original-ctx`, `--layer-shares`, `--tensor-width`, `--threads`, `--ubatch`, `--kv-tokens`, `--cache-type-k`, `--cache-type-v`, `--n-cpu-moe`, `--cpu-moe`, `--moe-stream-from`, `--expert-cache`, `--expert-profile`, `--lookup-storage`, `--load-mode`, `--kernels`, `--numerics`, `--file`, `--prompt-tokens`, `--decode-tokens`, `--size`, `--iters`, `--model`, `--repeats`, `--seqs`, `--depth`, `--profile`.

## `llmx serve`

```text
llmx serve <in.gguf> [flags...]
```

`--dtype` selects activation precision (Precision, above).
`--yarn` and `--yarn-original-ctx` scale the rope (Rope scaling, above).

The multi-user server (`docs/SERVER.md`): one model, a sequence per request, selected ready decoding requests advanced by one token in a pass with prompt or replay slices beside them, tokens streamed as they are sampled.
A pipelined split can keep several passes in flight.
HTTP/1.1 without dependencies or TLS; put a reverse proxy in front of it when it faces a network.
Defaults: `127.0.0.1:8080`, 16 sequences, a queue of 64.
`--max-seqs` is how many requests decode at once, the rest wait in the queue, and past `--max-queue` queued requests a new one is refused with 503.
Paused requests wait apart and are not counted.
`--ctx-size` (`-c`) is the most tokens one request may hold, prompt and reply together: at most the model's context, which is its default, and a value past it is refused as the server starts, once the file has been read.
`--kv-tokens` is the KV pool's total token budget, shared by every request, rounded up to whole KV blocks (128 tokens on the CPU, 64 on a Vulkan device).
Without it the pool is every whole block the devices' free memory holds beside the weights, a pass's activations, a recurrent state for each of the `--max-seqs` requests, the state checkpoints and an embedded drafter with its first mark; on the CPU, or over devices among which one's free memory is the host's or unknown, it is the model's context, and the start line says why.
Beside experts on the CPU with a routing profile or `--expert-cache`, the pool first leaves the experts their slots: those that hold 99% of the profile's picks, at most the SIZE, as far as they fit beside a pool of 8192 tokens for each of the `--max-seqs` requests (the model's context where that is fewer) and at least 32768 in all; the pool then takes the rest.
A server whose prompts are longer than that names its pool with `--kv-tokens`.
A model with lookup tables places them first, under `auto` or `device` storage: each table goes to the devices where it fits beside a pool of the model's context or 8192 tokens, whichever is fewer, else to its file, and the pool then takes what the tables leave; the `lookup table` load line names that floor.
Under `auto` a table on the devices then moves to host memory where the host holds it and keeping it on the devices would leave the layer split uneven, as above, and the pool fills again; the load line gives both splits, as `device` does when it keeps a table there.
Either budget is also held so that no one KV buffer passes the largest allocation a device states, such as a Vulkan driver's `maxMemoryAllocationSize`.
The default follows the free memory at start, so a server beside other work on its devices gets another pool at each start; `--kv-tokens` fixes it.
It also waits at start, about 5 s, for that memory to stay level, which a server given `--kv-tokens` the devices hold does not.
The server fits the budget as it loads: where the devices cannot hold a given `--kv-tokens` beside all that, it takes the most whole blocks they hold, and it backs the whole budget at load, so no request grows the cache; a model that leaves no room for one block is refused before the server serves.
Every other model command takes `--kv-tokens` with the same meaning and fits its budget the same way, by default the model's context, the sequences `bench --model` holds or the prompt and `-n` tokens of `generate` without an image, and backs it whole at load, so no pass grows the cache past what the devices hold.
A budget given below those sequences or that prompt and reply grows to hold them, and where the devices hold fewer tokens than they take, the command is refused with both counts rather than run on a smaller cache.
A drafter fits beside the budget and never changes it (docs/SPECULATIVE.md), so where the devices hold a model's whole context and no drafter beside it, a command with a drafter runs with a smaller `--kv-tokens`.
A `generate` with an image, `chat`, `logits` or `perplexity` run given a budget below its prompt plus `-n` ends at the pass that runs out, with `KV cache: block budget exhausted; the run needs more tokens than --kv-tokens gives`.
A budget the devices hold is taken at once; one the fit cuts first waits for their free memory to settle, about 5 s on a device and up to 30 s on the CPU, whose free memory moves between reads.
On the CPU the backed cache is the operating system's zero pages, so it takes memory only as passes fill it.
A request holds at most the smallest of `--ctx-size`, the model's context and the pool, which `/v1/health` gives as `server.request_tokens` and `/v1/models` as `context_length`.
`--ctx-size` reads differently for `perplexity`, where it is the scoring window, and `generate`, `chat`, `logits` and `bench` take none.
Over several devices the server first prints what each device was given, as `bench --model` does, and the fit reads the devices' free memory only once it has risen no further for five seconds, or after thirty, so a server restarted on cards its predecessor held places its layers as on idle cards; a command placing a split by free memory, without `--layer-shares`, waits the same only where its first reading does not hold the whole request or gives another split than idle cards would, so on idle cards it starts at once (`docs/src/model-place.md`).
The line the server prints as it starts gives the budget it took and what a request may hold: with 16 sequences over a 40k-token budget that is 2.5k tokens each on average, and a request whose prompt plus `max_tokens` exceeds what a request may hold is refused with 413, or cut under `--context-overflow shift` (below).

The server-only flags accepted by `llmx serve` are listed below.
Each row gives the default and the main range or interaction; the paragraphs after the tables explain the behavior in detail.
Shared flags are `--device`, `--dtype`, `--layer-shares`, `--tensor-width`, `--threads`, `--ubatch`, `--kv-tokens` (its serve default is above), `--cache-type-k`, `--cache-type-v`, `--n-cpu-moe`, `--cpu-moe`, `--moe-stream-from`, `--expert-cache`, `--expert-profile`, `--load-mode`, `--lookup-storage`, `--kernels` and `--numerics`; their meanings and defaults are in the Option reference (above) and the sections on precision, threads, devices, cache types, loading and lookup storage.
`llmx serve --help` prints the same server-only groups.
[OPERATING](OPERATING.md) has setups to copy and what to do when a server misbehaves.

| Group | Flag | Default | Scope, range or interaction |
|---|---|---|---|
| Server | `--host H` | `127.0.0.1` | Listen address |
| Server | `--port N` | `8080` | Port 0 to 65535; 0 asks the system for a free port |
| Server | `--api-key-file PATH` | none | The keys requests send as `Authorization: Bearer KEY`, one a line of at least 16 printable ASCII characters without spaces, blank lines and `#` comments skipped; a key never goes on the command line, which `ps` shows; on POSIX a file other users can read gets a warning |
| Server | `--no-auth` | off | Serve every client, with a warning at start; request bodies must then be `application/json`; one of the two flags is required |
| Server | `--ctx-size N`, `-c` | model context | At least 1 (`k` and `m` suffixes work) and no more than the model context; per-request prompt plus reply limit |
| Server | `--timing` | off | Times rounds and device work for `/v1/health`; slows serving |
| Limits | `--max-seqs N` | `16` | At least 1; active requests, including prompt and generation work |
| Limits | `--max-queue N` | `64` | At least 1; waiting requests before a new request gets 503; paused requests are not counted; connections whose request is not yet with the scheduler, past `--max-seqs` plus `--max-queue` plus 16 for the other routes, get 503 before their request is read |
| Limits | `--passes N` | one more than the stages for a layer split, `1` where its expert cache misses experts and its layers are uneven, otherwise `1` | At least 1; values above 1 require a multi-device layer split |
| Prefix reuse | `--state-checkpoints N` | fitted, up to `--max-seqs` | At least 0; saved recurrent states for follow-up turns; 0 disables them; above 0 refused on a model without recurrent layers |
| Context | `--context-overflow HOW` | `refuse` | `refuse` returns 413; `shift` drops oldest turns when a prompt does not fit, and again as an uncapped reply reaches the limit |
| Speculative decoding | `--drafter D` | `off` | `off`, `lookup`, `embedded` (the model's MTP block), a drafter file with MTP blocks, or comma-separated sources with a model drafter last |
| Speculative decoding | `--draft-max N` | `3` | most drafts a draft holds, verified up to 63 a pass, or fewer where the model's rings hold fewer rows of headroom, 1 to 1023, as `generate` takes it; refused without a drafter |
| Images | `--mmproj PATH` | (none) | Vision encoder file beside the model; the chat routes then read `image_url` parts |
| Images | `--image-max-tokens N` | the encoder's | At least 1, k or m suffix; most tokens of a resized image; needs `--mmproj` |
| Chat | `--chat-template-file PATH` | the model's | Chat template file that replaces the model's own on every route (Chat template file, above) |

`--host-cache-bytes` and `--disk-cache-*` configure the two prefix-cache tiers.
The disk tier holds entries the host tier drops; it requires a host cache, so it is unavailable when all caches are on the CPU or the host cache is set to 0.

| Group | Flag | Default | Scope, range or interaction |
|---|---|---|---|
| Host cache | `--host-cache-bytes SIZE` | half the free host memory, a lookup table's hot rows first and the prefixes room for `--max-seqs` full histories in the rest; none for the prefixes when every cache is on the CPU | At least 0 bytes; `0` disables host prefix reuse and keeps no lookup rows |
| Disk cache | `--disk-cache-bytes SIZE` | `0` | At least 0 bytes; `0` disables disk tier; requires a host cache |
| Disk cache | `--disk-cache-dir PATH` | `<home>/.cache/llmx/kv` | Non-empty directory path |
| Disk cache | `--disk-cache-floor SIZE` | larger of 16 GiB and one twentieth of the file system | At least 0 bytes of free space to preserve after writes |
| Disk cache | `--disk-cache-keep` | off | Keep entries for a later server; writes while idle and at a clean exit |
| Disk cache | `--disk-cache-max-age TIME` | `24h` | Seconds, or a number suffixed by `s`, `m`, `h` or `d`; `0` disables age expiry |
| Disk cache | `--disk-cache-adopt WHICH` | `exact` | `exact` adopts this build's entries; `proved` also checks another build's entries and requires `--disk-cache-keep`; recurrent-state models need at least two `--state-checkpoints` for proof |

`--port` is 0 to 65535, 0 asking the system for a free port, which the server prints as it starts, and `--max-seqs`, `--max-queue`, `--passes`, `--ctx-size` and `--kv-tokens` are at least 1.
Every route but `/v1/live` needs a key ([SERVER](SERVER.md), Authentication): `--api-key-file PATH` gives the keys, and `--no-auth` serves every client with a warning, which development uses; `serve` does not start without one of the two, and refuses both together, a key shorter than 16 characters or one with a space, a control character or a character beyond ASCII.
A request without a key the server holds is answered 401 with a `WWW-Authenticate: Bearer` challenge as soon as its head is read, before any body, and `/v1/health` counts them as `requests.since_start.unauthorized`; under `--no-auth` a request body that is not `Content-Type: application/json` is answered 415.

`--state-checkpoints N` is how many such states the server keeps, each the size of one request's state (149.6 MiB on Qwen3.6-27B), by default the fewer of `--max-seqs` and the most that take at most a quarter of the KV budget's room; the oldest finished conversation's goes first, and 0 keeps none, so a follow-up turn recomputes its whole prompt and a paused request resumes from its start.
The line the server prints as it starts gives the number it took and the KV tokens they took from the budget; a model without recurrent layers keeps no state, so it refuses a count above 0.
The startup report also gives the cache types, CPU workers and load mode.
On redirected stderr these appear as `server: KV cache f16/f16, 8 CPU threads, load mode auto` (or `no layer on the CPU`).

`--context-overflow HOW` says what a prompt gets that does not fit what one request may hold, the smaller of the model's context and the KV budget, beside its reply.
With an explicit `max_tokens`, the prompt must leave room for that many reply tokens.
On the compatible routes, omitting the cap requires the prompt to leave at least one eighth of the request limit free.
The reply can use all the remaining room.
`refuse`, the default, answers 413 on every route with the prompt's tokens, the limit and this flag's name; that includes a prompt without `max_tokens` that fits but leaves less than the eighth, which was answered with a reply cut short at the limit before 2026-10-12.
`shift` cuts the prompt on every route and serves it: use it for chat front ends that do not manage their own context.
A chat route drops the oldest messages after the system message, whole messages only, the kept window starting at a user message so a tool call stays with its results; where the newest turn alone does not fit, as an agent's turn of many tool calls can, it drops that turn's oldest tool exchanges too, each an assistant message with all its results, keeping the system message and the newest user message, and refuses only where those and the newest exchange do not fit; a text route keeps its leading block, up to the first end token, and drops whole turns after it, or rows where the prompt has no end token.
A cut drops in steps of half the limit, counted from the prompt's start, so a conversation that goes on is cut at the same message turn after turn: the turn that cuts reads its kept window again, once, since no saved state or cache row of the longer prompt serves the shorter one on any model, and the turns after it reuse it until the next step.
So with the eighth a chat without `max_tokens` is cut when it passes seven eighths of the limit, the kept window is then about three eighths, and the next cut is half the limit of new rows away; the turn that cuts reads those three eighths again, about 98000 tokens at a limit of 262144.
A reply says what was cut in its `context` object, beside `usage` on the compatible routes: `tokens`, the rows the request holds, `limit`, and after a cut `dropped_messages` (chat routes), `dropped_tokens` and `at_marker`, false where a text prompt had no turn end to cut at.
A reply without `max_tokens` that reaches the limit while it is written goes on under `shift`: the history it holds, its prompt and the reply so far, is cut by the same rule, the reply the newest turn's tail, and the reply continues on what is kept, one reply to the client, ending only at the end of text, a stop text or a cancel (docs/SERVER.md, A reply that reaches the context).
Where no message cut leaves the reply room, the system message and the newest user message stay and the reply's oldest rows go in whole steps, so its newest rows stay.
Each part is the reply a client gets for the kept history with the same settings and seed, the penalties reading the tokens written since the shift; `context` then also gives `reply_shifts`, and its drops are every cut's.
Under `refuse` such a reply ends with `length` at the limit.

Placement, passes in flight, the host and disk cache tiers, drafting, sampling threads and admission are explained in [SERVER](SERVER.md) (Serving flags in depth) and [DISK-TIER](DISK-TIER.md) (The disk flags in detail).
The routes, their fields, `/v1/health` and its fields are in [API](API.md).

Flags ([Option reference](#option-reference)): `--chat-template-file`, `--drafter`, `--draft-max`, `--device`, `--dtype`, `--yarn`, `--yarn-original-ctx`, `--layer-shares`, `--tensor-width`, `--threads`, `--ubatch`, `--kv-tokens`, `--cache-type-k`, `--cache-type-v`, `--n-cpu-moe`, `--cpu-moe`, `--moe-stream-from`, `--expert-cache`, `--expert-profile`, `--lookup-storage`, `--load-mode`, `--kernels`, `--numerics`, `--mmproj`, `--image-max-tokens`, `--host`, `--port`, `--api-key-file`, `--no-auth`, `--ctx-size`, `--timing`, `--max-seqs`, `--max-queue`, `--passes`, `--host-cache-bytes`, `--disk-cache-bytes`, `--disk-cache-dir`, `--disk-cache-floor`, `--disk-cache-keep`, `--disk-cache-max-age`, `--disk-cache-adopt`, `--context-overflow`, `--state-checkpoints`.

For a local test, start the server on its default loopback address.

```
llmx serve Qwen3-0.6B-Q8_0.gguf --device vulkan:0 --port 8080 --no-auth
```

In a second terminal, stream a reply and tokenize the same prompt.

```sh
curl -N -H 'Content-Type: application/json' -d '{"prompt":"The capital of France is","max_tokens":16,"stream":true}' http://127.0.0.1:8080/v1/generate
curl -H 'Content-Type: application/json' -d '{"text":"The capital of France is"}' http://127.0.0.1:8080/v1/tokenize
```

## Serving load (`tools/server_load.py`)

A running server under load, measured the way serving runtimes are compared: `python tools/server_load.py --url http://127.0.0.1:8080 [flags]`, standard library only.
Every request streams a greedy reply, or with `--sampled` one drawn at llmx's defaults, so the arrival of each token is timed and the work of a request is fixed.

| Flag | Meaning | Default |
|---|---|---|
| `--url U` | the server | `http://127.0.0.1:8080` |
| `--api-key-file PATH` | a file whose first key the server needs, sent as `Authorization: Bearer KEY` | none |
| `--api A` | `llmx` (`/v1/generate`), `openai` (`/v1/completions`) or `completion` (the reference server's `/completion`) | `llmx` |
| `--model M` | the model id `--api openai` sends | the first id `/v1/models` lists |
| `--concurrency C ...` | closed-loop levels: C users, each sending its next request when its reply ends | `1 2 4 8 16 32 64`, none when `--rate` is given alone |
| `--rate R ...` | open-loop levels: requests arriving at R a second as a Poisson process, each sent at its time whatever is still running; `inf` sends them all at once | none |
| `--num-prompts N` | requests a level | one a user in the closed loop, 100 in the open loop |
| `--rounds N` | repeats of each closed-loop level; the table shows the round with the most output tokens per second among those in which no request failed | 2 |
| `--tokens N` | tokens a request asks for, a reply ending at the end of text | 64 |
| `--output-len N` | in place of `--tokens`: exactly N tokens a request, with `ignore_eos` sent | |
| `--input-len N` | every request its own prompt of N tokens | the eight short fixed prompts |
| `--input-len-range LO:HI` | prompt lengths uniform from LO to HI | |
| `--seed S` | seeds the prompt lengths, the prompts and the arrivals | 0 |
| `--sampled` | every request drawn at temperature 0.8, top-k 40 and top-p 0.95, llmx's defaults, with seeds 1 up to the level's request count, sent explicitly on every API, and on `--api completion` the reference server's other samplers sent switched off | greedy |
| `--warmup N` | requests before any level, at the longest prompt and the full reply | 1 |
| `--timeout S` | seconds a timed request may go with nothing arriving before it fails, the limit the tool always put on every read | 600 |
| `--total-timeout S` | seconds a timed request may take in all before it fails | 21600 |
| `--json PATH` | every request's record and every level's figures, rewritten after each level | |
| `--self-test` | check the stream reading and the figures on made-up times and against an in-process server, and exit | |

An open level sends its requests whatever the server is still running, and the server queues what it cannot run yet.
`llmx serve` runs 16 requests and queues 64 more by default and refuses the rest with 503, which count as failures, so for an open level start it with `--max-queue` at least `--num-prompts`.

A prompt of `--input-len N` is the word "the" and random words from a fixed list after it, a different prompt for every request, so requests share no prefix beyond the first word but by chance.
The prompt lengths come from the seed alone, before any prompt is built, so the n-th request of every level and round has the same length, whatever the server under test counts; the words come from the seed and the level and round.
The same seed gives the same prompts, so a second run against a server that kept the first run's prefixes can reuse them; the `reused` column shows it, and another `--seed` avoids it.
A prompt's length counts every token the server reads, a start token it adds included.
Where the server has a tokenize route (`POST /tokenize`, or `POST /v1/tokenize` as `llmx serve` has) each prompt is counted there and trimmed or extended to its length, and a line below the table lists any prompt that cannot reach it; otherwise two one-token requests on the word list, once and twice, show whether every word is one token, and when it is a prompt's length is exact by construction.
Where the replies report their prompt tokens (`usage` on `--api openai`, `tokens_evaluated` on `--api completion`) a line below the table lists any that miss their target.
`--output-len` asks every route to ignore the end of text, which llmx's routes do (`ignore_eos`), so there every reply has its length; a server that does not honour `ignore_eos` can still end a reply at the model's end of text, and the `short` column counts such replies.

One row per level: the first eight columns are the tool's earlier table (output tokens per second, requests per second, time to first token and inter-token latency at the median and the 99th percentile), then prompt and output tokens per second (`all tok/s`), time to first token at the mean and the 90th percentile, time per output token after the first (`tpot`, per request (end - first token) / (tokens - 1), the end being the reply's last event) at the mean, median and 99th percentile, end-to-end latency to the reply's last event at the median and 99th percentile, the mean prompt and output tokens, the counts (completed, failed and short) and the mean prompt tokens a request reused from the server's prefix cache.
Figures are over the completed requests, from a level's first send to its last reply's end; time to first token counts from before the connection is opened.
A reply's tokens are the count it reports where it reports one, so an event of several tokens counts them all and an event holding only the rest of a character split across tokens counts none.
A request fails on an HTTP error, a refused or dropped connection, an error event, a stream that ends before its last event, or either timeout; each failure is counted and its reason listed below the table, for every round of a closed level, the ones the table does not show included.
Reused tokens are read from the replies (`timings.cache_n`) or, on the native route, from the difference of `/v1/health`'s `reuse.since_start.tokens` around the level.
Every prompt starts with "the", so a server that matches prompts token by token reuses that word and any start token, one or two tokens a request.
`--api completion` sends `cache_prompt: false`, as the tool always has, so the reference server's `/completion` reuses nothing; `--api openai` leaves every server's prefix cache at its default.
Below the table an open level also notes sends that fell behind their arrival times at the 99th percentile by over 10 ms or a twentieth of the mean gap between arrivals, whichever is longer, and any level the requests that took over 100 ms to connect, as a burst past the server's listen backlog does; every request's send lag and connect time are in `--json`.

The tool exits 0 when every timed request completed and 3 when any failed, after printing the table and its notes and writing `--json`; it exits 1 when the server cannot be reached or the warm-up fails.

Start a local server with room in its queue for either load test.

```
llmx serve Qwen3-0.6B-Q8_0.gguf --max-queue 256 --no-auth
```

In a second terminal, run the concurrency sweep or the arrival-rate sweep.

```
python tools/server_load.py --input-len 128 --output-len 128 --concurrency 1 2 4 8 16 32 64 --num-prompts 128 --json closed.json
python tools/server_load.py --input-len-range 64:1024 --output-len 128 --rate 1 2 4 8 inf --num-prompts 200 --json open.json
```

## `llmx bench` with a model

```text
llmx bench --model <in.gguf> [flags...]
```

| Group | Flags | Reference |
|---|---|---|
| Model run | `-m`/`--model`, `-p`/`--prompt-tokens`, `-n`/`--decode-tokens`, `-r`/`--repeats`, `-sq`/`--seqs`, `-dep`/`--depth` | Prompt tokens, decode tokens, repeats, concurrent sequences and optional draft depth |
| Device execution | `--threads`, `--ubatch`, `--kv-tokens`, `--device`, `--layer-shares`, `--tensor-width`, `--n-cpu-moe`, `--cpu-moe`, `--moe-stream-from`, `--expert-cache`, `--expert-profile`, `--cache-type-k`, `--cache-type-v`, `--load-mode`, `--lookup-storage`, `--kernels`, `--numerics`, `--dtype` | Shared execution options described above |
| Measurement and drafts | `--file`, `--profile`, `--drafter`, `--draft-max`, `--verbose` | Time device kernels, measure draft chain and verify work, or print each timed repetition's graph runs |

`bench --model` times the path `generate` runs: a warm-up, then `-r` repeats (default 3) of the prompt of `-p` tokens through generate's prefill (`pp N`, honouring `--threads-batch`) and of a greedy reply of `-n` tokens through generate's own loop after that prompt (`tg N @ dD`, `D` the depth and the prompt), with `--ignore-eos` behaviour and no text output, every repeat from a cleared history.
The report is the mean and standard deviation of tokens per second, the protocol reference runtimes' bench tools use for the same `-p N -n N -r R`.
`--file PATH` reads the prompt from a text file, tokenized as `generate --file` tokenizes it: its first `--depth` tokens are the history, then the next `--prompt-tokens` tokens, or the rest without `--prompt-tokens`, are the prompt; a file too short for them is refused.
Without `--file` the prompt is fixed ids drawn from a fixed seed over the whole vocabulary, reported as `pp-synthetic N`, so a model that reads a table by token reads as many distinct rows as a prompt makes it read.
With `--verbose`, the last `tg` repeat prints the `generate --verbose` lines for its reply (`prefill: N slices`, `kv:`, `lookup reads:`, `ahead:`, `ids:` and the drafts kept), and `matrix-paths:` names the paths the `pp` and `tg` repeats ran; where the depth, the prompt and the reply reach past the model's context, `bench: tg skipped` gives the reach instead.
After them, kernel views over fixed ids, which bench marks as not a model speed: `tg-forced N`, `--decode-tokens` fixed tokens stepped one at a time after the depth, and with `--seqs` the batched decode below.

`--seqs N` measures batched decode through the server's scheduler without HTTP: `N` concurrent greedy replies of `--decode-tokens` tokens from the `--prompt-tokens` prompt (or `--file` text), drafting with `--drafter` where given and reported as `xN tg N @ dP` in aggregate tokens per second, followed by the fixed-id kernel view `xN tg-forced-batched`.
The KV pool is what the run's sequences take at once, each in whole KV blocks up to the model context: the `N` sequences' prompts and tokens, or the one sequence's depth, prompt or decode and the drafter's verify rows; it is fitted to what the devices hold and backed whole at load.

`--depth N` measures a long context: before every repeat, and outside the timer, the history is filled with `N` tokens, and `pp` and `tg` then run on top of it, reported as `pp P @ dN` and `tg G @ d(N+P)`, the protocol reference bench tools use for the same `-d N`.
It takes one sequence.
With `--moe-stream-from N` the depth counts toward a prompt's length, so `pp` at a depth streams once the depth plus `--prompt-tokens` reaches `N`.

`--drafter` and `--draft-max` take the values `generate` takes and draft the `tg` reply as `generate` drafts it; with `--seqs` above 1 a draft model is refused as `serve` refuses it, while `lookup`, `embedded` and sidecar drafters run through the scheduler.
The rollback and `draft-phase` views below time an embedded drafter or MTP blocks in the model's own passes, so lookup and a draft model print `bench: rollback and draft-phase skipped`.

`--drafter embedded`, or a file of MTP blocks beside the model, loads the MTP block as `generate` does and runs its cache rows in every pass, and the `tg` reply drafts with it as `generate` does, so `pp` and `tg-forced` show what carrying the block costs prompt and decode; `off`, the default, loads no drafter, and `lookup`, alone or listed, is refused since the run drafts from no history.
It then times a round's rollback, after a mark and a verify of 3 drafts, the history kept at each of the verify's 4 rows: the retract and the decode step after it as completed work up to the step's logits, each repeat taking every position in turn, and gives the median over the repeats of each position less keeping all 4 in the same repeat, whose retract runs nothing, with the middle half of those differences and the median time of the retract call itself on the host, as `bench: rollback keeping K of 4 rows`, beside the step after keeping all and the mark itself, over `--repeats` runs after one more that is not counted; it needs `--decode-tokens` of 5 or more and one sequence, and where the depth, the prompt, the verify's 4 rows and the step after them reach past the model's context it prints `bench: rollback skipped` with that reach instead.
Last it times a draft's two phases at each draft count from 1 to `--draft-max` (3 by default), each as completed work: the chain of that many drafts after the prompt, then, on a mark, the verify of the last pick and that many tokens up to its logits, which are fixed ids and not the chain's drafts, since a row costs the same whatever token it holds.
A count of 0 is the plain step, each repeat takes every count in turn after the same history, and the medians over `--repeats` repeats after one more that is not counted are printed as `bench: draft-phase 0  a step`, with the ids the verifies fed, and `bench: draft-phase K  chain X ms, verify Y ms`, with the verify's time over the step; it needs `--decode-tokens` above `--draft-max` and one sequence, and where the depth, the prompt and the verify's rows reach past the model's context it prints `bench: draft-phase skipped` with that reach instead.
The mark holds the longer of the rollback's 4 rows and `--draft-max` + 1, so the rollback's figures are those of a mark of that size.
A model whose rings hold fewer rows of headroom times draft counts up to that headroom less one.

`--profile`, on a device backend, runs one more prompt run and one more decode run after the timed runs, each reported on its own as the device time each kernel spent (`profile pp`, then `profile tg` or `profile batched tg`, which starts after its sequences' prompts).
On ROCm, `--profile` disables graph replay for the entire benchmark, including the timed repetitions.
To measure normal throughput, run without `--profile`.
Add `--verbose` to see how many graphs each repetition launched and built.
The output head's products are timed apart from the layers', under their kernel's name with ` head` after it.
With `--drafter` it first runs one more round of the draft timing and gives each count's chain and verify the same way (`profile draft chain K`, `profile verify K`), so a draft row's read of the head and a verify's cost by kernel are measured rather than inferred.
It takes Vulkan, ROCm and CUDA devices and is refused where a listed device is the CPU; with several, a layer split or a tensor group, each section is printed for each device (`profile tg, device vulkan:1`).
Copies between buffers and a write's copy into device memory are timed beside the kernels as `copy` and `write`, and each device's line ends with its idle time between timed ops and the part of it in gaps of a millisecond or more.
On ROCm and CUDA each kernel, copy and zero fill is timed by a pair of events around it, kernels under their `llmx_` names, copies as `upload` from host memory, `readback` to it and `copy` on the device, and zero fills as `fill`.
The device starts each batch of timed work only once the host has issued all of it, so a host that falls behind its device shows as idle between ops rather than as their time, and a timed decode runs slower than an untimed one.
A section times the first 4096 ops, and its first line counts the kernels among them as the dispatches sampled, followed by the ops whose events gave no time as unresolved where there are any; where the section ran more, its next line gives the ops timed, those past the cap left untimed and about how many of its tokens the timed ops cover, which in a decode are the first ones.

How far to trust `--profile` on ROCm and CUDA: each op's pair of events adds a fixed few microseconds to it, which a large kernel does not notice and a small decode kernel does.
Against a rocprofv3 kernel trace of an untimed run on one MI50, prompt kernels of Qwen3-0.6B Q8_0 and Qwen3.6-35B-A3B UD-Q4_K_XL read within 4% of the trace's mean for the large ones and 5-7 us an op high for the small ones.
In decode the 35B's routed products read within 4-8% of the trace's median, and small kernels such as `llmx_rms_norm_16_twin16` 4-6 us an op high, about twice the 0.6B's 5 us norms.
In decode the logits `readback` reads 0.7-1.8 ms a token on the 0.6B against a 46 us copy in the trace: it holds the copy and the runtime's wait to start it after the last kernel, which a trace's copy time leaves out.
That wait is there in untimed runs too (in the trace, 0.6 ms or more for one token in eight) and grows with host load.
The 4096 timed ops cover about 14 of the 0.6B's decode tokens and 6 of the 35B's.
Rank kernels by `--profile`, reading small decode kernels as a few microseconds high; the Vulkan profile, which times inside the command buffer, has no such cost and no cap.
These figures are ROCm's on Linux; CUDA times its ops the same way and has not been measured against a trace.
On Windows HIP's events misplace a few microseconds: against the device's own clock on an R9700, kernels of 0.3 ms in flushes of six read within 4% at the median, but a kernel of 6 us read 2 us and fills of 64 MiB read 5 us in place of 43, the rest going to idle.
`--profile` says so there, so do not rank fills or small decode kernels by it on Windows; the Vulkan profile of the same card has no such limit.
There each flush also waits for the one before it, which shows as idle and slows the profiled run, never a run without `--profile`.
The driver's statistics after the sections are Vulkan's alone.
The decode section then gives the time a pass held the host in the backends, summed over the devices: waiting on tickets, for a free command slot and for staging, and writing uploads (`profile tg: host held per pass`).
Each stage then gets a line of its recordings in the run (`profile pp, stage 1`): how often one started, how many received the residual behind a device-side wait with no host wait or write (MULTI-DEVICE.md, Execution structure), and the host's time in each, apart its wait for the residual's sending stage, its write of the residual into its device and the rest, recording and submitting, with when the residual reached it after the pass's first stage began.

After the `pp` line, `bench: ppN slices` gives the slices each timed prompt was read in, each with that prompt's rate; a pipelined layer split chooses them by the period it measured on its earlier prompts, so the first prompts may take other slices than later ones.
With `--verbose`, `bench: ppN runs launched/built` and `bench: tgN runs launched/built` give each timed repetition's graph runs launched and built over all devices (docs/src/backends-gpu.md, Runs), 0/0 where a backend launches none; a prompt launches none, and a decode builds its runs in the untimed warm-up.

`--size` and `--iters` belong to the synthetic bench and are refused with `--model`, as the flags only a model run reads are refused without it.

```
llmx bench --model Qwen3-0.6B-Q8_0.gguf --device vulkan:0 --prompt-tokens 247 --decode-tokens 32 --repeats 3
```

For matched CPU measurements against the reference runtime, use `tools/compare_cpu.py --llmx PATH --reference PATH --reference-revision SHA --model MODEL.gguf --output NEW_DIRECTORY [--threads N] [--rounds N]`.
The driver sets the same thread count for prefill and decode in both arms, records it, and rejects mismatched results.
The default is six threads; the accepted range is 1-64.
See [ASSETS.md](ASSETS.md#matched-external-cpu-benchmark) for wrapper builds, pinned inputs and measurement scope.

For request consistency checks, `python tools/server_mix_check.py --model MODEL.gguf --text corpus.txt --device cpu --requests 4 --max-seqs 4 --fresh-phases --kv-tokens 8192 --logprobs --cache-type f32` compares requests alone, concurrent and staggered, then against the CLI.
The tool's `--cache-type f16|f32` selects both cache sides for every server and CLI call; omit it to test the runtime default.
`--fresh-phases` starts each capped phase on a fresh server and refuses prefix reuse or pauses, so the pool must hold the requests at once; it cannot be combined with `--uncapped`.
These are validation-tool options; the runtime itself selects sides with `--cache-type-k` and `--cache-type-v`.

## MXFP4 files

MXFP4 GGUF matrices are read-only and execute through the ordinary model commands on the CPU or on Vulkan devices with the required float-preservation and double support.
`quantize` still writes only Q8_0 and Q4_0.
On Vulkan, F16 uses integer rows and, on integer-tile device profiles, eligible dense integer prompts.
Other products use the documented wider F32 path; explicit F32 uses F32 inputs, and BF16 uses rounded inputs.
Existing range repair remains.
A device missing the required properties refuses the type before loading; format support does not silently select another device.
[PRECISION](PRECISION.md) describes the arithmetic contract, and [STATUS](STATUS.md) records the measured performance and any open reference-speed cells.
