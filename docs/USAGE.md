# llmx - Usage

Command-line reference for the `llmx` binary. All commands take the form
`llmx <command> [args...] [flags...]`. Run `llmx --help` for the grouped command
overview, or `llmx <command> --help` for that command's options, defaults and
example. `-h` is equivalent. Help needs no model, device or network connection.

```powershell
.\llmx.exe --help
.\llmx.exe chat --help
.\llmx.exe serve --help
```

## Option reference

This is the complete command-line option list. Each row gives the short and
long spelling, the value where required, and the commands that accept it.
Here, model commands are `generate`, `chat`, `logits`, `perplexity`,
`route-profile`, `serve` and `bench --model`.
Spelling pairs are interchangeable. The older `--p`, `--n` and `--r` spellings
remain accepted by `bench` for prompt tokens, decode tokens and repeats; the
preferred spellings are `-p`/`--prompt-tokens`, `-n`/`--decode-tokens` and
`-r`/`--repeats`. The former sampler spellings `--topk` and `--topp` also
remain accepted as aliases for `--top-k` and `--top-p`.

### Global

| Short | Long | Value | Applies to |
|---|---|---|---|
| `-h` | `--help` | | All commands and the overview |
| `-V` | `--version` | | Overview (`llmx --version`) |

### Model execution and placement

| Short | Long | Value | Applies to |
|---|---|---|---|
| `-d` | `--device` | `LIST` | Model commands; synthetic `bench` |
| `-dt` | `--dtype` | `TYPE` | Model commands |
| `-y` | `--yarn` | `F` | Model commands |
| `-yoc` | `--yarn-original-ctx` | `N` | Model commands |
| `-ls` | `--layer-shares` | `LIST` | Model commands |
| `-tw` | `--tensor-width` | `N` | Model commands |
| `-t` | `--threads` | `N` | Model commands; synthetic `bench` |
| `-tb` | `--threads-batch` | `N` | `generate`, `chat`, `perplexity`, `route-profile` |
| `-ub` | `--ubatch` | `N` | Model commands |
| `-kv` | `--kv-tokens` | `N` | Model commands |
| `-ctk` | `--cache-type-k` | `TYPE` | Model commands |
| `-ctv` | `--cache-type-v` | `TYPE` | Model commands |
| `-ncm` | `--n-cpu-moe` | `N` | Model commands |
| `-cm` | `--cpu-moe` | | Model commands |
| `-msf` | `--moe-stream-from` | `N` | Model commands |
| `-ec` | `--expert-cache` | `SIZE` | Model commands |
| `-ep` | `--expert-profile` | `PATH` | Model commands |
| `-lks` | `--lookup-storage` | `MODE` | Model commands |
| `-lm` | `--load-mode` | `MODE` | Model commands |
| `-k` | `--kernels` | `MODE` | Model commands |
| `-num` | `--numerics` | `MODE` | Model commands |
| `-c` | `--ctx-size` | `N` | `serve`, `perplexity`, `route-profile` |

### Input, templates and images

| Short | Long | Value | Applies to |
|---|---|---|---|
| `-f` | `--file` | `PATH` | `pull`, `bench --model`, `generate`, `logits`, `perplexity`, `route-profile`, with positional input after the model on the last four |
| `-ch` | `--chat` | | `generate`, `logits` |
| `-ctf` | `--chat-template-file` | `PATH` | `generate`, `chat`, `logits`, `serve` |
| `-mm` | `--mmproj` | `PATH` | `generate`, `logits`, `serve` |
| `-im` | `--image` | `PATH` | `generate`, `logits` |
| `-imt` | `--image-max-tokens` | `N` | `generate`, `logits`, `serve` |

### Generation and sampling

| Short | Long | Value | Applies to |
|---|---|---|---|
| `-n` | `--max-tokens` | `N` | `generate`, `chat` |
| `-st` | `--stop` | `TEXT` | `generate`, `chat` |
| `-ie` | `--ignore-eos` | | `generate`, `chat` |
| `-te` | `--temp` | `F` | `generate`, `chat` |
| `-tk` | `--top-k` (also `--topk`) | `N` | `generate`, `chat` |
| `-tp` | `--top-p` (also `--topp`) | `F` | `generate`, `chat` |
| `-rp` | `--penalty` | `F` | `generate`, `chat` |
| `-pres` | `--presence-penalty` | `F` | `generate`, `chat` |
| `-fp` | `--frequency-penalty` | `F` | `generate`, `chat` |
| `-mp` | `--min-p` | `F` | `generate`, `chat` |
| `-s` | `--seed` | `N` | `generate`, `chat` |
| `-sys` | `--system` | `TEXT` | `chat` |
| `-dr` | `--drafter` | `VALUE` | `generate`, `chat`, `serve`, `bench --model` |
| `-dm` | `--draft-max` | `N` | `generate`, `chat`, `serve`, `bench --model` |

### Diagnostics and analysis

| Short | Long | Value | Applies to |
|---|---|---|---|
| `-v` | `--verbose` | | `generate`, `chat`, `logits`, `perplexity`, `route-profile`, `bench --model` |
| `-ck` | `--chunks` | `N` | `perplexity` |
| `-pt` | `--per-token` | | `logits`, `perplexity` |
| `-top` | `--top` | `N` | `logits` |
| `-ti` | `--then-ids` | `PATH` | `logits` |
| `-l` | `--last` | `N` | `logits` |
| `-o` | `--out` | `PATH` | `route-profile` |

### Server

| Short | Long | Value | Applies to |
|---|---|---|---|
| `-ho` | `--host` | `HOST` | `serve` |
| `-po` | `--port` | `N` | `serve` |
| `-akf` | `--api-key-file` | `PATH` | `serve` |
| `-na` | `--no-auth` | | `serve` |
| `-tim` | `--timing` | | `serve` |
| `-ms` | `--max-seqs` | `N` | `serve` |
| `-mq` | `--max-queue` | `N` | `serve` |
| `-pa` | `--passes` | `N` | `serve` |
| `-hcb` | `--host-cache-bytes` | `SIZE` | `serve` |
| `-dcb` | `--disk-cache-bytes` | `SIZE` | `serve` |
| `-dcd` | `--disk-cache-dir` | `PATH` | `serve` |
| `-dcf` | `--disk-cache-floor` | `SIZE` | `serve` |
| `-dck` | `--disk-cache-keep` | | `serve` |
| `-dcma` | `--disk-cache-max-age` | `TIME` | `serve` |
| `-dca` | `--disk-cache-adopt` | `MODE` | `serve` |
| `-co` | `--context-overflow` | `MODE` | `serve` |
| `-sc` | `--state-checkpoints` | `N` | `serve` |

### Hugging Face download

| Short | Long | Value | Applies to |
|---|---|---|---|
| `-rev` | `--revision` | `REF` | `pull` |
| `-cd` | `--cache-dir` | `PATH` | `pull` |
| `-par` | `--parallel` | `N` | `pull` |

### Benchmark

| Short | Long | Value | Applies to |
|---|---|---|---|
| `-p` | `--prompt-tokens` (also `--p`) | `N` | `bench`; synthetic and `--model` |
| `-n` | `--decode-tokens` (also `--n`) | `N` | `bench`; synthetic and `--model` |
| `-sz` | `--size` | `N` | Synthetic `bench` |
| `-i` | `--iters` | `N` | Synthetic `bench` |
| `-m` | `--model` | `FILE` | `bench` |
| `-r` | `--repeats` (also `--r`) | `N` | `bench --model` |
| `-sq` | `--seqs` | `N` | `bench --model` |
| `-dep` | `--depth` | `N` | `bench --model` |
| `-prof` | `--profile` | | `bench --model` |

The detailed sections below explain option values, defaults, constraints and
behavior for each command.

Explicit help exits successfully and prints to stdout. Running without arguments
prints the overview and exits with status 1. Help is recognized immediately
after the command, without other arguments. Positional text remains text in
commands such as `tokenize`, `logits` and `perplexity`; `generate` still rejects
unrecognized arguments beginning with a dash.

A usage error prints the command's page on stderr, or the overview for `--help` or `--version` followed by anything, then `error:` and the reason, and exits with status 2.
That is a missing or extra argument, an unknown flag, a flag without its value, a number out of its form or range, or a flag or argument the command would ignore or overwrite, and it includes `serve` and `pull` without arguments.
A flag that takes a value is given once: a repeat in either spelling is refused. A switch may repeat in the same spelling, but mixing its short and long spelling is refused. So are `--cpu-moe` and `--n-cpu-moe` together.
An empty value that would read as the flag not given is refused as well: `--stop`, `--then-ids`, `--layer-shares`, `bench --model`, `pull --file` and `pull --cache-dir`.
Numbers are decimal and within the flag's range, and a whole number is digits only, with no sign, space, base prefix or fraction.
An unknown command prints `unknown command:` and exits with status 2.
Any other failure, such as a file that cannot be read, prints `error:` and exits with status 1.

## Interactive console output

Each output stream selects its layout independently. On a terminal, `generate`
streams the reply on stdout and follows it with prompt and generation timing.
`chat` shows a prompt when reading from a terminal and labels each reply.
Loading and generation progress go to stderr. One live row follows metadata,
placement, weight transfer and preparation in the order they run. The transfer
shows the percentage, bytes read and total size up to five times per second.
Longer reads also show the average rate and estimated time remaining when space
permits. A successful load leaves a summary of the weight payload and transfer
time. On an interactive terminal, `--verbose` shows the resolved kernel paths
for every device, including native precision paths. Chat shows how many new
prompt tokens it is processing. Generation shows the prompt rate before the
first reply token.
`bench` shows tables with units
and labels fixed-token measurements. Narrow terminals show the table values
under each row's label. For `bench --seqs`, use `--verbose` or redirect stderr
to see individual request records alongside the batch summary.
`info` summarizes large metadata arrays and long text
values on a terminal. For example, the vocabulary appears as a count.
Use `llmx info model.gguf > info.txt` to save the complete list.

`serve` reports its listening address on stderr as soon as the socket opens.
The startup summary shows the device, cache and request limits, how the shared
KV pool budget was chosen, the pass limit and sampling workers. It ends with
`Ready for requests` after the inference routes are published. Completed requests show prompt,
reused and generated token counts, queue time, first-token latency, decode rate
and the finish reason. They also show preparation time, steps and mean time
per pass. Draft counts, pauses and cache restore costs appear when applicable.
As a client, use `/v1/health` to check readiness.

Redirected streams keep their existing records, including the `pp:` and `tg:`
lines around a generated reply and the `bench:` measurement lines. Token IDs,
logits and the path printed by `pull` keep the same stdout format in both modes.
Use `logits --verbose` to see the matrix paths in a terminal.
`--verbose` adds diagnostic details on commands that accept it. Warnings and
errors remain on stderr.

## `llmx --version`

```text
llmx --version
```

Print the release, the build identifier and the numerics fingerprint, for example `llmx 0.1.0+g0123456789ab numerics 3fa9c1d2e07b4a15`.
The fingerprint changes only when a source that can change a result's bits does (`docs/BUILD.md`, The build identifier).
It takes nothing after it.
Tracked changes add `.dirty`; untracked files are excluded. CMake and the plain
Windows build refresh this identifier on each build, including after commits
without reconfiguration. A source archive or unavailable Git reports `+unknown`.
The usage banner shows the same version. Builds do not create commits/tags,
change the release number, or embed timestamps.

## Precision

Commands that load a model accept `--dtype auto|f16|bf16|f32|int8` (default `auto`) and print one `dtype:` record to stderr. It gives the request, resolved policy, architecture default and each device's native, emulated or wider fallback implementation, with a warning for emulation or fallback. The same record appears in `/v1/health` as `dtype`, with `requested`, `declared`, `effective` and `devices`; each device has `device`, `how`, `paths` and its own `effective` dtype. `paths` groups possible matrix families by activation form, including retained F32 operations; it describes the implementation, not which paths a particular request executed. A mixed run retains the requested policy at the top level and lists the wider dtype each device that falls back runs; when all devices run one dtype, that is the top-level effective dtype.

On the supported AVX2 CPU, MI50 and Radeon VII paths, `auto` selects F16. The Qwen architectures declare BF16, but these backends prefer their supported F16 policy because they do not implement BF16 natively. Explicit `f32` keeps original F32 matrix inputs. Explicit `bf16` rounds inputs to BF16 and widens for F32 arithmetic on the CPU and on Vulkan devices that preserve F32 denormals, signed zeros, infinities and NaNs; on CUDA it runs BF16 weights' prompts on BF16 tensor cores and every other product in F32 ([CUDA](CUDA.md#bf16-prompt-tile)); otherwise it reports F32 fallback. F16 uses qualifying block-int16 kernels or documented wider F32 products, not a conversion of the whole model to half precision. NVFP4 Vulkan tiles may round inputs to F16 on capable devices and accumulate in F32; otherwise they use F32 inputs. Weights remain exact, and norms, softmax, rope, recurrent state, residuals and routers retain their F32 operations. Dtype is independent of the KV cache storage flags and weight storage. F16/BF16 weight matrices widen exactly into the CPU and Vulkan float product paths. Weights keep their compact storage through loading. Qualification and landing status are recorded in STATUS.

Explicit `int8` rounds the inputs of every quantized matrix product, the output head included, to 8-bit integers per block of 32, prompts and generated tokens alike, for speed below the default precision; `auto` never chooses it. Products without an 8-bit build, F32 weights and MXFP4, take their F16 form. It runs on a Vulkan device that prefers the integer dot product, the MI50 under Mesa; elsewhere, on the CPU and the Radeon VII, the device runs `f16` and the record warns, naming it. Its budget is in `docs/PRECISION.md`.

What `int8` gives up for its speed, as measured on an MI50 (`docs/STATUS.md`): rankings near a tie can turn, and routed models choose other experts more often.
Two cells of the real-model HF gate that `f16` passes fail under it: Qwen3-0.6B Q4_0 keeps 3 of HF's top five tokens for "The capital of France is" where the gate asks for 4, and Qwen3.5-0.8B Q8_0 keeps 4 of 5 on one chat prompt where it asks for 5; every perplexity cell of those files passes.
A routed model picks another set of experts than F32 inputs give in 9 to 17 percent of its token-layer routings, against 1 to 1.5 percent under `f16` (Qwen3-30B-A3B Q8_0 and Qwen3.6-35B-A3B Q4_K_M), and its top token then differs from `f16`'s at 6 to 8 of 512 positions.
After 16384 tokens of context Qwen3.5-9B Q4_K_M chose another token than the HF reference at 4 or 5 of 512 positions of raw text and at 1 of a chat, where `f16` chose HF's token at every one.

| `--dtype` | quantized-weight products, the output head included, at every row count | F32-weight products | routers | attention and KV cache |
|---|---|---|---|---|
| `auto` | the preferred common dtype: `f16` on the MI50, the Radeon VII and an AVX2 CPU | as that dtype | F32 | outside `--dtype` |
| `f32` | F32 inputs | F32 | F32 | outside `--dtype` |
| `f16` | F16 or wider: blocks of 32 scaled to 16-bit integers, or F32 | F32 | F32 | outside `--dtype` |
| `bf16` | inputs rounded to BF16, widened to F32 | rounded to BF16 | F32 | outside `--dtype` |
| `int8` | blocks of 32 scaled to 8-bit integers; MXFP4 on Vulkan, which has no 8-bit build of it, as `f16` | as `f16` | F32 | outside `--dtype` |

`logits`, `perplexity` and model `bench` write one `matrix-paths:` JSON record after computation when stderr is redirected or `--verbose` is set. This record contains the effective `dtype` and a `devices` list of the matrix paths actually dispatched. The correctness tools use it to select their precision bound; the startup capability description is not execution evidence. Numerical stdout is unchanged.

## Rope scaling

A file that declares YaRN (`rope.scaling.type` `yarn` with its factor and `rope.scaling.original_context_length` under the architecture's prefix) runs it as declared, at the context the file gives; a Hugging Face directory's `rope_scaling` of type `yarn` is read into the same keys, and its `attention_factor`, `mscale` and `mscale_all_dim` are refused by name.
`--yarn F` makes the rope YaRN at factor F (a number above 1) on any model llmx runs, replacing a declared factor, and the model context becomes floor(F x L0), L0 being `--yarn-original-ctx N` (a token count, `32k` = 32768), else the file's declared original length, else the file's context; `--yarn-original-ctx` is refused without `--yarn`, and past the file's context.
`--ctx-size` keeps its rule, at most the model context, and never changes the rope. `--yarn` applies to every model a command loads, a draft model beside it and a DFlash or DSpine sidecar's drafter included. A model with no rope, Inkling-2, refuses both flags.
YaRN changes only the rope tables: each pair's frequency is blended between the plain and the interpolated one along HF's ramp (`beta_fast` 32 and `beta_slow` 1, or the file's `rope.scaling.yarn_beta_fast` and `yarn_beta_slow`), and the tables are scaled by HF's attention factor 0.1 ln(F) + 1; no kernel changes, and the vision encoder's rope is not scaled.
DeepSeek-V4.1 declares YaRN on its compressed layers only and scales no table by an attention factor, as its reference does; `--yarn` replaces those layers' factor and original length, and its window layers keep the unscaled rope.
YaRN applies at every position, as in HF, so it changes outputs at short context too.
A load where YaRN is on prints one `rope:` line to stderr beside `dtype:`, with the factor, the original length, the context, the attention factor and what the file declares, and a warning where YaRN is forced on a model that does not declare it, whose quality is measured, not assumed.
`/v1/health` gives the same as `rope` (`docs/SERVER.md`), and a server's disk tier keys its entries on a scaled rope, so a history saved under one rope is never read under another.
Example: Qwen3 files give a context of 40960, and the vendor documents YaRN at factor 4 over 32768, which `--yarn 4 --yarn-original-ctx 32k` gives, a context of 131072.
HF reads such a config with `max_position_embeddings` 131072; transformers versions that recompute the factor as `max_position_embeddings / original_max_position_embeddings` read the vendor's 40960 as factor 1.25.
A file's `rope.scaling.attn_factor`, `yarn_ext_factor`, `yarn_attn_factor` and `yarn_log_multiplier`, whose meaning differs between writers, are refused by name.

## Global conventions

- A model file is a GGUF v3 container (see `docs/src/format-gguf.md`).
  `generate`, `chat`, `logits`, `perplexity`, `bench --model`, `serve`, `info`, `tokenize` and `detokenize` also take a Hugging Face model directory (`config.json`, `*.safetensors` with or without `model.safetensors.index.json`, `tokenizer.json`, `tokenizer_config.json`), read as the GGUF file the converter writes from it would be; today dense Qwen3 and dense Qwen 3.5 and 3.6 (`Qwen3_5ForConditionalGeneration`, its text model only, the vision tower left unread) in F32, F16 or BF16 (`docs/src/inference-directory.md`).
  `quantize` and `dequantize`, a `--drafter` file and an `--mmproj` file stay GGUF only.
- Every command that reads a model's tokenizer refuses a file that names a `tokenizer.ggml.model` other than `gpt2` or a `tokenizer.ggml.pre` other than `qwen2`, `qwen35`, `joyai-llm`, `minimax-m2` or `inkling2`, the byte-level BPE with Qwen2, Qwen3.5, DeepSeek-V4.1, MiniMax-M3.1 and o200k (Inkling-2) pretokenization that llmx implements.
  A key the file omits is not checked.
- Text arguments containing spaces must be quoted so they arrive as one argv
  element (`"The capital of France is"`).
- Token ids in `detokenize` and in a `logits --then-ids` file are separated by commas or any whitespace.
  Any other character, or an id outside the vocabulary, is refused.
- `--threads` omitted or zero takes the CPU backend's automatic count, including in `bench` and `serve`: the CPUs the process may use, from its hardware threads, its affinity and its CPU quota ([Threads](#threads-generation-vs-prefill)).
  Specify a positive count for matched performance comparisons.

## `llmx pull`

```text
llmx pull <owner/repo>:<quant> [flags...]
llmx pull <owner/repo> [flags...]
```

Download a GGUF model from Hugging Face and print its absolute local path on
stdout. Status goes to stderr. For example:

```powershell
$model = .\llmx.exe pull Qwen/Qwen3-0.6B-GGUF:Q8_0 --parallel 4
.\llmx.exe chat "$model" --threads 6 --temp 0 -n 256
```

The command requires curl 8.4 or newer for HTTPS. There is no Python runtime or
linked TLS library. `HF_TOKEN` supplies a credential for private/gated models;
access must already be granted by the repository owner. Tokens are passed to
curl through stdin and omitted from its arguments, environment and diagnostics.
HTTPS redirects retain certificate checks and strip authorization on a change
of origin. Normal curl proxy and CA environment settings remain supported.

| Flag | Meaning |
|---|---|
Without a quant, `pull` fetches a safetensors model directory and prints the snapshot directory, which the model commands take as a Hugging Face model directory (Global conventions, above).
It chooses from the repository's file list alone, at its root: `config.json`, `tokenizer.json` and `tokenizer_config.json`, `chat_template.jinja` where present, and `model.safetensors` alone or `model.safetensors.index.json` with every `model-NNNNN-of-NNNNN.safetensors` shard.
A repository without `config.json`, `tokenizer.json` or `tokenizer_config.json`, with its weights only in `.bin` files, with an incomplete shard set or with another `.safetensors` file at its root is refused, naming the file; whether the index names exactly each shard's tensors is checked as the directory loads.
`--file` chooses among a quant's GGUF files, so it is refused without one.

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

The cache layout is
`<cache>/models--<owner>--<repo>/snapshots/<commit-sha>/<repository-file>`.
Every pull refreshes revision metadata. Cache hits are verified against the
published size and SHA256 for LFS files, or Git blob SHA1 for ordinary files.
Existing verified bytes are reused. Corrupt entries are replaced only after a
complete verified replacement is available. There is no offline mode.

Up to five attempts retry transient network/HTTP failures, including HTTP 429,
with bounded backoff and numeric Retry-After delays up to 60 seconds. Longer
server waits fail with an instruction to retry later, rather than retry early.
A retried chunk continues from the bytes it already holds.

An interrupted pull resumes.
The pieces of a file of 8 MiB or more, each a file named by the offset it starts at, are kept in `<cache>/.partial/<sha256>` when a pull fails, is stopped with Ctrl+C or is killed.
Running the same pull again, with any `--parallel`, prints `Resuming <file>: <size> of <size> present, N streams` and downloads only the missing bytes.
The joined file is checked against the published SHA256 before it is published; if it fails, the folder is removed and the error says to run the pull again, which then starts that file afresh.
The folder is removed when its file is published.
Two pulls of the same file at once share that folder; do not run them.

While a file downloads, the terminal updates one line about once a second.
It shows the percentage and, as space allows, the bytes received, total size,
speed over the last five seconds, estimated time left and active streams.
Resumed bytes count toward completion. Only newly received bytes contribute to speed.
Redirecting stderr writes a plain record every 10 seconds, including the file
name, stream counts and any resumed bytes.
A finished file prints `Downloaded <file>: <size> in m:ss, <rate> average`, the average counting only the bytes fetched by this run, and the bytes resumed where there were any.
Progress goes to standard error. Standard output holds only the downloaded path.

The pieces are joined and hashed in bounded memory before atomic per-file publication, each piece removed once joined, so disk use stays near the file's size plus one piece.
Temporary metadata and small files are removed on ordinary failure.
A killed pull may leave its `.pull-*` directory in the cache; the next pull removes every such directory whose run has ended.
An llmx older than this one keeps no lock in its `.pull-*` directory, so a pull that starts while an older llmx is still pulling into the same cache can remove that run's directory under it, failing the older run; do not mix versions on one cache at once.
A stream stopped at a split ends when curl notices it; on a server that has stalled that can take up to 60 seconds, curl's own limit for a stalled transfer.
Completed shards remain reusable if a later shard fails.

All GGUF commands accept the first `-00001-of-0000N.gguf` shard and discover
the siblings beside it. Loading validates all shard metadata and tensor extents,
then reads the weights as `--load-mode` says (below). In `mapped` mode every shard is mapped;
`auto` also maps the files when a host backend reads weights in place, so
host weights can exceed available RAM; with `direct` those weights are copied into
memory of the process's own, and a model whose CPU weights are more than the
host has available is refused. A shard whose size changed in between is
refused in every mode.
A loaded model's mapped files must not change while it runs: a file truncated
or rewritten under the mapping is not detected and can end the process. The first shard may contain metadata
only. Successful download does not establish that llmx implements the model's
architecture, tokenizer or tensor types; current runtime coverage still applies.

## `llmx quantize`

```text
llmx quantize <model.json> <model.bin> <out.gguf> [q8_0|q4_0]
```

Convert a raw float32 model into a quantized GGUF file.

- `model.json` is UTF-8 JSON; escaped Unicode tensor names are decoded to UTF-8.
  Invalid JSON syntax/Unicode is rejected. See `docs/src/core-json.md` for
  parser limits. The conversion command validates tensor dimensions separately.
- `model.json` describes the tensor names and shapes; `model.bin` holds each
  tensor's float32 data concatenated in the same order (row-major, with the
  fastest-varying dimension first).
- The optional last argument selects the output quant type: `q8_0` (default) or
  `q4_0`.
- Every tensor's fastest-varying dimension must be divisible by 32 (the block
  size for both Q8_0 and Q4_0), so each quantized row contains whole blocks.
- A tensor has one to four dimensions. Each parsed dimension must be a positive
  integer at most `2^53-1`, within the JSON parser's consecutive integer range.
  Products, total byte sizes and allocation limits are checked; `model.bin`
  must contain exactly the described float32 data. Invalid shapes or payload
  lengths fail before creating or replacing the output. An empty tensor list
  is supported with an empty binary input.
- The output is a GGUF v3 file with all tensors quantized to the chosen type. Writes and close must succeed before it replaces the destination; failures name the path and preserve an existing destination during preparation. Output paths must be absent or regular files, not symbolic links or devices. Replacement needs space beside an existing file and write access to its parent directory.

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
An interrupted process can leave one behind; remove that directory only after
confirming its conversion has stopped. These writes do not guarantee durability
across power loss.

## `llmx dequantize`

```text
llmx dequantize <in.gguf> <out.json> <out.bin>
```

Read a GGUF containing F32 or types with an implemented decoder and write the tensors as
raw float32. Produces tensor descriptions in `out.json` plus the concatenated
float32 data in `out.bin`. JSON output escapes path and tensor-name quotes,
backslashes and control characters, preserving UTF-8 tensor names. Reusing this
output with `quantize` requires the shape rules above: GGUF can also hold scalar,
zero-sized or F32 tensors whose rows do not contain whole quantization blocks.
The registry decoder types, in family order, are F32, F16, BF16; Q1_0, Q2_0, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0; Q2_K, Q3_K, Q4_K, Q5_K, Q6_K; IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ2_S, IQ3_S, IQ4_NL, IQ4_XS; TQ1_0, TQ2_0; MXFP4; and NVFP4. `quantize` writes only Q4_0 and Q8_0; the other formats have no quantize writer. The support matrix is in the [README](../README.md#quantization-types). Q1_0 read support is implemented; its qualification is recorded in [Q1](Q1.md) and [STATUS](STATUS.md). Q2_0 read support is qualified on CPU and Vulkan; STATUS records its checks and performance tradeoffs.
F16 and BF16 are widened exactly; `quantize` does not write either format.
IQ3_XXS has a read-only decoder and CPU/Vulkan inference support. Model and performance qualification are recorded in [STATUS](STATUS.md).
IQ2_S has read-only CPU/Vulkan inference support. Its released-model qualification and measured prefill/decode tradeoff are recorded in [STATUS](STATUS.md); there is no IQ2_S quantize writer.
IQ3_S has read-only CPU/Vulkan inference support; the recorded scope and evidence are in [STATUS](STATUS.md).
IQ4_XS has read-only CPU and Vulkan support through the shared IQ4 decoder and product families. Local format, operator, tiny/released-file HF, selected split and 16K checks are complete; the narrowly approved split-MoE F32 fixture exception and evidence are recorded in STATUS and PRECISION.

IQ4_NL is read-only on the CPU and supported Vulkan profiles. The published implementation uses block-int16 signed-lookup rows on lookup-dot profiles and tiles where the device prefers integer tiles, with wider F32 otherwise and the existing rounded-input tile under BF16; Radeon VII keeps F32 prompt tiles after its measured integer-tile regression. The 0.6B file-exact checks include CPU, MI50 and Radeon coverage. Remaining speed work, original-weight quality approval and exclusion of IQ4_NL real files from the hosted HF download gate are recorded in STATUS.
A known storage layout without a decoder is refused
by tensor name before mapping the payload or allocating decoded buffers;
existing output files remain unchanged.

Both raw outputs are prepared and closed successfully before either is published.
Their paths must name different files, each absent or regular. Publication replaces
JSON then binary; if the second rename fails, the error names its path and the
first complete replacement may remain. The pair is not a transaction and is not
guaranteed durable across power loss.

## `llmx info`

```text
llmx info <in.gguf>
```

Inspect a GGUF file without running inference. Prints:

- file path, tensor count, metadata entry count
- every metadata key/value (typed dump); for a directory, the keys it is read into

- the tensor list: type, name, shape, element count, and on-disk byte size

The reader validates field lengths, tensor sizes, alignment, file extents
and unique tensor names from the file's headers alone: `info`, `tokenize` and
`detokenize` never read or map the tensor data, and do not hold the file
while they run. These commands accept all 35 known storage layouts, including
types without inference kernels; unknown and removed type IDs are refused.
Successful `info` output does not establish decoder or backend support, valid
model configuration, required tensor shapes/names or metadata string encoding.

## `llmx tokenize`

```text
llmx tokenize <in.gguf> "<text>"
```

Encode `text` with the model's tokenizer and print the resulting token ids as a
comma-separated list on one line.

## `llmx detokenize`

```text
llmx detokenize <in.gguf> <id1,id2,...>
```

Decode a comma- or whitespace-separated list of token ids back into text and print it.

## `llmx logits`

```text
llmx logits <in.gguf> ("<text>" | --file <path> | -f <path>) [flags...]
```

`--dtype` selects activation precision (Precision, above). `--yarn` and `--yarn-original-ctx` scale the rope (Rope scaling, above).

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

Shared execution options for `logits` are `--threads`, `--ubatch`, `--kv-tokens`, `--device`, `--layer-shares`, `--tensor-width`, `--n-cpu-moe`, `--cpu-moe`, `--moe-stream-from`, `--expert-cache`, `--expert-profile`, `--cache-type-k`, `--cache-type-v`, `--load-mode`, `--lookup-storage`, `--kernels`, `--numerics`, `--dtype`, `--yarn` and `--yarn-original-ctx`; their meanings and defaults are in the shared execution sections above.

This exists for the correctness gate. Comparing llmx against a reference
through sampled text hides everything except argmax flips, so
`tests/baseline.py` uses this to compare the ranking directly against a
full-precision reference (`docs/ROADMAP.md` #8).

F32 models support direct numerical comparison under the HF fixture bounds.
Quantized models add weight error, so comparisons need quantization-specific
bounds on values and NLL as well as rankings. Close rankings can change;
matching the top token alone does not establish numerical correctness.

## `llmx perplexity`

```text
llmx perplexity <in.gguf> ("<text>" | --file <path> | -f <path>) [flags...]
```

`--dtype` selects activation precision (Precision, above). `--yarn` and `--yarn-original-ctx` scale the rope (Rope scaling, above).

Compute the loss-based perplexity of `text` under the model.

To read text from disk instead, use `llmx perplexity <in.gguf> --file <path>`
(`-f` is an alias). Put the input immediately after the model and any remaining
flags after the input. Choose one source: inline text or one file.

```
llmx perplexity model.gguf --file "corpus.txt" --ctx-size 512 --chunks 4 --threads 6
```

- Files must contain UTF-8 text without a BOM. Bytes, including CRLF/LF line
  endings, are preserved; no trimming or newline conversion is performed.
- Tokenize the entire input once, without adding BOS/EOS, then split into
  disjoint windows. Each window resets the model's history (its KV cache, and a
  qwen35 model's recurrent state) and RoPE positions.
- Score every token after the first in each window. Include a partial last
  window if it has at least two tokens; a final singleton has no target.
- Aggregate the sum of negative log probabilities divided by the total number
  of scored targets, then exponentiate. Do not average window perplexities.
- The default window is the model's context length; all windows are evaluated
  unless `--chunks` limits them. Input shorter than one window keeps its
  previous continuous-sequence score. The whole text and token list stay in RAM.
- Requires at least 2 tokens.
- Prints input `tokens`, `used tokens` in evaluated windows (including each
  window's first token), `scored tokens`, `chunks`, `context size`, `mean NLL`
  and `perplexity`. Unused suffixes and singleton tails appear in input tokens
  but not used/scored tokens.
- The summary prints `mean NLL` to nine decimals.
- With `--verbose`, a line for each window comes first, in order: `chunk K: scored N, mean NLL X`, its scored targets and their mean NLL to nine decimals, so two builds can be compared window by window.

Flags:

| Flag            | Meaning                                        |
|-----------------|------------------------------------------------|
| `-f`, `--file <path>` | read the input text from a UTF-8 file instead of an argument |
| `-c`, `--ctx-size N` | tokens per window, from 2 through the model's context length |
| `--chunks N` | maximum windows to evaluate (positive integer; default all) |
| `--per-token` | score one token at a time, the decode path, instead of in batched passes |
| `--verbose` | show scoring phase and actual worker count on stderr, and each window's scored tokens and mean NLL on stdout |
| `--dtype T` | activation precision: `auto`, `f16`, `bf16`, `f32` or `int8` (Precision, above; default `auto`) |
| `--yarn F` | rope scaled by YaRN at factor F (Rope scaling, above) |
| `--yarn-original-ctx N` | the trained length `--yarn` scales from (Rope scaling, above) |
| `--threads N`   | worker thread count (0 = auto)                 |
| `-tb`, `--threads-batch N` | threads for batched passes (omitted or 0: `--threads`); refused with `--per-token`, which scores on `--threads` |
| `--ubatch N`    | tokens per batched pass (default: the widest the devices read faster where memory allows, else 512, with `--expert-cache` 2048, 1024 or 512, the widest that fits; Physical batch, below) |
| `--kv-tokens N` | KV cache tokens, in whole blocks, backed at load (default the model context; fitted as `llmx serve`, below, gives) |
| `-ctk`, `--cache-type-k T` / `-ctv`, `--cache-type-v T` | KV cache storage per side, `f16` (default) or `f32`, or `native` where the model declares a format (its default there) |
| `--device D`    | backend: `cpu`, or `vulkan:N`, `rocm:N` or `cuda:N` in a build with it |
| `--layer-shares A,B` | with several devices, their proportions of the layers |
| `--tensor-width N` | devices each layer is split across, the listed devices forming groups of `N` (default 1, below) |
| `--n-cpu-moe N`, `--cpu-moe` | experts of the first `N` routed layers, or of all, on the CPU beside a device |
| `--moe-stream-from N` | run those experts on the device for a prompt of at least `N` tokens, two at the least (default 0, never) |
| `--expert-cache SIZE` | the most device bytes for slots of those experts on Vulkan, ROCm or CUDA devices, spread evenly over the cached layers: each layer keeps slots on its device, as many as the room its device has left after the split gives, at most this cap; a step pulls its missing experts into the slots from the stacks' files or host memory and runs its experts on the device, in rounds where it picks more than the slots hold (default 0, none; not over tensor groups); without `--ubatch` a prompt pass takes 2048 tokens where they fit, else 1024 or 512; refused with `--moe-stream-from`, since the cache already runs a prompt's experts on the device, with the CPU as a device, for expert stacks with a scale companion, and for a layer of more than 65535 experts |
| `--expert-profile PATH` | the routing profile (`llmx route-profile`) whose most picked experts of those layers fill their devices' slots from the load (Expert homes, below); default the model's own `.routes` file beside it, if any |
| `--load-mode M` | how the weights are read: `auto` (default), `mapped` or `direct` (below) |
| `--lookup-storage S` | bounded lookup tables: `auto`, `device`, `file` or `host`; independent of `--load-mode` |
| `--kernels K` | `default` or `generic`: by default each device runs its kernel set where it has one (on gfx906 a Q4_K prompt tile, and at int8 Q4_K matrices repacked in place) and the generic kernels elsewhere; `generic` runs the generic kernels and the file's weight layouts on every device, the reference. Both give the same bits; a fallback other than a shape the set leaves to the generic kernels is reported once on stderr (`docs/src/backends-rocm.md`) |
| `--numerics WHICH` | `exact` or `relaxed` (default: `exact`): `exact` keeps the reference sum order bit for bit on every model; `relaxed` enables reordered prompt tiles, each with its own frozen HF budget (such as the BF16 wide stand-in tile on ROCm and CUDA below sm_80), Inkling attention lanes in another F32 sum order, which have no frozen budget, and on an R9700 under Vulkan the routed Q4_K experts' and every Q6_K matrix's f16 prompts on the matrix unit, which round their inputs to binary16 (`docs/PRECISION.md`, section 9b); the disk cache keeps the entries of the two modes apart on a device that has both |

By default a window goes through the model in batched passes of up to `--ubatch` tokens, the way a prompt does, with logits taken for every position; the output head then runs once per pass over all of its rows. `--per-token` scores the same targets one token at a time instead, which is the path generation takes after the prompt. On a device the two paths use different kernels, so a score from each checks different code; they agree to within the rounding of their reductions. This all-target window policy differs from
scoring modes elsewhere that exclude a warmup half-window; compare scores only with
identical input bytes, token IDs, window boundaries and target selection.

## `llmx route-profile`

```
llmx route-profile <model.gguf> --file <path> [--out PATH] [--ctx-size N] [options]
```

Counts how often each expert of each routed layer is picked over a text and writes the counts as the model's routing profile, `<model>.routes` beside it or the file `--out` names.
The text is read in windows of `--ctx-size` tokens (default 4096, at most the model's context), each from an empty history, through the batched passes a prompt takes, on the devices the shared execution options name.
The file holds one line of JSON (the version, the SHA-256 of the model's router tensors, the routed layers, the experts a layer, the picks a token, the tokens counted and the text's SHA-256) and then each routed layer's counts as little-endian u32; it holds no text and no token ids.
`--verbose` shows the worker count and a split's plan.
A load reads it for Expert homes, below, and [MOE-OFFLOAD](MOE-OFFLOAD.md) describes the format and its checks.
Shared execution options for `route-profile` are `--threads-batch`, `--threads`, `--ubatch`, `--kv-tokens`, `--device`, `--layer-shares`, `--tensor-width`, `--n-cpu-moe`, `--cpu-moe`, `--moe-stream-from`, `--expert-cache`, `--expert-profile`, `--cache-type-k`, `--cache-type-v`, `--load-mode`, `--lookup-storage`, `--kernels`, `--numerics`, `--dtype`, `--yarn` and `--yarn-original-ctx`; their meanings and defaults are in the shared execution sections of `llmx perplexity`, above, and below.

## Threads: generation vs prefill

With `--threads` omitted or 0 the count is automatic, the fewest of:

- the hardware threads;
- the CPUs the process's affinity allows: `sched_getaffinity` on Linux; on Windows the process affinity mask when the process's threads lie in one processor group, and every processor of their groups when they span several;
- the CPUs its CPU quota allows, rounded up: on Linux its cgroup CPU quota, `cpu.max` on cgroup v2 and `cpu.cfs_quota_us` over `cpu.cfs_period_us` on v1, in the process's own cgroup and each above it that its cgroup mount shows; on Windows the CPU rate hard cap of its job object, which a process-isolated container's `--cpus` sets.

It is at least 1 and at most 64, and a quota or affinity that cannot be read changes nothing.
So a container limited to 6 CPUs on a 16-thread host starts 6 workers rather than 16 workers sharing 6 CPUs of quota, and one limited to 1.5 CPUs starts 2.

For `generate` and `chat`, `--threads` is the CPU worker count for **decode** and
`--threads-batch` / `-tb` is the count for **prefill**, defaulting to
`--threads`. `-tb` is the short form of `--threads-batch`; `--threads` has none.

Prefill and decode can favor different counts.
Measure the chosen model and hardware; the matched thread-scaling tables in ASSETS record the tested cases.
An omitted or zero `-tb` uses the resolved decode count.
After every prefill, the runtime restores that count, including automatic selection and follow-up chat turns.
`--verbose` reports each phase's actual count on stderr.
`bench` without `--model` prints its resolved count on stdout.
Perplexity uses the batch count for batched scoring and the decode count with `--per-token`, which refuses `-tb`; its `--verbose` output reports the selected phase and actual count on stderr.
Changing counts recreates the CPU pool.

On supported Windows topology, six-worker prefill automatically places workers
on separate physical cores and checks restoration of their original affinity
before decode. Other configurations use the normal scheduler. See the
[placement policy and limits](src/backends-cpu-placement.md).

On a GPU backend these flags retain their CPU-worker meaning; they
do not select GPU workgroup sizes or launch dimensions. `--ubatch` controls
prompt tokens per forward pass across backends.

## Device selection (`--device`)

`--device cpu` is the default. `--device vulkan:N` runs the model on Vulkan
device `N`, counted as the loader lists them, in a build configured with
`-DLLMX_HAS_BACKEND_VULKAN=ON` (`docs/VULKAN.md`); a build without it says
so rather than falling back. `--device rocm:N` runs it on HIP device `N`, as
the ROCm runtime numbers them, in a Linux build configured with
`-DLLMX_HAS_BACKEND_ROCM=ON` (`docs/ROCM.md`); a build without it, or a
machine without the ROCm runtime or the device, says so the same way.
`--device cuda:N` runs it on CUDA device `N`, the driver's ordinal, in a Linux
build configured with `-DLLMX_HAS_BACKEND_CUDA=ON` (`docs/CUDA.md`), which is in
development: the suite's synthetic dense qwen3 models ran on an RTX 3060 at `--dtype f32` within the HF bounds, and no released model, other dtype or qwen35 model has run on CUDA yet. The
ROCm backend reads F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q4_K, Q5_K, Q6_K, Q5_0, Q5_1, IQ4_NL, MXFP4, NVFP4, Q2_K, Q3_K, IQ4_XS, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S, IQ1_M, TQ1_0, TQ2_0, Q1_0 and Q2_0 weights, and every other weight type is refused as the model loads. `generate`, `chat`, `logits`, `perplexity`,
`serve` and `bench` take the flag. A model whose layers need an op the
device's backend lacks is refused as it loads, naming the op; every op the
`qwen3` and `qwen35` files need runs on a Vulkan device, and every op the
text architectures need runs on a ROCm device but `mixed_experts`, which a
routed layer whose gate and up differ in type needs and Vulkan lacks too; the
image encoder's ops run on both, so `--mmproj` takes either. On a device `--threads` and `--threads-batch` do
nothing and `--verbose` reports 0 threads, unless experts run on the CPU
beside it (below), and a positive count given there is noted once on stderr; `--ubatch` keeps its meaning.

## Several devices (`--device A,B,...`, `--layer-shares`)

A comma-separated `--device` list runs the model as a layer split over the
devices in the order listed: the first runs the embedding and the first
layers, the last runs the final layers and the head, and the residual
stream crosses once at each boundary per pass. Each device's layers are
fitted to the memory it reports free, counting its layers' weights, their
cache, KV for the whole `--ctx-size` budget (the model context by default, or what `bench --seqs` holds when that is more) or a linear-attention layer's recurrent state for each sequence decoding at once,
the embedding and head where they sit, one pass of activations and a
reserve for kernel scratch. Devices that hold weights in their own memory
share the layers as evenly as that allows; the CPU, which reads its weights
in place, from the mapped file or with `--load-mode direct` from its own
copy, takes only the layers the others cannot hold.
A model that does not fit is refused: the fit names the model's layer count, and with `--layer-shares` the error names the device, the layers it was given, the memory they need and the memory it has free.
`--verbose` prints what each device was given: its layers, its weight memory, its cache, and its activations and scratch.
The weight memory is the fit's estimate, not a measurement and not the file's bytes: each tensor as the device allocates it, rounded up to its allocation unit, so a small model's figure on a GPU can be well above its file; a tied embedding and head table counts on both the first and the last device of a layer split, which each hold a copy; and a device that reads its weights in place, such as the CPU, counts only what it copies.
A tensor group's line gives each figure per member.
The CPU reports what the process can still take of the host's memory: the host's available memory, or less where a container's cgroup or a job object's memory limit leaves less; the loader's "available memory" below is the same figure.

```powershell
.\llmx.exe generate Qwen3-32B-Q8_0.gguf "The capital of France is" --device vulkan:0,vulkan:1 --verbose
.\llmx.exe chat Qwen3-30B-A3B-Q4_K_M.gguf --device vulkan:0,cpu
```

`--layer-shares A,B,...` overrides the fit with each device's proportion of
the layers, one whole number per listed device: `1,1` halves the layers,
`3,1` gives the first device three quarters; the fit is still checked. A
device may be listed once. Expert offload (`--n-cpu-moe`, `--cpu-moe`)
works over a list too (Expert offload, below), and is refused where the
CPU is one of several listed devices. `bench` without `--model` measures the
first device listed.
`--profile` takes Vulkan, ROCm and CUDA devices, one or a list, and is refused where a listed device is the CPU.
Every command that takes `--device` takes a list.

### Tensor split (`--tensor-width N`)

`--tensor-width N` splits a layer's heads and hidden rows across a group of `N` devices. The output group also splits the vocabulary. `--layer-shares` takes one share per group. A group can own several runs of layers.
Vulkan groups consecutive devices in the listed order. ROCm and CUDA can time collective sums at startup and choose different group members. Read the placement lines that name each group's devices and layers to see which grouping ran (`docs/TENSOR-SPLIT.md`).
1, the default, is the layer split alone; a width that is the whole list is one group.
A group sums its devices' partial products twice a layer in a fixed order, so its output is the same run to run and however a request is batched, and across stage counts at one width, but not the same bits as one device or another width.
A group runs the dense `qwen3` models and the hybrid `qwen35` ones (Qwen 3.5, 3.6 and 3.8): of a linear-attention layer each device holds its share of the K heads and the V heads that read them, and keeps the recurrent state of those heads, so state checkpoints, drafting by lookup and the host and disk tiers work over a group as on one device.
`--drafter embedded` works over a group too: each device runs its share of the MTP block and of its output head, a draft row costing three more sums, the last of three numbers a device from which every device picks the same drafted token.
A DeepSeek-V4.1 DSpark sidecar given as `--drafter FILE` works over the head's group the same way: each device runs its share of the three stages and of the head for a block of drafts a sequence, a block costing two sums a stage and a pick a draft.
A DFly2 sidecar does not run on a group yet: `generate`, `chat` and `serve` refuse it at load, before any output, with `a tensor width of N does not run this model's drafter`.
A group runs the mixture-of-experts models too (`qwen3moe`, `qwen35moe`): every device holds the router whole and its share of every expert's hidden rows, and of the shared expert's, so each routes a token alike and computes its share of the token's experts.
Where an expert's hidden width over the group's width is not whole quant blocks of its down stack (256 values in a K-quant), each device holds the whole blocks that cover its even share, so every such file runs at widths 2 and 4 at the price of memory and of expert work: Qwen3-30B-A3B in a K-quant (768 an expert) holds two of an expert's three blocks on each device at width 2, 4/3 of the experts' bytes over the group, and Qwen3.6-35B-A3B in a K-quant at width 4 one of its two blocks on each, twice the bytes; the fit counts it.
Expert offload (`--n-cpu-moe`, `--cpu-moe`) is refused with a tensor width.
MiniMax-M3.1 is refused at any width above 1, as a model whose roles split none.
Refused before a model file is read: a list that is not whole groups, a width above 16, a share count other than the groups and a group of devices of different kinds; refused once the model is read: a width that does not divide its heads, KV heads (or is not a multiple of them), or K or V heads, one above its vocabulary rows (a width that does not divide them splits them unevenly), and a dense block's column split off whole quant blocks. A group whose devices share no memory or semaphores on the platform is refused there too, once the file's headers are read.
A device is listed once, so the command line forms groups of Vulkan devices, whose sum crosses the cards through dma-buf and sync files on Linux and through host memory both cards import and D3D12 fences on Windows ([TENSOR-SPLIT](TENSOR-SPLIT.md), section 4.3), or of ROCm devices, whose sum each member's kernel pushes into its peers' memory; a backend without a sum across its devices on this build or platform is refused naming it.
A group may span PCI root complexes. Commands that print placement (`serve`, `bench --model` and commands with `--verbose`) first report the listed groups and their PCI roots. On Vulkan they also suggest an order if regrouping can put each group under one root. A group whose devices cannot share the required resources is refused.
Measured figures for groups of MI50s, against the layer split and by user count and precision, are in docs/STATUS.md (Tensor groups serving, and Llmx against the reference in the same topology, which names each shape and the precision), which also lists the cells still open against the speed gate.
Groups of CPU backends, which hold the split's arithmetic to its rules on one host, are formed by the test tools rather than the command line (`llmx-split-check` with a tensor width, docs/TENSOR-SPLIT.md, step 2).

One request at a time leaves each device idle while the others run their
layers, and a card left at its automatic clock level drops its clock in
those gaps: Qwen3-8B Q8_0 split over two MI50s decodes at 39 tokens per
second at the automatic level and at 66, level with one card's 67, with
both cards held high. llmx does not change a machine's power settings;
hold the clocks up with the system's own tool where a split serves one
stream, on Linux with AMD cards `rocm-smi -d 2 3 --setperflevel high` for
the cards in the split, and `--setperflevel auto` to return them.

## Expert offload (`--n-cpu-moe N`, `--cpu-moe`)

With expert offload, a mixture-of-experts model (`qwen3moe`, such as Qwen3-30B-A3B) larger than
the device's memory keeps its experts in host memory:
`--n-cpu-moe N` runs the routed feed-forward block of the first `N` routed
layers on the CPU, `--cpu-moe` that of every routed layer. Attention, dense
feed-forward blocks, the embedding table and the output head stay on the
`--device`, and the residual stream crosses to the CPU and back once per
offloaded layer. `--threads` then sets the CPU's workers. With `--verbose` the placement's lines end with `experts: the feed-forward blocks of N routed layers on the CPU`, and with `--moe-stream-from` the least prompt length streamed to the device. With
`--device cpu` alone, where the experts already run, `--cpu-moe` and a nonzero `--n-cpu-moe` are refused, naming the flag (`--n-cpu-moe 0` asks for none and is taken), and a model without routed
layers refuses them on every device, the CPU included, naming the flag
given.
### Expert homes (`--expert-profile PATH`)

With a routing profile, the layers whose experts `--n-cpu-moe` or `--cpu-moe` keeps on the CPU run on their devices through expert slots, as under `--expert-cache`, and the slots hold the profile's most picked experts from the load, so the first token already finds them there.
Each device gives its room after the split to its own layers' most picked experts, a slot a layer at the least, up to every expert; `--expert-cache SIZE` caps the slots as it does without a profile.
A generated token's step of such a layer finds its picks' slots on the device and runs without the host planning it when they are all there, on a layer whose slots hold nearly all its picks; the `expert cache` lines at exit end with the steps found in slots and those given back ([MOE-OFFLOAD](MOE-OFFLOAD.md)).
A layer with a slot for every expert, with a profile or without, holds them all from the load and runs as a layer on its device does, at that layer's speed; `--verbose` counts such layers at exit as `expert cache: N layers whole in slots ran as layers on their device`.
An expert without a slot stays in host memory or the file and is pulled into a slot when a step picks it, so every expert is computed by the device's kernels and the result is the one of the experts all on the devices, bit for bit, whatever the profile.
This is a change from the same flags without a profile, which compute those layers' experts on the CPU: with one, `--n-cpu-moe 2` gives the tokens of `--n-cpu-moe 0`, not those it gave before, because the experts now run the device's kernels.
The profile is the file `--expert-profile` names, refused where it is not this model's (its version, its routers' SHA-256, its layers and experts, its counts), or else the model's own `.routes` file beside it, which is passed over with one line on stderr where it is not, the experts then staying whole layers on the CPU.
A device without an expert cache, such as a Vulkan one whose running shaders see no host write, has no slots for a profile: the named file is refused and the model's own passed over.
`--verbose` shows the homes as `expert homes: N experts of L of those layers in device slots from the load, P% of the routing profile's picks`.
A server without `--kv-tokens` leaves those experts their slots before its KV pool takes the rest (`llmx serve`, below); with it, the pool is the number given and the slots take what it leaves.
To choose the split yourself, pass the tokens your requests hold at once, as `serve MODEL --cpu-moe --expert-profile FILE --max-seqs 4 --kv-tokens 131072` for four requests of 32768.
A load whose slots hold less than half of the profile's picks prints a warning, and a smaller `--kv-tokens` leaves the slots more memory; `/v1/health` gives the hit counts under `experts`.
`--expert-profile` is refused without experts on the CPU, with `--moe-stream-from` and with a tensor width.

The experts the host holds and the expert cache's rings stay in host memory for the model's life, so a host without room for both is refused before any split is tried, naming the flag, as `--cpu-moe: the host holds X of the model's Y expert bytes and R bytes of expert-cache rings, but has Z bytes free; give the CPU fewer layers or add devices`.
Under `--expert-cache` with any load mode but `direct` the CPU reads its experts from the file, and they do not count against that room.
Over a `--device` list the same first `N` routed layers keep their experts on the CPU, whichever device runs their attention, and the fit gives each device its layers by what it holds without those experts, so the device with them takes more layers.
A prompt then runs through the devices one after another rather than in chunks that overlap, and a server keeps one pass in flight.
`generate`, `chat`, `logits`, `perplexity`,
`serve` and `bench --model` take them. For example, Qwen3-30B-A3B Q4_K_M
fits a 16 GB card with twelve layers' experts on the CPU:

```powershell
.\llmx.exe generate Qwen3-30B-A3B-Q4_K_M.gguf "The capital of France is" --device vulkan:0 --n-cpu-moe 12
```

A long prompt makes those layers the bottleneck: its tokens between them
use nearly every expert, and the work grows with the prompt. The CPU meets
a prompt's rows with each expert's weights unpacked once for all of them,
which is usually fast enough. `--moe-stream-from N` (default 0, never) runs such a layer on the device
instead for a prompt of at least `N` tokens, its experts copied there
once per pass of up to `--ubatch` tokens (Physical batch, below). A layer whose streamed weights include a
type or an op the device cannot execute stays on the CPU, and the load says so on stderr, as `streamed experts: the device lacks X, so these layers run their experts on the host: L, ...`; eligible layers still stream, and `--expert-cache` keeps such a layer home the same way.
A weight type unsupported by its assigned home backend is refused at load,
before weight adoption or model buffer allocation. A tensor no model role uses
is also refused if none of the selected backends supports its type.
The copy is a fixed cost per pass,
about 0.9 s for twelve Q8_0 layers over the MI50's link and 3 s for thirty
over the Radeon VII's, so it pays only for long prompts: on the MI50 with
twelve Q8_0 layers on the CPU, 512 tokens prefill at 411 tok/s streamed
against 311 on the CPU, while at 247 the CPU is ahead (268 against 223);
on the Radeon VII the two meet at about 512. `512` suits a machine that
mostly reads long documents.
The count is the whole prompt's length, a reused conversation prefix included, so every row a prompt computes takes the same path in every slice, alone or beside other requests, and whether or not a server had part of it cached.
A server forks a cached prefix only where it took the path the new prompt takes, so the reply equals `generate`'s.
A short follow-up in a long chat therefore streams too and pays the copy, and `serve` makes that copy inside the pass that carries every other request's next token, so it delays every request sharing that pass, not only the follow-up.
With `bench --depth` the depth counts toward the length as well.
Generated tokens never stream, and neither does a one-token prompt, so `1` streams the prompts `2` does.
The device holds one layer's experts for this (about 640 MB for Qwen3-30B-A3B Q8_0).
Without `--n-cpu-moe` or `--cpu-moe` there are no experts on the CPU to stream, so a nonzero `--moe-stream-from` is refused, as it is beside `--expert-cache`, whose slots already run a prompt's experts on the device.

## KV cache types (`--cache-type-k`, `--cache-type-v`)

Each side of the KV cache is stored as `f16`, the default, or `f32`,
chosen separately because keys feed every attention score while values
are averaged under the softmax, so values tolerate less precision first. An f16 side is
written with round-to-nearest and read back exactly as stored, so what
differs between the types is the stored precision, not the arithmetic.
The flags mean the same thing on every backend (`generate`, `chat`,
`logits`, `perplexity`, `serve` and `bench --model` all take them); a backend that
cannot store a type refuses it rather than substituting. `f16` halves the
cache, which is what a long context on a small card needs: Qwen3-8B at
a 16k context does not fit a 16 GB card with an f32 cache. It is the
default because it costs nothing the correctness gate can see (the
perplexity delta against the reference implementation is 0.001254 on
the 8B Q8_0 excerpt against f32's 0.001374, both well inside a 0.01
bound) and because a decode step reads the whole cache, so a 512-token
generation on Qwen3-0.6B runs 6 percent faster. Pass `f32` on both
sides to store the cache exactly.

`native` stores the cache in the format the model declares for it, and only a model that declares one takes it.
DeepSeek-V4.1 declares its window rows as FP8 with a power-of-two scale per 32 values (528 bytes a row) and its stored entries as FP4 with an E4M3 scale per 16 values beside MXFP4 index keys (356 bytes a pooled row), and there `native` is the default.
Every value read back is the bits the model's own rounding gives, so `native` and `f32` give identical outputs, and `f16` is refused on such a model; both sides take the same type there, since its layers keep no separate keys and values ([DEEPSEEK4](DEEPSEEK4.md), section 4.3).

## Reading the weights (`--load-mode`)

Every command that runs a model takes `--load-mode`, which says how the weights are read from the file; it means the same on every backend.

- `auto` (the default) fits and constructs the model before streaming the weights a device copies, so a placement that does not fit fails before those reads. Weight storage is reserved at construction; execution scratch and physical KV backing grow as needed. The loader reads copied weights in large reads, in file order, on up to eight reader threads while earlier uploads proceed.
  The reads go through the operating system's file cache, so a model loaded again is served from it while the host has room; when the weights a device copies are more than the host's available memory, and the file system takes direct reads, they go around the cache.
  They also go around it from ZFS records of 8 KiB or less when the load is larger than the most ZFS caches (`c_max` of its arcstats), since the way through the cache then costs more than the disk's read and no later load finds the files there; a smaller load goes through the cache, which the next one is read from. Every other file system is read as before.
  When a host backend reads weights in place, each file is mapped as a whole; the loader warms the tensors that host reads after the uploads, when the host has room for them.
  The progress starts once the model is built and reaches 100% after the last upload.
  On the CPU alone it uses mapped weights and warms their payload after construction.
- `mapped` maps each whole file, warms its tensor payload before placement when the host has room for it, and copies each weight a device takes out of the mapping.
- `direct` reads every weight around the file cache and maps nothing: those a device copies as `auto` streams them, and those the CPU reads into memory of its own laid out as the file, in the same pass.
  It is refused, before the model is built, where a file's file system does not take direct reads, with the reason: on Linux that needs 6.1 or later and a file system that reports the alignment, on Windows a volume that reports its sector sizes and takes an unbuffered read, and macOS and other systems have no direct reads. After the model is built, before a byte is read, it is refused when the weights the CPU reads are more than the host's available memory, or when the system will not commit the memory for them.
  On the CPU, a cold load from a file system whose mapped reads are slow, ZFS among them, is several times faster with `direct`: Qwen3-8B on six cores loads in about 6.4 s against about 22 s in `auto`. Warm, `auto`'s mapping is faster (about 2.3 s against 6.1), and `direct`'s copy is the process's own memory, which the host cannot reclaim or share with another process as it can a mapped file's pages.

All three give the same model, bit for bit. With `--verbose`, and always with `bench --model`, a line after the split's plan gives the mode and where the load's time went: building the model, and for a streamed load the files read through the cache and around it, the reads, the uploads, the bytes the devices copied straight out of the reads where they can read host memory in place, and the uploads' waits for a read; a second line gives the lookup tables read into host memory and how long that took beside the weights.

## Bounded lookup tables (`--lookup-storage`)

Every model command accepts `--lookup-storage auto|device|file|host` for the immutable lookup tables an architecture declares; a model without such tables refuses `device`, `file` and `host`, which would place nothing.
`device` keeps the whole table on the devices that run its layers; where it fits only with less KV room the KV budget is cut to fit, and where it does not fit at all the load is refused.
`file` reads each pass's rows from the model file on the table's own reader threads and uploads only those packed rows: buffered reads in `--load-mode auto` and `mapped`, and direct reads in `direct`. Lookup reads do not use a mapping or keep the whole table in host memory.
`auto` holds the table in host memory, as `host` does, where the host's free memory less `--host-cache-bytes` and a tenth kept free holds it; otherwise it keeps the table on the devices where it fits beside the fitted KV budget, and otherwise reads it from the file.
The tenth is for what the process and the system take while the model runs; without it a table that just fit could end the process for lack of memory.
With experts in device slots (`--expert-cache`, `--expert-profile`) a table on the devices takes slots from them, so `auto` reads it from its file instead where its rows are fewer bytes a generated token than the experts that would lose their slots, by the routing profile's picks or, without a profile, by the share of experts with a slot; the load line gives both counts.
Host memory comes first because a table there leaves the devices their memory for layers and KV, so the layer split stays as even as without the table and the KV budget whole; its rows cost a copy to the devices each pass, which on Qwen4-35B-A3B Q8_0 over two MI50s left decode level and read prompts about 0.6% slower than a copy on the devices.
Where every device's memory is the host's (the CPU, or a device that reads host memory in place), a table on the devices is already in host memory and read in place, so `auto` tries the devices first there, since holding it in host memory as `host` does would only add a copy each pass.
Each llmx process holds its own whole table, counted against the free memory at its load, so a second process loading the same model sees that much less and may keep its table on the devices or read it from the file.
Host memory for a whole table is counted against the memory the host can still take at load (inside a container, what its memory limit leaves), not against `--host-cache-bytes`, whose rule of at most half for hot rows applies only to a table read from its file; `auto` leaves the `--host-cache-bytes` given for evicted prefixes beside the table, and `host` does not read it at all.
`host` holds the whole table in ordinary host memory, read from the file once at load and counted against the host's free memory, and copies each pass's rows from it to the devices as `file` does from the file, so the devices keep their memory for weights and KV and no row is read from the file after the load. The memory is never registered with a device, so the kernel can move its pages without stopping the devices. A host without room for the table refuses the load, naming the storage.
On ZFS a table held in host memory loads several times faster from a dataset with `recordsize=1M` than from one with 4 KiB records, which only a table read row by row from its file (`file`) has a use for.
On a tensor group (`--tensor-width` above 1) a table kept on the devices is a whole copy on each member where that fits and is otherwise split by rows, each member holding a share, so `auto` keeps a table on the group that no single member holds; the load prints each table's storage (`lookup table NAME: file`, `host`, `device` or `device, rows split over the tensor group`), `generate --verbose` and `bench --model` print `lookup storage: layer L=STORAGE` from the model's topology, and `serve` reports the same `device`, `host` or `file` storage in `/v1/health` under `topology.lookups`.
Before `auto` reads a table from its file it tries the devices again at the default prompt chunk where the backends prefer a larger one, and the load line then gives the reason in parentheses, as it does for every table `auto` places: why host memory did or did not hold it, and for a table read from its file the KV budget the devices were short of.
File-backed lookup reads run asynchronously within each stage.
A table read from its file keeps its hot rows in host memory, a row found there copied from memory and never read from the file: its share of the one host budget (`--host-cache-bytes`, or half the free host memory without it), at most half of it, by the bytes a token each table reads, and at most the rows of 1.5M tokens (about 2.4 GiB for Qwen3.8-Flash-Next) and every row the table has; CLOCK replacement gives up unreferenced rows first. `0` keeps none. A table on the devices keeps none.

## Physical batch (`--ubatch`)

`--ubatch` is how many prompt tokens go through **one forward pass** of the
graph. It sets the matmul width and the size of the prefill scratch buffers,
and it only affects prompt processing; generation is one token at a time.

It is the physical batch, not a logical batch. llmx has no logical batch flag:
in the CLI there is one sequence and no queue, so the prompt is the batch.
`llmx serve` merges tokens from different sequences into one pass. Its
`--ubatch` budgets prompt and replay work beside the selected decode rows,
so a pass can hold up to `--ubatch` plus `--max-seqs` rows (`docs/SERVER.md`).

Without `--ubatch`, a command other than `serve` takes the widest chunk its devices read faster at which the whole request still fits, and 512 otherwise.
On MI50s under ROCm, one card or a tensor group, that is 8192 rows, then 4096, then 2048 (`docs/DEVICE-TUNING.md`, Prompt pass width on the MI50); a layer split and an R9700 keep their own chunk, and the CPU and other devices 512.
A larger chunk never costs KV tokens, checkpoints, marks, a drafter or a lookup table's place on the devices, and a prompt shorter than the chunk is read in one pass of its own length.
With `--expert-cache` the chunk follows the rule above, 2048, 1024 or 512 rows, so the cache keeps the slots it has without the wider pass.
`serve` keeps 512 unless `--ubatch` is given.

For a CLI prompt, scratch grows to the smaller of `--ubatch` and that prompt.
The server reserves its pass capacity at startup, including decode rows.

When serving, `--ubatch` is also how long a decoding request waits while a prompt is read: its row rides a pass, and its token comes when that pass has left the last stage.
On Qwen3-32B Q8_0 over four MI50s at `--dtype int8`, a pass of 512 prompt rows takes about 1.0 s on two stages of tensor groups of two and 1.6 s on a layer split of four, and one of 128 rows 0.27 and 0.42 s.
So a smaller value shortens the longest gap between a request's tokens and costs output, since smaller passes read a prompt slower (8 percent at 128 rows, 16 to 24 at 64).
Measured there: on tensor groups `--ubatch 128` cut the inter-token p99 at 32 and 64 users two to three times (946 to 335 ms at 32 users on 128-token prompts) for 1 to 4 percent of the output on short prompts and 8 to 11 on long ones, and raised it at 16 users (56 to 396 ms), where requests start decoding sooner and then ride more, shorter prompt passes; on a layer split it helped the closed loads the same way and, with long prompts arriving beside decoding users, made the p99 worse (94 to 546 ms) for a fifth of the output.
The default of 512 is the setting for output and for a layer split; 128 is the setting for the steadiest tokens on tensor groups at 32 users and more; 64 was worse than 128 on every count. `docs/STATUS.md` has the tables.

## Chat template file (`--chat-template-file`)

`--chat-template-file PATH` gives `generate --chat`, `logits --chat`, `chat` and `serve` a chat template in place of the one the model carries, for a GGUF file and a Hugging Face directory alike.
The file's text, which must be UTF-8 and not empty, replaces the model's `tokenizer.chat_template` as it loads, before the chat format is built, so every render, the server's routes and `/v1/tokenize` included, reads it as if the model carried it.
Where the model carries a template of its own, the command says so on stderr in one line, `chat template: PATH replaces the template the model carries`.
A template the renderer refuses stops the command as a stored one does, and `generate` and `logits` without `--chat`, which render no template, refuse the flag.
A draft model beside the model (`--drafter`) keeps its own.

## `llmx generate`

```text
llmx generate <in.gguf> ("<prompt>" | --file <path>) [flags...]
```

`--dtype` selects activation precision (Precision, above). `--yarn` and `--yarn-original-ctx` scale the rope (Rope scaling, above).

Prompt-process `prompt`, then autoregressively generate tokens until eos or
`--max-tokens`. Streams generated text as tokens arrive, reasoning included.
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
Stop matching retains the matching token in output, including any suffix
within that token, as before.

Generate and chat show model-loading percentages and processing/generating
phases on stderr when it is a terminal, or when `--verbose` is set. Loading
percentages exclude metadata and padding. In `mapped` mode they count payload
warming before placement; an oversized payload is not warmed and goes
straight from 0 to complete. In `auto` and `direct`, progress starts after
construction and counts streamed tensors and any host-weight warming.
The processing message reports the prompt token count before prefill begins,
not a token-by-token completion percentage.
Redirected stderr still carries the dtype report; progress is hidden unless
`--verbose` is set. Text continues to stream when stdout is redirected.

Prints `pp:` (prompt-processing) and `tg:` (text-generation) timing lines:
`N tok, <ms>, <tok/s>`.

| Flag                    | Meaning                                              | Default |
|-------------------------|------------------------------------------------------|---------|
| `-n`, `--max-tokens N`  | max tokens to generate                               | 64      |
| `-te`, `--temp F`       | sampling temperature (0 = argmax/greedy)             | 0.8     |
| `-tk`, `--top-k N`      | top-k truncation (0 = off; `--topk` remains accepted) | 40      |
| `-tp`, `--top-p F`      | top-p nucleus truncation (1.0 = off; `--topp` remains accepted) | 0.95 |
| `--penalty F`           | repetition penalty (>= 1)                            | 1.0     |
| `--presence-penalty F`  | subtracted from the score of every token already generated, -2 to 2 | 0 |
| `--frequency-penalty F` | subtracted from a generated token's score once for each time, -2 to 2 | 0 |
| `--min-p F`             | drop tokens less likely than F times the likeliest, 0 to 1 (0 = off) | 0       |
| `--dtype T`             | activation precision: `auto`, `f16`, `bf16`, `f32` or `int8` (Precision, above) | `auto` |
| `--yarn F`              | rope scaled by YaRN at factor F (Rope scaling, above) | none |
| `--yarn-original-ctx N` | the trained length `--yarn` scales from (Rope scaling, above) | the file's |
| `--threads N`           | worker thread count (0 = auto)                       | 0       |
| `--ubatch N`            | prefill physical batch                       | 512     |
| `--kv-tokens N`         | KV cache tokens, in whole blocks, backed at load, fitted as `llmx serve`, below, gives | model context |
| `-ctk`, `--cache-type-k T` | KV cache storage for keys: `f16`, `f32` or `native` | `f16`, `native` where declared |
| `-ctv`, `--cache-type-v T` | KV cache storage for values: `f16`, `f32` or `native` | `f16`, `native` where declared |
| `-tb`, `--threads-batch N` | threads for prefill                               | = `--threads` |
| `--device D`            | backend: `cpu`, or `vulkan:N`, `rocm:N` or `cuda:N` in a build with it | `cpu`   |
| `--layer-shares A,B`    | with several devices, their proportions of the layers | fitted to free memory |
| `--tensor-width N`      | devices each layer is split across, the listed devices forming groups of `N` | 1 |
| `--n-cpu-moe N`         | experts of the first `N` routed layers on the CPU    | 0       |
| `--cpu-moe`             | experts of every routed layer on the CPU             | off     |
| `--moe-stream-from N`   | prompt length, two at the least, from which those experts run on the device | 0 (never) |
| `--expert-cache SIZE`   | the most device bytes for slots of those experts, spread over the cached layers, each layer taking what its device has room for up to that; a step pulls missing experts into the slots and runs on the device; `--ubatch` then defaults to the widest of 2048, 1024 and 512 that fits; refused for expert stacks with a scale companion | 0 (none) |
| `--expert-profile PATH` | the routing profile whose most picked experts those layers' device slots hold from the load (Expert homes, above); default the model's own `.routes` file, if any |
| `--load-mode M`         | how the weights are read: `auto`, `mapped` or `direct` | auto    |
| `--lookup-storage S`    | bounded lookup table storage: `auto`, `device`, `file` or `host` | auto |
| `--kernels K`           | `default` or `generic`: `generic` runs the generic kernels on every device in place of its kernel set (the `perplexity` table) | default |
| `--numerics WHICH`          | `exact` or `relaxed`: `relaxed` enables reordered prompt tiles with their own frozen HF budget, Inkling attention lanes without one and, on an R9700 under Vulkan, routed Q4_K and all Q6_K prompts on the matrix unit (`docs/PRECISION.md`) | exact |
| `--seed N`              | RNG seed (0 retains the fixed default state)        | 0       |
| `--stop "<text>"`       | stop generating once decoded output contains this, at most 256 bytes; repeat for more texts, at most 16, the reply ending at the first met | (none)  |
| `--ignore-eos`          | never end at the model's end-of-text token           | off     |
| `--drafter D`           | draft tokens to verify in one pass: `off`, or sources tried in the order given, comma-separated: `lookup`, `embedded` or a drafter file beside the model, as `lookup,embedded` | `off`  |
| `--draft-max N`         | most drafts a draft holds, verified up to 63 a pass, or fewer where the model's rings hold fewer rows of headroom, 1 to 1023; refused without `--drafter` | 3 |
| `-f`, `--file <path>`   | read the prompt from a UTF-8 file, right after the model | (none) |
| `--chat`                | send the prompt as one user message through the model's chat template | off (raw text) |
| `--chat-template-file PATH` | chat template file that replaces the model's own, with `--chat` (Chat template file, above) | (the model's) |
| `--mmproj PATH`         | vision encoder file of the model's images, with `--chat` and `--image` | (none) |
| `--image PATH`          | images, comma-separated, placed before the text of the one user message | (none) |
| `--image-max-tokens N`  | most tokens of a resized image, 4k = 4096            | the encoder's |
| `--verbose`             | print prompt-token/thread counts, KV allocated/peak/used bytes (a tensor group's over all its members) and, for a model that keeps one, its recurrent state bytes, all F32, as `recurrent state N bytes f32`, lookup layers' row reads kept, restarted and late (`lookup reads:`, where a table is read from the file) and loading/processing status, and after `tg:` the generated token ids as `ids: a,b,...`, which `logits --then-ids` reads back, and with a drafter the drafts kept by position, as `drafts kept:` and, for drafts the history gave ahead of a drafter, `own drafts kept:`, and for a Vulkan tensor group its sums by route, as `group sums: tagged N, fenced M`, with `, no gate` where its receivers do not run in the members' streams | off   |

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
A verify costs more than a step, and on a device its cost steps where its rows cross a build of the Q8_0 decode kernel, which is built for 1, 2, 4, 8, 16 and 32 columns and takes the narrowest that holds a pass's rows: on an MI50 the kernel's time rises by about 30 percent from a verify of 4 rows (depth 3) to one of 5 (depth 4), which takes the 8-column build, and by about 60 percent from 8 rows to 9 (depth 8), which takes the 16-column build, so depth 4 can give fewer tokens a second than depth 3 and depth 8 than depth 7. `generate` and `chat` time a plain step and their verifies and draft each verify to the depth within `--draft-max` that pays for its round, resting drafts that do not (docs/SPECULATIVE.md, section 3), and the default stays 3; the server prices each pass by its rows and drafts only where that gains (docs/SERVER.md, Drafts). docs/STATUS.md has the measurements.

## `llmx chat`

```text
llmx chat <in.gguf> [--system "<text>"] [flags...]
```

`--dtype` selects activation precision (Precision, above). `--yarn` and `--yarn-original-ctx` scale the rope (Rope scaling, above).

Interactive chat loop reading lines from stdin.
Uses the model's `tokenizer.chat_template` to format the conversation, rendered byte for byte as the Jinja template language defines it (`docs/src/inference-chat.md` lists what the renderer takes).
Supports the same sampling and drafting flags as `generate`, plus `--system` to set the system message (default: `You are a helpful assistant.`), and `--chat-template-file` to replace the model's template (Chat template file, above).
Messages come only from stdin, so a positional argument after the model is refused.
A template that uses a part of the template language the renderer does not take is refused, with the reason, before the first turn; `generate` without `--chat` still runs on that file.
A template can also refuse a conversation itself, and that ends the command with the template's message.
Each reply is kept in the history as the model wrote it, except under a template that reads `reasoning_content` and does not split a reply at `</think>` itself, such as the Qwen 3.8 ones: there the reply after its `</think>` is kept as the content and the reasoning before it as `reasoning_content`, which is the only way those templates show earlier reasoning.

Each input line is a follow-up in the same conversation. The runtime renders
the complete conversation with its assistant-generation header and reuses KV
only when the cached token IDs are an exact prefix; on a model that keeps a
recurrent state it keeps a checkpoint at the stable prefix boundary and retracts
to it when the template rewrites earlier turns and the prompt's row class
matches, otherwise it rebuilds the cache. This single-conversation rule is the
CLI's own and does not use the server's multi-conversation cache.
The template supplies turn-ending tokens; chat does not insert an extra EOS.
With `--ignore-eos` every reply runs to `-n` tokens, and the next rendered turn closes it as it closes any other.
An empty rendered prompt is an error. History must fit the model context;
automatic truncation and concurrent conversations are not implemented.

For a quick follow-up check, keep one chat process open:

```powershell
.\llmx.exe chat "model.gguf" --threads 6 --temp 0 -n 256
```

Enter `My name is Ada. Remember it.`, wait for the reply, then enter
`What is my name?`. Each line continues the same conversation; starting a new
process starts a new history. Press Ctrl+C to exit.

## `llmx bench`

```text
llmx bench [flags...]
```

`--dtype` selects activation precision only with `--model` (Precision, above), and `--yarn` and `--yarn-original-ctx` scale the rope only with it (Rope scaling, above); the synthetic benchmark refuses all three.

Micro-benchmark of the backend hot paths, plus end-to-end TPS:

- `matmul`: Q8_0 matvec on an `N x N` matrix (`--size`, default 1024), timed after one untimed call so that one-time setup stays out.
  Reports ms and GFLOPS.
- `rms_norm`: RMSNorm on `N` elements.
- `norm_rope`: per-head RMS norm followed by rotary position embedding on
  one row of `N` floats, the op the model runs.
- End-to-end: prompt-process `--p` tokens (default 64) into a reset KV cache
  by repeated single-token `step()` calls and report pp tok/s, then decode
  `--n` tokens (default 64) over the warm cache and
  report tg tok/s; the whole run goes once untimed first, so neither figure
  counts the model's one-time setup on its backend (its cache's first
  growth, kernels made on first use, a device leaving its idle clocks),
  which the first repetition of `bench --model` still shows.

This is the command `tests/perf.py` uses as the perf-regression gate. Its pp
metric does not measure batched `Model::prefill`; use the matched real-model
comparison below for that path.

| Flag            | Meaning                                      | Default |
|-----------------|----------------------------------------------|---------|
| `--size N`      | hot-path vector/matrix size (multiple of 32) | 1024    |
| `--iters N`     | repetitions for hot-path timing              | 5       |
| `--threads N`   | CPU worker count (0 = auto)                  | 0       |
| `-p`, `--prompt-tokens N` | tokens to prompt-process for the TPS gate    | 64      |
| `-n`, `--decode-tokens N` | tokens to decode for the TPS gate            | 64      |

## `llmx serve`

```text
llmx serve <in.gguf> [flags...]
```

`--dtype` selects activation precision (Precision, above). `--yarn` and `--yarn-original-ctx` scale the rope (Rope scaling, above).

The multi-user server (`docs/SERVER.md`): one model, a sequence per
request, selected ready decoding requests advanced by one token in a pass
with prompt or replay slices beside them, tokens streamed as they are sampled.
A pipelined split can keep several passes in flight.
HTTP/1.1 without dependencies or TLS; put a reverse proxy in front of it
when it faces a network. Defaults: `127.0.0.1:8080`, 16 sequences, a
queue of 64. `--max-seqs` is how many requests decode at once, the rest
wait in the queue, and past `--max-queue` queued requests a new one is
refused with 503.
Paused requests wait apart and are not counted.
`--ctx-size` (`-c`) is the most tokens one request may hold, prompt and
reply together: at most the model's context, which is its default, and a
value past it is refused as the server starts, once the file has been read.
`--kv-tokens` is the KV pool's total token budget, shared by every request,
rounded up to whole KV blocks (128 tokens on the CPU, 64 on a Vulkan device).
Without it the pool is every whole block the devices' free memory holds
beside the weights, a pass's activations, a recurrent state for each of the
`--max-seqs` requests, the state checkpoints and an embedded drafter with its
first mark; on the CPU, or over devices among which one's free memory is the
host's or unknown, it is the model's context, and the start line says why.
Beside experts on the CPU with a routing profile or `--expert-cache`, the pool
first leaves the experts their slots: those that hold 99% of the profile's
picks, at most the SIZE, as far as they fit beside a pool of 8192 tokens for
each of the `--max-seqs` requests (the model's context where that is fewer)
and at least 32768 in all; the pool then takes the rest.
A server whose prompts are longer than that names its pool with `--kv-tokens`.
A model with lookup tables places them first, under `auto` or `device`
storage: each table goes to the devices where it fits beside a pool of the
model's context or 8192 tokens, whichever is fewer, else to its file, and
the pool then takes what the tables leave; the `lookup table` load line
names that floor. Under `auto` a table on the devices then moves to host
memory where the host holds it and keeping it on the devices would leave
the layer split uneven, as above, and the pool fills again; the load line
gives both splits, as `device` does when it keeps a table there.
Either budget is also held so that no one KV buffer passes the largest
allocation a device states, such as a Vulkan driver's `maxMemoryAllocationSize`.
The default follows the free memory at start, so a server beside other work
on its devices gets another pool at each start; `--kv-tokens` fixes it.
It also waits at start, about 5 s, for that memory to stay level, which a
server given `--kv-tokens` the devices hold does not.
The server fits the budget as it loads: where the devices cannot hold a given
`--kv-tokens` beside all that, it takes the most whole blocks they hold, and
it backs the whole budget at load, so no request grows the cache; a model that
leaves no room for one block is refused before the server serves.
Every other model command takes `--kv-tokens` with the same meaning and fits its budget the same way, by default the model's context, the sequences `bench --model` holds or the prompt and `-n` tokens of `generate` without an image, and backs it whole at load, so no pass grows the cache past what the devices hold.
A budget given below those sequences or that prompt and reply grows to hold them, and where the devices hold fewer tokens than they take, the command is refused with both counts rather than run on a smaller cache.
A drafter fits beside the budget and never changes it (docs/SPECULATIVE.md), so where the devices hold a model's whole context and no drafter beside it, a command with a drafter runs with a smaller `--kv-tokens`.
A `generate` with an image, `chat`, `logits` or `perplexity` run given a budget below its prompt plus `-n` ends at the pass that runs out, with `KV cache: block budget exhausted; the run needs more tokens than --kv-tokens gives`.
A budget the devices hold is taken at once; one the fit cuts first waits for their free memory to settle, about 5 s on a device and up to 30 s on the CPU, whose free memory moves between reads.
On the CPU the backed cache is the operating system's zero pages, so it takes memory only as passes fill it.
A request holds at most the smallest of `--ctx-size`, the model's context and
the pool, which `/v1/health` gives as `server.request_tokens` and `/v1/models`
as `context_length`.
`--ctx-size` reads differently for `perplexity`, where it is the scoring window,
and `generate`, `chat`, `logits` and `bench` take none.
Over several devices the server first prints what each device was given, as `bench --model` does, and the fit reads the devices' free memory only once it has risen no further for five seconds, or after thirty, so a server restarted on cards its predecessor held places its layers as on idle cards; a command placing a split by free memory, without `--layer-shares`, waits the same only where its first reading does not hold the whole request or gives another split than idle cards would, so on idle cards it starts at once (`docs/src/model-place.md`).
The line the server prints as it starts gives the budget it took and what a
request may hold: with 16 sequences over a 40k-token budget that is 2.5k
tokens each on average, and a request whose prompt plus `max_tokens` exceeds
what a request may hold is refused with 413, or cut under `--context-overflow shift` (below).

The server-only flags accepted by `llmx serve` are listed below. Each row gives the default and the main range or interaction; the paragraphs after the tables explain the behavior in detail. Shared flags are `--device`, `--dtype`, `--layer-shares`, `--tensor-width`, `--threads`, `--ubatch`, `--kv-tokens` (its serve default is above), `--cache-type-k`, `--cache-type-v`, `--n-cpu-moe`, `--cpu-moe`, `--moe-stream-from`, `--expert-cache`, `--expert-profile`, `--load-mode`, `--lookup-storage`, `--kernels` and `--numerics`; their meanings and defaults are in the `generate` table above and the sections on precision, threads, devices, cache types, loading and lookup storage. `llmx serve --help` prints the same server-only groups. [OPERATING](OPERATING.md) has setups to copy and what to do when a server misbehaves.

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

`--host-cache-bytes` and `--disk-cache-*` configure the two prefix-cache tiers. The disk tier holds entries the host tier drops; it requires a host cache, so it is unavailable when all caches are on the CPU or the host cache is set to 0.

A `SIZE` is a whole number of bytes, or a number followed by one unit, in powers of 1024 and in any case: `b`, `k` (`kb`, `kib`), `m` (`mb`, `mib`), `g` (`gb`, `gib`) or `t` (`tb`, `tib`).
So `4g`, `4gb`, `4GiB`, `4096mb` and `4294967296` are the same size.
A decimal fraction is read exactly and only after a unit, and the result must be a whole number of bytes: `1.5g` is taken, `0.1g` and a bare `1.5` are refused, as are a sign, a space, a hexadecimal or exponent form, two units and an unknown one, and a size that does not fit 64 bits (`--host-cache-bytes` also refuses one past the machine's address space).
A `TIME` takes its own units, `s`, `m`, `h` or `d` in lowercase, since `M` and `m` would differ, and no fraction.
A count of tokens (`-n`, `--ctx-size`, `--kv-tokens`, `--ubatch`, `--moe-stream-from`, `--last`, and `-p`/`--prompt-tokens`, `-n`/`--decode-tokens` and `--depth` of `bench`) is a whole number, or a number followed by `k` (1024) or `m` (1048576) in any case, with a fraction after a suffix only when it comes out whole: `--ctx-size 256k` is 262144 tokens.
Each flag's own range still holds after the suffix.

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
A server places a layer split in one stage a device at any `--max-seqs` and `--passes`, since its passes fill the stages themselves; stage rounds serve one sequence with no passes in flight, as bench, generate and perplexity run (`docs/MULTI-DEVICE.md`, Placement and balance).
`--passes` is how many passes the server keeps in flight: on a layer split whose every device runs its layers whole, a pass per stage and one more by default, of which the server keeps one a stage in flight and the one more only while a prompt is read beside replies, so every device works on some pass while the host samples another and a prompt's next chunk continues beside a pass of replies; one elsewhere, where a number above 1 is refused as the server starts.
A split whose expert cache misses experts also keeps one by default where one device holds more than two thirds of the layers, since passes in flight then pull each other's experts again; there `--passes` still takes a higher number.
The server prints the number it keeps, and passes whose buffers the memory cannot hold are dropped at start with a line on stderr.
A request already generating keeps being served while a prompt is read, by one rule on every placement with no setting (docs/SERVER.md, The service rule).
While both wait, the replies are served at least every few times the step they take alone, and the prompt is read in chunks sized by the measured price of a stage's work to fit between their steps; on a split the replies' passes and the prompt's chunks go in passes of their own, and on one device or one tensor group the chunk rides the replies' pass.
A prompt alone or replies alone run as before; several prompts read the least work left first, and none goes without rows for more than ten seconds.
`--timing` times the rounds and each device's work for `/v1/health`, its dispatches between timestamps, which slows serving: throughput is read from a server without it.
A model whose layers keep a recurrent state, a `qwen35` file such as Qwen3.5 or Qwen3.6-27B, holds a state for each of the `--max-seqs` requests it runs at once, and keeps a request's state where its prompt's last whole block ends within what a follow-up turn begins with, so a chat's next turn forks that state and reads only the rest (docs/SERVER.md).
`--state-checkpoints N` is how many such states the server keeps, each the size of one request's state (149.6 MiB on Qwen3.6-27B), by default the fewer of `--max-seqs` and the most that take at most a quarter of the KV budget's room; the oldest finished conversation's goes first, and 0 keeps none, so a follow-up turn recomputes its whole prompt and a paused request resumes from its start.
The line the server prints as it starts gives the number it took and the KV tokens they took from the budget; a model without recurrent layers keeps no state, so it refuses a count above 0.
The startup report also gives the cache types, CPU workers and load mode. On redirected stderr these appear as `server: KV cache f16/f16, 8 CPU threads, load mode auto` (or `no layer on the CPU`).
`--host-cache-bytes SIZE` is how much host memory the server keeps a lookup table's hot rows and the prefixes the devices evict in; the rows take first, at most half of it ([Bounded lookup tables](#bounded-lookup-tables---lookup-storage)), and the start line gives both shares. The prefixes' share is by default what `--max-seqs` histories take at the most one request may hold (the model context or the KV pool, whichever is smaller), within half of the memory the host has free once the model and its caches are loaded, less the rows, and none where every cache sits on the CPU, whose copies would only move host memory into more of it (an explicit value is still taken), 0 keeping none; a copy whose new memory would leave the host less free than the tier's reserve, a twentieth of what the host had free at the start and fixed then, is not kept: a donor the devices evict is copied there, and a request that matches it is given it back, so more conversations than the devices hold resume rather than read their history again; eviction follows the conversation policy described in [SERVER](SERVER.md).
The server takes that memory while it has nothing to do, four slabs of 64 MiB a step from its start on, or as many as the shortest conversation's copy needs where that is more, so its resident memory reaches the tier's size within seconds of a start whether or not a conversation has yet been evicted, as far as the host's memory allows: the size is a cap, every slab must leave the host a reserve, a twentieth of what it had free at the start and fixed then, and the slabs taken ahead must leave twice that; a copy made later then waits for no allocation.
Once a second the server looks at the host's free memory, and where that is below the reserve it gives idle slabs back, never one that holds a conversation, and takes none ahead again until the host has twice the reserve free; a copy or a read that would leave less than the reserve is refused, and its request reads its prompt instead. This guards against the server's own growth; it reads a figure that another process can change the next moment and is no guarantee that the host does not run out.
`--disk-cache-bytes SIZE` keeps up to SIZE on disk of what the host cache would drop next ([DISK-TIER](DISK-TIER.md)), bit for bit as host memory holds it, 0, the default, keeping none; it needs a host cache, and is refused where there is none.
The server writes an entry while it is still in host memory, once the entries not yet on disk fill three quarters of the host cache, so room the host cache needs later releases entries already on disk at once and a request never waits for a write.
`--disk-cache-keep` keeps the entries for the next server: at a clean exit the server first writes what memory holds, the conversations that came back before the rest, newest first, within a bound it prints (20 seconds, or longer where what is left needs it at the disk's measured rate), and leaves its directory for the next server of the same model and the same numerics fingerprint under the same directory, which adopts the entries, so an update that touches no kernel, model or decoder keeps them, and one that does says which part of the identity differs and adopts nothing unless `--disk-cache-adopt proved` asks (below); without it a clean exit removes them.
Once no request has been active or waiting for five seconds, a server under `--disk-cache-keep` writes the same entries ahead, so a stop finds little left; give the server at least the bound it prints before killing it (`docker stop -t 30` or more).
What is written is what a turn added: its new blocks, 68 KiB a token on a 27B model over two cards, and its state, 150 MiB on that model, never the conversation again, so an idle moment after a turn writes 0.165 GB, or nothing where the turn filled no block, where the whole copy at 76k tokens is 5.2 GB. A crash loses at most the turn not yet written, and every message boundary's state stays on disk within the size and the age limit, so an edit of any earlier message reads only that message again.
`--disk-cache-max-age TIME` deletes entries unused for longer than TIME, a number of seconds or one followed by `s`, `m`, `h` or `d`, by default `24h`, `0` keeping them until room takes them; a server under keep adopts only conversations used within its limit, with the older files they stand on.
`--disk-cache-adopt WHICH` says which kept entries a server takes over ([DISK-TIER](DISK-TIER.md), Adopting another build's entries).
`exact`, the default, takes those written under its own numerics fingerprint, compiler, flags, kernels and math library, so every entry it serves holds the bits this build computes, and an upgrade that changes any of them starts with an empty cache.
`proved` also takes the entries of another build of the same model and placement, unproved, and the first request of each conversation proves its own: it computes its first block and the last stretch of what the entries hold, from the highest point below their end where a history can be restored, and the server compares those rows, as far back as the conversation's last file holds them, and the state at the end on a model that keeps one, with the files byte for byte.
Equal, the entries are this build's from then on and the request has reused what lies below that point, so a conversation of two turns and more comes back in about the time of its last turn; a conversation of one turn on a model that keeps a state has no such point and is read again.
Unequal, the entries and every other unproved entry of that build are deleted and the request reads its prompt from the start, which costs that one request about twice its prompt.
A proof compares the first block and the last stretch, not the rows between them, a kind of row neither holds, or a context longer than the conversation reached, and it computes the last stretch over the rows the entries hold below it, not over rows of its own: a build that differs only in the rows between passes, and its entries are served as this build's, so use `exact` where every served bit must be this build's own.
`proved` needs `--disk-cache-keep`, under which alone entries are adopted, and is refused without it; on a model that keeps a state it also needs two `--state-checkpoints` or more, and proves nothing with one.
`--disk-cache-dir`, `--disk-cache-floor`, `--disk-cache-keep`, `--disk-cache-max-age` and `--disk-cache-adopt` set the tier `--disk-cache-bytes` sizes, and each is refused while that is 0; the start line `server: disk cache of ...` names the directory, the floor, the age limit, keep and the adopt policy.
`--context-overflow HOW` says what a prompt gets that does not fit what one request may hold, the smaller of the model's context and the KV budget, beside its reply.
With an explicit `max_tokens`, the prompt must leave room for that many reply tokens. On the compatible routes, omitting the cap requires the prompt to leave at least one eighth of the request limit free. The reply can use all the remaining room.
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
`--disk-cache-dir PATH` is where it lives, by default `<home>/.cache/llmx/kv`, each server in a directory of its own, readable by its owner alone on Linux and macOS and with the access of `PATH` on Windows, removed when the server exits and by the next server to start if it crashed; `--disk-cache-floor N` is the free space the file system keeps after every write, by default the larger of 16 GiB and a twentieth of the file system.
SIGTERM or SIGINT, or on Windows Ctrl-C, Ctrl-Break or closing its console, stops the server cleanly: it takes no new request, ends the ones it runs as cancelled and, under `--disk-cache-keep`, writes memory to disk, then exits with status 0; a second one ends it at once.
As it starts the server prints the directory, the file system's free space and the floor, and refuses to start where the cap and the floor together exceed the free space; a write that fails, the disk full among them, stops writing until a check a minute later finds the floor and a tenth of the cap free.
A request whose history an entry on disk shares more of than anything in memory has it read back into host memory as it waits to be admitted, at most two reads at once, and is admitted once it is there; requests behind it that fit go ahead meanwhile, and a read that fails, or would take longer than computing the shared tokens at the prompt rate the server measures, leaves the request to compute them.
`--drafter` (`lookup`, `embedded`, `PATH`, or `lookup,embedded` and `lookup,PATH`) and `--draft-max N` draft as `generate` does (`generate`, above), each decoding request in the scheduler's passes beside the others, and every reply is the one it gives without drafts, greedy or seeded, alone or among others (docs/SERVER.md, Drafts). A drafter file must hold MTP blocks; the server refuses a draft model by name, since it drafts on its own history.
A request drafts where its pass has decode columns to spare, the rows the device's decode kernels read each weight once for less a row for each request decoding in that pass, or alone, and where the server's measured cost of its passes finds a gain in the drafts it expects the request to keep, so drafting goes off as more requests decode; not while every seat is taken and a request waits for one; a request that waits for room does not stop it, since it waits for the drafting request to end; its drafts stay inside the room its reservation holds, so they never pause, stall or evict anything.
A request drafting holds a mark of its history for the verify: on a model whose layers keep a recurrent state, each mark is a state slot with saved rows for the requests' verify passes. If `--kv-tokens` is omitted and device memory can size an automatic pool, the fit includes the embedded drafter and its first mark before choosing that pool. With an explicit `--kv-tokens` limit, the no-drafter fit chooses the pool first; the drafter and first mark must fit beside that pool without lowering it. Automatic state checkpoints can be reduced to make room; a `--state-checkpoints` count given by number is held, and if the drafter still does not fit the server refuses with the budget and checkpoint count. Lower `--kv-tokens` or use fewer `--state-checkpoints` to leave room. `--ctx-size` limits each request; it does not set the shared KV pool. More marks, up to half the devices' decode columns and `--max-seqs`, take only what is then left; the requests that draft at once are at most the marks.
The server draws a pass's tokens on its scheduler thread and up to four sampling threads beside it, one fewer sampling thread than the CPUs the process may use where that is fewer, whatever `--threads` says, which counts the CPU backend's workers; it prints the number of sampling threads as it starts.

| Route | Body | Reply |
|---|---|---|
| `POST /v1/generate` | `{"prompt": "...", "max_tokens": 64, "temperature": 0.8, "top_k": 40, "top_p": 0.95, "penalty": 1.0, "seed": 0, "stop": ["..."], "ignore_eos": false, "stream": false, "logprobs": false, "top_logprobs": 0}` | `{"text", "ids", "finish", "prompt_tokens", "reused_tokens", "tokens"}`, `finish` one of `eos`, `stop`, `length`, and with `logprobs` `"logprobs"` beside `ids` and `"top_logprobs"` |
| `POST /v1/chat` | `{"messages": [{"role": "user", "content": "...", "reasoning_content": "..."}], ...}` (the same sampling fields; `reasoning_content` is optional) | as above; the prompt is the model's chat template over the messages |
| `POST /v1/tokenize` | `{"text": "..."}`, or `{"messages": [...]}` in place of the text | `{"tokens": [ids], "count": n}` |
| `POST /v1/detokenize` | `{"tokens": [ids]}` | `{"text": "..."}` |
| `GET /v1/health` | | `{"status": "ok", "server", "precision", "rope", "requests", "reuse", "pressure", "reread", "drafting", "passes", "service"}`, each group's numbers split into `now` and `since_start`, and `"timing"` with `--timing`; every field is in the table below |
| `GET /v1/live` | | `{"status": "ok"}`, answered without the scheduler |
| `GET /v1/models` | | `{"object": "list", "data": [{"id", "object": "model", "created", "owned_by", "context_length", "vocab"}]}`, `context_length` the tokens one request may hold, prompt and reply, as `server.request_tokens` gives them |
| `POST /v1/chat/completions` | `{"messages": [...], "max_tokens" or "max_completion_tokens", "temperature", "top_p", "presence_penalty", "frequency_penalty", "seed", "stop", "stream", "stream_options": {"include_usage"}, "logprobs", "top_logprobs", "tools", "tool_choice", "parallel_tool_calls"}`, plus `top_k`, `min_p`, `penalty` or `repetition_penalty`, and `ignore_eos` | `{"id", "object": "chat.completion", "created", "model", "choices": [{"index": 0, "message": {"role", "reasoning_content", "content"}, "logprobs", "finish_reason"}], "usage": {"prompt_tokens", "completion_tokens", "total_tokens", "prompt_tokens_details": {"cached_tokens"}}}`, `reasoning_content` only for a reply that reasons, `logprobs` only when asked |
| `POST /v1/completions` | `{"prompt": "...", ...}` (the same fields, with `logprobs` a count) | as above with `"object": "text_completion"` and `choices[0].text` |

On the last two an absent `max_tokens`, or `-1`, means no cap, as the standard has it: the reply runs to the model's end of text or to what the request may hold. Such a request reserves its prompt and grows its reservation as it generates, so uncapped requests run side by side; when the KV pool runs out, cached prefixes are dropped first, then uncapped requests admitted after the one that must grow are paused, the latest first, and each resumes from its history once there is room, taking its cache back whole if nothing needed it meanwhile and otherwise recomputing what it lost the way it was first computed, so its reply is the one it gives never paused. Room goes by first admission: a request that still cannot grow waits a pass with its cache as it is rather than pausing itself, paused requests resume oldest first and do not count against `--max-queue`, and new requests are admitted once none paused for another's growth is left; uncapped requests that share the last room in turns stand in one line with the queue, so a new request is admitted at the next change of turn if it fits. A capped request reserves its whole reach up front and is never paused. The compatible routes also return a `timings` object beside `usage`, in the fields clients that display speed read: `prompt_n` and `cache_n` (prompt tokens prefilled and reused), `prompt_ms`, `prompt_per_second`, `predicted_n`, `predicted_ms`, `predicted_per_second`, `queued_ms` and `prepared_ms`, the time from reading the request to its submission (the chat template's render, the tokenizer and a cut under `--context-overflow shift`), and the request's passes: `steps` without drafts, `verifies` with the drafts they fed and kept (`drafted`, `kept`) and `pass_ms`, the mean time between its passes after the first token. Each finished request logs one line on stderr, whose time to first token counts from the request's reading, its parts preparing and queued given before it, and which gives the same passes after its rate (docs/SERVER.md, The request line). The native routes keep a default of 64. A `seed` of `-1`, which clients send for a random one, is taken on these two routes as no seed and sampled as a request without one is; the native routes refuse it as any other seed below 0.

The last two are the shape the OpenAI clients speak, so a UI, an SDK or a script written for any such server connects to `llmx serve` unchanged: it lists `/v1/models`, sends the `id` it finds there as the model and streams `/v1/chat/completions`.
Streamed, each `data:` line is a chunk whose first delta carries the role, the last carries `finish_reason` (`stop` for the end of text or a stop string, `length` for the token limit), a usage chunk follows when asked for, then `data: [DONE]`.
A message's content is a string or an array of `{"type": "text", "text"}` and `{"type": "image_url", "image_url": {"url"}}` parts, or null or left out in an assistant message that carries `tool_calls`, which renders as an empty content beside its calls (docs/SERVER.md, Tool calls); other parts are refused with 400 in the clients' error shape, `{"error": {"message", "type"}}`.
An image is read on `/v1/chat` and `/v1/chat/completions`, and counted by `/v1/tokenize`, by a server started with `--mmproj` (docs/VISION.md, section 6): its URL must be a `data:` URL of `image/png` or `image/jpeg` in strict base64, at most 20 MiB decoded, the format taken from the first bytes; `http`, `https` and `file` URLs are not fetched, and `image_url.detail` other than absent or `auto` is refused, since `--image-max-tokens` bounds the tokens of each resized image.
A request's images must fit what a request may hold in tokens: when their count at the fewest tokens an image takes passes it, or their tokens pass it as they are decoded, the request is refused with 413 and the numbers before the rest are decoded.
Each image is decoded, resized and hashed on the request's connection and encoded by the scheduler where a pass reads it, the times logged, and its rows take the place of its pad token as the CLI's `--image` places them, so a request gives the ids and log-probabilities the same prompt gives alone; a follow-up turn of the same image reuses the history past it, and another image, even of the same size, reuses nothing from its first row on.
A cut under `--context-overflow shift` drops a message with its images.
The role `developer` is rendered as `system`.
Both chat routes take `tools`, function tools as the compatible API declares them (`{"type": "function", "function": {"name", "description", "parameters"}}`), and `tool_choice`, `"auto"` by default, which gives the tools to the model's chat template, or `"none"`, which is the request without them.
On `/v1/chat/completions` a reply's tool calls come as `tool_calls`, `[{"id", "type": "function", "function": {"name", "arguments"}}]`, the arguments a JSON text, with a null `content` where the reply has no text and `finish_reason` `tool_calls`; a stream gives them as `delta.tool_calls` pieces, a call's first with its `index`, `id` and name, the later ones with its `index` and more of its arguments. `/v1/chat` keeps the reply's text whole, the calls in it as the model wrote them.
The calls are read in the format the template writes, a JSON object or a function with its parameters in `<tool_call>` (the Qwen2.5 and Qwen3 templates, and the Qwen3-Coder and Qwen 3.5 to 3.8 ones) or a JSON object in a call segment after `<|content_invoke_tool_json|>` (Inkling-2-Mini's, whose reasoning segments are the reasoning), and a block that does not open as a call stays in the content as written.
`parallel_tool_calls` false ends a reply at its first call's close, on both chat routes: one call on `/v1/chat/completions`, and on `/v1/chat` the text up to the token that closes it, with `finish` `stop`.
Refused with 400: `tool_choice` `"required"` or naming a function (they need constrained decoding), `function.strict` true, tools in another form, and tools for a model whose template writes no tool calls.
On both chat routes an assistant message may carry its reasoning in `reasoning_content`, a string or null.
An assistant message may carry the calls it made as the compatible chat API writes them, `tool_calls`: `[{"id", "type": "function", "function": {"name", "arguments"}}]`, its content then null or absent if it has none, and any message a `name` and a tool result the `tool_call_id` it answers, so a client's conversation after tool calls is answered rather than refused.
Arguments given as JSON text that holds an object reach the template as that object, as the newer Qwen templates need them, and any other text as itself; a call in another form, `tool_calls` on another role, and a `tool_call_id` or `name` that is not a string are refused with 400.
A message with a `reasoning_content` string is taken as sent.
An assistant message without one, or with null, is kept as `chat` keeps its own replies: under a template that reads `reasoning_content` and does not split a reply at `</think>` itself, such as the Qwen 3.8 ones, the text after its last `</think>` becomes the content and the reasoning before it `reasoning_content`, and under every other template it is rendered whole, as sent.
So a conversation renders as it does in `chat`, and a model sees earlier reasoning as its template expects it whether a client sends it inline or in `reasoning_content`.
A conversation the model's template raises on, such as one without a user message for the Qwen 3.5 templates, is refused with 400 and the template's message.
`/v1/chat/completions` gives a reply's reasoning apart from its answer, as reasoning models' replies are shown: when the template leaves the reply inside an open `<think>`, as the Qwen 3.5 templates do, or the reply opens one itself, as Qwen3's do, the text up to the first `</think>` is `reasoning_content` and the rest `content`, whole and in each streamed delta; a reply cut off while it reasons is all `reasoning_content`, and one that opens no `<think>` is all `content`, as written. `/v1/chat` keeps the text whole.
While idle the server reads such a reply again for the next turn as its client sends it back: with its `reasoning_content` unless the conversation's assistant turns all came back without one, so under a template that renders earlier reasoning, as the Qwen 3.8 one does, a client that leaves the reasoning out reads its first reply's content again once.
`chat_template_kwargs`, an object of booleans, numbers, strings or null, sets template variables on the chat routes and `/v1/tokenize`, a number written whole as an int and any other as a float, as transformers passes them (a whole number of 2^53 or more is refused with 400): `{"enable_thinking": false}` makes the Qwen templates close the `<think>` in the prompt, so the model answers without reasoning. A name the render sets itself (`messages`, `tools`, `documents`, `add_generation_prompt`, `bos_token`, `eos_token`) is refused with 400.
`reasoning_effort`, a string, on the chat routes and `/v1/tokenize` sets the template variable of that name as `chat_template_kwargs` would: the Qwen 3.8 templates take `xhigh` (their default), `medium` and `low` and refuse any other value with their own message.
The Qwen4 template takes `xhigh`, `high` (its default), `low` and `off` and refuses any other value, `medium` among them, with its own message, as it does in HF.
It is refused with 400 where the model's chat template reads no reasoning effort, and where `chat_template_kwargs` gives `reasoning_effort` another value.
A model whose template the renderer refuses is refused as `serve` starts, before it serves.
A stream whose pass fails ends with one `data:` event holding the error in that shape, without `data: [DONE]`, since its 200 head has gone out.
The native routes carry what the shape cannot: token ids and the `eos` finish.
On every route `temperature` and `top_k` are at least 0, `top_p` is 0 to 1, `penalty`, or `repetition_penalty` on the compatible routes, is at least 1, `presence_penalty` and `frequency_penalty` are -2 to 2 and `min_p` is 0 to 1, as the CLI's flags are, and a value outside is refused with 400.
`presence_penalty` and `frequency_penalty` are the compatible APIs' additive penalties and `penalty` is llmx's multiplicative one, and they combine (`--presence-penalty` above gives the order).
A request that leaves a sampling field out gets llmx's default, not the OpenAI API's: `temperature` 0.8 where the API's is 1, `top_k` 40 and `top_p` 0.95 where the API's `top_p` is 1 and it has no `top_k`, so a request that sends none of them samples more conservatively than the API would; send `temperature`, `top_p` and `top_k: 0` to sample the full distribution.
The compatible routes also take a `top_k` of -1, which clients send for no top-k, as 0, which keeps every token.
`ignore_eos`, on every route, makes a reply end only at its limit: the model's end-of-text token is taken out of every draw, greedy included, so the reply runs to `max_tokens`, or uncapped on the compatible routes to what the request may hold, unless a stop text ends it first.
The token does not exist for the draw: the penalty cannot bring it back, and `top_k` and `top_p` count only the other tokens.
It is `false` by default, a value other than `true` or `false` is refused with 400, and a request gives the ids `generate --ignore-eos` gives with the same settings.
The compatible replies carry the reused-prefix count as `timings.cache_n` and as `usage.prompt_tokens_details.cached_tokens`.
A stop text ends the reply and, on the compatible routes, is left out of it, whole and streamed: the end of the text so far that could still become a stop text is held back until the next token shows whether it does, so a stream lags by at most the stop text's length and the text sent is never taken back.
A token's logprobs and a completions `text_offset` still describe the tokens sampled, the stop text's included.
`/v1/generate` and `/v1/chat` keep the stop text in the reply, as `generate` prints it.

The compatible routes refuse with 400, in the clients' error shape and naming the field, a request whose field llmx cannot honour, rather than ignoring it: on `/v1/completions` `tools` other than an empty list and `tool_choice` other than `"none"`, on the chat routes what tool calling cannot honour (below), `response_format` other than `{"type": "text"}`, `logit_bias` other than an empty object, `best_of` other than 1, `echo` true, `suffix`, `reasoning_effort` on `/v1/completions`, `n` other than 1, and a `prompt` array of more than one entry on `/v1/completions`.
A field with a harmless default is accepted and ignored: `user`, `metadata`, `store`, `service_tier`, `parallel_tool_calls` on `/v1/completions`, `model` and `stream_options` other than `include_usage`.

Every generating route gives log-probabilities when asked, at most 20 of the most likely tokens a position: `"logprobs": true` with `"top_logprobs": k` on `/v1/generate`, `/v1/chat` and `/v1/chat/completions`, and `"logprobs": k` on `/v1/completions`, as the compatible APIs take them.
Each value is the log-softmax of the model's logits for that position, before the penalty, the temperature, top-k and top-p, written as the shortest decimal that reads back as the same 32-bit float.
The native routes add `"logprobs": [v, ...]` beside `ids`, and with a `top_logprobs` above 0 `"top_logprobs": [[{"id", "logprob"}, ...], ...]`, and a streamed event its token's `logprob`, and its `top_logprobs` when asked.
`/v1/chat/completions` gives `choices[0].logprobs.content`, one `{"token", "logprob", "bytes", "top_logprobs"}` per token, beside a null `refusal`, and `/v1/completions` gives `choices[0].logprobs` as `tokens`, `token_logprobs`, `top_logprobs` (a map from text to value, the sampled token included) and `text_offset`; a streamed chunk carries its own token's.
A token that splits a character is written `bytes:\xe2\x80` and so on.
A value JSON has no number for, minus infinity for a token given no probability, is `null` on the native routes; the compatible routes, whose fields are numbers, write -9999 for it and for any value below -9999.
The values cost a pass over the vocabulary per token, so they are computed only for a request that asks, and a reply that does not ask is unchanged.

With `"stream": true` the reply is `text/event-stream`: one `data:` line per token holding its id and text (a character split across tokens is held until complete), then `data: {"done": true, "finish": ..., "tokens": N}` and `data: [DONE]`.
A stream whose pass fails ends with one `data:` event holding the error in the native shape, `{"error": "..."}`, in place of the `done` event and without `data: [DONE]`.
A request is admitted when the KV pool can hold its prompt plus `max_tokens`, otherwise it waits in the queue; one whose prompt plus `max_tokens` passes the smaller of the model context and the pool is refused with 413 before it waits.
A greedy request gives the ids `generate --temp 0` gives for the same prompt, alone or beside other requests, and a seeded request gives the ids `generate` gives with the same settings and `--seed`, whatever it is batched with.
A finished request's cache stays a while as a donor: a new prompt that repeats its tokens shares those KV blocks read-only and prefills only what follows, `reused_tokens` in the reply, whole blocks only and never the last prompt token.
Donors give their blocks up, oldest first, when a request needs them, except that the donor a request forks is kept and, if the pool is still short, consumed by it: the blocks it shares pass to the request and the rest are freed.
A follow-up turn or a resumed request, which shares every full block of its donor, consumes that donor before any other gives its blocks up.
Only rows computed as the new prompt computes them are shared: a follow-up turn shares the previous turn's prompt and computes the previous reply again as rows of its own prompt, so every reply equals `generate`'s for the same prompt.

`/v1/tokenize` gives the ids `llmx tokenize` prints for `text`, the ids a prompt of that text reads: no chat template is applied, and the text of a special token such as `<|im_start|>` reads as that token.
With `messages` in place of `text`, as `/v1/chat` takes them, the model's chat template renders them first, the assistant's header included and an assistant message's `reasoning_content` read as the chat routes read it, so the ids are the ones a chat request with those messages reads, and a conversation the template raises on is refused with 400 as there.
No start or end token is added, since no route adds one to a prompt, so `add_special`, which clients of other servers send true to count one, is not read.
Neither route waits in the queue, and a text past the context is counted rather than refused.
`/v1/detokenize` gives the text `llmx detokenize` prints for the ids, with each byte that starts no UTF-8 character replaced by U+FFFD as in a reply, so the `ids` of a whole reply give back its `text`.
A body that is not a JSON object, a `text` that is not a string, both `text` and `messages` or neither, a text the tokenizer cannot encode, as the generating routes refuse it, and a token id that is not a whole number within the vocabulary are refused with 400, and a body past 64 MiB with 413, in the native error shape.

For a local test, start the server on its default loopback address.

```
llmx serve Qwen3-0.6B-Q8_0.gguf --device vulkan:0 --port 8080 --no-auth
```

In a second terminal, stream a reply and tokenize the same prompt.

```sh
curl -N -H 'Content-Type: application/json' -d '{"prompt":"The capital of France is","max_tokens":16,"stream":true}' http://127.0.0.1:8080/v1/generate
curl -H 'Content-Type: application/json' -d '{"text":"The capital of France is"}' http://127.0.0.1:8080/v1/tokenize
```

### `/v1/health` and `/v1/live`

`GET /v1/live` answers `{"status": "ok"}` from the HTTP layer without asking the scheduler, for a liveness probe that must not wait.
`GET /v1/health` reads the scheduler's counters, which takes its lock, so a reply can wait up to the time of a stage; poll it with a timeout longer than that.
The server listens before it loads its model: while it starts, `/v1/health` answers 503 with `"status": "starting"` and a `startup` object of the phases it has reached, their seconds and the weights' bytes read, `/v1/live` answers 200 and every other route 503; once it serves, `startup` stays with every phase done.
Its groups put what is true now under `now` and counters that rise from zero at start under `since_start`, with the unit in the name (`_bytes`, `_tokens`, `_ms`, `_s`).
A server without a disk tier or a drafter still prints the fields, as zeros, `false` and an empty list.

```
{"status": "ok",
 "server": {"version": "0.1.0+g1234567", "numerics": "0123456789abcdef", "uptime_s": 8123, "model": "Qwen3-8B-Q8_0.gguf", "context_tokens": 40960, "request_tokens": 40960, "kv_tokens": 40960, "cache_type_k": "f16", "cache_type_v": "f16", "threads": 0, "load_mode": "auto", "devices": ["vulkan:0"]},
 "precision": {"requested": "auto", "declared": "bf16", "effective": "f16", "devices": [{"device": "vulkan:0", "how": "native", "paths": "...", "effective": "f16"}]},
 "rope": {"type": "none", "context": 40960, "forced": false, "declared": {"type": "none"}, "requested": null},
 "requests": {"now": {"active": 3, "queued": 0, "paused": 0, "kv_tokens": 9216}, "limits": {"active": 16, "queued": 64},
              "since_start": {"finished": 912, "prompt_tokens": 481203, "generated_tokens": 90112}},
 "work": {"since_start": {"prefilled_tokens": 300000, "generated_tokens": 90200}},
 "reuse": {"since_start": {"forks": 311, "tokens": 205112},
           "device": {"now": {"entries": 4, "state_checkpoints": 0, "kv_tokens": 6144}},
           "host": {"now": {"entries": 12, "bytes": 913047552, "limit_bytes": 17179869184, "allocated_bytes": 17179869184}, "since_start": {"promotions": 40, "yielded_bytes": 0, "bytes_moved": 4093640704}},
           "disk": {"now": {"entries": 90, "bytes": 8011472896, "limit_bytes": 214748364800, "in_flight": 0, "ready": true, "writing": true},
                    "since_start": {"hits": 7, "bytes_read": 612368384, "bytes_written": 9100574720, "waits": 7, "wait_timeouts": 0, "wait_ms": 412, "errors": 0, "refused": 0, "dropped_for_cap": 0, "lost_before_written": 0,
                                    "refused_directories": 0, "room_waits": 2, "room_wait_timeouts": 0, "room_wait_ms": 3100, "room_wait_longest_ms": 2900}},
           "boundaries": {"now": {"entries": 14}, "since_start": {"hits": 21}},
           "restore": {"since_start": {"reads": 7, "promotions": 40, "copies": 40, "from_host": 33, "from_disk": 7, "timeouts": 0, "read_ms": 380, "read_largest_ms": 120, "slabs_ms": 40,
                                       "slabs_largest_ms": 12, "hold_ms": 90, "hold_largest_ms": 30, "enqueue_ms": 25, "enqueue_largest_ms": 4, "copies_ms": 600, "copies_largest_ms": 80}}},
 "pressure": {"since_start": {"pauses": 0, "stalls": 0, "waits": 0, "recomputed_tokens": 0, "resumes_taking_history_back": 0, "turns": 0, "turns_without_memory": 0}},
 "reread": {"now": {"jobs": 1, "rows_left": 384}, "since_start": {"jobs": 55, "rows": 31040, "cancelled": 3, "handed": 2, "rows_released": 0}},
 "drafting": {"sources": ["lookup", "embedded"], "since_start": {"drafted": 4096, "kept": 2780, "failed": 0, "by_position": [{"position": 1, "drafted": 1024, "kept": 901}], "own_history": {"drafted": 512, "kept": 480}}},
 "passes": {"limit": 2, "in_flight": 1, "sampling_threads": 3, "since_start": {"prompt": 40, "continued": 12, "rule_replies": 30, "rule_chunks": 25, "rule_mixed": 0, "rule_jobs": 4, "holds": 3, "stage_waits": 0, "lookups_kept": 0, "lookups_restarted": 0, "lookups_late": 0}}}
```

| Field | Unit | Kind | Meaning | Worth a look when |
|---|---|---|---|---|
| `server.version`, `server.numerics` | text | fixed | The build, as `--version` prints it, and the first 16 characters of the fingerprint of the sources that decide a result's bits; the disk cache adopts entries only of its own fingerprint, or under `--disk-cache-adopt proved` another's, unproved | two servers of one deployment differ |
| `server.uptime_s` | seconds | now | Since the server started | it is small and you did not restart it |
| `server.model`, `server.context_tokens`, `server.devices` | text, tokens, names | fixed | The model file's name, the context length the file gives, and the devices it runs on | |
| `server.kv_tokens` | tokens | fixed | The KV pool every request and kept conversation shares (`--kv-tokens`, or what the devices' memory gave) | |
| `server.cache_type_k`, `server.cache_type_v` | names | fixed | The KV cache types the model keeps (`--cache-type-k`, `--cache-type-v`, or the default it settled on) | |
| `server.threads` | threads | fixed | The CPU's workers (`--threads`); 0 where no layer runs on the CPU | |
| `server.load_mode` | name | fixed | The load mode asked for (`--load-mode`): `auto`, `mapped` or `direct` | |
| `server.request_tokens` | tokens | fixed | What one request may hold, also `/v1/models`' `context_length`: the smallest of `--ctx-size`, the model's context and the pool | |
| `precision` | | fixed | The activation precision requested and the one each device runs, with `how` it runs (`native`, `emulated` or `fallback`) | a device shows `fallback` |
| `rope` | factor, tokens | fixed | The rope the model runs (Rope scaling, above): `type` `none` or `yarn`, under YaRN its `factor`, `original` length, `attention_factor`, `beta_fast` and `beta_slow`; the model `context`, whether `--yarn` `forced` it away from what the file `declared`, and the `requested` factor and original length, null without `--yarn` | `forced` is true and you did not mean to force it |
| `topology` | indices, layer ranges, bytes | fixed | The realized `mode` (`single`, `layer`, `tensor`, `staged_tensor`), `tensor_width`, `mixed_roles`, backend `devices`, mixer `stages`, `embedding_members`, `head_members` and per-layer mixer, feed-forward and eligible expert-stream groups. `lookups` lists each lookup table's `layer`, `rows`, `row_bytes`, logical `bytes`, weight `type`, `storage` (`device`, `host` or `file`) and backend `members`. Layer ranges are half-open and device indices refer to this model's backend list. File storage does not report resident host memory. | the actual placement differs from the intended layout |
| `experts` | counts, bytes, ms | placement fixed, `since_start` counters | Where a mixture-of-experts model's experts are (`mode` `device`, `host`, `cache` or `homes`), each device's slots against its experts, and the picks, copies and bytes of prompt and decode rows; null for other models ([SERVER](SERVER.md), Protocol) |
| `requests.now.active` | requests | now | Requests running in passes | it sits at `requests.limits.active` |
| `requests.now.queued` | requests | now | Requests waiting for a place | it stays above 0, or reaches `requests.limits.queued`, where new requests get a 503 |
| `requests.now.paused` | requests | now | Requests paused for want of KV room, waiting to resume; not counted in `queued` | above 0 for long |
| `requests.limits.active`, `.queued` | requests | fixed | `--max-seqs` and `--max-queue` | |
| `requests.live` | | cached on demand | Up to 64 client requests, active first, then paused and queued; `total` counts all, `omitted` counts those past `limit`, and `items` contains the exported records | a growing `omitted` means some waiting requests are not listed |
| `requests.live.sample_elapsed_ms` | milliseconds | monotonic sample | Actual snapshot time since scheduler creation; health requests a refresh at the next natural scheduler round boundary, so repeated polls can return the same sample | derive rates only between samples whose time increased |
| `requests.live.work.prefilled_tokens`, `.generated_tokens` | tokens | cached cumulative totals | The `work.since_start` counters captured at `sample_elapsed_ms`, including completed requests and requests omitted from `items` | use changes over the same snapshot interval as request rates; visible rows need not sum to these totals |
| `requests.live.items[]` | | cached on demand | Opaque server-local string `id`, `phase` (`queued`, `paused`, `prefill` or `generate`), `prompt_tokens`, `reused_tokens`, `prefilled_tokens`, `published_tokens`, `elapsed_ms` since receipt, `queued_ms` (its wait for admission, so far while it waits), `first_token_ms` (from receipt to its first token in whole milliseconds, so 0 before it and for a first token under 1 ms), `inter_token_ms` (its mean gap between tokens since), and `steps`, `verifies`, `drafted` and `kept` (its steps as a reply, those that verified drafts, and the drafts they fed and kept, so tokens a step are `published_tokens` over `steps`); no request text or token IDs | for one ID, live pp/s and tg/s are counter changes times 1000 divided by the sample-time change |
| `requests.since_start.finished` | requests | since start | Clients' requests that were admitted and ended, by any cause, a read-again job not counted; a request is added just after its reply is complete, so a poll right after a reply may not show it yet | |
| `requests.since_start.prompt_tokens`, `.generated_tokens` | tokens | since start | Prompt tokens and generated tokens of those requests | |
| `work.since_start.prefilled_tokens` | tokens | since start | Client prompt rows in successfully retired passes, including recovery re-prefill; excludes cached rows, background jobs, generated-history replay and speculative verification or drafter rows | divide changes by actual elapsed sampling time for live aggregate prompt throughput |
| `work.since_start.generated_tokens` | tokens | since start | Output tokens successfully published to request channels, including the first token and accepted speculative tokens, each once; excludes EOS and rejected drafts | divide changes by actual elapsed sampling time for live aggregate output throughput |
| `requests.since_start.shifts`, `.shifted_tokens` | cuts, tokens | since start | Under `--context-overflow shift`: the prompts cut and the replies' histories cut as they reached the limit, and the tokens those cuts dropped | each shift is a kept window read again; many shifts for few requests means a context too small for the conversations |
| `requests.since_start.unauthorized` | requests | since start | Requests answered 401, sent without a key the server holds | above 0: a client without the key, or a probe at `/v1/health` that should use `/v1/live` |
| `reuse.since_start.forks` | requests | since start | Requests that started from a shared history rather than from nothing | close to 0 for a client that sends conversations |
| `reuse.since_start.tokens` | tokens | since start | Prompt tokens those requests did not have to read | |
| `requests.now.kv_tokens` | tokens | now | The pool the running requests hold or have promised, their prompts, what they generated and the room reserved for them to grow, a block shared with a kept conversation counted once | near `server.kv_tokens` with `pressure` rising: requests are pausing each other |
| `reuse.device.now.entries` | histories | now | Finished or paused conversations kept in device memory, ready to share | |
| `reuse.device.now.kv_tokens` | tokens | now | The pool those kept conversations hold; a request that needs it takes it, oldest first | |
| `reuse.device.now.state_checkpoints` | states | now | Saved conversation states, on a model whose layers keep one | |
| `reuse.host.now.entries` | histories | now | Copies of histories in host memory; message boundaries are counted apart, under `reuse.boundaries` | |
| `reuse.host.now.bytes`, `.limit_bytes` | bytes | now | Host memory the tier holds, in whole slabs of 64 MiB: the copies, the message boundaries' states and histories read back from disk, so it can be above 0 with no entry; and the cap `--host-cache-bytes` set (0 where there is no host cache) | `bytes` at `limit_bytes` is normal; the tier makes room by dropping entries |
| `reuse.host.now.allocated_bytes` | bytes | now, as of the last look, a second old at most | Host memory the tier's slabs take, those holding a copy and those standing idle for the next | far below `limit_bytes` on an idle server: the host has no room for the rest |
| `reuse.host.since_start.yielded_bytes` | bytes | since start | Idle slabs given back because the host fell below the reserve | above 0: the host ran short of memory; size the tier or its neighbours down |
| `reuse.host.since_start.promotions` | histories | since start | Copies of histories brought from host memory back to a device for a request; a message boundary that is used counts under `reuse.boundaries.since_start.hits` | |
| `reuse.host.since_start.bytes_moved` | bytes | since start | Bytes copied between devices and host memory, both ways: copies written back and promoted, and each message boundary's state as it is kept | |
| `reuse.disk.now.entries`, `.segments`, `.states` | files | now | Files on disk, and how many of them hold blocks of a history (segments) and how many a state | |
| `reuse.disk.now.bytes`, `.limit_bytes` | bytes | now | The files' bytes, and the cap `--disk-cache-bytes` set (0 where there is no disk tier) | |
| `reuse.disk.now.in_flight` | operations | now | The write and the reads the disk tier has under way | |
| `reuse.disk.now.ready` | yes or no | now | The store is made, which waits for the model file's digest (about twenty seconds for a 27 GB file not hashed before) | false for long after start |
| `reuse.disk.now.writing` | yes or no | now | The tier has not stopped writing | false after `ready`, with a tier configured: it stopped after a failed write and waits for room |
| `reuse.disk.since_start.hits`, `.bytes_read` | entries, bytes | since start | Entries read back for a request, and their bytes | |
| `reuse.disk.since_start.bytes_written` | bytes | since start | Every finished write's bytes | rising fast with a small cap |
| `reuse.disk.since_start.waits`, `.wait_ms` | requests, milliseconds | since start | Requests that waited for a read, and the time they waited | `wait_ms` grows far faster than `waits` |
| `reuse.disk.since_start.wait_timeouts` | requests | since start | Of those, the ones whose wait reached its bound (the time to compute the rows, or 15 s before a prompt rate is measured), which then computed what the read would have given | rising: reads slower than computing; the disk or its contention is worth a look |
| `reuse.disk.since_start.errors` | operations | since start | Writes and reads that failed | above 0 |
| `reuse.disk.since_start.dropped_for_cap` | entries | since start | Entries deleted to stay under the disk cap | rising: the cap is small for the load |
| `reuse.disk.now.unproved` | entries | now | Another build's entries not yet proved this build's (`--disk-cache-adopt proved`) | |
| `reuse.disk.since_start.proved`, `.disproved` | entries | since start | Such entries a proof made this build's, and those deleted with a build one of whose entries failed its proof | `disproved` above 0: that build's numerics differ |
| `reuse.disk.since_start.refused` | reads | since start | Histories on disk not read back for want of host room or memory, each request reading its prompt instead | above 0: the host tier or the host's memory is short for the conversations kept |
| `reuse.disk.since_start.lost_before_written` | restore points | since start | Histories and message boundaries' states released while no file held them: those host memory gave up room for, and histories that left the devices with no copy made (larger than the host tier, refused the room of copies in use, or with no host memory for the copy); never a copy a newer one of its conversation replaced | rising: the disk is too slow or small for the rate conversations end |
| `reuse.disk.since_start.refused_directories` | directories | since start | Kept directories of another identity this server's start did not adopt (another numerics fingerprint, say); each stays until `--disk-cache-max-age`, for a server of the build that wrote it | above 0 after an update: the next turns compute what those files held |
| `reuse.disk.since_start.room_waits`, `.room_wait_timeouts` | admissions | since start | Requests that waited before admission for a history the host tier cannot hold to be whole on disk before taking its room, or for room to restore a copy from host memory, and those whose wait reached its bound (15 s, or for a write the time waited and its remaining time at its measured rate, 1.5 times and 2 s more, never past recomputing) and went on | `room_wait_timeouts` above 0: rows were lost or computed again, said in the log |
| `reuse.disk.since_start.room_wait_ms`, `.room_wait_longest_ms` | milliseconds | since start | The time those requests waited, in all and the longest | |
| `reuse.boundaries.now.entries`, `.since_start.hits` | states, requests | now, since start | Message boundaries' states held in host memory, and requests that forked one | |
| `reuse.restore.since_start.reads`, `.promotions`, `.copies` | reads, promotions | since start | Each read from disk done and each promotion from host memory once, and the promotions whose copies were seen retired (docs/SERVER.md, What a restore cost) | |
| `reuse.restore.since_start.from_host`, `.from_disk`, `.timeouts` | requests | since start | Restores requests completed from a host copy and from one read back from disk, and waits for a read that reached their bound | rising timeouts: reads slower than recomputing |
| `reuse.restore.since_start.read_ms`, `.slabs_ms`, `.hold_ms`, `.enqueue_ms`, `.copies_ms` and each `_largest_ms` | milliseconds | since start | A read's latency from the store's call until the scheduler took it, its slabs taken, a promotion's wait for the recorders, its copies' enqueue, and its copies until seen retired, in all and the largest; overlapping parts, not a sum | |
| `pressure.since_start.pauses` | pauses | since start | Times a request was paused to give blocks to another | rising: the pool is small for the load (`--kv-tokens`, `--max-seqs`) |
| `pressure.since_start.stalls` | passes | since start | Passes a request sat out, unable to grow | rising with pauses |
| `pressure.since_start.waits` | passes | since start | Of those, the ones whose room waited on a request in flight | |
| `pressure.since_start.recomputed_tokens` | tokens | since start | Rows resumes computed again | the cost of the pauses |
| `pressure.since_start.resumes_taking_history_back` | resumes | since start | Resumes that took their own kept history back whole, computing nothing | |
| `pressure.since_start.turns` | pauses | since start | Of the pauses, those of a request that gave the last room to one that had waited a turn, uncapped requests sharing a pool neither can hold alone | rising: uncapped requests together exceed the shared KV pool (`--kv-tokens`); each turn costs two copies through host memory |
| `pressure.since_start.turns_without_memory` | turns | since start | Turns at the pool's edge kept because the host had no memory for the copy the history would leave, so the request that waits waits for the other's end | rising: the host is short of memory beside the server; the log says each run of them |
| `reread.now.jobs`, `.rows_left` | jobs, rows | now | Read-again jobs running or waiting to start, and the ids they have yet to read | |
| `reread.since_start.jobs`, `.rows`, `.cancelled` | jobs, rows, jobs | since start | Background jobs that read a reply again so the next turn finds it kept, the rows they read, and the jobs that gave way to a request at a pass boundary | |
| `reread.since_start.rows_released` | rows | since start | Rows jobs had read and released as they gave way to a request, where no donor could be kept of them (a job giving way keeps its rows as a donor) | rising with `reuse.moves.since_start.job_lost`: conversations are losing what was read ahead for them |
| `reuse.moves.since_start.<kind>` | moves | since start | The cache's moves between the device, host memory and disk, one field a kind ([SERVER](SERVER.md), The cache's moves) | `job_lost`, `consumed_lost`, `host_lost`, `boundary_lost`, `not_to_host`, `read_refused` or `read_failed` rising: histories are being computed again |
| `reread.since_start.handed` | jobs | since start | Jobs whose rows a request of the same conversation took over when it arrived while the job was reading | |
| `drafting.sources` | list | - | The `--drafter` sources in the order tried, as the flag spells them; empty without a drafter | - |
| `drafting.since_start.drafted`, `.kept` | tokens | since start | Drafted tokens that verifies fed, and the ones they kept; `by_position` has the same by draft position, from 1 | `kept` far below `drafted` |
| `drafting.since_start.own_history.drafted`, `.kept` | tokens | since start | Those of them the requests' own histories gave ahead of a drafter that runs a model | - |
| `drafting.since_start.by_source[]` | drafts | since start | By the acceptance a draft is priced by (`proposer`, `history 8-15`, `history 16-31`, `history 32-127`, `history 128+`), per position from 1: fed, kept and reached (fed with every draft before it kept) | a position fed far less than the one before it while both keep most of what reaches them: drafts held short |
| `drafting.since_start.failed` | drafts | since start | Drafts that failed; each cost its pass the drafts and ended no request, and the log has a line with the reason | above 0 |
| `passes.limit`, `.in_flight` | passes | fixed, now | `--passes` and the passes under way | |
| `passes.sampling_threads` | threads | fixed | Threads that sample beside the scheduler's | |
| `passes.since_start.prompt` | passes | since start | The passes that carried a request's prompt rows | |
| `passes.since_start.continued` | passes | since start | On a pipelined split, the prompt passes formed while the same prompt's pass before them was still in flight, past the first stage, so the prompt's slices run on several stages at once | 0 on a split while prompts are read: each slice waits for the one before it to leave every stage |
| `passes.since_start.rule_replies`, `.rule_chunks`, `.rule_mixed` | passes | since start | Formed while replies and a client's prompt both waited ([SERVER](SERVER.md), The service rule): of replies alone, of one prompt's chunk alone, and of both or two prompts, which on a split the rule never forms | `rule_chunks` 0 while a prompt waits beside replies: the prompt is not being read |
| `passes.since_start.rule_jobs` | passes | since start | Passes of a job's rows alone (a reply or a turn read again), which form only while no reply decodes and no client prompt is read | rising while a reply streams slowly would mean a job is taking its passes |
| `passes.since_start.holds` | count | since start | Times the scheduler's thread stopped every stage's recorder to work on their devices itself: abandoning passes, a stop, and the work outside a pass that has not yet moved to the stages' threads | rising while replies draft steadily: the reply path still stops the recorders |
| `passes.since_start.stage_waits` | count | since start | Times the scheduler's thread waited for work it had queued on a stage's thread or for a device's work to retire: a history's rerun or restore settling before another call on it, a copy to host memory read or released before it has retired, and the disk tier's reads, writes and proofs waiting for their copies | rising while replies draft steadily |
| `passes.since_start.lookups_kept`, `.lookups_restarted`, `.lookups_late` | count | since start | Lookup layers' row reads (an Engram table, a per-layer embedding) read from the file, one a layer a pass, as the layer's stage began: the read begun as the pass was formed `kept`, begun again because the stage's ids differed, or begun only at the stage where none was begun early | `lookups_restarted` or `lookups_late` above zero means a stage waited for rows it could have had read ahead |
| `passes.since_start.paces`, `.idle_paces` | count | since start | Times a stage recording a prompt's chunk in layer groups beside replies paced its next group ([SERVER](SERVER.md), The service rule), and those that found every group it had queued already retired, its devices idle while the host recorded | `idle_paces` a large part of `paces` means the stage's devices run dry between groups |
| `passes.since_start.queued_groups.mean`, `.max` | groups | since start | The layer groups those paces kept queued on the stage's devices, on average and at most: enough device time to cover the host's recording of a replies' stage and one group more, at least two and never past the reply's wait at the stage that the service rule priced ([SERVER](SERVER.md), The service rule) | A mean near `max` with replies stepping slowly means the wait caps the queue; a mean of two means the recording fits within two groups |
| `passes.since_start.urgent_taken`, `.urgent_refused` | count | since start | Replies' passes recorded between two groups of a paced chunk's stage, and the times a replies' pass found a stage recording a chunk and could not go between its groups (its pass not in the replies' scratch, the chunk not paced, or another replies' pass already posted), so it waited for a later round | `urgent_refused` rising with `urgent_taken` near zero means replies wait whole chunk stages |
| `passes.since_start.argmax_rows`, `.argmax_ids`, `.argmax_reads` | rows | since start | Rows drawn as their argmax alone (greedy, no penalty, no log-probabilities, `ignore_eos` allowed), those of them drawn from the id the output device found, and those read back whole because that id was the end token `ignore_eos` masks or the row's largest logit was not finite ([SERVER](SERVER.md), Device argmax) | `argmax_ids` below `argmax_rows` on a GPU: passes that kept their rows on the host |
| `passes.since_start.fed` | passes | since start | Decode passes whose ids the pass before gave on the device ([SERVER](SERVER.md), Fed decode) | 0 on a layer split, with drafts or with `--passes` given |
| `service.stages[].since_start` | passes, milliseconds | since start | Per stage, every pass's stage time as its devices ran it ([SERVER](SERVER.md), The price table): `passes`, those the price table `predicted` and those of them `over_prediction`, `measured_ms`, `predicted_ms` and `error_ms` (the predicted passes' absolute error) in all, and `longest_ms`, the longest stage time, the longest a pass behind it waited; the time split as `recording_ms` (the host recording the stage, a stage's thread or the scheduler's), of it `lookup_wait_ms` (waits for a lookup table's rows) and `sum_wait_ms` (the host in tensor-group sums), and `after_recording_ms` (the devices' time once recording ended), so the rest of `recording_ms` is the host's own work and its waits for a stage's input | `error_ms` far above a few percent of `predicted_ms`: the prices do not hold for the load |
| `service.stages[].recent[]` | | the last 8 | Each of the stage's last passes: `pass` (its formation order), `measured_ms`, `predicted_ms` (0 where not priced), `decode_rows` and `decode_band`, and `chunks` (each prompt slice's row `class`, depth `band` and `rows`) | |
| `service.stages[].prices.decode[]`, `.chunks[]` | rows, milliseconds | since start | The stage's price table: per depth `band` (and for slices per row `class`, named by the least `extent` seen of it), the `rows` measured with each one's forgetting mean `ms` (a decode cell's 0 until its second measure), `last_ms` and `samples` | |
| `service.rows.since_start` | rows | since start | Rows the passes formed carried: `decode` tokens, the `drafts` verifies fed, `recomputed` generated tokens of resumes, `prompt` rows, `reread` rows of jobs, and `prompt_by_band`, the prompt and job rows by depth band (band 0 below 4096 tokens of history, then one band a doubling) | |
| `service.requests.queue_wait_ms`, `.first_token_ms`, `.inter_token_ms` | milliseconds | since start, the last 1024 | Requests' waits for admission and times from receipt to their first token, and the gaps between their tokens (a step's gap spread over the tokens it published): `count` since start and `p50`, `p95`, `p99` and `max` over the last 1024 | `first_token_ms.p99` or `inter_token_ms.p99` rising |
| `service.objective` | tokens a second, milliseconds, passes | the last, since start | The reply objective while prompt work waits ([SERVER](SERVER.md), The service rule): `reply_tokens_per_s`, `max_step_gap_ms`, the `gap_ms` last chosen, and `since_start.met` and `.unmet`, the passes formed while replies and prompt work both waited, by whether the replies' pass left a chunk room, and `.capped`, those whose gap the step gap's maximum bound | `unmet` rising: the replies alone cannot reach the objective, and prompts read only a chunk each wait bound |
| `timing` | milliseconds | since start | With `--timing` only: the means of the rounds' parts, `stage_idle_share` (a fraction of the span for each stage) and `device_bound_rows_per_s` | |

The aggregate `work.since_start` counters are available without `--timing` and advance while requests are still running. Their sampled rates include concurrency and idle time; they are not per-request or per-kernel PP/TG speeds. A long pass contributes prompt rows only at retirement, so a zero change does not establish that the engine was idle. Keep gaps for missing samples or fields, counter decreases and restarts. The completed-request counters under `requests.since_start` remain separate and include reused prompt tokens.

For aggregate and per-request rates over one interval, use `requests.live.work` and `requests.live.items` from the same two snapshots, divided by the change in `sample_elapsed_ms`. Top-level `work.since_start` is read at health-request time and may describe a different interval. Polling does not wake the scheduler: without a later natural round boundary, an older cached snapshot can persist even after work finishes. A repeated timestamp supplies no new rate observation.

The flat field names this reply had before (`prefix_hits`, `host_donors`, `disk_ready`, `drafted` and the rest) are gone, and `docs/SERVER.md` (The grouped `/v1/health`) maps each to its place.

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

`--seqs N` measures batched decode through the server's scheduler without HTTP:
`N` concurrent greedy replies of `--decode-tokens` tokens from the `--prompt-tokens` prompt (or `--file` text),
drafting with `--drafter` where given and reported as `xN tg N @ dP` in aggregate tokens
per second, followed by the fixed-id kernel view `xN tg-forced-batched`.
The KV pool is what the run's sequences take at once, each in whole KV blocks up to the model context: the `N` sequences' prompts and tokens, or the one sequence's depth, prompt or decode and the drafter's verify rows; it is fitted to what the devices hold and backed whole at load.

`--depth N` measures a long context: before every repeat, and outside the
timer, the history is filled with `N` tokens, and `pp` and `tg` then run on
top of it, reported as `pp P @ dN` and `tg G @ d(N+P)`, the protocol reference
bench tools use for the same `-d N`. It takes one sequence.
With `--moe-stream-from N` the depth counts toward a prompt's length, so `pp` at a depth streams once the depth plus `--prompt-tokens` reaches `N`.

`--drafter` and `--draft-max` take the values `generate` takes and draft the `tg` reply as `generate` drafts it; with `--seqs` above 1 a draft model is refused as `serve` refuses it, while `lookup`, `embedded` and sidecar drafters run through the scheduler. The rollback and `draft-phase` views below time an embedded drafter or MTP blocks in the model's own passes, so lookup and a draft model print `bench: rollback and draft-phase skipped`.

`--drafter embedded`, or a file of MTP blocks beside the model, loads the MTP block as `generate` does and runs its cache rows in every pass, and the `tg` reply drafts with it as `generate` does, so `pp` and `tg-forced` show what carrying the block costs prompt and decode; `off`, the default, loads no drafter, and `lookup`, alone or listed, is refused since the run drafts from no history.
It then times a round's rollback, after a mark and a verify of 3 drafts, the history kept at each of the verify's 4 rows: the retract and the decode step after it as completed work up to the step's logits, each repeat taking every position in turn, and gives the median over the repeats of each position less keeping all 4 in the same repeat, whose retract runs nothing, with the middle half of those differences and the median time of the retract call itself on the host, as `bench: rollback keeping K of 4 rows`, beside the step after keeping all and the mark itself, over `--repeats` runs after one more that is not counted; it needs `--decode-tokens` of 5 or more and one sequence, and where the depth, the prompt, the verify's 4 rows and the step after them reach past the model's context it prints `bench: rollback skipped` with that reach instead.
Last it times a draft's two phases at each draft count from 1 to `--draft-max` (3 by default), each as completed work: the chain of that many drafts after the prompt, then, on a mark, the verify of the last pick and that many tokens up to its logits, which are fixed ids and not the chain's drafts, since a row costs the same whatever token it holds.
A count of 0 is the plain step, each repeat takes every count in turn after the same history, and the medians over `--repeats` repeats after one more that is not counted are printed as `bench: draft-phase 0  a step`, with the ids the verifies fed, and `bench: draft-phase K  chain X ms, verify Y ms`, with the verify's time over the step; it needs `--decode-tokens` above `--draft-max` and one sequence, and where the depth, the prompt and the verify's rows reach past the model's context it prints `bench: draft-phase skipped` with that reach instead.
The mark holds the longer of the rollback's 4 rows and `--draft-max` + 1, so the rollback's figures are those of a mark of that size.
A model whose rings hold fewer rows of headroom times draft counts up to that headroom less one.

`--profile`, on a device backend, runs one more prompt run and one more
decode run after the timed runs, each reported on its own as the device
time each kernel spent (`profile pp`, then `profile tg` or
`profile batched tg`, which starts after its sequences' prompts).
On ROCm, `--profile` disables graph replay for the entire benchmark, including the timed repetitions.
To measure normal throughput, run without `--profile`. Add `--verbose` to see how many graphs each repetition launched and built.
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

For matched CPU measurements against the reference runtime, use
`tools/compare_cpu.py --llmx PATH --reference PATH --reference-revision SHA
--model MODEL.gguf --output NEW_DIRECTORY [--threads N] [--rounds N]`.
The driver sets the same thread count for prefill and decode in both arms,
records it, and rejects mismatched results. The default is six threads; the
accepted range is 1-64. See [ASSETS.md](ASSETS.md#matched-external-cpu-benchmark)
for wrapper builds, pinned inputs and measurement scope.


For request consistency checks, `python tools/server_mix_check.py --model MODEL.gguf --text corpus.txt --device cpu --requests 4 --max-seqs 4 --fresh-phases --kv-tokens 8192 --logprobs --cache-type f32` compares requests alone, concurrent and staggered, then against the CLI.
The tool's `--cache-type f16|f32` selects both cache sides for every server and CLI call; omit it to test the runtime default.
`--fresh-phases` starts each capped phase on a fresh server and refuses prefix reuse or pauses, so the pool must hold the requests at once; it cannot be combined with `--uncapped`.
These are validation-tool options; the runtime itself selects sides with `--cache-type-k` and `--cache-type-v`.

## MXFP4 files

MXFP4 GGUF matrices are read-only and execute through the ordinary model commands on the CPU or on Vulkan devices with the required float-preservation and double support. `quantize` still writes only Q8_0 and Q4_0. On Vulkan, F16 uses integer rows and, on integer-tile device profiles, eligible dense integer prompts. Other products use the documented wider F32 path; explicit F32 uses F32 inputs, and BF16 uses rounded inputs. Existing range repair remains. A device missing the required properties refuses the type before loading; format support does not silently select another device. [PRECISION](PRECISION.md) describes the arithmetic contract, and [STATUS](STATUS.md) records the measured performance and any open reference-speed cells.
