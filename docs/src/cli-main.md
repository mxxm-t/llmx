# `src/cli/main.cpp` - CLI dispatcher

`open_model` writes the resolved dtype to stderr, and serving passes that same record to its configuration for health reporting. Interactive verbose output shows each device's kernel paths in a `Kernels` field. Selection stays in placement. Shared execution options parse `--dtype auto|f16|bf16|f32|int8` once for all model commands and pass it to placement. Missing, invalid and repeated values are usage errors. Auto selects the preferred common native policy, F16 on the current CPU, Vulkan and ROCm backends. Explicit BF16 uses emulation where supported and reports F32 fallback on a device that cannot emulate it; the CLI does not implement either conversion or fallback.
`--yarn F` and `--yarn-original-ctx N` are read the same way into `ExecOptions::yarn` and `yarn_original`, a factor not above 1 and a length of 0 refused as usage errors and the length without the factor refused by `exec_specs`; `open_model` passes them as `PlacementRequest::rope` ([rope](model-rope.md)), to every model it opens, a draft model included, and prints the policy's `rope:` line after the dtype record where YaRN is on.

What the model commands share, `ExecOptions` and `open_model` among it, is in [model_command](cli-model_command.md).

As process 1 of a container, `main` sets a handler for SIGTERM and SIGINT that exits with 128 plus the signal, since Linux gives process 1 no default action for them; anywhere else the default action stays, and `serve` sets its own handler while it serves.

Thin command-line entry point. Only argument parsing and glue live here; format
logic is in `format/`, quantization in `quant/`, inference in `inference/`, and
the model in `model/`.

Interactive presentation uses [the console formatter](cli-console.md) per
output stream. `open_model` updates one live loading row from the same
callback as the redirected progress records and leaves a weight transfer
summary when the load succeeds. `generate` streams its text as
before and displays its timings together on terminal stdout. On terminal
stderr the prompt rate appears as soon as prefill finishes. Model and
synthetic benchmarks format their existing measurements as terminal tables.
A batched benchmark consumes the scheduler's completion event silently on a
terminal unless verbose output is requested. Redirected stderr keeps each
request record. Request errors still reach the caller through the request.
The server uses the same completion callback to print preparation time, pass
counts and any draft, pause or restore details. It reads the request counters
synchronously before the callback returns.

Commands and their entry points:

- `--help` / `-h`: grouped command overview. Every command also accepts either
  spelling as its sole argument, for a focused page with options, defaults and
  an example. Help returns before opening a model or creating a backend;
  positional text in `tokenize`, `logits` and `perplexity` remains text.
  `print_usage(command, out)` writes the overview or a command's page to the
  stream it is given and returns false for a name that is no command. It buffers
  the page so option descriptions start in column 30 and wrapped help lines stay
  within 80 ASCII columns.
  Each default it prints comes from its owner: the sampling settings from `infer::Sampling{}`, the execution flags from `ExecOptions{}`, `--ubatch` from `infer::kDefaultUbatch` and `infer::kCachedUbatch`, the cache types from `infer::ModelOptions{}`, the server's from `server::Config{}`, and `pull`'s from `hub::PullOptions{}`, `hub::max_parallel_streams` and `hub::cache_in_home`.
  The defaults only the CLI has are named once, beside the readers, and the parsers start from them too: `kLogitsTop` for `logits --top`, `kChatSystem` for `chat --system`, `kQuantType` for `quantize` without a type, and `BenchNumbers` for `bench`'s sizes, counts and repeats.
- `--version` / `-V` prints the release version and build revision without loading a model. Extra arguments are a usage error.
- Usage errors: a command line a command cannot take throws `UsageError`, and `main` prints that command's page on stderr (the overview for `--help` or `--version` followed by anything), then `error:` and the reason, and returns 2.
  This covers a missing or extra argument, an unknown flag, a flag without its value, a number out of form or range and the refusals below, for every command, `serve` and `pull` included.
  An unknown command prints `unknown command:` and returns 2, bare `llmx` prints the overview on stdout and returns 1, and any other error prints `error:` and returns 1.
- `long_spelling` and `print_usage` share `kOptionSpellings`. The table lists each option's long and short forms, legacy spellings and command scope. For example, `-n` means `--decode-tokens` on `bench` and `--max-tokens` on `generate` and `chat`. The parser keeps the user's spelling for diagnostics. See the [complete list](../CLI.md#option-reference).
- `GivenFlags`: the flags one command line gives, recorded by each command's loop once the flag's branch has read it (`take`), with whether the branch read a value, so a second value for a flag, in the same spelling or its other one, is a usage error rather than overwriting the first.
  A switch given again changes nothing and is taken, and `--cpu-moe` and `--n-cpu-moe` are refused together, since `--cpu-moe` is `--n-cpu-moe` for every routed layer.
  `spelling` gives the spelling a line used for a flag, empty when it gave none, which is how `perplexity` refuses `--threads-batch` with `--per-token`.
- Readers: `flag_value` takes the value after a flag and refuses a flag at the end of the line.
  `nonempty_value` also refuses an empty value, for the flags whose empty value would read as the flag not given: `--stop`, `--then-ids`, `--layer-shares`, `bench --model`, `pull --file` and `pull --cache-dir`.
  `--stop` refuses a text longer than `infer::Sampling::stop_bytes`, the length the server's `stop` takes.
  An empty `--system` stays an empty system message.
  `int_arg(argc, argv, i, flag, lo, hi)` reads a decimal whole number through `whole_number` (digits only, read by `std::from_chars`, so no space, sign, base prefix, fraction or trailing character), and `float_arg` a decimal number of digits, a point and an exponent (no infinity, NaN or hexadecimal form); each refuses a value outside `lo` to `hi`, which defaults to the type's largest.
  Every numeric flag reads through them, or through `count_arg` below for a count of tokens, with its range: `--threads` from 0 (automatic) and `-tb` from 0 (the `--threads` count), `--ubatch`, `-n`, `--top`, `--last`, `--max-seqs`, `--max-queue`, `--passes`, `serve --ctx-size`, `--chunks`, `--iters`, `--p`, `--n`, `--r` and `--seqs` from 1, `--port` 0 to 65535 (0 asks the system for a free port), `pull --parallel` 1 to `hub::max_parallel_streams`, `perplexity --ctx-size` from `infer::kMinPerplexityWindow` (2), which `infer::perplexity` refuses below, `--size` from 32, `--depth`, `--n-cpu-moe`, `--moe-stream-from` and `--state-checkpoints` from 0, `--temp`, `--topk`, `--topp`, `--penalty`, `--presence-penalty`, `--frequency-penalty` and `--min-p` within the ranges `infer::Sampling` holds beside its defaults (`Sampling::temp_range` and the others), and `--seed` as a decimal unsigned 64-bit value.
- Numbers with a unit: `scaled_number` is the one reader of a number followed by a suffix, over a table of `Unit`s, in exact digit arithmetic, so a decimal fraction is taken only after a suffix and only when it scales to a whole number.
  `bytes_arg` reads `--host-cache-bytes`, `--disk-cache-bytes` and `--disk-cache-floor` over b, k, m, g and t with their kb and kib forms, powers of 1024 and any case, refusing a value past 64 bits (past `size_t` for the host cache) as too large.
  `serve_auth` builds the server's `server::Auth` from `--api-key-file` and `--no-auth` after the device flags are checked, one of the two required and both refused together, a bad key a usage error naming the flag, a missing file the error a missing model gives, and prints the key file's warning where other users can read it.
  `count_arg` reads the counts of tokens (`-n`, both `--ctx-size`, `--kv-tokens`, `--ubatch`, `--moe-stream-from`, `--last`, bench `--p`, `--n` and `--depth`) over k (1024) and m (1048576) in any case, inside the flag's range.
  `seconds_arg` reads `--disk-cache-max-age` over s, m, h and d in lowercase, with no fraction, since `M` and `m` would differ.
- `token_ids(text, vocab_size)`: ids separated by commas or any whitespace, any other character refused, and each id compared with the vocabulary while it is still 64 bits wide, so an id past 2^32 is refused rather than narrowed into range.
  `detokenize` and `logits --then-ids` read their ids through it.
- `read_text_file(path, command)`: a file's bytes as they are, opened by its UTF-8 path, the refusal naming the command.
  `text_arg` takes the text `logits` and `perplexity` score right after the model, inline or as `--file <path>` (`-f`), and `no_second_text` refuses a `--file` among the flags after it.
- `pull`: parse repository/quant, revision, explicit file, cache and stream count;
  pass HF credentials to `hub::pull`, render status on stderr and print the
  verified model path on stdout. See [Hub acquisition](hub.md).

- `quantize` / `dequantize`: the dispatch in `main` checks the argument count, and `cmd_quantize` maps the type name, `kQuantType` when omitted, through `format::quant_type_of`, a name quantize does not write being a usage error with exit status 2 before any file is opened.
  Those are the CLI's two checks; `cmd_quantize` and `cmd_dequantize` then call `format::quantize_raw` and `format::dequantize_to_raw`, which check the tensors and files themselves (see [format-raw_convert](format-raw_convert.md)).
- `info`: `cmd_info` (dump metadata + tensor list), each tensor's type named by the storage metadata, whether or not execution supports it.
- `tokenize` / `detokenize`: `cmd_tokenize` / `cmd_detokenize`.
- `info`, `tokenize` and `detokenize` read the file's headers alone (`gguf::read_gguf`): they map no tensor data, so they neither read the payload nor hold the file.
- `perplexity`: `cmd_perplexity` loads and tokenizes inline or `-f/--file` UTF-8 text (`text_arg`, `read_text_file`), then delegates scoring to `infer::perplexity`.
  `-c/--ctx-size` chooses window size; `--chunks` limits windows; `--per-token` scores one token at a time instead of in batched passes.
  The `context size` it prints is the window `infer::perplexity` scored with (`PerplexityResult::context`), so the CLI does not work the default out again.
  Batched scoring selects `--threads-batch` / `-tb`, falling back to `--threads` for an omitted or zero override; per-token scoring uses `--threads` and refuses `-tb`.
  `--verbose` reports the selected phase and actual count on stderr, and on stdout, before the totals, a `chunk K: scored N, mean NLL X` line for each window from `PerplexityResult::windows`, so two builds can be compared window by window.
  See `inference-perplexity.md`.
- `logits`: `cmd_logits` (top-N next-token logits; this is what the correctness
  gate compares against a full-precision reference, since sampled text hides
  everything except argmax flips).
  Its positions go through `Model::score` or `prefill`, the batched passes a prompt takes, or with `--per-token` one at a time through `Model::step`, the decode path, whose rows `--last` prints as they come.
  The top N are ranked by `infer::top_logprobs` ([logprobs](inference-logprobs.md)), the list the server's log-probabilities take, a tie going to the lower id, and printed as raw logits.
  It takes its text inline or from `--file <path>` (`-f`) right after the model, as `perplexity` does, and appends the `--then-ids` file's ids.
  `open_logits` opens the model and makes that prompt: the file's ids are counted before the load and checked against the model's vocabulary after it, and without an image the fit budgets the prompt's tokens and those ids (`prompt_history`) rather than the whole context.
- `generate`: `cmd_generate` (`prefill_turn`, then `infer::generate`; prints `pp:`/`tg:` timings).
  `--chat`, read for `generate` and `logits`, passes the text through `chat_ids`: one user message rendered by the opened model's `chat::ChatFormat` with the generation prompt and no system message, as the server's chat routes render it, so a refused template stops the command there.
  `--mmproj`, `--image` and `--image-max-tokens`, read for `generate` and `logits` into `Images` (`images_flag`), which refuses them apart from each other or without `--chat` (`Images::check`): `Images::read` reads the files before the model is opened, a drafting turn and `--per-token` taking the images as any other, and `image_turn` opens the encoder (`infer::open_vision`) at the model's dtype and makes the prompt (`infer::image_prompt`), `chat_ids` rendering the images as parts before the text, its runs handed to `prefill_turn` and `Model::score` ([media](inference-media.md)).
  `serve` reads `--mmproj` and `--image-max-tokens` alone, opens the encoder after the model and gives it to the server with its identity (`vision_identity`: the file's SHA-256, cached under the disk tier's directory where a disk tier is given, else read once at start).
  `--ignore-eos`, read for `generate` and `chat`, sets `Sampling::ignore_eos`, so the sampler never draws the end-of-text token.
  `--stop`, read for `generate` and `chat`, may be given up to `Sampling::stop_texts` times, each adding one text to `Sampling::stop` (`with_stop`); `GivenFlags` lets it repeat.
  `--drafter` and `--draft-max`, read for `generate`, `chat` and `serve` into `infer::spec::Drafts` ([drafts](inference-drafts.md); `drafts_flag`; `serve` takes at most a pass's 63 drafts, the others 1023; `check_drafts` refuses `--draft-max` without a drafter, for `bench` too), give `infer::generate` a request's drafting (`Drafts::drafting`, over the prompt or the conversation the turn continues) with the lookup proposer or, for `embedded`, the model's own drafter (`drafter_sources` reads the value as a list of sources in the order tried, refusing each rule of it where the line is read, and `Drafts::lookup_first` says whether lookup stands ahead of a model drafter), which `open_model` loads (`PlacementRequest::drafter`) and `attach_drafts` wraps once the model is open (`Drafts::attach`), and `open_model` a mark of `--draft-max` + 1 rows for it (`Drafts::mark_rows`); `off` gives neither ([spec](inference-spec.md)). `serve` gives the scheduler the proposer and `--draft-max` (`server::Config::proposer`, `draft_max`), `/v1/health` the sources (`drafter_sources`) and its start line, after the checkpoints, their spelling, and `server::load_shape` marks for as many of its `--max-seqs` requests as can draft in one pass (`server::draft_marks`), past the first fitted only into the room the budget and the checkpoints leave (`infer::PlacementRequest::fit_marks`). `generate --verbose` prints the drafts kept and fed at each draft position after the ids, and for a proposer that feeds its verify on the device the verifies it fed so (`verifies fed on the device:`). `bench --model --drafter embedded` loads the drafter and runs its rows in every pass, drafting nothing.
  `serve` refuses its disk flags while `--disk-cache-bytes` is 0, and `serve_loaded` a `--state-checkpoints` above 0 on a model that keeps no state, before the drafter attaches.
  `serve_loaded` reports the cache types, CPU threads and load mode, as `/v1/health` gives them. On a terminal the server prints the listening address before loading and announces readiness from the callback after the server publishes its routes. `Drafts::attach` opens a draft model with automatic lookup storage.
  `--drafter PATH` names a drafter file beside the model (`Drafts::file`), which `open_model` hands the loader (`infer::load_model`'s `drafter_file`): MTP blocks it holds draft as the embedded drafter does, in every command that takes one, `bench` included; a draft model is opened by `attach_drafts`, through the opener `Drafts::attach` calls, on the same devices once the model has taken its room, with one checkpoint slot for a model that keeps a state, and drafts in `generate` and `chat` (`infer::spec::DraftModel`), while `serve` and `bench` refuse it by name.
- `chat`: `cmd_chat` (interactive loop using the opened model's chat format, whose refusal it raises before the first turn, each turn a `prefill_turn` of what the cache does not hold, then `infer::generate`, the reply recorded through `chat::ChatFormat::assistant`).
  On a model that keeps a recurrent state it opens two checkpoint slots, keeps each turn's state at the last whole block of the conversation rendered without the generation prompt, and where the next prompt does not continue the history retracts to that checkpoint (`Model::retract`) when its rows took the class the new prompt computes them in, resetting otherwise.
  Tracks the exact IDs fed into the model separately from message text.
  Prefills an exact-prefix extension; a changed, shortened or identical prompt retracts to a compatible recurrent-state checkpoint within its shared prefix, resetting where none can be reused, then prefills the remaining rows to obtain valid next-token logits.
  A returned stop token may not yet be cached, and EOS is supplied by the next rendered transcript rather than appended unconditionally.
  These are single-sequence semantics.
- `bench`: `cmd_bench` and `cmd_bench_model`, in [bench](cli-bench.md).
- `exec_flag`: the execution flags every model command takes, read in one place: `--device`, `--layer-shares`, `--tensor-width`, `--n-cpu-moe`, `--cpu-moe`, `--moe-stream-from`, `--threads`, `--ubatch`, `--kv-tokens`, the cache types, `--load-mode` and `--lookup-storage`. A cache type is checked and written in its one spelling as it is read (`cache_type_arg`, through `backend::kv_type_of` and `backend::kv_type_name`), as are load mode (`load_mode_arg`) and lookup-storage policy (`lookup_storage_arg`, through `infer::lookup_storage_of` and `infer::lookup_storage_name`); an empty or unknown name is a usage error before any model file is read.
  `--kernels default|generic` sets `ExecOptions::generic_kernels`, which `open_model` hands every backend it makes through `Backend::generic_kernels`.
  The lookup policy applies only to architecture-declared immutable lookup tables: `device` keeps the whole table on the devices, `file` reads each pass's rows from the model file, and `auto` takes device where it fits beside the fitted KV budget, else file ([place](model-place.md)).
  Its `batch_threads` switch adds `--threads-batch` (`-tb`), which `generate`, `chat` and `perplexity` turn on, the same switch `print_usage` lists the flag by, so the commands that do not read it refuse it as an unknown flag.
  Each command's branch refuses what it would otherwise ignore or overwrite: `bench` without `--model` the flags only a model run reads, and `bench --model` `--size` and `--iters`, and `bench` also refuses `--depth` with more than one sequence and a `--size` that is not a multiple of 32; `generate` `--system` and a second prompt; `chat` any positional argument, since its messages come from stdin; and `perplexity --per-token` `--threads-batch`, which only batched passes read.
- `serve`: parses host, port, sequence and queue limits, the passes in
  flight (`--passes`), `--timing`, what a request may hold (`--ctx-size`, refused past the model's context once the file is read) and the KV budget
  (`--kv-tokens`, without which `PlacementRequest::kv_auto` fills the devices), `--ubatch`, `--threads`, `--device`, `--layer-shares`,
  the experts' placement (`--n-cpu-moe`, `--cpu-moe`, `--moe-stream-from`),
  the cache types and `--load-mode`, then runs `server::serve` (see [server](server.md)).
  It raises the refusal of the opened model's `chat::ChatFormat` before the listener opens, then hands the format to the server.
  The sequence and queue limits and `--passes` are refused below 1 here, the one place they are checked; the scheduler refuses `--passes` above 1 on a placement that is not pipelined, which only the placed model tells.
  `serve_loaded` asks the load for the passes as the slots the fit counts handoff buffers for and the logits rows the scheduler keeps for them (`server::load_shape`), the devices listed when `--passes` is not given, since a pipelined split keeps a pass per stage and has at most that many, and with `--timing` `open_model` makes every device one that times its work.
  The placement fits the KV budget to the devices and backs it whole at load for every command (`fitted_kv` in `model/place.hpp`), so the budget the server prints is the one it holds; without `--kv-tokens` a server asks for every block the devices hold (`PlacementRequest::kv_auto`).
  The model's name is its file name, read as UTF-8 as the loader reads the path (`u8path`, `u8string`), so on Windows it does not pass through the system code page.

`--verbose` reports each phase's actual worker count on stderr.
`bench` retains the backend's automatic count for zero or omitted threads, and without `--model` prints that resolved count on stdout.

Generate/chat render the loading progress on stderr when attached to a terminal or when verbose, and `serve` always does. Terminals use `cli::TransferLine` and redirected logs use `progress_bar`.
`serve` listens before it opens the model (`cmd_serve`), its startup record (`server::Startup`) fed by `open_model`'s watch and a failed load recorded before the error goes on, and the rest of it, from the model to the routes, runs in `serve_loaded` ([SERVER](../SERVER.md), Startup).
The progress counts the weight payload. In `mapped`, the transfer precedes allocation, and in `auto` and `direct`, placement and allocation come before the transfer. Redirected progress starts with `Reading model metadata...` and prints `Preparing model...` once the transfer completes.
They show processing before prefill and generating before sampling.
`emit_text` writes and flushes inference text chunks to stdout; the caller appends a newline per reply.

`cmd_route_profile` opens the model with a `RouteCounter`'s hook in `ExecOptions::routes`, runs the text in windows and writes the profile ([route_profile](inference-route_profile.md)); `--expert-profile` reaches the loader as `PlacementRequest::expert_profile`.

The synthetic bench's model comes from `infer::synthetic_model`
(`model/arch/registry.hpp`). Also holds `print_usage`. See `docs/CLI.md` for
the full command reference.
