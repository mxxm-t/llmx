# The HTTP API of `llmx serve`

This page is the reference for the routes `llmx serve` answers: the fields each takes, its replies and its errors.
Every fact here is read from `src/server/api.hpp` (routes, fields, replies), `src/server/http.hpp` (limits), `src/server/auth.hpp` (keys) and `src/server/scheduler.hpp` (the size of a request).
Starting the server and its flags are in [CLI](CLI.md) (`llmx serve`); why it behaves as it does, how it schedules and what it caches, is in [SERVER](SERVER.md).

## Routes

| Route | Reads | Gives |
|---|---|---|
| `POST /v1/generate` | a prompt text | the native reply: text, ids, finish |
| `POST /v1/chat` | messages, rendered by the model's chat template | the native reply |
| `POST /v1/tokenize` | a text, or messages | the prompt's ids and their count |
| `POST /v1/detokenize` | token ids | their text |
| `GET /v1/health` | | the server's counters, grouped |
| `GET /v1/live` | | `{"status": "ok"}` |
| `GET /v1/models` | | the model list the OpenAI clients read |
| `POST /v1/chat/completions` | messages | the OpenAI chat completion |
| `POST /v1/completions` | a prompt text | the OpenAI text completion |

The last two are the compatible routes, the first two the native ones.
Every connection carries one request and is closed after its reply (`Connection: close`).
A request body is one JSON object; `Content-Type: application/json` is required under `--no-auth` (Authentication, below).
Any other path is answered 404 `no such route`, and a path asked with a method it does not take is answered 405 with an `Allow` header naming the one it takes.
Errors take the shape of the route's family (Errors, below).

## Sampling fields

The generating routes (`/v1/generate`, `/v1/chat`, `/v1/chat/completions`, `/v1/completions`) share these fields.
A field that is absent takes its default.
A numeric, integer or boolean field sent as `null` is refused with 400, as `temperature must be a number of at least 0`; `stop`, `stream`, `stream_options`, `logprobs` and `top_logprobs` read `null` as absent.
A value outside its range is refused with 400, naming the field and the range; the CLI's flags take the same ranges and defaults (`infer::Sampling`).

| Field | Type | Default | Range | Routes |
|---|---|---|---|---|
| `max_tokens` | integer | 64 native, none on the compatible routes | at least 1; the compatible routes also take -1 | all |
| `max_completion_tokens` | integer | | as `max_tokens`, read only where `max_tokens` is absent | compatible |
| `temperature` | number | 0.8 | at least 0; 0 is greedy | all |
| `top_k` | integer | 40 | 0 to 2147483647; 0 keeps every token; the compatible routes also take -1 as 0 | all |
| `top_p` | number | 0.95 | 0 to 1 | all |
| `min_p` | number | 0 | 0 to 1 | all |
| `penalty` | number | 1 | at least 1; 1 is none | all |
| `repetition_penalty` | number | | as `penalty`, read only where `penalty` is absent | compatible |
| `presence_penalty` | number | 0 | -2 to 2 | all |
| `frequency_penalty` | number | 0 | -2 to 2 | all |
| `seed` | integer | none | 0 to 18446744073709549568 (the largest double below 2^64); the compatible routes also take -1 as no seed | all |
| `stop` | string, or array of strings | none | at most 16 texts of at most 256 bytes each; any other type, or an element that is not a string, is refused with 400 | all |
| `ignore_eos` | boolean | false | `true` or `false`; the end-of-text token is never drawn | all |
| `stream` | boolean | false | any value other than `true` reads as false | all |
| `stream_options` | object | | `{"include_usage": true}` adds a usage chunk to a stream; other members are ignored | compatible |
| `logprobs` | boolean, or integer on `/v1/completions` | false | `/v1/completions`: a count of 0 to 20 | all |
| `top_logprobs` | integer | 0 | 0 to 20; needs `logprobs` true | all but `/v1/completions` |
| `n` | integer | 1 | only 1 | compatible |

The compatible routes take the standard names beside llmx's own (`top_k`, `min_p`, `penalty`, `seed`, `ignore_eos`).
A request that sends no sampling field samples with llmx's defaults, not the OpenAI API's: `temperature` 0.8 where the API's is 1, `top_k` 40 and `top_p` 0.95.
Send `temperature`, `top_p` and `"top_k": 0` to sample the full distribution.
`max_tokens` rules: a native request with a value below 1 is refused with 400 (`server: max_tokens must be positive`); a compatible request that leaves it out, or sends -1, is uncapped and runs to the end of text or to what the request may hold (Limits, below).
Each setting's meaning is in [CLI](CLI.md) (`llmx serve`, and `generate`'s flags of the same names).

## Messages and templates

`/v1/chat`, `/v1/chat/completions` and `/v1/tokenize` with `messages` render the model's chat template over the messages.

| Field | Type | Notes |
|---|---|---|
| `messages` | non-empty array | each `{"role": string, "content", ...}` |
| `messages[].role` | string | `developer` is rendered as `system` |
| `messages[].content` | string, or array of parts | a part is `{"type": "text", "text": string}` or `{"type": "image_url", "image_url": {"url": string, "detail": "auto"}}`; null or absent only in an assistant message that carries `tool_calls` |
| `messages[].reasoning_content` | string or null | an assistant message's reasoning, taken as sent; where absent or null it is split from the content as `chat` splits its own replies |
| `messages[].tool_calls` | array | assistant messages only: `[{"id", "type": "function", "function": {"name", "arguments"}}]`; `arguments` is JSON text, an object in it reaching the template as an object |
| `messages[].tool_call_id`, `messages[].name` | string | a tool result's call id and name |
| `chat_template_kwargs` | object | booleans, numbers, strings or null, set as template variables; a whole number is an int and another a float, and a whole number of 2^53 or more is refused; `messages`, `tools`, `documents`, `add_generation_prompt`, `bos_token` and `eos_token` are refused |
| `reasoning_effort` | string | sets the template variable of that name; refused where the template reads none, and where `chat_template_kwargs` gives another value; the template refuses a value it does not take |
| `tools`, `tool_choice`, `parallel_tool_calls` | | Tool calls, below |

A conversation the template raises on is refused with 400 and the template's message.
A model whose template the renderer refuses stops `serve` before it serves.
`/v1/generate` and `/v1/completions` take `prompt` instead: a non-empty string, which `/v1/completions` also takes as an array of exactly one string; several prompts are refused.
On a model that reads images, a text that holds the template's image placeholder is refused, since only an image part gives one.
No route adds a start or end token to a prompt.

## `POST /v1/generate` and `POST /v1/chat`

Request: the sampling fields, and `prompt` (`/v1/generate`) or `messages` with the template fields (`/v1/chat`, which also takes `tools`).

```sh
curl -H 'Content-Type: application/json' -H "Authorization: Bearer $KEY" \
  -d '{"prompt":"The capital of France is","max_tokens":16,"temperature":0}' http://127.0.0.1:8080/v1/generate
```

Whole reply, status 200:

| Field | Type | Meaning |
|---|---|---|
| `text` | string | the reply's text, the stop text included |
| `ids` | array of integers | the sampled token ids |
| `finish` | string | `eos`, `stop` (a stop text, or the first call closing under `parallel_tool_calls` false) or `length` |
| `prompt_tokens` | integer | the prompt's length in tokens |
| `reused_tokens` | integer | the prompt's tokens read from a kept history rather than computed |
| `tokens` | integer | the tokens generated |
| `context` | object | Context object, below |
| `logprobs` | array | with `logprobs` true: the log-probability of each sampled token, `null` for minus infinity |
| `top_logprobs` | array | with `top_logprobs` above 0: per position, `[{"id", "logprob"}, ...]` |

Streamed (`"stream": true`, `text/event-stream`): one `data:` line per token, `{"id": N, "text": "..."}` with `logprob` and, when asked, `top_logprobs` beside them, a character split across tokens held until it is whole; then `data: {"done": true, "finish": "...", "tokens": N, "context": {...}}` and `data: [DONE]`.
A stream whose pass fails ends with one `data: {"error": "..."}` event, without `[DONE]`, since the 200 head has gone out.
`/v1/chat` keeps the reply's text whole: reasoning and tool calls stay in `text` as the model wrote them.

## `POST /v1/tokenize` and `POST /v1/detokenize`

Both run on the connection's thread without the scheduler, so they answer while the queue is full.

| Route | Request | Reply |
|---|---|---|
| `/v1/tokenize` | `{"text": string}`, or `{"messages": [...]}` with the template fields and, where the server has `--mmproj`, images | `{"tokens": [ids], "count": n}` |
| `/v1/detokenize` | `{"tokens": [ids]}`, each a whole number from 0 to the vocabulary size less one | `{"text": string}` |

`text` is tokenized as it is, with no template, and the text of a special token reads as that token.
`messages` are rendered as `/v1/chat` renders them, so the ids are what a chat request reads.
Each image is counted by the rows its size gives and is not encoded.

`add_special` is not read.
A text past what a request may hold is counted, not refused.
400 for: a body that is not a JSON object; `text` that is not a string; `text` with `messages`, or neither; a text the tokenizer cannot encode; a token id that is not in the vocabulary.
Each byte of a detokenized text that starts no UTF-8 character is replaced by U+FFFD, as in a reply.

```sh
curl -H 'Content-Type: application/json' -H "Authorization: Bearer $KEY" -d '{"text":"The capital of France is"}' http://127.0.0.1:8080/v1/tokenize
```

## `GET /v1/health` and `GET /v1/live`

`/v1/live` answers `{"status": "ok"}` from the HTTP layer without a key and without asking the scheduler, during the start too.
`/v1/health` needs a key and reads the scheduler's counters under its lock, so a reply may wait up to the time of one stage; poll it with a longer timeout.
Its groups (`server`, `topology`, `experts`, `precision`, `rope`, `requests`, `work`, `reuse`, `pressure`, `reread`, `drafting`, `passes`, `service`, and `timing` under `--timing`) give what is true now (`now`) beside what has counted since the start (`since_start`).
Every field is described in (The health reply in full, below) and [SERVER](SERVER.md) (The grouped `/v1/health`).
`server.request_tokens` is what one request may hold and `server.context_tokens` the model file's context.
While the server loads its model, `/v1/health` answers 503 with `"status": "starting"` and a `startup` object, and every route but `/v1/live` answers 503 `the server is starting`.

### The health reply in full

`GET /v1/live` answers `{"status": "ok"}` from the HTTP layer without asking the scheduler, for a liveness probe that must not wait.
`GET /v1/health` reads the scheduler's counters, which takes its lock, so a reply can wait up to the time of a stage; poll it with a timeout longer than that.
The server listens before it loads its model: while it starts, `/v1/health` answers 503 with `"status": "starting"` and a `startup` object of the phases it has reached, their seconds and the weights' bytes read, `/v1/live` answers 200 and every other route 503; once it serves, `startup` stays with every phase done.
Its groups put what is true now under `now` and counters that rise from zero at start under `since_start`, which leave out the start's own warm-up ([SERVER](SERVER.md#warm-up)), with the unit in the name (`_bytes`, `_tokens`, `_ms`, `_s`).
A server without a disk tier or a drafter still prints the fields, as zeros, `false` and an empty list.

A real reply, from `llmx serve Qwen3-0.6B-Q8_0.gguf --no-auth --threads 4 --host-cache-bytes 1g --disk-cache-bytes 4g --disk-cache-dir C:\llmx-kv --disk-cache-floor 1g --drafter lookup` after two chat turns, the second starting from the first's 384 cached tokens (AMD Ryzen 7 5800X, llmx 0.3.0, 2026-12-14).
Only the `topology.layers` and `service.stages[].recent` lists are cut, to their first entries, where `...` stands.

```
{"status": "ok",
 "server": {"version": "0.3.0+gbd8fc268eec5", "numerics": "d4d1aa5a35f57577", "uptime_s": 12, "model": "Qwen3-0.6B-Q8_0.gguf", "context_tokens": 40960, "request_tokens": 40960, "kv_tokens": 40960, "cache_type_k": "f16", "cache_type_v": "f16", "threads": 4, "load_mode": "auto", "devices": ["cpu"]},
 "startup": {"started_unix": 1797234488, "elapsed_s": 0.292895, "phase": "ready", "phases": [{"name": "devices", "state": "done", "seconds": 8.01e-05}, {"name": "metadata", "state": "done", "seconds": 0.1326643}, {"name": "fit", "state": "done", "seconds": 0.0009801}, {"name": "allocate", "state": "done", "seconds": 0.027792}, {"name": "weights", "state": "done", "seconds": 0.121, "bytes_done": 633495552, "bytes_total": 633495552, "bytes_per_s": 5235500429, "files": []}, {"name": "ready", "state": "done", "seconds": 0.0103253}]},
 "topology": {"mode": "single", "mixed_roles": false, "tensor_width": 1, "devices": [{"index": 0, "name": "cpu", "used": true, "member": 0}], "stages": [{"index": 0, "first_layer": 0, "end_layer": 28, "members": [0]}], "embedding_members": [0], "head_members": [0], "layers": [{"index": 0, "mixer_members": [0], "ffn_members": [0], "routed": false, "expert_stream": null}, {"index": 1, "mixer_members": [0], "ffn_members": [0], "routed": false, "expert_stream": null}, ...], "lookups": []},
 "experts": null,
 "precision": {"requested": "auto", "declared": "bf16", "effective": "f16", "devices": [{"device": "cpu", "how": "native", "paths": "block-int16 (Q4/Q5/Q6/MXFP4 decode, wide K-quant and routed Q4/Q5/Q6 prompts), f16 (F8_E4M3), f32 (other products, routers)", "effective": "f16"}]},
 "rope": {"type": "none", "context": 40960, "forced": false, "declared": {"type": "none"}, "requested": null},
 "requests": {"now": {"active": 0, "queued": 0, "paused": 0, "kv_tokens": 0}, "limits": {"active": 16, "queued": 64}, "since_start": {"finished": 2, "prompt_tokens": 764, "generated_tokens": 72, "unauthorized": 0, "shifts": 0, "shifted_tokens": 0}, "live": {"sample_elapsed_ms": 3327, "limit": 64, "total": 0, "omitted": 0, "work": {"prefilled_tokens": 355, "generated_tokens": 36}, "items": []}},
 "work": {"since_start": {"prefilled_tokens": 380, "generated_tokens": 72}},
 "reuse": {"since_start": {"forks": 1, "tokens": 384},
           "device": {"now": {"entries": 3, "state_checkpoints": 0, "kv_tokens": 512}},
           "host": {"now": {"entries": 0, "bytes": 0, "limit_bytes": 1073741824, "allocated_bytes": 1073741824}, "since_start": {"promotions": 0, "yielded_bytes": 0, "bytes_moved": 0}},
           "disk": {"now": {"entries": 0, "segments": 0, "states": 0, "bytes": 0, "limit_bytes": 4294967296, "unproved": 0, "in_flight": 0, "ready": true, "writing": true, "digest": {"state": "cached", "file": "", "bytes_done": 0, "bytes_total": 639446688, "bytes_per_s": 0, "seconds": 0}, "adopt": {"state": "done", "entries": 0}}, "since_start": {"hits": 0, "bytes_read": 0, "bytes_written": 0, "waits": 0, "wait_timeouts": 0, "wait_ms": 0, "errors": 0, "refused": 0, "dropped_for_cap": 0, "proved": 0, "disproved": 0, "lost_before_written": 0, "refused_directories": 0, "room_waits": 0, "room_wait_timeouts": 0, "room_wait_ms": 0, "room_wait_longest_ms": 0}},
           "boundaries": {"now": {"entries": 0}, "since_start": {"hits": 0}},
           "misses": {"since_start": 0, "last": null},
           "scans": {"since_start": 9},
           "restore": {"since_start": {"reads": 0, "promotions": 0, "copies": 0, "from_host": 0, "from_disk": 0, "timeouts": 0, "read_ms": 0, "read_largest_ms": 0, "slabs_ms": 0, "slabs_largest_ms": 0, "hold_ms": 0, "hold_largest_ms": 0, "enqueue_ms": 0, "enqueue_largest_ms": 0, "copies_ms": 0, "copies_largest_ms": 0}},
           "moves": {"since_start": {"parked": 3, "consumed": 0, "forked": 3, "promoted": 0, "promote_failed": 0, "to_host": 0, "not_to_host": 0, "host_dropped": 0, "host_lost": 0, "boundary_kept": 0, "boundary_not_kept": 0, "boundary_dropped": 0, "boundary_lost": 0, "job_started": 2, "job_done": 2, "job_gave_way": 0, "job_lost": 0, "job_handed": 0, "job_not_handed": 0, "read_started": 0, "read_done": 0, "read_refused": 0, "read_failed": 0, "write_started": 0, "write_whole": 0, "write_failed": 0, "disk_removed": 0, "consumed_lost": 0}}},
 "pressure": {"since_start": {"pauses": 0, "stalls": 0, "waits": 0, "recomputed_tokens": 0, "resumes_taking_history_back": 0, "turns": 0, "turns_without_memory": 0}},
 "reread": {"now": {"jobs": 0, "rows_left": 0}, "since_start": {"jobs": 2, "rows": 128, "cancelled": 0, "handed": 0, "rows_released": 0}},
 "drafting": {"sources": ["lookup"], "since_start": {"drafted": 28, "kept": 11, "failed": 0, "by_position": [{"position": 1, "drafted": 10, "kept": 5}, {"position": 2, "drafted": 10, "kept": 4}, {"position": 3, "drafted": 8, "kept": 2}], "by_source": [{"source": "proposer", "by_position": [[10, 5, 10], [10, 4, 5], [8, 2, 3]]}, {"source": "history 8-15", "by_position": []}, {"source": "history 16-31", "by_position": []}, {"source": "history 32-127", "by_position": []}, {"source": "history 128+", "by_position": []}], "own_history": {"drafted": 0, "kept": 0}}},
 "passes": {"limit": 1, "in_flight": 0, "sampling_threads": 4, "since_start": {"prompt": 3, "continued": 0, "rule_replies": 0, "rule_chunks": 0, "rule_mixed": 0, "rule_jobs": 1, "holds": 0, "stage_waits": 0, "lookups_kept": 0, "lookups_restarted": 0, "lookups_late": 0, "paces": 0, "idle_paces": 0, "queued_groups": {"mean": 0, "max": 0}, "urgent_taken": 0, "urgent_refused": 0, "argmax_rows": 91, "argmax_ids": 0, "argmax_reads": 0, "fed": 0}},
 "service": {"stages": [{"since_start": {"passes": 64, "predicted": 60, "over_prediction": 29, "measured_ms": 4215, "predicted_ms": 3851, "error_ms": 1574, "longest_ms": 1473.347, "recording_ms": 4215, "lookup_wait_ms": 0, "sum_wait_ms": 0, "after_recording_ms": 0}, "recent": [{"pass": 57, "measured_ms": 28.6428, "predicted_ms": 32.638817, "decode_rows": 1, "decode_band": 0, "chunks": []}, ...], "prices": {"decode": [{"band": 0, "rows": [1, 3, 4], "ms": [29.511095, 0, 62.96156], "last_ms": [29.4483, 53.0383, 64.3585], "samples": [51, 2, 8]}], "chunks": [{"class": 0, "extent": 256, "band": 0, "rows": [32, 128, 368], "ms": [166.1782, 581.2786, 1473.347], "last_ms": [166.1782, 581.2786, 1473.347], "samples": [1, 1, 1]}]}}], "rows": {"since_start": {"decode": 61, "drafts": 28, "recomputed": 0, "prompt": 380, "reread": 128, "prompt_by_band": [508]}}, "requests": {"queue_wait_ms": {"count": 2, "p50": 0.0438, "p95": 589.055, "p99": 589.055, "max": 589.055}, "first_token_ms": {"count": 2, "p50": 755.7313, "p95": 1473.9062, "p99": 1473.9062, "max": 1473.9062}, "inter_token_ms": {"count": 70, "p50": 27.0443, "p95": 52.5174, "p99": 78.9254, "max": 78.9254}}, "objective": {"reply_tokens_per_s": 8, "max_step_gap_ms": 500, "gap_ms": 0, "since_start": {"met": 0, "unmet": 0, "capped": 0}}}}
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
| `rope` | factor, tokens | fixed | The rope the model runs (CLI.md, Rope scaling): `type` `none` or `yarn`, under YaRN its `factor`, `original` length, `attention_factor`, `beta_fast` and `beta_slow`; the model `context`, whether `--yarn` `forced` it away from what the file `declared`, and the `requested` factor and original length, null without `--yarn` | `forced` is true and you did not mean to force it |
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
| `service.stages[].recent[]` | | the last 8 | Each of the stage's last passes: `pass` (its formation order), `measured_ms`, `predicted_ms` (0 where not priced), `decode_rows` and `decode_band`, `verify` where the pass verified drafts, and `chunks` (each prompt slice's row `class`, depth `band` and `rows`) | |
| `service.stages[].prices.decode[]`, `.chunks[]` | rows, milliseconds | since start | The stage's price table: per depth `band` (and for slices per row `class`, named by the least `extent` seen of it), `verify` on the bands of passes that verified drafts, the `rows` measured with each one's forgetting mean `ms` (a decode cell's 0 until its second measure), `last_ms` and `samples` | |
| `service.rows.since_start` | rows | since start | Rows the passes formed carried: `decode` tokens, the `drafts` verifies fed, `recomputed` generated tokens of resumes, `prompt` rows, `reread` rows of jobs, and `prompt_by_band`, the prompt and job rows by depth band (band 0 below 4096 tokens of history, then one band a doubling) | |
| `service.requests.queue_wait_ms`, `.first_token_ms`, `.inter_token_ms` | milliseconds | since start, the last 1024 | Requests' waits for admission and times from receipt to their first token, and the gaps between their tokens (a step's gap spread over the tokens it published): `count` since start and `p50`, `p95`, `p99` and `max` over the last 1024 | `first_token_ms.p99` or `inter_token_ms.p99` rising |
| `service.objective` | tokens a second, milliseconds, passes | the last, since start | The reply objective while prompt work waits ([SERVER](SERVER.md), The service rule): `reply_tokens_per_s`, `max_step_gap_ms`, the `gap_ms` last chosen, and `since_start.met` and `.unmet`, the passes formed while replies and prompt work both waited, by whether the replies' pass left a chunk room, and `.capped`, those whose gap the step gap's maximum bound | `unmet` rising: the replies alone cannot reach the objective, and prompts read only a chunk each wait bound |
| `timing` | milliseconds | since start | With `--timing` only: the means of the rounds' parts, `stage_idle_share` (a fraction of the span for each stage) and `device_bound_rows_per_s` | |

The aggregate `work.since_start` counters are available without `--timing` and advance while requests are still running.
Their sampled rates include concurrency and idle time; they are not per-request or per-kernel PP/TG speeds.
A long pass contributes prompt rows only at retirement, so a zero change does not establish that the engine was idle.
Keep gaps for missing samples or fields, counter decreases and restarts.
The completed-request counters under `requests.since_start` remain separate and include reused prompt tokens.

For aggregate and per-request rates over one interval, use `requests.live.work` and `requests.live.items` from the same two snapshots, divided by the change in `sample_elapsed_ms`.
Top-level `work.since_start` is read at health-request time and may describe a different interval.
Polling does not wake the scheduler: without a later natural round boundary, an older cached snapshot can persist even after work finishes.
A repeated timestamp supplies no new rate observation.

The flat field names this reply had before (`prefix_hits`, `host_donors`, `disk_ready`, `drafted` and the rest) are gone, and `docs/SERVER.md` (The grouped `/v1/health`) maps each to its place.

## `GET /v1/models`

`{"object": "list", "data": [{"id", "object": "model", "created", "owned_by": "llmx", "context_length", "vocab"}]}`, one entry.
`id` is the model file's name, which the clients send back as `model` (the field is otherwise ignored).
`context_length` is what one request may hold on this server, prompt and reply, the smaller of `--ctx-size` and the positions the model covers, which clients size a conversation by.
`vocab` is the vocabulary size.

## `POST /v1/chat/completions` and `POST /v1/completions`

Request: the sampling fields and `messages` with the template fields (chat completions), or `prompt` (completions).
Chat completions also takes `tools`, `tool_choice` and `parallel_tool_calls`.

```sh
curl -H 'Content-Type: application/json' -H "Authorization: Bearer $KEY" \
  -d '{"model":"llmx","messages":[{"role":"user","content":"Hello"}],"max_tokens":32}' http://127.0.0.1:8080/v1/chat/completions
```

Fields the routes refuse, rather than ignore, with 400 naming the field:

| Field | Refused unless |
|---|---|
| `tools` | on chat completions it is checked as Tool calls says; on completions only an empty array is taken |
| `tool_choice` | `"auto"` or `"none"` on chat completions, `"none"` on completions |
| `response_format` | `{"type": "text"}` |
| `logit_bias` | an empty object |
| `best_of` | 1 |
| `echo` | false |
| `suffix` | absent |
| `reasoning_effort` | not sent on completions |
| `n` | 1 |
| `prompt` | one string, not an array of several (completions) |

A refused field sent as `null` counts as absent, except `n`.
`user`, `metadata`, `store`, `service_tier`, `parallel_tool_calls` on completions, `model`, `add_special` and `stream_options` members other than `include_usage` are accepted and ignored.

Whole reply, status 200 (chat completions; completions has `"object": "text_completion"` and `choices[0].text` in place of `message`):

| Field | Meaning |
|---|---|
| `id`, `object`, `created`, `model` | `cmpl-...` request id; `chat.completion` or `text_completion`; the server's start time; the model's name |
| `choices[0].message` | `{"role": "assistant", "reasoning_content"?, "content", "tool_calls"?}`; `reasoning_content` only where the reply reasoned, `content` null where the reply is calls alone |
| `choices[0].finish_reason` | `stop` (end of text or a stop text), `length`, or `tool_calls` |
| `choices[0].logprobs` | only when asked: Log-probabilities, below |
| `usage` | `{"prompt_tokens", "completion_tokens", "total_tokens", "prompt_tokens_details": {"cached_tokens"}}`; a stop text's tokens count |
| `context` | Context object, below |
| `timings` | `cache_n`, `prompt_n`, `prompt_ms`, `prompt_per_second`, `predicted_n`, `predicted_ms`, `predicted_per_second`, `queued_ms`, `prepared_ms`, `steps`, `verifies`, `drafted`, `kept`, `pass_ms` |

A stop text is left out of the reply's text and of a stream; the tokens that wrote it stay in `usage`, the log-probabilities and `text_offset`.
`reasoning_content` is the text up to the first `</think>` where the template left the reply inside an open `<think>` or the reply opened one, and a reply cut off while it reasons is all `reasoning_content`.

## Streaming

`"stream": true` answers `200` with `Content-Type: text/event-stream` and chunked transfer, with one `data:` line per event, each followed by a blank line.
On the compatible routes the events are:

| Event | Holds |
|---|---|
| first chunk | `chat.completion.chunk` with `delta` `{"role": "assistant", "content": ...}`; on completions a `text_completion` chunk |
| a chunk per token | `delta` `{"content": "..."}`, `{"reasoning_content": "..."}` or `{"tool_calls": [...]}`; `text` on completions; `logprobs` where asked; a token whose text a stop text holds back sends no chunk |
| last chunk | `delta` `{}`, `finish_reason`, and `timings` |
| usage chunk | with `stream_options.include_usage`: `choices: []`, `usage` and `context` |
| `data: [DONE]` | the end |

A stream whose pass fails ends with one `data:` event of the error in the route's shape, without `[DONE]`.
The native stream is described with `/v1/generate`.
A character that tokens split is held until its bytes are whole, and a byte that starts no UTF-8 character is replaced by U+FFFD.
A client that does not read within 30 s, or closes its connection, is dropped and its request cancelled.

## Log-probabilities

`logprobs` true with `top_logprobs` k (0 to 20), or on `/v1/completions` `logprobs` k.
Each value is the log-softmax of the model's logits at that position, before the penalties, temperature, top-k and top-p.

| Route | Shape |
|---|---|
| `/v1/generate`, `/v1/chat` | `logprobs: [v, ...]` beside `ids`; `top_logprobs: [[{"id", "logprob"}, ...], ...]`; minus infinity is `null` |
| `/v1/chat/completions` | `choices[0].logprobs.content`: per token `{"token", "logprob", "bytes", "top_logprobs"}`, beside a null `refusal` |
| `/v1/completions` | `choices[0].logprobs`: `tokens`, `token_logprobs`, `top_logprobs` (a map from text to value, the sampled token included), `text_offset` |

On the compatible routes a value below -9999, and minus infinity, is written -9999.
A token that splits a character is written `bytes:\xe2\x80`.
A streamed chunk carries its own token's.

## Tool calls

`/v1/chat` and `/v1/chat/completions` take `tools`: function tools, `[{"type": "function", "function": {"name": string, "description": string, "parameters": object}}]`.
`tool_choice` is `"auto"` (the default), which gives the tools to the template, or `"none"`, the request without tools.
`parallel_tool_calls` false ends a reply at its first call's close: one call on chat completions, and on `/v1/chat` the text up to the token that closes the call, with `finish` `stop`.

On chat completions the calls come as `message.tool_calls` (`[{"id": "call_...", "type": "function", "function": {"name", "arguments"}}]`, `arguments` JSON text) with `finish_reason` `tool_calls`; a stream gives `delta.tool_calls` pieces, a call's first with `index`, `id`, `type` and name, the later with `index` and more of `arguments`.
The calls are read in the format the template writes; a block that does not open as a call stays in the content.
Refused with 400: `tool_choice` `"required"`, one naming a function, or any value but `"auto"` and `"none"`; `parallel_tool_calls` that is not a boolean; tools not in the form above; `function.strict` true; tools for a template that writes no tool calls.
See [SERVER](SERVER.md) (Tool calls) for the formats.

## Images

A server started with `--mmproj` reads images in the content parts of messages on `/v1/chat` and `/v1/chat/completions`, and counts them in `/v1/tokenize` (see [VISION](VISION.md), section 6).
An image's `url` must be a `data:` URL of `image/png` or `image/jpeg` in strict base64, at most 20 MiB decoded, the format taken from its first bytes.
`http`, `https` and `file` URLs are not fetched, and `detail` other than absent, null or `auto` is refused.
Refused with 400: a server without `--mmproj`, images on a route that reads none, a part that is not a text or image part, a bad URL or an image the decoder refuses.
Refused with 413: images that cannot fit what one request may hold, by their fewest tokens or as they are decoded.

## Context object

Every generating reply, and a usage chunk or the final event of a stream, carries `context`: `{"tokens", "limit"}`, the rows the request holds and what it may hold.
Under `--context-overflow shift`, where a prompt or reply was cut, it adds `dropped_messages` (chat routes), `dropped_tokens`, `at_marker` and `reply_shifts`.
See [SERVER](SERVER.md) (A prompt larger than the context).

## Authentication

Every route but `/v1/live` needs `Authorization: Bearer KEY`, with a key from the file `--api-key-file PATH` names (one key a line, at least 16 printable ASCII characters, blank lines and `#` lines skipped), or the server runs with `--no-auth` and admits every client.
`serve` does not start without one of the two.
A request without a key the server holds is answered 401 as soon as its head is read, before its body, with `WWW-Authenticate: Bearer realm="llmx"` (and `error="invalid_token"` where a token was given); `/v1/health` counts them as `requests.since_start.unauthorized`.
Under `--no-auth` a request with a body must send `Content-Type: application/json`, or it is answered 415.
The server has no TLS; put a reverse proxy in front of one that faces a network.

## What the routes do

On the last two an absent `max_tokens`, or `-1`, means no cap, as the standard has it: the reply runs to the model's end of text or to what the request may hold.
Such a request reserves its prompt and grows its reservation as it generates, so uncapped requests run side by side.
When the KV pool runs out, cached prefixes are dropped first, then uncapped requests admitted after the one that must grow are paused, the latest first.
Each resumes from its history once there is room, taking its cache back whole if nothing needed it meanwhile and otherwise recomputing what it lost the way it was first computed, so its reply is the one it gives never paused.

Room goes by first admission: a request that still cannot grow waits a pass with its cache as it is rather than pausing itself.
Paused requests resume oldest first and do not count against `--max-queue`, and new requests are admitted once none paused for another's growth is left.
Uncapped requests that share the last room in turns stand in one line with the queue, so a new request is admitted at the next change of turn if it fits.
A capped request reserves its whole reach up front and is never paused.

The compatible routes also return a `timings` object beside `usage`, in the fields clients that display speed read: `prompt_n` and `cache_n` (prompt tokens prefilled and reused), `prompt_ms`, `prompt_per_second`, `predicted_n`, `predicted_ms`, `predicted_per_second`, `queued_ms` and `prepared_ms`.
`prepared_ms` is the time from reading the request to its submission (the chat template's render, the tokenizer and a cut under `--context-overflow shift`).
The object also gives the request's passes: `steps` without drafts, `verifies` with the drafts they fed and kept (`drafted`, `kept`) and `pass_ms`, the mean time between its passes after the first token.
Each finished request logs one line on stderr, whose time to first token counts from the request's reading, its parts preparing and queued given before it, and which gives the same passes after its rate (docs/SERVER.md, The request line).
The native routes keep a default of 64.
A `seed` of `-1`, which clients send for a random one, is taken on these two routes as no seed and sampled as a request without one is; the native routes refuse it as any other seed below 0.

The last two are the shape the OpenAI clients speak, so a UI, an SDK or a script written for any such server connects to `llmx serve` unchanged: it lists `/v1/models`, sends the `id` it finds there as the model and streams `/v1/chat/completions`.
Streamed, each `data:` line is a chunk whose first delta carries the role, the last carries `finish_reason` (`stop` for the end of text or a stop string, `length` for the token limit), a usage chunk follows when asked for, then `data: [DONE]`.
A message's content is a string or an array of `{"type": "text", "text"}` and `{"type": "image_url", "image_url": {"url"}}` parts, or null or left out in an assistant message that carries `tool_calls`, which renders as an empty content beside its calls (docs/SERVER.md, Tool calls); other parts are refused with 400 in the clients' error shape, `{"error": {"message", "type"}}`.

An image is read on `/v1/chat` and `/v1/chat/completions`, and counted by `/v1/tokenize`, by a server started with `--mmproj` (docs/VISION.md, section 6).
Its URL must be a `data:` URL of `image/png` or `image/jpeg` in strict base64, at most 20 MiB decoded, the format taken from the first bytes.
`http`, `https` and `file` URLs are not fetched, and `image_url.detail` other than absent or `auto` is refused, since `--image-max-tokens` bounds the tokens of each resized image.
A request's images must fit what a request may hold in tokens: when their count at the fewest tokens an image takes passes it, or their tokens pass it as they are decoded, the request is refused with 413 and the numbers before the rest are decoded.

Each image is decoded, resized and hashed on the request's connection and encoded by the scheduler where a pass reads it, the times logged.
Its rows take the place of its pad token as the CLI's `--image` places them, so a request gives the ids and log-probabilities the same prompt gives alone.
A follow-up turn of the same image reuses the history past it, and another image, even of the same size, reuses nothing from its first row on.
A cut under `--context-overflow shift` drops a message with its images.

The role `developer` is rendered as `system`.
Both chat routes take `tools`, function tools as the compatible API declares them (`{"type": "function", "function": {"name", "description", "parameters"}}`), and `tool_choice`, `"auto"` by default, which gives the tools to the model's chat template, or `"none"`, which is the request without them.
On `/v1/chat/completions` a reply's tool calls come as `tool_calls`, `[{"id", "type": "function", "function": {"name", "arguments"}}]`, the arguments a JSON text, with a null `content` where the reply has no text and `finish_reason` `tool_calls`.
A stream gives them as `delta.tool_calls` pieces, a call's first with its `index`, `id` and name, the later ones with its `index` and more of its arguments.
`/v1/chat` keeps the reply's text whole, the calls in it as the model wrote them.

The calls are read in the format the template writes: a JSON object or a function with its parameters in `<tool_call>` (the Qwen2.5 and Qwen3 templates, and the Qwen3-Coder and Qwen 3.5 to 3.8 ones).
Inkling-2-Mini's template writes a JSON object in a call segment after `<|content_invoke_tool_json|>`, and its reasoning segments are the reasoning.
DeepSeek-V4.1-Flash-1214's writes DeepSeek's DSML calls block, one block of invokes with a parameter per argument.
A block that does not open as a call stays in the content as written.
`parallel_tool_calls` false ends a reply at its first call's close, on both chat routes: one call on `/v1/chat/completions`, and on `/v1/chat` the text up to the token that closes it, with `finish` `stop`.
Refused with 400: `tool_choice` `"required"` or naming a function (they need constrained decoding), `function.strict` true, tools in another form, and tools for a model whose template writes no tool calls.

On both chat routes an assistant message may carry its reasoning in `reasoning_content`, a string or null.
An assistant message may carry the calls it made as the compatible chat API writes them, `tool_calls`: `[{"id", "type": "function", "function": {"name", "arguments"}}]`, its content then null or absent if it has none, and any message a `name` and a tool result the `tool_call_id` it answers, so a client's conversation after tool calls is answered rather than refused.
Arguments given as JSON text that holds an object reach the template as that object, as the newer Qwen templates need them, and any other text as itself; a call in another form, `tool_calls` on another role, and a `tool_call_id` or `name` that is not a string are refused with 400.

A message with a `reasoning_content` string is taken as sent.
An assistant message without one, or with null, is kept as `chat` keeps its own replies: under a template that reads `reasoning_content` and does not split a reply at `</think>` itself, such as the Qwen 3.8 ones, the text after its last `</think>` becomes the content and the reasoning before it `reasoning_content`, and under every other template it is rendered whole, as sent.
So a conversation renders as it does in `chat`, and a model sees earlier reasoning as its template expects it whether a client sends it inline or in `reasoning_content`.
A conversation the model's template raises on, such as one without a user message for the Qwen 3.5 templates, is refused with 400 and the template's message.

`/v1/chat/completions` gives a reply's reasoning apart from its answer, as reasoning models' replies are shown.
When the template leaves the reply inside an open `<think>`, as the Qwen 3.5 templates do, or the reply opens one itself, as Qwen3's do, the text up to the first `</think>` is `reasoning_content` and the rest `content`, whole and in each streamed delta.
A reply cut off while it reasons is all `reasoning_content`, and one that opens no `<think>` is all `content`, as written.
`/v1/chat` keeps the text whole.
While idle the server reads such a reply again for the next turn as its client sends it back: with its `reasoning_content` unless the conversation's assistant turns all came back without one, so under a template that renders earlier reasoning, as the Qwen 3.8 one does, a client that leaves the reasoning out reads its first reply's content again once.

`chat_template_kwargs`, an object of booleans, numbers, strings or null, sets template variables on the chat routes and `/v1/tokenize`, a number written whole as an int and any other as a float, as transformers passes them.
A whole number of 2^53 or more is refused with 400.
`{"enable_thinking": false}` makes the Qwen templates close the `<think>` in the prompt, so the model answers without reasoning.
A name the render sets itself (`messages`, `tools`, `documents`, `add_generation_prompt`, `bos_token`, `eos_token`) is refused with 400.

`reasoning_effort`, a string, on the chat routes and `/v1/tokenize` sets the template variable of that name as `chat_template_kwargs` would: the Qwen 3.8 templates take `xhigh` (their default), `medium` and `low` and refuse any other value with their own message.
The Qwen4 template takes `xhigh`, `high` (its default), `low` and `off` and refuses any other value, `medium` among them, with its own message, as it does in HF.
It is refused with 400 where the model's chat template reads no reasoning effort, and where `chat_template_kwargs` gives `reasoning_effort` another value.
A model whose template the renderer refuses is refused as `serve` starts, before it serves.

A stream whose pass fails ends with one `data:` event holding the error in that shape, without `data: [DONE]`, since its 200 head has gone out.
The native routes carry what the shape cannot: token ids and the `eos` finish.

A sampling field takes the range the CLI's flag for it takes, and a value outside is refused with 400 (API, Sampling fields).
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

The compatible routes refuse with 400, in the clients' error shape and naming the field, a request whose field llmx cannot honour, rather than ignoring it.
These are, on `/v1/completions`, `tools` other than an empty list and `tool_choice` other than `"none"`, and on the chat routes what tool calling cannot honour (below).
Also refused are `response_format` other than `{"type": "text"}`, `logit_bias` other than an empty object, `best_of` other than 1, `echo` true, `suffix`, `reasoning_effort` on `/v1/completions`, `n` other than 1, and a `prompt` array of more than one entry on `/v1/completions`.
A field with a harmless default is accepted and ignored: `user`, `metadata`, `store`, `service_tier`, `parallel_tool_calls` on `/v1/completions`, `model` and `stream_options` other than `include_usage`.

Every generating route gives log-probabilities when asked, at most 20 of the most likely tokens a position: `"logprobs": true` with `"top_logprobs": k` on `/v1/generate`, `/v1/chat` and `/v1/chat/completions`, and `"logprobs": k` on `/v1/completions`, as the compatible APIs take them.
Each value is the log-softmax of the model's logits for that position, before the penalty, the temperature, top-k and top-p, written as the shortest decimal that reads back as the same 32-bit float.
Each route's shape for them is in [API](API.md) (Log-probabilities).
The values cost a pass over the vocabulary per token, so they are computed only for a request that asks, and a reply that does not ask is unchanged.

With `"stream": true` the reply is `text/event-stream`: one `data:` line per token holding its id and text (a character split across tokens is held until complete), then `data: {"done": true, "finish": ..., "tokens": N}` and `data: [DONE]`.
A stream whose pass fails ends with one `data:` event holding the error in the native shape, `{"error": "..."}`, in place of the `done` event and without `data: [DONE]`.

`/v1/tokenize` gives the ids `llmx tokenize` prints for `text`, the ids a prompt of that text reads: no chat template is applied, and the text of a special token such as `<|im_start|>` reads as that token.
With `messages` in place of `text`, as `/v1/chat` takes them, the model's chat template renders them first, the assistant's header included and an assistant message's `reasoning_content` read as the chat routes read it, so the ids are the ones a chat request with those messages reads, and a conversation the template raises on is refused with 400 as there.
No start or end token is added, since no route adds one to a prompt, so `add_special`, which clients of other servers send true to count one, is not read.
Neither route waits in the queue, and a text past the context is counted rather than refused.
`/v1/detokenize` gives the text `llmx detokenize` prints for the ids, with each byte that starts no UTF-8 character replaced by U+FFFD as in a reply, so the `ids` of a whole reply give back its `text`.
A body that is not a JSON object, a `text` that is not a string, both `text` and `messages` or neither, a text the tokenizer cannot encode, as the generating routes refuse it, and a token id that is not a whole number within the vocabulary are refused with 400, and a body past 64 MiB with 413, in the native error shape.

## Errors

The native routes (and `/v1/tokenize`, `/v1/detokenize`, `/v1/health`, `/v1/models`, whatever the path's family) answer `{"error": "message"}`.
The compatible routes answer `{"error": {"message": "...", "type": "invalid_request_error"}}`, and a 401 on them has `"type": "authentication_error"` and `"code": "invalid_api_key"`.

| Status | Raised by |
|---|---|
| 400 | a body that is not one JSON object; a field of the wrong type or outside its range; a refused field (Routes above); an unreadable message, tool, image or template variable; a conversation the template raises on; a prompt the tokenizer cannot encode; `max_tokens` below 1 on a native route; a malformed request head, or a client that leaves before the body is whole |
| 401 | no key, or a key the server does not hold |
| 404 | a path the server has no route for |
| 405 | a path the server has, asked with a method it does not take; `Allow` names the one it takes |
| 408 | a head not whole within 15 s, or a body not within 30 s plus 4 s for each MiB it announces |
| 413 | a body past 64 MiB; a prompt that does not fit beside its reply (`the prompt is N tokens and asks for M more, and a request may hold L`, or for an uncapped request what a request without `max_tokens` is given), unless `--context-overflow shift` cuts it; images that cannot fit |
| 415 | a body not sent as `application/json` under `--no-auth` |
| 431 | a head past 64 KiB |
| 500 | the server's own failure: the fixed message `the server failed to answer the request`, the cause on stderr |
| 503 | the queue holds `--max-queue` requests; more connections than `--max-seqs` plus `--max-queue` plus 16 are waiting for their request (`too many connections`, in the error shape of the path the request line names within 100 ms, else the native one); the server is starting; no thread for the connection |

A refusal made before the request is read in full (401, 408, 413, 415, 431, 503) is followed by the connection draining what the client still sends for up to 2 s, so a client that sends before it reads gets the status.

## Limits

| Limit | Value | Set by |
|---|---|---|
| a request body | 64 MiB | fixed |
| a request head | 64 KiB, within 15 s | fixed |
| a body's time | 30 s and 4 s a MiB | fixed |
| a write the client does not read | 30 s | fixed |
| tokens one request may hold, prompt and reply | the smaller of `--ctx-size` and the model's positions, as `/v1/models` `context_length` | `--ctx-size` |
| an uncapped reply's reserved room, where the prompt is cut | an eighth of that | fixed |
| requests running, and waiting | `--max-seqs`, `--max-queue` | flags |
| connections held before their request is with the scheduler | `--max-seqs` + `--max-queue` + 16 | flags |
| stop texts | 16 of at most 256 bytes | fixed |
| `top_logprobs` or completions `logprobs` | 20 | fixed |
| an image | 20 MiB decoded, `data:` URL only | fixed |
| log-probability on the compatible routes | not below -9999 | fixed |
