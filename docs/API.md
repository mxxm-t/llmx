# The HTTP API of `llmx serve`

This page is the reference for the routes `llmx serve` answers: the fields each takes, its replies and its errors.
Every fact here is read from `src/server/api.hpp` (routes, fields, replies), `src/server/http.hpp` (limits), `src/server/auth.hpp` (keys) and `src/server/scheduler.hpp` (the size of a request).
Starting the server and its flags are in [USAGE](USAGE.md) (`llmx serve`); why it behaves as it does, how it schedules and what it caches, is in [SERVER](SERVER.md).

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
Any other path, and any method a path does not take, is answered 404 `no such route`.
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
| `stop` | string, or array of strings | none | at most 16 texts of at most 256 bytes each; other element types are skipped | all |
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
Each setting's meaning is in [USAGE](USAGE.md) (`llmx serve`, and `generate`'s flags of the same names).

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
Every field is described in [USAGE](USAGE.md#v1health-and-v1live) and [SERVER](SERVER.md) (The grouped `/v1/health`).
`server.request_tokens` is what one request may hold and `server.context_tokens` the model file's context.
While the server loads its model, `/v1/health` answers 503 with `"status": "starting"` and a `startup` object, and every route but `/v1/live` answers 503 `the server is starting`.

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

## Errors

The native routes (and `/v1/tokenize`, `/v1/detokenize`, `/v1/health`, `/v1/models`, whatever the path's family) answer `{"error": "message"}`.
The compatible routes answer `{"error": {"message": "...", "type": "invalid_request_error"}}`, and a 401 on them has `"type": "authentication_error"` and `"code": "invalid_api_key"`.

| Status | Raised by |
|---|---|
| 400 | a body that is not one JSON object; a field of the wrong type or outside its range; a refused field (Routes above); an unreadable message, tool, image or template variable; a conversation the template raises on; a prompt the tokenizer cannot encode; `max_tokens` below 1 on a native route; a malformed request head, or a client that leaves before the body is whole |
| 401 | no key, or a key the server does not hold |
| 404 | a path or method the server has no route for |
| 408 | a head not whole within 15 s, or a body not within 30 s plus 4 s for each MiB it announces |
| 413 | a body past 64 MiB; a prompt that does not fit beside its reply (`the prompt is N tokens and asks for M more, and a request may hold L`, or for an uncapped request what a request without `max_tokens` is given), unless `--context-overflow shift` cuts it; images that cannot fit |
| 415 | a body not sent as `application/json` under `--no-auth` |
| 431 | a head past 64 KiB |
| 500 | the server's own failure: the fixed message `the server failed to answer the request`, the cause on stderr |
| 503 | the queue holds `--max-queue` requests; more connections than `--max-seqs` plus `--max-queue` plus 16 are waiting for their request (`too many connections`); the server is starting; no thread for the connection |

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
