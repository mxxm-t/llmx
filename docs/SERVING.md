# Serving an API

`llmx serve` runs one model as an HTTP server that speaks the OpenAI API.
Chat UIs, editors, agents and the OpenAI SDKs connect to it unchanged.
It serves many users at once and keeps their conversations, so a follow-up message does not read the whole chat again.

This page covers starting a server, sending requests, the common setups, watching it run and fixing problems.
Every route and field is in [API](API.md); every flag is in [CLI](CLI.md).

## Start a server

For a quick test on your own machine:

```sh
llmx serve model.gguf --device vulkan:0 --no-auth
```

The server listens on `http://127.0.0.1:8080/v1`, which only this machine can reach.
`--no-auth` lets any client in, so use it only for local tests.

For anything else, give the server a key file:

```sh
openssl rand -base64 24 > keys.txt            # one key per line, at least 16 characters
llmx serve model.gguf --device vulkan:0 --api-key-file keys.txt
```

Clients then send `Authorization: Bearer KEY`.
Lines starting with `#` are comments, so you can label keys by user.

To reach the server from other machines, add `--host 0.0.0.0`.
The server has no HTTPS: put a reverse proxy (nginx, Caddy) in front of it when it faces a network.

## Send a request

With curl:

```sh
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $KEY" \
  -d '{"messages":[{"role":"user","content":"Name the capital of France in one word. /no_think"}],"max_tokens":64,"temperature":0}'
```

```json
{"id":"cmpl-177008687-1581106285-2551800242-2659692560-1","object":"chat.completion","created":1797256250,"model":"Qwen3-0.6B-Q8_0.gguf","choices":[{"index":0,"message":{"role":"assistant","reasoning_content":"","content":"France's capital is **Paris**."},"finish_reason":"stop"}],"usage":{"prompt_tokens":21,"completion_tokens":12,"total_tokens":33,"prompt_tokens_details":{"cached_tokens":0}},"context":{"tokens":33,"limit":40960},"timings":{"cache_n":0,"prompt_n":21,"prompt_ms":67.496,"prompt_per_second":311.131,"predicted_n":11,"predicted_ms":298.063,"predicted_per_second":36.905,"queued_ms":0.692,"prepared_ms":3.003,"steps":13,"verifies":0,"drafted":0,"kept":0,"pass_ms":24.839}}
```

With the OpenAI Python SDK:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key=KEY)
reply = client.chat.completions.create(
    model="Qwen3-0.6B-Q8_0.gguf",
    messages=[{"role": "user", "content": "Write a haiku about autumn. /no_think"}],
    max_tokens=100, temperature=0)
print(reply.choices[0].message.content)
```

```text
Golden leaves fall like whispers,
The air hums with crisp breeze,
Time slows, and warmth.
```

Add `"stream": true` (or `stream=True` in the SDK) to get the reply token by token as server-sent events.
`max_tokens` limits the reply; leave it out for no limit.

Run on 2026-12-14 with `llmx serve Qwen3-0.6B-Q8_0.gguf --no-auth`, so without the key header, on an AMD Ryzen 7 5800X (CPU only), `llmx 0.3.0+gcdaafae01e58 numerics 7ba064017b573203`; the server lines below are from the same run.
`/no_think` is Qwen3's switch for a reply without its thinking part.

The routes:

| Route | What it is for |
|---|---|
| `POST /v1/chat/completions` | Chat, OpenAI style, with tool calls and images |
| `POST /v1/completions` | Plain text completion, OpenAI style |
| `GET /v1/models` | The model's name and context length |
| `POST /v1/chat`, `POST /v1/generate` | llmx's own chat and completion routes (64 tokens by default) |
| `POST /v1/tokenize`, `POST /v1/detokenize` | Text to token ids and back |
| `GET /v1/health` | Counters and state, see Watch it below |
| `GET /v1/live` | `{"status": "ok"}` while the process runs, no key needed |

## What the server prints

As it starts (CPU-only example, Qwen3-0.6B Q8_0):

```text
dtype: auto -> f16 (model declares bf16); cpu native: block-int16 (Q4/Q5/Q6/MXFP4 decode, wide K-quant and routed Q4/Q5/Q6 prompts), f16 (F8_E4M3), f32 (other products, routers)
serving Qwen3-0.6B-Q8_0.gguf on http://127.0.0.1:8080 (device cpu, up to 16 sequences over 40960 KV tokens, a request holding up to 40960 tokens, 0 MiB of host memory for evicted prefixes, queue of 64)
server: KV cache f16/f16, 16 CPU threads, load mode auto
```

The `serving` line is the one to read: the address, the devices, how many requests run at once (`--max-seqs`), the total memory for conversations in tokens (`--kv-tokens`), the most one request may hold (`--ctx-size`), and the queue (`--max-queue`).

Then one line per finished request:

```text
request: 21 prompt tokens (0 reused), 12 generated, 3 ms preparing, 1 ms queued, 71 ms to first token, 36.9 tok/s, 13 steps, 0 verifies, 0 drafted, 0 kept, 24.84 ms a pass, eos
```

`reused` is what came from the [conversation cache](CONVERSATION-CACHE.md); `queued` is time spent waiting for a free place.

## Setups

**One GPU.**

```sh
llmx serve model.gguf --device vulkan:0 --api-key-file keys.txt
```

Use `rocm:0` in place of `vulkan:0` for an AMD card with ROCm.

**A model larger than one GPU.**
List the cards; llmx splits the layers over them to fit:

```sh
llmx serve model.gguf --device rocm:0,rocm:1 --api-key-file keys.txt
```

For more speed on cards of the same kind, split every layer over a group of cards with `--tensor-width` ([Several GPUs](SEVERAL-GPUS.md)):

```sh
llmx serve model.gguf --device rocm:0,rocm:1 --tensor-width 2 --api-key-file keys.txt
```

**Many users.**
`--max-seqs` is how many requests run at once (16 by default) and `--max-queue` how many wait (64).
All running requests share one pool of conversation memory, which by default fills the GPUs' free memory.
On a machine shared with other programs, fix its size with `--kv-tokens`, so every start takes the same amount:

```sh
llmx serve model.gguf --device rocm:0,rocm:1 --max-seqs 32 --max-queue 128 --kv-tokens 65536 --api-key-file keys.txt
```

More requests at once give more tokens per second in total, but each request gets slower.
Qwen4-35B-A3B Q8_0 on two MI50 cards (`--tensor-width 2 --dtype int8`), 549-token prompts, 512-token replies, llmx 0.3.0, measured 2026-12-10:

| Requests at once | Reply speed, each | All together | Prompt read, each |
|---:|---:|---:|---:|
| 1 | 144.4 tok/s | 144.4 tok/s | 2144.6 tok/s |
| 4 | 77.8 tok/s | 311.2 tok/s | 675.5 tok/s |
| 8 | 53.3 tok/s | 426.5 tok/s | 321.0 tok/s |

The command, the prompts and every round are in the [benchmark record](benchmarks/release-0.3.0.md).

**A chat front end.**
Chat UIs send the whole conversation every turn.
Two flags help:

- `--context-overflow shift` drops the oldest turns when a chat grows past the context, instead of refusing it with a 413.
- The [conversation cache](CONVERSATION-CACHE.md) keeps chats in RAM and on disk, so a user who comes back later does not wait for the whole chat to be read again.

**Faster replies.**
`--drafter lookup` guesses several tokens ahead from text already in the conversation and checks them in one step.
The reply is identical; it is faster where text repeats, such as code edits.
On a model file with an MTP block, use `--drafter lookup,embedded` ([Faster replies](FASTER-REPLIES.md)).
The server turns drafting off by itself while many requests run, where it would not pay.

**In Docker, with Chat, search and HTTPS.**
On Linux, one command starts the server, the browser [chat companion](CHAT-UI.md) with a login, web and image search and an HTTPS gateway from the published images, with every key generated on the first start; it needs only the files `docker/compose.yaml` and `docker/up.sh`, downloaded into a directory of their own:

```sh
bash up.sh /path/to/models/model.gguf          # add rocm:0 for ROCm
```

Open `https://localhost:8443` and sign in with the owner password the script names ([Deploy](../docker/README.md)).
Without compose, see the `docker run` lines in [Install](INSTALL.md#docker).

## Watch it

- `GET /v1/live` answers while the process is up, without a key: use it for a liveness probe.
- `GET /v1/health` answers 503 with `"status": "starting"` while the model loads, then the full state; use it for readiness.
  Give a monitor a timeout of a few seconds, since a busy server answers after its current step.
- The [health dashboard](../tools/health_dashboard/README.md) charts it in a browser: `python tools/health_dashboard/server.py --upstream http://127.0.0.1:8080/v1/health --api-key-file keys.txt`, then open `http://127.0.0.1:8182`.

The fields to look at first:

| Field | What it tells you |
|---|---|
| `requests.now.active` and `.queued` against `requests.limits` | Active at its limit and a queue means the server is full; a full queue answers 503. |
| `requests.now.paused`, `pressure.since_start.pauses` | Requests that ran out of conversation memory. Rising: raise `--kv-tokens` or lower `--max-seqs`. |
| `reuse.since_start.forks` and `.tokens` | Requests that started from the cache, and the prompt tokens saved. Near 0 with chat clients: see Common problems. |
| `requests.since_start.unauthorized` | Requests without a valid key. |

## Stop it

Press Ctrl+C, or send `SIGTERM` (`docker stop`).
Running requests are cancelled and the server exits.
With `--disk-cache-keep`, it first saves the conversations for the next start ([conversation cache](CONVERSATION-CACHE.md)).

## Main options

| Flag | Default | Use it when |
|---|---|---|
| `--device LIST` | `cpu` | Always on a GPU machine: `vulkan:0`, `rocm:0,rocm:1`. |
| `--api-key-file PATH` / `--no-auth` | one is required | Keys for real use; `--no-auth` for a local test. |
| `--host H`, `--port N` | `127.0.0.1`, `8080` | `--host 0.0.0.0` to accept other machines; `--port 0` picks a free port. |
| `--max-seqs N` | 16 | More users at once, if memory allows. |
| `--max-queue N` | 64 | More bursts before clients get a 503. |
| `--kv-tokens N` | all free GPU memory | A shared machine, or a fixed footprint at every start. |
| `--ctx-size N` | the model's context | Cap what one request may hold. |
| `--context-overflow shift` | `refuse` | Chat front ends that do not trim old turns. |
| `--tensor-width N` | 1 | Split each layer over N cards for speed. |
| `--dtype int8` | `auto` (f16) | Faster on cards such as the MI50, slightly less exact ([Precision](DTYPES.md)). |
| `--drafter lookup` | none | Faster replies on repetitive text. |
| `--host-cache-bytes`, `--disk-cache-*` | RAM on, disk off | See [conversation cache](CONVERSATION-CACHE.md). |

`llmx serve --help` prints all of them.

## Common problems

| What you see | What it means | What to do |
|---|---|---|
| `error: serve needs --api-key-file PATH, or --no-auth to serve every client` | No key setting was given. | Add `--api-key-file keys.txt`, or `--no-auth` for a local test. |
| `http: bind to 127.0.0.1:8080 failed` | The port is in use. | `--port 8081`. |
| `placement: the model does not fit the devices' free memory even without its KV, ...` or `placement: the devices hold N KV tokens beside the model, fewer than the M the request needs` | The model and its memory do not fit. | Add cards to `--device`, lower `--kv-tokens` or `--ctx-size`, or use `--cpu-moe` on a mixture-of-experts model ([MoE offload](EXPERT-OFFLOAD.md)). |
| `401` `{"error":"a key is needed: send it as Authorization: Bearer KEY"}` | The request sent no key, or a wrong one. | Send `Authorization: Bearer KEY` with a line of the key file. |
| `413` | Prompt plus `max_tokens` is more than one request may hold; the message gives both numbers. | Shorten the prompt, lower `max_tokens`, raise `--ctx-size`, or use `--context-overflow shift`. |
| `503` | The queue is full; the body says so. | Raise `--max-queue`, raise `--max-seqs` if memory allows, or send fewer requests. |
| `408` | The request did not arrive in time (15 s for the headers, 30 s plus 4 s per MiB for the body). | Check the client and the network. |
| `415` | Under `--no-auth`, the body was not sent as `Content-Type: application/json`. | Set the header. |
| The first token takes long | Either the request waits for a place (`requests.now.queued` above 0), or a long prompt is being read. | Check `queued` in the request line; for long chats, see the [conversation cache](CONVERSATION-CACHE.md). |
| Replies pause while another user sends a long prompt | Prompts are read in slices between reply steps. | A smaller `--ubatch` shortens the pauses and reads prompts slower ([CLI](CLI.md#physical-batch---ubatch)). |
| `cached_tokens` stays 0 for chat clients | The client changes the start of the prompt each turn (a timestamp, a request id). | Keep the system message fixed ([conversation cache](CONVERSATION-CACHE.md#common-problems)). |
| No answer at all | | Try `GET /v1/live`. No answer: the process is down. An answer, but `/v1/health` hangs: the server is stuck; report it with its output. |

Next: [Conversation cache](CONVERSATION-CACHE.md), to keep conversations so follow-ups start fast, also across restarts.
