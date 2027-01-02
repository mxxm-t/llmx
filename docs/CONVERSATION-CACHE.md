# Conversation cache

`llmx serve` keeps the conversations it has already read.
When a client sends the next message, the server reads only the new text, not the whole conversation again.
This page shows how to turn the cache on, how to size it, how to keep it across restarts, and what to check when it does not help.

The cache has three places, tried in this order:

| Where | On by default | Size flag | Survives a restart |
|---|---|---|---|
| GPU memory | yes | the KV pool (`--kv-tokens`) | no |
| System RAM | yes on a GPU server, no on a CPU-only server | `--host-cache-bytes` | no |
| Disk | no | `--disk-cache-bytes` | with `--disk-cache-keep` |

A conversation that falls out of GPU memory moves to RAM, and one that falls out of RAM moves to disk.
Reading it back always gives the same reply as computing it again.

## Quick start

Keep up to 100 GiB of conversations on disk, and keep them when the server restarts:

```sh
llmx serve model.gguf --device rocm:0 --api-key-file keys.txt \
  --disk-cache-bytes 100g --disk-cache-dir /var/cache/llmx --disk-cache-keep
```

The server prints its cache settings as it starts.
Here is a small CPU-only server (on the CPU you must also give `--host-cache-bytes`, see Options below):

```sh
llmx serve Qwen3-0.6B-Q8_0.gguf --no-auth --port 18732 --threads 4 --host-cache-bytes 1g \
  --disk-cache-bytes 4g --disk-cache-dir C:\llmx-cache --disk-cache-floor 1g --disk-cache-keep
```

```text
server: disk cache of 4096 MiB in C:\llmx-cache, 694239 MiB free, keeping 1024 MiB free, entries unused for 86400 s expire, kept for the next server, adopting exact
serving Qwen3-0.6B-Q8_0.gguf on http://127.0.0.1:18732 (device cpu, up to 16 sequences over 40960 KV tokens, a request holding up to 40960 tokens, 1024 MiB of host memory for evicted prefixes, queue of 64)
server: KV cache f16/f16, 4 CPU threads, load mode auto
server: the KV pool is the model's context, without --kv-tokens: a device's free memory is the host's, which the host tier shares
server: uncapped requests that fill the pool together take turns only while a request's history is within 9344 tokens, a longer one keeping the edge until it ends: host memory for evicted prefixes holds 1024 MiB and the longest history a request may have takes 4480 MiB (--host-cache-bytes)
server: up to 1 pass in flight over 1 stage, 4 sampling threads beside the scheduler's
server: disk cache in C:\llmx-cache\server-16932-1756283312, writes around the file cache, numerics 7ba064017b573203, 0 entries adopted
```

## See it work

Send a conversation, then send it again with one more message.
The second reply's `timings.cache_n` (and `usage.prompt_tokens_details.cached_tokens`) says how many tokens came from the cache, 1408 here.
The server prints one line per request; here the second was sent after a restart:

```text
request: 1520 prompt tokens (0 reused), 40 generated, 1 ms preparing, 179 ms queued, 9666 ms to first token, 30.3 tok/s, 40 steps, 0 verifies, 0 drafted, 0 kept, 33.05 ms a pass, length
request: 1539 prompt tokens (1408 reused), 40 generated, 1 ms preparing, 87 ms queued, 1303 ms to first token, 31.5 tok/s, 40 steps, 0 verifies, 0 drafted, 0 kept, 31.73 ms a pass, length, restored 1408 tokens from disk (154.0 MiB, 1 restore, 1 wait, 0 at the bound, 0 failed): queued 87 ms of waiting 66, holding 0, enqueuing 21, rest 0; prompt 1215 ms of first pass 1215, rest 0; beside them read 66 ms, slabs 0 ms, copies 1215 ms; after the first token 0 ms
```

The first request read 1520 tokens and gave its first token after 9.7 s; the second read 131 new tokens and gave it after 1.3 s, with the history read back from disk (154 MiB) instead of computed again.

Run on 2026-12-14 on an AMD Ryzen 7 5800X with 4 threads, Qwen3-0.6B Q8_0, `llmx 0.3.0+gcdaafae01e58 numerics 7ba064017b573203`, while the machine ran other jobs; the health record below is the second server's, after its request.

Why 1408 and not 1520: the cache works in blocks of 128 tokens on the CPU and 64 on a GPU, so the last part of a block is always read again.
On a GPU, a follow-up shorter than about 512 tokens is computed whole, which keeps replies identical however a prompt arrives.

## What it saves on real hardware

Qwen3.8-27B Q8_0 over two MI50 cards, measured on main before release 0.2.0:

| Setup | Without the disk cache | With it |
|---|---|---|
| Long conversations of 3.9 to 4.4 GB each, a 2 GiB RAM cache (2026-10-16, `97991437b`) | first token after 210 to 249 s | read from disk in 3.4 to 5.6 s, first token after 17.2 to 21.5 s |
| A 76,000-token conversation (5.2 GB on disk), next message sent right after a server restart (2026-10-06) | the whole conversation is read again | first token after 7.6 s when the server was idle before the stop, 9.5 s when stopped at once |

Both runs are recorded in [STATUS](STATUS.md) with their commands and every round.

## How much space a conversation takes

The server's start line names the size of the longest history a request may have.
For Qwen3-0.6B that is `the longest history a request may have takes 4480 MiB` for 40960 tokens, so about 112 KiB a token.

Some measured sizes (f16 cache, the default):

| Model | Per token | Per conversation, extra |
|---|---|---|
| Qwen3-0.6B | 112 KiB | none |
| Qwen3.8-27B, over two cards | 68 KiB | 150 MiB of state at each kept point (models with recurrent layers, such as the Qwen 3.5 family) |

So a 20,000-token chat on the 27B model is about 1.3 GB plus its state.
A disk cache of 100 GiB holds about 70 such chats.

What is written per message is only what changed: on the 27B model about 154 MiB per turn, written in 0.13 s.
The disk is written only when RAM gives a conversation up, and each piece once.

## Restarts and upgrades

With `--disk-cache-keep`, stopping the server (Ctrl+C, `SIGTERM`, `docker stop`) first writes what is still only in memory:

```text
server: writing 704.0 MiB to disk for the next server, about 1 s at the disk's measured rate; a second signal ends it, keeping the entries whole by then
server: 2 entries kept on disk for the next server, 0.0 MiB not written
```

The figures of these two lines are from an earlier run of the same commands that day, stopped 15 s after its reply, but for the time, which stands for what your disk gives; the run above wrote its 156 MiB while idle before the stop, so its stop had nothing to write.
The writes go on for as long as the disk takes them, and the server gives up only after 20 seconds with no write running; a kill meanwhile keeps every entry whole by then.

The next server with the same model, build and settings picks it up:

```text
server: disk cache in C:\llmx-cache\server-33252-1391498640, writes around the file cache, numerics 7ba064017b573203, 2 entries adopted
server: 2 entries on disk from the server before
server: a history of 1408 tokens read from disk, 154.0 MiB
```

- Give the stop enough time.
  As it starts writing, the server prints about how long that takes at the disk's measured rate; a disk that has slowed since takes longer, and a stop that kills the server sooner loses what was not yet written.
  For Docker, use `docker stop -t 120` or more, since Docker waits only 10 s by default.
- While the server sits idle for 5 s, it already writes ahead, so a stop usually finds little left.
- A new llmx version usually computes slightly different bits, so by default it starts with an empty cache.
  `--disk-cache-adopt proved` keeps the conversations across an upgrade: each one is checked against the new build when it comes back, and thrown away if it differs.

## Options

| Flag | Default | Use it when |
|---|---|---|
| `--host-cache-bytes SIZE` | half the free RAM on a GPU server; 0 on a CPU-only server | You share the machine with other programs (set a fixed size), or you serve on the CPU and want a disk cache (it needs this). `0` turns the RAM cache off. |
| `--disk-cache-bytes SIZE` | `0`, off | Conversations come back after more of them than RAM holds, or you want them to survive restarts. |
| `--disk-cache-dir PATH` | `~/.cache/llmx/kv` | Put it on a fast local SSD. |
| `--disk-cache-floor SIZE` | 16 GiB or 5% of the disk, whichever is larger | The disk is shared and must keep some space free. |
| `--disk-cache-keep` | off | You restart the server and want conversations to continue. Without it, the cache is deleted on exit. |
| `--disk-cache-max-age TIME` | `24h` | Conversations should be forgotten sooner (`2h`) or never by age (`0`). |
| `--disk-cache-adopt proved` | `exact` | You upgrade llmx and want to keep the cache. Leave `exact` if every reply must be bit-for-bit the new build's own. |
| `--state-checkpoints N` | fitted to memory | Models with recurrent layers (Qwen 3.5 family): how many conversation states stay on the GPU. `0` keeps none. |

On models with recurrent layers the RAM cache keeps a part of its room for saved conversation states, and the server's start line says how much, as `(126 MiB of it for states)`.
The default size has that part on top; a size you set with `--host-cache-bytes` has it inside, so it holds that much less of whole chats.

Sizes take `g`, `m`, `t` and so on: `100g`, `1.5t`.
All flags are in [CLI](CLI.md).

## Privacy

- The cache holds private conversation data: the model's internal state and, for some models, the recent token ids.
  It does not store the text, and file names carry no text.
- On Linux and macOS the directory is readable only by the user running the server.
  On Windows it inherits the permissions of `--disk-cache-dir`.
- Nothing is encrypted.
  Without `--disk-cache-keep`, the server deletes its files when it exits, and the next server deletes the files of one that crashed.

## Common problems

**`cached_tokens` is 0 on every follow-up.**
The client changes the start of the prompt each time, for example a timestamp or a request id in the system message.
The cache only matches from the first token on, so anything that changes near the top makes the rest unusable.
Keep the system message fixed.

**After a restart nothing was adopted.**
The start line says why:

```text
server: a kept directory was not adopted, its layout differing from this server's; its 3 entries, 171.0 MiB, computed again where a turn needs them; it is kept until its age limit
```

`layout` means a different `--device`, `--dtype`, `--layer-shares`, `--cache-type-k` or `--cache-type-v`.
`numerics`, `compiler`, `shaders` or `libm` mean a different llmx build: use `--disk-cache-adopt proved`.
Also check that the old server ran with `--disk-cache-keep`, was not killed before it finished writing, and was used within `--disk-cache-max-age`.

**`the disk cache keeps what the host cache drops, and the host cache holds none`.**
You are on the CPU only, or gave `--host-cache-bytes 0`.
Give the RAM cache a size, for example `--host-cache-bytes 4g`.

**`a disk cache of ... bytes and a floor of ... bytes need more than the ... bytes free`.**
The cache size plus the free space it must leave do not fit on the disk.
Lower `--disk-cache-bytes`, or pick another `--disk-cache-dir`.

**`server: the disk cache stops writing (...)`.**
A write failed, usually because the disk is full.
Serving goes on without new writes; the server checks again every minute and resumes once there is room.
`reuse.disk.since_start.errors` in `/v1/health` counts these.

## Check it in `/v1/health`

```sh
curl -s http://127.0.0.1:18732/v1/health | jq -c '.reuse | {since_start, disk: {now: (.disk.now | {entries, bytes, limit_bytes, ready, writing}), since_start: (.disk.since_start | {hits, bytes_read, errors})}}'
```

```text
{"since_start":{"forks":1,"tokens":1408},"disk":{"now":{"entries":3,"bytes":179306496,"limit_bytes":4294967296,"ready":true,"writing":true},"since_start":{"hits":1,"bytes_read":161480704,"errors":0}}}
```

- `forks` and `tokens`: how many requests started from the cache and how many prompt tokens that saved.
- `disk.now.bytes` against `limit_bytes`: a full cache is normal; it drops the oldest conversations to make room.
- `disk.now.ready`: false for a short time after start, while the server checks the model file.
- `disk.since_start.hits` and `bytes_read`: conversations read back from disk.

Every field is in [API](API.md).
How the cache decides what to keep is described for contributors in the [design record](design/DISK-TIER.md).

Next: [Faster replies](FASTER-REPLIES.md), drafters that make replies faster.
