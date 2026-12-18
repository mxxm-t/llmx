# Chat UI

The chat companion is a browser chat for a running llmx server.
It keeps conversations with their branches, shows each reply's token counts and speeds, and has a Monitor page with the server's live load.
It is one Python program with no packages to install, and it runs beside the server, on the same machine or another.

This page covers starting it, what each view shows, opening it to other machines and fixing problems.
The companion's full reference, its files, tools and workspace included, is its [README](../tools/chat_ui/README.md).

## Start it

Start a server first ([Serving](SERVING.md)), then the companion in a second terminal, from the repository or the release folder:

```sh
python tools/chat_ui/server.py --upstream http://127.0.0.1:8080 --data-dir chat-data
```

```text
llmx chat: http://127.0.0.1:8183
Owner workspace. Conversation data stays in the configured data directory.
```

Open `http://127.0.0.1:8183` and send a message.
`--upstream` is the server's address; give it always, since the companion's own default is port 8090, not the server's 8080.
Conversations are kept in `--data-dir`, by default `~/.llmx-chat` in your home folder.

Run on 2026-12-14 on Windows with Python 3.12, beside a server of llmx 0.3.0 (`bd8fc268e`) on the CPU.
For a server that needs a key, add `--api-key-file PATH` with a file that holds one of its keys; the companion sends it to the server and never to the browser.
In Docker, `docker/up.sh` starts the server and the companion together with a login, search and HTTPS ([Deploy](../docker/README.md)).

## Chat

![A finished reply in the chat](images/chat-reply.png)

The server's model is chosen below the message box.
The list holds the models the server reports, and a server runs the one model it loaded, so choosing another model needs a server that runs it.
The icons under a reply copy it, ask again, quote it in your next message and open its statistics.

The image shows the end of a 7203-token reply to a 60-token question.
It ran on llmx 0.3.0 (`858d19dc2`), Qwen4-35B-A3B Q8_0 over two MI50s at tensor width 2 with `--dtype int8` and the model's MTP drafter at `--draft-max 2`, on 2026-12-14; the server's log gave 155.5 tok/s for the reply.

## Reply statistics

![The statistics of a reply](images/chat-reply-statistics.png)

The statistics icon under a reply opens its token counts and the server's timings: how fast the prompt was read, how fast the reply was written, and the server's time to the first token.
Hover to look, click to keep the panel open and copy the values.
Cached input is the part of the prompt the server already held from earlier turns ([Conversation cache](CONVERSATION-CACHE.md)); it counts as input too.
While a reply is being written, the chat shows its phase and the measured prompt and reply rates, read from the server's `/v1/health`; a server that does not report its requests there shows the phase and the time alone.

The image is the best case for lookup drafting: the request asks for a 181-line C++ file back with one name changed, so the reply copies its prompt and nearly every draft is kept.
It ran with `--drafter lookup,Qwen4-35B-A3B-MTP-Q8_0.gguf --draft-max 127` on the setup above, from a fresh server, so nothing was cached: 2,437 input tokens read at 2,285.58 tok/s and 2,566 output tokens written at 494.89 tok/s.
A reply of new text drafts far less; [Faster replies](FASTER-REPLIES.md) shows both kinds.

## Monitor

![The Monitor page with four users](images/chat-monitor.png)

Monitor shows the server's load over the last 5 minutes, 15 minutes or hour: the requests running and queued, the output rate, prompt and reply speeds, finished requests and the prompt tokens taken from the cache.
It reads the server's `/v1/health` every 2 seconds, once for all open tabs, so watching does not slow the server.

The image was taken 25 s into a load of 4 requests at once on the setup above with the MTP drafter at `--draft-max 2`, on 2026-12-13: 353.88 tok/s of output over the 4 requests.

The same view runs on its own as the health dashboard, for a server without the companion:

```sh
python tools/health_dashboard/server.py --upstream http://127.0.0.1:8080/v1/health
```

It prints nothing; open `http://127.0.0.1:8182`.
`--api-key-file` gives it a key for a server that needs one, and `--port` another port.

![The health dashboard during the copy task](images/health-dashboard.png)

This one, in the dark theme, was taken 12.2 s into a request that asked for the same C++ file five times, on the lookup and MTP setup of Reply statistics: 727.04 tok/s at that moment, and 699.5 tok/s over the whole 12,179-token reply by the server's log.
That is again the best case for lookup drafting.

## Open it to other machines

On its own the companion listens on `127.0.0.1` and needs no password.
To listen on other addresses it needs an owner password of 12 to 1024 characters in a file, and the HTTPS address the browser will use:

```sh
head -c 24 /dev/urandom | base64 > chat-password.txt
python tools/chat_ui/server.py --upstream http://127.0.0.1:8080 --host 0.0.0.0 --port 8183 --password-file chat-password.txt --public-origin https://chat.example.com
```

```text
llmx chat: http://0.0.0.0:8183
Owner workspace. Conversation data stays in the configured data directory.
```

Run on 2026-12-14 on Linux in the `python:3.12-slim` image.
The companion has no HTTPS of its own: put a reverse proxy in front of it that serves `https://chat.example.com`, passes the browser's `Host` header and does not buffer `/api/runs/*/events` and `/api/monitor/stream`.
Everyone with the password shares one workspace, its conversations and its tools; for separate logins, give `--accounts-file` in place of `--password-file` ([README](../tools/chat_ui/README.md#multi-user-accounts)).
Ten failed logins in a minute from one address block it until they expire.

## Options

| Flag | Default | Use it when |
|---|---|---|
| `--upstream URL` | `http://127.0.0.1:8090` | Always: the server's address, such as `http://127.0.0.1:8080`. |
| `--api-key-file PATH` | none | The server needs a key: a file with one of its keys. |
| `--data-dir PATH` | `~/.llmx-chat` | Keep the conversations elsewhere. Back up the whole folder with the companion stopped. |
| `--host H`, `--port N` | `127.0.0.1`, `8183` | Another port, or other machines with the two flags below. |
| `--password-file PATH` | none | Needed for any `--host` other than loopback. |
| `--accounts-file PATH` | none | Separate logins for an owner and up to 31 members, in place of `--password-file` ([README](../tools/chat_ui/README.md#multi-user-accounts)). |
| `--public-origin URL` | none | Needed with `--password-file` or `--accounts-file`: the `https://` address the browser uses. |
| `--tools PATH` | none | Tools from MCP servers ([README](../tools/chat_ui/README.md#tools)). |
| `--sandbox-image IMAGE`, `--sandbox-docker-host URL` | none | Running workspace commands in a container ([README](../tools/chat_ui/README.md#code-and-workspace)). |

Two companions must not share one `--data-dir`.

## Common problems

| What you see | What it means | What to do |
|---|---|---|
| `server.py: error: Non-loopback listening needs --password-file or --accounts-file, and --public-origin`, after the usage lines | `--host` is not loopback, and the password or the address is missing. | Give both (Open it to other machines, above), or leave `--host` out. |
| `server.py: error: Use an owner password of 12 to 1024 characters` | The password file holds a shorter or longer password. | Write a longer one, as above. |
| `Unavailable` at the top right, in place of `Connected` | The companion cannot reach the server. | Check `--upstream`: the server must be running, and its start line names its address. |
| A saved conversation's model is marked unavailable | The server now runs another model. | Choose the model the server runs, or start a server with the old one. |
| No live rates while a reply is written | The server does not report its requests in `/v1/health`. | Nothing to fix: the final statistics still come with the reply. |

Next: [Tuning](TUNING.md), to measure a setup and make it faster.
How the live rates are joined to a request is in the design record [CHAT-LIVE-METRICS](CHAT-LIVE-METRICS.md).
