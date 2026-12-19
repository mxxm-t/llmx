# Deploy llmx with Chat, search and HTTPS

One command starts a model server, the Chat web interface with a login, web and image search for the model, and an HTTPS gateway in front of them, on one Linux machine.
Every key is generated on the first start and stays on the machine.

## Prerequisites

- Linux with Docker Engine and the Compose plugin (`docker compose`); this setup is tested with Docker Compose 5.5.
- A GPU the release images serve: through Vulkan (`/dev/dri`, AMD cards through Mesa's RADV) or through ROCm (`/dev/dri` and `/dev/kfd`, AMD cards).
- A GGUF model in a directory of its own, such as `~/models/Qwen3-0.6B-Q8_0.gguf` from `llmx pull Qwen/Qwen3-0.6B-GGUF:Q8_0` ([Install](../docs/INSTALL.md)).
  The server sees that whole directory read-only, so keep unrelated files out of it.

Nothing else is needed: every service runs from a published image, and no file of this repository is mounted.

## Start

Download [compose.yaml](compose.yaml) and [up.sh](up.sh) into a directory of their own and start the stack:

```sh
mkdir llmx && cd llmx
curl -fLO https://raw.githubusercontent.com/mxxm-t/llmx/main/docker/compose.yaml
curl -fLO https://raw.githubusercontent.com/mxxm-t/llmx/main/docker/up.sh
bash up.sh ~/models/Qwen3-0.6B-Q8_0.gguf
```

In a checkout of this repository, `bash docker/up.sh` does the same from its `docker/` directory.
Open https://localhost:8443 on the same machine and sign in with the owner password, which the script names: it prints `Read your owner password from ~/.local/state/llmx-chat/owner`.
The first start downloads the images; the model then loads in the background, and Chat lists it once it is ready.

The second argument picks the device, `vulkan:0` by default or `rocm:0`:

```sh
bash up.sh ~/models/Qwen3-0.6B-Q8_0.gguf rocm:0
```

The third argument uses a SearXNG you already run in place of the one the stack starts, given as its `/search` endpoint; `host.docker.internal` is the Docker host:

```sh
bash up.sh ~/models/Qwen3-0.6B-Q8_0.gguf vulkan:0 http://host.docker.internal:8888/search
```

That SearXNG must answer JSON (`search: formats: [html, json]` in its settings) and is trusted with the queries; use HTTPS for one on another machine, and the script warns about a plain `http://` endpoint anywhere but `host.docker.internal`.
Running the script again with other arguments switches the device or the search mode and removes the services the old mode had.

## What starts

The stack is [compose.yaml](compose.yaml), run as the Compose project `llmx-chat` from the images `mxxm/llmx:nightly-vulkan` or `mxxm/llmx:nightly-rocm7` and `mxxm/llmx:nightly-chat` on Docker Hub, or the release's with `LLMX_TAG` (Settings, below):

| Service | What it does | Reaches |
|---|---|---|
| `gateway` | Caddy, the HTTPS endpoint on `127.0.0.1:8443` with a certificate from its own local CA, its configuration inline in compose.yaml | the host's loopback, Chat |
| `chat` | Chat and its Monitor ([Chat](../tools/chat_ui/README.md)) from the `chat` image | the model server, the search tools |
| `llmx-vulkan` or `llmx-rocm` | `llmx serve` on the GPU from the `vulkan` or `rocm7` image | nothing |
| `search` | the search tools `search_web`, `search_images` and `search_videos` that Chat offers the model ([deploy/search.py](deploy/search.py)), from the `chat` image, which holds it | SearXNG |
| `searxng`, `valkey` | SearXNG and its cache, left out with a third argument | the internet |

A tool is used only after it is turned on in the conversation's settings.
The stack's keyword searches and photo searches then run without a prompt (Optional photo search, below).
Search receives the query the model writes, not the conversation, and returns links and snippets; it does not fetch pages.
[deploy/search.py](deploy/search.py), at `/app/deploy/search.py` in the `chat` image, runs only inside this stack: it reads its key from the Docker secret `/run/secrets/search-key` and listens on port 9100 inside the stack, where Chat reaches it over the internal `tools` network, so it does not start as a bare script on the host.

## Keys

The script generates each key on the first start, under `$XDG_STATE_HOME/llmx-chat`, or `~/.local/state/llmx-chat` without that variable:

| File | What it is |
|---|---|
| `owner` | the password of Chat's owner account |
| `model-key` | the key Chat sends to the model server, which admits no other |
| `search-key` | the key Chat sends to the search tools |
| `photo-key` | the separate key for optional photo search |
| `connections.json` | Chat's search connections and their keys |
| `settings.yml` | the settings of the stack's SearXNG, with its own secret |
| `accounts.json` | a copy of the accounts file, with `--accounts` |

The directory is readable by your user alone, and each container gets only the files it needs.
A restart keeps every key; to replace one, stop the stack, delete the file and start again.
Back up the directory as you would a password store, and never mount it into another container.

## Adding users

Without further setup Chat has one account, the owner, who signs in with the password alone.
For separate accounts, each with its own conversations and workspaces, write an accounts file in Chat's format ([Multi-user accounts](../tools/chat_ui/README.md#multi-user-accounts)), keep it outside the model directory, and start with it:

```sh
bash up.sh --accounts ~/chat-users.json ~/models/Qwen3-0.6B-Q8_0.gguf
```

Give the option on every start.
The owner keeps the conversations Chat already had. Grant the `search` tool group only to accounts that may send queries out.
A changed accounts file restarts Chat, which ends replies in progress.

## Optional photo search

To let users search by example, add the option before the model or account file.

```sh
bash up.sh --photo-search ~/models/my-model.gguf
```

This starts a separate photo service with a separate key, internet access and no published port, and beside it the `browser` service, a Chromium that runs Google Lens.
`--photo-search=yandex` starts the photo service with Yandex Images alone and no browser.
Grant the `photos` tool group only to members who need it.
Granting `search` alone only permits text queries.
Omit the option on the next start to disconnect the photo service and remove its container.
Turning photo search on or off restarts Chat and ends replies in progress.

In a saved chat, enable **Photo search** in Chat settings and choose its provider.
Turning it on is the consent to send the chat's new photos to the providers the settings name, so a photo search asks nothing more, like the enabled keyword searches.
Attach one new JPEG or PNG and ask the model to find the item.
While a search runs, the reply's status line and its tool call name the search and count its seconds.

The default is **Google Lens, or Yandex Images if Google Lens fails**: Yandex Images receives the photo only when Google Lens found nothing, failed or asked for a verification.
**Yandex Images** sends the photo to Yandex Images alone, and is the only choice without the browser service.
For Google Lens the photo service drives the browser over its DevTools port: it opens Google's image search, declines the cookie banner, posts the photo as Google's own upload form does and reads the result links.
The browser forwards that port on an internal network and accepts a connection only from the photo service's address there, so neither the other services nor the Docker host can drive it; the browser reaches the internet on a network of its own.
Its profile, in the `browser-profile` volume, keeps Google's cookies and the browser's history, which lists every Google Lens results address the service opened; the page cache stays in the container's temporary memory and goes with it.
The browser runs as root in its container because Docker creates the profile volume owned by root, and it has no capabilities, cannot gain privileges and has a read-only file system.
Neither `--photo-search=yandex` nor a start without the option removes the volume; after turning Google Lens off, `docker volume rm llmx-chat_browser-profile` removes the profile and its history.
Google may answer with a verification page, which the service never solves.
The adapter strips JPEG application segments and comments and removes PNG metadata before sending the copy.
This removes EXIF location and orientation tags, so the copy may appear rotated.
Visible details remain in the image.
Yandex Images is read from its response without signing in or running JavaScript, and Google Lens from the page the browser shows, also without signing in.
Chat shows candidate source links and their provider or explains why the search returned no candidates.
The service accepts one search every 20 seconds and allows up to 14 seconds for Google Lens, 2 more for the browser to close its tab, and 9 for Yandex Images, and the whole search ends within 25 seconds, before Chat's 30-second tool timeout, so a photo never reaches Yandex Images after Chat gave up on the call.
It pauses a provider for two hours if it refuses the request or requests a CAPTCHA, and a search of a paused provider reports that without sending the photo.

The operator diagnostic, run in the stack's photo service, sends a generated no-entry sign to Yandex Images and reports HTTP status, paths and the number of candidates:

```sh
docker compose -p llmx-chat exec photos python -B /app/deploy/photo.py --check
```

## Stop, start again and upgrade

Stop the stack and keep its data:

```sh
docker ps -q --filter label=com.docker.compose.project=llmx-chat | xargs -r docker stop
```

Start it again with the same `up.sh` command.
The services also restart with Docker unless they were stopped.

To upgrade, run the script again, which pulls the images and recreates what changed:

```sh
bash up.sh ~/models/Qwen3-0.6B-Q8_0.gguf
```

Download compose.yaml and up.sh again first when a release names a change to them.

Conversations live in the volume `llmx-chat_chat-data`, the gateway's certificates in `llmx-chat_certificates` and Chat's optional PDF reader in `llmx-chat_pdf-reader`.
To remove everything, data included, run `docker compose -p llmx-chat down -v` and delete the key directory.

## Security model

- The gateway's port on `127.0.0.1` is the only one published; to reach it from another machine, forward it over SSH (`ssh -L 8443:localhost:8443 HOST`).
- Chat needs a sign-in, and the model server and the search tools each need their own generated key, so no service trusts another for being on its network.
- Chat, the model server and Valkey have no route to the internet. The gateway and SearXNG have network access. The search service can reach an external SearXNG if you configure one.
- The optional photo service uses a separate network for outbound requests, and its browser another. Neither has a published port.
- No key appears in a command line, in Compose's output or in a log; Compose mounts each as a file.
- Every container runs with `no-new-privileges`; Chat and the search tools drop all capabilities, and the search tools run as an unprivileged user on a read-only file system.
- The gateway's certificate comes from a CA it creates, which the script does not add to any trust store.
  Before trusting it in a browser, export it and check it came from this machine:

  ```sh
  docker cp $(docker ps -q --filter label=com.docker.compose.project=llmx-chat --filter label=com.docker.compose.service=gateway):/data/caddy/pki/authorities/local/root.crt ./llmx-chat.crt
  ```

  Do not click through a certificate warning.
- Chat runs no workspace commands here: the stack gives it no Docker access and no sandbox.

## Settings

The script takes the model, the device and the search endpoint as arguments; these variables, set in its environment, change the rest:

| Variable | Default | What it sets |
|---|---|---|
| `LLMX_TAG` | `nightly` | the images' channel: `nightly` for the newest build of `main`, or the version `X.Y.Z` of a release after 0.3.0, whose images are `X.Y.Z-vulkan`, `X.Y.Z-rocm7` and `X.Y.Z-chat` |
| `LLMX_DRI` | `/dev/dri` | the device the server gets, such as one render node, `/dev/dri/renderD128` |
| `LLMX_MEMORY`, `CHAT_MEMORY` | `32g`, `1g` | the memory limits of the server and Chat |
| `COMPOSE_PROJECT_NAME` | `llmx-chat` | the project, for a second stack beside the first, whose keys go to a directory of that name |
| `XDG_STATE_HOME` | `~/.local/state` | where the key directory is |

A second stack needs the port 8443 free, so stop the first before starting it.

## Building Chat from a checkout

To run Chat and the search tools from the code of a checkout, as a developer changing them does, start with `--build`:

```sh
bash docker/up.sh --build ~/models/Qwen3-0.6B-Q8_0.gguf
```

It adds [compose.build.yaml](compose.build.yaml), which builds the image `llmx-chat:local` from the checkout as the release image's `chat` target, and rebuilds it on every start with the option; the server image is still pulled.
Without the option the next start returns to the published image.

## Earlier installations

`docker/compose.yaml` used to run a server and Chat without a login as the Compose project `docker`.
On each start the script removes the containers of that project when they ran from the same `docker/` directory as the script, and copies its volumes of conversations and the PDF reader into the `llmx-chat` volumes that do not exist yet, once, printing a line for each step.
The old volumes stay; remove them with `docker volume rm` once Chat shows your conversations.

## Other files here

- [compose.build.yaml](compose.build.yaml) builds Chat from a checkout (Building Chat from a checkout, above).
- [Dockerfile](Dockerfile) is the build image for llmx itself ([Build](../docs/BUILD.md#docker)).
- [release/](release/Dockerfile) builds the release images and archives ([Release](../docs/RELEASE.md)).
- [hub-overview.md](hub-overview.md) is the Docker Hub page, which [hub-overview.sh](hub-overview.sh) publishes.
- `python -B docker/deploy/test_stack.py` checks the search tools against a local stand-in for SearXNG, the Compose file for each device and search mode, and the script against a stand-in `docker`, making no outside queries ([Tests](../docs/TESTS.md)).
