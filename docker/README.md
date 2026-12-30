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
| `search` | the search tools `search_web`, `search_images` and `search_videos` that Chat offers the model, and the page reader `read_page` ([deploy/search.py](deploy/search.py)), from the `chat` image, which holds it | SearXNG, the reader's browser |
| `reader` | a headless Chromium with a fresh profile in memory, in which `read_page` opens pages | `reader-proxy` |
| `reader-proxy` | the reader's only way out, which connects to public internet addresses alone, never to one this host holds itself (Reading pages, below) ([deploy/proxy.py](deploy/proxy.py)), from the `chat` image | the internet |
| `searxng`, `valkey` | SearXNG and its cache, left out with a third argument | the internet |

A tool is used only after it is turned on in the conversation's settings.
The stack's keyword searches and photo searches then run without a prompt (Optional photo search, below).
Search receives the query the model writes, not the whole conversation, and returns links and snippets; the query, and the addresses `read_page` opens, can still carry details the model takes from the chat (Reading pages, below).
Turning on web search also turns on `read_page`, which the settings name under it: the model can open one page, such as a search result, to check its details, and Chat's status line names the site while it reads (Reading pages, below).
[deploy/search.py](deploy/search.py), at `/app/deploy/search.py` in the `chat` image, runs only inside this stack: it reads its key from the Docker secret `/run/secrets/search-key` and listens on port 9100 inside the stack, where Chat reaches it over the internal `tools` network, so it does not start as a bare script on the host.

## Reading pages

`read_page` takes one `http` or `https` address and returns the page's title and main text, up to 16000 characters, marked as untrusted page content the model should treat as data.
The search service opens the address in the `reader` service's browser, in a fresh browser context that it removes after the read, so no cookie or storage outlives one page, and downloads are refused.
It waits until the page has loaded and its text stops growing, so pages that render with scripts are read too, and the whole read ends within 20 seconds, inside Chat's 30-second tool timeout; three pages are read at a time at most.

The reader refuses what is not on the public internet:

- Before the browser opens it, the search service refuses an address with credentials, a port other than 80 and 443, a private, loopback, link-local, site-local or reserved IP address, and a name without a dot or a local one such as `localhost`, `.local`, `.lan` or `.internal`.
  It reads an IPv4 address in the short, octal, hex and decimal forms a browser takes, such as `127.1` and `0x7f.1`, and an IPv6 one must be global unicast outside the special-purpose blocks; a name is judged by `reader-proxy` at the addresses it resolves to.
- Every connection of the browser, for the page, each redirect and every resource the page loads, goes through `reader-proxy`, which resolves the name once, refuses it when any of its addresses is not public, and connects to the address it checked, so a name that later resolves elsewhere cannot lead inside.
  It accepts ports 80 and 443 alone and serves only the reader's address, not the Docker host's.
  A plain HTTP connection carries one request, the one whose address was checked: the proxy closes it when anything follows, also where the site keeps it open.
- An address this host holds itself counts as public too, so `reader-proxy` refuses every address that answers a connection of 2 hops and writes one line about each to its log (`docker compose logs reader-proxy`).
  That covers this host, its containers and its router, and also any other public server on the same link, whose pages cannot be read then.
  It does not cover a port the router forwards back to this host: a page can reach that service by the router's public address, so protect it as from the internet.
  Where the network itself answers every connection, such as rootless Docker with a user-space network, Docker Desktop, or a firewall or router that takes connections itself, every site is refused and the log says so.
- A page that ends at an address the first rule refuses, the browser's own error page included, is not read.

The reader and the proxy run as unprivileged users with no capabilities and read-only file systems, have no published port and share no network with Chat or the model server.
The reader's DevTools port is forwarded on an internal network to the search service's address alone, as the photo browser's is.
The browser runs without Chromium's own sandbox (`--no-sandbox`), so a page that broke out of its renderer would reach the browser's DevTools port and the other pages read at that time; the container's limits hold the rest.
The search service reads each answer of the browser up to 1 MiB and runs its scripts in a world of their own, which cut every string they return, so a page can neither replace what the scripts call nor make the search service run out of memory.

What the model writes can leave the machine:

- `read_page` opens addresses the model writes, on sites the model picks.
  A page it reads can tell it to open another address with details of the conversation in it, such as `https://example.net/?q=...`, and that site then receives them; the untrusted-content note makes this less likely but does not prevent it.
- Turning web search on in a conversation is the consent to that, for SearXNG and its engines and for every site the model opens.
  Web search, and `read_page` with it, is off in a conversation until it is turned on in **Chat settings**, and turning it off there turns both off; with an accounts file, a member account without the `search` tool group has neither (Adding users, below).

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

This starts a separate photo service with a separate key, internet access and no published port, and beside it the `browser` service, a Chromium that runs Google Lens, Bing Visual Search and TinEye, and `browser-proxy`, the only way out of its Bing Visual Search and TinEye pages.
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
**Bing Visual Search** and **TinEye** send the photo to that engine alone, in the browser.
Bing Visual Search names visually similar items with their pages' titles; TinEye finds copies of the same picture and names the sites and the matching files.
For each of them the service opens the engine's own upload page in English in a new tab, Bing's with `mkt=en-US` and `setlang=en`, puts the photo in the page's file input as a user's pick does, and reads the matches from the results page the engine shows.
That tab opens in a fresh browser context, which holds none of the profile's cookies and sends every request through `browser-proxy`: the page's, its frames', its workers' and its redirects' alike.
The proxy connects to public internet addresses alone and refuses Google's names, each with every name under it, as [deploy/proxy.py](deploy/proxy.py) lists them: `google.` with each ending Google search is served under, such as `google.com` and `google.co.uk`, the `.google` and `.goog` top-level domains and Google's other domains such as `googleapis.com`, `gstatic.com`, `doubleclick.net`, `2mdn.net`, `ampproject.org`, `recaptcha.net`, `youtube.com` and `goo.gl`, so the analytics those pages load are not fetched.
It matches names only: a request to a Google server by its IP address, or by a name outside that list such as a site Google hosts for someone else, is not refused, though it carries none of the profile's cookies.
The engine receives the photo as it receives a user's, after its own script has resized it, in Bing's case.
For Google Lens the photo service drives the browser over its DevTools port: it opens Google's image search, declines the cookie banner, posts the photo as Google's own upload form does and reads the result links.
The browser forwards that port on an internal network and accepts a connection only from the photo service's address there, so neither the other services nor the Docker host can drive it; the browser reaches the internet on a network of its own.
Its profile, in the `browser-profile` volume, keeps Google's cookies and the browser's history, which lists every Google Lens results address the service opened; the page cache stays in the container's temporary memory and goes with it.
Bing Visual Search's and TinEye's cookies and history stay in their context's memory and go when the search ends, Bing's results address included, which carries the text Bing recognized in the photo, such as `q=Samsung+Ddr4+Server+Memory`.
The browser runs as root in its container because Docker creates the profile volume owned by root, and it has no capabilities, cannot gain privileges and has a read-only file system.
Neither `--photo-search=yandex` nor a start without the option removes the volume; once Google Lens, Bing Visual Search and TinEye are off, `docker volume rm llmx-chat_browser-profile` removes the profile and its history, which only Google Lens writes.
Google, Bing or TinEye may answer with a verification page, which the service never solves.
The adapter strips JPEG application segments and comments and removes PNG metadata before sending the copy.
This removes EXIF location and orientation tags, so the copy may appear rotated.
Visible details remain in the image.
Yandex Images is read from its response without signing in or running JavaScript, and Google Lens, Bing Visual Search and TinEye from the page the browser shows, also without signing in.
Yandex Images is asked on its international site, yandex.com, in English: `lang=en` on every address, a redirect's included, and an English `Accept-Language` header; the result titles are the pages' own, so a page in another language keeps its title.
Chat shows candidate source links and their provider or explains why the search returned no candidates.
The service accepts one search every 20 seconds and allows up to 14 seconds for Google Lens, Bing Visual Search or TinEye, 2 more for the browser to close its tab, and 9 for Yandex Images, and the whole search ends within 25 seconds, or 26 when a stuck attempt has to be ended 1 second after its tab grace, before Chat's 30-second tool timeout, so a photo never reaches Yandex Images after Chat gave up on the call.
It pauses a provider for two hours if it refuses the request or requests a CAPTCHA, and a search of a paused provider reports that without sending the photo.
Both limits hold for the whole stack, not for each account: one member's search makes the others wait out the 20 seconds, and a photo a provider refuses pauses that provider for everyone.
Every account's photos reach a provider from the same internet address.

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
- The page reader's browser reaches the internet only through its proxy, which connects to public addresses alone (Reading pages, above).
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
- `python -B docker/deploy/test_stack.py` checks the search tools against a local stand-in for SearXNG, the page reader against a stand-in browser and a real one when found, its proxy against a local site, the Compose file for each device and search mode, and the script against a stand-in `docker`, making no outside queries ([Tests](../docs/TESTS.md)).
