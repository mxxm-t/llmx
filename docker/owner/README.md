# Private Chat stack

From the repository root on Linux with Docker Compose, a Vulkan GPU and a
GGUF in a dedicated model directory, run:

```sh
bash docker/owner/up.sh ~/models/my-model.gguf
```

Open https://localhost:8443 on the Docker host. In single-owner mode the launcher prints the
location of the owner password and a command to export the public
certificate of the local CA. Caddy uses a private CA. Check that the
certificate came from this gateway before trusting it in your browser.
Do not bypass a certificate warning. The script does not change the
host trust store. The first run downloads images and builds the Chat
companion. Model loading can continue after the gateway starts.

For ROCm use the second argument. To reuse a SearXNG server on the
Docker host, supply its search endpoint as the third argument:

```sh
bash docker/owner/up.sh ~/models/my-model.gguf rocm:0
bash docker/owner/up.sh ~/models/my-model.gguf rocm:0 http://host.docker.internal:8888/search
```

The existing endpoint must accept JSON, listen on an address reachable
from the Docker bridge and be trusted to handle search queries. Use HTTPS
for a remote service. No endpoint credentials belong on the command line.
Without the third argument the stack starts private SearXNG and Valkey
containers. Choose one mode. Before changing mode, stop the old stack
using the files from the original invocation so no unused services remain.

## Separate logins

To give people separate histories and workspaces, keep an accounts JSON
file outside the model directory. Use the Chat account format described in
[Chat](../../tools/chat_ui/README.md). Grant the `search` tool group only
to members who may send queries to external services.

```sh
bash docker/owner/up.sh --accounts ~/private/chat-users.json ~/models/my-model.gguf
```

Use the same option on every start. The owner keeps the original Chat
database. Its account name is bound to the data volume on first use.
Re-running the launcher with a revised file restarts Chat, ending in-flight
replies and temporary chats. The launcher copies the file into private
state for the container. Protect both copies.

## Access and data

- Only the HTTPS gateway publishes a port, on IPv4 loopback. Chat and
  inference use internal networks. The model service sees the entire
  model directory read-only, including shards. Keep unrelated files out.
- The owner password, inference key and search key are independently
  generated on first use under `$XDG_STATE_HOME/llmx-owner` or
  `~/.local/state/llmx-owner`. The top directory is restricted to the
  owner. Child files are readable by their container users. Protect the
  directory and backups. Never share the Docker socket or mount the key
  directory as a whole. Restarting keeps the credentials.
- The gateway and the search provider have external network connectivity.
  The built-in search adapter can reach the provider over a private
  network. In external mode only the adapter gains a provider network.
  Search receives the query, not your whole conversation. Tools require
  selection in Conversation settings and approval before use.
- Chat data, certificate state and the optional PDF reader use named
  volumes. The default is a single owner. Separate logins require `--accounts`.
  No sandbox daemon is mounted.
- Web, image and video results link to sources. Web search returns
  snippets. It does not retrieve the full pages or embed them.
  If SearXNG reports unavailable engines, the result includes a warning
  even when other engines returned links. New local installations allow
  eight seconds for a search engine. Existing settings are preserved. The
  adapter cannot upload an attached photo or run a browser.

To stop all running containers in this project without deleting any data:

```sh
docker ps -q --filter label=com.docker.compose.project=llmx-owner | xargs -r docker stop
```

Run the same launcher again to start them. It does not delete containers
from other configurations. For the developer checks, run
`python -B docker/owner/test_search.py`. The tests use loopback fixtures
and make no external queries.
