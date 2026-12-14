#!/usr/bin/env bash
# One local owner. No API credentials in shell arguments, Compose output or logs.
set -euo pipefail
umask 077
accounts=
if [[ ${1:-} == --accounts ]]; then
    (( $# >= 3 )) || { echo "Supply an accounts file and a model." >&2; exit 2; }
    accounts=$(realpath -e -- "$2")
    [[ -s $accounts && -f $accounts && -r $accounts ]] || exit 2
    shift 2
fi
if (( $# < 1 || $# > 3 )); then
    echo "Usage: bash docker/owner/up.sh [--accounts FILE] MODEL.gguf [vulkan:0|rocm:0] [SEARXNG_SEARCH_URL]" >&2
    exit 2
fi
model=$(realpath -e -- "$1")
[[ -f $model && -r $model && $model == *.gguf ]] || { echo "Expected a readable GGUF." >&2; exit 2; }
export MODEL_DIR=${model%/*} MODEL_NAME=${model##*/} MODEL_DEVICE=${2:-vulkan:0}
[[ -n $MODEL_DIR && $MODEL_DIR != "$HOME" ]] || { echo "Place the model in a dedicated directory." >&2; exit 2; }
cd -- "$(dirname -- "$0")"
files=(-f compose.yaml)
case "$MODEL_DEVICE" in
    rocm:*) export MODEL_IMAGE=mxxm/llmx:rocm7; files+=(-f rocm.yaml) ;;
    vulkan:*) export MODEL_IMAGE=mxxm/llmx:vulkan ;;
    *) echo "Choose a Vulkan or ROCm device." >&2; exit 2 ;;
esac
export SEARCH_URL=${3:-http://searxng:8080/search}
if [[ -n ${3:-} ]]; then
    [[ $SEARCH_URL =~ ^https?://[[:alnum:].-]+(:[0-9]+)?/search$ ]] || {
        echo "Use a SearXNG /search endpoint without credentials or query parameters." >&2; exit 2;
    }
    files+=(-f external.yaml)
else
    files+=(-f local.yaml)
fi

export STATE_DIR="${XDG_STATE_HOME:-$HOME/.local/state}/llmx-owner"
[[ $STATE_DIR == /* && ! -L $STATE_DIR ]] || exit 2
mkdir -p -- "$STATE_DIR"
[[ -O $STATE_DIR ]] || exit 2
chmod 700 "$STATE_DIR"
state=$(realpath -e "$STATE_DIR")
[[ $state/ != "$MODEL_DIR/"* ]] || { echo "Keep credentials outside the model directory." >&2; exit 2; }

# Each file has to be readable by a different container user. Only the owner
# can traverse the directory on the host. A restart preserves all keys.
export CHAT_AUTH_FLAG=--password-file CHAT_AUTH_FILE=owner
if [[ -n $accounts ]]; then
    [[ $accounts != "$MODEL_DIR/"* ]] || { echo "Keep the accounts file outside the model directory." >&2; exit 2; }
    export CHAT_AUTH_FLAG=--accounts-file CHAT_AUTH_FILE=accounts.json
fi
random_key() { od -An -N32 -tx1 /dev/urandom | tr -d ' \n'; }
keys=(model-key search-key)
if [[ -z $accounts ]]; then keys+=(owner); fi
for name in "${keys[@]}"; do
    key=$STATE_DIR/$name
    if [[ ! -e $key ]]; then
        ( set -o noclobber; random_key > "$key" )
    fi
    [[ -f $key && ! -L $key && -s $key ]] || exit 2
    if [[ $name != owner ]] && ! grep -Eq '^[0-9a-f]{64}$' "$key"; then exit 2; fi
    chmod 444 "$key"
done
tmp=$(mktemp -d "$STATE_DIR/.init.XXXXXXXX")
trap 'rm -f -- "$tmp/connections.json" "$tmp/settings.yml" "$tmp/accounts.json"; rmdir -- "$tmp"' EXIT
changed=false
if [[ -n $accounts ]] && ! cmp -s -- "$accounts" "$STATE_DIR/accounts.json"; then
    changed=true
    install -m 444 -- "$accounts" "$tmp/accounts.json"
    mv -fT "$tmp/accounts.json" "$STATE_DIR/accounts.json"
fi
printf '{"servers":[{"name":"search","label":"Search","url":"http://search:9100/mcp","approval":true,"headers":{"Authorization":"Bearer %s"}}]}\n' \
    "$(cat "$STATE_DIR/search-key")" > "$tmp/connections.json"
chmod 444 "$tmp/connections.json"
if ! cmp -s "$tmp/connections.json" "$STATE_DIR/connections.json"; then
    mv -fT "$tmp/connections.json" "$STATE_DIR/connections.json"
fi
if [[ -z ${3:-} && ! -e $STATE_DIR/settings.yml ]]; then
    cat > "$tmp/settings.yml" <<YAML
use_default_settings: true
server:
  secret_key: "$(random_key)"
  limiter: false
  image_proxy: false
search:
  formats: [html, json]
outgoing:
  request_timeout: 8.0
  max_request_timeout: 20.0
valkey:
  url: valkey://valkey:6379/0
YAML
    chmod 444 "$tmp/settings.yml"
    mv -T "$tmp/settings.yml" "$STATE_DIR/settings.yml"
fi
compose=(docker compose --env-file /dev/null -p llmx-owner "${files[@]}")
"${compose[@]}" config --quiet
if [[ $changed == true ]] && [[ -n $("${compose[@]}" ps -q chat) ]]; then
    # Renew the bind mount even when only the contents of the account file changed.
    "${compose[@]}" up -d --build --no-deps --force-recreate chat
fi
"${compose[@]}" up -d --build
echo "Chat and Monitor: https://localhost:8443"
if [[ -n $accounts ]]; then
    echo "Use your configured Chat username and password."
else
    echo "Read your owner password from $STATE_DIR/owner"
fi
echo "For first use, trust the local CA only after checking its origin."
echo "To export its public certificate run:"
echo "docker cp \$(docker ps -q --filter label=com.docker.compose.project=llmx-owner --filter label=com.docker.compose.service=gateway):/data/caddy/pki/authorities/local/root.crt ./llmx-owner.crt"
