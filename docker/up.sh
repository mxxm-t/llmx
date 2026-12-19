#!/usr/bin/env bash
# Starts llmx's deployment (README.md): generates its keys on first use and applies compose.yaml with the profiles for the device and the search mode.
# No credential goes into shell arguments, Compose output or logs.
set -euo pipefail
umask 077
usage() {
    echo "Usage: bash up.sh [--build] [--photo-search[=lens|yandex]] [--accounts FILE] MODEL.gguf [vulkan:0|rocm:0] [SEARXNG_SEARCH_URL]" >&2
    exit 2
}
accounts= files=(-f compose.yaml) rebuild= photos=
while [[ ${1:-} == --* ]]; do
    case $1 in
        --build) files+=(-f compose.build.yaml) rebuild=--build; shift ;;
        --photo-search|--photo-search=lens) photos=lens; shift ;;
        --photo-search=yandex) photos=yandex; shift ;;
        --accounts)
            (( $# >= 3 )) || { echo "Supply an accounts file and a model." >&2; exit 2; }
            accounts=$(realpath -e -- "$2")
            [[ -s $accounts && -f $accounts && -r $accounts ]] || exit 2
            shift 2 ;;
        *) usage ;;
    esac
done
(( $# >= 1 && $# <= 3 )) || usage
model=$(realpath -e -- "$1")
[[ -f $model && -r $model && $model == *.gguf ]] || { echo "Expected a readable GGUF." >&2; exit 2; }
export LLMX_MODELS=${model%/*} LLMX_MODEL=${model##*/} LLMX_DEVICE=${2:-vulkan:0}
[[ -n $LLMX_MODELS && $LLMX_MODELS != "$HOME" ]] || { echo "Place the model in a dedicated directory." >&2; exit 2; }
project=${COMPOSE_PROJECT_NAME:-llmx-chat}
[[ $project =~ ^[a-z0-9][a-z0-9_-]*$ ]] || { echo "Use a Compose project name of lowercase letters, digits, - and _." >&2; exit 2; }
cd -- "$(dirname -- "$0")"
[[ -z $rebuild || -f compose.build.yaml ]] || { echo "--build needs the docker/ directory of a checkout." >&2; exit 2; }
case "$LLMX_DEVICE" in
    rocm:*) profiles=(--profile rocm) unused=(llmx-vulkan) ;;
    vulkan:*) profiles=(--profile vulkan) unused=(llmx-rocm) ;;
    *) echo "Choose a Vulkan or ROCm device." >&2; exit 2 ;;
esac
export SEARCH_URL=${3:-http://searxng:8080/search} SEARCH_NETWORK=queries
if [[ -n ${3:-} ]]; then
    [[ $SEARCH_URL =~ ^https?://[[:alnum:].-]+(:[0-9]+)?/search$ ]] || {
        echo "Use a SearXNG /search endpoint without credentials or query parameters." >&2; exit 2;
    }
    SEARCH_NETWORK=provider
    if [[ $SEARCH_URL == http://* && $SEARCH_URL != http://host.docker.internal[:/]* ]]; then
        echo "Warning: the queries go to $SEARCH_URL unencrypted; use HTTPS for a SearXNG on another machine." >&2
    fi
    unused+=(searxng valkey)
else
    profiles+=(--profile searxng)
fi

export STATE_DIR="${XDG_STATE_HOME:-$HOME/.local/state}/$project"
[[ $STATE_DIR == /* && ! -L $STATE_DIR ]] || exit 2
mkdir -p -- "$STATE_DIR"
[[ -O $STATE_DIR ]] || exit 2
chmod 700 "$STATE_DIR"
state=$(realpath -e "$STATE_DIR")
[[ $state/ != "$LLMX_MODELS/"* ]] || { echo "Keep credentials outside the model directory." >&2; exit 2; }

# Each file has to be readable by a different container user, and only the user running this can traverse the directory on the host.
# A restart preserves all keys.
export CHAT_AUTH_FLAG=--password-file CHAT_AUTH_FILE=owner
if [[ -n $accounts ]]; then
    [[ $accounts != "$LLMX_MODELS/"* ]] || { echo "Keep the accounts file outside the model directory." >&2; exit 2; }
    export CHAT_AUTH_FLAG=--accounts-file CHAT_AUTH_FILE=accounts.json
fi
random_key() { od -An -N32 -tx1 /dev/urandom | tr -d ' \n'; }
keys=(model-key search-key)
# Google Lens, Bing Visual Search and TinEye run in the browser service, which photo search with Yandex Images alone leaves out.
export PHOTO_BROWSER=
if [[ -n $photos ]]; then
    keys+=(photo-key)
    profiles+=(--profile photos)
else
    unused+=(photos)
fi
if [[ $photos == lens ]]; then
    PHOTO_BROWSER=http://browser:9223
    profiles+=(--profile browser)
else
    unused+=(browser browser-proxy)
fi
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
{
    printf '{"servers":[{"name":"search","label":"Search","url":"http://search:9100/mcp","approval":false,"headers":{"Authorization":"Bearer %s"}}' \
        "$(cat "$STATE_DIR/search-key")"
    if [[ -n $photos ]]; then
        printf ',{"name":"photos","label":"Photos","url":"http://photos:9100/mcp","photo_search":true,"headers":{"Authorization":"Bearer %s"}}' \
            "$(cat "$STATE_DIR/photo-key")"
    fi
    printf ']}\n'
} > "$tmp/connections.json"
chmod 444 "$tmp/connections.json"
if ! cmp -s "$tmp/connections.json" "$STATE_DIR/connections.json"; then
    mv -fT "$tmp/connections.json" "$STATE_DIR/connections.json"
    changed=true
fi
if [[ ! -e $STATE_DIR/settings.yml ]]; then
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
compose=(docker compose --env-file /dev/null -p "$project" "${files[@]}")
if [[ $project == llmx-chat ]]; then
    # An earlier installation of the plain compose.yaml, which ran as the project docker: its containers go, and its volumes are copied once and kept.
    # The plain file's project is matched by this directory too, since any compose file in a directory named docker runs as the project docker.
    containers() { docker ps -aq --filter "label=com.docker.compose.project=$1" "${@:2}"; }
    old=$(for service in chat llmx-vulkan llmx-rocm; do
              containers docker --filter "label=com.docker.compose.service=$service" --filter "label=com.docker.compose.project.working_dir=$PWD"
          done)
    if [[ -n $old ]]; then
        docker rm -f $old > /dev/null
        echo "Removed the containers of an earlier installation."
    fi
    for pair in docker_chat-data:chat-data docker_pdf-reader:pdf-reader; do
        from=${pair%%:*} to=${project}_${pair##*:}
        if docker volume inspect "$from" > /dev/null 2>&1 && ! docker volume inspect "$to" > /dev/null 2>&1; then
            docker volume create --label "com.docker.compose.project=$project" --label "com.docker.compose.volume=${pair##*:}" "$to" > /dev/null
            docker run --rm -v "$from:/from:ro" -v "$to:/to" python:3.12-slim cp -a /from/. /to/
            echo "Copied the volume $from to $to; remove $from once Chat works."
        fi
    done
fi
"${compose[@]}" "${profiles[@]}" config --quiet
# A change of device or search mode leaves the other mode's services, which are no longer in the selected profiles.
"${compose[@]}" --profile vulkan --profile rocm --profile searxng --profile photos --profile browser rm -fs "${unused[@]}"
# A cached older image of the same tag may lack files the stack runs, so a start pulls first; a build from a checkout needs no pull.
[[ -n $rebuild ]] || "${compose[@]}" "${profiles[@]}" pull --quiet
if [[ $changed == true ]] && [[ -n $("${compose[@]}" "${profiles[@]}" ps -q chat) ]]; then
    # Renew file mounts when accounts or tool connections change.
    "${compose[@]}" "${profiles[@]}" up -d ${rebuild:+"$rebuild"} --no-deps --force-recreate chat
fi
"${compose[@]}" "${profiles[@]}" up -d ${rebuild:+"$rebuild"}
echo "Chat and Monitor: https://localhost:8443"
if [[ -n $accounts ]]; then
    echo "Use your configured Chat username and password."
else
    echo "Read your owner password from $STATE_DIR/owner"
fi
echo "For first use, trust the local CA only after checking its origin."
echo "To export its public certificate run:"
echo "docker cp \$(docker ps -q --filter label=com.docker.compose.project=$project --filter label=com.docker.compose.service=gateway):/data/caddy/pki/authorities/local/root.crt ./$project.crt"
