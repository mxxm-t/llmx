# llmx

llmx runs large language models on your own machine: on the CPU, on AMD and NVIDIA GPUs through Vulkan, and on AMD GPUs through ROCm.
It reads GGUF files and dense Qwen3 and Qwen 3.5 safetensors directories, downloads models from Hugging Face, chats in the terminal and serves an OpenAI-compatible API, and it splits one model over several GPUs when it does not fit on one.
Models include Qwen3, Qwen3.5 to Qwen3.8 and Inkling-2-Mini on the CPU, Vulkan and ROCm, Qwen3.8-Flash-Next, Qwen4 such as Qwen4-35B-A3B and DeepSeek-V4.1-Flash on Vulkan and ROCm, and MiniMax-M3.1-Flash and SenseNova-Loop-9B on the CPU, with their GPU support in development; the model table in the repository's README has the details.

Source, documentation and release notes: https://github.com/mxxm-t/llmx

## Tags

| Tag | What it holds |
|---|---|
| `nightly-vulkan`, `X.Y.Z-vulkan`, `vulkan` | llmx with the Vulkan loader and Mesa drivers (RADV for AMD cards); also runs on the CPU |
| `nightly-rocm7`, `X.Y.Z-rocm7`, `rocm7` | llmx with the ROCm 7 HIP runtime for AMD GPUs |
| `nightly-rocm10`, `X.Y.Z-rocm10`, `rocm10` | the same llmx binary with the ROCm 10.2 HIP runtime, which still runs it on MI50 (gfx906) cards |
| `nightly-chat`, `X.Y.Z-chat`, `chat` | the Chat companion, the health dashboard and the deployment's search tools, for use with a running llmx server |

The `nightly-` tags are the newest build of the repository's `main`, a version's tags such as `X.Y.Z-vulkan` that release, and the unversioned tags the latest published release. Release notes list the exact images and digests for each version; there is no `latest` tag, so name the backend you want.
The same images are on GitHub: `ghcr.io/mxxm-t/llmx`.
Images are signed with cosign; the public key `cosign.pub` is attached to each GitHub release:

```sh
cosign verify --key cosign.pub mxxm/llmx:X.Y.Z-rocm7
```

## Quick start

The Vulkan and ROCm images run `llmx`. Mount a host directory at `/models` so the downloaded weights are available to each command.

Download a model:

```sh
model=$(docker run --rm -v "$HOME/models:/models" mxxm/llmx:nightly-vulkan \
  pull Qwen/Qwen3-0.6B-GGUF:Q8_0 --cache-dir /models)
```

The shell variable `model` holds the path inside the container. You can also set it to the path of a GGUF file you already have, such as `model=/models/my-model.gguf`.

Chat on an AMD or NVIDIA GPU through Vulkan:

```sh
docker run --rm -it --device /dev/dri -v "$HOME/models:/models" mxxm/llmx:nightly-vulkan \
  chat "$model" -n 512 --device vulkan:0
```

Chat on an AMD GPU through ROCm:

```sh
docker run --rm -it --device /dev/kfd --device /dev/dri --group-add video \
  -v "$HOME/models:/models" mxxm/llmx:nightly-rocm7 \
  chat "$model" -n 512 --device rocm:0
```

`mxxm/llmx:nightly-rocm10` takes the same command on the ROCm 10.2 runtime.

Serve an OpenAI-compatible API on local port 8080. Create `$HOME/llmx-keys.txt` with one key per line. Each key needs at least 16 printable ASCII characters without spaces.

```sh
docker run --rm --device /dev/kfd --device /dev/dri --group-add video \
  -v "$HOME/models:/models" -v "$HOME/llmx-keys.txt:/run/llmx-keys:ro" \
  -p 127.0.0.1:8080:8080 mxxm/llmx:nightly-rocm7 \
  serve "$model" --device rocm:0 --host 0.0.0.0 --port 8080 --api-key-file /run/llmx-keys
```

Send your key in the `Authorization: Bearer KEY` header.
Without `--device` llmx runs on the CPU.
Use `llmx --help` for the command list and `llmx serve --help` for server options.

## Chat, search and HTTPS in one command

On a Linux machine with Docker Compose, two files from the repository start `llmx serve`, Chat with a login, web search and an HTTPS gateway on `127.0.0.1:8443` from these images, generating every key on the first start:

```sh
mkdir llmx && cd llmx
curl -fLO https://raw.githubusercontent.com/mxxm-t/llmx/main/docker/compose.yaml
curl -fLO https://raw.githubusercontent.com/mxxm-t/llmx/main/docker/up.sh
bash up.sh ~/models/Qwen3-0.6B-Q8_0.gguf    # add rocm:0 for ROCm
```

`docker/README.md` in the repository is the guide.

## Options worth knowing

- `--device rocm:0,rocm:1` splits a model's layers over several GPUs, and `--tensor-width 2` splits every layer over a group of them.
- `--dtype int8` runs the matrix products on 8-bit activations, as the speed table below does on MI50 cards; the weights are unchanged and every sum stays F32.
- `--kernels generic` turns off the MI50 (gfx906) kernel set, which runs by default and gives the same results.
- `--numerics relaxed` allows faster kernels that sum in another order; the default `exact` keeps the reference order bit for bit.
- `--lookup-storage auto|device|file|host` chooses where a model's large lookup tables live; `host` and `file` leave the GPU memory to the layers and the cache.

The full list is in `docs/CLI.md` in the repository.

## How fast is it

The README's speed table gives measured prefill and decode rates for this release on MI50 cards, with the benchmark record behind it: https://github.com/mxxm-t/llmx#how-fast-is-it

## License

MIT. See the repository for details.
