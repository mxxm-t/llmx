# Troubleshooting

Find the message you see in the tables below: each row says what it means and what to do, and the page it comes from explains more.
The messages are quoted as llmx 0.3.0 and the chat companion print them, from runs shown on the page each section links.
A usage error prints the whole help page first and the `error:` line last, so look at the end of the output.

## Installing and starting

| What you see | What it means | What to do |
|---|---|---|
| `Illegal instruction` as soon as llmx starts | The CPU lacks AVX2, FMA or F16C. | Use a newer CPU; no build runs without them. |
| ``./llmx: /lib/x86_64-linux-gnu/libc.so.6: version `GLIBC_2.35' not found (required by ./llmx)`` | The Linux system's C library is older than the binary needs (here Ubuntu 20.04). | Use Ubuntu 22.04, Debian 12 or later, the Docker image, or build from source ([Install](INSTALL.md#common-problems)). |
| `c++: fatal error: Killed signal terminated program cc1plus` | A build of every target ran out of memory, several compilers at once. | Build `--target llmx`, or give `--parallel` a smaller number such as `--parallel 4`. |
| `error: pull: curl transfer failed (exit 22, HTTP 401)` | The repository name is wrong, or the model is gated. | Check the name on Hugging Face; for a gated model set `HF_TOKEN`. |

## Loading a model

| What you see | What it means | What to do |
|---|---|---|
| `error: cannot open file: Qwen3-0.6B-Q8.gguf` | No file at that path. | Check the path; `pull` prints where it saved the model. |
| `error: not a GGUF file (bad magic)` | The path is not a model file, or the download is incomplete. | Give the `.gguf` file; run `pull` again to resume a download. |
| `error: pull: no GGUF file matches quant Q2_K` | The repository has no file of that type. | Look at the repository's files on Hugging Face and pick one it has. |
| `error: inference: unsupported metadata general.architecture` | llmx does not run this model family. | Check `general.architecture` with `llmx info`, and see the families it runs in [Models](MODELS.md). |
| `GGUF: tensor NAME has unsupported tensor type N` | The file holds a weight type llmx does not read at all. | Take another file of the model ([Models](MODELS.md#common-problems)). |
| The reply stops mid-sentence | It reached `-n`, 64 tokens by default. | Raise `-n`. |
| The reply is only a long `<think>` block | A thinking model used the tokens on its reasoning. | Raise `-n`, or end the message with `/no_think` on Qwen3 ([First run](USAGE.md#common-problems)). |

## GPUs

| What you see | What it means | What to do |
|---|---|---|
| `error: --device vulkan: this build has no Vulkan backend (LLMX_HAS_BACKEND_VULKAN)` | The binary was built without Vulkan, such as with `build.bat`. | Use a release download, or build with `-DLLMX_HAS_BACKEND_VULKAN=ON` ([BUILD](BUILD.md)). |
| `error: --device rocm: this build has no ROCm backend (LLMX_HAS_BACKEND_ROCM)` | The plain Windows zip has no ROCm. | Take the `-rocm` zip, or use `--device vulkan:0`. |
| `error: vulkan: libvulkan.so.1 is not installed` | No Vulkan loader on the system. | Install the GPU driver (Linux: `libvulkan1` and `mesa-vulkan-drivers`). |
| `error: vulkan: llvmpipe (LLVM 19.1.7, 256 bits) has subgroups narrower than 32 lanes` | Vulkan sees no GPU, only Mesa's software device. | Install the GPU's Vulkan driver; on Linux add your user to the `render` group, and in Docker pass `--device /dev/dri`. |
| `error: vulkan: no device at index 7 of 2` | The number after `vulkan:` is past the devices the driver lists. | Count from 0 in the order `vulkaninfo --summary` prints them ([GPUs](GPUS.md#common-problems)). |
| `error: rocm: no HIP runtime (libamdhip64.so) could be opened` | The ROCm runtime is not installed. | Install ROCm 7 or 10, or use the `rocm7` image. |
| `error: rocm: the HIP runtime did not initialise` | The runtime is there but cannot open the GPU. | Add your user to the `render` group and check that `rocminfo` lists the card; in Docker pass `--device /dev/kfd --device /dev/dri`. |
| `error: rocm: no device 7 (1 seen)` | The number after `rocm:` is past the cards the runtime sees. | Count from 0 in the order `rocminfo` lists the GPUs. |
| `inference: PART needs tensor NAME of type TYPE, which the backend of DEVICE does not support` | That GPU backend cannot run one of the file's weight types. | Take another type of the same model, or another device ([Models](MODELS.md#weight-types)). |
| `error: placement: the model does not fit the devices' free memory even without its KV, ...` | The weights alone are larger than the devices' free memory. | Split it over several GPUs ([Several GPUs](SEVERAL-GPUS.md)), keep a mixture-of-experts model's experts in system memory ([MoE offload](EXPERT-OFFLOAD.md)), or take a smaller file. |

## Several GPUs and MoE offload

| What you see | What it means | What to do |
|---|---|---|
| `error: --tensor-width 2 needs a device list of whole groups: 1 devices listed` | A group needs `N` devices. | List `N` devices for each group. |
| `error: --tensor-width 2: rocm:1 is shared with another process (llmx pid 4711, 28.40 GiB), ...` | Another program computes on a card of the group, which needs its cards alone. | Stop that program, list other cards, or use `--tensor-width 1` ([CLI](CLI.md#devices-another-process-uses)). |
| `error: rocm:0 is shared with another process (llmx pid 4711, 28.40 GiB), whose tensor group needs the device alone; ...` | The card belongs to another process's tensor group, which a second program could stop. | Stop that process or choose another card ([CLI](CLI.md#devices-another-process-uses)). |
| `warning: rocm:0 is shared with another process ...` | Another program computes on the same card; both run, slower, and share its memory. | Nothing, or give each server its own `--kv-tokens`. |
| `error: split: 3 layer shares for 2 devices` | `--layer-shares` takes one number per device, or per group with `--tensor-width`. | Give as many shares as devices or groups. |
| `error: --cpu-moe: a tensor group runs the experts it leaves on the CPU through device slots, and ...` | With `--tensor-width` the cards run those experts through expert slots alone, and the reason after "and" leaves them none. | Leave `--expert-cache 0` out, give the slots a size with `--expert-cache`, or use a layer split, `--device rocm:0,rocm:1 --cpu-moe` ([MoE offload](EXPERT-OFFLOAD.md)). |

## Precision

| What you see | What it means | What to do |
|---|---|---|
| `error: --dtype: expected auto, f16, bf16, f32 or int8`, with the help page | The value is misspelt; the command exits with status 2. | Give one of the five values. |
| `(warning: emulated or wider fallback)` after the `dtype:` line | A device lacks the value and runs the next wider form, or an exact emulation. | Nothing, if the result is what you want; the run is correct, at the wider form's speed ([Precision](DTYPES.md)). |

## Serving

| What you see | What it means | What to do |
|---|---|---|
| `error: serve needs --api-key-file PATH, or --no-auth to serve every client` | No key setting was given. | Add `--api-key-file keys.txt`, or `--no-auth` for a local test. |
| `http: bind to 127.0.0.1:8080 failed` | The port is in use. | `--port 8081`. |
| `401` `{"error":"a key is needed: send it as Authorization: Bearer KEY"}` | The request sent no key, or a wrong one. | Send `Authorization: Bearer KEY` with a line of the key file. |
| `413` | The prompt fills what one request may hold; the message gives both numbers. | Shorten the prompt, raise `--ctx-size`, or use `--context-overflow shift`. |
| `503` | The queue is full; the body says so. | Raise `--max-queue`, raise `--max-seqs` if memory allows, or send fewer requests. |
| `408` | The request did not arrive in time (15 s for the headers, 30 s plus 4 s per MiB for the body). | Check the client and the network. |
| `415` | Under `--no-auth`, the body was not sent as `Content-Type: application/json`. | Set the header. |
| `cached_tokens` stays 0 for chat clients | The client changes the start of the prompt each turn (a timestamp, a request id). | Keep the system message fixed ([Conversation cache](CONVERSATION-CACHE.md#common-problems)). |
| No answer at all | | Try `GET /v1/live`. No answer: the process is down. An answer, but `/v1/health` hangs: the server is stuck; report it with its output. |

The messages of the conversation cache, such as a kept directory that was not adopted after a restart, are in [Conversation cache](CONVERSATION-CACHE.md#common-problems).

## Drafting

| What you see | What it means | What to do |
|---|---|---|
| `error: --drafter: lookup comes before a drafter that runs a model; give lookup first, as lookup,embedded` | Lookup goes first; a drafter that runs a model comes last. | `--drafter lookup,embedded`. |
| `error: --draft-max is the most drafts a drafter makes; give --drafter` | `--draft-max` sizes a drafter's drafts. | Add `--drafter`. |
| `error: inference: this architecture has no embedded drafter` | The model's architecture has no MTP block. | Use `lookup`, or a file of the model with `MTP` in its name. |
| `error: inference: the file carries no MTP block for an embedded drafter` | The model file has no MTP block. | Download the file of the model with `MTP` in its name, or use `lookup`. |
| `error: inference: the drafter Qwen3-14B-Q8_0.gguf does not pair with Qwen3.6-27B-Q8_0.gguf: tokenizer.ggml.pre is 'qwen2' where the model has 'qwen35'` | The drafter file was made for another model; the message names the first value that differs. | Use the drafter file made for your model ([Faster replies](FASTER-REPLIES.md#common-problems)). |
| `error: serve: Qwen3.5-0.8B-Q4_K_M.gguf is a draft model, which drafts in generate and chat; the server drafts with lookup, embedded, or MTP blocks in a file beside the model` | The server drafts with lookup and MTP blocks, not with a draft model. | Use `--drafter lookup` or the model's MTP blocks in the server. |
| The server's start line gives far fewer KV tokens with `--drafter` | The drafter and its checks take card memory. | Add a card, or set `--ctx-size` for what one request needs. |

## Images

| What you see | What it means | What to do |
|---|---|---|
| `error: --image needs the vision encoder --mmproj names` | `--image` was given without the encoder. | Add `--mmproj` with the model's `mmproj` file. |
| `error: --image places its images in the one user message --chat sends` | The images go into a chat message. | Add `--chat`. |
| `error: inference: the model takes no image rows` | The model reads no images. | Use a model that does ([Images](IMAGES.md)). |
| `error: inference: the vision encoder's rows are 1024 wide and the model's embedding 2560` | The encoder was made for another model. | Download the `mmproj` file from the model's own repository. |
| `400` `an image must be given as a data: URL; http, https and file URLs are not fetched` | The server takes images only as `data:` URLs. | Send the file's bytes in base64 ([Images](IMAGES.md#common-problems)). |

## Chat UI

| What you see | What it means | What to do |
|---|---|---|
| `server.py: error: Non-loopback listening needs --password-file or --accounts-file, and --public-origin`, after the usage lines | `--host` is not loopback, and the password or the address is missing. | Give both ([Chat UI](CHAT-UI.md#open-it-to-other-machines)), or leave `--host` out. |
| `server.py: error: Use an owner password of 12 to 1024 characters` | The password file holds a shorter or longer password. | Write a longer one, as above. |
| `Unavailable` at the top right, in place of `Connected` | The companion cannot reach the server. | Check `--upstream`: the server must be running, and its start line names its address. |
| A saved conversation's model is marked unavailable | The server now runs another model. | Choose the model the server runs, or start a server with the old one. |
| No live rates while a reply is written | The server does not report its requests in `/v1/health`. | Nothing to fix: the final statistics still come with the reply. |

## Slower than expected

| What you see | What it means | What to do |
|---|---|---|
| The first reply of a process starts slowly | The GPU's kernels are prepared on first use. | Measure with `llmx bench`, which warms up; a server pays this once. |
| One request replies no faster on two cards than on one | A layer split runs one card at a time for a single request. | Use a tensor group ([Several GPUs](SEVERAL-GPUS.md)). |
| A mixture-of-experts reply is slow with `--cpu-moe` | The experts without a slot on the card run on the CPU, since the card's free memory held few. | Use the smallest `--n-cpu-moe`, add a routing profile, or split the model over more cards ([MoE offload](EXPERT-OFFLOAD.md)). |
| Slower with a drafter | The drafts are rarely kept: new text the drafter guesses badly. | Check `drafts kept:` with `--verbose`; try `lookup` alone, or no drafter. |
| The first token takes long on a server | Either the request waits for a place (`requests.now.queued` above 0), or a long prompt is being read. | Check `queued` in the request line; for long chats, see the [conversation cache](CONVERSATION-CACHE.md). |
| Replies pause while another user sends a long prompt | Prompts are read in slices between reply steps. | A smaller `--ubatch` shortens the pauses and reads prompts slower ([Tuning](TUNING.md)). |

[Tuning](TUNING.md) shows how to measure a setup and which settings change its speed.

## Reporting a problem

If nothing here fits, open an issue on GitHub with the command, its whole output and the version line:

```sh
./llmx --version
```

```text
llmx 0.3.0+gbd8fc268eec5 numerics d4d1aa5a35f57577
```

The version names the release and the commit it was built from.
