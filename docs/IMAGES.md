# Images

Some models read images as well as text.
Give such a model its vision encoder, the `mmproj` file published beside the text file, and the images go into the user message ahead of its text.
This page shows how, in the terminal and through the server, and what is refused.

## Which models

Image input works with the Qwen 3.5, 3.6 and 3.8 files, Qwen3.8-Flash-Next and Qwen4-35B-A3B (`qwen35`, `qwen35moe` and `qwen4exp`) and with Inkling-2-Mini on the CPU, Vulkan and ROCm, with Mistral 5 Nano and Flash (Preview, `nemochonk`) on the devices that run their text ([Models](MODELS.md); the published Nano file is checked on the CPU and on four MI50s under ROCm), and with DeepSeek-V4.1-Flash's `-vl` files on Vulkan and ROCm ([Models](MODELS.md)).
Download the encoder from the same repository as the text file: it is a GGUF with `mmproj` in its name, such as `mmproj-BF16.gguf`, and it must be the one made for that model.
Images are PNG or JPEG files.

## In the terminal

`--mmproj` names the encoder and `--image` the image, with `--chat`, since the image goes into the one user message the chat template builds.
The examples use Qwen3.5-0.8B Q4_K_M with its `mmproj-BF16.gguf`, and the image `tests/data/images/photo-300x200.jpg` from the llmx source, a 300 by 200 checkerboard in rainbow colours:

```sh
./llmx generate Qwen3.5-0.8B-Q4_K_M.gguf "Describe this image in one sentence." --chat --mmproj mmproj-BF16.gguf --image photo-300x200.jpg -n 128 --temp 0
```

```text
dtype: auto -> f16 (model declares bf16); cpu native: block-int16 (Q4/Q5/Q6/MXFP4 decode, wide K-quant and routed Q4/Q5/Q6 prompts), f16 (F8_E4M3), f32 (other products, routers)
pp: 91 tok, 264 ms, 344.05 tok/s
 A colorful gradient background featuring a checkerboard pattern of rainbow hues.
tg: 13 tok, 286 ms, 45.38 tok/s
```

The 91 prompt tokens are the chat template, the text and the image's rows, which the encoder made from the picture.

Several images go in one list, comma-separated, in the order given; here the same picture beside its gray version, `tests/data/images/gray-300x200.jpg`:

```sh
./llmx generate Qwen3.5-0.8B-Q4_K_M.gguf "What differs between these two images?" --chat --mmproj mmproj-BF16.gguf --image photo-300x200.jpg,gray-300x200.jpg -n 128 --temp 0
```

```text
dtype: auto -> f16 (model declares bf16); cpu native: block-int16 (Q4/Q5/Q6/MXFP4 decode, wide K-quant and routed Q4/Q5/Q6 prompts), f16 (F8_E4M3), f32 (other products, routers)
pp: 163 tok, 457 ms, 356.50 tok/s
The two images are nearly identical, as they both feature a checkered pattern on a transparent background. However, there is a subtle difference in their color and lighting:

-   **Image 1:** This image displays a vibrant, multi-colored gradient. The colors transition smoothly from purple/blue on the left to orange/red on the right, and from green to yellow on the far right. The overall tone is bright and colorful.
-   **Image 2:** This image shows a monochromatic gradient. It is composed of shades of gray, ranging from very light gray to dark gray. The lighting creates a soft, diffused
tg: 128 tok, 3112 ms, 41.14 tok/s
```

The reply stops at `-n 128` tokens.

Run on 2026-12-14 on Windows with a Ryzen 7 5800X, llmx 0.3.0 (`bd8fc268e`).

On a GPU, add the device; the encoder runs on the device that holds the model's embedding:

```sh
./llmx generate Qwen3.5-0.8B-Q4_K_M.gguf "Describe this image in one sentence." --chat --mmproj mmproj-BF16.gguf --image photo-300x200.jpg -n 128 --temp 0 --device rocm:0
```

```text
dtype: auto -> f16 (model declares bf16); rocm:0 native: f16 (F16/F8_E4M3 tile inputs), block-int16 (Q8_0/Q4_K/Q5_K/Q6_K/Q5_0/Q5_1/Q4_0/Q4_1/IQ4_NL/MXFP4/NVFP4/Q2_K/Q3_K/IQ4_XS/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ1_S/IQ1_M/Q1_0/Q2_0 rows, and tiles on the 16-bit dot), f32 (F32 weights, BF16/F16/TQ1_0/TQ2_0/F8_E4M3 rows)
pp: 91 tok, 20 ms, 4568.17 tok/s
 A colorful gradient background featuring a checkerboard pattern of rainbow hues.
tg: 13 tok, 199 ms, 65.44 tok/s
```

Through Vulkan, `--device vulkan:0`:

```text
dtype: auto -> f16 (model declares bf16); vulkan:0 native: f16 (NVFP4 tile inputs, F8_E4M3), block-int16 (quantized rows and eligible tiles; TQ1_0/TQ2_0/IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ3_XXS/IQ2_S/IQ3_S/IQ4_NL/IQ4_XS rows on lookup-dot profiles), f32 (TQ1_0/TQ2_0/IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ3_XXS/IQ2_S/IQ3_S/IQ4_NL/IQ4_XS fallback, other products, routers)
pp: 91 tok, 529 ms, 171.87 tok/s
 A colorful gradient background featuring a checkerboard pattern of rainbow hues.
tg: 13 tok, 198 ms, 65.64 tok/s
```

Run on 2026-12-16 on Linux with one AMD Instinct MI50, with the 0.3.0 release binary of the 0.3.0 `rocm7` and `vulkan` images, which `--version` prints as `llmx 0.3.0+g38aa58b5c205 numerics c2487a66583726df`.
The card was held for these runs alone, while the host ran other jobs whose load was not recorded, so the speeds are a rough guide.

Qwen4-35B-A3B takes Unsloth's `mmproj-BF16.gguf` from `unsloth/Qwen4-35B-A3B-GGUF` beside its own text file; here its Q8_0 file over two GPUs, split by tensors:

```sh
./llmx generate Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf "Describe this image in one sentence." --chat --mmproj mmproj-BF16.gguf --image photo-300x200.jpg -n 384 --temp 0 --device rocm:0,rocm:1 --tensor-width 2
```

```text
pp: 101 tok, 96 ms, 1054.88 tok/s
The user wants a one-sentence description of the image. Let me look carefully: it's a gradient background with a fine checkered/grid pattern overlay, ...</think>A colorful gradient background blending hues of blue, purple, pink, green, and yellow, overlaid with a fine checkered grid pattern that gives it a pixelated texture.
tg: 122 tok, 1470 ms, 83.01 tok/s
```

The model thinks first, as its chat template asks; the reply follows `</think>`.
Run on 2026-12-18 on Linux with two AMD Instinct MI50s, llmx 0.3.0 (`5ebb8a876`), the cards held for this run alone while the host ran other jobs.

## Fewer tokens for an image

A larger image takes more tokens: more to read before the reply starts, and more of the context.
`--image-max-tokens N` holds each image to at most `N` tokens by resizing it smaller; the encoder's own bound is the default:

```sh
./llmx generate Qwen3.5-0.8B-Q4_K_M.gguf "Describe this image in one sentence." --chat --mmproj mmproj-BF16.gguf --image photo-300x200.jpg --image-max-tokens 16 -n 128 --temp 0
```

```text
dtype: auto -> f16 (model declares bf16); cpu native: block-int16 (Q4/Q5/Q6/MXFP4 decode, wide K-quant and routed Q4/Q5/Q6 prompts), f16 (F8_E4M3), f32 (other products, routers)
pp: 33 tok, 131 ms, 252.84 tok/s
 A colorful gradient background featuring a mix of pink, purple, green, and blue hues with a subtle dotted pattern.
tg: 23 tok, 524 ms, 43.86 tok/s
```

The prompt drops from 91 tokens to 33, and the model sees less detail.
`N` takes the suffixes `--ctx-size` takes, so `4k` is 4096.

## Through the server

Start the server with the encoder, and `--image-max-tokens` if you want it; this one ran in a container, hence `--host 0.0.0.0`:

```sh
./llmx serve Qwen3.5-0.8B-Q4_K_M.gguf --mmproj mmproj-BF16.gguf --device rocm:0 --host 0.0.0.0 --no-auth
```

A chat request sends each image as an `image_url` part holding a `data:` URL of the PNG or JPEG file in base64; the server fetches no `http`, `https` or `file` URL.
The request also turns the model's thinking off through `chat_template_kwargs`:

```sh
img=$(base64 -w0 photo-300x200.jpg)
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,'"$img"'"}},{"type":"text","text":"Describe this image in one sentence."}]}],"max_tokens":128,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}' | jq -r '.choices[0].message.content'
```

```text
 A colorful gradient background featuring a checkerboard pattern of rainbow hues.
```

`/v1/tokenize` counts the tokens of the same message, the image included, without running the model:

```sh
curl -s http://127.0.0.1:8080/v1/tokenize -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,'"$img"'"}},{"type":"text","text":"Describe this image in one sentence."}]}]}' | jq .count
```

```text
91
```

The server prints two lines for each new image, then the request's line:

```text
server: an image of grid 14x20, 70 rows: decoded in 2.7 ms, resized in 2.0 ms, hashed in 0.1 ms
server: an image of 70 rows encoded in 38 pieces, 37.4 ms from its first piece to its rows
request: 91 prompt tokens (0 reused), 13 generated, 10 ms preparing, 0 ms queued, 83 ms to first token, 233.0 tok/s, 14 steps, 0 verifies, 0 drafted, 0 kept, 3.96 ms a pass, eos
```

A picture above about 95 KB is too long for one argument of a Linux command, so give curl the request on its standard input.
Mistral 5's thinking has no off switch; its template takes `reasoning_effort` `low`, `high` or `max` instead.
This is Mistral 5 Nano, from `llmx serve NemoChonk-Nano-95B-A7B-Preview-MXFP4_BF16.gguf --mmproj mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf --device cpu --ctx-size 8192 --no-auth`:

```sh
base64 -w0 photo-300x200.png | jq -R '{messages: [{role: "user", content: [{type: "image_url", image_url: {url: ("data:image/png;base64," + .)}}, {type: "text", text: "Describe this image in one sentence."}]}], reasoning_effort: "low", max_tokens: 512, temperature: 0}' |
  curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d @- | jq -r '.choices[0].message.content'
```

```text
A vibrant checkerboard pattern with a smooth rainbow gradient shifting from magenta and purple through blue and green to yellow.
```

Run on 2026-12-25 on the CPU, 12 threads of a shared machine: 22 s to the first token of 118 prompt tokens, 96 of them the image's rows, then about 1.5 tokens a second.

A follow-up turn about the same image reuses the conversation past it, as any chat does ([conversation cache](CONVERSATION-CACHE.md)).
An image URL the server does not fetch is refused:

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/cat.jpg"}},{"type":"text","text":"Describe this image."}]}]}'
```

```text
{"error":{"message":"an image must be given as a data: URL; http, https and file URLs are not fetched","type":"invalid_request_error"}}
```

The routes and every field are in [API](API.md#images).

## Options

| Flag | Default | Use it when |
|---|---|---|
| `--mmproj PATH` | none | Always, to read images: the model's vision encoder file. `generate`, `logits` and `serve` take it. |
| `--image PATH[,PATH...]` | none | With `generate --chat` or `logits --chat`: the images of the one user message. |
| `--image-max-tokens N` | the encoder's | Large images or a short context: fewer tokens and less detail per image. |

A file name that holds a comma cannot be given to `--image`.
With `--drafter`, the output is the same as without; the drafts come from the text, never from an image ([Faster replies](FASTER-REPLIES.md)).

## Common problems

| What you see | What it means | What to do |
|---|---|---|
| `error: --image needs the vision encoder --mmproj names` | `--image` was given without the encoder. | Add `--mmproj` with the model's `mmproj` file. |
| `error: --image places its images in the one user message --chat sends` | The images go into a chat message. | Add `--chat`. |
| `error: inference: the model takes no image rows` | The model reads no images, as Qwen3-0.6B here. | Use a model from Which models, above. |
| `error: inference: the vision encoder's rows are 1024 wide and the model's embedding 2560` | The encoder was made for another model; here Qwen3.5-0.8B's beside Qwen3.5-4B. | Download the `mmproj` file from the model's own repository. |
| `400` `an image must be given as a data: URL; http, https and file URLs are not fetched` | The server takes images only as `data:` URLs. | Send the file's bytes in base64, as above. |
| `400` on a server started without `--mmproj` | The server has no encoder. | Restart it with `--mmproj`. |
| `413` | The images do not fit what one request may hold. | Send fewer or smaller images, or lower `--image-max-tokens`. |

The messages are from the runs above.

How images are decoded, resized and encoded, and the checks against the reference, are in the design record [VISION](VISION.md).

Next: [Chat UI](CHAT-UI.md), to give your users a chat in the browser.
