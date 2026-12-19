# Faster replies

A drafter guesses the next few tokens, and the model checks them all in one step; every guess it keeps saves a step.
The reply is the same as without a drafter, token for token, greedy or with a seed: only the speed changes.
This page shows which drafter fits your model, how to turn it on, how to see what it kept, and what to do when it does not help.

## Which drafter

`--drafter` takes one source, or a list tried in order:

| `--drafter` | Drafts from | Works with |
|---|---|---|
| `lookup` | The prompt and the reply so far: the tokens that followed the last few tokens the last time they appeared. | Every model. |
| `embedded` | The MTP block a model file carries after its layers. | Qwen 3.5, 3.6 and 3.8 files, Qwen3.8-Flash-Next files and Mistral 5 Nano files that carry one, often with `MTP` in the name. |
| `FILE` | A drafter file beside the model: its MTP blocks, a small draft model with the same tokenizer, or a DFlash2, DFlash, DFly2, DSpark or DSpine file. | The model the file was made for. |
| `lookup,embedded`, `lookup,FILE` | Lookup where the last 8 tokens appeared before, the model's drafter everywhere else. | The usual choice where the model has a drafter. |

Lookup costs almost nothing and pays where the reply repeats the prompt or itself: code edits, quoting, forms, lists.
Where its drafts keep less than half a token per check, it stops drafting for 16 tokens, then tries again.
A drafter that runs a model also pays on new text, at the cost of running it.

## Lookup, on any model

The prompt below asks to rename a variable in a function, so most of the reply is in the prompt already ([code.txt](#the-prompts)).
With the model from [First run](USAGE.md), on the CPU:

```sh
./llmx generate Qwen3-0.6B-Q8_0.gguf --file code.txt -n 256 --temp 0 --drafter lookup
```

```text
dtype: auto -> f16 (model declares bf16); cpu native: block-int16 (Q4/Q5/Q6/MXFP4 decode, wide K-quant and routed Q4/Q5/Q6 prompts), f16 (F8_E4M3), f32 (other products, routers)
pp: 204 tok, 434 ms, 470.31 tok/s
def summarize(orders):
    """Return the total, the average and the largest order value."""
    total = 0
    running_sum = 0
    count = 0
    for order in orders:
        if order.get("cancelled"):
            continue
        value = order["quantity"] * order["unit_price"]
        if order.get("discount"):
            value -= value * order["discount"]
        running_sum += value
        count += 1
        if running_sum > largest:
            largest = running_sum
    if count == 0:
        return {"total": 0, "average": 0, "largest": 0}
    average = running_sum / count
    return {"total": round(running_sum, 2), "average": round(average, 2), "largest": round(largest, 2)}

The function is supposed to be called with the orders as a list of dictionaries. The function is supposed to return the total, average, and largest order value.

But when I call the function with the orders as a list of dictionaries, the function returns the same as before. What is the problem?

The problem is that the function is supposed to return the total, average, and largest order
tg: 256 tok, 4392 ms, 58.28 tok/s
```

The same command without `--drafter` gives the same text at

```text
tg: 256 tok, 6252 ms, 40.95 tok/s
```

so lookup made this reply 42 percent faster.
The small model's edit is wrong, it keeps `total = 0` and changes the `largest` lines, and it is wrong in the same way without a drafter.

`--verbose` adds what the drafter kept, after the ids:

```text
drafts kept: 50/76 34/76 32/75
```

These are from the same command with `--verbose`; read them by draft position: of the drafts checked at the first position after the model's own token, 50 of 76 were kept, and so on for the second and third.
A position kept far less often than the one before it means deeper drafts do not pay; a lower `--draft-max` loses little there.

Run on 2026-12-14 on Windows with a Ryzen 7 5800X, llmx 0.3.0 (`bd8fc268e`).

## A model's own drafter: MTP

Some Qwen 3.5, 3.6 and 3.8 files carry an MTP block after their layers, a small part trained to guess the next tokens; such files usually have `MTP` in the name.
`--drafter embedded` drafts with it, and `lookup,embedded` lets lookup go first where the text repeats.
On one MI50 through ROCm, the same code edit with Qwen3.6-27B MTP Q8_0:

```sh
./llmx generate Qwen3.6-27B-MTP-Q8_0.gguf --file code.txt -n 256 --temp 0 --device rocm:0 --drafter lookup,embedded
```

The reply is the correct edit, then some chatter up to the 256 tokens, the same text as without a drafter.
Its speed line:

```text
tg: 256 tok, 4869 ms, 52.57 tok/s
```

and the speed line of the same command without `--drafter`:

```text
tg: 256 tok, 11074 ms, 23.12 tok/s
```

Each drafter on the same card, in tokens a second of the reply, with the explanation prompt `prose.txt` beside the code edit:

| `--drafter` | Code edit | Explanation |
|---|---:|---:|
| none | 23.12 tok/s | 23.22 tok/s |
| `lookup` | 39.52 tok/s | not run |
| `embedded` | 49.82 tok/s | not run |
| `lookup,embedded` | 52.57 tok/s | 48.19 tok/s |
| none, through Vulkan | 23.66 tok/s | not run |
| `lookup,embedded`, through Vulkan | 55.79 tok/s | not run |

Lookup alone helps the code edit, which repeats the prompt, and the MTP block helps both; together they are fastest on the edit.
With `--verbose`, `lookup,embedded` prints what each kept, the MTP block's drafts first and lookup's as `own drafts kept:`:

```text
drafts kept: 31/39 24/38 21/38
own drafts kept: 45/45 42/45 42/45
verifies fed on the device: 39
```

Lookup drafted 45 times and nearly every draft was kept; the MTP block drafted the other 39 times.
The last line counts the checks the card ran on drafts it made itself, without a round trip to the host.

Run on 2026-12-14 on Linux with one AMD Instinct MI50 (32 GB), with llmx `0.3.0+g042e6c4a1824` in the 0.3.0 `rocm7` and `vulkan` images; each figure is one run.
No other process used the card, but the host ran other jobs, logged every 5 seconds over these runs at load averages of 20 to 40 on its 16 threads, with 3 to 11 threads busy and processes other than llmx using 0.1 to 1.2 threads on average and at most 2.6, so take the speeds as a rough guide; the release's measured speeds are in the [0.3.0 benchmark record](benchmarks/release-0.3.0.md).

## A drafter file

`--drafter FILE` names a file made for the model, and it must match the model's tokenizer; a file that does not is refused before the weights are read.
llmx reads three kinds:

- **MTP blocks** in a file of their own, which draft as `embedded` does; Qwen4-35B-A3B drafts with the MTP head Unsloth publishes beside its files.
- **A draft model**, a small model with the same tokenizer, such as Qwen3.5-0.8B for a larger Qwen 3.5 model.
  It loads on the same devices once the model has its room, and `serve` refuses it.
- **A block drafter file**, which drafts a block of tokens from the model's own layers: DFlash2, DFlash or DSpine beside a Qwen 3.5-family model, DFlash2 beside a Qwen4 model, DFly2 beside Qwen4-35B-A3B or DeepSeek-V4.1-Flash, and DSpark beside Inkling-2-Mini or DeepSeek-V4.1-Flash.

A draft model, Qwen3.5-0.8B Q4_K_M beside Qwen3.5-9B Q4_K_M on the same card:

```sh
./llmx generate Qwen3.5-9B-Q4_K_M.gguf --file code.txt -n 256 --temp 0 --device rocm:0 --drafter lookup,Qwen3.5-0.8B-Q4_K_M.gguf --verbose
```

```text
tg: 256 tok, 2078 ms, 123.18 tok/s
drafts kept: 29/33 25/32 21/31
own drafts kept: 45/46 43/46 42/46
```

| Qwen3.5-9B Q4_K_M, `--drafter` | Code edit |
|---|---:|
| none | 89.55 tok/s |
| `Qwen3.5-0.8B-Q4_K_M.gguf` | 111.81 tok/s |
| `lookup,Qwen3.5-0.8B-Q4_K_M.gguf` | 123.18 tok/s |

The draft model must fit on the cards beside the model: with Qwen3.6-27B Q8_0 on one 32 GB card it did not (Common problems, below).

A DFlash2 file, beside Qwen3.8-27B Q8_0:

```sh
./llmx generate Qwen3.8-27B-Q8_0.gguf --file code.txt -n 256 --temp 0 --device rocm:0 --drafter Qwen3.8-27B-DFlash2-Q8_0.gguf --verbose
```

Of its output, the speed and what was kept:

```text
tg: 256 tok, 4937 ms, 51.86 tok/s
drafts kept: 67/69 59/68 56/68
```

| Qwen3.8-27B Q8_0, `--drafter` | Code edit | Explanation |
|---|---:|---:|
| none | 23.13 tok/s | 23.19 tok/s |
| `Qwen3.8-27B-DFlash2-Q8_0.gguf` | 51.86 tok/s | 44.91 tok/s |
| `lookup,Qwen3.8-27B-DFlash2-Q8_0.gguf` | 55.65 tok/s | not run |

## In the server

`serve` takes the same flags; this server ran in a container, hence `--host 0.0.0.0`:

```sh
./llmx serve Qwen3.6-27B-MTP-Q8_0.gguf --device rocm:0 --drafter lookup,embedded --host 0.0.0.0 --no-auth
```

The code edit as a chat request: `edit.json` holds one user message that asks to rename `total` to `running_sum` in the function and print the whole function, with `"max_tokens": 400`, `"temperature": 0` and thinking turned off:

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d @edit.json > reply.json
jq -r '.choices[0].message.content' reply.json
```

````text
```python
def summarize(orders):
    """Return the total, the average and the largest order value."""
    running_sum = 0
    largest = None
    count = 0
    for order in orders:
        if order.get("cancelled"):
            continue
        value = order["quantity"] * order["unit_price"]
        if order.get("discount"):
            value -= value * order["discount"]
        running_sum += value
        count += 1
        if largest is None or value > largest:
            largest = value
    if count == 0:
        return {"total": 0, "average": 0, "largest": 0}
    average = running_sum / count
    return {"total": round(running_sum, 2), "average": round(average, 2), "largest": round(largest, 2)}
```
````

The reply's `timings` count the checks and the drafts:

```sh
jq -c .timings reply.json
```

```text
{"cache_n":0,"prompt_n":221,"prompt_ms":982.31,"prompt_per_second":224.98,"predicted_n":193,"predicted_ms":3280.0,"predicted_per_second":58.841,"queued_ms":0.036,"prepared_ms":3.601,"steps":5,"verifies":49,"drafted":147,"kept":141,"pass_ms":61.887}
```

The server prints the same as a line for each request:

```text
request: 221 prompt tokens (0 reused), 194 generated, 4 ms preparing, 0 ms queued, 986 ms to first token, 58.8 tok/s, 5 steps, 49 verifies, 147 drafted, 141 kept, 61.89 ms a pass, eos
```

The same server without `--drafter` gave the same reply with

```text
request: 221 prompt tokens (0 reused), 194 generated, 1 ms preparing, 0 ms queued, 980 ms to first token, 16.7 tok/s, 195 steps, 0 verifies, 0 drafted, 0 kept, 59.54 ms a pass, eos
```

`/v1/health` adds up the drafts of every request since the start, by position and by source:

```sh
curl -s http://127.0.0.1:8080/v1/health | jq -c .drafting
```

```text
{"sources":["lookup","embedded"],"since_start":{"drafted":177,"kept":168,"failed":0,"by_position":[{"position":1,"drafted":59,"kept":57},{"position":2,"drafted":59,"kept":56},{"position":3,"drafted":59,"kept":55}],"by_source":[{"source":"proposer","by_position":[[15,15,15],[15,14,15],[15,14,14]]},{"source":"history 8-15","by_position":[[8,8,8],[8,8,8],[8,8,8]]},{"source":"history 16-31","by_position":[[14,13,14],[14,13,13],[14,12,13]]},{"source":"history 32-127","by_position":[[22,21,22],[22,21,21],[22,21,21]]},{"source":"history 128+","by_position":[]}],"own_history":{"drafted":132,"kept":125}}}
```

The fields are described in [API](API.md#get-v1health-and-get-v1live).
The drafter takes card memory: the start line of the server above says `up to 16 sequences over 1600 KV tokens`, where the same file without `--drafter` had 14336.

## How deep to draft

`--draft-max N` is the most tokens a draft holds, 3 by default.
`generate` and `chat` time a plain step and their checks as they run, and draft each time only as deep as pays within `N`.
A deeper draft is not always faster:

```sh
./llmx generate Qwen3-0.6B-Q8_0.gguf --file code.txt -n 256 --temp 0 --drafter lookup --draft-max 8
```

```text
tg: 256 tok, 4952 ms, 51.70 tok/s
```

against 58.28 tok/s with the default of 3, on the same CPU.
The server prices each step by its rows and drafts only where that gains, and turns drafting off by itself while many requests run.

## Options

| Flag | Default | Use it when |
|---|---|---|
| `--drafter lookup` | off | Any model, text that repeats: code edits, quoting, forms. |
| `--drafter lookup,embedded` | off | A model file with an MTP block. |
| `--drafter lookup,FILE` | off | A drafter file made for the model. |
| `--drafter embedded`, `--drafter FILE` | off | To measure the drafter alone, or where the reply's own history misleads. |
| `--draft-max N` | 3 | Measure 2 to 8 on your model and text; 1 to 1023, checked up to 63 a step. |
| `--verbose` | off | To see `drafts kept:` by position. |

`generate`, `chat` and `serve` take both flags, and `bench --model` drafts its `tg` reply with them.

## Common problems

| What you see | What it means | What to do |
|---|---|---|
| `error: --drafter: lookup comes before a drafter that runs a model; give lookup first, as lookup,embedded` | Lookup goes first; a drafter that runs a model comes last. | `--drafter lookup,embedded`. |
| `error: --drafter: off stands alone` | `off` means no drafter. | Give `off` alone, or leave `--drafter` out. |
| `error: --draft-max is the most drafts a drafter makes; give --drafter` | `--draft-max` sizes a drafter's drafts. | Add `--drafter`. |
| `error: inference: this architecture has no embedded drafter` | The model's architecture has no MTP block, as Qwen3-0.6B here. | Use `lookup`, or a file of the model with `MTP` in its name. |
| `error: inference: the file carries no MTP block for an embedded drafter` | The model file has no MTP block. | Download the file of the model with `MTP` in its name, or use `lookup`. |
| `error: inference: the drafter Qwen3-14B-Q8_0.gguf does not pair with Qwen3.6-27B-Q8_0.gguf: tokenizer.ggml.pre is 'qwen2' where the model has 'qwen35'` | The drafter file was made for another model; the message names the first value that differs. | Use the drafter made for this model. |
| `error: serve: Qwen3.5-0.8B-Q4_K_M.gguf is a draft model, which drafts in generate and chat; the server drafts with lookup, embedded, or MTP blocks in a file beside the model` | The server drafts with lookup and MTP blocks, not with a draft model. | `--drafter lookup`, or `lookup,embedded` on a file with an MTP block. |
| `error: placement: the model does not fit the devices' free memory even without its KV, ...` with a drafter file | The model and the drafter together do not fit. | Add a card, take a smaller quantization, or use `lookup`. |
| The server's start line gives far fewer KV tokens with `--drafter` | The drafter and its checks take card memory. | Add a card, or set `--ctx-size` for what one request needs. |
| Slower with the drafter | The drafts are rarely kept: new text the drafter guesses badly. | Check `drafts kept:` with `--verbose`; try `lookup` alone, or no drafter. |

The messages are from the runs above.

## The prompts

`code.txt`:

```text
Below is a Python function, then the same function with the variable `total` renamed to `running_sum` and nothing else changed.

def summarize(orders):
    """Return the total, the average and the largest order value."""
    total = 0
    largest = None
    count = 0
    for order in orders:
        if order.get("cancelled"):
            continue
        value = order["quantity"] * order["unit_price"]
        if order.get("discount"):
            value -= value * order["discount"]
        total += value
        count += 1
        if largest is None or value > largest:
            largest = value
    if count == 0:
        return {"total": 0, "average": 0, "largest": 0}
    average = total / count
    return {"total": round(total, 2), "average": round(average, 2), "largest": round(largest, 2)}

Renamed:

```

`prose.txt` is one line, `The following is a short explanation, for a new programmer, of how a hash table works.`, and an empty line.

Next: [Images](IMAGES.md), for models that read images.
How the drafters, the checks and the depth choice work is in the design record [SPECULATIVE](SPECULATIVE.md).
