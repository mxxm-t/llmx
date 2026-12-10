# Release 0.3.0 speed table

Every rate in the README speed table comes from one build of `00ceff4c2` (`llmx --version` reports `llmx 0.2.1+g00ceff4c25ae numerics 26889a25804248f9`), a ROCm build for gfx906, measured on 2026-12-10.
The release's code is that commit's: `0ef64fcea` and the release commit after it change only documentation and the version string.
One sequence, greedy (temperature 0), no drafter, INT8 activations.
Each cell ran three rounds, the rounds of one cell run one after another, and the table gives the median of the three.
Before every `generate` run and every `serve` start, the model files were dropped from the page cache, so the weights come from storage.

## Hardware and setup

- Four AMD Instinct MI50 cards, 32 GiB each, ROCm 7.2.1 (the build container's runtime); the two-card cells use two of them.
- Host: AMD EPYC 7262, 8 cores, 16 threads, one socket; the runs were pinned to 4 cores with their sibling threads.
- Each run ran in its own container with a 40 GB memory cap and no network.
- The host was shared with other work: the load average at the start of each run is listed with its figures below, and was between 19 and 42 on the 16 threads.
  The runs were not repeated and no run was dropped.

## Prompts

- `p512`, `p2048`: a design-document summarization request of 549 and 2,049 prompt tokens (a short instruction, then document text with one unrelated paragraph in it).
  `p512` goes through the chat template of `serve`, with a distinct note number in front of each request so that no request shares a prefix with another.
- `p16k`: 17,449 tokens cut from the start of a Wikitext-style article text.
- The prompt token counts are what `llmx` printed for each run.

## Commands

`generate` cells, with `MODEL` the first file of the model and `PROMPT` the prompt file:

```
llmx generate MODEL --file PROMPT -n 128 --temp 0 --ignore-eos --verbose --device rocm:0,rocm:1,rocm:2,rocm:3 --tensor-width W --layer-shares S --cache-type-k f16 --cache-type-v f16 --dtype int8
```

The Flash-Next cells run with the default `--ubatch` and `--threads`.

- Qwen3.8-Flash-Next UD-Q4_K_XL, layer split: `--tensor-width 1 --layer-shares 1,1,1,1`.
- Two pairs: `--tensor-width 2 --layer-shares 1,1`.
- One group of four: `--tensor-width 4 --layer-shares 1`.
- Qwen4-35B-A3B Q8_0 (two files), two cards:

```
llmx generate MODEL --file PROMPT -n 256 --temp 0 --ignore-eos --verbose --device rocm:0,rocm:1 --tensor-width 2 --dtype int8 --lookup-storage device
```

Serve cells, Qwen4-35B-A3B Q8_0 on two cards, one server started per round:

```
llmx serve MODEL --device rocm:0,rocm:1 --tensor-width 2 --dtype int8 --lookup-storage device --host-cache-bytes 0 --max-seqs 8 --no-auth --port 18091
```

A client then sent 1, 4 and 8 streamed chat completions at once (`temperature` 0, `ignore_eos`, `max_tokens` 512, `cache_prompt` false) on the `p512` prompt.
Prefill is a request's prompt tokens over its time to first token, so it includes the wait behind the other requests; decode is a request's 511 later tokens over their time.
The total is the sum of the requests' decode rates; the rate over the batch's wall time, prefill included, has the medians 134.3 (c1), 242.9 (c4) and 294.4 (c8) tok/s, and its rounds differ by at most 0.5, 0.4 and 2.7 tok/s.

## Results

Prefill and decode in tok/s, rounds 1 / 2 / 3, then the median, with the load average (1 minute) at each round's start.

| Model | GPUs | Layout | Prompt tokens | Prefill rounds | Prefill median | Decode rounds | Decode median | Load |
| --- | --- | --- | ---: | --- | ---: | --- | ---: | --- |
| Flash-Next UD-Q4_K_XL | 4 | layer split | 2,049 | 2307.87 / 2309.70 / 2154.78 | 2307.87 | 58.28 / 58.28 / 58.21 | 58.28 | 18.8 / 31.6 / 29.3 |
| Flash-Next UD-Q4_K_XL | 4 | two pairs | 2,049 | 1755.13 / 1751.12 / 1748.81 | 1751.12 | 75.10 / 74.68 / 75.34 | 75.10 | 32.2 / 36.1 / 28.6 |
| Flash-Next UD-Q4_K_XL | 4 | one group of 4 | 2,049 | 2208.25 / 2208.60 / 2206.89 | 2208.25 | 83.98 / 84.26 / 84.01 | 84.01 | 32.9 / 41.9 / 27.3 |
| Flash-Next UD-Q4_K_XL | 4 | one group of 4 | 17,449 | 1772.29 / 1771.43 / 1770.88 | 1771.43 | 83.64 / 83.61 / 83.46 | 83.61 | 34.0 / 34.9 / 25.0 |
| Qwen4-35B-A3B Q8_0 | 2 | one group of 2 | 2,049 | 3138.56 / 3139.53 / 3136.71 | 3138.56 | 136.43 / 136.02 / 135.89 | 136.02 | 31.3 / 34.1 / 28.9 |
| Qwen4-35B-A3B Q8_0 | 2 | one group of 2 | 17,449 | 2735.83 / 2735.94 / 2736.31 | 2735.94 | 135.14 / 134.92 / 134.70 | 134.92 | 33.4 / 33.4 / 32.4 |

Serve, per request, with the total decode of all requests beside it:

| Requests at once | Prefill per request, rounds | Median | Decode per request, rounds | Median | Total decode, rounds | Median | Load |
| --- | --- | ---: | --- | ---: | --- | ---: | --- |
| 1 | 2144.2 / 2144.6 / 2149.8 | 2144.6 | 144.0 / 144.5 / 144.4 | 144.4 | 144.0 / 144.5 / 144.4 | 144.4 | 29.2 / 24.2 / 24.7 |
| 4 | 674.7 / 676.4 / 675.5 | 675.5 | 77.7 / 77.8 / 78.0 | 77.8 | 310.9 / 311.2 / 312.1 | 311.2 | 28.8 / 24.1 / 24.6 |
| 8 | 405.0 / 320.7 / 321.0 | 321.0 | 53.1 / 53.5 / 53.3 | 53.3 | 425.2 / 427.8 / 426.5 | 426.5 | 28.4 / 24.2 / 24.4 |

The `serve` load figures were taken before each group of requests in rounds 1, 2 and 3.
Between rounds, the Flash-Next layer-split prefill varied by 6.7%, round 3 being the slow one, and the eight-request `serve` prefill by 26%, round 1 being the fast one; every other prefill figure varied by under 0.4% and every decode figure by under 0.9%.
