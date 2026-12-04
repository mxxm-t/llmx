# Qwen3.8-Flash-Next on four MI50s

The comparison uses the four-shard UD-Q4_K_XL GGUF, one sequence, a
2,048-token prompt and a separate 128-token plain decode from empty history.
Both layouts use four MI50s, a 320-token microbatch and no drafter.

## llmx against the published Castagna Veloce results

| Layout | Phase | llmx (tok/s) | Castagna Veloce published (tok/s) | llmx vs published |
| --- | --- | ---: | ---: | ---: |
| Layer split | Prefill | 2368.70 | 2614.7 | -9.4% |
| Layer split | Decode | 59.66 | 52.3 | +14.1% |
| Two tensor-parallel pairs | Prefill | 1527.83 | 1939.2 | -21.2% |
| Two tensor-parallel pairs | Decode | 76.66 | 79.5 | -3.6% |

The llmx values come from main `4def0ba8f` on 2026-12-04. Each layout ran twice on the same four cards and the same four logical CPUs. Each invocation warmed up both phases and measured four repeats per phase. The table keeps all eight repeats with equal weight. Loading ran outside the timers. Other work was active on the host.

| Layout | Prefill, first / second invocation (tok/s) | Decode, first / second invocation (tok/s) |
| --- | ---: | ---: |
| Layer split | 2369.36 / 2368.03 | 59.72 / 59.60 |
| Two tensor-parallel pairs | 1461.49 / 1594.16 | 76.90 / 76.41 |

All layer repeats and seven of the eight staged repeats used seven prompt slices. The other staged repeat used ten.

Castagna used ROCm 7.1 on a host with about 250 GB of RAM and the first card
at high performance level. Its separate MTP serving benchmark reports 79.1
tok/s for layer split and 119.0 tok/s for two pairs with three draft tokens.
[Published benchmarks](https://github.com/benpeterson40/castagna-veloce/blob/3483d462715d61f21ed5877836be35a724446359/docs/BENCHMARKS.md)
and [model settings](https://github.com/benpeterson40/castagna-veloce/blob/3483d462715d61f21ed5877836be35a724446359/docs/models/qwen3.8-flash-next.md).

## Earlier same-host diagnostics at `fa41d1bcd`

On the llmx rig both programs used ROCm 7.2.1, six host threads and F16 KV.
The launch omitted the timing labels. The rig moved both runtimes in both layouts
from their requested CPUs to shared logical CPUs 0, 1, 8 and 9.
Other processes could use those CPUs during the measurements.
Model loading was outside the timers. llmx repeated fixed token IDs.
Stock Castagna drew new IDs on every repetition, so it could select different
experts and read lookup-table pages that its warm-up did not touch.

| Layout | Runtime | Prompt (tok/s, mean +/- SD) | Decode (tok/s, mean +/- SD) |
| --- | --- | ---: | ---: |
| Four-card layer split | llmx | 2371.23 +/- 13.22 | 59.05 +/- 0.07 |
| Four-card layer split | Castagna Veloce | 247.47 +/- 56.55 | 39.08 +/- 0.05 |
| Two tensor-parallel pairs | llmx | 1556.24 +/- 32.03 | 75.93 +/- 0.84 |
| Two tensor-parallel pairs | Castagna Veloce | 169.88 +/- 16.70 | 45.47 +/- 8.98 |

The four cards each negotiated PCIe 4.0 x16. Both processes had the same
36 GiB memory limit on a host with about 63 GiB of RAM. llmx used block-int8
matrix inputs on all four cards, interleaved three runs of layers per card
and split each timed layer-split prompt into seven slices. All four
repetitions count. With two pairs llmx also used seven prompt slices on
every repetition. llmx grouped devices 0+3 and 1+2 and alternated groups
every four layers. Castagna grouped devices 0+1 and 2+3. Both programs saw
the same four cards in the same order. The local pairs comparison therefore
includes the runtimes' choice of communication partners. The layer-split
block ran llmx first. The pairs block ran Castagna first.

Castagna's layer-split prompt rates on this host were 60.12, 175.91, 284.89,
299.82 and 229.27 tok/s. The mean above excludes the first run, following
its published method. The loader reported lazy reads for the 27,466 MiB
per-layer embedding table. Over 111 seconds covering warm-up and prompt
measurements, the container recorded 227,881 major page faults. The host
read 87.18 GB across its disks during that interval, including unrelated
activity. The local run did not reproduce the published prompt rate. It
measures the combined storage and inference workload on this host. The
published result remains the target for the README comparison.

## Reproducing the benchmarks

Use llmx `4def0ba8f` for the published comparison above or `fa41d1bcd612` for the earlier same-host run. Both used the same GGUF.
The llmx settings for a four-card layer split are:

```sh
llmx bench --model "$model" --p 2048 --n 128 --r 4 --ubatch 320 --threads 6 \
  --device rocm:0,rocm:1,rocm:2,rocm:3 --tensor-width 1 --layer-shares 1,1,1,1 \
  --cache-type-k f16 --cache-type-v f16 --dtype int8 --verbose
```

For two tensor-parallel pairs use `--tensor-width 2 --layer-shares 1,1`.
llmx warms up each phase once, then reports its mean and sample standard
deviation across four measured repetitions.

For Castagna Veloce use build `3483d4627` with the environment from its model
guide for the selected layout and the following command. Use `-sm tensor`
for two pairs. Its JSON holds the individual rates. Discard its first
measured repetition as in the published comparison, keeping the raw sample.

```sh
llama-bench -m "$model" -ngl 999 -fa on -b 2048 -ub 320 -ctk f16 -ctv f16 \
  -sm layer -p 2048 -n 128 -r 5 -t 6 -o json -v
```
