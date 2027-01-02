# Device tuning

What the kernel and speed work on llmx has learned, distilled so a new tuning step starts from it rather than from nothing.
It holds the measured device limits, the rules that turn those limits into kernel shapes, the changes that worked, the ones that did not, how to measure, and the headroom still open.
The study of one kernel source per op family for the GPU core and Vulkan, with its microbenchmarks and migration order, is [KERNEL-SOURCE-STUDY](KERNEL-SOURCE-STUDY.md).
The backends' own designs stay in [ROCM](ROCM.md), [VULKAN](VULKAN.md), [CUDA](CUDA.md) and [DEVICE-EXECUTION](DEVICE-EXECUTION.md); their dated records stay in [STATUS](STATUS.md) and the monthly files beside it.

## The fused MoE step for IQ2 experts (2026-12-30, issue 1271)

Qwen3.6-35B-A3B UD-IQ2_XXS holds IQ2_XXS experts with an IQ2_S or IQ3_S down beside a Q5_K and Q6_K shared expert, so no build of one type served its step and the base ran ten launches a layer.
The fused step's builds of two types take it in four: the norm, the route, the gate and up of both, and the down of both with the combine.
MEASURED on one MI50 under ROCm at int8.
The wave counts were compared with the builds still inside `int16dot`, base a0ebd9784f.

| the 40 steps of a decode pass, no attention (`llmx-shape-bench --chain 8`) | ms a pass, median |
|---|---:|
| base, 400 launches | 4.92 to 5.16 |
| 4 waves a gate and up block, 160 launches | 3.34 to 3.35 |
| 8 waves | 3.60 to 3.61 |
| 16 waves | 3.47 |

In the module `step_pair`, against 2a073e3f17 with this change's `tools/shape_bench.cpp`, the same 40 steps take 3.354 ms against 4.945, the median of 6 rounds.
The control loads the module and launches none of it: it costs 0.018 ms, inside the base arms' difference of up to 0.048.

| `llmx generate`, 1024 new tokens, 6 rotated rounds, tok/s, median | base | base again | change | control |
|---|---:|---:|---:|---:|
| decode after 31 tokens | 117.17 | 116.83 | 140.37 | 116.60 |
| decode after 14144 tokens | 110.63 | 110.49 | 130.37 | 110.20 |
| prompt of 31 tokens | 336.68 | 336.31 | 336.65 | 337.02 |
| prompt of 14144 tokens | 2076.78 | 2076.22 | 2076.47 | 2072.03 |

- Every text equals the base's.
- 4 waves a block is kept; 8 and 16 are slower, with no spill at any of the three.
- Inside `int16dot` the new builds move the kernels behind them, so they have a module of their own, `step_pair`, which loads last.
- One base run decoded after 31 tokens at 103.84 tok/s; it stays in the median and its cause was not looked at.

What the change must not slow, on one MI50 against 2a073e3f17, 512 new tokens, the median of 4 rotated rounds, every text equal to the base's:

| tok/s, median | base | base again | change |
|---|---:|---:|---:|
| UD-IQ2_XXS at f16, decode after 31 tokens | 106.80 | 106.68 | 106.90 |
| UD-IQ2_XXS at f16, prompt of 31 tokens | 294.17 | 293.62 | 294.16 |
| Q4_K_M at int8, decode after 31 tokens | 152.50 | 152.26 | 152.02 |
| Q4_K_M at int8, prompt of 31 tokens | 508.59 | 509.19 | 511.28 |
| UD-IQ2_XXS at int8, `serve`, 4 requests together | 186.76 | 186.69 | 185.78 |

The builds take one row at int8 alone, so four users run the base's kernels and gain nothing.

## Keys and values on the memory channels (2026-12-28)

Decode attention reads a token's key and its value side by side.
The runtime gives every large buffer an address on a 2 MiB line, so before this change every layer's keys and values lay at the same phase of the MI50's memory channels: 0 bytes apart modulo 128 KB in every layer of Qwen3-0.6B, Qwen3-8B, Qwen3.6-35B-A3B and Qwen3.8-27B, on one card, a layer split and a tensor group, and in a server with four requests.

The sweep that chose the distance (measured): kernel times of main's decode attention, f16 cache, 128-wide heads, against the values moved later in steps of 4 KB: the geometric mean over 50 calls (five head counts, one row of 4000 and of 12156 tokens, 2, 4 and 16 rows, blocks in order and shuffled), ROCm, two MI50s, 0 differing words in 1650 cells a card.

| Values later by | First card | Second card |
|---|---|---|
| 0 | 1 | 1 |
| 4 KB | 0.965 | 0.965 |
| 16 KB | 0.926 | 0.927 |
| 32 KB | 0.911 | 0.911 |
| 60 KB | 0.902 | 0.906 |
| 64 KB | 0.913 | 0.915 |
| 68 KB | 0.904 | 0.905 |
| 96 KB | see below | 0.911 |
| 124 KB | 0.947 | 0.946 |

- The first card's 96 KB cell held one call disturbed to ten times its time, so its mean (0.957) says nothing.
- The time has a period of 128 KB with steps of 8 KB inside it: 60 and 68 KB are quicker than 64.
  `DeviceProfile::channel_period` and `channel_step` hold these two figures, and `value_lead` is half of each together, 68 KB.
- By head count the first card gains 13 to 14% at 16/8, 32/16 and 32/8 heads, 5% at 20/10 and 2% at 24/6.
- The second card runs at two levels 4 to 5% apart whatever the distance, so a distance timed by itself can read as a loss; both places have to be timed in turn.
- A cache keeps the values of all its layers in one buffer with 128 KB of room a layer (`GpuBackend::alloc_values`), which costs less than a page of 2 MiB a layer.
  Calculated for Qwen3-8B at f16: 6 MiB more at 4096 and at 16384 tokens, on caches of 576 and 2304 MiB, where a room in each layer's own buffer would cost 72 MiB at 4096.
  Measured, Qwen3-8B Q8_0 in a server on one empty MI50, ROCm: the card holds 9666 MiB on main and 9672 with the change at 4096 tokens, and 11398 and 11404 at 16384, the same in both rounds.

The chosen 68 KB against 0, on two MI50s the sweep had not used (measured): the same kernels, 11 rounds of 20 launches with both places timed in turn, 84 calls a card, each figure the geometric mean of the time at 68 KB over the time at 0.

| Heads / cache heads | One row, 2000 | One row, 4000 | One row, 12156 | One row, 16300 | 2 rows, 8300 and 9236 | 4 rows, 5500 | 16 rows, 907 | First card | Second card |
|---|---|---|---|---|---|---|---|---|---|
| 16/8 | 0.889 | 0.792 | 0.844 | 0.784 | 0.887 | 0.823 | 0.948 | 0.850 | 0.851 |
| 32/16 | 0.869 | 0.767 | 0.825 | 0.770 | 0.908 | 0.837 | 0.950 | 0.848 | 0.841 |
| 32/8 | 0.924 | 0.835 | 0.817 | 0.732 | 0.896 | 0.840 | 0.957 | 0.855 | 0.854 |
| 20/10 | 0.972 | 0.956 | 0.883 | 0.889 | 0.938 | 0.977 | 0.995 | 0.944 | 0.943 |
| 16/4 | 0.970 | 0.959 | 0.950 | 0.935 | 0.972 | 0.940 | 0.992 | 0.959 | 0.960 |
| 24/6 | 0.989 | 0.983 | 0.965 | 0.939 | 0.961 | 0.990 | 0.998 | 0.975 | 0.974 |
| All | 0.934 | 0.878 | 0.879 | 0.837 | 0.926 | 0.898 | 0.973 | 0.904 | 0.902 |

- Of the 168 calls 142 are more than 1% quicker and 26 are level, none is slower, and no output word differs; the worst call is at 0.999.
- Keys and values both 68 KB later, so 0 apart again, take the time of 0 (0.999 and 0.998): the distance alone counts.
- These are kernel times in a driver of their own, not model speeds, which the table below gives.
  Inside the product (`bench --profile`, one MI50, measured once), the launches just after 16000 tokens take 158.0 ms in place of 213.3 with Qwen3-8B Q8_0 and 68.7 in place of 88.2 with Qwen3-0.6B Q8_0.
- On Vulkan the same models and splits have their keys and values 0 bytes apart modulo 128 KB too (Mesa RADV, two MI50s); the time of a distance there, offsets under 4 KB and other cards are not measured.

Model speed in tok/s, main 78d43cdf31 -> the change (measured): `bench` on MI50s, ROCm, f16 cache unless named, medians of 3 rounds with main run twice in each, 5 rounds for Qwen3.8-27B at 16000 tokens.
The prompt is 512 tokens read at the start or after 16000 tokens, or the 4000 of each of four sequences, the reply 64 tokens after 512 or 16512, and the fixed ids 64 single-token passes from 0 or 16000, or 64 passes of four rows from 4000, which are pass speeds and not a reply's.

| Model | Cards | History | Prompt | Reply | Fixed ids |
|---|---|---|---|---|---|
| Qwen3-0.6B Q8_0 | 1 | 16k | 1488.1 -> 1488.1 | 148.29 -> 155.22 | 121.25 -> 145.59 |
| Qwen3-8B Q8_0 | 1 | none | 883.5 -> 882.5 | 75.38 -> 75.36 | 76.33 -> 76.42 |
| Qwen3-8B Q8_0 | 1 | 16k | 407.1 -> 407.1 | 38.03 -> 40.28 | 31.16 -> 36.58 |
| Qwen3-8B Q8_0, f32 cache | 1 | 16k | 329.2 -> 328.9 | 27.19 -> 29.61 | 23.68 -> 27.71 |
| Qwen3-8B Q8_0, four sequences of 4000 tokens | 1 | 4k | 808.3 -> 807.7 | not measured | 139.17 -> 146.88 |
| Qwen3.6-35B-A3B Q4_K_M | 1 | 16k | 1017.5 -> 1017.0 | 135.26 -> 135.25 | 134.43 -> 134.37 |
| Qwen3-8B Q8_0 | 2, tensor width 2 | 16k | 671.7 -> 672.0 | 78.41 -> 78.89 | 70.66 -> 74.50 |
| Qwen3.8-27B Q8_0 | 2, tensor width 2 | none | 500.8 -> 500.8 | 41.63 -> 41.83 | 41.33 -> 41.55 |
| Qwen3.8-27B Q8_0 | 2, tensor width 2 | 16k | 387.5 -> 387.2 | 40.22 -> 40.20 | 39.70 -> 39.68 |
| Qwen3.6-35B-A3B Q4_K_M | 2, tensor width 2 | 16k | 1489.5 -> 1489.4 | 162.35 -> 162.34 | 161.54 -> 161.15 |

- Every round of the change lies above every round of main in the replies of Qwen3-0.6B and Qwen3-8B at 16k and in the four sequences; every other prompt and reply is level, none slower.
- The gain follows the length of the history: Qwen3-8B on one card gains 17% on the fixed ids from 16000 tokens and 6% on the reply after 16512, where main itself is quicker; why main is slower at 16000 is not measured.

### Where a launch's arguments lie, on one MI50 (2026-12-29, issues 3800, 3914 and 3933)

An eager launch keeps its arguments in host memory, and a kernel that asks for a late argument line on its way waits for that trip alone.
Kernel alone, no model, one MI50 (gfx906), ROCm, `llmx_moe_combine4`, five loads, median us a launch, equal bits (MEASURED).
`ahead` is the same kernel with all its argument lines asked for in its first instructions.

| outputs x rows, launches | eager | eager, `ahead` | HIP graph | arguments in device memory | the same, `ahead` |
|---|---:|---:|---:|---:|---:|
| 2048 x 1, back to back | 4.88 | 3.80 | 3.36 | 3.34 | 3.04 |
| 2048 x 1, behind another launch | 4.84 | 3.76 | 3.28 | 3.33 | 3.02 |
| 2048 x 32, back to back | 5.64 | 5.43 | 4.67 | 4.68 | 4.68 |
| 8192 x 1, back to back | 4.86 | 3.81 | 3.34 | 3.33 | 3.05 |

- **One wave a block for `llmx_moe_combine4` (issue 3800) is a no-go.** 64 and 256 threads a block are level at one row; the form that looked faster only asked for its second argument line earlier.
- **Arguments in device memory for eager launches (issue 3933) are a no-go.** A replayed pass has the gain already, and few launches are eager.
  Launches counted by name in HIP's log; the gain is calculated as 1.5 us for each eager launch, the upper end, over pass times measured before (Keys and values on the memory channels, above) or, for the mixture model, the shortest pass of `bench` with four sequences behind 512 tokens. It is a ceiling, no measured null: a later change that makes more launches eager opens it again.

  | Qwen3-8B Q8_0 at int8, Qwen3.6-35B-A3B Q4_K_M at f16, one MI50 | eager launches a pass | pass | most it can gain |
  |---|---:|---:|---:|
  | Qwen3-8B, `generate`, one user, 2k prompt | 24.8 | 13.3 ms | 0.28% |
  | Qwen3-8B, `serve`, four users | 69.8 | 27.2 ms | 0.38% |
  | Qwen3.6-35B-A3B, `serve`, four users | 65.0 | 12.2 ms | 0.80% |
- **A bench arm that adds inline assembly is not main's code in another place (2026-12-29).** The first model round put main beside `ahead`, all argument lines loaded at a kernel's start, and `nop`, no-ops of the same bytes there; both were written as `asm volatile` statements in the compiler's intermediate code.
  The compiler takes such a statement for a write to any memory, so a scalar load of a value all lanes share, behind it, becomes a vector load: in 91 of the 392 f32 kernels and 406 of the 1049 int16dot kernels, READ from the listings.
  So that round compared other code, not another place, and its losses (Qwen3.6-35B-A3B UD-IQ2_XXS 102.98 to 99.99 tok/s with `ahead`, Qwen3-8B Q8_0 77.54 to 75.32) say nothing about asking for the lines early.
  A statement marked as touching no memory (`memory(none)` in the intermediate code, an `asm` without `volatile` in the source) leaves the scalar loads as they are.
- **All argument lines at a kernel's start, nothing else changed, make one user's decode of Qwen3.6-35B-A3B Q4_K_M 1.2% faster, 137.77 to 139.28 tok/s (2026-12-29).** On UD-IQ2_XXS and on Qwen3-8B Q8_0 the gain is not separated from what other arms do without it. Second round, fair arms: one program, its gfx906 f32 and int16dot code objects replaced; one MI50, ROCm, no drafter, `generate` with a 2k prompt and 256 tokens, equal ids in every arm, 6 rounds in turned order, medians.
  `clear` loads every argument line of a kernel in its first instructions; `pad`, `p4` and `p8` are main's own assembly with no-ops at the start, of `clear`'s bytes, 16 and 32 bytes, and show what the place of the code alone does; `nop` is the first round's no-op arm with its changed code.

  | decode of one user | main tok/s | `clear` tok/s | `clear` | `pad` | `p4` | `p8` | `nop` |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | Qwen3.6-35B-A3B Q4_K_M, f16 | 137.77 | 139.28 | +1.22% | -0.97% | -0.50% | -0.56% | -0.74% |
  | Qwen3.6-35B-A3B UD-IQ2_XXS, f16 | 102.81 | 103.93 | +1.16% | +0.41% | -0.04% | +0.29% | -5.48% |
  | Qwen3-8B Q8_0, int8 | 77.75 | 78.38 | +0.42% | -0.58% | +1.10% | +0.53% | -3.14% |

  On Q4_K_M `clear` lies past every pad. The 8B's +0.42% lies inside what the pads do, so it may be the place alone.
  On UD-IQ2_XXS a further arm, the program of an earlier wave with other host code and the same kernels as main, is as fast as `clear`: 103.95 tok/s, +1.06% over main, and `clear` over it +0.07%, so the +1.16% there is not shown to come from the argument lines.
  Prompts are level in all three (0.1 to 0.2%), and so are `bench`'s four forced sequences, a kernel view and no user's speed (+0.35 to +0.36%).
  On Q4_K_M the gain is 79 us a token over about 253 launches of changed kernels, 0.31 us each (CALCULATED), which agrees with the one kernel timed alone, `llmx_moe_combine4` with its arguments in device memory, 3.34 to 3.04 us.
- **No-ops alone do not explain the first round's losses, and the round leaves open what does.** `nop` loses 3.14, 5.48 and 7.18% (four forced sequences of UD-IQ2_XXS) where no pad loses more than 0.6%, but `p4` is 1.10 and 1.04% over main in two of the three, past the 1% the rule allowed for "the place does nothing".
  On UD-IQ2_XXS the loss is the int16dot module's: that module alone from `nop` loses 5.25 and 7.43%, the f32 module alone 0.24% and nothing.

## BF16 prompts of any length (2026-12-26)

`llmx_matmul_rows_staged_bf16` takes a prompt's rows 8 at a time, and until this change a last block of fewer rows took a second loop.
One MI50, ROCm, default clocks: a pass of the 252 BF16 products of Qwen3-8B (36 layers, 13.9 GB of cold weights) launched alone, medians of 9 rounds in rotated order.
The outputs are equal bit for bit at every count of the tables.

| rows | before, ms | a build for each row count, ms | and less work ahead of the loop, ms |
|---:|---:|---:|---:|
| 1 | 110.96 | 27.18 | 26.61 |
| 4 | 111.42 | 30.47 | 29.57 |
| 6 | 111.92 | 34.69 | 33.84 |
| 8 | 44.46 | 38.38 | 37.43 |
| 14 | 112.59 | 59.08 | 58.03 |
| 30 | 163.66 | 115.15 | 113.39 |
| 57 | 268.40 | 219.99 | 215.05 |
| 64 | 253.46 | 230.97 | 227.59 |
| 100 | 427.60 | 361.12 | 355.93 |
| 128 | 499.20 | 455.79 | 448.69 |

The old kernel run twice agrees within 0.2% at every count.

What limited the partial block was the wait for memory, not its arithmetic and not the clamp, which the compiler had already moved out of the loop.
Its 20 loads a step had 64-bit addresses in vector registers, and at 126 of 128 registers the last nine weight loads reused one, each behind a wait for the load before it: ten round trips to memory a step.
The full block's loop had two round trips.
With the row bases in scalar registers and one 32-bit offset a lane, all 20 loads are in flight at once and the address arithmetic is gone.

| gfx906 loop | instructions a step | vector arithmetic | products | round trips to memory |
|---|---:|---:|---:|---:|
| before, partial block | 246 | 171 | 96 | 10 |
| before, full block | 195 | 151 | 96 | 2 |
| now, 8 rows | 155 | 112 | 96 | 1 |
| now, 1 row | 57 | 28 | 12 | 1 |

The kernel takes 120 vector registers in place of 126, with no spill and no scratch, and still runs two blocks a compute unit.

`llmx_matmul_rows_f32_12` shares the code, and with the row builds alone it took up to 3% longer than before from 70 rows, except at 100, although its loop had gone from 181 to 141 instructions a step.
The same launch over the 1728 F32 products of 2560 inputs by 512 outputs a pass, medians of 9:

| rows | before, ms | a build for each row count, ms | and less work ahead of the loop, ms |
|---:|---:|---:|---:|
| 65 | 137.39 | 128.79 | 124.34 |
| 68 | 140.25 | 134.43 | 130.52 |
| 70 | 142.35 | 144.31 | 138.88 |
| 72 | 144.17 | 146.65 | 141.21 |
| 100 | 185.26 | 183.43 | 178.37 |
| 127 | 232.17 | 237.62 | 228.54 |
| 128 | 231.82 | 238.70 | 229.08 |

The surplus was ahead of the loop, once a block, where a launch of short rows feels it.
Three edits there, timed alone at 128 rows on top of a version that steps from one row base to the next (234.23 ms): the live outputs as a 32-bit count gave 234.81, the full block tested ahead of the switch 234.55, and a loop that tests its width at the end, so the 96 sums are zeroed once and not twice, 232.68.
None of them alone reaches the old kernel, and together they give the last column.
The place of the code is not the cause: the old kernel moved by five pages takes 231.64, and the new one moved by one and by three 228.90 and 228.99.
The loop that tests at the end needs an input in every lane, so `kernel_table.hpp` refuses at compile time a row that gives either kernel a width under 256.
Open: a step still waits for its own loads; reading the next step's ahead needs about 20 registers the kernel does not have at two blocks a compute unit.

The kernels as the build makes them were timed once more against two copies of the old code, 9 rounds: every median is within 0.4% of the last columns above.
BF16 takes 10% to 76% less time than before at each of 13 counts from 1 to 128 rows, and F32 1.2% to 9.5% less at each of 10 counts from 65 to 128.

In the model: Qwen3-8B BF16 (15.3 GiB, dtype f16) on ROCm, `bench` with fixed prompt ids at default clocks, two rounds of 5 runs in A B B A order, d32e9fea01 (main 7daf2e5645 and the tests) against d7d6b4887f.
Prompt tok/s, means of both rounds, which agree within 0.5% in every cell:

| prompt tokens | one MI50, before | after | two MI50s at tensor width 2, before | after |
|---:|---:|---:|---:|---:|
| 14 | 120.3 | 226.1 (+88%) | 216.8 | 366.2 (+69%) |
| 60 | 216.4 | 265.2 (+23%) | 383.5 | 456.4 (+19%) |
| 64 | not timed | not timed | 431.6 | 477.5 (+11%) |
| 128 | 253.3 | 280.1 (+11%) | 444.7 | 490.1 (+10%) |
| 2000 | 249.3 | 277.9 (+11%) | not timed | not timed |

Reply tok/s in the same runs, 4 tokens after the prompt (`bench`'s `tg-forced4`):

| prompt tokens | one MI50, before | after | two MI50s at tensor width 2, before | after |
|---:|---:|---:|---:|---:|
| 14 | 44.5 | 44.5 | 80.9 | 81.6 |
| 60 | 44.4 | 44.5 | 80.6 | 80.7 |
| 64 | not timed | not timed | 80.5 | 80.6 |
| 128 | 44.2 | 44.5 | 81.1 | 80.7 |
| 2000 | 44.4 | 44.4 | not timed | not timed |

The reply is level: it runs other kernels, whose compiled code the change leaves as it was, and the one cell that reads lower, two cards at 128 tokens, does so by 0.5%, where its two rounds before lie 1.8% apart.
Both programs write the same greedy text of 64 tokens on one card and on two.

## Dense K-quant rows at four and eight inputs on MI50 (2026-12-24, development)

Qwen3.6-35B-A3B Q4_K_M, F16 class, block-int16 activations. The
Q6_K output projection is 248320 by 2048. Static instruction counts from
the gfx906 dot module of 4ebd2e063 used for the counter run, excluding
padding. No vector or scratch spills. Scalar spills use vector lanes.

| Weight | Inputs | Bytes | VGPRs | Scalar spills | Instructions | dot2 | s_waitcnt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q4_K | 4 | 10692 | 115 | 14 | 2038 | 192 | 105 |
| Q4_K | 8 | 19608 | 159 | 41 | 3768 | 384 | 220 |
| Q6_K | 4 | 8892 | 77 | 12 | 1761 | 96 | 89 |
| Q6_K | 8 | 16396 | 105 | 37 | 3296 | 192 | 199 |

For three to eight columns the fixed reader uses 32 lanes per Q4_K
row and 64 per Q6_K row. It keeps short offsets within a row and
the original F32 reduction order. Q6_K subtracts 32 from each widened
weight before the integer dots, saving the third dot that summed
input codes. Q4_K still needs that sum for the minimum term.

The plan covers input widths from 768 through 5120 in steps of 256.
At 512 the generic lane count differs and so does the sum order.
Keep the generic path there and below 2048 Q4_K or 512 Q6_K outputs.
The plan excludes INT8 activations.

### What the kernel measurements ruled out

- Keep the grid. At 512 Q6_K outputs and eight columns, cutting the
  grid to one eighth raised time from 23.20 to 65.92 us. The same
  candidate at the original grid took 19.04 us.
- Keep small Q4_K projections generic. At eight columns the fixed
  reader lost 1.5% at 512 outputs and 3.1% at 32.
- Compute Q4_K sums inline. Reading stored half sums alone cost
  15.2% at four columns and 30.2% at eight. The repacked eight-row
  layout also lost at three and four columns but won at five through
  eight. At 2048 outputs and eight columns it took 49.60 us against
  56.16 us for the fixed reader. The fixed reader uses the file layout
  directly and needs no copy.

The integrated kernels on 8dcf5f539 used real weights and synthetic
block-int16 activations. Median time per launch in us, with paired
changes against the generic reader in the same build.

| Weight | Outputs x inputs per vector | Vectors | Generic | Fixed cluster | Paired time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q4_K | 8192 x 2048 | 4 | 49.44 | 44.48 | -10.36% |
| Q4_K | 8192 x 2048 | 8 | 117.68 | 94.08 | -18.74% |
| Q6_K | 248320 x 2048 | 4 | 1750.48 | 1348.00 | -23.61% |
| Q6_K | 248320 x 2048 | 8 | 3544.47 | 2027.52 | -42.79% |

The output bytes matched the generic reader and the archived reader
from 4ebd2e063 for three through eight vectors, including tails and
addition. We kept all 3936 timing samples in focus12349. CPU and disk
activity and low clock samples overlapped the run. The two generic
controls differed by up to 6.28% in paired time on Q4_K at seven vectors.

All 18 widths matched the generic reader, including tails and
addition. Three of the 216 medians at the initial output thresholds
fell inside the repeat variation of the generic Q4_K reader. At
2048 Q4_K outputs the balanced comparison across 108 shapes saved
a median 7.21% (range 0.19% to 18.21%). All 82944 timings count.
CPU and disk activity overlapped every group and clocks below 1 GHz
overlapped 576 of 20736 groups. The smallest gains are unresolved.

In an earlier placement control (5816ee8bd to dbe8b6bc7) the 1030
existing dot kernels matched after resolving relocated addresses.
Four 16384-token prompts had no common generation window. The
server results below cover short prompts only. Issue 2443 and
PR 2957 retain the earlier comparisons.

### Complete fixed readers in the server (2026-12-26)

One MI50, ROCm, Qwen3.6-35B-A3B-Q4_K_M, default F16 with block-int16
products. The base is the group trial 92ca042bd5f3. The candidate is
b6cc209b8e45. Both ran twice on the same card in opposite orders.
Aggregate generation counts tokens per second after every stream has
sent six chunks and before the first finishes. The last column includes
prompt processing and the time until the last reply finishes.

| Replies | Base tok/s | Fixed tok/s | Change | First pair | Reverse pair | Whole request throughput change |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 121.944 | 123.288 | +1.10% | +0.87% | +1.34% | +0.77% |
| 2 | 170.927 | 170.040 | -0.52% | -0.55% | -0.49% | -0.25% |
| 4 | 228.527 | 238.054 | +4.17% | +4.33% | +4.01% | +2.63% |
| 8 | 246.527 | 274.096 | +11.18% | +11.41% | +10.96% | +8.68% |

All 16 requests per run including warmup matched in reply hashes,
stops and counts. Each run processed 9451 prompt tokens with no reuse
and generated 8472. Three single-stream generation windows included
clocks below 1 GHz. CPU and disk activity overlapped the larger batches.
All windows are included. The small changes at one and two replies
need a layout control.

A separate trace on four and eight replies found both widths of the
fixed Q4_K and Q6_K readers, no scratch and the original readers on
the smaller grids. No timings come from the trace. PR 2957, comment
20249 records the builds, counts and run receipts.

### The fixed readers' module (2026-12-30)

One MI50, ROCm, `serve`, 16-bit activations, two servers an arm in the order base, change, change, base, each cell twice a server.
The base is 8dc3690d3e, the change 79492bc469 with the four readers at the end of `int16dot.hipfb`; every reply's text is equal.

| Reply tok/s, all users | 1 user | 2 | 4 | 8 |
|---|---|---|---|---|
| Qwen3.6-35B-A3B Q4_K_M | 143.86 to 145.10 (+0.9%) | 200.03 to 199.08 (-0.5%) | 256.40 to 276.12 (+7.7%) | 272.85 to 315.00 (+15.5%) |
| the same behind 16k-token prompts | | | 223.40 to 238.80 (+6.9%) | |
| Qwen3.5-0.8B Q4_K_M | 360.15 to 363.06 (+0.8%) | 553.30 to 535.41 (-3.2%) | 794.45 to 867.51 (+9.2%) | 813.29 to 996.50 (+22.5%) |
| Qwen3-8B Q8_0, which launches none of them | 72.15 to 71.59 (-0.8%) | 133.78 to 132.86 (-0.7%) | 204.87 to 203.65 (-0.6%) | 255.46 to 254.64 (-0.3%) |

Two users launch none of the four, and no kernel both programs hold differs in its code (`tools/rocm_module_layout.py compare`).
The four grew the tables in front of the module's code, which moved every kernel of `int16dot.hipfb` by two pages (READ).
A second run on one card, three servers of the base and three of the change in turn, gives the 0.8B model 554.86 to 544.80 tok/s at 2 users (-1.8%), with every value of the change below every value of the base, and 360.25 to 366.74 (+1.8%) at 1 user.
The loss is device time: `bench --profile` at 2 sequences, median of three runs, reads 81.54 to 83.11 ms (+1.9%).
It is not in the kernels of `int16dot.hipfb`, which take 54.12 and 54.03 ms, but in small kernels of the f32 module, whose code and places in their module are the base's: `llmx_rms_norm_16_twin16` goes from 7.89 to 9.64 ms (+22%), in each of the three runs.

A third run on one card tells the module beside them from the change's host code: the base's program with only its `int16dot.hipfb` taken from the change, four servers an arm in turn, each cell twice a server, every text equal.
All other modules of the three programs are the same kernel for kernel, and the grafted program's modules are the change's (`tools/rocm_module_layout.py compare`).

| Qwen3.5-0.8B Q4_K_M | Base | Base with the change's `int16dot.hipfb` | Change |
|---|---|---|---|
| reply at 1 user, tok/s | 360.52 | 365.01 (+1.2%) | 365.25 (+1.3%) |
| 2 users | 552.75 (550.32 to 555.15) | 542.23 (-1.9%, 539.97 to 544.23) | 542.75 (-1.8%, 536.64 to 545.58) |
| 4 users | 794.32 | 796.04 (+0.2%) | 890.62 (+12.1%) |
| 8 users | 813.11 | 808.98 (-0.5%) | 1012.87 (+24.6%) |
| device time at 2 sequences, ms, median of 3 | 83.49 | 85.14 | 84.48 |
| of it `llmx_rms_norm_16_twin16`, ms | 8.16 | 9.91 | 9.89 |

So the grown `int16dot.hipfb` is the cause and the host code is not: the graft loses what the change loses, though 2 users launch none of the four and the f32 module is the base's.
The norm takes 1.75 ms more in the graft and is slower in every profile; the whole takes 1.65 ms more, with totals that overlap between the arms, and the other kernels move both ways, each by less.
Which part of the growth does it, the two pages, the longer tables or the module's size, is not told apart.
The driver stopped the queues of six of the twelve servers for 3 to 337 ms each; without those six the graft reads -2.0% and the change -1.7%.
The prompts of that model at 2 users read -6.1% with a spread of 39% in the change's servers, which decides nothing.
The four now stand in a module of their own, `columns.hipfb`, which loads last, so that they move no other kernel.

A first run of three programs, on 30 December on one MI50 at 16 bits, two servers an arm in turn and each cell twice a server, with every text equal: the base 7738fdf715, the four in `int16dot.hipfb` (e4754738b6), and the four in their own module (c656020c51).

| Reply tok/s, all users | Base | In `int16dot.hipfb` | Module of their own |
|---|---|---|---|
| Qwen3.6-35B-A3B Q4_K_M, 1 user | 143.88 | 143.70 (-0.1%) | 143.87 (0.0%) |
| 2 users | 194.12 | 199.21 (+2.6%) | 200.00 (+3.0%) |
| 4 users | 256.89 | 274.68 (+6.9%) | 275.24 (+7.1%) |
| 8 users | 274.20 | 308.93 (+12.7%) | 307.21 (+12.0%) |
| 4 users behind 16k-token prompts | 223.22 | 237.11 (+6.2%) | 237.02 (+6.2%) |
| Qwen3.5-0.8B Q4_K_M, 1 user | 360.95 | 365.50 (+1.3%) | 347.75 (-3.7%) |
| 2 users | 555.22 | 541.49 (-2.5%) | 513.15 (-7.6%) |
| 4 users | 775.91 | 892.80 (+15.1%) | 872.89 (+12.5%) |
| 8 users | 813.77 | 1004.02 (+23.4%) | 1015.49 (+24.8%) |
| Qwen3-8B Q8_0, which launches none of them, 8 users | 246.83 | 246.72 (0.0%) | 247.01 (+0.1%) |

Its word on the repair is open, for the losses of the new module at 1 and 2 users are one slow cell each, both in one server: 305.0 beside 361 to 363 tok/s, and 384.0 beside 554.8 to 557.9.
The driver stopped that server's queues for 246 and 716 ms in those two cells and for 254 ms in its first cell of 4 users, 811.0, the module's lowest there; the base's 734.3 at 4 users has 256 ms (MEASURED by the driver's log, the cells' borders reckoned).
The control's prompts at 8 users read 3.9% slower by the order in which the requests arrived: the base's two fast cells began with a 668- and a 629-token prompt, the other ten with one of 474 to 503.
The 35B's prompts at 2 users read 1559.95 to 1426.19 tok/s with the module (-8.6%; 1552.64 with the four in `int16dot.hipfb`), by one cell of its four: 1071 beside 1534 to 1563, the base's being 1550 to 1574.
In that cell the 766-token prompt waited 353 ms for the 528-token one and had its first token after 1206 ms, where in every other cell the two were read together, the second waiting 2 to 3 ms, and both had their first token within 843 ms (MEASURED, the server's request lines).
Why the two missed each other there is not known; the driver stopped no queue of the server in that cell, and no other job ran on the card.
The 35B's +3.0% at 2 users is no gain of the change: it comes from the first cell of each of the base's servers, 189.4 and 187.6 tok/s beside 200.0 and 199.5 in the second.

A second run the same day, with the rule fixed before it, sends a cell's prompts 10 ms apart in one order and reads in every cell how long the driver stopped the server's queues.
It takes the same three programs on one MI50 (renderD136) at 16 bits, four servers an arm for the 0.8B model and two for the control, each cell four times a server, with every text equal.
A cell with stops above 0.5% of its length is left out of the table: one of the module's 64 cells of the 0.8B model, four of the old build's and none of the base's, and one of the base's 32 cells of the control.

| Reply tok/s, all users, mean | Base | In `int16dot.hipfb` | Module of their own |
|---|---|---|---|
| Qwen3.5-0.8B Q4_K_M, 1 user | 361.83 | 366.16 (+1.2%) | 361.72 (0.0%) |
| 2 users | 554.14 (550.3 to 557.2) | 542.57 (-2.1%, 535.1 to 545.3) | 554.26 (0.0%, 549.6 to 556.2) |
| 4 users | 797.02 | 893.84 (+12.1%) | 886.06 (+11.2%) |
| 8 users | 815.31 | 1013.58 (+24.3%) | 1013.37 (+24.3%) |
| Qwen3-8B Q8_0, which launches none of them, 1 user | 72.68 | 72.80 (+0.2%) | 72.69 (0.0%) |
| 2 users | 134.88 | 134.12 (-0.6%) | 134.92 (0.0%) |
| 4 users | 207.78 | 208.65 (+0.4%) | 208.02 (+0.1%) |
| 8 users | 258.14 | 257.60 (-0.2%) | 257.86 (-0.1%) |

So the module of their own repairs the 2-user reply: every value of the old build lies below every value of the base and of the module, over all cells too.
It also gives up the 1.2% the old build gains at 1 user, where none of the four runs; the graft above had it too (+1.2%), so gain and loss both came with the grown `int16dot.hipfb`.
The 0.8B model's prompts at 1 user take about 80 ms and read 7095 to 7539 tok/s in every server's first cell and 4176 to 6658 in the later ones, in all three programs, so their medians (-5.2% with the module) decide nothing.
The control's prompts are level: its four medians, module to base, are 1.015, 0.995, 0.995 and 0.999.
The 35B was not run again; its figures are the first run's.

## One launch for routed Q4_K and shared Q8_0 (2026-12-18)

On one MI50 the packed Q4_K gate and up reader processes ten expert
picks per input, at width 2560 with 640 outputs per projection. Each
lane uses the same half of two consecutive activation blocks. Staging
those halves next to each other puts both sums and scales in one
16-byte read and cuts static LDS reads from 27 to 17.

That alone made one input slower. In run 9411 the routed part alone
went from 35.64 to 34.60 us and the shared part from 35.68 to 35.36 us.
Together they went from 48.44 to 53.28 us. The two times overlap.
Changing block order alone did not cover all three sizes. In run 9414
grouping all 20 slices improved one input by 5% but cost 23% at five.

Run 9416 measured the same layer 1 weight panels and synthetic inputs
with two rows per wave on the shared side and its 80 blocks known at
compile time. Medians in us per launch, lower is better.

| Inputs | Packed | Paired metadata only | Shared width fixed only | Paired and two shared rows |
|---:|---:|---:|---:|---:|
| 1 | 48.64 | 53.12 | 45.52 | 44.96 |
| 4 | 109.04 | 105.84 | 104.96 | 97.52 |
| 5 | 122.52 | 114.36 | 117.52 | 105.16 |

All 83 selections matched the file reader bit for bit. Both orders
favored the combined form, with 7.39 to 14.42% less time. All 23 host
monitor samples flagged activity. These are kernel timings only.

The linked reader had four fewer address instructions than the probe.
Both used 62 vector and 73 scalar registers with no spills. Run 9431
tested that exact reader against the packed baseline on one MI50.
All 83 selections matched and all 26 host samples flagged activity.

| Inputs | Packed, us | Linked, us |
|---:|---:|---:|
| 1 | 48.40 | 44.64 |
| 4 | 109.04 | 95.84 |
| 5 | 122.08 | 103.60 |

Run 9426 passed the MI50 plan and step tests, including the packed
gate and up twin. Run 9427 compared 5729d6317 with f52e09903 on
Flash-Next 35B UD-Q4_K_XL. Both used the same packed weights on four
MI50s, ROCm INT8 layer split, direct reads, host lookup and Q8_0 MTP
v2 at depth four. Each process loaded the model, read the same 128
prompt tokens and generated the same 64 greedy IDs. Rates in tok/s.

| Order | Packed prompt | Linked prompt | Packed generation | Linked generation |
|---|---:|---:|---:|---:|
| Packed first | 704.71 | 694.66 | 64.14 | 64.53 |
| Linked first | 702.07 | 704.77 | 63.82 | 66.25 |

All four runs launched the reader 2444 times. The first pair matched
work, with eight verifies, eight replays and 32 draft steps per run.
In the reverse pair only the linked run used seven verifies, seven
replays and 28 draft steps. The extra gain in that pair cannot be
attributed to the reader alone. Host activity flagged 881 of 889
samples during the four runs. This is a development comparison.

Run 9439 loaded both compiled readers in one test build. Their machine
code matched the two development builds above. With the same weights,
prompt and generation settings as 9427, it alternated which reader ran
first. Each policy started with two warm pairs. All 48 replies matched
the original 64 IDs and all prompt logits matched bit for bit.

| Draft decisions | Packed, tok/s | Linked, tok/s | Median paired gain | By order | Wins |
|---|---:|---:|---:|---:|---:|
| Without time estimates | 78.74 | 80.74 | 2.53% | 2.53%, 2.67% | 12/12 |
| Ordinary adaptive | 67.43 | 67.88 | 0.73% | 0.88%, 0.72% | 8/8 |

Without time estimates every pair matched launch counts by kernel
and device. Each reply used the reader 987 times. Graph counts agreed
in 11 pairs, which also gained 2.53%. With ordinary drafting only six
pairs matched draft counts and reader calls. Their gain was 0.98%.
Graph counts differed in all eight adaptive pairs. The policies ran in
separate blocks, so compare readers within each row. Host pressure
flagged all 265 samples.

### Choosing the shared projection

The shared expert always supplies one gate and one up matrix. Run 9453
used those two addresses directly instead of selecting among three
possible projections. On one MI50 the compiler reduced scalar selects
from 35 to 3 and scalar registers from 73 to 41. The vector register
count held at 62 with no spills. All 83 cases matched the file reader.

| Inputs | Linked, us | Direct, us | Time change by order |
|---:|---:|---:|---:|
| 1 | 44.88 | 42.28 | -6.47%, -6.37% |
| 4 | 96.04 | 93.96 | -2.37%, -2.64% |
| 5 | 103.80 | 101.12 | -2.54%, -2.58% |

The same source compiled with the two sets of shared results at
different addresses changed time by at most 0.35% in either order.
All 28 samples flagged host activity. The direct reader missed the
3% target at both four and five inputs, so it remains experimental.

Run 9456 kept the two addresses and tried byte permutations in the
shared Q8_0 reader. All 83 selections matched. With the last word read
bounded by the row, the times for one, four and five inputs fell from
44.80, 97.52 and 104.80 us to 41.52, 94.80 and 101.84 us. The larger
cases saved 2.33% to 2.93% by order. Removing the scheduling barrier
from that version made every size slower than the linked reader.
All 26 host samples flagged activity. None of the eight variants met
the 3% target in both orders at four and five inputs. Keep the linked
reader.

## Combined expert layouts on Flash-Next 35B (2026-12-18)

Each run loaded the model afresh with direct reads and host lookup.
ROCm INT8 used layer split, a 128-token prompt, 64 greedy tokens and
the Q8_0 v2 MTP head with four draft positions. The control was the
registry parent bacc1461f and the packed build was 5729d6317.
The two pairs ran in opposite orders. All rates are tokens per second.

| File | MI50s | First build | Prefill control | Packed | Generation control | Packed |
|---|---:|---|---:|---:|---:|---:|
| Q8_0 | 5 | Control | 646.02 | 653.37 | 81.45 | 87.19 |
| Q8_0 | 5 | Packed | 644.41 | 656.23 | 81.01 | 87.44 |
| UD-Q4_K_XL | 4 | Control | 657.82 | 536.14 | 61.16 | 63.90 |
| UD-Q4_K_XL | 4 | Packed | 666.80 | 708.16 | 61.67 | 66.33 |

The layer placements and 64 token IDs matched within each file.
Q8_0 kept the same four single steps, 15 verifications, five replays
and 59 draft steps. The packed runs each reached 98 gate and up packs,
49 down packs and 971 calls of each step kernel. Mean generation gained
7.49%. The 1.49% prefill change is small enough to need a layout control.

On UD-Q4_K_XL the first pair changed from 50 single steps and five
verifications to 44 and eight. The second pair kept 50 and five, with
generation up 7.56%. Both packed runs reached 94 Q4_K packs, two Q8_0
gate and up packs and six Q8_0 down packs. Prefill changed by -18.50%
and +6.20%. The runs do not isolate the cause.

All 371 Q8_0 and 973 UD-Q4_K_XL monitor samples flagged host pressure
or activity. A separate GPU timed a Q4_K kernel during part of the second
Q8_0 pair. Both pairs for each file are included. These are development
comparisons from issue #1532, runs 9388 and 9333. HF correctness and
matched mx speed remain open.

### Isolating the Q4_K layout on a warm prompt

The first product on each GPU teaches the backend which activation
format the next producer should write. In runs 9398 and 9429 the first
warmup built one extra major activation twin per GPU. Both runs failed
the requirement that companion kernel counts match across every pass.
The last 35 passes of 9429 agreed on the counts.

Run 9436 reset only that format hint before every pass in a private
test build. Both layouts then reproduced the original first-pass counts
on each GPU in all 36 passes, including 14, 13, 13 and 16 calls to
`llmx_twin8_major` by rank. Production retains the hint.

One load of Flash-Next 35B UD-Q4_K_XL on four MI50s used direct reads,
host lookup and ROCm INT8. The test switched the 94 Q4_K stacks between
file order and packed order outside the timer. The prompt had 128 tokens.
Every pass matched all 248320 logits bit for bit and ran the expected
readers in all 47 affected layers. After two warm pairs the packed layout
won 16 of 16 pairs. Median prompt rates were 665.80 and 703.22 tok/s.
The median paired gain was 5.55%, with 5.57% and 5.51% by order. All 14
samples in the measured interval flagged host pressure. The lookup table
was warm throughout. Use separate fresh processes to measure first prompts.

## Q4_K gate and up on Flash-Next 35B (2026-12-17)

The UD-Q4_K_XL file has 47 layers with Q4_K gate and up weights.
Across four MI50s the trial packed 22, 24, 24 and 24 more matrices than the control.
Interleaving four rows in place changes where the reader finds each block. It keeps the file's scales and codes.
The INT8 device check with Q8_0 down weights matched all 1,169,154 output words against the generic path at 1, 5, 51, 52, 64 and 205 rows on a separate test build.

The timing run compared ca70c0fc7 and ffe7ee4d9 before the kernel table migration.
Both had the Q8_0 expert layouts and used ROCm INT8, 12 layers per device, host lookup, direct loads and a Q8_0 draft head at depth four.
Each load ran five warm P128 G64 samples.

| Rate in tok/s | File | Four rows | Four rows | File | Mean change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prefill | 663.30 | 699.10 | 700.17 | 663.40 | +5.47% |
| Adaptive generation | 67.57 | 67.62 | 67.63 | 67.66 | +0.01% |
| Fixed tokens | 66.73 | 66.71 | 66.75 | 67.05 | -0.24% |

Prefill gained 5.40% in one order and 5.54% in the other.
All four loads printed the same 64 token IDs. Generation used different graphs.
Including warmup, the file layout took 300 single steps and 30 multi-row verifications per load. The packed layout took 295 and 32.
This gives no evidence of faster generation.
The first load overlapped another model read. Across the four timed processes including loading, 141 of 446 samples showed CPU pressure and 411 showed IO pressure.
All timings are included. The separate profiling pass reached its time limit while loading the control.

## Q8_0 expert gate and up layout on MI50 (2026-12-16)

Layer zero of Qwen3.8-Flash-Next Q8_0, ROCm gfx906, INT8. Four synthetic inputs per group, ten of 512 real experts per input. The 251 captured groups averaged 36.04 distinct picks.
The reader groups repeated experts and reuses the shared weights across at most five inputs. Adjacent blocks work on the same expert.

| Layout | Median us | Lower saving of two orders |
| --- | ---: | ---: |
| Main | 201.68 | - |
| Main repeat | 202.00 | - |
| Previous contiguous reader | 194.56 | 3.37% |
| Previous striped reader | 193.04 | 4.20% |
| Striped, shared packed | 185.04 | 8.21% |
| Striped, shared in file order | 185.60 | 8.14% |
| Contiguous, shared in file order | 187.52 | 7.11% |
| Contiguous, shared packed | 186.88 | 7.33% |

All 251 groups matched output bytes and guard regions across the eight arms. Each group included eight independent CPU samples.
The job rotated the order in both directions. IO pressure exceeded 10% in 12 of 55 samples. CPU pressure stayed below that mark. Archive 45294892c6ff.
This excludes packing. Start with the contiguous layout as a control for the existing experimental prompt readers. The striped layout is the speed target.
The earlier experiment that also changed router and down projection lost adaptive generation speed. Check each graph and draft result.

### Four-row layouts and the cost of reading expert weights

Two MI50 runs used 251 groups of selections from layer zero and 251 more
from across 48 layers. Both read real layer-zero weights with synthetic
INT8 inputs. Each group ran eight variants in 16 orders. The tables below
use the second set of selections, with 27.94 distinct experts on average.

| Layout run | Median us |
| --- | ---: |
| File layout | 174.80 |
| Contiguous repack | 153.52 |
| Four rows with the first activation held in registers | 151.84 |

All complete readers matched in 502 cases. Grouping scales across four rows
cut global loads from 63 to 55 and vector memory waits from 48 to 40 in the
plain version. The register version saved only 0.91 percent in its weakest
paired comparison with contiguous rows, below the 3 percent screen.

| Separate read control run | Median us |
| --- | ---: |
| File layout | 174.00 |
| Contiguous repack | 149.28 |
| Skip the routed activation and output conversion | 147.36 |
| Read packed weights without routed arithmetic | 138.64 |
| Linear reads, ten vectors at a time | 141.36 |

The last three controls still compute the shared expert. They omit part of
the result and cannot run inference. Removing routed arithmetic saved about
7 percent on this input. Keep the simpler contiguous layout for model tests.

### Five-device INT8 run with packed experts

Qwen3.8-Flash-Next Q8_0 and its Q8_0 MTP head, four drafts, five MI50s
with equal layer shares, direct loading and file lookup. The baseline was
2c66173e1 (binary cfb29d0428bb) and the trial was 9fd1dd887 (732e603d79fd).
Each ran twice in forward and reverse order with five repetitions per
launch, a 128-token prompt in one slice and 64 generated tokens. These
are means of the rates printed by the two launches of each build.

| Measure | Before | Contiguous | Change | Forward | Reverse |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prefill (tok/s) | 635.655 | 637.300 | +0.26% | +0.32% | +0.19% |
| Fixed replay (tok/s) | 57.450 | 57.795 | +0.60% | -1.32% | +2.53% |
| Adaptive (tok/s) | 84.200 | 86.410 | +2.62% | +1.82% | +3.43% |
| Verify four drafts (ms) | 40.941 | 38.907 | -4.97% | -4.19% | -5.75% |

All four runs printed the same 64 final token IDs, five verification
inputs, draft acceptance counts and graph counts. The trial repacked
10, 10, 10, 9 and 10 expert pairs, including the MTP pair. A separate
profile saw the packed stream and tile during prefill and the packed
gate and up at all five verification widths on each card. Archive
cd46e0df13e2. These checks cover path selection and the printed output.
The HF, layout and reference-runtime checks remain open.

Adaptive generation improved in both orders. The fixed replay changed
direction and the prefill change fell within the baseline spread. File
read time rose from 95.66 to 108.28 s and upload from 7.89 to 7.92 s.
CPU pressure exceeded 10% in 53 of 175 samples and IO pressure in 144.
The read difference needs a separate check before attributing it to the
repack.

## Q8_0 gate and up dispatch control (2026-12-16)

A host replay with both gfx906 modules advertised saw a pack under generic
mode on 8c955bb03. A 2560 by 327680 dense matrix also matched that shape.
The loader now offers the pair together, so generic mode and ordinary
products leave both weights in file order. The fake device checks this.
The hardware numbers below describe the earlier experimental readers.

Flash-Next Q8_0 gate and up on gfx906 with INT8 activations used real
layer-zero weights and synthetic inputs. The 251 four-row selections came
from the model. Compare median device time excluding conversion on one
MI50 (renderD132). Every output and guard matched.

| Routed experts | Shared expert | Time (us) |
| --- | --- | ---: |
| File, faster control | File | 205.68 |
| Contiguous repack | File | 193.12 |
| Striped repack | File | 189.04 |
| File with reuse, two rows per wave | File | 232.96 |
| File with reuse, one row per wave | File | 215.68 |

The striped repack saved 8.04% and 7.86% in the two orders. CPU pressure
exceeded 10% in 58 of 58 samples and IO pressure in 38. Archive 64fc6f005e04.
On renderD134 all 34 isolated reader cases matched byte for byte, but the
packed eight-column reader took 156.31 us against 119.29 us for a full
group. It handles one output row per wave while the original handles two.
The fused activation also slowed at every tested width. Archive b50ee5d9dbc8.
On renderD135 omitting unused sums in the prompt stream saved under 0.2%.
Shrinking its shared storage to scales alone cost 2% to 3.4% on the eight
captured batches. Archive 357d4743bf16. Keep that code unchanged. These
checks do not establish end-to-end speed or HF accuracy.

## Q8_0 grouped decode with eight entries per expert (2026-12-16)

The packed reader reaches an eight-entry group when more than four entries
per expert are routed on average. Its first form saved registers by reading
one output row per wave. At 2560 inputs, 640 outputs per projection and
ten picks, two rows per wave reuse the activation loads. Fixing the width
and picks also lets the compiler simplify the offsets. Keep the two columns
per load group and the original accumulation order.

| One MI50, group of eight | Time (us) | Vector registers | Scalar spills to vector lanes |
| --- | ---: | ---: | ---: |
| File rows | 120.44 | 91 | 20 |
| First packed reader | 158.44 | 69 | 0 |
| Two output rows, four columns at a time | 111.15 | 95 | 9 |
| Two output rows, two columns at a time | 102.37 | 76 | 2 |
| Same with ten picks fixed | 94.99 | 80 | 2 |

Archive 05263c86ef41, renderD133. Five arms in rotated forward and reverse
order, 30 samples per arm per group size and six launches per sample. All
eight sizes gave the same bytes with intact guards on layer-zero weights
and synthetic inputs. The last arm saved at least 21% against file rows at
every size in both orders. The two spills stayed in vector lanes with no
scratch memory. CPU pressure exceeded 10% in all 14 samples. IO pressure
stayed under 10%. This is isolated kernel time, excluding conversion.

## Q8_0 expert down at width 640, INT8 on MI50 (2026-12-16)

The Flash-Next Q8_0 profile at four draft tokens took 7.053 ms in the down projection out of 48.343 ms of sampled device time across five cards (i82309, 81c5e58bdde3).
With ten picks and a shared expert, four waves can share four output rows, working through the picks in groups of four.
For 20 blocks a row the 40 half blocks fold at distances 32 and 16 before the 16-lane sum.
The file layout beat moving the scales of two rows together at five of six row counts (drow2321, 9f15cdccda76). The packed layout won at one row by 0.68 us, excluding the pack.

The first guarded build used 55 vector registers and lost at two and eight rows (dlinked2325, 78ff3236a519).
Removing the shared expert ID array alone still lost at eight (dlinked2332, e514e17d15cf). Shorter indices did too (dlinked2337, 1ffe6d0b523a).
Unrolling the three half-block positions and skipping the absent ones used 32 vector registers in isolation (dlinked2343, db3cea0445d8).
The linked version normalizes the sign of zero before the wave sum and used 33 vector registers without spills.
Keeping every explicit zero in the tree used 44. Both keep the runtime stride and offsets.

Median device time in us, 16 balanced rotations after three warmups. The control was run twice per rotation.
The replay used the full gfx906 dot module on renderD132 (dlinked2345, 3b091280601b), the layer zero file weights and synthetic activations.
Four rows used 251 captured groups of picks. Other widths used 32 subsets or adjacent groups each.

| Rows | Control | Control repeat | Skip absent halves | Explicit zeros |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 46.76 | 46.96 | 39.16 | 42.40 |
| 2 | 72.48 | 72.48 | 67.48 | 70.24 |
| 3 | 100.52 | 100.60 | 94.16 | 95.64 |
| 4 | 130.48 | 130.48 | 117.28 | 120.40 |
| 5 | 154.36 | 153.76 | 141.20 | 146.92 |
| 8 | 220.76 | 220.84 | 213.72 | 220.48 |

The selected build beat both controls by median in every timed case. Both builds matched every output byte, guards and eight independent projections per case, including 18 extra cases with missing picks.
CPU pressure exceeded 10 percent in 23 of 35 samples and system busy exceeded 80 percent in two. IO pressure stayed below 10 percent.

### Repeated picks across four inputs

Of 40 routed picks in each of 12048 captured groups from 48 layers, the
mean number of distinct experts was 27.83. Layer zero alone averaged 36.04.
To measure how much the existing kernels benefit from repeated picks, use
one layer per group, rotating by 17 layers each time. The control replaces
each repeated pick with a distinct expert. Both read layer zero weights,
use the same synthetic activations and include the shared expert. Replacing
an ID changes the weights read. This measures the effect of the routing
pattern on time, without measuring cache hits or memory traffic.

| Four inputs on one MI50, median us | Main | Main repeat | Four outputs | Explicit zero |
| --- | ---: | ---: | ---: | ---: |
| 251 captured groups | 128.48 | 128.48 | 111.20 | 114.56 |
| 251 all-distinct controls | 133.92 | 133.92 | 124.80 | 127.36 |

The four-output build saved 12.77% and 12.68% on the recorded routing
and 6.11% and 5.28% on the controls in the two rotation orders. These are
medians of paired savings against the faster control in each rotation.
Each build matched its reference for that routing. The device completed
all 520 cases including 18 missing-pick checks. The reporting script failed
after timing because its summary still used the old group boundaries.
The independent audit verified all 32128 samples and read the interleaved
pairs from the recorded order (dreuse0856, dcf50d82e881e5, renderD130).
CPU pressure exceeded 10% in all 42 samples and IO pressure in 29.

On the earlier five-device model run (cb0098bd9c65, 108532d3e and
2d0362327), Qwen3.8-Flash-Next Q8_0 with INT8, four drafts, P512 and
G64 moved from 1757.42 to 1760.16 tok/s in prefill and 56.40 to 58.06
in fixed replay. Adaptive generation changed from 65.97 to 65.05 tok/s.
Graph counts varied, with -3.02% in one order and +0.21% in the other.

## Q8_0 output rows at odd verification widths (MI50, 2026-12-16)

A four-row wave with five INT8 inputs used to compute eight columns.
Five columns reduce the dot instructions in the inner loop from 128 to 80.
Putting successive outputs in adjacent lanes left that loop unchanged
but took the static store count from four to one and scalar spills from
eight to zero. The first reader with eight columns had twelve spills.

One MI50, real Q8_0 output weights from the Qwen Flash MTP head,
248320 outputs of 2560 inputs, synthetic activations. Median microseconds
over 60 balanced rounds. The stock column uses the faster control and
the packed column the slower copy. All output bytes matched the controls.

| Columns | Stock | Exact width | Exact width and adjacent writers | Packed pairs |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 774.16 | unchanged | unchanged | 830.00 |
| 3 | 983.44 | 960.48 | 942.24 | 935.60 |
| 5 | 1309.20 | 1153.52 | 1101.92 | 1068.00 |

The adjacent writers won all 60 rounds against both stock controls
at each changed width. The file layout keeps one-column draft reads fast.
IO pressure exceeded 10 percent in all 17 samples. Archive 6d040deb236e
measures the isolated kernels. Full-model throughput remains open.

A repeat on another MI50 included smaller output spans from the same
weights (fd2d115f3489). The four-row reader needs at least 7680 outputs
at three columns or 1920 at five on a 60-unit MI50. With five columns,
nine spans from 2560 to 248320 outputs saved 17.2 to 19.8 percent.
Three columns saved 2.92 to 3.91 percent on five spans from 8192 to
248320 outputs. The largest missed the 3 percent screen on this repeat
despite winning all 60 rounds. IO pressure was high in all 18 samples.
These are single matrix times with no communication.
Only the five-column reader advances. At three inputs the largest
matrix missed the predeclared threshold. The five-input product keeps
the file layout, the reduction tree and the order of sums unchanged.
The earlier two-width model run stopped on an incorrect dispatch
expectation. Its report at the end of generation preceded the width
sweep. It showed 4200 five-column launches but no three-column
launches. The separate verification profile below confirms the live width.

## Q8_0 output projections at five columns (MI50, 2026-12-16)

One gfx906 ran the two Q8_0 matrices from the Flash-Next MTP head with
synthetic INT8 inputs, 2560 outputs and five columns. Times in microseconds
are the faster of two padded medians and the slower of two exact medians.
There were 12 warmups and 60 balanced rounds. Receipt e19703cc1167.

| Inputs | Padded to eight | Five | Time saved | Wins out of 60, worst pairing |
| ---: | ---: | ---: | ---: | ---: |
| 6144 | 37.84 | 34.16 | 9.73% | 59 |
| 640 | 17.92 | 16.00 | 10.71% | 60 |

All output bytes agreed, with sampled scalar checks and guards intact.
The 640-input shared expert normally runs inside the fused MoE step.
Only the 6144-input shape joins the 2560-input reader in the model comparison below.

### Four-draft verification on five MI50s

Qwen3.8-Flash-Next Q8_0, ROCm, INT8 activations, MTP4, equal layer shares, direct loading, file lookup and a 128-token microbatch, 2026-12-16.
Both arms include the INT8 expert and short projection changes.
The baseline is b732298ba.
The candidate b6f9a8b34 uses the five-column reader on 2560 inputs and on 6144 inputs with 2560 outputs.
Each invocation used 128 prompt tokens, 64 generated tokens and five timed repeats.
The order was baseline, candidate, candidate, baseline, with a separate profile.

| Metric | Baseline | Candidate | Change | First pair | Reverse pair |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prefill, tokens/s | 631.580 | 633.020 | +0.23% | +0.37% | +0.08% |
| Forced IDs, tokens/s | 58.680 | 58.845 | +0.28% | +0.48% | +0.09% |
| Adaptive generation, tokens/s | 89.360 | 90.995 | +1.83% | +1.85% | +1.81% |
| Verify four drafts, ms | 36.108 | 34.733 | -3.81% | -4.80% | -2.80% |

The 64 generated IDs, five verification IDs, graph counts, slices and draft acceptance matched.
The five devices recorded 1764, 1680, 1680, 1512 and 1596 five-column launches.
Of the prefill and verification phases, only verification at four drafts used that build.
Forced replay stayed within 0.31% baseline spread.
Adaptive generation exceeded its 0.09% spread.
CPU and IO pressure exceeded 10 percent in 28 and 127 of 145 samples respectively.
The mean direct read took 73.500 s on the baseline and 82.185 s on the candidate, including 8.490 s more waiting for reads.
No arm was excluded.

In the earlier comparison against the same baseline, the 2560-input change alone on 3ab613147 reduced four-draft verification time from 36.027 to 35.644 ms.
Adaptive generation went from 90.875 to 91.935 tokens/s, inside the 1.45% baseline spread.
IO pressure exceeded 10 percent in 124 of 142 samples.
These are development comparisons, without a layout control or a reference runtime.

| Revision | Binary SHA256 |
| --- | --- |
| b732298ba4e6 | 9c099af77978dda822d01136989cf91f45cbaf884d61fe90a63a37739032a6b8 |
| 3ab613147781 | c1accbb511b97fa418ef346796c2ec7401e14974d9c6745b9df9da9eeaa77a04 |
| b6f9a8b34677 | a1635a9db3905506fdb009df4d75fd1e3e44fb93d5043459be195d19df80e219 |

First comparison archive SHA256 is ea36c983fc7963e89c9699e7014f0b763dc1136b51a6cbba322171b18b0d8ac2.

Both widths archive SHA256 is a488bc66808d913d9ea6886e71c730aee5bdac3145c06b7ef11db405a2058ec5.

## Using this page

Read it before any kernel or speed work, and check the failed ledger before building an arm: most ideas worth trying have been tried once.
A null result there rejects an implementation, not always the idea; each line says which, and a later win over an earlier loss is listed beside it.
Every result of a tuning step, a null one included, is added here in the same change, with its number, its date, and its commit or record path.
Profile before changing a hot path and keep the trace: the rocm-perfetto-profile skill for ROCm (rocprofv3 traces as Perfetto files), vulkan-radv-profile for Vulkan (RGP and shader statistics) and cpu-perf-profile for the CPU.

### Source keys (2026-11-23)

Sources are abbreviated in the sections below.
D:N is line N of the maintainers' shared development log, A:N line N of its archive, and I:N line N of their ideas ledger; none of the three is part of this repository.
A bare stream name such as keff33 is that stream's directory there (its `handoff.md` and `out/`); a hex string is an llmx commit.
Percent of HBM always names its denominator: the MI50's nominal 1024 GB/s, or a measured read ceiling.

### Q8_0 file rows with two to eight columns on MI50 (2026-12-14)

Split each 16-bit activation into a signed high byte and a low byte
centered on zero. For each group of eight weights, add 128 times their
sum to the low dot and 256 times the high dot. This retains the integer
sum exactly. The four output rows share each activation read and
adjacent lanes write adjacent rows. At two columns the original kernel
came from the plain module. Using its dot build as the control instead
would measure a path the runtime skipped.

These are estimated microseconds of dense products per device for
Qwen4-35B-A3B Q8_0 at tensor width two on MI50 with ROCm 7.2.1.
Sum 30, 10 and 40 times the graph medians at 4096+2048, 4096+256+256
and 2048 output rows, all with 2048 inputs. The estimates include
activation preparation. They exclude the rest of the model.

| Columns | Original | Two planes in the kernel | Packed weights and prepared planes |
| ---: | ---: | ---: | ---: |
| 2 | 1713 | 1518 | 1458 |
| 4 | 2284 | 1828 | 1718 |
| 8 | 3371 | 2606 | 2500 |

The three compiled kernels matched the timed versions byte for byte.
In the dot module all 888 other kernel entry points kept their
instructions after resolving table addresses. The original two-column
figures below are from the plain module the runtime actually used.

| Columns | Vector registers, original / trial | Scalar spills, original / trial | Kernel bytes, original / trial |
| ---: | ---: | ---: | ---: |
| 2 | 79 / 48 | 8 / 0 | 3816 / 2492 |
| 4 | 102 / 78 | 8 / 0 | 4732 / 3376 |
| 8 | 105 / 81 | 65 / 0 | 7924 / 5044 |

The packed experiment also changes the weight layout and its readers.
The file-layout version keeps the existing model, memory and loader.

### HTTP throughput with two byte planes (2026-12-14)

Two MI50s, ROCm tensor width 2, Q8_0, f16, no drafter. Each row gives aggregate output tok/s including prefill and HTTP through the final reply.
The server ran the baseline, trial and layout control in that order, then in reverse. Each request generated 64 tokens.
The three builds shared the pending kernel plan before the unrelated stream vectorization change was removed from the landing stack. These are development results.
The layout control perturbs the baseline's code layout without changing the product.
The band is the larger of the layout effect and the largest difference between repeats of the same build.

| Model | Prompt tokens | Requests | Base | Trial | Layout | Change | Band |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B | 16 | 1 | 81.23 | 79.73 | 79.32 | -1.85% | 4.80% |
| Qwen4-35B-A3B | 16 | 2 | 120.02 | 127.21 | 117.09 | +5.99% | 2.44% |
| Qwen4-35B-A3B | 16 | 4 | 183.38 | 196.40 | 181.95 | +7.10% | 2.70% |
| Qwen4-35B-A3B | 16 | 8 | 240.87 | 262.95 | 239.99 | +9.17% | 4.45% |

Replies and native token IDs matched. All runs are included.
Qwen4-35B-A3B had 172 CPU and 178 I/O pressure flags across 185 samples. Raw evidence SHA256: 0a691baa945e004ccdb7cd6768bbc906dcf73f24bbd97cb2968c215316579ab6.
The gain exceeded the band for two, four and eight requests. One request was slower inside the band.
These are development comparisons under load. They do not establish parity with a reference runtime.

### Q8_0 four-row register check on gfx906 (2026-12-14)

The earlier timings above compare the modules actually selected. At two
columns the earlier dispatch used the plain module. The ISA check reads
the dot module at all three widths, even on the earlier build. Its metadata
therefore differs in the first column count. The dot objects from main
412e7f47b and grouped 1125b2c03 have the same baseline counts.
The combined trial is 6a77b4f36.

| Columns | Scalar spills before / after | Vector registers before / after | Code bytes before / after |
| --- | --- | --- | --- |
| 2 | 10 / 0 | 75 / 48 | 3792 / 2492 |
| 4 | 8 / 0 | 102 / 78 | 4732 / 3376 |
| 8 | 65 / 0 | 105 / 81 | 7924 / 5044 |

All three trial kernels have zero scratch and zero vector spills.
In this larger build, 997 of 1000 kernels in the grouped dot object
match the combined trial after resolving table addresses.
These checks cover the compiled kernels. The HTTP comparison below
includes the grouped expert and wide products as well.

### HTTP throughput with grouped experts and wide rows (2026-12-14)

Two MI50s, ROCm tensor width 2, Q8_0, f16, no drafter. Each row gives aggregate output tok/s including prefill and HTTP through the final reply.
The server ran the baseline, trial and layout control in that order, then in reverse. Each request generated 64 tokens.
The three builds shared the pending kernel plan before the unrelated stream vectorization change was removed from the landing stack. These are development results.
The layout control perturbs the baseline's code layout without changing the product.
The band is the larger of the layout effect and the largest difference between repeats of the same build.

| Model | Prompt tokens | Requests | Base | Trial | Layout | Change | Band |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B | 16 | 1 | 82.07 | 82.23 | 81.75 | +0.20% | 0.39% |
| Qwen4-35B-A3B | 16 | 2 | 119.82 | 119.86 | 121.70 | +0.04% | 2.13% |
| Qwen4-35B-A3B | 16 | 4 | 184.16 | 183.48 | 184.66 | -0.37% | 3.59% |
| Qwen4-35B-A3B | 16 | 8 | 247.82 | 244.58 | 245.74 | -1.31% | 3.82% |
| Qwen4-35B-A3B | 16 | 16 | 288.84 | 305.89 | 281.40 | +5.90% | 2.58% |
| Qwen4-35B-A3B | 16384 | 1 | 4.43 | 4.41 | 4.42 | -0.54% | 0.99% |
| Qwen3-8B | 16 | 12 | 305.02 | 340.48 | 304.69 | +11.63% | 3.01% |

Replies and native token IDs matched. All runs are included.
Qwen4-35B-A3B had 7 CPU and 181 I/O pressure flags across 198 samples. Raw evidence SHA256: 2a6ded533142750a5c1d689001fd273bd4d5b3f7a7488ca7db59d4ed2ede871e.
Qwen3-8B had 27 CPU and 41 I/O pressure flags across 41 samples. Raw evidence SHA256: d5a67f85c1b97973425ed20920fd77d1b62315d2c592e4aef76683d5ce268d5f.
The gains exceeded the band for 16 requests on Qwen4 and 12 on Qwen3. The lower concurrency and long-prompt results were inside it.
These are development comparisons under load. They do not establish parity with a reference runtime.

## Device limits, measured to 2026-11-23

### MI50 gfx906 under ROCm

| Limit | Value | Condition | Source |
|---|---|---|---|
| HBM nominal | 1024 GB/s | HBM2, four stacks | spec |
| Read, one 6.8 GB stream | 937 GB/s | one read kernel | cuts14, D:1345 |
| Read, real product bytes as a stream | 889 GB/s | same 27B tw4 bytes, 7.66 ms | cuts14 |
| Read-only graph, 257 launches | 844 GB/s (82%) | 6.6 GB int8 rows, 10 s sustained | bypass24, D:553 |
| Persistent kernel with next-row prefetch | 855 GB/s | best arm of the same bench | bypass24 |
| Ideal Q8_0 loader | 838 GB/s | layout costs about 0 against a raw grid stride at 840 | D:602 |
| Read ceiling by call size | 868-880, 713 at 7 MB, 536 at 2.8 MB | decode shapes | A:12688, A:17430 |
| Floor fit for held Q8_0 | 3.3 us + bytes / 889 GB/s | slope 897 small, 857 from 4352 rows | cuts27, cuts28, D:1777 |
| Held Q8_0 rows of six to nine spans against the stepped two-row build | 42.72 against 47.73 us at 6144 values, 55.33 against 62.13 at 8192, 61.22 against 67.00 at 8704 (27B tw2 down); scales staged a thread each; 27B int8 tw2 decode 46.71 to 47.50 tok/s | 5120 rows, int8, one MI50 | microbenchmark and model timing |
| Held Q8_0 pair launch against two | 2.3-2.4 us saved a pair, back to back; the reference's c_gemv2 body alone reaches 341-358 GB/s against 460-546 | 512 to 4300 rows of 2304, int8 | inkspd1aq mb9 |
| Held Q8_0 list launch of four calls against two pairs | flat grid 22.3-22.8 to 19.8-20.3 us back to back, 27.4-28.0 to 24.6-25.4 flushed; the same calls over grid y 24.8-24.9 (empty blocks cost more than the launch saves) | 4300 and 4332 rows of 2304 on three twins, int8 | inkspd1ar mb10 |
| Normed query mix of three queries (one launch, per-query norm weight, one parts twin) against the mix, three `rms_norm` twins and two list launches | us a layer chain p50 of 5 reps at 1/2/4 items: 41.6/45.5/46.2 to 28.6/29.9/31.8 at 9 parts, 29.9/31.1/33.0 at 3, 34.1/38.1/37.4 at 1; every rep gains at least 5 us; bits equal | one row of 2304, int8, 6 launches to 2 | inkspd1as mb11 |
| Inkling-2-Mini decode launches a token, both cards | int8 1567 (spd/dense 1bc7baac), 1518 with the held list launch, 1485 with the normed query mix; f16 1661/1651/1585; the decode A/B of the last two is inside the host-noise band (fast-mode int8 means 67.2 against 68.0 tok/s, best 69.8 against 68.7) | tw2, rocprofv3 kernel counts, (tg48 - tg16) / 32 | inkspd1au t3, t4 |
| Production Q8_0 products | 755 GB/s, 9.01 ms a token | 27B Q8_0 int8 tw4, per-shape graphs | cuts14 |
| Production by projection | gate_up 723, down 671, qkv 621, head 767 GB/s | 27B, 11-14 | A:20342 |
| Ladder from read to product | 855 read, 800 held loads, 775 with y store, 692 with dot, 636 main | q_b 22.3 MB | A:28356 |
| Routed MXFP4 | 592 gate+up, 430 down vs 882/840 ceilings | one row | A:21801 |
| Routed, ALU bound | 349 GB/s, VALUBusy 87-89%, MemUnitStalled 0.4% | routed8 with cache-resident loads | A:17346 |
| sdot4 peak | 53.6 TOPS | compute bound above 16-20 rows a group | A:14593 |
| Host launch, hipModuleLaunchKernel | 1.2-2.0 us; 3.0-3.5 us with four threads to four devices | empty kernel | bypass31 D:1500, qdev28 |
| hipGraphLaunch / own AQL packet | 0.03 / 0.006-0.009 us per kernel | host side | bypass31 |
| Device cost per dispatch | 0.80 us gap, 1.25-1.34 us per empty dependent packet | same for graph and own AQL | bypass7, bypass31 |
| Device cost per small read kernel | about 0.88 us launch and drain plus 1.0 us dependency ramp | fit | D:1500 |
| Boundary in the product stream | about 2.4 us a launch | (B-E)/443 | bypass22/24, D:562 |
| Dependent tiny kernel | about 6 us device time, 5.1 in a graph | 8B decode | STATUS, ROCm decode launches and host time (2026-10-30) |
| Hidden kernel arguments | 1.4-2.9 us a launch from reading gridDim.y | | backends-gpu Kernel notes |
| Barrier-AND, system fences, host kernargs | +2.0 us a dependency, +1.3 us, +1.2 us a packet | raw AQL | bypass7 |
| Two AQL queues | 5.72 vs 11.40 us a kernel: they overlap; one queue never does | | bypass31 |
| Dirty L2 after a writing kernel | about 1 us + 1 us/MB before a product | | D:1466 |
| Graph launch device time | 4-9 us; break-even 10-16 kernels a run | | launch1 |
| Graph runs through decode sums (2026-11-25) | device time a token 6.86 ms cut at every sum, 6.81 a graph a stretch between sums, 6.35 / 6.05 / 5.96 / 5.95 ms at 18 / 64 / 216 / 864 kernels a graph through the sums: about 1 us a launch, most of it gone by 64 | two MI50, 864 small launches a card a token, a spin sum every 48; eager kernel arguments in host memory cross PCIe at each first load | standalone launch and sum harness |
| Graph runs on land/inkling6 (2026-11-27) | int8 tg128 median 78.26 to 85.44 tok/s at width 2 (+9.2%, 6 rounds) and 75.13 to 84.68 at width 4 (+12.7%, 6 rounds), the runs faster in every pair, ids equal, no load-time sum give-ups; counters at width 2: 9000 steps, 9005 launched, 2 built, held sums 768 launched, 0 built | Inkling-2-Mini Q8_0 hard prompt, --kv-tokens 4096, MI50 ROCm, both arms built the same way, interleaved, host load 4-14 at width 4 and 29-37 at width 2 | measured before landing |
| Walk arguments in graph runs (2026-11-28) | a per-sum push epoch in the walking build's arguments made every decode run holding it new: tg64 runs launched/built 0/0 at width 4, 2496/4 with the epoch gone; tg128 73.28 to 78.48 tok/s at width 4, 74.82 on the stack without held sums | Qwen3.6-27B Q8_0 int8, four MI50 ROCm, 6 rotated rounds an arm | measured before landing |
| Build every member's runs before any launches (2026-12-18) | a tensor group's flush that finds or builds every member's runs before any member launches, against each member in turn: CUDA decode +25.5% after 2049 tokens and +26.5% after 17668 with graph runs (+16.5% and +15.3% at an older head on another rental), where the in-turn order let a build wait behind a held sum; HIP decode -3.2% behind 16384 tokens and -1.8% with 3 stalled requests on Qwen4-35B-A3B Q8_0, -3.8% for one 27B request after 16k, in all 3 rounds, so only CUDA builds first (`build_runs_first`) | 2x RTX 3090 Qwen4-35B-A3B UD-Q4_K_M; two MI50 Qwen4-35B-A3B and Qwen3.8-27B Q8_0; int8, tensor width 2, 3 rotated rounds, ids equal | STATUS, CUDA decode graph runs |
| Wider controller grid (2026-11-26) | normed_gate_mix at more blocks an item gains nothing: one block a CU at 240 VGPR; three items 30.6 to 30.9 us and one item 15.4 to 15.8 us with code prefetched after a 22.6 MB stream; the one-body build forced to 128 VGPR spills 104 and runs 40.8 against 21.0 us hot | one MI50, width 2304, rank 64, bits equal at every grid | standalone kernel microbenchmark, two arms |
| Host record cost | 5.3 us a launch (Inkling), 3.7 us x 864 = 3.2 ms a member (27B 1x4) | | inkgpu6, qdev26 |
| Dispatch stall | 510-512 workgroups of 256 threads stall about 40 us; 508 and 513 do not | RADV shows none | STATUS, The tile reduce within the resident workgroups (2026-11-19) |
| Code fetch | delta_step, about 27 KB of code, 32.2 us in situ vs 20.8 in bench: evicted from L2 and I-cache by the weight stream | | cuts22, D:1493 |
| Cold instruction fetch | one block, 8 KB of s_nop after an I-cache thrash, code still in L2: +0.1-0.15 us/KB straight, plus 25-50 ns a taken branch into a cold line (16/64/128 shuffled chunks +1.7/+2.9/+4.3 us); a kernel waits for its slowest CU, so one cold CU costs the whole launch | Inkling tw2 pre-expert chain about 8 us a chain in situ (query_mix4 runs about 6.5 KB of its 29.7 KB object; route_step_f32 25.6 KB; matmul_normed_f32 50.4 KB) | inkdec4/lr3, inkdec5/lr4 |
| First memory access | a kernel's first dependent L2 load 1.28 us, each later dependent load, glc load or atomic with return 0.25 us (one thread); a kernel cannot hide it, so a launch chain pays it per launch | | inkdec6/lr5 |
| Clock | idle mclk 350 MHz; after 2-9 ms idle the core runs about 1478 MHz for 1.3-9 ms; a 2 ms idle costs the next gate+up 22% | power cap 225 W | A:12722, D:297, D:1467 |
| Cross-card hop | 1.70-1.75 us one way (kernel polling own VRAM flag); 3.7-3.9 us through the CP barrier-AND | | bypass mb1c, sums4 |
| Link | 14.25 GB/s push per pair, Gen4 x8; 9.0 each way duplex | | measured |
| Sum ceilings | kernel_sum_ceiling 8.71 / 8.30 / 8.74 GB/s per member at W2/3/4; all-reduce 9.3 / 8.99 / 8.97 | | sums4, D:1323 |
| Sum floor | per-epoch 3.9-5.4 us; real W4 decode sum 9.5 us = dispatch 2 + work 6.4 + re-arm 1.1 | small n | D:1294, D:1843 |
| Sums against RCCL | per window 5.82 / 7.60 / 10.95 us vs RCCL 16.79 / 24.87 / 31.07 at 256 floats W2/3/4 | | STATUS, Sums timed per window of calls (2026-11-23) |
| Peer reread | stale through the target's HDP read cache; only a device HDP flush fixes it | | sums46, sums47 |
| Timer | s_memrealtime runs at 25.0 MHz, steps 0.16 us | | bypass26, D:664 |

### MI50 under Vulkan (RADV)

| Limit | Value | Condition | Source |
|---|---|---|---|
| Read | 805 GB/s | | MULTI-DEVICE, The hardware, measured |
| Dependent dispatch | 4.1-5 us whatever it does; two streams on one card 1.02x | | same |
| Barrier floors | no barrier 0.05 us; exec only 0.72-1.15; compute memory barrier 2.20-2.30; product full barrier 3.60 | dependent dispatches | vksum43 dfloor |
| Pipeline switch | 3.1-3.2 us on the compute-only queue, 0.1 us on the graphics family | | A:1360 |
| Extra submission | 10-36 us of device time | | VULKAN, Structure |
| Row kernels | time follows instructions, not bytes: 64 and 2048 rows both about 10 us; the 151936x2048 head 138 GB/s | early 2026-10 | VULKAN, Kernels |
| Timestamps | inflate small dispatches, 26 us without vs 39.5 with | Q4_K 12288x2048 | VULKAN, Kernel notes |
| Routed tiles | MXFP4 float tile 24-28 GB/s vs 288 dense; one-row routed 272 | | A:15087, A:17555 |
| Sums | tagged vec4 lag 1 n1 11.1 / 13.0 / 15.4 us; ceiling 9.3 GB/s; large n 91-93% of it, small n 15-27% of the hop | | vksum29, vksum plan |
| Write-back-only barrier | W2 n1024 9.38 to 8.29 us a sum | | vksum44 |

### Radeon VII (Windows, AMD driver)

| Limit | Value | Source |
|---|---|---|
| Memory | about 1 TB/s; Q4_K matmul reads 390 GB/s of it, latency bound | VULKAN, Kernels |
| Shape | subgroup 64, 32 KiB shared, 128-byte push constants, no cooperative matrix | VULKAN, The device this is designed against |
| Issue | v_mad_u64_u32 at quarter rate took a third of the Q4_K kernel's issue slots; one buffer_load_ubyte per byte | VULKAN, Kernels |
| Channels | power-of-two-wide F32 rows hit one channel: 4096x2048 took 7-10x a 4096x2080 tile, on either card | VULKAN, Kernel notes |
| Missing | no launch, barrier or sum figure is recorded | gap |

### Radeon AI PRO R9700 (gfx1201, Windows, AMD driver 26.6.4, 2026-11-28)

| Limit | Value | Source |
|---|---|---|
| Shape as Vulkan reports it | subgroup 64 by default, 32 to 64 under size control on compute; 64 CUs (4 SE x 2 SA x 8), 2 SIMD a CU, 16 waves a SIMD, 1536 VGPRs a SIMD; 32 KiB shared a workgroup; integer dot (4x8 signed accelerated, 16-bit not) | r97tune caps probe |
| Cooperative matrix | VK_KHR_cooperative_matrix, subgroup scope, 16x16x16 only: f16 x f16 to f16 or f32, s8/u8 to s32 (saturating forms too), bf16 to bf16 or f32, two FP8 forms to f32; no 16-bit integer form | r97tune caps probe |
| Q8_0 prompt product on cooperative matrix | 37-49 TFLOPS at 512 rows, exact codes and f16 activations, F32 sums a block of 32 then scaled in F32 (error 3e-8 to 2e-7 of the sum's magnitude): 1024x4096 47.7, 1024x3072 39.6, 3072x1024 33.1, 4096x6144 47.3, 4096x12288 49.1, 12288x4096 47.7; best tile 128x128 or 128x64 staging one block a barrier, 64x64 at two blocks for 1024-output calls | r97tune cmprobe (local microbench, not in the tree) |
| The same products on llmx main | float tile (matmul_tile_tall, 146 VGPR) about 10.7 TFLOPS in situ, 0.6B pp512 | --profile, main 6adeee63d |
| Scale per block in the cooperative product | folding the scale out entirely (wrong numbers, a bound) was 5% faster at 1024x4096 | cmprobe mode 1 |
| Decode reads | Q8_0 rows 2560 wide 486 GB/s, 17408 wide 298 GB/s; Q4_K 480; Q6_K 17408 wide 320 (one column, f16) | llmx-backend-vulkan-test --decode-rates, main |

### CUDA

| Limit | Value | Source |
|---|---|---|
| Shared memory an SM | sm_86/89 100 KB, sm_80 164 KB, sm_90 228 KB; block cap 48 KiB | CUDA, The int8 prompt tile on other cards |
| Registers | 128 registers sets two 256-thread blocks an SM; `__launch_bounds__(kThreads,1)` took 128 to 182-187 and halved blocks | same, A:24667 |
| IMMA fold | about 16 FP32 instructions per 32-fold; the tile caps near 35-45% of integer peak on Ampere, 50-60 on Ada and Hopper | same |
| Host issue of a sum | 10.6 us host vs 10.0 us member busy at 2048 floats; timed cuEventRecord 1.2-1.9 us, untimed 0.18 | STATUS, Tensor-group sums against NCCL (2026-11-18) |
| Links without peer access | 3080 Ti copy engines 33.9 down / 32.1 up GB/s, host cap 40-45; kernel stores 4.8-11 | sums4, sums25 |
| sm_90 | only tile8_tall spills of 4/8 B recorded; no bandwidth figure | cuda82 |

### CPU (Ryzen 7 5800X, AVX2)

About 50 GB/s; DOT_ROWS is the fused kernel's width, not a tunable; no software prefetch on sequential weight streams ([backends-cpu](src/backends-cpu.md)).
On the maintainers' MI50 machine, `CpuBackend::moe_step` read about 27 GB/s at host load 20 (A:19587).

## Radeon AI PRO R9700 (gfx1201), measured 2026-11-28

The hardware sheet for kernel work on the R9700 (Navi 48, RDNA4), written before further tuning there.
Every number says where it comes from: **DS** is an AMD datasheet or AMD document, **2nd** a secondary site quoting one, **ISA** the LLVM AMDGPU sources or AMD's matrix instruction calculator, **F** a formula from those, and **M** a measurement by the r97spec1 probes.
The probes are HIP kernels built with TheRock 10.1 `hipcc` for gfx1201 and run through the driver's `amdhip64_7.dll` (HIP runtime 7.2), and Vulkan shaders run on the AMD proprietary driver 26.6.4 (LLPC, driverVersion 2.0.331), on the R9700 sandbox box (rocm:1, vulkan:0), at default clocks.
Sources, logs and the box commands are in r97spec1 (`hip/`, `vk/`, `out/run2.log`, `out/vk4.log`); peak rates are the best of five timed launches (six in Vulkan) of a kernel of 3 to 24 ms, memory and clock runs the best of two or three; logs `out/run2.log`, `out/vk4.log` and, with random operands and buffers, `out/run3.log`.
HIP lists one R9700 (rocm:1); Vulkan lists it twice with one device UUID, a duplicate driver entry of the same card (per the coordinator), and the probes take the first.

### Specs

| Item | Value | Source |
|---|---|---|
| Compute units | 64 CUs, 32 WGPs; two SIMD32 a CU (4096 stream processors) | DS: ROCm GPU hardware specifications table (rocm.docs.amd.com/en/docs-7.2.4/reference/gpu-arch-specs.html); WGPs and SIMDs derived |
| Matrix units | 128 AI accelerators, two a CU | 2nd: kad8.com R9700 launch article |
| Wave size | wave32 native and the HIP default; wave64 supported | DS: ROCm table; ISA: GCNFeatures.td FeatureISAVersion12 |
| Boost clock | 2920 MHz; base and game clock not found | 2nd: servethehome.com R9700 article |
| Clock under load | 3.23-3.26 GHz on FMAs (one workgroup or every CU), 3.08-3.09 GHz on f16 WMMA over every CU, held for a 1.47 s kernel | M: shader cycle counter against the realtime counter, taken as 100 MHz (the Vulkan timestamp period is 10 ns; the counter measured 98.8-99.1 MHz against event time, which includes launch); inferred, not a clock register |
| Memory | 32 GiB GDDR6, 20 Gbps, 256-bit, 640 GB/s | DS: ROCm table (size); 2nd: servethehome, wccftech (speed, width, bandwidth) |
| L2 | 8 MiB (6 MiB on Navi 31), four 2 MiB slices | DS: ROCm table; 2nd: chipsandcheese.com RDNA4 architecture article (slices) |
| Infinity Cache (MALL) | 64 MiB; bandwidth not published | DS: ROCm table |
| Graphics L1 | none: on RDNA4 it is a read/write coalescing buffer, not a cache | DS: ROCm table (N/A); 2nd: chipsandcheese |
| L0 vector / scalar / instruction | 32 / 16 / 32 KiB | DS: ROCm table |
| LDS | 128 KiB physical, a WGP (inferred from the ROCm table, which gives no scope); 64 KiB addressable by one workgroup, 1 KiB granules, 32 banks | DS: ROCm table; ISA: GCNFeatures.td |
| VGPRs | 1536 a SIMD lane, 192 KiB a SIMD (768 KiB a WGP in the ROCm table); at most 256 a wave, so 256 VGPRs leave 6 waves a SIMD and 96 or fewer the full 16 (16 assumed from gfx11, inferred); dynamic VGPR allocation exists for wave32 compute but is off by default | ISA: Feature1536VGPRs, dynamic-vgpr; DS: ROCm table |
| Cache lines | 128 bytes for data and instructions | ISA: GCNFeatures.td |
| Board | 300 W TBP, PCIe 5.0 (x16 not confirmed) | 2nd: servethehome, kad8 |

### Peak per dtype

Formula: peak = ops a clock a CU x 64 CUs x 2.92 GHz, the clock AMD's figures use.
A wave32 16x16x16 WMMA does 8192 operations; f16 and bf16 take 16 cycles on a SIMD and the 8-bit forms 8 (ISA: AMD matrix instruction calculator, `-a rdna4`), so with two SIMDs a CU the f16 rate is 2 x 8192 / 16 = 1024 a clock a CU, and the 8-bit rate 2048.
The probes ran faster than 2.92 GHz, so a measurement can exceed a datasheet figure; the last column divides matrix rates by the measured 3.08 GHz and VALU rates by 3.23 GHz.
Matrix rates depend on the data: with random operands the Vulkan f16 rate fell from 185-209 to 169-184 T/s and the int8 rate from 396-409 to 350-357 (zero and splat operands ran faster), so the random-data figures are the ones to plan with; the HIP operands are small arithmetic sequences, not random.

| Dtype and path | DS dense / sparse (TFLOPS or TOPS) | F: ops/clk/CU x 64 x 2.92 GHz | M: HIP (T/s) | M: Vulkan (T/s) | M: ops/clk/CU at the measured clock |
|---|---|---|---|---|---|
| FP32 vector | 47.8 | 256 (128 FMA lanes x 2, dual issue counted) = 47.8 | v_fma_f32 23.2-23.4; v_dual_fmac_f32 41-42; wave64 v_fma_f32 43-45 | fma 24.2-24.7 (subgroup 32), 39.7-40.8 (subgroup 64) | 112-113 / 198-204 / 210-216 |
| FP16 vector, packed | 95.7 | 512 = 95.7 | v_pk_fma_f16 50-52 (wave32 and wave64 alike); v_dot2_f32_f16 45-47, wave64 79, VOPD v_dual_dot2acc_f32_f16 75 (inline asm) | f16vec2 fma 53 | 242-252 (pk_fma), 363-382 (dot2 dual issue or wave64) |
| FP16 matrix | 191.4 / 382.7 | 1024 = 191.4 | WMMA f32 accumulate 183-193, f16 accumulate 192-200, wave64 195-198; SWMMAC 16x16x32 336-389 | random operands: coopmat f32 accumulate 169 (32) / 180 (64), f16 accumulate 173 / 184 | 857-1015 |
| BF16 matrix | 191.4 / 382.7 | 1024 = 191.4 | WMMA 192-202; SWMMAC 349-364 | not usable (below) | 974-1025 |
| FP8 / BF8 matrix | 382.7 / 765.5 | 2048 = 382.7 | WMMA 325-333 (all four A/B pairs); SWMMAC 608-622 | not usable (below) | 1649-1689 |
| INT8 matrix | 382.7 / 765.5 | 2048 = 382.7 | WMMA iu8 351-352, wave64 353-360; SWMMAC 658-672 | random operands: coopmat s8 353, u8 357 (32); 350 (64) | 1776-1826 |
| INT4 matrix | 765.5 / 1531 | 4096 = 765.5 | WMMA 16x16x32 iu4 663-682 (16x16x16 iu4 runs at the int8 rate, 348-357); SWMMAC 16x16x64 1242-1286, while SWMMAC 16x16x32 iu4 (659-683) gains nothing over dense 16x16x32 | not exposed | 3363-3460 |
| INT8 dot, VALU | none | v_dot4: 8 ops x 64 lanes = 512 | v_dot4_i32_iu8 99-101, wave64 167; v_dot4_u32_u8 99-101 | dotPacked4x8AccSat 104-105 (32), 169-174 (64) | 479-489 / 808-842 |
| INT4 dot, VALU | none | v_dot8: 16 x 64 = 1024 | v_dot8_i32_iu4 198-202 | not exposed | 958-977 |
| FP8 dot, VALU | none | 512 | v_dot4_f32_fp8_fp8 100-101 | not exposed | 484-489 |
| Dependent WMMA, one wave | | 16 issue cycles (f16) | v_wmma_f32_16x16x16_f16: 27.9 cycles a dependent step, so a wave needs two independent accumulators, or a SIMD two waves, to issue at the full rate | | |

DS figures: AMD's R9700 spec table as quoted by servethehome, neowin.net and flopper.io (2nd; AMD's own page did not load, so its footnote was not read).
Sparse rows use the 4:2 structured-sparsity SWMMAC instructions and count dense-equivalent operations, as AMD's sparse figures do.
Discarded: a Vulkan `dotPacked4x8 + add` loop and the f16-accumulate and iu8 latency loops were folded by the compiler (impossible rates), and are not in the table.

**The FP16 matrix figure is 191 TFLOPS dense, not 95.** 95.7 is AMD's FP16 *vector* (packed VALU) figure; FP16/BF16 matrix is 191.4 dense and 382.7 with sparsity, and WMMA through HIP measured 183-202 T/s dense and cooperative matrix through Vulkan 169-184 with random operands: 87-99% of 1024 operations a clock a CU at the measured 3.08 GHz.
v_pk_fma_f16 has no dual-issue form and measured 50-53 T/s on both wave sizes; the 16-bit VALU paths that come nearest the 95.7 figure are v_dot2_f32_f16 in wave64 (79) and its VOPD pair v_dual_dot2acc_f32_f16 in wave32 (75), which the compiler did not emit on its own.
In wave64, FP32 FMA and the dot instructions run 1.7-1.9x their wave32 VOP3 rate, about what VOPD pairs give in wave32; v_pk_fma_f16 gains nothing.
int8 WMMA reaches 87-89% of twice the f16 rate on both APIs once the Vulkan operands are random.

### Memory and caches, measured

A read, write or copy kernel of 1024 workgroups of 256 threads sweeps a buffer of the given size as float4 at grid stride, passes times, and the rate counts the bytes requested (M: r97spec1 `out/run3.log`, HIP, with buffers of random data; Vulkan read in `out/vk4.log` and `out/run3.log`).
The read kernel issues one load a thread an iteration, so the cache rows are lower bounds of what the caches give; a variant with four loads in flight and a smaller grid read less below 40 MiB, so occupancy, not load depth, limits these rows.
Up to 4 MiB a thread rereads its own addresses each pass, so L0 hits may inflate those rows.

| Buffer | Read GB/s (HIP / Vulkan) | Write GB/s | Copy GB/s (read + write bytes) | Reading |
|---|---|---|---|---|
| 1-8 MiB | 6100-9200 / 5500-13000 | 3800-5000 | 6400-7800 | caches; no separate 8 MiB L2 edge shows |
| 10-32 MiB | 4600-7400 / 3300-6300 | 4100-4500 | 1600-6500 | copy touches twice the buffer, so its fall past 12 MiB is the same 32-40 MiB edge as reads |
| 40-128 MiB | 1500-2200 / 1000-1900 | 1800-2500 | 1200-1500 | the drop comes at 32-40 MiB, below the 64 MiB MALL size; inferred to be MALL hits |
| 256 MiB | 1100-1300 / 1290-1300 | 1580-1850 | 550 | unexplained: twice DRAM at four times the MALL size, with random data, so not compression |
| 512 MiB-2 GiB | 613-624 / 618-619 | 600-614 | 542-548 | GDDR6: 97% of 640 GB/s read |

A latency chase would place the cache edges exactly and is not done (gap).
LDS: ds_load_b128 at conflict-free addresses read 12.0-13.9 TB/s across the card in the default WGP mode and 17.0-17.2 TB/s compiled with `-mcumode`, and ds_load_b64 14.4 and 17.9 at 512 workgroups; at 3.2 GHz that is 64-70 bytes a clock a CU in WGP mode and 83-87 in CU mode.
The hardware LDS peak is not published; 128 bytes a clock a CU (32 banks x 4 bytes) is an assumption, so these figures are not called a fraction of it.

### Instruction support

ISA columns from LLVM's GCNFeatures.td (FeatureISAVersion9_0_6, 11 and 12) and BuiltinsAMDGPU.td; HIP and Vulkan columns are what the probes ran on this box.

| Operation | gfx906 (MI50) | gfx11 (RDNA3) | gfx12 (R9700) | HIP on gfx1201 | Vulkan, AMD driver 26.6.4 |
|---|---|---|---|---|---|
| WMMA f16, bf16 -> f32 / f16 / bf16, 16x16x16 | none | yes, A/B duplicated across lane halves, 32 cycles a wave32 f16 op | yes, no duplication, 16 cycles | all four (`__builtin_amdgcn_wmma_*_w32_gfx12`, `_w64_gfx12`) | f16 -> f32 and f16 -> f16; bf16 listed, no extension |
| WMMA fp8 / bf8 -> f32 (four A/B pairs) | none | none | new, OCP E4M3FN / E5M2, 8 cycles | yes | two float-accumulating types listed as 1000567000 and 1000567001, inferred to be E4M3 and E5M2 under a pre-release enum (the SDK header has 1000491002/3), VK_EXT_shader_float8 absent |
| WMMA iu8 -> i32 (signedness per operand, clamp) | none | yes | yes, 8 cycles | yes | s8, u8 and the mixed pairs, with and without saturation |
| WMMA iu4 -> i32, 16x16x16 and 16x16x32 | none | 16x16x16 | both | both | not exposed; two vendor types 1000142000/1000142001 with s32 results are listed and unidentified |
| SWMMAC (4:2 sparse A, index operand) f16, bf16, fp8/bf8, iu8, iu4 | none | none | new | yes, 2x the dense rate | not exposed |
| v_dot2_f32_f16 | yes | yes | yes | yes | through the compiler |
| v_dot2_f32_bf16, v_dot2_f16_f16, v_dot2_bf16_bf16 | none | yes | yes | yes | bf16 not exposed |
| v_dot4_i32_i8 (signed only), v_dot8_i32_i4, v_dot2_i32_i16 | yes | none | none | | |
| v_dot4_i32_iu8, v_dot8_i32_iu4 (mixed sign) | none | yes | yes | yes | 4x8 packed signed, unsigned and mixed reported accelerated; 16-bit dot not |
| v_dot4_u32_u8, v_dot8_u32_u4 | yes | yes | yes | yes | |
| v_dot4_f32_fp8/bf8 (four pairs) | none | none | new | yes | not exposed |
| v_pk_fma_f16, v_pk_mul_f16, v_pk_add_f16, v_fma_mix | yes | yes | yes | yes, no dual issue | yes |
| Packed f32 (v_pk_fma_f32) | none | none | none | | |
| VOPD dual issue (wave32) | none | yes | yes, includes dot2acc f16 and bf16 | v_dual_fmac_f32 emitted | |
| fp8 conversions (v_cvt_f32_fp8, v_cvt_pk_fp8_f32, stochastic) | none | none | new, OCP | builtins present | |
| v_cvt_pk_bf16_f32 | none | none | none (gfx950 and gfx1250 only) | | |
| Transpose loads global_load_tr_b64 / b128 | none | none | new (no LDS transpose load) | builtins present | |
| s_prefetch_inst / s_prefetch_data | none | none | new | builtins present | |
| Split wait counters (s_wait_loadcnt, dscnt, kmcnt...) | | | new | | |

WMMA operand layout on gfx12, wave32, 16x16x16 f16 (ISA: AMD matrix instruction calculator): A is 4 VGPRs a lane, lane `16*((k/4)%2) + i` holds row i, so lanes 0-15 carry k 0-3 and 8-11 and lanes 16-31 carry k 4-7 and 12-15, two halves a VGPR; B is the same with column j for row i.
The f32 result is 8 VGPRs, lane `16*(i/8) + j`, VGPR `i%8`; an f16 result packs two rows a VGPR in 4.
The 8-bit forms take 2 VGPRs for A and B, lane `16*(k/8) + i`, byte `k%4`; in wave64 every operand halves.
gfx11 code needs 8 VGPRs for A and B, duplicated in lanes i and i+16, and interleaves result rows by parity, so a gfx11 WMMA kernel does not run on gfx12 unchanged.
A WMMA whose A or B reads the previous WMMA's result needs one independent instruction in between; a C operand that does is stalled by the hardware (ISA: GCNHazardRecognizer.cpp, fixWMMAHazards).

The Vulkan driver reports subgroup size 64 by default with 32 to 64 selectable, `maxComputeSharedMemorySize` 32768 bytes (HIP gives a workgroup 64 KiB), cooperative matrix only at 16x16x16 subgroup scope, and neither `shaderBFloat16CooperativeMatrix` nor `shaderFloat8CooperativeMatrix`; creating a bf16 or fp8 cooperative-matrix pipeline anyway killed the process.
llama.cpp marks proprietary drivers below driverVersion 2.0.416 (Adrenalin 26.10.1) as having a large cooperative-matrix tile slowdown (ggml-org/llama.cpp PR 31587); this box reports 2.0.331.
RADV on gfx12 exposes the same 16x16x16 shapes with f16, bf16, int8 and float8 types (Mesa `radv_physical_device.c`); it was not measured here.

### What the reference engines use on RDNA4

Read as a reference only.
llama.cpp's Vulkan backend picks KHR cooperative matrix f16 tiles, an int8 cooperative-matrix MMQ on RDNA3 and RDNA4 (PR 27952, up to 1.12x on Q8_0 and 1.22x on Q3_K on an R9700, with Q4_1, Q5_1, Q4_K and Q5_K left on f16 because int8 was slower there), a 128x128 tile on fixed drivers (PR 31587, pp512 +22-32% on a 9070 XT), and cooperative-matrix flash attention (PR 31323).
Its HIP backend runs quantized products as int8 WMMA MMQ on RDNA4 (PR 17156) with the 16x16x16 f16, bf16 and iu8 builtins, and flash attention on the f16 WMMA tile; it uses no fp8, iu4 or sparse instruction.

### Implications for llmx

1. **Prompt tile: f16 WMMA first, int8 as the opt-in.**
   The default f16 class has a 191 T/s matrix peak, four times the packed VALU rate, and Vulkan exposes it now; a developer's cooperative-matrix Q8_0 tile measured 47.7 TFLOPS on 1024 x 4096 x 512 (`r97tune/cm1.log`), 25% of it.
   int8 cooperative matrix is fully exposed in Vulkan at twice that peak (350-357 T/s measured with random operands) and stays an opt-in under docs/PRECISION.md.
   A dependent WMMA takes about 28 cycles against 16 to issue, so a tile keeps at least two independent accumulators a wave.
2. **Ridge: the matrix cores need wide tiles or cache-resident weights.**
   At 195 T/s over the 620 GB/s DRAM read the ridge is about 315 operations a byte, so a weight read from DRAM is compute-bound only above about 89 prompt rows for Q4_K and 167 for Q8_0 in f16, and about 160 and 300 in int8 at 352 T/s (Where prefill crosses to compute-bound, below, gives the method).
   From the caches, at 4.6 TB/s or more up to 32 MiB (a lower bound), the ridge falls to about 42 operations a byte or less, so a tile order that rereads weight panels from them matters more here than on the MI50.
3. **Shared memory is 32 KiB in Vulkan on the AMD driver.**
   A Vulkan tile there has half the shared memory a HIP kernel gets (RADV's limit is not measured), so staging both operands in LDS limits the tile; loading B straight from global memory into the matrix operand, as a developer's xh candidate does, is the direction.
4. **Choose the subgroup size per type.**
   With random operands f16 cooperative matrix ran 6% faster at subgroup 64 and int8 1-2% faster at 32; FP32 FMA and the dot instructions run 1.7-1.9x faster in wave64 than as single VOP3 in wave32, about the rate VOPD pairs give in wave32, and v_pk_fma_f16 gains nothing from either.
   LDS reads ran 25-30% faster in CU mode than in the default WGP mode.
5. **K-quant dequantization is VALU work, far below the matrix rate.**
   The f16 arithmetic of an unpack runs on v_pk_fma_f16 without dual issue at about 50 T/s, a quarter of the matrix rate; the rates of the bit-field, permute and conversion instructions it also needs are not measured (inferred, gap); integer unpacking into an int8 WMMA with the block scales applied in f32 afterwards, as llama.cpp's HIP MMQ does, keeps the unpack off the f16 path.
6. **fp8, bf16, int4 and sparse are HIP-only on this driver.**
   They measured at their datasheet ratios through HIP; the Vulkan driver lists bf16 and fp8 types without their extensions, so a Vulkan kernel cannot use them until a driver exposes VK_KHR_shader_bfloat16 and VK_EXT_shader_float8.
   gfx12 has no f32-to-bf16 conversion instruction.
7. **Decode reads at 97% of nominal.**
   613-622 GB/s read from DRAM against 640; decode figures on this card take 620 GB/s as the ceiling.

Gaps: no cache latency chase, no sustained clock beyond 1.5 s or power reading, no bit-field or conversion rates, no RADV measurement, no sparse path in Vulkan (none exists), and the datasheet footnotes were not read on amd.com.

### Prompt pass size on the R9700, measured 2026-12-11

`generate` on Qwen4-35B-A3B with `--ubatch` 512, 1024, 2048 and 4096, a 2005-token and a 16323-token prompt, 64 greedy tokens, `--kv-tokens 20480`, 3 rounds with the sizes rotated, on the box's R9700 cards under the AMD Vulkan driver 26.11.2.
One card ran Q4_K_M and the layer split Q8_0 on main ec49c9239; the tensor group of two ran Q8_0 on the tensor-split branch build c45b53b92, which main does not hold yet.
Medians in tok/s of the prompt, lowest and highest in brackets; greedy ids equal those at 512 in every cell, and decode stayed within 3 percent.
Two of the 72 runs failed on the connection to the box (one card, 2005 tokens at 2048 and 16323 tokens at 512, round 2), so those cells hold 2 runs.

| Cell | 512 | 1024 | 2048 | 4096 |
|---|---|---|---|---|
| one card Q4_K_M, 2005 | 1023 [1007-1058] | 1211 [1144-1317] | 1251 [1054-1448] | 1258 [1084-1451] |
| one card Q4_K_M, 16323 | 985 [976-993] | 1207 [1205-1216] | 1351 [1342-1356] | 1391 [1378-1406] |
| tensor width 2 Q8_0, 2005 | 1422 [1405-1434] | 1430 [1424-1436] | 1548 [1359-1627] | 1617 [1547-1642] |
| tensor width 2 Q8_0, 16323 | 1546 [1522-1557] | 1602 [1601-1608] | 1909 [1837-1911] | 2088 [1930-2093] |
| layer split Q8_0, 2005 | 1276 [1201-1393] | 1374 [1089-1398] | 1303 [1267-1348] | 1271 [1233-1404] |
| layer split Q8_0, 16323 | 1949 [1945-1956] | 2162 [2149-2202] | 2007 [1888-2070] | 1879 [1820-1896] |

The R9700 row takes 2048: 37 percent over 512 at 16323 tokens on one card and 23 percent on the group, and level on the layer split, whose slices are the slicer's own (`src/model/slicing.hpp`) and take the pass size only as their cap: 10 slices at 2005 tokens at every size, and 38, 24, 19 and 17 at 16323.
4096 reads 3 percent more on one card and 9 percent more on the group, and 3.6 percent less than 512 on the layer split at twice the scratch (6.83 against 3.47 GiB a card), so it is not the default; a width-2 value of its own and the layer split's cut on this card are open.

### Layer split prompt rows shared among its stages, measured 2026-12-11

`generate` on Qwen4-35B-A3B Q8_0 over the box's two R9700 cards as a layer split (`--device vulkan:1,vulkan:2`, automatic lookup storage), a 2005-token and a 16323-token prompt, 64 greedy tokens, with af8a1d0de of perf/r9700-ls-rows, which gives a layer split the preferred chunk back after the pace moves its lookup table to host memory, as the base and the stage share fcc0db1dc (the same source on af8a1d0de as perf/r9700-ls-pipeline-rows), which gives each of the two stages 1024 of the R9700's 2048 rows; `--ubatch 1024` on the base is a third arm at 20480 tokens.
Medians in tok/s of 3 rounds, lowest and highest in brackets; greedy ids equal in every cell.
At 20480 tokens the share's 2005-token figure is the median of rounds 2 to 5, its round 1 being the first run of a newly copied executable (428 tok/s), and its round 3 (1185) ran beside the other account's llama-server and is kept.

| `--kv-tokens` | Cell | base (2048 rows) | share (1024 rows) | base `--ubatch 1024` |
|---|---|---|---|---|
| 131072 | 2005 | 1422 [1408-1423] | 1424 [1421-1424] | |
| 131072 | 16323 | 2161 [2159-2164] | 2216 [2213-2219] | |
| 20480 | 2005 | 1422 [1419-1427] (5 rounds) | 1421 [1185-1426] (4 rounds) | 1423 [1411-1425] |
| 20480 | 16323 | 2127 [2120-2138] | 2217 [2163-2224] | 2215 [2214-2220] |

A 16323-token prompt reads 2.5 percent faster at 131072 tokens and 4.2 percent at 20480, in 24 slices against 19, and the share equals `--ubatch 1024` named on the base; 2005 tokens is level (10 slices in every arm).
Decode is level at 20480 tokens (89.9 against 90.3) and 1.7 percent lower at 131072 (88.9 against 90.5), where two of the share's three 16k runs ran beside the other account's llama-server at about 42 percent system CPU.
A layer split runs its prompt through its stages as slices no larger than the pass (`Model::prefill_slices`), so a smaller pass gives more slices and the stages wait less for each other as the pipeline fills and drains.

The first build shared every device's rows among the stages; on the MI50 rig that lost, so the share became the device profile's `prompt_rows_staged`, set on the R9700 row alone (1024).
On 2026-12-12, `generate` on Qwen4-35B-A3B Q8_0 at `--dtype int8` over four MI50s under ROCm 7.2.1, automatic KV budget and lookup storage, a 2049-token and a 17449-token prompt, 256 greedy tokens, the model's page cache dropped before each run, 3 rounds with the arms rotated, all built the same way on one build host for gfx906: base f50c7e7f1 (2048 rows), the first build's share 75c3f826d (512 rows on the layer split of four, 1024 on two groups of two) and a layout control bf6956cfa, the share's source with the division never taken.
Medians in tok/s, lowest and highest in brackets; greedy ids equal in every cell; the host's load average 7 to 23 through the runs.

| Layout | Cell | base | share | control |
|---|---|---|---|---|
| layer split of 4 | 2049 | 4076 [4056-4105] | 4069 [4061-4115] | 4089 [4057-4107] |
| layer split of 4 | 17449 | 5298 [5197-5301] | 5256 [5175-5261] | 5301 [5197-5303] |
| 2 groups of 2 | 2049 | 3077 [3075-3101] | 3080 [3045-3118] | 3082 [3072-3101] |
| 2 groups of 2 | 17449 | 4216 [4178-4235] | 4023 [4019-4052] | 4218 [4187-4257] |

On two groups of two the share reads 17449 tokens 4.6 percent slower (29 slices against 25), below the base in every round and outside the base's 1.4 percent round spread and the control's 0.05 percent; on the layer split of four, 0.8 percent slower in every round (45 slices against 30), inside the base's 2.0 percent spread.
2049 tokens is level on both, decode level (98.8 to 99.0 on the layer split, 118.4 to 123.1 on the groups).
The MI50 row keeps `prompt_rows_staged` 0, so its splits take what the base took; why the R9700 gains from the smaller pass and the MI50 loses is not measured.

### Routed Q4_K tile on the R9700, measured 2026-12-13

The routed expert products of Qwen4-35B-A3B Q4_K_M on the cooperative-matrix tile (`matmul_tile_m4_routed`) against main ba0aaef70's float tile, one R9700, Vulkan, AMD driver 26.11.2, f16, tok/s, medians of 5 rotated rounds with no build and no other run on the card; `bench --r 5` for the synthetic prompts, `generate` with 64 greedy tokens for the text.
The variant is one program on the same main, by default and with `--numerics relaxed`, which alone runs the tile.

| Cell, tokens | main [range] | layout control [range] | change | variant, default [range] | change | variant, `--numerics relaxed` [range] | change |
|---|---|---|---|---|---|---|---|
| synthetic 64 | 533 [529-538] | 532 [528-536] | -0.2% | 533 [527-535] | +0.0% | 922 [919-924] | +73.0% |
| synthetic 128 | 903 [900-912] | 905 [898-917] | +0.2% | 901 [897-905] | -0.2% | 1594 [1587-1599] | +76.5% |
| synthetic 256 | 1318 [1308-1329] | 1324 [1309-1334] | +0.4% | 1314 [1307-1319] | -0.3% | 2235 [2214-2244] | +69.5% |
| synthetic 512 | 1820 [1808-1840] | 1830 [1809-1845] | +0.5% | 1817 [1809-1823] | -0.2% | 2877 [2856-2890] | +58.1% |
| synthetic 2048 | 2226 [2209-2249] | 2236 [2209-2247] | +0.4% | 2222 [2211-2236] | -0.2% | 2940 [2915-2945] | +32.1% |
| text, 2005 | 1937 [1925-2100] | 1946 [1942-2133] | +0.4% | 1944 [1934-2112] | +0.4% | 2543 [2524-2817] | +31.3% |
| text, 16323 | 1793 [1786-1800] | 1801 [1795-1821] | +0.4% | 1795 [1791-1807] | +0.1% | 2280 [2254-2298] | +27.1% |
| decode after text, 2005 | 124.9 [124.6-125.6] | 124.8 [123.3-125.2] | -0.1% | 125.3 [124.1-125.3] | +0.3% | 124.4 [123.9-125.3] | -0.4% |
| decode after text, 16323 | 116.0 [115.9-116.8] | 116.1 [116.0-116.5] | +0.1% | 116.2 [101.8-116.4] | +0.2% | 116.3 [115.6-116.5] | +0.2% |

The layout control is main with a branch that is never taken, so its column is the noise of the method.
Other runs went on the second card during the rounds and builds between cells, never during one; the monitor saw a median of 0.2% of the CPU in other processes during a cell.
In an earlier profile a 2048-row pass took 855 ms of device time against 1095; the routed Q4_K products are 124 ms of it, and 104 ms of float tile is left, the Q6_K downs.
The driver reports 155 VGPRs, 26112 bytes of shared memory and no scratch for the routed build, against 162, 26112 and none for the dense one.

### Q6_K tile on the R9700, measured 2026-12-13

The Q6_K products of Qwen4-35B-A3B Q4_K_M, dense (`matmul_tile_m6`) and routed (`matmul_tile_m6_routed`), on the cooperative-matrix tile against PR 1074's head 12e431c23, where they take the float tile, one R9700, Vulkan, AMD driver 26.11.2, f16, tok/s, medians of 4 rotated rounds; `bench --r 5` for the synthetic prompts, `generate` with 64 greedy tokens for the text.
The variant is one program on that head, by default and with `--numerics relaxed`, which alone runs the Q6_K tile; the timed build lacks only the usage text, docs and a shader comment of the branch.

| Cell, tokens | base, relaxed [range] | layout control, relaxed [range] | change | variant, relaxed [range] | change | base, default [range] | variant, default [range] | change |
|---|---|---|---|---|---|---|---|---|
| synthetic 64 | 923 [914-929] | 921 [917-936] | -0.2% | 1199 [1197-1202] | +30.0% | 530 [528-539] | 529 [525-534] | -0.2% |
| synthetic 512 | 2848 [2842-2862] | 2844 [2833-2898] | -0.1% | 3374 [3372-3381] | +18.5% | 1809 [1802-1835] | 1810 [1796-1825] | +0.0% |
| synthetic 2048 | 2913 [2903-2923] | 2908 [2899-2956] | -0.1% | 3190 [3183-3193] | +9.5% | 2214 [2203-2239] | 2212 [2196-2227] | -0.1% |
| text, 2005 | 2805 [2232-2843] | 2802 [2797-2860] | -0.1% | 3090 [3055-3093] | +10.2% | 2100 [1957-2124] | 2096 [1927-2119] | -0.2% |
| text, 16323 | 2285 [2256-2319] | 2281 [2267-2286] | -0.2% | 2467 [2463-2471] | +7.9% | 1800 [1787-1811] | 1791 [1785-1804] | -0.5% |
| decode after text, 2005 | 124.7 [124.5-125.6] | 124.8 [124.1-125.2] | +0.1% | 125.1 [124.1-125.4] | +0.3% | 124.6 [123.4-125.4] | 125.1 [124.8-125.9] | +0.4% |
| decode after text, 16323 | 115.4 [90.6-115.7] | 113.2 [101.3-116.2] | -2.0% | 111.8 [107.9-115.8] | -3.1% | 108.2 [100.3-116.2] | 109.9 [102.9-116.0] | +1.6% |

The layout control is the base with a branch that is never taken, so its column is the noise of the method.
Another job's llmx ran on the second card through every cell, using a median of 2.6% of the CPU in other processes per cell and at most 19.4%, more in rounds 2 and 3; every arm's decode after 16323 tokens has samples from 90 to 108 tok/s in those rounds, and a decode step runs no tile, so the decode medians are noise.
Greedy ids are the base's by default; under the flag they equal the base's at 16323 tokens and differ at 2005, as a change of rounding may.
The driver reports 121 VGPRs for `matmul_tile_m6` and 113 for the routed build, 23552 bytes of shared memory and no scratch; it writes no instruction text for them on Windows, so the hot loop was not read.

### Tile crossover on the R9700, measured 2026-11-29

Two sweeps forced each kernel (`tile_from_*` patched to SIZE_MAX and to 1, not committed) and swept llmx-shape-bench at the prompt extent on the R9700 under the AMD Vulkan driver, two interleaved repeats, on Qwen3-0.6B (every product under 4096 inputs, narrow), Qwen3-8B and Qwen3.6-27B (wide).
The figure is a pass's tile time over its row time, summed over qkv, attn_output, glu and ffn_down; below 1 the tile wins.

| Knob | Type, width | Ratio at rows | Value |
|---|---|---|---|
| tile_from_8bit | Q8_0 wide (8B, 27B) | 24: 1.26, 1.17; 32: 0.96, 0.88 | 32 |
| tile_from_8bit_narrow | Q8_0 narrow (0.6B); F16 shares it | 48: 1.27; 64: 1.00 (F16 0.82) | 64 |
| tile_from_other | Q4_K wide (8B, 27B) | 32: 1.23, 1.11; 40: 1.00, 0.90 | 40 |
| tile_from_other_narrow | Q4_K narrow (0.6B) | 64: 1.34; 96: 1.05; 112: 0.93 | 112 |
| tile_from_matrix | Q8_0 wide (8B) on the cooperative-matrix tile | 8: 1.02; 12: 0.68 | 8 |
| tile_from_matrix_narrow | Q8_0 narrow (0.6B) on the cooperative-matrix tile | 8: 1.13; 12: 0.75 | 12 |

The defaults the R9700 ran before (32, 64, 64, 64) left wide Q4_K prompts of 40 to 63 rows on the row kernel, about 15 percent slower at 48 rows, and put narrow Q4_K prompts of 64 to 111 rows on the tile, up to 34 percent slower.
The tile's time is nearly flat in rows up to 64 (8B Q4_K qkv 784 us at 8 rows, 801 at 64), so its fixed cost sets the crossovers; a tile bounded by the real extent is the lever left (untried).
Records: Windows PC `fit.txt` (extent 4096 + rows), `fit2.txt` and `sweep3.out` (extent = rows), bench binaries in `hashes.txt`.

## From specs to shapes (2026-11-23)

A memory-bound kernel's shape follows from a few device numbers, and most DeviceProfile knobs are a measured knee of one of the rules below.

### The numbers that decide a shape, on the MI50

| Number | MI50 value | State |
|---|---|---|
| Practical bandwidth by pattern | stream 889-937, product 755-855, routed 206-623 GB/s | measured (Device limits, above) |
| Memory latency under load | not measured; 1-2 us assumed below | missing: a pointer-chase probe at load |
| L2 | 4 MB, 64-byte line, 16 channels | spec, not probed |
| VGPR budget | 256 per lane a SIMD: waves = floor(256 / VGPRs), at most 10; 84 gives 3, 128 gives 2, 129 gives 1 | measured cliffs: 84 at 3 waves (keff43), 128 vs 129 (cuts20) |
| LDS | 64 KB a CU; 23552 to 19456 B a block gave a third block a CU (keff17) | measured |
| Wave size | 64 | spec |
| CUs | 60, four SIMDs each | spec |
| Per-launch device cost | 1.25-2.4 us; about 4 us a dependent dispatch in a real pass | measured |

### Little's law

Bytes in flight needed = bandwidth x latency: at 900 GB/s and 1-2 us that is about 0.9-1.8 MB over 60 CUs, or 15-30 KB a CU.
At three waves a SIMD (12 a CU) that is 1.3-2.5 KB a wave, 20-40 bytes a lane: the 27B held kernel issues 20 dword loads before its first wait (80 bytes a lane, D:514) and reaches 711-822 GB/s.
At one wave a SIMD (4 a CU, a kernel above 128 VGPRs) each wave must hold 4-8 KB, 64-128 bytes a lane, which a K-quant row loop does not issue.
A call also pays a ramp: the first bytes arrive a latency after launch and the last wave drains alone, so a call of a few MB loses several us of a 5-10 us transfer.

Why single-token MoE decode sits at 16-30% of HBM, from moebench1 (Qwen3.6-35B-A3B Q4_K_M, one MI50 ROCm, 2026-11-23):

| Kernel | Calls a token | Bytes a call | Time a call | At 889 GB/s | Gap |
|---|---|---|---|---|---|
| q4_k_routed16 | 61 | 7.7 MB | 37.5 us | 8.7 us | 4.3x |
| q4_k_rows16_1 | 162 | 4.0 MB | 20.4 us | 4.5 us | 4.5x |
| q6_k_rows16_1 | 41 | 15.4 MB | 51.0 us | 17.3 us | 2.9x |
| q6_k_routed16 | 20 | 6.9 MB | 41.0 us | 7.8 us | 5.3x |

On q4_k_rows16_1 the 3-6 us fixed cost would account for 19-38% of the 15.9 us gap to the streaming floor. The other three rows give 9-21%. The table alone cannot distinguish memory latency, occupancy and instruction costs.
Limited bytes in flight are one candidate: the K-quant row builds held 206-249 VGPRs in the last count (A:15144), one wave a SIMD.
They also spend VALU on decode: Q4_K rows run 5.9M VALU for 50 MB where Q8_0 runs 5.8M for 95 MB (keff1).
The largest call, the Q6_K lm head in rows16_1, gets closest (29%), as the rule predicts.
Inkling routed16 (Q8_0, 84-ish VGPR class) reaches 625 GB/s in its microbench at nin 2304 and 491 at nin 1152, but 33% of HBM in situ (inkgpu7, inkgpu13): there the per-call ramp and about 2454 dispatches a pass dominate, not the loop.

### Shape rules

1. Grid: launch at least k waves a CU, with k the occupancy the VGPR count allows times the SIMDs, so every CU holds its share of the bytes in flight; a call of fewer rows splits along k.
2. Loads ahead: each wave issues its bytes-in-flight share before its first wait, kept batched (an asm "+v" over all loaded registers, bypass23), and no more: extra depth costs VGPRs and drops an occupancy step.
3. Split along k when rows are few: a narrow call's lanes or workgroups take parts of the inner dimension and sum once.
4. Merge launches: below about 4 MB a call is ramp-bound, so join adjacent products, fuse small chains, and record ahead; a launch removed saves 1.3-4 us of device time.
5. Stage a tile within LDS per occupancy step: size the staged operand so blocks a CU stays at the step its VGPRs allow (64 KB / blocks), never one byte over.
6. Fewer bytes and fewer instructions a byte beat more loads: decode products are fill-bound near 700-850 GB/s, so aligned planes, word loads and integer dots win, wider loads and prefetch lose (Patterns that failed, below).

### DeviceProfile knobs against the rules

The knobs live in `src/backends/device_profile.hpp`; the table gives the rule that predicts each and how the measured knee compares.

| Knob | Default (MI50 HIP / RADV) | Rule | Prediction against measurement |
|---|---|---|---|
| q8_decode_cols | 8 (- / 32) | 5: reuse a weight until VGPRs cross a step | ROCm: 10 columns at 84 VGPR, 3 waves (keff43, keff50); agrees. RADV 32 is not predicted |
| q8_decode_two_rows_from | 2560 (- / 4096) | 1: two rows a wave once rows / 2 still fill 60 CUs x 4 SIMDs x 3-5 waves, about 1440-2400 rows | measured knee 1280-2560 on ROCm; agrees. RADV 4096 is higher, its build holding more VGPRs |
| q8_decode_four_steps_from | 256 blocks | 2: four steps ahead once a lane has enough blocks | measured on the MI50; agrees in kind, not derived |
| q8_decode_narrow_below | 1024 | 2: a narrow row has too few blocks a lane to load ahead | measured; agrees |
| q8_decode_one_row_below_16bit | 1024 (RVII 1280) | 1 | measured; agrees in kind |
| k45_row_lanes | 32 | 2 and 3: lanes a row = row bytes / bytes a lane needs in flight; a 2048-wide Q4_K row is 1152 B, 36 B a lane at 32 | not measured per device; predicts fewer lanes for narrow rows |
| row_four_waves_per_cu | 8 | 1: k = 8 waves a CU before four rows a cluster | agrees with 2-3 waves a SIMD |
| tile_split_per_cu, _narrow, float_tile_split_per_cu | 8, 4, 4 | 3 | measured; agrees |
| tile_tall_per_cu, _8bit, _narrow | 1 (6 / 4, 4, 8) | 1 and 5: a tall tile needs enough workgroups to hide loads | ROCm knee about 6 a CU (STATUS, ROCm tall tile); RADV 4-8; agrees |
| qtile_tall_from, _8bit | 0 (4096 / 768, 2560) | 5: a narrow row gives too few blocks for the taller tile | measured; not derived |
| tile_from_8bit, _other and narrow forms | 32/64 (- / 16-40) | arithmetic intensity: the tile wins once a weight byte feeds enough rows | measured crossover; moves with the driver |
| moe_tile_from*, qtile_narrow_per_expert* | 32-96, 16 | the same, per expert's rows | measured; not derived |
| prompt_rows_below | 2 (9 / -) | intensity, ROCm decode rows up to 8 columns | measured |
| attention_split_chunk, _max, _max_wide, attention_tile_part | 32, 64, 64, 1024 (R9700 AMD part 4096) | 3 along the history | measured; 1024 within 1% of 2048 and 4096 on the MI50; the R9700 part is PR 1551's, its own arm still to be timed |
| attention_group_from, sparse_split_ids, argmax_slice, select_wide_from | 2048, 256, 4096, 4096 | 1: keep workgroups a CU until the work is long enough | measured |
| topk_chunk | 0 (MI50 HIP 4096) | 1: a block a row leaves 52 of 60 CUs idle at 8 to 16 rows; chunks a block, then a merge over their picks | measured on one MI50, 248320 scores, 16 picks: 8 rows 2.0 -> 0.18 ms, 15 rows 1.9-4.7 -> 0.23-0.28 ms, chunks 2048-16384 within 0.1 ms, ids equal |
| dispatch_chunk | 64 | 4 and the host-overlap rule | not swept against per-launch cost |
| held_push_members | 0 (3 / -) | sums: push pays only when the hop overlaps enough product | push lost at two members; agrees |
| prefer_integer_dot, lookup_integer_dot | false | none: a compiler property | Mesa gains 15%, the AMD driver loses 2% |
| prefer_matrix | false (R9700 AMD true) | the matrix unit: cooperative-matrix f16 tiles for Q8_0 and Q4_K prompts | R9700 pp512 +94% (0.6B), +123% (8B) Q8_0; Qwen4-35B-A3B Q4_K_M pp512 +49% |
| attention_matrix | false (R9700 AMD true) | the matrix unit under `--numerics relaxed`: prompt attention over f16 K and V of 128-wide heads in split-f16 cooperative-matrix products (`shaders/attention_tile_mma.comp`, and under ROCm `llmx_attention_tile_mma` and for 256-wide heads `llmx_attention_tile256_mma`) | R9700 pp2048 attention 8B 137.8 to 58.8 ms, 0.6B 50.0 to 22.9 ms (one profiled run) |
| attention_tile_row_tests | true (AMD's and NVIDIA's own drivers false, on every device) | the paired prompt tile of `shaders/attention_tile.comp` tests a tile's last tokens once a row or once a run of 32 dimensions | MI50 RADV: a row 17.4% faster at 0 + 40 and 4.6% at 0 + 512; under AMD's Windows driver red by its frozen rule; RTX A4000 under NVIDIA's driver: a row 2.3 to 6.1% slower (Vulkan's paired prompt tile, below) |
| attention_tile_lanes, attention_tile_per_thread, attention_tile_packed_lds | false, 2, false (R9700 AMD true, 4, true) | exact 128-wide prompt tile in `shaders/attention_tile_lanes.comp` (subgroup probabilities, `vec4` Q and O, KV-head-outer order) in place of `attention_tile.comp`: 4 query rows a lane at 128 threads a workgroup and packed `uvec2` f16 shared staging (8 KiB, taken under exact forms alone, `packed_tile_staging`) for `v_fma_mix_f32` and 192 VGPRs (4 workgroups a CU), with the split tile's exact bits | R9700 exact pp512 d16384 0.6B 1754 to 3824 tok/s (2.18x), 8B 601 to 1291 tok/s (2.15x, tile 729.6 to 276.5 ms); MI50 RADV (2, false) 0.6B 1464 to 1568 tok/s (+7.1%), 8B 369 to 385 tok/s (+4.4%), 3 rotated rounds; all figures of PR 1551 at f1b822c4d, before its explicit fma forms were limited to exact-forms profiles; on one MI50 the lanes module without fma read 1336.7 against `attention_tile.comp`'s 1451.6 tok/s (0.6B pp512 d16384, -7.9%, one round), so the MI50 and Radeon VII keep `attention_tile.comp` |

### Numbers DeviceCaps lacks

DeviceCaps holds subgroup size, CU count, shared bytes a workgroup, the integer-dot flag and the matrix-product flag only.
A shape derived rather than swept would need these, each a probe:
- practical read bandwidth by pattern (stream, row dot, routed) and loaded memory latency;
- L2 size and line, VGPRs a SIMD with the waves each count allows, and LDS a CU;
- per-launch and per-dependency device cost, and host record cost a launch;
- cross-device hop latency and link bandwidth.
None of these is probed today; the MI50 values above come from separate microbenchmarks.

## Roofline recipe (2026-11-23)

1. Bytes a call: weight bytes read (routed: entries x expert tensor bytes) plus activations and outputs; count from the GGUF tensor sizes, as moebench1 did.
2. Floor a call: fixed cost + bytes / ceiling, with the MI50 held fit 3.3 us + bytes / 889 GB/s, or 1.3 us + bytes / 805 GB/s on RADV; use the ceiling of the access pattern, not the nominal 1024.
3. Compute check: integer ops / 53.6 TOPS (sdot4) on the MI50; a call whose ALU time exceeds its byte time is VALU-bound, and only fewer instructions help.
4. Take kernel times from a rocprofv3 or RGP trace at default clocks, with the per-dispatch tracing overhead (about 45 us under rocprofv3 kernel trace, fuse12) kept out of short kernels' sums.
5. Gap = measured / floor; sort by gap x time a token, and check the rule it breaks in From specs to shapes (above).
6. Pass level: the floor of every call plus one dispatch cost each (Device limits, above) gives the device time a pass can reach; host time beyond it is recording.

## Patterns that worked, to 2026-11-23

| Change | Mechanism | Gain | Kernel, device | Source |
|---|---|---|---|---|
| Block header decoded after the dots | a `precise` block term made AMD's Windows driver decode the header's scales and mins among the nibble dots, 64 to 68 registers and so four waves to three; decoding them after the dots, and subtracting the mins only in the lane that owns them, gives 64 again with the same sums. Arms: the same precise sums at 68 and at 64 registers, and explicit `fma()` with fewer instructions at 68, which is as slow | Qwen3-8B Q4_K_M, 96 reply tokens, two rounds, the kernel's device time: free term 877 to 878 ms, `precise` alone 945 to 948, `precise` with the later decode 878 to 880. `precise` alone had cost a reply 55.9 -> 53.6 tok/s, lower in 10 of 10 rounds | matmul_row_k4, one column, Radeon VII under Windows Vulkan, 2026-12-25 | VULKAN, Kernel notes |
| A lost block sum stored as NaN | the twin writers test the scaled sum's bits for infinity before the store, so every row build gives NaN there: no register or wave more, at most 0.6% more instructions | 72 RADV builds of 18 writers, vega20 and gfx1201, compiled code only | xquant.glsl, 2026-12-25 | VULKAN, Kernel notes |
| Halves staged in the prompt tiles | over an f16 cache `llmx_attention_tile_h` and `llmx_attention_tile256_h` stage K and V as halves in LDS, widen them in `v_fma_mix_f32` (512 a tile loop, no `v_cvt_f32_f16`) and hold the next tile as raw words in registers; 128 wide 82 VGPRs and no scratch, 256 wide 128 VGPRs and 108 B (132 B before) with the totals in registers, as timed here, and no scratch since they live in the output; fetching at the tile's start instead (81 VGPRs and 0 B, 128 and 64 B) ties at 128 wide and is 2 to 4% slower at 256 | ms f32 staging to halves, one MI50, 16384 tokens of history, same bits: 256 wide 2048 rows 12/2 heads 114.98 to 78.64, 6/1 64.27 to 42.80, 512 rows 6/1 16.48 to 11.52; 128 wide 2048 rows 8/2 32.60 to 22.45, 512 rows 32/8 31.49 to 21.58 | attention_tile_h, attention_tile256_h, one MI50 ROCm | STATUS.md, Prompt attention tiles stage halves on wave64 |
| 256-wide f16 prompt tile in gfx906 assembly | `llmx_attention_tile256_gfx906` (`rocm/sets/gfx906/attention_tile256_gfx906.s`) is `llmx_attention_tile256_h` written by hand for `gfx906:xnack-`: 127 VGPRs, no scratch, 17408 B of LDS in two buffers, 512 `v_fma_mix_f32`, waits counted per memory kind; same bits as the twin | 27B Q8_0 int8 pp2048 at depth 16384 +2.48% at tw2 and +2.38% at tw4, every other cell within 0.13%; kernel time 7.6 to 8.1% below the twin's at those cells, outside both pad ranges and the A/A band (before the part fetch reorder) | gfx906, MI50 | docs/STATUS.md, gfx906 assembly prompt tile |
| Tile row state in registers | `llmx_attention_tile` and `llmx_attention_tile256` had no launch bound, so gfx9 assumed 1024 threads, held a thread at 64 VGPRs and kept the rows' query, accumulator and total in scratch (36 and 408 B a lane); on wave64 every loop is unrolled (`LLMX_UNROLL`) and the tiles are held to three and two waves a SIMD (`LLMX_TILE_BOUNDS`): 128 wide 82 VGPRs and no scratch, 256 wide 128 VGPRs and 132 B, same bits; wave32 and CUDA keep main's code | ms main to branch, one MI50: 256 wide, 6/1 heads, 512 rows at depth 16384 38.46 to 16.47, 512 at depth 0 0.991 to 0.515, 16384 at depth 0 574.5 to 203.6; 128 wide, 512 at depth 16384 32/8 heads 34.71 to 31.19, 8/2 11.40 to 10.41, 512 at depth 0 32/8 0.667 to 0.594, 16384 at depth 0 8/2 125.4 to 115.3 | attention_tile, attention_tile256, one MI50 ROCm | STATUS.md, Prompt attention tiles in registers on gfx9 |
| Convolution head on the waves the sum leaves idle | in a one-row llmx_conv_ring_sum, waves 2-3 copy the ring slot, load the weights and form every tap but the current one while waves 0-1 push and take; the summed row stays in shared memory for the last tap's fma and the post step (SGPR spills 25 to 58, scratch 16 to 0 B a lane, LDS 18.6 to 23.7 KB) | per call int8 13.0 to 11.8 us, f16 a tie (12.2 to 12.3 us) | llmx_conv_ring_sum, two MI50 ROCm | inkp2/mb8, inkp2/rv |
| A kernel table in device memory | `attention_rel_sink` took its views and block table from the argument ring in host memory (`arg`), so a pooled row read a block index over PCIe a key; `pass_arg` puts it in device memory as the other attention ops have theirs | traced p50 at tw2 int8, 64 tokens: global layers 51.2 to 40.0 us, ring 36.5 to 33.9 us, ring p75 50.9 to 35.0; about 0.17 ms a token, ids equal | llmx_attention_rel_lanes_g3, MI50 ROCm, Inkling-2-Mini | inkcore17/c3 |
| Push and take in separate waves | a one-row sum of at most a wave of float4 units: wave 0 loads its units and pushes them while wave 1 takes the peers' into the sum, so the take no longer waits behind the push stores and their barrier | 13.92 to 12.0-12.3 us a call (f16 probe); decode int8 68.3 to 73.3 tok/s, f16 a tie | llmx_conv_ring_sum, two MI50 ROCm | inkp2/rf, inkp2/rG, inkp2/rH, a developer |
| Eight blocks for a cut part's sum into the residual at four members, the owner adding it | the lane's shares sum beside the other part's work was capped at 4 blocks, and at four members it overran its window; 8 blocks shorten it more than they slow the work beside (12 and 16 slow it again, two members and a sum in place keep 4), and the owner of a share adds the residual before sending, so the finish only waits | 27B Q8_0 int8 tw4 prompt 1200.3 to 1258.6 tok/s at pp512, 1242.5 to 1301.4 at pp2048; the owner add alone at cap 4 lost 0.8 and 1.8% | lane shares sum, four MI50s ROCm | measured before landing |
| Code prefetch into L2 | a 64-byte line a thread up to the end label; the weight stream had evicted the code | 35.84 to 28.64 us bench; 66.02 to 67.20 tok/s | llmx_delta_step, MI50 ROCm | 57ee77537, cuts22, cuts25 |
| Delta step: per-head loads with the prefetch, products on the upper waves, state stored last | dt_bias, a and the norm weight load with the code prefetch before the state; the alpha and beta products start on waves 2-3 while waves 0-1 issue the state loads; the state store moves after the gated norm; same bits | -2.47 to -2.82 us a step (-11.4 to -14.5%) for the kernel's own text in the harness, 8 of 8 cells outside the band; 27B Q8_0 int8 tg128 at four MI50s 78.95 to 79.75 tok/s (+1.01%) | llmx_delta_step, MI50 ROCm | products/delta-wave |
| Code prefetch into L2 for attention's merge tail | after the q loads, a 64-byte line a thread up to the end label; the layer's other kernels evict the lanes build's 12 KB between layers | traced p50 at tw2 int8 over the table fix: ring layers 35.0-36.3 to 32.3-32.8 us, p75 50 to 41.6, global 40.8-41.9 to 40.0-40.2; about 0.1 ms a token, ids equal | llmx_attention_rel_lanes_g3, MI50 ROCm, Inkling-2-Mini | inkcore18/x1 |
| Code prefetch into L2 to a stop function | at entry a 64-byte line a thread up to an empty function placed after the kernel, since the end label missed the mix; the decode step finds the ring convolution's and the mix's code cold | Inkling-2-Mini Q8_0 int8 tg128 96.61 to 102.75 tok/s at width 2, 92.38 to 97.49 at width 4 | llmx_conv_ring_mix4, llmx_conv_ring_sum, llmx_query_mix4, MI50 ROCm | products/conv-code-prefetch |
| Code prefetch into L2 for the Q4_K 8-bit tiles | at entry a 64-byte line a thread up to a stop function after the kernel, line blockIdx.x + gridDim.x * blockIdx.y + gridDim.x * gridDim.y * threadIdx.x of at most 1024; a prompt pass finds the tiles cold behind the other tile kernels and the weights streamed since their last call | Qwen3.8-Flash-Next Q4_K_M int8 tw2 on two MI50s, prefill against the same build without it: pp20 474.2 to 483.8 tok/s (+2.0%), pp64 903.8 to 919.1 (+1.7%), pp128 1316.6 to 1324.2 (+0.6%), pp512 2008.2 to 2029.7 (+1.1%), pp2048 2539.2 to 2541.9 (+0.1%); q4_k_tile8 traced 6.82 to 6.41 ms at pp64, 8.10 to 7.45 at pp128 | llmx_q4_k_tile8, llmx_q4_kt_tile8, llmx_q4_k_routed_tile8 (int16 and int16dot), MI50 ROCm | lt8fix1/lt8-readers |
| Code prefetch without `volatile` | the compiler takes a volatile inline `asm` for a write to memory, so a wave's shared loads behind the prefetch became vector loads with a `v_readfirstlane` each; seven kernels keep it, three for their scalar spills, two (`llmx_moe_step_up_q8_0_n`, `_walk4`) since they take 0.9 to 1.5% longer without it, and two (`llmx_moe_step_down_iq2_s_q6_k`, `_iq3_s_q6_k`) that nobody has timed without it | q4_k_routed_tile8 16.50 to 15.02 ms at pp256, 30 lane reads to 3; Qwen3.6-35B-A3B Q4_K_M int8 on one MI50, real prompts: 2k 2773.23 to 2817.23 tok/s (+1.56%), 16k 1974.48 to 1997.26 (+1.12%), replies level | every kernel with a code prefetch but those seven, MI50 ROCm | issue 4001 |
| Delta rule: k row carried in registers, lanes8 by DPP | the call is one block's serial token chain (1, 24 and 48 blocks time alike); the k row was read from LDS twice a token and each exchange was a bpermute's LDS round trip; same bits | 27B tw4 256-row call 364 to 204 us (microbench), tw2 414 to 278, tw1 512-row 1390 to 1021; no-load and no-exchange removal arms 27% and 20%; in model 32.4 to 22.7 ms a tw4 pp512 pass, but +0.3% tok/s at tw4 (+1.0% tw2, +1.4% tw1), as the kernels beside the other part's sum grow by about 6 ms (docs/STATUS.md) | llmx_gated_delta_rule, MI50 ROCm | gdr1 |
| Four-way dot for Q8_0 rows | dot4_i8 for a scalar byte loop | 60 v_bfe_i32 and 43 multiplies to 2 and 0; 0.227 ms a token | llmx_delta_step | 2362d1fe3 |
| Delta step: one row a view on four waves | for one-row views at 128-wide heads, the q and k conv and norm on waves 0-1, the alpha and beta products on waves 2-3, the gated norm on wave 0, two barriers, nontemporal state accesses on gfx906; same bits | harness at the 27B shards, 16 cells a width: tw4 -20.2 to -29.0% (cold one view 16.56 to 12.76 us), tw2 -23.3 to -27.7% (18.00 to 13.71 us); 27B Q8_0 int8 tg128 on MI50 tw4 79.68 to 80.80 tok/s (+1.4%), tw2 49.11 to 49.34 (+0.5%), ids equal | llmx_delta_step_row, MI50 ROCm | products/delta-step-row |
| Mix loads without branches | query_mix_held loads a column past the row from the row's last column (no sum or store takes it) instead of a per-lane masked load, gates the sums by a select, and reads each item from a wave-uniform base; the 45 masked loads had compiled to 63 branches and split the batch | llmx_query_mix4 at 2304: n4 6.14 to 4.94 us in a graph, 8.24 to 6.95 L2-evicted, n2 4.10 to 3.56; llmx_query_mix_norm n4 7.90 to 6.68; bits equal over 5 dims, n 1-4, 10 seeds | llmx_query_mix4, llmx_query_mix_norm, MI50 ROCm | ink100/qm r11 |
| Router rows in one batch | route_step's exact_row loads 144 bytes a lane a batch (`kRouteBatchBytes`), a 2304-wide F32 row in one batch of nine steps instead of 4 + 4 + 1, same chain order | 10.40 to 9.28 us warm, 11.68 to 10.56 L2-evicted, 12.00 to 10.40 I-cache cold, bits equal | llmx_route_step_f32, MI50 ROCm, Inkling-2-Mini router shape | inkdec6/lr5 |
| int8 routed down walk + combine | a wave an entry with its twin step held, eight rows a block, the combine in the launch | 45.6 (half8s1 + moe_combine) to 21.7 us, bits same; the reference engine's down standalone 21.9 | q8_0_walk_combine int8, MI50 ROCm | inkspd1aj mb1 |
| Glu walk rows interleaved over the waves | wave w walks rows w, w + 8, ... in place of 4w to 4w + 3, so a block's waves read adjacent rows at each step; the int8 build held at three waves a SIMD | Inkling-2-Mini tw2 glu on one MI50: 38.8-40.0 to 34.1-35.2 us a layer (582 to 661 GB/s), bits equal | q8_0_walk_glu, MI50 ROCm | inkp5/mb out.r2, inkp5/runs |
| int8 routed down walk, two rows in flight | a row's buffer takes the row two ahead right after its dots and before its `wave_sum`, in the same two buffers; the old order waited `vmcnt(0)` every row, one 612 B row in flight a wave | Inkling-2-Mini tw2 down on one MI50: launch 26.7-27.2 to 25.8-25.9 us, bits equal, 37 VGPRs | q8_0_walk_combine int8, MI50 ROCm | inkp8/mb out.r3, out.r4 |
| int8 routed gate/up walk + GLU | each lane holds up to three half-block steps of the entry's twin, gate then up rows, the GLU and its int8 twin in the launch | in-model 70.1/74.0 (moe_group + routed_half8_g2 + silu_mul_twin8) to 64.6/60.4 us a layer, launches -2 a layer, ids same; standalone 42.1 us loop | q8_0_walk_glu int8, MI50 ROCm | inkspd1aj p4, inkspd1al mb5 |
| Fused step on the base's products | the base's alpha and beta products, then llmx_delta_step reads them: three launches to one at f16 and other types | 70.9 to 63.2 us bench, 27B 1x4 one row; 27B tw4 f16 tg 48.57 to 48.70 tok/s, inside the noise | llmx_delta_step, MI50 ROCm | perf/delta-f16 |
| Split-plane Q8_0 | scales apart, codes aligned | token 7749 to 7466 us, 12/12 rounds, bits same | held decode, MI50 | keff33 |
| Planes on multi-column rows and tiles | aligned loads issued together | 0.94-0.98 of file layout; int8 prompt tile 0.90-0.97; c16_r4 with hoisted loads 0.85-0.90 | MI50 ROCm | keff34, keff36, keff41 |
| 10-column build at 84 VGPR, 3 waves | stay on the occupancy step | 0.53-0.85 vs 0.77-0.97 | Q8_0 decode | 607bdf679, keff43 |
| 9-10 columns to the 11-column build | the scheduler serialises a 1-2 column tail | 0.615 of c10, bits same | Q8_0 decode | keff50 |
| Zero-min tile for IQ and Q1/Q2 types | fewer float ops; LDS 23552 to 19456 B gives a third block a CU | +8.4 to +38.6% on 11 types, hashes equal | EB tile, MI50 | keff17, keff22 |
| x staged in LDS once a block | fewer global loads | -2.1 to -7.6%, bits same | held Q8_0 | keff24, keff25 |
| DPP row_ror for wave sums | fewer LDS round trips | -1.6%, only at occupancy 3 (+27 us at 4) | held Q8_0 | keff30 |
| Spill removal | 256 VGPR and 124 B scratch to 206 and 0 | Q6_K 250 to 513 GB/s at 1-4 entries; Q5_0 242 to 464 | routed stream, MI50 | A:15142 |
| Routed stream kernel | per-entry weight streaming | groups of 1-4 Q4_K 209 to 554 GB/s; real routing 154 to 212 | MI50 ROCm | A:14809 |
| Lossless byte-plane loads | one 8-byte weight load | nin 1152 47.9 to 41.4 us, flat at 2304 | Inkling routed16 | inkgpu11 |
| Norm in 256-thread parts | parts sized to the CU | 9.4 to 8.3 us a call, about 0.15 ms a token | rms_norm | c53e9eed, cuts32 |
| Fused MoE step | 3 launches from 13 | 2x2 tg64 47.4 to 52.6 tok/s; route_step 27.9 to 19.3 us | MI50 ROCm | STATUS, ROCm decode loop (2026-11-06); A:20323 |
| Attention split by heads over a tensor group | each member its q heads and their KV heads, output by columns, summed and joined | Inkling-2-Mini Q8_0 f16 tw2 pp512 767.9 to 829.2; on spd/prompt 1122.2 to 1266.2 tok/s | MI50 ROCm, two cards | inkspd4 f2, g |
| Grouped and joined launches | projections in one launch, adjacent runs joined | 253 to 145 launches; 8B int8 x4 78.1 to 211.0 tok/s | ROCm products | STATUS, ROCm products join adjacent runs (2026-11-02) |
| Loads up front in small dispatches | issue every load before any wait | 2048-wide norm 11.4 to 7.4 us; 30B-A3B 120.0 to 129.0 tok/s | Vulkan | VULKAN, Kernel notes |
| Word loads for byte loads | fewer memory instructions | Q8_0 rows 32 to 201 GB/s; K tile 8B 193 to 240 tok/s | Vulkan | VULKAN, Kernels |
| Hoisted sub-scales | out of the per-value decode | 8B Q4_K_M 96.5 to 191.9 tok/s | Vulkan | VULKAN, Kernels |
| One module per type family | a shared module cost Q8_0 40% in registers | | Vulkan | VULKAN, Kernels |
| Static VRAM argument block | no host-pool kernargs | 5.80 to 3.86-4.13 us eager | norm_rope_kv | bypass17 |
| Raw AQL queue, VRAM kernargs | host at its floor | 13.71-13.83 ms vs graph 13.85-14.66, eager 15.45-18.37 | 27B tw4 | bypass17, cuts2 |
| A3 gated-attention fold | norm_rope and kv_write into attention | 7.2 us a layer at len 1; 0.55 ms a token on 27B tw4 | MI50 | fuse7, fuse13 |
| Sums per window, self-staged pull shares | one submit a window; shares rounded to 256 B | all 33 cells beat RCCL; W4 2.6M floats 1625 vs 2305 us | MI50 ROCm | sums43 |
| Square K tile | 128x128 for Q4_K-Q6_K | 27B pp512 901 to 1024 tok/s; A6000 702 to 935 | CUDA 3090 | cuda99 |
| Per-row attention over the decode rows alone | a mixed round launched blocks for its tiled prompt rows that returned at once (about 163500 of 168320) | prompt-round decode attention 8348 to 1710 us (two hosts); c16 1197-1224 to 1266-1303 tok/s (+6.1%), Qwen3-0.6B BF16; MI50 mixed round 1074 to 639 us; bits same | attention_vec and its merge, CUDA 3090 and MI50 ROCm | cuda151, cuda150/PLAN.md section 8 |
| exact_cols reduce-scatter | one weight load feeds G columns | c16 step 4869 vs 10503 us | CUDA | cuda123 |
| Whole-block staging in the Q8_0 prompt tile | a thread stages one 34-byte block (two four-word loads and a word) and one twin block (two four-word loads): 6 loads a step for 16, loop 1045 to 929 instructions at 84 VGPRs | routed 8-bit gate-up 4213 to 3435-3453 us, down 2362-2373 to 1940-1952 (reference tile 3726-3728, 1934-1935); 16-bit half-block 6175-6196 to 6045-6081 | MI50 ROCm, `q8_0_tile` | INKSPD3ab, inkspd3aa/mb res_g |
| Waves a multiple of the SIMDs | the rel tile's three heads' rows packed over 16-lane slots, 4 waves a block (2 blocks a CU) where 6 waves on 4 SIMDs left two SIMDs paced by the other two at every barrier | 2048 rows, 6 heads over 2 kv heads: 1.893 to 1.281 ms, window 1024 1.529 to 0.999, same bits; 8 waves x 21 rows 1.334, 1 row a slot 1.865, 3 rows a slot (154 VGPRs) 2.134 | MI50 ROCm, `llmx_attention_rel_tile_g3` | INKSPD3af, inkspd3af/mb |
| A build per item count range | a kernel takes the registers of its widest template case: `query_mix` up to 4 items in its own build, 64 VGPRs against 186 | 1024 rows x 2304: 2 items 84.6 to 60.0 us, 4 items 155.4 to 84.2, same bits; a 5-item build stays at 132 VGPRs and gains 4-8% | MI50 ROCm, `llmx_query_mix4` | INKSPD3af, inkspd3af/qmb |
| A block a row over all its queries | an item of at most five held rows loads its row and its squares once and loops over its queries, one launch an item and one build a row count (`llmx_query_mix_rows1` to `5`); a call of fewer rows than compute units keeps the block a (row, query) builds | 2048 rows x 2304 on one MI50: 3 rows x 3 queries 350 to 191 us, 4 x 4 576 to 343, 4 and 5 rows x 4 and 3 queries 1763 to 899, same bits; one query on 5 rows 307 to 410 us, so those stay on the old builds; a build of 5 items at 132 VGPRs and a peeled first query (23 to 130 VGPRs) were slower; Inkling-2-Mini Q8_0 tw2 pp2048 int8 2362.5 to 2384.9 tok/s (+1.0%), f16 1751.9 to 1764.3 (+0.7%), medians of 16 slices over 4 interleaved rounds | MI50 ROCm, `llmx_query_mix_rows1` to `5` | INKSPD3al, inkspd3ah/j3 |
| Constant shape behind one entry switch | a grid-barrier kernel of runtime width (llmx_normed_gate_mix) switches once at entry to a body whose width, loop passes and loads are constants; the item is taken by value, since a reference into the call kept a 376-byte private copy (384 B/lane scratch) and put the barrier word in vector registers | one item 15.8 to 12.8 us, three 21.9 to 20.6 us in a graph, bits equal | MI50 ROCm | ink100/qm qn4 rn5 |
| Route build per decoder pair | a runtime F16/BF16 branch held 148 VGPR in the F32 build; one build a router and row-gate decoder pair keeps the F32 one at 65-68 | route r1/r4/r8 17/29/52 to 13/19.5/33 us (trace p50) | llmx_moe_step_route, MI50 ROCm | dspine28 p1, dspine29 kcf-16 |
| Entry-fastest step grids | rows of h the grid's fast dimension, so an expert several rows pick is read from DRAM once | down_q8_0 r8 143 to 130 us; Q8_0 gate step r8 414 to 354 us | llmx_moe_step_up/down, Qwen3.6-35B-A3B shapes | dspine28 m8 |
| Ids, weights and y0 staged with the twin | the down's combine waited on 2k serial global loads and each task on one; the limit was the vmcnt chain of dependent L2 reads, removed by the staging | step medians r1/r4/r8, main to staged: Q5_1 down 62.8/170.2/274.9 to 62.2/147.9/258.1 us, Q8_0 69.3/169.6/311.2 to 65.4/152.7/250.3 us | llmx_moe_step_down, Qwen3.6-35B-A3B shapes | dspine29 m10 |
| lane_row: twin before the weights' decode, shift trip count, fold by selects | the twin's LDS reads and sum run under the weight load's wait; the runtime stride's division and branchy fold were the instruction excess against main | down_q5_1 r1 25.1 (w12) to 20.8 us (trace p50); step Q5_1 r1/r4/r8 62.8/151.4/274.4 (main) to 60.1/143.2/241.4 us | lane_row, MI50 ROCm | dspine29 m11 |
| exact_cols wave32 geometry, q/k/v and gate/up one launch | R4G2 over 8 waves past 8 rows, R2G2 over 4 below; fewer launches | 0.6B 28-layer round at 16 rows 4.79 to 3.10 ms, 8 rows 2.86 to 2.21, 0 bits differ (harness) | CUDA 3090 | cuda143, cuda145 |
| exact_cols many-row build without spills | last whole step widens at load, the others hoist raw bits | 112 B stack and 160 B spills to 0 at 128 registers, sm_86 ptxas | CUDA | cuda145 |
| exact_cols F32 column builds without spills | no raw hoist on wave32; many-row build one block an SM | few 8 B spill to 0 at 96 registers, many 32 B to 0 at 166; at 128 registers every F32 form spills 68-320 B, sm_86 ptxas | CUDA | cuda148 |
| exact_cols 16-bit many-row build without spills on sm_70 and sm_120 | one block an SM there, two elsewhere (`LLMX_COLS16_BLOCKS`) | 16 B (sm_70) and 20 B (sm_120) spills at 128 registers to 0; no card of those targets timed | CUDA | cuda149 |
| Ring conv prompt rows in parts | the staged build walks each 16-channel strip's rows one dependent load and store at a time (more staged blocks, any part size: 108-111 us, null); llmx_conv_ring_parts gives a thread a channel over 8 rows on grid.z, its halo from the input and all its loads before its first store, from 128 rows where no item writes its own input | 1024 x 2304 added at a stride 109.9 to 57.8 us, bits equal; Inkling-2-Mini Q8_0 int8 pp2048 tw4 3257.5-3260.0 to 3312.0-3316.5 tok/s (+1.7%), tw2 2401.8-2404.1 to 2427.8-2428.1 in its clean rounds; post convs 24.2 to 12.8 ms a pass | llmx_conv_ring_parts, MI50 ROCm | inkpp5/e mb3, runs/time.out |
| Striped sum with the next entry norm | each member sums and norms only its stripe of the residual, the norm output twin is gathered whole, so a prompt pass moves fewer bytes than a whole sum before a norm | ratio to sum then norm at rows 32-512: W2 0.86-0.89 (f16), 0.74-0.78 (int8); W4 0.80-0.84 (f16), 0.71-0.73 (int8); loses at 8 rows and fewer (W4 rows 8 1.10-1.20, rows 1 1.9-2.2) | MI50 ROCm, 27B width 5120 | sums98/s1 |
| Q5_1 packed decode dots on the CPU | Q5_1 generated rows took the dequantized products; `q8_dots.hpp` now meets them as 16-bit codes 0 to 31 (the fifth bit spread from `qh` by a byte shuffle and compare) against block-int16 activations, Q4_1's dot with one more bit | Qwen3.8-Flash-Next-shaped expert step (Q4_K, Q5_1, Q8_0), 4 threads, 8 ABBA pairs, medians: 3.10 to 2.06 ms (13.3 to 20.0 GB/s), shared expert off 2.88 to 1.79 ms; an all-Q8_0 control of more bytes took 2.32 ms | `q8::dot`, `KQ4`, CPU | microbenchmark on a CPU build machine, 2026-11-29 |
| Whole-line routed tile stores | a routed tile thread wrote its four adjacent outputs of a row as four 4-byte stores at a 16-byte stride, each a quarter of four 64-byte lines, so L2 saw four write requests a line; one 16-byte store a row (`quad_store`, one per row the thread holds) writes whole lines, with the scalar stores kept for calls of several parts, adding calls and unaligned outputs | harness, Qwen4-35B-A3B Q8_0 shapes, one MI50 at P 2048: down 610.2 to 446.8 us a call, gate and up 831.8 to 802.4 us, -15.4 ms a pass; model, two MI50s at tensor width 2, int8: prompt 2888.7 to 2943.7 tok/s at 2048 tokens (709-710 to 694-697 ms), +1.2 to +1.9% from 269 to 2048 tokens | llmx_q8_0_routed_tile8/16, mid16 (the K-quant tiles had it), MI50 ROCm | pfroute8, pfroute10 |
| Whole-line dense tile stores on gfx906 | the dense prompt tiles wrote a thread's four adjacent outputs of a row as four 4-byte stores too; through `quad_store` they write one 16-byte store a row, adding calls and split parts' partials included, with the scalar stores kept for unaligned outputs | model, Qwen4-35B-A3B Q8_0, two MI50s at tensor width 2, int8, on main 84a262c69 without the routed stores: prompt 2171.76 to 2324.61 tok/s at 512 tokens (+7.0%); over the routed stores, 2 rounds: 2220.8 to 2332.9 tok/s at 512 tokens (+5.0%), 2941.0 to 3078.0 at 2048 (+4.7%), +4.3 to +5.3% from 269 to 2048 tokens; Q4_K_M, whose prompt pass runs `llmx_q4_k_tile8`, unchanged | llmx_q8_0_tile8/16, llmx_q4_k_tile16, MI50 ROCm | q8-grouped-prompt-stores |
| Next step's loads after the sums in attention's lanes loop | removal arms named the loads as the limiting unit of `rel_lanes`' key loop: without the key and value loads a call took 47% less at 17000 keys and 57% at 32000, without `expf` 0 to 11%, without the lane shuffles -6 to +12%. A step waited on three rounds of loads that depend on each other (the block entry, then the rows, with the lane sum's LDS trip between); now the block entry is read a step ahead, the next step's key, value and table loads go out after the current step's sums, and the 16-lane sum is four DPP adds in `shuffle_xor`'s order. Same sums in the same order, 0 of 1536 floats differ at every count; 337 instructions a step against 305, 108 VGPRs against 101, no scratch | us a call on one MI50, main to this, 3 heads a kv head: 1024 keys 39.4 to 37.7, 8200 143.9 to 112.5 (-21.8%), 16384 183.5 to 146.3 (-20.3%), 32000 317.3 to 223.4 (-29.6%); the `_wide` build -6.2, -15.8, -19.8 and -19.8%. 4 heads a kv head: -7 to -38% where a row has 9 to 15 parts (8200 keys 178.3 to 116.7, 17000 326.5 to 201.7), and where it has 16 the build's 132 VGPRs leave a SIMD one wave: 1024 keys +13.7%, 2048 +7.8%, 4096 +4.0%, 16384 -1.5%, 32000 -6.1%; its `_wide` build +4.6% at 300 keys, +3.0% at 513, -0.9 to -20.1% from 1024. Inkling-2-Mini Q8_0 int8 tw2 tg128 at depth 16384: 80.92 to 86.02 tok/s (+6.3%), ids equal | llmx_attention_rel_lanes_g3, _g4 and their _wide builds, MI50 ROCm | perf/inkling-lanes-load-ahead |

### Q8_0 grouped experts and wide rows on MI50 (2026-12-14)

The first version replayed five fixed request schedules with 40 active
sequences on Qwen4-35B-A3B Q8_0. Two MI50s split tensors in half with
f16 activations, host lookup, 16 input tokens and 64 output tokens per
request. The mean of two runs per build rose from 281.86 to 324.03
generated tokens per second. The order was baseline, trial, trial,
baseline. All greedy tokens and graph counts matched. CPU and IO
pressure exceeded 10 percent on 107 and 169 of 173 samples.

That trial replaced the two-row kernel, even under `--kernels generic`.
The replay did not exercise the server. The HTTP table above uses the
kernel plan and its separate generic kernel. The device tests checked
both sides of the four-row threshold.

The separate four-row kernel cuts the 16 columns into two groups of
eight. With ROCm 7.2.1 the gfx906 dot build went from 73 scalar spills
to zero and from 95 to 120 vector registers. The gfx906 plain build
went from 68 spills to zero and from 111 to 126 registers. The gfx942
plain build went from 59 spills to zero but from 173 to 233 registers.
None used private scratch. More registers can reduce occupancy. These
are compiler results, with no speed claim for gfx942. All 2,467 existing
kernel entry points across the three builds kept their instructions
after accounting for relocated table references.

## R9700 tuning results (2026-11-28)

Qwen3-0.6B Q8_0, Vulkan, llmx main 6adeee63d against llama.cpp b12818 (`-dev Vulkan0`; the box also has an integrated GPU), three interleaved rounds, tok/s: pp512 10297-10355 vs 31422-31607 (0.33), pp2048 5991-6027 vs 25726-26136 (0.23), tg128 567-570 vs 555-561 (1.02).
Profile at pp512: float tile 70.8%, attention_tile 23.9%; at pp2048: attention_tile 52.9% (114 VGPR, 208 B scratch, about 2.7 TFLOPS), float tile 43.8%.
Profile numbers swept on one binary, 0.6B, one round each (null results): `prefer_integer_dot` pp512 -20% (8333), tg +1.7% (583); the MI50 RADV tall-tile numbers pp512 -5%; `q8_decode_one_row_below_16bit` at 0 or every width and `row_decode_cols` 16 with the tree within 0.5%; `attention_tile_part` 2048 pp2048 +5.4% (6134 to 6463), 512 +1.6%, 256 0, 128 -2.3%, 64 -4.1% (bits not checked).
Wave32 against wave64 for the cooperative-matrix product (required subgroup size, the same tiles over 8 or 4 subgroups), 1024x4096, 3072x1024 and 4096x12288 at 512 rows: within -9 to +7% a cell with no consistent winner (48.4/45.9, 33.8/33.2, 51.5/52.4 TFLOPS at each shape's best tile), so the device's default wave64 stands and no subgroup-size control is needed (null).
So the prompt gap is the missing cooperative-matrix tile, not a number: the microbench above reads the Q8_0 products at 3.5-4.6x the float tile.

The cooperative-matrix tile (`shaders/matmul_tile_m.comp`, two blocks a barrier), Qwen3 Q8_0, three interleaved rounds of llmx main 6adeee63d, the candidate on it and llama.cpp b12818, tok/s:

| Model | Cell | main | candidate | llama.cpp | candidate / main | candidate / llama.cpp |
|---|---|---|---|---|---|---|
| 0.6B | pp512 | 10060-10252 | 19547-19853 | 27333-31234 | 1.94 | 0.67 |
| 0.6B | pp2048 | 5965-6071 | 8361-8490 | 22971-25434 | 1.40 | 0.35 |
| 0.6B | tg128 | 559-569 | 545-569 | 543-556 | 1.00 | 1.02 |
| 8B | pp512 | 940-955 | 2107-2124 | 3728-3740 | 2.23 | 0.57 |
| 8B | pp2048 | 804-818 | 1539-1550 | 3458-3464 | 1.90 | 0.45 |
| 8B | tg128 | 72.0-72.2 | 72.0-72.3 | 71.2-71.3 | 1.00 | 1.01 |

Profile of the candidate: 8B pp512 the tile 82% (195.5 ms, about 37 TFLOPS), attention_tile 12%; 8B pp2048 the tile 60%, attention_tile 36%; 0.6B pp2048 attention_tile 76%.
One block a barrier instead of two, two rounds each: 8B pp512 2353 vs 2138 (+10%), pp2048 1677 vs 1566 (+7%), 0.6B within 2%, so the tile stages one block a barrier.
No contention monitor runs on the box (its runner starts only programs in its bin), so the rounds are interleaved but the load beside them is unknown.
128 columns a workgroup instead of 64 (three interleaved rounds against the committed one-block tile, both MSVC Release from build-m): 8B pp512 2277-2314 to 2375-2403 (+4%), pp2048 1612-1641 to 1659-1681 (+2.6%); 0.6B pp2048 7915-8185 to 8097-8233, pp512 6783-19426 to 8468-18811 (rounds disturbed on the box in both arms); decode unchanged.
Removal arms on that build, 8B pp512, two rounds (wrong output, diagnostics only): staging only the first block 4144-4146, computing only the first block 3009-3015, against 2394-2396; the staging of codes and X into shared memory costs about twice the matrix products, so the next levers are staging (an f16 copy of X loaded straight into matrices, codes loaded without shared memory), not the products.
Staging arms on the 128-column tile (each three interleaved rounds, MSVC Release from build-m, every arm exact on `check_matrix_tile`, tok/s; the packed-codes row is a separate run of three rounds beside the tile at 2425-2458, 1700-1725, 18792-18811 and 8225-8242):

| Arm | 8B pp512 | 8B pp2048 | 0.6B pp512 | 0.6B pp2048 |
|---|---|---|---|---|
| 128-column tile | 2426-2463 | 1704-1729 | 18780-18802 | 8208-8234 |
| codes two f16 a 32-bit shared word | 2448-2472 | 1712-1726 | 18939-19047 | 8264-8283 |
| f16 copy of X, B loaded from it, every width (with packed codes) | 2661-2696 | 1814-1837 | 17493-17536 | 7947-7960 |
| the copy from 2048 inputs | 2651-2682 | 1813-1828 | 18381-18440 | 8155-8162 |
| the copy from 4096 inputs (taken) | 2651-2669 | 1813-1819 | 19077-19177 | 8300-8312 |

The packed stores alone are within the layout band (+1%); the f16 copy gives 8B +9% at pp512 and +6.5% at pp2048, but at 0.6B's 1024-wide inputs its extra pass and global B loads cost 7%, so it starts at 4096 inputs (`kMatrixHalfFrom`), where 0.6B keeps its rate and 8B its gain.
Perplexity over the box's 12000-byte corpus at 512 context is the 128-column tile's to every printed digit (8B NLL 3.865014503, 0.6B 4.447493312).
A float32 B matrix loaded from X and converted in registers was not run: no f32 B entry is in the device's cooperative-matrix list.

Weight staging and product order on the taken tile (three interleaved rounds each, MSVC Release from build-m, driver 26.6.4, every arm exact on `check_matrix_tile` with 107808 outputs, tok/s):

| Arm | 8B pp512 | 8B pp2048 | 0.6B pp512 | 0.6B pp2048 |
|---|---|---|---|---|
| 57bc633ab's tile | 2671-2733 | 1814-1859 | 18886-19054 | 8230-8281 |
| next block's codes and scale fetched into registers before the products | 2723-2774 | 1830-1874 | 19233-19427 | 8303-8360 |
| that, the first products of every output issued before the second (no dependent pair back to back) | 2716-2753 | 1844-1861 | 19389-19728 | 8333-8374 |
| that, codes decoded as `0x6400 \| (c ^ 0x80)` minus 1152 in f16, exact (taken) | 2746-2782 | 1859-1876 | 19503-19601 | 8378-8404 |
| taken, copy of X padded to whole column tiles at every width, no X staging, codes double-buffered with one barrier a block | 2710-2756 | 1853-1859 | 17597-17624 | 7983-7989 |

The taken arm gives 8B +2.8% at pp512 and +1.5% at pp2048 and 0.6B +2.8% and +1.6%; 8B is still at 0.74x llama.cpp's pp512 (3736-3744) and 0.54x its pp2048.
The double-buffered arm, beside the taken one in its own three rounds, is flat at 8B and loses 10% at 0.6B: neither the barriers nor the shared memory a staged X holds limit the tile, and the copy still costs at 1024 inputs.
The box's driver changed from 26.6.4 to 26.11.2 on 2026-11-28, and from then every build that creates the tile ended in an access violation inside `vkCreateComputePipelines`, which a stand-alone pipeline probe traced to a block's first product taking a constant zero as its accumulator (docs/VULKAN.md, Kernel notes); the tile now starts that product from a zero the compiler cannot fold, and `check_matrix_tile` is exact again at 107808 outputs.

Under driver 26.11.2 (three interleaved rounds, the tile with that zero against main's Vulkan build and llama.cpp b12818 Vulkan, tok/s):

| Arm | 8B pp512 | 8B pp2048 | 8B tg128 | 0.6B pp512 | 0.6B pp2048 | 0.6B tg128 |
|---|---|---|---|---|---|---|
| llmx main | 1045-1074 | 972-998 | 72 | 12188-12350 | 9256-9344 | 567-573 |
| llmx tile | 3927-3993 | 3115-3156 | 72 | 28050-28148 | 16294-16443 | 537-575 |
| llama.cpp | 3757-3777 | 3595-3638 | 71 | 33098-33249 | 30207-30520 | 563-566 |

The new driver alone takes the tile from 2746-2782 to 3927-3993 at 8B pp512, now 1.05x llama.cpp; 8B pp2048 is 0.87x, 0.6B pp512 0.85x and 0.6B pp2048 0.54x, where the attention tile at depth dominates.
The copy of X laid out in 16x16 fragments, so each direct B load reads 512 contiguous bytes instead of 16 columns `nin` apart, is exact and flat against that tile in its own three rounds (8B pp512 3926-3974 against 3962-4019, 0.6B pp512 28157-28386 against 28031-28272), so it is not taken.

ROCm against Vulkan on the R9700 under driver 26.11.2 (three interleaved rounds, main's ROCm build at `rocm:1` against main's Vulkan build and llama.cpp b12818 Vulkan, tok/s):

| Arm | 8B pp512 | 8B pp2048 | 8B tg128 | 0.6B pp512 | 0.6B pp2048 | 0.6B tg128 |
|---|---|---|---|---|---|---|
| llmx main, ROCm | 861-881 | 798-815 | 68 | 10444-10722 | 7751-7894 | 485-494 |
| llmx main, Vulkan | 1048-1059 | 978-984 | 72 | 12192-12255 | 9276-9304 | 537-575 |
| llama.cpp, Vulkan | 3763-3776 | 3609-3618 | 71 | 33107-33751 | 30449-30794 | 562-572 |

Neither backend's main has a matrix-unit kernel on gfx1201 (the ROCm kernels in `src/backends/gpu/kernels` have integer and F32 tiles only), and ROCm main trails Vulkan main by 15-20% in every cell; llama.cpp b12818's Windows ROCm 10.0 release lists no ROCm device on the box, with or without its bundled `amdhip64_7.dll`, so there is no ROCm reference here.
The Vulkan matrix tile already reaches 2746-2782 at 8B pp512 under 26.6.4, so prefill tuning stays on Vulkan; a ROCm WMMA tile would gain the 64 KiB shared memory and the HIP-only bf16, fp8 and int4 matrices, which this tile's exact f16 contract does not need.

The attention tile at depth under 26.11.2 (MSVC Release from build-m, `attention_tile_kv16`, a dev-only hook timing 512 query rows of f16 K/V at the 0.6B and 8B head shapes, us a call, second of two runs, hashes over every output bit):

| Arm | 0.6B hist 0 | 0.6B hist 1536 | 8B hist 0 | 8B hist 1536 | Bits |
|---|---|---|---|---|---|
| e98517456's tile | 192 | 1055 | 334 | 2018 | base |
| no K/V buffer reads (constant staging) | 178 | 949 | 344 | 1833 | diagnostic |
| no value products | 103 | 438 | 130 | 803 | diagnostic |
| exp replaced by its argument | 270 | 1027 | 325 | 1959 | diagnostic |
| no score products | 126 | 657 | 227 | 1293 | diagnostic |
| phase one in token order 0, 4, 2, 6, 1, 5, 3, 7 with each butterfly step as its inputs exist | 193 | 1039 | 327 | 1999 | equal |
| that, four rows a lane in 128-row workgroups | 497 | 2671 | 806 | 5376 | changed, 752 B scratch |
| that, K and V kept in shared memory as the cache's f16 halves, widened at use (taken) | 136 | 748 | 240 | 1479 | equal |

Removing the value or score products also removes the shared-memory reads that feed them, so the arms point at the shared-memory path rather than the arithmetic, and halving those reads is what pays: in the model the tile goes from 69.0 to 50.1 ms at 0.6B pp2048 and from 190 to 138 ms at 8B pp2048, still at 256 VGPRs (scratch 496 to 464 B, shared memory 20480 to 12288 B).
Three interleaved rounds of the taken arm against the tile before it (both MSVC Release from build-m, `llmx 0.2.1+ge98517456782.dirty`, numerics 92441d204bcfa330 before and 0eb5886bae8f0f28 after) and llama.cpp b12818 Vulkan, tok/s:

| Model | Cell | before | f16 halves in shared memory | llama.cpp | after / before | after / llama.cpp |
|---|---|---|---|---|---|---|
| 0.6B | pp512 | 28303-28441 | 30239-30524 | 31998-33504 | 1.07 | 0.92 |
| 0.6B | pp2048 | 16373-16574 | 19467-19576 | 30259-30626 | 1.18 | 0.64 |
| 0.6B | tg128 | 565-573 | 552-575 | 557-564 | 1.00 | 1.02 |
| 8B | pp512 | 3959-4042 | 4025-4103 | 3760-3801 | 1.02 | 1.07 |
| 8B | pp2048 | 3126-3201 | 3392-3441 | 3600-3643 | 1.08 | 0.94 |
| 8B | tg128 | 72 | 72 | 71 | 1.00 | 1.01 |

The halves tile did not land: it changed the Radeon VII's bits and failed backend-vulkan's paired-rows check there, and on the R9700 the split-f16 matrix build below takes the default prompt attention, so attention_tile is main's on every device.

Every constant loop unrolled changes the bits and raises scratch to 528-592 B, 1-3% slower, so it is not taken; four rows a lane spills and is slower still.

A cooperative-matrix attention probe (local microbench, not in the tree: 64 query rows a workgroup, 16 a subgroup, K and V loaded as B matrices straight from an f16 buffer, the online softmax through shared memory, 512 rows, error against a double reference on f32 Q and the f16 K/V; a sequential F32 implementation's error is the class reference):

| Form | 0.6B hist 0 | 8B hist 1536 | Max error | F32 sequential |
|---|---|---|---|---|
| Q and P rounded to f16 | 44 us | 257 us | 1.6e-4 to 2.4e-4 | 7.2e-7 to 8.6e-7 |
| Q and P each two f16 parts, Q rows scaled by a power of two and P by 2^14, low parts in accumulators of their own | 61 us | 392 us | 8.8e-7 to 1.5e-6 | 6e-7 to 8.6e-7 |

The two-part form keeps 22 bits of every operand with F32 sums, near the F32 class and 70x inside the device tests' 1e-4 attention bound, at 5x the scalar tile's speed at 8B depth; the plain f16 form is the rounding of docs/PRECISION.md section 10, outside that bound, so it can only be an opt-in under an approved rule. Without the row scale the low parts underflow and a third Q part changes no bit. B matrices loaded from an unpadded 256-byte-stride shared tile were slower than from the buffer (520 against 380 us at 8B), so staging K/V for the four subgroups needs a padded stride.

One rule for the R9700's contraction: `kernel_module` marks every float arithmetic result of every module `NoContraction` under `DeviceProfile::exact_forms`, in place of 76 `precise` twins of single kernels; routing needs no twin, since `moe_route.glsl` reads NaN and infinity from the scores' bits on every device. Two interleaved rounds on the R9700, `bench --p 512|2048 --n 128 --r 3`, Qwen3 Q8_0, f16, twins (de27c68d2) against the rule (4936b24c5), tok/s:

| Model | Cell | twins | one rule | rule / twins |
|---|---|---|---|---|
| 0.6B | pp512 | 33075-33583 | 32962-33552 | 0.997-0.999 |
| 0.6B | pp2048 | 28289-28749 | 28224-28706 | 0.998 |
| 0.6B | tg128 | 570-576 | 567-576 | 0.99-1.00 |
| 8B | pp512 | 4211-4261 | 4193-4227 | 0.992-0.996 |
| 8B | pp2048 | 4000-4044 | 3991-4016 | 0.993-0.998 |
| 8B | tg128 | 72.1-72.2 | 72.1-72.2 | 1.00 |

Every cell is within 1%, inside the layout band, and `llmx.exe` shrinks from 24.9 to 20.8 MB with 66 fewer modules to compile. A second full SPIR-V set built under a define of its own would carry the same decorations at twice the build, so it was not built.

The int8 cooperative-matrix GEMM probe (local microbench: Q8_0 codes times 8-bit activations, 128x128 a workgroup, four wave64 subgroups of 4x4 accumulators, codes straight from tile-packed buffers, each block of 32's s32 dot times both scales added in F32) is bound by its scale epilogue, not by registers or load latency. TOPS on the R9700 at the 8B shapes nin x nout / batch, with VGPRs from the pipeline statistics and no scratch in any arm:

| Arm | 4096x4096/512 | 4096x12288/512 | 12288x4096/512 | 4096x4096/2048 | 4096x12288/2048 | 12288x4096/2048 | VGPRs |
|---|---|---|---|---|---|---|---|
| exact scale | 103.7 | 104.9 | 94.7 | 110.5 | 115.0 | 111.7 | 132 |
| no scale, next block prefetched | 208.7 | 205.0 | 213.1 | 224.4 | 217.1 | 218.6 | 97 |
| scale, codes prefetched | 93.0 | 99.9 | 90.0 | 105.4 | 110.1 | 106.1 | 142 |
| scale, row scales loaded per tile row | 75.6 | 89.4 | 86.6 | 86.8 | 97.3 | 78.3 | 136 |
| scale, epilogue one tile row late | 96.0 | 97.6 | 89.3 | 101.5 | 106.3 | 100.2 | 156 |
| scale, ping-pong by two blocks | 101.6 | 102.4 | 96.2 | 107.3 | 110.5 | 109.2 | 147 |
| scale, codes prefetched, 128x64 | 97.7 | 90.6 | 89.4 | 98.9 | 97.5 | 97.8 | 90 |

Hiding load latency or cutting registers to 90 does not move the scaled arms, and contracting the epilogue made no difference, so the four f32 operations per accumulator element per block issue beside the 32 matrix products of a block rather than under them.

The Q4_K cooperative-matrix tile (`shaders/matmul_tile_m4.comp`, 2026-12-10, AMD driver 26.11.2, one R9700, `--dtype f16 --lookup-storage file --kv-tokens 20480`, rounds 2 and 3 of three, llmx main 0ef64fcea against the same tree with the tile, Qwen4-35B-A3B Q4_K_M, tok/s; llama.cpp b13145 Vulkan read on random tokens, so it is a separate result):

| Cell | main | Q4_K tile | llama.cpp |
|---|---|---|---|
| generate, real 2005-token prompt, prefill | 993-1019 | 1366-1396 (+37%) | - |
| generate, real 16323-token prompt, prefill | 984 | 1330 (+35%) | - |
| `bench` pp512 | 1215 | 1808 (+49%) | 2726 |
| `bench` tg128 | 137.5 | 137.7 | 131.5 (tg256) |
| two R9700s, layer split, real 2k / 16k prefill | 1046-1217 / 1802-1815 | 1697-1716 / 2416-2430 | - |

Decode reads no tile and stays level. `bench --profile` at pp512 puts the tile at 36 ms (12%) of 292 ms of device time, and the float tall tile at 188 ms (64%): that is the file's Q6_K matrices (every layer's routed expert down projection, the shared expert's down and the output head), which keep the float tile because a Q6_K form of this tile costs 0.0388 logit and 0.00742 NLL in calibration, outside the F16 budget (docs/PRECISION.md, Q4_K superblocks of the Vulkan matrix tile).
The tile stages a quarter superblock (64 codes times their sub-block scale as exact f16 integers) a barrier, loads B straight from the f16 copy of X, and fetches the next superblock's words a superblock ahead.

### The default matrix tiles against the float tile on the R9700 (2026-12-25)

Qwen4-35B-A3B, `generate` with 128 greedy reply tokens on two real prompts, `--dtype f16 --lookup-storage file --kv-tokens 20480`, Vulkan, Windows, AMD driver 26.12.1, Q4_K_M on one R9700 and Q8_0 on two as a layer split.
Both arms are one build of main e0b9b4593 with probes, and the float arm clears the profile's `prefer_matrix`; tok/s, medians of 3 rounds with the order of the arms turned in the second:

| File | Prompt tokens | Prompt, float tile | Prompt, tile (default) | Reply, float tile | Reply, tile |
|---|---|---|---|---|---|
| Q4_K_M | 2005 | 1470 (1171-1479) | 1699 (1527-1970), +16% | 124.0 | 123.1 |
| Q4_K_M | 16323 | 1380 (1376-1391) | 1800 (1782-1803), +30% | 118.0 | 118.4 (98.1-119.6) |
| Q8_0 | 2005 | 1394 (1388-1409) | 1800 (1792-1807), +29% | 95.4 | 95.7 |
| Q8_0 | 16323 | 2239 (2227-2241) | 2733 (2730-2740), +22% | 90.6 | 91.6 (85.6-91.7) |

Decode reads no tile, so the reply speed is level; one of the three tile rounds at 16,323 tokens replied slower on each file, 98.1 and 85.6 tok/s.
What the tiles cost in accuracy at 16k is in [PRECISION](PRECISION.md), The Vulkan matrix tiles at 16k.

### A matrix prompt attention tile with the split tile's bits on the R9700 (2026-12-19, null result)

The question: can the R9700's exact prompt attention, the split tile's bits that `attention_tile_lanes.comp` gives (every score and value step one correctly rounded f32 fma), run on the matrix unit, so that a matrix build with the same bits could take the default in place of the split tile?
It cannot, and it would be slower than the split tile even if it could.

Method: a standalone Vulkan probe (local, not in the tree) on one R9700 under the AMD driver 26.12.1 (driverVersion 2.0.424), cooperative-matrix f16 x f16 -> f32 16x16x16, which the driver compiles to `v_wmma_f32_16x16x16_f16` (read from the pipeline's ISA); subgroup 32 and 64 give the same bits.
Random tiles of 256 outputs, each output compared bit for bit with host references: exact sums in double, rounded as each row says.

**The instruction does not round correctly.**

| Case | Outputs | Equal to the reference |
|---|---|---|
| one exact f16 product + C, against `fmaf` | 131072 | 129554 (98.8%); the rest are cancellations |
| Q as three exact f16 parts times K + C, against `fmaf(q, k, c)` | 393216 | 202678 (51.5%) |
| 16 products + C: exact sum rounded to nearest even / toward zero / a k-ordered fma chain | 523776 | 261776 (50.0%) / 201564 (38.5%) / 207832 (39.7%) |
| C = 1 and two terms 2^-24 + 2^-x, x = 25 to 36 (want 1 + 2^-23) | 12 | right for x = 25 and 26, 1.0 from x = 27, also with one product |

An addend below the result's ulp keeps about 3 bits and no sticky bit, so a sum that needs the bits below those comes out rounded the wrong way.
A rule fitted to that (align every term to the largest, cut each to that many bits below its ulp, add exactly, round to nearest even) explains one product but not a sum, so the order of the hardware's additions is not a single aligned sum either:

| Family | Outputs | Cut toward -inf, 3 bits | Cut toward zero, 3 bits |
|---|---|---|---|
| one product + C | 131072 | 129715 (99.0%) | 129537 (98.8%) |
| three-part Q times K + C | 393216 | 272748 (69.4%) | 221470 (56.3%) |
| 16 products + C | 523776 | 300769 (57.4%) | 263727 (50.4%) |
| all three, cut toward -inf at 2 / 3 / 4 bits | 1048064 | 728724 (69.5%) / 703232 (67.1%) / 648909 (61.9%) | |

The split tile's fma chains need every step rounded once and correctly, which no arrangement of these products gives; the bf16 cooperative matrix, whose f32 range would hold small probabilities, is not exposed by this driver, and f16 parts cannot hold them exactly in any case.

**A correctly rounding matrix unit would still be slower.** One WMMA rounds 256 outputs; rates are roundings a second over the whole card, median of 5 runs of 8000 iterations:

| Arm | wave32 ms | wave32 roundings/s | wave64 ms | wave64 roundings/s |
|---|---|---|---|---|
| WMMA (W) | 12.15 | 5.52e12 | 5.75 | 5.84e12 |
| `v_fma_f32` (F) | 11.46 | 1.17e13 | 5.78 | 2.32e13 |
| `v_fma_mix_f32`, halves read from shared memory (FM) | 11.53 | 1.16e13 | 8.66 | 1.55e13 |
| W and F in one wave | 23.05 | 8.73e12 | 12.09 | 1.39e13 |
| W and FM in one wave | 25.06 | 8.04e12 | 14.57 | 1.15e13 |
| W and F in alternate one-wave workgroups, by workgroup parity | 11.03 | 9.13e12 | 5.55 | 1.51e13 |

In one wave the two kinds take the sum of their times, so the matrix unit does not run beside the fma; waves of the two kinds in alternate workgroups overlap by 6.5% on wave32 in this run (about 4% in an earlier one), half of W plus half of F being 11.80 ms, and the wave64 parity row does not show that the two kinds shared a SIMD, so it is no evidence of overlap.

The wave64 `v_fma_f32` rate is twice the wave32 one, and the probe's `v_fma_mix_f32` arm (64 a loop, two shared-memory reads, 17 VGPRs, no scratch), the instruction the split tile issues, runs at 2.7x the WMMA rate on wave64 and 2.1x on wave32; the split tile itself, `attention_tile_kv16_packed_paired`, uses 223 VGPRs with no scratch.
A prompt of 512 rows at a depth of 16384 rounds about 263 times a row, head and token (128 fma and 7 adds for the score, 128 fma for P times V): 1.00e12 roundings for Qwen3-0.6B and 2.58e12 for Qwen3-8B, so at the best WMMA rate at least 171 and 442 ms (derived).
In the model (main 020d2ccf2, `bench -p 512 -n 1 --depth 16384 --profile`, one profiled pass on the same card and driver): the split tile (`attention_tile_kv16_packed_paired`) takes 117.8 of 136.7 ms of device time on Qwen3-0.6B Q8_0 (3935 tok/s timed) and 270.2 of 411.1 ms on Qwen3-8B Q8_0 (1250 tok/s), and `attention_tile_mma` under `--numerics relaxed` 60.7 of 78.2 ms (6853 tok/s) and 149.7 of 284.8 ms (1804 tok/s).
A matrix build with the split tile's bits would need at least 171 and 442 ms on the matrix unit alone, 1.5x and 1.6x the split tile's time.

So a matrix build with the split tile's bits is closed on the R9700 under Vulkan: the split tile stays the exact default, and `attention_tile_mma` stays the `--numerics relaxed` build of another order (docs/PRECISION.md).

### The paired prompt attention tile against the unpaired one on the R9700 (2026-12-22, paired kept, issue 1631)

The question: the R9700's compiler gives the paired builds with an f32 cache side (`attention_tile:1` to `attention_tile:3`) 256 VGPRs and 64 bytes of scratch a lane, and the unpaired builds 135 to 136 VGPRs and none, so is the paired build's spill dearer than what pairing saves?
It is not: a prompt loses 3 to 7% without pairing from an empty cache and 35 to 40% after 16384 tokens, and a reply does not change, so the rows stay as they are, with no condition on the profile.

Measured on one Radeon AI PRO R9700 under Windows, Vulkan, block-int16 and f16-mma weights, Q8_0 files, `bench -p 512 -n 16 --repeats 3`, default clocks.
Both arms are the same commit, 8a6be4c1f, the unpaired one with `fills` left false for a cache with an f32 side; three rounds with the arms in rotated order, medians of the rounds, tok/s.
The paired binary ran twice a round, and its two medians differ by at most 1.2% for a prompt and 0.4% for a reply.
No one-second sample shows another process on the GPU.

| model | cache K, V | tokens before | prompt, paired | prompt, unpaired | change | reply, paired | reply, unpaired | change |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | f32, f32 | 0 | 24555 | 23232 | -5.4% | 566.2 | 561.1 | -0.9% |
| Qwen3-0.6B | f32, f32 | 16384 | 3001 | 1839 | -38.7% | 127.3 | 127.2 | -0.1% |
| Qwen3-0.6B | f16, f32 | 0 | 24919 | 23118 | -7.2% | 580.5 | 579.2 | -0.2% |
| Qwen3-0.6B | f16, f32 | 16384 | 3102 | 1860 | -40.0% | 156.0 | 156.5 | +0.3% |
| Qwen3-0.6B | f32, f16 | 0 | 24735 | 23134 | -6.5% | 581.5 | 580.6 | -0.1% |
| Qwen3-0.6B | f32, f16 | 16384 | 3107 | 1887 | -39.3% | 156.7 | 156.6 | -0.0% |
| Qwen3-8B | f32, f32 | 0 | 3578 | 3455 | -3.5% | 75.3 | 75.4 | +0.1% |
| Qwen3-8B | f32, f32 | 16384 | 975.4 | 634.0 | -35.0% | 47.7 | 47.8 | +0.2% |
| Qwen3-8B | f16, f32 | 0 | 3586 | 3463 | -3.4% | 75.4 | 75.5 | +0.2% |
| Qwen3-8B | f16, f32 | 16384 | 1003 | 639.8 | -36.2% | 52.1 | 52.2 | +0.0% |
| Qwen3-8B | f32, f16 | 0 | 3593 | 3459 | -3.7% | 75.5 | 75.5 | +0.0% |
| Qwen3-8B | f32, f16 | 16384 | 999.9 | 637.2 | -36.3% | 52.1 | 52.2 | +0.1% |

At 16384 tokens of Qwen3-8B the profile of one prompt pass gives the tile 394.0 ms paired and 685.8 ms unpaired with f32 sides, 378.8 and 674.9 ms with f16 K, and 377.9 and 678.7 ms with f16 V; the next largest, the prompt's weight product, takes 113 to 117 ms in all of them.
The cost of the remaining 64 bytes of scratch by itself was not measured.
The default f16 cache takes `attention_tile:5`, whose choice this does not touch.
The ROCm backend's prompt attention is another kernel (`src/backends/gpu/kernels/f32_attention_tile.h`), so its choice of block is separate from this one.

## Patterns that failed, to 2026-11-23

Each line is the arm, the reason as read at the time, and its numbers; "implementation" marks a loss later reversed by another build of the idea.

| What | Why | Numbers | Source |
|---|---|---|---|
| `llmx_kv_write` a thread an element | 256 threads a (row, head) left three quarters of a 64-wide head idle; a thread an element keeps the bits (gfx906 VGPR 13 to 11), but the write is a small share of a step | no measurable gain, lands as a bit-equal cleanup; int8, one rotated hold a cell, 3 rounds, tok/s branch / main / main again: Inkling-2-Mini tw2 tg512 93.9-94.2 / 92.9-94.1 / 91.6-94.2, pp2048 2444-2447 / 2438-2446 / 2444-2446; tw4 tg 86.6-88.2 / 84.1-88.1 / 88.0-88.3, pp 3342-3344 / 2924-3344 / 3189-3343; Qwen3.8-27B tw2 tg 48.7-48.9 / 48.5-48.8 / 48.7-48.9, tw4 tg 77.9-78.9 / 78.1-79.2 / 78.9-79.2 | commit 6ffb9e5c7 |
| The 128-wide attention tile held to two or four waves a SIMD beside the unroll, and the unroll alone | unrolled without a bound it is no faster; at two or four waves gfx906 builds a slower tile, where three waves give 82 VGPRs, no spill and occupancy 3 | ms on one MI50, main / unroll alone / two waves / three waves / four waves: 512 rows at depth 16384, 8/2 heads 11.33 / 11.38 / 13.29 / 10.36 / 13.29; 2048 at 16384 35.52 / 35.76 / 36.84 / 32.11 / 36.86; same bits | STATUS.md, Prompt attention tiles in registers on gfx9 |
| Decode exchange as producer push + one flag (PLAN P2): fenced 16 B block pushes in the int8 attention and down producers, the flag raised at llmx_conv_ring_sum entry | each producer block waits on its cross-card stores at the system fence (vmcnt(0) + L1 invalidate) before it retires, and the wait for the flag serializes with a plain take where the armed take overlapped the skew; a 5.4 us conv entry floor that both forms pay was never the push | Inkling-2-Mini Q8_0 int8 tw2, two MI50: tg256 57.9-67.0 to 52.0-60.8 tok/s, per call 13.9-14.4 to 15.7-16.3 us, ids equal | inkp2/r4, inkp2/PLAN-FEEDBACK.md |
| Flagged push in the int8 routed down walk (barrier, LDS, two 16 B stores a peer, fence) | same registers (26 VGPRs); the barrier carries vmcnt(0) on the y stores and the fence the cross-card ack, so every block lives longer, paid over two generations (240 of 288 resident) | +1.7 to +2.4 us an exchange, bits same | inkp2/mb2 |
| Alternating the members' flush order at two members | none at W=2: the early card waits push + hop and the late one finds its rows, whatever the order | not built; an alternating 2 us skew case measures the other ideas instead |  |
| Q8_0 half words as one unaligned dwordx4 plus a dword (X4D) | slower at every depth | down 18.75 to 22.7-32.3 us a layer, glu 40 to 49-50 | inkp5/mb out.r1 |
| Walk rows staged through LDS (unique dwords or dwordx4 rows) | the staging costs more than the loads it shares | down 18.75 to 22.5-44.9 us; glu 39.5-40 to 36.8-38.4, below the interleaved rows | inkp5/mb out.r1 |
| Deeper row prefetch (4 or 8 rows) or more rows a block (16 to 64) in the down walk | the registers cut the waves a unit holds | D8 28-34 us; 16 rows 17.9-19.4 (= production); 32 rows 21-25; 64 rows 26-29 | inkp5/mb out.r1-r3 |
| Residency cap by dynamic LDS on the down and glu walks | fewer resident blocks stream slower | down 19.5 to 19.7-34.3 us; glu 40.1 to 40.1-43.0 | inkp5/mb out.r3 |
| Walk blocks looping groups in a smaller grid (down G144/96/72, glu 8 or 4 waves, G72/48/36, stride, contiguous, entry- or chunk-major, carry of the next row 0) | the loop's barrier and partial buffers cost more than the ramp they save | Inkling tw2 one MI50: down 19.2-19.6 to 24.4-36.9 us a layer, glu 34.1-34.9 to 36.7-43.9, bits equal | inkp7/mb out.r1, out.r2 |
| Touch-ahead of the next group's lines in the looped walks | the touches take issue slots and hold registers | down 24.6-28.1 to 36.0-44.0 us a layer, glu 36.7 to 65-94 | inkp7/mb out.r2 |
| Down walk at 16 outputs a block (144 blocks, all resident) | the same throughput in one round; with two rows in flight 0.3-1.3 us slower | launch 26.7-26.9 (depth 1), 28.0-28.2 (depth 2) against 26.7-26.9 | inkp8/mb out.r3 |
| Fewer vector instructions in the down walk (scalar row address by `first_lane`, one select of the dot words) | does not stack with two rows in flight; at L2 residency the time does not follow the instruction count (21.4 us at 467 and 374 vector instructions) | launch 25.6-26.1 against two rows in flight 25.8-25.9 | inkp8/mb out.r4 |
| Query mix as four column-owned blocks (block b = wave b, wave partials through global memory and a flag) | bits equal, but every thread still runs all nine columns of every item, so the split cuts no per-thread work and adds the exchange | n4 7.2-7.6 against 6.14 us in a graph | ink100/qm r2, r5 |
| route_step pick: score and bias loads issued before any arithmetic; a radix-select top-k (32 ballot steps); an LDS rank pick | the pick is the issue rate of one wave's dependent vector instructions (about 0.23 us a round of about 60), not load latency | pick alone 4.6 us to 5.0, 5.0 and 7.5 (the reference's rank pick 6.7) | inkdec6/lr5 |
| route_step's norm share and twin stored after the counter by waves 1 and up | within noise once the rows take one batch | 9.44 alone, 9.28 with one-batch rows against 9.28 | inkdec6/lr5 |
| 2-byte aligned 16 B loads in the int8 walk; all eight rows loaded ahead | the word realignment is not the cost; eight rows of registers cut occupancy | 21.7 to 22.0 us; 21.7 to 30.1 us; bits same | inkspd1aj mb1b |
| Word or wider loads in routed16 | VALU-bound, not load-bound | word loads 7% slower, bits same; 16 B lanes 77.7 vs 73.2 us; three aligned dwords 72-83 to 77-89 | inkgpu8, inkgpu11, D:4422 |
| More rows a wave or workgroup | waves drop, barrier coupling | 8-row workgroups +8.3%; R=2 held 8.53 to 9.50 ms; R4 no gain, R8 worse on routed16; two rows a wave 36.6 vs 29.5 us | keff32, cuts16, inkgpu8, STATUS ROCm decode products |
| Deeper loads, depth 2-3, load-ahead | VGPRs cross a step, waves 2 to 1 | spills 12-61 VGPR, 8.79 vs 7.94 ms; K rows 89.6 to 102.0 us at 60 to 81 VGPR; routed8 2-4 ahead 310/295/258 vs 349 GB/s | bypass23, keff1, A:17349 |
| Early loads at 16 columns | registers | 1.32x slower | STATUS, ROCm few decode columns (2026-11-20) |
| Q8_0 planar repack, first builds | implementation | qkv 29.99 vs 31.91 us; +4.7% under its 800 GB/s rule; loadpl 661 GB/s vs 800 | cuts14/15, D:4635, inkgpu13 (keff33 later won) |
| Group-interleaved planes | | 0.937-0.987, never better than row planes; tall tile 1.025 | keff39, keff34 |
| L2 touch-ahead of the next product | competes for HBM | 9.84/10.75 vs 8.26 ms; +1.5-2.3 ms | bypass22, D:499 |
| Persistent kernels and grid barriers | a launch boundary costs about 0 on a fill-bound stream | 8.35 vs 8.26 ms; MB4b 15.6 vs graph 13.6 ms; needed -1.0 ms, got 0.15-0.5 | bypass23, bypass26 |
| Own AQL ring, two-queue chaining | device side equals hipGraph | -0.33 to -0.56 us a dispatch, under the kill rule | bypass31 |
| Graph replay of held ops | the about 4 us floor is device side | saves only host time; fuse first | I: 2026-11-23 inkling-gpu-core |
| Barrier removal on Vulkan | barriers are 0.7-3.6 us of a 4 us dispatch | range-based hazard tracking estimated at about 1 ms a token, untried | I: 2026-11-23, vksum43 |
| Nontemporal stores | | 8.28 vs 8.29 us | vksum44 |
| Per-lane global x without LDS | | +13.4%; XLGX 8901 vs 7743 | keff32, keff33 |
| Unaligned 16 B code load | | +12.1% / +7.8% | keff29 |
| held_t on tiles | 129 vs 128 VGPR occupancy cliff | c16r4 +27 to +55% | cuts18, cuts20 |
| LDS cap once VGPRs bind | | 1.06-2.18x; uniform pad o 12.15 to 16.24 | keff41, keff28 |
| One barrier rule for all C>8 | occupancy 2 to 1 | c16_r4 1.35-1.72x | keff49 |
| Take+norm, silu_mul and norm folds | under the 1 us rule, or more bytes a launch | within 0.3 us; 0.6B +1.5% but 27B loss; SiLU tail missed -0.2 ms in every column | cuts12, fuse5, 5843b0f29, STATUS (2026-11-01) |
| Tile push in the product | drain-bound, about 8 ns a remote store | tg256 63.8 = 63.8; lost at two members | cuts14, cuts16 |
| Recorder lanes per stage, more prompt slices | devices already 75-77% busy | l4 pp2048 2113 to 1954; 9 slices 2013, 16 slices 1698 tok/s | fngate2/3/4 |
| Kernel copies under 2 MB | the slicer chose 17 slices | pp2048 1486 to 1139; at 5 slices 1496 vs 1491 | dsdev263, dsdev265 |
| Guess-ahead expert pull | | tg128 60.0 to 55.8/49.8 | moeoff21b |
| Copy queue on the transfer family | | -38% on 27B 1x4 | tscq1 |
| No-P2P ring, CPU reduce, LL8/LL16 sums | link-bound bytes | 5641 vs 2924 us; 1015 vs 552 us; 2x bytes | sums22, A:18171 |
| Pulls (host writes) for the prompt sum of an Inkling-2-Mini chunk at width 2 | a load-time pick took pulls in 2 of 12 loads on a 0.03 ms edge and a pass then shows 96 host-visible gaps | `rates forms`, 2048 x 2304 (18.9 MB) behind a Q8_0 product, 5 rounds, MI50 pair: shares and one_shot 2.0-2.1 ms a sum every round, pulls 2.01-3.94 ms (rounds 3.15, 2.16, 2.01, 3.94, 2.08), so pulls never clearly win and sometimes cost 2x; kept as a guard, pulls and copies are picked only below 0.7 of the best kernel form in the interleaved duel | The developers |
| Sixteen lanes a block (Vulkan) | in-order load counter | 245-272 GB/s, fewer registers | VULKAN, Kernels |
| One-column build of wide Q8_0 (Vulkan) | | -9% of 8B decode | VULKAN, Kernel notes |
| Attention four heads a block (ROCm) | | 24.6 vs 17.7 us | STATUS, ROCm decode launches and host time |
| K rows: waves_per_eu 4/5, lane-fixed index, K45 pair | spills, VALU | 10-37% slower | keff1 |
| Launcher thread per GPU backend, sums as launcher operations (two cards) | members drift; sum spin waits grow from 6.7 to 140-270 ms a trace; the members' replicated attention, not host recording, bounds width 2 | Inkling-2-Mini Q8_0 f16 ROCm tw2 tg64 28.09/30.63 vs base 37.64/32.01, one card 37.01/37.41 vs 38.23/34.18 tok/s | inkspd4 t2, STATUS two cards for Inkling-2-Mini |
| Flush each tensor-group member once its part is recorded | implementation; same drift | tw2 tg64 33.39/16.28 vs 37.64/32.01 tok/s | inkspd4 t2 |
| Member threads with a join at every part (two cards) | 96 joins a token on a loaded host | tw2 tg 21.98/20.75 vs 28.97/31.56 tok/s | inkspd4 a1 |
| CUDA BF16 prompts, cols8, KT_FULL | | pp512 2988 vs 9379; cols8 912/938 vs 1245/1516 tok/s; no gain | cuda102, cuda121, cuda87kt |
| route_norm loop rolled (unroll 1 or 4, x re-read for the store, same sums) to cut cold code | the warm loss exceeds the cold gain | route_step_f32 warm 14.4-14.7 to 18.6-19.5 us, after an I-cache thrash 17.0-17.1 to 20.3-21.9 | inkdec5/lr4 |
| Code prefetch into L2 for the held norm | a 64-byte line a thread up to the end label in the ten held rms_norm builds; a warm norm is slower with it | slower in 18 of 40 cells of the simulated decode, so it is not in the tree (docs/STATUS-2026-11.md, ROCm held norm code prefetch) | llmx_rms_norm_16 and llmx_rms_norm_32, MI50 ROCm |
| Code prefetch in every block of the held Q8_0 products | line blockIdx.x + gridDim.x * threadIdx.x over a grid of about 1280 blocks: only thread 0 of the first 131 blocks loads a line, after block 0 has fetched the code on demand, and every block pays the pc, the bound and a volatile load before its first weight load | 27B Q8_0 int8 tw4 78.47-78.48 to 77.58-77.61 tok/s | measured before landing |
| Walk takers norm the summed row (rms_norm and twin8 folded into the walking held build) | the norm's 20 parts of 256 values become the two taker blocks' shares of 2560, ten dependent load-scale-store rounds a thread, about 10 us against the 4.5 us launch saved; occupancy unchanged (84 against 83 VGPRs), 10 SGPR spills, 4.4 KB more code | 27B Q8_0 int8 tw4 78.21 to 71.59-71.63 tok/s, ids equal; untried: the norm as trailing blocks of the walk grid | measured before landing |
| Code prefetch into L2 for the pre-expert chain; a warming kernel before it | the code is already in L2 and the cost is the per-CU instruction cache; walk and attention evict between | null in lr3 | inkdec4/lr3 |
| Fused step: no next load on the last trip (lane_row) | the guard made the Q4_K up wait on each unit (vmcnt) | up r8 126.7 to 138.6 us; a one-trip path before the loop took its place | dspine28 m8 |
| Fused step down through lane_row at a runtime stride | division, clamps and a branchy fold: about 120 more instructions a wave at 4 waves a SIMD | down_q5_1 r1 22.4 to 25.1 us (trace p50) against the hand-written main kernel | microbenchmark |
| Prompt chain conv + mix + norm + twin in one row kernel (Inkling FFN side, 1024 rows x 2304) | the ring conv keeps its lags in registers, so the fused kernel builds at about 200 VGPRs (one wave a SIMD) and loses the staged conv's parallelism; fusing only the mix, norm and twin behind the conv wins in the microbenchmark (next row) | chain 343.8 us; fused a block a row 414.9 us (214 VGPRs), 2/4/8 rows a block 383.0/413.8/465.8 us (198 VGPRs); bits identical | inkpp5/mb2 r7 |
| Prompt chain mix + norm + twin in the row-form query_mix launch behind the staged conv (Inkling FFN side, 1024 rows x 2304) | projected <1%, parked, not measured integrated (go3 A/B contaminated by concurrent chains); its candidate also failed 12 launch-count and twin-read checks in tests/backend_rocm.cpp | microbenchmark chain 343.8 to 275.0 us, -69 us a chain, about 6.6 ms of a 0.85 s tw2 pp2048 pass over 96 chains; bits identical | inkpp5/mb2 r7, go3 |
| moe_step_down: staged global reads, shared Q8 row, staged twin | not load-issue bound | 0-6 ns a workgroup; twin slopes Q5_1 37 to 39, Q5_K 49 to 49, Q6_K 72 to 78, Q8_0 45 to 42 ns, VGPR +4 to +8 | dspine30 m6, m7, m8 (2026-11-26) |
| moe_step_down: full-row lane_row, branchless k45_scale_min, Q6_K signed decode | VGPR occupancy, not VALU: eight extra dot4 a segment and a hot row are both null | full row Q5_K 46 to 131 ns at 80 to 136 VGPR, Q5_1 39 to 52 at 56 to 84, Q6_K 63 to 63; branchless Q5_K 47; signed Q6_K 63 to 71 at 68 VGPR, inside its +-10 ns band; bits identical | dspine30 m9 (2026-11-27) |
| moe_step_down: staging per 16 or 32 rows | the fixed cost is the dispatch | exit before staging 4.9 us a call at any grid, staging and barrier 2 ns a workgroup of 47-64; at most 2-3 ns to gain | dspine30 m10 (2026-11-27) |
| moe_step_down: amdgpu_waves_per_eu(4) on every down build | occupancy is confirmed as the bound, but forcing 64 VGPRs spills: Q5_K needs a smaller lane state, not a register cap | dummy LDS for 4/3/2 workgroups a CU: null / Q5_1 40 to 49, Q8_0 43 to 56, Q5_K 47 to 48 / Q5_1 66, Q5_K 66, Q8_0 78 ns a workgroup; Q5_1 padded to 68 and 83 VGPR both 49; the cap takes Q5_K from 79 to 64 VGPR with 40 bytes a lane of scratch, 47 to 58-59 ns a workgroup and 19.7 to 28 us at one row; bits identical | dspine30 m11 (2026-11-27) |
| moe_step_down: late K45 header with packed scales (rd), and with the header before the next prefetch (m13) | rd takes Q5_K to 63 VGPR, no scratch, 4 workgroups a CU and the slope from 47 to 41 ns a workgroup, but the header read lands on each unit step and the scale packing in the unsplit load also slows the shared dense k_rows | down_q5_k at one row 19.7 to 20.5 us, up_q4_k_c2_w 27.5 to 31.4 us; Qwen3.6-35B-A3B UD-Q4_K_XL int8 on one MI50 plain 144.14 to 139.71 tok/s (-3.1%), MTP k7 228.49 to 221.71 (-3.0%); Qwen3.5-9B Q4_K_M plain f16 83.22 to 77.75 (-6.6%), int8 91.41 to 86.55 (-5.3%); m13 down_q5_k 21.3 us, slope 41, also null | dspine30 t35, t36, m13 (2026-11-27) |
| Host ring of 16 slots in place of kRingSlots 4 (ROCm decode sums) | the period-3 decode burst is host issue under CPU load, not ring reuse | 27B Q8_0 int8 tg256, 16 vs 4 slots: tw4 71.75/71.16 vs 71.53/71.13, tw2 45.60 vs 45.59 tok/s | sums97, D:18041 |
| C16 held push at decode | matmul slows 7 us, more than the lone last-rank push saves | W4 down 46.6 vs 44.8 us one-shot, o_proj 34.9 vs 31.7; model 72.96 vs 73.07 tok/s tw4 | sums92, a developer |
| Next step's loads before the sums in attention's lanes loop | issued before the current step's sums, the next step's key and value rows stay live across them: 124 to 129 VGPRs against 101, at 129 one wave a SIMD in place of two; issued after the sums the same loads win (Patterns that worked, above) | us a call on one MI50, 3 heads a kv head, main / loads before the sums / before the sums with DPP lane sums: 1024 keys 39.8 / 50.2 / 41.0, 16384 183.6 / 270.4 / 177.8, 17000 253.5 / 256.7 / 258.3, 32000 317.7 / 411.5 / 266.4; DPP lane sums alone 40.2, 196.0, 288.4 and 307.0 | perf/inkling-lanes-load-ahead |
| Pipelined prompt handoffs: one buffer a stage in flight (K = S) and no two-chunk lead (DeepSeek-V4.1-Flash 1017 MXFP4, ten MI50s, ROCm int8) | no stage waits for its sender (0.001-0.005 ms a 512-row recording in the profiled 5x2 pass), so the handoff count never bound; the devices are the bound | pp16384 over 3 rotated rounds, median of each arm: 5x2 main 2050.3, handoff-k 2055.8, layout control 2037.5 tok/s (rounds 2012-2087, 2034-2064, 2033-2087); layer split 2362.6, 2335.0, 2364.9 (-1.3% against the control); tg16 level (5x2 30.7-31.8, layer split 27.7-28.6); greedy ids equal to main on both placements | dspp5/handoff-k 301f6fea9 on main b02cc77b7, dspp6/win (2026-12-11) |

Recurring readings across the ledger:
- Microbenchmark wins shrink or reverse in situ: tile push, held_t and the held-stride arm all did, from a wrong shape or build flag, a cold I-cache or a dirty L2.
- Occupancy steps decide more than arithmetic: a change that costs a step loses whatever it saves.
- Decode products are fill-bound near 700-850 GB/s, so fewer bytes and fewer instructions a byte win; more loads in flight do not.
- Device-side floors of about 4 us a dependent dispatch cap fusion gains and make replay a host-only saving.

## Prefill: the compute side (2026-11-23)

Decode is a memory problem and most of this page is about it; a prompt pass is the other half.
With 64 or more rows against each weight read, the weight bytes are amortised and the arithmetic sets the time, so the tools change from bytes and dispatch counts to instruction counts, registers and LDS.
Peaks below are derived from the hardware or the spec sheet unless a source names a measurement; a derived figure is marked so.

### Compute roofline per device

| Device | Peak | Value | Basis |
|---|---|---|---|
| MI50 gfx906, ROCm | F32 FMA | 13.3 TFLOPS | 60 CUs x 64 lanes x 2 x 1.725 GHz; derived |
| MI50 | packed f16 (v_pk_fma_f16) | 26.5 TFLOPS | two FMAs a lane; derived; no llmx source names it (unverified that any kernel emits it) |
| MI50 | dot2 (v_dot2_i32_i16, v_dot2_f32_f16) | 26.5 TOPS | two MACs a lane; the 16-bit twin tiles (the f16 class) run on it; keff1 uses 26.5-26.8 |
| MI50 | dot4 (v_dot4_i32_i8) | 53.0-53.6 TOPS | four MACs a lane; the `--dtype int8` tiles; keff1, A:14593 |
| MI50 | no MFMA | none | gfx906 has no matrix core and no cooperative-matrix path, so every prompt product is a VALU dot |
| MI50, effective | clock under load | 1567-1609 MHz of 1725 | GRBM_GUI_ACTIVE over duration at default clocks; 7-9% of any nominal peak is clock, not code; keff1 a developer |
| Radeon VII | same gfx906 silicon | about 13.8 TFLOPS F32, double and quadruple that for dot2 and dot4 | 60 CUs, 1.8 GHz peak boost; derived, no prefill rate is recorded on it (gap) |
| MI50 under RADV | float tile | 4.65-4.87 TFLOPS, 35-37% of F32 peak | 4096 x 14336 over 512 rows, Mesa, 2026-09 history; VULKAN, Kernels |
| RTX 3090 sm_86 | F32 | 35 TFLOPS | The reviewer review, A:21649 |
| RTX 3090 sm_86 | tensor cores | f16 and int8 spec-sheet peaks not recorded here | unverified; measured int8 tile rates are in the CUDA rows below |
| sm_90 | tensor cores | no rate measured | only compile checks and tile8_tall spills exist (cuda82); CUDA.md says Hopper doubles the IMMA rate an SM |

Measured CUDA prompt rates on sm_86: the int8 IMMA tile reads 59 TOPS on the square gate_up shape and 43-48 on the 64-output qkv and down products (I:607), and Q6_K tall reads 49 (I:608).
CUDA.md caps the tile at 35-45% of integer peak on Ampere and 50-60% on Ada and Hopper by the fold's 16 FP32 instructions an IMMA; the peak it means is not stated there, so the percentage is unverified against the spec sheet.

### Where prefill crosses to compute-bound

A tile that feeds R prompt rows from one read of a weight does 2R operations per weight.
The device's ridge is its peak divided by its read ceiling; on the MI50 the read-only graph reached 844 GB/s (bypass24, D:553), so dot2 has a ridge of about 31 ops a byte and dot4 about 63.
Rows at the ridge R = ridge x bytes a weight / 2, derived with Q4_K at 0.5625 bytes a weight and Q8_0 at 1.0625:

| Type | dot2 ridge | dot4 ridge |
|---|---|---|
| Q4_K | about 9 rows | about 18 rows |
| Q8_0 | about 17 rows | about 33 rows |

This agrees with the measured crossovers: the sdot4 product is compute bound above 16-20 rows a group (A:14593) and the profile's `tile_from_8bit` is 32 (From specs to shapes, above).
A 64-row column tile at pp512 sits above every ridge, so the K tiles are compute-bound and the counters say so: VALUBusy 80-85% and MemUnitBusy 17-28% on the 27B shapes (keff1, a developer).
The derivation ignores activation reads, and the tile re-reads weights once a column tile from L2, which is why a tile reaches 40-55% of the peak and not more.
Below the ridge, at 1 to 8 prompt rows, the product is a rows kernel and the decode rules apply.

### What sets a tile's ceiling

1. **Instruction class, by precision rule.**
   The default path computes in the class its dtype names: the f16 class runs the 16-bit twin on dot2 at 26.5 TOPS peak and int8 on dot4 at 53, twice the rate.
   8-bit activations are an opt-in with their own bound and never the default (docs/PRECISION.md; AGENTS.md, Traps the gates exist for), so a prompt speedup from int8 is reported beside the f16 figure and never replaces it.
   On the 27B Q4_K_M, int8 reads 353-393 tok/s against f16 251-262 (keff1, a developer fm7), 1.4x for a 2x peak, because int8 reaches 43-44% of its peak and f16 55%.
2. **The dot share of VALU, then busy, then clock.**
   a developer closed the model: percent of nominal dot peak = dynamic dot share x VALUBusy x clock / 1725 MHz.
   Q4_K f16 0.691 x 0.863 x 0.928 = 55.3 (measured 54.9); Q4_K int8 0.552 x 0.849 x 0.933 = 43.7 (43.5); Q6_K f16 46.3 (46.0); Q6_K int8 35.1 (35.2); all keff1, a developer.
   Only the first factor is code: the rest of a sub-block's VALU is the float epilogue, conversions and staging.
3. **Dequantize and convert overhead per dot.**
   A Q4_K f16 sub-block issues 256 dot2 beside 32 fmac, 20 cvt, 16 mul and 36 ds_read_b128 (keff1 ISA count); a Q6_K int8 step spends about 110 of 1052 VALU on 64-bit address math.
   The float epilogue is about 4 VALU an accumulator, 28% of Q4_K int8 VALU, and caps Q4_K at about 69% of dot2 peak and 55-58% of dot4 even at full issue; Q4_K sits at about 75% of that reachable limit.
4. **Register tile against occupancy.**
   gfx906 gives a lane 256 VGPRs a SIMD, so 64 keeps four waves, 84 three and 128 two.
   Every tile that grew past 84 lost: a 128-row tile at 115 VGPR and two waves ran Q4_K f16 8-25% slower, and load-ahead builds at 105-109 VGPR ran 7-26% slower.
   The shipped tiles sit at 71-76 VGPR and 19.5-21.5 KB of LDS, three blocks to a CU.
5. **LDS staging and bank conflicts.**
   LDS time is about 15% of VALU time and a minor co-limit; conflicts were 0 on Q4_K and 3.6% on Q6_K f16, but 74.6% of LDS-active cycles on Q6_K int8, the one kernel with no pad.
   Exposed staging is latency, not VALU: removing the staging time (a wrong-math probe) bounds the gain at +15-19% for Q4_K f16, and the exposed staging share is 11-34% a type (a developer pr1).
6. **Attention is a different roof.**
   The attention tile is F32 (docs/PRECISION.md) and read 4.5-5.0 TFLOPS on the MI50 at every depth, 34-38% of the F32 peak, a per-tile rate limit (A:2935).
   A GQA group re-reading its K/V and a 16-key step with two barriers explain it (A:21649).

### Measured prefill facts, with sources

Setups: one MI50, ROCm, `--dtype` as named, p512 unless stated.

| Fact | Model, setup | Number | Source |
|---|---|---|---|
| Prompt time by kernel | Qwen3.6-27B Q4_K_M, ROCm, auto, pp512 | 208 tok/s; q4_k_tile16 72.3%, q6_k_tile16 17.4%, attention_vec256 3.3%, delta 2.6% | keff1 profile 2026-11-19 |
| K tile rate, base | same shapes, 512 rows | Q4_K f16 46-53% of dot2 peak, Q6_K 39-45%; int8 Q4_K 36-43%, Q6_K 27-34% of dot4 | keff1 the developers |
| Staging 3 (ebias, pad 8) | 27B pp512 f16 / int8, A=C ids | f16 251.3-252.6 to 261.3-262.2 (+3.9%); int8 352.6-385.4 to 366.9-393.1; mx 245.9-247.8; contended host | keff1 a developer fm7, READY 372ff2d70 |
| Uniform weight index (c4) | same tiles, bits equal | Q4_K f16 55.0 to 55.7%, int8 43.7 to 44.9, Q6_K f16 46.2 to 47.6; every type +0.5-3.3% | A developer kt8a |
| Inkling prefill profile | Inkling-2-Mini Q8_0, auto f16, ROCm | attention_rel_sink 60% (15.3 ms a call); routed tiles 15% at about 4 TFLOPS (15% of f16); matmul_rows_f32 8%; conv_ring 5% | D:4277, inkgpu7 |
| Inkling attention_rel_sink | same, baseline | 1077 of 1839 ms of pp512 (59%) | I:2246 |
| Inkling rel_sink tile build | Vulkan, one card, pp512 | 395.0 / 397.9 to 552.9 tok/s, tg unchanged | inkgpu10 t1 (wip/inkgpu10 f9730d52) |
| Inkling expert tiles | same | 354 ms of 512 rows at about 33% of f16 peak, which disagrees with 15% above; unverified which peak or count is right | I:2306, D:4277 |
| MoE end to end | Qwen3.6-35B-A3B Q4_K_M, A B x3, host load 49-60 | ROCm pp512 1445 vs mx b12500 895; Vulkan 1296 vs mainline 6b95a9908 863 | moebench1, D:4716 |
| MI50 attention_tile | 30B-A3B Q4_K_M / 27B Q4_1, pp512 int8 | 27.7 / 116.1 / 235.5 ms a call at 16k / 64k / 128k (82-96% of the pass); 47.0 / 176.8 / 341.5 ms (32-78%) | A:2935 |
| QSA prompt attention | Flash-Next, layer split | vec256_g4 is 15.5% of prompt kernel time at about 1.2 TFLOPS, a decode-shaped kernel on a dense causal job | I:101 |
| DeepSeek sparse tile | dsv4, 512 rows, 32 heads | 7.03 to 4.91 ms for the tile32 probe; 5.6 TF/s is 43% of peak | I:658, I:634 |
| Float vs integer tile (Vulkan, 2026-09) | 4096 x 14336, 512 rows | Q4_K 4.65 to 11.48 TFLOPS, Q8_0 4.87 to 7.72; history, the default is now the 16-bit twin | VULKAN, Kernels |
| CUDA square K tile | 27B Q4_K_M, 3090 int8 | pp512 901 to 1024 tok/s; mx 1213 | cuda99, I:605 |
| Q8_0 8-bit routed groups of 1 to 16 entries in one stream (`llmx_q8_0_routed_stream16`) in place of the stream to 8 and the narrow tile | Inkling-2-Mini Q8_0 shapes, one MI50 microbench; pp tw2 on two MI50s (renderD130/131), 12 slices an arm, host load 51-64 | microbench gate-up 335.6/332.4 to 338.8/336.1 us, down 187.9/185.9 to 175.4/175.9, same bits; pp2048 int8 2392.3 to 2398.9 tok/s, auto 1773.7 to 1762.1; pp512 int8 1874.6 to 1870.2, auto 1396.3 to 1412.5 (parity; a kernel and a tile path fewer) | INKSPD3ak rs.txt, inkspd3ak/run.txt |
| CUDA BF16 prompt rows | 0.6B BF16, 3090 | pp512 2988-3454 tok/s against 9379 for Q8_0 and a 10279 target: no tensor-core tile for BF16 | I:654, cuda128 |

Tile builds that lost, with the arm and the cost, as the failed ledger above lists the decode ones:

| Arm | Result | Source |
|---|---|---|
| 128-row 16-bit tile (r128, 4x8 thread) | Q4_K f16 -8 to -25%, 115 VGPR and two waves; parity with the split fix, dropped | A developer kt0, t10 |
| Column swizzle (xor 8 a part) | Q4_K f16 +3.2-4.7%, but Q6_K -1.5-3%, MXFP4 int8 -2-4%, IQ4_NL int8 -8%; the xor does not fold into ds_read offsets | A developer |
| Staging pad in place | f16 +2-5% on most types, IQ4_NL f16 -4, Q6_K int8 -8, Q4_1 int8 -3; +8-12 VGPR | A developer kt3 |
| STEP 2 and next-step loads (c2, c3) | -7 to -26%, 105-109 VGPR, below the occupancy step | A developer kt8a |
| Part rotation (c5) | Q6_K f16 -4% and changes every kernel | A developer |
| Saddr-style weight loads (c6, c7) | the compiler still emits v_add_co and `off` loads; Q6_K int8 static VALU 1274 to 1253 only; a lead, not screened | A developer |
| Plain int16 object read as the shipped one | gfx906 runs int16dot.hipfb; counts from the plain module misled the first ISA reads | keff1 a developer |
| Q8_0 tile at 2 waves a SIMD (waves_per_eu 2, or a full-stage hoist at 100 VGPRs) | the 8-bit tile is issue-bound, and 3 waves hide its LDS reads | 3781 and 2280 us against 3435 and 1952 at 3 waves | INKSPD3ab res_f |
| Whole-block tile left at the compiler's registers in the product build | `llmx_q8_0_routed_tile8` compiled to 88 VGPRs (2 waves) where the microbenchmark's copy had 84; check the trace's VGPR_Count against the microbenchmark's | Inkling-2-Mini pp2048 tw2 int8 trace: gate-up 4092 to 3776 us and down 2351 to 2323 only, then 3415 and 1936 at 84 VGPRs under `LLMX_WAVES_BOUNDS(kThreads, 3)` | INKSPD3ac t, h2 |
| Dense Q8_0 tile left at the compiler's registers | `llmx_q8_0_tile8` compiled to 85 VGPRs (2 waves); `LLMX_WAVES(3)` holds it at 84 | Inkling-2-Mini trace: 12288x32 1271 to 1156 us, 9216x32 633 to 571; pp2048 tw2 int8 2146-2188 to 2202-2208 tok/s, f16 1657-1662 to 1662-1665, same pair, 3 interleaved rounds | INKSPD3ad j |
| 16-bit twin split into high and low byte planes against 8-bit weights | dot4 and dot2 issue at the same rate, so the dots do not drop; two accumulators cost 105 VGPRs, 2 waves | gate-up 6019-6065 to 6647-6663 us, down 3209-3215 to 3688-3691, same bits | INKSPD3ab res_h |
| Quad-shared activations in the 8-bit routed tile (ds_read2st64 and four DPP quad_perm moves in place of a b128 read) | 128 more VALU and 16 s_nop a step, 903 against 775; the tile is issue-bound | gate-up 2054 to 2288 us, down 1167 to 1288, same bits | INKSPD3ak, inkspd3ai/mb rg.txt |
| 128-output routed tiles (`q8_0_tile<., 8, true>`, 112 and 95 VGPRs) | fewer workgroups, more registers | 8-bit gate-up 2121 to 2597 us, down 1196 to 1441; 16-bit 3003 to 3492, 1578 to 1778, same bits | INKSPD3ak, rf.txt |
| Q8_0 8-bit stream at 9-16 entries beside the stream to 8 (`routed_stream<Q8_0, 8, 16>`, as the K-types) | lost to the narrow tile | 171 to 203 us gate-up, 93 to 102 down | INKSPD3ak, rs.txt |
| Next word's LDS reads one word ahead in the tile | 3 waves already hide them | 16-bit -1%, 8-bit within noise, 88 VGPRs | INKSPD3ab res_g |

The Q8_0 8-bit routed tile (`llmx_q8_0_routed_tile8`, Inkling-2-Mini tw2 shapes, one MI50, INKSPD3ak) is bound by VALU issue, with LDS a near co-limit.
A step of its loop issues 775 VALU (512 v_dot4, 64 each of cvt, mul and fmac for the block scales) and 72 ds_read_b128 at 84 VGPRs, 3 waves: 3100 SIMD cycles against about 2300 CU cycles of LDS.
Cutting a third of the activation reads (a wrong-math probe) left gate-up at 2067 against 2054 us, and adding 128 VALU cost 11%; the 16-bit tile is the same shape, 691 VALU of which 512 dot2.
The dots and the bits-equal epilogue fma(wd * xd, float(isum), acc) are 91% of the step, so further gains need fewer staging VALU and fewer LDS reads together, or less wasted work (empty waves of a group's last 64 rows, workgroups that return at once).

The routed tile8 rotates a wave's row quarter by workgroup, runs two of a thread's four rows where a wave holds eight or fewer live rows, and drops the out-of-range selects of whole-block staging (INKSPD3an, INKSPD3ao, INKSPD3ap).
It builds at 78 VGPRs, was 83, and the bits are equal.
Microbenchmark, real24 sets, one MI50, 3 reps (gate-up / down, us): base 2010 / 1126, candidate 1981 / 1117 on the production kernels (-1.4% / -0.7%); the tile16 and mid16 builds are equal in bits and not slower.
Levers on d_tile8 (gate-up / down): ROT +0.5% / +0.5%, ROT+NOSEL -1.0% / -2.7%, TAILJ -1.0% / -1.8%, all three -1.75% / -3.05%, two workgroups a CU +11% / +15%, an extra 64 dot4 +6% / +3%.
The Q8_0 tile counts its k blocks in 32 bits (k32t): -3.1% / -3.5% on d_tile8, and on the production kernels gate-up 1987 to 1968 us and down 1140 to 1127 us (one card, 4 reps, hashes equal). CUDA keeps 64-bit counters, as 32 bits cost 2.6% of the 8B int8 prompt at 512 on an RTX 3090 (10 rounds).
Inkling-2-Mini Q8_0 --dtype int8 pp2048 on four cards, 3 interleaved rounds of 3 runs, host load 20-24: tw2 2438.6 to 2450.9 tok/s (+0.5%), tw4 3320.5 to 3329.0 (+0.3%), the candidate faster in every round, logits and generated ids equal at tw2 and tw4.
Null: blocks aligned to 36 bytes (no v_perm, the bound for split quant and scale planes) add nothing beyond k32t (gate-up 1989 against 1990 us), so the split-planes loader change is not pursued.
Prefetch ceiling: with every block of a row identical, skipping the loads saves 4.0% of gate-up (2017 to 1938 us) and 4.6% of down, bits equal, so memory latency is at most about 4%.
About 704 of 776 VALU a step are the dots and the epilogue, so about 9% is removable; the remaining prompt levers are each under 0.5% of pp2048.

The held RMS norm with its int8 twin ran 5 times above its byte floor at Inkling-2-Mini prompt shapes, and the twin alone 4 times (one MI50, rows x 2304, back-to-back medians).
Removal arms at 1024 rows (single-launch medians, us): `llmx_rms_norm_16_twin8_major` 162, the same with a row-major map 125, the map-free build 119, without a twin 52, a plain copy of the bytes 37, against a floor of 25 at 900 GB/s; `llmx_twin8_major` 121 and `llmx_twin8` 68.
So the limit is the twin rule a value a lane (5 + 4 LDS exchanges a value, byte stores) and the 16-wave block that holds two rows a compute unit, not the bytes; the major map's scattered 32-byte blocks add about 37 us.
Null: one wave a row holding 36 values a lane in the value-a-lane twin is slower, 193 against 143 us at 1024 rows and 140 against 68 at 512, its stores and the next value's loads waiting on one vmcnt.
Four consecutive values a lane with twin_four (8 lanes a block, one dword code store) keeps the bits: norm and twin 133 to 58 us at 1024 rows, 257 to 104 at 2048 and 58 to 34 at 512; at 4096 values 213 to 128 and 408 to 229; under about two rows a compute unit the held build stays faster (64 rows: 15.7 against 17.0).
A 64-thread block a row that streams the sum and reads the row again matches holding its values (58.2 against 58.7 us), so one build takes every width; 16 rows in a 1024-thread block lose (80.8). The twin alone four a lane: 99 to 54 us at 1024 rows, 189 to 92 at 2048.

### Open prefill headroom, ranked

Ranked by the largest stated payoff, with the evidence behind each; all but the first two are untried.
1. Inkling prefill from 553 tok/s (Vulkan, one card) toward the estimated 1100 (D:4277):
   tile attention on ROCm (inkgpu2/t8 building, I:2246), routed tiles from about 15% of f16 (int8 dot4 tiles, an opt-in, I:2306), F32 weights on the f16 tile family (I:2280),
   and a conv_ring row grid (339 to 50-80 us estimated, I:2279, I:2312).
2. Attention at depth, where it is 82-96% of a 30B pass at 16k and beyond (A:2935): the tile at 4.5-5 TFLOPS of 13.3 is a third of peak.
   Levers: a query group in one block, deeper keys a step and K/V staged once (A:21649), and a flash tile for QSA at about 1.2 TFLOPS (I:101).
3. K tiles at 55% of dot2 and 44% of dot4: the reachable limit is about 69% and 55-58%, and removing exposed staging bounds +15-19%.
   Leads: per-type tile height (Q6_K int8 at 128 rows +5-7% on big shapes, bits change) and a base-plus-32-bit-offset load.
4. CUDA prompts: a BF16 tensor-core tile (3454 against a 10279 target, I:654), the f16-class IMMA tile by byte planes (8B AWQ f16 pp512 704 to a 220-260 ms target, I:1228),
   a square tile for the 64-output qkv and down products (+8-10% estimated, I:607), and prompt attention on tensor cores (I:1096).
5. Non-matmul work in a prompt pass: gated_delta_rule 53 of 491 ms in a 3090 27B pp512 profile, matmul_rows_f32 at 595 against 60 us, and the per-pass dispatches fusions (I:611, D:4277).
6. Packed f16 FMA (v_pk_fma_f16) has the same 26.5 TFLOPS roof as dot2, so it offers no roof gain over the shipped f16 class; no source names it, and whether the compiler emits it anywhere is unverified.
   The only 2x over dot2 is int8 dot4, which stays an opt-in under docs/PRECISION.md.

## Tile push at decode: why the microbenchmark gain vanishes (2026-11-27)

Pushing a decode sum from inside the product as its tiles finish hid about half of the sum in the sums74 matbench, yet gave no tok/s in the model (Qwen3.6-27B Q8_0 --dtype int8 tg128: held push 72.96 against forced one-shot 73.07 at tw4, 46.13 both at tw2, a developer).
A developer tested four causes on MI50 quads, each with its own arm; times are p50 microseconds over 3 rounds of 92 iterations, the critical path being the last-arriving rank's own clock from its product start to its take end.

| Cause | Arm | Result | Verdict |
|---|---|---|---|
| Shape: the bench is prefill-like | read matbench cells | it already runs the decode shapes: one column, 5120 rows, Kloc 4352 (W4 down), 1536 (W4 o), 8704 (W2 down), 3072 (W2 o) | refuted |
| Tiles finish in one burst | per-tile done stamps, C16 | W4 down tiles end evenly from 7.2 to 38.1 us (quartiles 14.6/22.6/31.2) against a 40.5 us product; W4 o 4.8 to 25.8 | refuted |
| Peer skew | matbench without its start barrier, 0/5/10/25 us more on rank 3 | see the table below: the start barrier was the bench's error | confirmed |
| Sum off the critical path | in-model spin after every take, 2 to 16 us, all cards or one | 27B Q8_0 int8 tg128 p512 with a busy-wait of D us after every group sum (128 per token assumed, 64 layers, two sums each), 2 rounds of 3 runs: tw4 14.56 ms a token without spin, 14.47/14.80/15.34/15.26 at D 2/4/8/16 (A), 15.28 with 8 us on one card (O8); tw2 22.13 ms, 22.42/22.66 at 4/8 us, 22.97 with 8 us on one card | critical path: slope 0.48 at 4 us, 0.76 at 8 us (tw4), 0.52-0.57 at tw2, one card as costly as four |

matbench opens every iteration with a cross-card barrier, so all four ranks push at once, the worst case for the one-shot's link contention and the best for a push spread over the product.
In the model the ranks arrive staggered by their launches, the early ranks' pushes land while the last rank still computes, and only the last rank's push is on the critical path.
Without the barrier (sums92/mb.cpp, NOBAR=1) the critical path reads, in us:

| Shape | product alone | + one-shot | C16 (main's held push) | P16g480t (in-order walk) | one-shot cost | hidden C16 / walk |
|---|---|---|---|---|---|---|
| W4 down, barrier | 33.3 | 51.8 | 46.9 | 41.6 | 18.5 | 0.27 / 0.55 |
| W4 down, staggered | 33.3 | 44.8 | 46.6 | 41.4 | 11.5 | -0.15 / 0.29 |
| W4 o, barrier | 20.0 | 38.7 | 34.9 | 28.2 | 18.7 | 0.21 / 0.56 |
| W4 o, staggered | 20.0 | 31.7 | 34.9 | 27.8 | 11.7 | -0.27 / 0.33 |
| W2 down, staggered | 58.9 | 65.8 | 68.2 | 66.6 | 6.9 | -0.35 / -0.12 |
| W2 o, staggered | 26.6 | 33.8 | 37.3 | 33.0 | 7.2 | -0.49 / 0.11 |

Extra skew of 5, 10 or 25 us on one rank leaves these within 1 us: once the ranks are staggered at all, the last rank pays a lone push, about 11.5 us at W4 instead of 18.5 contended.
C16, the form main ships, slows the product by about 7 us at W4 (33.3 to 40.3) and saves less than that, so on the critical path it loses 1.8 us a down sum and 3.2 us an o_proj sum, which matches the model's null; at W2 every form loses.
The walk still hides 0.29-0.35 of a staggered sum, about 7 us a layer or +3% at tw4 by this bench, but its model prototype lost (68.6 against 72.5 tok/s, a developer), so something the bench does not hold costs it more in situ: the in-model spin shows what a late sum costs there. Spin of 8 us after each sum costs 6.1 us a sum at tw4 (slope 0.76) and 4.1 us at tw2, 8 us on a single card costs the same (5.6 us tw4, 6.5 us tw2), so every card waits for the latest one and the sum sits on the critical path with little slack (the first 2 us are absorbed, 16 us does not cost more than 8). The walk lost 6 us a sum (68.6 against 72.5 tok/s, 14.58 against 13.79 ms a token), the cost of an 8 us spin, so in situ it adds about that much to the last rank, as C16 does with its 7 us on the product, more than the 0.3 of a sum the bench says it hides; the data does not separate the product slowing from the take holding the stream. Host load was 20-27 during m1, S0 reads 68.7 against 72.5 earlier, and one round varies by 1-3 tok/s, which is 0.3 ms a token, the size of the 4 us effect, so only the 8 and 16 us slopes are firm

What would make overlap pay at decode: only the last rank's push matters, so the lever is a push that does not slow the product (C16's stores cost more than they hide) and a shorter lone push, not more overlap of the early ranks.
Prefill never reaches the in-product push: held push is taken only for the one-shot form (GpuCollective::summed), and prompt sums of 15.6k floats and more pick shares at tw4, so the microbenchmark's prompt-shape gains (sums75 p1: W4 tile push to owner 7797 against 10679 us at 2048 rows of down) are not claimed in the model.
A microbenchmark of a sum across cards starts its ranks as the model does, staggered by their launches, never behind a common barrier.
Sources: sums92 HANDOFF.md, out/k1.raw (barrier), out/k2.raw (staggered), out/m1.summary, an92.py; sums74, sums75, sums83.

## Measurement method (2026-11-23)

### Layout band and controls

In one translation unit, an unrelated edit moves the hot path: unused-function probes moved 0.6B prefill -1.34 / -0.5 / +2.52% and failed the advance rule once (`docs/benchmarks/layout-sensitivity-20260921/`).
The band depends on where the edit is: an end-of-file probe in cpu_backend.hpp moved -1.16 to +0.63%, a four-line edit in Tokenizer::decode -3.13 / -2.17 / -3.09%.
Those cells are in `docs/benchmarks/code-read-20260921/`; perturb the same file as the change, as the Principles of [AGENTS](../AGENTS.md) say.
Build identity alone moved 0.6B prefill -8.03% against -0.08% with both arms built from detached worktrees; build both arms the same way and record `--version`.
On a multi-card machine, run ABCCBA with a same-file layout control and treat a 1-4% move as inside the band (D:2177).

### Kernel placement in the ROCm modules (2026-12-14, branch perf/kernel-page-align on main bd8fc268e)

The GPU modules had a layout band of their own: removing one unused f32 build, `llmx_attention_terms_g3_512`, cost Qwen3-8B Q8_0 decode 0.9% on one MI50 with no instruction of any kernel it runs changed.
The module's symbol table and descriptors shrank, so `.text` and every f32 kernel moved 0xB00 bytes down, still on 256-byte boundaries; in a rocprofv3 kernel trace `llmx_rms_norm_16_twin8`, run twice a layer, went from 4.96 to 5.92-6.08 us a launch and `llmx_norm_rope_kv`, which then crossed a 4096-byte page, from 4.48 to 4.64 us.
The ROCm build since starts every kernel on its own page (docs/src/backends-gpu.md, Kernel placement), so a kernel's place within its page no longer depends on the others; the trace put the norm at 4.3-4.8 us in both aligned builds.
Qwen3-8B Q8_0, one MI50, int8, `bench --p 512 --n 128 --r 2`, five rotated rounds in one timing lane, tg128 median: main 88.36 tok/s, main without the build 87.59 (-0.87%), main aligned 88.97 (+0.69%), aligned without the build 88.97 (+0.69%); prompts 1354.8, 1354.6, 1355.5 and 1354.2 tok/s.
Alignment removes the shift within a page but does not narrow the general layout band: a control with one unused build added moved decode -0.58 to +0.53% against main over five cells unaligned and -0.29 to -0.74% against the aligned build over two.
On main 412e7f47b, five rotated rounds a cell (four for 27B), tg median, main against aligned: Qwen3-8B Q8_0 one card 88.09 and 88.56 (+0.53%), Inkling-2-Mini Q8_0 tw2 98.26 and 98.05 (-0.21%), Qwen3.8-27B Q8_0 tw2 49.07 and 49.13 (+0.12%).
The gfx906 code objects grow from 4.58 to 5.29 MB (f32), 12.54 to 14.10 (int16) and 11.80 to 13.58 (int16dot).

### Telling a small model's loss from its kernels' places (2026-12-24, main e712fd250, issue 2439)

Every kernel starts on a page of its own, yet which page still moves a very small model: Qwen3-0.6B Q8_0, `--dtype int8`, ROCm, one MI50, 1 user, 512-token prompt, 256-token reply, on main with nothing rebuilt and only the f32 module moved by whole pages:

| pages up | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| reply tok/s, median of 3 | 466.8 | 450.5 | 451.1 | 468.3 | 457.7 | 452.7 | 452.3 | 465.9 |

The int16dot module moved 1 to 3 pages gives 460.1, 452.0 and 461.6, and prompts stay level.
Larger models hardly notice: Qwen3-8B Q8_0 86.8 to 87.9 and Qwen3.6-35B-A3B Q4_K_M 149.9 to 150.9 over 0 to 5 pages.
So a loss of up to 3.5% on Qwen3-0.6B says nothing about a change that adds, removes or resizes a kernel of a ROCm module until main has been read at the change's places:

1. `python tools/rocm_module_layout.py compare MAIN CHANGE KERNEL...` over the kernels the step launches gives the addresses of their code and descriptors in both programs and whether their code is the same.
   "Same but for distances to constants" says nothing of the constants themselves, which it does not compare: a table the change edits shows only in its source.
   A kernel whose code differs is a candidate that no control here clears.
   A run of each with `AMD_LOG_LEVEL=4` prints the launches, whose kernels, grids and packet headers must match too.
2. `graft MAIN OUT CHANGE MODULE...` gives main's host code with the change's own modules, so every kernel's code and descriptor lies as in the change, and the kernels main lacks are never launched.
   It names every kernel whose code or descriptor differs from main's: where the run launches one, OUT carries that kernel's change too and is no control.
   Its greedy text must equal main's.
3. Main, OUT and the change run in turn in one timing lane, five rounds, with the prediction written down first: OUT against main is what the places cost, and a change behind OUT has a cost in its host code.

`shift` moves main's own module by whole pages and is for sweeps like the table above.
It is no exact control for a change: a change moves the code by whole pages but the descriptors by the growth of the symbol table before them, 2176 bytes in the case below.
The place of the launched kernels' descriptors cost nothing, alone or with the module's size (below); what else the two differ by is not measured.

The change that called for this adds kernels for streamed experts, which Qwen3-0.6B never launches, and moved the f32 module's kernels by one page (same setup, median of five; the first column is one run):

| program | reply tok/s | with four small kernels packed |
|---|---|---|
| main | 467.2 | 484.0 |
| main, f32 module one page up | 451.3 | 473.0 |
| main's host code, the change's f32 module (`graft`) | 451.2 | not run |
| the change | 451.4 | 472.1 |

The change is level with `graft`, so its host code costs nothing here and the whole loss is its kernels' places; prompts are level in all four (15627 to 15693).
It also changes four kernels of that module, which `graft` names and this model never launches.

An unused kernel added to the same file gave 452.0 and is a fair control of the band, but it moves the kernels by its own number of pages, two there, so it does not lie where the change does.
The shifted main here has the change's code addresses and not its descriptors', which moved by 2176 bytes.

**Packing these four is no control.** The last column has `llmx_rms_norm_16_twin8`, `llmx_norm_rope_kv`, `llmx_attention_vec` and `llmx_silu_mul_twin8` copied to one 16 KB block (`place`) at the same address in every program, and main still loses 11 tok/s when the rest of its module moves by a page.

**No remedy was built.** The four packed gain 3.6% on Qwen3-0.6B where the modules lie as main has them, but 475.9 to 477.6 once the int16dot module moves by 1 to 3 pages, and 0.8 to 1.4% on Qwen3-8B Q8_0 (86.6 to between 87.3 and 87.8).
The theory behind it, small kernels evicting each other from shared sets of the instruction cache, failed its frozen predictions here, where the step it was calculated for lacked a kernel (The missing kernel, below): a pack made to share 37 sets still gave 479.4 on Qwen3-0.6B where at most 473 was predicted, and both packs made to collide gained on Qwen3-8B as the good ones did.
Read with rocprofv3 (SQ events 270 to 273, which its table lacks for gfx906 and an extra counter file adds), the norm misses 16 lines a launch in every placement; launches run one at a time there and seem to start with a cold cache, so the counters cannot show one kernel evicting another.

**The code of the step's other three listed kernels has no part in it.** With those four packed, so that their code stands still, a page up of the f32 module still moves every descriptor and the code of the step's few other f32 kernels (`llmx_gather_q8_0`, `llmx_gather`, `llmx_copy_host`), and makes the module a page larger.
`place` moves that code alone (same setup, median of five, prediction written down first):

| main, four packed | reply tok/s | reply tok/s, fixed ids |
|---|---|---|
| as it is | 484.5 | 507.9 |
| the f32 module one page up | 473.3 | 499.9 |
| one page up, the other three back at main's addresses | 472.9 | 498.4 |
| not moved, the other three a page up | 484.2 | 507.5 |

The free reply launches `llmx_argmax_slices` and `llmx_argmax_merge` once a step where the one on fixed ids launches `llmx_copy_host`; the two moved in the third row and not in the fourth, and the fixed ids, which never launch them, show the same.
`llmx_copy_host` is the module's last kernel and went to another address with the same low 20 bits in the fourth row.
The loss is 49 us a step, 0.19 us for each of its 253 launches (calculated), so it shows only where a step is about 2 ms long.
A second run took the page apart (same setup; free reply, median of five): the packed main gave 484.4 and one page up 472.6, with an empty page added behind the module and no address changed 483.7, and with the 14 descriptors of the kernels it launches a page up, the module's size kept, 483.7.
With both changed together it gave 484.1, in a run where the packed main gave 481.8 and one page up 472.5, so neither costs it, alone or together.

**The missing kernel (2026-12-26, the same main).** Past 512 positions every layer also runs `llmx_attention_vec_merge`, which the lists of launches, taken from short replies, did not show; it is not among the three above, and its place is what the page moved.
Same setup, kernels moved inside main's binary, median of five on two cards, bounds written down first; the misses a layer are calculated from the map of lines to sets as it was measured then:

| arm | misses a layer | reply tok/s, card 1 | reply tok/s, card 2 |
|---|---|---|---|
| main | 42 | 467.4 | 467.3 |
| main, f32 module a page up | 159 | 451.7 | 451.5 |
| four kernels packed | 2 | 484.3 | 483.8 |
| four packed, module a page up | 45 | 472.8 | 472.4 |
| the same, only the merge's code back | 2 | 483.7 | 483.2 |
| four packed, only the merge's code a page up | 45 | 475.6 | 474.7 |
| the five f32 kernels packed, module 0, 1 and 2 pages up | 0 | 487.2, 486.4, 487.6 | 486.4, 486.2, 487.1 |
| the Q8_0 products packed too, 0, 1 and 2 pages up | 0 | 487.0, 481.9, 487.4 | 486.8, 481.8, 487.2 |

Prompts are level in every arm.
The last row's middle arm is 1.1% below its neighbours on both cards while its reply on fixed ids is not, and its cause is not known, so the calculated misses are not the whole cause.
A list of a reply's kernels has to come from steps past 512 positions, and from steps, since a prompt of one token behind others takes a prompt's kernels.

**One block built into the modules (2026-12-27, PR 3172, not landed).** The ten kernels of a dense int8 Q8_0 reply step stood in one block a module; programs of main f4275474b and of the block, each also with one unrelated kernel in front of the f32 module; int8, one MI50, 1 user, 512 + 256 tokens, median of five rounds with the order reversed each round, equal greedy text, bounds written down first:

| model, card | | main | main + a kernel | block | block + a kernel |
|---|---|---|---|---|---|
| Qwen3-0.6B Q8_0, card 1 | reply tok/s | 451.8 | 452.2 | 485.5 | 487.3 |
| | prompt tok/s | 15973 | 15940 | 15968 | 15953 |
| Qwen3-0.6B Q8_0, card 2 | reply tok/s | 451.7 | 452.2 | 485.8 | 487.2 |
| | prompt tok/s | 15835 | 15795 | 15821 | 15763 |
| Qwen3-8B Q8_0, card 2 | reply tok/s | 87.09 | 86.51 | 87.58 | 87.61 |
| | prompt tok/s | 1328.6 | 1328.3 | 1328.2 | 1326.4 |

That main lies on a bad place: main's kernels have given 452 to 467 tok/s on the 0.6B by place alone, so the gain is the place and not a faster kernel.
Card 1 gave no result for the 8B, since main fell to 82.0 tok/s in one round with the card at 98 to 100 C.

**Why the block did not land: it moves the kernels of every other model (2026-12-28).** Qwen4-35B-A3B Q8_0, ROCm, `--dtype int8`, two MI50s at tensor width 2, 1 user, 1901 prompt and 1024 reply tokens, main f4275474b, 6 rounds in random order, equal ids in all runs, the rule written down first.
Every arm is main's or the block's program with code moved and no instruction changed; the last column is the median of the rounds' own differences, and a single kernel is copied whole megabytes further, which the arm of 256 pages shows to be level:

| arm | reply tok/s | against main |
|---|---|---|
| main, twice | 141.71, 141.72 | 0 |
| the block | 139.78 | -1.33% |
| the block, its f32 module one page up | 141.48 | -0.20% |
| the block, its f32 module 256 pages up | 139.96 | -1.29% |
| main with the block's f32 module | 142.64 | +0.69% |
| main with the block's int16dot module | 141.18 | -0.43% |
| main, only `llmx_q8_0_half8_1h2` at the block's place | 140.97 | -0.57% |
| the block, only `llmx_group_sum` a page up | 140.86 | -0.62% |
| the block, only `llmx_delta_step_row` a page up | 140.42 | -0.90% |
| the block, only `llmx_moe_step_route_j4_bf16` a page up | 139.99 | -1.23% |
| the block, the sparse attention layer's five kernels a page up | 140.02 | -1.16% |

- Prompts are level, 3601 to 3609 tok/s.
- The loss is the place of code, not the block's instructions, and it takes both modules: the block's f32 module alone gains 0.69%, its int16dot module alone loses 0.43%, and both together lose 1.33%, 1.6% below the sum of the two.
- 256 pages keep the low 20 bits of every address and change nothing, so the bits under 1 MB decide.
- `llmx_group_sum`'s place carries about two thirds of what the whole module's page gives back.
- One kernel moved alone costs 0.57%, so on the two models timed a step past the cache's 32 KB has no place that is safe to choose by hand, and a kernel put elsewhere in a module is timed on the large models too.

### A reply step larger than the instruction cache: no rule for its places (2026-12-28, issue 3756)

**No layout is chosen for Qwen3.6-35B-A3B.** One reply token runs 50.6 of its kernels' 81.9 KB of code on the IQ2_XXS file and 53.8 of 88.5 KB on the Q4_K_M file, against an instruction cache of 32 KB, and the map tried does not say which places are fast.
All on ROCm int8, one MI50, 1 user, program fd8b458c5c, greedy text equal in every arm.

An arm moves a whole module by 4 KB pages (`0+15` is the f32 module 15 pages up, `2+2` the int16dot module 2 up) or copies single kernels to other places (names).
Lines loaded are the card's own count over the whole reply, in thousands a token.

| arm | IQ2_XXS, tok/s | lines | arm | Q4_K_M, tok/s | lines |
|---|---|---|---|---|---|
| main | 114.91 | 214 | main | 150.60 and 150.30 | 299 |
| 0+15 | 116.07 (+1.0%) | - | 2+2 | 152.53 (+1.3%) | 312 |
| 0+16 | 115.89 (+0.9%) | 221 | 2+8 | 152.29 (+1.1%) | 294 |
| kernels in launch order, side by side | 115.61 (+0.6%) | - | kernels in launch order, side by side | 150.78 (+0.3%) | - |
| searched for few misses, two layouts | 113.90 and 112.47 (-0.9 and -2.1%) | 247 and 285 | searched for few misses, two layouts | 151.27 and 150.66 (+0.6 and +0.2%) | 319 and 325 |
| searched for many misses | 114.36 (-0.5%) | 163 | searched for many misses | 149.94 (-0.2%) | 270 |

IQ2_XXS is a median of 12 rounds, Q4_K_M of 8 against main's 150.30, and of 3 against main's 150.60 for its two shifts.
The two best shifts of each file were found by trying 10 to 13 arms, so their gain is not shown to be more than the luck of the pick.

- **The map fails here.** Kernels' lines laid into 256 sets of two, with the lines that really run found by a probe of every basic block, had to order the arms like the card's own count with a rank of 0.9, frozen before the run. It gives 0.95 on Qwen3-0.6B and 0.94 on Qwen3-8B, and -0.01 and 0.10 on the two 35B files.
- On the Q4_K_M file the card's own count does not order the speeds either (0.04; 0.76 on IQ2_XXS, 0.88 on both small models; looked at afterwards), but its arms lie so close together that this may be the speeds' own noise.
- **What reopens it:** speeds that can tell 0.5% apart, and then a map that holds on searched layouts.
- **A launch of few waves reaches few of the 24 instruction caches:** 16 waves reach 4, 32 reach 6, 64 about 10 and 128 about 15, from the lines a cold launch asks for over the lines it runs. A map that knows this gives the lines loaded within 8% in 17 of 20 arms, and 28 to 36% too few in three of the four layouts that were searched with the map for few misses (looked at afterwards).
- Traces of single launches did not settle where the time goes: copies that change no cache set moved the launches' sum by up to 5.6% of a token on the 35B files, against the 0.3% allowed.

A step of up to 32 KB is another case: with at most two lines in every set Qwen3-0.6B Q8_0 replies at 488.3 tok/s against 460.7 (8 rounds) and Qwen3-8B Q8_0 at 90.88 against 89.96 (12 rounds), measured with copied kernels; PR 3329 builds that placement.

### How many visits a kernel timing under 1% needs (2026-12-27, issue 2996, PR 3263)

The driver's load address is not the cause of the scatter between loads of one module file: one MI50, main's `int16dot` and `f32` modules, 16 loads of each at a time, three times over in each of two processes, every load timed in 40 visits of 100 launches in random order.

| kernel, launched in a warm row | us a launch | scatter of one visit (sd) | the load's own part (sd) | odd against even visits |
|---|---|---|---|---|
| `llmx_q8_0_rows16_2`, 1024 x 1024, 2 rows | 15.51, 15.51 | 1.39%, 1.35% | 0.14%, 0.12% | r 0.14, 0.14 |
| `llmx_rms_norm_16_twin16`, 2048 wide, 1 row | 13.27, 13.30 | 1.46%, 2.25% | none seen | r -0.19, -0.07 |

The scatter is the sd against the mean of the 16 loads of a turn, before the correction of rule 3, which adds 3% to it.
Every load lay at a multiple of 2 MB from its link address (192 loads, read through the ROCr loader extension), so the low 21 address bits come from the link alone and loading a file again cannot change them.
An earlier bench with launches spread over 24 loads gives, cold, a load part of 0.07% for rows of 4096 or more outputs, 0.28% for shorter rows and 0.68% for norms, beside 0.26%, 0.85% and 2.38% for one visit of 96 launches (calculated from its raw rounds).
All its processes used one shuffle seed: with three loads a cell the same arm was the slowest in 64 to 67% of the row rounds of two processes, chance 33%, and also when the modules were loaded in reverse, so its fixed launch order passed for a difference between loads.

The rule for a kernel timing:
1. Another shuffle seed for each process, and every arm visited once in each turn, in random order.
2. A visit is about 100 launches of one arm behind 20 that are not counted; its figure is taken against the mean of its turn.
3. With A arms in a turn, multiply the sd of a visit by sqrt(A / (A - 1)), since the turn's mean holds the arm itself: with two arms that doubles the visits, with 16 it adds 7%.
4. A difference counts from two standard errors on, the standard error being sd x sqrt(2 / visits), with the corrected sd of that very run.
   Visits an arm = 2 x (3.28 x sd / difference)^2 then find a true difference of that size in 9 of 10 runs, and with 2 in place of 3.28 in only half of them:

| true difference | sd 1.5%: 9 of 10 runs | half the runs | sd 2.25%: 9 of 10 runs | half the runs |
|---|---|---|---|---|
| 1% | 49 | 18 | 110 | 41 |
| 0.5% | 194 | 72 | 437 | 162 |
| 0.3% | 539 | 200 | 1212 | 450 |

5. At two standard errors about 1 cell in 20 passes by chance, so about 6 of 126 do: a cell picked from a sweep is confirmed in a run of its own.
6. One load an arm is enough: more loads of a file add nothing that more visits do not.
7. The link address is another matter and more visits do not remove it: the fused MoE step at a feed-forward width of 256, 1 row, reads 49.1 to 51.0 us over 16 places of two of its kernels with their code unchanged (one MI50, medians of four processes).
   A change that moves kernels is told from its places by the steps above (Telling a small model's loss from its kernels' places, above).

Not covered: other cards, other kernels in a warm row, and why the link address costs what it does.

### Contention

tools/ab_runner.py flags a pair when either arm's whole-run CPU exceeds the session median by 25%, never drops it, and advances on mean and median paired ratio at least 0.97 with baseline wins under the binomial 5% threshold.
Host load of 20-70 swamped 0.15-0.3 ms effects (37.5 vs 51.6 tok/s from a 1 s stall, D:665); wrap timed blocks in arc-cap.sh and log load, clocks and card activity in every arm.
Timing runs at default clocks; a 2 ms idle drops the next call 22%, so warm up and run sustained blocks.
A run timed right after a serve waits until the ended process's memory is free, read from the card's used memory (`mem_info_vram_used`).
Qwen3-0.6B Q8_0 under Vulkan on one MI50 decoded 1.5 to 1.75% slower while the card still held it, about the first quarter of a 1024-token reply, and level after: 342.90 tok/s alone, 342.13 after a serve ended by SIGTERM and 342.24 after a killed one (medians of 10, 2026-12-30, main 97d6dad42e; ROCm was not measured).
On the maintainers' machine the timing cores 12-15 are SMT siblings of cores 4-7, so load on cores 0-11 reaches a timed run: 27B Q8_0 int8 tg256 at tw4 fell from 71.58-71.79 tok/s quiet to 68.22 under eight nice-19 compiles, as host issue per token rose from 9.3 to 14.1 ms (sums97, D:18041).

### Microbenchmark harnesses

In the tree:
- llmx-backend-rocm-test rates: decode GB/s and hash by weight type;
- llmx-backend-vulkan-test with --decode-rates and --decode-columns;
- llmx-moe-kernel-bench (tools/moe_kernel_bench.cpp) and tools/decode_probe.cpp;
- tools/sums_vs_reference.py for llmx sums against RCCL, and tools/ab_runner.py for paired end-to-end arms.

On the maintainers' machine, as records:
- keff rw*.hip arms with mk*.py, go*.sh and a predeclared rule*.txt; keff1 r.sh and vgt.sh (VGPR, LDS, scratch);
- bypass20/23/25 mb1, mb2 and mb4a.hip (read arms); bypass31 lp.cpp (launch floors); cuts27 hl2.sh (slope and intercept fit); cuts22 ds7 (code eviction);
- inkgpu13 mb/go.sh (routed planes with bitdiff); sums29 lk probe and limits2 kernel_sum_ceiling; vksum43 probe/dfloor.cpp;
- moebench1 go.sh rocm or vulkan: interleaved llmx and reference bench plus rocprofv3 kernel stats.
A microbenchmark compiles with the production flags of its target (gfx906: -DLLMX_DOT16): the held-stride arm built without it won 6-12% and lost 6% in replay (cuts4, cuts6).
Keep loads batched in a microbenchmark with one asm "+v" over all loaded registers; an empty memory clobber understated GB/s (D:513).

### Profiling

ROCm: the rocm-perfetto-profile skill, rocprofv3 kernel traces written as Perfetto files.
rocprofv3 adds about 45 us a dispatch (fuse12) and dense Q8_0 read 14 ms traced vs 11.65 untraced (A:17430): time from untraced runs, attribute from traces.
In containers rocprofv3 needs libdw and a writable working directory (AGENT-RULES).
Vulkan: the vulkan-radv-profile skill, GPU timestamps, RADV shader statistics and RGP instruction traces; timestamps inflate small dispatches.
CPU: the cpu-perf-profile skill, process-scoped perf with the exact binary's disassembly.
Device ticks: s_memrealtime is 25 MHz on the MI50; a hop printed as 0.43 us was 1.70-1.75.
Stamps behind s_waitcnt vmcnt(0) charge the load drain to the body (A:27056).

## Open headroom (2026-11-23)

| Kernel | Model, quant | Device | Now | Source |
|---|---|---|---|---|
| q4_k_rows16_1 | Qwen3.6-35B-A3B Q4_K_M | 1 MI50 ROCm | 195 GB/s, 19% of 1024; 3.31 ms a token | moebench1 |
| q4_k_routed16 | same | same | 206 GB/s, 20%; 2.29 ms | moebench1 |
| q6_k_rows16_1 (lm head) | same | same | 302 GB/s, 29%; 2.09 ms | moebench1 |
| q6_k_routed16 | same | same | 168 GB/s, 16%; 0.82 ms | moebench1 |
| q8_0_routed16 | Inkling-2-Mini Q8_0 | MI50 | about 33%, 9.8 ms a token; microbench 625 GB/s at nin 2304 | inkgpu7, inkgpu13 |
| q4_k / q6_k rows, decode | Qwen3.6-27B Q4_K_M | 1 MI50 ROCm | tg 20.6 tok/s, 42 ms of kernels vs a 20 ms floor | keff1 |
| q4_k_tile16 prefill | same | same | pp512 208 tok/s at keff1; the tile read 46-55% of dot2 peak in later counters (Prefill: the compute side, above) | keff1 |
| q8_0_half8_1h5 gate+up | 27B Q8_0 int8 tw4 | 4 MI50 ROCm | 764 GB/s (best call 829); 1h5p 635 | cuts38, cuts39 |
| All products | same | same | 755 GB/s, 9.01 ms vs 7.66 ms as one stream | cuts14 |
| 9-column Q8_0 decode | 5120x5120 | MI50 ROCm | 0.77 of main through the 11-column build | keff50 |
| BF16 prompt rows | 0.6B BF16 | RTX 3090 | pp512 3454 tok/s against a 10279 target | cuda128, cuda129 |

End to end on moebench1 llmx leads the reference (ROCm pp512 1445 vs 895, tg128 72.0 vs 40.4; Vulkan 1296 vs 863, 86.1 vs 56.9), so this headroom is against the device, not a competitor.

Hypotheses, ranked by stated payoff:
1. K-quant rows and routed kernels are VALU and occupancy bound (keff1, inkgpu8): one wave a SIMD at 206-249 VGPRs leaves far less than the 15-30 KB a CU in flight; byte planes, LDS-staged columns and twin half-sums, under 128 VGPRs.
2. Dispatch count on Inkling: 2261-2454 dispatches a pass at about 4 us device floor; fusing chains toward 500-1400 is estimated at 4-7 ms a pass (I: aa4b2022).
3. Host recording at tensor width 2: 32.6 vs 24.9 ms a pass from recording members in turn; per-member threads estimated at -8 ms a pass (inkgpu12).
4. Held Q8_0 gap is a per-launch intercept, about 0.84 ms a token: kernel code 0.65, x reload 0.42 (cuts27, bypass25); merge launches or cap the grid near 120 blocks with x loaded once.
5. Code fetch after a weight stream for other long kernels (rms_norm twins, attention_vec_major, group_rms_norm): 0.3-0.6 ms a token by the delta_step precedent (cuts22).
6. Planes ported to prepare_matrix and routed MoE: nin 2304 73 to 60-65 us estimated (keff36).
7. Vulkan range-based hazard tracking for a barrier a dispatch: about 1 ms a token estimated.
8. Pre-enqueue token N+1 with a device argmax: 0.5-1.5 ms a token (bypass27).
9. moe_step_down on the 27B drafter waits on load latency at its occupancy: about 7.6 KB of LDS caps a CU at 8 workgroups and Q5_K at 80 VGPR at 6; Q5_K at 64 VGPR or less is predicted at 47 to 35 ns a workgroup (dspine30 m9, untested).

## Vision encoder encode time, Inkling-2-Mini mmproj on one MI50 (2026-11-27, land/inkling6 8dcf6260)

Measured with `llmx-encode-image` `--repeat 4` on the same MI50 under the timing lock, each cell the median of four repeats after the first encode.

| Image (tokens) | ROCm gfx906 | Vulkan RADV | Source |
|---|---|---|---|
| 300x200 (40) | 62.7 ms | 51.4 ms | inkvis22/out/r-rocm, r-vk |
| 800x600 (300) | 978 ms | 196 ms | same |
| 1920x1080 (1296) | 12301 ms | 978 ms | same |

On ROCm, rocprofv3 (kernel trace, 827 dispatches, 12.28 s of kernels) puts 10.80 s in `llmx_attention_chunk` (23 calls, 470 ms each, about 0.23 TFLOPS against about 110 GFLOP a layer) and 1.38 s in `llmx_matmul_rows_bf16`; everything else is under 35 ms.
The non-causal call has 64-wide heads, so it misses the tile route (causal, head_dim 128 or 256) and the vector route and takes the one-row-per-block chunk kernel, which reads K and V from global memory once per query row with a quarter of its threads live in the value sum (src/backends/gpu/backend_core.hpp attend, kernels/f32.gpu attention_chunk; read through, not built).
The fix (2026-12-04, on main 451750ca8) is `attention_tile` under FULL for head_dim 64, `llmx_attention_tile64`, with the 256-key fold; 1080p stays at 3.32e-6 against HF (bound 9.37e-6), and rocprofv3 shows its 23 calls at 26.4 ms each in place of the chunk kernel's 470 ms.
Measured with `llmx-encode-image` at `--dtype auto` on one MI50, two rotated rounds of main, main again, the head and the head with a HALVES build (`_h`), each cell the mean of the two rounds' medians of four repeats; the host was loaded (load 36).

| Image (tokens) | main | main again | tile64 | tile64 with `_h` | tile64 / main |
|---|---|---|---|---|---|
| 300x200 (40) | 62.4 ms | 62.4 ms | 50.6 ms | 50.8 ms | 1.23x |
| 800x600 (300) | 973.3 ms | 998.4 ms | 379.7 ms | 379.6 ms | 2.56x |
| 1920x1080 (1296) | 12247.9 ms | 12247.0 ms | 2105.3 ms | 2115.4 ms | 5.82x |

The `_h` build showed no gain and the encoder's 1080p dispatches took the f32 staging's tile at `--dtype auto` anyway, so it was dropped; on gfx942 it spilled 14 VGPRs.
Compiled, the tile is 79 VGPRs and 20 KiB of shared memory a block on gfx906 (three waves a SIMD), 168 on gfx942 and 107 on gfx1151, with no spills, and every other kernel of the three targets has main's code.
The gap to Vulkan's 978 ms at 1080p (the table above, an older measurement) stays open; the hardware limit of this cell is not measured.
Vulkan 1080p is within its bound at 8.53e-6 of 9.37e-6, ROCm 4.38e-6, CPU 4.03e-6.
## Walking held build with dedicated takers (2026-11-27, branch sums83-take on main 6adeee63)

The pushing held Q8_0 build at four MI50s also takes the sum (`q8_0_half_walk`, docs/src/backends-gpu.md), so a decode sum in place launches nothing after the product.
Its first `kWalkTakers` blocks only take; the blocks after them are the held build's and push each tile as it completes.
The cause it removes is waiting: a member that arrives late at the take holds the whole group behind a separate take launch.
A skew arm (member 3 spins before each pushing build, test-only tree) shows it, Qwen3.6-27B Q8_0 `--dtype int8` tg128 tok/s at tw4 on renderD132-135:

| skew | main da500e81 | walk (claim counter) |
|---|---|---|
| 0 us | 70.53 | 68.75 |
| 25 us | 35.75 | 41.43 |
| 50 us | 23.66 | 29.68 |
| 100 us | 14.08 | 18.96 |

The first walk claimed row blocks and then take chunks from one counter, so a take block could hold a slot a row block needed and lost 2.5% with no skew.
Dedicated takers keep row blocks and take blocks apart; sweep of the taker count, 3 rounds tw4: main 69.66, T=1 67.17, T=2 72.23, T=4 72.21, T=8 70.69.
Two is chosen: four measured alike, one is too few to keep up with the tiles, eight takes slots from the rows.
Six interleaved rounds on the base da500e81: tw4 69.93 to 71.95 tok/s (+2.9%), tw2 45.88 to 45.79 (-0.2%, ranges overlap; tw2 is below `held_push_members` and runs main's path).
Generated ids are the same as main's at tw2 and tw4 (short and long prompt, n=128).
On main 6adeee63 (renderD132-135, 6 interleaved rounds, tg128 mean, gfx906 builds on the build host from detached worktrees):

| width | main 6adeee63 | walk 771dfde8 | change |
|---|---|---|---|
| tw4 | 70.83 (67.40-72.64) | 72.65 (69.92-73.91) | +2.6% |
| tw2 | 45.81 (45.49-45.95) | 45.65 (45.29-45.82) | -0.35% |

A layout control at tw2 (main plus an unused function appended to `collective_core.hpp`, 4 rounds) measured 45.93 against main's 45.92, so that file's band is under 0.1% and does not cover the tw2 delta; the change also adds four kernels to the int16 module, which the control does not perturb.

The f32 module, whose `llmx_group_sum` and `llmx_group_take` tw2 runs, was not layout-only: with `group_take_unit` a called function with an early return, the take loop gained a call and SGPR use rose from 88 to 90 on gfx906.
Forcing it inline with main's loop shape (a met flag, no early return) gives main's instructions modulo register renaming (SGPR 88, VGPR 48 against 47).
A layout control for the int16 module (main plus eight unused push-sized kernels in `int16.gpu`) measures the band the four added kernels can move.
Interleaved on main 6adeee63, renderD132-135, tg128 mean tok/s, gfx906 builds on the build host from detached worktrees:

| arm | tw2 (12 rounds) | tw4 (6 rounds) |
|---|---|---|
| main 6adeee63 | 45.917 | 72.05-72.68 |
| main plus unused kernels (layout control) | 46.043 (+0.27%) | not run |
| walk, called take (c0115d07) | 45.803 (-0.25%) | 72.69-73.79 (about +1.5%) |
| walk, inline take (landed) | 45.832 (-0.19%) | 73.07-74.27 (about +2.0%) |

The control moves tw2 by +0.27% with no executed change, so the band is at least that wide and the -0.19% dip of the landed form is layout; ids are the same as main's for both walk arms at tw2 and tw4 (n=128).

## Split one-shot roles (2026-11-28, branch products/sum-split-roles on c17a410d7)

A plain one-shot block pushes its rows and then takes its peers', so its take starts only after its own push; the split launches twice the blocks, the first half only pushing and the second only taking (docs/src/backends-gpu.md).
It reaches the 128 layer sums a token of a 27B qwen35 model at tw2, where `held_push_members` (3) keeps the pushing build off and no take is held; at tw4 those sums go through the walking held build instead.
Matbench on llmx's own sum kernels after a product (sums99 mb3/mb4, last rank's end over the product, us, 5120 floats):

| shape | one-shot | split | change |
|---|---|---|---|
| W2 o | 8.24 | 6.40-6.48 | -1.8 |
| W2 down | 8.24-8.32 | 6.40-6.48 | -1.8 |
| W4 o | 12.48 | 9.28 | -3.2 |
| W4 down | 12.40 | 9.12-9.20 | -3.2 |

Qwen3.6-27B Q8_0 `--dtype int8` tg128 tok/s, 6 interleaved rounds a take, gfx906 builds on the build host from detached worktrees:

| take | base c17a410d7 | layout control C | split off S0 | split S |
|---|---|---|---|---|
| tw2, renderD132-133, m2 | 45.84-45.89 | 46.06-46.09 | 45.85-45.88 | 46.19-46.22 |
| tw2, m1 | 45.81-45.84 | 46.08-46.14 | | 46.19-46.21 |
| tw4, renderD132-135, m1 | 73.49-74.21 | 73.87-74.83 | | 73.20-74.17 |

C adds one unused kernel to the f32 module and moved tw2 by +0.5% alone; S0 is S with the split forced off, the same GPU code object, and measures the base, so the split's own gain at tw2 is +0.33 tok/s (+0.7%), about 1.2 us a sum against the matbench's 1.8.
Taking the sum inside the next one-block norm loses: with the push and take on that one block, 0.8 to 4.4 us behind split plus norm; with wide push blocks and block 0 taking before the unchanged norm, 0.7 to 1.4 us ahead of split plus norm in matbench (one launch fewer), not integrated (sums104/mb, mb5.cpp).

## Microbenchmark translation (2026-11-28, branch kcal1/calibration on main 5cfe8cb1c)

How well a per-op microbenchmark at a model's real shapes predicts the model's own time, so kernel work can target a model no card holds.
Three figures per op and phase: a, the shape bench (`tools/shape_bench.cpp`, target `llmx-shape-bench`) device time a call times the calls a pass; b, the same kernel's time in `llmx bench --profile` on the real model; c, the pass time from `llmx bench` tok/s.
Phases: tg128 from an empty history (shape bench rows 1, context 64), pp512 (rows 512), pp2048 (four 512-row slices at contexts 0, 512, 1024 and 1536, as the model slices it; one 2048-row call picks `matmul_tile_q8_tall`, which the model never runs).
The shape bench groups layers by identical roles, shapes and types, rotates each cell over weight copies past a 256 MB ring and over 8 KV or state layers and 16 inputs, warms each cell for 200 ms of back-to-back calls and times at least 100 ms; `--untimed` gives wall time without timestamps (u).
Records: rig `kcal1/r2-V` (MI50 RADV, renderD136), `kcal1/out-R` (MI50 ROCm 7.2.1, first shape bench build: 50 calls, no long warmup), `kcal1/r97` (R9700, Windows AMD Vulkan driver, box contention not monitored), tables by `kcal1/analyze.py`.

### Pass sums, Qwen3 Q8_0, one device

| device | model | phase | sum a ms | sum b ms | b/a | c ms | c/sum(b) | c/u |
|---|---|---|---|---|---|---|---|---|
| MI50 RADV | 0.6B | tg128 | 2.77 | 2.05 | 0.74 | 2.76 (363 tok/s) | 1.34 | 0.95 |
| MI50 RADV | 0.6B | pp512 | 56.5 | 59.0 | 1.05 | 57.6 | 0.98 | 1.00 |
| MI50 RADV | 0.6B | pp2048 | 311.1 | 304.7 | 0.98 | 308.0 | 1.01 | 0.97 |
| MI50 RADV | 8B | tg128 | 12.68 | 12.23 | 0.96 | 13.66 (73.2 tok/s) | 1.12 | 1.04 |
| MI50 RADV | 8B | pp512 | 583.1 | 594.3 | 1.02 | 595.0 | 1.00 | 1.02 |
| MI50 RADV | 8B | pp2048 | 2520.7 | 2560.5 | 1.02 | 2560.9 | 1.00 | 1.01 |
| MI50 ROCm | 0.6B | tg128 | 4.01 | 4.03 | 1.00 | 2.53 (395 tok/s) | 0.63 | 1.00 |
| MI50 ROCm | 0.6B | pp512 | 54.2 | 55.2 | 1.02 | 53.7 | 0.97 | 1.01 |
| MI50 ROCm | 8B | tg128 | 15.45 | 16.13 | 1.04 | 13.48 (74.2 tok/s) | 0.84 | 1.01 |
| MI50 ROCm | 8B | pp512 | 556.2 | 571.8 | 1.03 | 567.9 | 0.99 | 1.02 |
| R9700 Vulkan | 0.6B | tg128 | 2.35 | 1.50 | 0.64 | 1.75 (571 tok/s) | 1.17 | 0.88 |
| R9700 Vulkan | 0.6B | pp512 | 43.6 | 51.0 | 1.17 | 40.5 | 0.79 | 0.89 |
| R9700 Vulkan | 0.6B | pp2048 | 211.2 | 215.6 | 1.02 | 214.4 | 0.99 | 0.98 |
| R9700 Vulkan | 8B | tg128 | 13.88 | 13.59 | 0.98 | 13.86 (72.2 tok/s) | 1.02 | 1.01 |
| R9700 Vulkan | 8B | pp512 | 481.6 | 491.9 | 1.02 | 481.7 | 0.98 | 1.00 |
| R9700 Vulkan | 8B | pp2048 | 2061.1 | 2077.1 | 1.01 | 2067.1 | 1.00 | 1.00 |

ROCm pp2048 rows of the first build ran one 2048-row call and are left out.

### Per op, against the prior

The prior was b/a 1.0-1.1 for weight products over 4 MB, 1.3-1.6 for small kernels, plus 2.4-4 us a dependent launch on ROCm.
- Weight products hold the prior everywhere: decode products 0.99 (MI50 RADV and R9700, 8B), 1.05-1.06 (MI50 ROCm); prompt tiles 1.00-1.03 on all three.
- Small decode kernels miss it the other way on Vulkan: alone they measure slower than in the model, attention_vec 0.62-0.88 and attention_merge 0.26-0.52, 0.6B products 0.73-0.83 (R9700, MI50 RADV), so a pass of small kernels is overpredicted by up to 1.5x (0.6B tg sum 0.64-0.74). On ROCm small kernels sit at 0.96-1.18.
- The cause is the clock, not the timestamps (rig `kcal1/clk`). Sampling `pp_dpm_sclk` every 28 ms, read-only, on renderD128 put the MI50 at 930 MHz in about 60% of samples during the isolated 0.6B decode cells, with short rises to 1725 MHz. Through `llmx bench` it stayed at 1725 MHz. A chain of small kernels on its own leaves the device idle enough for its power management to drop the clock; in the model the products between them keep it up.
- The start-stamp hypothesis (the TOP_OF_PIPE stamp counting queueing behind the predecessor) does not hold for ordered calls, because RADV emits the pending barrier's flush before the stamp. Its removal arm, a BOTTOM_OF_PIPE start stamp, was dropped before running: back-to-back BOTTOM stamps tile the timeline, so their sum equals the timed wall by construction.
- The stamps do overlap inside an unordered region. In the 27B `delta_step` cell, whose products run under `unordered(true)`, the stamp sum was 232 us a call against an untimed wall of 163 us. There the sum of kernel times in `--profile` double counts, and the untimed wall is the reading to use.
- The harness fix (redesigned by a developer): in a decode cell (rows 1), every call runs after repeats of a spacer, the pass's largest layer product other than the head and the routed step, as many as make the spacer three times the cell's own wall, so the device stays about 75% busy as between a model's products. Blocks of the spacer alone, as many spacer calls as the cell's block holds, are interleaved with the cell's and subtracted from its wall and, kernel by kernel, from its device time. Where the cell and the spacer share a kernel the difference is noisy and can go negative (27B ssm_out -12.86 us, R9700 8B attn_output -8.22 us with one spacer call); the head's kernels carry " head" and the small kernels' names differ from the spacer's, so those come out exact.
- With one spacer call, MI50 RADV small decode kernels came to b/a 1.04-1.14 (rms_norm 1.13 and 1.14, attention_vec 1.10 and 1.04 on 0.6B and 8B; 27B 0.98-1.08), from 0.26-0.88 alone; decode c/u 1.09 (0.6B), 1.06 (8B), 1.01 (27B). MI50 ROCm: c/u 0.97 on 0.6B and 8B. On the R9700 small kernels stayed at b/a 0.53-0.72 and c/u moved to 1.07 (0.6B) and 0.99 (8B), and a split of device time by position in the issue order missed the head on 0.6B, 8B and the Next-shaped file (dev 5.3, 57 and 13 us against walls of 235, 1042 and 822 us; right on 122B, 1288 against 1291 us), because a call's ops depend on what ran before it: the backend skips `quantize_x` while an input's 8-bit twin is current, a spacer that quantizes its own input displaces it, and the head then issues one op more than 16 back-to-back calls of it counted. The split by name above replaced it, and on the R9700 it puts the head right: 0.6B dev 226 against a wall of 229 us, 8B 967 against 1043. Names the spacer also issues still come out noisy there, the 0.6B spacer's `matmul_row_q8w` leaving -6 to -40 us in cells that run none, so a decode pass is read from untimed walls (c/u 1.02 on 0.6B, 0.99 on 8B) and per-name device time only for kernels the spacer does not issue. A single spacer did not hold the MI50 clock either (930 MHz in 2399 of 3060 samples over the whole run), so the repeats above replace it.
- The launch term: what the profile does not cover is c - sum(b), 0.7 ms a token on 0.6B RADV (277 dispatches, 2.5 us each) and 1.4 ms on 8B RADV (355, 4.0 us); on R9700 0.25 ms and 0.27 ms (0.7-0.9 us a dispatch).
- ROCm decode b is still high after a developer (`fix/profile-host-gaps`, b8895b125, in the base): b exceeds c by 19% on 8B and 59% on 0.6B, and only the first 4096 ops (about 11 tokens) are timed, so ROCm tg b/a and c/sum(b) above are not trusted. The untimed shape-bench wall is: c/u 1.00-1.01 on ROCm decode.
- Prompt passes: c/sum(b) 0.97-1.01 and c/u 0.97-1.02 on all three devices for 8B; one outlier, R9700 0.6B pp512 (b 51.0 against c 40.5), is a profile-run effect, not a kernel one.

Rule for targeting a model no card holds, from these: predict a pass from the first-K fit of the real graph (below), times the measured c/u where the shape route is used; use a for attribution and products (b/a 0.99-1.06), not for a decode token.

### First-K fits

`tools/gguf_layers.py` writes the first K layers with real weights; `llmx bench` on K = 4, 8 and 16 gives t(K) = fixed + K x slope from the two largest K, predicted at the full depth (rig `kcal1/fitk.py`).

| device | model | tg128 pred/full | pp512 pred/full | pp2048 pred/full | K=4 residual (tg) |
|---|---|---|---|---|---|
| MI50 RADV | Qwen3-8B Q8_0 | 1.075 (78.7 vs 73.2 tok/s, full arm at load 19-25; 1.001 interleaved, below) | 1.004 | 1.000 | -3.7% |
| MI50 RADV | Qwen3.6-27B MTP Q8_0 | 0.994 (23.6 vs 23.75) | 1.004 | 1.005 | -0.9% |
| R9700 Vulkan | Qwen3-8B Q8_0 | 0.996 (71.9 vs 72.17) | 0.995 | 0.996 | +0.4% |
| MI50 ROCm | Qwen3.6-27B MTP Q8_0 | 1.009 (22.9 vs 22.73) | 1.001 | 1.001 | +0.1% |
| MI50 ROCm | Qwen3.6-35B-A3B Q4_K_M | 1.020 (103.8 vs 101.76) | 0.986 | 0.994 | -1.5% |

The 8B tg miss on MI50 RADV was the full arm's host load, not the fit (an interleaved rerun): that full run locked at load 19-25 and read 73.20 +- 4.50 tok/s, while the same card and binary at load 12 read 77.56 +- 0.03. Rerun interleaved, full file, L16 and L8 in four rounds on renderD134 at load 16-20 (prompt 16, tg128, 3 runs a cell), the full file read 76.82-77.65 tok/s and each round's own 8/16 fit predicted it at 0.994-1.014 (mean 1.001). The 35B-A3B full arm locked at load 25 against 8-15 for its first-K arms, so its +3.2% likely shares the cause. Bands for first-K decode with both arms in one hold: +-1.5% dense (MI50 RADV, R9700), +-4% routed; a fit from K=4 and 8 reads 3-6% slow (8B 0.968, 35B 0.939), so the two largest K should be 8 and 16; prompt passes +-2%.
The 122B UD-Q8_K_XL file reads the same bytes a token in every layer (278.6 MiB, `kcal1/lbytes.py`), so its first layers stand for all; the 35B-A3B Q4_K_M first 8 read 3% more than its mean.

### Predictions for models no card holds

Layer split, one request: a pass is one card's first-K fit, t = fixed + layers x slope, plus the hand-over between cards fitted on Qwen3.6-35B-A3B Q4_K_M over 1, 2 and 3 cards (rig `kcal1/ls35`, `<work>/kcal6/pred.py`).
Decode adds a hop a card boundary: 0.26 ms on RADV with no one-off, 0.37 ms once plus 0.29 a boundary on ROCm.
A prompt pipelines across cards: 35B-A3B pp2048 on 1, 2 and 3 cards read 1265, 1926 and 2430 tok/s on RADV and 1561, 2516 and 2978 on ROCm, which T_n = (sqrt(T_1 / n) + sqrt((n - 1) f))^2 fits with a hand-over term f per boundary; f is measured at 2 and 3 cards and carried to 6 as a/n + h with a scaled by 48/40 layers.
Tensor width 2 scales the one-card pass by the measured 35B-A3B Q4_K_M ratio of width 2 to one card on the same backend and phase (rig `kcal1/tw35`): RADV tg 132.1 to 106.2 tok/s, pp512 1320 to 1934, pp2048 1265 to 1872; ROCm tg 102.5 to 117.0, pp512 1473 to 1952, pp2048 1561 to 2490.
A model splits by width only where the width divides its KV heads or is a multiple of them and leaves whole quant blocks (TENSOR-SPLIT.md), so the Next-shaped Q4_K_M file and 122B (2 KV heads each) take width 2, and the Vulkan backend on Windows forms no group, so the R9700 has no width rows.
Next-shaped: the 35B-A3B Q4_K_M layers with 512 experts, 10 used (`tools/gguf_layers.py --experts 512 --experts-used 10`), 48 layers, about 49 GB; 122B: Qwen3.5-122B-A10B UD-Q8_K_XL, 48 layers, 170.8 GB (3.51 GB a layer plus 2.35 GB).
Fits: MI50 Next from K = 8 and 16 (rig `kcal1/r2-V`, `kcal1/r2-R`), 122B from K = 4 and 6 (`kcal1/k122`, `kcal1/k122b`).
The R9700 Next fit uses the smaller K the link allowed (K = 4 and 8, `<work>/kcal7/r97j`), times the MI50 RADV ratio of its large-K to its small-K fit of the same file (Next tg 0.931, pp512 0.973, pp2048 0.969; 122B 0.971, 0.993, 0.949).

| model | device, cards, layout | tg128 tok/s | pp512 tok/s | pp2048 tok/s | band (tg / pp) |
|---|---|---|---|---|---|
| Next-shaped | 1 MI50 RADV (does not fit, per-card base) | 106.4 | 922 | 891 | |
| Next-shaped | 2 MI50 RADV, layer split | 103.5 | 1079 | 1413 | -6/+5% / +-8% |
| Next-shaped | 2 MI50 RADV, tensor width 2 | 85.5 | 1351 | 1318 | ratio only, no band |
| Next-shaped | 1 MI50 ROCm (does not fit, per-card base) | 81.3 | 970 | 1097 | |
| Next-shaped | 2 MI50 ROCm, layer split | 77.2 | 1451 | 1828 | -6/+5% / +-8% |
| Next-shaped | 2 MI50 ROCm, tensor width 2 | 92.8 | 1286 | 1749 | +-8% |
| Next-shaped | 1 R9700 (does not fit, per-card base) | 155.7 | 814 | 814 | |
| Next-shaped | 2 R9700, layer split (RADV hand-over as proxy) | 149.6 | 981* | 1304* | -10/+8% / -25/+10% |
| 122B | 1 MI50 RADV (per-card base) | 37.5 | 243 | 245 | |
| 122B | 6 MI50 RADV, layer split | 35.7 | 657* | 952* | -6/+5% / -25/+10% |
| 122B | 6 MI50 RADV, 3 groups of width 2 | 29.7* | 637* | 847* | ratio only, no band |
| 122B | 1 MI50 ROCm (per-card base) | 33.8 | 158 | 164 | |
| 122B | 6 MI50 ROCm, layer split | 31.8 | 563* | 669* | -6/+5% / -25/+10% |
| 122B | 6 MI50 ROCm, 3 groups of width 2 | 37.2* | 481* | 642* | +-25% |
| 122B | 1 R9700 (per-card base, from K = 2) | 35.4* | 428* | 432* | |
| 122B | 6 R9700, layer split (RADV hand-over as proxy) | 33.9* | 942* | 1481* | -12/+10% / -30/+15% |

Starred figures are extrapolated beyond what was measured: 6-card prompts from the 35B-A3B hand-over on at most 3 cards, groups of width 2 handing over between groups as single cards do (unmeasured), two R9700s from the MI50 RADV hand-over, since no second R9700 was in the box, and the R9700 122B pass from its K = 2 file alone, as the MI50 RADV full-depth fit times the R9700 to MI50 ratio at K = 2 (tg 1.057, pp512 0.569, pp2048 0.568), its K = 4 file still on the box link at 2-4 MB/s.
The bands follow the calibration: first-K decode +-1.5% dense and +-4% routed with matched host load (8B, 27B, 35B-A3B; on ROCm the 35B-A3B fit read 1.020, 0.986 and 0.994 of the full file and 27B 1.009, 1.001 and 1.001), prompt +-2%, widened by the layer-split hand-over, by the Next-shaped file standing in for Qwen3-Next's own weights, by the width ratio taken from another model (ROCm +-8% for the Next-shaped file, +-25% for 122B, whose groups hand over unmeasured; RADV no band, as Sums per tensor width (below) gives) and, on the R9700, by the small-K correction taken from the MI50.
ROCm decode of the routed 35B-A3B matches its shape-bench untimed wall at c/u 0.98, pp512 0.92 (`kcal1/moe-R` walls against `kcal1/r2-R`).

### Sums per tensor width

A developer's model of a width-w decode token, t(w) = F + M / w + S x s, with one cost s a sum fitted at width 2 on Qwen3.6-27B Q8_0, put width 4 on RADV at 54.7 tok/s against 41.39 measured.
27B refuses width 3 (4 KV heads, 16 delta-net groups), so the cost a sum is measured per width on synthetic qwen3 Q8_0 files instead, hidden 5120, 24 heads over 12 KV heads, ffn 17280, 2 and 8 layers, and 8 layers at ffn 8640 and 8448 to separate product scaling, at widths 1 to 4 on four MI50s (rig `kcal1/tw3`, `kcal1/tw3q`, generator `kcal1/syngen.py`, analysis `kcal1/syn.py`).
From the slope of the 8-layer file over the 2-layer one, two sums a layer, the effective cost s(w) = (slope(w) - slope(1) / w) / 2:

| backend | s(2) us | s(3) us | s(4) us | in-place sum of 5120 floats, w 2 / 3 / 4 |
|---|---|---|---|---|
| ROCm | 22.4 | 28.2 | 37.4 (the half-ffn file ran slower at width 4 than at 3, so not a cost) | 7 / 11 / 15 us |
| RADV | 76.6 | 89.7 | 100.2 | not printed |

On ROCm the product share scales as 1/w at widths 2 and 3 (the ffn pair gives 0.484 and 0.290), so s(w) is the sum and its wait on the slowest member, about three times the isolated sum. With S = 129 sums a token on 27B and F 2.29, M 41.70 ms from width 1 and 2, width 4 reads 57.0 tok/s at s(4) 37.4 us (-7.2% against 61.43 measured) and 64.1 at a constant 22.4 (+4.3%); the measured 16.28 ms implies 27.6 us a sum, so on ROCm a sum costs 22 to 37 us at widths 2 to 4, bracketed by one validation point, not fitted.
On RADV the products scale worse than 1/w (0.59 and 0.67 at width 2 from the two ffn pairs, taken in holds at host load 20-27 and 6, with 8-layer rounds 8% apart), and 27B's width 1 and 2 give F below zero, so the same model puts width 4 at 49.7 tok/s against 41.39 (+20%): the cost a sum growing with width explains about a third of that model's miss, and RADV has no fit yet, so its width rows quote the measured ratio with no band.

### Shape bench fixes for routed layers

- 35B-A3B gave empty files on RADV and the Next-shaped and 122B files "matrix outside its allocation" on the R9700: the shared expert's weights were freed when their cell was built, while `MoeShared` kept their raw buffer pointers (a backtrace under rocgdb on the CPU backend stopped in `CpuBackend::mat` from `moe_step`). They are now kept beside the cells.
- The 122B 512-row cells then ran out of the R9700's memory: the activation slots were sized by the experts used twice over (26 GB for 16 slots); they now hold one pick's rows per expert used, the shared expert's past them and the picks' down outputs.

### Expert down rows at tensor width two

The Qwen4-35B-A3B Q8_0 down projection reads 256 inputs on each rank.
Each input block takes four lanes. Eight blocks occupy half of a 64-lane
wave. The file reader can use the second half for another output row and
start the original reduction at distance 16, omitting only the addition of
the idle half's zeros. This requires no change to the stored weights.

On one MI50 the following replay used the first rank's layer 0 weights and
16 sets of eight expert IDs captured at P128 after 512 tokens. Activations
were synthetic signed 16-bit codes with a scale per block. Each of 60
rotated blocks timed 16 one-token calls per arm in a graph.

| Q8_0 down, 2048 outputs per expert | Median us per call | Wins against main |
| --- | ---: | ---: |
| Main, file rows | 22.715 | - |
| Main repeated | 22.710 | 34/60 |
| File reader rebuilt in the experiment | 22.475 | 54/60 |
| File rows, two outputs per wave using both halves | 10.205 | 60/60 |
| Same, signed low byte with correction | 10.110 | 59/60 |
| Packed rows, four outputs per wave with correction | 9.060 | 60/60 |
| Packed rows, eight outputs per wave with correction | 47.005 | 2/60 |

All 15 arms matched the 262,144 output floats bit for bit and passed the
guard checks. A CPU check reproduced 128 dots including the FMA and shuffle
order. CPU and I/O pressure reached 36% and 27% respectively. All samples
remain in the result. The first file variant retains the existing byte
planes. The small gap to the other file variant does not justify changing
that arithmetic. These are isolated kernel timings.

The llmx build emitted the same 588 instruction bytes as the measured
two-row kernel. Its generic reader retained all 2312 instruction bytes.
On another MI50 the integrated kernel replay took 12.305 us against
26.270, 26.350 and 26.375 us for the original, its repeat and a rebuilt
control. It won 42, 43 and 43 of the 50 paired blocks. All 262,144 outputs
matched, including checks with nonzero offsets and empty expert slots.
The machine had CPU and I/O pressure during this replay as well.

The two-MI50 model check used Qwen4-35B-A3B Q8_0, ROCm, tensor width
two, f16, host lookup, a 2048-token prompt and 128 generated tokens.
Each load ran three times. The arms ran in the order shown. Builds
55ef9fc28 and 9e6402490 used the same compiler and gfx906 target.

| Model speed (tok/s) | Main | Two halves | Two halves | Main | Mean change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prefill | 2427.91 | 2424.77 | 2426.55 | 2427.90 | -0.09% |
| Generation | 87.54 | 90.07 | 90.12 | 87.52 | +2.93% |
| Forced generation | 94.96 | 98.65 | 98.54 | 94.98 | +3.82% |

All 128 greedy IDs and graph counts matched. Both ranks ran the short
kernel during a separate 16-token profile and neither ran it with
`--kernels generic`. The two routed readers together took 5.91 and
5.97 ms against 7.32 and 7.33 ms on the generic path in the sampled
part of decode. The profile times exclude the operations beyond its cap.
CPU affinity held throughout the measured runs. All four loads saw high
host I/O pressure, with median 10-second pressure between 53 and 58%.
These development measurements compare against main only.
The later rebase on ba0aaef70 also records the plan row that launched
the reader. Its model comparison is a separate check.

For prompt groups of up to 16 entries on that same projection, the
file reader took 204.43 us, the packed reader 136.30 us and the packed
reader with two planes 134.50 us. Both packed versions won all 36 blocks
against all three file controls. All 1,013,760 active outputs matched,
including 186 independent CPU checks. I/O pressure reached 20.66%.

## Q8_0 routed prompt groups on MI50 (2026-12-03)

The 16-bit activation kernel visits each live expert entry separately. With the released Flash Q8 weights and two router captures, this reduced kernel time in all 68 comparisons across 17 instruction addresses. One captured table gave the following results on the compiled product kernel.

| Projection | Time reduction | Fewer vector ALU instructions | Fewer shared-memory instructions |
| --- | ---: | ---: | ---: |
| Gate/up | 6.94% | 23.95% | 30.84% |
| Down | 3.58% | 23.81% | 30.65% |

Wave and vector memory-read instruction counts matched main. Neither build spilled. The synthetic three-entry gate case took 0.22% longer and the four-entry down case took 0.94% longer. The thin kernel held 26.56% of summed sampled prefill device time on six cards for Flash Q8 and 1.07% on four for mixed Q4. The model and split matter when estimating the benefit. The [operator record](benchmarks/mi50-q8-live-entries-20261203.json) gives the main and candidate times and each hardware counter.

On the released Flash Q8 model, all six ranks ran the thin kernel.

| Six MI50s, layer split | Main | Single-entry loop | mx ROCm |
| --- | ---: | ---: | ---: |
| P256, tok/s | 908.43 | 915.36 | 481.64 |
| G64, tok/s | 38.27 | 38.62 | 39.40 |

Each llmx arm ran once with three warm repetitions. The earlier mx measurement used the same devices, CPU lane, token IDs and layer split. The host memory cap was 12 GiB for llmx and 18 GiB for mx. All runs used on-demand lookup storage and disabled drafting.

A separate unprofiled comparison ran the local Q8 shards on six MI50s. Both arms used U256, F16 activations and KV, the same layers and a verified host CPU mask. The two pairs ran in opposite orders, with four timed repetitions per process.

| Workload, tok/s | Baseline A | Candidate A | Candidate B | Baseline B | Mean change |
| --- | ---: | ---: | ---: | ---: | ---: |
| P256 | 899.58 | 912.59 | 916.21 | 906.75 | +1.24% |
| G64 | 41.18 | 41.51 | 42.05 | 40.84 | +1.88% |

Background compilers were active throughout, and mean host I/O wait over each invocation ranged from 9.72% to 25.38%. Every planned sample is included. This comparison timed llmx only. The earlier mx rates above belong to the separate profiled comparison.

## Keeping Q8_0's thin routed kernel inside its weight on MI50 (2026-12-30)

`llmx_q8_0_routed_thin16` loads a 34-byte block as nine words, which after the last block of an odd count ended two bytes past the row (issue 4135).
Every form below gives the base's bits.
Each was timed alone on one MI50 under ROCm at f16, 8 rounds against two runs of the base, at groups of 2 to 16 entries.
The four rejected forms were timed in other sessions than the last one, each beside its own runs of the base, so compare a row with the base and not with another row.
A cell counts as slower or faster past the larger of 1% and the distance between the base's two runs.

| form | slower than the base | faster |
|---|---|---|
| the ninth word read from the block's byte 30 | 12 of 16 cells, by 1.1 to 6.4% | none recorded |
| the ninth word read as a half word in an even block | 12 of 16 cells, by 1.1 to 7.8% | none recorded |
| the scale and the 32 quants from byte 2 loaded apart | 7 of 16 cells, all even counts, by 2.0 to 21.7% | the 4 cells of 65 blocks a row, by 2.0 to 3.9% |
| a second build with those loads for odd counts, the base's kernel for even ones | 3 of 24 cells, all even counts | 8 of the 12 cells of odd counts, by 1.1 to 3.9%, and one of an even count |
| every word aligned: a row that starts two bytes past a word is read from that word | none of 24 | 9 of the 12 cells of odd counts, by 1.7 to 10.4% |

The last form is in: one kernel, one line apart from the base's, and what CUDA had already.
Its nine words still take in the two bytes behind an odd row, but in a word that holds the row's last bytes, which no page border divides.
A row of an odd count at an odd index starts two bytes past a word, so the base read all its words misaligned there; that those reads cost the time is likely and was not measured.
The second build ran the base's own code in its 3 slower cells, so they are differences between runs of one kernel that 8 rounds did not even out; timing the base alone 128 times did not show their cause.

## Routed decode at Ergo expert shapes on MI50 (2026-12-15, main c07ef6d9f)

No kernel changed and no weights were downloaded. `llmx-shape-bench` (`llmx 0.3.0+gc07ef6d9f76d`, prebuilt ROCm and Vulkan) timed the routed-expert decode kernels on sparse qwen3moe headers with synthetic random weights at full size, on one MI50 (gfx906), ROCm 7.2.1, int8 activations, kernel timestamps. 16 rotating inputs give random top-8 picks over 256 experts.
Ergo has hidden 8192, 256 experts (8 active) and experts of 8192->4096 up and 4096->8192 down with no gate. At tensor width 2 a card holds half of every expert's rows and runs 8 experts of up 8192->2048 and down 2048->8192; the layer-split cells run the whole 4096-row experts. A gate+up launch of F rows reads the bytes and rows of an up of 2F rows, so the up is timed as that launch and the down is the real shape.
Each step's time is the bench's per-kernel device time, split between the up and down launches by a rocprofv3 trace; the profile sums agree with the bench within 0.4-8%. Floor = 3.3 us + bytes / 889 GB/s a launch (the measured MI50 read ceiling); bytes are the experts actually touched (8 at 1 row, about 57 at 8 rows) times the expert bytes, and "% floor" is floor time over measured time. Q8_0's layer-split down ran with 128 experts so the weights fit (about 52 touched at 8 rows), which is counted in its bytes.

Measured, tensor width 2 shapes, one MI50, ROCm int8:

| Type | bits | rows | up us | up GB/s | up % floor | down us | down GB/s | down % floor | VGPR up/down | scratch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q8_0 | 8.5 | 1 | 195.1 | 731 | 84 | 204.8 | 696 | 80 | 72/48 | 0 |
| Q8_0 | 8.5 | 8 | 1481.6 | 691 | 78 | 1468.3 | 697 | 79 | 72/48 | 0 |
| MXFP4 | 4.25 | 1 | 128.4 | 555 | 65 | 115.5 | 617 | 72 | 100 | 0 |
| MXFP4 | 4.25 | 8 | 867.2 | 590 | 67 | 868.7 | 589 | 67 | 100 | 0 |
| Q4_K | 4.5 | 1 | 128.2 | 589 | 69 | 129.8 | 582 | 68 | 64 | 0 |
| Q4_K | 4.5 | 8 | 848.9 | 638 | 72 | 1019.9 | 531 | 60 | 64 | 0 |
| Q3_K | 3.44 | 1 | 166.6 | 346 | 41 | 212.5 | 271 | 32 | 60 | 0 |
| Q3_K | 3.44 | 8 | 1248.1 | 332 | 38 | 1688.3 | 245 | 28 | 60 | 0 |
| Q2_K | 2.63 | 1 | 101.6 | 433 | 52 | 165.4 | 266 | 32 | 44 | 0 |
| Q2_K | 2.63 | 8 | 727.6 | 434 | 49 | 1329.9 | 238 | 27 | 44 | 0 |
| IQ3_S | 3.44 | 1 | 246.3 | 234 | 28 | 298.1 | 193 | 23 | 48 | 0 |
| IQ3_S | 3.44 | 8 | 1853.3 | 223 | 25 | 2338.4 | 177 | 20 | 48 | 0 |
| IQ3_XXS | 3.06 | 1 | 228.0 | 225 | 27 | 280.5 | 183 | 22 | 44 | 0 |
| IQ3_XXS | 3.06 | 8 | 1705.5 | 216 | 25 | 2194.3 | 168 | 19 | 44 | 0 |
| IQ2_S | 2.56 | 1 | 208.3 | 206 | 25 | 254.7 | 169 | 20 | 40 | 0 |
| IQ2_S | 2.56 | 8 | 1514.5 | 204 | 23 | 2026.2 | 152 | 17 | 40 | 0 |
| IQ2_XS | 2.31 | 1 | 214.7 | 181 | 22 | 261.5 | 148 | 18 | 40 | 0 |
| IQ2_XS | 2.31 | 8 | 1597.5 | 174 | 20 | 2040.0 | 137 | 16 | 40 | 0 |
| IQ2_XXS | 2.06 | 1 | 214.9 | 161 | 20 | 261.5 | 132 | 16 | 40 | 0 |
| IQ2_XXS | 2.06 | 8 | 1600.2 | 155 | 18 | 2054.3 | 121 | 14 | 40 | 0 |
| IQ1_M | 1.75 | 1 | 263.4 | 111 | 14 | 328.0 | 90 | 11 | 56 | 0 |
| IQ1_S | 1.56 | 1 | 224.1 | 117 | 15 | 270.5 | 97 | 12 | 40 | 0 |
| IQ1_S | 1.56 | 8 | 1649.6 | 114 | 13 | 2124.1 | 89 | 10 | 40 | 0 |

The kernels are `q8_0_routed_half8` (up) and `q8_0_routed_half8_g2` (down) for Q8_0, `mxfp4_quad_routed8` for MXFP4, and the generic one-row `<type>_routed8` for every K and IQ type. No routed kernel spills or uses scratch. Rows 2 and 4 grow in a straight line between 1 and 8. The layer split gives the same percentages within a few points, about 2-5 points higher on the down.
The down projection of Q2_K, Q3_K and the IQ types is 25-60% slower per byte than the up. Verify at 8 rows costs about 7 times one row for every type, since each (row, pick) pair reads its expert again; with uniform routing 8 rows touch about 57 of 256 experts.

One Ergo MoE layer at tensor width 2 per card, rows 1 (measured). "Rest" is the rest of the step: the F32 router product (25 us), the route (18.6), the input quantization (8.3), the activation (9.7) and the weighted sum (10.7), measured on IQ2_XXS.

| Type | up us | down us | rest of step us | layer us | 63 MoE layers ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q8_0 | 195.1 | 204.8 | 83.1 | 482.9 | 30.4 |
| MXFP4 | 128.4 | 115.5 | 72.0 | 315.9 | 19.9 |
| Q4_K | 128.2 | 129.8 | 72.4 | 330.4 | 20.8 |
| Q3_K | 166.6 | 212.5 | 72.5 | 451.5 | 28.5 |
| Q2_K | 101.6 | 165.4 | 71.7 | 338.7 | 21.3 |
| IQ2_XXS | 214.9 | 261.5 | 72.5 | 548.9 | 34.6 |
| IQ2_XS | 214.7 | 261.5 | 71.3 | 547.5 | 34.5 |
| IQ2_S | 208.3 | 254.7 | 71.4 | 534.3 | 33.7 |
| IQ3_XXS | 228.0 | 280.5 | 72.9 | 581.4 | 36.6 |
| IQ1_M | 263.4 | 328.0 | 71.5 | 662.9 | 41.8 |

Limiter (measured, hardware counters, IQ2_XXS up, 8192->2048 x 8 experts, rows 1): VALUBusy 87.6%, MemUnitBusy 88.8%, MemUnitStalled 0.27%, FETCH_SIZE 34.6 MB equal to the weight bytes, and 17.2M VALU, 1.31M VMEM and 2.8M SALU wave-instructions a launch. The vector ALU and the memory unit are both busy and the memory unit is almost never stalled, so the low-bit kernels are bound by decode instructions and the number of small loads, not by HBM. Removal arms (a kernel copy with the decode removed) were not run.
Counters of the other types, rocprofv3, one MI50, int8, rows 1 unless said ("up" is the 8192->2048 launch, "down" the 2048->8192 one, told apart by grid size; instruction columns are wave-instructions per launch):

| Type | rows | launch | VALUBusy % | MemUnitBusy % | MemUnitStalled % | VALU instr | VMEM reads | SALU instr |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q8_0 | 1 | up | 35 | 83 | 0.9 | 3.3M | 0.16M | 0.9M |
| Q8_0 | 1 | down | 37 | 90 | 2.2 | 12.9M | 1.05M | 5.2M |
| Q8_0 | 8 | up | 37 | 91 | 0.8 | 26.6M | 1.25M | 7.5M |
| Q8_0 | 8 | down | 37 | 92 | 2.1 | 103.5M | 8.39M | 41.9M |
| MXFP4 | 1 | up | 58 | 75 | 0.4 | 7.2M | 0.08M | 0.2M |
| MXFP4 | 1 | down | 61 | 34 | 0.3 | 6.0M | 0.06M | 0.6M |
| Q4_K | 1 | up | 56 | 71 | 0.7 | 6.6M | 0.26M | 1.6M |
| Q4_K | 1 | down | 69 | 49 | 0.9 | 7.1M | 0.19M | 4.4M |
| Q3_K | 1 | up | 65 | 91 | 1.0 | 10.0M | 0.79M | 2.3M |
| Q3_K | 1 | down | 71 | 63 | 1.3 | 12.3M | 0.59M | 8.6M |
| Q2_K | 1 | up | 80 | 64 | 0.6 | 7.5M | 0.52M | 2.3M |
| Q2_K | 1 | down | 77 | 44 | 1.2 | 10.2M | 0.38M | 8.6M |
| Q2_K | 8 | up | 92 | 73 | 0.7 | 59.9M | 4.19M | 18.0M |
| Q2_K | 8 | down | 83 | 47 | 1.3 | 80.7M | 2.96M | 68.6M |
| IQ3_S | 1 | up | 84 | 93 | 0.4 | 19.1M | 2.10M | 2.8M |
| IQ3_S | 1 | down | 86 | 84 | 0.8 | 18.4M | 1.49M | 9.1M |
| IQ3_XXS | 1 | up | 87 | 92 | 0.3 | 18.0M | 1.57M | 2.8M |
| IQ3_XXS | 1 | down | 88 | 77 | 0.8 | 18.3M | 1.18M | 9.1M |
| IQ2_S | 1 | up | 81 | 89 | 0.4 | 15.8M | 1.83M | 2.8M |
| IQ2_S | 1 | down | 84 | 77 | 1.1 | 16.6M | 1.39M | 9.1M |
| IQ2_XS | 1 | up | 88 | 88 | 0.2 | 17.2M | 1.31M | 2.8M |
| IQ2_XS | 1 | down | 90 | 77 | 0.9 | 17.7M | 0.98M | 9.1M |
| IQ2_XXS | 1 | up | 88 | 89 | 0.3 | 17.2M | 1.31M | 2.8M |
| IQ2_XXS | 1 | down | 90 | 78 | 1.0 | 17.0M | 0.93M | 9.1M |
| IQ2_XXS | 8 | up | 97 | 95 | 0.3 | 137.6M | 10.49M | 22.4M |
| IQ2_XXS | 8 | down | 95 | 82 | 1.0 | 135.0M | 7.34M | 72.3M |
| IQ1_M | 1 | up | 81 | 84 | 0.3 | 20.9M | 1.31M | 2.8M |
| IQ1_M | 1 | down | 79 | 66 | 0.8 | 20.2M | 0.95M | 9.2M |
| IQ1_S | 1 | up | 86 | 87 | 0.4 | 18.5M | 1.31M | 2.8M |
| IQ1_S | 1 | down | 88 | 77 | 0.9 | 18.2M | 0.95M | 9.0M |

Which unit limits each type is a judgement read from these counters, not a removal-arm result. IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S: vector instruction issue, VALUBusy 79-90% and MemUnitBusy 66-93% together with memory stall under 1.2%; the IQ3 types issue 20-60% more VMEM reads on up than IQ2_XXS. Q2_K: mostly vector instructions, with half the IQ2 types' VALU count. Q3_K: memory-request issue on up, mixed on down. Q4_K and MXFP4: neither unit saturated, which points at latency or occupancy (guessed). Q8_0: the memory unit, MemUnitBusy 83-92% with VALUBusy 35-37%. The down has 3 times the scalar instructions of the up for the IQ types (9.1M against 2.8M for IQ2_XXS), so its extra cost is per-row scalar setup and shorter rows. Only IQ2_XXS, Q2_K and Q8_0 have rows-8 counters.

A second int8 round of the same 12 types at rows 1 and 8, tensor width 2 up and down, same binary, differs from the first in layer time (up + down + rest) by at most 0.92% over all 24 cells (MXFP4 rows 1: 315.9 vs 318.8 us), with 19 of 24 cells within 0.3%. Single launches differ by at most 3.3% (MXFP4 up rows 1: 128.4 vs 132.6 us, the noisiest type) and every other up or down cell is within about 1%.

f16 activations, same shapes and method, per card (measured). int8 is the MI50 speed default and f16 is the exact-activation mode; the int8 column is that second round.

| Type | rows | up us | down us | rest us | layer us | 63 layers ms | int8 layer us (round b) | f16 / int8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q8_0 | 1 | 213.3 | 220.2 | 71.8 | 505.3 | 31.8 | 482.2 | 1.05 |
| Q8_0 | 8 | 1666.3 | 1666.2 | 141.4 | 3474.0 | 218.9 | 3085.5 | 1.13 |
| MXFP4 | 1 | 208.7 | 189.9 | 70.9 | 469.6 | 29.6 | 318.8 | 1.47 |
| MXFP4 | 8 | 1504.6 | 1505.4 | 139.5 | 3149.5 | 198.4 | 1889.3 | 1.67 |
| Q4_K | 1 | 141.8 | 150.2 | 69.7 | 361.7 | 22.8 | 329.2 | 1.10 |
| Q4_K | 8 | 1035.4 | 1234.1 | 140.1 | 2409.6 | 151.8 | 1996.5 | 1.21 |
| Q3_K | 1 | 181.5 | 238.1 | 70.8 | 490.3 | 30.9 | 450.7 | 1.09 |
| Q3_K | 8 | 1371.6 | 1914.7 | 141.9 | 3428.2 | 216.0 | 3079.4 | 1.11 |
| Q2_K | 1 | 120.4 | 202.5 | 69.4 | 392.3 | 24.7 | 338.6 | 1.16 |
| Q2_K | 8 | 874.8 | 1647.3 | 140.0 | 2662.1 | 167.7 | 2197.7 | 1.21 |
| IQ2_XXS | 1 | 255.0 | 317.8 | 71.3 | 644.1 | 40.6 | 548.6 | 1.17 |
| IQ2_XXS | 8 | 1910.6 | 2487.3 | 136.4 | 4534.4 | 285.7 | 3785.6 | 1.20 |
| IQ2_XS | 1 | 252.5 | 314.7 | 71.1 | 638.2 | 40.2 | 546.7 | 1.17 |
| IQ2_XS | 8 | 1888.9 | 2449.6 | 138.0 | 4476.4 | 282.0 | 3775.8 | 1.19 |
| IQ2_S | 1 | 240.1 | 303.6 | 71.4 | 615.2 | 38.8 | 535.4 | 1.15 |
| IQ2_S | 8 | 1772.5 | 2432.1 | 140.4 | 4345.0 | 273.7 | 3685.0 | 1.18 |
| IQ3_XXS | 1 | 262.1 | 327.3 | 72.4 | 661.9 | 41.7 | 579.9 | 1.14 |
| IQ3_XXS | 8 | 1970.7 | 2580.2 | 143.4 | 4694.3 | 295.7 | 4035.6 | 1.16 |
| IQ3_S | 1 | 276.1 | 342.7 | 72.8 | 691.5 | 43.6 | 617.0 | 1.12 |
| IQ3_S | 8 | 2092.7 | 2692.6 | 143.9 | 4929.2 | 310.5 | 4335.2 | 1.14 |
| IQ1_S | 1 | 262.5 | 323.9 | 71.1 | 657.5 | 41.4 | 567.2 | 1.16 |
| IQ1_S | 8 | 1943.2 | 2551.4 | 136.7 | 4631.4 | 291.8 | 3911.9 | 1.18 |
| IQ1_M | 1 | 299.3 | 379.5 | 71.2 | 750.0 | 47.3 | 663.1 | 1.13 |
| IQ1_M | 8 | 2242.9 | 2992.4 | 135.0 | 5370.3 | 338.3 | 4683.5 | 1.15 |

f16 is 5% to 17% slower than int8 at rows 1 for every type except MXFP4, which is 47% slower (cause not examined), and the ratios grow a little at rows 8. No type gets faster with f16, and the ranking of types is the same as int8.

Vulkan (RADV), same MI50, int8, rows 1 and 8, whole MoE step per launch (gate, up and down of a Qwen-style step, F rows each, F=2048), kernel timestamps, synthetic weights. The step has three matrices of 8192 x F per expert where Ergo has two per card at tensor width 2, so the Vulkan step is not the Ergo shape and the table is not scaled to it. "ROCm" is the up + down of the int8 table (round b).

| Type | rows | Vulkan step F=2048 us | routed kernels us | ROCm up+down us | Vulkan / ROCm |
| --- | ---: | ---: | ---: | ---: | ---: |
| MXFP4 | 1 | 466.4 | 431.5 | 247 | 1.16 |
| MXFP4 | 8 | 3456.5 | 3386.7 | 1747 | 1.29 |
| Q3_K | 1 | 1196.8 | 1162.1 | 378 | 2.05 |
| Q3_K | 8 | 9991.8 | 9924.2 | 2937 | 2.25 |
| Q2_K | 1 | 926.5 | 891.7 | 267 | 2.23 |
| Q2_K | 8 | 7133.9 | 7066.6 | 2057 | 2.29 |
| IQ2_XXS | 1 | 1308.7 | 1274.0 | 477 | 1.78 |
| IQ2_XXS | 8 | 10166.6 | 10099.5 | 3646 | 1.85 |
| IQ2_XS | 1 | 1158.2 | 1123.2 | 476 | 1.57 |
| IQ2_XS | 8 | 8973.6 | 8906.6 | 3636 | 1.63 |
| IQ2_S | 1 | 1351.5 | 1316.7 | 464 | 1.89 |
| IQ2_S | 8 | 10505.8 | 10439.1 | 3544 | 1.96 |
| IQ3_XXS | 1 | 1333.6 | 1298.9 | 507 | 1.71 |
| IQ3_XXS | 8 | 10366.1 | 10298.5 | 3896 | 1.76 |
| IQ3_S | 1 | 1016.7 | 981.9 | 544 | 1.20 |
| IQ3_S | 8 | 7926.3 | 7859.1 | 4196 | 1.25 |
| IQ1_S | 1 | 912.2 | 877.4 | 495 | 1.18 |
| IQ1_S | 8 | 6986.8 | 6919.8 | 3777 | 1.22 |
| IQ1_M | 1 | 948.8 | 914.2 | 591 | 1.03 |
| IQ1_M | 8 | 7279.4 | 7212.0 | 4546 | 1.06 |

On Vulkan every type reads its experts with a generic `matmul_row_<type>_dot_1col` kernel, one launch per expert pick, and the routed kernels are 94-98% of the step; the rest of the step is 35 us at rows 1 and 66-70 us at rows 8. Since the step carries three matrices where Ergo's shape has two, the ratio column overstates Vulkan's deficit by an unmeasured amount (a 2/3 scaling is a guess, so read it as about +-10%). Q8_0 and Q4_K run fused `moe_step_*` kernels whose time the script does not split out; their whole step at F=2048 is 304 us (Q8_0, rows 1), 2143 us (rows 8), 360 us (Q4_K, rows 1) and 2625 us (rows 8), including the rest of the step, so it is not comparable with the table. Q8_0's F=1024 step (324 us) is slower than its F=2048 step (304 us), which is unexplained. One cell is a measurement fault and is not used: MXFP4 rows 1 at F=4096 reads 252938 us against 466 us at F=2048.

## A sparse down projection for Ergo's Q8_0 feed-forward (2026-12-30, not built, PR 1400)

Ergo's feed-forward is down(relu(up x)^2), so the down product needs only the columns whose input is above zero.
PR 1400 stored the down matrices by column and read the fired columns alone; its gains came from a synthetic file whose routed experts were Q8_0 or MXFP4.
In the published file `naghs/Ergo-IQ2_XXS-GGUF` the routed experts are IQ2_XXS, which that path does not serve.
What is left for it is the Q8_0 `ffn_down_shexp` of 63 layers, 8192 x 8192 and 71.3 MB each, and layer 0's `ffn_down`, 285 MB.

The most it can give on that file, CALCULATED from the one whole pass that was timed (MEASURED 2026-12-15 on c019561ea: nine MI50s with layers 0 to 54 and a CPU stage with layers 55 to 63, ROCm, f16, 115 prompt tokens at 8.47 tok/s and 64 reply tokens at 0.93 tok/s, 1071 ms a token):

| phase | down products on the cards | whole pass | share if they cost nothing |
| --- | ---: | ---: | ---: |
| reply, one token | 5.9 ms at 696 GB/s | 1071 ms | 0.55% |
| prompt, 115 tokens | 77 ms | 13577 ms | 0.57% |

- 696 GB/s is the slower of the two one-row Q8_0 rates measured at Ergo's expert shapes (Routed decode at Ergo expert shapes on MI50, above). The share reaches 1% only below 386 GB/s.
- The prompt line takes the down product's part of the multiply-adds from PR 1400's own prompt rate, 4699.6 tok/s for 3 layers on two cards.
- The line set before the calculation was 1% of a pass, so the kernel was neither ported nor timed, and PR 1400 is closed.

How many inputs fire, MEASURED with HF's model on that file's weights, 192 tokens of two texts, mean over the layers of each band ([layers.tsv](benchmarks/ergo-firing-20261230/layers.tsv) has every layer):

| layers | shared expert | lowest to highest layer | routed experts |
| --- | ---: | ---: | ---: |
| 1-16 | 8.3% | 4.3-18.9% | 10.3% |
| 17-32 | 33.1% | 21.0-40.3% | 19.1% |
| 33-48 | 16.7% | 5.0-27.1% | 22.3% |
| 49-63 | 6.0% | 4.2-8.7% | 26.4% |
| 1-63 | 16.2% | 4.2-40.3% | 19.4% |

- Layer 0's dense feed-forward fires at 5.8%.
- The run ended at the output layer, whose size its reader refuses, so the logits were not compared with the saved HF ones: the count has not passed that check.
- PR 1400's kernel breaks even with the row kernel at about 17% for replies and 12% for prompts on Q8_0, and at 15% and 12% on MXFP4 (CALCULATED, a straight line through its two measured rates). By that it loses on 24 of the 63 shared experts, and on the routed experts of 47 layers for Q8_0 replies.

What would reopen it:
- A whole pass without the slow CPU stage. With every layer on cards a token is about 100 ms, the down products 6.9% of it, and the saving 2 to 4% (CALCULATED, with a guessed 36 to 72 ns a column and a guessed cost for the rest of the layer). The saving passes 1% once a measured token takes less than about 230 to 360 ms, which streaming the experts to the cards (issue 1294) could bring.
- A file with Q8_0 or MXFP4 routed experts, and then only with a kernel that still wins at 20 to 30% firing, since PR 1400's does not.

## Speed coverage matrix

Speed work on one cell, such as 27B Q8_0 decode on four MI50s under ROCm, says nothing about the other quants, shapes, backends and GPUs, and a slow cell there stays unseen until someone looks.
The matrix looks every night: `tools/speed_matrix.py run` times every storage type the quant registry decodes (`--type` of the shape bench, over the real headers of one model of each architecture the rig holds) at decode rows 1, 2, 4, 8 and 16 (run extent 1, as generated rows and verified drafts run; the shape bench's `--extent`), a 16-row prompt tail (extent context + 16, the tile path a prompt's last slice takes) and prompt rows 512 and 2048, and attention and the delta step at 4k, 16k and 64k of context, on every backend and GPU it is given.
Each cell is one TSV row: the kernels it took, its microseconds a call, its GB/s or T ops/s, and its score.
A ROCm cell takes the wall time, since ROCm's per-op stamps absorb host launch latency in decode (Measurement method, above); a Vulkan cell takes device time, or the wall where stamps overlap.

Scores, with the constants in `tools/speed_matrix.py` (proposed 2026-11-28, to be tuned against the first nights):
- Decode and tail products and routed steps: the fraction of the floor fit they reach, floor = a fixed cost for each launch the call makes (the bench's `dispatches`, two where the activations are quantized first) + its work (`work_us`), the larger of its bytes at the read ceiling and its products at the peak (`CEILINGS`: MI50 ROCm 3.3 us a launch and 889 GB/s, RADV 4.1 us a dependent launch and 805 GB/s, 26.5 T ops/s on both, R9700 618 GB/s; Radeon VII has no measured ceiling, so its cells alert only on drops); a routed step's work is its bytes alone.
  The 26.5 T peak is the f16 one, so it is lenient for a row kernel on the int8 dot, whose own peak is about twice that.
  At one row the bound is `FLOOR_WIDE` for Q8_0, F16, BF16 and F8_E4M3 and `FLOOR_PACKED` for the packed types, and at every row count `FLOOR_ROUTED` for routed steps.
  At 2 to 16 rows a product alerts past `LAUNCH_SLACK` fixed costs a launch plus the larger of its bytes at that bound and its products at `PROMPT_PEAK` of peak, so a tail is held to what a prompt is.
- Shape classes: rho is a call's work over its launches' fixed time; under 1 the call is `launch` bound, under 8 `mixed`, else `bound`, and the class names it, so a 0.6B, 8B, 27B or 35B shape is read in its own class.
  A launch-bound call of one row is not held to the floor fit, which its launches dominate: it alerts when its microseconds a launch past its bytes exceed `LAUNCH_SLACK` fixed costs.
- A decode product of another type that takes more than `Q8_RATIO_SLACK` times its floor's share of the same shape's Q8_0 time, launches included, which is the Q4/Q5/Q6 decode at 1.3x Q8_0 that bandwidth puts at 1.7-1.9x.
- Prompt products: the fraction of the device's f16 peak (`PROMPT_PEAK`); a glu counts gate and up.
- The head computes the last row only, so it is one cell, its one-row run.
- A cell's shape and scores are computed from its median time when a file is read, so an older night is scored by the current rules; a 16-row decode cell and the 16-row tail are two cells in every median, drop and comparison.
- Attention, the delta step and norms have no ceiling here, so they alert only on drops.
- Alerts are one line a stream, `covmat-TYPE-FAMILY-PHASE-BACKEND-GPU`, with its worst cell and how many cells fall short, at most 20 lines (`--limit`); a device whose identity matches no `tuned_devices` row in `backends/device_profile.hpp` runs on the profile defaults and alerts as `covmat-profile-BACKEND-GPU`, and `speed_matrix.py profiles` lists each device's row.
- A drop: slower than the median of the last `HISTORY` nights by more than `DROP` or `DROP_MAD` times their median deviation, on two nights running, so one slow night neither alerts nor rebases.

Where it runs: a nightly job on the maintainers' test machine, one single-card hold of at most 25 minutes per backend and model; the landing gate reruns the families a diff reaches (`speed_matrix.py families`) on base and head interleaved and fails on `compare`.
The `docs` component's `matrix` check fails a generated table older than 14 days or older than the last commit touching a kernel path it covers (`docs/TESTS.md`, Suite components), so the table below is regenerated by `speed_matrix.py table` at each landing that touches a kernel.
A decode cell (one row) runs behind a spacer and takes the wall net of the spacer's own blocks; under `NOISE_FIXED` launches that difference is noise (R9700 0.6B: -0.4 to 3.2 us for 2-4 MB products), so such cells are listed but not scored.
Synthetic blocks are random bytes whose halves are finite fp16, so a K-quant's sub-scales are random; the kernel column shows which path ran.

<!-- speed-matrix:begin -->

### Generated 2026-12-20 at main 2cd631222-covmat2,6d8944113

Generated by `python tools/speed_matrix.py table`; do not edit by hand. Each figure is the worst cell of its class: the percent of the floor fit (launch + bytes / read ceiling) for decode products and routed steps, the percent of peak for prompt products, and microseconds a call for attention, the delta step and norms.
Launch-bound decode classes give microseconds a launch past their work; ~ is a decode wall under the noise line; the file column is cells at the file's own types, in microseconds.
A dash is a class the run did not reach; R is a type the backend refused, E a run that failed.

#### rocm gfx906

| Class | Q8_0 | BF16 | F16 | F8_E4M3 | IQ1_M | IQ1_S | IQ2_S | IQ2_XS | IQ2_XXS | IQ3_S | IQ3_XXS | IQ4_NL | IQ4_XS | MXFP4 | NVFP4 | Q1_0 | Q2_0 | Q2_K | Q3_K | Q4_0 | Q4_1 | Q4_K | Q5_0 | Q5_1 | Q5_K | Q6_K | TQ1_0 | TQ2_0 | file |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| attention ctx 4k decode | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | 1379 |
| attention ctx 16k decode | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | 382 |
| attention ctx 64k decode | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | 1775 |
| attention ctx 16k prompt 512 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | 27856 |
| attention ctx 4k prompt 512 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | 7584 |
| attention ctx 64k prompt 512 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | 108922 |
| attention ctx 4k prompt 2048 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | 32587 |
| delta ctx 4k decode | 614 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | 765 | - | - | - | - | - | - | - | - | - | - | - |
| delta ctx 16k decode | 187 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| delta ctx 64k decode | 196 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| delta ctx 16k prompt 512 | 7171 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| delta ctx 4k prompt 512 | 7149 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | 8453 | - | - | - | - | - | - | - | - | - | - | - |
| delta ctx 64k prompt 512 | 7192 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| delta ctx 4k prompt 2048 | 27110 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | 32033 | - | - | - | - | - | - | - | - | - | - | - |
| norm rows 1 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | 15 |
| norm rows 2 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | 15 |
| norm rows 4 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | 15 |
| norm rows 8 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | 16 |
| norm rows 16 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | 18 |
| norm rows 512 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | 64 |
| norm rows 2048 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | 213 |
| product decode 1 bound | 52 | 66 | 47 | 19 | 8 | 8 | 14 | 12 | 11 | 18 | 16 | 26 | 23 | 30 | 22 | 11 | 14 | 20 | 21 | 34 | 42 | 39 | 36 | 40 | 46 | 40 | 2 | 10 | - |
| product decode 1 launch | 14.7 us/launch | - | 16.5 us/launch | 26.0 us/launch | 41.1 us/launch | 39.1 us/launch | 37.6 us/launch | 38.2 us/launch | 37.5 us/launch | 38.9 us/launch | 39.1 us/launch | 34.6 us/launch | 35.5 us/launch | 37.8 us/launch | 35.8 us/launch | 53.9 us/launch | 36.9 us/launch | 32.9 us/launch | 37.1 us/launch | 32.2 us/launch | 31.3 us/launch | 32.8 us/launch | 33.4 us/launch | 32.6 us/launch | 34.3 us/launch | 32.9 us/launch | 124.3 us/launch | 43.6 us/launch | - |
| product decode 1 mixed | 22 | 42 | 35 | 20 | 10 | 10 | 15 | 14 | 12 | 17 | 16 | 25 | 22 | 22 | 22 | 7 | 15 | 20 | 21 | 27 | 28 | 28 | 27 | 28 | 32 | 33 | 2 | 10 | - |
| product decode 2 bound | 62 | 39 | 39 | 6 | - | - | - | - | - | - | - | 31 | 27 | 32 | 26 | - | - | 24 | 27 | 26 | 31 | 39 | 31 | 31 | 44 | 43 | - | - | - |
| product decode 2 launch | 15.0 us/launch | - | - | 68.4 us/launch | 46.9 us/launch | 44.0 us/launch | 26.6 us/launch | 27.2 us/launch | 27.1 us/launch | 27.7 us/launch | 27.1 us/launch | 23.7 us/launch | 24.7 us/launch | 24.7 us/launch | 26.0 us/launch | 49.5 us/launch | 25.1 us/launch | 22.1 us/launch | 23.0 us/launch | 21.6 us/launch | 20.8 us/launch | 21.0 us/launch | 23.3 us/launch | 22.6 us/launch | 21.7 us/launch | 21.4 us/launch | 70.5 us/launch | 67.0 us/launch | - |
| product decode 2 mixed | 32 | 24 | 24 | 6 | 10 | 10 | 16 | 14 | 13 | 18 | 17 | 27 | 24 | 28 | 23 | 10 | 16 | 21 | 23 | 26 | 27 | 32 | 27 | 30 | 35 | 38 | 5 | 6 | - |
| product decode 4 bound | 53 | 37 | 37 | 6 | - | - | - | - | - | - | - | 17 | 17 | 13 | 21 | - | - | 15 | 15 | 10 | 15 | 11 | 14 | 15 | 33 | 25 | - | - | - |
| product decode 4 launch | 16.2 us/launch | - | - | 68.6 us/launch | 34.4 us/launch | 37.8 us/launch | 38.6 us/launch | 36.8 us/launch | 37.3 us/launch | 36.4 us/launch | 37.5 us/launch | 32.4 us/launch | 33.5 us/launch | 37.7 us/launch | 29.8 us/launch | 32.2 us/launch | 32.6 us/launch | 26.3 us/launch | 28.1 us/launch | 31.2 us/launch | 30.6 us/launch | 24.3 us/launch | 33.7 us/launch | 32.7 us/launch | 24.9 us/launch | 26.4 us/launch | 70.6 us/launch | 67.9 us/launch | - |
| product decode 4 mixed | 29 | 24 | 24 | 6 | 10 | 8 | 9 | 9 | 8 | 13 | 11 | 15 | 16 | 13 | 19 | 10 | 11 | 14 | 15 | 11 | 15 | 6 | 14 | 16 | 28 | 25 | 6 | 7 | - |
| product decode 8 bound | 35 | 27 | 30 | 6 | 11 | 8 | 10 | 9 | 9 | 10 | 6 | 11 | 6 | 7 | 13 | 11 | 11 | 11 | 10 | 10 | 11 | 4 | 11 | 11 | 16 | 14 | 12 | 12 | - |
| product decode 8 launch | 18.8 us/launch | 32.6 us/launch | 30.3 us/launch | 69.6 us/launch | 43.6 us/launch | 67.5 us/launch | 46.4 us/launch | 47.1 us/launch | 48.1 us/launch | 44.0 us/launch | 68.1 us/launch | 44.3 us/launch | 63.6 us/launch | 56.8 us/launch | 38.2 us/launch | 43.1 us/launch | 42.1 us/launch | 46.1 us/launch | 52.2 us/launch | 43.7 us/launch | 43.9 us/launch | 41.8 us/launch | 44.9 us/launch | 44.1 us/launch | 41.5 us/launch | 47.6 us/launch | 45.4 us/launch | 44.4 us/launch | - |
| product decode 8 mixed | 23 | 19 | 19 | 6 | 11 | 8 | 10 | 10 | 10 | 11 | 8 | 11 | 8 | 8 | 13 | 11 | 11 | 11 | 10 | 8 | 9 | 4 | 10 | 11 | 15 | 14 | 11 | 11 | - |
| product decode 16 bound | 19 | 20 | 18 | 4 | 12 | 7 | 4 | 5 | 6 | 5 | 5 | 3 | 5 | 13 | 14 | 5 | 6 | 14 | 14 | 9 | 5 | 13 | 8 | 5 | 13 | 14 | 11 | 11 | - |
| product decode 16 launch | 27.3 us/launch | 43.5 us/launch | 42.4 us/launch | 103.2 us/launch | 56.4 us/launch | 64.9 us/launch | 100.0 us/launch | 64.2 us/launch | 61.6 us/launch | 64.2 us/launch | 61.2 us/launch | 97.6 us/launch | 61.6 us/launch | 58.0 us/launch | 46.8 us/launch | 95.3 us/launch | 59.5 us/launch | 41.1 us/launch | 42.2 us/launch | 53.3 us/launch | 53.4 us/launch | 46.8 us/launch | 55.7 us/launch | 54.8 us/launch | 48.9 us/launch | 42.1 us/launch | 53.9 us/launch | 53.3 us/launch | - |
| product decode 16 mixed | 14 | 13 | 14 | 4 | 8 | 6 | 4 | 6 | 6 | 6 | 6 | 4 | 6 | 9 | 10 | 4 | 6 | 12 | 12 | 8 | 6 | 10 | 8 | 6 | 10 | 12 | 10 | 11 | - |
| product tail 16 bound | 7 | 19 | 8 | 5 | 5 | 6 | 5 | 5 | 6 | 6 | 6 | 7 | 7 | 7 | 5 | 7 | 7 | 6 | 6 | 7 | 7 | 7 | 7 | 7 | 7 | 6 | 11 | 11 | - |
| product tail 16 launch | 48.3 us/launch | 43.4 us/launch | 65.5 us/launch | 63.7 us/launch | 85.7 us/launch | 58.5 us/launch | 78.0 us/launch | 77.2 us/launch | 59.3 us/launch | 60.1 us/launch | 58.7 us/launch | 52.5 us/launch | 54.6 us/launch | 54.3 us/launch | 73.3 us/launch | 52.7 us/launch | 53.1 us/launch | 72.5 us/launch | 61.6 us/launch | 52.1 us/launch | 51.8 us/launch | 52.6 us/launch | 53.2 us/launch | 54.3 us/launch | 53.8 us/launch | 60.1 us/launch | 53.8 us/launch | 53.2 us/launch | - |
| product tail 16 mixed | 8 | 13 | 6 | 3 | 5 | 7 | 5 | 5 | 7 | 7 | 7 | 7 | 7 | 7 | 6 | 7 | 7 | 6 | 6 | 8 | 7 | 8 | 7 | 7 | 7 | 7 | 10 | 11 | - |
| product prompt 512 bound | 39 | 8 | 20 | 18 | 25 | 33 | 28 | 28 | 32 | 32 | 32 | 35 | 34 | 35 | 29 | 35 | 35 | 30 | 32 | 36 | 35 | 39 | 35 | 34 | 35 | 32 | 6 | 6 | - |
| product prompt 2048 bound | 48 | 8 | 27 | 30 | 32 | 42 | 35 | 36 | 41 | 39 | 40 | 44 | 43 | 45 | 38 | 45 | 45 | 39 | 40 | 47 | 45 | 48 | 45 | 44 | 44 | 39 | 6 | 7 | - |

#### vulkan gfx1201

| Class | Q8_0 | BF16 | F16 | F8_E4M3 | IQ1_M | IQ1_S | IQ2_S | IQ2_XS | IQ2_XXS | IQ3_S | IQ3_XXS | IQ4_NL | IQ4_XS | MXFP4 | NVFP4 | Q1_0 | Q2_0 | Q2_K | Q3_K | Q4_0 | Q4_1 | Q4_K | Q5_0 | Q5_1 | Q5_K | Q6_K | TQ1_0 | TQ2_0 | file |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| attention ctx 4k decode | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | 444 |
| attention ctx 16k decode | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | 178 |
| attention ctx 64k decode | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | 595 |
| attention ctx 16k prompt 512 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | 27826 |
| attention ctx 4k prompt 512 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | 7324 |
| attention ctx 64k prompt 512 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | 109663 |
| attention ctx 4k prompt 2048 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | 37021 |
| delta ctx 4k decode | 651 | - | - | - | - | - | - | - | 1632 | - | - | - | - | - | - | - | - | 1542 | - | - | - | - | - | - | - | - | 1735 | - | - |
| delta ctx 16k decode | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | 120 | - | - | - | 157 | - | - | - |
| delta ctx 64k decode | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | 123 | - | - | - | 161 | - | - | - |
| delta ctx 16k prompt 512 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | 6755 | - | - | - | 7613 | - | - | - |
| delta ctx 4k prompt 512 | 6426 | - | - | - | - | - | - | - | 6908 | - | - | - | - | - | - | - | - | 7168 | - | - | - | - | - | - | - | - | 9067 | - | - |
| delta ctx 64k prompt 512 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | 6798 | - | - | - | 7639 | - | - | - |
| delta ctx 4k prompt 2048 | 24400 | - | - | - | - | - | - | - | 26921 | - | - | - | - | - | - | - | - | 27656 | - | - | - | - | - | - | - | - | 35783 | - | - |
| norm rows 1 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | ~ |
| norm rows 2 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | ~ |
| norm rows 4 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | ~ |
| norm rows 8 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | ~ |
| norm rows 16 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | ~ |
| norm rows 512 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | 46 |
| norm rows 2048 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | 191 |
| product decode 1 | - | - | - | E | - | - | - | - | - | - | - | - | - | E | E | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| product decode 1 bound | 98 | 101 | 94 | - | 6 | 7 | 9 | 11 | 10 | 12 | 11 | 18 | 12 | 0 | 44 | 20 | 24 | 30 | 22 | 88 | 95 | 85 | 77 | 92 | 84 | 60 | 8 | 13 | - |
| product decode 1 launch | 3.3 us/launch | - | - | - | 28.7 us/launch | 23.6 us/launch | 25.6 us/launch | 20.7 us/launch | 20.5 us/launch | 25.6 us/launch | 25.8 us/launch | 39.1 us/launch | 40.3 us/launch | 1731.4 us/launch | ~ | 17.9 us/launch | ~ | ~ | 11.9 us/launch | ~ | ~ | ~ | ~ | ~ | ~ | 5.4 us/launch | 30.6 us/launch | 16.3 us/launch | - |
| product decode 1 mixed | 97 | 103 | 80 | - | 7 | 8 | 11 | 13 | 12 | 14 | 12 | 20 | 14 | 0 | 48 | 29 | 30 | 30 | 27 | 83 | 90 | 74 | 75 | 84 | 85 | 62 | 9 | 15 | - |
| product decode 2 bound | 91 | 81 | 80 | - | - | - | 9 | 10 | 9 | 11 | 10 | 14 | 11 | 0 | 53 | - | 28 | 21 | 18 | 86 | 94 | 84 | 86 | 87 | 83 | 64 | - | 11 | - |
| product decode 2 launch | 4.3 us/launch | - | - | - | 27.9 us/launch | 25.2 us/launch | 26.5 us/launch | 21.6 us/launch | 21.8 us/launch | 26.7 us/launch | 26.0 us/launch | 31.6 us/launch | 37.7 us/launch | 3669.5 us/launch | ~ | 18.4 us/launch | ~ | 14.7 us/launch | 16.4 us/launch | ~ | ~ | ~ | 9.1 us/launch | ~ | ~ | 6.3 us/launch | 23.5 us/launch | 17.8 us/launch | - |
| product decode 2 mixed | 96 | 77 | 75 | - | 6 | 7 | 10 | 11 | 10 | 13 | 11 | 16 | 12 | 0 | 52 | 22 | 30 | 20 | 19 | 82 | 90 | 82 | 84 | 85 | 80 | 58 | 8 | 12 | - |
| product decode 4 bound | 70 | 64 | 64 | - | - | - | 8 | 9 | 8 | 10 | 9 | 11 | 9 | 0 | 40 | - | 21 | 11 | 11 | 54 | 61 | 52 | 57 | 65 | 56 | 47 | - | 9 | - |
| product decode 4 launch | 6.4 us/launch | - | - | - | 33.3 us/launch | 29.9 us/launch | 31.6 us/launch | 27.9 us/launch | 27.5 us/launch | 31.1 us/launch | 31.3 us/launch | 40.3 us/launch | 45.5 us/launch | 7226.9 us/launch | 10.4 us/launch | 31.3 us/launch | 13.2 us/launch | 24.7 us/launch | 25.7 us/launch | ~ | ~ | ~ | 9.2 us/launch | 9.1 us/launch | 10.4 us/launch | 7.8 us/launch | 31.1 us/launch | 26.1 us/launch | - |
| product decode 4 mixed | 73 | 63 | 63 | - | 5 | 6 | 8 | 9 | 8 | 11 | 9 | 12 | 10 | 0 | 41 | 14 | 22 | 12 | 12 | 55 | 61 | 53 | 59 | 63 | 55 | 48 | 6 | 9 | - |
| product decode 8 bound | 43 | 46 | 46 | - | - | - | 5 | 5 | 5 | 6 | 6 | 6 | 6 | 0 | 19 | - | 13 | 5 | 5 | 29 | 33 | 29 | 33 | 37 | 31 | 31 | - | 5 | - |
| product decode 8 launch | 9.3 us/launch | - | - | - | 51.1 us/launch | 51.0 us/launch | 49.4 us/launch | 49.1 us/launch | 48.9 us/launch | 49.5 us/launch | 48.2 us/launch | 61.0 us/launch | 65.7 us/launch | 15407.6 us/launch | 20.1 us/launch | 59.3 us/launch | 18.8 us/launch | 49.5 us/launch | 46.2 us/launch | 15.1 us/launch | 14.4 us/launch | 15.1 us/launch | 14.9 us/launch | 14.5 us/launch | 16.4 us/launch | 9.9 us/launch | 55.2 us/launch | 47.2 us/launch | - |
| product decode 8 mixed | 45 | 44 | 44 | - | 3 | 4 | 5 | 4 | 4 | 7 | 6 | 7 | 6 | 0 | 21 | 8 | 14 | 5 | 6 | 31 | 35 | 30 | 35 | 38 | 33 | 32 | 4 | 4 | - |
| product decode 16 bound | 22 | 25 | 25 | - | - | - | 3 | 2 | 3 | 3 | 3 | 4 | 3 | 0 | 10 | - | 7 | 2 | 3 | 15 | 16 | 14 | 17 | 18 | 16 | 15 | - | 3 | - |
| product decode 16 launch | 19.7 us/launch | - | - | - | 168.8 us/launch | 163.0 us/launch | 108.4 us/launch | 98.4 us/launch | 102.6 us/launch | 105.4 us/launch | 105.1 us/launch | 74.7 us/launch | 121.6 us/launch | 27434.1 us/launch | 39.8 us/launch | 128.9 us/launch | 29.3 us/launch | 55.0 us/launch | 116.4 us/launch | 28.8 us/launch | 27.3 us/launch | 29.7 us/launch | 32.1 us/launch | 30.0 us/launch | 41.5 us/launch | 24.2 us/launch | 158.8 us/launch | 88.3 us/launch | - |
| product decode 16 mixed | 25 | 29 | 28 | - | 2 | 2 | 2 | 2 | 2 | 3 | 3 | 3 | 3 | 0 | 11 | 4 | 7 | 3 | 3 | 16 | 18 | 15 | 19 | 21 | 18 | 14 | 2 | 2 | - |
| product tail 16 bound | 11 | 21 | 20 | - | - | - | 3 | 3 | 2 | 4 | 4 | 5 | 5 | 0 | 6 | - | 3 | 3 | 3 | 6 | 6 | 6 | 7 | 6 | 6 | 8 | - | 2 | - |
| product tail 16 launch | 48.7 us/launch | - | - | - | 753.7 us/launch | 363.6 us/launch | 157.4 us/launch | 238.2 us/launch | 251.4 us/launch | 168.1 us/launch | 165.4 us/launch | 154.2 us/launch | 163.4 us/launch | 5771.9 us/launch | 140.8 us/launch | 501.0 us/launch | 646.0 us/launch | 182.6 us/launch | 219.8 us/launch | 137.5 us/launch | 161.9 us/launch | 158.8 us/launch | 136.9 us/launch | 159.1 us/launch | 162.2 us/launch | 77.2 us/launch | 409.1 us/launch | 261.7 us/launch | - |
| product tail 16 mixed | 7 | 12 | 11 | - | 2 | 2 | 4 | 3 | 3 | 4 | 4 | 4 | 4 | 0 | 6 | 2 | 3 | 3 | 3 | 5 | 4 | 4 | 6 | 5 | 5 | 5 | 1 | 1 | - |
| product prompt 512 bound | 8 | 8 | 7 | - | 5 | 6 | 7 | 7 | 7 | 7 | 7 | 6 | 6 | 0 | 9 | 8 | 8 | 7 | 6 | 7 | 6 | 7 | 7 | 5 | 7 | 6 | 5 | 7 | - |
| product prompt 512 mixed | 7 | 6 | 6 | - | 2 | 2 | 3 | 2 | 6 | 4 | 6 | 6 | 6 | 0 | 7 | 6 | 4 | 2 | 2 | 7 | 4 | 6 | 6 | 4 | 6 | 5 | 2 | 2 | - |
| product prompt 2048 bound | 8 | 8 | 7 | - | 5 | 6 | 7 | 7 | 7 | 7 | 7 | 7 | 7 | 0 | 9 | 8 | 8 | 7 | 6 | 8 | 6 | 7 | 7 | 5 | 7 | 6 | 5 | 7 | - |
| product prompt 2048 mixed | 8 | 8 | 8 | - | 5 | 6 | 7 | 8 | 7 | 8 | 8 | 7 | 7 | 0 | 9 | 8 | 8 | 7 | 6 | 8 | 6 | 8 | 7 | 6 | 7 | 7 | 6 | 7 | - |

#### vulkan gfx906

| Class | Q8_0 | BF16 | F16 | F8_E4M3 | IQ1_M | IQ1_S | IQ2_S | IQ2_XS | IQ2_XXS | IQ3_S | IQ3_XXS | IQ4_NL | IQ4_XS | MXFP4 | NVFP4 | Q1_0 | Q2_0 | Q2_K | Q3_K | Q4_0 | Q4_1 | Q4_K | Q5_0 | Q5_1 | Q5_K | Q6_K | TQ1_0 | TQ2_0 | file |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| attention ctx 4k decode | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | 981 |
| attention ctx 16k decode | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | 275 |
| attention ctx 64k decode | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | 914 |
| attention ctx 16k prompt 512 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | 42114 |
| attention ctx 4k prompt 512 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | 11249 |
| attention ctx 64k prompt 512 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | 165897 |
| attention ctx 4k prompt 2048 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | 57455 |
| delta ctx 4k decode | 694 | - | - | - | - | - | - | - | 913 | - | - | - | - | - | - | - | - | 862 | - | - | - | - | - | - | - | - | 942 | - | - |
| delta ctx 16k decode | 161 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | 60 | - | - | - | 84 | - | - | - |
| delta ctx 64k decode | 161 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | 60 | - | - | - | 86 | - | - | - |
| delta ctx 16k prompt 512 | 7634 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | 3218 | - | - | - | 3638 | - | - | - |
| delta ctx 4k prompt 512 | 7602 | - | - | - | - | - | - | - | 11027 | - | - | - | - | - | - | - | - | 12350 | - | - | - | - | - | - | - | - | 11145 | - | - |
| delta ctx 64k prompt 512 | 7632 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | 3213 | - | - | - | 3613 | - | - | - |
| delta ctx 4k prompt 2048 | 29745 | - | - | - | - | - | - | - | 43501 | - | - | - | - | - | - | - | - | 48849 | - | - | - | - | - | - | - | - | 43738 | - | - |
| moe decode 1 launch | - | - | - | 47 | 41 | 41 | 40 | 43 | 40 | 47 | 41 | 68 | 66 | 54 | 32 | 58 | 43 | 49 | 45 | 68 | 70 | - | 63 | 73 | 69 | - | 42 | 55 | - |
| moe decode 1 mixed | 78 | 85 | 73 | 45 | - | - | 26 | 30 | 27 | 32 | 29 | - | - | - | - | - | - | 32 | 28 | - | - | 57 | - | - | 60 | 49 | 26 | 34 | - |
| moe decode 2 launch | - | - | - | - | 29 | 26 | 29 | 31 | 28 | 36 | 30 | 53 | 51 | 53 | 32 | 46 | 30 | 40 | 35 | 53 | 73 | - | 52 | - | - | - | 30 | 41 | - |
| moe decode 2 mixed | 74 | 83 | 70 | 39 | - | - | 22 | 26 | 23 | - | 25 | - | - | 47 | 25 | - | - | 28 | 25 | 62 | 66 | 57 | - | 68 | 60 | 51 | 22 | 30 | - |
| moe decode 4 bound | 80 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| moe decode 4 launch | - | - | - | - | 18 | 20 | 21 | 23 | 20 | - | - | - | - | - | - | 37 | 32 | 29 | - | - | - | - | - | - | - | - | 21 | 31 | - |
| moe decode 4 mixed | 77 | 84 | 69 | 34 | - | - | 20 | 22 | 20 | 29 | 22 | 49 | 47 | 41 | 21 | - | 24 | 25 | 22 | 57 | 60 | 55 | 42 | 46 | 59 | 49 | 18 | 27 | - |
| moe decode 8 bound | 76 | 85 | 68 | - | - | - | 18 | 21 | 18 | - | 21 | - | - | - | - | - | - | 23 | 21 | - | - | 52 | - | - | 58 | 48 | 17 | 25 | - |
| moe decode 8 launch | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | 28 | - | - | - | - | - | - | - | - | - | - | - | - | - |
| moe decode 8 mixed | - | - | - | 30 | 15 | 15 | 17 | 18 | 15 | 24 | 19 | 45 | 43 | 38 | 19 | 29 | 19 | 24 | 22 | 54 | 58 | 62 | 42 | 64 | 67 | - | 16 | 24 | - |
| moe decode 16 bound | 75 | 84 | 67 | 29 | - | - | 17 | 20 | 17 | - | 20 | - | - | 36 | 18 | - | - | 22 | 20 | 54 | - | 51 | - | 65 | 57 | 48 | 16 | 23 | - |
| moe decode 16 mixed | - | - | - | - | 12 | 12 | 14 | 15 | 13 | 22 | 17 | 44 | 41 | 44 | 20 | 23 | 17 | 20 | 20 | 56 | 62 | - | 41 | - | - | - | 12 | 20 | - |
| moe tail 16 bound | 47 | 13 | 12 | 9 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| moe tail 16 mixed | - | - | - | - | 5 | 7 | 8 | 8 | 7 | 11 | 12 | 8 | 8 | 18 | 5 | 9 | 11 | 11 | 14 | 22 | 23 | 22 | 23 | 24 | 25 | 29 | 7 | 9 | - |
| moe prompt 512 bound | 26 | 10 | 10 | 6 | - | - | 9 | 9 | 9 | - | 12 | 4 | 4 | 9 | 4 | - | 8 | 10 | 12 | 11 | 12 | 11 | 12 | 13 | 13 | 14 | 8 | 11 | - |
| moe prompt 512 mixed | - | - | - | - | 2 | 3 | 4 | 4 | 3 | 6 | 6 | - | - | 7 | - | 4 | 6 | 5 | 6 | - | - | - | - | - | - | - | 3 | 4 | - |
| moe prompt 2048 bound | 8 | 6 | 6 | 4 | - | - | 3 | 4 | 4 | - | 4 | 3 | 2 | 4 | 2 | - | 3 | 4 | 4 | 4 | 5 | 4 | 5 | 5 | 5 | 5 | 4 | 4 | - |
| moe prompt 2048 mixed | - | - | - | - | 1 | 1 | 1 | 2 | 2 | 2 | 2 | - | - | 3 | - | 1 | 2 | 2 | 2 | - | - | - | - | - | - | - | 1 | 2 | - |
| norm rows 1 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | ~ |
| norm rows 2 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | ~ |
| norm rows 4 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | ~ |
| norm rows 8 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | ~ |
| norm rows 16 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | ~ |
| norm rows 512 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | 52 |
| norm rows 2048 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | 212 |
| product decode 1 | - | E | E | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| product decode 1 bound | 88 | 82 | 72 | 32 | 10 | 9 | 10 | 12 | 9 | 17 | 13 | 40 | 39 | 40 | 20 | 30 | 56 | 14 | 14 | 81 | 75 | 72 | 39 | 77 | 72 | 48 | 7 | 14 | - |
| product decode 1 launch | - | - | - | 10.8 us/launch | 26.6 us/launch | 25.8 us/launch | 32.0 us/launch | 28.2 us/launch | 32.6 us/launch | 20.4 us/launch | 30.6 us/launch | ~ | ~ | ~ | 14.8 us/launch | 19.7 us/launch | 9.7 us/launch | 21.6 us/launch | 21.1 us/launch | - | - | ~ | - | - | 11.2 us/launch | 10.0 us/launch | 28.6 us/launch | 18.8 us/launch | - |
| product decode 1 mixed | 86 | 71 | 60 | 38 | 14 | 13 | 12 | 13 | 11 | 22 | 16 | 49 | 49 | 50 | 26 | 26 | 43 | 20 | 18 | 71 | 76 | 65 | 39 | 62 | 64 | 51 | 10 | 18 | - |
| product decode 2 bound | 72 | 42 | 41 | 21 | - | - | 12 | - | - | 22 | 15 | 35 | 33 | 37 | 17 | - | - | 18 | 17 | 42 | 44 | 60 | 32 | 52 | 58 | 37 | - | - | - |
| product decode 2 launch | - | - | - | 23.2 us/launch | 27.4 us/launch | 26.6 us/launch | 37.9 us/launch | 30.2 us/launch | 33.5 us/launch | 18.6 us/launch | 34.1 us/launch | 12.9 us/launch | 13.1 us/launch | 12.5 us/launch | 19.9 us/launch | 30.1 us/launch | 31.6 us/launch | 23.9 us/launch | 20.5 us/launch | - | - | ~ | - | - | 11.4 us/launch | 14.7 us/launch | 32.3 us/launch | 21.1 us/launch | - |
| product decode 2 mixed | 70 | 29 | 29 | 22 | 13 | 12 | 12 | 13 | 11 | 22 | 15 | 37 | 36 | 32 | 16 | 12 | 11 | 19 | 16 | 41 | 47 | 55 | 35 | 52 | 52 | 37 | 10 | 18 | - |
| product decode 4 bound | 70 | 38 | 30 | 9 | - | - | 9 | - | - | 14 | 9 | 22 | 21 | 22 | 9 | - | - | 12 | 12 | 23 | 26 | 38 | 22 | 30 | 40 | 24 | - | - | - |
| product decode 4 launch | - | - | - | 41.7 us/launch | 40.0 us/launch | 38.8 us/launch | 50.5 us/launch | 44.2 us/launch | 48.2 us/launch | 23.9 us/launch | 46.5 us/launch | 19.6 us/launch | 19.1 us/launch | 19.1 us/launch | 29.1 us/launch | 39.2 us/launch | 59.5 us/launch | 37.7 us/launch | 29.3 us/launch | - | - | 13.1 us/launch | - | - | 13.8 us/launch | 26.5 us/launch | 45.0 us/launch | 34.1 us/launch | - |
| product decode 4 mixed | 55 | 30 | 25 | 12 | 10 | 10 | 9 | 9 | 8 | 15 | 11 | 23 | 22 | 20 | 11 | 10 | 6 | 12 | 12 | 25 | 27 | 40 | 23 | 33 | 39 | 27 | 8 | 11 | - |
| product decode 8 bound | 43 | 22 | 21 | 4 | 9 | 9 | 8 | 9 | 8 | 9 | 8 | 11 | 11 | 11 | 4 | 10 | 5 | 8 | 8 | 11 | 13 | 21 | 10 | 14 | 24 | 20 | 8 | 9 | - |
| product decode 8 launch | - | - | - | 85.9 us/launch | 42.5 us/launch | 40.6 us/launch | 48.6 us/launch | 41.8 us/launch | 43.3 us/launch | 40.0 us/launch | 42.0 us/launch | 32.8 us/launch | 32.9 us/launch | 34.9 us/launch | 51.2 us/launch | 40.6 us/launch | 65.0 us/launch | 37.6 us/launch | 42.6 us/launch | - | - | 20.7 us/launch | - | - | 22.4 us/launch | 32.3 us/launch | 45.0 us/launch | 36.9 us/launch | - |
| product decode 8 mixed | 43 | 20 | 20 | 6 | 10 | 10 | 8 | 9 | 8 | 9 | 8 | 12 | 12 | 12 | 5 | 10 | 5 | 9 | 9 | 13 | 14 | 23 | 13 | 17 | 25 | 22 | 9 | 10 | - |
| product decode 16 bound | 22 | 23 | 21 | 2 | 14 | 14 | 10 | 13 | 13 | 14 | 13 | 16 | 16 | 16 | 3 | 13 | 5 | 14 | 13 | 18 | 19 | 24 | 15 | 18 | 22 | 14 | 13 | 16 | - |
| product decode 16 launch | - | - | - | 154.8 us/launch | 74.3 us/launch | 75.7 us/launch | 94.8 us/launch | 77.6 us/launch | 73.5 us/launch | 75.1 us/launch | 84.6 us/launch | 51.7 us/launch | 49.3 us/launch | 53.2 us/launch | 108.3 us/launch | 44.7 us/launch | 91.3 us/launch | 75.5 us/launch | 65.9 us/launch | - | - | 25.7 us/launch | - | - | 26.8 us/launch | 62.4 us/launch | 68.4 us/launch | 62.5 us/launch | - |
| product decode 16 mixed | 21 | 19 | 18 | 3 | 12 | 12 | 9 | 12 | 12 | 13 | 11 | 16 | 16 | 14 | 4 | 12 | 5 | 12 | 12 | 17 | 17 | 20 | 14 | 17 | 19 | 15 | 11 | 13 | - |
| product tail 16 bound | 10 | 5 | 5 | 3 | 6 | 6 | 5 | 6 | 7 | 6 | 7 | 6 | 6 | 7 | 3 | 8 | 8 | 6 | 7 | 10 | 10 | 10 | 9 | 9 | 10 | 9 | 7 | 8 | - |
| product tail 16 launch | - | - | - | 314.9 us/launch | 77.7 us/launch | 74.6 us/launch | 75.3 us/launch | 74.4 us/launch | 77.1 us/launch | 72.3 us/launch | 75.5 us/launch | 75.6 us/launch | 79.9 us/launch | 83.2 us/launch | 384.6 us/launch | 66.1 us/launch | 70.9 us/launch | 78.3 us/launch | 72.5 us/launch | - | - | 64.5 us/launch | - | - | 63.0 us/launch | 65.3 us/launch | 70.6 us/launch | 67.9 us/launch | - |
| product tail 16 mixed | 10 | 3 | 3 | 2 | 5 | 6 | 5 | 6 | 6 | 6 | 6 | 6 | 6 | 7 | 2 | 7 | 7 | 6 | 6 | 8 | 8 | 8 | 8 | 8 | 8 | 7 | 6 | 7 | - |
| product prompt 512 bound | 38 | 14 | 13 | 13 | 20 | 21 | 16 | 21 | 24 | 23 | 24 | 22 | 22 | 30 | 15 | 26 | 29 | 21 | 22 | 36 | 36 | 29 | 35 | 36 | 29 | 26 | 24 | 24 | - |
| product prompt 512 mixed | - | - | - | - | - | - | - | - | - | - | - | - | - | 25 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| product prompt 2048 bound | 45 | 21 | 20 | 21 | 25 | 26 | 16 | 26 | 29 | 28 | 29 | 23 | 22 | 33 | 22 | 32 | 37 | 26 | 28 | 41 | 42 | 36 | 37 | 38 | 36 | 32 | 29 | 30 | - |

#### Bottom cells

| Cell | Shortfall |
|---|---|
| vulkan gfx1201 MXFP4 product decode 16 bound ffn_down 4096x12288 | 438301.7 us, bound 74.4 (0% of floor fit) |
| vulkan gfx1201 MXFP4 product decode 16 mixed glu 12288x4096 | 684226.0 us, bound 153.8 (0% of floor fit) |
| vulkan gfx1201 MXFP4 product decode 16 mixed attn_output 4096x4096 | 115864.9 us, bound 28.2 (0% of floor fit) |
| vulkan gfx1201 MXFP4 product decode 16 mixed qkv 4096+1024+1024x4096 | 172361.8 us, bound 44.9 (0% of floor fit) |
| vulkan gfx1201 MXFP4 product decode 8 bound ffn_down 4096x12288 | 272688.1 us, bound 74.4 (0% of floor fit) |
| vulkan gfx1201 MXFP4 product decode 16 launch ffn_down 1024x3072 | 27436.8 us, bound 9.5 (0% of floor fit) |
| vulkan gfx1201 MXFP4 product decode 8 mixed ssm_out 5120x6144 | 117921.2 us, bound 48.4 (0% of floor fit) |
| vulkan gfx1201 MXFP4 product decode 8 bound ffn_down 5120x17408 | 309202.5 us, bound 127.7 (0% of floor fit) |
| vulkan gfx1201 MXFP4 product decode 8 bound glu 17408x5120 | 606418.9 us, bound 260.6 (0% of floor fit) |
| vulkan gfx1201 MXFP4 product decode 8 mixed qkv 12288+1024+1024x5120 | 251098.4 us, bound 111.2 (0% of floor fit) |
| vulkan gfx1201 MXFP4 product decode 8 mixed attn_output 5120x6144 | 109211.0 us, bound 48.4 (0% of floor fit) |
| vulkan gfx1201 MXFP4 product decode 8 mixed glu 12288x4096 | 342856.7 us, bound 153.8 (0% of floor fit) |
| vulkan gfx1201 MXFP4 product decode 8 mixed attn_output 4096x4096 | 58853.4 us, bound 28.2 (0% of floor fit) |
| vulkan gfx1201 MXFP4 product decode 8 bound ffn_down 4096x12288 | 1297.96x Q8_0's time for 0.52x its floor |
| vulkan gfx1201 MXFP4 product decode 8 mixed qkv 4096+1024+1024x4096 | 87011.4 us, bound 44.9 (0% of floor fit) |

<!-- speed-matrix:end -->

## Dense int8 GLU join on the held h5 grid (2026-11-29, 27B Q8_0, one MI50, main 2c9c298)

The dense int8 feed-forward runs gate and up on llmx_q8_0_half8_1h5, then llmx_silu_mul_twin8, then down: three dispatches a layer.
A fused candidate (llmx_q8_0_half8_1h5_glu) remaps the rows so a group of blocks holds 32 gate and 32 up rows, and a per-group counter lets the last block form the GLU and its int8 twin.
Arms differ only in the join; T1 to T5 compute wrong outputs and time the join alone.
llmx-shape-bench `--glu-int8 W --rows 1 --iters 100`, Qwen3.6-27B shapes (5120 in, 17408 feed-forward), renderD136, 2 rounds forward and reverse under the timing lock, median of 12 cells, us a layer (dev is kernel time, wall is the back-to-back dispatch wall).

| arm | tw2 (8704 rows) dev / wall | tw4 (4352 rows) dev / wall |
|---|---|---|
| base, three dispatches | 138.0 / 146.5 | 79.7 / 89.7 |
| T0 fused, group counter join | 142.5 / 145.3 | 78.9 / 84.8 |
| T1 remap only, no join, no tail | 133.9 / 137.1 | 74.4 / 79.4 |
| T2 two block barriers | 134.6 / 137.2 | 74.7 / 80.2 |
| T3 returning atomic, no fence | 140.1 / 142.5 | 77.8 / 82.3 |
| T4 full join, no tail work | 139.6 / 142.7 | 78.8 / 83.9 |
| T5 ticket issued with the loads only | 136.6 / 139.7 | 74.9 / 80.4 |
| T6 per-wave counter to 64, last wave forms the tail | 142.9 / 145.6 | 81.3 / 85.9 |
| T7 early ticket, non-returning done, one wave polls done, then the tail | 144.6 / 147.3 | 81.9 / 87.3 |

- T1 is the floor for any join: base wall minus T1 wall is 9.4 us a layer at tw2, about 0.6 ms a token over 64 layers, so the whole prize is about 3 percent of a 21.3 ms token.
- The returning atomic at block end costs about 6 us (T3 over T2) and the fence nothing measurable (T4 against T3); the same atomic issued under the weight loads costs 2.7 (T5), so the cost is a finished wave waiting on the returned value and delaying the next block's launch, not atomic throughput (estimate, a removal arm with the result unused is untried).
- The tail costs about 3 us at tw2 (T0 over T4) and is in the noise at tw4.
- T6 and T7 lose to T0 at both widths: T6 is T3's atomic plus the tail on every wave, and T7 adds about 5 us more than its parts, attributed to the polling wave holding its block's slot while 63 atomics write the line it reads (estimate).
- An earlier estimate put T7 at 119 to 122 us at tw2, below the T1 floor, so it could not hold.
- The dense walk5_glu build was rejected earlier on occupancy (84 VGPR, one block a CU): tw2 148.5 against 138 base.
- Gate and up in this harness stream at about 707 GB/s (94.7 MB in 133.9 us) while a model trace at tw2 shows 816 GB/s for the same kernel, so few-microsecond differences here may not carry to the model.
- Bits of T0, T6 and T7 pass llmx-backend-rocm-test moe.
## CUDA serving gap to vLLM (2026-11-27)

RTX 3090, Qwen3-0.6B BF16, 64 requests of 512 in and 128 out, c16.
GL (graph replay and lever B, 79d9070e) 1800 tok/s against vLLM 2655; at c1 349 against 353.
Of the 1.40 s gap per 64-request round, about 75% is the prompt phase and 25% the 16-row decode matmul (2575 against 1739 us a step); the host is about 0 (device 96-99% busy).
In the prompt phase one 512-token prompt runs per round: attention tile 7.6 ms, prefill gemm 11.2 ms, and 6.3 ms of device-to-host KV copies (162 runs, 59 MB) for the host cache, issued in the compute stream.
Evidence: cuda160/s/results/20261127-0957-S171.

### Design review of a copy stream (2026-11-27)

A second stream for the host-cache copies with a done event per source buffer is not sound as it stands.
Writers reach buffers by raw pointer (Held carries pointers, not Buffer), the writers of KV, auxiliary, state and carry buffers are many (kv_write, norm_rope_kv, pool_write, pool_kv, delta_step, copy, write), KV growth frees through a stream_sync of the compute stream alone, and a wait cannot sit inside a replayed graph run.
The sound rule is one open copy epoch with one event, waited before the first op of the next flush and in record(); it overlaps only the tail of the same submission, so the win needs the donor's blocks held at cache level until the copy ticket retires.
The H arm (+3.1% against +9% predicted) is unreconciled: count the to-host copies per round (not every donor is copied: outranked, room and memory skip it) before trusting the prediction.
The admission cap is `--ubatch` (kDefaultUbatch 512, src/model/runtime.hpp), so rows per round needs no code: session S172 arms GLH (--host-cache-bytes 0), GLU1 (--ubatch 1024), GLU2 (--ubatch 2048) beside GL (run.sh sections tserve and tnsrv in cuda160/s).

### S172 result (2026-11-27, results/20261127-1022-S171)

RTX 3090, Qwen3-0.6B BF16 --dtype bf16, 64 req x 512 in / 128 out, GL 79d9070e, no --timing, two interleaved runs a arm, texts identical in every arm (sha 1eacdd62be154bae).

| arm | c16 tok/s (run 1, 2) | c16 tpot p50 ms | c1 tok/s (1, 2) |
|---|---|---|---|
| GL | 1982.4, 1963.2 | 7.37, 7.43 | 369.5, 370.4 |
| GLH (--host-cache-bytes 0) | 2151.0, 2142.9 | 7.03, 7.05 | 379.0, 376.8 |
| GLU1 (--ubatch 1024) | 1963.0, 1977.6 | 7.44, 7.40 | 371.5, 369.7 |
| GLU2 (--ubatch 2048) | 1946.9, 1967.2 | 7.52, 7.44 | 371.0, 367.7 |
| vLLM | 2719.2 | 4.74 | 365.3 |

- The host-cache copies cost +8.8% at c16 (1973 to 2147) and +2.4% at c1; the +3.1% of S170 was the eager base.
- GL's prompt round is 33.1 ms with 162.5 device-to-host copies taking 5.6 ms; GLH's is 25.9 ms: 7.2 ms less than the copy time, since host idle before the first op also falls from 2198 to 440 us and gaps inside from 401 to 117 us.
- Whole session: 21168 copies, 754 ms, 7.77 GB in the GL profile, none in GLH.
- --ubatch 1024 and 2048 change nothing: 165 prompt passes in every arm and the same round spans, so the flag does not raise the server's prompt rows per round (scheduler slice rules, src/server/scheduler.hpp next_slice, slice_rows, plan.overlap).
- GLH is 79% of vLLM at c16 (1.26x gap left), c1 above vLLM.

### Lever 1: the host-cache copies on a beside stream (2026-11-27)

`Backend::begin_beside`, `submit_beside`, `wait_device` and `runs_beside` (src/backends/backend.hpp) put the copies of a donor the count evicts on a second stream of the GPU core, after a device event of the work before them; the CPU and Vulkan run them in order as before.
The cache holds such a donor's blocks and slot (`Cache::held_`, `reap_held`) until the copy's tickets retire, in place of the in-order rule that a pass reusing the blocks queues after the copy.
A copy back from the slabs waits on the device for the copy's ticket (`wait_device` in `Model::copy_in` and `restore_host`), never on the host.
The design review of the first cut found three faults, fixed before any card run: the held entry was found by the host tier's size, which a dropped entry plus a new one leaves unchanged; the token tail is a `write` whose staging slot is freed in `submit` order, so it moved out of the window; and freed buffers waited on the compute stream alone.
Session S171 (2026-11-28, cuda160/s/results/20261128-0107-S171): RTX 3090, Qwen3-0.6B BF16 --dtype bf16, 64 requests of 512 in and 128 out, no --timing, means of two interleaved runs, texts identical in every arm (sha 1eacdd62be154bae).

| arm | c16 out tok/s | c1 out tok/s |
|---|---|---|
| M, base e343b5ed | 1906 | 360 |
| S, lever 1 881f46e4 | 1950 (+2.3%) | 367 (+2%) |
| MH, base --host-cache-bytes 0 | 2050 | 375 |
| SH, lever 1 --host-cache-bytes 0 | 2040 | 373 |
| vLLM 0.33.0 bf16 | 2733 | 373 |

- Lever 1 is a small real win at c16 and c1, and with the host cache off it changes nothing (SH against MH within noise), so it costs no path without copies.
- The host cache still costs about 5% at c16 with lever 1 (1950 against 2040 to 2050): the copies overlap only the tail of their own submission.
- TPOT p50 at c16 is 7.4 to 7.8 ms against vLLM's 4.98 ms, TTFT p50 52 to 63 ms against 111 ms; c1 ties vLLM, so the gap is the 16-row decode step.

### Lever 2: the prompt rows a round takes while replies wait (2026-11-27)

While replies and prompts both wait, a round's prompt chunk is the layout `service_layout` gives (src/server/policy.hpp, kReplyTokensPerSecond 8 and kMaxStepGapMs 500), so `--ubatch` bounds only the rounds without replies (src/server/scheduler.hpp, the slice rules), which is why GLU1 and GLU2 matched GL in S172.
Whether a longer chunk at the reply objective raises the prefill gemm's rate on the 3090 is open: a microbenchmark of the gemm at 512, 1024 and 2048 rows decides it before any scheduler change.

### Session S171 microbenchmarks and profile (2026-11-28, cuda160/s/results/20261128-0249-S171)

RTX 3090 (82 SMs, driver 580.178), Qwen3-0.6B BF16 shapes at 16 decode rows, production flags, two runs each; every arm's output hashes equal to production's (0 outputs differ).
mb190 times the BF16 decode columns at ring depths s8 (production) to s2, as `bf16_cols` (cols2) and `bf16_cols_wide` (wide), q|k|v and gate|up with their weights concatenated:

| product (outputs x inputs) | 16-output blocks | s8 cols2 us | s8 wide us | best other depth | separate production calls us |
|---|---|---|---|---|---|
| q 2048 x 1024 | 128 | 9.87 | 11.89 | s6 cols2 9.51 | |
| k or v 1024 x 1024 | 64 | 8.25 | 7.68 | | |
| o 1024 x 2048 | 64 | 14.04 | 12.19 | | |
| gate 3072 x 1024 | 192 | 14.10 | 15.86 | s6 cols2 13.55 | |
| down 1024 x 3072 | 64 | 20.28 | 16.94 | | |
| q\|k\|v 4096 x 1024 | 256 | 18.43 | 17.04 | s4 cols2 15.56 | 23.04, 23.79 |
| gate\|up 6144 x 1024 | 384 | 23.67 | 21.07 | | 26.16, 26.77 |
| head 151936 x 1024 | 9496 | 379.90 (819 GB/s) | | | |

- Grouping q|k|v saves 6.0 us a layer and gate|up 5.1 us on the wide build, about 0.31 ms of a 16-row step over 28 layers, not the design review's 0.9 ms estimate.
- Wide wins under one block a compute unit and again at 256 and 384 blocks, while cols2 wins at 128 and 192, so `brain_columns` takes wide below 1 and from 3 to 5 blocks a compute unit at two tiles, for one projection or a group (docs/CUDA.md, BF16 decode columns).
  The band is fitted to two shapes at nin 1024; a sweep of 1024 to 8192 outputs at nin 1024 and 4096, 16 and 32 rows, and the integrated `TileCall` kernel decide it on the next session. Groups at 17 to 32 rows keep one call a projection until then.
- Ring depth: s8 is best or within 0.6 us at every shape except q|k|v, where s4 cols2 is 1.5 us faster than s8 wide; one depth serves every product, so s8 stays.

mba190 times decode attention as `vec_chunks<G, S>`, G query heads of one KV head by S splits a block, against `llmx_attention_vec` at 16 streams of 520 to 640 tokens (us, then with the merge):

| arm | grid | us | with merge |
|---|---|---|---|
| production attention_vec, 20 splits | 5120 | 62.19 | 67.38 |
| g1s4 | 1280 | 62.63 | 69.82 |
| g2s2 | 1280 | 63.05 | 69.05 |

- Null: no variant beats production, so per-block overhead is not the decode attention's cost at this shape; it reads its K and V at about 610 GB/s, near the 3090's bandwidth.
- ncu failed in both arms with ERR_NVGPUCTRPERM: the rental container may not read the performance counters, which needs the host driver's NVreg_RestrictProfilingToAdminUsers=0 or a privileged container; the session now checks that before running ncu.

nsys at c16 of lever 1 (S, 881f46e4) with the host cache on and off (`--host-cache-bytes 0`), us per round:

| round | arm | rounds | span | host idle before first op | colprod | attn | twin | norm | prefill gemm | prefill attn | d2h |
|---|---|---|---|---|---|---|---|---|---|---|---|
| decode 16 rows | S | 1024 | 5649 | 620 | 2558 | 1890 | 225 | 212 | | | |
| decode 16 rows | SH | 1009 | 5068 | 6 | 2568 | 1914 | 231 | 213 | | | |
| prompt + 15 decode | S | 92 | 28376 | 604 | 2547 | 1850 | 994 | 1817 | 11402 | 7700 | 2987 |
| prompt + 15 decode | SH | 92 | 27451 | 179 | 2561 | 1863 | 996 | 1831 | 11495 | 7787 | |

- Under nsys S gave 1946 out tok/s and SH 1964 (tpot p50 7.76 and 7.71 ms). With lever 1 the copies overlap the prompt round (gaps -2257 us), and the host cache's remaining cost is the 620 us of host work ahead of each decode round's first op, about 11% of its span.
- With the host cache off, the 16-row decode span, 5.07 ms, already matches vLLM's 4.98 ms tpot. The gap to vLLM is the 92 mixed rounds of about 27.5 ms, a third of the wall time, and in them prefill attention takes 275 us a layer, about 4 TFLOPS against the tensor cores' rate.
- Plan, ranked by measured cost: prefill attention on BF16 tensor cores (7.7 ms a mixed round), the prefill gemm per projection (11.4 ms), the host cache's work before decode rounds (620 us a round), the prompt round's norm and twin (2.8 ms), then the grouped decode columns above (0.31 ms a step).

### Session S171 serving arms and microbenchmarks (2026-11-28, cuda160/s/results/20261128-0348-S171)

RTX 3090 (82 SMs, driver 580.178, Threadripper PRO 5975WX host), Qwen3-0.6B BF16 safetensors, `--dtype bf16`, 64 requests of 512 in and 128 out, out tok/s and p50 ms of two interleaved rounds; vLLM bf16 on the same card and files.

| arm | commit | c16 tok/s | c16 TPOT / TTFT | c1 tok/s | c1 TPOT | texts |
|---|---|---|---|---|---|---|
| D0, main | 4381ee72 | 1496 / 1496 | 10.05 / 67.3 | 347.6 / 347.2 | 2.70 | 99bacff1 |
| D1, D0 + BF16 tensor cores + lever 1 | 17857c0a | 1893 / 1906 | 7.99 / 54.6 | 334.9 / 334.9 | 2.84 | 1eacdd62 |
| G2, D1 + grouped decode columns | 818d8ae9 | 1918 / 1918 | 7.90 / 54.1 | 334.7 / 334.8 | 2.84 | 1eacdd62 |
| vLLM bf16 | | 2698 | 5.09 / 109.8 | 368.5 | | |

- Texts: D0 and D1 differ in replies 2 and 6; D1 and G2 are the same, and each arm is the same in its two rounds.
  The difference is the BF16 tensor-core commit (510707b2), which moves decode columns at bf16 from the exact F32 columns to the BF16 tile's bits and records its bound in docs/PRECISION.md; lever 1 was bit-identical on the same base in session 20261128-0107 (M e343b5ed against S 881f46e4, texts the same).
- c16 +27% D0 to D1: TTFT fell 67.3 to 54.6 ms and TPOT 10.05 to 7.99 ms, most of it the prompt round on tensor cores; lever 1 alone gave +2.3% in 0107 on another host, inside that session's 3% spread, so its share here is not separated.
- c1 -3.6% D0 to D1 (TPOT +0.14 ms a step, TTFT better): lever 1 was not slower at c1 in 0107, and D0 issues as many launches at one row, so the cost is the one-row BF16 columns (`llmx_bf16_cols1`) or the head against D0's exact F32 one-row product; no D0 profile at c1 exists yet.
- G2 against D1: +0.6% to +1.3% at c16 (TPOT 7.99 to 7.90), nothing at c1, where `brain_columns` still launches each projection's `cols1` alone.

mb192, the twin columns at 16 and 32 rows, narrow (`bf16_cols`, a warp 16 outputs) against wide (`bf16_cols_wide`, a block of 16 warps 16 outputs), bits the same in every cell, us of run 1 (run 2 within 1 us):

| rows, nin | blocks a compute unit where wide wins | wide loses most |
|---|---|---|
| 16, 1024 | 0.78; 3.12 to 4.68 by 0.2 to 1.7 us | 1.17 to 2.73, by 2.5 to 3.2 us |
| 16, 4096 | 0.78; 3.12 to 3.90 by 2.3 to 4.2 us | 4.29 and 4.68, by 9.4 and 9.1 us |
| 32, 1024 | 0.78 | 3.12 to 3.90, by 6 to 8 us |
| 32, 4096 | 0.78; 4.29 and 4.68 by 7.0 and 9.3 us | 3.12, by 36.8 us |

- The narrow build's eight-stage ring holds 32 KB a warp at two tiles and 24 KB at four, so an SM keeps 3 and 4 of its one-warp blocks: narrow steps up at 3 and 4 blocks a compute unit (16 rows, nin 4096: 46.0 us at 224 blocks, 72.6 at 256), and wide wins only the start of narrow's second wave.
- Groups at 16 rows: q|k|v grouped wide 21.37 us against 27.12 for the production calls, gate|up 25.65 against 27.93; at 32 rows q|k|v grouped wide 29.06 against 33.63 is not taken, and gate|up grouped wide loses (36.00 against 30.97).
- Edge set from this: at two tiles one projection takes wide from 3 to 4 blocks a compute unit (the 4 to 5 band tied at nin 1024 and lost 9 us at nin 4096) and a group from 3 to 5, which keeps gate|up's launch merge; no Qwen3-0.6B call changes kernel.
- Untried: a grouped narrow launch (estimated 24.1 to 24.4 us for gate|up from the single 6144 timing) and a four-stage narrow ring (6 warps an SM; mb190 q|k|v 15.56 us against 17.04 wide) could remove the wide band above one block a compute unit.

mba193, prompt attention at head dim 128 against a double softmax, us of run 1 (run 2 within 1.5%):

| shape | A production tile | B 2-head FMA | C f16 mma x3 | D f16 mma x2 | T1 f16 mma x1 |
|---|---|---|---|---|---|
| S1 1x512 | 187.7 | 223.8 | 166.8 | 149.2 | 131.7 |
| S2 16x512 | 2700.9 | 2620.4 | 2327.6 | 1491.7 | 1130.2 |
| S3 1x512 at 512 history | 521.1 | 489.4 | 453.2 | 342.2 | 274.8 |
| S4 1x256 at 16128 history | 6224.6 | 6012.5 | 4797.6 | 4088.1 | 3521.8 |
| S5 1x512 dominant key | 188.1 | 223.9 | 166.9 | 149.4 | 131.8 |
| err max, S2 | 1.00e-7 | 1.00e-7 | 2.52e-7 | 2.66e-7 | 1.59e-4 |

- B keeps A's bits in every shape but loses 19% on S1, the shape the server's prompt rounds take (one 512-token prompt a round), so it is a null.
- C and D have the same maximum error on every shape: two f16 terms already carry 22 bits, and what is left is the tensor core's own truncated sum.
- S1's A at 188 us is below the 265 to 275 us a layer nsys measured in the server's prompt rounds; a replay of a real round's views comes before any design on S1.

f16-probe fits the f16 m16n8k16 mma as `mba193` issues it on sm_86 against 288 sum models over 15 sets, 7.68 million outputs: one model, `1:rz:rz:field:k8:cfirst`, has no miss in any set.
It reads: the 16 products are two chained sums of 8, C enters the first as a ninth term, every term is aligned to the largest by its inputs' exponent fields with one guard bit and truncated, and the result is truncated to F32.
Truncation biases a sum of terms of one sign toward zero, which the set's mean signed error over sign-symmetric V cannot show; D needs a one-signed V set at 16k history and products started from zero, as `bf16_cols` starts them, before a docs/PRECISION.md entry is proposed.

mbg194 ran without cuBLAS (the vLLM venv library did not load), so it gives the prompt tile alone: at 128 rows q|k|v 32.54 us (33 TF) and gate|up 43.91 (37 TF), a layer 165 us fused against 214 separate.
A copy of the tile and its swapped grid keep production's bits and time 3 to 8% under it, which the next session reruns in the other order before reading it as a grid effect; ncu is still refused (ERR_NVGPUCTRPERM).

### Session S197 serving arms and microbenchmarks (2026-11-28, cuda160/s/results/20261128-0624-S197)

RTX 3090 (82 SMs, driver 615.71.09, EPYC 7702 host), Qwen3-0.6B BF16 safetensors, `--dtype bf16`, 64 requests of 512 in and 128 out, out tok/s and p50 ms, two rounds interleaved D0 T1 D1 G3 G3 D1 T1 D0; vLLM 0.33.0 bf16 on the same card and files. This host is not S171's, so its figures do not subtract from S171's.

| arm | commit | c16 tok/s | c16 TPOT / TTFT | c1 tok/s | c1 TPOT / TTFT | texts |
|---|---|---|---|---|---|---|
| D0, main's Inkling head | 4381ee72 | 1556 / 1602 | 9.73 / 65.8 | 355.1 / 355.8 | 2.65 / 24.5 | 99bacff1 |
| T1, D0 + BF16 tensor cores | 510707b2 | 1903 / 1857 | 7.91 / 58.0 | 348.0 / 347.5 | 2.72 / 22.5 | 1eacdd62 |
| D1, T1 + lever 1 | 17857c0a | 2023 / 2016 | 7.47 / 50.2 | 349.2 / 348.8 | 2.73 / 19.5 | 1eacdd62 |
| G3, D1 + grouped decode columns | f9f6e2e5 | 2030 / 2065 | 7.44 / 50.3 | 349.5 / 348.7 | 2.73 / 19.6 | 1eacdd62 |
| vLLM bf16 | | 3235 | 4.38 / 76.9 | 386.3 | 2.47 / 17.6 | |
| G3 / vLLM | | 63.3% | 1.69x / 0.65x | 90.4% | 1.11x / 1.11x | |

- Texts: T1, D1 and G3 are the same in every round, so lever 1 and the grouped columns keep every bit; D0 and T1 differ at replies 2 and 6, the tensor-core commit's declared change. `backend-cuda` on G3 passes on the card (119938 checks).
- c16: the tensor cores give +22% / +16% (T1 against D0), lever 1 +6.3% / +8.6% (D1 against T1, now separated), the grouped columns +0.3% / +2.4%.
- c1 -1.7% D0 to G3, TPOT +80 us: nsys of 20 requests (rig `prof.txt`) puts decode-1 rounds at D0 1596 us of columns plus 356 us head against D1 2033 us with the head inside, a span of 2723 against 2796 us; launches 373 each and no graph launches in either.

mbc197, one-row and few-row columns at the Qwen3-0.6B shapes, us, D0's products (`llmx_matmul_bf16` at 1 row, `cols_few_bf16` above) against `llmx_bf16_cols1` at 8 and 16 outputs a block (production picks 8 where 16-output blocks fall short of the compute units), bits the same at 8 and 16:

| 1 row | D0 | cols1 at 8 | cols1 at 16 | production pick |
|---|---|---|---|---|
| q 2048x1024 | 9.01 | 10.50 | 8.04 | 16 |
| k 1024x1024 | 6.08 | 6.72 | 5.90 | 8 |
| o 1024x2048 | 7.71 | 9.00 | 8.07 | 8 |
| gate 3072x1024 | 10.79 | 11.39 | 10.10 | 16 |
| down 1024x3072 | 10.14 | 12.34 | 10.72 | 8 |
| head 151936x1024 | 356.89 | 434.95 | 356.23 | 16 |
| layer chained | 59.38 | 60.77 (pick) | 54.16 grouped at 16 | |

- 16 outputs a block beat 8 in every cell from 1 to 8 rows: below that, half of each block's warps run their mma and loads on outputs the block drops.
- A grouped `cols1` copy (q|k|v, gate|up, k|v at 16 outputs) has the same bits as the separate calls; at 1 row q|k|v 14.19 us against D0 19.66 and gate|up 18.24 against 21.56, and a step of 28 layers and the head 1.873 ms against D0 2.020 and production 2.058 (chained, so warmer than the server; the isolated sums put production 2.4 us a layer behind D0, about 68 of the 81 us nsys shows).
- From 5 rows up D0's few-row products fall behind: at 8 rows the step is D0 2.994 ms against 2.138 for production.
- Left after grouping: o and down at 16 outputs are 5% behind D0 at 1 row with 64 blocks on 82 SMs; 12 or 13 outputs a block (79 to 86 blocks) is the next arm.

mba197, prompt attention at head dim 128, f16 x2 mma (D) against the production tile (A), every row sampled, one-signed V shapes at 16k history; the gate asked D's relative signed error to stay within 2e-8 of A's:

| shape | A rel. signed | D rel. signed | D - A paired mean (se) |
|---|---|---|---|
| S6 1x256 at 16128 | -3.31e-8 | -7.89e-8 | -2.29e-8 (3.7e-9) |
| S6 seed 1 | -6.07e-8 | -8.02e-8 | -9.78e-9 (3.8e-9) |
| S6 seed 2 | -5.10e-8 | -7.98e-8 | -1.44e-8 (3.7e-9) |
| S6 q scale 1 | -1.91e-9 | -6.13e-8 | -2.97e-8 (3.8e-9) |
| S7 1x512 | -1.39e-9 | -7.62e-8 | -3.82e-8 (3.6e-10) |
| S8 16x512 | -8.58e-10 | -7.06e-8 | -3.55e-8 (3.6e-10) |

- D fails the bias gate: its excess is -1.9e-8 to -7.5e-8, every shape but seed 1 over 2e-8, and many standard errors from zero; C (f16 x3) shows the same bias, so it comes from the instruction's truncated sum, not from the split of P. No docs/PRECISION.md entry is proposed; an opt-in class would need its own calibrated budget.
- D's speed: S7 133.8 us against A 190.1, S8 1330 against 2641, S6 3488 against 6626.
- A itself at q scale 8 (one key dominant over 16k): relative signed error -6.5e-6, mean signed -3.3e-6, about 30 times D's; the 16k HF sequences show no miss, so it is a record, not a failure.

bf16-probe fits mma m16n8k16 with BF16 inputs on sm_86 against 576 sum models over 15 sets, 3.84 million outputs: `1:rz:rz:inputs:k8:cfirst` and `1:rz:rz:field:k8:cfirst` have no miss, which with C at +0 is the calibrated `1:rz:rz:inputs:k8` (docs/PRECISION.md, BF16 group sums of the CUDA BF16 tile).

mbg194 against cuBLAS 13 (vLLM's), the BF16 prompt tile per layer, us, x28 in ms; bits of the tile's copies the same, cuBLAS within 5e-6 of max:

| rows | tile separate | cuBLAS separate | tile fused | cuBLAS fused | twins |
|---|---|---|---|---|---|
| 128 | 160.5 | 108.5 | 128.6 | 87.4 | 12.3 |
| 256 | 189.6 | 149.9 | 177.3 | 133.9 | 14.4 |
| 512 | 312.3 | 232.9 | 309.4 | 245.7 | 24.4 |
| 2048 | 1227.9 | 725.5 | 1252.7 | 701.8 | 121.7 |

- The tile holds about 45 to 50 TF from 512 to 2048 rows, cuBLAS 55 to 90; warm L2 changes nothing and the copy and swapped grid 3 to 9%, so it is not the grid or the cache. A 512-row prompt is 8.74 ms of tile against 6.52 of cuBLAS over 28 layers.
- The review's reading: operand reuse per warp, 16 mma for 8 fragment loads and a barrier every 32 of k on four warps a 64x64 tile; the next arm is 64x128 or 128x128 on eight warps, the same bits since each output's k order stays.

## Flash-Next Q4 prefill on MI50

On 2026-12-03 a diagnostic build of `fa41d1bcd` ran Qwen3.8-Flash-Next-UD-Q4_K_XL with ROCm block-int8 activations, f16 K and V caches, and four MI50s in two tensor-parallel pairs. A placement control kept the same device pairs (0+3 and 1+2) and 24 layers per pair. It varied how often execution crossed from one pair to the other.

| Placement, in measurement order | Prompt slices | PP2048 (tok/s) | TG128 (tok/s) |
|---|---:|---:|---:|
| 12 four-layer bands | 7 | 1602.86 | 76.48 |
| 2 contiguous bands | 8 | 1637.96 | 76.39 |
| 2 contiguous bands, reverse run | 8 | 1638.11 | 75.04 |
| 12 four-layer bands, reverse run | 7 | 1583.18 | 75.79 |

Each cell is the mean of four timed repeats after warmup, with a prompt batch cap of 320. Contiguous placement measured 2.19% and 3.47% higher prefill and 0.12% and 0.99% lower decode. The adaptive slicer chose a different number of chunks for each placement. The rig also moved the containers off the requested timing CPUs because the launch omitted the scheduler labels. The forward run changed CPU masks during the second arm. Both reverse arms ran on the shared cores after loading. These observations leave the effect of placement alone unresolved.

A follow-up diagnostic fixed the prompt at eight 256-token slices on the same pair layout. Each placement ran four warmed repeats with the same effective CPU mask. With twelve alternating bands, mean prefill was 1539.06 +/- 18.29 tok/s. With two contiguous bands it was 1498.43 +/- 2.26 tok/s (-2.64%). Decode was 76.88 +/- 0.55 and 70.31 +/- 12.31 tok/s respectively. The fixed-slice run also used a different prompt cap and CPU allocation from the adaptive runs. The prefill result changed direction, and decode varied widely in the contiguous run. These measurements do not support changing the default placement.

A separate 448-token prompt with the 12 bands ran two slices of 224 tokens through all 12 stages. Across four devices, 1,684 dense Q8 tile calls took 224.21 of 978.24 summed device-ms (22.9%). The two costliest shapes used the same 224-row activation layout. An operator replay used released Q8 weights and generated block-int8 activations. Median kernel times below are from 24 unprofiled pairs on one MI50. Counter collection ran separately.

| Input x output | Regular 64 outputs (us) | Wide 128 outputs (us) | Wide / regular bytes fetched | L2 hit rate, regular / wide |
|---|---:|---:|---:|---:|
| 2560 x 5120, first member's QKV shard | 296.48 | 348.32 | 2.53x | 86.4% / 71.3% |
| 320 x 10240, hyper-connection up projection | 125.68 | 163.60 | 3.03x | 82.0% / 81.2% |

Both kernels gave identical output bits and passed sampled scalar checks. The wide QKV kernel executed 22% fewer LDS instructions and 33% more vector memory reads. The shipped kernels also differ in workgroup order and register use (81 and 108 VGPRs). Fetch traffic alone does not isolate the effect of output width.

For the 10240 x 320 hyper-connection down projection, a second replay varied how many pieces computed the dot product across its input dimension. It timed the shipped regular tile and its reduction together. On the same 224 rows, 14 pieces (the runtime choice) took 103.20 us, eight took 100.56 us, four took 125.44 us and one took 263.20 us. Eight pieces won 24 of 24 pairs against 14. Regrouping the F32 sums changed 59,129 of 71,680 outputs, with a maximum absolute difference of 0.00000164 on these inputs. Each partition passed its own ordered scalar checks. These operator results do not establish model accuracy or throughput for a changed partition.

A separate replay varied workgroup order at fixed tile width on the real Q8 weights. At 224 rows the regular tile took 295.60 us for the 2560 x 5120 projection and 117.44 us for the 320 x 10240 projection. Linear workgroup order took 301.68 and 121.60 us. The tall tile took 349.36 and 152.88 us with its shipped order, and 351.68 and 161.60 us with four-group ordering. These are medians of 24 measured calls per case after warmup. The output-byte comparisons and scalar checks passed. Both projections kept their shipped workgroup order.

## gfx906 kernel set: the Q4_K prompt tile (2026-12-05, perf/qwen4-q4k-hand-tile)

By default (`--kernels default`, the branch's `--kernels tuned`), the kernel plan's `prompt_tile` rows run `llmx_q4_k_tile8_gfx906` (docs/src/backends-rocm.md, docs/KERNELS.md) in place of the generic 8-bit Q4_K 64-output and tall tiles on gfx906, one launch a projection with no partials buffer and no reduce kernel.
It takes only a call the generic tile runs unsplit and covers the whole inner dimension, folding its sums into the output once, so its bits are the generic tile's; a split call runs the generic split.
Split calls were taken at first, the kernel counting a part in blocks and adding it to the total every second block, but a device trace of Qwen3.8-Flash-Next at int8 on two MI50s (pp2048, 1024 rows a call, one device) showed the split classes losing in the model.
Per class, generic against the hand tile: 8192 outputs 276.6 against 218.2 us (0.79x), 2048 outputs 330.7 against 310.7 us (0.94x) and 4096 outputs 740 against 724 us (0.98x) unsplit, while the 256-output calls, split 4 to 15 ways, took about 114 ms with their reduce against 176 ms, and the 64-output calls (8 parts) 23.1 against 90.5 us.
At pp512 (256 rows a call) the unsplit classes took 0.66x, 0.76x and 0.80x.
The same trace found the tile's launches dropping the kept twin of their activations, as the float kernels do, so the next product of the same activations rebuilt it (+9.3 ms a pass at pp2048); the core keeps the twin across this kernel.
Without the split path the kernel is 2690 instructions in place of 2855 (16 `v_add_f32` in place of 80), and a microbenchmark on one MI50 over 8192, 4096 and 2048 outputs by 2048 inputs at 64 to 2048 rows (7 rounds, bits equal in every cell for both adds) timed the two within 0.998 to 1.012 of each other.
A 64-register build of the same kernel was not a win at the rows the two-device model launches: against the 74-register kernel it took 0.97 to 1.04 at 256 rows, 0.996 to 1.12 at 1024 rows and 0.995 to 1.14 at 2048 rows, winning only at 449 rows (0.88 to 0.97).

## gfx906 kernel set: the short-row rule and the tiles' code prefetch (2026-12-07, lt8fix1/lt8-readers)

The set's tile lost to the generic 8-bit tile on short calls of file rows, so `gpu_shape::hand_tile` takes a call of at most 2048 inputs from 64 rows at an output of at least 4096 and from 128 rows below that (`kHandRowsWide`, `kHandRows` in shapes.h); backend-rocm's `set_tile` runs 63, 64, 127 and 128 rows.
The generic tiles that then take the short calls read their code into L2 at entry (docs/src/backends-gpu.md, Code prefetch); their VGPRs went from 76 to 77, 77 and 83 in the gfx906 int16dot module, with no spill and no scratch, still 3 waves by VGPR.
Qwen3.8-Flash-Next at int8 on two MI50s (tw2, `--lookup-storage device`), bench prefill, 3 rounds of rotated arms, each cell the median of its 3 runs, on a host at load 17 to 59: main 717341c21, the rule alone and the rule with the prefetch.

| Prompt | main tok/s (round spread) | rule alone | rule and prefetch | generic kernels |
|---|---|---|---|---|
| 20 | 475.3 (3.7%) | 474.2 (-0.2%) | 483.8 (+1.8%) | 477.4 (+0.4%) |
| 64 | 902.5 (1.5%) | 903.8 (+0.1%) | 919.1 (+1.8%) | 908.9 (+0.7%) |
| 128 | 1316.2 (1.2%) | 1316.6 (+0.0%) | 1324.2 (+0.6%) | 1307.6 (-0.7%) |
| 512 | 1976.1 (0.3%) | 2008.2 (+1.6%) | 2029.7 (+2.7%) | 1981.8 (+0.3%) |
| 2048 | 2476.5 (0.2%) | 2539.2 (+2.5%) | 2541.9 (+2.6%) | 2473.3 (-0.1%) |

The Q8_0 file launches no Q4_K tile, and the same arms on it stayed within main's spread outside rounds in which every run of a cell stalled under the host's load.

## Prompt pass width on the MI50 (2026-12-13, perf/prompt-slice-auto on a78edf3e4)

A prompt pass of more rows reads faster on MI50s under ROCm up to 8192 rows, most on a MoE model, whose routed experts get more rows each and fill their 64-row tiles.
With no `--ubatch`, a command other than `serve` therefore takes 8192 rows a pass on one card or a tensor group where the whole request fits at it, then 4096, then 2048 (`DeviceProfile::prompt_rows_most`, `docs/src/model-place.md`, the prompt chunk).
`generate --chat` on a 16k-token file, 64 greedy tokens, `--kv-tokens 20k`, build 215597d94 with `--ubatch` named, off the timing lanes at a load of 25 to 59, one or two samples a cell, greedy ids equal in every row; prompt tok/s:

| Model, devices | 2048 rows | 4096 | 6144 | 8192 | 8192 against 2048 |
|---|---|---|---|---|---|
| Qwen4-35B-A3B Q8_0, int8, two MI50s, tensor width 2, 17690 tokens | 2835.8, 2848.4 | 3062.6 | 3171.3 | 3157.4, 3177.2, 3177.4, 3182.0 | +11.3 to +12.0% |
| Qwen3.8-27B Q8_0, two MI50s, tensor width 2, 17719 tokens | 471.1 | 476.2 | | 479.8 | +1.8% |
| Qwen3-14B Q8_0, one MI50, 16885 tokens | 361.6, 360.8 | 361.6 | | 363.0 | +0.4% |
| Qwen3-14B Q8_0, int8, one MI50 | 471.2, 471.1 | | | 477.6, 425.5 | +1.4%, -9.7% at a load of 55 |
| Qwen3.5-9B Q4_K_M, one MI50, 17677 tokens | 855.6 | 864.0 | | 865.8 | +1.2% |
| Qwen3.5-9B Q4_K_M, int8, one MI50 | 1115.3 | | | 1188.7 | +6.6% |

On Qwen4-35B-A3B a member's activations and scratch take 4.47 GiB at 8192 rows, 3.41 at 6144 and 1.27 at 2048, beside 18.55 GiB of weights on a card of 32.
A profile of the 8192-row pass at a context of 8192 to 16383 tokens has the routed experts' tiles at 41% of the card's 8-bit dot peak against 28% in 2048-row passes, and the dense tiles at 49.5% against 45%.
A 584-token prompt reads the same with either chunk, since a pass takes the prompt's rows: 2592.6 and 2618.1 tok/s at 2048, 2625.2 at 8192, and one sample of 1278.8 at a load of 50.
Not taken: more than 8192 rows; 6144 already has the gain, and a wider pass adds memory for none.
A layer split keeps its own slices (`prompt_rows_staged`, the pipelined split's cuts), and `serve` keeps its chunk until wide passes are measured under it.
The wider pass takes only memory nothing else asks for: the fit keeps it where the KV budget, the checkpoints, the marks and a drafter still fit whole, a request with an expert cache does not take it, since the cache's slots fill what the split leaves a card, and a lookup table that would leave its card for the file steps the pass down first (`docs/src/model-place.md`, the prompt chunk).
An R9700 keeps its chunk on both backends: its Vulkan row and its ROCm row name 2048 rows and no wider pass (The R9700's ROCm prompt pass, below).
On a timing lane, Qwen4-35B-A3B Q8_0 at int8 on two MI50s, tensor width 2, `generate` with no `--ubatch`, base a78edf3e4 (B, 2048 rows a pass) against the branch's code at b8cf11c84 on it (S), both built the same way, 3 rounds rotated, greedy ids equal per prompt in every run; median tok/s:

| Prompt tokens | prompt B | prompt S | change | decode B | decode S |
|---|---|---|---|---|---|
| 17690 (`--chat`, 256 tokens) | 2792.96 | 3097.04 | +10.9% | 138.49 | 137.82 |
| 2334 (128 tokens) | 3027.95 | 3316.75 | +9.5% | 138.21 | 138.58 |
| 584 | 2615.14 | 2606.87 | -0.3% | 147.38 | 148.66 |
| 252 | 2063.01 | 2048.58 | -0.7% | 148.76 | 148.77 |

Prompts under 2048 tokens take one pass of their own rows either way, so their -0.3 and -0.7% are the layout band.
`bench` at 16384 prompt tokens on the same two cards off the lane read 3150.43 tok/s in 2 passes against 2808.69 in 8, ids equal; Qwen4-35B-A3B Q4_K_M on one MI50 with no `--ubatch` read 1949.86 against 1860.94 (+4.8%), and 1927.47 at `--ubatch 4096`.
Four-card groups take the same rule: on four MI50s at tensor width 4, one round off the lane, ids equal, Qwen3.8-27B Q8_0 read 17719 tokens at 914.63 tok/s with 8192 rows against 901.55 and 901.69 at the default and 903.04 at 4096 (+1.4%), and Qwen4-35B-A3B Q8_0 at 3984.84 with 8192 rows against 3639.41 at 2048 (+9.5%).

## Regime table

The kernel plan's tables in `src/backends/gpu/kernel_table.hpp` (docs/src/backends-gpu.md, Kernel selection) are the one place that says where a kernel runs in place of the generic kernel that gives the same bits: `kPlaceRows` for one decode row, `kStagedRows` for the staged rows of F32 and BF16 and `kPromptTileRows` for the gfx906 set's Q4_K tile, whose rows also name the layout they read and take one projection.
A row is one measured box of a call: its rows, the weight's width and outputs, its columns, its weights and its outputs times rows, each an inclusive span.
A call no row holds runs the generic kernel, and what a kernel can compute at all (block counts, grid fits, a repacked layout) stays with that kernel's launch code, not here.
A row is added or moved with its measurement on this page: the kernel's time at the edge shapes against the generic kernel, its launch in a model's profile, and the model's tok/s for both arms.
A boundary is a constant of the code; nothing is timed at load, and no row names a model.

| Pick | Box | Generic kernel | Measured |
|---|---|---|---|
| `q4_k_place` (`llmx_q4_k_place8_1`) | weights at most 12288 x 4096, one column, int8 | `llmx_q4_k_rows8_1` | gfx906: 8192 x 2048 23.19 to 20.61 us a call, slower at 24576 x 4096; Qwen4-35B-A3B Q4_K_M, two MI50s, int8, decode 83.93 to 88.97 tok/s (`docs/STATUS.md`, the in-place rows block) |
| `q8_walk1` (`llmx_q8_0_rows16_1_walk1`) and `q8_row_wave` (`llmx_q8_0_rows16_1_single`) | one column, 16-bit activations: width at most 512 and at four outputs a wave `row_walk_waves_per_cu` waves a compute unit or more (7680 outputs on 60 units); width at least 4096 and at most 8 outputs a compute unit | `llmx_q8_0_rows16_1` | gfx906: Qwen3.8-Flash-Next Q4_K_XL at f16, both kernels on every card, decode 39.80 to 41.39 tok/s on four MI50s and 38.06 to 39.39 on six (`docs/benchmarks/mi50-q8-stream-rows-20261203.json`, `docs/benchmarks/mi50-q8-rows-six-20261203.json`) |
| `staged_f32` (`llmx_matmul_rows_staged_f32`) | width 2048, F32: at most 512 rows and at most 3072 outputs times rows; or at most 256 outputs and at least 65536 outputs times rows; or at least 257 outputs and at least 81920 outputs times rows | `llmx_matmul_rows_f32` | gfx906: 256x12 21.37 to 20.69 us and 256x13 21.87 to 21.96 us, 16x192 21.76 to 21.65 us and 16x224 23.79 to 24.39 us, 256x224 132.16 to 132.47 us and 256x256 147.47 to 145.19 us, 512x128 155.60 to 156.67 us and 512x160 188.57 to 183.85 us; Qwen4-35B-A3B Q8_0, two MI50s, tw2, int8, F32 rows+staged profile drops on both cards at P=128 (9.10 to 8.87 ms), P=269 (18.72 to 18.28 ms), P=512 (25.11 to 24.83 ms) and P=2048 (66.38 to 65.71 ms), generate pp269 1680.44 to 1691.45 tok/s median (+0.66%, 1679.12 to 1689.03 mean, control 1686.83) and pp1499 2945.24 to 2947.68 median (control 2942.74), bench pp512 2256.50 to 2256.31 median (2254.83 to 2256.57 mean, control 2252.93), greedy ids identical (`docs/STATUS.md`, staged F32 regime bounds) |
| `staged_bf16` (`llmx_matmul_rows_staged_bf16`) | BF16 rows past the column builds: width at least 256 and at least 12 outputs; or width 2048 and fewer outputs | `llmx_matmul_rows_bf16` | gfx906: SenseNova-Loop-9B BF16, one MI50, f16, a 524-token prompt 116.02 to 138.55 tok/s (control 115.86), greedy ids identical (`docs/STATUS.md`, the 12x8 BF16 block); the box below 12 outputs was not timed alone |
| `mat_tile` (`llmx_q4_k_tile16_mat`) | gfx1200 and gfx1201 (a wave of 32 lanes), Q4_K at 16-bit activations: every call the 16-bit tile takes, a group and a split call included | `llmx_q4_k_tile16` | gfx1201: `attn_output` 2048 x 4096 5225 to 824 us a call, the `qkv` group 12047 to 1952; Qwen4-35B-A3B Q4_K_M, one R9700, f16, a 2048-token prompt 1006.6 to 1830.9 tok/s and a 16323-token text 927.4 to 1589.1 (gfx12 matrix tile, below) |
| `routed_mat_tile` (`llmx_q4_k_routed_tile16_mat`) | gfx1200 and gfx1201 (a wave of 32 lanes), Q4_K at 16-bit activations: every routed group of a prompt, of any size | `llmx_q4_k_routed_tile16`, `_mid16`, `_narrow16` | gfx1201: a 2048-row expert step's routed Q4_K kernels 12598 to 3161 us, a 64-row step's 1124 to 646; Qwen4-35B-A3B Q4_K_M, one R9700, f16, a 2048-token prompt 1820.0 to 2856.1 tok/s and a 16323-token text 1586.0 to 2432.4 (gfx12 routed matrix tile, below) |
| `routed_mat_tile` (`llmx_q8_0_routed_tile16_mat`) | gfx1200 and gfx1201 (a wave of 32 lanes), Q8_0 at 16-bit activations: every routed group of a prompt, of any size | `llmx_q8_0_routed_tile16`, `_thin16` | gfx1201: the generic builds take 1.3 to 8.5 times as long a call (gfx12 routed Q8_0 matrix tile, below) |
| `mat_tile` (`llmx_q8_0_tile16_mat`) | gfx1200 and gfx1201 (a wave of 32 lanes), Q8_0 at 16-bit activations: every call the 16-bit tile takes, a group and a split call included | `llmx_q8_0_tile16`, `llmx_q8_0_tile16_tall` | gfx1201: the tile's device time in a 2048-row Qwen3-8B Q8_0 pass 2222 to 735 ms; Qwen3-8B Q8_0, one R9700, f16, a 1963-token prompt 806.3 to 1966.7 tok/s and a 16080-token prompt 502.1 to 778.3 (gfx12 Q8_0 matrix tile, below); its workgroups in bands of 8 output tiles, card 0300, 1995.8 to 2145.6 and 795.1 to 821.5 (gfx12 Q8_0 matrix tile order, below); 128 outputs a workgroup staged in shared memory, 2477.3 to 3257.8 and 1334.6 to 1548.8 (gfx12 Q8_0 matrix tile staged, below) |

## BF16 wide tile, BF16 prompt products on one MI50 (2026-11-27, INKVIS25, inkvis25/bf16-wide-tile on 3291c4ef)

BF16 weights had no prompt tile under HIP (`bf16_tile` is CUDA's tensor-core tile), so every BF16 prompt product took `llmx_matmul_rows_bf16`, about 0.37 TFLOPS: 1.38 s of the 2.12 s Inkling-2-Mini 1080p encode.
`f32_tile` now widens BF16 weights exactly as it stages them (`llmx_bf16_tile_wide`), the design Vulkan's `matmul_tile_wide.comp` uses for the same products.
Standalone microbench, production flags (gfx906, `-DLLMX_DOT16`), 1297 rows, min of 20 on one MI50:

| Product (nin -> nout) | rows kernel (1080p profile) | BF16 wide, unsplit | BF16 wide, 2 parts | F32 weights, unsplit |
|---|---|---|---|---|
| 1024 -> 1024 | 7.29 ms | 0.64 ms | 0.60 ms | 0.71 ms |
| 1024 -> 4096 | 22.6 ms | 1.47 ms | 1.63 ms | 1.60 ms |
| 4096 -> 1024 | 22.6 ms | 2.04 ms | 1.85 ms | 1.97 ms |

The widening costs nothing against F32 weights (the F32 arm reads twice the bytes), and the existing split rule is within 5% of the best part count at each shape.
Encode on the same MI50, `llmx-encode-image --repeat 4`, A (3291c4ef) and B interleaved over three rounds under the timing lock, median of 12:

| Image (tokens) | A | B | Vulkan RADV (INKVIS22) |
|---|---|---|---|
| 300x200 (40) | 51.3 ms | 25.9 ms | 51.4 ms |
| 800x600 (300) | 383.1 ms | 192.6 ms | 196 ms |
| 1920x1080 (1296) | 2120.3 ms | 1155.1 ms | 978 ms |

Short prompts lose: on Qwen3.5-0.8B BF16 safetensors the unconditional tile took pp8 from 909 to 498 tok/s and pp16 from 1243 to 973, while pp64 went from 1686 to 3039 and pp512 from 1873 to 4198, so `stand_in_rows_from` keeps calls below the measured crossover on the exact product.
The crossover on the same model, `bench --p N --n 1 --r 5`, A (3291c4ef) and the unconditional tile interleaved over two rounds under the timing lock (tok/s, round 1 / round 2):

| Prompt | Exact product | Wide tile |
|---|---|---|
| pp12 | 977 / 953 | 740 / 713 |
| pp16 | 960 / 1249 | 916 / 977 |
| pp20 | 1105 / 1206 | 839 / 1181 |
| pp24 | 1424 / 1424 | 1417 / 1404 |
| pp32 | 1251 / 1490 | 1678 / 1758 |
| pp40 | 1579 / 1537 | 2063 / 2068 |
| pp48 | 1607 / 1600 | 2507 / 2429 |

The tile is slower through 24 rows and faster from 32, so the MI50 HIP row sets `stand_in_rows_from` to 32.
The crossover is read against each prompt's own extent (the call's `RowRuns`), so a prompt keeps its path and its bits alone and batched beside others; a call without runs counts as one prompt.
With 32 set, three interleaved rounds against A (r2, median tok/s) give pp8 915 / 919, pp16 1247 / 1244, pp24 1416 / 1418, pp32 1514 / 1803, pp64 1701 / 3061 and pp512 1882 / 4208, and the encode 50.9 / 25.8 ms at 40 tokens, 382.7 / 192.7 at 300 and 2128.5 / 1174.6 at 1296.
The 1080p image is 3.32e-6 from HF float64 (bound 9.37e-6).

## Vision attention tile of 64 rows, `llmx_attention_tile64` on one MI50 (2026-11-28, INKVIS29 and INKVIS30, inkvis30/tile64-rpg2 on 801aaf3c)

At the encoder's real shapes (16 heads, 64 wide, f32 K/V, one non-causal view of 161, 1201 or 5185 rows, a 40-, 300- and 1296-token image) the tile spent its time in the LDS queue: every `shuffle_xor` of the butterfly and the row reduces was a `ds_bpermute_b32`, 68 of about 220 LDS operations a chunk.
Global loads and block order are not the limit: no K/V loads (k0) and head-major blocks (hm) were within 2% of the plain tile.
Standalone microbench, production flags (gfx906, `-DLLMX_DOT16`), median of 15 calls in ms, all arms bit-identical to a1:

| Arm | 161 rows | 1201 rows | 5185 rows | VGPR / waves |
|---|---|---|---|---|
| a1 plain tile, 32 rows | 0.069 | 1.576 | 26.32 | 79 / 3 |
| c1 two rows a lane group, 64 rows | 0.086 | 1.497 | 22.78 | 124 / 2 |
| c2 c1, weights by shuffle, no `ps` | 0.088 | 1.519 | 23.86 | 119 / 2 |
| c3 c2, total parked in the output | 0.091 | 1.562 | 24.49 | 105 / 2 |
| c4, c5 c3, c2 at three waves | 0.118, 0.116 | 1.536, 1.511 | 25.53, 24.92 | 84 / 3, spills |
| d0 a1, DPP exchanges (xor 4 by two row shifts) | 0.066 | 1.457 | 24.16 | 76 / 3 |
| e0 a1, `lane_xor` | 0.066 | 1.460 | 24.26 | 76 / 3 |
| d1 c1, DPP exchanges | 0.066 | 1.227 | 18.66 | 113 / 2 |
| e1 c1, `lane_xor` (taken) | 0.067 | 1.396 (mb5, min 1.208), 1.212 (mb6) | 18.44, 18.52 | 113 / 2 |

The permutes were what held two rows a lane group back: with them gone the 64-row tile wins at every size, so it is taken for every 64-wide view with no size rule; Vulkan's `full_tile_d64` is about 19.2 ms a call at 5185 rows.
`lane_xor` is the existing owner of a wave's xor exchange (swizzle for xor 4); the two-shift DPP xor 4 of d1 is no faster, so no second exchange is added.
The exchange change reaches the causal 128- and 256-wide tiles too, which keep 32 rows; same microbench, f16 K/V, causal, one view, bit-identical to before:

| Kernel, heads / KV heads | rows | before | after |
|---|---|---|---|
| `llmx_attention_tile` 32 / 8 | 128 / 512 / 2048 | 0.103 / 0.660 / 7.957 ms | 0.098 / 0.628 / 7.531 ms |
| `llmx_attention_tile256` 16 / 4 | 128 / 512 / 2048 | 0.270 / 1.674 / 24.47 ms | 0.259 / 1.607 / 22.95 ms |

`llmx_attention_rel_tile` takes the same exchanges and was not timed on its own.

Removal arms on the 64-row tile at 5185 rows (18.35 ms, diagnostic, bits differ): no V products 11.66 ms, no `expf` 17.58 ms; loading the next chunk a chunk ahead, as the REL tile does, takes 136 VGPRs, one wave a SIMD and 25.68 ms, so it is not taken.
The weight rows `ps` were TK floats apart, so the eight row groups of a wave met one bank; padding a row to TK + 8 floats gives every group its own banks, bit-identical (ms a call):

| Kernel | rows | TK rows | TK + 8 |
|---|---|---|---|
| `llmx_attention_tile64` | 161 / 1201 / 5185 | 0.066 / 1.276 / 18.43 | 0.072 (min 0.064) / 1.164 / 17.89 |
| `llmx_attention_tile` | 512 / 2048 | 0.630 / 7.537 | 0.620 / 7.420 |
| `llmx_attention_tile256` | 512 / 2048 | 1.568 / 22.21 | 1.567 / 22.18 |

In the butterfly a lane kept its own or its partner's half by a select, about 150 `v_cndmask` a chunk; reading lane l's j-th key as key j ^ l makes each step its own value plus its partner's with no select, the same sums in the same order (ms a call):

| Kernel | rows | selects | keys j ^ lane |
|---|---|---|---|
| `llmx_attention_tile64` | 161 / 1201 / 5185 | 0.065 / 1.162 / 18.22 | 0.062 / 1.102 / 17.35 |
| `llmx_attention_tile` | 512 / 2048 | 0.622 / 7.524 | 0.733 / 8.666 |
| `llmx_attention_tile256` | 512 / 2048 | 1.568 / 22.20 | 1.722 / 24.55 |

It is taken for the 64-row build alone (`XK`), whose 113 VGPRs grow to 125 at the same two waves; the 32-row builds keep the selects and compile to the instructions measured above.
Issuing the next chunk's loads before the V phase (pb) takes 137 VGPRs and one wave and 24.25 ms at 5185 rows; with the key order as well (pab) it takes 151 VGPRs and was not timed.

In the model, `llmx-encode-image --repeat 4` on one MI50 (renderD136), median of the 12 repeats of 3 interleaved rounds in ms: A is inkvis29/vision-rocm 801aaf3c and B this change on ROCm, V is Vulkan on 801aaf3c.
The encode rows of B are bit-identical to A for all three images (host load 20 to 24):

| Image, tokens | A ROCm | B ROCm | V Vulkan | B / V |
|---|---|---|---|---|
| photo 300x200, 40 | 25.5 | 25.4 | 51.8 | 0.49 |
| 800x600, 300 | 185.2 | 173.9 | 196.7 | 0.88 |
| 1080p, 1296 | 1080.3 | 866.7 | 959.0 | 0.90 |

| `route_bf16` (`llmx_moe_step_route_j4_bf16` over a BF16 copy, `docs/src/backends-gpu.md`, BF16 route copy) | one row, width 2048, 256 outputs: a decode row's F32 router and its row gate, both BF16-exact | `llmx_moe_step_route_j4` | gfx906: 17.44 to 14.88 us a launch alone; in the model 17.61 us a call (main) and 17.49 (layout control) to 15.67 us; Qwen4-35B-A3B Q8_0, two MI50s, tw2, int8, `bench --profile` tg8 over 4 rounds in a Latin square, device time a token 10131.7 (main) and 10036.0 (control) to 9951.4 us, tg8 125.74 and 125.27 to 128.66 tok/s, pp512 level, greedy ids identical (`docs/STATUS-2026-12.md`, Qwen4 router reads a BF16 copy) |

## F8_E4M3 decode columns on CUDA: compiled code (2026-12-10, perf/cuda-f8-columns on ec49c9239)

Measured on the build, toolkit 12.9, sm_86, from the ptxas report and `cuobjdump -sass` of the f32 module; the device run's tok/s are in the next section.
The build tree carried `fix/cuda-delta-split-build` and `fix/cuda-half8-16y-spill` on top of each arm, which main ec49c9239 needs to compile and to pass `cuda-sass`.

| kernel | wave holds | registers | stack frame, spill (bytes) | batched loop (instructions) | FFMA | weight words, scales (LDG 32-bit) | X loads (LDG 128-bit) | instructions per multiply-add | per decoded code |
|---|---|---|---|---|---|---|---|---|---|
| `llmx_matmul_f8_e4m3` (one row, unchanged) | 4 outputs by 1 row | 164 | 0, 0 | 3810 | 128 | 32, 16 | 8 | 29.8 | 29.8 |
| `llmx_matmul_cols_few_f8_e4m3` | 2 outputs by 2 rows | 180 | 0, 0 | 1991 | 128 | 16, 8 | 16 | 15.6 | 31.1 |
| `llmx_matmul_cols_many_f8_e4m3` | 1 output by 4 rows | 172 | 0, 0 | 1091 | 128 | 8, 4 | 32 | 8.5 | 34.1 |

- The batched loop is `kF8Batch` = 4 steps of 256 inputs; none of the three has an LDL or STL, and the single-step loops take 963, 517 and 294 instructions for 32 FFMA.
- The decode is the loop: about 30 instructions a weight code in all three (LOP3 962, 480 and 240; FMUL 401, 208 and 104; I2FP 128, 64 and 32; HADD2 128, 64 and 32), so sharing a decoded word across G rows of X divides the instructions a multiply-add by nearly G.
  The remaining cost a code grows by 4% and 14% as the wave carries more chains.
- `llmx_matmul_f8_e4m3`'s SASS is identical to main's, and on ROCm the `.text` of the f32, int16 and int16dot code objects is identical to main's on all 13 targets, since the two entries are CUDA-only.
- Not tried: 2 outputs by 4 rows (16 chains of 8 lanes; the 2 by 2 build is already at 180 registers) and a table decode in place of the arithmetic one.

## F8_E4M3 decode columns on CUDA: tok/s on two RTX 3090s (2026-12-10, perf/cuda-f8-columns on ec49c9239)

One device run on two RTX 3090s (sm_86, driver 620.70.06, default clocks), the change `0.3.0+ga5d84738f684` against main `0.3.0+g2b8a22f72a1d`, both built with the two fix picks the compiled-code section above names.
Serving: `serve --max-seqs 4 --ctx-size 24576`, 256 tokens after prompts of about 512 tokens at 1, 2 and 4 requests and one of about 15.4k tokens at 1, two rounds in the order main, change, change, main on the same prompts, the median decode tok/s of a request; the streamed text of every request is equal between the arms in all 17 cells.
Bench: `bench --p 512 --n 64 --r 2 --seqs N --profile`, the batched decode tok/s of all sequences.
The 8B runs on `cuda:0`, the 27B on `cuda:0,cuda:1 --tensor-width 2`, both at dtype auto (f16); the monitor saw no process beside the server, the client and the test.

| model | cell | main tok/s | change tok/s | change / main |
|---|---|---|---|---|
| Qwen3-8B-FP8 | serve c1, a request (2 rounds) | 55.13, 54.22 | 54.51, 54.19 | -1.1%, -0.1% |
| Qwen3-8B-FP8 | serve c1, 15.4k prompt | 43.62 | 43.21 | -0.9% |
| Qwen3-8B-FP8 | serve c2, a request | 13.70, 13.55 | 47.44, 49.71 | 3.5x, 3.7x |
| Qwen3-8B-FP8 | serve c4, a request | 10.26, 10.00 | 33.60, 33.25 | 3.3x, 3.3x |
| Qwen3-8B-FP8 | bench 2 sequences | 25.43 | 100.61 | 3.96x |
| Qwen3-8B-FP8 | bench 4 sequences | 48.87 | 144.30 | 2.95x |
| Qwen3-8B-FP8 | bench prompt 512 | 911.72, 908.96 | 909.86, 906.62 | -0.2%, -0.3% |
| Qwen3.8-27B-FP8, width 2 | serve c1, a request | 30.23, 30.02 | 30.04, 29.93 | -0.6%, -0.3% |
| Qwen3.8-27B-FP8, width 2 | serve c2, a request | 7.90, 7.62 | 27.69, 28.47 | 3.5x, 3.7x |
| Qwen3.8-27B-FP8, width 2 | serve c4, a request | 8.53, 7.65 | 17.01, 17.34 | 2.0x, 2.3x |
| Qwen3.8-27B-FP8, width 2 | bench 2 sequences | 15.19 | 57.12 | 3.76x |
| Qwen3.8-27B-FP8, width 2 | bench prompt 512 | 430.92 | 431.25 | +0.1% |

- Path witness from the profile: main runs decode rows of two and four through `llmx_matmul_rows_f8_e4m3`, 661 and 684 ms of the 8B bench's device time, which settles that main's decode columns did not take the tile; the change runs `llmx_matmul_cols_few_f8_e4m3` (154 ms) at two and `llmx_matmul_cols_many_f8_e4m3` (215 ms) at four, and on the 27B 121 ms a card against 530.
- A single request runs `llmx_matmul_f8_e4m3`, whose SASS is the same in both arms, so its -0.1 to -1.1% is code layout, inside the band `AGENTS.md` (Principles) describes.
- Main's decode at two requests is below its one-request rate on both models, since every decode row ran the rows kernel on its own; the change puts the 8B's 2-request rate at 0.9 of one request's and its 4-request total at 2.5 times one request's.

## Vulkan tensor group on Windows (2026-12-11, perf/r9700-tw2)

Two Radeon AI PRO R9700 cards under AMD's Windows Vulkan driver, a tensor group of width 2 on Qwen3-8B Q8_0 and Q4_K_M.
Windows has no dma-buf or sync files, so the group's exchange is host memory both cards import and D3D12 fences shared across adapters (docs/TENSOR-SPLIT.md, section 4.3).

- **Fences:** a sum through the shared D3D12 fences, the producer's submission signalling and the peer's next one waiting, took about 107 us; a submission alone took 85 to 109 us, so a gate made of one submission per dispatch costs as much as the fence it would replace.
- **What works:** each card spins on uncached host-visible memory of its own driver, and the peer writes into it through an import of that mapping, which the peer's stores reach while the receiver's dispatch polls.
  The receiver runs in the member's main stream after the push and its barrier, so a decode pass of Qwen3-8B makes all its sums by the gate (`group sums: tagged 9344, fenced 0` over 128 tokens) with greedy ids equal to the fenced group's, one card's and the CPU's on both files.
  The timing of the gate against the fenced group and the layer split is not recorded yet (docs/STATUS-2026-12.md, Vulkan tensor group on Windows).
- **The bound:** the driver resets a device whose dispatch runs past 2 seconds, so the receiver gives up after half a second; an aborted batch in `backend-vulkan --collective` ended after 0.50 s and the sums after it were exact by fences.

Routes that did not work:

- A gate polling host pages both cards import: the polling dispatch never saw the peer's stores before it ended, so only memory of the receiver's own driver serves.
- A host thread relaying each sum between the cards' mappings: 15.5 to 17.8 us a sum, and it read slots the peer had not yet rewritten, so it was neither faster than the gate nor exact without another handshake.
- A D3D12 heap shared across adapters: it imports into both cards, but a dispatch polling it gave no gate, as with imported host pages.
- The peer's device memory through its host-visible (ReBAR) mapping: the import is accepted, but the first submission that uses it fails with `VK_ERROR_OUT_OF_DEVICE_MEMORY`.

## Multi-row hyper-connection entry on one MI50 (2026-12-11, perf/hc-entry-rows on 2383d111d)

`llmx_hc_entry_rows` replaces `llmx_hc_entry8` for 2 to 8 generated rows a launch, and `llmx_hc_entry_row` for one row whose inject already ran.
What worked: loading a block's down weights and a chunk's up weights once for all rows, every row's twin in one LDS arena so each tree, gate and mix step syncs once a launch in place of once a row, and the mix operand held as one product a stream.
p50 us a launch at 4 streams of 2560 and low rank 320, bits equal:

| Rows a launch | `llmx_hc_entry8` (before) | candidate | change |
|---|---|---|---|
| 1 | 29.41 | 25.57 (`llmx_hc_entry_row`) | -13.1% |
| 2 | 41.66 | 34.25 (`llmx_hc_entry_rows`) | -17.8% |
| 4 | 67.38 | 51.41 (`llmx_hc_entry_rows`) | -23.7% |
| 8 | 122.70 | 92.30 (`llmx_hc_entry_rows`) | -24.8% |

The plan's target of 45 us for 4 rows is not met: 51.41 us measured.
A first build with a runtime stream count in the mix loop lost at one row (31.50 us), and a build holding 3 up rows a thread spilled 13 to 17 vector registers with 56 to 72 bytes of scratch; 2 held up rows removed both.
On gfx906 the builds keep 16 and 14 scalar registers in vector lanes (110 and 114 VGPRs, no scratch) and on gfx942 9 and 8 (111 and 115 VGPRs), not yet removed.
In the model, Qwen3.8-Flash-Next UD-Q4_K_XL on four MI50s at int8 and tensor width 2, serving 4 requests decodes at 243.75 tok/s against main's 237.15 (+2.8%) and a layout control's 239.15 (+1.9%), median of 3 rotated rounds; one request is level (`docs/STATUS-2026-12.md`, Multi-row hyper-connection entry).

## Fused mHC pre step on MI50s: no model gain (2026-12-12, perf/hc-pre-fused on 55ef9fc28, not landed)

On the branch, which did not land, `llmx_hc_pre_row` runs one generated row's mHC pre step of DeepSeek-V4.1-Flash, the F32 mixes product and `hc_coeffs_collapse`, in one launch of 26 blocks of 256 lanes, with the pair's bits.
What worked: the mixes as 256 chains a block that the last block to take a ticket folds, the coefficients on one wave with lane permutes for the Sinkhorn sums, and the collapse on 256 lanes at 10 channels a lane a round.
One MI50, us a step, medians of 9 rotated rounds of a graph of 100 dependent steps, with main's pair and the fused kernel loaded from the builds' own `f32.hipfb` and the other collapse widths from a copy of the same body.
A cold cell reads 64 MiB between steps and includes that read, which alone takes 84.0 to 88.0 us over its two arms; every output and the twin planes have the pair's bits in every cell.

| Cell | main's pair | 20 a lane | 10 a lane (the build) | 5 a lane |
|---|---|---|---|---|
| warm, no twin | 28.22 | 13.00 | 12.80 | not run |
| warm, int8 twin | 28.11 | 25.03 | 22.12 | 23.67 |
| warm, int8 twin and half sums | 28.12 | 28.86 | 25.82 | not run |
| cold, int8 twin | 116.11 | 118.64 | 107.25 | 109.23 |
| cold, int8 twin, code prefetch | not run | 111.64 | 107.20 | 109.37 |

With the int8 twin the build is 21% faster than the pair warm and 8.9 us a step faster cold, about 29% of the pair's 28 to 32 us above the read.
Controls: the pair twice gives 28.11 and 28.12, the changed module's own pair 28.17 warm and 116.52 cold, and a copy of the 10-a-lane body at another address 22.37 warm and 107.30 cold.
Rejected: 20 channels a lane, the first build (45420 bytes of code), which as the product's kernel ran 25.33 warm but 122.88 cold against the pair's 116.56 in the same run, the loss a 256-lane collapse of that width had in the model before.
A code prefetch brings 20 a lane to 111.64 cold, still behind 10 a lane without one, and changes nothing at 10 (107.20 against 107.25), so the build has none; 5 a lane is slower than 10 warm and cold.
Not removed: the twin costs the fused kernel 9.3 us (12.80 to 22.12) against 5.3 us in main's 1024-lane collapse alone (11.46 to 16.71), so with the twin on the 256-lane collapse block is the launch's longest part.
The microbenchmark's pair was not calibrated against its time in the model, so the model figures below decide.
Compiled code of `llmx_hc_pre_row`: 25588 bytes, 165 VGPRs and 54 SGPRs on gfx906, 27180 bytes, 164 and 70 on gfx942, no scratch and no spill on either, against main's `llmx_hc_coeffs_collapse` at 24424 bytes and `llmx_matmul_f32` at 1968 on gfx906; a copy at 5 a lane is 16652 bytes.
In the model the fused launch gives no gain outside the layout band, so the branch does not land.
DeepSeek-V4.1-Flash MXFP4 on ten MI50s at int8, tensor width 2, a 24k cache and lookup storage in a file, `generate` greedy, median tok/s of 3 rounds rotated over main, the change (6ccf0fcc1, the branch's source) and a layout control, the change with its plan row taking no call (c07365124), all three built the same way from their commits:

| Cell | main 55ef9fc28 | layout control | change | vs main | vs control |
|---|---|---|---|---|---|
| decode after the 1793-token prompt, 256 tokens | 34.70 | 35.10 | 35.04 | +1.0% | -0.2% |
| decode after the 15448-token prompt, 128 tokens | 32.12 | 32.46 | 32.35 | +0.7% | -0.3% |

The three decode samples are 34.49, 34.70 and 35.09 for main, 35.10, 35.09 and 35.19 for the control and 34.65, 35.04 and 35.13 for the change after the short prompt, and 32.05, 32.12 and 32.56, 32.46, 32.34 and 32.67, and 32.35, 32.16 and 32.62 after the long one.
The control, whose module holds the kernel and whose host never launches it, is 1.1 to 1.2% faster than main, more than the change is, so the change's gain over main is code layout.
The greedy output is identical in all 9 runs of each prompt, and `bench --profile` shows `llmx_hc_pre_row` in the decode phase of every card for the change and in none for the control.
That profile gives the kernel time of the step: 6.0 ms a card over 8 tokens for `llmx_hc_pre_row` against 6.7 ms for the control's `llmx_hc_coeffs_collapse` and `llmx_matmul_f32`, 1.3% of the cards' device time (576.7 against 584.2 ms), and 128 fewer dispatches a card.
What the implementation lacked, not yet tested: the saving is 1.3% of the cards' kernel time and did not reach the token rate, so either the step is not on the pass's critical path at this layout or the held product costs the host what the launch saves (`pend_mix` runs `materialize` once more a sublayer); the twin's 9.3 us in the 256-lane collapse block is the other half of the launch.
Prefill is not compared: prompts run the pair in every arm, and the first cells of the round read the weights cold (675 tok/s for main's first short prompt against 1107 and 1109 after).
Other llmx jobs did not run on the ten cards during the round; the load average was 7.3 to 14.6, median 8.9.

## Expert cache lookup in decode on four MI50s (2026-12-12, perf/moe-cache-lookup-s187 on 9c5af55ae)

Qwen3.8-Flash-Next Q8_0, four MI50s at 135 W in a layer split, int8, `--cpu-moe` with a routing profile, 128 greedy tokens after a 17,141-token prompt, two rounds, measured; the tables are in docs/MOE-OFFLOAD.md (Cache lookup measured on four MI50s).
What worked: one launch after the fused route that looks every pick up in the cache's map and answers in a word of host memory, with the fused products recorded behind it before the host reads the word, decodes at 42.6 and 44.4 tok/s against the cache's 36.9 and 36.7, with the cache's ids and prompt rate. On a1d1684b0 the branch as it lands decodes the same cell at 43.18 and 43.17 against 36.95 and 36.77.
The lookup costs about 26 us a layer, 10 for the launch and 15 for the flush and the word; a step found in slots saves about 78 us against the cache's handshake and one given back wastes about 220 us, so a layer takes it only where a step is expected to find all its picks three times in four.
Stream waits fall from 102 to 6.3 a token, and the host reads one word a cached layer in their place, 48 a token.
Rejected, measured: fixed homes with the picks outside them computed on the CPU decoded at 33.4 and 32.5 tok/s in the same cell and read the prompt at 1307 tok/s against 1842, and with `--n-cpu-moe 2` at 35.4 and 35.7 against 43.3 and 43.2, because a CPU expert costs 528 us in decode, 5 MiB of weights read cold, in 700 of 3864 steps.
Not gained: `--n-cpu-moe 2` with a profile, whose two layers hold 59.5% of their picks in 192 of 512 slots, would give back 206 of 254 steps, so the bound leaves it on the cache's step at 43.6 tok/s.
Compiled code, read on gfx906, gfx942 and gfx1151: `llmx_expert_look` is 213 instructions on gfx906, 216 on gfx942 and 262 on gfx1151 at 32 lanes, with 11 vector registers on gfx906 and 8 on gfx942 and gfx1151, no scratch and no spill on each. Each target has the source's shape: 5 loads and 3 word stores, the clock's among them, and one atomic exchange of a slot's age over 256 threads, the miss count reduced over the wave and added once in shared memory, 3 barriers, one 64-bit store of the word by thread 0, and after the early end of a step with a miss the clock's load and store and one atomic add of the hits. The slot store needs no select, since no slot is 0 - 1.
Read, not measured apart: running the 24 layers whose experts all have homes as plain device layers adds about 3 tok/s on top (46.8 and 47.8), which is another change.

## Experts without a slot kept in host memory from the load (2026-12-13, perf/experts-kept-at-load, measured on perf/cached-decode-runs 7b49f5a6e and picked onto perf/expert-residents-first)

With a routing profile filling the slots, the load passed over the other experts of those layers and left them in the file, so a cold first prompt read them again one wave at a time.
The change reads them into host memory in the same stream and the same reads as the slots' experts where they fit in half of the host's room, and a pull copies them from there.
Qwen4-35B-A3B Q8_0 at int8 on one MI50, `--cpu-moe` with a routing profile in a container capped at 34 GiB, `generate` of 128 tokens, greedy ids equal in every cell; llmx's own memory goes from 21.0 to 21.1 GiB to 26.3 to 26.8 GiB.

| Run | Prompt | without (tok/s) | with (tok/s) |
|---|---|---|---|
| files dropped before each run, medians of 3 (076fdc8dd against 563bc4b92) | 269 tokens | 423 | 1062 |
| same | 17858 tokens | 445 | 1140 |
| 3 to 4 runs each, every load reading 29 to 66 GiB from disk (6364564b3 against 6e09e2885) | 269 tokens | 431 (342 to 450) | 1038 (964 to 1078) |
| same | 17858 tokens | 967 (731 to 1275) | 1132 (744 to 1266) |

Medians, with the range of the runs.
Decode over 128 tokens swung 51 to 104 tok/s in both arms at a machine load of 24 to 48, so no decode difference can be read from `generate`.
`serve` with 4 sequences, 512-token prompts and 128 tokens out, medians of 3 server runs: 4 users 119.0 tok/s (117.0 to 119.8) against 110.4 (101.1 to 123.8) over the whole wall time, the worst first token 1.6 s against 2.0 s, and each request's decode 44.3 against 44.9 tok/s; 1 user 79.0 against 71.8.

A 17858-token prompt still makes 1491 of its 2791 pulls from the file: experts with a home that a pull pushed out of their slot.
Letting the last 8, 16 or 32 slots of a layer give way first cut those to 1408, 1350 and 1344 with no timing gain readable, a null.
With 10 GiB of the least picked experts held in the page cache the long prompt read at 1723 and 1726 tok/s against 1655 and 1182 without, with 0 GiB read during the prompt, so on this host the file reads of evicted homes are what is left.
An earlier design that filled the host's copy on a thread after the load lost under a 16 GiB cap on a cold long prompt, medians of 3: prompt 182 to 162 tok/s and decode 35.0 to 18.6 (f60173d0c against 8d621333f), so the experts are read in the load's own stream.

## The BF16 router of DeepSeek-V4.1-Flash (2026-12-12, dspp11/route-step-bf16 on 55ef9fc28)

`llmx_route_step_bf16` at DeepSeek-V4.1-Flash's shape (5120 inputs, 384 experts, 6 picks, a bias, sqrt_softplus) took 28.0 us a launch on one MI50, and 40 launches a token sit on the critical path.
The router is not memory bound: its products alone take 8.6 us for 3.9 MB of weights.
Measured on one MI50 by a graph replay of 64 launches rotating 8 matrices, us a launch warm, arms interleaved in rotated order:

| Arm | us a launch | Reading |
|---|---|---|
| base, and the base again | 28.0, 27.9 | 29.9 and 30.3 after a 48 MB read between launches |
| empty launch of 96 blocks of 256 threads | 1.54 | launch cost |
| products only, batch 64 and 144 bytes a lane | 8.6, 9.1 | the weights' reads and sums |
| arithmetic only, no weight reads | 4.55 | |
| no rows (launch and pick tail) | 15.1 | the tail on one wave costs more than the products |
| whole kernel at batch 16, 32, 64, 80, 96, 128, 144 bytes a lane | 18.7, 18.2 to 18.7, 19.0, 19.0, 20.1, 22.4, 27.8 | 87, 87, 97, 113, 145 and 248 VGPRs from 32 up; 144 bytes hold 18 BF16 steps at once and take 92 bytes of scratch |
| no pick, at batch 144 and at batch 32 | 18.7, 9.8 | |
| pick alone on one wave, 0, 1, 6 and 32 picks | 6.80, 7.86, 9.27, 16.65 | 4.16, 5.15, 6.42 and 13.01 without the softplus; an empty one-wave launch is 1.45 |

What worked, with equal bits in scores, picks and weights:
- 32 bytes a lane a batch in the BF16 build (`kRouteBatchBytes`): the 144 were tuned for a 2304-wide F32 row, and on BF16 they cost 248 VGPRs and scratch, about 9 us.
- The last block scores on all four waves instead of one: each thread computes two experts' s and s + bias into shared memory, the two score loads and the two bias loads issued together so the block waits on memory once, and the first wave sorts and picks from shared memory (`route_scores`).
  The one-wave tail waited on each of 12 global loads alone behind its `e < n_expert` branch (about 2.4 us) and ran 6 softplus a lane (2.6 us).

Product form against main on one MI50 (`llmx_route_step_bf16` and `_f32` from the modules the two trees build, 7 rounds of 64 launches, the control main with an unused kernel before `route_step`), us a launch warm, and after a 48 MB read in brackets:

| Cell | main | control | change |
|---|---|---|---|
| BF16 5120x384, 6 picks, bias, softplus (DeepSeek-V4.1-Flash) | 27.93 (29.96) | 28.50 (30.18) | 13.55 (13.84), -51.5% (-53.8%) |
| BF16 4098x384, 6 picks, bias, softplus, rows unaligned | 33.80 (36.12) | 34.27 (36.92) | 18.52 (18.96), -45.2% (-47.5%) |
| BF16 2048x256, 8 picks, softplus, held norm | 20.16 (19.50) | 20.06 (19.43) | 12.88 (11.46), -36.1% (-41.2%) |
| BF16 5120x384, 6 picks, bias, sigmoid | 25.94 (27.20) | 26.61 (27.33) | 12.86 (12.88), -50.4% (-52.7%) |
| F32 2560x512, 8 picks, bias, softplus, 6 runs | 25.19 (25.36) | 24.98 (25.99) | 25.37 (25.58), +0.7% (+0.9%) |
| F32 2304x64, 4 picks, sigmoid, held norm (Inkling-2-Mini) | 8.00 (7.15) | 8.01 (7.30) | 8.01 (7.35), +0.2% (+2.7%) |
| F32 4096x100, 64 picks, bias, softplus | 25.08 (24.41) | 25.09 (24.45) | 25.08 (24.39), +0.0% (-0.1%) |
| F32 5120x384, 6 picks, bias, softplus, 6 runs | 25.02 (24.92) | 25.31 (25.00) | 24.98 (24.86), -0.2% (-0.2%) |

The F32 build is unscored and its kernel keeps main's instructions, two moves before each of its four calls issued earlier.
Those calls are its picks of 5 to 8 keys, which one kernel alone now calls; the two F32 rows that run them are medians of 6 runs on the same card, 3 for the control.
The 8-key pick is 0.7% slower (0.18 us, +0.2% to +1.2% over the runs, the control -1.1% to +0.3%) at 2380 instructions against main's 2327, and the 6-key pick is level.
The named use cases launch neither, DeepSeek-V4.1-Flash routing by BF16 and Inkling-2-Mini over 64 experts; the picks of 1 to 4 keys are inline and unchanged.
Compiled on gfx906, `llmx_route_step_bf16` goes from 248 VGPRs and 92 bytes of scratch to 54 VGPRs and none, at 5480 instructions against 4192 (29.5 KB, so its code prefetch reads up to 512 lines), with no scratch and no spill on gfx906 and gfx942 (`rocm-isa`).

In the model, DeepSeek-V4.1-Flash MXFP4 at int8 on ten MI50s as 5x2 decodes 192 tokens after a 1793-token prompt at 35.97 tok/s against main's 34.27 (+5.0%) and the layout control's 34.56 (+4.1%), medians of 3 rotated rounds with identical output; only this prompt length was measured.
That is 27.80 ms a token against 29.18 and 28.94, 1.1 to 1.4 ms less, where 40 launches of 14.4 to 16.1 us less each account for 0.6 ms; the rest is not explained.

What failed or was not chosen:
- The F32 build scored the same way: 2560x512 at 8 picks -29%, 5120x384 at 6 picks -22%, 4096x100 at 64 picks -4%, but 2304x64 at 4 picks with a held norm, Inkling-2-Mini's router, +4.3% and +6.1% in two runs (8.18 to 8.53 us), since with one key a lane the one-wave tail already waits once. It stays unscored until a rule keeps the one-key shape on the old tail.
- The picks of a 32-lane build inlined: `llmx_route_step_bf16` on gfx1201 goes from 5588 to 49816 instructions, and its branches then read their target from `s_getpc_b64`, which `rocm-isa` refuses.
- The F32 picks of 5 to 8 keys inlined, which the compiler does once the BF16 build no longer shares them: 12341 instructions, past the code prefetch, and 4096x100 at 64 picks +1.8% to +2.2%. They stay calls (`route_wave_far`).
- `route_wave_far` as a plain uninlined function: the compiler specializes it for its one caller's shared memory address, the kernel's own tail changed and 4096x100 at 64 picks lost 3.9%.
  Kept by `used`, it saves the registers the calling convention names, 52 bytes of scratch at 8 keys, and the 6-key pick lost 0.7% to 1.6% over 5 runs.
  `route_pick` passes the address through a register the compiler cannot see into, which avoids both.
- Products and pick as two launches: 19.05 us against a predicted 14.5.
- The softplus moved into the product waves through a buffer: 16.4 us against a predicted 15.5; on the last block's four waves through shared memory at batch 64: 16.1.
- Without the held-norm arm 27.8 us against a predicted 25, and without the code prefetch 27.4: neither is the cost.
- The builds of 32-lane waves (gfx1151, CUDA) are unchanged here: no card of either was measured. An R9700 was later (The BF16 router on 32-lane waves, below).

A first comparison reported differing bits in one cell: the bench filled its outputs on the default stream while the launches ran on another, and the base's output read back as the fill. With a device sync between them every cell is equal.

## The BF16 router on 32-lane waves (2026-12-29, perf/route-bf16-wave32 on 12b46cc09, issue 3448)

`llmx_route_step_bf16` on 32-lane waves loaded 144 bytes a lane a batch, the F32 build's number, which is 72 BF16 values held at once; the compiler kept the row product as a call that saves registers in memory, with 248 VGPRs and 108 bytes of scratch.
It now loads at most 72 bytes a lane on AMD targets, which are 4 whole steps of 8 values, the F32 build's 32.
The kernel alone on one R9700 (gfx1201, ROCm, Windows), median us a launch of 9 rounds of 400 launches in rotated order, run 1 and run 2, the body at each batch in a module beside the product's kernel; scores, picks and weights equal bit for bit in every arm:

| Router, matrices in rotation | product, 144 | 144 | 144 again | 96 | 72 | 64 | 32 |
|---|---|---|---|---|---|---|---|
| 5120 x 384, 6 softplus bias, 8 | 18.22, 16.89 | 17.89, 16.79 | 18.13, 16.42 | 16.44, 16.06 | 16.23, 15.03 | 16.39, 15.77 | 16.80, 15.98 |
| 5120 x 384, 6 softplus bias, 40 | 18.50, 27.30 | 18.22, 27.20 | 18.69, 26.92 | 17.83, 26.08 | 17.67, 25.95 | 18.07, 25.73 | 18.09, 25.93 |
| 5120 x 384, 6 softplus bias, 1 | 12.72, 14.67 | 12.54, 14.45 | 11.83, 14.39 | 11.41, 13.25 | 11.16, 12.98 | 11.26, 13.48 | 11.57, 13.87 |
| 4096 x 256, 8 sigmoid, 8 | 9.34, 9.68 | 9.34, 9.87 | 9.44, 9.72 | 7.99, 8.51 | 7.75, 8.19 | 7.77, 8.07 | 8.27, 8.72 |
| 2048 x 64, 8 sigmoid bias, 8 | 3.60, 3.64 | 3.53, 3.61 | 3.50, 3.57 | 3.14, 3.19 | 2.97, 2.99 | 2.93, 2.97 | 2.93, 2.97 |
| 4098 x 512, 8 softplus bias, 8 | 22.30, 22.55 | 22.22, 22.57 | 22.21, 22.46 | 21.11, 21.58 | 21.07, 21.78 | 20.89, 21.74 | 21.18, 21.39 |

The rule fixed before the runs: an arm wins if it beats the product's kernel by more than the noise at 5120 x 384 with 8 and with 40 matrices in both runs and loses by more than the noise nowhere, the noise being the larger of 1% and the distance of the two 144 arms.
It did not say whether that distance is taken in each cell or once a run; it was read as each cell's own after the figures were seen, and taken once a run no arm would have passed, so the choice was left to a confirming run under a rule fixed before it was built (below).
Under that reading 96 and 72 bytes pass, and 64 and 32 miss one cell, 2.3% and 2.2% faster against a noise of 2.5%.
The 72 and the 64 arm are the same machine code but for the addresses of their calls, since both load 4 steps of 8 values, so what parts them is noise: up to 4.9% with 8 matrices and 2.3% with 40.
At 5120 x 384, DeepSeek-V4.1-Flash's router, 72 bytes took 4.5 to 12.2% off the product's kernel in these first runs, and 3 to 18% in the other shapes.
The confirming runs (2026-12-29, the same card, two runs of the same bench with the product's kernel at 72 bytes) had to show that kernel faster than both 144 arms at 5120 x 384 with 8 and with 40 matrices, by more than 1% against the faster one, nowhere more than 1% slower than the slower one, and the 72 and the 64 arm, which are one code, both below the 144 arms at those two; every line holds, with equal bits in every arm:

| Router, matrices in rotation | product, 72 | 144 | 144 again | 72 | 64 | product against the 144 arms |
|---|---|---|---|---|---|---|
| 5120 x 384, 6 softplus bias, 8 | 17.02, 16.53 | 17.79, 17.33 | 18.12, 17.90 | 16.18, 15.94 | 16.87, 16.72 | -4.3 to -7.7% |
| 5120 x 384, 6 softplus bias, 40 | 17.60, 17.66 | 17.84, 18.32 | 18.30, 18.20 | 17.33, 17.13 | 17.57, 17.36 | -1.3 to -3.8% |
| 5120 x 384, 6 softplus bias, 1 | 11.93, 11.76 | 12.70, 12.73 | 12.56, 12.34 | 11.33, 11.23 | 11.35, 11.23 | -4.7 to -7.6% |
| 4096 x 256, 8 sigmoid, 8 | 7.99, 7.80 | 9.52, 9.14 | 9.61, 9.14 | 8.17, 7.67 | 7.77, 7.66 | -14.7 to -16.9% |
| 2048 x 64, 8 sigmoid bias, 8 | 3.41, 2.93 | 4.28, 3.53 | 4.26, 3.51 | 3.42, 2.95 | 3.43, 2.94 | -16.5 to -20.3% |
| 4098 x 512, 8 softplus bias, 8 | 20.81, 21.38 | 21.37, 22.03 | 21.29, 22.09 | 20.77, 21.42 | 20.77, 21.37 | -2.3 to -3.2% |

The fused router's calls on two R9700s give the bits of the same calls apart, 976 of them fused (`backend-rocm-test deepseek4`).
This is a kernel timing: the model has not been run on an R9700, so no tok/s is given.
CUDA waves have 32 lanes too and keep 144 bytes, since no NVIDIA card was measured.

## MXFP4 quad routed rows on one MI50: no kernel change (2026-12-12, main 55ef9fc28)

A null result: `llmx_mxfp4_quad_routed8` at DeepSeek-V4.1-Flash's routed decode shapes is at the card's read rate on its large launch, and what is left on the small one is under 1% of a token.
The shapes are those of a tensor group member at width 2, 6 experts a token of 384: A is gate and up in one launch (5120 values a row, 1152 + 1152 rows, grid 36 x 6, 37.6 MB), B is down (1152 values a row, 5120 rows, grid 80 x 6, 18.8 MB).
The base is the product kernel from the int16dot gfx906 module, 97 VGPRs and so 2 waves a SIMD, 4 `global_load_dwordx4` and 1 `global_load_dword` a group, no scratch.
Median us a launch of 200, 7 rotated rounds, a new set of experts every launch; the same set every launch and a 24 MB copy between launches each move a cell by under 1.5 us:

| Arm | A us | A GB/s | B us | B GB/s |
|---|---|---|---|---|
| product kernel | 67.0 | 561 | 45.4 | 414 |
| the same kernel a second time, and from a second module | 67.0, 67.0 | 561 | 45.4, 45.3 | 415 |
| loads only, every word used (71 VGPRs) | 64.4 | 584 | 34.1 | 551 |
| no reloads, the arithmetic on a row's first group | 34.8 | - | 31.5 | - |
| twin from registers, no shared memory | 66.7 | 564 | 44.9 | 419 |
| entry alone | 3.9 | - | 3.3 | - |

The limiting unit of A is the memory read: the loads alone take 96% of the kernel, and neither the arithmetic nor the shared-memory twin shows.
B's rows are short, 2 or 3 groups a lane, so a wave's exposed first load and its staging do not overlap its arithmetic: the loads alone take 75%.
A + B is 112.4 us a layer against about 118 once the profiler's cost a launch is taken off the trace, so the base is the model's.
Exact arms, bits equal to the product kernel in every cell, us a launch:

| Arm | A | B | read |
|---|---|---|---|
| rewrite with a load cursor, depth 1 (control) | 69.7 | 47.1 | 94 VGPRs |
| two groups loaded ahead | 80.2 | 70.5 | 132 VGPRs, 1 wave a SIMD |
| loads continued into the block's next rows, depth 1, grid / 1, / 2, / 4 | 76.7, 74.5, 89.2 | 52.9, 50.3, 49.2 | 98 VGPRs |
| the same at depth 2, grid / 1, / 2, / 4 | 72.3, 68.3, 67.3 | 52.1, 47.0, 45.5 | 112 VGPRs |
| 3 waves a SIMD by a launch bound | 84.3 | 49.5 | 84 VGPRs, 5 spilled |
| 4 waves a SIMD by a launch bound | 163.4 | 114.7 | 64 VGPRs, 26 spilled |
| code prefetch at entry | 67.4 | 47.9 | 114 VGPRs |
| product kernel, grid / 2 | 64.6 | 44.1 | host only |
| product kernel, grid / 3 | 85.9 | 50.7 | host only |
| product kernel, grid / 4 | 64.3 | 42.0 | host only |
| product kernel, grid / 8 | 127.1 | 46.1 | host only |

Every prediction of a gain from loading further ahead or across row sets missed: the cursor alone costs 2 to 4%, a second group ahead costs a wave a SIMD, and a bound that forces more waves spills.
The one gain is the host's grid, a block walking 2 row sets on A and 4 on B: 6.8 us a layer against the base of the same run (67.8 and 45.6 us), 6.0% of the two launches, which over 40 layers is 0.27 ms of a 29.9 ms token, 0.9%, a sum and not a model measurement.
The floor the loads-only arm gives, a kernel with no arithmetic at all, is 13.9 us a layer, 1.9% of the token, so no kernel of this shape reaches the 2% a product path was held to, and none was built.
Left open: the grid rule (grid / 3 and / 8 lose by 12 to 90%, so it needs the divisors that keep every SIMD filled), and B's short rows, where a form that overlaps a wave's first load with another wave's arithmetic was not written.

## Phased sparse attention, heads a block (2026-12-12, perf/sparse-attention-kv-shared on 55ef9fc28)

`llmx_sparse_attention_vec256_g4_phased` took 5.0 to 5.6 ms a launch of 1024 rows at Qwen4-35B-A3B's shape on one card of a two-card tensor group: 8 heads over one KV head, 256 wide, f16 K and V, 2051 slots in 9 splits.
Where its time went, by arms on one MI50 at 16384 positions of depth: every slot on one row, so no load misses, 4.85 ms; the loads alone 2.7 to 3.7 ms; every id padding 2.03 ms.
The launch is bound by the instructions it issues, about a quarter of them outside the two loops, and not by its loads.

Two changes keep the bits: the streams' merge weights are formed once a head in place of once a thread, 32 `expf` a thread before, and 8 heads of a KV head share a block, so a row's keys and values are gathered once and not twice.
ms a launch of 1024 rows, median of 7 rounds of 10 launches, output bytes equal in every arm:

| Depth, ids | main | second copy of main's kernel | weights once, 4 heads | 8 heads | both |
|---|---|---|---|---|---|
| 2048, a row its own | 5.069 | 5.113 | 4.801 (-5.3%) | 4.836 (-4.6%) | 4.379 (-13.6%) |
| 8192, a row its own | 5.454 | 5.511 | 5.182 (-5.0%) | 5.019 (-8.0%) | 4.684 (-14.1%) |
| 16384, a row its own | 5.506 | 5.561 | 5.237 (-4.9%) | 5.065 (-8.0%) | 4.725 (-14.2%) |
| 16384, rows alike | 5.019 | 5.062 | 4.739 (-5.6%) | 4.794 (-4.5%) | 4.335 (-13.6%) |

Fewer heads a block load a row's keys and values more often but leave more blocks, which a small launch needs; us a launch by rows, the best in bold:

| Rows | main's one-head build | main's 4 heads, from 30 rows | 1 head | 2 heads | 4 heads | 8 heads |
|---|---|---|---|---|---|---|
| 1 | 43.5 | - | **29.8** | 30.9 | 36.6 | 51.2 |
| 2 | 61 | - | **40** | **40** | 45 | 55 |
| 4 | 78 | - | 59 | **46** | 49 | 54 |
| 8 | 136 | - | 117 | 65 | **61** | 71 |
| 16 | 250 | 109 | 199 | 124 | **102** | 113 |
| 32 | 470 | 190 | 388 | 230 | 181 | **175** |
| 64 | 920 | 370 | 758 | 442 | 347 | **314** |
| 256 | 3619 | 1412 | 2978 | 1708 | 1331 | **1207** |

The rule read from it: 8 heads a block while that leaves four blocks a compute unit, else 4 or 2 while that leaves two, else 1.
It is measured on 60 compute units at 9 splits; it takes 1 head at 1 and 2 rows, 2 at 4, 4 at 8 and 16 and 8 from 32, the best or tied build in every row of the table.
With the caches emptied before each launch one row takes 37.9 us on the one-head phased build against 52 us, where a decode trace reads 55.

Predictions missed, all guessed before the runs: an empty launch at 0.3 ms (2.03 measured), math alone at 3.0 ms (4.85) and 8 heads a block at -23% (-4.6 to -8.0%).
A void arm: the first 4-head arms ran 2.4 times slower (13.2 ms) because two kernels called one template instance and the compiler left it out of line, so whether a third wave a SIMD matters there is still open.

Compiled code, the four pairings of f16 and f32 K and V in each kernel, read on the 13 architectures of the default build: no scratch and no spilled register on any of them.

| | main, 4 heads | 1 head | 2 heads | 4 heads | 8 heads |
|---|---|---|---|---|---|
| VGPRs, gfx906 and gfx908 | 76 | 44 | 54 | 76 | 120 |
| VGPRs, gfx90a, gfx942 and gfx950 | 76 | 52 | 58 | 76 | 120 |
| VGPRs, gfx1030 to gfx1102, gfx1200 and gfx1201 | 76 | 65 | 66 | 82 | 120 |
| VGPRs, gfx1150 and gfx1151 | 76 | 42 | 66 | 82 | 120 |
| LDS bytes, all | 13568 | 9312 | 9408 | 13696 | 26368 |
| `v_exp` outside the loops, all | 160 | 64 | 64 | 64 | 96 |
| Score loop on gfx906, f16 K, instructions a slot | 90 | 63 | 73 | 90 | 124 |
| of them multiply-adds | 32 | 8 | 16 | 32 | 64 |

On CUDA with toolkit 12.9, compiled and not run on a card, the four builds keep no local memory on any of sm_70 to sm_120: the 1-head build takes 48 to 53 registers, the 2-head 58 to 62, the 4-head 77 to 80 and the 8-head 121 to 128, and the 1-head and 4-head builds hold 8 bytes of stack on some targets.
| Loads a slot in that loop | 16 bytes | 16 bytes | 16 bytes | 16 bytes | 16 bytes |

The 4-head build's loops are main's instruction for instruction on gfx906; what left it is the merge's repeated `expf`, 8385 instructions to 5925 over its four pairings.
8 heads cost 15.5 instructions a head and slot in the score loop against 22.5 at 4.
Every other kernel of the module has main's instructions on gfx906, gfx942 and gfx1151, and main's opcodes in order on gfx1201.
In the model, over two MI50s at int8, tensor width 2, `--lookup-storage host` and `--ubatch 2048`, medians of 3 rotated rounds on a timing lane, main 55ef9fc28 (`0.3.0+g55ef9fc28c93`), this change on it (`0.3.0+g07a996c40a94`) and a control that loads the new kernels and never launches them (`0.3.0+g469815d2fa56`), greedy ids equal in every run:

| Qwen4-35B-A3B Q8_0, tok/s | main | this change | layout control |
|---|---|---|---|
| 256 tokens decode after 1078 | 144.9 | 150.2 (+3.6%) | 146.2 (+0.9%) |
| 1078-token prompt | 2934.1 | 2944.7 (+0.4%) | 2952.9 (+0.6%) |
| 256 tokens decode after 17690 | 134.7 | 137.3 (+1.9%) | 135.8 (+0.8%) |
| 17690-token prompt | 2711.7 | 2750.1 (+1.4%) | 2712.0 (+0.0%) |

The decode gain after 17690 tokens lies inside the spread of the control's runs (132.4 to 136.0 tok/s), so it is unresolved at 3 rounds.
A profiled 2048-row pass at depth 14000 spends 75.9 to 77.7 ms a card in the 8-head build against 89.0 to 91.1 ms in main's 4-head one, and 64 decode tokens 3.97 ms in the one-head phased build against 5.08.

## The ninth span of a held Q8_0 row on one MI50 (2026-12-12, null result on 55ef9fc28)

The held one-row Q8_0 build of nine spans, `llmx_q8_0_half8_1h9`, takes 68.2 us for 5120 rows of 8704 columns, the feed-forward down product of Qwen3.8-27B at tensor width 2, where the builds of seven and eight spans predict about 58.5 us (7168 columns 50.3 us, 8192 columns 55.5 us).
That is 694 GB/s against 775 and 803, and about 0.62 ms of a 20.35 ms token (49.15 tok/s on two MI50s).
The cause was not found and no change lands; what was ruled out is below.
All figures are `llmx-shape-bench` kernel times on one MI50 at int8 and one row, 3 rotated rounds, the research arms built beside the product's kernels in one module and chosen at run time.

The compiled h8 and h9 of the int16dot gfx906 object have the same structure, 84 VGPRs, no spill and no scratch.
h9 issues 18 weight loads a wave (9 of 16 bytes and 9 of 4) after 5 staging loads, h8 16 after 3 and h7 14 after 3.

| arm | shape | us (3 rounds) | what it shows |
|---|---|---|---|
| h9, the product's | 5120x8704 | 68.0 / 68.2 / 68.2 | base |
| h9 copied through the arm template | 5120x8704 | 68.2 / 68.4 / 68.1 | layout control |
| twin staging cut to 2 + 1 loads a thread (wrong values) | 5120x8704 | 67.1 / 67.5 / 67.0 | the third staging load is not the cost |
| 16 weight loads, the last two fifth-word loads dropped (wrong values) | 5120x8704 | 67.5 / 67.8 / 67.7 | the count of loads is not the cost |
| 17 weight loads | 5120x8704 | 68.2 / 69.0 / 68.9 | same |
| byte form: 9 loads of 16 bytes at the values' own address and 5 scale loads, 14 in all, same order of sums | 5120x8704 | 74.2 / 74.3 / 74.4 | slower: unaligned loads cost more than the 4 loads and the byte alignment they remove |
| h8, the product's | 5120x8192 | 55.7 / 57.7 / 55.5 | base |
| h8 with one and with two more loads a wave | 5120x8192 | 58.0 to 59.9 and 57.6 to 59.5 | 17 or 18 loads outstanding cost about 2 us, not 10 |
| h9 on the 8192 shape, its ninth step loading the last block again | 5120x8192 | 59.8 / 57.5 / 59.7 | the h9 kernel is not the cost: its registers, local memory of 10368 bytes and code read 256 blocks at h8's rate plus 2 us |
| byte form of h8 | 5120x8192 | 58.7 / 58.8 / 59.0 | 3 us slower than h8 |
| h9, the product's, and its byte form | 5120x9216 | 70.5 and 78.2 | a full ninth span costs the same excess |

A hypothesis that a wave holds at most 16 vector loads outstanding was frozen before the run and missed: the 16-load arm did not gain and h8 with 18 loads did not lose.
What remains is the ninth step when it reads blocks of its own: the same kernel is fast when that step repeats the last block, and slow by 8 to 10 us when a row has more than 256 blocks.
At 694 GB/s h9 reads at the rate of the builds that do not hold a row (17408 columns 705 GB/s, 34816 columns 722 GB/s), so the held builds' gain ends at eight real steps.
The ninth step's weight loads, its local-memory reads past 8192 bytes and a build that issues its loads after the barrier were separated in a second round, below.
The same shape runs in Qwen3-14B and Qwen3.6-27B Q8_0 at tensor width 2 and in Inkling-2-Mini's down product (2304x9216) on one card; at tensor width 4 the 27B down product has 4352 columns and runs h5.

### The ninth step's own reads

A second round on one MI50 (same method, 3 rotated rounds, predictions frozen before the run) took the ninth step apart.

| arm | shape | us (3 rounds) | frozen prediction | what it shows |
|---|---|---|---|---|
| h9, the product's | 5120x8704 | 68.73 / 68.71 / 68.68 | 68.2 | base |
| h9 copied through the arm template | 5120x8704 | 67.96 / 68.32 / 67.96 | - | layout control, a band of about 0.7 us |
| ninth step reads local memory from the first step's slots (wrong values) | 5120x8704 | 68.42 / 68.38 / 68.43 | no change | held: local memory past 8192 bytes is not the cost |
| ninth step loads the first step's weight blocks (wrong values) | 5120x8704 | 69.08 / 69.07 / 69.08 | 58 to 61 | missed: the ninth step's own weight bytes are not the cost |
| ninth step's loads issued after the barrier | 5120x8704 | 69.91 / 99.07 / 69.99 | 66 to 69 | no gain; round 2 is one slow sample, kept |
| ten steps | 5120x8704 | 73.02 / 73.00 / 73.01 | 69 to 72 | slower |
| the build that holds no row, `llmx_q8_0_half8_1` | 5120x8704 | 71.75 / 71.84 / 72.18 | 70 or more | slower |
| two rows of four steps, `llmx_q8_0_half8_1r2s4` | 5120x8704 | 73.16 / 73.15 / 73.19 | 66 to 70 | slower, so ending the held builds at eight spans would lose 3 to 4.5 us |
| h8, the product's | 5120x8192 | 56.29 / 56.36 / 56.34 | 55.6 | base |

No arm reaches 60 us, so h9 stays.
With the ninth step reading no weight bytes of its own the kernel still takes 69 us on the 8704-column matrix, and the same h9 kernel takes 57.5 to 59.8 us on the 8192-column matrix, so the 11 us follow the matrix, a row of 9248 bytes and 272 blocks against 8704 bytes and 256, and not the ninth step's loads, its local reads or the staging.
Less the fixed 6.5 us of a launch the rates are 917 GB/s for h5, 876 for h7, 895 for h8 and 761 to 785 for h9.
A third round ran the h8 kernel over the wider matrices, where it reads eight of a row's nine spans, the same 8704 bytes a row as from the 8192-column matrix (wrong values, timing only).

| arm | shape | us (3 rounds) | frozen prediction | what it shows |
|---|---|---|---|---|
| h9, the product's | 5120x8704 | 68.56 / 69.00 / 68.51 | 68.7 | base |
| h8, the product's | 5120x8192 | 56.11 / 56.43 / 56.30 | 56.3 | base |
| h8 kernel, row stride 9248 bytes | 5120x8704 | 64.13 / 64.38 / 63.96 | 66 to 68 if the stride costs, 56 to 58 if the ninth step does | between the two |
| h8 kernel, row stride 9792 bytes | 5120x9216 | 64.08 / 64.05 / 63.94 | 56 to 58 if only a stride off 64 bytes costs | missed: a stride that is a multiple of 64 bytes costs the same |
| h9, the product's | 5120x9216 | 88.18 / 71.39 / 71.32 | 71 to 73 | round 1 is one slow sample, kept |

About 8 us of h9's 12.4 over h8 follow rows that the kernel does not read end to end, and about 4.5 us the ninth step itself.
A load-time row stride is therefore not a candidate: rows padded to 9792 bytes cost what rows of 9248 do.
Not separated yet: whether the 8 us are the bytes skipped between rows or the staging of a twin of more than 256 blocks, which the h7 kernel over the 8192-column matrix would decide.

### The fixed part of a held launch

A gate and up pair of `llmx_q8_0_half8_1h5` launches fits 12 to 13 us plus 11.9 to 12.1 ns a row pair of 5120 columns (about 917 GB/s) from 1024 to 34816 rows, so a launch carries 6 to 6.7 us that do not scale with its bytes.

| arm, two launches | 64 rows | 8704 rows |
|---|---|---|
| h5, the product's | 5.6 to 10.1 us | 116.2 to 116.6 us |
| empty launch, a store a row | 8.6 to 8.9 | 20.0 to 20.2 |
| staging, local memory and barrier, no weights | 10.5 to 10.8 | 31.6 to 32.0 |
| weights only, no staging and no barrier | 9.2 to 12.3 | 116.7 to 117.2 |

About 4.3 us of a launch is the launch itself, which an empty kernel pays at 64 rows, and the rest is the first round trip to memory.
The twin staging and the barrier cost nothing in a full launch: without them the launch takes the same time, so they hide under the weight reads.
An empty launch of 8704 rows takes 10 us, about 1.15 ns a wave, which the weight reads hide as well.
The fixed part therefore goes only with the launch.
In the model a layer's gate and up are one launch: at tensor width 4 on four MI50s a third of a token's 192 `llmx_q8_0_half8_1h5` launches take 60 to 65 us, the 8704 rows of both, and the rest 30 to 40 us (per-launch times of `llmx bench --profile`).
With the down product, one more product of 5120 columns and the output projection (`llmx_q8_0_half8_1h2`, 64 a token) a layer has four held launches, 256 a token, about 1.7 ms of launch floor on Qwen3.8-27B by the 6.5 us above.

## Stream split of `llmx_hc_mix_q8c` on MI50s (2026-12-12, perf/hc-stream-split)

`llmx_hc_mix_q8c` mixes 2 to 15 Q8_0 hyper-connection columns in one launch, and a profile of 4 parallel requests had its stream phase, one block an inject output that norms and twins a whole stream, on the launch's critical path: doubling that phase's work cost 5.6 us a launch at every column count.
The change gives an inject output 4 or 2 blocks, each of which sums the whole stream's squares and then norms, twins and stores its own share of the values, with the one-block build's bits.
One MI50, Qwen4-35B-A3B's shape (4 streams of 2048, low rank 256, inject), us a launch at p50 over 30 rounds of 40 launches, the kernel loaded from each build's own code object at the int16dot flags; every output of every arm has the base's bytes over 40 input sets, and the base against a second copy of itself differs by 0.02 to 0.08 us.

| columns | base (main ba0aaef70) | split, most blocks resident | blocks an output | down loads by halves | both |
|---|---|---|---|---|---|
| 2 | 25.48 | 21.56 | 4 | 25.63 | 21.55 |
| 3 | 29.86 | 25.97 | 4 | 29.17 | 25.14 |
| 4 | 32.29 | 29.33 | 4 | 31.63 | 28.18 |
| 5 | 38.60 | 35.73 | 4 | 37.81 | 34.27 |
| 6 | 41.18 | 38.33 | 4 | 40.46 | 37.00 |
| 7 | 45.49 | 42.75 | 4 | 44.40 | 41.03 |
| 8 | 48.12 | 46.03 | 2 | 46.92 | 47.10 |
| 12 | 64.08 | 62.09 | 2 | 61.77 | 61.96 |
| 15 | 79.82 | 79.60 | 1 | 80.54 | 80.88 |

The grid rule was then measured on the same code object under three host rules, in a run on a loaded machine whose p10 reproduces the quiet run's p50 (base 25.42, 32.28 and 48.04 at 2, 4 and 8 columns), us a launch at p10:

| columns | base | 4 blocks an output while resident | 4 up to 3 columns, else 2 | always 2 |
|---|---|---|---|---|
| 2 | 25.42 | 21.48 | 21.48 | 22.11 |
| 3 | 29.88 | 25.94 | 25.96 | 26.59 |
| 4 | 32.28 | 29.29 | 28.96 | 28.96 |
| 5 | 38.62 | 35.71 | 35.31 | 35.28 |
| 6 | 41.09 | 38.29 | 37.83 | 37.86 |
| 7 | 45.42 | 42.78 | 43.66 | 42.36 |
| 8 | 48.04 | 45.96 | 45.96 | 46.04 |
| 12 | 63.97 | 62.01 | 62.04 | 62.04 |
| 15 | 79.62 | 79.44 | 79.51 | 79.48 |

At 7 columns the last two rules run the same grid and differ by 1.3 us, the run's noise there.
Four blocks an output win by 0.6 us at 2 and 3 columns and lose 0.3 to 0.45 us from 4, where the grid passes 120 blocks, two a compute unit: a probe of 256-thread blocks on the same card runs a fixed chain in 372.0 us at 1 to 120 blocks and in 418.6 us at 180.
So the host takes 4 blocks an output while the grid stays within two blocks a compute unit, else 2 while the grid is resident, else the looped grid (`hyper_mix`'s `bgrid`); the two-blocks-a-unit bound was measured on gfx906 alone.
Compiled code of `llmx_hc_mix_q8c`, base to split, read from the builds' code objects on every target the mixes build for:

| target, module | VGPRs | spilled VGPRs | spilled SGPRs | scratch | bytes | instructions |
|---|---|---|---|---|---|---|
| gfx906 int16dot | 81 to 79 | 0 | 15 | 0 | 21372 to 29288 | 3751 to 5196 |
| gfx906 int16 | 81 to 79 | 0 | 15 | 0 | 21364 to 29280 | 3749 to 5194 |
| gfx908 int16 | 81 to 79 | 0 | 15 | 0 | 21076 to 28992 | 3774 to 5218 |
| gfx90a int16 | 77 | 0 | 15 | 0 | 21056 to 29164 | 3730 to 5206 |
| gfx942 int16 | 77 | 0 | 15 to 14 | 0 | 20976 to 28908 | 3734 to 5179 |
| gfx950 int16 | 77 | 0 | 15 to 14 | 0 | 20940 to 28868 | 3730 to 5175 |

The kernel stays under 84 VGPRs on gfx906, so three blocks a compute unit stay resident (180 on an MI50), and `llmx_hc_mix_q8` and `llmx_hc_join_q8` have the base's code on every target.

Not landed, the down dots' loads moved ahead of their products (the columns "down loads by halves" and "both" above).
A down block waits for a column pair's 8 steps one at a time, 8 waits a pair; loading 4 of the 8 before the first product leaves 2 waits a pair and takes 106 VGPRs with no spill, which drops the kernel to two blocks a compute unit.
It gains 0.7 to 1.2 us a launch at 3 to 8 columns and loses 0.15 us at 2 and 0.7 us at 15, and with the split it takes the resident room the split needs: at 8 columns the two together run 47.10 us against the split's 46.03.
Loading all 8 steps first spills (128 VGPRs, 18 spilled, 76 bytes of scratch) and is 3.6 to 13 us a launch slower than the base at every column count.
A removed wait is worth 0.06 to 0.15 us, not the 0.3 us the plan assumed, because the column twins were written just before and sit in cache, and the loads cost 25 registers where the base has 3 below the 84-VGPR occupancy step.
A form of the hoist that stays within 84 VGPRs is the only one left to try; the same hoist in the one-column join saves 0.12 us a launch (17.34 to 17.22).

On the model, Qwen4-35B-A3B Q8_0 at int8 on two MI50s at tensor width 2, `serve` decodes 256 tokens a request after a short prompt and after a 512-token one, in 3 rounds of 2 with the arms rotated: the base a1d1684b0, the split, and a layout control that adds the test hook and one unlaunched kernel in `int16.gpu` to the base.
Total tok/s over the decode window at the median of 6, with tok/s a request in brackets; every reply's md5 is equal across the three arms in every cell.
The machine was loaded in every round (load average 20 to 50), each arm on the same 4 pinned CPUs.

| prompt, requests | base | control | split | split to base | split to control |
|---|---|---|---|---|---|
| short, 1 | 150.6 | 150.7 | 148.6 | -1.30% | -1.39% |
| short, 2 | 229.1 (114.5) | 237.1 (118.6) | 246.3 (123.2) | +7.53% | +3.86% |
| short, 4 | 357.1 (89.3) | 359.8 (90.0) | 366.6 (91.7) | +2.67% | +1.90% |
| short, 8 | 482.4 (60.3) | 488.1 (61.0) | 487.1 (60.9) | +0.96% | -0.20% |
| 512, 1 | 142.4 | 142.9 | 142.1 | -0.25% | -0.59% |
| 512, 2 | 223.6 (111.8) | 226.6 (113.3) | 234.7 (117.3) | +4.92% | +3.55% |
| 512, 4 | 343.9 (86.0) | 346.0 (86.5) | 351.6 (87.9) | +2.24% | +1.60% |
| 512, 8 | 462.8 (57.8) | 463.1 (57.9) | 467.0 (58.4) | +0.91% | +0.83% |

Four requests decode at 2.47 times one request on both prompts, against the base's 2.37 and 2.41.
One request runs `llmx_hc_join_q8`, whose code is the base's on every target, and its grid rule is unchanged; single runs of each arm spread from 144 to 151 tok/s on the short prompt, so its -1.3% is inside the rounds' spread and the code layout band.
A profiled `bench` of 2, 4 and 8 identical sequences gives `llmx_hc_mix_q8c` 2.26, 2.91 and 4.22 ms a pass on the first card against the base's 2.61, 3.24 and 4.47, and the other kernels the base's times.

## Filling the expert slots from a cold file (2026-12-13, perf/homes-read-once on 4ccf18771)

Qwen4-35B-A3B Q8_0 with a routing profile keeps 8560 of its 10240 experts in one MI50's slots, 26.7 GiB that the load copied out of the file's mapping one expert a stack at a time, the most picked first.
Measured on the host of the cards at a load of 31, the files on a ZFS pool of SATA SSDs with 1 MiB records, each arm on layers not in memory, 215 of 256 experts of a layer (0.67 GiB in three stacks), three rounds:

| Read | GiB/s | read from the pool for 0.67 GiB | major faults |
|---|---|---|---|
| out of the mapping, an expert at a time, most picked first | 0.22, 0.17, 0.16 | 1.54 to 1.56 GiB | 175546 |
| runs of experts in file order, up to 16 MiB a read, eight readers, through the file cache | 1.46, 1.50, 1.43 | 0.81 to 0.85 GiB | 0 to 2 |
| the same around the file cache | 1.47, 1.34, 1.52 | 0.82 to 0.88 GiB | 0 |

Why the mapping is slow: it takes one fault for each 4 KiB page, one at a time, and what the file system reads ahead behind one expert is thrown away when the next one lies elsewhere.
So the loader's stream, which already read the devices' weights that way, reads these experts too.

The whole load, `generate --cpu-moe --expert-profile` at int8 on one MI50 in a container capped at 34 GiB, both files dropped from the page cache and a 16 GiB file read through the pool's cache before every run, medians of three alternated rounds, the arms differing in this change alone:

| | load, base | load, change | read from the disk, base | change | major faults, base | change |
|---|---|---|---|---|---|---|
| cold, 269-token prompt | 206.7 s | 36.6 s | 65.0 GiB | 55.4 GiB | 6996557 | 71 |
| cold, 17858-token prompt, one run | 145.7 s | 30.7 s | 68.3 GiB | 55.7 GiB | 6864834 | 71 |
| run again without dropping, one run | 77.4 s | 35.7 s | 46.7 GiB | 31.8 GiB | 3593716 | 71 |

The token ids are equal in every cell.

## gfx12 matrix tile: dense Q4_K prompt products on the R9700's matrix unit (2026-12-13, perf/rocm-gfx12-matrix-tile)

ROCm's 16-bit Q4_K prompt tile, `llmx_q4_k_tile16`, ran on gfx1201 with one lane a row and no matrix instruction, and dense prompt products there were the largest cost of a pass: the tile took 1122 ms of a 2048-row pass of Qwen4-35B-A3B Q4_K_M, about 5 T ops/s, where the card's 8-bit matrix product peaks at 351 T/s (Radeon AI PRO R9700, above) and Vulkan's tile on the same card took 154 ms.
`llmx_q4_k_tile16_mat` is the same tile on the matrix unit, built for gfx1200 and gfx1201 alone, with the generic tile's grid, call, parts and bits.

**Why the bits are the generic tile's.** The 16-bit class gives each sub-block of 16 values an exact 32-bit integer sum of a 4-bit code times a 16-bit activation code, then one multiply-add in F32.
The kernel splits each activation code into a signed high byte and an unsigned low byte, x = 256 * hi + lo, and takes the sub-block's sum as two `v_wmma_i32_16x16x16_iu8` products, the high plane first and its sums shifted left by 8 before the low plane is added.
The sum wraps in 32 bits exactly where the generic tile's does, and the F32 steps after it are the generic tile's in its order, so no numerics change and no budget is touched: the twin test asks for equal bytes.

**Layout.** The weights' nibbles are operand A, a register half an output, and the activation codes operand B, a lane a row, so the twin's scale and sum are a lane's own and the weights' scale and min come from a table in the wave's shared memory, which its first 16 lanes write; the kernel has no barrier.
A wave takes 16 outputs by 32 rows as two row groups whose chains interleave, and 8 waves fill the generic tile's 64 by 64, so the host's grid, `TileCall` and the twin are unchanged and a split call or a group of projections runs it as it runs the generic tile.

**Compiled code** (gfx1201, ROCm 7.2.1 `hipcc`, read): a step of two sub-blocks has 16 `v_wmma_i32_16x16x16_iu8`, 8 of them with a signed second operand, 32 `v_perm_b32`, 36 conversions, 8 `ds_load_b128` and 8 `global_load_b128`, with no spilled register, no scratch and no private segment; that is 16 matrix products for a wave's 16384 multiply-adds.
`rocm-isa` holds the product count, the signed operand and the absence of spills on both targets, and the kernel's absence from every other target's code object.
The preprocessed text of `int16.gpu` is equal before and after on gfx906, gfx908, gfx90a, gfx942, gfx950, gfx1030, gfx1100, gfx1101, gfx1102, gfx1150 and gfx1151, with and without the dot module's flag.

**Kernel, real shapes.** `llmx-shape-bench` on the model's Q4_K_M shapes at 2048 rows, one R9700 under Windows (driver HIP runtime 7.2), wall us a call without device timestamps, the default against `--kernels generic` in one binary (one clean pair, the matrix arm repeated within 1.5%; main ba0aaef70 with the kernel):

| call | generic tile | matrix tile | ratio |
|---|---|---|---|
| `ssm_out` 2048 x 4096 | 5042 | 809 | 6.2 |
| `attn_output` 2048 x 4096 | 5225 | 824 | 6.3 |
| `qkv` group, 8192 + 512 + 512 outputs of 2048 | 12047 | 1952 | 6.2 |
| `delta_step` 8192 x 2048, which holds one Q4_K tile | 17573 | 4260 | 4.1 |

The dense tile reaches about 42 T ops/s on 2048 x 4096, 24% of the 176 T/s the two-plane split can reach at the unit's measured 8-bit rate, and above the Vulkan tile's 37 T/s.
The whole pass of the shape bench falls from 1722 to 995 ms, and what is left is the routed expert step (about 696 ms), `delta_step` (128) and attention (97): the routed step, which this kernel does not serve, is the next cost.

**Model.** Qwen4-35B-A3B Q4_K_M at f16 on one R9700 under Windows (card 0300 as `rocm:2` and `vulkan:2`), tok/s, prompt / decode: the base `land/stack189` 4b202e673, this change at 40e7175e0, the same binary under `--kernels generic`, and llmx Vulkan of main ba0aaef70 on the same card.
`bench --p N --n 64 --r 3` is the median of three rotated rounds of three runs, 16384 one round of two runs, and the real text is `generate --temp 0 -n 64 --kv-tokens 20480` on a 16323-token file, three rotated rounds, and on a 2790-token file once.

| cell | base | matrix tile | `--kernels generic` | Vulkan |
|---|---|---|---|---|
| bench 269 | 882.6 / 117.5 | 1665.5 / 117.2 | 882.9 / 115.8 | 1324.5 / 140.7 |
| bench 2048 | 1006.6 / 117.7 | 1830.9 / 118.0 | 1008.7 / 117.1 | 2256.8 / 123.0 |
| bench 16384 | 955.6 / 104.4 | 1673.9 / 109.3 | 954.5 / 112.5 | 1899.3 / 119.5 |
| real text, 16323 tokens | 927.4 / 108.6 | 1589.1 / 109.0 | 925.4 / 108.6 | 1775.9 / 117.0 |
| real text, 2790 tokens | 898.8 / 115.6 | 1638.8 / 93.1 | 943.5 / 108.1 | not run |

Prompts read 71 to 89% faster and decode, which reads no tile, is level; a 269-token prompt now reads faster than under Vulkan, and Vulkan stays 12 to 23% ahead from 2048 tokens up.
The 64 greedy tokens after both real texts are equal in the base, the change and `--kernels generic`, and the 16323-token text's are equal again in a second run of each; Vulkan gives its own text, as its sums differ.
The box is shared: the timed runs waited for builds to end (`R97_QUIET`), yet other processes took up to 51% of the machine's CPU in some cells, and every sample is kept; the slowest is one 269-token round of the tile at 1193 tok/s beside such a process, and the 2790-token runs of the tile and of the generic arm had a build beside them (the low decode figure is that run's).

**What is left of a pass** (`bench --p 2048 --profile --ubatch 2048`, one whole pass, device time 1042 ms; read from one run): `llmx_q4_k_routed_tile16` 459 ms, `llmx_q4_k_tile16_mat` 167, `llmx_q6_k_routed_tile16` 109, `llmx_attention_tile256` 66, `llmx_gated_delta_rule` 29, `llmx_q4_k_routed_mid16` 25.
Vulkan's pass on the same card takes 947 ms, so the routed expert tiles, 57% of the ROCm pass and still a lane a row, are the gap.
A pass of 2048 rows in place of the default 512 reads the 2048-token prompt at 1941 and 1931 tok/s against 1819 and 1819 (two rotated rounds, `--ubatch`), and 1024 rows at 1894 and 1884; the device profile's default is not changed here.

## gfx12 routed matrix tile: a prompt's Q4_K expert products on the R9700's matrix unit (2026-12-13, perf/rocm-gfx12-routed-mat-p)

After the dense matrix tile (gfx12 matrix tile, above), the routed Q4_K expert builds, `llmx_q4_k_routed_tile16`, `_mid16` and `_narrow16`, were the largest cost of a prompt pass on gfx1201, still a lane a row with no matrix instruction.
`llmx_q4_k_routed_tile16_mat` is the dense matrix tile's body over the grouped call's table, built for gfx1200 and gfx1201 alone, and it takes every 16-bit Q4_K routed group of a prompt in place of all three generic builds.

**Why the bits are the generic builds'.** Each group's sums are the dense matrix tile's: a sub-block's exact 32-bit sum as two `v_wmma_i32_16x16x16_iu8` products of a signed high and an unsigned low activation byte plane, then the generic F32 steps in their order.
Every generic routed build gives an entry's output the same bits whatever group it falls in, so one kernel for every group size keeps them, and the twin test asks for equal bytes.

**Layout.** A block row is a group of up to 64 entries of one expert, as the generic routed tile's; a lane's row is its entry's twin row, read through the table, and its output goes to the entry's own row.
Each half of the block takes 32 of the rows: a half with no entry returns, one with 16 or fewer runs one row group, and one with more runs two, as the dense tile does.
The routed call has no parts and adds nothing, so the body's split and add paths are left out at compile time.

**Which groups.** The frozen rule was a group-size floor of 0, 16 or 32 entries, the lowest step time that loses nowhere; a floor of 0 won at every row count (shape bench, below), so the plan row `routed_mat_tile` takes every group the routed tiles took; a step of 2 to 16 rows runs the routed rows kernel `llmx_q4_k_routed16` in both arms, as before.

**Compiled code** (gfx1201, ROCm 7.2.1 `hipcc` on Linux, read): the kernel holds two inlined bodies, of two and of one row group, with 24 `v_wmma_i32_16x16x16_iu8` in all, 12 of them with a signed second operand, 129 VGPRs, 4096 bytes of shared memory, no spilled register, no scratch and no private segment.
The two-group body's step has 16 products, 32 `v_perm_b32`, 36 conversions and 8 `global_load_b128`, the dense tile's step; `rocm-isa` holds the product count, the signed operand and the absence of spills, and the kernel's absence from every other target's code object.
Against the base, every kernel of the gfx906 code objects is unchanged, and on gfx1201 only the dense tile, now an instance of the same template, moves: its step keeps its 16 products, conversions and loads, and takes 317 instructions against 314, with 3 fewer paired multiply-adds (`v_dual_fmac_f32`), as register allocation differs; the layout control's prompt figures, which run that dense tile, are within 0.4% of the base's in the model table below.
The Windows code object is not read.

**Kernel, real shapes.** `llmx-shape-bench` `moe_step` on the model's shapes, one R9700 under Windows, device us of a whole expert step and of its routed Q4_K kernels, weighted over the layers, medians of two rotated rounds (64 rows and up) or of three rotated rounds taken later with the box's other card held idle (2 to 32 rows); the arms are one experiment binary on PR 1068's head, the generic builds against the matrix tile at a floor of 0.

| rows | step, generic | step, matrix tile | routed Q4_K, generic | routed Q4_K, matrix tile | ratio |
|---|---|---|---|---|---|
| 2 to 16 | 249 to 550 | 257 to 551 | 76 to 338 | 76 to 337 | 1.00 (the same rows kernel) |
| 32 | 1179 | 801 | 847 | 478 | 1.77 |
| 64 | 1517 | 1059 | 1124 | 646 | 1.74 |
| 128 | 1919 | 1202 | 1444 | 734 | 1.97 |
| 256 | 2758 | 1413 | 2108 | 764 | 2.76 |
| 512 | 5016 | 2180 | 3878 | 983 | 3.95 |
| 1024 | 10489 | 4236 | 7955 | 1617 | 4.92 |
| 2048 | 17082 | 7707 | 12598 | 3161 | 3.99 |

A floor of 16 entries was slower than 0 at every row count from 64 (x1.02 to x1.54 of the generic step at 64 to 512 rows against x1.43 to x2.30), and a floor of 32 slower still.

**Removal arms** (the routed kernel's time at the same cells, against the tile, one round with the other card held idle): at 2048 rows, removing the float epilogue saves 16%, the matrix products 13%, the twin's reads past its first block 46%, the weights' reads 6%, both reads 47%, independent byte planes 1%, and all but the setup 89%; at 256 rows only the reads count, the weights' 14% and both 31%, removing the epilogue or the products saves nothing (the kernel takes 2% and 3% longer), and all but the setup saves 90%.
The prediction frozen before the run, 35 to 40% each for the epilogue and the products and under 10% for the reads, missed: the deep tile is bound by reading the twin's rows, which a group gathers from scattered entries where the dense tile reads them in order, not by issue.

**Model.** Qwen4-35B-A3B Q4_K_M at f16 on one R9700 under Windows (card 0300 as `rocm:2` and `vulkan:2`), tok/s, prompt / decode: the base, PR 1068's head ac9732897; this change; a layout control, the change with the plan row's pick forced off in the host, so it runs the base's kernels from the change's code layout; and llmx Vulkan of the base on the same card.
`bench --p N --n 64 --r 3` is the median of three rotated rounds of three runs, and the real text is `generate --temp 0 -n 64 --kv-tokens 20480` on a 16323-token file, three rotated rounds; the box's other card was held idle throughout, so no other run shared the machine, and each cell's monitor saw no other process above 0.1% of its CPU.

| cell | base | routed matrix tile | layout control | Vulkan |
|---|---|---|---|---|
| bench 269 | 1677.0 / 117.7 | 2678.5 / 118.7 | 1679.2 / 118.7 | 1321.6 / 140.3 |
| bench 2048 | 1820.0 / 117.5 | 2856.1 / 117.9 | 1811.9 / 117.5 | 2243.6 / 124.9 |
| real text, 16323 tokens | 1586.0 / 108.6 | 2432.4 / 108.6 | 1587.5 / 108.6 | 1785.2 / 117.2 |

Prompts read 53 to 60% faster than the base and the control, whose prompt figures are within 0.4% of the base's, and every ROCm prompt cell is now ahead of Vulkan on the same card, by 27% at 2048 tokens and 36% on the real text; decode, which runs no routed tile, is level.
A first set of these cells ran while another run used the box's other card, with other processes at up to 55% of the machine's CPU and decode spread from 80.7 to 118.7 tok/s; its prompt gains were the same, 51 to 59%, and it is replaced here by the set above.
The 64 greedy tokens after a 2790-token text and after the 16323-token text are equal in the base, the change, the control and the change under `--kernels generic`; Vulkan gives its own text, as its sums differ.

**What is left of a pass** (`bench --p 2048 --profile`, the change, 399 ms of sampled device time; read from one run): `llmx_q4_k_tile16_mat` 111 ms, `llmx_q4_k_routed_tile16_mat` 92, the Q6_K routed builds 83 (`_tile16` 62, `_narrow16` 13, `_mid16` 8), `llmx_attention_tile256` 27 and `llmx_gated_delta_rule` 20.
The Q6_K routed builds, still a lane a row, are the next cost, and the routed Q4_K tile's next gain at depth is in how it reads the twin's rows.

## gfx12 Q8_0 matrix tile: dense Q8_0 prompt products on the R9700's matrix unit (2026-12-20, perf/r9700-q8-f16-tile)

After the Q4_K tiles (gfx12 matrix tile and gfx12 routed matrix tile, above), a Q8_0 model's prompt on ROCm still ran the generic 16-bit tile, `llmx_q8_0_tile16` or its tall build, a lane a row with no matrix instruction: in a 2048-row pass of Qwen3-8B Q8_0 on gfx1201 the tall build took 2222 ms of 2503 ms of device time, about 13 T ops/s.
`llmx_q8_0_tile16_mat` is the same tile on the matrix unit, built for gfx1200 and gfx1201 alone, with the generic tile's grid, call, parts and bits; its plan row is `mat_tile`'s second, `prompt_tile:8`, and it takes every call the 16-bit tile takes, a split call and a group of projections included.

**Why the bits are the generic tile's.** The 16-bit class gives each block of 32 values an exact 32-bit integer sum of an 8-bit code times a 16-bit activation code, then `acc = fma(dw * dx, isum, acc)` in F32, block after block.
The kernel splits each activation code into a signed high byte and an unsigned low byte, as the Q4_K tile does, and takes the block's sum as 4 `v_wmma_i32_16x16x16_iu8` products a row group, the high plane first and shifted left by 8 before the low plane is added, so the sum wraps where the generic tile's does and the F32 steps are the generic tile's: the twin test asks for equal bytes.

**Layout.** The weights' codes are operand A, a register half an output, and the activation codes operand B, a lane a row; a wave takes 16 outputs by 32 rows as two row groups, and 8 waves fill the generic tile's 64 by 64, so the host's grid and `TileCall` are unchanged.
A Q8_0 block is 34 bytes, so a lane's two 8-byte runs of codes start at any byte: it reads the words that hold them and aligns them with `v_alignbit_b32`, and the third word of a run is the one holding its last byte, so the last run of a matrix reads nothing past it.
The first 16 lanes put the block's 16 output scales in the wave's shared memory, and the kernel has no barrier.
A first form read a fixed third word, up to 4 bytes past a run, which went past the end of a matrix whose last block starts 2 bytes after a word: `backend-rocm` ended in `hipErrorLaunchFailure` there, and the twin cells alone did not show it.

**Compiled code** (gfx1200 and gfx1201, ROCm 7.2.1 `hipcc` on Linux at the production flags, read): 77 VGPRs, 34 SGPRs, 512 bytes of shared memory, 1604 instructions, no spilled register, no scratch and no private segment.
The block loop has 141 instructions: 8 `v_wmma_i32_16x16x16_iu8`, 4 with a signed second operand, and 93 other vector instructions, among them 16 `v_perm_b32` for the byte planes, 16 conversions, 15 shifts and the F32 epilogue, with 4 `global_load_b128` of activations, 2 `global_load_b64` and 4 `global_load_b32` of codes and 2 `ds_load_b128` of scales.
So the loop is bound by its vector instructions rather than the matrix unit (read, not timed with removal arms).
Against main, every kernel of the gfx906 code object is unchanged, and on gfx1200 and gfx1201 the only difference in the int16 code object is the new kernel; `rocm-isa` holds its product count, the signed operand, the absence of spills and its absence from every other target's code object.
The Windows code object is not read.

**Kernel, in the model.** `bench --model --p 2048 --n 8 --profile`, Qwen3-8B Q8_0 at f16, one R9700 under Windows, two rotated rounds: the tile's device time falls from 2222 and 2244 ms (`llmx_q8_0_tile16_tall`) to 735 and 736 ms, 3.0x, and the pass from 2503 and 2531 to 1041 and 1042 ms.
Counted from the model's 6.95 billion weights of its 36 layers, the matrix tile reaches about 39 T ops/s at 2048 rows, near the Q4_K tile's 42; `llmx_attention_tile` (273 ms, 26% of the pass) is the next cost.

**Model.** Qwen3-8B Q8_0, Qwen3-0.6B Q8_0 and Qwen3.6-35B-A3B Q4_K_M at f16 on one R9700 under Windows (card 0700 as `rocm:0`), `generate --temp 0 -n 64 --ignore-eos --kv-tokens 20480` on 1963-, 2005- and 16080-token prompts, the median of three rotated rounds, tok/s, prompt / decode: main 020d2ccf2; this change; and a layout control, the change without its plan row, so it runs main's kernels from the change's code layout.
Each run's monitor saw other processes take at most 0.2% of the machine's CPU; the box's driver gives no GPU counters, so other GPU work is not known.

| cell | main | Q8_0 matrix tile | layout control |
|---|---|---|---|
| Qwen3-8B Q8_0, 1963 tokens | 806.3 / 65.79 | 1966.7 / 65.75 | 805.8 / 65.76 |
| Qwen3-8B Q8_0, 16080 tokens | 502.1 / 52.87 | 778.3 / 52.98 | 502.2 / 52.90 |
| Qwen3-0.6B Q8_0, 1963 tokens | 7926.6 / 417.80 | 13373.8 / 418.83 | 7965.4 / 417.52 |
| Qwen3.6-35B-A3B Q4_K_M, 2005 tokens | 2966.7 / 154.31 | 2966.6 / 154.55 | 2964.3 / 154.06 |

Qwen3-8B's prompts read 144% faster at 1963 tokens and 55% faster at 16080, where attention takes a larger share, and Qwen3-0.6B's 69% faster; decode, which reads no tile, and the A3B, which runs no Q8_0 tile, are level, and the control is within 0.5% of main in every cell.
The 128 greedy tokens after the 1963- and 16080-token prompts of both Qwen3 models and after the A3B's 2005-token prompt are equal in main and the change.
llmx Vulkan of main on the same card reads the 8B's 1963-token prompt at 3067 and 3111 tok/s and its 16080-token prompt at 1861 and 1877 (two rotated rounds, 128 tokens), so ROCm stays behind it, most at depth.

**Null: 128-output workgroups.** A form whose workgroup took 128 outputs, two waves an output group, read the 8B's 1963-token prompt at 1887 and 1883 tok/s against the 64-output form's 2055 and 2056 (one run each, two rounds), 8% slower, and was dropped.

## gfx12 Q8_0 matrix tile order: bands of 8 output tiles (2026-12-20, perf/r9700-q8-down-tile)

`llmx_q8_0_tile16_mat` (gfx12 Q8_0 matrix tile, above) ran Qwen3-8B's down projection, 4096 outputs over 12288 inputs, at about 33 T ops/s against 40 to 46 on the layer's other products, though every product runs the same block loop.
The grid ran its workgroups output tile first: at 512 rows, 64 output tiles by 8 row tiles, the whole 53 MB of down weights went through the cache once per row tile.

**Kernel** (one R9700 under Windows, card 0300 as HIP device 2, the experiment's `q8down` bench on block-major model-like data as the model's twin lays it out, two runs of three rotated rounds, 20 launches an arm, us a call, the median of each run; cold: 256 MB written before each launch, as each layer's down weights are new to the cache).
The arms are the product kernel, a copy of it, the copy with workgroups row tile first (`rows`), in bands of 8 or 32 output tiles over every row tile (`band 8`, `band 32`), and a removal arm whose every workgroup reads the same 64 weight rows (`warm weights`, other bits).

| rows, product | base | copy | rows | band 8 | band 32 | warm weights |
|---|---|---|---|---|---|---|
| 512, down 4096 x 12288 | 1605 / 1625 | 1607 / 1614 | 1147 / 1169 | 1153 / 1172 | 1498 / 1524 | 1107 / 1127 |
| 512, q and o 4096 x 4096 | 418 / 419 | 409 / 425 | 380 / 386 | 391 / 394 | 398 / 408 | 363 / 377 |
| 512, k and v 1024 x 4096 | 104 / 103 | 103 / 103 | 96 / 97 | 97 / 99 | 106 / 105 | 94 / 97 |
| 512, gate and up 12288 x 4096 | 1274.7 / 1297.2 | 1280 / 1289 | 1183 / 1196 | 1180 / 1201 | 1206 / 1217 | 1195 / 1212 |
| 2048, down | 6212 / 6234 | 6195 / 6262 | 4676 / 4723 | 4551 / 4605 | 6057 / 6112 | 4513 / 4555 |
| 2048, q and o | 1623 / 1644 | 1610 / 1633 | 1708 / 1734 | 1572 / 1591 | 1596 / 1610 | 1533 / 1555 |
| 2048, k and v | 372 / 381 | 371 / 380 | 374 / 386 | 387 / 398 | 382 / 398 | 373 / 386 |
| 2048, gate and up | 5096 / 5129 | 5104 / 5141 | 5092 / 5144 | 4738 / 4770 | 4797 / 4837 | 4951 / 4999 |

The base's 512-row gate and up cells are the raw lines' cold figures, a monitor line having cut their table row.
Warm weights take the down to 46 T ops/s, the other products' rate, so the down's loss was its weights' traffic, not its loop.
Band 8 gives that back with the base's bits in every cell: a 512-row layer's products (q, o, k, v, gate, up, down) fall from about 5209 to 4489 us cold (-14%) and a 2048-row layer's from 20394 to 17945 (-12%).
Rows first is as fast at 512 rows but 5% slower on q and o at 2048, band 32 gains a few percent on the down (7% at 512 rows, 2.5% at 2048) against band 8's 28%, and band 8 is 4 to 5% slower on k and v at 2048 rows, 15 to 17 us a call against 1600 saved on the down.
Back to back (warm), the down at 512 rows takes 1593 and 1628 us in the base and 1159 and 1175 in band 8.
Each run's monitor saw other processes take no CPU.

**Compiled code** (gfx1200 and gfx1201, ROCm 7.2.1 `hipcc` on Linux at the production flags, read): the kernel keeps the base's 77 VGPRs, no spill and no scratch, with 32 SGPRs against 34, and a block loop of 140 instructions with 8 `v_wmma_i32_16x16x16_iu8` and 93 other vector instructions against the base's 141, 8 and 93; the prologue, which maps the workgroup to its tiles with two divisions, grows, and `rocm-isa`'s record of its size on gfx1201 goes from 1133 to 1216.

**Model.** Qwen3-8B Q8_0 and Qwen3-0.6B Q8_0 at f16 on one R9700 under Windows (card 0300 as `rocm:2`), `generate --temp 0 -n 64 --ignore-eos --kv-tokens 20480` on 1963- and 16080-token prompts, three rotated rounds, prompt tok/s (each round) and decode tok/s at the median: base perf/r9700-q8-f16-tile 151c837e0; this change; and a layout control, this change with the band as wide as the grid, so the order is the base's from this change's code.
All three were built the same way on the box from source archives; each run's monitor saw other processes take at most 0.1% of the machine's CPU, and the box's other card may have run other work, which the driver's lack of GPU counters does not show.

| cell | base | band 8 | layout control |
|---|---|---|---|
| Qwen3-8B Q8_0, 1963 tokens | 1995.8 (2017.1, 1995.8, 1990.8) / 66.02 | 2145.6 (2177.4, 2137.1, 2145.6) / 65.99 | 1993.0 (2014.2, 1993.0, 1989.5) / 66.03 |
| Qwen3-8B Q8_0, 16080 tokens | 795.1 (803.0, 794.4, 795.1) / 52.99 | 821.5 (821.5, 823.1, 820.0) / 53.01 | 795.6 (794.9, 795.6, 798.4) / 53.04 |
| Qwen3-0.6B Q8_0, 1963 tokens | 13153.8 (13153.8, 13288.8, 13107.3) / 417.38 | 13136.7 (13136.7, 13001.5, 13136.8) / 418.51 | 13286.4 (13286.4, 13332.9, 13124.4) / 419.99 |

Qwen3-8B's prompt reads 7.5% faster at 1963 tokens and 3.3% faster at 16080, each round of the change above every round of the base and the control; the control is within 0.2% of the base there.
Qwen3-0.6B, whose 3 MB down fits the cache in either order, and decode are level: the change is 0.1% below the base and the control 1.0% above it, inside the rounds' spread.
The 64 greedy tokens of each cell are equal in all three builds.

## gfx12 Q4_K matrix tile order: bands of 8 output tiles (2026-12-20, perf/r9700-q4k-band)

On gfx1201 the Q8_0 matrix tile lost about a quarter of its down projection to weight traffic in output-first workgroup order, and bands of 8 output tiles gave it back (gfx12 Q8_0 matrix tile order, above).
`llmx_q4_k_tile16_mat` (gfx12 matrix tile, above) ran in the same order, so this asks whether its dense products lose the same way.

**Kernel** (one R9700 under Windows, card 0300 as HIP device 2, the experiment's `q4kdown` bench on block-major data with the twin's half sums, two runs of three rotated rounds, 20 launches an arm, us a call, the median of each run; cold: 256 MB written before each launch).
The arms are the product kernel, a copy of it, the copy in bands of 4, 8 or 16 output tiles over every row tile, and a removal arm whose every workgroup reads the same 64 weight rows (`warm weights`, other bits).
The shapes are Qwen3-8B's Q4_K products as the model groups them: q and k as one call of two projections, o, gate and up as one call, and the down, which is Q4_K in 18 of the Q4_K_M file's 36 layers and Q6_K in the rest.

| rows, product | base | copy | band 4 | band 8 | band 16 | warm weights |
|---|---|---|---|---|---|---|
| 512, down 4096 x 12288 | 1235 / 1245 | 1231 / 1243 | 1140 / 1152 | 1138 / 1129 | 1139 / 1147 | 1138 / 1147 |
| 512, o 4096 x 4096 | 393 / 402 | 391 / 407 | 370 / 374 | 374 / 368 | 372 / 362 | 379 / 376 |
| 512, q and k 4096 + 1024 x 4096 | 494 / 505 | 494 / 507 | 466 / 474 | 462 / 470 | 469 / 472 | 465 / 478 |
| 512, gate and up 2 x 12288 x 4096 | 2385 / 2412 | - | 2275 / 2290 | 2264 / 2285 | 2266 / 2284 | 2263 / 2287 |
| 2048, down | 4731 / 4766 | 4726 / 4762 | 4537 / 4577 | 4516 / 4559 | 4561 / 4598 | 4575 / 4619 |
| 2048, o | 1579 / 1591 | 1577 / 1591 | 1532 / 1557 | 1517 / 1538 | 1520 / 1533 | 1539 / 1549 |
| 2048, q and k | 1984 / 1991 | 1983 / 1993 | - | 1905 / 1912 | 1890 / 1917 | 1920 / 1935 |
| 2048, gate and up | 10269 / 10376 | 10254 / 10352 | 9275 / 9368 | 9220 / 9300 | 9225 / 9302 | 9781 / 9885 |

Cells marked - were broken by the monitor's lines in one run and are left out.
Unlike Q8_0's down (33 T ops/s against 46 with warm weights), every Q4_K product already ran at 41 to 44 T ops/s in output-first order, and warm weights gain 2 to 7.5%, so weight traffic is a small part of this tile's time.
Band 8 gains 4 to 10% in every cell with the base's bits, more than warm weights on the 2048-row gate and up; bands of 4, 8 and 16 are within a few percent of each other.
A 512-row layer's Q4_K products (q and k, o, gate and up, and the down in half the layers) fall from about 3890 to 3670 us cold (-6%), a 2048-row layer's from about 16200 to 14900 (-8%).
In two cells, the 512-row down and the 2048-row o, one low sample of the base or the copy reaches the band's range; every median is faster in both runs.
A removal arm whose row tiles all read the first row tile's activations is 25% slower at 2048 rows, so it says nothing about activation traffic and is not shown.
Each run's monitor saw other processes take no CPU.

**Compiled code** (gfx1200 and gfx1201, ROCm 7.2.1 `hipcc` on Linux at the production flags, read): the kernel keeps 130 VGPRs, no spill and no scratch, with 42 SGPRs against 40, and its three block loops keep 317, 391 and 394 instructions with 16 `v_wmma_i32_16x16x16_iu8` and 212, 244 and 246 other vector instructions; only the prologue, which maps the workgroup to its tiles, differs, and `tests/data/rocm_rows.tsv` records the kernel's size on gfx1201 as 1477 in place of 1396.
`llmx_q4_k_routed_tile16_mat` is unchanged: a routed group is one expert's entries, read once a group in either order.

**Model.** Qwen3-8B Q4_K_M and Qwen3.6-35B-A3B Q4_K_M at f16 on one R9700 under Windows (card 0300 as `rocm:2`), `generate --temp 0 -n 64 --ignore-eos --kv-tokens 20480`, three rotated rounds against main efcee9371 and a layout control, the same edit with the band as wide as the grid; prompt tok/s at the median, decode tok/s.

| model, prompt | base | band 8 | control |
|---|---|---|---|
| 8B Q4_K_M, 1963 tokens | 1633.6 / 99.0 | 1654.9 (+1.3%) / 99.0 | 1630.3 / 99.2 |
| 8B Q4_K_M, 16080 tokens | 741.1 / 72.0 | 747.5 (+0.9%) / 71.9 | 741.0 / 71.7 |
| 35B-A3B Q4_K_M, 2005 tokens | 2957.2 / 153.2 | 2963.1 / 153.9 | 2963.5 / 153.3 |
| 35B-A3B Q4_K_M, 16323 tokens | 1810.7 / 128.4 | 1809.5 / 128.4 | 1809.8 / 128.4 |

The 8B's 1963-token prompt is faster in each of the three rounds (+1.3%, +1.1%, +1.6%), its 16080-token prompt in two of three, and the control stays within 0.2% of the base; the 35B-A3B, whose prompt products are mostly routed, and decode are level.
The 64 greedy tokens are equal in every cell, and the matrix tile took 576 calls a run of the 8B (`matrix-paths`).
The gain is small because the tile's loop, not its weight traffic, sets its rate on this card: at 42 to 45 T ops/s in band order it reaches about a quarter of what the unit's 8-bit rate allows the two-plane split (gfx12 matrix tile, above), so the loop's 212 other vector instructions a step are the next lever.

## gfx12 Q4_K matrix tile block loop: removal arms and nine null candidates (2026-12-20, perf/r9700-q4k-loop on cdde5c55c)

The band order (above) left `llmx_q4_k_tile16_mat` at 42 to 45 T ops/s, limited by its block loop rather than its weight traffic, so this asks which part of the loop sets its time and whether a source change with the same bits takes it down (issue 1925).
No candidate did, and nothing lands.

**Setup** (one R9700 under Windows, card 0300 as HIP device 2, an experiment build that adds copies of the loop beside the product kernel in the same code object, its `q4kloop` bench on block-major data, three rotated rounds an arm a run, 1 to 4 runs, warm us a call at the median, every arm with the product kernel's band order and grid).
The cells are Qwen3-8B's Q4_K products at 512 and 2048 rows, as in the band section (above): the down 4096 x 12288, o 4096 x 4096, q and k 4096 + 1024 x 4096 as one call, and gate and up 2 x 12288 x 4096 as one call.
The product kernel takes 1132 to 1154, 2319 to 2335, 360 to 363 and 457 to 458 us at 512 rows, and 4624 to 4667, 9339 to 9443, 1531 to 1549 and 1934 to 1952 at 2048.
Every percentage is the arm's warm time against the product kernel's in the same run, the range over the 8 cells; the last builds' cold times (256 MB written before each launch) move the same way within about a point.
The monitor saw other processes take at most 0.1% CPU in every run.

**Removal arms** (other bits, what the loop's parts cost; x1, one run, `ne` and `nw` repeated in the later runs within 1.5 points):

| arm | removed | warm time |
|---|---|---|
| ne | the float epilogue: the scale, the minimum term and the f32 accumulation of each step's 8 integer sums | -29.2 to -34.4% |
| nw | the 16 `v_wmma_i32_16x16x16_iu8` a step (an empty asm keeps their operands) | -22.3 to -26.6% |
| np | the 32 byte-plane `v_perm_b32` that split each activation into its low and high byte | -5.0 to -7.2% |
| cl | the perms, the scale decode and the nibble masks | -8.8 to -11.1% |
| nd | the super-block scale decode (scales written once before the loop) | -0.1 to +9.4% |

The epilogue and the matrix products are more than half of the time and the perms a twentieth.
nd is slower although it has 351 instructions a step and 111 VGPRs against the base's 391 and 130: the compiler then issues the step's global loads one after another, each waited for before the next.

**Candidates**, all with the product's bits in every cell, the instructions and other vector instructions in the middle block loop a step and the VGPRs read from the gfx1201 code object (gfx1200 the same):

| arm | change | instr / VALU / VGPR | warm time |
|---|---|---|---|
| base | the product kernel | 391 / 244 / 130 | - |
| c1 | every lane decodes the super-block's scales once per 4 steps; the minimum stored negated, so its term is a plain multiply | 340 / - / 92 | -0.2 to +10.3% |
| c2 | flat loop, every input loaded a step ahead, the decode at super-block entry | - / - / - | +0.3 to +4.2% |
| c3 | c2 with two buffers used in turn and a branchless decode | 364 / 240 / 159 | -1.8 to +0.2% |
| c4 | half-step prefetch: the second half's activations load during the first, the next step's during the second, weights a step ahead | 385 / - / 133 | -1.2 to +0.3% |
| a0w6, a0w8, c1w6, c2w6 | `amdgpu_waves_per_eu` of 6 or 8 on the base, c1 and c2 | code unchanged | -2.2 to +0.5% (base), c1 and c2 as without it |
| e8 | negated minimum and the epilogue rewritten to give the compiler independent multiplies and fused multiply-adds to pair as dual issues | 374 / 237 / 130, 28 `v_dual_*` against 21 | +0.6 to +2.5% |
| e9 | e8 with the accumulators interleaved by row group in one 16-float vector | as e8 | +0.6 to +2.7% |
| e10 | e9 with the epilogue issued one operation for all 16 sums at a time | 366 / 236 / 132, 29 `v_dual_*` | +0.6 to +3.3% |
| e11 | e10 without the interleaving | as e10 | +0.7 to +3.2% |

A dash is a count not read.
c1 at 92 VGPRs (16 waves a SIMD against the base's 10) serializes its loads as nd does; c3 has 7% fewer instructions but 159 VGPRs and 9 waves; c2 copies 52 registers a step from the next step's buffers to the current ones.
e9 and e11 differ from e8 and e10 in 44 lines each with the same counts, so the interleaving changed nothing that was counted.

**Controls.** a0, a copy of the loop, takes -1.6 to +0.9% over the runs.
o8 and o6 were written as occupancy caps, the base with an LDS array for 8 or 6 waves, but the compiler removed the array's only store, so they compiled to a0's code at other addresses; they take -0.2 to +2.9%, so placement alone moves this loop by up to 3% on the 512-row o and by up to 1.3% elsewhere.
Every candidate falls inside that band or above it.

**Reading.** The frozen prediction for e8 to e11 was -1 to -4%, from 17 to 25 fewer instructions and 7 or 8 more dual issues a step; they are 0.6 to 3.3% slower, so the loop's time follows neither its instruction count nor its dual issues in the range a source change reaches.
The removal arm `ne` takes away the epilogue's instructions and also its dependence on each step's matrix results, and the candidates that cut the first left the second; that the dependence of the epilogue on the products, rather than the issue slots, sets the time is a guess no arm here isolates.
The lever that remains is a byte-plane layout of the activations, which the activation quantizer would write already split into low and high bytes so the loop loads each plane in place of building it with 32 perms a step; `np` bounds its gain at 5 to 7% of the kernel, and it is not started.

## gfx12 Q8_0 matrix tile staged: 128 outputs a workgroup through shared memory (2026-12-20, perf/r9700-q8-mat-staged)

`llmx_q8_0_tile16_mat` (gfx12 Q8_0 matrix tile and its order, above) read every weight block and every twin row from global memory in each wave, 8 matrix products a block over 141 loop instructions, and a 512-row Qwen3-8B layer's products took 4.5 ms, 46 T ops/s.
Its compiled loop had 93 other vector instructions beside the 8 products, and removal arms on a copy of the kernel put the time on those and on the products, not on the loads: no products took the layer 20 to 22% faster, no F32 epilogue 7 to 8% and no byte-plane permutes 2%.

**Design.** A workgroup of 256 threads takes 128 outputs by 64 rows, a wave 32 outputs by 32 rows, so each staged weight operand serves two row groups and each twin operand two output groups.
A step stages two blocks in shared memory: each thread reads one output's 34-byte block through aligned words and stores its codes in the order the matrix unit reads them, its scale as a float, and four threads a row store the twin's two blocks as signed high and unsigned low byte planes; 16 `v_wmma_i32_16x16x16_iu8` products a block follow, the high plane first, with the generic tile's F32 steps per block, so the bits are the generic tile's.
The host launches the tile at 128 outputs a workgroup and keeps the 64-output build's split, so parts and bits are unchanged; a step past a part's last block is skipped, and a block that starts on a word reads its last two codes as a half word, so the matrix's last block reads nothing past it.

**Kernel** (one R9700 under Windows, card 0300 as HIP device 2, the experiment's `q8loop` bench on block-major model-like data, two runs of three rotated rounds, us for a 512-row layer's q, k, v, o, gate, up and down, the median, warm / cold; every exact arm gave the product kernel's bits in every cell).

| arm | Qwen3-8B, 512 rows | change | Qwen3-0.6B, 512 rows | change |
|---|---|---|---|---|
| product kernel | 4486 / 4468 | | 425 / 431 | |
| copy | 4453 / 4466 | -0.7% / -0.1% | 409 / 424 | -3.7% / -1.6% |
| copy, no F32 epilogue (other bits) | 4164 / 4093 | -7.2% / -8.4% | 358 / 338 | -15.8% / -21.6% |
| copy, no byte-plane permutes (other bits) | 4389 / 4364 | -2.2% / -2.3% | 386 / 381 | -9.1% / -11.6% |
| copy, no matrix products (other bits) | 3579 / 3474 | -20.2% / -22.3% | 337 / 310 | -20.7% / -28.1% |
| staged 128 x 64, waves 32 x 32 (this change) | 3144 / 3137 | -29.9% / -29.8% | 303 / 290 | -28.6% / -32.8% |
| staged 64 x 64, 128 threads | 3262 / 3262 | -27.3% / -27.0% | 316 / 312 | -25.6% / -27.6% |
| staged 64 x 64, waves 16 x 32 | 3520 / 3491 | -21.6% / -21.9% | 320 / 319 | -24.8% / -25.9% |
| staged 128 x 128, waves 32 x 64 | 3096 / 3030 | -31.0% / -32.2% | | |
| this change, no F32 epilogue (other bits) | 2268 / 2301 | -49.4% / -48.5% | 239 / 231 | -43.8% / -46.3% |
| this change, no matrix products (other bits) | 2060 / 1992 | -54.1% / -55.4% | 214 / 205 | -49.5% / -52.5% |

At 502 rows the change takes the 8B layer from 4584 to 3146 us warm (-31.4%) and the 128-row form to 3102 (-32.3%).
The 128 by 128 form is 1.5% faster warm and 3.4% cold than this one but takes 201 VGPRs and 128-row tiles, which run short calls half empty, so it was not taken.
In the staged kernel taking out either the matrix products or the epilogue removes about half of the time, so the loop is bound by issuing the products and the epilogue's vector instructions together.
The bench's product kernel took 4461 us a 512-row 8B layer against 4.58 ms in the model's profile, 2.6% apart.

**Compiled code** (gfx1201, ROCm 7.2.1 `hipcc` on Linux at the production flags, read): 124 VGPRs, 32 SGPRs, 20992 bytes of shared memory, no spill and no scratch; the block loop runs a step of two blocks in 463 instructions with 32 matrix products, 64 conversions, 52 shifts and 16 permutes, against the bench form's 375 without the guards for an odd block count and the half-word read.
Each `__syncthreads` also emits a `global_inv`, two a step.

**Model.** Qwen3-8B Q8_0 and Qwen3-0.6B Q8_0 at f16 on one R9700 under Windows (card 0300 as `rocm:2`), `generate --temp 0 -n 64 --ignore-eos --kv-tokens 20480` on 1963- and 16080-token prompts, three rotated rounds, prompt tok/s at the median (each round) / decode tok/s at the median: base perf/r9700-attn-long 978fb3cc1; this change; and a layout control, the base with this change's kernel built beside its own under another name and never launched, and the host's grid expression in this change's form but never true.
All three were built the same way on the box from source archives; a landing run on the box's other card took up to 17% of the machine's CPU during 8 of the 27 runs, spread over the three arms, and the driver gives no GPU counters.

| cell | base | staged tile | layout control |
|---|---|---|---|
| Qwen3-8B Q8_0, 1963 tokens | 2477.3 (2513.3, 2477.3, 2474.8) / 66.04 | 3257.8 (3299.3, 3257.8, 3244.1) / 65.69 | 2479.6 (2509.2, 2479.6, 2467.7) / 65.53 |
| Qwen3-8B Q8_0, 16080 tokens | 1334.6 (1357.4, 1331.6, 1334.6) / 52.84 | 1548.8 (1555.5, 1548.8, 1536.0) / 52.97 | 1340.8 (1340.9, 1333.6, 1340.8) / 52.93 |
| Qwen3-0.6B Q8_0, 1963 tokens | 18627.9 (18627.9, 18656.7, 18577.9) / 416.35 | 20337.5 (20337.5, 20209.2, 20452.8) / 415.80 | 18582.6 (18700.5, 18582.6, 18078.5) / 414.71 |

Qwen3-8B's prompt reads 31.5% faster at 1963 tokens and 16.1% at 16080, where attention takes a larger share, and Qwen3-0.6B's 9.2% faster; every round of the change is above every round of the base and the control, the control is within 0.5% of the base, and decode, which runs no tile, is level.
The 64 greedy tokens of each cell are equal in all three builds.

**Vulkan, read.** Vulkan's `matmul_tile_m` stages weights in shared memory too, over four wave64 subgroups of 64 by 64 on f16 cooperative matrices with the activations rounded to f16, other numerics than the exact tile here, and its epilogue is one fused multiply-add an element a block against this tile's four instructions.

**What is left of a pass** (`bench --p 16080 --n 4 --profile` and `--p 2048`, this change in a diagnostic build that times every op of a reading in place of the first 4096, so all 11555 dispatches of the 16080-token pass are timed; one run each, read): at 16080 tokens `llmx_attention_tile_h` takes 6624 ms (63%) of 10461 ms of device time and `llmx_q8_0_tile16_mat` 3592 ms (34%), against a wall time of 10.54 s; at 2048 tokens the tile takes 478 ms (76%) of 627 and attention 116 ms (19%).
Vulkan's matrix tile and its reduction took about 3.99 s of the 16080-token pass and its attention about 4.18 s (scaled from a profile of the first 5683 tokens), so on this card ROCm's deficit at depth is now attention, and at 2048 tokens the matrix tile.

## gfx12 matrix tiles: sixteen-byte stores (2026-12-22, perf/r9700-mat-tile-stores)

`llmx_q8_0_tile16_mat`, `llmx_q4_k_tile16_mat` and `llmx_q4_k_routed_tile16_mat` wrote a thread's eight adjacent outputs of a row as eight 4-byte stores.
They now share `mat_store`, which writes them as two 16-byte stores through `quad_store`, the helper of the routed tiles and of gfx906's dense ones, and keeps the scalar stores for calls whose outputs are no multiple of four or not 16-byte aligned.
The values and their order are unchanged, so the bits are the generic tiles'.

**Model** (one R9700 under Windows, card 0300 as `rocm:2`, f16 cache, `generate --temp 0 --ignore-eos --ubatch 2048`, a 128-token reply, 5 alternating rounds against main 4d7289166; the box's connection lost some runs, so a cell holds 3 to 5 rounds an arm; median tok/s, prompt / reply).

| Model | Prompt tokens | main | 16-byte stores | prompt change |
|---|---|---|---|---|
| Qwen3-8B Q8_0 | 506 | 3711.8 / 68.0 | 3830.0 / 67.9 | +3.2% |
| Qwen3-8B Q8_0 | 1963 | 3425.5 / 64.5 | 3483.6 / 63.6 | +1.7% |
| Qwen3-8B Q8_0 | 16080 | 1828.1 / 52.3 | 1848.7 / 52.1 | +1.1% |
| Qwen3-8B Q4_K_M | 506 | 1985.8 / 107.3 | 2001.8 / 106.9 | +0.8% |
| Qwen3-8B Q4_K_M | 1963 | 1826.9 / 99.8 | 1848.3 / 99.4 | +1.2% |
| Qwen3-8B Q4_K_M | 16080 | 1239.4 / 71.9 | 1245.4 / 72.0 | +0.5% |

The reply runs no tile, and its medians on Q8_0 read 0.1 to 1.4% lower than main's in that run, so a second run took 512-token replies over 8 alternating rounds with main in each round twice.
Replies are level there: 67.3 tok/s against main's 66.9 and 67.2 after 506 tokens, and 64.5 against 64.2 and 64.5 after 1963, and in pairs against either main the median change is -0.19 to +0.68%, where main against itself gives -0.32 to +0.06%.
Prompts read 3525.0 against 3487.5 and 3471.1 tok/s and 3323.7 against 3281.1 and 3269.1, +1.3 to +1.8% in pairs.
The greedy ids of every cell equal main's.

## gfx12 matrix tiles for every integer weight type: prompt speed on the R9700 (2026-12-27, PR 2668)

A Q4_K_M file keeps some of its matrices as Q6_K, whose prompt products ran the generic tile while Q4_K's ran on the matrix unit.
`k_mat` (`kernels/int16_q4k_tiles.h`) gives every integer type but Q8_0, which has a dense matrix tile of its own, the matrix tile, dense and routed: `matrix-paths` counts 40 launches of `llmx_q6_k_tile16_mat` and 20 of `llmx_q6_k_routed_tile16_mat` in the 57-token run of Qwen3.6-35B-A3B, where main has none.

**Model** (R9700 under Windows, ROCm, f16, `generate --temp 0 --ignore-eos --ubatch 2048`, a 128-token reply, alternating rounds, main 23ded9fa34 -> c8d1c4c07c, 2026-12-27; median tok/s; 6 rounds in the one-card cells marked with a star, else 3).

| Model, cards | Prompt tokens | Prompt | Reply |
|---|---|---|---|
| Qwen3-8B Q4_K_M, card 0300 | 57* | 1052 -> 1423 | 104.6 -> 104.2 |
| | 506* | 1366 -> 1928 | 105.1 -> 103.7 |
| | 1963* | 1661 -> 2161 | 99.4 -> 99.3 |
| | 16080 | 1287 -> 1548 | 73.3 -> 73.0 |
| Qwen3.6-35B-A3B Q4_K_M, card 0300 | 57* | 804 -> 947 | 141.1 -> 141.7 |
| | 519* | 2042 -> 2967 | 147.3 -> 144.5 |
| | 2005* | 2507 -> 3211 | 167.4 -> 165.5 |
| | 16323 | 1930 -> 2294 | 158.6 -> 159.3 |
| Qwen3-8B Q8_0, card 0300, no new tile | 57 | 1633 -> 1737 | 68.7 -> 68.4 |
| | 506 | 2579 -> 2699 | 68.0 -> 67.7 |
| | 1963 | 2811 -> 2828 | 65.4 -> 65.5 |
| | 16080 | 1872 -> 1875 | 53.2 -> 53.2 |
| Qwen3-8B Q6_K, card 0700 | 506 | 695 -> 2218 | 82.1 -> 81.8 |
| | 16080 | 591 -> 1372 | 60.7 -> 60.9 |
| Qwen3-8B Q5_K_M, card 0700 | 506 | 485 -> 2597 | 94.5 -> 94.8 |
| | 16080 | 433 -> 1502 | 66.7 -> 67.0 |
| Qwen3-8B Q4_0, card 0700 | 506 | 434 -> 3042 | 115.4 -> 115.6 |
| | 16080 | 392 -> 1648 | 76.8 -> 77.2 |
| Qwen3-8B Q3_K_M, card 0700 | 506 | 948 -> 2418 | 107.7 -> 107.8 |
| | 16080 | 761 -> 1447 | 72.5 -> 72.7 |
| Qwen3-8B IQ4_XS, card 0700 | 506 | 415 -> 2904 | 108.0 -> 108.3 |
| | 16080 | 379 -> 1605 | 72.2 -> 72.8 |
| Qwen3-8B Q4_K_M, layer split over both | 506 | 2251 -> 2853 | 95.4 -> 95.7 |
| | 16080 | 2101 -> 2574 | 63.0 -> 62.8 |
| Qwen3-8B Q6_K, layer split over both | 506 | 925 -> 1748 | 74.1 -> 74.4 |
| | 16080 | 1000 -> 2310 | 53.0 -> 53.6 |
| Qwen3-8B Q4_0, layer split over both | 506 | 604 -> 2654 | 104.2 -> 103.2 |
| | 16080 | 678 -> 2717 | 66.6 -> 66.6 |
| Qwen3.6-35B-A3B Q4_K_M, layer split over both | 519 | 2757 -> 3483 | 143.7 -> 143.5 |
| | 16323 | 3266 -> 3848 | 133.4 -> 133.5 |

The greedy ids of every cell equal main's in all rounds.

**Why some replies on card 0300 read 1 to 2% lower.** Three cells of the table show it (506, 519 and 2005 tokens); the reply's kernels are not the cause. Removal arms (6 rounds, medians, ms the card was busy, prompt / reply):

| Arm, reply length | Qwen3-8B Q4_K_M, 506 tokens | 35B-A3B Q4_K_M, 519 tokens |
|---|---|---|
| main, 128 tokens | 373 / 1217 | 249 / 753 |
| change, 128 tokens | 264 / 1233 | 172 / 772 |
| change, 128 tokens, `--ubatch 128` | 294 / 1234 | 259 / 756 |
| change, 128 tokens, `--ubatch 64` | 339 / 1224 | 343 / 732 |
| main, 512 tokens | 374 / 4864 | 248 / 2665 |
| change, 512 tokens | 264 / 4889 | 172 / 2697 |
| main, 128 tokens, card 0700 | 250 / 1187 | 160 / 642 |
| change, 128 tokens, card 0700 | 179 / 1190 | 115 / 639 |

- The loss is 16 and 18 ms at 128 tokens and 26 and 32 ms at 512, where a slower reply kernel would give four times the first (64 and 74 ms).
- With its prompt slowed by a smaller `--ubatch` the 35B loses 2 ms at 128 rows a pass and gains 22 at 64; the 8B, whose prompt ends only 30 ms later at 128 rows, still loses 18 there and 8 at 64.
- On card 0700 the same two programs differ by 3 and -4 ms.

So it is when the reply starts, not what runs in it.

The cell of 2005 tokens was measured again with the clock beside it (2026-12-29, Qwen3.6-35B-A3B Q4_K_M, card 0300, 20 rounds, 100 runs, main 790732a89c -> b6bf1f273d, which holds PR 2359's opt-in tile on top of this change; means, greedy ids equal):

| | Main | Change | Difference in ms |
|---|---|---|---|
| Prompt | 782 ms | 609 ms | -22% |
| Reply of 128 tokens | 168.7 tok/s | 166.4 tok/s | +1.42% (95%: 0.92 to 1.94) |
| Reply of 512 tokens | 168.8 tok/s | 168.0 tok/s | +0.48% (95%: 0.08 to 0.85) |
| Last 384 tokens | | | +0.17% (95%: -0.32 to 0.61) |
| Card clock over the 128-token reply | 3206 MHz | 3029 MHz | |

The steps are level and the reply starts at a lower clock; the 8B is measured below, and for the other cells this is inferred.
Card 0300 comes out of the load at a low clock and takes a second or more of work to rise (clock sampled in issue 2354), and a prompt that ends 109 and 77 ms sooner leaves more of the slow part to the reply.
Prompt and 128-token reply together take 1590 -> 1497 ms and 1002 -> 944 ms.

On the landing base (30 Dec 2026, main 2a073e3f17 -> 6788d8dd90, card 0300, medians of 3 rounds, greedy ids equal):

| Q4_K_M, ROCm under Windows, f16, 128-token reply | Prompt tok/s | Reply tok/s | Request to last token |
| --- | --- | --- | --- |
| Qwen3-8B, 506 prompt tokens | 1675 -> 1874 | 107.7 -> 104.4 | 1490 -> 1497 ms |
| Qwen3-8B, 1963 | 1661 -> 2439 | 99.7 -> 99.8 | 2467 -> 2086 ms |
| Qwen3.6-35B-A3B, 519 | 2084 -> 3000 | 144.8 -> 144.8 | 1133 -> 1058 ms |
| Qwen3.6-35B-A3B, 2005 | 2522 -> 3223 | 168.2 -> 165.2 | 1558 -> 1397 ms |

The 8B's reply after 506 tokens took 3.20% longer, over the frozen limit of 3.0%.
That cell was run again with long replies beside short ones (30 Dec 2026, the same two programs, 20 rounds, 80 runs, means, greedy ids equal); it says where the loss lies and does not replace the 3.20%:

| Qwen3-8B Q4_K_M, 506 prompt tokens | Main | Change | Difference (95%) |
| --- | --- | --- | --- |
| Reply of 128 tokens | 105.90 tok/s | 105.16 tok/s | +0.71% in ms (0.10 to 1.27) |
| Reply of 512 tokens | 105.24 tok/s | 104.92 tok/s | +0.31% in ms (0.04 to 0.57) |
| Last 384 tokens | | | +0.18% in ms (-0.20 to 0.52) |
| Request to last token, 128 | 1588 ms | 1471 ms | -117 ms (-138 to -96) |
| Request to last token, 512 | 5215 ms | 5139 ms | -76 ms (-109 to -46) |
| Card clock over the 128-token reply | 2880 MHz | 2840 MHz | -40 MHz (-129 to 54) |

The reply starts slower and its later tokens are level; the card's clock is the likely reason, not shown.
The card stands at about 1700 MHz and leaves that at once in some runs and 410 to 510 ms after the prompt starts in most, so a prompt read sooner may leave more of the rise to the reply.
It rose at once in 3 of 20 runs of main and 8 of 20 of the change at 128 tokens, and in 8 and 7 of 20 at 512.
Compared within the same state, the change's 128-token reply is still 9 ms (at once, 1191 -> 1200) and 17 ms (later, 1212 -> 1229) longer, beside the 117 ms the request gains.

On 2026-12-23, with an older main: `bench -p 512 -n 512 -r 4` with the clock sampled beside it, main in each round twice, shows them level: at 3376 to 3392 MHz the reply is 165.3 tok/s on main (median of 11 processes, 162.6 to 166.0) and 165.4 with this change (5 processes, 164.2 to 165.8).
The same reply over forced tokens fell to 139 and 107 tok/s in two processes, both of main, at 2875 and 2548 MHz beside another program's 97 and 332 CPU seconds.

**Kernels** (card 0300, `backend-rocm-test`'s product of 2048 rows, the generic tile -> the matrix tile, mean of two runs' medians in ms).

| Type | Dense | Routed |
|---|---|---|
| Q4_K | 11.08 -> 1.55 ms | 10.13 -> 2.53 ms |
| Q8_0 | 5.30 -> 1.08 ms | 12.4, no matrix tile |
| Q5_K | 10.11 -> 1.61 ms | 10.80 -> 2.67 ms |
| Q6_K | 6.65 -> 1.94 ms | 11.88 -> 3.11 ms |
| Q4_0 | 10.75 -> 1.38 ms | 11.41 -> 2.41 ms |
| Q4_1 | 11.33 -> 1.47 ms | 11.22 -> 2.63 ms |
| Q5_0 | 11.06 -> 1.58 ms | 11.81 -> 2.57 ms |
| Q5_1 | 10.81 -> 1.61 ms | 11.38 -> 2.94 ms |
| IQ4_NL | 11.39 -> 1.46 ms | 11.60 -> 2.08 ms |
| Q3_K | 6.70 -> 2.01 ms | 12.31 -> 3.17 ms |
| Q2_K | 6.80 -> 2.02 ms | 7.69 -> 2.95 ms |
| IQ4_XS | 11.30 -> 1.46 ms | 11.97 -> 1.80 ms |
| IQ2_XXS | 11.21 -> 1.56 ms | 12.33 -> 2.08 ms |
| IQ2_XS | 7.17 -> 1.99 ms | 8.18 -> 2.31 ms |
| IQ3_S | 11.67 -> 1.69 ms | 12.14 -> 1.99 ms |
| IQ2_S | 7.22 -> 2.05 ms | 8.20 -> 2.63 ms |
| IQ3_XXS | 11.38 -> 1.64 ms | 12.00 -> 1.84 ms |
| IQ1_S | 11.96 -> 1.55 ms | 12.29 -> 1.78 ms |
| IQ1_M | 7.38 -> 2.06 ms | 8.54 -> 2.30 ms |
| Q1_0 | 10.95 -> 1.37 ms | 11.37 -> 1.60 ms |
| Q2_0 | 11.21 -> 1.38 ms | 11.72 -> 1.76 ms |
| NVFP4 | 7.19 -> 1.81 ms | 8.10 -> 2.06 ms |
| MXFP4 | 10.10 -> 1.69 ms | 10.82 -> 2.17 ms |

Q8_0 has only the dense matrix tile, so its routed prompt products still run the generic one.
At 40 and 16 rows the dense matrix tile is 2.7 to 6.5 times as fast; routed products of 40 rows are 1.7 to 3.2 times as fast on the 13 types that launch a tile there, and those of 16 rows launch none in either arm.

## Where a `llmx_hc_mix_q8c` launch spends its time on one MI50, and three null arms (2026-12-13, perf/hc-stream-split-189d on d1f55133d)

Every figure here is measured on one MI50 with the kernel of the stream split above at Qwen4-35B-A3B's shape (Q8_0, low rank 256), in a harness that launches the mix alone, 30 rounds of 40 launches, with the outputs' bits equal to the base over 40 sets in every arm.
Thread 0 of every block stored `s_memrealtime` (25 MHz, read in steps of 0.16 us) at 16 points of the kernel, which costs 0.75 us a launch, and the table gives the last block to pass each point, in us from the first block's entry.

| point | join, 1 column | 2 columns | 4 columns |
|---|---|---|---|
| norm blocks done | 3.5 | 6.1 | 6.4 |
| first barrier released | 5.3 | 6.9 | 7.2 |
| down dots done | 8.0 | 11.2 | 13.9 |
| low rows stored | 10.9 | 12.5 | 14.4 |
| up weights loaded | 12.6 | 15.8 | 17.8 |
| twin done | 14.2 | 17.8 | 20.8 |
| up dots done | 16.8 | 21.3 | 26.4 |
| end | 17.9 | 22.6 | 27.5 |

The next launch's first block enters 1.9 to 2.1 us after the last block's end, and the down weights, 2.2 MB, are loaded 3.2 to 4.8 us after entry, about 0.6 TB/s.
The launch is bound by memory traffic and not by arithmetic: the 4M multiply-adds of a column are under 0.1 us of lane time, while a launch reads 4.4 MB of weights from VRAM and every wave of the down phase loads the whole twinned column pair, 4.6 MB a pair.

Three arms followed from that reading, in us a launch at the median:

| columns | base | f: stream blocks dispatched first | p: up weight lines touched before the first barrier | w: column pair staged in LDS in the down phase | f and w |
|---|---|---|---|---|---|
| 2 | 21.46 | 21.00 | 22.97 | 21.21 | 20.81 |
| 3 | 25.90 | 25.21 | 27.30 | 25.93 to 28.33 | 25.21 |
| 4 | 28.83 | 28.36 | 30.30 | 28.84 | 28.31 |
| 8 | 45.82 | 46.27 | 47.78 | 47.95 | 47.12 |

- f was predicted to give 1.7 us, the stream blocks' norm ending as early as the join's, and gives 0.5 to 0.7 at 2 to 4 columns and loses 0.45 at 8: too small to land.
- p was predicted to give 2 us and loses 1.5: the touches fill 2.2 MB from VRAM while the down weights load, so those arrive 3.7 us later and the first barrier releases 2.1 us later, and the up weights then load in 2.1 us in place of 3.4.
  Loads at entry are bound by VRAM traffic and not by latency, so reading ahead what the same phase competes for moves the time and does not remove it.
- w was predicted to give 2 us a column pair, as `llmx_hc_wide_down` stages its rows, and gives 0.25 at 2 columns, nothing at 4 and loses 2.1 at 8, and its 22 KB of LDS a block leaves 2 blocks a compute unit resident in place of 3 (120 on an MI50 in place of 180).
  With f it equals f alone.

None of the three is a change, and what is left untried is the up weights touched after the first barrier, while VRAM is idle in the down phase, worth at most 1.3 us a launch.

## Grouped expert step on rows with different experts on one MI50 (2026-12-13, a78edf3e4)

Qwen4-35B-A3B Q8_0 at int8 on one card of a tensor group of two: 256 experts, 8 picks a row, width 2048 and 256 of the 512 expert rows.
A harness launches `llmx_moe_step_up_q8_0_g` and `llmx_moe_step_down_q8_0_g` 40 times a graph on their production grids, each launch on its own picks, with tables built as `llmx_moe_step_route_g` builds them.
Measured on an MI50 at host load 34 to 44, microseconds a launch at the median of 30 rounds; the megabytes are the weight rows a launch reads, the shared expert included.

| rows | picks | up us | up MB | up GB/s | down us | down MB | down GB/s |
|---|---|---|---|---|---|---|---|
| 1 | 8 experts | 16.98 | 10.0 | 591 | 10.58 | 5.0 | 474 |
| 2 | 16 experts | 30.08 | 18.9 | 630 | 17.10 | 9.5 | 554 |
| 4 | 32 experts | 54.64 | 36.8 | 673 | 29.59 | 18.4 | 621 |
| 4 | 16 experts, each of two rows | 33.40 | 18.9 | 567 | 19.35 | 9.5 | 489 |
| 2 | 8 experts, each of both rows | 20.26 | 10.0 | 495 | 12.05 | 5.0 | 416 |
| 4 | 8 experts, each of all rows | 24.79 | 10.0 | 404 | 14.89 | 5.0 | 336 |

- A row whose experts no other row picked adds 12.5 us to the up launch and 6.3 us to the down launch, its own 8.9 and 4.5 MB at about 710 GB/s, which is 0.75 ms a pass a row over 40 layers.
  A row on experts another row picked adds 2.6 us and 1.4 us, so the grouping by expert already shares what can be shared.
- At 4 rows of different experts the two launches read at 673 and 621 GB/s, the rate of the dense Q8_0 products in production (gate and up 723, down 671; Device limits, above) and 70 to 76% of the 889 GB/s read ceiling.
  At the ceiling's floor fit, 3.3 us and the bytes at 889 GB/s, the pair would take 68.7 us in place of 84.2, which bounds any kernel change at 0.62 ms of a 4-row pass.
- The down launch with its dot products removed, loads, reductions and stores kept, takes 29.04 us against 29.60 at 4 rows of different experts and 10.28 against 10.60 at one: it is bound by the weight read, not by arithmetic.
- Up with both output rows' weight words loaded before the first row's dot products and stores, in place of a load, a dot and a store a row: 53.96 us against 54.50 at 4 rows of different experts, 29.86 against 30.05 at 2 and 17.36 against 16.96 at one, with equal bits.
  It holds 63 VGPRs in place of 47, and loses where rows share experts (29.39 against 24.80 at 4 rows on 8 experts). Not a change.
- `llmx_moe_step_up_q8_0_g2`, 32 output rows a block in place of 8, on the same tables: 68.30 us against 54.44 at 4 rows of different experts and 41.34 against 24.78 on 8 shared experts. The 8-row blocks stay.
- A read arm with no arithmetic at all, 16-byte loads of the same bytes on the same grid at 7 VGPRs, takes 79.9 us where the up launch takes 54.6 and 15.7 where it takes 17.0: with every block resident at once it reads slower, so it is not a ceiling and is not quoted as one.

So what a row with its own experts adds to the expert step is its weight bytes at the card's product read rate, and no order of loads or block size tried here moves it.
What is left untried is a layout that holds an expert's gate and up rows of a block side by side, one region a block in place of two.

## Experts in slots run before the host's read (2026-12-13, perf/expert-residents-first on 016055ab8)

A prompt step of a cached MoE layer waited for the host's first read before its first products, and brought a wave for every round, though a routing profile leaves 97.5% of a 17858-token prompt's picks in the slots from the load.
`ExpertRing::plan` now gives such a step a first round without a wave over the experts the slots hold, and the rounds after it cover the others alone, so the first read overlaps those products.
Qwen4-35B-A3B Q8_0 at int8 on one MI50, `generate --cpu-moe --expert-profile` in a container capped at 34 GiB, the files in the page cache, 128 tokens out, three rounds with the arms alternated, base 016055ab8:

| Prompt | prompt tok/s, base | change | decode tok/s, base | change | waves, base | change |
|---|---|---|---|---|---|---|
| 17858 tokens, median | 1035 | 1263 (+22%) | 102.9 | 103.2 | 18577 to 18879 | 2228 to 2260 |
| 269 tokens, median | 281 | 390 (+39%) | 89.3 | 90.7 | 2112 to 2199 | 308 to 311 |

The rounds are 490, 1035 and 1055 against 1012, 1299 and 1263 at 17858 tokens, and 289, 281 and 263 against 284, 390 and 443 at 269.
The first round of each arm read up to 26.7 s from the disk at a machine load above 40, and the 269-token cell reads 0.8 GiB of experts in under a second, so it follows the disk: the gain there is measured but not settled.
The time waiting for waves falls from 9.8 to 7.9 s at 17858 tokens, and the pulls and the token ids are equal in every cell (2760 and 2791 pulls, the order of the rounds differing).
The gain at 17858 tokens is far outside the code layout band, so no layout control was run.
What is left of the prompt is the host's read of the experts outside the slots, 5.9 to 9.7 s for 8.7 GiB.
## Packets in flight on HIP: a full ring on a shared MI50 stops the stream (2026-12-13, fix/rocm-ring-full on 6d61e15ac)

With HIP 7.2.1 (libamdhip64 7.2.70201) a stream whose 16384-packet ring is full can stop for good on an MI50 that other processes use too: the read index stays, write minus read is 16385, the slot after the read index holds an invalid header on a newly written kernel body, and the host spins in HIP waiting for room.
All of this is measured on one MI50 with three suite parts of main running beside the case, arms in turn.

| Case | main | main, `DEBUG_CLR_GRAPH_PACKET_CAPTURE=0` | bound of 8192 in flight |
|---|---|---|---|
| `backend-rocm-ring`, 151552 kernels in graph runs of 32, loaded card | stops 7 of 9 | 0 of 8 | 0 of 9 |
| the same, card alone | 0 of 2 | 0 of 1 | 0 of 3 |
| `server`'s paused-prompt check, Qwen3-0.6B Q8_0, `--ubatch 1`, loaded card | stops 4 of 4 (240 s limit) | 0 of 4 | 0 of 6 (24 to 30 s) |
| `generate`, Qwen3-0.6B Q8_0, 16k prompt at `--ubatch 1`, card alone, 400 s | 0 of 2, ring full throughout | - | 0 of 2 |

What it takes: graph launches, a host a whole ring ahead, and other processes on the card; a full ring alone ran 3.4 million packets without a stop.
Read from HIP's source, not proven: its graph launch waits for room with a bound one slot looser than its single launch, so it reuses the slot the device released last, whose header the runtime may still invalidate.
HIP 7.1.0 to 7.2.1 have that launch; 7.0.0 and 6.4.0 do not.

The bound costs nothing measurable.
In the 16k `--ubatch 1` case the fix kept 7392 to 8423 packets queued over 270 readings, the card read 100% busy in every one, and after 386 to 389 s the device had run 3.43 and 3.43 million packets with the bound against 3.44 and 3.43 without.
Timing, base 6d61e15ac against the fix 1d057e786 and a control that records the marks and never waits (646264bb3), rotated rounds, medians, tok/s:

| Cell | base | fix | control |
|---|---|---|---|
| Qwen4-35B-A3B Q8_0 int8, two MI50s, tensor width 2, 512-token prompt: prompt | 2550.51 | 2547.72 (-0.11%) | 2547.34 |
| the same: decode of 256 | 147.27 | 146.88 (-0.26%) | 146.35 |
| the same, 16k prompt (2 rounds, mean): prompt | 2754.38 | 2758.92 (+0.16%) | 2771.56 |
| the same: decode of 256 | 133.23 | 132.47 (-0.57%) | 134.07 |
| the same, `serve`, 1 request, 512 + 128 tokens: output tok/s in all | 103.0 | 104.7 (+1.7%) | 105.2 |
| the same, 4 requests | 142.7 | 145.6 (+2.0%) | 146.6 |
| Qwen3-0.6B Q8_0, one MI50, 506-token prompt at `--ubatch 1`: prompt | 145.07 | 144.99 (-0.06%) | 141.17 |
| the same: decode of 256 | 441.00 | 440.59 (-0.09%) | 436.08 |
| the same at `--ubatch 512`: prompt | 14829.92 | 14779.75 (-0.34%) | 14198.28 |
| the same: decode of 256 | 429.36 | 432.07 (+0.63%) | 434.38 |

The control, whose executed code differs from the fix by one constant, moves a cell by up to 4.3%, so every difference is inside the layout band.
Other llmx jobs held the other cards throughout; the load average was 17 to 25.

## A walk's own rows through its own slot on four MI50s (2026-12-14, perf/q27-own-slot on 858d19dc2)

The pushing held Q8_0 build that also takes the sum (`q8_0_half_walk`, docs/src/backends-gpu.md) stored a member's own row tile beside a pushed flag, and its takers read the flag before the own rows.
The walk now stores its own tile into its own slot exactly as it stores the peers' tiles, and the takers read every slot the same way (`group_take_slots` in `kernels/group.h`), so the flag, its memory and `GroupTail.pushed` go.
Staging is uncached memory, so the own-slot store reaches the takers without a fence, but this shape had a race: a wave sent each member's copy and read the rows itself, while the takers may write the total over those rows once every slot holds them, the own slot included.
A peer's wave that read late then sent the total as this member's part, at tensor width 3 or more, until one wave read each unit once for every slot (docs/STATUS-2026-12.md, A walk reads its rows once).
Three other forms of the send, one of them with the waves sharing the members behind a barrier, are no faster than one wave beyond what a layout control moves (same record).
Qwen3.8-27B Q8_0 at int8, four MI50s at tensor width 4, `generate` of 256 tokens after a 269-token prompt with no drafter, 3 rounds with the arm order rotated, tok/s:

| Arm | decode, 3 rounds | median | change | prompt median |
|---|---|---|---|---|
| main 858d19dc2 | 78.99 79.04 79.04 | 79.04 | - | 1070.19 |
| layout control (an unused take in `group.h`, two checks swapped) | 78.97 79.01 78.91 | 78.97 | -0.09% | 1070.61 |
| own slot, no pushed flag | 80.35 80.40 80.41 | 80.40 | +1.72% | 1060.71 (-0.9%) |

Greedy ids are equal to main's in every round, and the gain is far outside the control's band.
A second run of the change on four other cards decoded at 80.23, 80.37 and 80.56.
The prompt does not reach the walk, since prefill sums take the one-shot form, and its rounds overlap main's (1060.7 to 1064.4 against 1062.0 to 1073.0).

The steps measured before this shape, against main 38342f90c (79.01 tok/s at the median) on the same model and cards:

| Variant | decode tok/s, 3 rounds | predicted | result |
|---|---|---|---|
| V1, the host keeps a pushable held launch past a chunk flush | 79.09 79.03 78.93 | 79.6 | no gain: non-walking sums a token fell from 6/5/3/1 to 4/1/1/0 a member, and they cost nothing measurable |
| V2, V1 with the own slot and no flag | 80.50 80.34 80.36 | 82.2 | +1.7%: the flag's polling (0.17 ms a token) and 0.05 ms more; the takers' reload of own rows was not the cost predicted |
| V3, V1 with a 16-byte push a block and no tile count | 76.53 76.28 76.51 | 83.5 | -3.2%: 1280 blocks each storing to three peers and to their own slot cost 0.64 ms more than the tile push with its count, as D2's push did |

The change lands as V2 without V1.
Compiled code on gfx906, with branch offsets and pc-relative literals set aside: only the 16 held builds `llmx_q8_0_half8_1h2p` to `1h9w` of the `int16` and `int16dot` objects change.
In `int16dot` the walk `llmx_q8_0_half8_1h5w` falls from 1726 to 1233 instructions and from 99 to 87 SGPRs at 51 VGPRs, the pushing builds move by -62 to +2 instructions, and `1h8w` rises from 68 to 84 VGPRs, still three waves a SIMD; no build spills or uses scratch.
Under rocprof `1h5w` takes 54.2 us at p50 against 61.0, and `1h2w` 29.8 against 34.7.

What is left of the walk's end is the wait for the peers' last tile, about 0.68 ms a token of the 0.90 that removing the sum's wait recovered.
Removal arms on this change, which give wrong tokens and bound what hiding a launch could give, on four MI50s, 3 rounds, tok/s at the median:

| Arm | decode | predicted | recovered ms a token |
|---|---|---|---|
| this change | 80.37 | - | - |
| the 122.7 norm launches a token dropped (`llmx_rms_norm_32_twin8`) | 86.28 | 84.6 | 0.85 |
| the 61.3 silu launches a token dropped (`llmx_silu_mul_twin8`) | 82.53 | 82.1 | 0.33 |
| both | 88.67 | 86.9 | 1.16 |

A norm launch costs about 7.0 us on the path and a silu launch 5.3, more than the 4.3 us launch floor (The fixed part of a held launch, above), so hiding the norm's launch under the walk's wait and fusing silu into gate and up are bounded at 86.3 and 82.5 alone and 88.7 together, above the 85 the four-card goal needs.

## An MTP draft head over a prefix of the vocabulary (2026-12-14, null result on d20365fd9)

The idea: the draft head (`blocks::draft_head`) computes logits only over the first K token ids, so each draft step reads less of the head matrix, and verify still decides every token, so output is unchanged.
A draft whose true token lies at or past K is always rejected, so the useful number is the share of tokens below K.
Measured with the Qwen3.8-Flash-Next tokenizer (vocabulary 248320) through `llmx tokenize`:

| text | tokens | below 64k | below 96k | below 151643 |
|---|---|---|---|---|
| wikitext, the 17k-prompt cell's file | 14798 | 0.974 | 0.995 | 0.996 |
| an English history paragraph | 268 | 0.978 | 0.996 | 0.996 |
| `docs/SPECULATIVE.md` | 15733 | 0.984 | 0.998 | 0.998 |
| `src/model/passes.hpp` | 16664 | 0.990 | 0.9998 | 0.9998 |
| a Chinese paragraph | 366 | 0.082 | 0.410 | 1.000 |
| a Russian paragraph | 163 | 0.411 | 0.411 | 0.558 |

The saving is computed, not measured, from a profile of 4 MI50s with `--cpu-moe` and the Q8_0 MTP head, where the head took 0.78 of a draft step's 2.0 ms of device time and a round took 39.3 ms.
With a 96k prefix, the saving is about 1.0 to 1.4 ms a round, so 2.5 to 3.5% of English decode, which is inside the layout band.
At the same cut, under half of the Chinese and Russian tokens can be drafted, so drafting in those languages would collapse.
No prefix of ids serves every language, because the extension past id 151643 holds Cyrillic and other scripts while Chinese sits between 64k and 151k.
A subset chosen by frequency and carried with the drafter would avoid that, but it needs a new GGUF key and a corpus for a gain inside the band, so it is not built.

### Combined Q8_0 row kernels in serve (2026-12-14)

This screen measures the grouped experts, wide rows and narrow two-plane
products together. All three builds ran the same ROCm TP2 server with
F16 activations on two MI50 cards. Qwen4 used host lookup and a microbatch
of 128. No drafter ran. For each model the six launches ran main, trial,
layout, layout, trial and main in that order. Each request generated 64
tokens. The HTTP output hashes and native greedy token IDs matched in all
three builds. These checks do not replace the HF or reference speed gates.

Throughput includes prompt processing. The last column gives the change
against main and the noise band, the larger of repeat variation and
the effect of changing the code layout on main. A signal needs both a
gain above this band and wins against both paired main runs.

| Model | Input | Requests | Main tok/s | Trial tok/s | Layout tok/s | Change / band |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B | 16 | 1 | 83.99 | 85.80 | 84.87 | +2.15% / 1.59% |
| Qwen4-35B | 16 | 2 | 124.93 | 128.46 | 123.66 | +2.82% / 3.89% |
| Qwen4-35B | 16 | 4 | 191.38 | 207.55 | 183.09 | +8.45% / 4.34% |
| Qwen4-35B | 16 | 8 | 254.24 | 257.94 | 249.94 | +1.46% / 4.24% |
| Qwen4-35B | 16 | 16 | 267.83 | 285.63 | 279.93 | +6.64% / 4.52% |
| Qwen4-35B | 16384 | 1 | 4.30 | 4.30 | 4.32 | -0.12% / 0.42% |
| Qwen3-8B | 16 | 12 | 309.11 | 351.05 | 301.98 | +13.57% / 2.31% |

Qwen4 cleared this screen at one, four and 16 short requests. Two and
eight requests were inconclusive. The long prompt changed little.
The dense model gained throughput but its first token took 254 ms
against 225 ms on main and 362 ms on the layout control. At eight
requests Qwen4 took 211 ms against 176 and 186 ms. Keep these delays
visible when deciding which paths to enable.

The eight-request case shows why the HTTP result matters. For each of
the six bursts per build, select the request with the longest reported
time from queuing through generation. Compare the means in ms.

| Build | Queue through first token | Generation | Burst wall | Full-width passes in the last eight per burst |
| --- | ---: | ---: | ---: | ---: |
| Main | 324.72 | 1694.91 | 2020.51 | 28 / 48 |
| Trial | 471.31 | 1516.02 | 1988.08 | 3 / 48 |
| Layout | 384.79 | 1669.07 | 2054.65 | 18 / 48 |

Generation took 179 ms less on average in this comparison. Time to the first
token was 147 ms longer. The mean wall time fell by 32 ms. All eight
requests had the same prompt length and the client released them within
0.23 ms in every burst. The server finished their prompts at different
times. Only three of the trial's last 48 sampled passes carried all eight
decode rows. This count covers the tails alone. The timings do not tell
us whether the kernels caused the difference in scheduling.

The Qwen4 run on renderD128 and renderD129 flagged CPU pressure above
10 percent in 23 of 193 samples and IO pressure in 129. The dense run
on renderD134 and renderD135 flagged 6 and 9 of 32 respectively. Every
sample stayed in the report. The timing archives start with
e51e77d1e5c97e86 and 40d0712d8d696fb7 respectively.

| Build | Revision | Binary SHA256 |
| --- | --- | --- |
| base | 412e7f47b110 | 401d840e7687d019f654d499e70ae1f92ef68d72e6a8958db13b8f4f38c3e671 |
| trial | 6a77b4f36707 | 4e39af02bf42b19c40dafb61036360442909f58a572c0513bd6fa7a5ddd145e6 |
| layout | 2f1a8e6e0ba3 | 5d1211754151ab8908534f4f364d56a3e90c35f9e062e905a8446ae65fb220fe |

## Vulkan tensor group's sums into a residual on Linux (2026-12-14, fix/vulkan-tagged-engage on 412e7f47b)

Qwen3.5-35B-A3B UD-Q8_K_XL at f16 over two MI50s under RADV, tensor width 2, `bench -p 512 -n 128`, three runs a cell, on main, the change and a layout control whose code is the change's with `tagged_crossover` left at 0.
The fenced route spent 2.4 ms a pass in the host on the sums' tickets and 4.4 ms waiting for a command slot, and each card stood idle 4.9 ms a token, so a busy host cut the group's reply rate in half; the tagged route had been on only for sums in place, and a decode pass makes all its 80 sums a token into a residual (`group sums: tagged 0, fenced 10240` over 128 tokens).
With the receivers summing in place and each member adding its summed rows to the residual after them, the same run makes `tagged 10160, fenced 80`, the 80 being the prompt's sums past 8192 floats, and the greedy ids of 128 tokens equal main's and the control's at tensor width 2 and main's at the layer split.

| Reply, 128 tokens after 512, tok/s | main | control | change |
|---|---|---|---|
| round 1 | 73.57 | 74.57 | 100.76 |
| round 2 | 70.34 | 70.18 | 95.09 |
| round 3 | 67.73 | 67.52 | 83.24 |
| median | 70.34 | 70.18 | 95.09 (+35.5% on the control) |
| two busy loops on each of the job's CPUs, round 1 | 38.96 | 41.57 | 80.60 |
| the same, round 2 | 44.90 | 37.99 | 47.92 +- 12.77 |

The arms ran rotated within each round, each in a container held to the job's four CPUs, while other jobs held the machine's other cards and CPUs at a load average of 28 to 45.
The 512-token prompt read at 1346 to 1388 tok/s in every arm, as its sums past 8192 floats keep the fenced route.

## The relative prompt tile at one head a block from the head-group body (2026-12-15, kplan/rel-tile-g1 on 72669f0f1)

`llmx_attention_rel_tile` is now `attention_rel_tile_group` at one head a block, 32 rows of 16 lanes, beside `llmx_attention_rel_tile_g3` at three; the REL form of `attention_tile` (8 lanes a row) is gone.
Microbench on one MI50 (renderD130), F32, 128-wide heads, 16 relative values, extent 1024, a sink, the call `attention_rel_sink` (store and tile), ms a call at the median of 7 rotated rounds; window 0 reads the pool, window 1024 a ring; measured on the bench tree 3bd84378, whose one-head build is the product's at 8489645d1 (128 VGPRs, no spill), while other jobs held the machine's other cards at a load average of 34 to 41:

| rows, heads / kv heads, window | old `rel_tile` | G = 1 | g3 | g3 again (A/A) | g3 against G = 1 |
|---|---|---|---|---|---|
| 2048, 24 / 8, 0 | 7.953 | 6.653 | 6.132 | 6.150 | -7.8% |
| 2048, 24 / 8, 1024 | 6.134 | 5.420 | 4.831 | 4.833 | -10.9% |
| 2048, 12 / 4, 0 | 3.991 | 3.317 | 3.045 | 3.052 | -8.2% |
| 2048, 12 / 4, 1024 | 3.078 | 2.721 | 2.395 | 2.401 | -12.0% |
| 16384, 24 / 8, 0 | 491.7 | 358.0 | 373.0 | 372.8 | +4.2% |
| 16384, 24 / 8, 1024 | 62.62 | 56.52 | 50.41 | 50.45 | -10.8% |
| 16384, 12 / 4, 0 | 245.5 | 175.4 | 178.9 | 178.9 | +2.0% |
| 16384, 12 / 4, 1024 | 31.27 | 28.09 | 24.77 | 24.77 | -11.8% |

G = 1 against g3 differs in 0 values in every cell, the three smoke cells too, so the one-head build is g3's twin bit for bit; the old 8-lane tile differed in most values by at most 1.8e-7 of outputs near 0.9.
At one head a block the table's staging needs three values a thread (48 columns of 16 values over 256 threads) against two at three heads; on gfx906 holding all three in registers under the next step's sums took 128 VGPRs with 3 spilled (16 bytes of scratch), two with 2 spilled (12 bytes) and one with 1 (8 bytes), so the one-head build reads all three when the step stores them, at 128 VGPRs with no spill or scratch, and g3 keeps its two in registers at 127.
The spill cost little: two earlier runs of the same cells on renderD136, with the one-head build holding three and then two values in registers, gave G = 1 within 2.3% of this run and g3 the same lead, 11.5 to 16.1% with a window or at 2048 rows and 1.6 to 3.7% behind at 16384 rows without one; g3 itself ran up to 2.8% slower here than there, so the cards differ by about that much.
So g3 stays the plan's row: Inkling-2's prompts read keys over a 1024-position window on 40 of its 48 execution layers (docs/INKLING2.md), where it saves 11 to 12%, and it trails only on the full-attention layers of long prompts.

## Exact recovery of the rel tile's fold (2026-12-15, perf/rel-fold-quads on 72669f0f1, issue 1261)

PR 988 made `llmx_attention_rel_tile_g3` fold each block of 128 keys into the row's output, which cost Inkling-2-Mini 3.8% of its 16384-token prompt rate on two MI50s at tensor width 2 (1755.4 to 1689.4 tok/s; a layout control +0.0%), its g3 calls going from 11.1 to 13.1 ms each at that length (rocprofv3).
On one MI50 at the model's tensor-width-2 shape (12 query heads over 4 kv heads, f32, 9 rotated rounds, ms a call at the median), arms against main's g3, every exact arm 0 differing 32-bit words:

| cell | main g3 | pre-988 body | layout copy | skip the rescale at -inf | fold in 16-byte words | removal: no output read | removal: fold at the end |
|---|---|---|---|---|---|---|---|
| 512 | 0.2493 | 0.2153 (-13.6%) | 0.2494 | 0.2498 | 0.2346 (-5.9%) | 0.2417 | 0.2403 |
| 2048 | 2.9305 | 2.5533 (-12.9%) | 2.9337 | 2.9400 | 2.8206 (-3.7%) | 2.7972 | 2.7165 |
| 512 after 1536 | 1.5753 | 1.3105 (-16.8%) | 1.5575 | 1.5707 | 1.5027 (-4.6%) | 1.4995 | 1.4347 |
| 16384 | 173.52 | 151.43 (-12.7%) | 173.60 | 173.80 | 168.81 (-2.7%) | 164.82 | 157.64 |

Reading and writing the output in 16-byte words at each fold and at the final division is the one exact gain, about a fifth to a third of the loss, and it is the change kept; skipping the rescale while a block's maximum is -inf gains nothing.
The inexact arms bound the rest: not reading the output saves 5% at 16384 and folding once at the end 9.2%, so most of what remains is the fold itself and the rescales after each block restarts at -inf, which the order of operations fixes and the frozen bound forbids changing (the pre-988 order fails `backend-rocm` inkling2 at 374.76 ulps, bound 256).
Rebased on PR 1317 (e48719a8b), where both tiles build this body, the change reads Inkling-2-Mini's 16384-token prompt 0.83% faster on two MI50s at tensor width 2 (1716.6 against 1702.4 tok/s, control -0.05%, 6 rotated rounds) and its 512-token prompt 0.34% faster (1664.2 against 1658.6, control +0.04%), every round of the change above every round of the base and the control; an earlier round on main 72669f0f1 gave +0.65% and +0.24% (docs/STATUS-2026-12.md, Exact recovery of PR 988's rel-tile fold cost).

## The relative prompt tiles' spills on gfx90a and later (2026-12-22, fix/rel-tile-spills on main 6833d2f0f, issue 1329)

On the 64-lane targets after gfx908 both builds of `attention_rel_tile_group` filled 256 VGPRs and most of them spilled, where gfx906 holds them at 128 without a spill.
These targets have packed f32 instructions, which add or multiply two pairs of values at once.
The compiler paired sums of different key batches for them, so it held more than one batch's values and moved them into adjacent registers.
`sums_apart` (`kernels/port.h`), an empty barrier the compiler moves no memory access across, ends each batch of four keys.
On gfx942 the one-head build's 16-key step then has 155 fewer instructions, mostly register moves, with the same LDS and global loads (125 and 36 in the whole kernel) and more packed products (464 against 398).
The order of every sum stays, so the bits do.

Read from the compiled code (ROCm 7.2.1): VGPRs / spilled VGPRs / scratch bytes / instructions.

| target | kernel | main | change |
|---|---|---:|---:|
| gfx906 | `llmx_attention_rel_tile` | 128 / 0 / 0 / 2827 | 128 / 0 / 0 / 2827 |
| gfx906 | `llmx_attention_rel_tile_g3` | 127 / 0 / 0 / 2889 | 127 / 0 / 0 / 2889 |
| gfx908 | `llmx_attention_rel_tile` | 127 / 0 / 0 / 2831 | 127 / 0 / 0 / 2831 |
| gfx908 | `llmx_attention_rel_tile_g3` | 127 / 0 / 0 / 2889 | 127 / 0 / 0 / 2889 |
| gfx90a | `llmx_attention_rel_tile` | 256 / 2 / 12 / 2751 | 218 / 0 / 0 / 2433 |
| gfx90a | `llmx_attention_rel_tile_g3` | 256 / 1 / 8 / 2812 | 216 / 0 / 0 / 2497 |
| gfx942 | `llmx_attention_rel_tile` | 256 / 4 / 20 / 2682 | 218 / 0 / 0 / 2359 |
| gfx942 | `llmx_attention_rel_tile_g3` | 256 / 2 / 12 / 2736 | 216 / 0 / 0 / 2416 |
| gfx950 | `llmx_attention_rel_tile` | 256 / 2 / 12 / 2673 | 218 / 0 / 0 / 2359 |
| gfx950 | `llmx_attention_rel_tile_g3` | 256 / 0 / 0 / 2727 | 216 / 0 / 0 / 2416 |

A bound of 64 to 240 registers in place of two waves did not help on gfx90a, gfx942 or gfx950: from 128 up nothing changed, since the compiler doubles the number there, and 64 to 124 gave 7 to 163 spilled registers on gfx90a and gfx942.
A barrier halfway through the value loop, or after every four keys there, left the spills on gfx942 and gfx90a.
Nothing here is timed: the test pool has no card of these targets, so the gain in tokens a second is unknown.
gfx906 and gfx908 keep their code.

Read again on 3341f79bf4 (2026-12-27), the same four figures, main to change; every other kernel keeps its instructions on all 13 targets.

| target | `llmx_attention_rel_tile` | `llmx_attention_rel_tile_g3` |
|---|---|---|
| gfx90a | 256 / 2 / 12 / 2783 to 210 / 0 / 0 / 2449 | 256 / 1 / 8 / 2848 to 206 / 0 / 0 / 2518 |
| gfx942 | 256 / 4 / 20 / 2716 to 210 / 0 / 0 / 2390 | 256 / 2 / 12 / 2775 to 206 / 0 / 0 / 2452 |
| gfx950 | 256 / 2 / 12 / 2708 to 210 / 0 / 0 / 2390 | 256 / 0 / 0 / 2767 to 206 / 0 / 0 / 2452 |

## Vulkan's fused routed step against its unfused twin (2026-12-16, kplan/vulkan-step at 12529f0b7 on 441af4713)

Qwen3.6-35B-A3B Q4_K_M on one MI50 under RADV, 3 rounds rotated over main, the change and the change under `--kernels generic`, medians in tok/s, measured.
`--kernels generic` runs every routed decode step on the unfused ops, the fused step's twin (`moe_step:0`, `docs/src/backends-vulkan.md`).

| cell | main 441af4713 | default | `--kernels generic` | fused over unfused |
|---|---|---|---|---|
| pp512 | 1286.6 | 1286.7 | 1287.3 | level |
| tg128 at depth 512 | 128.78 | 129.04 | 117.87 | +9.5% |
| pp512 at depth 16384 | 746.1 | 743.0 | 741.3 | level |
| tg64 at depth 16896 | 105.89 | 105.80 | 98.06 | +7.9% |

Prompts never take the fused step, so they read the same on every arm.

## CUDA spills by target: three F32 kernels (2026-12-12, fix/cuda-three-spills on ba0aaef70)

Measured with toolkit 12.9.86, `f32.gpu` compiled alone for sm_70, 75, 80, 86, 89, 90, 100 and 120, ptxas's report per kernel as bytes of spill stores/loads.
Each spill on main was one value stored at entry and loaded once or twice near the end, outside every loop: the 64-bit state offset in `llmx_delta_step_split` (sm_120, 8/8), an output offset in `llmx_attention_rel_tile` (sm_100, 8/8), and a count in `llmx_kv_index_select_coop` (sm_70 8/8, sm_100 and sm_120 8/12, with a 48-byte frame for two register arrays read at a run-time index).
A build for sm_86 alone shows none of them.

| variant | `llmx_delta_step_split` | `llmx_kv_index_select_coop` | `llmx_attention_rel_tile` |
|---|---|---|---|
| main | sm_120 8/8 | sm_70 8/8, sm_100 8/12, sm_120 8/12 | sm_100 8/8 |
| offset again from the held `j` and `c` at the stores | sm_70 12/16, sm_90 12/16, sm_100 4/4, sm_120 4/4 | - | - |
| the block's place again from the block and thread index at the stores (taken) | 0 on all 8 | - | - |
| the same for the whole tail after the token loop | sm_70 12/8, sm_90 12/8, sm_100 4/4, sm_120 4/4 | - | - |
| one block an SM | 0 on all 8 at 255 registers, half the blocks resident | - | - |
| output pointer computed at each store, or the two per-head constants read at their use | sm_86 4/4 or sm_120 8/8 | - | - |
| array elements picked by compares | - | sm_100 4/4, sm_120 4/8, no frame on sm_86 | - |
| 2 blocks an SM | - | - | 0 on all 8, 126 to 128 registers (taken) |
| 2 or 3 blocks an SM with the compares | - | 0 on all 8, 42 to 76 registers | - |
| 4 blocks an SM with the compares | - | 0 on all 8, 42 to 64 registers | - |
| 4 blocks an SM (taken) | - | 0 on all 8, 42 to 64 registers, the arrays in a frame of 8 to 32 bytes | - |
| 5 or 6 blocks an SM | - | sm_100 8/8 to 16/24, sm_120 8/8 | - |
| 1 block an SM | - | sm_120 0 at 76 registers | 0 on all 8 at 156 to 166 registers |
| output row computed again at the final store | - | - | 0 on all 8, 126 to 128 registers |

What held: a value used at entry and again after a long loop is cheaper to compute twice than to keep, but only when it is computed from what the kernel is given (the block and thread index), since a recomputation from held intermediates keeps those alive instead and moves the spill to another target.
A block count in the launch bounds is the smallest change where ptxas has registers to spare under the bound, and its effect is not monotonic in the count, so every count is compiled on every target before it is chosen.
Not measured: the speed of the three kernels on a card, since no timed cell launched them.
On main 5bd2f49d9 a day later the spills are `llmx_delta_step_split` sm_120 8/8, `llmx_kv_index_select_coop` sm_100 4/4 and `llmx_attention_rel_tile` sm_100 8/8, and the forms taken give 0 on all 8, the select at 43 to 64 registers.
On main deb35dcc5 (2026-12-17, toolkit 12.9, default targets, fresh nvcc) `llmx_attention_rel_tile`, rewritten as `attention_rel_tile_group` in between, and `llmx_kv_index_select_coop` spill on no target, so the branch keeps only the split step's recomputation; the spills left there are `llmx_delta_step_split` sm_120, which it removes, and `llmx_kv_index_select` (not `_coop`) sm_80 and sm_120, which it does not.

## Windows prompt placement at any worker count (2026-12-17, refactor/cpu-placement-any-count on 273be7ac9)

The Windows prompt placement ran only at 6 workers, the count it was measured at, and pinned each worker to one logical processor of a core of its own.
It now runs at any count of two or more workers that the allowed physical cores cover, and every worker takes one shared mask, the first logical processor of every allowed core, so no two workers share a core while the scheduler still picks which core each runs on (docs/src/backends-cpu-placement.md).
Measured on the R9700 box (Windows, MSVC Release CPU builds of main deb35dcc5, the pinning variant 8b8d75012, a layout control 4f815aa62 and the shared mask 34e3c7274, whose placement code is the change's), `bench --model Qwen3-0.6B-Q8_0.gguf -p 512 -n 128 -r 3` over 4 rotated rounds, medians; the box has no contention monitor, so activity during the runs is unknown.

| Threads | main pp512 (tok/s) | shared mask | pinned | control | main tg128 (tok/s) | shared mask | pinned | control |
|---|---|---|---|---|---|---|---|---|
| 4 | 476.5 | 475.7 (-0.2%) | 462.0 (-3.0%) | 470.5 (-1.3%) | 70.99 | 70.53 (-0.6%) | 70.65 (-0.5%) | 69.99 (-1.4%) |
| 6 | 662.1 | 664.1 (+0.3%) | 648.2 (-2.1%) | 651.7 (-1.6%) | 72.01 | 71.23 (-1.1%) | 70.59 (-2.0%) | 71.57 (-0.6%) |
| 8 | 854.4 | 869.8 (+1.8%) | 871.5 (+2.0%) | 843.0 (-1.3%) | 72.31 | 72.09 (-0.3%) | 71.77 (-0.7%) | 70.36 (-2.7%) |

Pinning each worker to its own core lost the prompt at 4 workers, every pinned round (452.0 to 463.0) below every main round (469.3 to 481.5): the pool's barrier waits on its slowest worker, and a pinned worker cannot leave a core that other work holds.
The shared mask keeps the workers off each other's cores and lets them move, and reads level with main at 4 and 6 workers and 1.8% faster at 8; decode runs without placement and moves inside the control's band.
The default worker count of an SMT machine exceeds its physical cores, so the default is unchanged; the counts that move are the ones `--threads` asks for.

## Two steps of down loads in `llmx_hc_mix_q8c` on MI50s (2026-12-18, perf/hc-q8c-down-batch)

A launch of `llmx_hc_mix_q8c` took about 4.4 us more for each column it mixes, 26.7 us at 2 columns and 84.6 at 15 on one MI50, and the in-model launches of 2 to 10 columns took 28.6 to 61.6 us.
Removal arms at 12 columns put the column-dependent time in the down dots (no down phase: 67.6 to 49.6 us), the up dots (39.7) and the twin of the low values (49.9), and the compiled code showed why: the down loop of a column pair loaded and waited for one step at a time, 8 serial round trips a pair behind `if (ok)` branches, each of the up loop's 8 `wave_sum(., 8)` waited on 2 `ds_swizzle` reads, and the twin loaded and waited for one value an iteration.
The change keeps every value's order of operations and so the bits: a down wave issues two steps' loads of both columns before their products and drops a step past the row by select, the two reductions xor 8 and 4 of `wave_sum` run by DPP, a thread twins its at most 4 low values at once with `twin_amax_n` and `twin_code8`, and an up lane sums its 8 products level by level by DPP.
`__launch_bounds__(kThreads, 3)` holds the kernel to 84 VGPRs on gfx906, so 3 blocks a compute unit stay resident and the host's grid does not shrink.

One MI50, Qwen4-35B-A3B's shape (4 streams of 2048, low rank 256), the kernel loaded from each arm's code object at the product's flags, us a launch at p50 over 7 rounds of 40 launches with the pending inject folded and 5 rounds without it; every output of every arm has the base's bytes at every count, and the base against a second copy of itself (the edited file with the change switched off) is within 0.16 us in every cell.

| columns | base, inject | two steps, 84 VGPRs | old down loop, new twin and up, 83 | four steps, 106 | LDS-staged pair, 92 | base, no inject | two steps, no inject |
|---|---|---|---|---|---|---|---|
| 2 | 26.72 | 26.56 | 26.56 | 26.40 | 25.76 | 26.40 | 26.08 |
| 3 | 31.20 | 29.60 | 30.40 | 29.12 | 29.76 | | |
| 4 | 34.24 | 31.84 | 32.48 | 31.36 | 32.32 | 33.92 | 31.52 |
| 6 | 43.20 | 39.68 | 40.64 | 39.68 | 39.84 | | |
| 8 | 51.20 | 46.24 | 47.04 | 48.00 | 47.84 | 50.24 | 45.28 |
| 10 | 60.16 | 53.92 | 54.88 | 55.36 | 55.20 | | |
| 12 | 67.36 | 59.20 | 60.32 | 60.16 | 61.44 | 65.92 | 58.08 |
| 15 | 84.64 | 73.60 | 75.84 | 77.60 | 78.72 | 81.12 | 70.08 |

- Two steps at once are 0.6% faster at 2 columns and 5 to 13% at 3 to 15, and a column now costs about 3.6 us in place of 4.4.
  The twin and up changes alone, with the old down loop, give 73 to 86% of that at 4 to 15 columns.
- Four steps at once (106 VGPRs) win by up to 0.5 us at 2 to 4 columns and lose 1.0 to 4.0 us from 8 with the inject folded (without it they win at 8 and 12 columns, 44.80 and 56.96, and lose at 15, 71.36): they leave 2 blocks a compute unit, the grid at 8 columns falls from 128 to 96 blocks, and per-phase stamps showed the wait at the first grid barrier grow from 100 to 165 ticks at 8 columns as fewer stream blocks share the norm.
  Eight steps need 128 VGPRs and spill 18.
- A down phase that stages the column pair's codes and scales in LDS once a block, read with immediate offsets, needs 92 VGPRs at its smallest and spills under the 84 cap; at 92 it wins 0.8 us at 2 columns and loses up to 5 us at 15.
- The prediction, 40 to 45 us at 12 columns from the per-phase stamps, missed: the remaining 3.6 us a column is not yet placed.

In the model, Qwen4-35B-A3B Q8_0 at int8 over two MI50s at tensor width 2, `bench` in 3 rounds rotated over main, a layout control and this change verifies 4, 8, 12 and 15 MTP rows after 512 tokens in 10.58, 15.18, 20.25 and 23.86 ms against main's 10.76, 15.62, 20.84 and 24.76 (-1.7 to -3.6%; the control -0.6 to +2.1%), and 8 rows after 16384 tokens in 16.85 against 17.51 (-3.8%).
A one-row step, which runs the unchanged `llmx_hc_mix_q8`, and plain decode stay level (154.1 against 153.6 tok/s), and 4 more rounds after 16384 tokens give 2, 3 and 4 rows -0.3, -1.0 and -2.6%.

## The wide hyper-connection mix in three launches (2026-12-18, perf/hc-wide-three on 93a4a11c5, issue 1250)

Qwen4-35B-A3B Q8_0 at int8 and tensor width 2 on two MI50s mixes 16 to 128 generated rows (verify passes of MTP drafting at 16 or more rows) with the wide build.
Two changes, both with the base's order of sums:

- `llmx_hc_wide_injg` goes: the first blocks of `llmx_hc_wide_down` compute the columns' inject gates, so the build is three launches in place of four. Its grid height is 3 below 32 columns, 8 from 32.
- `llmx_hc_wide_down` has a build for a width of 2048 and `llmx_hc_wide_up_mix` one for a low rank of 256, beside the builds that read the shape from their arguments, so the loops over the model's shape have constant trip counts.

Measured (bench P512 G32 with the MTP drafter, draft-max 23, three rotated rounds of main, a layout control that adds an unused copy of `llmx_hc_wide_injg` and this change, medians; greedy ids equal in all 9 runs):

| verify rows | main ms | control ms | change ms | vs main | vs control |
|---|---|---|---|---|---|
| 2 | 8.720 | 8.749 | 8.824 | +1.19% | +0.86% |
| 4 | 10.384 | 10.574 | 10.425 | +0.39% | -1.41% |
| 12 | 20.835 | 20.643 | 20.756 | -0.38% | +0.55% |
| 15 | 24.372 | 24.306 | 24.236 | -0.56% | -0.29% |
| 16 | 26.918 | 26.590 | 25.138 | -6.61% | -5.46% |
| 20 | 32.857 | 32.240 | 30.750 | -6.41% | -4.62% |
| 24 | 36.928 | 36.430 | 34.829 | -5.68% | -4.39% |

pp512 2621.4 against main's 2622.3 and tg32 262.7 against 262.5; below 16 rows the changed kernels do not run and every cell is inside the control's own move.
Rejected on the way, measured on b3c314c04: moving the wide build's start from 16 rows to 8 lost 1.9 to 2.4% at eight chat requests served with MTP, and holding the shape constant inside the resident `llmx_hc_mix_q8c` lost 12 to 23% despite fewer SGPR spills.
Open: the mix still grows about 0.34 ms a row from 4 to 12 rows in `llmx_hc_mix_q8c`, the larger share of issue 1250.


## The activation twin's rounding in the int16 module's selects (2026-12-19, refactor/twin-code on main f2a961323, issue 1356 step 2, null result at one site)

`twin_code` in `kernels/quant.h` is the one rounding of the twin's rule, and `twin_value` and every other producer round through it.
`twin_code8` in `int16.gpu`, which gives the code and scale by select, keeps main's text: written through `twin_code` it changes the code of `llmx_hc_mix_q8c` and `llmx_hc_wide_prep` on gfx90a, gfx942 and gfx950 (the fcmp comes first in the IR and main's ldexp arguments carry range attributes the call loses), a different schedule on targets we cannot time.
Variants of it, compiled for the int16 module of those three targets and compared per kernel against main: V1 and V2 (job 20261219-054409-STRUCT13-7222) without the zero initialisers and with main's local constants, V3 to V6 (20261219-060053-STRUCT14-20230) sign first, a float return with the caller casting, a struct return and the first two together, and V8 (20261219-062521-STRUCT15-16646) `twin_code8` through `twin_code` alone: each left a changed kernel on at least one of the three targets (V8 changes `llmx_hc_mix_q8c` on gfx90a, gfx942 and gfx950 and `llmx_hc_wide_prep` on gfx942 and gfx950).
V7, `twin_code8` with main's text and the other sites through `twin_code`, leaves all 27 bundles (f32 and int16 on 13 ROCm targets, int16dot on gfx906) unchanged against main, with no compile failure (same job as V8).
So that one site stays written out, and the twin's rounding is written once for every other site.

On 2026-12-23 (refactor/twin-round on b70e355d0) the shift and the rounding became two smaller owners, `twin_shift` and `twin_round`, which `twin_code` and the step kernels' `twin_pack4_i8` call, and Q4_K's and Q5_K's lane, raw and pair decodes take their codes and scales from `k45_codes` and `k45_scales` (issue 1356 steps 2 and 4).
No ROCm code object changed by a byte: f32 and int16 on 13 targets, int16dot on gfx906 and the wave64 build on gfx1200 and gfx1201 (job 20261223-062355-STRUCT32-23382).
nvcc does not repeat its own int16 code: compiles of one source differ in 389 of 759 functions at sm_70 and sm_75 and in 6 to 14 of 772 at sm_80 to sm_90, so a function counts as unchanged where one of the change's compiles gives a PTX text that a compile of the base gives too.
By that rule no f32 or int16 function is left on 8 CUDA targets over 2 to 16 compiles an arm (jobs 20261223-062355-STRUCT32-31954 on b70e355d0 and 20261223-044947-STRUCT31-2230 on f18585c74, whose bases share all but 8 to 15 function texts); on b70e355d0 alone `llmx_q4_1_routed_tile16` at sm_90 is left after 8, with 2984 instructions against the base's 2992 to 3016, 80 registers in both and no spill.
The change moves how often nvcc gives which text: at sm_80 to sm_90 a compile of it gives 2.9 to 4.1 functions a text no other base compile gave, one of the base 1.9 to 2.5, all in the tile and stream kernels of a prompt.
Compiled alone, the texts of the 8 kernels that met the base in under half of their compiles take the base's registers and no spill, and at most the base's instructions but for one of three compiles of `llmx_q4_1_tile16` at sm_75, 2720 against 2712.
Both comparisons also compiled the change with a planted other rounding and high-bit shift, and found it.
One decode of both that also reads the scale and min (forms K4 and K5) is not used: it adds 14 instructions to `llmx_hc_mix_q4_k` and `llmx_hc_mix8_q4_k` on gfx942, and nothing on gfx906 and gfx1100.

## The F16 class's Q8_0 prompt tile as byte planes on one RTX 3090 (2026-12-20, perf/cuda-tile16-mma 346d8fd80 on main c47130758)

Qwen3-8B Q8_0 on one RTX 3090 (sm_86, 270 W limit), `llmx bench --device cuda:0 --kv-tokens 4096`, pp512 over 3 runs and pp2048 over 2, two rounds in rotated order with every arm built the same way for sm_86; each figure is the mean of the two rounds, which agree within 0.6%.
The tile times are one `--profile` run at pp512.
The removal, HMMA and bias arms carry a timing-only patch on the change and are not bit exact.

| Arm | dtype | pp512 tok/s | pp2048 tok/s | tile at pp512 |
|---|---|---|---|---|
| main, `llmx_q8_0_tile16_tall` | f16 | 787.5 | 745.5 | 607.6 ms |
| change, `llmx_q8_0_tile16_mma_tall` | f16 | 2011.5 | 1780.2 | 221.9 ms |
| change under `--kernels generic` | f16 | 787.4 | 744.7 | 607.8 ms |
| change with an unused kernel ahead of the tiles (layout control) | f16 | 2012.9 | 1778.4 | 223.1 ms |
| byte planes on f16 HMMA m16n8k16 instead | f16 | 1853.7 | 1643.4 | 244.4 ms |
| byte planes with both IMMAs removed | f16 | 2087.3 | 1855.4 | 211.3 ms |
| main, `llmx_q8_0_tile8_tall` | int8 | 2502.6 | 2152.2 | 167.9 ms |
| change | int8 | 2497.2 | 2149.6 | 167.5 ms |
| int8 sums converted by `kSumBias` in place of I2F | int8 | 2468.6 | 2129.2 | 170.2 ms |
| int8 with the IMMA removed | int8 | 2589.7 | 2219.7 | 165.9 ms |
| int8 with the per-32 fold cut to one FADD | int8 | 2870.4 | 2407.6 | 146.6 ms |

The byte-plane tile takes the F16 class's pp512 from 787.5 to 2011.5 tok/s (2.55 times) and pp2048 from 745.5 to 1780.2 (2.39 times), with the twin's bits on the card and greedy ids equal to main's at 512 and 2048 tokens; the layout control moves it by under 0.1%, and decode is unchanged within that control.
It is not bound by the tensor cores: removing both IMMAs saves 4.8% of the tile, and the same staging on f16 HMMA is 10% slower than on IMMA.
The int8 tile's removal arms put its IMMA at about 1% of the tile and its fold at 12%, and converting by bias in place of I2F is 1.6% slower, so its remaining time is the staging, shared-memory traffic and barriers, which no arm here removed.

On sm_120 the 64-output build first stopped at 78 registers with 32 bytes of stack, spilling the planes' bias starts across the 8-row loop; holding it to two blocks an SM (`LLMX_TILE8_BOUNDS(2)`) gives 122 registers and no spill, while starting the sums from zero and adding the bias after (74 registers, 63 more IADD3) and rematerializing the starts by inline assembly (no change) were not taken.

## The F16 class's Q4_K and Q6_K prompt tiles as byte planes on one RTX 3090 (2026-12-20, perf/cuda-tile16-mma-k 8a489d21f on main 811c57f03)

Qwen3-8B Q4_K_M on one RTX 3090 (sm_86, 300 W limit, another machine than the Q8_0 record above, so its figures do not compare with those), `llmx bench --device cuda:0`, pp512 over 3 runs and pp2048 over 2, two rounds in rotated order with every arm built the same way for sm_86;89;120; each figure is the mean of the two rounds, which agree within 0.3%.
The tile times are the sum of the Q4_K and Q6_K prompt tiles in one `--profile` run at pp512.
The removal arms carry a timing-only patch on the change and are not bit exact.

| Arm | dtype | pp512 tok/s | pp2048 tok/s | tiles at pp512 |
|---|---|---|---|---|
| main, `llmx_q4_k_tile16` and `llmx_q6_k_tile16` | f16 | 582.6 | 555.6 | 836.6 ms |
| change, `llmx_q4_k_tile16_mma` and `llmx_q6_k_tile16_mma` | f16 | 1554.6 | 1413.2 | 273.7 ms |
| change under `--kernels generic` | f16 | 582.4 | 555.7 | 839.1 ms |
| change with both IMMAs of each step replaced by integer adds | f16 | 2058.9 | 1845.0 | 213.6 ms |
| change staging and loading the weights at the first step alone | f16 | 2605.4 | 2223.1 | 147.1 ms |
| change loading every step's weights from the first step's addresses | f16 | 1993.9 | 1734.4 | 230.0 ms |
| main, the 8-bit K tiles | int8 | 2747.1 | 2292.7 | 142.5 ms |
| vLLM 0.35.0, AWQ Qwen3-8B, time to first token | int4 | 3630.1 | 3680.6 | |
| vLLM 0.35.0, BF16 Qwen3-8B, time to first token | bf16 | 3480.4 | 3771.7 | |

The byte-plane tiles take the F16 class's Q4_K_M pp512 from 582.6 to 1554.6 tok/s (2.67 times) and pp2048 from 555.6 to 1413.2 (2.54 times); pp16384, one run, goes from 391.9 to 689.2 (1.76 times), where attention takes a larger share.
On the card both plan rows give their twin's bits at three shapes each and every twin product of Q4_K and Q6_K stays within its bound, and greedy ids equal main's at 512 and 2048 tokens; decode, which runs neither kernel, is 89.6 against main's 90.3 tok/s, inside the 1.4 to 1.7 tok/s spread of either arm's runs.
On the same card and binaries the Q8_0 byte-plane tile goes from 603.8 to 1590.9 at pp512 and from 579.3 to 1438.4 at pp2048.
Unlike the Q8_0 tile, the K tiles are partly bound by their IMMAs: replacing them by integer adds saves 22% of the tiles' time, most of it on Q6_K, whose m16n8k16 form issues twice as many.
Staging is the larger cost: loading and staging only the first step's weights saves 46% of the tiles, and reading every step from the first step's addresses, which keeps the stores and drops the misses, saves 16%, so the conversion and shared-memory stores take about 30% and the weight misses about 16%.
The change stays 0.57 times the int8 tiles and 0.43 times vLLM's AWQ prompt rate at pp512, 0.38 times at pp2048.

The SASS of the int16 module against the base on all 8 default targets differs in the two new kernels alone, apart from one or two unrelated routed 16-bit tiles on sm_70 to sm_90 of the class two builds of main also differ in; the f32 module is the same on every target.
From sm_80 to sm_120 `llmx_q4_k_tile16_mma` has 1312 to 1680 instructions with 32 IMMA.16832 S8.S8 and S8.U8, and `llmx_q6_k_tile16_mma` 1704 to 2104 with 64 IMMA.16816 of both forms, each with no I2F, no local loads or stores and no spill.

## Low-row integer indexer scores on MI50s (2026-12-20, perf/ds4-decode-indexer-int on f2a961323)

DeepSeek-V4.1-Flash's decode scores every cached position of 8 indexer layers against 32 heads of 128 values with FP4 power keys, and at 17k positions `llmx_indexer_scores` took about 207 us a call on one MI50 while the card was far from full.
`llmx_indexer_scores_int_row` (`index_scores:2`) quantizes the row's query once, holds a head a lane in registers, decodes each key once into LDS for 8 positions a team and scores it with `dot4_i8`, summing heads in the same order, so its bits equal the generic kernel's.
On one MI50 at the real shape a 1-row call over 16965 positions takes 73.4 against 207.4 us (2.8x), and 4 rows over 17325 positions 239.56 against 764.45 us (3.19x); the gfx906 code has 92 VGPRs and no spill or scratch.

In the model, DeepSeek-V4.1-Flash-1214 MXFP4 on nine MI50s with the experts on the host, 256 greedy tokens after a 16965-token prompt over 2 rounds, decode is 20.56 tok/s at the median against main's 20.27 (+1.5%) and 20.10 for the same tree with the kernel switched off (+2.3%), close to the 2.2% the kernel timing predicts; ids are equal in all 12 runs.
An earlier cell with the host's experts sharing all 16 threads with other jobs showed -25%, and on threads no other job used it does not reappear: a decode cell whose experts run on the host is only read on threads held for it.

## The time of a NaN unit in the integer index kernels (2026-12-29, fix/nan-index-query on 2441332e27)

The two integer index kernels give a query or key block that holds an infinity or a NaN a NaN unit (issue 3950), and the unit is one `fma` of the power of two that the exponent spells, without a test.
MEASURED on one MI50 under ROCm (gfx906, `llmx-backend-rocm-test` with a timing mode that did not land, base the branch's test commit, which has the old kernels), us a call, base -> change, at DeepSeek-V4.1's shape: 32 heads of 128 values, FP4 power keys, 17325 positions, pooled width 89, medians over 4 runs an arm of 9 rounds of 200 calls, the arms in turn and back, the bits equal in every cell.

| call | kernel | every position | 32 candidate blocks |
|---|---|---|---|
| 1 row | `llmx_indexer_scores_int_row` | 64.88 -> 55.42 (-14.6%) | 40.61 -> 34.08 (-16.1%) |
| 4 rows, a view each | `llmx_indexer_scores_int_row` | 230.18 -> 189.78 (-17.6%) | 120.09 -> 93.01 (-22.6%) |
| 32 rows, a view each | `llmx_indexer_scores_int_row` | 1735.99 -> 1443.30 (-16.9%) | 868.50 -> 649.46 (-25.2%) |
| 32 rows of 8 views | `llmx_indexer_scores_int` | 2883.55 -> 2794.16 (-3.1%) | 2904.94 -> 2812.56 (-3.2%) |
| 32 rows of one view | `llmx_indexer_scores_int` | 577.26 -> 389.71 (-32.5%) | 594.79 -> 412.43 (-30.7%) |
| 64 rows of one view | `llmx_indexer_scores_int` | 883.25 -> 606.62 (-31.3%) | 906.26 -> 646.44 (-28.7%) |
| 128 rows of one view | `llmx_indexer_scores_int` | 1489.59 -> 1133.58 (-23.9%) | 1530.06 -> 1209.97 (-20.9%) |

The base's own medians, with its dot loop at three places of a 64-byte line, spread by 0.06 to 0.87% a cell.

The row build: READ in its gfx906 listing, the units take no `ldexp`, compare or select any more, and a query block's 32 values are read once, for the maximum and for the codes, and the kernel has 15 global loads where 44 stood; which of these gives the gain was not measured apart.

The tile: a first form took the query's largest magnitude with an integer maximum that masked each value, and was 0.5 to 1.7% over the base in all eight cells.
MEASURED with each half of that form alone, the masked maximum costs 0.3 to 1.5% and the key unit -0.1 to +0.4%, so the masks were the loss, one a value in a loop that runs once a head.
`largest_magnitude` (`quant.h`) takes the signed and the unsigned maximum of the words and masks once at the end, and a row outside the view reads the view's first row, so no value has a branch.
READ in the listings, the loop over heads has 410 instructions where the base has 483, and 2 branches where it has 22; its dot loop is 214 instructions in both.
The tile keeps 11 VGPRs on the stack where the base keeps 9, none of them in the dot loop.
Eight views in one tile gain only 3%.

A first form of the row build tested each key block's scale byte for 255 in the loop over positions and was 2.5% slower in its worst cell; it was replaced.
Rows a view each take the row build whatever their count, and the tile takes 4 rows a view or more where their work fills the card.
The tile passes over its positions once a view (READ), and 32 rows of 8 views take it 1.9 times as long as the row build takes for 32 rows of 32 views, on the base 1.7 times.

The row build looked up where a key block's codes start in three tables of four entries.
READ in the listings, instructions of its loop over 8 positions: on the base CUDA kept the tables on the thread's stack (48 bytes, three stores and three loads a step, on every target but sm_75) and gfx906 read them from memory (4 global loads); with the units alone changed, nvcc made them compares and conditional moves on sm_70 to sm_90, up to 21 instructions a step more than the base.
The place is arithmetic now, and the loop is shorter than the base's on every target compiled:

| target | whole kernel, base -> change | loop, base -> change |
|---|---|---|
| sm_70 | 852 -> 868 | 324 -> 264 |
| sm_75 | 914 -> 806 | 378 -> 262 |
| sm_80 | 859 -> 799 | 328 -> 261 |
| sm_86, sm_89 | 849 -> 799 | 347 -> 261 |
| sm_90 | 927 -> 811 | 353 -> 271 |
| sm_100 | 812 -> 748 | 308 -> 257 |
| sm_120 | 822 -> 774 | 309 -> 249 |
| gfx906 | 748 -> 700 | 271 -> 252 |

A small constant table indexed by a lane is not free in a hot loop: where the entries have a formula, write the formula.
The row build holds 74 to 80 registers a thread on CUDA where the base holds 64 to 74 (READ), which can let fewer groups run at once; only a time on a card can tell.
No NVIDIA card has run the change's check or this timing.

## R9700 prompt attention: the halves tile on 32-lane waves (2026-12-20, perf/r9700-attn-long)

On one R9700 (gfx1201) under ROCm, a 16080-token Qwen3-8B Q8_0 prompt read at 820 tok/s against Vulkan's 1863 on the same card, and the in-model profile of its first 5683 tokens gave `llmx_attention_tile` 2000 ms, 51% of the timed device time, against 1812 ms for the Q8_0 matrix tile.
The tile that stages halves (`llmx_attention_tile_h`) was built for wave64 alone, so a 32-lane device took the f32 staging, one row a lane group, at about 5 T FLOP/s at depth; its loop was LDS bound, one `ds_load_b128` to four FMAs (gfx1201, 104 VGPRs, read).

**Kernel** (one R9700 under Windows, card 0300 as HIP device 2, the experiment's `attnx` bench at Qwen3-8B's shape, 32 heads over 8, f16 cache, two runs of three rounds, warm us a call; every arm the product's bits in every cell).
The arms are the product (f32 staging, 256 threads, one row a lane group), `h1` (halves, 256 threads), `t2` (halves, 128 threads, two rows a lane group), the chosen `q4` (halves, 64 threads, four rows a lane group) and `q4f` (`q4` with f32 staging).

| rows / history | product | h1 | t2 | q4 | q4f |
|---|---|---|---|---|---|
| 512 / 0 | 410 to 411 | 250 | 156 to 157 | 170 to 174 | 263 |
| 512 / 1536 | 2562 to 2609 | 1458 | 1110 to 1134 | 1149 to 1163 | 1846 |
| 502 / 7530 | 10980 to 11088 | 6636 | 5143 to 5160 | 5111 to 5126 | 8013 |
| 502 / 15578 | 22430 to 22645 | 13608 | 10601 to 10679 | 10392 to 10452 | 16694 |

Halves staging alone gives about 1.65x and several rows a lane group about 1.31x more, 2.16x together at 15578 tokens; four rows at 64 threads are within 2% of two at 128, and arms of 64 rows a tile (4 to 5% faster at depth) were left out because the host's attention and sparse paths count 32-row tiles.
`q4` keeps the 32-row tile and the host's tile count, so it is the 256-thread tile at 64 threads (`gpu_shape::attention_tile_threads`): 8 lane groups of four rows 8 apart, each thread staging four chunks.

**Compiled code** (ROCm 7.2.1 on Linux, f32 module, every default target, read): on gfx1201 and gfx1151 `llmx_attention_tile_h` takes 256 VGPRs, no spill and no scratch, with 512 `v_fma_mix_f32` in its tile loop; on gfx1030 and gfx1100 one VGPR spills, stored once before the tile loop and loaded once after it.
On gfx906, gfx908, gfx90a, gfx942 and gfx950 the wave64 tile keeps the base's instruction count and every opcode count but one uniform branch, which tests a scalar compare in place of a mask (`s_cmp_lt_i32` and `s_cbranch_scc0` for `s_and_b64` and `s_cbranch_vccnz`); gfx906 takes 80 VGPRs against 81, and no other kernel of the module changes beyond its code addresses.

**Model.** Qwen3-8B Q8_0 and Qwen3-0.6B Q8_0 at f16 on one R9700 under Windows (card 0300 as `rocm:2`), `generate --temp 0 -n 64 --ignore-eos --kv-tokens 20480` on 1963- and 16080-token prompts, three rotated rounds, prompt tok/s (each round) and decode tok/s at the median: base perf/r9700-q8-down-tile a52c2d86a; this change; and a layout control, this change with the wave32 build of the halves tile switched off, so the device takes the base's tile from this change's code.
All three were built the same way on the box from source archives; each run's monitor saw other processes take at most 0.1% of the machine's CPU, and the driver gives no GPU counters, so the box's other card is not covered.

| cell | base | change | layout control |
|---|---|---|---|
| Qwen3-8B Q8_0, 1963 tokens | 2147.8 (2178.8, 2145.2, 2147.8) / 66.05 | 2478.6 (2514.9, 2474.6, 2478.6) / 66.04 | 2144.6 (2173.1, 2144.6, 2140.4) / 66.03 |
| Qwen3-8B Q8_0, 16080 tokens | 820.5 (828.5, 820.1, 820.5) / 52.96 | 1340.8 (1340.8, 1344.7, 1329.8) / 53.03 | 821.2 (821.2, 821.1, 822.8) / 53.03 |
| Qwen3-0.6B Q8_0, 1963 tokens | 13112.2 (12811.8, 13134.9, 13112.2) / 417.32 | 18449.5 (18449.5, 17993.0, 18815.4) / 416.55 | 13009.1 (13111.8, 13009.1, 12978.9) / 416.33 |

Prompts read 15.4% faster at 1963 tokens and 63.4% faster at 16080 on Qwen3-8B and 40.7% faster on Qwen3-0.6B, each round of the change above every round of the base and the control; the control is within 0.8% of the base, and decode is level.
The 64 greedy tokens of each cell are equal in all three builds.
In the change's profile of the same 16080-token pass `attention_tile:1` launches `llmx_attention_tile_h` 4608 times, and over the first 5683 tokens it takes 921 ms against the base's 2000 for `llmx_attention_tile`, with the Q8_0 matrix tile at 1878 ms (65% of the timed time); Vulkan still reads that prompt faster (1863 tok/s in `bench --p 16080` with main 020d2ccf2 on the same card).
Every wave32 HIP target but gfx1201 takes the same tile unmeasured (gfx1030 to gfx1032, gfx1100 to gfx1103, gfx1150 to gfx1153 and gfx1200 in the default lists); its code was read on gfx1030, gfx1100, gfx1151 and gfx1201, and a gfx11 card's measurement is issue 1933.

## R9700 prompt attention: 64 rows a block (2026-12-21, perf/r9700-attention-tile-h)

The halves tile of the section above keeps 32 rows a block on a 32-lane wave because the host counted 32-row tiles; the host now asks the tile's rule before it counts (`attention_tile_shape`), so wave32 HIP's `llmx_attention_tile_h` takes 64 rows a block of 128 threads (`gpu_shape::attention_tile_queries`, `attention_tile_threads`): 16 lane groups of four rows 16 apart, each thread staging two chunks a tile, with the 32-row tile's bits.
At 16k tokens attention is most of the R9700's ROCm prompt gap to Vulkan: in main 86fa2a738's profile of the 2048-row pass at depth 14336 `llmx_attention_tile_h` takes 1570 ms (77% of the pass) against Vulkan's attention at 1019 ms.

**Kernel** (one R9700 under Windows, card 0300 as HIP device 2, the experiment's `attnx` bench at Qwen3-8B's shape, 32 heads over 8, f16 cache, one run of three rounds, warm us a call at the median; both arms give the product's bits in every cell).

| rows / history | main (32 rows, 64 threads) | 64 rows, 128 threads |
|---|---|---|
| 512 / 0 | 189.8 | 183.1 (-3.5%) |
| 2048 / 0 | 2471.0 | 2430.7 (-1.6%) |
| 512 / 7530 | 5042.6 | 4753.6 (-5.7%) |
| 2048 / 14336 | 36875.6 | 34829.5 (-5.5%) |

**Compiled code** (ROCm 7.2.1 on Linux, every default target, read): against main only `llmx_attention_tile_h` changes, and only in the wave32 targets' f32 modules: on gfx1201 and gfx1200 it goes from 256 VGPRs and 4372 instructions to 239 and 3457, on gfx1151 and gfx1150 from 256 to 239 and 247, and on gfx1030, gfx1100, gfx1101 and gfx1102 from 256 VGPRs with one spilled VGPR (8 bytes of scratch) to 247 or 248 with no spill or scratch. Every other kernel of every module and target, the wave64 tiles included, keeps main's code.

**Model.** Qwen3-8B Q8_0 and Qwen3.6-35B-A3B Q4_K_M at f16 on one R9700 under Windows (card 0300 as `rocm:2`), `generate --temp 0 -n 128 --ignore-eos --verbose`, three rotated rounds, prompt tok/s at the median (each round) and decode tok/s at the median: main 86fa2a738, this change, and a layout control, this change with main's tile shape, so the device takes main's tile from this change's code.
All three were built the same way on the box from source archives, and each run's monitor recorded the machine's other processes; the driver gives no GPU counters, and the first round's cells ran beside another stream's timing runs on the box's other card.

| cell | main | change | layout control |
|---|---|---|---|
| Qwen3-8B Q8_0, 1963 tokens | 3227.3 (3285.3, 3209.9, 3227.3) / 65.92 | 3240.5 (3301.1, 3236.9, 3240.5) / 65.90 | 3225.8 (3273.3, 3212.4, 3225.8) / 65.93 |
| Qwen3-8B Q8_0, 16080 tokens | 1543.3 (1567.6, 1536.2, 1543.3) / 52.84 | 1596.4 (1606.6, 1596.4, 1589.1) / 52.95 | 1547.7 (1547.7, 1539.3, 1548.7) / 52.93 |
| A3B Q4_K_M, 16323 tokens | 1801.7 (1802.9, 1801.7, 1800.5) / 129.75 | 1798.4 (1805.7, 1798.3, 1798.4) / 130.14 | 1799.4 (1802.9, 1799.4, 1798.7) / 130.08 |

At 16080 tokens Qwen3-8B reads 3.4% faster, each round of the change above every round of main and the control, and the control is within 0.3% of main; at 1963 tokens the change is 0.4% above main, inside the rounds' spread, and the A3B model, whose 256-wide heads keep `llmx_attention_tile256`, and decode are level.
The 128 greedy tokens of each cell are equal in all 27 runs.
An earlier run of the same shape (experiment dd49bbab0 on the same main) gave 1595.5 against 1543.0 at 16080 tokens, with its control at 1541.6.

## R9700 prompt attention in 64-lane waves (2026-12-21, perf/r9700-attention-tile-wave64)

The 64-row halves tile of the section above is VALU issue bound on gfx1201: its tile loop takes about 3000 instructions for 16 keys, 2048 of them `v_fma_mix_f32`, at about 14.6 T FLOP/s at depth, and Vulkan's tile on the same card, which the AMD driver compiles for 64-lane waves, reaches 18.2 at 512 rows after 16384.
gfx12 now builds the same source in 64-lane waves (`-mwavefrontsize64`, `kernels/wave64.gpu`) with the 32-lane shape the host launches, 64 rows a block of 128 threads, so its threads, rows and bits are those of the 32-lane build.

**Kernel** (one R9700 under Windows, card 0300 as HIP device 2, the experiment's `attnx` bench on main 86fa2a738 with the arms beside its kernels, at Qwen3-8B's shape, 32 heads over 8, f16 cache, two runs of three rounds, warm us a call at the median; every arm gives the product's bits in every cell).
The arms are PR 1981's tile (`r64`, 64 rows, 128 threads, 32-lane waves), its build in 64-lane waves (`w64`, this change), and in 64-lane waves `w64p`, the keys of the QK products in pairs t ^ lane and (t + 4) ^ lane with constant indices, `w64pw`, `w64p` with the weights in registers broadcast by DPP8 in place of shared memory, and `w64f14`, the values staged as floats; the second run's figures.

| rows / history | r64 | w64 | w64p | w64pw | w64f14 |
|---|---|---|---|---|---|
| 512 / 0 | 189.5 | 156.4 (-17.5%) | 148.1 (-21.8%) | 162.6 (-14.2%) | 173.1 (-8.7%) |
| 2048 / 0 | 2433.0 | 2125.7 (-12.6%) | 2060.2 (-15.3%) | 2067.1 (-15.0%) | 2274.2 (-6.5%) |
| 512 / 7530 | 4775.1 | 4386.8 (-8.1%) | 4240.8 (-11.2%) | 4113.1 (-13.9%) | 4782.7 (+0.2%) |
| 2048 / 14336 | 34789.7 | 31347.4 (-9.9%) | 30361.6 (-12.7%) | 30310.9 (-12.9%) | 33630.5 (-3.3%) |

The 64-lane build alone takes 8 to 18% off; the pairs take a further 3.1% at 2048 rows after 14336 (R9700 prompt attention's key pairs, below), and the float values, which help on 32-lane waves, lose 7 to 11% against `w64`.

**Null results on 32-lane waves** (the same bench, both runs, us at 2048 / 14336 and 512 / 7530 against `r64`): the key pairs -0.8% and -2.3 to -3.3%; the weights in registers by DPP8 +2.2% and -0.4 to +0.9%, alone +2.7% and +0.5 to +1.5%, with the pairs and the xor-4 sum by DPP +3.4% and +0.5 to +1.0%; the kv heads outermost -0.1 to +0.3% and -0.3 to -1.4%, +2.6% with the pairs and register weights; two keys at once through a runtime index, which the compiler builds with `v_movreld_b32`, +0.7% and level; the values staged as floats -1.4% and -2.5%.
None reaches the 64-lane build's 9.9%, and on 32-lane waves the pairs, the best of them, give under 1% at depth.

**Compiled code** (ROCm 7.2.1 on Linux, every default target, read): against PR 1981's head only `llmx_attention_tile_h` moves, on gfx1200 and gfx1201 alone, from the f32 module to the 64-lane module: 3457 instructions at 239 VGPRs in 32-lane waves to 3270 at 247 VGPRs in 64-lane waves, with the same 576 `v_fma_mix_f32`, 366 `s_delay_alu` against 491 and the same 14336 bytes of shared memory, and no scratch or spill.
Every other kernel of every module and target keeps the base's code.

**Model.** Qwen3-8B Q8_0 and Qwen3.6-35B-A3B Q4_K_M at f16 on one R9700 under Windows (card 0300 as `rocm:2`), `generate --temp 0 -n 128 --ignore-eos --verbose`, three rotated rounds, prompt tok/s at the median (each round) and decode tok/s at the median: main 86fa2a738, the base (PR 1981, 718160c5b), this change, and a layout control, this change with the tile back in the f32 module on gfx12, so the device takes the base's 32-lane build from this change's code.
All four were built the same way on the box from source archives; in the first two rounds another stream's run on the box's other card took up to 23% of the machine's CPU in 8 of 24 runs, the third round's monitor saw at most 0.1%, and the driver gives no GPU counters.

| cell | main | base | change | layout control |
|---|---|---|---|---|
| Qwen3-8B Q8_0, 1963 tokens | 3235.4 (3284.9, 3234.8, 3235.4) / 65.79 | 3245.6 (3321.5, 3234.6, 3245.6) / 65.75 | 3265.0 (3336.4, 3265.0, 3248.1) / 65.55 | 3253.6 (3300.8, 3253.6, 3236.9) / 65.81 |
| Qwen3-8B Q8_0, 16080 tokens | 1536.5 (1565.4, 1535.1, 1536.5) / 52.84 | 1596.5 (1605.3, 1596.5, 1586.7) / 52.87 | 1669.5 (1669.8, 1660.1, 1669.5) / 52.88 | 1591.5 (1593.1, 1585.5, 1591.5) / 52.87 |
| A3B Q4_K_M, 16323 tokens | 1802.2 (1802.2, 1802.3, 1802.0) / 129.96 | 1799.7 (1800.8, 1794.1, 1799.7) / 129.66 | 1800.4 (1803.0, 1800.4, 1799.3) / 129.77 | 1801.0 (1801.9, 1801.0, 1800.3) / 129.87 |

At 16080 tokens Qwen3-8B reads 4.6% faster than the base, 4.9% faster than the control and 8.7% faster than main, each round of the change above every round of the base and the control, and the control is 0.3% below the base; the third round alone, with no other process, gives 1669.5 against 1586.7 and 1591.5.
At 1963 tokens the change is 0.6% above the base, inside the rounds' spread, and the A3B model, whose 256-wide heads keep `llmx_attention_tile256`, and decode are level.
The 128 greedy tokens of each cell are equal in all 36 runs; `attention_tile:1` launches `llmx_attention_tile_h` in every arm, which the change's gfx1201 build holds in the 64-lane module alone (`rocm-isa`), and backend-rocm's tiles and the whole test pass on card 0700.

## R9700 prompt attention's key pairs in 64-lane waves (2026-12-21, perf/r9700-attention-tile-pairs)

The 64-lane build of `llmx_attention_tile_h` (section above) now takes its dots' keys in pairs (`PAIRS`, in `kernels/wave64.gpu` alone): a lane sums the dots of keys t ^ lane and (t + 4) ^ lane together and takes each pair's xor-4 step at once, then the xor-2 and xor-1 steps, the butterfly's sums in its order, so every output keeps its bits.
The kernel arm is `w64p` of the section above: 30361.6 us against `w64`'s 31347.4 at 2048 rows after 14336 (-3.1%), 4240.8 against 4386.8 at 512 after 7530 (-3.3%), 2060.2 against 2125.7 at 2048 after 0 (-3.1%) and 148.1 against 156.4 at 512 after 0 (-5.3%).

**Compiled code** (ROCm 7.2.1 on Linux, every default target, read): against the 64-lane build only `llmx_attention_tile_h` in `wave64.hipfb` on gfx1200 and gfx1201 changes, 3270 instructions at 247 VGPRs to 3265 at 239, with the same 576 `v_fma_mix_f32`, the same cross-lane moves, the 64-lane build's 4 `v_movreld_b32` and no new one, and no scratch or spill; the difference is the key addressing (25 `v_add_nc_u32` against 32, 7 `v_xad_u32` against 0, 4 `v_xor_b32` against 11).
Every other kernel of every module and target keeps the base's code; `rocm-isa` and `rocm-isa-loops` pass, and `tests/data/rocm_rows.tsv` takes the tile's gfx1201 size.

**Model.** The same cells, card and command as the section above: main 86fa2a738, the 64-lane build (PR 2049, 96a4feed6), this change, and a layout control, this change with `PAIRS` false in `wave64.gpu`, so the device runs the 64-lane build's tile from this change's code; three rotated rounds, prompt tok/s at the median (each round) / decode tok/s at the median.
All four were built the same way on the box from source archives; another stream's tests on the box's other card took over 10% of the machine's CPU at their peak in 11 of 36 runs, up to 66%, in every arm, and at 16080 tokens at most 7.9% in round 1, 23.5% in round 2 (this change and the 64-lane build) and 16.5% in round 3; the driver gives no GPU counters.

| cell | main | 64-lane build | change | layout control |
|---|---|---|---|---|
| Qwen3-8B Q8_0, 1963 tokens | 3242.7 (3246.0, 3242.7, 3225.0) / 64.96 | 3278.0 (3340.1, 3258.7, 3278.0) / 65.12 | 3293.9 (3352.0, 3293.0, 3293.9) / 65.19 | 3271.8 (3324.6, 3269.8, 3271.8) / 65.66 |
| Qwen3-8B Q8_0, 16080 tokens | 1538.2 (1564.9, 1537.6, 1538.2) / 52.80 | 1670.4 (1679.3, 1670.4, 1656.4) / 52.76 | 1713.9 (1713.9, 1706.7, 1715.0) / 52.91 | 1662.0 (1662.0, 1659.4, 1663.8) / 52.72 |
| A3B Q4_K_M, 16323 tokens | 1799.3 (1778.5, 1801.4, 1799.3) / 129.58 | 1800.4 (1803.3, 1797.2, 1800.4) / 129.82 | 1801.1 (1803.0, 1801.1, 1797.5) / 129.67 | 1801.8 (1801.8, 1802.3, 1800.3) / 130.28 |

At 16080 tokens Qwen3-8B reads 2.6% faster than the 64-lane build, 3.1% faster than the control and 11.4% faster than main, each round of the change above every round of the 64-lane build and the control, and the control is 0.5% below the 64-lane build; round 1, the quietest, gives 1713.9 against 1679.3 and 1662.0.
At 1963 tokens the change is 0.5% above the 64-lane build, inside the rounds' spread, and the A3B model, whose 256-wide heads keep `llmx_attention_tile256`, and decode are level.
The 128 greedy tokens of each cell are equal in all 36 runs, and backend-rocm's tiles and the whole test pass on card 0700 with the change's build.

## R9700 prompt attention of 256-wide heads (2026-12-29, perf/r9700-attention-tile256, issue 3755)

On gfx12 a prompt over an f16 cache with 256-wide heads took `llmx_attention_tile256`, the f32 staging in 32-lane waves; it now takes `llmx_attention_tile256_h` from the 64-lane module, and calls of up to 32 rows its build `llmx_attention_tile256_h_mid`.
The sums and their order are the same, so the bits are too.

**Kernel** (`llmx-attn256-bench` of the study branch, one R9700, ROCm on Windows, f16 K and V, 24 query heads over 4, two runs, us a call at the median; no arm's output differs from today's kernel):

| rows after history | `llmx_attention_tile256` | 32 rows a block of 256 threads, a row a lane group | 32 rows of 128 threads, key pairs | 64 rows of 256 threads, key pairs |
|---|---|---|---|---|
| 512 after 7530 | 16770 / 16419 | 9276 / 8985 | 6831 / 6405 | 6757 / 6545 |
| 2048 after 14336 | 131982 / 128336 | 73210 / 71024 | 53446 / 51851 | 51884 / 50217 |
| 64 after 14336 | 5838 / 5747 | 2797 / 2762 | 2761 / 2740 | 2637 / 2609 |
| 32 after 14336 | 4763 / 4689 | 1968 / 1938 | 2734 / 2696 | 2710 / 2672 |

- The 64-row block is the main build: 2.5 times today's kernel at both long cells, 3% ahead of the 128-thread block at 2048 rows with the ranges apart and level with it at 512.
- At 32 rows half of its rows are empty and the 32-row block of a row a lane group takes 27% less time, so that is the second build.
- A full card pays 47.7 us a block of 32 rows and 67.6 a block of 64 at 2048 rows after 14336, a ratio of 1.42, and 1.38 at 32 and at 256 rows; hence `kAttentionWideShare`, 14 blocks to 10.
- Builds of the last two columns that keep the folded totals in registers rather than in the output spill 47 and 33 VGPRs and were not timed.

**Other forms** (same bench on 57fd5c5896 with three arms, two runs, ms a call at the median, errors of the last row against sums in doubles; the rules were frozen before the runs):

| rows after history | exact tile, product | unrolled | matrix unit | exact over matrix | error exact | error matrix | error 128-wide matrix tile |
|---|---|---|---|---|---|---|---|
| 32 after 14336 | 1.95 / 1.96 | 1.94 / 1.95 | 0.74 / 0.74 | 2.64 / 2.64 | 4.03e-07 | 1.72e-06 | 1.20e-06 |
| 64 after 14336 | 2.62 / 2.64 | 3.24 / 3.27 | 0.79 / 0.80 | 3.33 / 3.31 | 4.54e-07 | 1.42e-06 | 1.17e-06 |
| 128 after 14336 | 3.85 / 3.87 | 4.19 / 4.23 | 1.07 / 1.08 | 3.60 / 3.59 | 5.23e-07 | 1.47e-06 | 1.40e-06 |
| 256 after 14336 | 5.88 / 6.01 | 6.13 / 6.17 | 1.77 / 1.79 | 3.32 / 3.36 | 4.96e-07 | 1.55e-06 | 1.05e-06 |
| 512 after 0 | 0.27 / 0.27 | 0.28 / 0.29 | 0.08 / 0.09 | 3.19 / 3.10 | 4.88e-07 | 8.83e-07 | 5.90e-07 |
| 2048 after 0 | 3.48 / 3.49 | 3.69 / 3.74 | 0.99 / 1.00 | 3.50 / 3.49 | 4.13e-07 | 9.94e-07 | 6.79e-07 |
| 512 after 7530 | 6.55 / 6.64 | 6.86 / 6.92 | 1.83 / 1.87 | 3.59 / 3.54 | 4.80e-07 | 9.53e-07 | 8.61e-07 |
| 2048 after 14336 | 50.13 / 50.61 | 52.39 / 52.89 | 15.83 / 15.96 | 3.17 / 3.17 | 4.93e-07 | 1.71e-06 | 1.12e-06 |

- The exact tile is `llmx_attention_tile256_h_mid` at 32 rows and `llmx_attention_tile256_h` from 64 on.
- Unrolling the marked loops keeps the bits and is 4 to 5% slower at both long cells, 24% at 64 rows after 14336 and level at 32, so it is not taken; the 128-wide tile unrolled is 1 to 4% slower there.
- The matrix unit at 256 wide is 3.2 times the exact tile's speed at 2048 rows after 14336 and 3.5 to 3.6 times at 512 after 7530, at 1.1 to 1.5 times the error of `llmx_attention_tile_mma` at the same history, with 240 VGPRs and no scratch; its sums are of another order, so it is `llmx_attention_tile256_mma` under `--numerics relaxed` alone (docs/PRECISION.md, Split-f16 prompt attention on the ROCm matrix unit).
- `llmx_attention_tile256_mma` in models (`generate --numerics relaxed`, two R9700s, 256 reply tokens, tok/s, median and range of three rounds with the arms turned, before is the same flag on the exact tile):

| model and prompt | prompt before | prompt after | reply before | reply after |
|---|---|---|---|---|
| Qwen3.8-27B Q8_0, 16323 tokens | 1658 (1657 to 1661) | 1935 (1931 to 1946) | 19.57 (19.53 to 19.84) | 19.77 (19.50 to 19.83) |
| Qwen3.8-27B Q8_0, 519 tokens | 1139 (1130 to 1151) | 1153 (1147 to 1156) | 20.08 (20.07 to 20.35) | 19.84 (19.75 to 20.32) |
| Qwen4-35B-A3B Q8_0, 16323 tokens | 3103 (3053 to 3116) | 3112 (3110 to 3117) | 83.44 (83.18 to 83.79) | 83.39 (82.12 to 83.67) |

  Only the 27B's long prompt gains, 16.6%: the ranges of the other two prompts overlap, and Qwen4-35B-A3B launches the tile 25 times a card in that prompt where the 27B launches it 304 times.
  The launch records of the two arms differ in the prompt tile alone, so the reply runs the same kernels in both; the 27B's reply after the short prompt has a median 1.2% lower with overlapping ranges, and its cause is not known.
  A hung program of another run held one core and memory on one of the two cards during all 18 runs, both arms alike.
- `llmx_attention_tile_mma` with one set of sums for both parts of the weights is 3% slower at 2048 rows after 14336, so it keeps its two.

**Models** (`generate`, ROCm on Windows, two R9700s, greedy, a reply of 256 tokens, tok/s, median and range of three rounds with the arms turned; before is main dc4e9eb517, after the kernel code of this change on it):

| model and prompt | prompt before | prompt after | reply before | reply after |
|---|---|---|---|---|
| Qwen3.8-27B Q8_0, 16323 tokens, two cards | 1234 (1234 to 1240) | 1634 (1633 to 1650) | 19.85 (19.85 to 19.89) | 19.80 (19.79 to 19.90) |
| Qwen3.8-27B Q8_0, 16323 tokens, one card | 668 (666 to 671) | 889 (883 to 897) | 20.79 (20.78 to 20.82) | 20.81 (20.81 to 20.83) |
| Qwen3.8-27B Q8_0, 512 tokens, two cards | 1125 (1101 to 1131) | 1136 (1116 to 1141) | 20.24 (20.02 to 20.53) | 20.25 (19.90 to 20.50) |
| Qwen4-35B-A3B Q8_0, 16323 tokens, two cards | 3030 (439 to 3053) | 3075 (3059 to 3084) | 82.03 (60.69 to 82.07) | 82.30 (82.11 to 83.31) |
| Qwen3-8B Q8_0, 16323 tokens, two cards (128 wide, the control) | 3311 (3275 to 3355) | 3357 (3330 to 3364) | 47.74 (47.71 to 47.76) | 47.78 (47.75 to 47.81) |

- The reply tokens are the same in both arms in every run.
- Another program ran on both cards during the first Qwen4-35B-A3B round before the change (439 and 60.69 tok/s), so that round is no comparison; the other two read 3030 and 3053 tok/s and reply at 82.03 and 82.07.
- A hung program of other work held memory on one of the two cards and one processor core during rounds two and three of the 512-token cell and all of the Qwen3-8B cell, before and after the change alike; the 16323-token cells of the 27B and Qwen4-35B-A3B ran without it.
- mx-llama.cpp efa8709c5 with Vulkan and a layer split reads the 27B's 16323 tokens on the same two cards at 1719 tok/s with a micro-batch of 512 and 1162 with 2048 (`llama-bench`, two repeats, beside that hung program), so llmx with ROCm is 4.9% behind its better setting, against 28% before.

## Prompt attention for calls of few rows (2026-12-23, perf/attention-few-rows-2 on main 1de993eb0, issue 2256)

A block of the prompt tile reads the whole history once for all its rows, so a full pass wants many rows a block.
A new turn of 16 to 192 rows behind a long chat makes fewer blocks than the card has places for: units stand idle while each block works through its 32 or 64 rows.
`llmx_attention_tile_h_few` (16 rows a block, gfx9 and gfx12) and `llmx_attention_tile_h_mid` (32 rows, gfx12) spread such a call over more units; the sums keep their order, so the bits are the full tile's.

**Where they cross** (measured on 2026-12-24: one attention call at Qwen3-8B's shape, 32 heads over 8, f16 cache, us, the median of the rounds in rotated order, every output bit equal; R9700 with ROCm under Windows with main ab8498dff's own kernel file as the first arm, "-" where a second run without main filled the cell; the MI50 table is of 2026-12-23, one run a cell, 260 cells with no differing bit).

| R9700: history, rows | main, 64 rows a block | full, 64 | mid, 32 | few, 16 |
|---|---|---|---|---|
| 0, 16 | 6.6 | 6.6 | 5.7 | 5.3 |
| 0, 40 | 12.7 | 12.8 | 9.9 | 8.7 |
| 0, 64 | 16.8 | 15.8 | 11.1 | 9.3 |
| 0, 96 | - | 57.8 | 18.3 | 15.8 |
| 0, 160 | - | 33.7 | 26.3 | 27.0 |
| 0, 192 | - | 41.0 | 31.8 | 34.1 |
| 0, 224 | - | 49.5 | 40.2 | 45.5 |
| 0, 256 | - | 59.2 | 51.3 | 58.3 |
| 0, 512 | 152 | 142 | 156 | 225 |
| 0, 2048 | 1961 | 1852 | 2191 | 3140 |
| 2000, 16 | 353 | 319 | 220 | 132 |
| 2000, 40 | 371 | 336 | 237 | 243 |
| 2000, 64 | 378 | 343 | 238 | 220 |
| 2000, 96 | - | 364 | 343 | 351 |
| 2000, 128 | 400 | 353 | 350 | 362 |
| 2000, 160 | - | 519 | 454 | 617 |
| 2000, 192 | - | 522 | 476 | 739 |
| 2000, 224 | - | 571 | 598 | 775 |
| 2000, 256 | 593 | 555 | 624 | 844 |
| 2000, 512 | 1160 | 1088 | 1225 | 1794 |
| 2000, 2048 | 5665 | 5304 | 6261 | 9246 |
| 16000, 16 | 2815 | 2519 | 1727 | 1040 |
| 16000, 40 | 2996 | 2636 | 1864 | 1525 |
| 16000, 64 | 2988 | 2639 | 1855 | 1811 |
| 16000, 96 | - | 2819 | 2484 | 2568 |
| 16000, 128 | - | 2765 | 2682 | 3414 |
| 16000, 160 | - | 3765 | 3426 | 4720 |
| 16000, 192 | - | 3781 | 3617 | 5387 |
| 16000, 224 | - | 4088 | 4447 | 5871 |
| 16000, 256 | 4283 | 4030 | 4551 | 6446 |
| 16000, 512 | 8280 | 7728 | 8754 | 12997 |
| 16000, 2048 | 31637 | 29492 | 35207 | 52735 |

The full tile is 5.9 to 12.0% faster than main's behind 2000 and 16000 tokens (main's own two arms differ by up to 2.4%), as it carries the KV block a tile starts at in place of a signed division a tile.
128 rows with no history are left out, since the two runs disagree there by other work on the PC.

| MI50: history, rows | full, 32 rows a block | few, 16, each row over two lane groups |
|---|---|---|
| 2000, 16 / 48 / 64 | 465 / 620 / 621 | 323 / 450 / 605 |
| 16000, 16 / 48 / 64 / 96 | 3620 / 4832 / 4836 / 4862 | 2503 / 3536 / 4688 / 6862 |

| MI50 at 3 blocks of 16 rows a unit: heads, rows | history 0: main / full / few | 2000: main / full / few | 16000: main / full / few |
|---|---|---|---|
| 32, 64 | 20.9 / 22.9 / 18.9 | 624 / 593 / 591 | 4893 / 4597 / 4601 |
| 32, 80 | 27.8 / 28.7 / 24.6 | 638 / 603 / 598 | 4925 / 4621 / 4621 |
| 24, 96 | 28.4 / 28.7 / 24.5 | 628 / 595 / 595 | 4902 / 4603 / 4630 |
| 24, 112 | 33.0 / 32.7 / 29.4 | 639 / 606 / 603 | 4926 / 4627 / 4632 |
| 16, 160 | 43.9 / 43.4 / 38.7 | 641 / 607 / 609 | 4915 / 4620 / 4634 |
| 16, 176 | 48.1 / 46.5 / 43.3 | 651 / 617 / 616 | 4932 / 4639 / 4650 |
| 8, 352 | 90.4 / 87.2 / 79.4 | 671 / 636 / 643 | 4941 / 4655 / 4677 |
| 32, 96 (4 a unit, left to the full tile) | 29.8 / 32.2 / 29.7 | 639 / 605 / 763 | 4930 / 4627 / 5911 |

Measured on 2026-12-24 on one MI50, 9 rounds in rotated order, main 4ebd2e063's own kernel file as main, us at the median, every output bit equal.
At 3 a unit `_few` takes 7 to 17% less than the full tile without a history and is level behind one, -0.8 to +1.1%.
The full tile itself costs 5 to 8% more than main's at 128 and 256 rows without a history (41.2 to 43.1 us, 96.5 to 104.1) and 3 to 6% less behind one.
Its code has about doubled, since the second run of issue 2266's repair is a second body in every tile: on gfx906 `llmx_attention_tile_h` has 2661 instructions against main's 1388 and `llmx_attention_tile256_h` 3985 against 1816, and on gfx1201 `llmx_attention_tile_mma` has 4314 against 1671.
The loop a finite prompt runs did not grow (read from both code objects on gfx906): 872 instructions against 871, with the same 519 multiply-adds, 81 shared memory accesses and 2 barriers, no spill in either, and 74 VGPRs against 80.
So what the two short calls lose lies outside that loop; it is about 0.1% of a prompt of Qwen3-8B (calculated).

**The rule.** The crossing follows the blocks a call gives each compute unit, not the row count: blocks of 16 rows times heads over the units the runtime reports.
On the R9700 (32 units reported, each two cores) `_few` wins to 6 a unit, 96 rows of 32 heads, and `_mid` to 12, 192 rows; on the MI50 (60 units) `_few` wins or is level to 3, 80 rows of 32 heads; at 96 rows, 3.2 a unit, it is 26 to 28% slower behind a history.
So a card with fewer or more units, or a model with another head count, crosses at its own row count: `gpu-core` checks the choice on fake devices of 1 to 4 units, and `backend-rocm`'s twin cells size their rows by the units of the card they run on.
Other gfx9 and gfx12 cards take these limits without a measurement of their own; a wrong limit costs time on short turns, never bits.

**Model** (measured in the night to 2026-12-25: Qwen3-8B Q8_0 at f16 on one R9700 with ROCm under Windows, `--ubatch 2048`, main 4ebd2e063 against 58c8a36aa, whose rows and limits for this card are this change's, prompt tok/s at the median of three rounds in alternating order, lowest to highest in brackets, `bench --depth D -p N -n 2 -r 3`).

| new rows, history D | main | change | |
|---|---|---|---|
| 16, 16000 | 110.5 (101.6-110.8) | 244.4 (243.9-244.5) | +121.1% |
| 64, 16000 | 434.8 (434.3-435.6) | 687.6 (686.4-690.5) | +58.1% |
| 96, 16000 | 587.0 (586.4-587.4) | 717.1 (714.7-721.6) | +22.2% |
| 128, 16000 | 774.9 (773.6-778.2) | 904.1 (903.8-908.3) | +16.7% |
| 192, 16000 | 872.1 (871.6-874.0) | 984.7 (983.8-996.7) | +12.9% |
| 512, 16000 | 1100.7 (1099.7-1101.6) | 1164.0 (1160.5-1164.9) | +5.8% |
| 2048, 16000 | 1155.9 (1143.4-1156.5) | 1203.9 (1200.3-1205.0) | +4.1% |
| 16, none | 567.4 (567.0-568.9) | 563.2 (563.2-564.2) | -0.7% |
| 64, none | 1973.7 (1966.6-1975.5) | 2052.0 (2042.8-2059.6) | +4.0% |
| 512, none | 3584.4 (3584.3-3593.3) | 3573.2 (3404.4-3588.0) | -0.3% |
| 2048, none | 3508.5 (3505.7-3511.2) | 3532.8 (3532.5-3533.5) | +0.7% |

| prompt, `generate -n 128`, prompt / reply | main | change | main, `--numerics relaxed` | change, `--numerics relaxed` |
|---|---|---|---|---|
| 57 tokens | 1641.9 / 68.2 | 1710.1 / 68.3 | 1689.7 / 68.2 | 1708.6 / 68.2 |
| 506 tokens | 2692.8 / 67.4 | 2662.0 / 67.6 | 2763.9 / 67.4 | 2760.7 / 67.5 |
| 1963 tokens | 2809.4 / 65.2 | 2822.2 / 65.2 | 3033.9 / 65.0 | 3025.8 / 65.1 |
| 16080 tokens | 1848.2 / 52.6 | 1898.8 / 52.5 | 2813.2 / 52.5 | 2821.1 / 52.5 |

The 128 greedy tokens of each prompt are equal in all six runs of a setting.
Behind a history every round of the change is above every round of main.
With no history 16 rows are 0.7% slower in each of the three rounds, which the tile alone does not explain, as it takes 5.3 us there against main's 6.6 (above), and the medians of 512 rows and of the 506-token prompt lie 0.3 and 1.1% lower with overlapping rounds.
An earlier run (main 1de993eb0, three rounds) gave 110.1 to 212.8 tok/s at 16 new rows, 431.7 to 632.0 at 64 and 850.9 to 906.5 at 192.

**Model on one MI50** (measured on 2026-12-24 with ROCm at f16, `--ubatch 2048`: main 4ebd2e063 against the change while `_few` still ended at 2 blocks a unit, prompt tok/s at the median of main's one or two runs and the change's one, greedy ids equal in every `generate` cell).

| cell | main | change | |
|---|---|---|---|
| Qwen3-8B Q8_0, 16 new rows after 16000 | 68.0 | 83.5 | +22.7% |
| 48 new rows after 16000 | 171.4 | 211.1 | +23.1% |
| 512 new rows after 16000 | 397.8 | 407.7 | +2.5% |
| 64 / 256 / 512 rows, no history | 835.2 / 875.8 / 885.1 | 836.5 / 878.5 / 884.3 | +0.2 / +0.3 / -0.1% |
| `generate`, 506 tokens, prompt / reply | 881.1 / 74.6 | 880.5 / 74.5 | -0.1 / -0.1% |
| `generate`, 1963 tokens, prompt / reply | 858.6 / 66.2 | 859.7 / 67.0 | +0.1 / +1.1% |
| `generate`, 16080 tokens, prompt / reply | 579.0 / 31.3 | 586.9 / 31.0 | +1.4 / -0.8% |
| Qwen3.6-35B-A3B Q4_K_M, 64 / 256 rows, no history | 631.4 / 1345.4 | 632.5 / 1344.9 | +0.2 / 0.0% |
| `generate`, 2005 tokens, prompt / reply | 1970.1 / 114.9 | 1968.8 / 113.8 | -0.1 / -1.0% |

The 128 greedy tokens of each prompt are equal in every run; the 16080-token prompts of one arm spread by 3.5%, so the 1.4% of that row is inside the spread.

**The same with `_few` to 3 blocks a unit** (measured on 2026-12-24 on two MI50s, the `bench` rows on one and the `generate` rows on the other, with ROCm at f16, `--ubatch 2048`: main 4ebd2e063 against 589646aa1, whose kernels and limits are this change's, tok/s at the median; `bench` prompts are 5 runs of main, two copies of one program, and 3 of the change, 2 of it behind 2000 tokens; the replies are 5 rounds in alternating order).

| cell | main | change | |
|---|---|---|---|
| Qwen3-8B Q8_0, 40 / 80 new rows after 2000 | 321.1 / 431.9 | 338.7 / 435.1 | +5.5 / +0.8% |
| 64 / 128 / 256 rows, no history | 833.0 / 829.6 / 879.0 | 836.0 / 828.6 / 877.8 | +0.4 / -0.1 / -0.1% |
| `generate`, 16080 tokens and a reply of 512, prompt / reply | 588.8 / 33.56 | 599.4 / 33.60 | +1.8 / +0.1% |
| Qwen3.6-35B-A3B Q4_K_M, 64 / 256 rows, no history | 632.1 / 1349.4 | 631.3 / 1347.0 | -0.1 / -0.2% |
| `generate`, 2005 tokens and a reply of 512, prompt / reply | 2006.0 / 114.2 | 2008.2 / 113.4 | +0.1 / -0.7% |

The 512 greedy tokens are equal in all ten runs of each model.
Without a history the change reads 128 and 256 tokens 0.1 to 0.2% slower, more than main's two copies differ (under 0.1%); at 256 rows the kernel times above explain 0.1% on the 8B (calculated).
The mixture model's reply is below main in each of the five rounds, and one more of its runs read 90.9 with the card itself busy for the longer time.
No kernel a reply launches has changed: read from both programs' gfx906 code objects, only the prompt tiles differ in their instructions, and the rest of their module moved to other addresses.
So its 0.7% is code placement or spread, which this run cannot tell apart.

**One RTX 3090** (measured on 2026-12-24 with CUDA, `--ubatch 2048`, `bench`, prompt tok/s: main 4ebd2e063, one run, against 58c8a36aa, one run or the mean of two).

| cell | main | change | |
|---|---|---|---|
| Qwen3-8B Q8_0, 64 / 256 / 512 / 2048 rows, no history | 2499.7 / 2356.8 / 2388.7 / 2174.3 | 2468.9 / 2345.5 / 2378.1 / 2173.2 | -1.2 / -0.5 / -0.4 / -0.1% |
| 40 / 512 new rows after 16000 | 251.8 / 516.8 | 251.9 / 517.8 | 0.0 / +0.2% |
| Qwen3.5-0.8B Q4_K_M, 64 / 256 / 512 / 2048 rows, no history | 10909 / 16026 / 17679 / 17170 | 10875 / 15954 / 17686 / 17205 | -0.3 / -0.4 / 0.0 / +0.2% |
| 40 / 512 new rows after 16000 | 851.2 / 4697.5 | 865.3 / 4753.9 | +1.7 / +1.2% |

The repeats inside a run spread by 1.8% at 64 rows and 0.5% at 256 on the 8B; main ran once, so how far two of its runs differ is not known.

**What failed.**
- 16 or 32 rows a block for every call: 11 to 15% off the 16080-token prompt, since a pass of 2048 rows reads the cache twice or four times as often; a bench that stopped at 256 rows did not show it.
- At 64 rows a block, summing four key pairs at once is -2 to +2%, and loading a second tile ahead 14 to 45% slower.
- The tile loop's body as a lambda for the two-ahead load: 11% more instructions in the unchanged full tile on gfx1201; a loop over the slot under a plain `#pragma unroll` gives main's code back. `LLMX_UNROLL` is empty on wave32 targets, `wave64.gpu` included, and left the staged words in scratch.

## R9700 prompt attention on the matrix unit under ROCm (2026-12-21, perf/r9700-rocm-attention-mma)

Under `--numerics relaxed` the R9700's ROCm prompts of 128-wide heads over an f16 cache take `llmx_attention_tile_mma` (`kernels/wave64.gpu`): a 64-lane wave multiplies 16 query rows by 16 keys on the matrix unit, Q and the weights as two f16 parts each, and each 16-key value sum joins the output by an IEEE add (docs/PRECISION.md, Split-f16 prompt attention on the ROCm matrix unit).
The default and `--kernels generic` keep `llmx_attention_tile_h`.

**Kernel** (one R9700 under Windows, card 0300 as HIP device 2, the experiment's `attnx` bench on 54c827e99 at Qwen3-8B's shape, 32 heads over 8, f16 cache, three passes, warm us a call at the median).

| rows / history | exact tile | two parts, chained | two parts, joined (this change) |
|---|---|---|---|
| 2048 / 0 | 2100.7 | 815.9 | 905.5 |
| 2048 / 4096 | 10034.7 | 3979.9 | 4388.3 |
| 2048 / 14336 | 30051.3 | 11817.2 | 13123.8 |

The join costs 11% of the chained form's time and takes the error on one-signed values after 65472 tokens from 9.9e-5 to 6.6e-6.
Dropping the low parts altogether, which is not a candidate, takes the chained form's 32 matrix products a key step to 16 and its time only to 8964 us, so the matrix products are not the whole limit.

**The row's scale** (the same bench and card on 54c827e99 with the row-scale arms beside its kernels, one run of three passes, warm us a call at the median; the chained and joined columns are the forms above, and the lane exchanges are LDS shuffles or permlanes, with the same sums).

| rows / history | exact tile | chained | joined | row scale, shuffles | row scale, permlanes (this change) |
|---|---|---|---|---|---|
| 2048 / 0 | 2110.5 | 815.1 | 901.4 | 769.5 | 756.1 |
| 2048 / 4096 | 10058.8 | 3999.4 | 4407.0 | 3553.6 | 3499.3 |
| 2048 / 14336 | 30102.0 | 11819.0 | 13120.6 | 10576.6 | 10351.6 |

Keeping the scores in the row's scale and the exponent on `v_exp_f32` takes the joined form's time down 19.4% at 2048 rows after 14336, and the permlanes a further 2.1% there and 6.1% on 64 rows after 65472 (1803.2 to 1690.0 us), where the shuffle build's 734 `s_nop` waits go.
The product has 191 VGPRs on gfx1200 and gfx1201 with no spill or scratch, and its float instructions are the shuffle build's in kind and count.

**Qwen3-8B Q8_0 at f16 on one R9700 under Windows** (card 0300, 2026-12-22, `generate -n 128 --ubatch 2048`, prompt / reply tok/s at the median of 4 rotated rounds, the prompt's range in brackets; one build of 480aade74 for the first three arms, main 6833d2f0f built the same way).

| prompt tokens | main | default | `--numerics relaxed` | `--kernels generic` |
|---|---|---|---|---|
| 506 | 3559.5 / 68.25 (3529 to 3727) | 3540.1 / 68.23 (3488 to 3739) | 3796.9 / 68.11 (3576 to 3829) | 815.7 / 67.88 (804 to 829) |
| 1963 | 3345.3 / 64.92 (3297 to 3427) | 3287.0 / 64.83 (3258 to 3419) | 3579.6 / 65.03 (3475 to 3723) | 775.8 / 64.66 (770 to 787) |
| 16080 | 1767.3 / 52.01 (1739 to 1808) | 1780.5 / 52.00 (1745 to 1831) | 2697.1 / 52.18 (2695 to 2802) | 503.4 / 52.03 (496 to 512) |

Relaxed reads the prompt 6.7%, 7.0% and 52.6% faster than main and replies at main's speed; every arm gives the same greedy tokens at each length, and no length loses, so the row has no length rule.
The default ran again at the two shorter lengths beside main taken twice, the same two builds in 9 rotated rounds, since it had read 1963 tokens 1.7% below main with overlapping ranges.
At the median it reads 1963 tokens at 3291.2 tok/s, between main's 3304.6 and 3292.5, and 506 tokens at 3508.2 against main's 3536.1 and 3547.7.
Paired round by round against the mean of both main arms the default is 0.12% (standard error 0.29) faster at 1963 tokens and 0.07% (0.46) slower at 506, where the two main arms differ by 0.11% (0.62) and 0.35% (1.00), so the default is level with main.
Replies are level too, 65.17 tok/s against 65.16 and 65.01, and 68.33 against 68.29 and 68.34.

**Registers of the second run** (2026-12-24, issue 2266, PR 2280, measured on one R9700 with ROCm: one call of 32 heads over 8 at f16, us at the median of 15 rounds in rotated order, every output bit equal).
A wave whose outputs hold a NaN runs its rows again, and the first form of that second run cost 4 to 10% of every call without one.

| arm | registers | waves a SIMD | 2048 rows after 16000 | 512 after 16000 | 2048 after 0 | 512 after 0 |
|---|---|---|---|---|---|---|
| main | 191 | 4 | 12252 | 3004 | 798 | 65.7 |
| main and the look at its outputs alone | 191 | 4 | 12254 | 3004 | 798 | 65.4 |
| main's code with 211 registers asked for | 211 | 3 | 12942 | 3238 | 825 | 67.0 |
| the second run writes whole rows | 211 | 3 | 12860 | 3199 | 818 | 69.2 |
| the second run writes half a row's outputs a call (taken) | 192 | 4 | 12267 | 2988 | 798 | 65.0 |

So the look costs nothing and the registers cost all of it, though no wave ran the second run: a kernel holds its largest count from its first instruction.
Up to 192 registers leave four 64-lane waves a SIMD of gfx12, and `rocm-isa` holds each kernel of the 64-lane module to its waves (docs/TESTS.md).

**Null results on the exact tile** (its gfx1201 build with the key pairs, 54c827e99; every arm keeps the tile's bits, and all 15 runs of each cell gave the same 128 greedy tokens).
The kernel column is the experiment's `attnx` bench at 2048 rows after 14336; the model columns are Qwen3-8B Q8_0 at f16 on one R9700 under Windows, three rotated rounds, prompt tok/s at the median against a layout control with the base's bits (1842.7 at 16080 tokens, 3404.9 at 1963; the base itself 1825.5 and 3398.2).

| arm | kernel | 16080 tokens | 1963 tokens |
|---|---|---|---|
| a row skips the rescale of its sums where its maximum did not rise | -4.8 to -5.0% time | 1875.3 against its control's 1868.6 (+0.4%) | not run |
| the cache's block size a compile-time constant | -3.2 to -4.2% time | 1826.3 (-0.9%) | 3399.3 (-0.2%) |
| K and V staged so a 16-byte shared memory read holds two runs | not run | 1800.0 (-2.3%) | 3383.7 (-0.6%) |
| 128 rows a block of 256 threads | +0.3% time | 1852.3 (+0.5%) | 3362.4 (-1.3%) |
| 32 rows a block of 128 threads | +14.6% time | not run | not run |
| 32 rows a block of one wave | +21.7% time | not run | not run |

98.3% of the waves' key steps at 16080 tokens and 93.0% at 1963 take the rescale skip, counted in the model, so the skip runs and is still level there: the kernel bench's 3 to 5% does not reach the model, and none of the arms landed.

## gfx11 and gfx12 byte planes: the 16-bit twin's decode rows on the mixed-sign four-way dot (2026-12-20, perf/r9700-a3b-decode)

gfx11 and gfx12 have no 16-bit pair dot, so the block-int16 twin's `word_dot` compiled to sign extensions, two `v_mul_i32_i24` and a `v_add3_u32` a word on the R9700, where gfx9 takes one `v_dot2_i32_i16`.
They do have `v_dot4_i32_iu8`, a four-way dot with each operand's sign chosen, so the one-column row builds now keep a unit's weights as their decoded bytes and take each pair of twin words as a word of four signed high bytes and a word of four unsigned low bytes: 256 times the high plane's dots plus the low plane's is the 16-bit dot's integer exactly, so every output keeps its bits (docs/src/backends-gpu.md, Byte planes on gfx11 and gfx12).

**Kernel** (one R9700 under Windows, card 0300 as HIP device 2, the experiment's `q4loop` bench at Qwen3.6-35B-A3B's and Qwen3-8B's decode shapes, cold over a 512 MB ring of weight copies, five rotated rounds, us a call at the median; the change's and the word dots' arms gave the product kernel's bits in every cell).
`old` is the same kernel with the base's word dots, `no dots` drops the dot arithmetic (other bits) and `empty` is the launch alone.

| shape | change | old (word dots) | no dots | empty |
|---|---|---|---|---|
| Q4_K rows, 2048 x 12288 (q, k, v, gate) | 24.6 | 25.9 (+5.2%) | 24.4 | 2.4 |
| Q4_K rows, 2048 x 9216 (attention q, k, v) | 19.3 | 21.2 (+10.1%) | 19.2 | 2.3 |
| Q4_K rows, 2048 x 4096 | 11.0 | 11.4 (+3.1%) | 11.1 | 2.5 |
| Q4_K rows, 4096 x 2048 | 10.8 | 11.0 (+2.0%) | 10.7 | 2.1 |
| Q4_K routed up, 2048 x 1024, 8 experts | 15.2 | 17.0 (+11.7%) | 14.7 | 1.5 |
| Q4_K routed down, 512 x 2048, 8 experts | 8.6 | 9.6 (+11.4%) | 8.6 | 1.7 |
| Q6_K rows, 2048 x 8192 | 26.6 | 27.6 (+3.5%) | 24.0 | 2.2 |
| Q6_K routed down, 512 x 2048, 8 experts | 12.4 | 13.3 (+7.1%) | 12.0 | 2.8 |
| Q8_0 rows, Qwen3-8B q, k, v / o / gate, up / down | 43.6 / 31.0 / 172.0 / 90.3 | 43.8 / 30.9 / 172.1 / 90.5 | | |

With the planes the Q4_K rows sit within 2% of the arm with no dot arithmetic, at 550 to 620 GB/s; the word dots cost up to 12% on the routed experts.
Q8_0 rows were already at the memory's rate, so they are level, and two tiny shapes (Q4_K 2048 x 1024 and Q6_K 512 x 2048, 2 to 3 us) are inside their spread.

**Compiled code** (ROCm 7.2.1 on Linux, int16 module, every default target, read with the experiment's instruction compare): only the int16 module of gfx1100, gfx1101, gfx1102, gfx1150, gfx1151, gfx1200 and gfx1201 changes, in the 65 one-column row and routed builds of each; every gfx9 target, gfx1030 and every other module keep their code, and those 65 kernels' code is the same as in the every-column build that was timed.
On gfx1201 the one-column builds lose VGPRs, `llmx_q4_k_rows16_1` 109 to 71, `llmx_q4_k_routed16` 83 to 71, `llmx_q6_k_rows16_1` 75 to 56 (1771 to 764 instructions) and `llmx_q8_0_rows16_1` 43 to 38, with no spill or scratch; the one kernel that grows is `llmx_q5_k_routed16` on gfx12, 87 to 88 VGPRs.
The planes first covered every column count: there Q4_0, Q4_1, Q5_0 and Q5_1 rows of 16 columns (and Q5_0 of 8) went from no scratch to 68 to 584 bytes of it, and Q2_K, Q3_K and Q6_K rows of 16 columns from about 150 to 235 VGPRs, while Q4_K and Q5_K rows of 16 columns lost their scratch; no cell wider than one column was timed, so wider builds keep the word dots (`KSplit<QT, C>`), and their timing is a follow-up.

**Model.** Qwen3.6-35B-A3B Q4_K_M and Qwen3-8B Q8_0 at f16 on one R9700 under Windows (card 0300 as `rocm:2`), `generate --temp 0 -n 128 --ignore-eos`, rotated rounds, decode tok/s at the median with prompt tok/s after the slash.
Run g2 (3 rounds) took the base perf/r9700-q8-mat-staged 48d57675e, the planes at every column count and a control built from the same source with the planes off; run g3 (3 rounds, with a 16323-token prompt cell) took the base, the one-column change of this commit and the every-column build again.
All builds were made the same way on the box from source archives; each run's monitor saw other processes take at most 0.1% of the machine's CPU, and the driver gives no GPU counters.

| cell | base | every column (g2: change) | control, planes off (g2) | one column, this commit (g3) |
|---|---|---|---|---|
| A3B Q4_K_M, 2005 tokens, g2 | 152.66 / 2982.5 | 156.59 (+2.6%) / 2989.3 | 152.84 (+0.1%) / 2982.7 | |
| A3B Q4_K_M, 2005 tokens, g3 | 153.03 / 2994.5 | 156.54 (+2.3%) / 2993.8 | | 156.71 (+2.4%) / 2991.8 |
| A3B Q4_K_M, 16323 tokens, g3 | 127.08 / 1806.0 | 130.25 (+2.5%) / 1809.1 | | 130.03 (+2.3%) / 1817.5 |
| Qwen3-8B Q8_0, 1963 tokens, g2 | 65.52 / 3264.1 | 65.81 (+0.4%) / 3253.9 | 65.55 / 3261.9 | |
| Qwen3-8B Q8_0, 1963 tokens, g3 | 65.58 / 3264.9 | 65.76 (+0.3%) / 3262.8 | | 65.81 (+0.4%) / 3254.9 |

In both runs every round of the planes decodes A3B faster than every round of the base, and prompts are level within 0.6%.

The 128 greedy tokens of every cell are equal in every build.
The one-column change runs the same one-column kernels as the every-column build, which is all a single sequence's decode launches on these models.

**What is left of the gap to Vulkan** (a profile of this change at every column count, the experiment's run-time arms on Qwen3.6-35B-A3B Q4_K_M after a 2005-token prompt; ROCm 6.38 ms a token against Vulkan's 5.69 on the same card).
A token launches 695 kernels (Q4_K rows 162, Q6_K rows 40, routed 80, `llmx_matmul_f32` 80, `llmx_rms_norm` 81, `llmx_silu_mul` 80, `llmx_sigmoid_mul` 40, `llmx_moe_route` 40, `llmx_moe_combine` 40, `llmx_delta_step` 30, gated attention 10 and its merge 10, the head 1) against Vulkan's 780.
An empty launch after every kernel adds 0.98 ms a token (1.4 us a launch), a second one 0.55; the host's own work with every launch skipped is 0.38 ms a token and runs ahead of the device.
Launching one kind twice (greedy ids equal) adds 0.55 to 0.78 ms a token for the gated attention and its merge, against 0.03 for Vulkan's attention, 0.70 to 0.96 for the head (Vulkan 0.74), 0.74 for the routed rows, 0.25 for `llmx_moe_route` (6 us a call against Vulkan's 1.9), 0.12 for `llmx_matmul_f32` and 0.12 to 0.37 for `llmx_silu_mul`.
Skipping a kind that feeds the routing collapses the routed experts and reads too fast, so those arms were discarded.

**Gated decode attention** (the experiment's `attnloop` bench at Qwen3.6-35B-A3B's shape, 16 q heads over 2 kv heads, 256 wide, f16 cache, cold over a 512 MB ring of cache copies, five rotated rounds, us a layer at the median).
On gfx1201 a decode row takes `llmx_attention_gated256` over 16 times a width of splits of 32 keys (64 at most) and `llmx_attention_gated_merge256`; `llmx_attention_gated_shared256`, which reads each 64-key tile once for all q heads of a kv head, needs 64-lane waves, so the R9700 never takes it.

| history | gated256 and merge | gated256 alone | empty launches | chunk 128 (other bits) | chunk 512 (other bits) |
|---|---|---|---|---|---|
| 512 | 11.6 | 8.3 | 2.6 | 15.3 | 49.5 |
| 2048 | 42.5 | 28.2 | 2.1 | 23.1 | 51.4 |
| 4096 | 63.4 | 42.6 | 4.7 | 46.2 | 56.6 |
| 8192 | 95.6 | 71.9 | 4.9 | 95.2 | 71.1 |
| 16384 | 157.9 | 136.4 | 5.5 | 159.0 | 143.1 |

At 2048 keys the merge alone takes 14 us of 42.5: each of its threads walks 64 parts one dependent load after another.
At 16384 keys a layer reads its 32 MB of cache at 212 GB/s, a third of the card's rate, because each of a kv head's 8 q heads reads the whole cache again; the 10 attention layers take 1.6 ms of the 7.8 a token at that depth.
The next steps are a merge that issues its loads ahead with the same order of sums, and a 32-lane form of the shared kernel with the 64-lane kernel's order of sums (its one cross-lane sum is an xor tree whose first level pairs lanes 32 apart, which two 32-lane waves can form through shared memory with the same bits).

## Double-buffered staging in the F16 class's byte-plane tiles on one RTX 3090 (2026-12-20, perf/cuda-tile-staging-wip c8fd5e6b6 and aae03e678 on 02e6b81f4, null result)

The SASS of the byte-plane tiles at 02e6b81f4 on sm_86 has 680 instructions a step in the Q4_K main loop, with 32 IMMA, 195 FADD and 2 barriers, at 128 registers and two blocks an SM; issue alone accounts for about 78 of the 274 ms the tiles took at pp512, so the change aimed at the stalls.
It double-buffered each step's stage so a step waits at one barrier, with threads 0 to 127 staging the weights and 128 to 255 the twin in `k_mma`, two steps a pass, and in the Q8_0 PLANES build, and started the high plane's sum from `kHighBias` less 49152 so each sum takes one FADD fewer with the same bits.
On sm_86 the loops then had one barrier and 67, 130, 64 and 128 FADD (Q4_K, Q6_K, Q8_0, Q8_0 tall); Q4_K kept 128 registers and two blocks an SM with 34816 bytes of shared memory against 31744, while Q6_K went from 134 to 164 registers and the tall Q8_0 build from 128 to 136, one block an SM.
Arm A leaves the registers unbounded; arm D holds Q6_K and the tall Q8_0 build to two blocks an SM and spills 60 and 24 bytes there, which cuda-sass would refuse.

Qwen3-8B on one RTX 3090 (sm_86, driver 595.84, 350 W limit, another machine than the records above, so its figures do not compare with theirs), `llmx bench --device cuda:0 --dtype f16`, pp512 with tg128 over 3 runs and pp2048 over 2, two rounds in rotated order with every arm built the same way for sm_86;89;120 with the build cache on; each figure is the mean of the two rounds, which agree within 0.5%, and pp16384 is one run.
The tile times are one `--profile` run at pp512.

| Arm | file | pp512 tok/s | pp2048 tok/s | tg128 tok/s | pp16384 tok/s | tiles at pp512 |
|---|---|---|---|---|---|---|
| base 02e6b81f4 | Q4_K_M | 2414.5 | 2059.0 | 110.5 | 855.4 | Q4_K 145.4 ms, Q6_K 39.6 ms |
| A, unbounded | Q4_K_M | 2093.9 | 1827.3 | 110.4 | 816.6 | Q4_K 170.6 ms, Q6_K 45.5 ms |
| D, two blocks an SM | Q4_K_M | 2057.8 | 1795.6 | 110.3 | 805.3 | Q4_K 171.6 ms, Q6_K 48.2 ms |
| base 02e6b81f4 | Q8_0 | 2325.7 | 1997.9 | 85.3 | 834.4 | tall Q8_0 194.5 ms |
| A, unbounded | Q8_0 | 2127.9 | 1850.4 | 85.3 | 814.1 | tall Q8_0 212.5 ms |
| D, two blocks an SM | Q8_0 | 1909.2 | 1678.6 | 85.3 | 788.9 | tall Q8_0 239.6 ms |

Every kernel is slower in both arms: Q4_K_M pp512 loses 13.3% (A) and 14.8% (D), Q8_0 pp512 8.5% and 17.9%, and the Q4_K, Q6_K and tall Q8_0 tiles take 17.3%, 14.8% and 9.2% longer in A.
Both arms give the base's greedy ids at 512 and 2048 tokens on both files, as `--kernels generic` does, and the whole backend-cuda test of each passes 137859 checks and fails only the nemochonk clamped ReLU check (issue 1917); decode, which runs none of the tiles, is unchanged.
Q4_K loses as much as the others with its registers and blocks an SM unchanged, so occupancy does not explain it; the likely cause, not yet measured, is that half the threads now stage each step's weights, twice the loads and conversions each, where the weight staging was 46% of the tiles' time in the removal arms above, while the barrier and FADD the change removed were not the limit.
No arm lands; the next try keeps every thread staging both operands into the second buffer, and times the one-FADD start on its own (issue 1940).
## The gated decode merge with its splits' values in flight on one R9700 (2026-12-20, perf/attn-merge-ahead on main 7ca86c23b)
`llmx_attention_gated_merge256` merged a decode row's splits with one dependent global load a split: the largest maximum by a serial loop over every split's maximum, then each thread's value sum one split after another, each load waited for before the next.
It now calls `merge_sums`, the code `llmx_attention_vec_merge256` already ran: the maximum by one wave, then four splits' values loaded before the first is waited for, the sums in split order as before, so every output keeps its bits.
Bench on one R9700 (card 0300, ROCm on Windows), Qwen3.6-35B-A3B's gated layer shape (16 q heads, 2 KV heads, 256 wide, f16 sides), `llmx_attention_gated256` and the merge of one layer, cold, 5 rounds, median us; every arm's output equals the old merge's bits, and the removal arm runs the attention without its merge.
| Keys | old merge | four in flight (product) | sixteen in flight | thirty-two in flight | no merge (removal) |
| 512 | 11.54 | 9.39 | 9.82 | 9.80 | 8.35 |
| 2048 | 43.70 | 31.14 | 32.29 | 32.38 | 27.84 |
| 4096 | 65.15 | 48.40 | 49.50 | 49.16 | 43.60 |
| 8192 | 96.14 | 79.18 | 78.84 | 77.89 | 72.17 |
| 16384 | 161.55 | 144.94 | 146.43 | 146.07 | 138.82 |
The merge goes from 15.9 to 3.3 us a layer at 2048 keys and from 22.7 to 6.1 at 16384; more loads in flight than four gain nothing, so the product reuses the vec merge's code rather than adding a second form.
A layout copy of the sixteen-load form sat within 2% of it in every cell.
Qwen3.6-35B-A3B (qwen35moe) Q4_K_M at f16 on `rocm:2` (card 0300), 128 greedy tokens, three rounds rotated over main 7ca86c23b, this change, and a layout control that adds the change's merge to main as an unused kernel, medians:
| Prompt | main tg tok/s | change | control | main pp tok/s | change | control |
| 2005 tokens | 153.09 | 156.09 (+2.0%) | 154.08 (+0.6%) | 3021.4 | 3020.3 | 3016.4 |
| 16323 tokens | 127.17 | 130.18 (+2.4%) | 127.76 (+0.5%) | 1831.9 | 1819.6 (-0.7%) | 1827.9 |
Every round of the change decodes faster than every round of main and of the control, and the greedy ids of all 18 runs are equal within each prompt.
The prompt does not launch the merge, so its -0.7% at 16323 tokens is code placement or noise; the control moved it by -0.2%.
Compiled code, all 13 ROCm targets built against main 7ca86c23b: `llmx_attention_gated_merge256`'s arithmetic is the only one that changes. The vec merges, now reached through `merge_sums`, keep their opcode sequence and differ in register names on gfx906, gfx908, gfx1030, gfx1200 and gfx1201, are unchanged on gfx1100 to gfx1151, and on gfx90a, gfx942 and gfx950 are scheduled differently, with the same instruction count, one `s_waitcnt vmcnt` fewer and a trailing `s_nop 0`; the two sparse merges are reordered on gfx906, gfx908 and gfx1030 and unchanged elsewhere.
rocm-isa's check of 4 global loads in flight in one of the merge's loops fails main's merge on every target, which holds 1, and passes the change on every target, read offline on that job's disassembly, whose own rocm-isa predates the check.
`f32.gpu` is also the CUDA module, so the CUDA gated merge and vec merges change too; their PTX and SASS were not compared here.
On gfx906, which an MI50 runs below `gated_shared_from` (2049 positions), the loop issues splits 1 to 3's value loads, reads the four weights with one `ds_read_b128`, and issues split 0's load inside its nonzero-weight branch before the first `s_waitcnt vmcnt`, with 25 VGPRs and no scratch, the same body as `llmx_attention_vec_merge256`; the MI50 was not timed here.

## The shared gated decode row on 32-lane waves on one R9700 (2026-12-20, perf/r9700-gated-shared32 on perf/attn-merge-ahead 8ffa6da86)

`llmx_attention_gated_shared256` was built for 64-lane waves alone, so the R9700 ran a long gated decode row as `llmx_attention_gated256` in splits and `llmx_attention_gated_merge256`.
Every HIP target now builds it: a 32-lane wave holds keys u and u + 32 in two registers (`kSharedKeys`), adds them itself as the 64-lane xor tree's first level and takes the levels below by shuffles, so its sums keep a 64-lane build's order, and the block stays eight waves (`kSharedThreads`).
The R9700 HIP row of the device profile takes it from 257 positions (`gated_shared_from`).
Bench on one R9700 (card 0300, ROCm on Windows), Qwen3.6-35B-A3B's gated layer shape (16 q heads, 2 KV heads, 256 wide, f16 sides), one layer's attention and merge against the shared row, median us:

| Keys | split and merge | shared row |
|---|---|---|
| 160 | 4.08 | 6.77 |
| 256 | 5.90 | 7.16 |
| 257 | 8.79 | 7.03 |
| 320 | 9.62 | 7.40 |
| 448 | 9.46 | 8.34 |
| 2048 | 36.30 | 15.73 |
| 4096 | 54.80 | 23.00 |
| 16384 | 141.78 | 62.78 |

Below 257 keys the split takes 8 parts and is faster; at 257 it takes 16 and the shared row wins from there on, so the row's threshold is 257.
Qwen3.6-35B-A3B (qwen35moe) Q4_K_M at f16 on `rocm:2` (card 0300), 128 greedy tokens, three rounds rotated over main 7ca86c23b (base), the merge branch (merge), this change (shared) and a layout control that is this change with the R9700 profile line removed, so it never takes the shared row, medians:

| Prompt | base tg tok/s | merge | shared | control | merge pp tok/s | shared | control |
|---|---|---|---|---|---|---|---|
| 2005 tokens | 153.39 | 155.33 | 159.84 (+2.9%) | 155.32 | 2986.8 | 2974.7 | 2979.7 |
| 16323 tokens | 127.49 | 129.62 | 143.52 (+10.7%) | 129.49 | 1818.9 | 1810.5 | 1808.1 |

The percentages are against the merge, the change's parent, and every round of the change decodes faster than every round of the other three arms; the greedy ids of all 24 runs are equal within each prompt.
The prompt does not take the shared row, so its -0.5% at 16323 tokens is code placement, the control having moved it by -0.6%.
A `bench --profile` at a depth of 1024 lists `llmx_attention_gated_shared256` in decode for the change and `llmx_attention_gated256` with `llmx_attention_gated_merge256` for the merge, on Qwen3.6-35B-A3B and Qwen3.5-0.8B.
The table's change read lane k's key from a register chosen by k, which put the pair of a 32-lane wave's halves in 12 bytes of scratch; `shared_at` now reads both halves and chooses the scalar, and its per-token logits on Qwen3.5-0.8B equal the table's change's at f16 on a raw and a chat sequence.
Retimed in three rounds rotated over the fixed build, the table's change and the control, medians: after 2005 tokens 159.59 tok/s against 159.27 and the control's 154.84, after 16323 tokens 143.28 against 143.50 and 129.44, with the greedy ids of all 18 runs equal within each prompt.
The fixed build's slowest rounds, 150.67 at 2005 tokens and 136.20 at 16323, are kept in the medians: in the first another llmx process on the box took 5.9 CPU seconds, and in the second the monitor saw no other activity.

The shared row sums in another order than the split, so it changes the R9700's numerics: against file-exact HF F32 at 512 positions after 16383 tokens of Qwen3.5-0.8B Q4_K_M, 4 raw and 4 chat sequences, every token a decode step (docs/PRECISION.md, Attention value sums).
The rule, frozen before any capture with sha256 e7a06425843063f5, copies the MI50's: a row is exact at HF's top-1, an accepted tie at HF's second within an HF gap of 0.1 (`hf_depth_top1`) and a miss otherwise, and an input passes when the change's misses are none or a subset of the merge's with the same token; f16 is the gate, int8 is reported, a capture short of 512 rows fails and no bound is widened.
The scored change is the build before the scratch fix below, carried by its bit-equal per-token f16 logits.
At f16, the default, the change and the merge each take HF's top-1 at 4094 of 4096 positions and HF's second at the other 2, ties within 0.1, with no miss, and the change's top-1 equals the merge's at all 4096; the largest difference to HF over the common top-8 ids is 0.0033 to 0.0063 against the merge's 0.0030 to 0.0069.
At int8, which the rule reports and does not gate since no int8 budget at this depth exists for the model, the change takes HF's top-1 at 4045 positions, HF's second within 0.1 at 43 and misses 8, against the merge's 4040, 52 and 4.
Seven of the change's misses are HF's second at HF gaps of 0.10 to 0.18 and the eighth is a position the merge misses with the same token, while the largest difference to HF over the common top-8 ids is 0.25 to 0.53 against the merge's 0.31 to 0.64, so the misses sit inside int8's own distance from HF.
The merge's 4 misses are at HF gaps of 0.16 to 0.28.
The rule's subset test, which fails an input where the change misses a position the merge does not, would fail 4 of the 8 int8 inputs: raw 2 (3 misses at HF gaps of 0.11 to 0.15, the merge none), chat 1 (one at 0.18, the merge none), chat 2 (one at 0.16 beside the miss both share) and chat 3 (two at 0.10 and 0.14, the merge one elsewhere).
Under the frozen rule int8 is reported only and f16 is the gate, so this does not block the change.

Compiled code, a Linux build of every default target, the fixed build against the timed one: only `llmx_attention_gated_shared256` changes, and only on the eight 32-lane targets (gfx1030, gfx1100 to gfx1102, gfx1150, gfx1151, gfx1200 and gfx1201), where its 12 bytes of scratch go to none with 87 VGPRs, no spill and 0 to 5 fewer instructions; the five 64-lane targets' code is unchanged.
rocm-isa passes all 578 of its checks on the fixed build and fails the timed build only on that scratch, at gfx1030, gfx1100, gfx1151 and gfx1201, the 32-lane targets it reads.
Against the parent 8ffa6da86 the 64-lane targets' build of the kernel changes 8 instructions on gfx906, with the same source order and registers.

The binaries timed and scored here, all `0.3.0+unknown` and built the same way from trees on main 7ca86c23b, carry the numerics hashes 086976b1 (main), 99ce58a9 (the merge, perf/attn-merge-ahead), 5ec40c26 (the shared row), d5e351f6 (the layout control) and a9e78d3b (the scratch fix).

Memory ordering on gfx1201, read from the fixed build (rocm-isa read it on gfx906 alone then): one `s_dcache_inv`, after `s_wait_storecnt 0x0`, `global_inv scope:SCOPE_DEV` and a barrier; `s_wait_kmcnt 0x0` before the two `s_load_b512` q loads, by text order alone, since most blocks jumped over it (issue 3900; `scalar_cache_inv` waits itself since); the part stores, then `s_wait_storecnt 0x0`, `global_inv scope:SCOPE_DEV` and a barrier before the one counter atomic at device scope, whose return is waited for before the next barrier; and `s_wait_loadcnt 0x0` and `global_inv scope:SCOPE_DEV` before the first part load.
No `global_wb` appears in the kernel.

## Routing a row in one wave32 wave on the R9700 (2026-12-20, null result on 7ca86c23b)

`llmx_moe_route` runs a row in a block of 64 threads, which is two waves on a wave32 device, so the tree's level 32 goes through shared memory behind a barrier.
The candidate ran a row in one wave of 32 lanes: a thread holds tree lanes t and t + 32 and adds them itself for level 32, the levels below go by xor exchanges, with no shared memory and no barrier, and every pick and weight keeps its bits on 32- and 64-lane waves.
A first build exchanged the levels by shuffles and a second by DPP (`group_xor`); neither beats the block of 64 at the expert counts the models have, and nothing lands.

**Setup** (one R9700 under Windows, card 0300 as HIP device 2, a bench that launches each arm 512 times back to back over 64 score sets after 16 warm launches, 5 rotated rounds, us a launch at the median with the range of the rounds, k 8, normalized softmax, scores uniform in -4 to 4 with 16 tied ids a set; ids and weights compared bit for bit with the block of 64).
The null arm is an empty launch of the same block, the floor of a launch in that loop.

| experts | rows | block of 64 (main) | one wave, DPP | one wave, shuffles | empty launch |
|---|---|---|---|---|---|
| 128 | 1 | 4.16 (4.06..13.20) | 3.40 (3.12..8.09) | 4.54 (4.20..5.42) | 0.29 |
| 128 | 4 | 4.15 (4.12..4.20) | 3.43 (3.20..3.45) | 4.49 (4.36..4.60) | 0.50 |
| 256 | 1 | 5.23 (4.93..5.39) | 5.50 (5.42..5.71) | 6.61 (6.24..6.66) | 0.27 |
| 256 | 4 | 5.73 (5.41..6.06) | 6.03 (5.52..6.35) | 7.13 (3.80..7.50) | 0.72 |
| 512 | 1 | 7.92 (7.74..8.81) | 9.88 (9.67..10.23) | 10.78 (10.53..11.11) | 0.88 |
| 512 | 4 | 7.92 (7.78..8.81) | 9.77 (9.58..10.26) | 11.00 (10.73..11.22) | 0.82 |

Every arm gave the block of 64's ids and weights in every cell; a second copy of the block of 64 took 4.08 to 8.04 us, within 2% of the first.
The DPP build is 18% faster at 128 experts and 5% slower at 256 and 25% slower at 512; the shuffle build is slower everywhere.

**Reading.** The launch floor is under 1 us, so the kernel's own work sets these times.
Over the floor, at one row, the block of 64 grows by about 1.1 us from 128 to 256 experts and 2.1 from 256 to 512, the one wave by 2.1 and 3.8: a lane of one wave scans twice the scores for each of the 8 picks and the softmax, and that serial work outgrows the barrier the one wave saves, about 0.8 us at 128 experts (an inference from the slopes; no arm isolates the barrier).
Qwen3.6-35B-A3B has 256 experts, where the candidate is slower, so its decode was not timed.
Choosing the one wave for 128 experts or fewer, a shape constant for the loaded model, would save about 0.75 us a layer, 36 us a token over Qwen3-30B-A3B's 48 layers, under 1% of a token at any decode rate below 270 tok/s and so inside the layout band; it is not built.

## Routing a row as sorted keys in one wave (2026-12-20, perf/r9700-route-keys on perf/r9700-gated-shared32 ae8a1d2c4)

`route_experts` ran every row in `llmx_moe_route`, a block of 64 threads, which is two waves on a 32-lane device with the tree's level 32 behind a barrier.
The null result above (Routing a row in one wave32 wave on the R9700, above) moved that row to one wave but kept a scan of every score for each pick, and lost at 256 and 512 experts.
This change takes the fused step's route (`mf_route`, kernels/f32.gpu) as `llmx_moe_route_keys`, through the plan row `route_rows:0`: a lane holds n_expert / 64 keys of probability bits over the id's complement per tree lane, two tree lanes a lane on a 32-lane wave, sorts them once in registers, and each pick is one wave maximum of the lanes' first keys, the winner dropping its first.
Its sums are the tree's in the tree's order and a pick is the same total order, so every id and weight keeps `llmx_moe_route`'s bits.
The row takes 64 to 512 experts in whole groups of 64 and 1 to 32 picks; CUDA does not build the kernel yet (issue 1963).

**Bench on one R9700** (card 0300 as HIP device 2, the null result's loop and scores, k 8, 5 rotated rounds, us a launch at the median), the experiment's builds of the keyed route: sorted keys in one 32-lane wave (keys), the same in a block of 64 (keys in 64), and a lane's largest key taken at each pick without sorting (unsorted); every arm gave `llmx_moe_route`'s ids and weights in every cell:

| experts | rows | `llmx_moe_route` | keys | keys in 64 | unsorted | empty launch |
|---|---|---|---|---|---|---|
| 128 | 1 | 4.38 | 1.44 | 1.46 | 1.36 | 0.53 |
| 128 | 4 | 4.33 | 1.40 | 1.40 | 1.29 | 0.56 |
| 256 | 1 | 5.62 | 1.41 | 1.52 | 1.76 | 0.55 |
| 256 | 4 | 5.57 | 1.46 | 1.49 | 1.70 | 0.57 |
| 512 | 1 | 8.39 | 2.94 | 2.92 | 3.06 | 0.77 |
| 512 | 4 | 8.23 | 2.91 | 2.88 | 3.01 | 0.96 |

A second copy of `llmx_moe_route` took 4.34 to 8.33 us, within 2% of the first.
The keyed route takes a quarter of the time at 256 experts, Qwen3.6-35B-A3B's count, and a third at 512; a block of 64 gives the same time, so the gain is the sort and not the wave count, and the unsorted pick is level at 128 experts and slower from 256.

**Bench on one MI50** (renderD128 under cardsched, gfx906, the product's `llmx_moe_route_keys` against `llmx_moe_route` in the same loop, each twice, 5 rounds, us a launch at the median; the host's load average was 34 to 35 from other cards' jobs):

| experts | k | rows | `llmx_moe_route` | second copy | `llmx_moe_route_keys` | second copy |
|---|---|---|---|---|---|---|
| 64 | 8 | 1 | 14.02 | 10.53 | 4.65 | 4.65 |
| 64 | 8 | 4 | 27.96 | 32.01 | 4.61 | 22.45 |
| 64 | 8 | 8 | 10.60 | 10.63 | 4.69 | 4.75 |
| 128 | 8 | 1 | 11.75 | 11.67 | 4.91 | 4.93 |
| 128 | 8 | 4 | 13.64 | 25.26 | 4.94 | 16.58 |
| 128 | 8 | 8 | 28.75 | 28.09 | 5.00 | 9.89 |
| 256 | 8 | 1 | 25.90 | 37.62 | 13.53 | 29.05 |
| 256 | 8 | 4 | 14.23 | 14.17 | 5.82 | 5.84 |
| 256 | 8 | 8 | 14.04 | 19.80 | 5.77 | 5.83 |
| 256 | 10 | 1 | 16.09 | 16.14 | 6.31 | 6.37 |
| 256 | 10 | 4 | 16.09 | 16.35 | 6.26 | 6.32 |
| 256 | 10 | 8 | 16.19 | 16.18 | 6.32 | 6.38 |
| 384 | 8 | 1 | 16.54 | 16.49 | 5.76 | 5.81 |
| 384 | 8 | 4 | 16.30 | 27.30 | 5.69 | 16.36 |
| 384 | 8 | 8 | 20.62 | 22.59 | 5.81 | 5.87 |
| 512 | 8 | 1 | 16.25 | 16.24 | 5.46 | 5.50 |
| 512 | 8 | 4 | 18.22 | 16.30 | 5.68 | 5.88 |
| 512 | 8 | 8 | 18.48 | 17.42 | 6.40 | 6.34 |
| 512 | 10 | 1 | 20.75 | 21.03 | 6.98 | 14.55 |
| 512 | 10 | 4 | 21.45 | 21.16 | 6.82 | 14.55 |
| 512 | 10 | 8 | 21.88 | 20.87 | 6.46 | 25.00 |

Every arm gave `llmx_moe_route`'s ids and weights bit for bit in all 21 cells.
The keyed route's first copy is faster than both copies of `llmx_moe_route` in every cell, at 512 experts 5.5 to 7.0 us against 16.2 to 21.9, and its second copy in all but two (256 experts, k 8, 1 row, and 512 experts, k 10, 8 rows); the copies of either kernel disagree by up to 3x in some cells, slow copies that came with the host's load, and no cell was dropped.
So the row stays on 64-lane devices too, which a wave-width limit on the row would have left on the generic route.

Compiled code, a Linux build of every default target against main 182a51613: on the 64-lane targets only the new kernel is added (3080 instructions on gfx906 at 72 VGPRs, no scratch or spill) and `mf_route`'s other builds are unchanged; on the 32-lane targets the fused step's route builds change too, since `mf_route` now holds two tree lanes a lane there (`llmx_moe_step_route` on gfx1201 from 5059 to 8359 instructions and 61 to 104 VGPRs, no scratch or spill), builds no plan row launches there, since the fused step's rows need 64-lane waves, and `tests/data/rocm_rows.tsv` takes the new sizes.
A CUDA build for sm_86 of the tree before the HIP guards changed the same step route builds (`llmx_moe_step_route` from 64 to 80 registers, no spill) and added the keyed kernel at 74 registers; with the keyed kernel and `mf_route`'s two tree lanes a lane both under HIP, CUDA keeps a thread a tree lane, and the SASS of all 339 f32 functions on sm_86 equals the parent's, addresses and hexadecimal immediates aside.

Qwen3.6-35B-A3B (qwen35moe, 256 experts, 8 picks) Q4_K_M at f16 on `rocm:2` (card 0300), 128 greedy tokens, three rounds rotated over main 182a51613 (main), the parent perf/r9700-gated-shared32 ae8a1d2c4 (parent), this change (keys) and a layout control that is this change with `route_rows:0` asked and never taken (control), all `0.3.0+unknown` built the same way, with numerics hashes 97476226 (main), a9e78d3b (parent), 77c961a2 (keys) and ed98a2ec (control), medians with card 0700 idle and no other process on the box:

| Prompt | main tg tok/s | parent | keys | control | parent pp tok/s | keys | control |
|---|---|---|---|---|---|---|---|
| 2005 tokens | 152.82 | 159.47 | 163.20 (+2.3%) | 159.61 | 2991.9 | 2981.7 | 2977.8 |
| 16323 tokens | 127.08 | 143.63 | 146.90 (+2.3%) | 143.82 | 1809.7 | 1808.8 | 1804.7 |

The percentages are against the parent; the control is within 0.2% of the parent, so the gain is the route and not code placement, and the prompt, whose rows also route through the row, is level.
Against main the change decodes 6.8% faster after 2005 tokens and 15.6% after 16323, the parent's shared gated row included.
One slow round of the change, 139.89 tok/s at 16323 tokens, is kept in the median.
Three earlier rounds of the same binaries ran while card 0700 ran the gap runs and main's full `backend-rocm`, which slowed main alone to 140.43 and 124.61; there the change decoded 160.82 and 146.64 against the parent's 158.58 and 143.43 (+1.4% and +2.2%) and the control's 158.24 and 143.55.
The greedy ids of all 48 runs are equal within each prompt.

## The R9700's ROCm prompt pass: 2048 rows (2026-12-21, perf/r9700-hip-prompt-rows on 86fa2a738)
The R9700 had no HIP row, so a prompt under ROCm read in the model's passes of 512 rows, while its Vulkan row names 2048.
The row `{"R9700", "HIP"}` (`src/backends/device_profile.hpp`) sets `prompt_rows` to 2048 and `prompt_rows_staged` to 512, so a card that is one stage of a split keeps the model's pass, which is not measured wider under ROCm.
A pass's width does not change a row's bits, so the greedy ids are main's.
**Model.** Qwen3-8B Q8_0 at f16 on one R9700 under Windows (card 0300 as `rocm:2`), `generate --temp 0 -n 128 --ignore-eos --kv-tokens 8192` (20480 at 16080 tokens) on 1963- and 16080-token prompts, three rotated rounds, prompt tok/s (each round) and decode tok/s at the median: main 86fa2a738 (512 rows a pass), main's binary with `--ubatch 2048`, and this change, which names no `--ubatch`.
Both builds were made the same way on the box from source archives; another backend-rocm test ran on the box's other card during the rounds, and the monitor saw other processes take up to 10.9% of the machine's CPU, 41.6% in one sample of the third round's 16080-token `--ubatch` run.
| cell | main | main `--ubatch 2048` | change |
|---|---|---|---|
| Qwen3-8B Q8_0, 1963 tokens | 3226.0 (3309.4, 3226.0, 3207.9) / 65.56 | 3318.5 (3382.3, 3318.5, 3317.3) / 65.89 | 3331.5 (3391.7, 3331.5, 3277.3) / 65.87 |
| Qwen3-8B Q8_0, 16080 tokens | 1537.2 (1575.0, 1537.2, 1534.2) / 52.74 | 1635.7 (1649.3, 1635.7, 1628.5) / 52.81 | 1634.0 (1639.9, 1628.6, 1634.0) / 52.75 |
| Qwen3.6-35B-A3B Q4_K_M, 16323 tokens | 1808.7 (1800.1, 1834.2, 1808.7) / 129.77 | | 1919.5 (1913.5, 1952.9, 1919.5) / 130.20 |
The change reads 3.3% faster at 1963 tokens and 6.3% faster at 16080 on Qwen3-8B, as main's own binary does with `--ubatch 2048` (2.9% and 6.4%), so the gain is the pass's width and not the code's layout, and Qwen3.6-35B-A3B Q4_K_M reads 6.1% faster at 16323 tokens; decode is level.
The A3B row comes from three further rounds rotated with two experiment builds of an attention tile, in which the Qwen3-8B cells gave the change +2.0% and +6.1% over main.
The 128 greedy tokens of each cell are equal in every run.
On main d4bf33183, before f5ee78ce9's Q8_0 tile and the wave32 halves attention tile, two rounds of `--ubatch 2048` read the same prompts 1% slower at 1963 tokens and 1% faster at 16080 than 512 rows; why the gain came with those tiles is not measured.

## An expert's pull from host memory on one MI50: in place, bounced, by DMA and from card memory (2026-12-20)

`llmx_expert_pull` copies a wave's experts into their slots, and under a host tier each expert was first copied from its frame to a ring entry by the reader.
The bench times the pull's launch over 1, 2 and 8 experts of 3 stacks of 6.25 MB (DeepSeek-V4.1-Flash's expert is 18.75 MB) from each kind of source, one MI50 (renderD130) on a timed lane, 15 repetitions, medians:

| Source of the pull | GB/s at 1 / 2 / 8 pulls | ms an expert |
|---|---|---|
| `hipHostRegister`ed pages, read in place | 12.26 / 12.33 / 12.77 | 1.53 / 1.52 / 1.47 |
| `hipHostMalloc` coherent, the ring's entries | 12.22 / 12.29 / 12.75 | 1.53 / 1.53 / 1.47 |
| `hipHostMalloc` default | 12.19 / 12.26 / 12.74 | 1.54 / 1.53 / 1.47 |
| the bounce: one thread's memcpy to the ring, then the pull | 6.80 / 6.62 / 6.77 | 2.76 / 2.83 / 2.77 |
| device memory to a slot | 92 / 99 / 143 | 0.20 / 0.19 / 0.13 |
| `hipMemcpyAsync` from registered pages, no kernel | 14.08 / 14.22 / 14.33 | 1.33 / 1.32 / 1.31 |

- The kernel reads registered frames as fast as the ring's own memory, 1.8 to 1.9 times the bounce, so a pull names its frame and the reader copies nothing (`Backend::pin_frame`, `ExpertTier::pin`, `ExpertRing::kInFrame`).
- Registering a populated frame takes 0.70 ms for 18.75 MB (1.30 ms for two, 4.68 ms for eight) and dropping the view 0.05 to 0.16 ms, once a frame; the device's address equalled the host's every time, and bytes written after the launch was queued arrived whole (0 differ).
- The kernel's read stays 10 to 13% under the driver's DMA copy, and a copy inside card memory is 7 to 11 times faster than either, so an expert copied ahead of its wave goes by DMA into card memory and the wave pulls it from there (issue 1977).
- The compiled `llmx_expert_pull` chooses its source once before its loop: 154 to 173 instructions on gfx906 and 148 to 167 on gfx942, the copy loop's instructions unchanged on both and on gfx1201, 10 VGPRs, no spill and no scratch on any of the 13 targets built.

## A landed wave's words in device memory (2026-12-24, perf/expert-pull-near on c2bd01709)

A wave whose experts the copy engine has landed still launches `llmx_expert_pull`, and each of its blocks read the ticket, the count, its word and its entry in host memory, though it copies nothing.
The last piece of the landing now copies the half's words into device memory, and the pull reads them there (`ExpertRing::Landed`).
The kernel alone, one MI50:

| Pull | us before | us after |
|---|---:|---:|
| 4 experts landed | 68.9 | 4.75 |
| 8 experts landed | 117.4 | 4.8 |
| 8 experts copied by the kernel | 1326 | 1237 |

Qwen3.6-35B-A3B Q4_K_M at f16 through `serve`, ROCm, one MI50, 8 GB of slots, 256 tokens a reply, main bbef1d333 with two servers against three with this change, medians, texts equal:

| Cell (2026-12-25) | tok/s before | tok/s after |
|---|---:|---:|
| 1 reply | 56.4 | 56.3 |
| 2 replies | 62.0 | 63.4 |
| 4 replies | 71.6 | 73.7 |
| 8 replies | 72.1 | 73.3 |
| six prompts of 2089 to 2300 tokens on a quiet server | 720.5 to 848.7 | 719.7 to 849.0 |
| prompt of 2254 tokens right behind 8 replies | 700.9 | 689.5 |
| prompt of 15811 tokens | 1176.1 | 1179.6 |
| prompt of 2219 tokens beside 4 replies | 52.2 | 47.9 |
| those 4 replies beside it | 44.0 | 47.6 |

Main's two runs behind 8 replies gave 713.9 and 688.0.
The prompt beside 4 replies is slower because the scheduler pays the replies' half of the time at a price that leaves out about half of such a pass (issue 2910): the price fell from 28 to 24 ms, the step from 56 to 54 ms, so the replies took more passes between two chunks, whose own time stayed at 18 s.

The compiled `llmx_expert_pull` grows from 233 to 324 instructions on gfx906, with 10 VGPRs, no spill and no scratch as before, and no other kernel changes on any of the 13 ROCm targets.

## F16 products of few rows on one MI50 (2026-12-22, bench at wip/rdtrain27-f16 69ea75bc3)

An F16 matrix's prompt rows run `llmx_f16_tile`, 64 outputs by 64 rows a workgroup, whose every thread walks all inputs in series.
A product of 384 outputs and up to 64 rows is 6 workgroups on 60 compute units, so its time hardly moves from 2 to 128 rows.
An F32 call runs `llmx_matmul_cols_few_f16` or `llmx_matmul_rows_f16`, which split a product's inputs over a device and sum the parts, in another order and without rounding the activations, so with other bits.
Seven small tiles with the prompt tile's bits (8, 16 and 32 outputs and rows, 2 to 8 steps of 32 inputs staged at once) were tried beside both.
Median of 3 rounds, us a product, default clocks:

| Inputs > outputs | Rows | F16 prompt tile | F32 few rows | Best small tile |
|---|---:|---:|---:|---:|
| 5120 > 384 | 2 | 214 | 15 | 75 |
| 5120 > 384 | 16 | 216 | 33 | 80 |
| 5120 > 384 | 64 | 225 | 101 | 162 |
| 5120 > 384 | 128 | 227 | 177 | 271 |
| 5120 > 384 | 256 | 239 | 333 | 489 |
| 2048 > 384 | 16 | 89 | 20 | 36 |
| 5120 > 2048 | 2 | 218 | 46 | 165 |
| 5120 > 2048 | 16 | 221 | 127 | 210 |
| 5120 > 2048 | 32 | 228 | 231 | 330 |
| 2560 > 128 | 2 | 108 | 6 | 38 |
| 1024 > 151936 | 2 | 1161 | 777 | 2000 |

The route head's steps of up to 16 rows therefore ask for F32 (`blocks::forecast_later`), whose bits may differ since a forecast is no part of a row's result.
A model's own prompt rows may not: their kernel follows from the row's place in its prompt, never from how many rows ran together.
The small tiles were not kept: at every shape and row count the faster of the two kernels beats them, and they gain on the prompt tile only below about 64 rows and not at every shape.



## Flash-Next resident experts before the GPU source split (2026-12-20)

One 128-token prompt and 64 greedy output tokens per process on MI50,
layer split, INT8, direct loading, host lookup, MTP draft limit four.
After a separate id check on 93a4a11c5, the parent 7421fdf3b, the packed
readers d24e0ae7f and a layout control 4a0cb0683 ran in that order and
in reverse. The layout control changed the host code by 464 bytes and
kept all five GPU bundles identical. Each rate averages two runs.

| File, MI50s | Phase | Parent tok/s | Change tok/s | Layout tok/s | Change vs parent by order | Change vs layout by order |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| UD-Q4_K_XL, 4 | PP | 661.98 | 700.45 | 663.55 | +5.56%, +6.06% | +5.09%, +6.02% |
| UD-Q4_K_XL, 4 | TG | 82.05 | 89.36 | 82.32 | +8.08%, +9.75% | +8.53%, +8.57% |
| Q8_0, 5 | PP | 635.57 | 649.56 | 634.09 | +2.71%, +1.71% | +2.85%, +2.04% |
| Q8_0, 5 | TG | 79.15 | 84.67 | 79.36 | +6.03%, +7.95% | +6.32%, +7.06% |

All 64 ids agreed across runs of each file. The Q4_K_XL runs used
27 or 28 target passes, both giving 76 target rows. Only the reverse
pair matched the parent in counted work. In that pair generation rose
from 82.08 to 90.08 tokens/s. The Q8_0 runs used 19 passes and 78 rows
throughout. The printed draft tally omits width probes. Count the
routing, attention and recurrent launches and check lookup totals.
CPU or IO pressure above 10 percent or CPU use above 80 percent flagged
all 1170 Q4_K_XL and 945 Q8_0 samples. All runs are included.
This measures the earlier binaries. It does not qualify the port.

## Flash-Next Q8_0 expert packing coverage (2026-12-16)

The 35B Q8_0 file has 48 gate and up pairs. Its Q8_0 v2 MTP head adds one pair
with the same 2560 inputs, 640 outputs and 512 experts per stack.
On a layer split with all pairs resident, check for 98 packed matrices across the
devices. A nonzero count per device missed the two MTP stacks when the loader
visited only the target plan. The CPU fixture checks the offers. The five-device run checked the
actual packs on every rank, draft acceptance and model timing separately.

## Q8_0 gate and down together on MI50 (2026-12-16)

One MI50, INT8. The up kernel handed both routed and shared activations and their scales to the down kernel on the same stream.
The weights come from the first layer of Flash-Next Q8_0. Inputs, residuals and routing weights are synthetic.
Each of 251 recorded groups has four rows with ten picks apiece. The single-row case uses its first row and the five-row case appends the first row of the next group.
The four arms used the code from 2c66173e1, 9fd1dd887 for up and 42a15620a for down.
Four randomized Williams squares per case balance position and predecessor. The event interval excludes loading and repacking.

| Rows | File, us | Up only, us | Down only, us | Both, us | Saved vs file | Saved vs faster single |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 113.68 | 107.68 | 104.96 | 99.28 | 12.52% | 5.30% |
| 4 | 288.16 | 266.00 | 276.08 | 255.12 | 11.68% | 4.60% |
| 5 | 361.28 | 338.00 | 348.80 | 325.60 | 9.85% | 3.46% |

Times are medians of the per-case medians. Savings are medians of the paired comparisons.
The combined pair was faster than each individual change in all 753 cases.
All intermediate and final buffers matched the file path bit for bit, with guard checks and scalar spot checks.
CPU pressure crossed 10% in 84 of 104 samples and IO pressure in 46. No full interval exceeded 80% CPU use.
All samples are included. This measures the two kernels together.

The shorter up loop in e1ef248c6 removed five instructions from the gfx906 code.
Repeating the 753 cases with that code gave median paired savings of 12.89%,
11.41% and 9.55% at one, four and five rows. All outputs were bit-identical.
The run kept all 48,192 samples (41ba3753a3fc).

### Flash-Next Q8_0 on five MI50s

The same file and Q8_0 MTP head ran on ROCm with INT8 activations, four drafts,
equal layer shares, direct loading and file lookup. With 128 input tokens and
64 generated tokens, each arm ran five repeats. Main ran first and last.
The two middle runs used the packed gate and up with the 640-input down projection.

| Tokens/s | 2c66173e1 | e1ef248c6 | Change | First pair | Reverse pair |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prefill | 639.530 | 642.320 | +0.44% | +0.305% | +0.567% |
| Forced replay | 57.575 | 61.195 | +6.29% | +8.04% | +4.56% |
| Adaptive generation | 83.990 | 87.965 | +4.73% | +4.01% | +5.45% |

The reported 64 generated IDs, five verification inputs, graph counts and
draft acceptance matched. All 49 pairs packed in 98 launches. No fallback ran.
A separate profile confirmed the packed kernels and the 640-input projection.
Verification with four drafts took 37.560 ms, down from 41.005 ms.
Read waits grew 1.71 s. Upload time fell 0.025 s. IO pressure affected
149 of 163 samples, so this run does not establish a loading speed difference.
The run kept all samples (4c4fb3b4ae0e).

## Flash-Next Q8_0 down projection at P128 (2026-12-16)

The four-output down kernel alone ran on five MI50s (renderD128, 129, 132, 134, 136) with ROCm, INT8 and equal layer shares.
Both builds used the same Qwen3.8-Flash-Next Q8_0 file, direct reads, file lookup, the Q8_0 MTP head and four drafts.
The run used P128, G64 and a microbatch of 128, with five repetitions per launch in base, trial, trial, base order.
The profile was a separate launch. The archive hash starts with 3c029b73d85a.

| Measure | 2c66173e1 | 42a15620a | Change | Forward | Reverse | Base spread |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prefill, tok/s | 637.945 | 638.225 | +0.04% | -0.31% | +0.40% | 0.54% |
| Forced IDs, tok/s | 56.410 | 58.870 | +4.36% | +1.03% | +7.91% | 6.28% |
| Adaptive MTP, tok/s | 83.875 | 85.340 | +1.75% | +0.37% | +3.14% | 1.32% |

Adaptive generation improved in both orders. Forced replay was inconclusive. Its final baseline was 54.64 +/- 2.69 tok/s, down from 58.18 +/- 0.17.
All launches are included. CPU and IO pressure exceeded 10% in most samples of every arm.
Mean read time rose from 99.18 to 111.25 seconds, with 12.00 of the 12.07 extra seconds spent waiting for reads.
The 64 generated IDs, five verification IDs, graph counts and draft acceptance agreed across the four timing launches.
The profile showed the new kernel on every device at all five verification widths. There were no fallbacks.
This comparison does not establish HF accuracy or performance against mx. The earlier up-only run used different devices.

## Flash Q8_0 down with a shared expert in file order (2026-12-16)

The routed stack keeps its byte count. Each panel holds 32 rows of 20 blocks.
Four adjacent rows interleave four blocks at a time, with the panel's scales after the bytes.
The initial sweep (f70e600f475d) matched 295 cases. Four tokens took 101.84 us against 117.44 us for file order.
The 128-token stream took 905.84 us against 1031.84 us. Eight consecutive blocks had slowed that stream.

The first shared reader switched between file and packed loads inside the dot loop.
It lost the gain on the eight-block layout. A packed copy recovered it but took another 1.66 MiB per layer.
On the four-block layout, issue the ten picked products first, then let wave two read the shared matrix in file order.
That wave has only two picked products. The first two waves each have three.

| Tokens | File us | Both packed us | Routed only us |
| ---: | ---: | ---: | ---: |
| 1 | 39.80 | 36.96 | 36.28 |
| 2 | 68.32 | 59.80 | 59.24 |
| 3 | 93.60 | 81.64 | 81.12 |
| 4 | 117.68 | 101.44 | 100.96 |
| 5 | 135.84 | 118.44 | 117.96 |
| 8 | 209.20 | 176.56 | 176.24 |

These MI50 ROCm INT8 medians use the first layer of Flash-Next Q8_0 with synthetic activations.
The renderD128 run (8a546cfbce44) checked all 429 cases against the file reader and sampled CPU dots, including 18 cases with missing picks.
Six shared readers and the two controls ran in 16 balanced rotations on 411 groups, 251 of them at four tokens.
All 52608 timings are retained. None of the 56 activity samples crossed a pressure threshold.
The file loads after the routed loop saved 14.41 and 14.38 percent in the two orders at four tokens.
The earlier model result on 00c30243b used the extra copy. It does not measure this version.

The integrated build (a579a74c8) retained the compiled bodies of the packer and all six row, stream and tile readers.
The down kernel changed when the shared and routed products used one templated loop.
Its static gfx906 count fell from 893 to 817 instructions. Vector register use rose from 32 to 38, with no spills or scratch.
Both forms have 48 dot4 instructions, 64 waits and one barrier. The instruction counts alone do not measure throughput.
The gate and up stream reader moved one instruction without changing its opcode counts. The other 901 existing symbols matched.

### Isolated Flash-Next Q8_0 down projection on five MI50s

Qwen3.8-Flash-Next 35B Q8_0, ROCm INT8, equal layer shares, direct loading, file lookup, Q8_0 MTP v2 up to four drafts.
P128 G64, one prompt microbatch, five repetitions per invocation, order A B C C B A. Each row averages two invocations.
A is the parent PR #1536 alone. B builds the candidate but declines its down offer, with the same device code as C. C packs only the routed down stack and reads the shared expert in file order.

| Build | Prefill tok/s | Fixed tok/s | Adaptive tok/s | Verify 4 ms |
| --- | ---: | ---: | ---: | ---: |
| A e5f57acfda | 641.37 | 61.05 | 88.44 | 37.70 |
| B 3cccc8850 | 639.10 | 60.48 | 88.47 | 37.60 |
| C a579a74c8 | 649.57 | 60.87 | 89.84 | 37.01 |

Compared with A, C gained 1.28% in prefill and 1.58% in adaptive generation. Fixed replay changed by -0.77% and +0.16% in the two orders, averaging -0.30%.
Compared with B, C gained 1.64% in prefill, 0.64% in fixed replay and 1.54% in adaptive generation. B itself lost 0.93% in fixed replay against A.
The direct advance rule required both generation measurements to improve against both controls in both orders. Hold for further work.

The six invocations agreed on 64 generated IDs, five verification inputs, graph counts, placement and draft acceptance. All other launch counts matched.
Each C invocation packed 49 down stacks and ran the new step 5826 times, with 576 stream and 576 tile calls. No fallback.
The parent and candidate plan tests passed on renderD128 (a533853d2b0f and f8e272e71ed9). All 1208 GPU core checks passed.
The timing run used renderD128, 130, 132, 134 and 136. Keep all 194 samples. IO pressure crossed 10% in 159 samples and CPU pressure in 66, concentrated at the end. System CPU exceeded 80% twice.
Archive 4d254c83eef0, guard 5ab0f2721f8f. This comparison checks the model path and performance. HF and external runtime comparisons remain open.

On a separate MI50 (renderD129, 073a087140e9), the exact integrated code object took 103.76 us at four tokens against 117.60 in file order and 100.56 for the prototype. All 429 cases matched.
The integrated loop used 38 vector registers against 32 for the prototype despite having 76 fewer instructions. Neither spilled. This motivates testing the compiler output directly.

A second comparison (e2bf4defc8ffbc, renderD128) tested the compiler's register limit, one write per product, scalar expert IDs and the order of the shared product.
Requiring eight waves per SIMD caused spills in each of the three bounded builds. The five remaining builds passed all 429 cases.
At four tokens the prototype took 101.20 us against 104.40 for the integrated reader. A scalar ID took 103.04 us.
No new form met the target of 2% over the integrated reader and within 1% of the prototype at both four and five tokens in both orders.
All 57 samples flagged CPU pressure and 17 flagged high CPU use.

### Weight each product before the barrier

The compiler produced the prototype's exact code when the routed loop stayed in the kernel.
On renderD128 the prototype used 32 vector registers and took 100.80 us for four tokens.
Forcing a scalar expert index took the register count to 27 but raised time to 131.20 us.
That run (f3f7711e4911) had no pressure flags.

Each wave can multiply its four results by the selected weight before writing them to shared memory.
That removes the ten shared weights and leaves only ten ordered terms and the shared expert for the final sum.
Missing picks contribute positive zero at the first position and negative zero at all later positions, as before.

| Tokens | File us | First integration us | Prototype us | Early weight us |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 39.48 | 36.32 | 36.24 | 35.08 |
| 2 | 66.56 | 59.76 | 58.84 | 58.96 |
| 3 | 91.76 | 81.52 | 80.44 | 78.88 |
| 4 | 116.80 | 103.84 | 101.28 | 100.72 |
| 5 | 135.48 | 120.20 | 118.32 | 117.84 |
| 8 | 209.20 | 180.52 | 176.80 | 176.68 |

On renderD128 (b3ec6585402e), all 429 cases matched the file reader. All 99462 timings and 67 activity samples were retained, with no pressure flags.
Against the first integration the four-token reader saved 3.29% and 3.22% in the two orders. The five-token savings were 2.19% and 2.04%.

### Share expert reads across tokens or change the wave count

Of the 44 expert products for four tokens, 37.04 on average used distinct weights.
This counts the shared expert once in each of 251 groups captured at the first layer.
Reusing every such read could cut the requested bytes by 15.8% before caching.
The fastest of eight readers grouping tokens was slower than separate reads at four tokens.

Each pair below ran in the same job. Times are medians on an MI50 for Q8_0 weights and synthetic INT8 activations.
Each alternative shown had the best four-token time in its sweep. The first row of each pair uses the prototype with the multiplication after the barrier.

| Archive | Reader | One token us | Four tokens us | Five tokens us |
| --- | --- | ---: | ---: | ---: |
| b50f4edee88a | Four waves, separate reads | 36.04 | 100.64 | 118.16 |
| b50f4edee88a | Reuse across tokens | 41.60 | 154.48 | 130.52 |
| 59f3eed47782 | Four waves, separate reads | 35.52 | 100.80 | 118.16 |
| 59f3eed47782 | Three waves, early weight | 36.80 | 101.76 | 120.80 |

The second sweep tried 3, 5, 6, 8 and 11 waves with the multiplication before and after the barrier.
None met the planned 3% gain on one token or on both longer groups while keeping the other cases within 1% in both orders.
All 429 cases in each sweep matched the file reader. Both sweeps retained all samples.
The first had no pressure flags. IO pressure exceeded 10% in 76 of 79 samples in the wave sweep.

### Earlier multiplication in Flash-Next Q8_0 (2026-12-16)

The test uses the same five MI50s as the first integration, with equal layer shares, ROCm INT8, direct loading, file lookup and a Q8_0 MTP head with up to four drafts.
Each run processed a 128-token prompt and generated 64 tokens five times.
The order was parent, control, candidate, candidate, control, parent.
The control declines only the offer to pack the down stack. It uses the candidate's GPU code.
The read and upload times overlap.

| Build | Prompt tok/s | Fixed tok/s | Adaptive tok/s | Verify four ms | Construct s | Read s | Upload s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent #1536 e5f57acfd | 641.46 | 60.49 | 88.71 | 37.83 | 0.08 | 66.31 | 7.69 |
| Control ea9099962 | 639.58 | 60.13 | 88.68 | 37.75 | 0.08 | 66.31 | 7.81 |
| Early weight 55286e80f | 650.76 | 60.64 | 90.39 | 37.00 | 0.08 | 66.51 | 7.73 |

Each entry averages the forward and reverse runs. All 64 generated tokens, five verification inputs and the draft counts (13/15 12/15 10/15 9/14) agreed.
The candidate changed fixed replay by 0.24% against the parent and 0.84% against the control.
Adaptive generation changed by 1.89% and 1.93%, respectively.
Archive a9079a7689e4 retains all 194 samples. CPU pressure crossed 10% in 0 and IO pressure in 164. CPU use exceeded 80% in 0.

| Change against | Fixed forward | Fixed reverse | Adaptive forward | Adaptive reverse |
| --- | ---: | ---: | ---: | ---: |
| Parent | -0.07% | 0.55% | 1.81% | 1.97% |
| Control | 0.63% | 1.05% | 1.90% | 1.97% |

The fixed replay requirement was a gain over both comparators in both orders. The first comparison against the parent missed it.
The gain applies to adaptive generation on this prompt. Repeat the layout control at landing.
These runs used warm file-backed lookup tables. They do not measure cold lookups or host storage.
All six invocations agreed on placement and graph counts. No kernel fell back.
Each candidate packed 49 down stacks and ran the new step 5826 times. The other operations kept their launch counts.

All eight expert down kernel bodies matched the prototypes byte for byte. Compared with a579a74c8, the down step alone changed and 909 other kernel bodies matched.
The MI50 plan test (1866f9d0e7fb) exercised all eight. All 1208 GPU core checks passed.
Only the down step count changed in the nine-target record, from 817 to 836 instructions on gfx906.
This test does not measure error against HF or performance against another runtime.

## Checking the port to the split GPU sources (2026-12-20)

For gfx906 the 28 kernels added to the registry have identical instructions
and register counts in 37fdd5807 and the measured d24e0ae7f. Compare each
entry by name in the dot module embedded in the binary. The compiler puts
two scalar values in vector lanes in llmx_exp80_g8, twelve in llmx_q4pair_g4
and 31 in llmx_q4pair_g8. The reads are outside the inner dot loops. None
of those three ran in either of the Q4_K_XL or Q8_0 host lookup runs above.
The expert kernels that did run had no spills or scratch. This comparison
covers the device functions only. It cannot establish the speed of the
loader, dispatch or the whole model on a newer base.

## Flash-Next Q4_K gate and up registers (2026-12-21)

On one MI50 with INT8 activations, the 2560 by 640 expert projections
can share reads for two picks of the same expert. Combining that with
direct selection of the shared rows used 69 vector registers. Requesting
four waves per SIMD for a 256-thread block brought it to 63 without
scratch or spills. The same device code ran in the two tests below.

The table gives the least favorable paired change in kernel time across
both orders against both the packed reader and its identical copy.
Negative means faster. All outputs matched byte for byte. The short
rows use prefixes of routed expert lists and synthetic activations.
The fifth row is synthetic. All 27 and 38 monitor samples respectively
flagged host pressure. All timings are included.

| Cases | One row | Two rows | Three rows | Four rows | Five rows |
|---|---:|---:|---:|---:|---:|
| 83 | -10.71% | n/a | n/a | -0.62% | -6.71% |
| 119 | -10.44% | -5.14% | -2.75% | -0.96% | -6.55% |

The experiment required at least 3% less time at both four and five
rows and at most 1% more at one row. Four rows fell short. Keep the
existing packed reader. These are kernel timings only.

## What changed in the Flash-Next dot module (2026-12-21)

The gfx906 build on 14b008f5e has 884 kernels in the INT8 dot module.
The resident expert build adds 28. Their instructions and register counts
match the measured d24e0ae7f build. Of the original 884 kernels, 873 kept
identical code bytes. In the other 11, the linker moved the address of
`llmx_grid_guard`. Each of the 87 changed literals follows a read of
the program counter. Adding the literal to that counter still selects
the first eight bytes of the guard in 58 places and the second eight
in 29. Accounting for those addresses leaves every instruction byte
unchanged. Register counts, scratch and shared memory also match.

The host layout control added 240 bytes of host code and kept all five
GPU bundles identical to the parent. These checks isolate the compiled
device code. They cannot rule out a change in host dispatch time.

## Vulkan stream gate reciprocals

On an MI50, repeated scaled SiLU at -73.8 sometimes gave zero even
though the result is a normal float. A shader probe found no zeros
in the exponential but 7140 in 46080 reciprocals. Width 319 showed
the same effect without activation packing. Multiplying both operands
by 2^-64 keeps the reciprocal in range. The numerator decides when
to scale, so the sigmoid path can use a constant factor.

Vulkan stream-ops medians in us per call, four matched pairs in
ABBA BAAB order after warming both arms. No host pressure flags in
ten samples. These are operator times, including submission.

| Operation | 1 row before / after | 4 rows | 64 rows | 512 rows |
| --- | ---: | ---: | ---: | ---: |
| Scaled SiLU | 7.010 / 7.065 | 5.685 / 5.645 | 4.995 / 5.035 | 7.180 / 7.310 |
| Mix | 8.825 / 8.790 | 7.660 / 7.715 | 14.730 / 14.835 | 78.055 / 78.045 |
| Inject | 4.830 / 4.675 | 5.135 / 5.155 | 15.010 / 15.195 | 83.260 / 84.720 |

Branching on the denominator instead cost 4.6 percent for injection
at 512 rows, against 1.8 percent with a constant scale.

## Grouped Q8_0 hyper-connection products

On one MI50 the down and injection matrices of the Flash-Next Q8_0
draft layer share 10240 inputs and write 320 and four outputs.
At one INT8 column their two serial launches took 23.04 us against
14.72 us grouped. At five columns 40.80 became 23.36 us. All eight
widths matched bit for bit over the real weights and synthetic inputs.
The two serial controls and two grouped launches rotated for 60 rounds.
The driver recorded CPU pressure on all 15 samples. A separate repeat
at one and five columns without pressure gave 22.88 vs 14.56 us and
40.72 vs 23.20 us. These timings do not include overlap between kernels.

An earlier one-output wave used five live columns for the down product.
It won in isolation but did not remove the two-output product across
the pass. Flash-Next Q8_0 adaptive generation on five MI50s went from
92.89 to 92.38 tokens/s, inside a 0.74 percent baseline spread. Its
profile check failed because the two-output product still ran on each
card. That wave is excluded from the grouped change.

Flash-Next Q8_0, ROCm INT8, five MI50s with equal layer shares, file
lookup, direct loading, MTP with four drafts, 128 input and 64 output
tokens, five repeats per arm in ABBA order. Both builds had the same
short projection and expert readers. Only grouping changed on this path.

| Metric | Separate | Grouped | First pair | Reverse pair |
| --- | ---: | ---: | ---: | ---: |
| Prefill tokens/s | 640.65 | 638.74 | -0.68% | +0.09% |
| Forced IDs/s | 61.06 | 62.56 | +2.01% | +2.90% |
| Adaptive tokens/s | 94.32 | 97.62 | +3.18% | +3.81% |
| Verify four drafts, ms | 34.915 | 33.603 | -3.32% | -4.19% |

All 64 generated IDs, five verification IDs and draft acceptance counts
matched. IO pressure exceeded 10 percent in 114 of 129 timing samples.
The profile lost 96 dispatches per verification pass at every width,
including 1051 to 955 at five columns.

The original comparison failed its identical graph count check.
A separate instrumented pair reproduced every count. The ordered
kernels in each device's graph segments agreed after removing the
second adjacent Q8_0 projection before SiLU. Shorter command lists
changed how the backend divided the work into graph runs.
Across all five adaptive repeats, 3825 eligible runs became 3400.
Both issued 82 of those directly, accounting for 425 fewer graph
launches. Forced generation had 10240 versus 8240 eligible runs and
93 versus 88 direct runs, accounting for 1995 fewer graph launches.
The rates include this change in graph execution.

## F32 prompt rows at 2560 inputs and 512 outputs on MI50 (2026-12-17)

The F32 router can use the BF16 tile's 12 outputs by 8 prompt rows without rounding the weights.
Keep the 8-output tile up to 64 rows.
The wider tile reads the original weights and keeps the generic sums in order.
A padded copy was faster in isolation but would add 246 MiB across 48 layers.

The table gives the paired median change in kernel time against the faster of two generic controls in each order.
Both add modes matched bit for bit on the first layer's router weights and synthetic inputs.
The shared source also changed the compiled BF16 schedule, with measured changes between -1.18% and +0.50% against the two BF16 controls.

| Prompt rows | First order | Reverse |
|---:|---:|---:|
| 65 | -9.49% | -10.36% |
| 128 | -14.12% | -13.70% |
| 512 | -18.82% | -19.04% |
| 2048 | -22.64% | -22.68% |

In a single warm load of Qwen3.8-Flash-Next 35B UD-Q4_K_XL, median prefill rose from 659.25 to 662.81 tokens/s at 128 tokens.
Four MI50s split the layers equally with INT8 activations, host lookup, direct loading, a microbatch of 128 and draft depth 4.
Each prompt used 48 router products and one slice.
All 84 final logit vectors matched bit for bit.
After two warmup pairs the wider tile won 38 of 40 pairs, with median rate gains of 0.51% and 0.66% in the two orders.
The 95% interval for the paired gain was 0.46% to 0.66% over 50000 resamples of adjacent pairs of opposite orders.
CPU and IO pressure exceeded 10% in 39 and 48 of the 66 observations respectively.
On Q8_0 with five MI50s the same comparison gave 633.36 and 637.11 tokens/s.
All 84 final logit vectors matched bit for bit.
The wider tile won 39 of 40 pairs, with median rate gains of 0.49% and 0.58% in the two orders.
The paired gain was 0.53% with a 95% interval of 0.48% to 0.60% by the same method.
IO pressure exceeded 10% in 47 of 57 observations and CPU pressure in none.
All samples are included.
These intervals measure variation within one load per model.

## Mistral 5 Nano GPU decode optimizations, part 1 and part 2 null (2026-12-20, perf/mistral5-decode-opt on b203829fc, issue 1838)

Three bit-exact GPU core changes (`src/backends/gpu/kernels/f32.gpu`, `kernel_ids.hpp`, `backend_core.hpp`):
1. `llmx_matmul_group_bf16` (`dense_group:0`) expands `GroupBF16Call` (`w`, `y`, `nout`, `start`) from 3 to 6 projections, fusing single-row BF16 Gated DeltaProduct (6 projections) and sparse-attention (4 projections) groups into one launch per layer with `llmx_matmul_bf16`'s exact bits (`llmx_matmul_bf16` itself is untouched).
2. `llmx_clamped_relu_sq_twin16` and `llmx_clamped_relu_sq_twin8` emit flat block-int16/int8 twins whenever a twin class is wanted, `n` is a multiple of 32, and `dst` is device memory (`twin_out(dst, n, twin_map({}, 1, n))`). On Mistral 5 Nano 95B-A7B MXFP4, the routed experts' `matmul_experts_add` in `src/model/arch/nemochonk/model.hpp` (`latent_moe`, `ffn_down_exps` MXFP4) consumes the kept flat twin directly, while the dense FFN (`ffn_down` BF16) and shared expert (`ffn_down_shexp` BF16) take exact BF16 products that do not read a twin (a fully quantized file consumes the twin at all three sites). On prompts, the flat twin is written, occupies a twin slot, and a tiled product cannot read it (`bench pp` `-0.16%` at `d512` and `-0.82%` at `d16k`, inside the layout band).
3. `llmx_gated_delta_product` and `llmx_gated_delta_product_short` skip the unused output dot product on intermediate Householder steps, preserving exact bits.

Compiled code across all 13 default AMD targets (`rocm-isa`, `rocm-isa-loops`) and 8 NVIDIA targets (`cuda-driver`, `cuda-sass`): `llmx_gated_delta_product` grows from `94` to `121` VGPRs on `gfx906` (`92` to `119` short) and from ~`100` to `123` on `gfx10+` (+11% instructions, zero scratch, zero new spills; R9700 wave32 kernel timing tracked in issue 2044); `llmx_clamped_relu_sq_twin16` and `llmx_clamped_relu_sq_twin8` use `22` VGPRs with zero scratch and zero spills.

Measured 4x MI50 layer-split gate on Mistral 5 Nano 95B-A7B MXFP4 (warm, default clocks, pinned timing lane, 3 rotated rounds on matched non-dirty gfx906 builds on `481290681`: `M=4812906818f7` sha `31f1dc7f6e511744`, `f32.gpu` device-layout control `C=502b32b44042` sha `99b609fc3430b930`, Part 1 candidate `O1=817d9eb9699a` sha `9f7c596ce4678d7f`, and Part 2 candidate `O2=d4ed0764354e` sha `36b1db9380136113` with zero-LDS single-wave biased routing, 4-wide mHC expand, and 4- to 6-projection multi-row BF16 `exact_columns` fusion; host monitor 738 samples, load min/med/max `16.82/31.87/45.54`, CPU PSI avg10 `0.17/5.76/29.69`; `64/64` greedy IDs and `48/48` serve reply MD5s identical across all 4 arms; `--matrix-paths` confirms `dense_group:0 llmx_matmul_group_bf16` = `504` launches/card on all 4 cards at both `auto` and `int8`):

| cell | M (tok/s) | C (`f32.gpu` ctrl) | O1 (part 1) | O1 vs M / vs C | O2 (part 2, null) | O2 vs M / vs C |
|---|---:|---:|---:|---:|---:|---:|
| serve `auto` `prose_c1` (`sum_dec / wall`) | 39.95 / 38.84 | 40.03 / 38.91 | 41.57 / 40.36 | +4.06% / +3.85% | 39.81 / 38.70 | -0.35% / -0.55% |
| serve `auto` `code_c1` (`sum_dec / wall`) | 40.09 / 39.00 | 40.00 / 38.91 | 41.46 / 40.29 | +3.42% / +3.65% | 39.84 / 38.75 | -0.62% / -0.40% |
| serve `auto` `prose_c2` (`sum_dec / wall`) | 79.29 / 73.96 | 80.50 / 74.88 | 82.67 / 76.88 | +4.26% / +2.70% | 80.08 / 74.85 | +1.00% / -0.52% |
| serve `auto` `prose_c4` (`sum_dec / wall`) | 133.18 / 122.02 | 135.11 / 120.96 | 136.77 / 122.68 | +2.70% / +1.23% | 133.84 / 120.26 | +0.50% / -0.94% |
| serve `int8` `prose_c1` (`sum_dec / wall`) | 43.38 / 42.08 | 43.47 / 42.19 | 42.98 / 41.71 | -0.92% / -1.13% | 42.46 / 41.23 | -2.12% / -2.32% |
| serve `int8` `code_c1` (`sum_dec / wall`) | 43.34 / 42.08 | 43.23 / 41.97 | 43.51 / 42.23 | +0.39% / +0.65% | 42.25 / 41.05 | -2.51% / -2.27% |
| serve `int8` `prose_c2` (`sum_dec / wall`) | 85.67 / 77.55 | 84.90 / 76.98 | 86.23 / 79.24 | +0.65% / +1.57% | 85.59 / 78.17 | -0.09% / +0.81% |
| serve `int8` `prose_c4` (`sum_dec / wall`) | 140.49 / 126.74 | 137.52 / 122.91 | 144.50 / 128.20 | +2.85% / +5.08% | 139.35 / 125.14 | -0.81% / +1.33% |
| bench `d512` `pp` | 861.04 | 861.36 | 859.66 | -0.16% / -0.20% | 859.78 | -0.15% / -0.18% |
| bench `d512` `tg32` | 40.96 | 40.79 | 41.27 | +0.76% / +1.18% | 40.87 | -0.22% / +0.20% |
| bench `d512` `tg-forced32` | 40.39 | 40.00 | 41.49 | +2.72% / +3.73% | 40.00 | -0.97% / 0.00% |
| bench `d16k` `pp` | 1265.34 | 1265.77 | 1254.95 | -0.82% / -0.85% | 1261.26 | -0.32% / -0.36% |
| bench `d16k` `tg32` | 37.93 | 37.62 | 38.22 | +0.76% / +1.59% | 37.58 | -0.92% / -0.11% |
| bench `d16k` `tg-forced32` | 40.00 | 39.72 | 40.82 | +2.05% / +2.77% | 40.00 | 0.00% / +0.70% |

Part 1 (`O1`) clears `C`'s layout band on `serve auto` `prose_c1`/`code_c1` (`+3.85%`/`+3.65%` `sum_dec` vs `C`, `+3.73%`/`+3.55%` wall; every `O1` round `41.44-41.63` beats every `M`/`C` round `36.07-40.72`) and `bench` `tg-forced32` (`+3.73%` at `d512`, `+2.77%` at `d16k` vs `C`); `serve auto` `prose_c2` (`+2.70%` vs `C`, all 3 `O1` rounds above `M`/`C`) and `serve int8` `prose_c4` (`+2.85%` vs `M`, `+5.08%` vs `C`, all 3 `O1` rounds above `M`/`C`) are marginal beside `C`'s `-2.1%` to `+1.5%` move on `c2`/`c4`, and `auto c4` and `int8` outside `c4` sit inside the layout band. Part 2 (`O2`) measured null across every `auto`/`int8` serve and bench cell with a slight `int8 c1` loss (`-2.12%`/`-2.51%` vs `M`) and was dropped without opening a PR.

### Q5_1 routed INT8 prefill on gfx906

One through sixteen entries share a stream with eight activation blocks
in shared memory at a time. Both scalar streams spilled 42 scalar registers
each into vector registers on MI50. The single stream used 83 vector and
84 scalar registers with no spill and 5120 bytes of shared memory.
The sums, block order and weight layout stay the same.

A forced generic run first took the combined stream. Registering it as
routed_tile:1 restored the two original launches under the generic switch.
The later port keeps the three resident expert rows in place and appends this row as routed_tile:4.
The first MI50 plan test then requested the prompt tile with 128 entries.
Eight picks per token gave it only 16 tokens, below the 32-token threshold.
With 256 and 512 entries the plan test reached llmx_q5_1_routed_stream16
and matched the generic results bit for bit. The MoE test passed in both
runs. Only the test cases changed between the two runs.

For Qwen3.8-Flash-Next 35B UD-Q4_K_XL expert down at 2560 by 640,
the first linked build matched 35966400 outputs and 688 CPU samples.
Median kernel time fell from 704.99 to 601.39 us on short windows and
829.39 to 629.76 us at 512 tokens. Staging without combining the launches
cost 3.61% on short windows in the preceding sweep. Keep four weight
blocks per lane load. Loading two or one was slower.

The initial four-card model timing with host lookup and four draft tokens
failed the graph-count check. P128 changed by +2.71% and -11.85% across
the two orders. The mean changes were -4.57% for prefill, -6.26% for
forced generation and -5.11% for adaptive generation. The original runs
are retained. The kernel result alone does not establish a model gain.

The guarded version was measured against its registry parent on four
MI50s, twelve layers each, with the same model, host lookup, INT8 and a
Q8_0 drafter at depth four. Each load ran five repetitions with a 128-token
prompt, a 128-token microbatch and 64 generated tokens. Both load orders
matched all 64 IDs, placements, prompt slices, draft inputs, accepted
drafts and graph counts. The table gives means of the two loads per build.

| Measurement | Two streams | One stream | First order | Reverse |
| --- | ---: | ---: | ---: | ---: |
| Prefill, tokens/s | 663.865 | 677.555 | +1.90% | +2.23% |
| Forced generation, tokens/s | 61.990 | 62.075 | -0.43% | +0.72% |
| Adaptive generation, tokens/s | 60.695 | 62.395 | +4.97% | +0.71% |
| Verify one draft, ms | 22.326 | 22.773 | +2.06% | +1.95% |
| Verify two drafts, ms | 26.419 | 26.865 | +1.43% | +1.95% |
| Verify three drafts, ms | 31.243 | 31.684 | +1.34% | +1.49% |
| Verify four drafts, ms | 37.613 | 37.709 | -0.08% | +0.60% |

The prefill gain exceeded the 0.23% spread of the two baseline loads.
The adaptive gain was inside the 3.95% baseline spread. Verification of
one to three drafts slowed in both orders. In separate eight-token
profiles, only prefill used these streams on any of the four devices.
Their summed sampled time fell from 24.935 to 20.534 ms. The Q4_K
stream stayed within 0.1%. The profiles do not attribute the verification
change to the prompt kernel. CPU pressure exceeded 10% in 215 of 269
timing samples and I/O pressure in 126. Keep the claim to prefill and
check the verification cost against a layout control at landing.

The registered stream (51d6f0679) ran against the parent (4cd6a2580)
and separately against a control (799528273) with the same GPU modules
and only this plan row disabled. Each comparison used four MI50s with
equal layer shares, Qwen3.8-Flash-Next 35B UD-Q4_K_XL, INT8 activations,
host lookup, direct loads and the Q8_0 v2 MTP head with up to four drafts.
Each arm measured five repetitions of 128 prompt and 64 generated tokens.
The order was baseline, candidate, candidate, baseline. The table shows
means over the two loads of each arm and changes within each pair.

| Comparison, tok/s | Before | Stream | Change | First pair | Reverse pair |
|---|---:|---:|---:|---:|---:|
| Parent, prefill | 663.87 | 677.07 | +1.99% | +1.95% | +2.03% |
| Parent, adaptive generation | 62.44 | 62.35 | -0.14% | -0.02% | -0.25% |
| Parent, forced IDs | 62.33 | 61.90 | -0.68% | -1.22% | -0.14% |
| Control, prefill | 665.27 | 677.17 | +1.79% | +1.54% | +2.03% |
| Control, adaptive generation | 63.05 | 62.64 | -0.64% | -0.11% | -1.17% |
| Control, forced IDs | 62.47 | 62.08 | -0.62% | +0.16% | -1.39% |

The 64 token IDs, accepted drafts, graph counts, slices and placements
matched in each comparison. In separate eight-token profiles only prefill
took the new stream. The sum of its sampled times across the four devices
fell from 25.064 to 20.761 ms against the parent and from 25.051 to 20.857 ms
against the control. These sums count device work, not elapsed time.

| Drafts verified | Change in time vs parent | Change in time vs control |
|---|---:|---:|
| 1 | +1.49% | -0.25% |
| 2 | +1.06% | +0.68% |
| 3 | +0.69% | +0.01% |
| 4 | -0.44% | +0.13% |

Against the parent, CPU pressure exceeded 10% in 102 of 234 timing samples and I/O pressure in 216.
Against the control, CPU pressure exceeded 10% in 142 of 206 timing samples and I/O pressure in 145.

The prefill gain exceeded 1% in both orders of each comparison. The
verification timings cover work outside the changed prompt launch.
The earlier audit stopped when it saw an additional plan row. Its rerun
counted exactly 43 selections per prompt across all devices. A copied
container label failed the local audit of that rerun. Replay checked
the exact label in the pinned script and each container ID, exit code
and affinity. The control used its own label from the start.

## Expert reads by the size of the file system's records (2026-12-22)

A read around the file cache fetches whole blocks of the file system, a record on ZFS, so a matrix that starts and ends inside records costs about one record more than its bytes.
The model file cannot tell which file system it will lie on, and the reader already asks for no more than the blocks a matrix touches, so what is left is the size of the records.

Measured outside llmx: DeepSeek-V4.1-Flash-1214 MXFP4 experts, three matrices of 5.98 MiB each, direct reads, the shard as it lies on 1 MiB records against a copy of its first 19.9 GB on 128 KiB records, no compression.
The pool is raidz1 of SATA SSDs with one of its six disks failed, the other readers of the disk locked out and card tests running beside.
Four rounds of 144 experts in waves of 16 with 12 reads in flight, as a prompt reads, and of 40 single experts with 4 in flight, as a reply does; every arm reads the same experts and stands twice early and twice late in a round.
"In place" reads into the expert's own memory and only the ends through a buffer, as the product does; "copied" reads all of it through the buffer.

| Median (range) | 1 MiB records | 128 KiB records | Change |
|---|---|---|---|
| Prompt, in place, ms a wave of 16 | 157.21 (153.33 to 164.46) | 141.87 (141.09 to 154.55) | -9.8% |
| Reply, in place, ms an expert | 11.14 (11.07 to 11.61) | 10.53 (10.11 to 11.19) | -5.5% |
| Prompt, copied, ms a wave of 16 | 156.73 (155.62 to 168.61) | 143.30 (143.15 to 143.71) | -8.6% |
| Reply, copied, ms an expert | 11.86 (11.42 to 14.74) | 10.72 (10.52 to 10.93) | -9.6% |
| Bytes fetched over bytes asked, prompt / reply | 1.17 / 1.16 | 1.02 / 1.02 | |
| The reading process's CPU, in place, ms, prompt wave / reply expert | 90.6 / 5.6 | 128.3 / 7.8 | +42 / +38% |

- The small records are faster in each of the four rounds, in place by 6.0 to 11.2% in a prompt's reads and 3.6 to 8.7% in a reply's.
- A byte comes 3.5% slower on small records in a prompt's reads and about 8% slower in a reply's, so the 13% of bytes saved do not all arrive.
- The copy was written at one go and the shard was not; a fresh copy on 1 MiB records was not timed, so a part of the gain could be the fresh copy's. The bytes saved are enough to explain it.
- This is disk time. No tokens a second were measured, and no spinning disk, no NVMe and no pool with all its disks.

A second bench with the experts of recorded prompts and replies, the same day on the same pool, says what the layout inside the file could give on 1 MiB records, medians of two runs an arm:

| ms an expert | Prompt, 12 reads in flight | Reply, 4 in flight |
|---|---|---|
| the file as it is, in place | 9.70 | 10.53 |
| every matrix starting on a record | 8.13 (-16.2%) | 9.40 (-10.7%) |
| the two ends of a matrix kept together elsewhere | 8.17 (-15.8%) | 8.96 (-14.9%) |

- Not taken: a file beside the model that keeps those ends. It needs 47.2 GB for all of this model's experts; one of 24.7 GB serves 73.7% of a prompt's reads and 51.6% of a reply's, which leaves 11.6 and 7.7% by calculation, about 2 points more than small records give without a second file or code.
- More reads in flight in a reply, 6 or 9 for 4, change nothing, and neither does one request for each piece in place of three.

Calculated from the files' headers, what direct reads of all of a model's experts fetch beyond their bytes:

| Model | A matrix, MiB | 128 KiB records | 256 KiB | 1 MiB |
|---|---|---|---|---|
| DeepSeek-V4.1-Flash MXFP4 | 5.98 | +2.1% | +4.2% | +16.7% |
| Qwen3.8-Flash-Next Q8_0 | 1.66 | +7.5% | +15.1% | +60.2% |
| Qwen3.5-122B-A10B Q8_K_XL | 3.19 and 6.00 | +3.0% | +6.1% | +24.2% |
| gpt-oss-120b MXFP4 | 4.20 | +3.0% | +6.0% | +23.8% |
| Qwen3.6-35B-A3B Q8_0 | 1.06 | +11.8% | +23.5% | +94.1% |

With blocks of 4 KiB, as ext4, XFS and NTFS have them, the same sum is under 0.1% for DeepSeek-V4.1-Flash and about 0.4% for the smallest matrix.
How to set the records is in [MoE offload](EXPERT-OFFLOAD.md#experts-read-from-the-disk).

## Lookup rows read beside a held prompt's experts (2026-12-26, null result, issue 2302 on bbef1d333)

A held prompt waits for all rows of a lookup layer before that layer's first expert step.
The change tried here read and gave the rows a part at a time, ran a mixer part and an expert step in turn, and kept a later table's reads as shallow as their time allowed.
Measured with DeepSeek-V4.1-Flash-1214 MXFP4 at int8 under ROCm, layer split over four MI50s, experts and lookup tables on one pool of SATA SSDs, `serve` in a 20 GB container, one user, 16965 prompt tokens and 64 of a reply, equal texts, two runs an arm in the order change, base, base, change:

| | Base | Change |
|---|---|---|
| Prompt, tok/s | 103.65, 104.74 | 101.20, 102.11 |
| Reply, tok/s | 4.46, 4.24 | 4.34, 4.29 |
| First pass on the card with the lookup layer, s | 28.2, 28.1 | 27.6, 25.0 |
| First pass on the three later cards, s | 76.3, 74.4 | 80.2, 79.2 |
| Disk idle while layers were held, s | 2.6, 3.1 | 1.4, 0.1 |
| Experts read ahead of their layer | 4947, 5070 | 4810, 4779 |

- The wait for rows was not idle time: the coming layers' experts are read ahead during it. At the same disk rate and the same bytes, the most the change could win is the disk's idle time, 1.9% of the prompt by calculation.
- What the first card gained the later ones lost, since experts not read ahead for them were waited for there.
- In the last run most rows came from the file cache, and the prompt was no faster for it; this shows little, since it spared the disk about 2 GB by calculation, about 1 s of the prompt's 163 and less than the runs differ by.
- The pool gave 2% fewer bytes a second in the change's runs, also under layers without lookup rows; the cause is not known, and two runs an arm do not part it from the host's drift.
- An earlier gain of 2.5% is not this change's alone: its second arm also held another change (PR 2275), it ran with 40 GB of host memory, and other programs read the same pool beside it, which made the base wait longer for its rows.
- The case of 40 GB of host memory was not timed for this change alone. More memory means fewer expert reads and perhaps more idle disk: an `expert held` line of the unchanged program at 40 GB and this prompt length with the disk idle under 3% of the time settles it there too, and a larger share reopens the question.
- With the model cut to 20 experts a layer, whose pace the disk does not set, one MI50 read the same prompt at 421.6 and 427.1 tok/s before and 418.3 and 440.7 after, so no case was found that a selection rule could keep.
- Before two reads are overlapped, check that the disk is idle while one waits: the exit line `expert held` gives the time layers were held and how much of it the disk was busy.
- Worth another try where the lookup tables lie on another disk than the experts.

## The end net's ask in three launches on one MI50 (2026-12-22, diskless39/on-need)

The net ran as one block of 256 lanes a layer ([MOE-OFFLOAD](MOE-OFFLOAD.md), The end net). Each hidden value's row of 3 x 384 weights was read by one or two lanes, two or four weights a load, on one compute unit.
Now `llmx_expert_hidden` and `llmx_expert_answer` spread the two products over blocks, with 16-byte loads and several lanes a row, and `llmx_expert_expect` does what was asked in a third launch of one block.

Measured on one MI50 at 384 experts and 6 picks, p50 of 60 queues of 40 layers, us a layer; the nets are two trained for DeepSeek-V4.1-Flash, the picks those of a recorded prompt of 708 rows. An empty launch takes 1.9 to 3.3 us.

| lanes a hidden value, an expert | 128 hidden: whole | weighed | 256 hidden: whole | weighed |
|---|---|---|---|---|
| one block, before | 99.2 | 113.7 | 218.1 | 232.7 |
| 8, 2 | 28.0 | 43.0 | 32.5 | 47.7 |
| 8, 4 | 26.3 | 41.6 | 30.0 | 45.1 |
| 16, 4 | 22.3 | 37.1 | 25.7 | 41.3 |
| **16, 8** | 21.8 | 36.9 | 24.5 | 39.1 |
| 32, 8 | 20.4 | 35.5 | 24.9 | 37.9 |

- 16 and 8 lanes are built: 32 for a hidden value save at most 1.4 us and take twice the blocks, each of which reads the counts again, so a card of fewer compute units would pay for them.
- At 16 and 8, `llmx_expert_hidden` takes 8.9 and 9.0 us, `llmx_expert_answer` 7.6 and 10.6, and the third launch 6.1 and 8.2 where the answer is taken whole.
- Against double precision both forms err by at most 0.058% (128 hidden) and 0.059% (256) of an answer, or of one pick where it is less, over 20 prompts of 2 to 708 rows. The three launches differ from the one block in 0.24% and 0.37% of 614400 answers, each by 1/1024 of a pick, and a layer's order of all experts changes in 39 and 63 of 1600 asks. The first 48, 96 and 192 experts by answer are the same in every ask.
- Which experts stay changes no token, only what is read.

## Host copies behind work (2026-12-23, fix/rocm-copy-event-thread)

Issue 1777: while a host copy waits behind a stream's work, HIP's event thread spins on gfx906 under Linux, since the runtime submits an engine copy only once the work before it ended (docs/src/backends-gpu.md, Copies behind work).
MEASURED outside llmx on one MI50 (renderD132) under ROCm 7.2.1, a copy behind about 2.5 ms of work, p50 in us from the work's end to the copy's by the device's 25 MHz clock, the lanes of all groups taking 16-byte words in turn:

| Work ahead | Size | To the host: engine | 12 groups of 64 | 16 | 24 | 32 | From the host: engine | 12 | 16 | 24 | 32 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| computes | 128 KB | 27.8 | 15.4 | 13.9 | 15.5 | 19.2 | 28.2 | 19.8 | 16.8 | 16.0 | 15.4 |
| computes | 517 KB | 55.8 | 48.2 | 42.1 | 43.2 | 58.4 | 55.8 | 62.9 | 49.8 | 43.4 | 43.5 |
| computes | 1 MB | 92.3 | 90.2 | 78.1 | 79.8 | 110.4 | 92.0 | 118.2 | 90.9 | 79.2 | 78.9 |
| computes | 8 MB | 604.3 | 683.5 | 591.0 | 592.2 | 821.1 | 601.4 | 848.0 | 643.2 | 589.0 | 588.2 |
| reads memory | 128 KB | 25.1 | 14.6 | 13.8 | 15.5 | 18.7 | 26.6 | 19.4 | 16.3 | 15.5 | 15.0 |
| reads memory | 517 KB | 53.6 | 44.8 | 42.1 | 43.5 | 60.6 | 53.6 | 62.1 | 48.6 | 43.0 | 43.0 |
| reads memory | 1 MB | 89.8 | 84.2 | 77.9 | 79.5 | 110.1 | 89.9 | 116.8 | 89.3 | 78.9 | 78.7 |
| reads memory | 8 MB | 602.9 | 637.1 | 591.4 | 593.1 | 848.6 | 599.5 | 827.2 | 631.0 | 588.3 | 587.8 |

- That table's lanes of all groups take words in turn; to the host its 8 MB row did not hold in later runs. MEASURED on renderD132, 30 rounds, arms in rotated order, behind computing work, p50 in us to the host with 16 groups and from it with 32:

| Size | To the host: engine | words in turn | pieces of the share, 16 KB at most | From the host: engine | words in turn |
|---|---|---|---|---|---|
| 32 KB | 30.2 | 8.8 | 9.0 | 29.8 | 9.0 |
| 128 KB | 39.0 | 17.3 | 19.7 | 37.1 | 15.8 |
| 517 KB | 66.6 | 50.9 | 50.4 | 65.0 | 44.2 |
| 1 MB | 103.0 | 93.8 | 87.5 | 100.8 | 79.4 |
| 8 MB | 618.4 | 701.4 | 620.6 | 610.4 | 588.3 |
| 18 MB | 1378.4 | 1496.5 | 1413.9 | 1367.4 | 1347.8 |

- So the order of the writes was the cause of the loss at 8 MB: the core clock stayed at 1720 MHz in every arm, and pieces of 2 to 8 KB did no better than words. `llmx_copy_host` takes the pieces to the host and the words in turn from it.
- Larger pieces and more groups do no better. MEASURED on renderD132, 30 rounds, to the host, p50 in us, the slowest 5% from the second figure on:

| Work ahead | Size | Engine | 16 groups, 16 KB | 16 groups, 64 KB | 16 groups, 256 KB | 24 groups, 16 KB | 32 groups, 64 KB | 12 groups, 64 KB | 8 groups, 64 KB |
|---|---|---|---|---|---|---|---|---|---|
| computes | 1 MB | 101.3, 152.0 | 86.9, 93.8 | 85.6, 93.8 | 255.2 | 86.2 | 88.2 | 133.4 | 123.7 |
| computes | 4 MB | 321.6, 329.1 | 306.9, 357.4 | 307.7, 355.7 | 330.4 | 312.0 | 306.1 | 387.7 | 506.9 |
| computes | 8 MB | 615.5, 618.9 | 609.0, 717.0 | 605.1, 666.7 | 662.2 | 617.4 | 609.0 | 707.5 | 989.3 |
| computes | 18 MB | 1350.7, 1381.1 | 1378.4, 1481.9 | 1383.7, 1575.2 | 1545.3 | 1439.5 | 1377.1 | 1539.8 | 1952.6 |
| reads memory | 8 MB | 602.4, 613.0 | 591.4, 673.9 | 591.5, 666.1 | 598.2 | 598.1 | 591.4 | 593.0 | 591.2 |
| reads memory | 18 MB | 1335.5, 1380.5 | 1330.6, 1462.2 | 1324.0, 1537.6 | 1333.0 | 1344.3 | 1329.4 | 1328.6 | 1324.3 |

- So the rule has no upper size: only behind work that never reads memory is the kernel slower, by 2% at 18 MB, and llmx's work ahead reads weights. A read through the 16 MB stage or a prompt's logits can pass 4 MB, and both follow a pass (READ). The engine's slowest copies are the steadier ones from 4 MB on.
- 8 groups moved at most 8.5 GB/s behind computing work, about 1 GB/s a group, and 16 filled this card's link, PCIe 4.0 at 8 lanes behind the card's own switch. CALCULATED from that: a group a GB/s of the slowest hop, as `CopyRing::copy_waves` gives, takes 4 groups on PCIe 3.0 x4, 8 on 3.0 x8, 16 on 3.0 x16 or 4.0 x8 and 32 on 4.0 x16. Only the 16 GB/s link is measured, so the counts for other links are open.
- COMPILED CODE of e5acf0945 against its base 1e5f672dd on the 18 default targets: `llmx_copy_host` is the only new kernel of the f32 module and `llmx_copy` and `llmx_copy_beside` the only changed ones, none with scratch or a spill. On gfx906 it has 994 instructions, 18 VGPRs and 30 SGPRs, and its 16-byte loops hold one load and one store, as long a loop as the base's `llmx_copy`. The kernel moved to the end of its file since; on gfx906 its module was compared again (above).
- COMPILED CODE of 9a6f4f871 against its base e0b9b4593 (2026-12-25, `f32.gpu` alone, ROCm's clang of the build image; `fenced` is new and 0 on Linux, where gfx906 runs the kernel for copies above 16 KB behind unfinished work). Lengths of `llmx_copy_host`'s path between ends aligned to 16 bytes, base -> change:

| | gfx906 | gfx1201 |
|---|---:|---:|
| instructions a word of 16 bytes, inner loop | 13 -> 13 | 17 -> 17 |
| bytes of the inner loop | 72 -> 72 | 116 -> 116 |
| instructions a turn of the outer loop beside its words | 27 -> 27 | 30 -> 30 |
| so a word from the host, one a turn | 40 -> 40 | 47 -> 47 |
| so a word to the host, 16 a turn | 14.7 -> 14.7 | 18.9 -> 18.9 |
| loads and stores issued together | 1 and 1 -> 1 and 1 | 1 and 1 -> 1 and 1 |
| instructions a launch outside the loops | 71 -> 78 | not counted |
| whole kernel, instructions | 256 -> 264 | 400 -> 396 |
| VGPRs, SGPRs | 18, 30 -> 18, 32 | 15, 25 -> 15, 26 |
| spills, scratch | 0 -> 0 | 0 -> 0 |

- No other kernel of the module moved or changed an instruction. On gfx906 seven kernels hold another address of the grid guard, each such word 40 bytes on, since the longer argument list moves the data behind the code; on gfx1201 the files differ in `llmx_copy_host` alone, and with Windows' argument slots the constant tables lie 64 bytes on. The base compiled twice gives the same code.
- WHERE A NEW KERNEL STANDS IN ITS FILE moves the others: each kernel of a gfx906 module starts on a 4 KB page, so `llmx_copy_host` beside `llmx_copy` put 381 of the f32 module's 386 kernels 4 KB further on, with equal instructions.
  MEASURED on one MI50, Qwen3-0.6B Q8_0 at f16, a 5-token greedy prompt and 255 tokens of reply, 3 runs an arm, tok/s: the base 1208.9 and 484.7 (484 to 485), the kernel in the middle 1149.4 and 479.5 (470 to 480), the same kernel at the end of the file 1256.6 and 484.6 (484 to 485).
  With the kernel last every kernel of the base keeps its address, only `llmx_copy` and `llmx_copy_beside` differ in instructions, and the int16 modules are the base's bytes in all three. So a kernel a short reply never runs cost it 1.1% by its place alone; the kernel stands last.
- Beside another stream's computing kernel of 240 groups of 256 lanes a copy kernel waited for room: 5.9 ms for 8 MB either way against the engine's 0.64. Beside one that reads memory 32 groups matched the engine. So a copy on the stream beside stays the engine's.
- The polling lasts as long as the work: 1, 4, 16, 64 and 250 ms of work cost the engine's copy 1.1, 4.1, 16.5, 65.8 and 256 ms of processor time, the kernel's 0.03, 0.1, 0.4, 1.8 and 7.3, most of it the bench's own.
- 1024 groups of 256 lanes, as `llmx_copy` runs, took 138 us at 517 KB and 1829 at 8 MB to the host.
- Beside six copies of 8 MB on another stream, computing work of 1256 us took 1255 with the engine and 1258 with the kernel to the host, 1261 and 1265 from it; work that reads memory went from 1396 us to 1424 and 1416 to the host, and from 1398 to 1566 and 1498 from it.
- The engine keeps 0.6 to 1.04 processor cores busy while it waits, the kernel 0.1, most of it the bench's own polling.
- On an idle stream beside another stream's work the engine burns nothing and is faster below 1 MB (71 against 167 us at 517 KB to the host), so it keeps those copies.
- Behind an event wait for 4 ms of another stream's work, the copy a stream beside makes, the engine and the kernel both keep 0.87 to 0.99 of a processor busy (renderD132, 40 rounds, twice). From the work's end the copy to the host ends 31.7 us later by the engine and 21.1 by the kernel at 32 KB, 102.6 and 99.2 at 1 MB, 617.6 and 634.6 at 8 MB; from the host 31.7 and 22.2, 102.1 and 92.2, 612.6 and 601.8.
- Engine copies between words our own kernels write and wait on, and waits on a second stream ahead of the copy, spin the same.

## The end of a DeepSeek reply token (2026-12-24, no gain in a model, not landed)

Branch steptime22/token-end 69805be8e, PR 2275, takes three pieces of a reply token outside the disk reads.
The inverse rope in place writes the integer twin the grouped product after it reads, so that launch goes; the read of the host's free memory runs beside the expert ring's reader; and `generate` takes a plain greedy step as a verify of no drafts, so the card picks the id.
On one MI50 the rope, gather and product together take 2.7% less at one row and 1.1% less at 744.
In a model none of it shows, on ROCm with equal text in every run:

| Model, MI50s, layout | prompt tok/s | reply tok/s |
|---|---:|---:|
| DeepSeek-V4.1-Flash-1214 MXFP4, 4, layers, 1858 + 128 tokens | 17.65 -> 17.77 | 5.71 -> 5.72 |
| Qwen3.8-27B Q8_0, 2, layers, 1901 + 256 tokens | 450.34 -> 450.33 | 22.07 -> 22.49 |
| Qwen3.8-27B Q8_0, 2, tensor width 2, 1901 + 256 tokens | 534.75 -> 532.79 | 40.30 -> 39.95 |

DeepSeek is the median of two runs an arm at int8, through `serve`, with PR 2303 in the second arm too; the 27B rows are the median of three at the default activation dtype, through `generate`, against a joined version that holds more than these pieces.
The rope's part is about 0.06 ms of a 175 ms token (calculated), and `serve` already picked the id on the card.
It is worth another look where a token is short, as a DeepSeek model whole on the cards would be, which was not measured.

## A copy to the card beside copies nobody waits for, by their part size (2026-12-22)

A wave of experts that is in memory goes to the card ahead of the wave before it, in parts, so that a copy somebody waits for stands behind little (`Backend::copy_behind`).
This is what the part's size does on one MI50 whose card has an engine for each direction: 60 landings of 1 MiB an arm, timed from the call to the word behind the bytes, beside 16 MiB queued in parts, two parts under way at most.
The build is 460a58696 with the sweep added to backend-rocm's `land`; a landing alone takes 94.7 us at the median.

| Part | Queued bytes alone, GB/s | Landing beside one part, us (added) | Landing beside a full queue, us (added) |
|---|---|---|---|
| 4 KiB | 0.07 | 94.4 (-0.3) | 102.8 (+8.1) |
| 16 KiB | 0.31 | 95.2 (+0.5) | 105.5 (+10.9) |
| 64 KiB | 1.22 | 97.2 (+2.5) | 111.1 (+16.4) |
| 256 KiB | 4.89 | 111.0 (+16.3) | 138.5 (+43.8) |
| 512 KiB | 9.26 | 130.6 (+35.9) | 173.4 (+78.7) |
| 1 MiB | 12.11 | 165.8 (+71.1) | 246.4 (+151.7) |

- 1 MiB stays. It is the only size here near the link's 13.8 GB/s, and it costs a landing at most two parts, 0.15 ms.
- Below 512 KiB the rate follows the size at one part each 54 us, which fits the 50 us between two looks of the thread that sends the next part (`core::wait_beside`), not the engine. Smaller parts would need more of them under way or more looks, and the wait they save is under 0.15 ms a landing.
- A slot of 17 MiB on its way back to the host costs a landing 2.5 us (97.2 us), as the other direction has an engine of its own. With one engine for both, the landing would stand behind the whole slot, 1.3 ms by calculation at 13.9 GB/s; no such card was measured.
- These are copy times. They say nothing of tokens a second.

## Freed memory on cards that map each other's memory (2026-12-23)

Two MI50s with HIP alone, no llmx: written buffers freed with `hipFree`, then `hipMemGetInfo` read, or the same size asked for again on a card filled up to 118 to 182 MiB; six tries an arm, ranges over the tries.

| Dropped | No peer access: counted after, ms | With peer access: counted after, ms | Allocated again at once with peer access |
|---|---|---|---|
| 256 MiB | at once | 1.1 to 2.3 | refused in 5 of 6 |
| 1 GiB | at once | 1.1 to 3.0, once at once | refused in 5 of 6 |
| 4 GiB | at once | 1.5 to 2.4 | refused in 6 of 6 |
| 12 GiB | at once | 2.1 to 2.9, once at once | refused in 6 of 6 |
| 12 GiB in 96 buffers | at once | 0.5 to 2.6 for the last | never refused |

- The delay does not grow with the size, so right after a model is dropped the figure can miss all of it. A build that ran short and is made again reads it there (`place_built`), and by the code would cut its expert slots by up to the model's bytes; no such run was made.
- A buffer under 2 MiB may share its pages with others, and dropped beside a live one it then gives nothing back. HIP alone showed this up to 1 MiB only: from 1 MiB + 4 B on every buffer dropped came back, with peer access and without. In backend-rocm's full run on two MI50s, with a build that waited for them, 1 MiB + 4 B came back in 0 of 8 drops, 1 MiB + 64 KiB and 1.5 MiB in 1 of 8, and 2 MiB, 2 MiB + 4 B and 3 MiB in 8 of 8, within 3 ms. In two full runs of the build that does not wait for them, the reading at once after the drop had risen in 8 of 8 drops at 1 MiB + 4 B and 1.5 MiB, in 1 of 8 at 1 MiB + 64 KiB and in none at 1 MiB. Why these runs differ was not measured, so a reading can be short by a few such buffers. So the wait counts buffers of 2 MiB and more alone (`Graves::own_pages`); counting the smaller ones made each such reading wait the full 100 ms.
- `Graves::counted` waits for the figure after a free, in `memory_available` and before a refused allocation is tried once more, once a group of the process has mapped memory (`memory_mapped`).
- MEASURED on one R9700 under Windows (ROCm, 24 Dec), with a build that waited without any mapping: a buffer of 2 MiB, 2 MiB + 4 B or 3 MiB dropped came back in 0 of 8 drops, so each reading waited its full 100 ms for nothing. Why the figure stays was not measured; groups are refused there, so nothing waits now.
- On a full card an allocation that needs memory just freed takes about 40 ms a GiB, with peer access or without (10 ms for 256 MiB, 0.51 to 0.56 s for 12 GiB). Free memory elsewhere on the card avoids it; the cause was not measured.
- MEASURED with llmx, Qwen3.5-9B Q4_K_M at int8 on two MI50s at tensor width 2 (ROCm), a prompt of 17858 tokens and 256 greedy tokens after it, the base e7f868eaa beside this change on it, five runs an arm in turn, the first of each left out, median tok/s: prompt 2281.7 -> 2279.2 (2269.9 to 2282.4 against 2273.9 to 2282.7), reply 145.4 -> 145.3 (145.3 to 145.7 against 145.1 to 145.6). The ids of all ten runs are equal and no wait ran out. The build is ea8936201, before `Graves::figure` was added, which costs an allocation of 2 MiB or more two short locks.

## Reply rows' twin addresses (2026-12-25, perf/reply-lane-reads)

Read from compiled code (AMD clang 22, gfx906 dot module, main e0b9b4593); no card has timed it yet, so this section states no speed.

- Issue 2543 counted scalar registers read back from vector lanes in the loops of the row builds of 2 to 16 columns.
  None of those reads is in a block loop: they stand in the row loop around it, most of them in the fold for a cluster narrower than the build's sums.
  `llmx_q4_k_routed8_g4` reads 11 at most on the way round one pair of rows of 2048 values, beside two block steps of 467 instructions each, so about 1% of the instructions (calculated), and no wait state is written behind one.
- Compile arms name what fills the lanes: with the stores' pointers and counts taken out no scalar register spills, with the columns' addresses taken out 5 of 13 are left, and without the column test nothing changes.
- The block loop's own surplus is the columns' 64-bit addresses: a twin and a scale address a column and run, summed with carries in vector registers, 71 of the 467 instructions.
- `k_rows` now places a column's twin block in 32 bits, so a load takes its base from scalar registers and one vector register (`GPU_ROW_TWIN32`); the products, their order and the sums are the same.
- `twin_place` gives every build the shortest loop, `call`, but where that costs the type at its columns a wave a SIMD it takes `column`, and where `column` does too, `wide`.
  No card has shown yet whether a lost wave costs more than the shorter loop saves; the card run times `call` in every build beside this rule, and if it is not slower the rule goes and `call` stays alone.
  - `call`: 32 bits from the call's first column, one vector register a column. Alone it takes a wave from 24 of the 369 builds.
  - `column`: the twin from the column's own scalar base, whose offset the columns share, the scale as in `call`. It keeps the wave of 18 of the 24: the 16-bit builds of Q1_0, Q2_0, Q4_0, Q4_1, Q5_0, Q5_1 and IQ4_NL at 8 columns, of Q3_K, IQ1_S, IQ2_S and IQ3_XXS at 4 and of IQ2_XS at 2, and the 8-bit ones of Q2_K, Q3_K and Q6_K at 8.
  - `wide`: main's 64-bit place, for the other 6: the 8-bit builds of Q1_0, Q2_0 and Q3_K at 2 columns and of Q2_0 at 1, and the 16-bit ones of Q6_K at 4.
- 359 of the module's 1030 symbols change: 329 builds take `call` and 30 `column`, and 10 more keep main's code as `wide`, since a type's dense and routed builds of a width and column count go together.
  Every changed one has a shorter block loop, 0.78 to 0.98 of main's and 0.89 at the median, none has fewer waves a SIMD than main, 45 have one or two more, and none gains scratch or a vector spill.
  Eighteen are longer as whole kernels, by at most 49 instructions (`llmx_q2_k_routed8_g8`, 3381 -> 3430), 15 of them builds that take `column`, and 31 keep more scalar registers in vector lanes; both stand outside the block loop.
- `call` in every build changes 369: the median block loop is 0.89 of main's too, three whole kernels are longer, by at most 24 instructions, and the 24 builds each hold one wave fewer (6 -> 5, 5 -> 4, 4 -> 3 or 3 -> 2).
- The way once round the row loop, counted for a row of one, two and four block steps, is shorter too in every Q4_K and MXFP4 build; a row of 2048 Q4_K values takes 499 -> 465 instructions at one column, 693 -> 631 at 2, 1050 -> 921 at 4 and 1732 -> 1512 at 8 (`llmx_q4_k_rows8_*`, two rows a way).
  Four IQ builds at 4 columns are longer at a single block step, by at most 26 instructions of 531 (`llmx_iq3_s_rows8_4`, `llmx_iq1_s_rows8_4`, `llmx_iq3_xxs_rows8_4` and, by one, `llmx_iq1_s_routed16_g4`), and all but the first, one instruction longer at two steps, are shorter from two.
  A row takes a single step up to 512 inputs for the IQ1, IQ2 and IQ3 types and up to 1024 for Q3_K (calculated from `row_cluster`), so those four are longer on IQ products of 512 inputs or fewer with 3 or 4 users, such as an expert's down or a hyper-connection's up of 256; Q3_K products 1024 wide, as in Qwen3-0.6B, are shorter at one step too.
- A lane that holds whole twin blocks (Q4_0, Q4_1, Q5_0 and Q5_1 outside their quarter form) keeps the pointers, since the offset took `llmx_q4_0_rows8_1` from 95 to 105 instructions.
- Every other target keeps its code: on gfx942 four builds grew and none was timed.

| Kernel | Block loop, instructions | Whole kernel | Vector registers | Scalar registers spilled to lanes |
|---|---|---|---|---|
| `llmx_q4_k_rows8_1` | 242 -> 225 | 691 -> 674 | 62 -> 62 | 0 -> 0 |
| `llmx_q4_k_rows8_2` | 311 -> 280 | 1020 -> 989 | 78 -> 72 | 0 -> 0 |
| `llmx_q4_k_rows8_4` | 450 -> 388 | 1894 -> 1806 | 85 -> 84 | 15 -> 8 |
| `llmx_q4_k_rows8_8` | 719 -> 609 | 3505 -> 3333 | 113 -> 109 | 42 -> 24 |
| `llmx_q4_k_rows8_16` | 1261 -> 1047 | 7020 -> 6512 | 172 -> 167 | 95 -> 44 |
| `llmx_q4_k_routed8` | 242 -> 225 | 884 -> 867 | 62 -> 62 | 0 -> 0 |
| `llmx_q4_k_routed8_g2` | 324 -> 283 | 1141 -> 1091 | 79 -> 73 | 1 -> 0 |
| `llmx_q4_k_routed8_g4` | 467 -> 392 | 2068 -> 1970 | 86 -> 82 | 14 -> 10 |
| `llmx_q4_k_routed8_g8` | 756 -> 611 | 3789 -> 3609 | 114 -> 110 | 33 -> 27 |
| `llmx_q4_kt_rows8_1` | 155 -> 141 | 607 -> 593 | 57 -> 57 | 0 -> 0 |
| `llmx_q4_kt_rows8_2` | 221 -> 194 | 933 -> 906 | 60 -> 56 | 0 -> 0 |
| `llmx_q4_kt_rows8_4` | 354 -> 314 | 1795 -> 1725 | 78 -> 77 | 12 -> 3 |
| `llmx_q4_kt_rows8_8` | 633 -> 535 | 3426 -> 3234 | 109 -> 115 | 38 -> 18 |
| `llmx_q4_kt_rows8_16` | 1173 -> 970 | 6815 -> 6420 | 122 -> 106 | 90 -> 39 |
| `llmx_mxfp4_rows8_1` | 162 -> 154 | 769 -> 761 | 58 -> 57 | 0 -> 0 |
| `llmx_mxfp4_rows8_2` | 196 -> 181 | 1204 -> 1188 | 63 -> 61 | 0 -> 0 |
| `llmx_mxfp4_rows8_4` | 262 -> 237 | 2591 -> 2547 | 75 -> 75 | 13 -> 9 |
| `llmx_mxfp4_rows8_8` | 395 -> 338 | 5166 -> 4968 | 123 -> 123 | 44 -> 19 |
| `llmx_mxfp4_rows8_16` | 670 -> 558 | 10368 -> 10167 | 129 -> 125 | 58 -> 40 |
| `llmx_mxfp4_routed8` | 162 -> 153 | 962 -> 953 | 58 -> 45 | 0 -> 0 |
| `llmx_mxfp4_routed8_g2` | 198 -> 184 | 1324 -> 1299 | 62 -> 62 | 3 -> 0 |
| `llmx_mxfp4_routed8_g4` | 264 -> 237 | 2770 -> 2718 | 80 -> 77 | 18 -> 12 |
| `llmx_mxfp4_routed8_g8` | 401 -> 341 | 5377 -> 5258 | 84 -> 82 | 29 -> 21 |

`call` in every build loses to the rule on one MI50, so the rule stays (measured, kernel time of a pass, three runs an arm in turned order, limit 1% set before the runs):

| Model, type, rows | main, us | the rule, us | `call`, us | `call` against the rule |
|---|---:|---:|---:|---:|
| Qwen3-0.6B Q3_K_M, f16, 4 | 7067 | 7057 | 7153 | +1.4% |
| Qwen3-0.6B Q3_K_M, f16, 8 | 10758 | 10452 | 10453 | 0.0% |
| Qwen3-0.6B Q3_K_M, int8, 8 | 8330 | 8261 | 8831 | +6.9% |
| Qwen3.6-35B-A3B Q4_K_M, f16, 4 | 21473 | 20893 | 20965 | +0.3% |
| Qwen3.6-35B-A3B Q4_K_M, int8, 8 | 24164 | 24048 | 24384 | +1.4% |

In `serve` on Qwen3.6-35B-A3B Q4_K_M at int8, 1, 2, 4 and 8 users reply at 134.3, 185.5, 213.9 and 247.0 tok/s on main, 133.2, 188.1, 220.2 and 250.6 with the rule, and 134.5, 187.7, 219.8 and 243.0 with `call`.

Not taken yet, each read only: a sub-block's scale and min without a branch (`k45_scale_min`) removes the 17 branches of the Q4_K and Q5_K block loops, and a second run's distance as a constant on the pointer takes the tile copies' loop at 8 columns from 535 to 490.

## The width of a held pass's mixer parts (2026-12-26, no gain that holds in a model, not landed)

Branch spark38/parts-g3 396f8d377c, PR 2541: where experts are read from their file, a held pass's mixers run in parts of 512 rows under expert steps of the whole chunk, and the arena rows that saves become expert slots, 6158 -> 6274 of them for DeepSeek-V4.1-Flash-1214.
The rule was set before the runs: the summed prompt time and the summed reply time are lower in both orders, and the reply after 1858 tokens is at most 1% slower in both.
DeepSeek-V4.1-Flash-1214 MXFP4 at int8, ROCm, four MI50s, one user, no drafter, experts read from the disk, 20 GB for the process, 584b2abf03 -> 396f8d377c, one pair an order, equal text in every run:

| prompt + reply, tokens | prompt tok/s, base first | prompt tok/s, change first | reply tok/s, base first | reply tok/s, change first |
|---|---|---|---|---|
| 311 + 256 | 7.77 -> 7.90 | 8.05 -> 8.10 | 5.99 -> 6.21 | 6.06 -> 6.36 |
| 783 + 128 | 12.24 -> 12.50 | 12.69 -> 12.65 | 4.51 -> 4.56 | 4.61 -> 4.59 |
| 1858 + 128 | 17.79 -> 17.99 | 19.28 -> 18.16 | 5.88 -> 5.85 | 6.10 -> 6.01 |
| summed time, s | 208.4 -> 205.3 | 196.7 -> 202.6 | 92.9 -> 91.2 | 91.0 -> 89.4 |

- Two lines of the rule fail: the summed prompt is 3.0% longer with the change first, and the reply after 1858 tokens is 0.5% and 1.5% slower.
  The summed reply is shorter in both orders, most of it in the 311-token text.
- The 1858-token prompt makes more expert reads in parts, 59209 -> 62098 and 59150 -> 62114, while the 311-token one makes fewer, 23674 -> 22828 and 23561 -> 22748; why was not found.
- A prompt of 20061 tokens, on the older pair ef8ae3c85b -> 5ada8b5ddc with 6 GB of experts in host memory, shows no gain: prompt 102.09 -> 101.91 and 99.98 -> 101.26 tok/s, reply 3.52 -> 3.49 and 3.46 -> 3.64, the arm that ran first ahead in both pairs.
- This judges this form on this setup and not the idea; several users, other models and other cards were not timed.
- A new try needs one of these: the 1858-token prompt's additional reads explained and gone, the further slots won without narrower mixers, or a machine where the slots gained are a larger share of the experts.

What the narrower mixers cost was measured with `bench -p 2048 --profile` on one MI50, ROCm, int8, everything on the card, at `--ubatch` 2048, 1024 and 512, which narrows the experts too; the kernels' device times tell the two apart.

| model | rows | prompt tok/s | mixers and the rest, ms | experts, ms |
|---|---|---|---|---|
| Qwen3.6-35B-A3B Q4_K_M | 2048 | 2726, 2721 | 497, 498 | 258, 259 |
| | 1024 | 2540, 2539 | 517, 518 | 297, 297 |
| | 512 | 2253, 2252 | 559, 559 | 366, 366 |
| DeepSeek-V4.1-Flash's 40 layers, 16 experts each, zero weights | 2048 | 532 | | |
| | 1024 | 525 | | |
| | 512 | 513 | | |

- The first model's 512 row is calculated: the profile timed 4096 of 4794 ops, 1749.81 of the 2048 tokens, and is scaled by that.
- Parts of 512 rows cost Qwen3.6-35B-A3B's mixers 61 ms for 2048 rows, 12 percent of them, or about 0.5 ms for each further part of a layer; DeepSeek's cost at most 1.2 ms each, its experts' narrower products included (calculated).
- The experts' narrower steps cost the first model 38 ms for 40 further steps and 107 ms for 120, 0.96 and 0.89 ms each (calculated).

## A block drafter beside experts read from the disk (2026-12-27, issue 2252, its memory is the cost, nothing landed)

DSpark's stages, 384 experts among them, stay on the head's card, so a DeepSeek-V4.1 run with the drafter keeps fewer of the trunk's experts on its cards.
DeepSeek-V4.1-Flash-1214 MXFP4 at int8, ROCm, four MI50s by layers, `serve`, one user, experts read from the disk, 20 GB for the process, one run an arm, equal text in both.
Both arms are one program, the unlanded 122c10372, which unlike main gives a model with a drafter the second runs of a reply's layers and held passes; the arm without the drafter was cut to the other's expert room, 5320 slots and 708 host frames against 5350 and 708.

| prompt + reply, tokens | prompt tok/s, drafter -> none, same room | reply tok/s, drafter -> none, same room |
|---|---|---|
| 311 + 256 | 7.74 -> 7.63 | 5.39 -> 5.49 |
| 783 + 128 | 11.70 -> 12.01 | 5.54 -> 5.52 |
| 1858 + 128 | 25.32 -> 25.22 | 5.84 -> 5.85 |
| summed time, s | 180.5 -> 179.6 | 91.9 -> 91.2 |

- The rule was set before the run: a reply more than 5% faster without the drafter in the same room would mean that drafting itself costs, and it is 1.9% at most.
  So in that program the drafter costs the room it takes and nothing else that shows.
- The drafter hardly drafted: 4 verifies in 245 steps of the first reply and none in the others, since a reply ran at 2.2 tok/s with its drafts and 5.4 without. It therefore gains nothing here either, and room given back could at best reach the speed of a start without it.
- Other processes read from the same disks throughout, 9.5% and 9.3% of the disks' reads in the two arms' 256-token replies and 4 to 48% in the 128-token ones, so the first row weighs most.
- No arm without the drafter and with its whole room ran on these texts, so the size of the loss was not measured here.
- On main at 5d58af305 the drafter has a second cost: `Model::plan_again` gives a model with a drafter no second runs and `drafts_by_parts` gives a block drafter no held rows (read in the code), so this split of the loss does not carry over to it.

Sharing the trunk's embedding table with the drafter (PR 2692, 5c29bb05bb -> f88184b53d) gives back 1.26 GiB of that room (calculated), 5656 -> 5726 experts on the cards, and was not taken.
The same model, cards and texts with the drafter in both arms, summed over the three texts, equal text in every run:

| pair | prompt, s | reply, s |
|---|---|---|
| first, base first | 236.8 -> 239.8 | 125.3 -> 122.6 |
| second, change first | 235.3 -> 236.7 | 145.9 -> 123.8, base disturbed, not counted |
| third, change first | 227.0 -> 238.7 | 121.9 -> 124.1 |
| fourth, base first | 226.7 -> 234.5 | 119.1 -> 120.5 |

The rule allowed 1% on the summed prompt time, and it is longer in every pair, 2.6% over the four; why was not measured.

## A repair behind the half tiles' loop (2026-12-26, issue 2768)

At int8 the half tiles form an output again whose row holds an input past binary16's range. That code never runs for ordinary rows, yet where it stands decides what the compiler makes of the loop before it.
Read from the compiled code of the half tiles alone, cut out of `int16.gpu`, against the same tiles without a repair: `llmx_f16_tile`, `llmx_f16_tile_tall` and `llmx_f8_e4m3_tile` on 13 ROCm targets (39 loops), and those with `llmx_bf16_tile` on 8 CUDA targets.

| Form | ROCm loops with the same opcodes | shorter | longer | CUDA stack frame |
|---|---|---|---|---|
| Repair inside the store loop | 24 | 5 | 10 | 64 or 128 bytes on sm_100 and sm_120 |
| Marks in the store loop, repair after it as a called function | 26 | 7 | 5 | 32 bytes for FP8, 128 for the tall tile on sm_100 and sm_120 |
| The same inline, row's grid pointer picked by selects, store loops unrolled (kept, on ROCm) | 27 | 12 | 0 | none, but FP8's loop changes |
| The same as a called function | not kept | | | none, 3 of 30 loops longer by 1 to 5 instructions |
| Marks before the first store, the repair called, the step count held in a register (kept, on CUDA) | not kept | | | none, 0 of 30 loops longer |
| No repair, the two store loops exchanged | 22 | 2 | 10 | none |

- Shorter and longer count the loop's vector instructions; a loop missing from a row differs in scalar instructions alone. They are all on RDNA3 and gfx12, whose pairs of instructions follow the register numbers the compiler happens to give; the last row shows that any edit after the loop moves them. gfx906, gfx908, gfx90a, gfx942, gfx950 and gfx1030 keep the opcodes in the kept form.
- VGPRs are equal in every row of the table on ROCm, with no spill and no scratch. SGPRs rise by 6 to 12 on gfx9 and by 1 to 8 on the others, which costs no wave: the VGPRs of these tiles bound the waves first (calculated).
- On CUDA (sm_70 to sm_120, 30 loops with BF16's) the kept form leaves 19 loops as long as without a repair and makes 11 shorter by 2 to 6 of 192 to 1101 instructions, with the same arithmetic, loads, stores and barriers in each. What falls is integer address arithmetic and moves, and some shifts and adds become `IMAD`. Registers rise by 2 and 5 for BF16 on sm_100 and sm_120 and nowhere else.
- What made CUDA's loops longer was read on sm_120: with the repair behind the loop ptxas read the row length and shifted it again on every step instead of keeping the step count. An empty `asm` on the count stops that, and marking before the first store takes back the 4 instructions on sm_90 and 1 on sm_70.
- One store function shared by the three tiles, their positions passed as lambdas, gave longer BF16 loops on sm_100 and sm_120 (3 and 4) and other code on every ROCm target, so each tile keeps its own store loops and shares `half_again` alone.
- No CUDA form has been timed.

Measured on one MI50, int8 prompts whose rows are all ordinary, over 2560 x 2560 weights, median ms of a launch over 4 rounds of 4 cells, main's kernels (92ca042bd) -> with the repair, from one host program at three places of the kernels in the module.
The last line pairs the two builds whose tall F16 and F8_E4M3 tiles start at the same address.

| Kernels' place | F16, 512 rows, run 1 | F16, run 2 | F8_E4M3, 512 rows, run 1 | F8_E4M3, run 2 | F16, 128 rows (`llmx_f16_tile`), run 2 |
|---|---|---|---|---|---|
| as built | 0.5025 -> 0.5030 | 0.4965 -> 0.4955 | 0.7680 -> 0.7725 | 0.7620 -> 0.7640 | 0.1900 -> 0.1885 |
| 4 KB of padding before them | 0.5030 -> 0.5030 | 0.4955 -> 0.4960 | 0.7690 -> 0.7720 | 0.7620 -> 0.7640 | 0.1910 -> 0.1885 |
| 10 KB | 0.5040 -> 0.5040 | 0.4955 -> 0.4960 | 0.7700 -> 0.7720 | 0.7620 -> 0.7660 | 0.1885 -> 0.1880 |
| same address | 0.5040 -> 0.5030 | 0.4955 -> 0.4960 | 0.7700 -> 0.7720 | 0.7620 -> 0.7640 | not at one address |

- F16 is level: -0.2 to +0.1%, inside main's own spread. The 128-row tile spreads 4% in main and shows no loss.
- F8_E4M3 is 0.3 to 0.6% slower at every place in both runs, and as much with the repair switched off (`TileCall::ranged` 0), so its changed code costs that and not a repair. In run 2 one place (0.766) stands above main's spread of 0.759 to 0.764.
- An ordinary launch right behind a repair launch took 9 to 10% longer over F16 and 8 to 9% over F8_E4M3 in both runs, about 0.06 ms. It is ONE launch: the second is level again (0.560, 0.502, 0.495 ms over F16, 0.830, 0.769, 0.766 over F8_E4M3).
  The repair is not its cause: main's kernels pay the same on the first launch after the host waited 41 ms for a queue of ordinary ones (0.574 to 0.577 and 0.828 to 0.833 ms), and a repair of 2.8 ms costs the next launch as much as one of 41 ms.
  It is close to a fixed time, 0.04 to 0.07 ms at 256 and at 512 rows, and the core clock reads about 1720 MHz through the repair, so neither that clock nor the kernel's code explains it. What is left is the start or the end of a launch after a long wait of the host; which of the two was not separated.
- After a pause of 41 ms with nothing on the card the first 10 to 18 launches are 15% slower, on main too: the core clock has fallen to about 922 MHz. A timing that lets the card stand still between launches measures that.

What a prompt pays when a row is past the range, same card and shape, main -> repair, three rounds:

| Rows past the range | F16 | F8_E4M3 |
|---|---|---|
| 1 | 0.497 -> 2.82 | 0.767 -> 3.34 |
| 8, one a tile | 0.495 -> 5.49 | 0.763 -> 9.66 |
| 512 | 0.495 -> 41.4 | 0.763 -> 47.8 |

- So each matrix product that meets such rows adds 2.3 ms for one row, up to 41 to 47 ms where all 512 are past the range.
- With rows past the range main's time buys infinite sums, so those rows are the price of a right answer and not a loss against main.
- An array indexed at run time after the loop (`acc[i][j]` in a store loop left rolled, a table of four pointers) puts the whole array on the stack on CUDA. Unrolled store loops and a pointer picked by selects take the frame away.

## The fused MoE step at f16 (2026-12-24, issue 2443)

One layer's decode step of Qwen3.6-35B-A3B's shape on one MI50, f16, 8 of 256 experts, a Q4_K gate and up, F32 router and row gate, cold picks over 4 layers of whole banks: the base's ops against the fused step's three launches, us, median of 3 rounds an arm (MEASURED).

| Rows | ff 512, Q4_K down | ff 512, Q6_K down | ff 256, Q4_K down | ff 256, Q6_K down |
|---|---|---|---|---|
| 1 | 93.5 to 63.8 | 112.4 to 74.8 | 76.5 to 57.5 | 88.5 to 56.2 |
| 8 | 355.9 to 307.2 | 438.6 to 370.4 | 219.6 to 229.0 | 258.0 to 226.8 |
| 40 | 1719.5 to 1521.9 | 1949.0 to 1728.4 | 951.1 to 1047.0 | 1121.0 to 1024.6 |
| 79 | 3281.3 to 3050.8 | 3764.7 to 3341.8 | 1714.7 to 2029.9 | 2122.7 to 1982.2 |

- At 512 values the fused step wins at every count below the break-even, so the row limit of the int8 step stays and holds at f16 with that dtype's break-even, 80 rows here.
- At 256 values a Q4_K down lost from 8 rows on. READ: a block of 256 Q4_K values has 8 lane units, and `down` gave each row a team of 16 lanes, so half of them ran idle, while a Q6_K block fills 16.
- `llmx_moe_step_down1_q4_k16` and `_q5_k16` are `down` with teams of 8 lanes and 16 output rows a block. Changing the team alone left 12172 bytes of code at 83 VGPRs; fixing the width, the one trip a lane and the typed shared row at compile time left 4316 bytes at 63 for Q4_K and 4628 at 67 for Q5_K, no spill or scratch (READ from the gfx906 object).
- With them the step wins at 256 values too. The 8-lane down at f0df8afac3 against the base's ops in the same run, one MI50, us (MEASURED):

  | Rows | Q4_K down | ratio | Q5_K down | ratio |
  |---|---|---|---|---|
  | 1 | 71.2 to 49.3 | 0.69 | 78.6 to 49.8 | 0.63 |
  | 8 | 219.7 to 162.4 | 0.74 | 242.3 to 174.6 | 0.72 |
  | 40 | 940.3 to 722.5 | 0.77 | 1002.6 to 779.5 | 0.78 |
  | 79 | 1707.9 to 1418.0 | 0.83 | 1791.5 to 1528.4 | 0.85 |

- In the model, Qwen3.6-35B-A3B Q4_K_M behind `serve` on one MI50 at f16, aaff718f9 against 6e3ab9a24, one user replies at 142.9 tok/s in place of 118.6, 8 users at 274.4 in place of 243.6, and one after a 16k prompt at 132.0 in place of 111.2 (MEASURED).
  On two MI50s at tensor width 2, 973a0546e against 1288ecf92, one user replies at 174.9 in place of 141.1, 8 users at 405.6 in place of 375.7, and one after a 16k prompt at 161.9 in place of 134.0 (MEASURED).
  Qwen4-35B-A3B Q4_K_M on one MI50, one user, 568 prompt and 256 reply tokens, aaff718f9 against 6e3ab9a24, six servers of 7 requests an arm in turn: 90.16 tok/s (86.88 to 90.46) in place of 79.66 (78.07 to 79.96) (MEASURED).
- A layer's step in the model saves about 36 us of the reply's time a token: 36.3 on Qwen4-35B-A3B, 12.527 to 11.073 ms a token over 40 layers in the 19 replies an arm that waited at most 2 ms for lookup rows, and 35.9 on Qwen3.6-35B-A3B, 8.432 to 6.998 ms (CALCULATED from the measured rates).
  The table above gives 29.7 us with a Q4_K down and 37.6 with a Q6_K one, 33.7 for the half and half of Qwen4's file, so the kernels alone explain most of it (CALCULATED).
- No other kernel changes (MEASURED, `tools/rocm_module_layout.py compare` as PR 2579 has it, against 1288ecf92): gfx906 gains the two 8-lane downs and the Q6_K one below, 200 of its kernels differ only in their distances to constants, and the other 12 targets have no difference.

### Two Q6_K blocks in the down projection (issue 2443)

- On one MI50 the block-int16 down reads the routed and the shared expert at 512 inputs in two chains.
- Fixing the width and the two clusters at compile time keeps the same reader and needs no copy of the weights.
- Widening the team from 16 to 32 lanes lost to this version in every case.

Median us of the down alone, 8 picks, Qwen3.6-35B-A3B Q4_K_M's layer 0 with synthetic activations, spread / shared routes; the control is the dynamic kernel at 6786308ad5 (MEASURED).

| Rows | Dynamic | Fixed | Fixed, wider team |
| ---: | ---: | ---: | ---: |
| 1 | 32.62 / 32.64 | 24.10 / 24.10 | 27.12 / 27.12 |
| 2 | 53.66 / 51.13 | 36.56 / 34.04 | 40.84 / 39.44 |
| 4 | 98.92 / 92.74 | 61.82 / 55.76 | 69.82 / 66.14 |
| 8 | 188.45 / 169.57 | 117.46 / 101.16 | 134.83 / 122.95 |

All 96 output checks matched, and a scalar replay matched the first spread case.
The fixed version won 640 of 640 pairs, with CPU activity flagged on all of them, disk on 83 and clocks on 31; all are included.

## The fused MoE step of Q8_0 experts at f16 (2026-12-26, issue 2869)

One layer's decode step of Qwen4-35B-A3B's shape on one MI50, f16, 8 of 256 experts, Q8_0 experts and shared expert, F32 router and row gate, cold picks over 4 layers of whole banks: the base's ops against the fused step's three launches, us, median of 3 rounds an arm (MEASURED at 63e9fcf581, host load 26).

| Rows | ff 256, base | 4 waves, 16 rows | 8 waves, 8 rows | 4 waves, 32 rows | ff 512, base | 4 waves, 16 rows | 8 waves, 8 rows | 4 waves, 32 rows |
|---|---|---|---|---|---|---|---|---|
| 1 | 72.9 | 51.2 | 53.4 | 52.3 | 98.7 | 75.6 | 77.8 | 75.1 |
| 2 | 108.9 | 73.5 | 78.4 | 75.9 | 159.6 | 120.0 | 125.0 | 125.6 |
| 4 | 148.3 | 116.4 | 128.1 | 117.0 | 251.7 | 209.7 | 220.9 | 209.9 |
| 8 | 235.9 | 220.9 | 239.6 | 223.6 | 445.6 | 406.6 | 439.1 | 391.1 |

- The arms are the waves of a gate and up block and the output rows of a down block (`kernels/shapes.h`, `kStepWalkWaves` and `kStepWalkDownRows`). The same three programs' int8 steps, whose kernels do not differ, stay within 1.2% of each other, so a smaller difference than that says nothing.
- 8 waves and 8 rows lose in every cell, and to the base at 8 rows of 256 values. 32 down rows win only at 8 rows of 512 values, by 3.8%, and lose 4.7% at 2.
- The next row's loads have to stay ahead of this row's dots. READ from the gfx906 object: without `schedule_barrier` after them the compiler moved them behind the dots, one row in flight a wave. With it a gate and up row is 8 loads and 24 dots, and its waits stop at `vmcnt(8)`, the next row's 8 loads still under way; a down row is 2 loads and 6 dots and stops at `vmcnt(2)`.
- The base's walk with the combine (`q8_0_walk_combine`) needs no such barrier. READ: the compiler issues the loads of the row two ahead right after a row's dots, so a whole row is under way at each of its waits.
- A choice between two pointers that both lie in the kernel's arguments became an indexed load from the stack: 40 bytes a lane, 8 stores at the start and 4 loads at the end of a gate and up block (READ). Adding the difference, as `row_of` does, avoids it: no stack and no spill at 65 registers (READ), and 2.5 to 4.9% off a step (the table below).

The same step at 1 to 39 rows, the last count the fused step takes at this shape, in four rounds an arm over one MI50 (MEASURED 2026-12-26, host load 20 to 24, us, medians, ranges within 2%).
"Stack" is the first table's 4 waves and 16 rows, "no stack" adds the difference as above and is the build that stays, "64 registers" also holds the gate and up block to four waves a SIMD, and "32 rows" is that build with 32 down rows a block.

| ff | Rows | base | stack | no stack | 64 registers | 64 registers, 32 rows |
|---|---|---|---|---|---|---|
| 256 | 1 | 72.9 | 51.5 | **49.8** | 52.4 | 53.3 |
| 256 | 2 | 109.0 | 73.5 | **71.5** | 75.6 | 77.9 |
| 256 | 4 | 148.6 | 116.8 | **112.3** | 124.8 | 125.0 |
| 256 | 8 | 233.9 | 222.0 | **211.1** | 232.4 | 235.4 |
| 256 | 12 | 347.4 | 313.6 | **298.8** | 326.7 | 336.6 |
| 256 | 16 | 432.4 | 407.6 | **387.7** | 422.5 | 421.4 |
| 256 | 24 | 629.8 | 603.7 | **574.8** | 622.7 | 601.3 |
| 256 | 32 | 807.0 | 801.9 | **763.1** | 826.4 | 792.5 |
| 256 | 39 | 984.7 | 973.0 | **926.2** | 1002.8 | 954.6 |
| 512 | 1 | 98.8 | 75.7 | **73.8** | 78.0 | 77.5 |
| 512 | 2 | 159.1 | 119.5 | **115.2** | 127.0 | 132.9 |
| 512 | 4 | 249.1 | 209.4 | **199.7** | 221.9 | 222.4 |
| 512 | 8 | 442.0 | 408.3 | **389.3** | 427.4 | 411.6 |
| 512 | 12 | 664.3 | 606.5 | **579.0** | 629.8 | 599.9 |
| 512 | 16 | 853.5 | 778.4 | **742.1** | 802.5 | 779.4 |
| 512 | 24 | 1258.7 | 1147.4 | **1093.1** | 1179.0 | 1133.3 |
| 512 | 32 | 1683.4 | 1546.7 | **1474.7** | 1586.0 | 1492.5 |
| 512 | 39 | 2016.2 | 1895.1 | **1809.2** | 1942.7 | 1816.0 |

- The build without the stack is the fastest arm in every cell and beats the base in every cell, by 32% at one row of 256 values down to 5% at 32, so the step needs no row limit of its own.
- Holding the block to 64 registers loses 5.2 to 11.1%. READ: one register too few makes the compiler spill 6 of them, 28 bytes a lane, and it reloads them inside the walk, which costs more than the fourth wave a SIMD gives.
- 32 down rows, timed here only beside those spills, win from 8 rows on at 512 values, by 2.9 to 6.5%, and from 24 rows on at 256, and lose at 2 rows.
- The int8 steps of the four programs, whose kernels do not differ, stay within 0.6% of each other at the median.

32 down rows a block without the spills, against the build that stays (MEASURED 2026-12-26, one MI50, four rounds an arm, us, medians, host load 23):

| Rows | ff 256, 16 rows | ff 256, 32 rows | ff 512, 16 rows | ff 512, 32 rows |
|---|---|---|---|---|
| 1 | 49.8 | 50.3 | 73.9 | 73.4 |
| 2 | 71.7 | 73.7 | 115.3 | 121.5 |
| 4 | 112.3 | 112.8 | 199.6 | 200.4 |
| 8 | 211.8 | 214.9 | 389.6 | 372.9 |
| 12 | 298.4 | 308.6 | 578.6 | 548.0 |
| 16 | 386.2 | 384.8 | 739.1 | 715.2 |
| 24 | 572.3 | 550.0 | 1089.1 | 1042.2 |
| 32 | 758.1 | 721.8 | 1471.8 | 1376.2 |
| 39 | 922.9 | 870.6 | 1802.2 | 1674.3 |

- They win from 8 rows of 512 values and 16 rows of 256 on, and lose 5% at 2 rows of 512, so they need a row limit.

The same 32 down rows behind that row limit, step alone, against the build that stays (issue 2996, PR 3003, closed without landing; MEASURED 2026-12-27 and 2026-12-28, one MI50, f16, af5ce6fc06, 8 processes an arm over 8 places of the module, experts drawn freely, us, means):

| Rows | ff 256, 16 rows | ff 256, limit | Change | ff 512, 16 rows | ff 512, limit | Change |
|---|---|---|---|---|---|---|
| 1 | 49.60 | 49.56 | same code | 74.36 | 74.45 | same code |
| 2 | 71.62 | 71.33 | same code | 115.00 | 115.14 | same code |
| 4 | 112.58 | 112.84 | same code | 201.16 | 201.21 | same code |
| 8 | 213.19 | 213.10 | same code | 392.29 | 376.32 | -4.1% |
| 12 | 301.44 | 301.54 | same code | 581.44 | 552.26 | -5.0% |
| 16 | 391.54 | 388.50 | -0.8% | 742.74 | 718.16 | -3.3% |
| 24 | 576.95 | 555.00 | -3.8% | 1100.20 | 1050.49 | -4.5% |
| 32 | 766.60 | 731.51 | -4.6% | 1481.90 | 1385.08 | -6.5% |
| 39 | 929.29 | 878.01 | -5.5% | 1815.14 | 1683.70 | -7.2% |

- Where the rows share more experts, the new builds take 2.4 to 4.7% off the step.
- **It does not land, by the rule written before the runs.** One of the 14 cells whose kernels have the same machine code in both programs, 256 values and 4 rows with experts shared between the rows, read +1.10% in the first run and +0.13% in the repeat; pooled that is +0.61%, 93.54 -> 94.11 us, over the limit of +0.5%.
- **That reading is scatter, by all that was measured.** Over the same-code cells the change reads +0.11% with a standard error of 0.07 in these runs, and -0.00% with 0.04 in 48 pairs of processes over 24 places. The same program at the same place differs from itself by 0.3 to 1.0% (rms) and at most 2.2%. The cell that stopped it is not one of the 7 cells of those 48 pairs, whose experts are all drawn freely: it has 8 pairs, which scatter by 0.72% (sd) each.
- **Not explained:** the repeat alone has a shift. Over its 14 same-code cells the change reads +0.24% with a standard error of 0.03, and the old program with its kernels one page up reads +0.39% with 0.05. The old program shows it too, so it is no loss of the change's code, and the errors taken over pairs of one session are too small.
- The two new kernels move every other kernel of the module up one page. The place has a small part in a cell's time, 0.1 to 0.6% (sd, calculated from how a place repeats in both programs), of either sign: against the old program at the new addresses the change reads -0.01% with a standard error of 0.05. So a module of their own, which would keep the other kernels' addresses, repairs nothing the runs show.
- **What is given up is small and was never timed in a model.** Without drafts, 1 to 8 users launch none of the new builds: 8 users in a layer split of two are two passes of 4 rows. With drafts a pass has several rows a user, so one user with 7 drafts has passes of 8 rows, which take the new build at 512 values; how often was not counted. The estimate for 16 users without drafts in a layer split is 1 to 2% of the reply rate, for 16 at tensor width 2 about 1% at most and for 24 to 32 there 2 to 3% (CALCULATED from the table with guessed pass times).
- A later candidate starts with a count of the rows a pass holds in `serve`, with drafts and without, then a timing there at 16 to 32 users (issue 3551). It judges the same-code cells pooled, with the visits a difference under 1% needs (How many visits a kernel timing under 1% needs, above), since the largest of 14 single cells is over a limit of 0.5% by chance too often.

Whether a step gains when its kernels never share their low 15 address bits, one row of h, step alone (MEASURED 2026-12-27, one MI50, af5ce6fc06, 12 processes an arm over 4 places, us, means):

| Step | Kernels on the same low 15 bits in the product (calculated) | Product, 4 places | No overlap, 4 places | Gain | Standard error |
|---|---|---|---|---|---|
| Q8_0 int8, ff 256 | up and down | 50.15 | 49.82 | +0.66% | 0.25 |
| Q4_K int8, ff 256 | up and down, route and up | 44.31 | 44.02 | +0.66% | 0.50 |
| Q4_K f16, ff 256 | route and down | 49.95 | 49.72 | +0.47% | 0.60 |
| Q8_0 f16, ff 512 | route and down | 74.47 | 74.12 | +0.47% | 0.39 |
| Q8_0 f16, ff 256, the control | none | 49.73 | 49.39 | +0.67% | 0.62 |

- The rule written before the run asked for 0.5% and three standard errors in one step, and no step has them, so the build places no step kernels.
- The control, which has no overlap to lose, reads as high as the steps that have one, so what is left is not the overlap's.

The whole model, Qwen4-35B-A3B Q8_0 through `serve` at f16 and tensor width 2 on two MI50s, 500-token prompts, 256-token replies, greedy (MEASURED 2026-12-26, four servers an arm in turn, medians, all users together, texts equal):

| Users | Prompt tok/s, base | Prompt tok/s, step | Reply tok/s, base | Reply tok/s, step | Saved a layer and pass, us (calculated from the replies) | The same from the table above, ff 256, us |
|---|---|---|---|---|---|---|
| 1 | 1741.2 | 1745.2 | 97.3 | **107.5** | 24.4 | 23.1 |
| 2 | 1545.3 | 1551.6 | 147.7 | **166.6** | 38.4 | 37.5 |
| 4 | 1161.6 | 1165.3 | 239.4 | **267.0** | 43.2 | 36.3 |
| 8 | 948.7 | 943.0 | 324.6 | **350.4** | 45.4 | 22.8 |
| 1, 17458-token prompt | 1811.2 | 1814.5 | 90.9 | **100.7** | 26.8 | 23.1 |

- One and two users gain what the step alone saves. Four and eight save more than the step alone, eight twice as much, and the run kept no record of its passes, so the cause is not known.

## What --profile costs on each Vulkan queue (2026-12-26, issue 3077)

`bench --profile` writes a timestamp before and after every launch for the whole run, so its tok/s carry the stamps.
On an MI50 under RADV they cost about ten times as much on the compute family's queue as on the graphics family's, and a reply has 277 launches a token on Qwen3-0.6B and 346 on Qwen3-8B.
Two timed starts of issue 3077 whose queue plan (docs/VULKAN.md, Queue plan) kept the compute family read 17% slower for that reason; without `--profile` every plan replies at the same rate.

MEASURED: each plan forced by a diagnostic build (70a8f23d6 and its parent a607b6cb7 on main f4275474b, neither in the tree), default clocks, `bench -p 512`, 128 reply tokens (64 for 8B), four starts an arm in turned order (three for 8B), medians, one MI50 a table half (renderD136 for Q8_0, renderD135 for FP8), rig runs slowproc1/c and slowproc1/fp8c:

| Model, at f16 | plan | reply tok/s, plain | reply tok/s, `--profile` | prompt tok/s, plain | `rms_norm_rows`, ms |
|---|---|---|---|---|---|
| Qwen3-0.6B Q8_0 | graphics family, matched | 371.5 [370.3, 372.3] | 359.5 [359.1, 359.8] | 9027 | 30.8 |
| | compute family, full | 371.0 [369.7, 371.1] | 282.9 [282.7, 283.2] | 8979 | 54.5 |
| | compute family, matched | 370.8 [370.6, 371.4] | 282.7 [282.5, 282.9] | 8968 | 54.8 |
| Qwen3-0.6B-FP8 | graphics family, matched | 267.2 [266.4, 267.4] | 260.7 [260.5, 261.6] | 4106 | 30.8 |
| | compute family, full | 266.2 [266.0, 266.9] | 217.8 [217.4, 218.3] | 4095 | 54.5 |
| | compute family, matched | 267.1 [266.1, 267.5] | 217.5 [217.4, 218.1] | 4099 | 54.8 |
| Qwen3-8B Q8_0 | graphics family, matched | 76.5 [76.4, 76.5] | 75.8 [75.6, 75.8] | 860 | 22.5 |
| | compute family, full | 76.2 [76.0, 76.3] | 70.5 [70.4, 70.5] | 858 | 37.9 |

- CALCULATED from the reply rates, the stamps of a launch cost 3.01 to 3.08 us on the compute family and 0.32 to 0.35 us on the graphics family, the same over the three models.
- The plain rates agree with the single-card table of 2026-11-02, which has both queues level on Qwen3-0.6B Q8_0 (docs/STATUS-2026-11.md).
- A tensor group or a layer split was not measured here.
  The graphics family's gain on two by two cards stands as it was recorded: Qwen3.8-Flash-Next UD-Q4_K_XL at int8 on four MI50s, 52.06 and 51.99 -> 55.34 and 55.62 tok/s (docs/STATUS-2026-11.md, The Vulkan queue family and barrier form chosen per device by a startup probe).

**The probe's readings.** Its mixed ratio for the graphics family depends on the clock: about 0.73 at the idle clock of 926 MHz and 0.62 to 0.65 once the card has clocked up, which happens 30 to 45 ms after the probe begins, about when it ends.
A chain that runs on the other side of a clock step from the ones it is compared with reads up to 1.0, for one rep of about 3 ms.
Over 266 starts on renderD131 and renderD136 (40 reps each) the median the probe uses read 0.609 to 0.736, and 4 of 10640 single reps passed 0.82, none twice in a row.
The readings of 0.830 and 0.832 of the two starts did not come back, so what held them there is not known.

**Past figures.** Until the queue plan landed (a70a2fa9f, November 2026) an MI50 ran on the compute family, so profiles from before it carry about 3 us a launch; no record names its queue, so this is READ from the dates.

| Record | What the stamps do to it |
|---|---|
| docs/STATUS-2026-10.md, ROCm decode products (2026-10-30) | Vulkan's small kernels, "about 2.0 ms a token" and a norm of 0.71 ms, are too high; how far ROCm's 2.4 ms is behind them is not known until the cost of ROCm's own profile is measured |
| docs/STATUS-2026-10.md, IQ4_XS and IQ4_NL decode profile (2026-10-20) | the row product's share of 76 to 77% is too low |
| docs/STATUS-2026-10.md, Grouped RMSNorm in slices and Expert routing by slot count (2026-10-25) | both arms have the same launches, so the savings in ms stand and the ratios are larger than they say |
| docs/STATUS-2026-09.md, Layer split phase 3, 32-row decode shares | the shares of the small kernels are somewhat high |
| docs/STATUS-2026-10.md, The serving rework, step 0, the replay's default prices (2026-10-27), which `tests/server_passes.cpp` still takes as input | the profile names a kernel as Vulkan does, so its decode step of 12.0 to 13.1 ms and the fixed 46 ms of a chunk pass are too high by about 3 us a launch; the record gives no launch count, so by how much is not known, and only the replays use these prices |
| prompt tiles and `delta_rule` over a prompt, all dates | launches of 100 us and more, so 3% at most |
| MI50 records after the queue plan | 0.3 us a launch, unless a start kept the compute family; docs/STATUS-2026-11.md, Vulkan decode attention takes exact head-group builds, compares tok/s under `--profile` and names no queue |
| The pipeline switch row of this page, 3.1 to 3.2 us on the compute-only queue | plain replies, which change pipelines on most launches, do not show such a cost; whether stamps are in that figure is not known |
| Radeon VII and R9700 | other drivers, their stamps not measured; a Radeon VII keeps the compute family on most starts |

A `bench --profile` prints its queue in the `queue:` line: compare two runs only where it is the same, and take tok/s from runs without the flag.

## Bodies for the sparse values tiles without scratch on one MI50 (2026-12-26, null result, issue 2530)

`llmx_sparse_values_tile` and `llmx_sparse_values_tile_terms` hold 24 bytes of scratch a lane on gfx906, `llmx_sparse_values_tile32` 20 and `llmx_sparse_values_tile32_terms` none.
Only DeepSeek-V4.1-Flash and its drafters launch them, from 8 rows a call on.
Each body below replaced the staging of `sparse_values_tile` alone, in a whole F32 module with the product's flags at 92ca042bd, whose tile code is main's, and gave main's bits in all 34 cells.

- split stores the scores before it decodes, and holds one read's 8 values at a time.
- reg keeps the loop over an F32 row's 8 values rolled.
- direct reads a whole F32 row's 8 columns as plain loads.
- splitdirect is split and direct together, and mix is split with direct's read in the 32-head builds alone.
- Two removal arms, whose outputs are wrong by design, size the parts: nofb leaves the read of F32 rows out, and nodec also stages the stored bytes in place of their decoded values.

MEASURED, us a launch on one MI50 (gfx906, ROCm), medians of 11 rounds with the arms in turn, heads 512 wide.
Native rows are 128 window rows in FP8 and 512 pooled rows in FP4, the F32 cells hold the same 640 rows in F32, the tail is 16 F32 rows after 640 native ones, and the gated cells are 16 F32 rows alone.
A second pass gave each figure again within 2%, those with a gate within 5%.

| Cell, heads x rows | main | split | reg | direct | splitdirect | mix | nofb | nodec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| native, 64 x 8 | 183.7 | 178.4 | 175.4 | 174.3 | 173.4 | 178.3 | 171.0 | 162.7 |
| native, 64 x 32 | 386.1 | 379.1 | 369.9 | 369.7 | 371.4 | 379.2 | 364.0 | 342.3 |
| native, 64 x 128 | 1052.3 | 1031.3 | 1015.5 | 1015.9 | 1023.7 | 1030.5 | 1004.9 | 934.2 |
| native, 32 x 8 | 198.2 | 192.2 | 196.2 | 199.0 | 197.0 | 196.9 | 193.0 | 167.6 |
| native, 32 x 32 | 284.7 | 275.3 | 282.2 | 282.4 | 279.5 | 279.9 | 277.4 | 252.1 |
| native, 32 x 128 | 710.3 | 690.9 | 704.8 | 710.2 | 705.2 | 704.7 | 692.9 | 623.3 |
| F32, 64 x 8 | 212.7 | 212.7 | 248.1 | 167.4 | 168.1 | 212.9 | 140.0 | 142.1 |
| F32, 64 x 128 | 1449.4 | 1300.5 | 1756.2 | 952.8 | 964.3 | 1300.3 | 844.5 | 835.9 |
| F32, 32 x 8 | 271.1 | 267.5 | 348.1 | 197.0 | 193.5 | 193.5 | 147.5 | 145.2 |
| F32, 32 x 128 | 1209.2 | 900.9 | 1576.8 | 658.9 | 641.6 | 637.9 | 543.4 | 533.8 |
| native and F32 tail, 64 x 8 | 194.9 | 194.3 | 184.6 | 180.2 | 183.4 | 192.8 | 177.9 | 167.9 |
| native and F32 tail, 64 x 32 | 413.7 | 412.2 | 396.6 | 387.9 | 391.9 | 408.8 | 380.3 | 355.5 |
| F32 with a gate, 64 x 8 | 39.8 | 39.6 | 41.4 | 37.5 | 37.7 | 40.0 | 36.3 | 36.2 |
| F32 with a gate, 64 x 32 | 97.3 | 95.5 | 97.6 | 91.4 | 93.6 | 93.9 | 90.6 | 92.7 |

| Scratch a lane on gfx906, bytes | main | split | direct | splitdirect | mix |
|---|---:|---:|---:|---:|---:|
| `llmx_sparse_values_tile` | 24 | 0 | 8 | 8 | 0 |
| `llmx_sparse_values_tile_terms` | 24 | 0 | 8 | 8 | 0 |
| `llmx_sparse_values_tile32` | 20 | 12 | 0 | 0 | 0 |
| `llmx_sparse_values_tile32_terms` | 0 | 0 | 0 | 0 | 0 |

**Verdict.** The rule, frozen before the first timing, takes a body only if no cell is slower than the spread of two controls over all cells, main timed twice and main at other addresses, and every native cell of 64 and 32 heads is faster than that spread, in both passes.
No body is taken, and none is timed again for the native rows.
The spread was 0.964 to 1.009 of main in one pass and 0.969 to 1.024 in the other, its lower edge set by main at another address in one cell, F32 with a gate at 64 heads and 32 rows.
splitdirect took 0.944 to 0.996 of main's time in the native cells of 64 and 32 heads and mix 0.971 to 0.995, so neither passes that edge everywhere, and neither is slower than the spread in any cell.
In the native cells alone the controls stay within 0.3% of main, so the small savings are probably real; the rule was not written to take them.

**What limits the native rows.** The scratch does not: in `llmx_sparse_values_tile32` all of it is written before the loop over the kept rows, and mix, which holds none, saves 0.5 to 2.9%.
The two parts these bodies touch are small: leaving the F32 read out saves 2 to 7% of the kernel, and leaving out the decoding as well 11 to 15%, so the decoding is 4 to 7% at 64 heads and 9 to 13% at 32 (CALCULATED from the two arms).
The other 85 to 89% is the scores' exponentials, the shared-memory staging and the products; no arm removed one of those, so which of them limits the kernel is not known.

**What another try needs.** DeepSeek-V4.1-Flash cut to 20 layers reads a 744-token prompt at 493 tok/s on one MI50, so 128 rows take about 260 ms.
CALCULATED for 20 launches of 64 heads by 128 rows, as if every layer read all 640 rows: the kernel takes 21 ms of those, splitdirect would save 0.6 ms, and a body with no decoding and no F32 read at all 2.4 ms, under 1% of the prompt's time.
So a new body pays only if it cuts the staging or the products, and an arm that removes each of them comes first.

**The F32 rows.** direct's read takes a fifth to nearly a half off the cells of F32 rows alone without a gate, and 6 to 8% off those with a gate or with native rows before the F32 ones, seen after the fact and not claimed by the rule.
READ from the code, F32 rows reach these kernels in two ways.
- A cache of F32 rows needs `--cache-type-k f32 --cache-type-v f32`: the model's cache is `native` unless both flags say otherwise, f16 is refused, and nothing falls back to F32.
  Its outputs are `native`'s, its rows are larger, and main's kernel already takes 1052.3 us on native rows where it takes 1449.4 on F32 ones, so whoever wants the speed leaves the flags out.
- The DFly2 drafter reads its block's keys in F32 at the default cache type, as a tail in its 3 stages and with a gate in each correction pass.
  A block is 6 rows, so one request takes the few-row kernels, and the tiles run only where two or more requests draft at once; a tensor group refuses that drafter, so the 32-head builds never see those calls.
  CALCULATED at 32 rows, splitdirect would save at most 3 x 21.8 us in the stages and 5 x 3.7 us in the corrections, under 0.1 ms a drafted pass, where a plain pass takes about 37 ms (26.7 tok/s on ten MI50s): no tok/s run can show it.

Another try on the F32 rows pays if a model that llmx serves by default keeps F32 rows for these kernels.

## How many graph runs a ROCm device keeps (2026-12-23, kept at 64, issue 2105)

The question: `serve` builds a graph exec about once in 21 runs on Qwen3-0.6B, so would keeping more than `kRuns` (64) execs make it faster?
It would not: with 256 kept, the builds fall by 62% and the tok/s stay where they are, so the bound stays.

Measured on one MI50 under ROCm, 1d8771f2d2 with a count of the runs and the bound taken from the environment, `serve` with its defaults and `tools/server_load.py` at 1, 4 and 8 users: 24 requests a level of 64 to 1024 prompt tokens and 128-token replies, greedy, each level twice.
One server a row, started in the order of the table, so the arms were not turned.
Reply tok/s are all users together, the mean of the two rounds; the seconds are the six rounds' sum without the warm-up, which the counts include.

| Model | Kept | Runs | Found | Built | Evicted | Build ms | Seconds | 1 user | 4 users | 8 users |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B Q8_0 | 64 | 44160 | 38978 | 2116 | 2052 | 830 | 33.8 | 365.9 | 671.3 | 779.4 |
| Qwen3-0.6B Q8_0 | 128 | 44225 | 39791 | 1857 | 1729 | 746 | 33.9 | 365.7 | 671.7 | 770.3 |
| Qwen3-0.6B Q8_0 | 256 | 44200 | 42346 | 796 | 540 | 321 | 33.7 | 367.9 | 674.8 | 776.0 |
| Qwen3.5-9B Q4_K_M | 64 | 56108 | 54123 | 897 | 833 | 318 | 249.9 | 60.9 | 82.4 | 82.6 |
| Qwen3.5-9B Q4_K_M | 128 | 56097 | 54363 | 798 | 670 | 346 | 250.4 | 60.9 | 82.0 | 82.5 |
| Qwen3.5-9B Q4_K_M | 256 | 56536 | 55468 | 507 | 251 | 189 | 250.0 | 60.9 | 82.1 | 82.9 |

- The runs neither found nor built were seen for the first time or not admitted by a full cache, and launched without an exec.
- Building takes 2.5% of the time on the 0.6B and 0.1% on the 9B (calculated, an upper bound, since the build time includes the warm-up's).
- 256 kept save 0.5 s of building on the 0.6B, but the six rounds end only 0.1 s sooner, and two rounds of one level differ by up to 1.4%.
- The evictions come from more than 64 different runs coming back: with 256 kept they fall from 2052 to 540.
- 256 execs would hold 512 MiB of device memory in place of 128 (calculated, 2 MiB an exec).

## MXFP4 experts in planar fours on gfx906 (2026-12-25, perf/nemochonk-exact on main e0b9b4593)

The file's MXFP4 row is a chain of 17-byte blocks, 16 nibble bytes and a scale, so a reader shifts every word into place.
The pack puts four rows' blocks side by side in 272 bytes, 256 nibble bytes and then 16 scales, in the same number of bytes, and every nibble word is aligned (docs/src/backends-gpu.md).
Every figure is READ from the compiled code of the gfx906 dot module unless it is marked.

| Kernel | Instructions per four-way dot, file rows | Planar fours |
|---|---:|---:|
| prompt stream, groups up to 8 rows | 3.69 | 3.36 |
| prompt stream, up to 16 | 3.25 | 2.67 |
| prompt stream, up to 32 | 2.87 | 2.55 |
| prompt tile | 1.95 | 1.91 |
| one decode row (`llmx_mxfp4_quad_routed8`, `llmx_mxfp4p_quad_routed8`) | 12.3 (197 a step) | 11.5 (184 a step) |
| two decode rows of one expert (`llmx_mxfp4p_quad_g2`) | | 7.1 (227 a step) |
| four decode rows of one expert (`llmx_mxfp4p_quad_g4`) | | 5.0 (317 a step) |

- A whole pair of output rows at 768 inputs takes 573 instructions against the file rows' 605 (CALCULATED from the loops).
  The first planar reader took 631: it worked out a bank and an address for each of the two rows.
  Banks hold multiples of four rows and a pair starts at an even one, so one bank and one address serve both.
- The grouped readers load an expert's weights once for all their entries: a step has 4 weight loads at one, two and four entries.
  Their cost is registers and shared memory: 59 VGPRs and 4608 bytes for one entry, 121 and 9216 for two, 104 and 18432 for four.
  A SIMD then holds 4 waves of the first and 2 of the other two (CALCULATED), which is the first place to look if many users decode slower.
- There is no reader for eight entries: main takes its own above 4 entries an expert on average, which 10 picks of 512 experts reach past 200 rows (CALCULATED).
- None of the readers has scratch or a spilled vector register.
  In the plain module the stream of 32 rows held 72 bytes of scratch at first, 17 stores a load and 4 loads a block in its hot loop: with 32 entries the compiler left the loop over a load's four blocks rolled, and words indexed by the loop's counter became an array in memory.
  Picking the words by compares inside a lambda that reads them by reference changed nothing, with the elements named or their values taken: the compiler simplifies that lambda before it inlines it and folds the choice back into one load at a chosen address.
  Choosing among values already loaded at fixed places keeps them in registers, and the choice folds away where the loop is unrolled.
  The streams keep scalars in vector lanes inside their loops, 32, 45 and 30 of them for 8, 16 and 32 rows, where the file rows' streams keep 48, 40 and 60.
- MEASURED (2026-12-26), Nano MXFP4 at int8 on four MI50s at tensor width 4, `llmx serve`, exact numerics, 256 + 128 tokens unless a prompt length is named, two starts a program in mirrored order, median tok/s of main 92ca042bd, of 660f94051 without the pack's mark and of 660f94051:

  | Cell | main | without the pack | with it |
  |---|---:|---:|---:|
  | 1 user, prompt | 713.2 | 753.7 | 769.1 |
  | 1 user, reply | 77.6 | 83.7 | 83.8 |
  | 2048-token prompt | 827.7 | 871.3 | 877.8 |
  | 16000-token prompt | 789.3 | 826.1 | 832.3 |
  | reply after it | 65.6 | 67.6 | 69.9 |
  | 2 users, one reply | 52.5 | 59.4 | 59.3 |
  | 4 users, one reply | 39.1 | 44.2 | 44.3 |
  | 8 users, one reply | 21.4 | 24.4 | 24.4 |

  One program's prompt speed differs by 1.8 to 2.1% between two starts of it, and two programs with the same device code show the same two levels, so a prompt difference of that size over two starts shows nothing.
  The pack's own share was then MEASURED over six starts a program (2026-12-26, one user, 2048 + 128 tokens, order mirrored three times), tok/s of the slowest, the median and the fastest start: prompt 847.8, 862.0 and 863.0 without it against 854.1, 868.8 and 885.2 with it, reply 82.4, 83.8 and 84.2 against 82.2, 83.9 and 83.9.
  So the pack reads a prompt about 0.8% faster and leaves the reply level, and the rest of the change is the larger gain.
  Starts 12 to 18 of the 24, all four programs among them, each had a round whose prompt read 8 to 14% slow, and they count.
  A start takes 34 s without the pack and 35 with it, files in the page cache.
- WHERE THE KERNELS STAND decides what else moves, as in Host copies behind work, above.
  MEASURED on the modules: beside their file-row twins, and with the one-wave norms inside main's norm kernels, the new code moved 302 kernels of the dot module and 135 of the f32 module to other pages.
  At the end of the file all 1030 kernels of main's dot module keep their page and their instructions, and only 409 offsets to constant tables differ.
- CUDA builds none of these kernels, since their plan rows ask for a 64-lane wave.
  READ from a build that still held them, toolkit 12.9 at sm_86, sm_90 and sm_120: the stream of 8 rows spilled 16 bytes on sm_86, at the 64 registers ptxas keeps to there, and nowhere else.
  The two stores stood before the loop over staged chunks of blocks, one load ran once a chunk and the other after the last, so none stood in the loop that sums.
  A CUDA port would start from that kernel; the file rows' stream it stands beside spills nothing there.

## Mistral 5 Nano's delta product in one launch (2026-12-25, perf/nemochonk-delta-launch)

`llmx_delta_product_step` runs the conv, the delta steps and the gated norm of up to 8 rows a view in one block a (view, head).
Its first form normed each row at the end of its pass through the row loop, so the output's address, the twin's map and its pointers lived through the loop, and the block kept 16 scalars in VGPR lanes on gfx906.
The norm, the output and the twin now come after the last row, the block forms one address and a lane adds 32-bit offsets, and the first loads are straight-line code.

READ from the kernel compiled alone, first form -> now:

| Target | VGPRs | Spilled SGPRs | Instructions | Row loop |
|---|---:|---:|---:|---:|
| gfx906 | 185 -> 166 | 16 -> 0 | 2166 -> 1854 | 1149 -> 588 |
| gfx942 | 187 -> 172 | 35 -> 0 | 2395 -> 2160 | |
| gfx90a | | 38 -> 0 | | |
| gfx950 | | 35 -> 0 | | |

- None of the old spills stood in the delta step loop; six lane reads a row fed the twin's map.
- Held to 128 VGPRs, which two blocks a compute unit need, this kernel spills 34 on gfx906, so a block holds its compute unit alone past 60 blocks, views times heads (CALCULATED).

MEASURED on one MI50 (2026-12-26, badd21ac6), median us a step of 15 rounds of 192 steps, with other weights read between steps; the bench's kernel is the product's, instruction for instruction:

| Heads | Views | Rows a view | Three launches | One launch | Shared body | One-row build | Spread |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 | 1 | 1 | 21.16 | 12.76 | 12.87 | 12.76 | 0.01 |
| 6 | 1 | 2 | 24.77 | 16.43 | 16.67 | 16.40 | 0.24 |
| 6 | 1 | 4 | 30.78 | 23.12 | 23.32 | 23.23 | 0.13 |
| 6 | 1 | 8 | 44.07 | 36.52 | 36.67 | 36.51 | 0.13 |
| 6 | 4 | 1 | 22.65 | 13.29 | 13.29 | 13.27 | 0.08 |
| 6 | 8 | 1 | 26.76 | 14.06 | 14.32 | 14.31 | 0.61 |
| 24 | 1 | 1 | 22.54 | 13.24 | 13.47 | 13.25 | 0.09 |
| 24 | 1 | 8 | 46.44 | 37.60 | 37.88 | 37.63 | 0.11 |
| 24 | 2 | 1 | 26.69 | 14.18 | 14.00 | 14.11 | 0.96 |
| 24 | 4 | 1 | 40.83 | 26.71 | 19.89 | 19.93 | 0.61 |
| 24 | 8 | 1 | 66.61 | 50.59 | 37.02 | 38.13 | 0.18 |

- The one launch wins in every cell, up to 8 rows a view, the most it takes.
  The bound of 8 is where this bench stopped, not a crossover: at 6 heads and one view the gap is 7.7 us at 4 rows and 7.6 at 8, so longer views may gain too (issue 2981).
- MEASURED in the model (2026-12-26), Nano MXFP4 at int8 on four MI50s at tensor width 4, `llmx serve`, exact numerics, 256 + 128 tokens unless a prompt length is named, two starts a program in mirrored order, 87f4f6de7 without the launch against 6148312c7 with it, median tok/s:

  | Cell | Three launches | One launch |
  |---|---:|---:|
  | 1 user, reply | 90.4 | 94.6 |
  | reply after 2048 tokens | 90.0 | 94.3 |
  | reply after 16000 tokens | 71.1 | 73.3 |
  | 2 users, one reply | 60.7 | 60.8 |
  | 4 users, one reply | 44.4 | 45.7 |
  | 8 users, one reply | 24.3 | 24.6 |
  | 256-token prompt | 778.6 | 779.3 |
  | 2048-token prompt | 896.0 | 879.9 |
  | 16000-token prompt | 849.2 | 834.0 |

  The reply gains 0.49 ms a token where the bench gives 0.27 at most over 32 layers (CALCULATED); the rest is not two launches a layer fewer to issue.
  With one program and only the one launch switched on and off (2026-12-26, 4 starts each, one user, 2048 + 128 tokens) the reply goes 91.1 -> 94.5 tok/s, 0.40 ms a token, so up to 0.09 of the 0.49 may belong to the other program; two empty launches a layer cost 0.07 ms a token and six 0.25, 1.1 to 1.3 us each, so what is left is time of the three kernels on the card that the bench does not show.
  The long prompts make the same launches in both programs (READ), and 394 kernels of the f32 module stand one page further in the second (READ), so six starts a program were timed (2026-12-26, one user, 2048 + 128 tokens, order mirrored three times), tok/s of the slowest, the median and the fastest start: prompt 863.5, 879.3 and 896.2 with three launches against 863.1, 881.2 and 895.9 with one, reply 89.7, 90.2 and 90.3 against 87.4, 94.4 and 95.0.
  Both programs start at one of the same two levels, about 880 and 895 tok/s, so the one launch costs a prompt nothing and the 1.8% above is a start's level (issue 3037).
  Starts 12 to 18 of the 24, all four programs among them, each had a round whose prompt read 8 to 14% slow, and they count.
- Null: a build for one row alone (96 VGPRs, 1642 instructions) gains nothing at one view, and the same body written as a template for both (121 VGPRs, 1742 instructions) is 0.1 to 0.3 us slower there, so neither replaces the kernel.
- Both win past 60 blocks: 6.8 us at 96 blocks and 12.5 to 13.6 at 192.
  They hold at most 128 VGPRs, so two blocks share a compute unit, which fits the step but was not isolated.
  Nano has 6 heads a member at tensor width 4, so 8 views are 48 blocks and never reach it; at width 2 they are 96.

## The slow start of one R9700 under Windows, and holds that do or do not lift it (2026-12-24, the hold between submissions a null result)

Two R9700s in one PC, driver 26.12.1, Windows; board 0300 is `rocm:2`, board 0700 `rocm:0`.
MEASURED with ADL samples of each board's clock, voltage and busy share every 50 ms, prompt times without the lookup wait.

- **The state.** The first heavy work of a fresh process runs board 0300 at some 1700 MHz and 705 mV for about 0.4 s, then its clock and voltage climb for some 0.5 s to 2900 MHz. Board 0700 has no such state. Vulkan meets it on the same board: Qwen3-8B Q8_0 alone, 1963 tokens, 814 ms against 646 on board 0700.
- **After idling in a live process** the plateau does not come back, but a start at some 1800 MHz can. Qwen4-35B-A3B Q8_0, f16, tensor width 2, 2048 tokens: 658 to 660 ms after 2 s; 659, 710, 730 and 695 after 10 s; 733, 659, 733 and 733 after 30 s; 732 to 735 after 60 s; and 654 to 655 after 60 s and a hold of 600 ms.
- **What lifts it: a wait on the device without gaps, for some 0.6 s.** Qwen3-8B Q8_0 on board 0300 alone, the first 2048-token prompt of a fresh process behind a polling launch, 3 processes a row:

| Launches ahead of the prompt | Board busy | Prompt ms | Clock in its first 0.3 s, MHz |
|---|---|---|---|
| none | | 718, 726, 726 | 1719, 1651, 1652 |
| one of 200 ms | | 667, 668, 671 | 1721, 1661, 1689 |
| one of 400 ms | | 613, 609, 612 | 2312, 2395, 2397 |
| one of 400 ms, 256 groups | | 617, 617, 611 | 2300, 2215, 2414 |
| one of 700 ms | 100% | 584, 589, 590 | 2532, 2474, 2472 |
| one of 1000 ms | 100% | 584, 587, 590 | 2538, 2471, 2479 |
| one of 1000 ms, then 1 s of nothing | | 589, 588, 592 | 2440, 2422, 2454 |
| 10 ms on and 2 ms off for 1000 ms | 84 to 85% | 712, 716, 731 | 1756, 1754, 1644 |

- **Null result: a hold between submissions on ROCm** (wip/r97duo18-hold 43e72a2eb9: a launch behind each submission polls a host word, 100 ms at most). It gained only where the model file came from the disk, since a load of 6 s under the hold left the board 93% busy and lifted it: 866 to 646 ms for 2005 tokens at tensor width 2. With the file in memory the load takes 2.9 s, the hold leaves the board 84% busy between the copies, and the prompt takes 856 ms against 862.
- Serving Qwen4-35B-A3B Q8_0 at tensor width 2, two sets a round, the hold's 2 rounds against the head's 3: one user's prompt 1837 to 2207 tok/s against 1698 to 2184, its reply 111.3 to 114.0 against 113.7 to 115.0; four users' replies 136.3 to 138.7 in all against 135.5 to 138.2.
- Vulkan's hold leaves the boards 95 to 98% busy through the same 2.9 s load and lifts board 0300, so its first 2005-token prompt takes 718 to 721 ms where ROCm's takes 857 to 874: part of that lead is the clock at the load's end, not the kernels.
- **Holds back to back on a stream of their own through the load** (a probe, wip/r97duo20-hold-probe) lift it beside the copies. 3 rounds, 2005 tokens for the 35B and 1963 for the 8B, both Q8_0 at f16, 64 greedy tokens equal in every arm, no hold between submissions; prompt ms without the lookup wait, medians of prompt and reply tok/s with it:

| Model and devices | No hold | One hold of 1 s at the load's start | Holds through the load |
|---|---|---|---|
| Qwen4-35B-A3B, tensor width 2 | 858, 862, 859; 1928 and 112.4 tok/s | 858, 864, 860; 1942 and 112.0 | 649, 652, 652; 2489 and 114.5 |
| Qwen4-35B-A3B, layer split | 744, 751, 722; 2132 and 85.6 | 763, 706, 774; 2099 and 86.0 | 644, 639, 451; 2229 and 84.4 |
| Qwen3-8B, tensor width 2 | 501, 493, 492; 3978 and 109.0 | 363, 367, 366; 5367 and 112.9 | 363, 383, 365; 5376 and 112.5 |
| Qwen3-8B, board 0300 alone | 699, 698, 699; 2810 and 65.6 | 560, 562, 564; 3494 and 65.8 | 560, 563, 565; 3489 and 65.6 |

- **What the holds cost the layer split, and the cure.** The probe ended its holds only at the first pass, so unregistering the memory the load copied from, which waits for every stream, waited for the last hold: the ring's views were gone 328 to 452 ms after the last copy, against 24 to 88 ms with the holds ended at the load's end and 25 to 72 ms without holds. Ended there, the layer split's reply runs at 82.2 to 88.4 tok/s, against 84.1 to 84.3 without holds and 85.2 to 86.2 with the late end (list a, 3 rounds).
- **An idle card falls back within some 0.3 s.** Behind holds ended at the load's end, board 0300 stays at 2.9 GHz where the first pass waits up to some 235 ms for its lookup rows, and mostly starts at 1.7 to 2.2 GHz where it waits some 285 ms or more. The first pass of Qwen4-35B-A3B on the layer split waits 190 to 280 ms for rows read from the file, in a prompt of 886 to 1118 ms.
- **Null result: a last hold that runs on after the load.** Holds from the first weight copy to the last, then nothing more, one launch of 500 ms, or one of 1000 ms, against none; 3 rounds, 2005 tokens for the 35B and 1963 for the 8B, prompt ms with the lookup wait, medians (list b):

| Model and devices | No hold | Ended at the load's end | A last hold of 500 ms | A last hold of 1000 ms |
|---|---|---|---|---|
| Qwen4-35B-A3B, tensor width 2 | 1047 | 833 | 924 | 1131 |
| Qwen4-35B-A3B, layer split | 1100 | 919 | 1046 | 1195 |
| Qwen3-8B, tensor width 2 | 498 | 419 | 500 | 502 |
| Qwen3-8B, board 0300 alone | 699 | 574 | 637 | 908 |

- One cell favours the last hold: Qwen4-35B-A3B Q4_K_M on board 0300 alone, 651 ms with 500 ms of it against 689 ended at the load's end and 747 without holds (list c, 3 rounds).
- **How long the gain lasts.** The first prompt an idle time after the load, holds ended at the load's end against none, prompt ms less the idle time and the lookup wait, 2 runs each (list j, CALCULATED from the runs' lines):

| Model and devices | Holds | After 2 s | After 10 s | After 60 s |
|---|---|---|---|---|
| Qwen4-35B-A3B, tensor width 2 | none | 742, 741 | 746, 745 | 744, 752 |
| Qwen4-35B-A3B, tensor width 2 | ended at the load's end | 666, 653 | 668, 654 | 745, 746 |
| Qwen3-8B, board 0300 alone | none | 612, 602 | 601, 611 | 583, 611 |
| Qwen3-8B, board 0300 alone | ended at the load's end | 575, 561 | 580, 605 | 603, 607 |

  A server so gains some 80 ms on the 35B where its first request comes within 10 s of the load, and nothing after 60 s; `generate`, whose prompt follows the load at once, gains most.
  Why an idle time of 2 or 10 s keeps the clock where a wait of some 0.3 s often loses it is not known.

One hold at the start does not serve a long load: the board falls back while the reads go on.
Compare first prompts only between runs whose board 0300 starts at the same clock.

## Two teams of down and up blocks in `llmx_hc_mix_q8c` on one MI50 (2026-12-25, issue 1250)

The kernel's down and up products ran on 64 blocks, one a compute unit, that took the columns one after another, while the stream blocks were done after the norm.
A second team of 64 blocks among the stream blocks does the same work and each team takes every other pair of columns, each value with the same order of sums.
Us a launch at p50 over 9 rounds of 40 launches at Qwen4-35B-A3B's shape (4 streams of 2048, low rank 256) with the pending inject folded; every output of every arm has the base's bytes at every count, with and without the inject, and the base against a second copy of itself differs by at most 0.16.

| columns | base | two teams | grid, base to two teams | change |
|---|---|---|---|---|
| 2 | 26.40 | 26.08 | 96, one team | -1.2% |
| 3 | 29.44 | 32.80 | 112 to 128 | +11.4% |
| 4 | 31.52 | 35.20 | 96 to 128 | +11.7% |
| 5 | 37.92 | 34.08 | 104 to 128 | -10.1% |
| 6 | 39.52 | 35.20 | 112 to 128 | -10.9% |
| 7 | 43.36 | 39.52 | 120 to 128 | -8.9% |
| 8 | 46.08 | 42.72 | 128 | -7.3% |
| 9 | 52.16 | 43.84 | 136 | -16.0% |
| 10 | 53.92 | 44.80 | 144 | -16.9% |
| 11 | 57.12 | 50.72 | 152 | -11.2% |
| 12 | 59.20 | 52.16 | 160 | -11.9% |
| 13 | 65.12 | 53.28 | 168 | -18.2% |
| 14 | 66.88 | 54.24 | 176 | -18.9% |
| 15 | 73.44 | 62.72 | 124 to 128 | -14.6% |

- So the host gives a mix two teams' blocks from 5 columns on; at 3 and 4 it keeps the base's grid, on which the new kernel takes 29.28 and 31.52.
- The prediction was 34 to 38 us at 8 columns and 29 to 32 at 4; both missed, and what a second team costs at few columns is not placed by a phase stamp yet.
- In the up phase the twin of the low values kept two divisions' operands and the addresses of 4 values across its loop, which spilled 8 vector registers at 84. A thread that twins its own row of each column needs one address: no vector spill, no scratch, 5 scalar registers in vector lanes against the base's 15, and 5342 instructions against 5490 (gfx906 int16dot).
  That change alone, on one team, is 0.5 to 1.8% faster at every count.
- The second team first began right after the first team's down blocks. At 4 streams of 576 and low rank 64 the up product has 18 blocks and the down product 16, so nobody ran the first team's last two up blocks, and places 512 to 575 of its columns' outputs and gates were never written.
  `backend-rocm`'s `twins` failed on it on two MI50s; the shape above has 64 blocks for both products and never met it. Each team is now as wide as the wider product (`gpu_shape::hc_q8_team`), and `twins` and `hc_grids` pass on two MI50s.
  That repair lengthens the kernel by one or two scalar instructions on each of gfx906, gfx908, gfx90a, gfx942 and gfx950.
- Compiled at 6a6b69bbf, instructions by `rocm-isa` and spills from the code object's notes, against the one-team form the row file held:

| target | one team | two teams | vector registers | scalar registers in vector lanes | vector spills, scratch |
|---|---|---|---|---|---|
| gfx906 | 5490 | 5343 | 84 | 5 | 0, 0 |
| gfx908 | 5534 | 5373 | 83 | 5 | 0, 0 |
| gfx90a | 5475 | 5336 | 107 | 5 | 0, 0 |
| gfx942 | 5450 | 5243 | 107 | 2 | 0, 0 |
| gfx950 | 5448 | 5244 | 107 | 2 | 0, 0 |

### The read-ahead before the norm, and served speeds (2026-12-27)

A launch reads its own code ahead into L2. The read-ahead stood behind the norm's code and left lines out, since it stepped by the whole grid while only the down blocks ran it.
The kernel that lands has it before the norm, with every line read (`whole`).
Us a launch at p50 over 12 rounds of 40 launches on one MI50, cold code; every output of every form has the base's bytes, and the base against a second copy of itself differs by at most 0.16.

| columns | base | two teams | two teams, whole |
|---|---:|---:|---:|
| 2 | 26.40 | 26.24 | 26.08 |
| 4 | 31.68 | 31.84 | 31.68 |
| 5 | 38.08 | 34.24 | 34.88 |
| 8 | 46.08 | 43.04 | 42.88 |
| 12 | 59.36 | 52.80 | 52.80 |
| 15 | 73.92 | 63.04 | 63.20 |

So a launch on its own shows no gain from the read-ahead.

`serve` on Qwen4-35B-A3B Q8_0, `--dtype int8`, ROCm, two MI50s at `--tensor-width 2`, 512-token prompts and 256-token replies, no drafter: reply tokens a second of all users together, the better of two passes of 24 requests as `tools/server_load.py` shows it, base / two teams / two teams with the whole read-ahead.
Rounds 1 to 3 ran on one pair of cards and round 4 on another, so only arms of one round are compared; the order of the arms rotates over the rounds.
The programs are 23ded9fa34, 8c2e0ea38d and b1d2ae0af5; `int16_hc.h` is the same file in b1d2ae0af5 and in the commit that lands.

| users | round 1 | round 2 | round 3 | round 4 | whole against base, by round |
|---|---|---|---|---|---|
| 1 | 135.9 / 135.9 / 135.9 | 135.9 / 135.7 / 135.5 | 135.8 / 135.7 / 135.7 | 136.0 / 135.5 / 136.0 | 0.0, -0.3, -0.1, 0.0% |
| 4 | 279.3 / 278.9 / 281.7 | 279.4 / 278.0 / 279.9 | 279.9 / 278.0 / 279.8 | 286.7 / 285.6 / 286.9 | +0.9, +0.2, 0.0, +0.1% |
| 8 | 342.9 / 343.9 / 345.4 | 343.7 / 343.5 / 343.7 | 342.4 / 344.4 / 342.2 | 350.7 / 351.6 / 352.5 | +0.7, 0.0, -0.1, +0.5% |
| 12 | 362.6 / 366.5 / 367.2 | 359.9 / 364.4 / 366.9 | 362.2 / 366.7 / 365.7 | 369.8 / 373.7 / 374.3 | +1.3, +1.9, +1.0, +1.2% |

- 12 users gain in every round, and their p50 time between tokens falls by 2.1 to 3.5%. The other counts are level.
- Two teams alone lose 0.1 to 0.7% at 4 users in every round, which the whole read-ahead does not, so it lands with the teams. Why a served pass shows it and a launch alone does not is open.
- The forecast was 1 to 2% at 8 and 12 users; 8 users missed it.
- A drafted reply of 256 tokens (`generate`, `--draft-max 7`) goes 171.6, 171.1, 170.7, 170.7 to 173.0, 174.4, 171.4, 172.6 tok/s, with the same text in all arms.

## Vulkan's MXFP4 weight copy: a thread a block, eight codes at once (2026-12-27, PR 3047)

`copy_mxfp4` alone at Qwen3-0.6B's 196 matrices, a barrier after each, median of 40 rounds in turned order (MEASURED).
Every block was compared with a CPU copy's: all forms agree but the first, which keeps the scale of a block of zeros by design and differs in the 9514 such blocks the check plants and in no other.
Registers are the driver's own count on the R9700 and RADV's at wave32 on gfx1201 for the last column.

| form | MI50, RADV | R9700, Windows | registers, R9700 | registers, RADV gfx1201 |
|---|---|---|---|---|
| a thread a word, bytes read one by one (PR 3034) | 2.37 ms | 1.47 ms | 17 | 48 |
| the same with a second read of 16 bytes for the test for zeros | 3.16 | 1.60 | 18 | 48 |
| a thread a block, five words read, four codes widened at a time | 1.89 | 1.15 | 43 | 72 |
| the same, a word's eight codes at once in nibbles (kept) | 1.90 | 1.11 | 23 | 48 |
| the same in a loop the compiler must not unroll | 4.46 | 1.45 | 12 | 24 |

- 12 to 18 registers are live at once in every form with a thread a block before RADV's scheduler (READ), so the 72 registers came with the number of temporaries, not with live values; fewer operations brought them back where another order of stores (the scale last) did not.
- The unrolled loads and stores merge into two reads and three writes a block; the loop keeps them apart and takes 2.3 times as long on the MI50.
- **In a prompt** (MEASURED, one MI50, Vulkan, Qwen3-0.6B MXFP4 at f16, `bench --profile` over 2782 synthetic ids, 6 rounds): 18.7 ms with a thread a word, 23.7 with the second read and 11.2 with the kept form, of about 500 ms.
  The time of the copy alone predicted about 15 ms, so a kernel timed by itself understated its gain in the pass.
  A real prompt of 2716 tokens reads at 5245 -> 5323 tok/s, one of about 15,800 at 2504 -> 2519.

## A gated shared row in the split's order on one MI50 (2026-12-28, null result, issue 3395, PR 3411)

`llmx_attention_gated_shared256` reads each 64-key tile once for all query heads of a kv head and sums in an order of its own, at most 4e-6 from `llmx_attention_gated256` and its merge.
PR 3411 wrote the same row in the split's order of sums, meant to give the split's bits, for 64-lane waves: a gfx906 assembly kernel, `llmx_attention_gated_shared256_gfx906`, and a compiled kernel of the same design.
It did not land: on one MI50 the assembly is slower than main's kernel in 98 of 112 cells, and no rule on what is constant for a model picks the 11 cells it wins; a second run with removal arms gives the causes below.

MEASURED, us a launch on one MI50 (gfx906, ROCm), main 4b4cbaaf5 against PR head 898e2a61a in one program (the PR's bench, which adds main's kernel as an arm of the backend test), f16 K and V, head width 256, one decode row.
Medians of 9 rounds of 200 launches after 20 untimed ones, arms in turn with the order turned round every second round; main's kernel twice and the assembly at three code offsets (0, 4 and 8 KB) agree within 4.6 us in every cell.
Each arm's launch counter names its own kernel.
This record claims no equal bits: the bench never cleared an arm's output before the arm ran, so an arm that writes nothing or only a part shows the bytes of an arm before it, and the `twin-bits` in `mb-1.tsv` and `arms-1.tsv` are no proof.
The times do not depend on that comparison, and the null result rests on them alone.
Each cell is main / assembly; the lines are in `docs/benchmarks/gated-shared-exact-20261228/mb-1.tsv`.

| History | Splits x keys | 8/1 | 4/2 | 6/2 | 8/2 | 12/2 | 16/2 | 12/3 | 16/4 | assembly slower in |
|---|---|---|---|---|---|---|---|---|---|---|
| 2049 | 33 x 64 | 20.6 / 21.8 | 22.3 / 22.2 | 23.1 / 22.6 | 23.5 / 23.8 | 27.2 / 28.9 | 28.0 / 28.9 | 27.6 / 27.6 | 36.4 / 37.0 | 6 of 8 |
| 3072 | 48 x 64 | 25.2 / 28.0 | 28.8 / 31.0 | 28.4 / 32.2 | 29.1 / 31.0 | 32.2 / 34.6 | 32.2 / 36.3 | 41.4 / 42.6 | 46.4 / 48.7 | 8 of 8 |
| 4096 | 64 x 64 | 34.4 / 33.4 | 35.9 / 42.4 | 37.6 / 43.9 | 38.2 / 44.6 | 42.5 / 46.3 | 43.0 / 44.6 | 45.1 / 60.0 | 51.4 / 54.7 | 7 of 8 |
| 6144 | 48 x 128 | 36.5 / 38.9 | 40.4 / 39.8 | 41.3 / 43.0 | 42.0 / 43.4 | 50.0 / 49.7 | 50.1 / 49.0 | 51.3 / 59.6 | 60.9 / 66.9 | 5 of 8 |
| 8192 | 64 x 128 | 43.0 / 41.0 | 45.0 / 57.8 | 46.4 / 61.3 | 47.2 / 63.1 | 52.1 / 63.3 | 54.4 / 60.9 | 62.1 / 73.7 | 72.9 / 79.6 | 7 of 8 |
| 8193 | 33 x 256 | 42.2 / 39.6 | 43.5 / 47.9 | 44.9 / 48.8 | 46.1 / 48.0 | 51.3 / 54.7 | 53.8 / 55.4 | 62.2 / 53.4 | 72.2 / 79.6 | 6 of 8 |
| 12288 | 48 x 256 | 50.7 / 53.8 | 54.5 / 58.2 | 55.5 / 60.5 | 56.1 / 60.5 | 63.4 / 71.3 | 66.3 / 70.7 | 78.8 / 83.4 | 94.6 / 102.5 | 8 of 8 |
| 14336 | 56 x 256 | 51.7 / 58.8 | 60.5 / 68.3 | 60.9 / 71.6 | 60.9 / 71.7 | 73.7 / 76.1 | 76.3 / 76.6 | 86.5 / 93.7 | 100.8 / 117.6 | 8 of 8 |
| 15616 | 61 x 256 | 57.9 / 59.2 | 63.4 / 78.3 | 64.2 / 80.8 | 64.6 / 82.8 | 74.6 / 81.7 | 79.6 / 80.8 | 93.7 / 103.7 | 115.0 / 129.6 | 8 of 8 |
| 16384 | 64 x 256 | 58.0 / 57.1 | 64.4 / 79.7 | 65.2 / 81.3 | 65.5 / 85.3 | 75.4 / 82.9 | 80.9 / 83.8 | 97.1 / 105.4 | 119.6 / 133.3 | 7 of 8 |
| 24576 | 48 x 512 | 72.9 / 80.0 | 84.2 / 96.7 | 85.2 / 99.2 | 85.9 / 100.0 | 101.5 / 110.9 | 107.3 / 116.2 | 135.0 / 139.2 | 160.3 / 172.4 | 8 of 8 |
| 28672 | 56 x 512 | 80.5 / 83.8 | 94.6 / 107.9 | 95.6 / 111.6 | 96.4 / 110.4 | 113.7 / 120.8 | 120.9 / 124.2 | 153.1 / 161.7 | 179.8 / 196.3 | 8 of 8 |
| 32768 | 64 x 512 | 88.3 / 85.5 | 108.9 / 128.4 | 110.0 / 132.5 | 110.0 / 135.4 | 134.6 / 134.2 | 141.1 / 135.8 | 171.3 / 181.6 | 197.1 / 224.6 | 5 of 8 |
| 49152 | 48 x 1024 | 120.9 / 123.1 | 150.6 / 169.7 | 151.2 / 174.2 | 151.0 / 176.9 | 184.0 / 198.4 | 195.6 / 203.7 | 244.3 / 246.7 | 282.4 / 310.9 | 8 of 8 |

- The assembly beats the compiled kernel of its own design in 112 of 112 cells, by 4 to 41%, and the split with its merge by 1.2 to 6.3 times; the compiled kernel is 8 to 78% slower than main's in every cell.
- Against main's kernel it wins 11 cells, is level in 3 (medians within 0.4%) and loses 98, by up to 34% (8/2 at 8192: 47.2 against 63.1 us); the table's last column counts every slower median, 99 in all.
- No head pair wins at every length: 8/1 wins 5 of 14 and loses up to 11%.
- At 3072 the two-kv-head cells run 48 whole splits on 48 of 60 blocks a kv head, with no split cut and no second turn, and the assembly is slower in 5 of 5, by 6 to 13%.
- At the lengths of 33 or 48 splits up to 12288 it is slower in 33 of 40 cells, 6.1% at the median, and at those of 64 splits (4096, 8192, 16384, 32768) by 13, 20, 11 and 10% at the median.

READ: both kernels read the same K and V (33.5 MB at 8/2 and 16384) and do the same 512 multiply-adds a key and query head, and main's kernel takes 2.6 us for 1000 keys at 8/2, about 800 GB/s, where the assembly takes 3.2.
The split's order adds, by its design, a running maximum and a correction for every key of 8 streams in place of one for a 64-key tile, the multiply of 32 sums in every group of 8 keys where a maximum moved, a merge of the streams, and a merge of the splits one after another.
Its unit of work is a split, where main's kernel deals 64-key tiles to one block a compute unit.
At 8/2 and 16384 the assembly's schedule gives 60 blocks a kv head one whole split each and cuts only the other 4 splits into quarters, which 16 of those blocks take as a second task.
A query head then writes 64 + 32 records of 1032 bytes, 792576 bytes over the eight heads, 297216 more than main's 60 records: under 1% of the K and V read, so the records do not explain the 19 us.
A block's longest turn is 4 tiles and a quarter split of 64 keys from 4 tiles, against 5 tiles in main's kernel.

MEASURED, a second run with removal arms (`docs/benchmarks/gated-shared-exact-20261228/arms-1.tsv`): the same program at bench head 8b49be425 on one MI50, 9 rounds, with the assembly's 4 and 8 KB copies turned into two arms, and forecasts for three candidates written down before the run.
It has 70 cells of 8/2, 4/2, 16/2, 8/1 and 16/4 at 14 lengths of 48 to 64 splits, among them 60 splits at four split sizes, where every block of the assembly takes one whole split, none is cut or idle, and a block reads the same keys as in main's kernel.
Main's kernel twice agrees within 3%, and five cells repeated from the first run come within 3%, but for 16/2 at 32768 (main 3.5% faster).

| 8/2, splits x keys | main | assembly | loss | assembly without its tail | tail |
|---|---|---|---|---|---|
| 60 x 64 (3840) | 33.0 | 35.1 | +2.1 | 23.7 | 11.4 |
| 60 x 128 (7680) | 43.5 | 51.8 | +8.2 | 40.4 | 11.4 |
| 48 x 256 (12288) | 55.9 | 60.5 | +4.6 | 50.4 | 10.1 |
| 60 x 256 (15360) | 63.2 | 74.6 | +11.4 | 63.0 | 11.7 |
| 61 x 256 (15616) | 64.9 | 83.3 | +18.4 | 70.9 | 12.4 |
| 64 x 256 (16384) | 66.3 | 84.8 | +18.6 | 71.3 | 13.5 |
| 60 x 512 (30720) | 102.4 | 117.5 | +15.1 | 105.0 | 12.5 |
| 64 x 512 (32768) | 110.4 | 133.7 | +23.3 | 120.0 | 13.7 |

- The launch alone, the assembly ending at its first instruction, takes 2.3 to 3.3 us in every cell: launch setup is not the loss.
- The deal is not the whole cause: with an equal deal, at 60 splits, the assembly still loses +2.1, +8.2, +11.4 and +15.1 us at 8/2 and +2.5, +7.1, +10.3 and +13.0 at 4/2, where the forecast for the deal was -3 to +1.
- That loss grows with the keys, by 0.48 us for 1000 keys at 8/2 and 0.39 at 4/2 between 3840 and 30720 (calculated from the medians), and it is absent with 8 query heads a kv head: -0.14 at 16/2 and -0.06 at 8/1; at 16/4 it is 0.67, the largest of the five.
- So with two kv heads the loss a key does not grow with the query heads, it is about the same at 2 and 4 a kv head and gone at 8, which the order of the sums cannot give, since its corrections, maxima and stream merges double from 4/2 to 8/2.
  It lies in the assembly's tile round, which reads K and V at about 650 GB/s where main's kernel reads at about 790 with up to 4 query heads a kv head; which instruction of the round holds it is not measured.
- Above 60 splits a second task adds a step with two kv heads: from 60 to 61 splits of 256 keys the loss goes from +11.4 to +18.4 us at 8/2 and from +10.3 to +16.5 at 4/2, while main's kernel takes 1.7 us more; at 16/4 the loss falls there, from 15.0 to 12.5 us.
- The assembly's tail, the last block merging every split's record one after another and gating the output, takes 8.3 to 17.0 us a launch in all 70 cells, 5.9% of the launch at the least, against a 3% band of the code offsets; at 8/2 it goes from 10.1 us at 48 splits to 13.5 at 64 and does not move with the split size.
  The forecast was 2 to 4 us, so the tail is three to four times what its instructions were guessed to cost; without it the assembly is faster than main's whole kernel in 51 of the 70 cells, where with it it is slower in 66.
  It is not the surplus over main, though: at 60 splits of 64 keys the whole loss is 2.1 us, so main's kernel pays a tail of its own, which no arm measured.

What stands: the hand form of the split's order is slower than main's compiled kernel in 98 of 112 cells, with three measured parts: a slower tile round with up to 4 query heads a kv head, a second task above 60 splits with two kv heads, and a fixed 2 to 3 us.
The loss a key is not the order of the sums; the fixed part and the tail are not assigned, since the tail is the merge of the splits one after another, which the split's order asks for, and the arm without the corrections, which would decide it, was not run.
NOT MEASURED: main's kernel without its merge, and the tail with its records loaded ahead, which keeps the order of the sums; if that tail came down to about 3 us (guessed), the assembly would win with 8 query heads a kv head at every length here and still lose with 2 to 4 above 14336 keys.

The frozen calibration line failed for a reason of its own: it asked main's kernel for 98 us at 12/2 and 16384, the mean of 4032 calls in a traced decode of the 27B on 14 December.
That trace has a median of 83.2 us, a minimum of 73.3 and 514 calls above 150 us, and the micro bench of the same day gave 74.5 us where this one gives 75.4.
Calibrate a launch loop against a trace's median or against an older launch loop, not against a traced mean.

The model round never ran.
In a decode of the 27B on two MI50s at tensor width 2 and 16384 tokens the loss would be about 7.6 us a layer, 0.5 ms a token over 63 layers (calculated).

## Split merges with their loads in flight on one MI50 (2026-12-28, issue 3395, PR 3619)

`llmx_sparse_attention_vec_merge256_gated` (Qwen4's decode) kept a merge of its own that waited for every split twice; `llmx_attention_vec_merge` (dense decode) calls `merge_sums`, four splits loaded and waited for together.
Arms: main twice and two copies at other addresses; `sums`, the sparse kernel calling `merge_sums`; `g8` and `g16`, 8 and 16 splits loaded together; `r4` and `r8`, 4 and 8 splits in flight with a split's registers taken by a later one once it is summed.
Kernels alone, no model, one MI50, ROCm, main 78d43cdf3's kernels plus the arms, 9 rounds, median us a launch, cold behind 32 KiB of other code, the slower of two addresses for r4 and r8; every arm has main's bits in all 72 cells, the output filled before each check (MEASURED).

| Kernel | heads/rows/splits | main | sums | r4 | r8 |
|---|---|---|---|---|---|
| gated sparse, 256 wide | 8/1/2 | 4.86 | 3.90 | 4.06 | 4.51 |
| gated sparse, 256 wide | 8/1/9 | 7.64 | 4.69 | 4.79 | 5.40 |
| gated sparse, 256 wide | 8/1/16 | 10.19 | 5.35 | 5.55 | 5.82 |
| dense, 128 wide | 32/1/2 | 3.66 | - | 3.65 | 4.36 |
| dense, 128 wide | 32/1/8 | 4.04 | - | 4.22 | 4.42 |
| dense, 128 wide | 32/1/64 | 10.44 | - | 10.63 | 10.60 |
| dense, 128 wide | 32/4/64 | 13.67 | - | 12.24 | 11.98 |

- The rule, frozen before the runs, asked for 90% wins from 4 splits on and no loss in any cell, cold and warm. `sums` wins all 32 sparse cells both ways and is the fastest there, so the sparse merges call `merge_sums` as it is.
- The product's own code objects, main against the change on one MI50 (MEASURED, a later run, kernel alone, main's bits): 128 wide 2, 5, 9 and 16 splits 4.54 -> 3.79, 5.65 -> 3.86, 7.16 -> 4.33 and 9.31 -> 4.77 us; 256 wide 4.51 -> 3.73, 5.70 -> 3.86, 7.38 -> 4.41 and 9.30 -> 4.81.
- For the dense merge no form passes: cold, r4 loses 20 of 40 cells and r8 33 of 40, though r8 wins 31 of 40 warm. g8 and g16 lost cold as well, their loads waited for all together. `merge_sums` stays at four.
- Why a form that wins warm loses cold is not shown; more code to fetch is the guess. A handwritten loop, and a form for 48 splits and more at 4 rows, where r8 wins, were not tried.

### The last splits in one step, on one MI50 (2026-12-29, issue 3851, PR 3930)

`merge_sums` added a group of four splits behind four branches and took the last one to three splits in a loop of their own, each waited for alone.
Now a group has no branch, a split without tokens keeps the sums by a select, and the last splits are read in one step in which a place past the end reads the last split again and weighs nothing.
Kernel alone, no model, one MI50 (gfx906), ROCm, 31 rounds, median us a launch, cold, the slower of two addresses for both arms, main's bits in all 92 cells (MEASURED).

| merge | heads/rows/splits | wave G de8b4651e | one step |
|---|---|---:|---:|
| dense, 128 wide | 16/1/2 | 3.69 | 3.48 |
| dense, 128 wide | 32/1/8 | 4.06 | 3.62 |
| dense, 128 wide | 32/1/16 | 5.02 | 4.06 |
| dense, 128 wide | 32/1/64 | 10.44 | 6.58 |
| dense, 128 wide | 32/4/64 | 14.02 | 11.12 |
| gated sparse, 256 wide | 8/1/9 | 4.73 | 4.11 |
| gated sparse, 256 wide | 8/1/64 | 11.38 | 6.80 |

In the model, Qwen3-8B Q8_0 at int8 on one MI50, ROCm, f16 cache, no drafter, tok/s, median of six fresh starts, wave G against the same program with this text (MEASURED).
The greedy ids are equal in every `generate` run; the four-request cell compares no ids.
Its figure is the `x4 tg-forced-batched` line of `bench`: whole decode passes over fixed ids, a kernel view and not the speed four users get.

| cell | wave G | wave G again | one step | change |
|---|---:|---:|---:|---:|
| decode, 500 token prompt | 88.08 | 88.13 | 88.50 | +0.4% |
| decode, 2000 | 78.71 | 78.52 | 79.40 | +1.0% |
| decode, 16000 | 42.17 | 42.16 | 42.21 | +0.1% |
| `bench`, 4 rows of fixed ids behind 4096 | 158.11 | 158.18 | 158.12 | 0.0% |
| prompt, 500 | 1304.56 | 1307.67 | 1303.41 | -0.2% |
| prompt, 2000 | 1313.13 | 1313.64 | 1313.19 | 0.0% |
| prompt, 16000 | 749.02 | 749.53 | 749.44 | 0.0% |

The change is against the mean of the two wave G columns and the band is 0.5%, so decode behind 2000 tokens gains and the other cells are level.

- The rule, frozen before the run, asked for no lost cell, a win in every dense cell from 16 splits on, and 10% at 32/1/64: 92 of 92 cells won cold, 91 won and one level warm.
- Why (READ, gfx906, `llmx_attention_vec_merge`): the loop over groups had 6 branches and 9 waits and has 1 and 5, and the loop over the last splits is gone.
- Two forms lost before: `p4`, the first splits' values loaded beside the maxima, at 2 and 3 splits, and `t8`, groups of eight with the tail in one step, 9 cells at 2 splits.
- Every target but gfx906 keeps the old text (`GPU_MERGE_GROUPS` in `kernels/port.h`), as nothing is timed there.
  The listings do not settle it (READ): on gfx942 and gfx950 the main loop of `llmx_attention_vec_merge` stands there twice, and for eight splits the old text has 78 instructions, 8 loads ahead of the first use, 9 waits and 9 branches where the new one has 80, 4, 12 and 2.
  On gfx1201 the new text has 128 waits for 117 in the dense merge.

### The same merges on an RTX 3090 (2026-12-28, PR 3619)

`merge_sums` in the gated sparse merges, main's code object against the change's on the same memory, kernel alone, no model, launches of 2 splits, main's bits (MEASURED; a level row lies inside main's distance to a second copy of itself).

| Kernel | heads/rows/splits | main us | `merge_sums` us | change, median of 5 blocks | main against itself |
|---|---|---|---|---|---|
| gated sparse, 128 wide | 8/1/2 | 2.919 | 2.950 | +3.37% | 0.48% |
| gated sparse, 128 wide | 8/3/2 | 2.895 | 2.898 | +0.09% | 0.01% |
| gated sparse, 256 wide | 8/1/2 | 3.030 | 3.032 | +0.07% | 0.01% |
| gated sparse, 256 wide | 8/3/2 | 2.905 | 2.933 | +0.96% | 0.02% |

- The compiled code (READ, sm_86): main's own merge has none of the fault repaired on the MI50, since nvcc unrolls both of its loops up to 16 splits and issues their loads together. With `merge_sums` the code up to the first barrier is 412 instructions long in place of 233, with 59 loads in place of 32, 63 stores to shared memory in place of 2, and an exchange in five steps in place of none.
- So under CUDA the two kernels keep main's form (`GPU_MERGE_EACH` in `kernels/port.h`), and `cuda-sass` holds them to no exchange before the barrier.
- With it every one of the 358 F32 kernels has main's machine code on all eight default targets, sm_70 to sm_120 (READ, toolkit 12.9, no card). `merge_sums` puts five exchanges before the barrier on each of the eight. sm_70 shows one more `SHFL` in main's code and in this, under `@!PT`: it never runs, so it is no exchange.
- Not timed on an NVIDIA card: more than 2 splits, and the dense merges with main's form in place of `merge_sums`.

### The same merges on an R9700 (2026-12-28, PR 3619)

Kernel alone, no model, one R9700 (gfx1201, ROCm under Windows), 256 wide, 8 heads, main's bits in every cell (MEASURED); warm is a launch behind itself, cold behind 32 KiB of other code.

- Loaded one after another, every second load of the same file is 0.5 to 1.1 us slower cold in the median cell and level warm, whatever code it holds.
  So each arm was loaded four times and compared within a class of loads (fast / slow); a figure of one load each says nothing below that.
- Arms beside main: `merge_sums` as on the MI50; groups of four from 10 or from 12 splits on; the same with a select in place of the four branches; groups of four at up to 128 blocks a launch; and `e`, the exchange before the first barrier with main's loop, one split at a time.
  In a first run of 32 cells (3 to 16 splits, 1 to 64 rows, 15 rounds) all but `e` were over 3% slower than main in both classes in some cell, most of them cold at 32 rows and 8 to 12 splits.
- `e` was then judged in 14 cells of 31 rounds, and the cells over main by 0.5% once more in 93 rounds with the places exchanged. It lost four of them there, all cold:

| rows/splits | main us, cold | `e`, cold, fast / slow | `e`, warm | verdict |
|---|---|---|---|---|
| 1/2 (repeat) | 3.31 | +8.8% / -7.5% | -2.8% | lost |
| 1/3 (repeat) | 3.23 | -2.7% / -4.6% | -5.1% | level or faster |
| 1/8 | 4.17 | -17.9% / -10.5% | -10.4% | faster |
| 1/16 | 5.53 | -18.1% / -14.8% | -17.5% | faster |
| 32/9 (repeat) | 3.62 | -1.1% / +0.8% | -9.8% | lost |
| 64/2 (repeat) | 4.27 | +6.3% / +0.8% | -1.7% | lost |
| 64/3 (repeat) | 4.37 | +3.6% / +0.3% | -1.0% | lost |
| 64/9 | 4.98 | -6.9% / -7.7% | -7.6% | faster |
| 64/16 | 13.73 | -16.3% / -14.4% | -21.8% | faster |

- So 32-lane waves keep main's form (`GPU_MERGE_EACH`), written out in the kernel: as a function that returns early, the same statements compiled to 787 instructions in place of main's 772 on gfx1201, the loads in the same order (READ). Why the forms lose cold is not shown; more code to fetch before the first barrier is the guess at 2 and 3 splits.
- Over in the repeat alone, so named and not judged: 64 rows and 5 splits, cold +0.6% in the fast class and -1.7% in the slow one.
- gfx10 and gfx11 were not timed.

**A second form, `a4` (2026-12-28, issue 3830), lost as well.** It reads the gate first and each split's maximum and sum in one load a lane, takes the largest maximum by an exchange from 4 splits on and by main's scalar loop below, and does not unroll the sums' loop.
Same bench, card, bits and classes, eight loads an arm, 18 cells of 31 rounds and the cells over main by 0.5% again in 93; it was chosen in a run of its own from four forms, the exchange from 2, 4 or 5 splits or never. Main's code under a second name, a third arm of the repeat, was 0.1 to 1.0% faster than main in the five lost cells (MEASURED).

| rows/splits | cold, fast loads, us, first run | the same, repeat | cold, slow loads, repeat | warm, repeat | verdict |
|---|---|---|---|---|---|
| 64/2 | 4.06 -> 4.27 (+5.2%) | 4.12 -> 4.36 (+5.6%) | 4.68 -> 4.61 (-1.7%) | 5.57 -> 5.53 (-0.8%) | lost |
| 64/3 | 4.15 -> 4.46 (+7.6%) | 4.22 -> 4.44 (+5.3%) | 4.70 -> 4.71 (+0.2%) | 5.70 -> 5.73 (+0.5%) | lost |
| 64/4 | 4.15 -> 4.26 (+2.8%) | 4.31 -> 4.42 (+2.7%) | 4.86 -> 4.68 (-3.5%) | 5.80 -> 5.69 (-1.8%) | lost |
| 64/5 | 4.07 -> 4.10 (+0.6%) | 4.19 -> 4.25 (+1.4%) | 4.71 -> 4.46 (-5.1%) | 5.69 -> 5.49 (-3.6%) | lost |
| 32/8 | 3.26 -> 3.31 (+1.5%) | 3.26 -> 3.40 (+4.3%) | 3.92 -> 3.80 (-3.1%) | 4.48 -> 4.32 (-3.5%) | lost |
| 64/9 | 4.52 -> 4.31 (-4.7%) | 4.54 -> 4.36 (-3.9%) | 5.16 -> 4.61 (-10.6%) | 6.48 -> 6.06 (-6.6%) | faster |
| 64/16 | 11.57 -> 8.68 (-25.0%) | 12.49 -> 9.96 (-20.2%) | 14.39 -> 11.46 (-20.4%) | 11.39 -> 8.80 (-22.8%) | faster |

In the first run alone, `a4` was also 14.3% faster at 1/9 and 1.2% at 32/9 in the fast loads, and 2.9 to 17.8% at 1 row and 2 to 16 splits; at 1/33 it was within 1% warm and faster cold in slow loads.

- The five losses are in the cold launches of fast loads alone; warm, in slow loads and behind a kernel that writes the merge's input again, the same cells are at most 0.5% over main in the repeat.
- What they rule out: more code to fetch in all, since up to the store `a4` runs 19 lines of 64 bytes against main's 21 at 2 and 3 splits and 21 against 26 or 28 from 4 on (READ); and the exchange itself, which does not run at 2 and 3 splits. Up to the first barrier `a4` runs 11 lines, 13 with the exchange, against main's 10; that this is the cause is a guess.
- Which counts a model runs (READ): Qwen4-35B-A3B's sparse layers, 10 of its 40, select 2048 + 4 - 1 slots a row at every context, so each of these launches has 9 splits. The lost counts do not occur there.
- A kernel of its own for 9 splits and more, chosen by the host, was tried next: the section below.

## A gated sparse merge of its own for 9 to 32 splits on one R9700 (2026-12-29, issue 3830, not in the product)

Main's kernel would stay byte for byte for every other count; the host would pick the new one by the count of splits, which is constant for a loaded model (9 for Qwen4-35B-A3B).
Kernel alone, no model: `llmx_sparse_attention_vec_merge256_gated`, 8 heads, gfx1201, ROCm under Windows, the rule frozen before the first launch, main's bits in every launch (MEASURED).

| arm | what | choice, 15 rounds: mean ratio to main over the cells of 9 splits |
|---|---|---|
| a4 | the form of the section above | 0.890 |
| k1 | the largest maximum by an exchange, no branch for few or many splits, one split after another | 0.903 |
| k4 | k1 with four splits in flight in its loop | 0.838, out, among others 7.2 to 11.1% slower cold at 32 rows and 9 splits |
| k8 | k1 with the first 8 splits' values loaded before the barrier | 0.784, out, among others 6.3 to 10.2% slower cold in the same cell |
| k14 | the same with the first 4 | 0.827, the choice |

`k14` against main, us; fast and slow are the two classes of loads, cold is behind 32 KiB of other code:

| rows/splits | rounds | warm | cold, fast | cold, slow |
|---|---|---|---|---|
| 1/9 | 93 | 4.67 -> 3.73 | 4.67 -> 3.58 | 4.66 -> 3.29 |
| 4/9 | 31 | 4.03 -> 3.07 | 2.99 -> 2.61 | 4.17 -> 3.08 |
| 64/9 | 31 | 6.20 -> 5.32 | 4.62 -> 4.49 | 5.23 -> 4.58 |
| 64/9 | 93 | 6.30 -> 5.39 | 4.57 -> 4.74 | 5.15 -> 4.99 |

- It passed its rule: 11 to 28% faster warm in the 17 cells of the final run, and no cell of that run slower.
- **Open:** at 64 rows and 9 splits the repeat was 3.9% slower cold in the fast class, in all four loads, where the final run was 2.8% faster. The rule only names a cell the final run had not sent, so this decided nothing, but "never slower" is not shown for that cell. Main's code under a second name was level in the same repeat, 4.56 against 4.57 us, so this is not the bench's noise.
- **Not in the product:** at one row it saves 0.9 to 1.4 us a launch, 9 to 14 us a token over 10 layers, 0.1 to 0.2% of the 8.5 ms a token that model takes on this card at 118 tok/s (CALCULATED). The base and the layout control of the routed matrix tile's test (above, same kernels in another code layout) decoded at 117.7 and 118.7 tok/s in one of its three cells, 0.8% apart, and level in the other two, so by the rule no model round was run.
- What helped: the first values loaded before the barrier (MEASURED, `k1` against `k14`), which takes four waits out of the loop (READ). All arms but `a4` issue the maxima's load first; what that alone gives was not timed.
- Measured on gfx1201 alone.

## The shared gated row's merge with its heads and gate in whole loads on one MI50 and one R9700 (2026-12-28, issue 3395)

The block that ends last merges up to 64 records in groups of four, and around that loop main read a record's maximum and then its sum, and the gate's four values one after another, each load waited for before the next.
Arms: `eight` keeps eight records in flight with a tail written out three ways; `t` is one loop of eight; `q` is one loop of four. All three read a record's maximum and sum in one load and the gate in one load before the loop.
Kernel alone, no model, one row, 14 cells (8/2, 16/2 and 16/4 query/key heads, 2049 to 16384 keys), one MI50, ROCm, the product's flags, 31 rounds, each arm against main at the same address, two addresses, cold behind 32 KiB of other code; main's bits in every cell (MEASURED).

| Arm | code, bytes (main 10788) | warm, mean | cold, mean | cold, worst cell |
|---|---|---|---|---|
| eight | 12180 | 1.0 to 9.2% faster | 2.6% faster to 3.1% slower | 5 cells over 0.5% slower |
| t | 11084 | 3.91% faster | 1.97% faster | 0.21% faster |
| q | 10740 | 3.75% faster | 1.96% faster | 0.95% faster |

A second run, the same bench, cells and rule, with arm `s`: main's loop as it is, with the loads of the heads and the gate as `q` has them (MEASURED).

| Arm | code, bytes | warm, mean | cold, mean | cold, worst cell |
|---|---|---|---|---|
| s | 10664 | 4.33% faster | 3.18% faster | 1.56% faster |
| q | 10740 | 4.02% faster | 2.09% faster | 0.66% faster |

On an R9700 (gfx1201, ROCm under Windows), the same bench at main's own two addresses with main's sparse merges in front, 28 cells (8/2 and 16/2 heads, 257 to 16384 keys, 32 and 64 parts), 31 rounds, main's bits (MEASURED).

| Arm | warm, mean | cold, mean | cold, worst cell |
|---|---|---|---|
| s | 5.05% faster | 4.31% faster | 0.73% faster |
| q | 2.25% faster | 1.95% faster | 0.30% slower |

- `eight` passed a first rule that took the slowest of main's copies, and main itself moves by up to 4.7% between two addresses: a cold figure is compared at equal addresses.
- `s` is the product: no cell is slower than main's. The rule, written before its run, also asked that its means be within 0.3% of `q`'s cold and 0.5% warm, and both are better, on the MI50 and on the R9700.
  The gain therefore comes from the loads around the loop, not from the loop.
- In the F32 module with this change and PR 3619's no other kernel changes size and none moves on gfx906, gfx1100 and gfx1201; on gfx942 138 kernels move by whole pages of 4096 bytes (READ, the symbol tables against wave E's).
- On gfx906 `q`'s loop has main's waits, four loads and a wait for each before the next four (READ in the listing).
- In a whole model `s` is level: Qwen3.6-35B-A3B Q4_K_M after a prompt of 17858 tokens replies 0.30% faster on one MI50 and 0.21% on two at tensor width 2, inside the runs' spread (MEASURED, 6 rounds, main's greedy ids).
- Forms that failed: eight loads waited for together, and loads through an integer address, which are flat and drain at every wait.

## The order of a decode attention's splits on one MI50 (2026-12-29, issue 3532, PR 3944)

A dense decode attention runs a block for each row, head and split, and starts them in the order of the launch's grid.
In the old order all splits of a head start before the next head's, so the blocks that run at once read one or two KV heads, whose keys and values lie on few memory channels.
In the new one a split of every head starts before the next split. The partials keep their places, so the bits are the same.
Kernel alone, no model, one MI50 (gfx906), ROCm, f16 cache, the attention and its merge back to back, 1 to 8 rows of 20 to 32000 tokens, each table run twice, both modules at two addresses, main's bits in every cell (MEASURED).
A cell is lost when the slower address of the change is over main's slower one by more than 1% and by more than main's own two addresses differ, in both runs.

| text | 128 wide: lost cells | up to 2048 tokens, of main | from 8000 tokens on, of main | 256 wide: lost cells | from 8000 tokens on, of main |
|---|---:|---:|---:|---:|---:|
| new order at every length, two divisions more a block | 148 of 399 | 1.00 to 1.06 | 0.671 | 42 of 171 | 0.714 |
| new order at every length, a grid of heads by splits | 6 of 399 | 0.87 to 1.00 | 0.675 | 6 of 171 | 0.717 |
| new order over 2048 tokens, the splits in y (in the product) | 0 of 441 | 0.98 to 1.00 | 0.674 | 0 of 189 | 0.714 |

One row, 128 wide heads, by length: 2049 tokens 0.909 of main, 4096 0.937, 8060 0.861, 16300 0.635, 32000 0.545.

- **Where the edge is:** a split is one chunk of 32 tokens up to 64 splits, 2048 tokens, and longer beyond. No cell over 1024 tokens was lost in the second text, and none at 2049, 4097 and 5000 in the third.
- **Why short histories keep the old order (MEASURED):** the third text's module in the new order is 1.002 of main on average up to 2048 tokens and up to 1.016 at 32 heads over 4 KV heads, and 0.989 in the old order. The 1% comes from a division that the block no longer does.
  GUESSED: the query heads of one KV head then ask for the same 8 KB at the same time.
- **Null result:** a split of every KV head first and then the next query head of each, 68 cells: 0.990 against the product's 0.989 up to 2048 tokens, and 0.4% ahead beyond.
- **256 wide heads:** no file of ours reaches the new order at the default f16 cache; the gated kernels take one row and every history from 2049 tokens on. Two or more rows at an f32 cache do.
  Qwen3.6-35B-A3B Q4_K_M, one MI50, ROCm, `bench --seqs 4`'s `x4 tg-forced-batched`, median of six starts: behind 512 tokens 264.58 -> 265.73 tok/s and behind 1800 tokens 250.91 -> 250.61, both at f16, and behind 8000 tokens at an f32 cache 144.69 -> 187.35.
  It runs fixed ids and is a view of the kernels, not what four users get.

What it gives a user (MEASURED): Qwen3-8B Q8_0 at int8 on one MI50, ROCm, f16 cache, no drafter, `generate` of 192 tokens, starts in turned order, one program with only the f32 module swapped, ids equal to main's in every run.
The 500 token row is the median of sixteen starts, the others of six.

| prompt | decode before, tok/s | decode after, tok/s | change | prompt before, tok/s | prompt after, tok/s |
|---:|---:|---:|---:|---:|---:|
| 500 tokens | 88.29 | 88.35 | +0.1% | 1311.0 | 1310.6 |
| 2000 tokens | 77.93 | 78.44 | +0.7% | 1275.72 | 1276.10 |
| 16000 tokens | 41.69 | 49.03 | +17.6% | 728.07 | 727.45 |

- **500 tokens:** such a history keeps main's order. The first round of six starts gave 87.41 -> 86.95 tok/s, three starts at main's speed and three that took 0.9 to 1.3% more card time, so it was asked again with sixteen starts an arm and a rule written before the run.
  No start was slow: the card was busy for 2171 to 2174 ms a reply against main's 2172 to 2175, 0.06% less on average. The three slow starts of the first round did not come back, and their cause is not known.
- **Card time, not host time:** a reply's tok/s holds the host's stalls too, and one of 100 ms moves a mean of sixteen starts by 0.28%.
  Where a cell is close, read `busy` of `--verbose`'s line `card time: ... reply` for each start: it says whether the card was slower, and a median over two kinds of starts is a speed that no start had.
- **Four rows a pass:** `bench --seqs 4`'s `x4 tg-forced-batched` behind 4096 tokens went from 155.27 to 158.45 tok/s. It runs fixed ids and is a view of the kernels, not what four users get.
- **With the merge of PR 3930:** 87.82, 79.18 and 49.13 tok/s at 500, 2000 and 16000 tokens, no cell lost.

## One decoded row's softmax router in one launch on one MI50 (2026-12-28, issue 1271, PR 3412)

Where the fused MoE step does not take a step, main routes one decoded row in three launches: the norm, the router's product and the pick (`llmx_moe_route_keys`).
`llmx_route_step_softmax_f32` does all three in one.

MEASURED, reply tok/s of Qwen3.6-35B-A3B UD-IQ2_XXS, ROCm, one MI50, one user, greedy, 1024 new tokens in every run.
Medians of 28 rounds a row with the arms in turn over all six orders; every run counts, and all texts are equal.
The base is 312c56d3e and the change e20695a14; the control is the change with one line of the host changed, so that it loads the new module and looks up none of its kernels, and launches what the base does.

| `--dtype` | Prompt | base | control | change | change against base | change against control | control against base | rounds ahead of base | prompt tok/s, base / change |
|---|---|---|---|---|---|---|---|---|---|
| f16 | 31 tokens | 105.58 | 105.59 | 106.69 | +1.1% | +1.1% | +0.01% | 28 of 28 | 296.1 / 296.4 |
| f16 | 14144 tokens | 100.43 | 100.38 | 101.49 | +1.0% | +1.2% | +0.00% | 24 of 28 | 1606.7 / 1606.8 |
| int8 | 31 tokens | 114.58 | 114.46 | 116.27 | +1.6% | +1.6% | -0.09% | 28 of 28 | 335.5 / 335.8 |
| int8 | 14144 tokens | 108.56 | 108.57 | 110.31 | +1.6% | +1.6% | -0.04% | 26 of 28 | 2015.0 / 2015.5 |

- The change is ahead of the base in 52 of 56 rounds at f16 and 54 at int8, and of the control in 52 and 55. The rule, frozen before the runs, wanted both medians above 0 in both cells, the prompt not more than 0.5% slower and at least 36 rounds ahead.
- The control is level with the base by the rule set before the runs, within 0.3% in every cell and ahead or behind in fewer than 36 of 56 rounds, so the added module costs a file that does not take the launch nothing that shows.

MEASURED, the same with Q4_K_M experts, which take the fused step and not this launch, 28 rounds a row, base against change:

| `--dtype` | Prompt | base | change | change against base | rounds ahead / behind | prompt tok/s, base / change |
|---|---|---|---|---|---|---|
| f16 | 31 tokens | 142.10 | 142.06 | -0.03% | 12 / 16 | 438.3 / 438.2 |
| f16 | 14144 tokens | 133.22 | 133.28 | +0.01% | 14 / 14 | 1724.3 / 1725.0 |
| int8 | 31 tokens | 150.16 | 150.16 | +0.08% | 15 / 13 | 514.7 / 515.4 |
| int8 | 14144 tokens | 140.29 | 140.38 | +0.09% | 18 / 9 | 2122.2 / 2122.4 |

MEASURED before, with the two builds inside the F32 module, the same model, card and runs.
The base is fd8b458c5, and the control is the base with the change's kernel modules grafted in (`tools/rocm_module_layout.py`), so it has the change's code layout and main's three launches.

| `--dtype` | Prompt | base | control | change | change against base | change against control | rounds ahead of base | prompt tok/s, base / change |
|---|---|---|---|---|---|---|---|---|
| f16 | 31 tokens | 105.66 | 106.04 | 107.10 | +1.4% | +1.0% | 25 of 28 | 295.6 / 295.7 |
| f16 | 14144 tokens | 100.47 | 101.34 | 101.93 | +1.5% | +0.6% | 28 of 28 | 1604.7 / 1604.5 |
| int8 | 31 tokens | 114.87 | 113.34 | 116.04 | +1.0% | +2.4% | 27 of 28 | 336.7 / 337.3 |
| int8 | 14144 tokens | 108.87 | 107.68 | 110.13 | +1.2% | +2.3% | 28 of 28 | 2090.2 / 2090.9 |

- The rule was frozen before the runs, for each dtype by itself: both medians above 0 in both cells, the prompt not more than 0.5% slower, and the change ahead of the base in at least 36 of 56 rounds. At f16 it is ahead in 53, and ahead of the control in 55; at int8 in 55 and 56.
- The control is 0.4% and 0.9% faster than the base at f16 and 1.3% and 1.1% slower at int8, most likely by the place of the kernels alone, the only difference found. So the launch gives 0.6 to 1.0% at f16 and 2.3 to 2.4% at int8.
- MEASURED, the place by itself (int8, 31 prompt tokens, one MI50, 28 rounds in turn, reply tok/s): the base 114.69, the base with its F32 module moved up by 1 page 113.67 (median difference -0.88%, behind in 27 rounds), by 16 pages 115.69 (+0.87%, ahead in 27), and the control 113.11 (-1.33%, behind in 28).
- READ from the programs of these runs (`tools/rocm_module_layout.py`, gfx906): the change's two kernels stood in the middle of the F32 module and moved the 31 kernels behind them by 60 KB, `llmx_delta_step_row` among them, and the 343 before them by one page of 4 KB, since the module's own tables in front of the code grew by 4.5 KB. No kernel moved within its page, none has other instructions, though 80 of them have other distances to the module's constants, and the other modules did not move.
- The two kernels are now a module of their own (`kernels/route.gpu`), loaded after the others. At the F32 module's end they would still have moved every kernel by a page (calculated), since the tables of two more kernels are 4.5 KB. READ from the programs, 312c56d3e against the change: on nine targets every kernel the base has keeps its code, its descriptor and its offset in the module. The table under "MEASURED before" is from before that change.
- The card's clocks were read between the runs and not during them, so throttling is not ruled out by a reading; the arms took turns, and no run was left out.
- A first form, whose launch did not hold the norm, was slower than main (int8, 116.3 -> 115.2 tok/s, on an older base): it saved one launch of two, and its code prefetch and its search for the last block out cost about as much as that launch.

MEASURED, a microbenchmark of the product's code objects, one MI50, 2048 inputs, 256 experts, F32, 8 picks, 15 rounds of 64 calls, us a call: the three launches 15.36, the norm and then the first form 15.87, all in one launch 13.39, and 12.94 with the row's 32 values a lane in one batch, which is the form here.

## The shared gated row's wait for its scalar cache invalidate on one R9700 (2026-12-29, issue 3900)

`scalar_cache_inv` waits (`s_wait_kmcnt 0x0`) on gfx12, as AMD's RDNA4 ISA guide asks (5.7.1.1); before, most blocks of `llmx_attention_gated_shared256` loaded q without it.
The wait went in for correctness, whatever it cost.
One R9700 on Windows, ROCm, the kernel alone with f16 sides, 31 rounds; before is PR 3631's build and after is that build with the wait, each the median of three loads (two builds, one of them loaded twice), in us a launch.

| q heads / kv heads | positions | warm before | warm after | cold before | cold after |
|---|---:|---:|---:|---:|---:|
| 16 / 2 | 257 | 8.47 | 8.30 | 9.34 | 9.41 |
| 16 / 2 | 1024 | 9.41 | 9.42 | 10.89 | 10.93 |
| 16 / 2 | 4096 | 25.88 | 25.79 | 34.33 | 34.44 |
| 16 / 2 | 16384 | 67.22 | 67.13 | 75.73 | 75.64 |
| 8 / 2 | 257 | 7.01 | 7.07 | 8.46 | 8.53 |
| 8 / 2 | 1024 | 9.73 | 9.81 | 11.16 | 11.16 |
| 8 / 2 | 4096 | 24.12 | 24.08 | 32.79 | 32.76 |
| 8 / 2 | 16384 | 64.57 | 64.52 | 73.16 | 73.06 |

Over all 14 cells the mean is -0.22% warm (-2.05% to +0.76%) and +0.14% cold (-0.37% to +0.85%); the same file loaded twice differs by -0.14% and -0.06% on the mean, so no cost shows.
The output bits are equal in every cell.
A build without the invalidate gave no stale q either, in 2560 launches in a row in each of two shapes, so the run does not show whether the missing wait could give a wrong q on this card.

## Q4_K and Q5_1 expert prompts on the MI50 in byte planes (2026-12-15)

On the prompt of Qwen3.8-Flash-Next-UD-Q4_K_XL at f16 the narrow Q4_K and Q5_1 expert products (groups of 2 to 16 rows) took 282.03 and 162.65 ms of 1155.95 ms of device time over three MI50s.
Both types' codes are nonnegative and below 32, so the kernel writes a block-int16 activation x as 256 * high + low, high signed and low unsigned, and takes four products an instruction with the byte dots in place of two with the 16-bit dot.
The two integer sums are combined before scaling, so the weights' layout, the rounding and the order of the F32 sums stay, and so do the bits.
A code takes one byte of the shared tile in place of two, and in the narrow build each of the four waves takes one, two, three or four of the group's entries as the group has up to 4, 8, 12 or 16.

| Tokens/s, three MI50s, 16 layers each, f16, `--ubatch 128`, 512-token prompt, 64-token reply, lookup rows from the file, ABBA of nine repetitions | 72669f0f1 | byte planes |
| --- | ---: | ---: |
| prompt | 1043.43 | 1190.58 |
| reply with up to four MTP drafts | 56.61 | 56.63 |
| reply of fixed work | 47.64 | 47.61 |

A replay of the four kernels on one MI50, with the file's layer 1 weights and synthetic activations at groups of 1 to 17, 24 and 32 rows, gave equal bytes in all 190 cases:

| Kernel | time saved | vector registers, before / after | 16-bit dots in the loop, before | byte dots in the loop, after |
| --- | ---: | ---: | ---: | ---: |
| Q4_K narrow | 33.04% | 76 / 63 | 128 | 64 + 64 |
| Q4_K mid | 22.93% | 70 / 64 | 256 | 128 + 128 |
| Q5_1 narrow | 25.85% | 69 / 63 | 128 | 64 + 64 |
| Q5_1 mid | 14.51% | 71 / 60 | 256 | 128 + 128 |

Whole model on 2026-12-29, 486c5daac before and c9e774556 with the change (main itself was not timed): one MI50 with ROCm at f16, `bench` on a real text, five repetitions a process, two processes an arm in the order before, change, change, before, greedy ids equal in every cell, tok/s:

| Model, prompt + reply tokens | prompt, before | prompt, byte planes | change | reply, before | reply, byte planes | change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.6-35B-A3B Q4_K_M, 128 + 64 | 1067.2, 1065.5 | 1163.0, 1164.2 | +9.12% | 146.5, 147.3 | 146.9, 147.3 | +0.14% |
| Qwen3.6-35B-A3B Q4_K_M, 512 + 128 | 1691.8, 1689.3 | 1764.3, 1763.6 | +4.35% | 142.0, 143.0 | 143.4, 143.7 | +0.77% |
| Qwen3.6-35B-A3B Q4_K_M, 4096 + 64 | 2045.1, 2047.1 | 2066.9, 2063.9 | +0.94% | 142.6, 142.6 | 142.4, 141.8 | -0.39% |
| Qwen3.6-35B-A3B Q4_K_M, 15000 + 64 | 1686.7, 1684.7 | 1691.5, 1689.8 | +0.30% | 135.7, 135.8 | 135.7, 135.8 | -0.03% |
| Qwen3-8B Q8_0, the control, 512 + 128 | 918.4, 916.8 | 916.5, 916.5 | -0.12% | 75.4, 75.4 | 75.3, 75.4 | -0.02% |

Other work ran on the machine meanwhile, with a load average of 19 to 40.
The gain falls with the prompt, since a wider pass gives an expert more than 32 rows and its product the full tile, which the change leaves as it was.

Rejected: byte planes in the full tile, which cost 10.78 to 11.35% more at groups of 33, 48 and 64 rows, and a multiply in place of the shifts that place Q5_1's fifth bits, which used more registers on other cards.

## Partial blocks and row bases of the exact row block on one MI50 (2026-12-27, issue 3237)

`llmx_matmul_rows_f32` computed 8 prompt rows in every block, also where a call's last block has fewer, and its 64-bit clamps moved every row base to vector registers, since gfx9 has no scalar 64-bit less-than.
Four forms were timed as whole modules on renderD136, ms a pass of 1728 products over cold F32 routers, median of 9 rounds, every output with the base's bits (MEASURED):

- `bases`: 32-bit clamps, so the row bases stay scalar, and one 32-bit byte offset a lane.
- `counts`: a build for each count of 1 to 8 live rows, with the old addresses.
- `both`: the form in the tree.

| shape | rows | base | bases | counts | both |
|---|---|---|---|---|---|
| 2048 by 256 | 14 | 36.91 | 35.70 | 35.35 | 33.34 |
| 2048 by 256 | 60 | 90.99 | 85.86 | 91.74 | 86.54 |
| 2048 by 256 | 128 | 147.49 | 135.03 | 151.82 | 136.63 |
| 2048 by 256 | 255 | 254.42 | 226.50 | 259.14 | 228.88 |
| 2560 by 512 | 5 | 31.84 | 28.60 | 28.93 | 26.92 |
| 2560 by 512 | 9 | 48.52 | 38.64 | 37.23 | 36.34 |
| 2560 by 512 | 16 | 55.17 | 46.52 | 55.30 | 45.75 |
| 2560 by 512 | 64 | 148.78 | 126.24 | 148.70 | 126.75 |

- `both` is faster than the base at each of the 27 timed cells, at three places in the module alike.
- `counts` alone loses at 10 cells and spills 6 scalar registers on gfx906.
- Against `bases`, `both` takes up to 7% less time up to 16 rows and up to 1.3% more from 57 rows on at 2048 by 256.
- A full block's loop goes from 189 instructions to 101 on gfx906, 34 vector additions to 2.

The form in the tree (8dc3690d3e) against the same program without it (c9e7745655) on renderD136, the same bench over cold F32 routers, median of 9 rounds, 25 cells with 0 wrong bits (MEASURED 2026-12-29):

| shape | rows | before, ms | after, ms | change |
|---|---|---|---|---|
| 2048 by 256 | 14 | 37.14 | 32.74 | -11.8% |
| 2048 by 256 | 16 | 38.66 | 36.61 | -5.3% |
| 2048 by 256 | 128 | 147.42 | 135.64 | -8.0% |
| 2048 by 256 | 255 | 254.43 | 227.64 | -10.5% |
| 2560 by 512 | 5 | 31.86 | 26.12 | -18.0% |
| 2560 by 512 | 9 | 48.44 | 36.06 | -25.6% |
| 2560 by 512 | 64 | 148.74 | 125.98 | -15.3% |

Every cell is faster, the least by 5.3% and the median by 12.1%.
A served prompt does not show it: Qwen3.6-35B-A3B Q4_K_M at f16 on the same card, one user, median of 6 rounds of 40 new prompts, with all 216 greedy replies of 9 tokens equal over the arms:

| prompt tokens | before, tok/s | after, tok/s | before's second arm, tok/s |
|---|---|---|---|
| 14 | 316.3 | 316.1 | 316.0 |
| 60 | 651.0 | 651.8 | 651.0 |
| 100 | 744.7 | 746.3 | 746.5 |
| 128 | 997.4 | 999.0 | 996.0 |

Nor does Qwen4-35B-A3B Q8_0 at int8 on two MI50s at tensor width 2, the same two programs, one user, median of 3 rounds of 60 new prompts, with all 54 greedy replies of 9 tokens equal over the arms (MEASURED 2026-12-29):

| prompt tokens | before, tok/s | after, tok/s | before's second arm, tok/s |
|---|---|---|---|
| 128 | 1090.1 | 1098.0 | 1090.0 |
| 269 | 1677.4 | 1679.6 | 1675.2 |

After was above both arms of before in each round, but no gain is claimed: the kernel's share of the device time allows at most 0.3% at 128 tokens (calculated) where 0.7% was read, and 269 rows take the staged kernel, which this change leaves alone.
Main itself was not timed.

The compiled `llmx_matmul_rows_f32` before and after (READ), with no spill and no scratch on any target, `llmx_matmul_rows_bf16` and `llmx_matmul_rows_f16` included:

| target | full block's loop, instructions | kernel, instructions | vector registers | scalar registers |
|---|---|---|---|---|
| gfx906, gfx908 | 189 -> 101 | 1833 -> 4174 | 100 -> 83 | 88 -> 59 |
| gfx90a | 156 -> 65 | 1800 -> 4029 | 103 -> 92 | 86 -> 59 |
| gfx942 | 123 -> 65 | 1820 -> 4052 | 102 -> 92 | 61 -> 61 |
| gfx950 | 112 -> 65 | 1820 -> 4052 | 80 -> 92 | 61 -> 61 |
| gfx1030 | 163 -> 102 | 1798 -> 4027 | 96 -> 83 | 58 -> 54 |
| gfx1100, gfx1151 | 138 -> 76 | 1712 -> 3490 | 95 -> 83 | 58 -> 54 |
| gfx1201 | 131 -> 76 | 1654 -> 3345 | 95 -> 83 | 60 -> 56 |

- gfx950 alone takes more vector registers for F32, 12 more; no gfx950 was at hand to time it.
- Every other function of `f32.gpu` keeps its instructions, encodings and metadata on the nine targets, but for the addresses of tables.

## A rejected draft's state rerun in one launch on one MI50 (2026-12-28, null result, PRs 1298, 1422 and 3428, not in the product)

A rejected draft runs the linear-attention state again over the rows it keeps, in two launches a layer: `llmx_causal_conv_silu`, then `llmx_gated_delta_rule_short` or, over more rows, `llmx_gated_delta_rule`.
A kernel that did both in one launch and wrote the state alone gave the same bits in all 124 cases, and was not fast enough.
The line set before the run was a ratio of at most 0.78 at 1, 2, 3 and 4 rows on the head shape of Qwen3.6-35B-A3B, 16 key and 32 value heads.

MEASURED, the kernels alone on one MI50, ROCm, 40 layers with states of their own, 1 view, mean of 2 runs, us a layer; the two launches timed a second time in the same run differ by at most 0.3% up to 8 rows and by up to 2.3% at 16 and 32:

| kept rows | two launches | one launch | ratio |
|---:|---:|---:|---:|
| 1 | 24.25 | 21.52 | 0.887 |
| 2 | 25.60 | 23.20 | 0.906 |
| 3 | 26.98 | 24.55 | 0.910 |
| 4 | 28.67 | 26.14 | 0.912 |
| 8 | 38.39 | 36.38 | 0.947 |
| 16 | 48.50 | 53.47 | 1.103 |
| 32 | 68.78 | 91.52 | 1.331 |

- Over 1 to 4 rows the two launches fit 22.2 us and 1.46 us a row, the one launch 20.05 us and 1.52 us a row: one launch saves about 2.2 us once and nothing a row.
- So sharing the keys' norm between the value heads, the one repair left, was not written: with no cost a row at all, 1 row would still stand at 0.83 (CALCULATED).
- On this shape and on 8 key heads with 16 or 24 value heads, 12 of 42 cells are slower than two launches, by up to 41%: ten at 16 or 32 rows and two at 8 rows with 4 views.
- The compiled kernel is not at fault through a spill: in the timed program's gfx906 code it has 105 VGPRs, 83 SGPRs, no spill and no private memory.
- The most it could have brought a drafted reply is 0.4 to 0.5% (CALCULATED); no reply was timed, and a plain reply does not run it.

What the 20 us that both forms pay consist of is not known (issue 4094).

## gfx12 routed Q8_0 matrix tile: both forms timed on the R9700 (2026-12-29, issue 2352)

Q8_0's experts were the one integer type left on the generic routed builds on gfx12.
Two forms were built: the dense tile's body over a group's entries, staged in shared memory (128 outputs by 64 rows), and `k_mat` over Q8_0's reader (64 outputs, no staging).
Milliseconds a call on card 0300 of the R9700 PC (ROCm, Windows, f16), the median of 7 rounds, mean of two processes, at Qwen3.6-35B-A3B's shapes: 256 experts, 8 a token, each output's bits equal to the generic builds'.

| Call | Entries of an expert | Prompt rows | Generic | Staged | Direct | Staged's gain in calls a second |
|---|---|---:|---:|---:|---:|---:|
| gate+up 2x512x2048 | 8 each | 256 | 1.411 | 1.049 | 1.086 | 35% |
| gate+up 2x512x2048 | 16 each | 512 | 2.153 | 1.094 | 1.141 | 97% |
| gate+up 2x512x2048 | 32 each | 1024 | 4.720 | 1.218 | 1.559 | 288% |
| gate+up 2x512x2048 | 48 each | 1536 | 11.012 | 1.421 | 2.409 | 675% |
| gate+up 2x512x2048 | 64 each | 2048 | 12.186 | 1.566 | 3.111 | 678% |
| gate+up 2x512x2048 | skew | 64 | 1.003 | 0.654 | 0.654 | 53% |
| gate+up 2x512x2048 | skew | 512 | 3.370 | 1.033 | 1.099 | 226% |
| gate+up 2x512x2048 | skew | 2048 | 12.877 | 1.511 | 2.519 | 752% |
| down 2048x512 | 8 each | 256 | 0.883 | 0.619 | 0.666 | 43% |
| down 2048x512 | 16 each | 512 | 1.223 | 0.665 | 0.748 | 84% |
| down 2048x512 | 32 each | 1024 | 2.593 | 0.835 | 0.974 | 211% |
| down 2048x512 | 48 each | 1536 | 5.984 | 1.008 | 1.524 | 494% |
| down 2048x512 | 64 each | 2048 | 6.652 | 1.221 | 2.048 | 445% |
| down 2048x512 | skew | 64 | 0.657 | 0.370 | 0.391 | 78% |
| down 2048x512 | skew | 512 | 1.861 | 0.666 | 0.695 | 179% |
| down 2048x512 | skew | 2048 | 6.971 | 1.182 | 1.563 | 490% |

The staged form wins or ties every cell, two copies of an arm differ by at most 3%, and the rule frozen before the runs (one form that wins or ties every cell runs alone) keeps it for every group; the direct form is removed.
The direct form falls behind most where groups are full; the likely cause, not proven by a removal arm, is that it decodes its weights and twin rows again in every wave.

**Model speed.** Inkling-small Q8_0 on card 0300 (one R9700, ROCm on Windows, f16, default clocks), 128-token replies, before -> after, medians of 3 rounds with the order turned each round, greedy ids equal in every cell.

| Prompt tokens | Prompt tok/s | Reply tok/s |
|---:|---:|---:|
| 82 | 365 -> 799 | 79.8 -> 78.7 |
| 562 | 583 -> 2227 | 80.2 -> 77.1 |
| 2201 | 708 -> 2484 | 77.1 -> 77.1 |
| 17519 | 694 -> 2252 | 68.6 -> 68.7 |

The replies after 82 and 562 tokens are over the 1% the rule allows, so both cells ran again: 6 rounds in all six orders of before, after and before again (control), each beside a clock sampler (20 ms), with replies of 128 and 512 tokens.
**Verdict by that rule: both cells fail**, and it stands.

| Prompt tokens | Figure, medians of 6 | Before | After | Control |
|---:|---|---:|---:|---:|
| 82 | prompt, tok/s | 364.8 | 783.4 (2.1 times) | 365.0 |
| 82 | reply of 128 tokens, tok/s | 79.14 | 78.03 (-1.41%) | 79.75 (+0.77%) |
| 82 | tokens 129 to 512, ms | 4712 | 4730 (+0.37%) | 4728 (+0.32%) |
| 82 | request to token 128, ms | 1842 | 1746 | 1830 |
| 82 | clock in the reply's first 0.3 s, MHz | 1694 | 1655 | 1706 |
| 562 | prompt, tok/s | 582.4 | 2150.4 (3.7 times) | 582.2 |
| 562 | reply of 128 tokens, tok/s | 79.97 | 76.91 (-3.83%) | 79.94 (-0.04%) |
| 562 | tokens 129 to 512, ms | 4922 | 4919 (-0.06%) | 4918 (-0.08%) |
| 562 | request to token 128, ms | 2565 | 1923 | 2566 |
| 562 | clock in the reply's first 0.3 s, MHz | 3208 | 1750 | 3215 |

The loss is at the reply's start: tokens 129 to 512 are level with the control in both cells.
The card is still rising to its full clock when a sooner prompt ends, so more of the rise falls into the reply; at 562 tokens the reply starts at 1750 MHz in place of 3208, at 82 tokens only 2 to 3% lower, which makes the clock the weaker evidence there.
From request to token 128 the change is 97 and 642 ms sooner.
It lands beside the failed rule because the whole request ends sooner and the later tokens are level.
Qwen3.6-35B-A3B Q8_0 needs both cards and is not measured.

**Compiled code** (gfx1201 and gfx1200, equal; read): the staged body has 2020 instructions at 123 vector registers and 20992 bytes of shared memory, the direct one 1879 at 90 and 2048 bytes, neither with scratch or spills.
The staged step of two blocks holds the dense tile's 32 `v_wmma_i32_16x16x16_iu8`, 64 conversions, 64 multiplies, 64 `v_fmac`, 20 16-byte shared loads and 2 barriers, in 518 instructions against 501; the 17 more are scalar tests of whether a wave has entries.

## Three-pass 11+11+10-bit radix topk_rows (2026-12-18, perf/ds4-decode-topk-ballot on 273be7ac9)

Replacing the 8-pass 4-bit radix select and per-chunk double `block_rank` write loop in `llmx_topk_rows` (`src/backends/gpu/kernels/f32_indexer.h`) with a 3-pass 11+11+10-bit radix select over an 8 KiB block histogram, 6144-key unrolled register cache (`kCache = 24`) and single-barrier ballot write (`10` barriers total on the cached path vs `120`) speeds up every selection shape on MI50 (`gfx906`, hot clock, 100 batched iterations after warmup, `0` bit diffs against `main 273be7ac9` in every cell):

| cell | main (us) | radix 11+11+10 (us) | speedup | bit diffs |
|---|---|---|---|---|
| small `n=64 k=16` | 12.78 | 12.79 | 1.00x | 0 |
| small `n=256 k=16` | 12.85 | 11.38 | 1.13x | 0 |
| small `n=512 k=64` | 13.22 | 11.65 | 1.13x | 0 |
| `candidate_blocks n=128` | 72.89 | 11.61 | 6.28x | 0 |
| `candidate_blocks n=512` | 75.27 | 11.96 | 6.29x | 0 |
| mode-3 merge `n=2048 k=512` | 28.04 | 16.75 | 1.67x | 0 |
| cached edge `n=6144 k=512` | 79.91 | 31.20 | 2.56x | 0 |
| streamed edge `n=6145 k=512` | 82.46 | 48.73 | 1.69x | 0 |
| streamed `n=7000 k=512` | 92.84 | 53.83 | 1.72x | 0 |
| streamed `n=20000 k=512` | 241.31 | 140.16 | 1.72x | 0 |
| MI50 `17k` `chunk=4096` (cached tail `5040`) | 118.07 | 47.15 | 2.50x | 0 |
| MI50 `14500` `chunk=4096` (streamed tail `6308`) | 120.06 | 66.52 | 1.80x | 0 |
| MI50 `19k` `chunk=4096` (streamed tail `6712`) | 136.85 | 72.54 | 1.89x | 0 |
| MI50 `20k` `chunk=4096` (streamed tail `7712`) | 147.96 | 79.58 | 1.86x | 0 |
| DSpine `248320 k=16` `chunk=4096` (streamed tail `6656`) | 115.32 | 64.75 | 1.78x | 0 |
| prompt `64 x 2048 k=512` | 32.73 | 19.37 | 1.69x | 0 |
| prompt `64 x 4096 k=512` | 61.46 | 26.82 | 2.29x | 0 |
| prompt `512 x 4096 k=512` | 152.54 | 85.72 | 1.78x | 0 |

Compiled register, shared-memory and spill counts across all 9 AMD targets (`rocm_isa.py` checks `llmx_topk_rows` for no scratch and no spills) and CUDA `sm_80/89/120` (`nvcc -Xptxas -v`, `0` B stack frame after replacing pass lookup arrays with ternaries):

| target | regs (VGPR/SGPR or CUDA regs) | shared (B) | scratch / stack (B) | spills |
|---|---|---|---|---|
| `gfx906`, `gfx908` | 49 / 86 | 8408 | 0 | 0 |
| `gfx90a` | 55 / 90 | 8408 | 0 | 0 |
| `gfx942`, `gfx950` | 55 / 92 | 8408 | 0 | 0 |
| `gfx1030`, `gfx1100`, `gfx1151`, `gfx1201` | 56 / 55 | 8616 | 0 | 0 |
| CUDA `sm_80`, `sm_89` | 59 | 8616 | 0 | 0 |
| CUDA `sm_120` | 80 | 8616 | 0 | 0 |

Real-model 2x MI50 `tw2 int8` 3-round rotated timing (`Qwen3.8-27B Q8_0`, 256 greedy tokens, `.mon`-monitored, `256/256` greedy IDs identical across all rounds):

| cell | main `273be7ac9` (tok/s) | radix 11+11+10 (tok/s) | delta | greedy IDs |
|---|---|---|---|---|
| `Qwen3.8-27B + DSpine-b16` | 77.13 (3319 ms) | 78.32 (3269 ms) | +1.54% (-50 ms) | 256/256 equal |
| `Qwen3.8-27B + DFlash2` | 76.35 (3353 ms) | 77.02 (3324 ms) | +0.88% (-29 ms) | 256/256 equal |

## MXFP4 blocks read by the integer tile itself on one MI50 (2026-12-27, issue 3357)

Vulkan (RADV), f16, a microbenchmark of 24 shapes and column counts, 15 rounds, device time of the copy, the tile and its reduce; the sum is over Qwen3-0.6B's four products at 512 and 2782 columns.

| How the tile gets its weights | Sum, ms | Shapes that lose against the copy |
|---|---:|---|
| a copy in each call | 10.656 | |
| the file's blocks, codes widened to bytes and then to 16-bit pairs | 10.468 | one, 0.6% (3072 inputs, 1024 outputs, 2782 columns) |
| the file's blocks, codes straight to 16-bit pairs | 10.404 | none |
| a copy made once and kept, about 400 MB for this model | 10.318 | |

- A whole prompt of 2782 tokens spends 11.21 ms in the copy and 267.21 in the tile, against 268.48 in the tile alone: decoding in the tile costs 1.3 ms of the 11.2 it saves.
- The finished change against its base (2a073e3f17 -> 08f8685ef5, Qwen3-0.6B MXFP4 at f16, 12 rounds, prompt tok/s medians, 2026-12-30): 3079.7 -> 3237.0 at 141 tokens (+5.4%), 5329.2 -> 5456.0 at 2716 (+2.4%) and 2522.1 -> 2549.2 at 15474 (+1.1%), replies from 0.2% slower to 0.3% faster.
- Eight codes decode at once: their magnitudes as nibbles of one word, then positive less negative in 16-bit lanes, so no step goes through bytes.
- On five RADV targets at 32, 64 and 128 rows the registers and waves equal the copying tile's, with no spill, for 142 to 245 more instructions (compiled code, 2026-12-28).
- Where a rare test stands decides the registers: the test for a block of zeros, first written in the dot loop over the staged words that loop had just read, kept those words in registers and took an MI50 from 64, 84 and 128 registers to 84, 128 and 228, one wave fewer at each height, though its branch almost never runs.
  The thread that stages the block's scale now reads the block again in that branch, which gives the registers and waves back on every target.
- An R9700 under Windows runs its f32 tile for these weights by default, so it neither gains nor loses.
- The kept copy's bits differed in some shapes on two cards, a fault of the benchmark alone: it found its copies by the address of a buffer that an earlier shape had freed. Each of the 7 shapes that differed in a whole run on the second card was right when run alone; the two ways that read the file gave the copy's bits in every shape on both cards.

## An MXFP4 output head on Vulkan's integer tile on one MI50 (2027-01-01, not in the product, issue 3452, PR 4358)

The MXFP4 matrices of one call take the integer tile while their blocks, at 36 bytes each, stay within 256 MiB (`kMxTileBytes`), about 239 million weights; those past it take the F32 tile.
The change dropped the bound.
Qwen3-8B MXFP4 at f16, Vulkan (RADV), one MI50; the output head, 151936 x 4096, is the one matrix it moves.

Text read with all its logits, `perplexity` at 512 rows a chunk, tok/s from the seconds of 36 chunks less those of 4, three rounds in turn:

| Base | Without the change | With it | Medians |
|---|---|---|---|
| main b1311bbef7 | 445.8, 435.7, 414.6 | 450.1, 448.6, 461.1 | 435.7 -> 450.1 (+3.3%) |
| the sources of 932a0563f8, whose F32 tile sums fewer outputs again in double | 434.3, 432.7, 430.3 | 446.1, 446.7, 438.3 | 432.7 -> 446.1 (+3.1%) |

An ordinary request, `generate` with 256 greedy tokens on main b1311bbef7, medians of three rounds in turn, the same ids in every run of a prompt:

| Prompt, tokens | Prompt, tok/s | Reply, tok/s |
|---:|---:|---:|
| 2,223 | 646.1 -> 640.5 (-0.9%) | 79.5 -> 79.6 (+0.1%) |
| 15,853 | 491.1 -> 490.9 (0.0%) | 60.4 -> 60.3 (-0.1%) |

- **Why it is not in the product:** it changes the arithmetic of the head and speeds up only the scoring of a text. A prompt reads one row of the head and a reply one row a token, which the row kernel computes either way.
- **The 16k check against file-exact HF was missed on one line.** On the chat input the mean error was -0.0000441 of the 0.0000410 allowed; without the change it was -0.0000412, over the limit too. The other limits held: no top-1 miss, RMS 0.001070 of 0.002094 on chat and 0.002585 of 0.005442 on the raw input, whose mean was 0.0000599 of 0.0002257.
  The chat limit, twice the largest of three reference arms, is 0.87 standard errors of a mean over 512 targets, so this line cannot tell a shift from chance (calculated).
- The short file-exact HF check passes with and without it, with a largest top-10 logit error of 0.00687.
- **What would reopen it:** a dense MXFP4 model as wide as Qwen3-32B. Its feed-forward gate and up go in one call, 2 x 25600 x 5120 = 262 million weights, so `up` takes the F32 tile on every ordinary prompt (calculated, not run: no such file was at hand). The chat line of the 16k check would still have to be met or the path be an opt-in.

## Vulkan's paired prompt tile: one test a row and token (2026-12-29, issue 3467, PR 3543)

The repair of issue 2266 tests in a tile's last tokens whether a row sees each of them, once for every run of 32 dimensions.
The paired build of `attention_tile.comp` now asks once a row and token, around the runs, and a lane leaves out the tiles its own two rows do not see.
Under AMD's and NVIDIA's own drivers every device keeps the form before it, a test a run, as a module of its own (`attention_tile_run_tests`, `DeviceProfile::attention_tile_row_tests`): the driver's id alone decides it, so a row's result and a call's path do not hang on a row count.
Every sum keeps its operations and their order, so a row's bits are main's, with an inf and a NaN in the cache too.
One row a lane and 256 wide are main's text, and the `attention_tile_run_tests` modules are main's SPIR-V byte for byte (MEASURED, `glslc` on both trees).

One MI50, RADV, the call alone, 16 heads, 128 wide, f16 keys and values, 9 rounds in one program, change of time against main (MEASURED; 0 words apart in every cell, an inf and a NaN in the cache and the int8 twin's words included; main against itself at most 0.3%):

| History + rows | main, us | now | with the int8 twin written: main, us | now |
|---|---:|---:|---:|---:|
| 0 + 40 | 28.1 | -17.4% | 33.6 | -13.3% |
| 0 + 288 | 132.2 | -7.3% | 139.9 | -7.1% |
| 0 + 512 | 311.5 | -4.6% | 322.4 | -4.4% |
| 5 + 512 | 329.8 | -6.0% | 341.6 | -5.9% |
| 1024 + 128 | 613.3 | -0.6% | 613.6 | -0.7% |
| 3584 + 512 | 2693.3 | 0.0% | 2695.2 | 0.0% |
| 7680 + 512 | 5368.0 | 0.0% | 5345.1 | -0.1% |

Qwen3-0.6B Q8_0 whole, one MI50, RADV, `bench`, 8 rounds in turned order, main 06cbd654f0 against the change on it, median tok/s, the change as the median of the paired differences (MEASURED; the greedy text is equal):

| Tokens | main | now | change | main against itself |
|---|---:|---:|---:|---:|
| 512, prompt | 8747.6 | 8809.2 | +0.71%, faster in 7 of 8 | -0.05% |
| 512 + 256, reply | 363.0 | 362.6 | -0.07% | -0.16% |
| 8192, prompt | 3868.9 | 3874.2 | +0.14% | -0.02% |
| 8192 + 32, reply | 238.3 | 238.4 | -0.04% | +0.16% |

- **Which part gains** (MEASURED, 5 rounds outside the timing lane): the lane's own end with main's test a run gives 0.2 to 1.7% at 0 + 40 to 0 + 512, the test around the runs the rest. Counting an unseen value as -0 in place of the test is level with main from 288 rows on.
- **Why AMD's own driver keeps main's form.** The new one was timed on an R9700 under the Windows driver with `attention_tile.comp` in place of its own `attention_tile_lanes.comp`, as a stand-in for the AMD cards without that profile, and the frozen rule for that run is red: by it the form is 16.3% slower at 0 + 384, 3.7% at 0 + 544 and 2.1% at 0 + 480 (MEASURED).
- **One module a form ranks nothing in those cells.** Nine copies of main's own module, three of them equal but for the header's id bound and four with a branch never taken, take 147 to 217 us at 0 + 384 and 141 to 234 us at 0 + 512 with 12 heads in one program (MEASURED, 25 rounds). Eight copies of the new form against main's are at the medians 37.7% faster at 0 + 40 and 4.3% at 0 + 512, level at 0 + 544, 19.2% faster at 0 + 480, and 13.9% slower at 0 + 384, 10.4% at 0 + 448 and 9.2% at 0 + 576: one program, so a loss there is neither shown nor ruled out, and keeping main's form costs the gain at 0 + 40.
- The start and end of each workgroup, read from the device clock, show the cause of a cell's two speeds: all workgroups start within 0.6 us, and a call's time is set by which of the unequal tiles share a compute unit (MEASURED). What decides the sharing for a module is not known; the order in which the tiles are handed out is issue 3831.
- **Not timed:** the new form is the default on every other driver, but the figures for it there are one MI50 under RADV; Intel cards, an R9700 under RADV and Mesa's NVK take it untimed (issue 4436), and how unequal tiles share compute units can differ there too.
- No Radeon VII was timed; under that driver it runs main's form, and an R9700 launches `attention_tile_lanes.comp`, which is unchanged.
- Board 0300 of that PC runs a fresh program's first work at about 1.7 GHz (The slow start of one R9700 under Windows, above), so its programs of 5 rounds read 1.6 times the times of those of 25 and more.
- **Why NVIDIA's own driver keeps main's form (2026-12-31, issue 3861).** On one RTX A4000, Vulkan, driver 595.112.07, the new form is slower in every cell by the frozen rule of that run, in 8 of 8 programs each (table below).
  Its driver reports 128 registers for both forms, and for the new one more shared memory (48128 against 35840 bytes) and more code (94592 against 80000); whether that is the cause is not tested.
  One card and one driver version stand for the driver, and the call alone was timed, no model.
- **Which driver it is** comes from Vulkan's `driverID` (AMD's own 1, NVIDIA's own 4), which the specification keeps the same over a driver's versions; Mesa's NVK on the same cards has another id, 24, and keeps the default.

The A4000's call alone, 16 heads, 128 wide, f16 keys and values, 8 programs with four copies of each form, 9 rounds, change of time against a test a run (MEASURED; 0 words apart in every cell, an inf and a NaN in the cache and the int8 twin included; that form against itself at most 0.04%):

| History + rows | a test a run, us | a test a row | with the int8 twin written: a test a run, us | a test a row |
|---|---:|---:|---:|---:|
| 0 + 40 | 14.23 | +2.89% | 19.23 | +3.47% |
| 0 + 288 | 106.27 | +2.26% | 111.64 | +2.32% |
| 0 + 384 | 160.17 | +6.08% | 169.00 | +5.93% |
| 0 + 448 | 253.96 | +5.35% | 267.82 | +5.27% |
| 0 + 512 | 315.94 | +5.45% | 331.82 | +5.37% |
| 0 + 544 | 337.39 | +2.40% | 348.13 | +3.15% |
| 0 + 576 | 381.76 | +5.39% | 396.74 | +5.30% |
| 5 + 512 | 331.48 | +4.30% | 346.28 | +4.16% |
| 3584 + 512 | 3132.88 | +5.35% | 3128.52 | +5.37% |
| 7680 + 512 | 6392.22 | +5.18% | 6393.35 | +5.17% |

## Vulkan's sparse attention in parts of 256 slots a stream (2026-12-31, issue 4464, PR 4465)

The sparse builds of `attention.comp` and `attention_vec.comp` start their sums again from zero every 256 slots a stream and merge the streams once a part ([PRECISION](PRECISION.md), Attention value sums).
A selection of one part (up to 2080 slots at 256 wide, 4160 at 128, 260 at any other width) runs a build without parts, main's instruction for instruction in all 144 builds on vega20, navi31 and gfx1201.
The slots come from the file's `attention.indexer.top_k` and not from the context length, and every supported model has one part.

Limit of 0.5% not met in 2 cells, cost accepted by the reviewer (PR 4465, comment 44371): 256 wide with 8195 slots, 1045.40 to 1057.45 us with 1 row and 1846.73 to 1865.15 us with 16.
With 8192 slots at 256 wide main's result is over the error bound (3.8e-05 against 2.53e-05), so the time lost there is against a wrong result.

One MI50, RADV, one `sparse_attention` call (a kernel timing, not tok/s), 24 heads over 2 KV heads, f16 cache of 16384 positions, median of 15 processes an arm (MEASURED):

| Head width | Slots | Parts | Rows | main, us | main again | with parts |
|---:|---:|---|---:|---:|---:|---:|
| 96 | 259 | one | 1 | 146.93 | +0.20% | +0.07% |
| 96 | 259 | one | 16 | 199.28 | +0.00% | -0.05% |
| 96 | 2051 | several | 1 | 962.93 | +0.00% | -0.46% |
| 96 | 2051 | several | 16 | 1711.14 | +0.05% | -0.14% |
| 96 | 8195 | several | 1 | 3745.97 | +0.02% | -0.70% |
| 96 | 8195 | several | 16 | 7188.18 | +0.11% | +0.01% |
| 128 | 259 | one | 1 | 33.68 | -0.12% | -0.06% |
| 128 | 259 | one | 16 | 127.07 | +0.00% | +0.04% |
| 128 | 2051 | one | 1 | 171.54 | +0.13% | +0.19% |
| 128 | 2051 | one | 16 | 1087.87 | +0.03% | -0.01% |
| 128 | 8195 | several | 1 | 545.84 | -0.31% | +0.32% |
| 128 | 8195 | several | 16 | 2005.18 | +0.01% | +0.24% |
| 256 | 259 | one | 1 | 53.12 | -0.40% | +0.21% |
| 256 | 259 | one | 16 | 77.63 | +0.01% | +0.27% |
| 256 | 2051 | one | 1 | 291.88 | -0.04% | +0.04% |
| 256 | 2051 | one | 16 | 466.66 | -0.16% | -0.11% |
| 256 | 8195 | several | 1 | 1045.40 | +0.06% | **+1.15%** (1057.45 us) |
| 256 | 8195 | several | 16 | 1846.73 | -0.01% | **+0.997%** (1865.15 us) |

- **Where the two cells lose:** 8195 slots at 256 wide are 4 parts, so 3 more merges a head, each with two barriers; the token loops do main's arithmetic (READ in the vega20 listings, 441 instructions both with one head a workgroup). About 9 of the 12 us with 1 row are not explained.
- **Not built:** loading all streams' sums before they are combined is CALCULATED to leave +0.6 to +1.1% in these cells, and a running total a stream merged once at the end needs about 32 KB of local memory in the 4-head build. Issue 4489 holds both, and the timing a model with more than one part needs before it is supported.
- **Addresses hoisted out of the loop over the parts cost registers.** The first form wrote a lane's sums to a place that did not change from part to part, so the compiler computed four local-memory addresses in front of that loop and held them through the token loop, and 24 builds lost subgroups a SIMD (vega20 6 to 5 and 4 to 3) with no more multiply-adds and no spill. Letting the slot counter run on from part to part and forming the stream from it behind the token loop makes the addresses depend on the loop, so they are formed where they are used, and no build with parts has fewer subgroups a SIMD than main's.
- **A larger shared array moves the offsets of those behind it.** Two arrays grown from 8 to 10 entries a head changed 13 local-memory offsets of the 96 wide build without parts; the parts' own arrays, declared last, leave it main's.

## A sum of its own for each key tile of Vulkan's prompt tile: two forms on one MI50 (2026-12-31 to 2027-01-01, issue 4131, PR 4197, not taken)

`attention_tile.comp` adds all keys of a part to one F32 sum, and PR 4197 gives each key tile of 16 a sum from zero that joins the part's.
The sums of a tile need registers beside the part's, and every form so far pays for that.
One MI50, RADV, the kernel alone in the paired 128-wide build over f16 keys and values, 8 programs, landing O's module (932a0563f8) against the form (MEASURED; landing O against itself is within 1.0%):

| History + rows | landing O, us | i: last tokens one row at a time | landing O, us | m: i, and the values one run of 32 dimensions at a time |
|---|---:|---:|---:|---:|
| 0 + 40 | 25.26 | +5.20% | 24.95 | +5.92% |
| 0 + 288 | 117.17 | +7.74% | 117.11 | +8.53% |
| 0 + 512 | 295.86 | +6.84% | 298.30 | +6.81% |
| 5 + 512 | 310.12 | +6.13% | 310.01 | +6.36% |
| 3584 + 512 | 2641.83 | +5.50% | 2640.13 | +4.58% |
| 7680 + 512 | 5238.89 | +5.52% | 5230.93 | +5.29% |

Both lose all 20 cells of the kit, the 10 with the int8 twin written included, so neither goes into a model run and there is no tok/s figure of them.
Three forms before them, which hold all the tile's sums at once, lose 18 to 50% from 288 rows up (MEASURED; at 40 rows one of them loses 1.84%): they take 228 to 256 VGPRs and leave one wave a SIMD in place of two.

What the record shows of the cause, from the driver's code for the timed modules on vega20:

| | landing O | i | m |
|---|---:|---:|---:|
| VGPRs, waves a SIMD, spills (MEASURED) | 128, 2, 0 | 128, 2, 0 | 128, 2, 0 |
| VGPRs before scheduling (MEASURED) | 105 | 121 | 127 |
| instructions a key tile for the scores and the value sum (READ) | 1764 | 1807 | 1658 |
| bytes a lane reads from shared memory for the value sum (READ) | 1152 | 1152 | 1152 |
| clocks the value sum waits for shared memory, one wave alone at 128 clocks a read (CALCULATED) | 1856 | 3720 | 5497 |

- **Not the cause:** waves, spills, the multiply-adds (the join takes the place of the rescale) and the bytes read, which the table counts for the value sum alone. Form m runs fewer instructions than landing O and is slower.
- **Likely the cause, not proven:** too few registers are left to keep reads of shared memory in flight. Landing O's loop issues a token's four value reads together and waits once for them; form i has room for two, so it waits twice a token and moves three values aside. The calculation gives the direction but not the order of i and m, and a second wave hides most of the wait.
- **The forms are out, the idea is not.** The next form stages keys and values as halves, which needs 8 registers in place of 16 for a token's values and about half the reads; ROCm's tile, the row Halves staged in the prompt tiles (Patterns that worked, above), gained 31% from it at 128 wide, against staging in F32 and with the next tile held in registers too.
  Vulkan tried it once and it did not land: on the R9700 the tile fell from 2018 to 1479 us at 1536 rows of history with equal bits, but on the Radeon VII, a vega20 as the MI50 is, it changed the bits and failed the check that a row's bits do not depend on the pairing (R9700 tuning results, above). So that check runs before any timing of the next form.
  Halves with today's one sum, timed beside it, show what the sums themselves cost.

On an R9700 under AMD's Windows driver the sums are not taken either.
The best form there reads a 16,080-token prompt at 1812.5 to 1773.7 tok/s (Qwen3-8B Q8_0), 6519.0 to 6399.5 (Qwen3-0.6B Q8_0) and 1536.9 to 1497.6 (Qwen3-8B Q4_K_M), landing J against the form at f16 (MEASURED, medians of 5).
Longer history parts do not win it back (MEASURED, medians of 3, f16, prompt tok/s):

| Model, prompt | landing J | parts of 8192 keys | parts of 16384 |
|---|---:|---:|---:|
| Qwen3-8B Q8_0, 16,080 | 1792.3 | 1789.4 | 1787.1 |
| Qwen3-0.6B Q8_0, 16,080 | 6444.2 | 6334.4 | 6421.6 |
| Qwen3-8B Q8_0, 64 after 16,000 | 763.0 | 717.5 | 454.5 |

Fewer parts give a short prompt behind a long history fewer workgroups, which is what the last row pays for (READ); replies are level in all three.

## All argument lines at once, from the source, on one MI50 (2026-12-29, issue 3914, PR 4015)

`behind_args` ([backends-gpu](src/backends-gpu.md), Argument lines) asks for every 64-byte line of a kernel's arguments at its start.
One MI50 (gfx906), ROCm, no drafter, one user, `generate` with a 2k prompt and 256 tokens, six rounds in turned order, medians, one program with only its f32 and int16dot code objects replaced, equal ids in every arm (MEASURED).
`main` again is a second arm of the same program and shows the noise; `pad` is main's code with no-ops of the change's bytes at each kernel's start and shows what the place of the code does.
The tok/s are medians of an arm's rounds, the percentages medians of the rounds' ratios to `main`, so the two can differ in the last digit.
The four rows over fixed ids are a view of the kernels, not what four users get.

| model | figure | main, tok/s | change, tok/s | change | main again | pad |
|---|---|---:|---:|---:|---:|---:|
| Qwen3.6-35B-A3B Q4_K_M, f16 | decode of one user | 136.94 | 139.32 | +1.78% | +0.06% | +0.63% |
| Qwen3.6-35B-A3B Q4_K_M, f16 | 2k prompt | 1969.79 | 1970.78 | +0.02% | +0.04% | +0.02% |
| Qwen3.6-35B-A3B Q4_K_M, f16 | `bench`'s four rows over fixed ids | 269.87 | 270.16 | +0.09% | -0.06% | -0.10% |
| Qwen3.6-35B-A3B UD-IQ2_XXS, f16 | decode of one user | 103.96 | 104.55 | +0.79% | +0.25% | -0.15% |
| Qwen3.6-35B-A3B UD-IQ2_XXS, f16 | 2k prompt | 1813.95 | 1813.74 | -0.03% | +0.04% | -0.00% |
| Qwen3.6-35B-A3B UD-IQ2_XXS, f16 | `bench`'s four rows over fixed ids | 180.49 | 181.51 | +0.54% | +0.31% | +0.40% |
| Qwen3-8B Q8_0, int8 | decode of one user | 78.59 | 78.59 | +0.00% | +0.00% | +0.01% |
| Qwen3-8B Q8_0, int8 | 2k prompt | 1312.21 | 1312.74 | -0.00% | +0.05% | +0.03% |
| Qwen3-8B Q8_0, int8 | `bench`'s four rows over fixed ids | 263.62 | 263.62 | -0.01% | -0.09% | -0.04% |

Moving the code alone gave Q4_K_M's decode +0.63%, so not all of its +1.78% is the arguments' doing: round by round the change is 1.08% ahead of `pad`.
For UD-IQ2_XXS it is 0.83% ahead of `pad`, more than its +0.79% over `main`, since `pad` lost 0.15% there.
Every other figure is within the band of 0.30 to 0.31% against `pad`, the four rows of UD-IQ2_XXS among them, where `pad` gained 0.40% of the 0.54%.

The change reaches further than the timed cells: on gfx906 the row builds of every routed type but Q8_0 have other code too.
These times are gfx906's and say nothing about another target, and only gfx906 asks ([backends-gpu](src/backends-gpu.md), Argument lines).

## The sums of a split prompt tile without a reduce launch on one MI50 (2026-12-30, null result, PR 3713, issue 3701, not in the product)

A split tile call writes its parts to a buffer and a reduce launch adds them. That buffer grows with the rows of many short prompts joined into one call, and beside a drafter on a full card its growth after the start fails requests (issue 3701).
PR 3713 ran such calls in turns through a buffer of 64 MiB, and the forms below were tried because the turns cost time.
Every run: one MI50, ROCm, kernels alone, no model, Q8_0 weights at int8 and f16, against the whole call with one reduce, a rule written before each run, wrong bits 0 (MEASURED).
The first four rows are one run (probe 4e6949f336, 260 cells that split, 9 rounds, 4 passes): 112 cells whose parts pass 64 MiB and 148 whose parts fit.

| Form | Over 64 MiB: cells that lose, median change | Fits: cells that lose, median change |
|---|---|---|
| turns of 64 MiB, a reduce each | 74 of 112 over 1% in the median, +0.3 to +3.7% | none, the same launches |
| last: the workgroup that writes a tile's last part adds them all | 51, -2.0 to +9.6% | 35, -3.4 to +7.9% |
| lastp: last with a tile's parts packed together | 47, -10.9 to +9.0% | 16, -15.7 to +5.4% |
| seq: a part waits for the one before it and adds to the output, no parts in memory | 5, -10.6 to +11.1% | 19, -14.0 to +10.6% |
| last with a tile's parts launched one after another (run before, probe 514312f5b7) | 92, up to +100.9% | 83 |
| fold: one workgroup sums every part of its tile in part order (run before) | 7 of the 61 cells its host rule folds are over 1% in the median, up to +9.7% | not judged |

- **No form is without a loss in either range, so by the frozen rule none is taken.** The best of turns, last and lastp for each cell still leaves 42 of the 112 cells over 1% (CALCULATED from the run).
- **The layout is a cause at 4096 outputs.** There lastp is faster than last in all 30 cells, and in all 20 where the layout is the only difference, both in one turn. A tile's rows lie 16 KiB apart in last. That they meet in few L2 channels is a guess.
- **It is not the cause at 128 outputs** (8192 x 128 over 4 streams): lastp is ahead of last in one turn in 1 of 40 cells and loses up to 9.0%.
- **Where lastp gains:** 2560, 3072 and 5120 outputs in all 80 cells, 1.2 to 9.6%, and 4096 outputs at f16 in all 15, 0.9 to 2.4%. A rule by shape was not judged; it needs cells it was not chosen from.
- **seq is a probe and no product form.** Its workgroups wait for each other, so it needs a deadline and runs on gfx906 alone. It loses 10 to 11% on 4096 x 4096 int8 at 32 blocks a part. No wait ran out here, on one card, one queue and one process.
- **The turns' cost is mostly the tile launch's cut:** over half of it in 103 of the 112 cells.
- **Not timed:** a call that adds to its output, groups of several matrices, two cards, other weight types and targets, and any model's tok/s.

## The four-head sparse builds merge two heads between two barriers (2026-12-29, issue 3379)

`llmx_sparse_attention_vec_g4` and `llmx_sparse_attention_vec256_g4` merged one head at a time, each stored before the next head's barriers, and a barrier waits for the stores before it.
They now merge two heads between two barriers and store all four after the last one, with the same sums in the same order.

One MI50, ROCm, the kernel alone, f16 K and V, before is landing J (2a073e3f17), us a launch before -> after, median of 9 rounds of 40 launches (MEASURED):

| width | q heads / kv heads | ids a row | 1 row | 2 rows | 4 rows | 16 rows |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 64 / 4 | 2048 | 71.2 -> 69.0 (-3.0%) | 107.0 -> 104.0 (-2.8%) | 183.1 -> 177.8 (-2.9%) | 655.6 -> 639.3 (-2.5%) |
| 128 | 32 / 8 | 2051 | 48.0 -> 46.9 (-2.3%) | 78.7 -> 76.5 (-2.7%) | 118.9 -> 115.5 (-2.8%) | 385.7 -> 375.1 (-2.7%) |
| 128 | 32 / 8 | 200 | 29.5 -> 28.2 (-4.5%) | 29.4 -> 28.0 (-4.5%) | 33.9 -> 32.5 (-4.0%) | 68.8 -> 66.6 (-3.3%) |
| 256 | 32 / 8 | 2051 | 75.8 -> 74.7 (-1.4%) | 129.2 -> 127.2 (-1.6%) | 194.6 -> 191.5 (-1.6%) | 638.3 -> 628.1 (-1.6%) |
| 256 | 32 / 8 | 200 | 43.7 -> 42.2 (-3.4%) | 51.2 -> 49.8 (-2.6%) | 52.8 -> 51.7 (-2.1%) | 106.0 -> 103.9 (-1.9%) |

No cell is slower, every output has the bits it had, and the base kernel loaded at another address differs by 0.1% on the mean.
Compiled code on gfx906 (READ): barriers 14 -> 7, instructions 2567 -> 2588 at 128 wide and 1660 -> 1681 at 256 wide, 105 vector registers and no spill or scratch in both; gfx942 and gfx1201 change alike, and no other kernel of the module changes on the three targets.
Shared memory a block grows from 10816 to 19072 bytes at 128 wide and from 10528 to 18752 at 256 wide.
MiniMax-M3 is the one model that runs the 128-wide build (64 heads over 4 KV heads, 2048 ids, the first line of the table), and none runs the 256-wide one, whose splits take the phased builds.
No model run was made: 2.2 us a layer over its 60 layers is at most 0.13 ms a token (calculated), under 1% of any token of 13 ms or more, which a timing of a model this size (about 430B parameters) would not resolve.
On one RTX 4090 (CUDA, driver 620.73.04, 2026-12-30), the same 20 cells against landing J in 9 rounds, no cell is slower (MEASURED): the 12 cells of 128 wide take 2.7% less on the geometric mean, such as 12.6 -> 12.3 us at 1 row and 111.3 -> 108.1 us at 16 rows of the table's first line, and the 8 of 256 wide 0.2 to 2.0% less.
The kernel loaded at another address differs there by 0.0% on the mean, so the larger shared memory costs nothing that shows.
Not timed on gfx1201.

## One wide F32 row of few outputs, a block an output, on one MI50 (2026-12-31, null result, PR 3962, not in the product)

`llmx_matmul_f32` gives an output one wave. PR 3962 gave one row of 4096 inputs or more and at most 64 outputs a block an output, its 256 chains folded in the block, with the same bits.
Alone, a launch of 20480 inputs and 24 outputs took 8.75 us in place of 20.19 (measured 2026-12-18 on main 481290681). DeepSeek-V4.1 has that shape, but the fused hyper-connection step already runs most of those products with no launch of their own (read in the code, PR 1670).
SenseNova-Loop-9B launches the product on its own, about 100 times a reply token, at 8192 inputs and 8 outputs, so its reply decided, by a rule written before the run.

SenseNova-Loop-9B BF16, f16 activations, ROCm, one MI50, `generate`, one user, replies of 256 tokens, 8 rounds, the base run twice a round, equal texts (MEASURED):

| Prompt | Base, two runs | With the block kernel | Median change | Above both bases | Verdict |
|---|---|---|---|---|---|
| 1901 tokens, reply | 24.01, 24.01 tok/s | 24.00 tok/s | -0.10% | 4 of 8 rounds | level |
| 17858 tokens, reply | 23.50, 23.49 tok/s | 23.53 tok/s | +0.16% | 6 of 8 | level |
| 1901 tokens, prompt | 161.93, 161.92 tok/s | 161.93 tok/s | -0.02% | 2 of 8 | level |
| 17858 tokens, prompt | 155.36, 155.65 tok/s | 155.59 tok/s | +0.07% | 2 of 8 | level |

- **The kernel ran.** In a profile of the same two programs on the same card the block kernel is in the changed one's replies alone and `llmx_matmul_f32` in the base's alone, over equally many launches (MEASURED).
- **It had little to win there.** Over about 5 reply tokens the product took 5.29 ms in place of 5.92, 10.6% less, and it is 2.6% of the device's time. That is about 0.13 ms of a 42 ms token, 0.3% (CALCULATED), as much as the rule asked for at least.
- **The gain of a launch follows its shape.** At 8192 inputs and 8 outputs it is about 1.3 us (CALCULATED from the profile), against 11.4 us at 20480 and 24.
- **Not timed:** a DeepSeek-V4.1 reply, wave32 cards, where the fused step does not run, and CUDA.

## Few-column tiles at bf16 on Vulkan (2026-12-30, perf/vulkan-bf16-few-columns, issue 3189)

A reply token at `--dtype bf16` is one column, and the float tile computes 64 for it.
`matmul_tile_cols.comp` computes the columns asked, with the same bits.

**A model on an MI50** (measured 2026-12-31, Qwen3-8B Q8_0 at `--dtype bf16`, Vulkan under RADV 25.0.7, one MI50, no split, main 97d6dad42 -> c54436b8d, two rounds in turn, each a mean of 3, tok/s):

| Prompt | Reply, 32 tokens | Prompt read |
|---|---:|---:|
| 512 tokens | 6.56 -> 35.08 | 394.1 -> 396.6 |
| 16384 tokens | 6.36 -> 29.16 | 306.6 -> 306.7 |

Two requests at once reply at 12.62 -> 63.51 tok/s in all, with main's texts; 96 greedy tokens after a short prompt and after one of about 16k tokens are main's too.
The reply runs the one-column build, 31380 launches a bench run, and main none.
Those figures stand on main 97d6dad42, not on the base the change lands on: of the SPIR-V modules of both, the 49 files of the few-column tile, the reduce step and the bf16 products are the same byte for byte, and 171 of all 515 differ, attention among them.

**The same model on the base it lands on** (measured 2026-12-31, landing N 88463179f -> 5273b5b54, whose `src/` is the landing head's; same card type, driver and model, four runs a side in turn, each a mean of 3, tok/s, medians):

| Prompt | dtype | Reply, 32 tokens | Prompt read |
|---|---|---:|---:|
| 512 tokens | bf16 | 6.57 -> 35.09 | 394.5 -> 397.8 |
| 16384 tokens | bf16 | 6.36 -> 29.16 | 306.5 -> 306.5 |
| 512 tokens | f16 | 77.20 -> 77.26 | 845.0 -> 846.2 |
| 16384 tokens | f16 | 54.14 -> 54.12 | 517.7 -> 517.5 |

At f16, which the change does not touch, every difference is within the spread of the base's own runs.

**Kernel times of the product on an MI50** (measured in the same run, both tiles in one bench program at c54436b8d, 5 rounds of 30 calls, us a call, 64-column tile -> few-column tile, 12288 inputs and 4096 outputs, each few-column time the mean of its two arms):

| Weights | 1 column | 2 | 4 | 8 | 16, two tiles of 8 |
|---|---:|---:|---:|---:|---:|
| Q8_0 | 896 -> 174 | 898 -> 175 | 904 -> 206 | 918 -> 269 | 952 -> 450 |
| Q4_K | 975 -> 124 | 977 -> 133 | 983 -> 159 | 990 -> 249 | 1034 -> 415 |
| Q5_K | 1002 -> 181 | 1005 -> 186 | 1011 -> 217 | 1032 -> 275 | 1068 -> 466 |
| Q6_K | 1095 -> 234 | 1108 -> 250 | 1124 -> 250 | 1137 -> 299 | 1168 -> 507 |
| BF16 | 1160 -> 619 | 1177 -> 641 | 1205 -> 670 | 1211 -> 698 | keeps the 64-column tile |

The run holds the 770 cells described under the R9700 below: 641 take the few-column tile, every bit is the 64-column tile's and none is slower by the rule set before it.
The 64-column tile takes 1.06 times (BF16 weights, 256 inputs, 1024 outputs, 6 columns) to 9.99 times as long, 2.10 at the median.
The three reds of that run were its tests' own: one expected the 64-column tile's name for a call the new rows take, and two arms without the change, or without its width condition, failed as they should but at an earlier check than the rule named.

**Kernel times of the probe on an MI50** (measured, one MI50, RADV 25.0.7, medians of 5 rounds of 30 calls in rotated order, us a call, 64-column tile -> few-column tile, 12288 inputs and 4096 outputs).
Both tiles ran in one bench program built from probe b80247b360, whose 64-column tile is that of main 97d6dad42.
At one column the product's bench times that tile 8 to 22% lower than this run and the few-column BF16 build 28% higher; why was not measured, so the two tables are not to be mixed:

| Weights | 1 column | 2 | 4 | 8 | 16, one build of 16 |
|---|---:|---:|---:|---:|---:|
| Q8_0 | 1149 -> 178 | 1133 -> 192 | 1137 -> 235 | 1144 -> 370 | 1167 -> 646 |
| Q4_K | 1238 -> 188 | 1286 -> 206 | 1251 -> 224 | 1260 -> 362 | 1298 -> 690 |
| Q5_K | 1276 -> 194 | 1276 -> 206 | 1284 -> 272 | 1298 -> 386 | 1330 -> 698 |
| Q6_K | 1368 -> 202 | 1389 -> 228 | 1391 -> 269 | 1395 -> 411 | 1429 -> 820 |
| BF16 | 1256 -> 484 | 1261 -> 482 | 1273 -> 493 | 1273 -> 602 | 1300 -> 1190 |

All 154 cells of 5 shapes and 1 to 16 columns gave the tile's bits over outputs overwritten before each arm.
That run failed the bound set before it: one column had to be at least 3 times as fast in every cell, and BF16 weights in four shapes and the other types at 512 outputs of 2048 inputs were 1.2 to 2.8 times as fast; at 16 columns BF16 weights at that shape were slower, 72 -> 78 us.
**The 16-column build is left out** (calculated from the same run): two launches of the 8-column build beat it in 16 of 20 cells of the quantized types, 524 against 646 us for Q8_0 at 12288 inputs, and beat the float tile in all 20.
BF16 weights stop at 8 columns, since two of 8 lose to the float tile at 4096 inputs and 12288 outputs, 1607 against 1185 us.

**Kernel times on an R9700** (measured, one Radeon AI PRO R9700, the Windows Vulkan driver at 64 lanes a subgroup, the product's kernels at c54436b8d, same units, inputs and outputs).
Both tiles ran in one bench program, each few-column time the mean of its two arms:

| Weights | 1 column | 2 | 4 | 8 | 16, two tiles of 8 |
|---|---:|---:|---:|---:|---:|
| Q8_0 | 526 -> 114 | 530 -> 123 | 533 -> 126 | 530 -> 138 | 530 -> 171 |
| Q4_K | 599 -> 76 | 565 -> 78 | 560 -> 84 | 565 -> 123 | 568 -> 188 |
| Q5_K | 620 -> 53 | 581 -> 104 | 578 -> 110 | 584 -> 133 | 593 -> 196 |
| Q6_K | 608 -> 233 | 610 -> 288 | 608 -> 266 | 603 -> 244 | 611 -> 229 |
| BF16 | 556 -> 190 | 548 -> 194 | 548 -> 196 | 545 -> 209 | keeps the 64-column tile |

The run holds 770 cells, 14 shapes of each of the 5 types at 1 to 17 columns: 641 take the few-column tile, the count calculated before it, every bit is the 64-column tile's and no taken cell is slower by the rule set before it.
The 64-column tile takes 1.09 times (256 inputs and outputs) to 11.6 times as long, 2.59 at the median.
These are products alone; no model was timed on that card.
A K part of an odd count of 32-input steps, which the rows leave to the 64-column tile, is checked at 640 inputs with Q8_0 and BF16 weights only: a K-quant row is whole blocks of 256 values, so its parts are always even, and the bench gives those types 768 inputs there.

**What limits it** (measured on the MI50 by arms that leave work out, one column of Q8_0, one run of 7 rounds of 40 calls): of 183 us at 12288 inputs, the reads alone take 173 and the operations alone 90, so the reads set the time.
The same bytes read by neighbouring lanes take 112 us there, and 73 to 77% of the lanes' own reads at three other shapes: a form whose four neighbouring lanes share a row is the next step.

**A copy the driver folds** (read in the compiled code, RADV 25.0.7): `in_ = next` over an array, followed by new loads into `next`, compiled to code that reads the new values, though the SPIR-V is right; every build of two or more columns then multiplied a stage's weights by the next stage's X.
Keep a value computed from the array, here the rounded X, not a copy of it, and check the compiled code: the one-column build was right and would have passed alone.

## A group member's runs of an expert, host frame to card and back (2026-12-22, dspipe14/frame)

Measured on MI50s (gfx906, ROCm 7.2.1): DeepSeek-V4.1-Flash's down matrix, 4096 rows of 1530 bytes, of which a member of four takes 391 or 374, four experts at once, the median of 96 rounds in ms an expert, 0 wrong bytes.

| Way | 1 card idle | 4 cards beside a kernel that reads VRAM |
|---|---|---|
| packed by the host, linear DMA (packing not counted) | 0.120 | 0.325 |
| gather kernel over shared memory (`llmx_expert_gather`) | 0.180 | 0.368 |
| pitched DMA, `hsa_amd_memory_async_copy_rect`, 4 interleaved copies | 0.171 | 0.362 |
| HIP `hipMemcpy2DAsync`, the same 4 copies | 0.654 | 1.009 |
| back, pitched DMA | 0.151 | 0.200 |
| back, HIP 2D | 2.220 | 3.991 |

- The gather takes 1 to 5% longer than the pitched DMA and lowers the kernel's VRAM rate from 768 to 726 GB/s with four cards.
- The pitched copy needs base addresses and pitches on 4 bytes, and no row may cross its pitch.
- A word copied behind the pieces' signal arrives 8 to 12 us after them at the median and up to 5.6 ms at worst; a host that polls the signal and writes the word adds nothing.
- HIP's pitched copy to host memory is no way back; the copy engine's is.

The same landing from llmx's own ring, with the gate and the up matrix beside the down matrix (2026-12-22, dspipe31/columns).
Measured on MI50s under ROCm 7.2.1: four experts at once, the median of 60 rounds in ms an expert, arms in turns, 0 wrong bytes in every cell; "busy" is beside a kernel that reads VRAM.

| Way | width 4, 1 card | width 4, 4 cards | width 4, 4 cards busy | width 2, 1 card | width 2, 2 cards | width 2, 2 cards busy |
|---|---:|---:|---:|---:|---:|---:|
| packed already, linear DMA | 0.350 | 0.861 | 1.312 | 0.680 | 0.742 | 1.000 |
| down matrix by pitched DMA | 0.351 | 0.750 | 1.494 | 0.678 | 0.747 | 1.244 |
| the same in pieces of 1 MiB | 0.363 | 0.750 | 1.327 | 0.695 | 0.748 | 1.073 |
| down matrix by the gather kernel | 0.360 | 0.746 | 1.250 | 0.694 | 0.747 | 1.001 |
| one host thread packs, then linear DMA | 0.385 | 1.388 | 1.942 | 0.715 | 1.120 | 1.666 |

- Pitched DMA beats packing on the host in every cell, so frames stay as the file stores them and one frame serves every member.
- The first row leaves the packing out, so it is a bound and no way of its own.
- With several busy cards the pitched copy's median is above the kernel's, 1.494 against 1.250 and 1.244 against 1.001, but the rounds spread from 0.37 to over 5 ms on a host at a load of 39, so this order is not settled; the kernel takes the VRAM rate from 750 to 736 GB/s at width 4 and from 757 to 726 at width 2.
