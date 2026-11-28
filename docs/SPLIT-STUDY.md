# Split study (planned): which component uses which split

Layer split and tensor split split every component the same way.
This study counts, per op class and phase, whether adding MI50s makes that op faster, and proposes a split per component where the count says one pays.
It is a study and a plan: nothing here is built, and every figure is either measured (named) or predicted by the model below (marked predicted).

## 1. Method

Per op, per card count N and split:

    time(op, N, split) = max(bytes_per_card / BW, flops_per_card / peak) + link_bytes(N, split) / link_BW
                         + n_sums * sum(N) + launches * launch_cost + replicated work

Splits: layer (stages), tensor (width N), expert-parallel (whole experts per card), sequence-parallel (rows per card for row-local ops), replicate/none.

Constants (docs/DEVICE-TUNING.md, Device limits, MI50 gfx906 under ROCm):

| Constant | Value | Source |
|---|---|---|
| Product call | 3.3 us + bytes / 889 GB/s (held Q8_0 fit); 755 GB/s production Q8_0 average | DEVICE-TUNING |
| int8 dot4, f32 FMA peak | 24.4 TMAC/s, 6.1 TFMA/s | INKPP9 budget |
| Link | 8.3-8.4 GB/s egress per card all-to-all within a root complex, 13-14 one way, 1.1 GB/s reads across complexes | SUMS68, TENSOR-SPLIT 4.5 |
| One-shot sum, standalone | 2304 floats: 4.6 us W2, 8.5 us W4; 5120 floats: 5.3 us W2, 14.4 us W4 | pushbench, this study (run r1) |
| One-shot sum after a product, in situ | 2304: 7.7 W2, 11.8 W4; 5120: 8.5 W2, 17.3 W4 | matbench mode 1 minus mode 0, run r1 |
| Small dependent kernel | about 7 us each in a decode token (27B: 3.55 ms over about 480 non-product launches; Inkling: 10.2 ms over about 1540) | fitted below |
| Topology | renderD128-131 one complex, 132-135 another, 136 and 137 alone; 137 is banned | rig |

Widths 8 and 10 cross root complexes on this rig; their sums are extrapolated (about 33-40 us at 5120 floats), not measured.

## 2. Microbenchmarks against the model (2026-11-27)

All on MI50s renderD128-131, ROCm 7.2.1 container, cores 12-15 under `llmx.timing=1`, cards locked then `timing.lock`.
Benches: `/opt/claude-work/split2/b/` (matbench from SUMS69: a Q8_0-byte-volume int8 row product, one row a wave, sdot4, batch 1, devices started together and timed on device clocks, mode 1 adding a one-shot sum; pushbench from SUMS68; `sb.cpp` for attention and the row chain).
Raw output `/opt/claude-work/split2/out/r1.csv`, `r2.csv`.
Widths 8 and 10 ("8c", "10c") are one card running its share, with no sum.

### 2.1 Dense product at decode, tensor split (us a call, p50 of 92)

| Op (shape) | N=1 | N=2 | N=4 | N=8c | N=10c | model N=1/2/4 | error N=1/2/4 |
|---|---:|---:|---:|---:|---:|---|---|
| 27B ffn gate+up, row split, no sum (5120 x 34816) | 225.6 | 114.7 | 59.5 | 36.6 | 29.8 | 216.4 / 109.8 / 56.6 | -4 / -4 / -5% |
| 27B ffn down, K split + sum (17408 x 5120) | 118.2 | 67.7 | 50.9 | 21.9 + sum | 19.7 + sum | 109.8 / 61.9 / 44.3 | -7 / -9 / -13% |
| 27B ffn layer (both) | 343.8 | 182.4 | 110.4 | about 92 predicted | about 89 predicted | | |
| Inkling q (2304 x 3072), no sum | 14.7 | 8.8 | 5.0 | 3.0 | 3.0 | 11.8 / 7.5 / 5.4 | -20 / -15 / +8% |
| Inkling attn_output, K split + sum (3072 x 2304) | 13.3 | 17.1 | 19.2 | 7.0 + sum | 7.0 + sum | 11.8 / 12.1 / 13.9 | -12 / -29 / -28% |

Count: the 27B FFN keeps gaining to N=4 (3.1x) and flattens near N=8 (predicted 3.7x, sum extrapolated); a K-split product of 7.5 MB is slower at N=2 than on one card.
The crossover depends on the sum's width: with a 5120-float output a K-split product needs about 15 MB a call at N=2 and 40 MB at N=4 to gain, while Inkling's 22.6 MB expert down with a 2304-float output still gains at N=4 (29.9 / 26.4 / 23.0 us, 2.2).
The fit is optimistic at small shares: at 8c/10c the 27B calls run 18-29% above it, and a K-split call has a floor near 7 us (0.94 MB takes 7.0 us split by K, 3.0 us split by rows), so a refit needs a per-row term (Fable review).

### 2.2 MoE decode: expert-parallel against tensor split (us a layer, gate+up then down with its sum)

x is already on every card in a tensor group (the residual is replicated after each sum), so expert parallelism needs no dispatch here: it changes only which card reads which expert, and the combine is the same one-shot sum.
EP's m is the number of chosen experts on the busiest card (expected max with uniform routing: 6 of 384 on 2 cards about 4, on 4 cards 2 to 3; 8 of 128 on 2 cards about 5, on 4 about 3).
DeepSeek runs MXFP4; this bench reads Q8_0 bytes (2x) while the sum stays fixed, so at MXFP4 the tensor-split gains shrink to about 1.75x (N=2) and 2.5x (N=4).
The stand-in reads the same bytes with the same sum for EP and TP, so EP's loss below is exactly the imbalance m that was fed in (chosen, not sampled): it bounds EP, it does not measure a routed kernel.

| Shape, batch | N=1 | TP N=2 | TP N=4 | EP N=2 | EP N=4 | model TP N=1/2/4 | error |
|---|---:|---:|---:|---:|---:|---|---|
| DeepSeek expert (5120, 2304, top 6), b1 | 272.8 | 147.5 | 91.9 | 191.4 (m4) | 154.7 (m3), 114.9 (m2) | 260.4 / 138.8 / 84.4 | -5 / -6 / -8% |
| DeepSeek, b16 (85 distinct experts) | 4214 | 2102 | 1048 | | 1190 (24 vs 21 experts) | 3601 / 1800 / 920 | -15 / -14 / -12% |
| Inkling expert (2304, 1152, top 8), b1 | 94.2 | 60.6 | 43.3 | 70.7 (m5) | 52.8 (m3) | 82.7 / 49.3 / 34.1 | -12 / -19 / -21% |
| Inkling, b16 (81 distinct) | 946.9 | 466.4 | 232.6 | | | | |

Count: tensor-split experts gain 1.85x and 2.97x (DeepSeek b1), 4.0x at b16; expert parallelism loses to them by 17-68% at b1 and 14% at b16, all of it routing imbalance.
This stand-in concatenates rows, so it does not see the per-expert call efficiency of the routed kernels (DEVICE-TUNING: single-token MoE decode at 16-30% of HBM); EP's whole-expert calls could win back part of that, which a routed-kernel bench must show before EP is built for decode.
Section 2.6 ran that bench: on llmx's routed kernels EP loses 10-17% at b1, not 17-68%, because tensor split keeps a fixed part on every card.

### 2.3 Attention core with one KV head, decode (DeepSeek shape: D 512, us a call)

`attn2` is a flash-decoding kernel (block per head and 64-entry chunk, then a merge), 13-25x off its peak model and rereading the KV once per head, which is where much of its head scaling comes from; llmx's production attention runs at 34-38% of F32 peak (DEVICE-TUNING), so only the peak column is a fair guide: compute still scales with heads at T >= 4096, and T=640 b1 is launch-bound.

| Entries T, batch | 64 heads (N=1) | 32 (N=2) | 16 (N=4) | 8 (N=8) | model at FMA peak + 2 launches, N=1 |
|---|---:|---:|---:|---:|---:|
| 640 (DeepSeek sparse: window 128 + top 512), b1 | 201.8 | 124.1 | 78.2 | 68.5 | 15 |
| 4096, b1 | 1228 | 683 | 390 | 239 | 52 |
| 16384, b1 | 4759 | 2618 | 1519 | 951 | 190 |
| 640, b16 | 2865 | 1501 | 790 | 434 | 125 |
| 4096, b16 | 17963 | 9251 | 4790 | 2515 | 800 |

Count: with one KV head the KV bytes (T x 1 KB) do not split, only the heads' work does; with this kernel the head split gains to N=8 at every T, and at T=640 b1 it flattens past N=4 (fixed cost about 60 us).
The model at peak is 7-25x below this kernel, so the measured gain is a property of an inefficient kernel: the first lever on attention is the kernel, and the split decision follows its real time (not measured for llmx's DeepSeek sparse attention here).

### 2.4 Replicated row chain against sequence split, prefill (10 kernels, rows of 2304, us)

| Rows a card | 2048 (replicated) | 1024 (SP N=2) | 512 (SP N=4) | 256 (N=8) | 208 (N=10) |
|---|---:|---:|---:|---:|---:|
| Chain, measured | 1068.8 | 591.3 | 348.2 | 163.9 | 140.7 |
| Model, fitted at 2048 and 208 (3.5 us a kernel + 0.503 us a row) | (fit) | 550 (-7%) | 293 (-16%) | 164 (+0%) | (fit) |
| All-gather of the int8 twin (R/N rows x 2304 B to N-1 peers), measured | - | 285 (8.3 GB/s) | 459 (7.7 GB/s) | | |
| SP total, gather on the critical path | 1069 | 876 (-18%) | 807 (-25%) | | |
| SP total, gather on a side stream | 1069 | 591 (-45%) | 348 (-67%) | | |

Count: the chain scales near linearly with rows to 256 rows a card (INKPP8 measured the same 0.49-0.60 ratio on the real kernels); the gather decides whether SP pays, so it must run beside the other part's products (INKPP8/INKPP10 design).

### 2.5 Expert placement against real routing (analysis, no cards)

Routes were dumped by the CPU route probe on pve1 (three prompts: short, chat, long; DeepSeek-V4.1-Flash MXFP4 over 40 routed layers and 4832 tokens, Qwen3.6-35B-A3B Q4_K_M, Inkling-2-Mini UD-Q4_K_XL) and replayed against placements in `/opt/claude-work/split3/analyze.py`.
Placements: naive (expert e on card e*N/E), DeepSeek EPLB (`deepseek-ai/EPLB`: R redundant slots to the experts with the highest load per replica, heaviest first onto the lightest card, from a fitted load history; the official V4.1 `model.py` places experts statically and has no rearrangement), and partial width w (an expert's rows split over w cards, experts spread over N/w groups).
Each step picks the replica of every chosen expert that minimises the busiest card (optimal matching).
The figure is EP over TP: the mean over steps of the busiest card's distinct experts read, over the distinct experts divided by N, which is EP's time over TP's when every expert read costs the same bytes.
EPLB is fitted on short and chat and evaluated on long, except the in-prompt rows, which fit on the first half of the long prompt and evaluate on its second half.

| Routing (E, top k) | Placement | N=2 B1 | N=4 B1 | N=8 B1 | N=10 B1 | N=2 B16 | N=4 B16 | N=8 B16 | N=10 B16 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Uniform, DeepSeek shape (384, 6) | naive | 1.32 | 1.87 | 2.86 | 3.30 | 1.08 | 1.19 | 1.38 | 1.47 |
| | EPLB R=4N | 1.28 | 1.84 | 2.79 | 3.18 | 1.06 | 1.16 | 1.30 | 1.37 |
| | EPLB R=E (2x expert memory) | 1.00 | 1.34 | 1.58 | 1.80 | 1.01 | 1.02 | 1.04 | 1.05 |
| | width N/2 | - | 1.31 | 1.31 | 1.31 | - | 1.08 | 1.08 | 1.08 |
| | floor ceil(d/N)/(d/N) | 1.00 | 1.33 | 1.33 | 1.67 | 1.01 | 1.02 | 1.04 | 1.05 |
| DeepSeek-V4.1-Flash (384, 6), cross-prompt | naive | 1.31 | 1.88 | 2.88 | 3.34 | 1.10 | 1.25 | 1.50 | 1.61 |
| | EPLB R=4N | 1.31 | 1.85 | 2.86 | 3.34 | 1.09 | 1.24 | 1.47 | 1.59 |
| | EPLB R=E | 1.19 | 1.69 | 2.62 | 2.98 | 1.02 | 1.09 | 1.28 | 1.39 |
| | width N/2 | - | 1.31 | 1.31 | 1.31 | - | 1.09 | 1.09 | 1.09 |
| DeepSeek-V4.1-Flash, in-prompt fit | EPLB R=4N | 1.14 | 1.55 | 2.16 | 2.44 | 1.05 | 1.15 | 1.32 | 1.39 |
| | EPLB R=E | 1.00 | 1.34 | 1.45 | 1.79 | 1.01 | 1.03 | 1.07 | 1.10 |
| Qwen3.6-35B-A3B (256, 8), cross-prompt | naive | 1.27 | 1.75 | 2.57 | 2.94 | 1.08 | 1.21 | 1.41 | 1.50 |
| | EPLB R=4N | 1.28 | 1.75 | 2.50 | 2.89 | 1.08 | 1.20 | 1.37 | 1.47 |
| | EPLB R=E | 1.11 | 1.49 | 2.23 | 2.55 | 1.01 | 1.04 | 1.14 | 1.22 |
| Qwen3.6-35B-A3B, in-prompt fit | EPLB R=4N | 1.13 | 1.47 | 2.08 | 2.24 | 1.03 | 1.10 | 1.22 | 1.25 |
| | EPLB R=E | 1.00 | 1.02 | 1.19 | 1.41 | 1.01 | 1.02 | 1.06 | 1.07 |
| Inkling-2-Mini (128, 8), cross-prompt | naive | 1.26 | 1.76 | 2.54 | 2.88 | 1.07 | 1.19 | 1.38 | 1.47 |
| | EPLB R=4N | 1.22 | 1.65 | 2.38 | 2.71 | 1.06 | 1.15 | 1.31 | 1.37 |
| | EPLB R=E | 1.09 | 1.44 | 2.15 | 2.48 | 1.01 | 1.04 | 1.14 | 1.19 |
| Inkling-2-Mini, in-prompt fit | EPLB R=4N | 1.08 | 1.32 | 1.81 | 1.91 | 1.02 | 1.05 | 1.13 | 1.16 |
| | EPLB R=E | 1.00 | 1.01 | 1.16 | 1.35 | 1.01 | 1.03 | 1.07 | 1.09 |

Count:
- Real routing is skewed (DeepSeek-V4.1: the top tenth of experts takes 63% of picks, the hottest 38x the mean; Qwen3.6 51%, 14.9x; Inkling 43%, 8.6x), but the hot set moves with the content: per-layer load correlates -0.06 (DeepSeek), -0.11 (Qwen3.6) and -0.13 (Inkling) between prompts and +0.61, +0.58 and +0.75 between the halves of one prompt.
  So a placement fitted on history (EPLB as DeepSeek deploys it) does no better than naive at small batch: R=4N stays within 1-8% of naive.
  DeepSeek's deployment notes (DeepInfer, `doc/inference_deployment_qa.md`) give decode EP64 with one redundant expert a GPU, a 1000-step load history and reassignment every 10000 steps (slowest over mean 1.09), and report no EPLB speedup at batch 1 or 16 (XDEV, 2026-11-27).
- Refitted within the prompt, EPLB with replicas pays at every N (B1 at R=4N: 1.08-1.13 at N=2, 1.32-1.47 at N=4, 1.8-2.1 at N=8; at R=E 1.0-1.4), but at B1 nothing memory-neutral comes within 25% of TP past N=2; the integer floor alone is 1.33 at N=4 and 8 for DeepSeek.
- Width N/2 is exactly the N=2 EP figure at every N (two groups), so a hybrid can only win where halving a card's slice saves less than (1 - ratio/2), about 35%: section 2.6 measures that.

### 2.6 Routed experts on the cards: expert-parallel against tensor split (2026-11-27)

`tools/ep_bench.cpp` (diagnostic, not on main; source `/opt/claude-work/split3/ep_bench.cpp`) runs llmx's own routed kernels per card: the clear of the card's partial rows, `matmul_experts` (gate and up), `silu_mul` (SwiGLU limit 10) and `matmul_experts_add` (down) over the card's local expert ids (`kNoExpert` where a pick lives elsewhere), then `Collective::sum_in_place` over 5120 x B floats.
DeepSeek-V4.1 shapes (D 5120, FF 2304, 384 experts, top 6), MXFP4 weights with scale bytes 119-121 as in the file, f16 activations; 48 steps of uniform synthetic routing, 20 repeats each.
TP holds every expert at FF/N rows; EP arms hold whole experts placed as in 2.5.
Columns: card = the slowest card's products a step (cards in parallel threads, no sum); chain = products and sum steps back to back from one thread (`chain1`, the queues carrying the dependency).
MI50s renderD128-131 (one root complex), ROCm 7.2.1 container, cores 12-15 under `llmx.timing=1`, cards then `timing.lock`; raw `/opt/claude-work/split3/out/s4c4c.csv` (renderD128-131, 15:29).

| Arm (us a layer) | N=1 B1 | N=2 B1 card / chain | N=4 B1 card / chain | N=1 B16 | N=2 B16 card / chain | N=4 B16 card / chain |
|---|---:|---:|---:|---:|---:|---:|
| TP | 330.3 | 204.3 / 216.1 | 175.4 / 183.4 | 4887 | 2800 / 2828 | 1738 / 1786 |
| EP naive | | 232.5 / 241.9 | 205.5 / 201.6 | | 3154 / 3169 | 1881 / 1918 |
| EP EPLB R=0 | | 223.3 / 232.5 | 187.1 / 186.7 | | 3161 / 3182 | 1872 / 1910 |
| EP EPLB R=N | | 228.2 / 237.7 | 175.2 / 186.8 | | 3128 / 3145 | 1841 / 1882 |
| EP EPLB R=E (2x expert memory) | | 193.2 / 200.0 | 158.5 / 155.4 | | 2595 / 2625 | 1649 / 1703 |
| Width 2, cyclic (TP inside a pair, EP across pairs) | | | 155.9 / 160.2 | | | 1844 / 1894 |
| Width 2, EPLB | | | 162.9 / 157.5 | | | 1866 / 1915 |

Measured EP over TP (card) against 2.5's count:

| | N=2 B1 | N=4 B1 | N=2 B16 | N=4 B16 |
|---|---:|---:|---:|---:|
| naive, predicted / measured | 1.32 / 1.14 | 1.87 / 1.17 | 1.08 / 1.13 | 1.19 / 1.08 |
| EPLB R=E, predicted / measured | 1.00 / 0.95 | 1.34 / 0.90 | 1.01 / 0.93 | 1.02 / 0.95 |
| width 2 cyclic, predicted / measured | | 1.30 / 0.89 | | 1.08 / 1.06 |

Count:
- TP scales poorly on the routed kernels: 1.62x at N=2 and 1.88x at N=4 for B1 (2.97x in the 2.2 stand-in), 1.75x and 2.81x at B16.
  A card's mean time fits fixed + bytes/N: B1 78 + 252/N us, B16 713 + 4174/N us (Fable fit), so at N=4 B1 about half of a TP card's time does not shrink with its slice.
  That fixed part grows with B (about 9x from B1 to B16), so it is per routed entry and independent of FF: the down product's B x k entries over 5120 output rows, its combine and the clear (not yet split by removal arms).
- Counting distinct experts (2.5) charges EP for that fixed part on every card it does not touch, so it overstates EP's loss by 2-4x: naive EP loses 14-17% at B1, not 32-87%.
- Memory-neutral, width 2 (pairs splitting rows, experts cyclic over the pairs) beats TP at N=4 B1 under uniform routing: 155.9 against 175.4 us a card, 160.2 against 183.4 chained (-13%), and loses 6% at B16 (1894 against 1786); real routing (below) makes B1 a tie and B16 a 8% win.
  EPLB R=E beats TP at both batches (-10% B1, -5% B16) but doubles expert memory.
- Biases toward EP in this bench (Fable review): each card's ids are on the card before timing, while real decode must build and send them per layer after routing (TP needs none); routing is uniform here, and real skew raises EP's busiest card (2.5: real DeepSeek routing matches uniform within 2% at N=2-4 B1, 5% at B16).
- The threaded chain (cards driven by one thread each with a barrier a step) reads up to 70 us above `chain1` for the EP arms (R=E 227.5 against 155.4): one thread enqueues a whole N=4 step in 64-131 us, so the chain is host-bound and thread wake-ups add to it; `chain1` is the figure to compare.

Real DeepSeek-V4.1 routing, the same bench: 48 steps of (random layer, B random tokens) from the route dump of the held-out long prompt, placements fitted on short and chat as in 2.5 (`/opt/claude-work/split3/cases.ds41.w24`); raw `/opt/claude-work/split3/out/s4r4.csv` (renderD128-131, 20:43, host load 8-13).
Only ratios within one run are compared: the two runs differ by up to 13% on the same TP arm (below).

| Arm (us a layer, card / chain) | N=2 B1 | N=4 B1 | N=2 B16 | N=4 B16 |
|---|---:|---:|---:|---:|
| TP | 208.3 / 215.4 | 152.4 / 159.4 | 2794 / 2832 | 1735 / 1781 |
| EP naive | 228.9 / 240.0 | 190.2 / 198.3 | 2723 / 2734 | 1671 / 1719 |
| EP EPLB R=0 | 243.4 / 252.5 | 180.2 / 186.1 | 2738 / 2751 | 1684 / 1725 |
| EP EPLB R=N | 238.5 / 249.2 | 182.6 / 187.9 | 2735 / 2749 | 1678 / 1723 |
| EP EPLB R=E (2x expert memory) | 215.1 / 226.9 | 184.7 / 183.1 | 2832 / 2843 | 1610 / 1650 |
| Width 2, cyclic | | 155.9 / 160.1 | | 1586 / 1643 |
| Width 2, EPLB | | 154.6 / 160.4 | | 1583 / 1639 |

| Over TP (card), uniform / real | N=2 B1 | N=4 B1 | N=2 B16 | N=4 B16 |
|---|---:|---:|---:|---:|
| naive | 1.14 / 1.10 | 1.17 / 1.25 | 1.13 / 0.97 | 1.08 / 0.96 |
| EPLB R=E | 0.95 / 1.03 | 0.90 / 1.21 | 0.93 / 1.01 | 0.95 / 0.93 |
| width 2 cyclic | | 0.89 / 1.02 | | 1.06 / 0.91 |

Count, real routing:
- B16 flips toward the expert splits: the tokens of one prompt share experts, so an EP card reads fewer distinct experts (naive mean card 1349 against 1594 us uniform) while TP does not move (1702 against 1703).
  An EP card's time follows the distinct experts it holds and a TP card's follows the routed entries, which N does not shrink.
  Width 2 is 9% faster than TP a card and 8% chained (1643 against 1781), memory-neutral; naive EP 4%, R=E 7%.
- At B1, width 2 ties TP (155.9 against 152.4 a card, 160.1 against 159.4 chained); the 13% win under uniform routing came from that run's TP arm, not from width 2, which read 155.9 / 160.2 in both runs.
  The uniform run's TP arm had one slow card (busiest minus mean card 24 us against 10 here; Fable review), so the B1 result stands as a tie until the interleaved drift control (section 6) repeats it.
- EPLB fitted on history again does no better than naive (2.5), and R=E reads 21% above TP at N=4 B1 under real routing against 10% below it under uniform, with the same mean card (118-120 us): its busiest card is unexplained and is rerun with per-card times (section 6).

## 3. Per op class: does N help? (crossover N, best split per phase)

From section 2, the shapes in the GGUF files (`/opt/claude-work/split2/m*.txt`) and the model.
"Crossover" is the N past which adding cards stops making that op faster on this rig.

### 3.1 Per op, measured (decode unless named, us a call or a layer)

Work is the bytes a card reads; link is what one card sends to its peers for the op's one-shot sum (4-byte floats); launches count a card's kernels, the sum apart.
N=8 is one card running its eighth with no sum ("8c"), except where a sum is named; no eight-card group ran (section 6).
"Crossover" is the N past which this op stops getting faster.

| Op (shape) | Work a card | Link a card | Sums | Launches | N=1 | N=2 | N=4 | N=8 | Crossover | Split |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| 27B ffn gate+up, row split (5120 x 34816 Q8_0) | 189 MB / N | 0 | 0 | 1 | 225.6 | 114.7 | 59.5 | 36.6 (8c) | past 8 | tensor |
| 27B ffn down, K split (17408 x 5120 Q8_0) | 94.7 MB / N | 20 KB x (N-1) | 1 | 1 | 118.2 | 67.7 | 50.9 | 21.9 + sum (8c) | 4-8 (sum at 8 not measured) | tensor |
| Inkling q, row split (2304 x 3072 Q8_0) | 7.5 MB / N | 0 | 0 | 1 | 14.7 | 8.8 | 5.0 | 3.0 (8c) | about 4 | tensor |
| Inkling attn_output, K split (3072 x 2304 Q8_0) | 7.5 MB / N | 9.2 KB x (N-1) | 1 | 1 | 13.3 | 17.1 | 19.2 | 7.0 + sum (8c) | 1 | none (or rows, no sum) |
| DeepSeek routed layer b1, TP (6 of 384 experts, MXFP4) | 113 MB / N | 20 KB x (N-1) | 1 | 4 | 330.3 | 216.1 | 183.4 | not run | about 4 (1.88x at 4; 78 us a card does not split) | TP at 2; at 4 width-2 hybrid ties TP on real routing (160.1 against 159.4) |
| DeepSeek routed layer b16, TP (about 85 distinct experts) | 1.6 GB / N | 330 KB x (N-1) | 1 | 4 | 4887 | 2828 | 1786 | not run | past 4 (2.81x at 4) | width-2 hybrid at 4 on real routing (1643 against 1781 chained) |
| DeepSeek routed layer, EP naive b1 / b16 | busiest card's experts | 20 / 330 KB x (N-1) | 1 | 4 | - | 241.9 / 3169 | 201.6 / 1918 | not run | | not chosen |
| Attention core, 1 KV head, T 640 b1 (head split) | KV 640 KB replicated, heads / N | 0 | 0 | 2 | 201.8 | 124.1 | 78.2 | 68.5 | 4 | head split |
| Row-local chain, prefill 2048 rows (10 kernels, sequence split) | rows / N | int8 twin (R/N) x 2304 B x (N-1) | 0 | 10 | 1068.8 | 591.3 + gather 285 | 348.2 + gather 459 | 163.9 (8c) | past 8 with the gather hidden | sequence split |

### 3.2 Per op class and phase

| Op class | Decode b1 | Decode b16 | Prefill pp2048 |
|---|---|---|---|
| Attention qkv/o and GDN projections (row split, then K split + sum) | tensor; crossover 2-4 for 7-30 MB calls (Inkling: 1, it loses), 4-8 for 27B | tensor; same bytes, 16x the dots, crossover 4-8 | tensor (compute-bound, splits cleanly) |
| Attention core, few KV heads | head split, no sum; gains only while the kernel is compute-shaped (2.3); replicate KV heads past their count | head split to 8 (2.3, b16 near linear) | head split or sequence split of queries |
| Linear attention / conv state (GDN state 27B: 48 x 128 x 128 f32 = 3.1 MB a layer, 302 MB a token) | head split (state splits with its heads, no sum) | head split; 4.8 GB a step at b16 makes it the largest per-batch read | head split |
| Dense FFN | tensor; crossover about 8 for 27B (3.1x at 4), 1-2 for small FFNs | tensor | tensor |
| Routed experts | tensor at N=2; at N=4 the width-2 hybrid (pairs split rows, experts cyclic over pairs) ties tensor on real routing (13% faster under uniform, 2.6); whole-expert EP loses 10-25% (2.6), EPLB from history adds nothing (2.5) | real routing: width-2 hybrid 8-9% faster than tensor at N=4, memory-neutral; naive EP 3-4% faster (2.6); uniform routing reversed both | tensor; EP balance needs a placement fitted on the same content (2.5), not measured |
| Router, norms, mix chains, gates (row-local) | replicate: launch-bound at about 7 us a kernel, no split helps; fuse instead | replicate | sequence split (2.4): -45% at N=2, -67% at N=4 with the gather hidden |
| Embedding / LM head | head: tensor by vocab rows (largest single call, 0.5-2.5 GB); embedding: lookup rows, none | same | head once per pass; split |
| Lookup memory (DeepSeek Engram 104 GB, Flash-Next per-layer embedding 28.8 GB) | none: a few KB a token, host or file residency | none | none |
| Drafter stages | split like the trunk while its products are above the crossover (DeepSeek DSpark stage about 200 MB); one card for drafters under about 15 MB a call | same | n/a |
| Layer split (stages) | adds nothing to one sequence's decode (stages run in turn); it is the capacity split | pays with requests pipelined over stages | pays with micro-batches over stages |

## 4. Whole model, per architecture

Decode b1 predicted with the products at 755 GB/s production (Q8_0; MXFP4 and routed calls at their measured lower rates), sums at the in-situ cost, and the replicated small-kernel time unchanged by any split.

| Model (file) | Today | Recommendation | Predicted |
|---|---|---|---|
| Qwen3.6-27B (qwen35, Q8_0, 27.2 GB read a token) | tw2 45, tw4 69 tok/s | keep tensor width 4 at decode; width 8 saves about 4 ms of products and adds about 3 ms of sums extrapolated across complexes, with the small calls 18-29% above the fit | tw4 69.4 (model), tw8 about 75 predicted, unmeasured (no eight-card contention in the bench) |
| Qwen3.6-35B-A3B (qwen35moe, 2.6 GB read a token) | tensor groups and layer split | tensor split everywhere; EP not for decode (2.2); at N=4 the 80 sums a token cost 1.2-1.4 ms against 0.65 GB/card of products | no change predicted |
| DeepSeek-V4.1-Flash (deepseek41, MXFP4, about 13 GB read a token) | 5x2 decode 33.8 tok/s, pp16384 1720-1850 | memory forces every byte stored once on ten cards; 5x2 is right for b1; a 10-card group (attention by its 8 output groups, experts over 10) cuts products from about 8.6 to 3.1 ms a token but adds about 80 sums at width 8-10 (about 3-5 ms extrapolated, cross-complex): no net gain predicted; the 21 ms a token outside products and sums is where the time is, and since the model explains only 9 of 29.6 ms this is not concluded | 5x2 for now; a routed layer at N=2 is 216 us TP against 242 us naive EP (2.6), so whole-expert EP across stages is not predicted to gain; pairs as a width-2 hybrid over more cards is the candidate (2.6) |
| Inkling-2-Mini (inkling2_loop, Q8_0) | decode tw2 76.5-88.9, pp2048 tw2 2465 / tw4 3342 | decode: keep attention products unsplit-equivalent (width 2 at most; width 4 loses on 7.5 MB calls, 2.1), experts tensor; prefill: sequence split of the replicated chain (INKPP10) | pp2048 tw2 2560 (gather serial) to 2700 (hidden), tw4 3580 to 4100-4300 |
| Qwen3.8-Flash-Next (qwen4exp, 111 GB with 28.8 GB lookup) | 3 stages of tw2 on six MI50s | lookup rows on host (none), experts and GDN tensor-split, layer split for capacity, row-local hyper-connection mix (4 streams, low rank 320) sequence-split at prefill | prefill: chain share not measured |
| MiniMax-M3.1-Flash (minimax-m3, 60 layers, 128 experts top 4, d 6144) | layer split | experts dominate (3 x 6144 x 3072 a chosen expert); tensor split; KV 4 heads: head split to 4, replicate KV past it | not modelled further (expert type 40 bytes not decoded by this study's reader) |

Calibration of the whole-model figures:
- 27B: one parameter (the replicated rest r0) fitted on tw4 gives r0 = 3.6 ms; tw2 then predicts 22.2 ms, 45.0 tok/s against 45 measured (0%); fitted on tw2 it predicts tw4 69.4 against 69 (+0.6%).
- Inkling decode tw2: with the one-card trace's 1540 small launches the model predicts 66.7 tok/s against 88.9 measured (-25%): the g2 build has fewer launches than the b7 trace, so this term needs the build's own launch count.
- Inkling one card, products alone: model 7.15 ms at 755 GB/s against 13.25 ms traced (-46%): routed and f32 gate calls run at 33% of HBM, so MoE products need their measured rate, not the dense one.
- DeepSeek 5x2: products about 8.6 ms and sums 0.4 ms explain 9 of 29.6 ms; the remaining 20.6 ms (about 2900 small launches at 7 us, not counted) is a fit, not a check.
- Microbenchmarks (section 2): the model is optimistic by a median of 8% (range -29% to +8%); the largest errors are small K-split products, where the in-situ sum is 3-5 us above the standalone pushbench.

## 5. Top three split changes by predicted gain

Reviewed by Fable (2026-11-27, agent a15ecf8cf69a4d266), whose findings are folded in above; XDEV review asked in the devlog.

1. **Sequence-split the row-local prefill chain, gather on a side stream** (INKPP10 is building it for Inkling; this study adds that the seam is generic: any op between two sums that is row-local, norms, mixes, router, gates, convs with a halo).
   Measured chain -45% at N=2 and -67% at N=4 with the gather hidden, -18%/-25% with it serial.
   Predicted Inkling pp2048 on the 165 ms row-local part (INKPP8): tw4 3342 to 4100-4300 tok/s hidden (about 3580 serial, and INKPP10 expects about 35 ms of exchange stall), tw2 2465 to about 2700.
   Owner: the model runtime's pass plan (`ModelPlan`, a row-local flag on the cut between sums) with the gather in the backend collective (`collective_core.hpp` shares form), no model-specific path.
2. **Routed experts as a width-2 hybrid at N=4**: each expert's rows split over a pair, experts cyclic over the pairs, one sum over the four cards; the same memory as tensor split.
   Measured on the DeepSeek-V4.1 layer (2.6), real routing: 160.1 against 159.4 us chained at b1 (a tie), 1643 against 1781 at b16 (-8%); under uniform routing it read -13% at b1 and +6% at b16. Ids are on the cards before timing, so the per-layer id dispatch is still to be charged.
   The first lever under it is the routed kernels' fixed part (78 us a card at b1, 713 at b16, not split by N), which helps tensor split most; its removal arms come first.
   Replaced by measurement: DeepSeek experts expert-parallel across the five stages (whole experts, predicted +3-5%): whole-expert EP loses 10-17% to tensor split at N=2-4 (2.6), and EPLB fitted on history does no better than naive placement (2.5).
   Owner: placement of routed tensors (`model/` shards, a group width per tensor) and the group collective; generic over MoE models, not DeepSeek-specific.
3. **Per-op width at decode for small products** (2.1): a K-split product with a 5120-float sum loses below about 15 MB at N=2 and 40 MB at N=4.
   Demoted by review: on Inkling at tw4, running attention as pairs saves 2.1 us on attn_output but loses 3.8 us on each of q, k and v, so the measured cells say net loss; it stays a candidate only for blocks dominated by K-split calls, after a whole attention block is measured at tw4 against pairs.
   Owner: tensor-split placement (`model/` shard rule), by bytes and sum cost.

Dropped by review: head split of the attention core past the KV head count is already the tensor-split rule (TENSOR-SPLIT: replicated KV heads), and no model here pairs one KV head with long dense decode (DeepSeek decodes 640 entries).
Not recommended, with measurement: whole-expert parallelism for decode inside one group (2.6: 10-17% slower than tensor at b1, 7-12% at b16 on the routed kernels; 2.2's stand-in bounded it at 17-68%), and DeepSeek EPLB with replicas fitted on load history at small batch (2.5: within 1-8% of naive, because the hot experts move with the content); any split of the launch-bound small-kernel chain at decode (25% of a 27B tw4 token, most of an Inkling and DeepSeek token): only fusion shrinks it, and it outranks every split change above for decode.

## 6. Open questions (planned measurements)

- Routed experts at N=8: the eight-card arm (`cases.ds.w8`, renderD128-135) queued 4.4 hours behind a hung card hold and did not run; it needs a COORD quiet window.
- The routed kernels' fixed part (2.6): removal arms (gate and up alone, down and combine alone at FF 2304/1152/576/288, an all-`kNoExpert` step) to name the term before tuning it.
- The width-2 hybrid with the per-layer id dispatch charged, at B 1/4/8/16 on real routing, beside an interleaved TP drift control (uniform, real and constant ids three times) and per-card step times; R=E at width 2 and a placement refitted within the prompt (2.5) on the cards.
- Widths 8 and 10 sums across root complexes and eight-card contention (only extrapolated here).
- Sum overlap with the next op's norm prefix (SUMS69 modes 2-4 exist; not rerun here).
- Split per phase: tensor for decode, sequence or data parallel for prefill, stages pipelined across requests at b16; sequence-split attention queries at prefill with KV replicated.
- llmx's DeepSeek sparse attention per layer at decode; Flash-Next and MiniMax prefill chain shares (hyper-connection mix, indexer) for item 1.
