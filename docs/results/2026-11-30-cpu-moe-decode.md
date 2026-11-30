# `--cpu-moe` decode, 2026-11-30

The CPU MoE decode step reads each picked expert once, and `--cpu-moe` decode rose from 19.53 to 22.87 tok/s (+17 percent).
The change is in the CHANGELOG line "The CPU MoE decode step reads each picked expert once" and in [CPU backend](../src/backends-cpu.md).

## What was measured

- Model: Qwen3.6-35B-A3B, Q4_K_M GGUF, default dtype.
- Device: one MI50 (ROCm) with the experts on the CPU, `--cpu-moe`, `--threads 8`.
- Command: `llmx bench --cpu-moe --threads 8 --p 64 --n 64 --r 3`, tg64 is the decode figure.
- Depth: prompt of 64 tokens, no deeper context.
- Eight blocks, each running main, the stack and a control in turn; block order and per-block figures are in docs/STATUS.md.

## Arms

| arm | commit | tg64 tok/s | change |
|---|---|---|---|
| main before | 2c9c29872 | 19.53 | |
| stack (two CPU MoE commits) | 69504374f | 22.87 | +17 percent |
| control (main plus an unused function) | not recorded | 19.66 | |

The figures are means over all eight blocks.
The control has the same speed as main, so the gain is not a code-layout effect.
A single earlier cell on 2026-11-29 (main f92898f77 against the two changes, load 20 to 24) read 9.90 against 11.22 tok/s (+13 percent) at the same flags.
The two cells differ in host load and are not averaged.

## Noise

- Spread of tg64 between main runs: not recorded.
- Two further blocks, run with 8 threads on 4 CPUs, are not used.
- The same blocks measure prompt speed pp64: main 49.01, stack 48.30 tok/s (-1.45 percent, one-sided 95 percent bound -3.96).
- A loss in pp64 of under about 4 percent is not excluded, and two early blocks read the stack 13.3 and 9.1 percent below main with the cause open.

## Limits

- One model and quant, one card, 8 CPU threads, decode at a 64-token prompt.
- Not measured: other quants, deeper context, a quiet host, another machine, a reference runtime.
- Greedy ids equal main's on the cell of 2026-11-29 (32 tokens).

## Repeat

- Build main and the stack head the same way, each from its own commit.
- Run the command above with `--model` set to the file, alternating arms, at least eight blocks.
- Record each binary's `--version` and the host load.

Date: 2026-11-30.
