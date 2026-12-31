# `src/cli/bench.hpp` - The bench command

[main](cli-main.md) parses the flags, whose defaults `BenchNumbers` holds there, and calls `cmd_bench` or, with `--model`, `cmd_bench_model`; what they share with the other model commands is in [model_command](cli-model_command.md).

- `bench`: `cmd_bench` (hot-path micro-benchmark, timed after one untimed matmul so that one-time setup such as the CPU pool's start stays out, then synthetic end-to-end TPS through `time_steps`, which runs the prefill and decode once untimed and resets before timing them, so the model's first-run setup stays out too),
  or with `--model` the matched real-model measurement: warm-up, then `--r`
  repeats of `pp N` and `tg N`, model time only, `--seqs N` for decode
  passes carrying one token of each of N sequences, `--depth N` for tests
  run on top of an N-token history filled outside the timer, `--profile`
  for device time per kernel, copies, idle and each stage's recordings (`Model::trace_stages`), and the driver's statistics of each kernel
  (registers, occupancy) where it reports them; after `pp` it prints the slices each timed prompt took (`Model::prefill_slices`).
  Its branch refuses `--profile` where `--device` lists the CPU, before any model is opened, and a profile prints each listed device's times apart, read through `Backend::kernel_times` and `Backend::kernel_statistics`, whose driver statistics only Vulkan gives.
  With `--drafter` it also times the rollback and, at each draft count up to `--draft-max`, a chain (asked of `infer::spec::Embedded` over the history, as `generate` asks it) and the verify after it (`Model::step` on a mark), which a profile reads by kernel in one more round.
  `BenchPhases` holds which phases run, all of them without `--phases`, read by `bench_phases` in [main](cli-main.md); the load and its budget stay those of all phases, so naming fewer changes neither the cache nor the placement.
  Every test starts from a cleared history, batched decode included, so the last prompt's blocks are back in the pool before its sequences take theirs.
  Batched decode (`batched_tg`) runs in the model's own context, whose arena the fit reserved for a ubatch and a row a sequence: each sequence takes its prompt through `Model::prefill` on that sequence, in ubatch-sized passes, and each decode pass goes through `Model::step` with an entry a sequence, so the bench makes no activation arena the fit did not plan.
  It tells `open_model` what each sequence holds at most, a batched one its prompt and its tokens, the one sequence its depth and the longer test, so the pool holds its sequences at once.
