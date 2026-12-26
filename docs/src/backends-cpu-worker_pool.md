# `src/backends/cpu/worker_pool.hpp` - the CPU backend's worker pool

The bodies are members of `CpuBackend`, declared with their contracts in its class in `cpu_backend.hpp`, which includes this file after the class; that file's page says how they compute and why ([backends-cpu](backends-cpu.md)).

- `start_pool`, `stop_pool` and `worker`: the threads, started by the first dispatch that needs them, and the loop each runs.
- `run_on_workers` and `run_entrants`: one job in which every participant runs its own part, and one that a worker may join late or miss.
- `run_parallel`: one part a thread, handed out through `tasks`, so the caller runs what no worker has begun.
- `run_prefill` holds the Windows placement around a prompt ([placement](backends-cpu-placement.md)).
- `parallel_for`, `tasks`, `spread`, `chunk` and `split_rows`: the ways an op splits its work, by index, by shared task, by row, by span of elements and by range of rows.
