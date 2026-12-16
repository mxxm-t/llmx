# backends/cpu/prefill_placement.hpp

Backend-private Windows CPU placement for one synchronous prefill call.
`CpuBackend::run_prefill` owns the helper and dispatches apply/restore on the
same persistent pool participants. Placement-specific Windows types stay out of the model and CLI layers.

A pool of two or more workers qualifies on a single processor group with homogeneous efficiency classes and at least as many allowed physical cores as workers.
Every worker takes the same mask: the first allowed logical processor of every allowed core, so no worker runs on a core's second logical processor and no two share a core's execution units.
The scheduler still picks which of those cores each worker runs on, so a worker whose core is busy can move; pinning each worker to a core of its own made the pool's barrier wait on any one busy core and read 3% slower at 4 workers on the R9700 box ([device tuning](../DEVICE-TUNING.md)).
The count is the pool's, not a tuned constant: what placement removes is two workers meeting on one core, which any count that fits on separate cores can suffer and one worker cannot.
Placement stays within incoming process and thread masks; cleanup restores the original masks.
The process mask is the one `core::group_affinity()` reads ([cpus](core-cpus.md)), which gives none unless the process's threads lie in one processor group.
One worker, more workers than allowed physical cores, unsupported topology and non-Windows builds pass through.
There is no runtime flag, environment setting or NUMA memory policy.

Apply is all-or-fallback: a partial or unverified setup is restored before the
body runs without placement. Original masks and thread identities are checked
on cleanup, including when the body throws. Cleanup retries participants still needing restoration once and reports the
first cleanup failure even if recovery succeeds. Persistent OS refusal cannot
guarantee restoration or safe reuse; it never becomes a silent success.

The helper stores policy and per-participant state, not model state. It adds no
concurrent-submission support. Each backend still requires a single caller.
