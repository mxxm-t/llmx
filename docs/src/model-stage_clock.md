# `src/model/stage_clock.hpp` - the host times a model keeps of its stages

`infer::StageClock` is the one owner of what `Model` measures of its stages' recordings on the host; `Model` holds one (`clock_`) and its public calls hand its readings on unchanged.

- `replied(s, ms)` takes a replies' stage s recorded whole, the host's own time in it without its waits for the residual, lookup rows and sums, which `Model::record_stage` measures; `reply_ms(s)` is the median of the last eight (`recording_median`, [slicing](model-slicing.md)), 0 before one, which `Model::reply_host_ms` gives the scheduler and `pace_pass_stage` covers.
  Only the stage's recording thread writes a stage's ring; the median is an atomic that any thread reads.
- `paced(idle, keep)` counts one pacing wait of `pace_pass_stage`, whether it found every queued group retired and the groups it kept queued; `pacing()` gives the counts (`Model::pacing`, docs/API.md, passes.since_start) and `forget()` zeroes them (`Model::forget_counts`).
- `trace(on)` starts or stops keeping each recorded stage's times, `traced` appends one stage's under the trace's lock, and `take()` hands over those kept since the last call (`Model::trace_stages`, `Model::stage_times`, `bench --profile` and `llmx-split-check`).
  A `Time` is a stage's recording start and end in milliseconds from the trace's start, its wait for the residual's sender and its write into the device, and whether the residual came behind a device-side wait (`direct`).
