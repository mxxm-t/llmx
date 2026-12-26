# `src/backends/long_waits.hpp` - device waits that last too long

A queue that stops without an error leaves its waiter waiting for as long as it is stopped, as three ROCm processes did beside another card's reset on 2026-12-26 (issue 3106).
`LongWaits` is the one owner of how long a wait may last before llmx says so, and of the words it says it in; every `Backend` has one (`long_waits`), with the device's name as `--device` gives it.
It never ends a wait, throws or ends the process: a waiter's caller frees memory behind the wait, and no recorded case has shown whether such a wait comes back.

- `LongWaits::Wait` stands on the waiter's stack for one wait, and the waiter calls `look` between its asks.
  Past the limit it writes one line through `core::note` with the device, what is waited for, its number and the seconds so far, again each time the wait has doubled, and one with the whole time where the wait ends.
  Of several waits on one device past the limit one writes the lines, so a ticket two threads wait for is told once.
- `seconds()` gives how long the device has had a wait past the limit, 0 while it has none, from atomics alone, so any thread may ask.
  Where such waits overlap, it counts from the start of the first of them until the last has ended.
  `Model::long_wait` asks every device of the model, and `/v1/health` answers by it ([SERVER](../SERVER.md), A device that does not answer).

ROCm's and CUDA's `wait` looks at each turn of its poll ([GPU backends](backends-gpu.md), Host waits), and Vulkan's timeline waits between slices of a second ([Vulkan](backends-vulkan.md)).
Not covered are the runtime's own blocking calls, a stream or an event synchronised on (`stream_sync`, `event_sync`, the launch pacing's `pace` among them), and Vulkan's queue thread held inside a driver call.
`sync` waits for its last tickets through `wait` first, so a stopped queue is told from there.

## The limit

`kLimit` is 120 s, above the longest single submission.
No submission's own time is on record near it; the figure rests on what a submission holds.
A held prompt pass submits each wave of experts by itself, and the wait is for the submission before it ([passes](model-passes.md)), so one submission holds a layer group or one wave with its pull, never a whole prompt.
Whole prompts with experts off the card took 19 to 44 s where recorded (docs/STATUS-2026-12.md, A long prompt is read whole beside replies, which go between its waves), each over many submissions.
Calculated, a wave that read 16 GiB of experts from its disk would pass the limit below 143 MB/s.
A limit too low costs log lines and a health of 503 while the slow submission runs, and nothing else.
A test sets a shorter one in `limit`.
