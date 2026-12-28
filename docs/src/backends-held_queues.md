# `src/backends/held_queues.hpp` - the time a driver kept the queues stopped

A driver may stop every queue of a process for a while and start them again without an error: AMD's kernel driver does so each time the system moves or takes away host memory a device has mapped.
Replies stand still for that time, and nothing else of llmx shows why (issue 3710).
`HeldQueues` is the one owner of the count, of the line that tells of it and of its words; every `Backend` has one (`held_queues`), with the device's name as `--device` gives it.

- `take` keeps a reading, the ms since the process opened the device and the last stop's cause; the backend's own watch calls it, at its start and once a second.
- `ms()` gives the last reading from an atomic, so any thread may ask; nothing where the system does not say, which is not 0.
  `Model::held_queues` asks every device of the model, and `/v1/health` gives them ([SERVER](../SERVER.md), Queues the driver stops).

ROCm on Linux takes its readings from `KfdHolds` ([ROCm backend](backends-rocm.md)); CUDA, Vulkan, the CPU and ROCm on Windows say nothing.

## The line

The line comes once a process, on the first device whose count reaches `kTold`, 100 ms: a stop reaches every card of the process at once, so one line a card would say the same thing again.
Loads were seen to end with 0 to 2 ms on the count, and the pauses users saw had hundreds or thousands (measured on MI50s, issue 3710), so 100 ms is above the one and below the other.
