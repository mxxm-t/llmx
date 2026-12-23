# `src/core/nap.hpp` - a sleep shorter than a timer tick

Windows rounds every ordinary timeout up to its timer tick, 15.6 ms unless the process asks for a finer one, so a 1 us `std::this_thread::sleep_for` takes 15.7 ms there.
`core::nap(d)` waits on a high resolution timer instead, with no spinning and no change of the process's tick; on every other system it is `sleep_for`.

- It sleeps about `d`, for a thread that looks again and again at a word another device writes and may not spin for as long as that takes.
  Its timer is one a thread, kept until the thread ends; a Windows without it (before Windows 10 version 1803) yields instead.
- `core::poll(done)` asks `done` until it holds, for 200 us giving up the time slice between two asks and then napping 50 us between them: a ticket's wait on a device with an expert ring (`GpuBackend::wait`) and that ring's reader waiting for a wave's tag ([Expert ring](backends-expert_ring.md)) use it.
- `core::wait_beside(cv, lock, pred, go_on)` waits on a condition variable and calls `go_on` without the lock every 50 us for as long as that says there is more to do, and asks `pred` no more once it held: the expert ring's reader between waves, and a wave's waits for the disk (`ReadQueue::wait`, `ExpertTier::await`).
  On Windows it naps between two calls, since a timed wait on a condition variable there lasts a whole tick.
- The host ring's threads use it ([GPU core](backends-gpu.md), Plain host memory).
- The file is out of the numerics fingerprint (`cmake/numerics-sources.txt`): it changes when a copy starts, not the bytes it moves.
