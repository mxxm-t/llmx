# `src/core/link_clock.hpp` - a link's busy time

`core::LinkClock` measures how long a link, a disk or a card's copy path, had at least one transfer on it.
`enter` and `leave` bracket a transfer, or a `LinkClock::Use` does over its scope, on up to two clocks at once; transfers that overlap count their time once, so busy time against wall time says how full a link was and whether it ran one transfer at a time.
`busy_ns` includes a transfer still under way, `sum_ns` adds the transfers' own times, so over `busy_ns` it is how many ran at once on average, `uses` counts the transfers, `spells` the times one began while none was there, and `peak` is the most at once.
`clear` counts from now on and keeps a transfer under way in place.
Its users are the read queue's disk link ([read_queue](format-read_queue.md)) and the ring reader's per-wave clocks ([expert_ring](backends-expert_ring.md), `Copy`).
