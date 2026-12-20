# `src/backends/expert_tier.hpp` - the host's one tier of experts read from their files

`ExpertTier` is the one owner of the experts the host keeps in memory of those a device expert cache reads from their files (`--expert-cache`, [MOE-OFFLOAD](../MOE-OFFLOAD.md), Expert homes).
`Model::make_tier` makes one for every partial cached layer whose three stacks are read from the file ([model-runtime](model-runtime.md)), and every device's ring reader takes and fills its frames ([expert_ring](backends-expert_ring.md), `copy_wave`).

- `ExpertTier(frame, frames, reserve, room)` reserves address space for `frames` frames of `frame` bytes rounded up to whole pages (`whole_pages`), commits none, and reads its budget: what it holds plus what `room` says the process may still take, less `reserve`, and never more than its frames.
  A tier of no frames, which `--expert-host 0` makes, serves nothing and reads every pull past it.
- `add_layer(n_expert, slots, stride, cards, seed)` adds a cached layer: its slots, the experts its cards start with by slot (its homes), each stack's stride, which together must fit a frame, and each expert's share of the routing profile's picks, the seed of its count.
- `tick(rows)` moves the clock by a step's rows, the pass's only call, one relaxed add; the clock is the rows through every layer over the layers, in tokens.
- `take(layer, pairs, n, one_row, uses)` is the reader's call for a wave, pairs[2 p] = slot << 16 | expert as the ring's exchange holds them, under one mutex: it moves the layer's slot mirror (which expert each slot holds, and since which of the layer's pulls), adds each pull's weight to its expert's count, 1 for a one-row step and `kPromptPull` (0) for a prompt's, so a prompt's reads only fill free frames, and gives each pull its `Use`: the frame holding the expert, a frame to read it into first (`fill`), or none, which reads the file into the ring alone.
  A frame comes free, from new pages inside the budget, or from the lowest-ranked expert held, and only from one ranked below the newcomer (`room_for`, `victim`).
  A frame is pinned from `take` to `done`, and a filling one serves no other pull, so no frame a wave reads or writes is let go.
- `done(uses, n, ok)` lets a wave's frames go; a filled frame is kept where the wave's copies all succeeded and given back otherwise.
- `refresh(now)` reads the room again, at most once a second unless `now`; past the new budget it gives back free frames' pages first, then the frames of the lowest-ranked experts nothing pins, decommitting each (`core::HostPages::decommit`).
- `warm(layer, e)` gives the load a frame for an expert inside the budget, taking no other expert's, or null; the loader's stream fills it before any pass through the runs `Model::home_stacks` names into `data()`, the tier's pages, of `size()` bytes.
- `warm_ranked(every)` is the load's warm start: it gives `warm` frames to the experts no card starts with, highest seed first over every layer, a tie to the earlier layer and expert, until the budget ends, and with `every` false only to those the routing profile picked; with `every` it then gives the room left to the experts the cards start with, highest seed first, since a prompt's steps push those out of their slots and a later pull would read them from the file. `Model::make_tier` passes `every` where the budget holds every expert without a home.
- `holds(layer, e)` is where an expert's bytes are in the tier, or null while it has none or its frame is filling.
- `counts()` gives the experts the load filled, the pulls served, kept as read and read past the tier, the experts let go for another and the frames a shrink gave back, with the frames held, those with an expert, the budget and the frame's bytes; `Model::expert_cache_report` prints them as the `expert tier:` line.

Ranking: each expert has one count, its decayed pulls.
A pull adds `2^(t / kHalfLife)` at clock t, so a count read at any time is the sum of its pulls each halved every `kHalfLife` (4096) tokens since, scaled by the same factor for every expert; past `2^512` every count is scaled down at once, which keeps their order.
The victim is a stable card resident before any other, then the lowest count: an expert that came into a slot of its layer at least `slots` of the layer's pulls ago and is still there has been used again by the card since, as the slots give the least recently used one up, so the card holds it and its frame is the cheapest to give.
An expert a card took recently, which the card may soon evict, keeps its frame.
Card residency is known only from the waves' pairs, so a card's hits are invisible here and the ranking counts pulls, the demand the cards leave to the host, not picks.

Gotchas: a fault leaves the slot mirror as the waves last named it, which only shifts the ranking; the bytes a pull copies are the file's either way, so where an expert comes from never changes a result.
