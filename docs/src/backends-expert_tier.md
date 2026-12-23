# `src/backends/expert_tier.hpp` - the host's one tier of experts read from their files

`ExpertTier` is the one owner of the experts the host keeps in memory of those a device expert cache reads from their files (`--expert-cache`, [MOE-OFFLOAD](../MOE-OFFLOAD.md), Expert homes).
`Model::make_tier` makes one for every partial cached layer whose stacks are all read from the file ([model-runtime](model-runtime.md)), and every device's ring reader takes and fills its frames ([expert_ring](backends-expert_ring.md), `copy_wave`).

- `ExpertTier(frame, frames, reserve, room, reads)` reserves address space for `frames` frames of `frame` bytes, the widest expert's frame (`ExpertShape::end`), rounded up to whole pages (`whole_pages`), commits none, and reads its budget: what it holds plus what `room` says the process may still take, less `reserve`, and never more than its frames.
  A tier of no frames, which `--expert-host 0` makes, serves nothing and reads every pull past it.
  `reads` is the queue every file read of an expert goes through ([read_queue](format-read_queue.md)), which `reads()` gives the ring's reader.
- `add_layer(n_expert, slots, shape, cards, seed, pool, dealt)` adds a cached layer: its slots, those `dealt` names of pool `pool`, the experts its cards start with by slot (its homes), which only the load's warm start reads, where its experts' bytes lie in a frame ([expert_shape](backends-expert_shape.md)), which must hold them, and each expert's share of the routing profile's picks, the seed of its need.
  Each stack starts as far into a page of its frame as it does in its file (`ExpertShape::at`), so a read around the file cache lands in the frame in place.
- `bind(layer, reader)` names the one device whose ring takes the layer's waves, as that ring first serves it (`ExpertRing::of`): a pull joins no other reader's fill in flight, so a second device is refused with an error.
- `tick(rows)` moves the clock by a step's rows, the pass's only call, one relaxed add; the clock is the rows through every layer over the layers, in tokens.
- `take(layer, pairs, n, uses, wave)` is the reader's call for a wave, pairs[2 p] = pool slot << 16 | expert as the ring's exchange holds them and pairs[2 p + 1] 1 where a reply's row picked the expert, under one mutex: it moves the layer's record of its slots (One need, below), adds the picks the layer's device counted since the last call to the needs (`heard_from`, below), and gives each pull its `Use`: the frame holding the expert, a frame to read it into first (`fill`), or none, which reads the file into the ring alone.
  `wave` (`ExpertWave`) says how its step was recorded: `pass` numbers the prompt pass the wave is of (Prompt passes, below), `holds` says it is a held one (Held layers, below), and with `backs` the tier keeps one copy (One copy, below).
  A frame comes free, from new pages inside the budget, or, for a reply's pull, from the least needed expert held, and only from one needed less than the newcomer (`give`, `victim`): a prompt's reads take only free frames and push no expert out.
  A frame is pinned from `take` to `done`, and a filling one serves no other pull, so no frame a wave reads or writes is let go.
- `done(uses, n, ok)` lets a wave's frames go; a filled frame is kept where the wave's copies all succeeded and given back otherwise, and a frame a device reads in place (`Use::held`) of a wave that succeeded stays pinned until `release`.
- `registrar(kind, make)` is the tier's one owner of frame registration, asked at the load, for each tiered layer before the frames are filled (`Backend::ready_frames`), and at each cached step by a device whose pull reads frames in place: the first device to ask gives its kind (`typeid` of the backend) and `make`, its registration of a frame's whole bytes (`Backend::pin_frame`), which the tier keeps for its life, as only ROCm on Linux gives one and its registration, made in HIP's one context, serves every ROCm device (a backend whose registration is per device, as a Vulkan import is, would need its own).
  Once set, a call is one atomic load and a type compare with no lock; a device of another kind is refused, reads its pulls through the ring and counts the step (`Counts::other_kind`); where its thread or `make` throws, the call reads nothing in place and counts the step (`Counts::unstarted`), and the next step asks again, so a device whose registration gives null cannot leave a later one with no frame pinned unseen.
  The first call starts the thread beside the reader, which from then on registers each frame `take` gives whose registration is unknown, a fill's at its commit, so a registration that ends while the reader reads the file serves that fill in place; no registration runs on the thread that records a pass.
  With nothing queued the thread asks the frames with an expert it has not seen, in frame order, so the load's warm frames are registered from the first step on rather than at their first pull; queued asks always go first.
  `pinned(frame)` reads how a frame's registration stands without the lock (`Pinned`: unknown, asking, yes or no); it moves from asking to yes or no only while a `Use` holds the frame and never back, and the answer stays until a shrink gives the frame's memory back, so a frame is registered once whichever card reads it, and a registration that throws counts as refused.
  No registration is made or dropped on the reader, since a drop waits on the devices' streams, and so on the reader's next ticket.
  A shrink's drops run on `kGivers` threads of their own, each taking one leaving frame whose ask is answered, dropping its registration and then giving its memory back.
  `hipHostUnregister` waits for every stream of the device the frame was registered on (ROCm 7.2.1, `ihipHostUnregister`), so the drops of one shrink wait for the same work side by side, and neither a registration nor a later shrink waits behind one slow drop.
  `Counts::asking` gives the frames whose registration the thread has still to make, asked or not yet seen; a frame whose drop is queued before its ask runs is not registered.
  `release(frames, n)` lets go the frames waves read in place kept.
- `refresh(now)` reads the room again, at most every `kReadEvery` (250 ms) unless `now`.
  The memory open to the tier is what is free and what its frames hold; the swing (`HostSwing`) is what the host's other uses take of it and return within two seconds time after time, the second largest such take of this period of ten minutes and the one before, by the clock and not by the count of readings, which come only while passes run. One peak of another program and memory it takes for good are no swing: each costs the tier that much once.
  A frame takes its memory as its bytes arrive and not as it is made, so the open memory lies between what is free with the filled frames (`Counts::filled`) and with all of them: a take counts by the least it can have been, and the tier grows only by what is left once every frame made is filled.
  With less free than the reserve, or than the swing where that is more, the tier gives memory back; it takes more only while the swing is free on top, so a use that comes and goes costs frames twice, not at each pass. Past the new budget it gives back free frames' pages first, then the frames of the lowest-ranked experts nothing pins, decommitting each (`core::HostPages::decommit`) after dropping its registration.
  A registered frame leaves on that thread, after any ask of the frame queued before it, and the thread starts before the first registration is asked for, so a frame is not asked for while it cannot start: dropping a registration may wait on the devices' streams, which may wait on the reader's next ticket, so the reader and a caller holding the mutex never drop one, and the frame counts against the budget until its memory is back.
  Its queue, a ring of an ask and a drop a frame, and the lists a shrink and the thread move frames between are reserved for every frame when the tier is made, so neither the reader, a shrink nor the thread allocates.
  The destructor ends that thread once the frames left are given back.
- `warm(layer, e)` gives the load a frame for an expert inside the budget, taking no other expert's, or null; the loader's stream fills it before any pass through the runs `Model::home_stacks` names into `data()`, the tier's pages, of `size()` bytes.
- `warm_ranked(every)` is the load's warm start: it gives `warm` frames to the experts no card starts with, highest seed first over every layer, a tie to the earlier layer and expert, until the budget ends, and with `every` false only to those the routing profile picked; with `every` it then gives the room left to the experts the cards start with, highest seed first, since a prompt's steps push those out of their slots and a later pull would read them from the file. `Model::make_tier` passes `every` where the budget holds every expert without a home.
- `holds(layer, e)` is where an expert's bytes are in the tier, or null while it has none or its frame is filling.
- `counts()` gives the experts the load filled, the pulls served, kept as read and read past the tier, the experts let go for another and the frames a shrink gave back, with the frames held, those with an expert, the budget and the frame's bytes, and the frames pinned for devices and refused, once a commit each, the steps of a device of another kind than the registrar's and those whose registrar did not start, with the time the thread beside the reader spent making those registrations, refused ones included, and dropping a shrink's registrations and giving their memory back; `Model::expert_cache_report` prints them as the `expert tier:` line.

## Held layers

A held pass runs every step of a layer before the next layer, so the same expert of a layer is picked at many steps while the card's slots, fewer than the layer's experts, turn over between them.
`take(..., pass)` with a pass that is not 0 is such a pass's wave (`ExpertRing::Source::pass`, from `MoeStep::pass`, the pass's generation).
A hold belongs to a pass and a layer, and opens at the pass's first wave of the layer: several passes hold layers at once, one pass may hold several layers, and a layer stays held while any pass holds it.
- Each expert the wave pulls keeps a frame until the last pass at its layer closes it: one it already has is marked kept, and a miss takes a frame whatever its need (`room_held`), a fresh one, else the least needed of a layer a held pass has closed, else the least needed of any other layer.
  A kept frame is no victim for any pull, a reply's included; the frames a wave holds meanwhile (`pins`) are counted apart and unchanged.
- With every frame kept the miss is read into the ring alone, since trading one kept expert for another saves no read.
- A layer a pass comes to while it still holds an earlier one is its early layer and ranks below every layer in use: its miss takes a fresh frame or a closed layer's, and otherwise is read into the ring alone.
- A held step is never a one-row step (`ExpertRing::Source::one_row`), so its one-row tail is no decode step, and its pulls add to a need what any pull adds that no reply's row picked.
- `close(pass, layer)` ends that pass's hold, and no other: with the layer's last hold the frames rank by their need again and the layer counts as closed, so the next held layer takes them first.
  The ring's reader calls it after the last wave of the layer's last step (`ExpertRing::request`), in the order the waves were recorded.
  A wave of no pass, a reply's between two held steps, closes nothing, and a pass's wave at another layer leaves its earlier layer held.
- `end_holds(pass)` closes every layer the pass still holds, for a pass that stops before its layers' last steps: cancelled, faulted, rolled back or its client gone (`Model::roll_back`).
  The pass calls it once it hands no more waves to a ring, as `roll_back` runs after its last recorded step and a pass's number is never reused (`Model::begin`), and waits for nothing: its waves still in a ring are filled later, and a wave of an ended pass is a wave of no pass, so it opens no hold.
  Its waves still in a ring come after and hold nothing (Prompt passes, below).
  `end_holds` allocates nothing and throws nothing, and one pass's end never touches another pass's holds or waves.
  A ring calls `wave_queued` under its own lock and the tier never calls a ring under the tier's, so the two locks are always taken ring first and form no cycle.
- A held wave that comes to a closed layer is a new prompt's, which clears the closed marks of every layer, those another pass in flight left included.
  That pass's early layer then finds no closed frame and reads its misses into the ring alone until a layer closes again; its running layer is not affected.
  A shrink under memory pressure takes kept frames like any other.
- `counts()` gives `held_reads`, the experts a held pass read from their files, with or without a frame, `held_passed`, those of them without one of their own, `held_hits`, the pulls a frame served, and `held_late`, the waves of a held pass that ended while they were queued; the `expert held:` exit line prints them.
  A prompt whose layers each fit the frames reads each expert of a layer once, so `held_reads` is at most layers times experts, while the card's slot pulls can stay above that.

## Open layers

The tier keeps one record a pool slot (`Slot`) and each layer's list of pool slots, ascending, as its wave scans them.
A slot's record is the layer and expert whose bytes it holds, whether that layer still finds the expert there (`seated`), as the device's owner word says, and the pool's serial when it last moved.
A lend and a return take the expert off the card but leave its bytes and its name in the record; only a pull of the slot replaces them, and the expert it overwrites is then copied back as any leaver is (Copy back, below), by its own layer's need and into a frame laid as its own layer's, whichever layer pulls.
So a lent slot's expert, the lender's, and a returned slot's, the borrower's, are not lost to the file while host memory has room for them.
- `lend_to(pass, layer, want, floor)` opens a layer for a held pass: it borrows up to `want` slots of its pool, empty slots first, then the other layers' residents by least need (One need, below), each lender keeping `floor` slots and at least one, since a view of 0 is the whole pool: its most needed residents, then empty slots, and returns each slot with its lender and the expert that held it.
  A layer open already adds the pass as a holder and borrows nothing, an open layer lends to none, and a lend that finds fewer than `want` is counted (`short_lends`).
- `give_back(pass, layer)` removes the holder; with the last, the borrowed slots go back empty to their lenders, which it returns, and the layer's experts in them leave the card, their bytes named until a pull takes the slot.
- `list(layer)` gives the layer's pool slots now, and `full(layer)` whether each of them holds an expert the layer finds there, which a step's plan reads as it is recorded (`ExpertRing::plan`): a lend, a return or a fault ends it, and the waves that fill the empty slots bring it back.
- `opened(pass)` gives the layers a pass holds open, which a pass that ends early gives back.
- `disown(pass)` hands every lend of a pass that ended early, open layers and room, to `kEnded`, which is no pass; `owed()` says whether one is out, `opened(kEnded)` names the layers, once for each ended pass, and `give_back(kEnded, ...)` returns them, a layer that a living pass has open too keeping its slots.
- `undo_lend(pass, layer)` undoes a `lend_to` the device never recorded: each slot goes back to its lender with the expert and `since` it had there (`Lend::since`), as the device still has it, unless a wave recorded before the lend has filled the slot since, unlike `give_back`, which empties them; the serial still moves, other holders keep the layer open borrowing nothing, and the open is counted in `failed_opens`, not in `opens`, `lent`, `returned` or `short_lends`.
- `restore(pass, layer, back)` undoes a `give_back` the device never recorded: the layer holds the returned slots open again, empty, as the device still lists them, and takes `back` by move, since the layer's borrowed list went with it.
`lend_to` chooses and reserves every destination before it moves anything, so a throw while it chooses leaves the tier as it was, and its moves run as one `noexcept` step over that storage; every list of the pool takes room there for all the pool's slots, so no later move into a list allocates, and `undo_lend` and `restore` allocate nothing, whoever else opened since, and can run while a `bad_alloc` is handled.
A wave recorded before a lend moved its slot can reach the reader after the move, as a lender's wave before the lend or the borrower's last waves before the give-back; the device's lend empties the slot after that wave, so each recorded step carries its pool's serial of lends and returns (`serial`, `ExpertRing::Source::serial`) and `take` seats a wave's expert only in slots that have not moved since (`Slot::moved`); in a slot that moved, one that came back included, the record takes the wave's expert as the bytes the device wrote there, not seated.
`counts()` gives `opens`, the open layers that borrowed, `lent` and `returned`, the slots they borrowed and gave back, `failed_opens`, the opens taken back, and `moved_pulls`, the pulls that seated no expert as their slot had moved, by layer in `moved_by_layer`; the `expert lend:` exit line prints them with `short_lends` and the model's own counts.
A held pass's own rows also lie in the pool's slots while it runs: `lend_room(pass, layer, n, floor)` takes the last `n` slots of the layer's pool out of every list and returns them with the experts they held, or nothing where another pass has the room, an open layer lists one of them or a layer would keep fewer than `floor`, which `room_bar` names for the error; `room_of` gives the pass that has it.
The rows overwrite the slots, so from then on they name no expert (`Slot::wiped`): a wave recorded before the lend seats none there, and a later pull into one copies nothing back.
`give_back` and `undo_lend` with `room` return and undo it as they do an open layer; `rooms` and `room_slots` count the passes and their slots, `room_experts` the experts taken off a card, and `room_hot` those of them needed more than some slot left there.
The model records each move as one `Backend::expert_lend` on the layer's queue (`Model::lend_layer`, [runtime](model-runtime.md)), whose words go into the pool's own state behind its ages, room the load gives for the most a lend can name (`ExpertSlots::lend_words`), so a pass allocates nothing for it.

A layer's close keeps the experts it needs most: the slots it gives back lose theirs, and during a long prompt those are often the most needed.
So where the pass's own close returns slots, `ExpertLend::need` carries `needs(layer)`, by expert the tier's need in picks less the count it has heard, modulo 2^32, to which the card adds its own count, so the choice has the prompt's picks the host has not read yet.
The backend then runs waves of the ring before the lend (`ExpertRing::close`): the most needed experts in the returned slots each take the slot of the layer's own list that is empty or holds the least needed expert, while that one is needed less, and `llmx_expert_pull` copies them from slot to slot.
Such a pair's entry word is `kInSlot` with the slot the expert leaves; `take` seats it as any wave's, by the serial from before the return, gives it no frame and counts it in `stayed`, not as a pull, while the expert that lost its slot leaves as after any pull, copied back before it is overwritten where a frame is free or less needed (`stayed_backs`).
Every pass on the card waits for such a copy, so unlike after a pull an expert is let go without one where it is needed no more than the least needed expert whose one copy a frame is, held and streamed frames left out, or by nobody (`stayed_dropped`).
A close after a fault moves nothing and still records its lend, so the card's lists stay the tier's until the fault is raised.
Only the layer's last holder returns slots, so a pass that leaves a layer another still holds moves nothing, and a failed pass's return moves nothing either, as its last pulls may not have landed.
Until the reader has those waves (`move_queued`, `move_filled`) the tier does not know what the layer's slots hold, so `lend_to` takes them after every other layer's; a pair whose slot a lend took all the same is counted in `stayed_moved`.

## A wave's pulls

`take(layer, pairs, n, uses, wave)` is the reader's call for one wave of `n` pulls: it moves the layer's record of its slots, counts each pull and gives each its `Use`, and every frame it gives stays held until `done`.
- `pairs[2 p]` is a pull's pool slot << 16 | its expert, and `pairs[2 p + 1]` is 1 where a reply's row picked it: it adds to the expert's need and may take a less needed expert's frame, where any other pull takes only free ones (One need, below).
- `wave` (`ExpertWave`) says how the step was recorded: `pass` is the prompt pass the wave belongs to, or none; with `holds` that pass keeps the layer's frames, and `last` marks a wave of its last step there.
- `wave.backs` says the layer's waves copy slots back, so an expert has one copy (One copy, below): no pull takes another expert's frame, and each expert that left the cards is offered a registered one by its need, except of a layer a prompt pass comes to.
- `wave.serial` is the pool's count of lends and returns when the step was recorded: a slot moved since takes the wave's bytes but no longer names its expert on the card (Open layers, above).

## One need

Each expert has one need, the decayed weight of the rows that picked it, and it alone ranks where an expert is kept: on a card, in host memory or only in its file.
The device counts them: a cached step's mark, or its lookup, adds each entry to a running count by expert in the layer's state, a card's hits and a prompt's rows too, and stores the counts it changed in a table in host memory (`ExpertSlots::picks`, which `heard_from(layer, table)` names).
A reply's row adds `kPick` (1024), which is a need of 1, and a row of a prompt that runs n rows `prompt_pick(n)`, `kPick / sqrt(n)` rounded to nearest and at least 1, so a prompt's rows together weigh as the root of their number: a long prompt says what its own reply will pick without pushing out the experts of the replies beside it.
n is what the prompt really runs (`RowRun::prompt`), so a short new turn on a long chat weighs by its new rows and not by the prefix it reuses, and a prompt read in several passes weighs the same in each.
The root holds one user's reply after a prompt and a reply beside another's prompt at once: rows at full weight cost the reply beside a prompt reads, a fixed cap needs a number no text gives (calculated by replay of recorded routes, 2026-12-22).
`take` adds what each count grew by since the last wave of the layer, modulo 2^32, so a table read late loses nothing and one read twice adds nothing.
A need of 1 adds `2^(t / kHalfLife)` at clock t, which `tick` moves by the weight of each step's rows, so a count read at any time is the sum of its picks each halved every `kHalfLife` (4096) tokens since, scaled by the same factor for every expert; past `2^512` every need is scaled down at once, which keeps their order.
The victim is the lowest need, a card resident's included, except where the layer's waves copy back (One copy, below).
Card residency is a record of two parts: a pool's slots by the expert each holds (Open layers, above), and by layer and expert the layer's pull count when it came into a slot, which `add_layer` starts from the load's cards and `take` moves for each pull that names a slot, a prompt's too.
`reseat(layer, cards)` rewrites it where slots change outside a wave, with none in flight: `Model::restore_homes` gives the homes it put back.
`empty_pool(layer)` empties the record of every slot of the layer's pool as a ring's fault empties the slots (`ExpertRing::raise`), those of layers that have not run and one already back with its lender included; the layers' lists stay, and a lend of the pool's room that is taken back after it (`undo_lend`) returns its slots empty.
`seated(layer, expert)` gives the layer's pulls since the expert came into a slot, or none off the cards, under the tier's mutex; `warm_ranked` reads the record for the experts a card holds.
The record is kept on every backend whose cached layers have a host tier, as it comes from the waves and the model alone.

## Copy back

Where a layer's waves copy slots back (`ExpertWave::backs`, which the ring sets when its source's device reads frames in place and the load made that device's slot stream, `Backend::ready_frames`), each expert a pull takes the slot of and the tier has no frame for is offered a registered frame by its need.
`registered` gives a free frame the registrar holds as registered, else that of the first registered frame by `Rank` (One copy, below) a wave, a read, a held pass or the prompt rule does not keep, and the frame stays pinned and filling from `take` to `release`: a shrink keeps it, a pull of its expert meets it filling and reads through the ring (`Counts::met_filling`), and `done` leaves it held.
`release`, once no device reads the half's frames, keeps each copied-back frame as its expert (`Counts::kept`) or, where the wave could not queue the copy (`Use::lost`), gives it back (`Counts::lost`).
A leaver offered no frame is let go and counted once, by the first of these causes that holds, so `left` is the sum of them, `kept`, `lost` and the copies still under way:
- `unregistered`: a frame that would have done is not registered yet, or was refused. This one is a loss, as the expert's next pull reads its file.
- `ruled`: only the prompt rule or a held pass keeps such a frame (Prompt passes, below).
- `busy`: a wave or a read holds each such frame; a wave holds those its pulls read in place until its half is filled again, which weighs more the fewer frames there are.
- `outranked`: every frame's expert is needed as much or more; `unneeded`: the same for a leaver of no need.
The frames are registered beside the load, so the first pass finds them ready.
Where the devices refused every frame asked so far `take` drops `backs`, so the pulls keep what they read as where nothing is copied back; frames refused beside registered ones keep the experts they have.

## Giving frames back

Each frame starts a 2 MiB block of its own: `pitch()` is the frame's bytes rounded up to 2 MiB, frame f lies at `data()` + f x `pitch()`, and only its first `frame()` bytes are ever committed, so the rest is address space and the budget counts what is used.
`at` and `index` alone turn a frame's number into its address and back, for the tier, the ring's pull entries and its landings.
Where the kernel splits a mapping inside a 2 MiB block that lies wholly in it, it tells the devices that the block changes, and the driver stops every queue of the process until it has mapped the block again; frames packed one after another are one mapping, so giving one back did that to its neighbours.
Measured on one MI50 (renderD131, three rounds) giving back 32 locked frames of 2.6 MB one by one with a mapping over each: packed frames stopped the queues for 12 to 27 ms, also without huge pages; with a page between frames, with frames 4 MiB apart and with adjacent frames of 4 MiB, 0 ms.
Each commit asks for large pages behind the frame (`core::ask_large_pages`), since the driver registers a frame page by page for every device; the frame's last, partial block stays on small pages.
Measured on MI50s with `hipHostRegister`, 280 frames of 18.8 MB: 11.72 ms a frame for four cards on 4 KiB pages and 2.05 on 2 MiB pages, 0.98 and 0.20 for one; reading a registered frame runs at the same rate on both.
Where the system gives none the frames work the same on small pages, and `large_page_bytes()` tells how much of them lies in large ones, the last figure of the `expert tier:` line.
A frame takes two mappings (`kFrameMappings`), of the 65,530 Linux gives a process by default (`core::mappings_allowed`); past them every `mmap` of the process fails, so the load gives the frames at most half of them and says so where that is fewer than the experts.

## One copy

Where a layer's waves copy slots back, an expert has one copy off its file, on its card or in a frame, so host memory holds what the cards do not.
- A pull takes no other expert's frame: its file read lands in its ring entry, or in a frame no expert has, which costs none its place.
- The victim is the first by `Rank`: a frame whose expert is also on a card goes before any one copy, the expert surest to stay on its card first, then the lowest need.
  How sure is the share of its layer's slots of pulls still to come before the slots, which give up the least recently used, could give it up; a full turn after it came in, its card must have used it again and the share starts over.
- With no second copy to take, a leaver is let go where the least needed one copy is needed as much as it.
- A frame a held pass keeps is no victim, on a card or not, and `room_held` takes frames in the same order within a closed layer and outside one.
`Counts::seated` is the frames whose expert is on a card too, those still filling left out.
A layer whose waves copy nothing back ranks a card's expert by its need alone, since it would be read from its file when it leaves.

## Prompt passes

`Model::begin` numbers every prompt pass of a tiered model (`Pass::tier_pass`), and its cached steps carry the number to the ring's `Source`; a held pass is one whose steps also hold their layers.
The tier keeps a flight for each such pass from its first wave (`wave_queued(pass)`, from `ExpertRing::request`, which may throw before the wave is queued) until it has ended and every ring's reader is done with its waves (`wave_filled(pass, layer)`).
`end_pass(pass)` ends one whose last stage is recorded (`Model::stage_commit`), and `end_holds` one that stops; as the flight goes, any layer the pass still holds closes.
A flight records the last layer its pass came to, and a prompt wave's leavers take frames only of layers every flight has gone past (`distances`), so no prompt loses the experts of the layers ahead of it, nor those its next wave pulls at the layer it is at.
This holds for a reply's leaver beside a prompt too: letting it take frames of the layers ahead saves the reply 5 to 8% of its disk reads and costs the prompt 4 to 19% (calculated, DeepSeek-V4.1-Flash routes of two users, 2283 frames).
A leaver only this rule leaves without a frame is counted (`Counts::ruled`); a short prompt keeps no frames.
`counts().flights` is 0 once every pass has ended and every ring has drained.
`settle` counts a host wait for a wave's copies back (`back_syncs`), and where that wait threw it proves nothing of what landed, so `strand` keeps its frames pinned and filling for good (`stranded`).
`Counts::seated` counts the frames whose expert a card slot also holds, by the slot record: the tier line's "M also on a card".

Gotchas: the bytes a pull copies are the file's either way, so where an expert comes from never changes a result.
