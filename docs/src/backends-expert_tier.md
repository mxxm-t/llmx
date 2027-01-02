# `src/backends/expert_tier.hpp` - the host's one tier of experts read from their files

`ExpertTier` is the one owner of the experts the host keeps in memory of those a device expert cache reads from their files (`--expert-cache`, [MOE-OFFLOAD](../MOE-OFFLOAD.md), Expert homes).
`Model::make_tier` makes one for every partial cached layer whose stacks are all read from the file ([model-runtime](model-runtime.md)), and every device's ring reader takes and fills its frames ([expert_ring](backends-expert_ring.md), `Copy`).
The bodies of its forecasts are in [expert_forecast](backends-expert_forecast.md) and those of its reads ahead in [expert_stream](backends-expert_stream.md), which the header includes after the class.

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
  With nothing queued the thread asks the frames with an expert it has not seen, in frame order, so the load's warm frames are registered from the first step on rather than at their first pull; queued asks and drops always go first.
  `pinned(frame)` reads how a frame's registration stands without the lock (`Pinned`: unknown, asking, yes or no); it moves from asking to yes or no only while a `Use` holds the frame and never back, and the answer stays until a shrink gives the frame's memory back, so a frame is registered once whichever card reads it, and a registration that throws counts as refused.
  No registration is made or dropped on the reader: one may wait on the process's registrations, which a drop holds while it waits on the devices' streams, and so on the reader's next ticket.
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
- `came(layer, slot, e)` says where the last pull into the slot had expert `e`'s bytes, a byte `take` stores in the slot's record it writes anyway, and `each_frame` goes over the whole frames; both are for the check of the slots (`tools/slot_check.hpp`).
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
- `lend_to(pass, layer, want, floor)` opens a layer for a held pass. It borrows up to `want` slots of its pool, empty slots first, then the residents of layers no prompt pass comes to any more, then those of layers still to run, each by least need (One need, below). The resident's own layer determines whether a pass may need it again, even in a slot borrowed from another layer. Each lender keeps `floor` slots and at least one, since a view of 0 is the whole pool. It keeps its most needed residents, then empty slots. Each loan records the lender and the expert that held the slot.
  A layer open already adds the pass as a holder and borrows nothing, an open layer lends to none, and a lend that finds fewer than `want` is counted (`short_lends`).
- `give_back(pass, layer)` removes the holder; with the last, the borrowed slots go back to their lenders, which it returns, and the layer's experts in them leave the card, their bytes named until a pull takes the slot.
  With `stay`, which a pass's own close asks for, those experts stay on the card in the slots they are in, until a pull or a lend takes the slot.
- `list(layer)` gives the layer's pool slots now, and `recorded(layer, share)` the pool's serial and whether each of them holds an expert the layer finds there, which a step's plan reads as it is recorded (`ExpertRing::plan`): a lend, a return or a fault ends it, and the waves that fill the empty slots bring it back.
- `opened(pass)` gives the layers a pass holds open, which a pass that ends early gives back.
- `disown(pass)` hands every lend of a pass that ended early, open layers and room, to `kEnded`, which is no pass; `owed()` says whether one is out, `opened(kEnded)` names the layers, once for each ended pass, and `give_back(kEnded, ...)` returns them, a layer that a living pass has open too keeping its slots.
- `undo_lend(pass, layer)` undoes a `lend_to` the device never recorded: each slot goes back to its lender with the expert and `since` it had there (`Lend::since`), as the device still has it, unless a wave recorded before the lend has filled the slot since, unlike `give_back`; the serial still moves, other holders keep the layer open borrowing nothing, and the open is counted in `failed_opens`, not in `opens`, `lent`, `returned` or `short_lends`.
- `restore(pass, layer, back)` undoes a `give_back` the device never recorded: the layer holds the returned slots open again, as the device still lists them, with the experts `give_back` left in them, and takes `back` by move, since the layer's borrowed list went with it.
`lend_to` chooses and reserves every destination before it moves anything, so a throw while it chooses leaves the tier as it was, and its moves run as one `noexcept` step over that storage; every list of the pool takes room there for all the pool's slots, so no later move into a list allocates, and `undo_lend` and `restore` allocate nothing, whoever else opened since, and can run while a `bad_alloc` is handled.
A wave recorded before a lend moved its slot can reach the reader after the move, as a lender's wave before the lend or the borrower's last waves before the give-back; the device's lend empties the slot after that wave, so each recorded step carries its pool's serial of lends and returns (`serial`, `ExpertRing::Source::serial`) and `take` seats a wave's expert only in slots that have not moved since (`Slot::moved`); in a slot that moved, one that came back included, the record takes the wave's expert as the bytes the device wrote there, not seated.
`counts()` gives `opens`, the open layers that borrowed, `lent` and `returned`, the slots they borrowed and gave back, `failed_opens`, the opens taken back, and `moved_pulls`, the pulls that seated no expert as their slot had moved or a group member's fault had emptied it since, by layer in `moved_by_layer`; the `expert lend:` exit line prints them with `short_lends` and the model's own counts.
A held pass's own rows also lie in the pool's slots while it runs: `lend_room(pass, layer, n, floor)` takes the last `n` slots of the layer's pool out of every list and returns them with the experts they held, or nothing where another pass has the room, an open layer lists one of them or a layer would keep fewer than `floor`, which `room_bar` names for the error; `room_of` gives the pass that has it.
The rows overwrite the slots, so from then on they name no expert (`Slot::wiped`): a wave recorded before the lend seats none there, and a later pull into one copies nothing back.
`give_back` and `undo_lend` with `room` return and undo it as they do an open layer, but that an undo puts no expert back into a slot which a wave recorded before the lend filled or a close's move emptied since (`Slot::passed`); `rooms` and `room_slots` count the passes and their slots, `room_experts` the experts taken off a card, and `room_hot` those of them needed more than some slot left there.
`spare_slots(layer)` is how many of the pool's slots the running replies do not need, which the model gives a prompt's next pass for its rows (`Model::pass_rows`); where no reply runs it is all of them.
A reply needs a slot where the expert it would hold, one of the pool's most needed, is expected to be picked before the pool's slots turn over once: the replies' misses are the needs of the experts past those, so an expert stays while its need times the slots is at least their sum.
A cache that holds a small part of what the replies pick lends nothing this way, and one with slots to spare lends those; the rule has no size, time or speed of its own.
The room is still the pool's last slots, so a needed expert there is pulled once more, into a slot whose expert is needed less.
The model records each move as one `Backend::expert_lend` on the layer's queue (`Model::lend_layer`, [runtime](model-runtime.md)), whose words go into the pool's own state behind its ages, room the load gives for the most a lend can name (`ExpertSlots::lend_words`), so a pass allocates nothing for it.

## Links

`core::LinkClock` ([link_clock](core-link_clock.md)) is a link's busy time: transfers that overlap count their time once, so a link that runs one at a time shows it.
The disk link is the read queue's (`reads()` gives the queue and `format::ReadQueue::link` its link, [read_queue](format-read_queue.md)), on which every file read of an expert counts, a wave's and a read ahead's, piece by piece; `counts()` gives it as `disk_ns`, `disk_reads` and `disk_peak`.
A card's copy link is its ring's reader, which fills one wave at a time: `ExpertRing::Copy` times each wave's file reads and its copies, to the ring from memory and from a slot to a frame, on two clocks of its own and adds them to the layer's `ExpertSlots::RingCounts` as `disk_ns` and `copy_ns`, beside `read_ns`, the whole fill, and `wait_ns`, the reader's wait for the device to reach the wave.
A wave that copies from memory and reads a file ends with its reads, so its `mixed` count and `held_ns`, the time from its last copy from memory to its end, measure what copies waited for reads of their own wave.
`Model::expert_cache_report` prints them as the `expert links:` lines, one for the disk and one for each device, by its name, and kind of pass, a decode line with its times a token, and `/v1/health` gives them as `experts.since_start.links` (docs/SERVER.md, Protocol).
The card's compute is not among them: the host sees only how long the reader waited for a wave, in which the card ran its step, and how long it filled one, during which a pull may have waited.

## Forecasts

The tier reads experts ahead of the step that picks them, from forecasts, so a decode step finds in memory what it would have read from the file while the card waited.
- `ExpertPredictor` is a source of forecasts: `forecast(from, to, h, rows, nin, k, p, n_expert)` raises `p[e]` to the probability that the tier's layer `to` picks expert e, given the `rows` rows of `nin` floats that entered layer `from`'s router, and `forecast_next(layer, h, rows, nin, k, p, n_expert)`, empty by default, the probability that `layer` picks it at the next token; `predictor(p)` adds a source, numbered from 0 in the order added, and `foresee` takes each one's forecast by itself.
- The next-token source (`History`) names the experts the layer's router picked at its last step, each at the measured share of the names at its place in a row's picks that the next step picked (`next_share` over all places).
- The first source is router-ahead (`RouterAhead`): layer `to`'s router, whose copy `router(layer, w, nin, rule)` takes once (`wants_router` until then), applied to those rows (`rank`); a row's first k experts each get the share of the experts named from that many layers back at their place, first to k-th, that this layer then picked (`share`), so the likelier names are read first; an expert that several rows name has its best place. `calibrate` measures it at every step: the layer's own router on its own rows against the experts each distance named for it, the next token's at distance 0. It counts names and picks (`Tally`) by layer, distance and place, a token's counts halving over `kHalfLife` tokens as its picks do in the needs; `kPooled` (16) names at the share of all layers join a layer's own count, so a layer little named has the share of the others, and before any count a name has a chance of a half. The first `kPlaces` (16) places are measured apart and a later one counts with the last. A source whose `places` are none gives chances of its own, which no share measures.
  The copy (`Router`) is in BF16 where that holds every weight exactly, as DeepSeek-V4.1-Flash's file does, and in F32 else.
  A product widens each BF16 weight and adds in the order it adds F32 ones, so its bits are the same, and it reads half the bytes: memory, not arithmetic, limits it.
  Where the model gives how the layer ranks (`RouterRule`, from `blocks::forecast_experts`), the ranking is the layer's own: the row turned by the ratio of the two layers' norm weights (clamped to 16 either way), the rule's score and its bias, for the layer's own picks too. Else it is the product alone.
  Every row's picks also join their experts' need (One need, below), and stay as the layer's own picks.
- `ahead(wait, layer, h, rows, nin, k)` is the pass's call, a queue push: the planner thread calls `wait`, after which `h` holds the rows, and then plans; the pass waits for nothing, and past `kBacklog` (64) queued steps the oldest is dropped.
  A layer has one rows buffer, which `lend(layer)` lends to its step's forecast until the planner has made or dropped it; while it is lent the step is not forecast and is counted as busy, so a pass never writes rows the planner may still read.
  A step holds what `lend` or `lend_head` gave as a `Loan` until its job is queued, so a throw between them gives the buffer back.
- A step is forecast only where that can serve (`serves`): a layer the forecast covers, the step's own or one of the next `kAhead`, has an expert in its file alone, on no card and in no frame, or the planner makes the next layer's guess from the step's rows (Guesses, below).
  Elsewhere `lend` lends no buffer, so the step makes no copy, submission or planner job, and `unserved` counts it; a device leaves out its records for the tier likewise, and a route head forecasts only while its own layer has such an expert (`serves` for that layer alone).
  A held pass's steps still run the head and join their rows, so a forecast made once an expert is in its file alone again is of every row so far.
  The tier looks at its layers at every step, so forecasts begin again once an expert is in its file alone, with the shares measured until then.
  The needs lose nothing meanwhile, since every wave adds its layer's picks to them (`hear`).
- A forecast is for one step: a pass by its number (`Pass::tier_pass`) and a layer. A pass knows the steps still to come of its own, and `begin_pass(pass, prompt, after)` the passes `after` it goes on from, the last pass of each history it runs.
  What a pass forecasts for its next token waits under that pass (`After`) and goes to every pass that goes on from it, so two requests' tokens never take each other's names, however their passes interleave.
  It waits while a history follows the pass (`Follow`, which `begin_pass` returns and `Model::begin` keeps in the sequence): until the history's next pass begins, it rests (`Model::rest`), is reset or goes, or the pass stops, whose rows are undone.
- `foresee(to, {pass, next}, all, distance)` takes the sources' chances (`Forecast`) for layer `to`'s step of `pass`, or with `next` of the passes that go on from it, each in place of what its source last gave from the same pass for that step; it is the one entry for a source inside the tier or outside it.
  Every source given in one call is joined before a read is begun or given up, so an expert one source drops and another names keeps its read.
  An expert the source named before and names no more has lost that name, and with its last name its read ahead is cancelled; named again before that read has ended, the stacks that had not landed whole are read again (`ahead_again`).
  `counts()` gives the experts so dropped and those their step then picked (`unsaid`, `unsaid_picked`), the experts picked at the token their read was cancelled at (`cut_picked`), and the bytes of whole stacks that reads given up had landed (`landed_vain`), which the exit line adds to the bytes the queue read for reads that ended early.
  A step that has come takes none, and its names are counted (`told_late`).
- An expert's chance (`Layer::chance`, `rate`) joins every name it has at the layer: 1 less the product of the chances that each misses, a forecast handed to several passes counted once.
  It ranks the expert's frame (One need, below) and decides its read.
- `plan(layer, h, rows, nin, k, pass)` calibrates, then forecasts the `kAhead` (4) layers after `layer`, and `layer` at its next token, through `foresee`.
  Four layers are enough whatever the disk: in a replay of 5707 recorded tokens of DeepSeek-V4.1-Flash, at 1 to 30 ms a read, names from 6 and 10 layers ahead beside those from 3 changed tok/s by -0.7 to +0.4% (docs/STATUS-2026-12.md, Experts forecast, read ahead and copied ahead of their step).
  Every named expert is counted as told; then one off the cards with no frame is read ahead where that saves time, the read that saves the most first, into a frame that is free or whose expert's need is below the newcomer's.
  What a read saves is `ReadQueue::saving` ([read_queue](format-read_queue.md), What a forecast's read is worth), the one rule for whether it is read and for its place in the queue; `rate` hands the queue each new chance.
  It is a share of the read's own time, so times `ExpertTier::seen`, the need of an expert picked at every token, it is on the scale of the needs, and the frame is taken where the read saves more than reading its expert again would cost a token.
  The tier measures what the rule needs as passes run: at each layer a pass comes to, `timed` takes the time of the layers before it and the pulls that came in it, and `expect` sets when that pass, and the one after it, comes to every later layer (`Flight::due`).
  A layer not yet measured leaves time enough, so the first tokens' reads go by their chance alone.
  A queued read that would no longer save time is dropped there and gives its frame back, but for one at a layer a pass is at, which its pull may still join.
  No other gate stands before a read ahead: a source whose names are not picked has its measured share, and so its chance, fall until its reads save nothing.
  At a pass's own step of a layer its names there end but for the experts it picked, which are certain until their pull (`pulled`) or until the pass is past the layer; a read ahead of an expert no other step names is cancelled, and a landed one's frame ranks by its picks again.
  A frame read ahead that no pull has used ranks by its need like any other: its chance as picks, which is the highest there is once its own step picked it.
- `source(layer, file, at)` names each stack's file and first expert, which a read ahead reads through the model's read queue ([read_queue](format-read_queue.md)), one read of class `forecast` a stack; a wave that joins a read ahead raises its reads to `demand` (`take`).
  A read ahead that is cancelled or fails before a pull used it counts what it pushed out as pushed out in vain (`settle_pushed`), as one that goes unused does.
  Demand goes first: a pull of an expert whose read ahead is queued or in flight makes that read the next one and waits for it (`await`, which returns at each stack that is whole), so no expert is read twice; a failed read ahead gives its frame back and the wave reads the file itself.
- `settle()` waits until no forecast and no read ahead is queued or running.
- `counts()` adds the steps forecast, dropped and not forecast while their rows were lent or because it could serve nothing, the experts named and those named too late, the reads ahead with their bytes, those a pull used, joined in flight, let go unused (`ahead_outbid` for a likelier forecast's read) or left without a frame, a reply's pulls that read again within `kRegret` (256) tokens what an unused one pushed out, the pulls a reply's row picked with those a forecast had named, and each distance's measured share; `Model::expert_cache_report` prints them as the `expert forecast:` line.

`blocks::forecast_experts` ([model-arch-blocks](model-arch-blocks.md)) feeds it: a cached layer's step copies its router's input rows into the layer's host-coherent area (`ExpertSlots::ahead`, which `Model::make_tier` allocates on the layer's device) and submits, and hands `ahead` the wait for that submission.
A step of more than `kAheadRows` (16) rows, a prompt's, copies that many of them, from its first to its last evenly (`spread`), and says how many it has (`of`).
An expert's chance there is the share of experts that as many of the rows read named, at that layer and distance, and that any row of the step then picked, on the same half-life as the other shares; a count of rows seldom seen starts from the share of all counts at its distance (`share`).
`learn` measures it once the pass has run all its rows at the layer, from the count of picks the layer's device keeps, one observation a pass, layer, distance and expert, whether or not a read was begun for it; another pass's pick there in between counts too.
Each step of a held pass adds its names to those of the pass's steps before it, a last step of few rows too, and the most rows that named an expert in one step count.
The pass runs all its steps at one layer before the next, so what they named from farther away stays until the last of them there has been planned (`more`), and only then do the names end that none of them gave again.
Such a step joins no share of whole steps and forecasts no next token, since the rows not read may pick what those read did not.
Sixteen rows do nearly as well as many: over 13 recorded prompts of 744 tokens of DeepSeek-V4.1-Flash with the most of its experts on disk, the prompt speeds up by 6.1% from 16 rows named three layers ahead, 6.2% from 93 and 5.7% from 4, and by 21.6, 25.7 at the most and 18.7% (16 rows, every pick known, 4 rows) with a disk four times as fast (calculated by replay, 2026-12-22).
The room for these reads is what lies behind the pass, since a prompt's layers ahead keep their frames (`distances`).
`Model::foresee_experts` gives the tier the routers at the load (`give_router`, [model-route_head](model-route_head.md)), so the first prompt is forecast too.
A forecast never changes a result: it moves bytes between the file and host memory, and every pick is still the router's and computed by the card's kernels from the file's bytes.
Not built: the card's own victim for a demand miss by the tier's value, and a miss computed on the CPU, which at `--dtype int8` would give other bits than the card's.

## Guesses

A guess is the one expert the next layer's step will most likely pull from host memory, held so that its bytes can go to the card before the step asks for them.
- `guess(layer, expert, pass, rank)` holds the expert's frame and returns a `Guess`, or an empty one counted by its reason: the pass has come to the layer or is over, or the expert is on the card, has no frame, is being read, or its frame is not pinned for a device.
  It moves no slot, reads no file and adds nothing to a need or to the counts of a pull, so a guess ranks nothing and earns nothing.
- A `Guess` is move only and lets its frame go at its destructor, so a copy that is skipped, cancelled, late or failed releases it like one that was used.
  While it lives the frame keeps its expert: `victim`, `room_held` and a shrink pass over a held frame, and only a frame being read is given up by a failed read, which a guess never holds.
  A demand that needs room meanwhile takes the next least needed frame.
- `guesses_to(layer, to)` names who copies for the layer; without one the planner makes no guess for it and does no work. Taking it back waits for a guess being handed over.
  A receiver that throws ends its guess and its hold, is counted, and stops nothing else of the plan.
- A guess is for one pass's step of its layer, by the pass's number (`MoeStep::pass`, which `Source::pass` carries).
  The ring's reader says which layer the pass has come to at the step's first wave (`take`), and `come` says it for a step the lookup served, which has none; from then on `Guess::late` is true and no guess is held for that step, so a planner that falls behind never leaves a guess to the next token.
- A guess is made from a one-row step of the layer before: the forecast's first experts one layer ahead (`rank`, Forecasts above), of which the best that can be held is handed over, and none where all fail.
  `plan` makes it before its other work, and looks again before each of its forecasts (`guess_newest`): the newest step whose rows have come, by the `ready` that `ahead` took, is guessed from first, and the steps queued before it are passed over and counted, since their guesses would come later still.
  The step's own forecast one layer ahead reads the same ranking, so the product is made once.
- `RouterRule::guesses` is how many of the first experts a guess may take. The model gives it (`blocks::RouterTurn`), since it is measured for a model; a model without a figure gives none and its layers make no guess.
  DeepSeek-V4.1-Flash's is 5. The table is the share of the experts at each rank, one layer ahead, that the layer then picked, from replays of recorded replies with 88 GiB of host frames and four cards: over every expert, and over those off the cards and in a frame, which are the ones a guess can take, in 12 replies that set the number and 11 others that check it.

  | rank | every expert | off the cards, setting | off the cards, check |
  |---|---|---|---|
  | 1 | 0.96 | 0.58 | 0.51 |
  | 2 | 0.90 | 0.51 | 0.51 |
  | 3 | 0.81 | 0.40 | 0.42 |
  | 4 | 0.69 | 0.31 | 0.32 |
  | 5 | 0.55 | 0.25 | 0.25 |
  | 6 | 0.41 | 0.18 | 0.18 |
  | 7 | 0.28 | 0.12 | 0.13 |
  | 8 | 0.20 | 0.08 | 0.09 |

  The number is the last rank above 0.20. Of the replays' used copies one layer ahead, the first 5 ranks hold 54% with 16% of the copies.

### A route head's chances

A trained route head (`--route-head`, [MOE-OFFLOAD](../MOE-OFFLOAD.md), The route head) is a source like the others, number `kRouteHead`, which forecasts one layer from the pass's rows on their device.
- `lend_head(layer, last)` lends the memory the logits go to; a held pass's last step at the head's layer has a buffer of its own, so it never finds it still lent. A step that finds none is not forecast and is counted in `Counts::head_busy`.
- `ahead_head(wait, pass, layer, o, joined, last)` queues the logits for the planner, which turns them into chances (`plan_head`), leaves out those below `kLeast`, 0.02, and gives the rest to `foresee`.
- For a held pass, which the prompt's stream reads for, no forecast starts a read of its own: the chances raise their experts' need, by which the stream picks what it reads next (`Counts::head_streamed`).
- A step keeps which sources forecast it (`Flight::heard`), so a source that named no expert differs from one that said nothing.

The head's chances are used as it gives them. Scaling them by the pulls that earlier ones brought was tried and left out (2026-12-22, calculated from captured routes under the admission rule of that day, which took a read of chance p where p times the reads at once was no less than the summed misses queued; value is the reads at once times the right names less the wrong ones):

| rows of the pass | right names read, as given | scaled | value of scaling | picked among the first half of the names |
|---:|---:|---:|---:|---:|
| 1 (replies) | 62.5% | 62.5% | -0.01% | |
| 256 | 129882 | 99984 | -21.9% | 87.9% either way |
| 744 | 152219 | 99319 | -33.7% | 93.5% either way |
| 2048 | 98964 | 60573 | -38.0% | 97.1% either way |

It never changed the order, and for a prompt it turned names that were nearly certain into a doubt which that rule summed over hundreds of them. The rows of 256 and more are at 12 reads at once; at 4 the loss is 46% to 75%.

`Counts::head_served` gives, for replies and prompts apart, what served the pulls of experts a head had named while only their file held them: a frame, a read under way or the file; and the pulls the same passes read from the file without a name.

### Records from a device

A device can guess in place of the planner: its step writes a record of the experts a coming layer will pick (`ExpertRecord`, 64 bytes of host-coherent memory, from `kernels/f32_expert_guess.h`), and the ring's reader hands it to `foretell(record, layer, pass, most)`.
- A record holds the pass whose step wrote it (word 0, the stamp), up to 8 ids and their f16 scores, and the count, rows, distance and target layer.
  The writer clears the stamp before the other words and stores it last with a release after a system fence; `ExpertRecord::read(line, from)` reads the stamp, the words and the stamp again with acquire loads and takes the line only where both stamps are `from`, so a record is one pass's or none.
- `foretell` refuses a record of another pass, a distance of 0, a target that is not `layer + distance`, more rows than the kernels take or an id past the target's experts, and counts it (`told_wrong`); one it takes gives the first of its first `most` experts that `guess` holds to the target's receiver.
  A second record of the pass for the same layer leaves the first one's guess alone while it still names that guess's expert (`told_kept`); otherwise its own guess goes, and the stage ends the older copy ([backends-expert_stage](backends-expert_stage.md)).
- `guessed_by_device(layer)` stops the planner's guess for a layer a device guesses for; `over(pass, layer)` says the pass has come to the layer or has ended, after which the reader drops a record not yet there (`unread`).
- A receiver that throws ends that guess and is counted (`guess_failed`).

A layer's close keeps the experts it needs most: the slots it gives back go to their lenders' next pulls, and during a long prompt they often hold the most needed.
So where the pass's own close returns slots, `ExpertLend::need` carries `needs(layer)`, by expert the tier's need in picks less the count it has heard, modulo 2^32, to which the card adds its own count, so the choice has the prompt's picks the host has not read yet.
The backend then runs waves of the ring before the lend (`ExpertRing::close`): the most needed experts in the returned slots each take the slot of the layer's own list that is empty or holds the least needed expert, while that one is needed less, and `llmx_expert_pull` copies them from slot to slot.
Such a pair's entry word is `kInSlot` with the slot the expert leaves; `take` seats it as any wave's, by the serial from before the return, gives it no frame and counts it in `stayed`, not as a pull, while the expert that lost its slot leaves as after any pull, copied back before it is overwritten where a frame is free or less needed (`stayed_backs`).
Every pass on the card waits for such a copy, so unlike after a pull an expert is let go without one where it is needed no more than the least needed expert whose one copy a frame is, held and streamed frames left out, or by nobody (`stayed_dropped`).
A close after a fault moves nothing and still records its lend, so the card's lists stay the tier's until the fault is raised.
The experts it does not move stay in the slots it returns (`ExpertLend::stays`): the closing layer still finds them by its map, and a wave of the slot's new lister takes them right after the empty slots and clears that map's word.
The lend writes each one's rank by need as its slot's age, 0 the least needed, so they leave the card in that order, and raises the closing layer's clock past every rank, so an expert the closed layer uses again goes after them; the lender's own steps rank only its own experts, by its map, and leave those ages alone; a later close takes a slot of its own with another layer's expert after its empty ones and before its own experts.
So a slot names its expert's own layer, which need not be the layer that lists it, and a wave writes the map of any layer of its pool.
That is safe because a pool's steps run one after another on the device's one queue: a step finds, pulls and reads its experts there before a later wave can take their slots, and the tier's record changes with that wave (`take`).
Only the layer's last holder returns slots, so a pass that leaves a layer another still holds moves nothing, and a failed pass's return moves nothing either, as its last pulls may not have landed.
Until the reader has those waves (`move_queued`, `move_filled`) the tier does not know what the layer's slots hold, so `lend_to` takes them after every other layer's; a pair whose slot a lend took all the same is counted in `stayed_moved`.

## A wave's pulls

`take(layer, pairs, n, uses, wave)` is the reader's call for one wave of `n` pulls: it moves the layer's record of its slots, counts each pull and gives each its `Use`, and every frame it gives stays held until `done`.
- `pairs[2 p]` is a pull's pool slot << 16 | its expert, and `pairs[2 p + 1]` is 1 where a reply's row picked it: it adds to the expert's need and may take a less needed expert's frame, where any other pull takes only free ones (One need, below).
- `wave` (`ExpertWave`) says how the step was recorded: `pass` is the pass the wave belongs to, or none, whose forecast names its pulls are held to; with `holds` that pass keeps the layer's frames, and `last` marks a wave of its last step there.
- `wave.backs` says the layer's waves copy slots back, so an expert has one copy (One copy, below): no pull takes another expert's frame, and each expert that left the cards is offered a registered one by its need, except of a layer a prompt pass comes to.
- `wave.serial` is the pool's count of lends, returns and faults when the step was recorded: a slot moved or emptied since takes the wave's bytes but no longer names its expert on the card (Open layers, above).

## One need

The need below ranks where a routing profile or an end net says what a new request or a reply picks.
Without either the model asks for `count_together` before its first step (`Model::fill_homes`): every request then adds to row 0, and an expert's need is its picks by all requests, halving over `kHalfLife` tokens, which neither the end of a request nor `reseat` changes.
A forecast's chance keeps an expert's frame there, but a pull asks for room by its expert's picks alone.

Each expert has one need, the picks of it the next step is expected to make, and it alone ranks where an expert is kept: on a card, in host memory or only in its file.
It is the sum of two parts (`weigh`).
- **Each running request's share.** Of the picks the request has made in the layer, the part that chose the expert, times the picks of a row: what its next row picks of it if it goes on as it has.
  A share does not grow with the length of a request, so a long chat does not outrank one that has just started, and it goes when the request ends.
- **The next request.** The share of the ended requests that picked the expert (`seen`), times the requests a step brings: another comes as often as one ends, whatever it ran, so a prompt alone or one stopped in its prompt counts as a chat does.
  Those are counted in rows of replies, all requests' together: the mean number between two ends (`count_end`; it starts at `kLength`, 150, which counts as one, so a single prompt on a fresh server does not make requests seem to come at every step) or the number since the last end, whichever is more, so what a burst of prompts picked fades once they stop.
  A step has one such row of each request that replies (`replying`), so with n of them n such rows pass a step; where only prompts run, it counts as one.
  Requests that end together leave no row between them, so the mean may fall below a row and only what it divides is held at one row.
  A running request counts in it as its end will leave it, each as likely to be the next to end: a chat's next message reads its rows again, so an expert it picked once is worth a frame more than one that only the profile or earlier requests like.
  A pick a close has not heard yet adds its share alone until it is heard.
  A routing profile starts `seen` with the share of its texts that picked each expert and counts as one ended request; the last `kRecent` (8) ended requests weigh alike and older ones fade.

The device counts the picks by request: a cached step's mark, or its lookup, adds each row's to its request's row of counts in the layer's state, a card's hits and a prompt's rows too, and stores the counts it changed in a table in host memory (`ExpertSlots::picks`, which `heard_from(layer, table)` names).
There are `kExpertTurns` (63) rows for requests and row 0, which the requests past them share.
`start_turn(turn)` gives a history's request its row at its prompt's first row, the one its last request had where no other has taken it since, else the row free longest; `Turn::end` gives it back, and `Turn` does so itself as its history goes or is reset, after which the sequence's next request is a new history's (`Model::reset`).
A request that goes on with an earlier one starts from a quarter of that one's picks (`kCarried`), with its shares unchanged and no expert counted as picked, so its own rows soon outweigh them.
`Turn::end` writes the picks to room its start made, so an end allocates nothing, and `Turn::past` gives a copy to each request that goes on, of a running one too.
The `chat` command's next message goes on this way, and so does `serve`'s, which finds the earlier request by the rows both begin with, whether or not its history can be forked ([server](server.md)).
An equal part of the shared row's picks leaves with each of its requests but the last, since nothing says whose they are, and what is left joins the ended ones with the last.
What a step still counts for a request that has ended belongs to nobody.
A reply's row adds `kPick` (1024) and a row of a prompt that runs n rows `prompt_pick(n)`, `kPick / sqrt(n)` rounded to nearest and at least 1, so a prompt's rows together weigh as the root of their number beside its reply's.
n is what the prompt really runs (`RowRun::prompt`), so a short new turn on a long chat weighs by its new rows and not by the prefix it reuses, and a prompt read in several passes weighs the same in each.
The last `kLastRows` (16) rows of a prompt add `kPick` each, as the reply's own rows after them do, because the reply's first tokens pick what those rows picked: the slots a prompt leaves (`Source::leaves`) then start the reply on them, where the prompt's rows alone would rank them by the whole text.
Calculated by replay of the recorded routes of 48 chats (DeepSeek-V4.1-Flash, 256 prompt tokens or more, 2026-12-24): 46.5 loads a token in place of 55.7 over a reply's first four, 35.3 in place of 39.1 over its first 16 and 19.1 in place of 19.4 over 128; with half the slots 85.1 for 97.1, 62.6 for 67.3 and 41.5 for 42.1. 8, 24 and 32 rows gave no more over 128.
`take` adds what each count grew by since the last wave of the layer, modulo 2^32, so a table read late loses nothing and one read twice adds nothing.
What an end net expects of a reply ([MOE-OFFLOAD](../MOE-OFFLOAD.md), The end net) weighs in its own request's share as picks do, from its prompt's last step until the request ends, and is no pick: a second row a request holds it in the same table, behind the rows of picks (`ExpertSlots::answers_at`), so a forecast is judged by picks alone, the request leaves none of it to those after it, and a history that goes on starts without it (`Layer::gave`).
`tell` counts an answer as the rows the net's weight stands for. The device stores an answer's words first and then counts it whole in a word a request (`whole_at`); `hear` reads that word first, so an answer it finds counted is read in full, and one heard in part keeps its row open to `needs` until it is whole, also where it adds more than it was told.
`needs(layer)` gives a close the needs as the steps recorded so far will leave them, though their picks are still to be counted: `tell` says what each step adds as it is recorded, so the size of a request's whole is known, and the device adds its own counts at the weight that whole gives (`ExpertNeed`, [expert_shape](backends-expert_shape.md)).
Where the waves copy nothing back, a card's expert is read from its frame only after the card has let it go: its need counts by `exp(-need x turn)`, with `turn` the steps in which the layer's slots turn over once: the slots over the mean pulls a row of a reply, by the requests that reply now (`turn_over`).
  The mean halves every `kTurnover` (32) rows of replies and starts from one row whose every pick was pulled; a prompt's rows and pulls are none of it, so a card's experts keep their frames past one.
  Rows that one wave tells of together fade as if each had its own, so a long reply without a pull leaves the mean at no more than its last 47 rows' weight; the next reply's experts then get frames after some ten rows of pulls, not at its first, since the mean has not yet seen the new pulls.
- `kLength`, `kTurnover` and `kRecent`, which bounds this mean too, are guesses that no measurement has tuned; the first two only stand in until requests have ended and pulls have come.
The planner hears the same table before it plans a layer's next step (`calibrate`), so its guesses do not wait for a wave.
A reply's pull that gets no frame names the least needed read ahead below its need that no pull has joined, and `take` cancels that read in the queue once it has let its lock go (`ReadQueue::cancel`, whose end takes the lock): the pieces not started are dropped and the frame is free for the next pull.
The victim is the lowest need, a card resident's included, except where the layer's waves copy back (One copy, below).
Card residency is a record of two parts: a pool's slots by the expert each holds (Open layers, above), and by layer and expert the layer's pull count when it came into a slot, which `add_layer` starts from the load's cards and `take` moves for each pull that names a slot, a prompt's too.
`reseat(layer, cards)` rewrites it where slots change outside a wave, with none in flight: `Model::restore_homes` gives the homes it put back.
`empty_pool(layer)` empties the record of every slot of the layer's pool as a ring's fault empties the slots (`ExpertRing::raise`), those of layers that have not run and one already back with its lender included; the layers' lists stay, and a lend of the pool's room that is taken back after it (`undo_lend`) returns its slots empty.
It moves the pool's serial past every slot, so a wave of another group member that was recorded before the fault and comes after it names no expert: that member's slots are emptied at its next step.
`seated(layer, expert)` gives the layer's pulls since the expert came into a slot, or none off the cards, under the tier's mutex; `warm_ranked` reads the record for the experts a card holds.
The record is kept on every backend whose cached layers have a host tier, as it comes from the waves and the model alone.

## Copy back

Where a layer's waves copy slots back (`ExpertWave::backs`, which the ring sets when its source's device reads frames in place and the load opened that device's engine for them, `Backend::ready_frames`), each expert a pull takes the slot of and the tier has no frame for is offered a registered frame by its need.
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
No commit asks for large pages: where no whole block lies free the kernel moves other pages to make one, and where those are registered with a card's driver the driver stops every queue of their process meanwhile.
Measured on MI50s with `hipHostRegister`, 280 frames of 18.8 MB: 11.72 ms a frame for four cards on 4 KiB pages and 2.05 on 2 MiB pages, 0.98 and 0.20 for one; reading a registered frame runs at the same rate on both.
The driver registers a frame page by page for every device, so that is the price of not asking; `large_page_bytes()` tells how much of the frames the system put in large pages by itself, the last figure of the `expert tier:` line.
A frame takes two mappings (`kFrameMappings`), of the 65,530 Linux gives a process by default (`core::mappings_allowed`); past them every `mmap` of the process fails, so the load gives the frames at most half of them and says so where that is fewer than the experts.

## One copy

Where a layer's waves copy slots back, an expert has one copy off its file, on its card or in a frame, so host memory holds what the cards do not.
- A pull takes no other expert's frame: its file read lands in its ring entry, or in a frame no expert has, which costs none its place.
- The victim is the first by `Rank`: a frame whose expert is also on a card goes before any one copy, the expert surest to stay on its card first, then the lowest need.
  How sure is the share of its layer's slots of pulls still to come before the slots, which give up the least recently used, could give it up; a full turn after it came in, its card must have used it again and the share starts over.
- With no second copy to take, a leaver is let go where the least needed one copy is needed as much as it.
- A frame a held pass keeps is no victim, on a card or not, and `room_held` takes frames in the same order within a closed layer and outside one.
`Counts::seated` is the frames whose expert is on a card too, those still filling left out.
A layer whose waves copy nothing back ranks a card's expert by its need after the card has let it go (One need, above), since it would be read from its file then.

## Prompt passes

`Model::begin` numbers every pass of a tiered model (`Pass::tier_pass`), and its cached steps carry the number to the ring's `Source`; a held pass is one whose steps also hold their layers.
The tier keeps a flight for each pass from its beginning (`begin_pass`) until it has ended and every ring's reader is done with its waves (`wave_queued(pass)`, from `ExpertRing::request`, and `wave_filled(pass, layer)`).
`end_pass(pass)` ends one whose last stage is recorded (`Model::stage_commit`), and `end_holds` one that stops; as the flight goes, any layer the pass still holds closes.
A flight records the last layer its pass came to, and a prompt wave's leavers take frames only of layers every flight has gone past (`distances`), `begin_pass`'s `prompt` telling them from a reply's, so no prompt loses the experts of the layers ahead of it, nor those its next wave pulls at the layer it is at.
This holds for a reply's leaver beside a prompt too: letting it take frames of the layers ahead saves the reply 5 to 8% of its disk reads and costs the prompt 4 to 19% (calculated, DeepSeek-V4.1-Flash routes of two users, 2283 frames).
A leaver only this rule leaves without a frame is counted (`Counts::ruled`); a short prompt keeps no frames.
`counts().flights` is 0 once every pass has ended and every ring has drained.
`settle` counts a host wait for a wave's copies back (`back_syncs`), and where that wait threw it proves nothing of what landed, so `strand` keeps its frames pinned and filling for good (`stranded`).
`Counts::seated` counts the frames whose expert a card slot also holds, by the slot record: the tier line's "M also on a card".

Gotchas: the bytes a pull copies are the file's either way, so where an expert comes from never changes a result.

## Groups

The members of a tensor group each keep their share of the same experts in the same slots, so they pull the same experts in the same waves, and the tier serves such a wave as one.
- A frame holds each stack as the file stores it, so a layer's reads, one a stack, and the prompt's stream are the same for a group as for one device, and each member takes its runs of it ([expert_shape](backends-expert_shape.md), `ExpertShape::stored`).
- `take` with an `ExpertShare` moves the layer's record at the wave's first member and pins each frame once a member; the others get the same Uses (`follow`), wait for the frames the first still fills (`await`) and let go their own pins.
  A read of the stream such a frame still waits for takes the class of the member's own wave where that is higher (`reads_as`), so a card in front does not wait at the class of a member that took the wave behind another.
  A member that passes a wave by lets its pins go at the next wave it comes to, and members that pull other experts in one wave are refused.
- A failed read loses the frame for every member (`lose`): it goes free at its last pin, and the others read the file themselves.
  A member that comes only after a read the first one joined failed or was cancelled gets its Use without the frame and not joined, and `Counts::came_late` counts it.
- An expert that leaves the group's slots goes back into one frame, each member writing its part of it; the frame is held by every member and fills until the last one's release, and is lost where any part did not come, a member that never took the wave included.
- While a member's last wave could copy nothing back (`no_backs`), the group's waves offer no frame.
- `set_aside` keeps frames for the pulls that earn none, so that they too are read once and not once a member; such a frame goes back at its last pin.
  The model asks for them beyond the experts' frames, and of a tier too small for every expert for an eighth at most, since a frame that keeps an expert spares every member's read of it and one set aside only the reads past the first.
  A small tier so keeps nearly all its frames for experts, and the pulls that find none set aside are read once a member; the eighth is chosen, not measured.
- `Counts::apart` counts the group's pulls that got no frame, set aside or not, or met one a copy back still fills: every member reads such an expert from the file itself.
- `empty` counts the faults that emptied a layer, read without the lock, by which each other member's ring finds that its slots go too (`ExpertRing::of`).
- One registration of a frame serves every member, since a group's cards are of one kind (`registrar`).
