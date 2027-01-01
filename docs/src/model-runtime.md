# `src/model/runtime.hpp` - the model runtime

`RestoreInto::Run` names a fixed backend buffer, a deferred K/V/auxiliary storage side, or a generic host destination. Its image order is owned by the history layer; host token-history storage is allocated once during construction and never resized while the model lives.

`each_slot_stack` gives a check every expert stack in a device's slots with the read of the same bytes from the file, for `llmx-model-logits` ([TESTS](../TESTS.md)). `take_matrix_paths` drains this model's retained dispatch evidence in placement order, including an expert host that runs no whole model stage. `take_kernel_paths` drains each device's kernel plan record in the same order (`Backend::take_kernel_paths`); the record is the backend's, so a draft model's work on the same device is counted in it too. `sum_reports` gives each tensor group collective's count of sums by route (`Collective::report`), over both decode contexts, for `--verbose`. `record_stage`, which every stage's recording goes through, whole or in layer groups (`Pass::open`, `layer`, `cur`, `queued` and `spans`; [passes](model-passes.md)), swaps the model's evidence into every touched backend and restores the caller's previous set on both normal and error exits. Models used in turn therefore keep separate evidence even if a caller reads it after another model ran on the shared backend; direct backend calls retain their own set. Callers wait for the measured work before consuming the model's records. This lifetime handling does not permit concurrent execution on a shared backend.
`ExecContext` holds a scratch set per device (`Scratch`: the arena, its slots' offsets, the run list and the lookup scratch) and, once `reserve_passes` reserved `reply_rows`, a second set (`replies`) a replies' pass runs in by `Pass::scratch`, so its stage records between the layer groups of a chunk's sharing nothing with it.
Which pass holds a device's scratch set, and whose turn it is where a device runs several stages, are under `Device::turns` and not the recording lock: a held step keeps `Device::recording` while it waits for its experts, and `stage_held`, `take_scratch` and `give_scratch` read or change the turns without waiting for that step.

`ModelOptions::dtype` is copied at construction and passed into every architecture `Step`, including split and streamed parts. It is independent of KV storage precision. A model never changes a shared backend dtype setting. Placement supplies resolution before construction, including `ModelOptions::device_dtypes` for per-device emulation or wider fallback. An empty vector applies `dtype` everywhere; a nonempty vector must cover every device before allocation. The existing `part` owner selects the device's policy for each step. Direct model construction can still select the scalar policy. `ModelOptions::copies`, true by default, is passed with each device's dtype to `Backend::set_run_dtype`, so a backend repacks the marked matrices into a layout that dtype reads only where placement found room for it; the load repacks each marked matrix as its rows arrive (`Backend::repack_matrix`) and prints, per device, how many of the marked matrices it repacked.
A resident layer can offer its gate and up stacks together. Each pair offered through `Backend::repack_experts` adds two to the total, even if the backend keeps the file layout. The loader skips tensor splits, streamed layers and staged drafters.

The bodies of `Model`'s members lie by concern in files this one includes after the class: [passes](model-passes.md), [history](model-history.md), [expert_homes](model-expert_homes.md), [reports](model-reports.md) and [resolve](model-resolve.md).
The class keeps every declaration, field and short accessor, and what this page says of a member holds wherever its body lies.

The runtime, in namespace `infer`: sequences, passes over batches of them,
stages over devices, the activation arena and the crossings between
devices. It runs an architecture's plan and parts
([architecture](model-architecture.md)) over the weights a reader gives it
([weights](model-weights.md)), and names no architecture or tensor, which
`tests/arch_boundary.py` checks; the architectures are under
`model/arch/` ([registry](model-arch-registry.md)), and a model is placed
over its devices by [place](model-place.md). The compute primitives are
delegated to a `backend::Backend`.

- `plan_model(weights, drafter)`: the plan of a model's weights, which `place_model`
  makes once and hands to the fit, the experts placement and the model. It
  indexes the views by name once (`TensorIndex`, which refuses a repeated
  name), asks the architecture for its plan over that index, and with
  `drafter` for its embedded drafter's (`Architecture::plan_drafter`), and sets each
  role's `tensor`, its name's or else its alias's (`aliased`), or the tensor that
  one repeats where its view names one (`TensorView::same`), so neither the
  fit nor the resolution looks a name up again. A plan whose slot 0 is not
  as wide as the residual, or with a role id past `role_ids`, is the
  architecture's error (`std::logic_error`), since the runtime strides the
  residual by one and sizes slot 0 by the other, and indexes rows by the id.
- `kDefaultUbatch` (512): the prompt tokens a pass takes unless the request names a chunk or the placement takes its backends' preferred one ([place](model-place.md), the prompt chunk), and so the prompt rows a placement is otherwise fitted for. `kCachedUbatch` (2048) is the chunk a placement prefers under a device expert cache, kept where it fits ([place](model-place.md), the prompt chunk), whose prompt passes copy each layer's picked experts once a pass, so a wider pass copies fewer a token; `pass_ubatch(ubatch)` gives the pass size from the chunk asked for or chosen, 0 being the default, for the fit (`fitted_rows`), the built model and the CLI's logit rows alike. `kv_tokens(plan, options)` and `kv_bytes_per_position(plan, options, auxiliary = 0)`: the positions the caches are budgeted for, the options' or else the plan's context, which the fit and the cache allocation take, and one position's key and value bytes of one layer at the plan's geometry or at a `KVShape`'s for a drafter whose KV layers have one of their own (`draft_kv_shape`, which the fit and `kv_used_bytes` count its layers at, the storage of each member of the head's group giving each layer its whole shape, so `kv_used_bytes` counts them once a member) and the options' cache types plus `auxiliary * sizeof(float)` for its optional auxiliary row. The fit and `kv_used_bytes` sum this over KV layers, and `kv_used_bytes` adds each layer's auxiliary and pooled floats, a replica's of a source's pooled rows included (`kv_aux_`); allocation passes the token budget, two types and each layer's auxiliary width to `kv_alloc`, and backend storage turns them into blocks and bytes (`backends/kv_storage.hpp`).
- `Placement`: a device index per tensor role: each layer's mixer
  (`mixer_device`) and feed-forward block (`ffn_device`), the embedding
  table and the output head. Empty means everything on device 0.
  `names` are the backends' names as the devices were asked for, the CPU added for experts first, and `device_name(names, d)` is the one owner of a device's name in messages, `device N` where a caller gave none; `Model::device_name` gives it to the notes and to `/v1/health`.
  With `width` above 1 each device named is the first member of a tensor group of that many consecutive backends ([TENSOR-SPLIT](../TENSOR-SPLIT.md)): every member holds its shards of every split role (`resolve_tensors`, the other members' rows in `member_pass_` and `member_home_`, read through `pass_row` and `home_row`), its KV heads in a storage of its own whose blocks come from the one pool its group's first member holds, so one block table serves the group, the recurrent state of its K and V heads in a state storage of its own (`shard::state`), under the slot ids the group shares, with its marks' saved rows at its share of each non-replicated width and replicated rows held whole (`shard::saved`), and its arena; the residual leaves a group from its first member. The constructor refuses a list that is not whole groups, a name that is not a group's first member, members of different kinds or without a collective among them, a width the plan's shards refuse (`shard::check_plan`), a streamed layer, and a placement other than the embedding on the first stage's group, the head on the last's and every feed-forward block beside its mixer. Per role
  rather than per layer so expert offload puts a layer's experts on the CPU
  while its mixer stays on the device (`docs/EXECUTION.md`). `stream_from` is the prompt length (`BatchEntry::extent`) from which such
  a layer whose streamed weight types and feed-forward ops the destination supports runs on its mixer device instead for every row the prompt computes, whatever prefix the history already held, 1 counting as 2 since a one-token prompt never streams; a server forks a donor's rows only where their class (`row_class`), the streamed path included, is the new prompt's. Its `copy` roles (the norm
  and router) get a copy there at load, its `window` roles (the expert
  stacks) are written into a per-device window, one buffer per window role
  in role order sized to the largest such layer's, once per pass that needs
  them, and `ffn_split` runs a pass's consecutive entries alike as one
  group, the long ones on the device through the layer's streamed row of
  weights and the rest on the host through its own row, with a crossing
  each way. `expert_slots` (`--expert-cache`) gives each such layer an `ExpertCache` instead: slot stacks of that many experts on the mixer's device (`row`), the state the backend's `ExpertSlots` keeps, each stack's host source with the file the loader adopted it with, and the ring reader's counts (`RingCounts`); `expert_cache_report` prints each layer's hits, pulls, waves, reader wait, read time and bytes at exit, once `~Model` has waited for every device's reader (`retire`), and their sum. A layer's `ExpertSlots::cover` is its `Placement::home_cover` where it has homes, else its slots over its experts, and the report's lines end with the one-row steps the lookup found in slots and those it gave back.
  A layer with a slot for every expert is `whole`: each stack goes to the slots in one run, expert e in slot e, and the layer keeps no state and no counts, the report giving only how many such layers ran.
  Where `Placement::homes` names a layer's experts, they go to its first slots and the cache's state names them, so a step finds them without a pull.
  `home_stacks` gives each such stack as the runs of its bytes the slots take (`HomeStack`), which the loader puts through its stream, and `fill_homes` writes the stacks it is given from the host's bytes and then every layer's state (`write_state`: its own words and its own slots' owners and ages, so a pool's other layers keep theirs).
  The partial layers of a device with one expert count and stride share a pool, one slot buffer a stack and one state buffer, the layers' states in layer order and then the pool's owner and age words, the slots dealt to the layers so that any last ones are of every layer in the share it holds past its floor (`backend::deal_slots`, `ExpertSlots::dealt`), and a pool takes no more than 65535 slots or a stack more than the device binds (`slot_stack_limit`); a whole layer keeps buffers of its own.
  Under `Placement::expert_tier`, `make_tier` makes the host's one tier of experts read from their files ([expert_tier](backends-expert_tier.md)) for the partial layers whose stacks are all read from the file: a frame the widest such expert, as many frames as those layers have experts up to `tier_limit`, its room read less `Placement::passes_host` from the fill until `reserve_passes` has made a server's passes; to the lookup rows' stores, which take memory a few MiB at a time as rows are read, the tier gives frames back, its room read again as each pass is formed, each layer added with its homes as the cards' first experts, its `expert_seen`, each expert's chance that a request picks it, as the start of its needs and its first stack's file offset, and `ExpertSlots::tier` set, and a cached step reads whether some and every run of its pass continue a reply from the runs it is given (`RowRun::reply`, from `BatchEntry::reply`); it makes the model's read queue first ([read_queue](format-read_queue.md)), which reads around the file cache where those layers' experts are more than the host's available memory (`format::reads_around`); `warm_tier`, which `home_stacks` calls as the load starts to fill it, makes each device's ring (`Backend::ready_frames`), reads the room again with the passes' own buffers made and gives warm frames (`ExpertTier::warm_ranked`) to every expert without a home where its budget holds them all, and to the homes after them while room is left, else to the routing profile's most picked without a home up to the budget, and `home_stacks` lists their runs into the tier's pages beside the slots', so the same stream fills both; `expert_cache_report` counts the pulls served from it and adds the tier's `expert tier:` line and the `expert links:` lines, the disk link's busy time, reads and most at once and each device's wave counts by link, which `experts()` gives the server too (`Experts::Link`, `disk_ns`).
  Card time: `generate --verbose` calls `time_cards` before the prompt, after it and after the reply, and `card_time_report` prints a line a device and phase at exit, `card time: NAME prompt: T ms, busy B: filling F, copying C, empty waves E, after fills A, the rest at least R with the copies of N experts; elsewhere X`.
  `B` is `Backend::device_ms`, which starts a stage behind its wait for the device before it, so `X`, `T` less `B`, is another device's turn or the host; `F`, `C`, `E` and `A` are the expert ring's reader's ([expert_ring](backends-expert_ring.md), Card time), and `R` is what is left of `B`: the products, the attention and the copies that ran beside products or behind a step's last wave.
  A model whose lookup rows are read from a file also gets `card time: prompt: the host waited L ms for lookup rows`, time in which no device has the layer's work, so it lies in every device's `X`.
  A fill beside the device's own work counts in `F` too, so `R` is a lower bound of the device's own work.
  In a tensor group the frame holds each stack whole as the file does (`ExpertShape::stored`), one image for every member, and `warm_tier` sets aside two ring halves of frames for each group's leader, into which the group's pulls that earn no frame are read once; a shortfall is noted at load.
  They lie beyond the experts' frames where the host's room and `--expert-host` allow it, and a tier too small for every expert gives an eighth of its frames at most ([expert_tier](backends-expert_tier.md)).
  Every member's slots come from pools of the same layers and slots, so a pool slot names the same expert on each member, and `move_slots` records a layer's open or close on every member from one choice of the tier; where a member refuses one that another recorded, every member's pool starts empty from the tier's lists.
  The tier reads its room from `tier_room`: what the host can still give, less `Placement::passes_host` until the passes are made and less what `Placement::host_budget` has left beside the evicted prefixes (the slabs made, not those a stage's thread has yet to make) and the lookup tables' hot rows (`WeightRows::store_taken`); where those tables' stores may take more than the reserve at once (`WeightRows::store_step`), that much stays free too.
  The loader calls it after its reads and before any pass, since `--load-mode direct` fills the host stacks only once the model is built; a model it is not called for starts with every slot empty, and a whole layer there refuses its passes.
  Which side a weight is on is the backend's `reads_in_place()`:
  a backend that reads what it adopts in place is the host side, whether
  or not it is the CPU, and one that copies it is the device side.
- `Model::experts` gives a routed model's experts: their placement, which `place_experts` fixes at the load, and the counts since (docs/SERVER.md, Protocol).
  `count_picks` adds a stage's picks once the stage is recorded, from its rows and the stage's routed and host layers, `host_ffn` times the CPU on a host layer, `ffn_split` counts the experts it streams, and the pulls come from the slots' `RingCounts`.
  `long_wait` gives the device whose wait past its limit has lasted longest, without a lock ([long_waits](backends-long_waits.md)).
  `held_queues` gives the ms each device's driver has kept the process's queues stopped, of the devices whose driver says ([held_queues](backends-held_queues.md)).
  `forget_counts` zeroes those counts, the pacing waits (`pacing`) and the lookup reads (`lookup_reads`), which a server's start calls once its warm-up ends ([SERVER](../SERVER.md), Warm-up).
  `restore_homes` then puts each partial cache back as `fill_homes` left it, a step for each layer on its stage's thread: a slot whose owner is not its home takes the home's bytes again (`ExpertRing::copy_expert`), and the state, the device's own counts among its words, the load's words (`home_words`, through `write_state`); the tier's record of the slots follows (`ExpertTier::reseat`).
- The Model::topology accessor returns an immutable snapshot of the placement
  the runtime validated and constructed. Its ordered stages are the runtime's
  consecutive mixer-layer runs; ranges are half-open and members are actual
  tensor-group backend indices. Layer entries retain mixer and feed-forward
  groups separately, identify routed layers, and name a streamed-expert target
  only when the runtime admitted that path. A stream target is eligible from
  max(stream_from, 2) prompt tokens; it does not say a request is streaming
  now. The snapshot reports unused backends explicitly and keeps embedding
  and head groups as endpoints. It describes execution placement, not the
  fit's proposed budgets.
  Its `lookups` entries are the resolved bounded gather tables: layer, row
  count, packed row bytes, full table bytes, quantization type, `storage`
  choice (`device` or `file`), and the mixer group's backend members. The
  runtime builds these once after resolving the lookup role and row source;
  the server serializes this generic snapshot. `device` means a backend
  allocation (host memory on CPU), not necessarily VRAM. `file` does not report whether mapped pages are
  physically resident or warm. This is static placement/size metadata; it
  contains no lookup hit, miss, I/O or latency counters.
- `ModelOptions`: what is fixed at construction, before the caches are
  allocated: each cache side's type (`kv_k`, `kv_v`, the CLI's
  `--cache-type-k` and `--cache-type-v`), `kv_tokens`, the positions
  every pool holds, zero for one model context, `checkpoint_slots`, the states kept at a position beside the live ones (`serve --state-checkpoints`, two for `chat`), `mark_slots` and `mark_rows`, the marks a verify keeps its starting state in and the rows a pass after a mark may take (one of `--draft-max` + 1 rows for `generate` and `chat` with a drafter, which a plan of entries layers lowers to their rings' headroom, refusing a headroom under 2, and `Model::mark_rows` reports), `argmax_rows`, the most logits rows passes may keep on the output device for plain argmax draws (a verify's mark rows or a step's one for `generate` and `chat`, every logits row the scheduler keeps for `serve`), zero for none, the rows the fit charges, and `state_slots`, the
  sequences that may hold a recurrent state at once in a model whose layers
  keep one: one for a command's own sequence, the sequences a pass carries
  for `bench --seqs` (`infer::load_shaped` sets it from them), four for
  each device of its split, two at least, for `llmx-split-check`; and
  `kv_backed`, which backs every storage's whole budget as the model is made
  (`KVStorage::back_all`) rather than as passes write it, so no pass grows
  the cache, as every placed model's fitted budget asks (`fitted_kv` in
  [place](model-place.md)); and `routes`, a tool's route hook (`RouteHook` in [architecture](model-architecture.md)), which every part's step carries and a run never sets, on a tensor group the first member's step alone, since no plan splits a router and every member picks the same experts; and `streams`, a tool's stream hook (`StreamHook` in [architecture](model-architecture.md)), which `Model::stream_rows` calls before every layer's mixer with the residual entering it, the first member's on a tensor group, and a run never sets. Both sides default to
  `KVType::f16`, the runtime's one default: the CLI, the server, the
  synthetic bench and the split check all start from it.
  `chat_template` is a template that replaces the model file's (`--chat-template-file`), which only `infer::load_model` reads.
- `MediaRun`: an image's rows in a history ([VISION](../VISION.md), sections 4 and 5), its first row, its rows, the encoder's merged grid they fill row by row, its digest (zero where no tier compares it, as in the CLI) and the encoder's rows, held until read, or only those from row `from` on where the history has read the rows before them; a `Sequence` keeps its images in history order (`Sequence::Media`), and a `HostHistory` the images below its length without rows.
- `Sequence`: one request's history over a model's cache, made by
  `Model::make_sequence`: a block table per KV storage, the committed length
  of each stage, which is its KV sequence's where its layers keep KV and a
  count of its own otherwise, the state slot it holds from its first pass on in a model
  whose layers keep a state, taken once the pass is accepted and planned, so a pass refused or failing to plan takes none, whether a failed pass lost that state, and per
  device the ticket of the last pass that touched it, which a reset waits
  on. Movable, not copyable. The server keeps one
  per request; the CLI's model keeps one. `length()` is the first stage's
  committed length; the stages can disagree while a pass is part way
  through them, and the model continues a history from the first stage's.
  `in_flight()` holds from `begin_pass` until `end_pass` or `abort_pass`
  of every pass it is in (`flights_`, a count, since a prompt continues in
  later passes), when no reset or fork may take the sequence and it must not
  move.
- `ExecContext`: where a context's passes run, plain data the model fills:
  per device an activation arena (the plan's slots at 64-byte offsets in
  one backend allocation), which each device's passes use in turn, and the
  separate host U32 index scratch sized as `arena_rows * ModelPlan::index_width`
  on that device, borrowed by `Step` for synchronous ID gather calls; zero
  width allocates no index storage. The index buffer is not part of the device arena.
  Each external lookup has a packed backend buffer on every member of its
  mixer group. The first member owns the remapped U32 IDs shared by that
  group's prepared views, indexed by layer, and each `Pass` owns its host
  row-reader scratch (`Pass::lookups`), so passes in flight never share one. The context's capacities are reserved with
  the arenas, and replacing normal scratch waits for that device's last ticket.
  It also owns the host-visible handoff buffers on each device the residual
  leaves, one, two when a prompt's chunks are pipelined, and in a context reserved for
  passes those of its slots (`reserve_passes`), while a device it never
  leaves, such as a pipelined split's last, keeps none; the host-visible
  logits rows; the tickets; and a `Pass` per pass in flight, the entries,
  rows, positions, head rows, cache views and per-device state views its
  stages read as they are recorded, the handoff buffer its crossings use, its first logits row and
  its ticket; a `PassPart` for each part of a pass a group's stage cuts in two, its rows, runs, slot offsets, each member's views and states over the part's entries, lookup ids, token history and the pooled groups completed before it; and the run lists a part rebuilds (`Step::scratch`) and a
  streamed layer's groups, reserved at a run per row so no part grows them.
  Allocated by the first forward that needs it and grown to the
  largest pass seen, or sized once by `reserve_passes` (below), after which
  nothing in it is replaced. `logits(i)` is row `i` of the last pass,
  in entry order. After an argmax pass (`BatchEntry::argmax`) the rows sit on the output device (`argmax_logits`), `argmax_id(i)` gives row `i`'s argmax from host-visible `argmax_ids`, the vocabulary size where its largest logit is not finite or it holds a NaN, and `logits(i)` reads the row back.
- `BatchEntry`: what one sequence contributes to a pass: tokens appended to
  it and whether the logits after its last token are wanted, or with
  `every_logits` the logits after every one of its tokens, with `argmax` only as their argmax, which a pass all of whose wanting entries ask keeps on an output device that is not the CPU. A one-token entry with `fed_slot` and `fed_row` takes its id from that row's argmax of the argmax pass in flight in that slot, read on the device, so it is recorded before that pass retires (`feeds`). A `drafted` entry, a verify of its sequence's last pick and drafts, takes its ids from the chain `draft_round` recorded for it, read on the device (`feeds_drafts`). A prefill
  microbatch is one entry with many tokens, a decode batch is many entries
  with one, and they mix. `extent` is what a device picks the entry's
  kernels by (`backend.hpp` `RowRuns`): for a prompt's rows the position one
  past its last token, for a generated token 1. `prefill`, `score` and the
  server set it, so a prompt computes the same in one pass or in slices.
  An entry of many generated tokens at extent 1, which is how the server recomputes a paused request's reply, takes the decode kernels for every one of them.
  `reply` says the entry continues a reply, a generated token or a verify of drafts; only the code that dispatches one sets it (`step`, `step_ahead`, `draft_verify`, the server's decode and verify entries, the bench's batched decode), never a prompt's slice, a job or a resume's recomputed tokens, whatever their extent. Its run carries it (`RowRun::reply`): such rows count as `decode` in `experts()` and the rest as `prompt`, and a cached step reads and ranks its experts by it.
  `prompt` is the rows the entry's prompt runs in all, a reused prefix not among them, which `prefill`, `score` and the scheduler set on each slice, and zero where the entry is all of it (`RowRun::prompt`).
  `context`, true by default, asks an embedded drafter for the entry's context rows; `prefill` clears it on a prompt's slices before the drafter's window (`ModelPlan::draft_window`) of the prompt's end and of its kept state.
- `Model`: built from `ModelWeights` over one backend (the CPU's by
  default) or over several with a `Placement` and an optional
  `AdoptWeight`, planning the weights itself or given their plan
  (`plan_model`), as `place_model` gives it; the fixtures and the synthetic
  bench wrap their file in `gguf_weights`. The model keeps no tensor view or
  GGUF model reference; it shares the architecture object and retains any
  explicit row sources. Each ordinary weight is put on the backend that hosts its role, which on
  the CPU reads the file's bytes in place and on a device copies them.
  A weight with an external row source retains that source instead of adopting
  the full table. Admission requires a declared mixer gather lookup, matching
  source type, dimensions and bytes, no expert streaming for that role, and
  an unsharded gather role. The original tensor layout is still validated;
  tensor groups replicate the requested packed rows instead of sharding the
  external table.
  Each device whose mixer layers keep KV (`LayerPlan::cache`) gets a
  `KVStorage` for exactly those layers, each indexed within it by its place
  among them, with its own pool and block size; the block sizes of a
  model's storages must nest, one dividing the other, since a shared prefix
  ends on a whole block of the largest, or the model is refused. Every
  used device adopts the position tables, sized to cover the context capped at the pool's tokens (`positions()`, past which a pass, a draft or an image is refused), which the architecture filled once
  (`fill_tables`); some architecture parts read a table even on a device with
  no mixer layers. Qwen4Exp's feed-forward path clears its accumulation row
  from the zero-row table before expert accumulation. CPU adoption borrows the
  model's host vector, while copying backends copy it. A pass calls the architecture's
  parts, each with a `Step` on the device that runs it: the embedding on
  the first stage, each layer's mixer and feed-forward part, and the head
  on the output device. Its stages are
  runs of consecutive layers whose mixer sits on one device, and a device
  may run several (stage rounds, docs/MULTI-DEVICE.md, Placement and
  balance): its first stage in a pass (`Stage::round` 0) reserves and
  commits its storage, its later ones keep a count of their own and write
  through that pass's views and state slots; a model on one device has
  one stage.
  Where a device runs several stages, `run_chunks` dispatches a step's
  later stages first and each device's stages take their turns in that
  order (`queue_turn`, `take_scratch`), so the device takes its oldest chunk
  first, the order `pipeline_rounds` prices.
  When the roles use more than one device, the model, once made, asks each
  of them to hold between submissions (`Backend::hold_between_submissions`),
  since each waits while the others run their parts, and gives the request
  back when it goes; a construction that fails leaves no request standing, any it made rolled back.
  Each stage commits its own length, whatever its layers keep, so a stage
  whose layers keep no KV has no storage and still runs. Each device whose
  mixer layers keep a state slot (`keeps_slot`, a state or an entries layer) holds a `backend::StateStorage` of
  exactly those layers with `state_slots` + `checkpoint_slots` + `mark_slots` slots. Each slot has the common `ModelPlan::state` prefix plus its `LayerPlan::state_tail` F32 values, if any; a layer without a tail keeps the common stride. On a tensor group each member holds its head-sharded prefix and the complete F32 tail under the shared slot ids. With marks, a buffer holds each mark's saved recurrent inputs, `mark_rows` rows of every state layer; an entries layer saves none, since its rings hold `headroom` positions past what its rows read, so the model refuses `mark_rows` above it and a retract inside a mark sets lengths alone.
  An entries layer with pooled rows is also a layer of its device's KV storage, which then has no heads, so a plan keeps KV layers or entries layers and not both; every entries layer declares a native format, which `settle_cache` makes the cache type unless a side is given as f32 (`ModelOptions::kv_k_given`), swapping an embedded drafter's widths with the layers' where it declares one too, so its cache follows the plan's type, refusing f16 and two different sides by the flags' names, while a plan declaring none refuses native; the model settles at construction and the placement and the fit settle the plans they read, so all count the same widths, and K and V rows, an embedded drafter's alone in such a model, are stored as F32 under native (`stored_kv`). If one layer declares `token_history`, the model keeps its exact U32 tail in a host-resident array indexed by those same slot ids, outside device state storage. The pass supplies each entry's preceding IDs to the declared layer; the history owner advances the tail only after that stage commits. A separate host U32 mark buffer retains current IDs for retract. These allocations are zeroed at
  load and never grown (`Backend::state_alloc`), and a sequence takes one
  slot of the model's `SlotPool` in its first pass, once the pass is
  accepted and planned, and keeps it until its reset, its destruction or a
  move over it. The
  residual stream crosses devices wherever the placement changes
  ([passes](model-passes.md)). One
  default context serves the entry points the CLI uses, on the default sequence or on a bench's batched sequences.
  Read-only after construction apart from pool bookkeeping.
  - A pass, `forward` and the pass API (`reserve_passes`, `begin_pass`, `run_pass_stage`, `pass_logits`, `end_pass`, `abort_pass`), has its plan, its stages, the crossings between devices and its context's storage in `model/passes.hpp`, declared in the class and defined there ([passes](model-passes.md)).
    For a scheduler that keeps passes in flight, `stage_count()` and
    `pipelined()` say whether that can pay: several stages, the embedding on
    the first stage's device, the head on the last's and every feed-forward
    block beside its mixer or served on the mixer's device by slots that hold
    every expert or that the load filled (`layer_cached`,
    [expert homes](../MOE-OFFLOAD.md#expert-homes)). Where such slots are
    fewer than the experts, `prefill` cuts slices of up to the placement's
    held rows (`Placement::held_rows`), at least the whole ubatch, since a
    slice more pulls evicted experts again; such a slice runs as a held pass
    ([passes](model-passes.md)). `default_passes()` is how many
    passes such a scheduler keeps when none is asked for: one more than the
    stages' devices on a pipelined split and one elsewhere, and one too where
    such slots are fewer than the experts and the layers are fewer than
    `kCachedOverlap` times the busiest device's. `stage_on_host(s)` says whether stage s runs
    on the CPU, which computes as it is recorded, so a caller records it
    after its device stages, `stage_builds_on_first_use(s)` whether its
    backend builds its kernels on first use (`Backend::builds_on_first_use`),
    which the server's warm-up asks, `stage_waits(s)` whether recording it waits on
    its devices, as a tensor group's stage and each device stage of a
    pipelined layer split past the first do, so a caller
    keeping passes in flight may record it on a thread of that stage's,
    `stage_grouped(s)` whether it is a tensor group's, and
    `stage_backend(s)` gives the backend a caller timing the stages reads.
    `stage_reads(s)` identifies stages that prepare external rows; a server
    records their GPU stages on a recorder even with one pass on one device,
    keeping file reads outside its scheduler lock.
  - `make_sequence()`: a fresh history over the model's cache, a table per KV storage and a count for each stage without one.
  - `feeds()`, `fed_pass(...)`: `feeds()` reports whether a pass may take fed entries (one stage on one device that embeds and gives the logits, an architecture that embeds fed rows (`Architecture::embeds_fed`), argmax rows held, and no recurrent state but rings a fed pass's abort undoes by length, no drafter but one whose rows are KV alone (a DFlash sidecar), no image positions or layer that reads the pass's ids on the host); such a model reserves a second pass in flight without a pipelined placement, and `fed_pass` records a fed decode pass from one slot's argmax ids into the next.
  - `keeps_state()`: whether some layer keeps a recurrent state, which
    exists only at the end of what it has read, so such a model forks and
    takes a history back only at its checkpoint ([history](model-history.md)).
  - `cache_types()`: the K and V cache types the model settled (`settle_cache`), which the server and the `matrix-paths` line report.
    `checkpoint_slots()` and `checkpoints_free()` give the checkpoint slots in all and those a keep can still take.
  - A sequence's history, `fork`, `reset`, `retract`, `mark`, `keep`, `checkpoint` and an embedded drafter's `draft`, has its operations in `model/history.hpp`, declared in the class and defined there ([history](model-history.md)).
  - An embedded drafter (docs/SPECULATIVE.md, section 7), loaded where the plan has one: its roles resolved on the head's device, which must be the last stage's, but for a stage's (`LayerPlan::stages`) on the device the placement gives it (`Placement::draft_device`, `drafter_device`), on a tensor group over every member or, for a drafter that splits no role, on the first alone (`draft_members`) and the gather of the embedding table on `draft_table_device`, stage 0's but for a stage 0 apart from the head beside an unsplit table on the embedding's device, which gathers stage 0's rows there, a tensor the head or the embedding already holds there taken once; its cache more layers of that device's storage, KV (`drafter_kv_` the first of the plan's `draft_kv_layers`, each given the drafter's auxiliary and pooled widths and counted by the fit and `kv_used_bytes`) or, for a drafter whose plan keeps entries, a state layer (`drafter_state_`, per device) on each device holding a stage (`draft_devices_`), which the stages there reserve and commit with their own, so retract, fork, reset, checkpoints, tiers and a failed pass treat it as the layers'; its ops refused at load by name where the backend of a device it runs on lacks one; stages apart from the head (`draft_apart_`) refused off a pipelined split unless its stages record off their own devices only on one that runs no mixer, head or drafter table (the CPU holding `--cpu-moe`'s experts), on a device without layers and for a drafter that keeps KV or carries a row, and given handoff buffers on the head, along a draft's route and on a table's device apart from stage 0 (`draft_route`, `readers`), and each device a recording lock its stage's thread, the drafter's parts there and its stage items take (`Recording`, docs/SPECULATIVE.md, section 9); and, where it carries a row (`carries_row`), on that device a carried row a state slot (`Device::carry`), a zero row and each mark's room for the rows of the pass after it (`Device::saved_h`). Behind the last stage's submission, after the head, `draft_context` runs the drafter's rows over every row of the pass (`Architecture::draft_rows`), in parts where stages sit apart (docs/src/model-passes.md), where it carries a row each entry's first row reading the row carried at the slot its last stage's state is read from, or the zero row for an empty history, then carrying each entry's last normed row into the slot its state is written to and saving a marked entry's rows (`save_h`). `draft_logits(i, r)` reads draft row i's logits of the last draft's sequence r, in the order it was asked for, from the device memory of each member's vocabulary rows (`draft_head_rows`), so a chain writes no logits to host memory.
  - `state_slots()`: the sequences that may hold a recurrent state at once,
    `ModelOptions::state_slots`, zero for a model whose layers keep none; a
    server over such a model runs at most that many requests at once.
  - `kv_pools()`, `kv_pool_block_tokens(s)`, `kv_pool_blocks(s)`: the
    cache pools a scheduler admits against, one per device whose mixer
    layers keep KV, each in its own blocks; `kv_tokens_total()` is the tokens
    every pool can hold, and `kv_block_tokens()` the largest block, which a
    reusable prefix ends on; `block_floor(tokens)` rounds down to whole such blocks for the chat command's kept state, the server cache's prefixes and checkpoints and the fork `llmx-split-check` takes.
  - `row_class(extent)` is the one owner of which rows compute the same bits: each used device's `Backend::row_class` and whether the rows take a streamed layer on the device.
  - `set_threads(n)` applies to every backend and `threads_available()` reports the largest count among them, the host's wherever it sits in a placement.
    The thread getter reports the resolved backend count, allowing the CLI to restore automatic decode settings after prefill.
  - `n_tokens()` is the default sequence's length; `context_length()` and `n_vocab()` are the plan's; `rope_policy()` is the architecture's (`Architecture::rope_policy`, [rope](model-rope.md)); `positions()` is what the tables cover, the most a request may hold (`Scheduler::request_limit`) and the row classes `host_identity` lists; `lookup_store_bytes()` is the host bytes the lookup tables hold of their hot rows, each table once (`WeightRows::store_bytes`); `decode_columns()` is the fewest decode columns of its devices' backends (`Backend::decode_columns`).
  - `step(token_id) -> logits`: one entry of one token through `forward` on
    the model's own sequence and context. This is the decode path.
    The row is read in place and stays valid until the next pass, so a caller that keeps it past one copies it.
  - `step(ids, n, argmax = false) -> rows`: one entry of `n` tokens of extent 1 with every
    row's logits, as a verify of drafts feeds them, so every row takes the
    decode kernels and gives the bits single steps give; with `argmax` (draws that are `infer::plain_argmax`) the rows stay on an output device that can hold them and it returns null, `argmax_id(i)` giving each row's id and `logits(i)` a row read back; the rows stay
    valid until the next pass. `mark()`, `keep()` and `retract(length)` act on the
    model's own sequence.
  - `step(entries, n) -> logits`: one pass of `n` entries in the model's own context, the bits `forward` gives them in any context; a model bench runs its batched decode through it, so the decode uses the arena the fit reserved (`reserve_prompt`).
  - `prefill(ids) -> logits`, or `prefill(s, ids)` on sequence `s` in the model's own context: the prompt in chunks of at most `ubatch()` tokens, one
    entry per chunk, inside one backend prefill scope, so each weight row is
    read once per chunk instead of once per token. Only the last chunk asks
    for logits. The prompt is one transaction across its chunks. Over more
    than one stage the chunks run as a software pipeline (`run_chunks`):
    stage s of a chunk follows stage s-1 of it, and each device takes its
    chunks in order, which is what lets them share its arena. A stage whose
    recording waits on its devices (`stage_waits`: a tensor group's, which
    waits on the host for its lookup rows and an unserved member's residual, and past the first a device's, which waits for its
    rows) records on a thread of its own, its lane of `StageLanes` as the server's stages are, so its waits hold no other
    stage's recording, while the calling thread begins, prepares and
    commits every stage and records the rest. A slice leaves the last stage when that stage's devices retire its submissions, not when its recording returns, so one more lane, the completion lane, waits on them, reads every stage's busy time and stamps the time while the calling thread goes on. A CPU-only pipelined split therefore starts one extra thread per prompt. A stage takes chunk c once
    its chunk c-1 is committed, once the stage after it has committed chunk
    c-2, whose handoff buffer chunk c reuses, and the first stage once the
    last has committed chunk c-S, whose pass slot it reuses; a failure on
    any stage stops the others at their current chunk before the prompt's
    transaction is undone. A prompt's positions follow the first stage's
    length, which a chunk commits first. That needs the embedding on the first stage's
    device, the head on the last's and every feed-forward block beside its
    mixer, as every fitted split has; any other placement runs its
    chunks one pass at a time, each a ubatch. A pipelined prompt's chunks are slices of one cut that `Model::slice_cut` plans once at the start through the model's shared `SlicePeriods` record (`prompt_cut`, [slicing](model-slicing.md)), which `server::Scheduler` also reads (`Model::slice_lines`, `Model::slice_cut`) and feeds (`Model::observe_slice`, `Model::calibrate_slices`): it scores the equal cuts and cuts growing or shrinking by a ratio at each stage's own busy line, each stage a line through the device time earlier prompts' slices held its slowest device (`Backend::busy_ms`), with the fixed costs calibrated by those prompts' wall times, and it plans again only after a slice it did not price or one that ended at a stop. `prefill_slices()` says how many the last prompt took; every chunk carries the prompt's extent, so a split and any slicing compute what one device does.
  - `trace_stages(on)` / `stage_times()`: while on, each stage recorded keeps its host times (`StageTime`): when its recording started and ended, and inside it the wait for the residual's sending submission and the write of the rows into its device, which `receive` measures; `bench --profile` prints them by stage. The times, the replies' recording medians and the pacing counts are kept by `StageClock` ([stage_clock](model-stage_clock.md)).
  - `score(ids, each)`: the ids in chunks of `ubatch()` tokens from an empty
    history, each chunk an `every_logits` entry, calling `each(pos, logits)`
    for every position. This is the batched path perplexity scores through.
  - `prefill` and `score` take a prompt's images beside its ids (`MediaRun`, counted from the prompt's first id), which `add_media` gives the sequence first ([history](model-history.md)); `takes_images()`, `embedding_width()` and `embedding_backend()` are what `inference/media.hpp` opens an encoder beside the model with.
  - `set_ubatch(n)`: physical batch, set by `--ubatch` through
    `place_model`; `ubatch()` is the private getter the passes use, and
    `prefill_batch()` the most rows a prompt slice takes, the ubatch or the
    held rows where the placement holds them (`held_rows()`), which
    `prefill` and the server's scheduler slice prompts at, and
    `pass_rows()` the most the next one takes: beside running replies whole
    ubatches whose rows lie in expert slots the replies do not need
    (`ExpertTier::spare_slots`), at least one ubatch. llmx has no
    logical batch; see `docs/CLI.md`.
  - `reset()`: the default sequence's history returns to the pool while
    allocated KV capacity is retained.
  - The math is the architecture's: the model calls its parts and holds no
    elementwise loop and no host parallelism of its own, and whether to
    spread an op across workers is the backend's decision. What each part
    issues is on the architecture's page ([qwen3](model-arch-qwen3.md)).
  - A file's own checks come before the model is built, in its reader
    (`gguf_weights`, [registry](model-arch-registry.md)).
    Before any weight is adopted or model buffer allocated, each present
    role's type must be supported by its assigned backend (`supports_type`),
    including a tied head placed apart from the embedding. A refusal names
    the pass role or layer part, tensor, type and device index.
    The plan's optional `pass_ops` are also checked at this point on the
    assigned embedding or head backend. An unsupported op is refused by part
    and op name before any weight adoption or model-buffer allocation.
    A tensor no role uses is also refused when none of the model's backends
    supports its type. Metadata-only file access remains independent of this
    execution check.
    A routed layer's streaming eligibility is computed here once: its host
    reads in place, its distinct mixer device copies weights, and that
    destination supports every copied or windowed role. If a streamed type
    is unsupported, the whole layer stays on its host; other eligible layers
    can still stream. `resolve_tensors` reuses this decision. A layer kept
    home this way is named in `stream_note`, one line a reason (the type or
    op its destination lacks), which the CLI prints after the load.
    `streams_experts` says whether any layer streams, which a prompt's cut
    without prices reads (`SlicePeriods::set_streamed`, the server's
    `next_slice`; [model-slicing](model-slicing.md)).
    In the same pass over the layers, every op a layer's plan names
    (`LayerPlan::ops`) must be one the backend of its part's device
    implements (`Backend::implements`), or the model is refused with a text
    naming the layer, the part and the op; a stream destination that lacks
    one of a routed feed-forward part's ops leaves the layer on its host, as
    a type it lacks does.
    `resolve_tensors` walks the plan's roles in order - the pass's, then
    each layer's followed by a streamed layer's copies - refusing a role
    whose tensor is absent with `TensorIndex`'s text, checking each by its
    kind and returning its `Weight` from the same check, so a resolved
    handle is well-formed by construction and no other path produces one:
    a norm is an F32 vector of `in`, a matrix or gathered table is
    `[in, out]` and a table an F32 `[in, out]`, each with trailing axes of
    one up to rank four, and an
    expert stack is exactly `[in, out, experts]`. Each weight goes to the
    device of its part, and a tensor two roles take on one device is adopted
    there once, which is how a tied head beside the embedding reads the
    embedding's buffer and how each tensor reaches each backend at most once.
    A member's shard, or a role's run of rows, is a buffer of its own, kept by tensor and device so roles of several layers that hold the same bytes of a tensor (`shard::same`) share one, its F8_E4M3 grid with it.
    A tensor no role takes is never read, so an unused scalar or empty F32
    tensor, and views that share bytes, are accepted.
    A CPU backend starts its worker pool on its first parallel dispatch, so a fresh one has started no threads when these checks run.
  - Loading may enqueue uploads before a later tensor or allocation fails. The
    constructor catches failures inside its body and drains each used backend
    while its members are still alive. Normal model destruction also drains
    those backends before releasing weights, caches and position tables. Successful
    loading keeps uploads asynchronous.

The model reads the views only while it is built, and then only their
addresses. The bytes a backend that reads in place adopted must stay valid
while its buffer lives, which is the model's lifetime, and unchanged once the
load returns; a direct load fills them after construction, before anything
reads them. A backend that copies has consumed its bytes when `adopt` or
`write` returns (`backend.hpp`). The loader's streamed loads read the file
after construction to fill the storage a copying backend was given, so the
payload of a model whose every weight a copying backend took is released once
those writes are made (`GGUFModel::release_payload`). Construction
does not scan numerical weight contents, validate every possible metadata
extension, check arbitrary token IDs or establish recovery after an execution
failure. Those require separate input/session checks; they are not guarantees
of the configuration and layout validation above.

`prefill` enters one backend-owned synchronous scope around batch-buffer
allocation and every microbatch, including the final projection. Empty input
is rejected before entry; individual decode steps do not enter that scope.

Runtime resolution marks each associated scale companion used and takes its buffer on the same destination as its weight, including expert roles, with an F8_E4M3 grid's row shift (`weight_scale_shift`). A shard of an F8_E4M3 weight, a tensor group member's or a role's run of rows, takes the part of its grid over the rows and inputs it holds (`shard::grid`, [shard](model-shard.md)), held as the weight's copy is, with the count of that part, so its kernels read the grid at their own rows. Matrix callers use `Weight.operand()` to preserve the association in a backend `WeightView`; they do not rediscover scale tensor names. If resolution throws after asynchronous adoption begins, backend work is drained before the local adoption cache is destroyed, so buffers remain live until their users finish. Scaled operator controls cover F32/F16/BF16 requests, overflow and invalid grouped inputs before writes; model controls cover tied, layer-split, TP2 and mapped/auto/direct loading. Released-file, candidate HF and performance qualification remain separate in STATUS.

`ModelPlan::text_position_images`, the image id of an architecture whose image rows take plain text positions (deepseek41 on a `-vl` file, inkling2_loop, nemochonk), makes the model take images without three position streams; `takes_images()`, `text_position_images()` and `parts_join()` (`ModelPlan::parts_join`, the text a message's parts are joined with) read it.
`literal_text()` gives `ModelPlan::literal_text`, the control texts an assistant keeps where the architecture reads a request's control-token text as plain text.
`embedding_width()` is `ModelPlan::embed_width` where an architecture sets it, a residual row whose embedding fills only its start (inkling2_loop's bundle, whose token enters row 0 of six), else the residual over `embed_copies`; an image row fills that width and leaves the rest zero.
