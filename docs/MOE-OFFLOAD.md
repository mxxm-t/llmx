# MoE offload: expert homes, a host tier and the host hand-off

A mixture-of-experts model larger than its cards keeps part of its experts in host memory.
To run one, see [MoE offload](EXPERT-OFFLOAD.md); this page is the design record.
This page is the design for doing that at expert granularity with the host's work beside the cards', and the record of the steps built from it.
It continues `--n-cpu-moe`, which keeps whole layers' experts on the CPU ([MULTI-DEVICE](MULTI-DEVICE.md), Expert tiers; [CLI](CLI.md)), and the device expert cache ([backends-expert_ring](src/backends-expert_ring.md)).
ROCm is first; the interfaces are the GPU core's, so Vulkan and CUDA follow from the same owners.

Three parts make one architecture:
- **Homes.** Every (layer, expert) pair has a home fixed at load, a card or the host, chosen from a routing profile so that the cards hold the experts the routers pick most.
- **Misses beside hits.** A decode step's picks whose home is the host are computed by the CPU while the card computes the rest; the card decides which are which and the host is woken only for a step that has one.
- **Hand-off at the floor.** Whatever crosses between a card and the host inside a pass is ordered on the device's own queue and costs about one host round trip, 37 us measured, not a host wait for a submission.

The sections headed Planned are not built yet; the others describe what runs today, and `docs/STATUS.md` records each step with its figures.

## Why: measured 2026-12-11 and 2026-12-12 (record)

Qwen3.8-Flash-Next Q8_0 (48 routed layers of 512 experts, 10 picked a token), four 16 GB gfx906 cards under a 135 W cap and a 32-thread host, layer split, int8, 256 greedy tokens after a 580-token prompt, llmx at 2383d111d.
A reference engine that places single experts by a shipped profile was measured on the same machine, file and client.

| What | llmx `--n-cpu-moe 2` | Reference engine |
|---|---|---|
| Plain decode, tok/s | 47.6 to 48.0 | 42.2 to 42.6 |
| Drafted decode (MTP head), tok/s | 53.2 to 67.9 (`--n-cpu-moe 3`) | 70.7 to 73.2 |
| Share of experts in card memory | 95.8% (46 of 48 layers) | 95% plain, 86% with the head |
| Share of a token's 480 picks served from card memory | 95.8% | 99.5 to 99.9% |
| KV pool with the MTP head | 14,336 tokens | a 17k prompt runs |

What the difference is made of, each measured on that machine:
- **Whole layers.** Two layers on the CPU are 20 of 480 picks a token. A replay of llmx's own routing trace at the same card share, experts ranked by use, misses 0.98 picks a token at 0.95 resident and 2.15 at 0.85.
- **A CPU layer's fixed cost.** A CPU layer costs 1.6 ms a token. Its arithmetic, 10 Q8_0 experts' rows over 32 threads, is 0.48 ms; a host round trip inside a step (produce, read back, upload, consume) is 37 us at the median and 55 us at p99. About 1.1 ms is llmx's own hand-off.
- **The cache's fixed cost.** `--expert-cache` at 96.5% hits decodes at 30.3 ms a token against 21.1 for two CPU layers: about 150 us a cached layer a step, hit or not, against the 37 us floor, and it starts empty (88.9 to 91.7% hits on the first requests).
- **Room.** A layer's experts are 2.49 GiB, so room moves in steps of a layer; an expert is about 5 MiB.
- **A miss on the CPU.** One expert's row costs 0.048 ms over 32 threads against 0.45 ms to pull it over the link.

So the plan is the three parts above, in the order their gains were measured or projected: the hand-off first (about 1.1 ms a CPU layer a token), homes with CPU misses second, the cache's hit decision third.

## What exists now

- **Whole layers on the CPU.** `place_model` (`model/place.hpp`) adds a CPU backend before the devices and sets `Placement::ffn_device` to it for the first `--n-cpu-moe` routed layers (`ffn_on_host`). `Model` crosses the residual to the CPU and back inside the stage (`Model::cross`, `model/passes.hpp`), and `CpuBackend::moe_step` runs the step in three pool dispatches.
- **The device expert cache.** `Placement::expert_slots` gives each cached layer `ExpertSlots` on its mixer's device (`cached_slots`, `model/place_experts.hpp`); a step's missing experts are pulled through the device's `ExpertRing` in waves and the step runs in rounds of what the slots hold, the picks they hold from the load first, beside the host's first read. Residency is least recently used, starts with the experts the load put there (Expert homes, below) and changes while serving.
- **The split.** `split_layers` (`model/layer_split.hpp`) gives each device its layers by a footprint a layer; a layer whose experts are on the CPU counts without them (`device_held_plan`).
- **Routing traces.** `ModelOptions::routes` hands a caller each pass's picks, and `llmx route-profile` adds them up into a routing profile (The routing profile, below).
- **Expert homes.** The slots are filled at the load, as many layers whole as they can make, with the most picked experts first where there is a profile (Expert homes, below).
- **The lookup.** A cached layer's step of generated rows whose picks are all in slots runs the fused step on slot ids after one lookup launch, with no wave (The lookup, below).

## The routing profile

**What it is.** For each routed layer, how often each expert was picked over a calibration run and by how many of its texts, with the tokens and texts counted and the picks a token.
A text ends at the model's end token, at a window's end or after 1024 tokens; the share of the texts that picked an expert is the chance that a new request does, which the host's tier starts from.
Nothing else: no prompt text and no ids.

**Who makes it.** `llmx route-profile <model> --file TEXT [--out PATH]` ([CLI](CLI.md)): it runs the text in windows through the batched passes a prompt takes with `ModelOptions::routes` set and adds the picks up.
One owner, `inference/route_profile.hpp` ([route_profile](src/inference-route_profile.md)), holds the counting, the file's writer and its reader and the checks, so the command, the loader and the tests share them.
A profile is made once per model file, on the CPU or on devices.
`llmx route-profile` writes version 2, which also holds how many of the text's parts picked each expert; the start of every new request is weighed by them.
A file of version 1, made by an older llmx, still loads: it fills the cards the same way, new requests start from its pick counts alone, and the load says in one line that a file made anew is better.
Without a file nothing is asked of the user: the experts start unranked and the picks of all requests together rank them.
Few texts are enough: on DeepSeek-V4.1-Flash, one model and by replay alone, 16 texts of about 7000 tokens together bring most of what 1278 do ([route_profile](src/inference-route_profile.md)).

**Where it is stored.** Outside the model file, beside it as `<model file>.routes`, or where `--out` and `--expert-profile PATH` say.
The file is one line of JSON (`version`, `routers`, `layers`, `experts`, `picks`, `tokens`, `texts`, `text`, the calibration text's SHA-256) followed by each routed layer's counts and then each one's texts by expert, as little-endian u32, written whole through `format::OutputFile`.

**How it is verified at load.** A profile is used only when all of these hold, and the refusal names the one that failed:
- its version is the reader's, 2, or 1, which has no texts and gives each expert's chance from its picks a token, a poorer guess that the load names in one line;
- its `routers` is the model's: the SHA-256 over the stored bytes of the tensors each routed layer keeps beside its expert stacks, its router among them, in layer order (`route_identity`), which ties the profile to the routing and not to a file name, so a file with other routers refuses and a renamed file is accepted;
- its layers and experts a layer are the plan's;
- each layer's counts sum to its tokens times the picks a token, and no expert is in more texts than there are or than its picks allow.

A profile named by `--expert-profile` that fails a check stops the load; the model's own `.routes` that fails one is passed over with a line and the model is placed without it.
A profile never changes a result, only which experts are in device slots from the start; a poor one costs pulls.

## The route head

A route head is a small network per source layer l that forecasts, from what the pass has at layer l, the experts layer l + lead picks, so the expert tier can read them from the disk into host memory and from host memory onto the cards ahead of the step that needs them.
It is trained outside llmx on captured routes (the route drafter's harness) and given to a run with `--route-head PATH` (docs/CLI.md, Route head); a forecast moves bytes only, so a run's ids are those of the same run without one.

The head of source layer l computes, for each row, the logits of the experts of layer t = l + lead:

    o = direct x + mix gelu(hidden x + bias) + out_bias

- x is the row's router input at layer l, as layer l's router reads it;
- direct is one matrix for every linear term of x: layer l's own router and, where a head was trained with it, the target layer's router, folded with the head's scales at export, so they cost one product;
- p = sigmoid(o) is the forecast of one row.

A step of several rows joins them as independent ones (`Backend::column_softplus`): an expert's chance is 1 - exp(-sum of ln(1 + exp(o))), so an expert that many rows may pick is likelier than its best row says.
A prompt read in several steps at layer l joins the rows of all its steps so far on the device, and each step's forecast takes the place of the one before.
The chance runs from the head's layer until the pass's own step at layer l + lead is over; it belongs to that pass, so other requests between them do not use it up ([expert_tier](src/backends-expert_tier.md), A route head's chances).

**How sure a joined chance is** (2026-12-22, calculated by the version 2 head over captured router inputs of one test text of 14483 tokens and three training texts of about 7200, experts below the 8204 most picked, 187 a layer):

| rows | experts above 0.99 | of those picked | exactly 1 in F32 | rank correlation with the picks: sum | mean logit | highest row |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 4.9% | 96.0% | 2.4% | 0.331 | 0.298 | 0.329 |
| 744 | 26.2% | 94.1% | 12.9% | 0.698 | 0.573 | 0.676 |
| 2048 | 48.5% | 94.5% | 24.9% | 0.795 | 0.648 | 0.753 |
| 14483 | 83.5% | 96.2% | 63.6% | 0.840 | 0.720 | 0.746 |

A long prompt's chances stand near 1 because it does pick nearly all those experts, and the sum ranks them better than the mean of the logits or the highest row.

The file is a GGUF: `route_head.version` (2), `route_head.routers` (the model's `route_identity`, as a routing profile names it), `route_head.lead`, `.width`, `.experts` and `.hidden`, and per source layer `rh.<l>.hidden` (F16, hidden x width), `rh.<l>.bias` (F32), `rh.<l>.direct` (F16, experts x width), `rh.<l>.mix` (F16, experts x hidden) and `rh.<l>.out_bias` (F32).
`tools/route_head_export.py` writes it from the trained head's folded arrays and refuses a value that is not finite or past 65504 before writing; the load refuses the same, another model's routers, widths, experts or layers that do not fit, a source or target layer that is not routed, a run without an expert tier and a tensor group (`infer::read_route_head`).
`Backend::route_head` computes the logits; its base runs the products, the bias and the gelu as their own ops, and a backend may fuse them where it gives the same bits.

### The end net

The same file may hold an end net, with route heads or alone: per routed layer, a small network that says as a prompt ends which of the layer's experts its reply will pick.
The experts that stay on the card and in the host tier are chosen by their counts of picks, which at a prompt's end describe the prompt; the net's answer joins its own request's counts there, in the picks of a reply token times the file's weight, so the experts the reply needs outrank those only the prompt used.
It is kept beside the picks, not among them, and leaves with its request: another request starts without it, and the same chat's next turn is given a new one.
It changes only which experts stay, so a run's ids are those of the same run without it.

At layer l, from the rows the prompt runs and those the same history's earlier prompts ran, but for a reused prefix whose picks are no longer counted and for the replies between, with E experts and H hidden values:

    x = sqrt([A / n, T / m, L]),  h = gelu(a x + h0),  o = (b + h v) f + bias + c h
    f = [ln r, g(A, n, 1), g(A, n, 8), g(A, n, 64), g(T, m, 1), g(T, m, 8), 1],  g(u, w, k) = ln((u + k r) / (w + k))
    N = exp(clamp(o, -12, 0)),  O = A / sqrt(n) + profile / k
    expected = weight (p N + (1 - p) k O / sum(O))

- A counts each expert's picks over those n rows, T the same with each row's weight halved every 32 rows and m the sum of those weights, and L is 1 where the last row picked the expert;
- r is the expert's rate in the training texts, profile its picks a row in the texts the need starts from, and k the picks a row;
- p, the share of the answer that counts, is the prompt's own judgement of the net, a layer's own. The net is asked at the half of this prompt's rows that join too, rounded down, and p is the one of the file's 15 shares from 0 to 1 that makes the picks of the rows after it likeliest in the pool p N + (1 - p) O of that ask, each scaled to 1.
  A net that names nothing right for a text, such as one in a language it never read, then leaves the counts as they are, at the same mass.
- p is 1 where the prompt's last token is one of the file's turn tokens, since the reply there is no more of the prompt's text, and for one of which a single row joins, which has no half;
- A and T are kept on the layer's device as whole numbers beside the request's row of picks (`ExpertTier::Turn`, `ExpertNet::kSets`), from its history's first prompt until another request needs the row, so a prompt read beside others counts the same, and one cut in several steps the same to about one part in a million of T, whose weights are rounded down at each cut;
- a prompt row joins once: those a fork ends short of, on a whole block, and runs again are left out, but for the last row of a prompt run again whole, which the net is asked behind;
- a request is answered once: a paused reply that reads its history again keeps the answer it has, and one paused before its prompt ended is asked at that end;
- a history whose row went to another request, or that comes back from a copy without it, starts empty counts at the row it resumes from, and its half is that of the rows from there on;
- a request past the 63 that have a row runs without the net, and `--verbose` says how many did.

A layer reads its own picks alone, so nothing crosses between devices and no step waits: the counts are one launch a prompt's step and an ask three a layer.
They follow the step's first wave where it has more than one, so they run while that wave's experts come from the host, and every later wave ranks by the answer.
Measured on an MI50 at 384 experts and 6 picks, on two nets trained for a model and picks of a recorded prompt, a layer:

| launches | 128 hidden values | 256 hidden values |
|---|---|---|
| a step's counts, 64 / 512 rows | 9.4 / 18.6 us | 9.0 / 18.5 us |
| an ask at a prompt's end, taken whole | 21.8 us | 24.5 us |
| an ask weighed by the prompt's second half | 36.9 us | 39.1 us |

By these the asks of a chat take about 0.9 to 1.0 ms over 40 layers, and those of a raw prompt, which is asked at its half too, about 2.3 to 2.5 ms ([DEVICE-TUNING](DEVICE-TUNING.md), The end net's ask).
With the counts of its rows, 29.4 us a layer for a step of 2048, the net takes about 3 ms of a raw prompt of 300 rows, 4 ms at 2k and 12 ms at 16k (calculated from those times), and nothing of a reply token.

An answer adds at most 2^21 (`gpu_shape::kExpectMost`) to an expert's count, so the answers of all 64 sets leave half of a flag word's 28 bits to the picks.

The file's keys are `route_head.end.version` (2), `.hidden`, `.half_life` (32), `.weight` (above 0, at most 256), `.state` (0), `.rows` ("prompt"), `.shares` (F32, 15) and `.turn_tokens` (UINT32), and per routed layer `rh.end.<l>.a` (F16, H x 3E) and `.c` (F16, E x H), `.v` (F32, H x 7), `.b` (F32, 7), `.bias`, `.rate`, `.profile` (F32, E) and `.h0` (F32, H).
The load refuses a file that lacks a routed layer, whose sizes no device takes (`ExpertNet::takes`), or that asks for another half life, sums over the layers or other rows.
It refuses a route head file, an end net's too, with devices in tensor groups (`--tensor-width` above 1).

## Expert homes

**What a load does.** With `--expert-cache SIZE` or a routing profile, the layers `--n-cpu-moe` or `--cpu-moe` keeps on the CPU run on their mixers' devices through expert slots, the device expert cache's (`Placement::expert_slots`), and each layer's slots hold its homes from the load.
With a profile and no `--expert-cache` the slots take what room each device has after the split, up to every expert; with it the SIZE caps them.

**Whole layers first.** What costs is how many layers are missing experts, hardly which experts are missing: a layer with every expert in a slot runs as a plain layer of its device, and one missing a single expert pays the cache's launches and its pulls at every step.
So a device's missing experts go to as few of its layers as can take them, no layer going without more than a third of its experts (`kPartialLoss`), and every other layer is whole.
Where they are more than a third of the experts of every layer, the slots spread over all of them: a layer with few slots pulls most of its picks again in every pass.
Without a profile every expert counts the same, and the layers that go without are the device's last; with one they are the layers whose least picked experts count the fewest.
One stage with a routing profile is the exception and keeps the most picked experts of every layer: a layer short of experts costs little where no other device waits for it, and there the pulls decide (One stage with a profile keeps the spread, below).

**Owner.** `expert_homes` (`model/place_experts.hpp`), beside `cached_slots`, which still finds how many slots a device's room holds.
For each device it makes the whole layers and then ranks the other cached layers' experts by the share of the profile's texts that picked them and then by its picks, a tie to the lower expert and then the earlier layer, so that equal ones spread evenly; every such layer gets its first, and the first ranked take the rest of the device's slots.
An expert's bytes are one size in a model, so the order is the same a byte.
`Placement::homes` lists each layer's experts and `home_picks` the share of the profile's picks they hold, which the plan shows as its `expert homes:` line.
`warn_few_homes` (inference/load.hpp) prints a warning at the load where that share is under half, and `/v1/health` gives the share and the pulls since the start under `experts` ([SERVER](SERVER.md), Protocol).

**The KV pool beside the homes.** A pool given by number (`--kv-tokens`), and the one `generate` sizes for its request, is fitted first and the slots take what it leaves.
A server's automatic pool would take every free byte, so `fitted_kv` (`model/place.hpp`) sizes it by need: the slots take the most a layer, up to the cap, at which the pool's least tokens still fit, and the pool takes more only where every layer has the cap.
The least is 8192 tokens for each request served at once (`kPoolRequestTokens`) and 32768 in all (`kPoolTokens`), and a third more where checkpoints then take up to a quarter of the pool.
- Why the slots come first: a byte of an expert's slot saves a pull at the tokens that pick it, while a byte of pool past the requests' own tokens only keeps more finished prefixes, and the pool's activations and scratch grow with it.
  A routing profile does not decide the split, as the share of its picks a set of homes holds overstates the share real decoding finds there.
  On DeepSeek-V4.1-Flash over eight MI50s, the pool by need decoded 32 to 51% faster than main's, which took the room past the hottest experts (KV pool by need against main, below).
- `--expert-cache SIZE` caps the slots; where every layer has its cap, the pool takes the rest.
- A server whose requests are longer names its pool with `--kv-tokens`, and the slots take what that leaves.

**The fill.** `Model::home_stacks` (`model/expert_homes.hpp`) names the runs of each stack the slots hold from the load, and the loader's stream sends them there: it reads them beside the devices' weights, in file order, in reads of up to 16 MiB with eight in flight, and the other experts stay in the file or go to host memory in the same reads (The experts the host keeps, below).
A copy out of the file's mapping takes a page a fault instead, which read a cold file at 0.16 to 0.22 GiB/s and 2.3 times the bytes against 1.4 to 1.5 GiB/s in the stream's order (docs/DEVICE-TUNING.md, Filling the expert slots from a cold file).
A direct load sends them out of the host's copy as it is read, and a mapped load copies them from the mapping.
`Model::fill_homes` then writes the layer's state with the map and the owners filled, so the first step finds its experts in slots and pulls nothing for them.
No kernel changes: a step reads the state as it reads one the cache filled itself.
A layer with a slot for every expert (`ExpertCache::whole`) takes each expert into the slot of its number and keeps no state and no ring traffic: its slot stacks are then the layer's whole stacks, so a pass gives the backend no slots and the step is the resident one, in decode the fused three launches.
No backend knows of it.

**The experts the host keeps.** The host holds one tier of the experts read from their files (`backend::ExpertTier`, `backends/expert_tier.hpp`), which `plans_expert_tier` (`model/place_experts.hpp`) plans wherever a partial layer's stacks are read from the file, and `Model::make_tier` makes beside the slots.
Its room is what the process may still take (`core::host_memory_available`, which reads the cgroup's limit too) less a reserve and a server's `--host-cache-bytes`, read again at most four times a second, by the ring's reader and as each pass is formed, so a shrink of the host's free memory gives frames back;
the reserve is a twentieth of what the host had free as the model was made, at most 4 GiB (`tier_reserve_for`), or what the lookup tables' stores of hot rows may take at once as they grow (`WeightRows::store_step`), or what the host's other uses take of it and return within two seconds time after time over the last ten to twenty minutes, where one of these is more, and the tier takes memory only while that much more is free, so what passes take and return moves no expert; `--expert-host SIZE` caps it.
Every expert the ring's reader reads from the file stays in a frame of the tier while one is free or the expert outranks the lowest one held; a pull of an expert the tier holds copies it from memory (`ExpertRing::Copy`), and the exit line counts those pulls as `pulled from the experts the host keeps`.
On ROCm on Linux the device reads a pull of an expert the tier holds from its frame at the frame's host address, the frame registered once for every card and held until the device has read it, so nothing is copied into the ring for it; Vulkan, CUDA, a Windows ROCm module and `--kernels generic` copy it through the ring, and `--verbose` counts each pull by path on the `expert cache` line (docs/src/backends-expert_ring.md, `Copy`).
Where the card's copy engine can take such a pull, it goes from its frame into the slot beside the card's work, and the device reads in place only what cannot (docs/src/backends-expert_ring.md, `Landing`).
With a routing profile or an end net one need ranks every expert, the picks of it the next step is expected to make: each running request's share of its own picks, and beside them the chance that the request after it picks the expert, which starts from the routing profile's texts and learns from each request that ends ([expert_tier](src/backends-expert_tier.md), One need).
Where a device reads frames in place (ROCm on Linux), a wave copies the slot of an expert a pull takes off its card back into a registered frame of lower need by the ring to the host (`CopyRing`, by DMA where a copy engine serves it), before the pull overwrites it and with no host wait; elsewhere such an expert is let go and read from its file again (docs/src/backends-expert_tier.md, Copy back).
On the real trace of DeepSeek-V4.1-Flash over four cards (cache replay, 4280 frames, least-recently-used slots) a prompt weight of 0 serves 50.1% of decode pulls and 26.2% of prompt pulls from the host, against 40.8% and 20.3% at 0.25 and 27.2% and 18.2% at 1 (issue 1661 has the table).
Where nothing is copied back a card resident's need counts only what comes after its card has let it go, since it is read from its frame no sooner.
Without either file an expert's need is its picks by all requests together, halving over 4096 tokens (`ExpertTier::kHalfLife`).
Where the tier's room holds every expert without a home, the load fills them all, and then the homes, the most picked first, while room is left: a prompt's steps push homes out of their slots, and a home the tier holds is copied from memory by the next pull where it would be read from the file. Where it does not, it fills the routing profile's most picked of them over every layer until the room ends, and without a profile none: `home_stacks` names their runs into the tier's frames beside the slots', so the loader's stream reads a stack once, in file order, an expert that goes to a slot and to a frame too, and a first request reads few of them from the file.
Elsewhere it starts empty and fills as requests run; the `expert tier:` exit line gives the experts it holds, its memory and budget, those the load filled, the pulls it served, kept and read past it, the experts it let go and the frames it gave back, the frames pinned for devices to read in place and those refused, the steps of a device of another kind than the first to pin them and the steps whose registrar did not start, neither of which reads a frame in place, and the memory of its frames that lies in large pages (docs/src/backends-expert_tier.md).
An `expert tier's room:` line after it gives what the kept rows of lookup tables read from their files take of the same memory, and the most they may.
A read around the file cache asks for whole blocks of the file system, so large ZFS records make each expert cost more than its bytes ([Experts read from the disk](EXPERT-OFFLOAD.md#experts-read-from-the-disk)).
Every file read of an expert goes through one read queue ([read_queue](src/format-read_queue.md)), whose threads serve a pass with a reply's rows before a prompt's alone and both before the tier's reads ahead, read around the file cache where the experts are more than the host's memory, and count on one disk link that the `expert links:` exit lines print.
An expert with a home that a later pull pushed out of its slot is ranked like any other.
Each step also hands the tier the rows entering its router, a prompt's 16 of them spread over it, from which the tier forecasts the next four layers' picks with their own routers and reads the experts neither a card nor a frame holds ahead of their step, beside the pass (`ExpertTier::plan`, [backends-expert_tier](src/backends-expert_tier.md), Forecasts); the `expert forecast:` exit line counts them.
Where every expert of the layers it covers is on a card or in host memory and none is copied ahead from it, a step makes no forecast, and an exit line says at how many steps.
A forecast is for one pass's step, and one for the next token only for the pass that goes on from it, so requests served together do not take each other's.
Where the device copies beside its other work and the model gives a figure for it, the first of those experts for the next layer that is in a frame and off the card is also copied to the card early ([backends-expert_stage](src/backends-expert_stage.md)); the `expert guesses:` exit line counts them. ROCm on Linux offers that copy.
A generated row that is alone in flight can also run its layers once ahead of itself (a second run, `Model::record_again`): over the experts in slots alone, so it never waits for a read, and with a routed layer's weights raised to the sum they would have with every pick there.
What it computes is only near the row's true values, so nothing of it is kept: the picks of each layer go to the tier as that layer's names for the pass itself, whose own run then writes every place of the history again and gives the bits it gives without one.
It takes the lookup rows of an Engram layer where they have come and runs that layer without them where not.
The model starts none where every expert is in memory, for a pass of several rows or beside another one, behind a mark or a kept state, for a tensor group or a model with a drafter, or on a backend without the step (`Backend::runs_again`, ROCm and CUDA have it); the `expert second runs:` exit line counts them, or gives the reason.
In a direct load, which has every expert in memory already, there is no tier.
- Why: one owner for the host's experts, sized from the host and not from a fixed share, serves the most pulled of them from memory whatever the model's size; on DeepSeek-V4.1-Flash's trace a simulation of this policy served 70% of decode pulls from 75 GiB, against 32% for the profile's static choice (docs/DEVICE-TUNING.md).

**On a layer split.** A prompt's slices flow through the devices at once (`Model::pipelined`) where every offloaded layer is served by slots.
A whole layer is cut as any other; where a layer's slots are fewer than its experts a slice holds up to the placement's held rows (`Placement::held_rows`, docs/src/model-place.md), each layer's attention running over them a ubatch at a time and its experts' step once over all, so a layer's slots pull each expert they miss once a slice rather than once a ubatch.
Held rows come from one eighth of what a device has left beside its layers, the slots taking the rest, for `generate`, `bench` and `serve` alike, whose scheduler slices a prompt at the same rows (`Model::prefill_batch`); a server with a drafter holds none, since its verifies' marks may not hold.
A server's automatic KV budget holds rows too, in the same eighth of the room its slots have beyond one a layer; where its slots reach the cap it keeps that eighth beside them before the pool takes the rest, so the rows are not taken from the slots `--expert-cache` names.
The placement's lines give the rows as `held rows: a prompt slice holds up to N rows, a step of those layers' experts over up to F of them`, on a server's split followed by `beside which a short prompt reads up to J rows a pass` (docs/SERVER.md, The round); a prompt longer than N runs as several slices, each pulling the experts its rows pick and the slots miss.
A layer's feed-forward runs over a held pass in steps of F rows (`Placement::step_rows`), each pulling the experts its rows pick, so a layer's experts are read from their store once for the whole pass and a later step takes them from host memory.
Where the experts are read from their file and every card records its own stages alone, a card keeps no memory for those rows beyond a ubatch: the prompt lends the last slots of the card's expert pool for its own rows and gives them back as it leaves the card, so replies have those slots the rest of the time, and F is then one ubatch.
The `held rows` line then says in how many devices' expert slots the rows lie and the most a device still keeps for held passes at all times, and the `expert lend:` exit line how many experts such prompts took off their cards.

**What stays on the host.** An expert without a home stays in host memory or the file, as under the expert cache, and a step that picks it pulls it into a slot through the device's ring, the least recently used slot of the layer giving way.
So every expert is computed by the device's kernels and summed in the device's order whatever the homes are: the result is the one of the experts all on the devices, bit for bit, and it depends on neither the profile nor what ran before.
This is where the build differs from the plan below, which fixes the homes and computes a miss on the CPU: a pull keeps the device's bits without the CPU twin, at the cost of the cache's handshake a partly homed layer a step.
Computing the misses on the CPU was built and measured slower than the pulls, in prompts and in decode alike (Planned, below).

### Expert homes on the command line

With a routing profile, the layers whose experts `--n-cpu-moe` or `--cpu-moe` keeps on the CPU run on their devices through expert slots, as under `--expert-cache`, and the slots hold the profile's most picked experts from the load, so the first token already finds them there.
Each device gives its room after the split to its own layers, up to every expert; `--expert-cache SIZE` caps the slots as it does without a profile.
It makes as many of those layers whole as it can and leaves its missing experts, the least picked ones, to a few, each going without at most a third of its experts; where that is not enough, and on a placement of one device, its most picked experts take the slots, a slot a layer at the least.
Without a profile `--expert-cache SIZE` fills the slots at the load the same way, the device's last layers going without, and needs no knowledge of the text: a layer missing experts costs time at every step, whichever they are.
A generated token's step of such a layer finds its picks' slots on the device and runs without the host planning it when they are all there, on a layer whose slots hold nearly all its picks; the `expert cache` lines at exit end with the steps found in slots and those given back ([MOE-OFFLOAD](MOE-OFFLOAD.md)).
A layer with a slot for every expert, with a profile or without, holds them all from the load and runs as a layer on its device does, at that layer's speed; `--verbose` counts such layers at exit as `expert cache: N layers whole in slots ran as layers on their device`.
An expert without a slot stays in host memory or the file and is pulled into a slot when a step picks it, so every expert is computed by the device's kernels and the result is the one of the experts all on the devices, bit for bit, whatever the profile.
Where the default takes no slots, `--expert-profile` changes where those layers' experts run, from the CPU to the devices: with it, `--n-cpu-moe 2` gives the tokens of `--n-cpu-moe 0`, not those it gave before, because the experts now run the device's kernels.
The profile is the file `--expert-profile` names, refused where it is not this model's (its version, its routers' SHA-256, its layers and experts, its counts), or else the model's own `.routes` file beside it, which is passed over with one line on stderr where it is not, the model then placed without it.
`--expert-profile` asks for the slots as `--expert-cache` does, a slot a layer at the least and before an automatic KV budget; the model's own file asks for none, so the default's rules hold beside it: a token's picks a layer at the least, the model's context before the slots, and no slots where the default takes none.
A device without an expert cache, such as a Vulkan one whose running shaders see no host write, has no slots for a profile: the named file is refused and the model's own passed over.
`--verbose` shows the homes as `expert homes: N experts of L of those layers in device slots from the load`, and with a profile the share of its picks, as `, P% of the routing profile's picks`.
A server without `--kv-tokens` leaves those experts their slots, and the held rows' share beside them, before its KV pool takes the rest (CLI.md, `llmx serve`); with it, the pool is the number given and the slots take what it leaves.
To choose the split yourself, pass the tokens your requests hold at once, as `serve MODEL --cpu-moe --expert-profile FILE --max-seqs 4 --kv-tokens 131072` for four requests of 32768.
A load whose slots hold less than half of the profile's picks prints a warning, and a smaller `--kv-tokens` leaves the slots more memory; `/v1/health` gives the hit counts under `experts`.
`--expert-profile` is refused without experts on the CPU, with `--moe-stream-from` and with a tensor width.

### Slots by default

Without `--expert-cache`, the experts `--n-cpu-moe` or `--cpu-moe` keeps on the CPU take slots in the room the devices have left, as under `--expert-cache` with no cap, with or without a profile.
**Owner.** `plan_placement` (`model/place.hpp`) plans with those slots first (`slots_by_default` says where they may go), the request marked `expert_leftover`, and keeps that plan unless the KV budget is short of what a plan without slots holds.
Where the experts take none, the placement's `experts:` line ends with `, no device slots:` and why: the device that caches no experts, shares the host's memory or lacks a type or an op, the layer whose experts the cache cannot name, the fit's refusal of the slots, the KV tokens they would leave, or a device that takes whole caches only (`default_slots_refusal`, `without_slots`).
**Whole caches only.** A device whose backend says no to `Backend::partial_expert_caches` takes default slots only where every cached layer holds all its experts (`whole_caches`), and otherwise leaves them on the CPU with `, no device slots: NAME takes whole expert caches only (issue 2129)`.
ROCm on Windows says no: on the R9700 a partial cache of 1 to 8 GB decoded Qwen3.6-35B-A3B Q4_K_M at 1.57 to 2.63 tok/s against 27.21 with `--expert-cache 0`, and 12 GB hung its prompt (issues 2129 and 2100, measured 2026-12-22, cause unknown).
A named `--expert-cache` still takes a partial cache there, for diagnosis; the guard goes once a partial cache's misses are measured faster than the CPU's experts on the R9700, and is keyed on the cause once one is found.
ROCm on Linux keeps partial default caches: one MI50 under `--kv-tokens 786432` decoded at 63.8 tok/s with 6568 slots against 16.6 without them.
They may go where every device keeps expert slots in memory of its own (`Backend::caches_experts`, not `memory_is_host`), runs every op of those layers' feed-forward steps and holds their types, each layer has three expert stacks without scale companions, and nothing streams them (`--moe-stream-from`).
**What the slots may take.** Each cached layer holds at least a token's picks (`least_slots`), since below that every step copies all it picks; a device without that room leaves the experts on the CPU.
The KV budget is fitted first, as without slots: a budget given by number, or the one `generate` sizes for its request, stays whole, and a server's automatic pool keeps a request of the model's whole context beside its 8192 tokens a request (Expert homes, The KV pool beside the homes).
Where the slots would leave less KV than a plan without them, that plan is taken, and where the host does not hold the experts, the slots read them from the file whatever they leave.
**A build short of them.** A built model can run a device short of what the fit read, as a runtime takes memory it never states; `build_fitted` then cuts these slots (`cut_slots`, `PlannedModel::expert_leftover`) before any KV: a short device's cached layers give up the slots of what it lacks, or half where no reading names it, never below a token's picks, and the homes are spread anew. In a tensor group the member that lacks most says how many go, each slot freeing its share of the expert there.
So a `generate` load that a full set of slots leaves short loads with fewer, where a named `--expert-cache` keeps its size, and only an allocation that fails at the floor ends the load.
**Why no share of the experts decides it.** The slots give the experts the device's kernels and their bits, the ones of the whole model on the devices, so a run's tokens do not depend on how much room was left; a share rule would make them depend on it.
`--expert-cache 0` keeps the experts on the CPU, as the flags did before.
**Tensor groups.** A group has no path for experts that stay on the CPU, so the plan with slots is its only one: it stands where the slots cut the KV budget too, and a reason that would leave the experts on the CPU, `--expert-cache 0` among them, refuses the load by name.

## Streaming experts for long prompts (`--moe-stream-from`)

`--n-cpu-moe` and `--cpu-moe` run the routed layers they name on the CPU ([CLI](CLI.md), Expert offload).
A long prompt makes those layers the bottleneck: its tokens between them use nearly every expert, and the work grows with the prompt.
The CPU meets a prompt's rows with each expert's weights unpacked once for all of them, which is usually fast enough.
`--moe-stream-from N` (default 0, never) runs such a layer on the device instead for a prompt of at least `N` tokens, its experts copied there once per pass of up to `--ubatch` tokens ([CLI](CLI.md), Physical batch).
A layer whose streamed weights include a type or an op the device cannot execute stays on the CPU, and the load says so on stderr, as `streamed experts: the device lacks X, so these layers run their experts on the host: L, ...`; eligible layers still stream, and `--expert-cache` keeps such a layer home the same way.
The copy is a fixed cost per pass, about 0.9 s for twelve Q8_0 layers over the MI50's link and 3 s for thirty over the Radeon VII's, so it pays only for long prompts: on the MI50 with twelve Q8_0 layers on the CPU, 512 tokens prefill at 411 tok/s streamed against 311 on the CPU, while at 247 the CPU is ahead (268 against 223); on the Radeon VII the two meet at about 512.
`512` suits a machine that mostly reads long documents.
The count is the whole prompt's length, a reused conversation prefix included, so every row a prompt computes takes the same path in every slice, alone or beside other requests, and whether or not a server had part of it cached.
A server forks a cached prefix only where it took the path the new prompt takes, so the reply equals `generate`'s.
A short follow-up in a long chat therefore streams too and pays the copy, and `serve` makes that copy inside the pass that carries every other request's next token, so it delays every request sharing that pass, not only the follow-up.
With `bench --depth` the depth counts toward the length as well.
Generated tokens never stream, and neither does a one-token prompt, so `1` streams the prompts `2` does.
The device holds one layer's experts for this (about 640 MB for Qwen3-30B-A3B Q8_0).
Without `--n-cpu-moe` or `--cpu-moe` there are no experts on the CPU to stream, so a nonzero `--moe-stream-from` is refused, as it is beside `--expert-cache`, whose slots already run a prompt's experts on the device.

## Planned: fixed homes and the host tier

Expert homes, above, fill the cache's slots; what follows is the rest of the plan, homes that are fixed for the run on a slot map without the cache's clock and handshake.


**Owner.** `model/place_experts.hpp`, which already owns `cached_slots`: one function, `expert_homes`, turns the profile, the split and each device's room into `Placement::homes`, per routed layer a bitmap of the experts on the layer's device.
`split_layers` stays the split's one owner and gains one footprint term: a routed layer counts its non-expert tensors and a floor of experts, so the split is chosen without assuming a layer's whole stack fits.

**The fill.** After the split fixes each layer's device and the KV, activations and reserve are taken, each device fills what is left with its own layers' experts, most picked a byte first, until the next expert does not fit.
The split point is chosen among the fits by the profiled picks held, so a device that holds colder layers gets fewer of them.
Room moves in steps of one expert (about 5 MiB on Flash-Next Q8_0), which is what lets a drafter's head or a larger KV pool in without dropping a whole layer.

**Host tier.** Every expert without a card home stays in host memory, page-locked where the host allows it so a card can also read it in place (the prompt path below), and plain otherwise.
The loader reads a stack once: resident experts are uploaded in profile order as their device slots, the rest stay.
`--n-cpu-moe N` keeps its meaning (the first N layers' experts all have the host as home); with a profile and no flag the homes come from room alone.

**Device layout.** A layer's device stack holds its resident experts in slots with a map from expert to slot, the `ExpertSlots` layout without its clock, ages and waves: the map is constant for the loaded model.
The fused step reads an expert's rows through the map, so a fully resident layer runs today's fused kernels unchanged and a partly resident one the same kernels with one indirection.

**Homes are fixed for the run.** No eviction and no swap while serving, so which kernel computes an expert never depends on what ran before, on a row count or on a batch (AGENTS.md, Principles, Generic first).
This is the default's exactness rule: an expert's products always come from its home's kernel, the final sum is in slot order on the card, and a row's result is a function of the model, the profile and the placement alone.
It is the same class of result as `--n-cpu-moe` today: the CPU's and a card's dot kernels differ, each inside the HF bound of its precision ([PRECISION](PRECISION.md)), and determinism and batch invariance are the gates.
Adaptation (moving an expert between host and card while serving) is allowed only once the CPU's expert kernel gives the card's bits, the twin below; until then it does not exist, not even as an opt-in.

**The CPU twin (a later step, not required by the default).** For Q8_0 experts under int8 activations the products are integer dots a 32-value block, scaled and summed in f32 over the blocks.
A CPU kernel that rounds the activations by the card's rule and sums the blocks in the card's order gives the card's bits; its test compares every expert of a layer bit for bit between the CPU and the card over random and extreme rows.
With that twin an expert's home stops being part of the result, and the profile can adapt.

**Falsifiable microbenchmarks.**
- The fill: Flash-Next Q8_0 on four cards holds at least 95% of the experts plain and loads within 10% of today's load time, the resident uploads in profile order included.
- The indirection: the fused step through the slot map, every expert resident, is within the layout band of today's fused step at Flash-Next's and Qwen4-35B-A3B's shapes on gfx906 (base calibrated to the in-model call time first); outside it, the map goes into the kernel's own argument table instead.

**Falsifiable check of a profile's ranking.** Replaying a held-out trace against homes made from the profile at 0.95 and 0.85 resident gives at most 1.0 and 2.2 host picks a token on Flash-Next (the replay above gave 0.98 and 2.15); a profile from other text that misses this by more than 20% says the ranking is text-bound and the design needs the run-time adaptation it leaves out.

## Planned: misses computed on the CPU beside the card's hits

**The step on the card.** The route launch already writes a row's picks and weights.
It also looks each pick up in the layer's map and writes the step's host entries into the layer's exchange: a count, then for each the entry index, the expert and nothing else, in host-coherent memory beside the row's normed input.
The card then computes its resident entries' products as now.
The hit decision is the card's; the host learns of a step only through the exchange.

**The step on the host.** A step with a count above zero rings a doorbell word (Planned: the rest of the host hand-off, below).
The host computes each host entry's products from the host tier, `CpuBackend`'s expert rows over the pool (0.048 ms an expert measured over 32 threads), writes them into the exchange's product rows and releases the card.
A step with no host entry rings nothing: the card's final sum reads its count and takes no products from the host, so a layer whose picks are all resident costs no round trip, and a card whose layers are all resident runs with no doorbell at all.

**The sum.** The card sums the entries in slot order, a host entry's products read from the exchange in its slot's place, then the shared expert, as `moe_step` documents its order.
So the bits are those of the same step with every product in device memory, given each product's bits.

**Overlap.** The card's resident products and the host's run at once; the card waits for the host only if the host finishes later.
At about one host pick a token over 48 layers, a step with a miss costs the host about 50 to 115 us beside a card step of that order, so most of it is hidden.

**Owners.**
- The exchange and the doorbell: the GPU core (`backends/gpu/backend_core.hpp`), the one place every GPU backend gets them from, beside `ExpertRing`.
- The host's products: `CpuBackend`, through one new Backend call for a list of (entry, expert) products of given rows, the same row kernels `moe_step` uses.
- Which thread: the host hand-off's server (below); the model layer records the step and holds no thread logic.
- A prompt's rows do not take this path: a pass above a row threshold streams a layer's non-resident experts through the existing ring into spare slots, all links at once (plan item 6 of the phase, outside this page's steps).

**Falsifiable microbenchmarks.**
- A layer with 0 host entries costs the fused step's time within 5 us (no round trip); with 1 and 2 host entries the step's wall time is at most the larger of the card's time and the host's plus 40 us.
- Whole decode on Flash-Next Q8_0, four cards, 0.95 resident: at most 19.0 ms a token (52.6 tok/s) plain, from 18.8 ms of card time plus about one host pick; a result above 19.6 ms rejects the implementation, not the design, until its per-layer time is split.
- Four requests: host picks grow with rows (about four a step), not to 40 distinct CPU experts a layer.

## The lookup

A cached layer's step of generated rows, a token alone or a token with its drafts in a verify pass, looks its picks up on the device (`llmx_expert_look`, `kernels/f32_expert_ring.h`; `Backend::moe_step` of the GPU core).
After the fused route, one launch reads the layer's map for each pick, writes its slot or none, copies the step's output aside, and stores the step's number above the count of picks without a slot in a word of host-coherent memory.
The fused gate, up and down are recorded behind it on the slot ids, and the host flushes and reads the word from host memory, with no call of the device, while they run.
With every pick in a slot the lookup also advances the layer's clock, takes it as the slots' age and counts the hits, an expert several rows pick once, so the cache's state is what the cache's own step leaves.
With a pick outside the slots the output goes back to the copy and the step runs again as the cache's step, which pulls the expert in.
An expert's bytes are the same wherever they are and the device computes every product, so both ways give the bits of the step with every expert on the device, and the lookup needs no twin of its own beyond that comparison (`expert_look_bits`, docs/TESTS.md).

A step that is given back runs twice, so the lookup is taken only where a step is expected to find all its picks three times in four: `ExpertSlots::cover`, the share of the layer's own profile picks its homes hold (`Placement::home_cover`), or its slots over its experts without homes, to the power of the step's picks, its rows times the picks of a row, is 0.75 or above.
That is decided from the model, the profile, the placement and the step's rows, never from what a step finds.
A step of one row below the bound, or without a lookup row, marks its picks and pulls what is missing as the cache's step does, in one round since its picks fit the slots, and then runs the same fused kernels on the slot ids the round leaves (`pull_slots`); a step of several rows keeps the cache's step.
So does a step of several rows that the expert-grouped kernels take (2048 wide, Qwen4-35B-A3B), whose group table holds experts and not slots, and every prompt pass, which the fused step does not take.
The `expert cache` lines at exit end with the steps the lookup found in slots and those it gave back.
The GPU core has the lookup, so a ROCm or a CUDA device takes it; a Vulkan device runs every cached step as before.

## Planned: the rest of the cache on the card

- **Warm start without a profile.** Slots filled at load in layer order from the host tier, in place of starting empty.
- **No word on a hit.** The lookup folded into the route launch, and a step whose picks are all in slots waiting on no word; the lookup's launch, flush and word cost about 26 us a layer today.
- **Grouped steps of several rows.** A lookup for the steps the expert-grouped kernels take; the group table's shared-expert groups must pass it untouched.

**Falsifiable microbenchmark.** A cached layer whose picks are all in slots costs the fused step within 5 us; Flash-Next at 96.5% hits decodes within 1 ms a token of the same placement's resident time.

## Cache lookup measured on four MI50s (2026-12-12, record)

Branch perf/moe-cache-lookup-s187 against its base 9c5af55ae, Qwen3.8-Flash-Next Q8_0, four MI50s at 135 W in a layer split, int8, a 17,141-token prompt read in passes of 512 rows and 128 greedy tokens decoded, two rounds; prompt and decode in tok/s.
`cache` is the base, `lookup` this change on all 48 cached layers, `lookup + whole` an experiment that also ran the 24 layers whose experts all have homes as plain device layers, and `fixed homes` an experiment in which a pick without a home was computed on the CPU in place of being pulled.

| Cell | cache | fixed homes | lookup | lookup + whole |
|---|---|---|---|---|
| `--cpu-moe` with a profile, prompt | 1842, 1844 | 1307, 1307 | 1844, 1839 | 1856, 1855 |
| `--cpu-moe` with a profile, decode | 36.9, 36.7 | 33.4, 32.5 | 42.6, 44.4 | 46.8, 47.8 |
| `--n-cpu-moe 2` with a profile, prompt | 1370, 1398 | 1302, 1291 | 1371 | 1438, 1408 |
| `--n-cpu-moe 2` with a profile, decode | 43.3, 43.2 | 35.4, 35.7 | 43.6 | 43.6, 43.4 |
| `--n-cpu-moe 2`, decode | 44.9, 44.8 | - | 45.2 | 44.9, 44.8 |

The greedy ids of `lookup` and `lookup + whole` equal the cache's in every cell.
In the first cell 6091 steps were found in slots and 5 given back; a trace of 40 tokens after a 512-token prompt has 6.3 stream waits a token against the cache's 102, and one read of the lookup's word a cached layer, 48 a token.
A step found in slots saves about 78 us and one given back wastes about 220 us, from which the bound of three in four follows.
In the second cell the two layers have 192 of 512 experts in slots, 59.5% of their picks, and 206 of 254 steps would be given back, so the bound keeps them on the cache's step and the cell is level; the cache pulls 5.6 experts a step there, 2.1 ms.
Fixed homes lost because a CPU expert costs 528 us in decode, 5 MiB of weights read cold, in 700 of 3864 steps.

The branch as it lands, one-row steps only, on a1d1684b0, whose prompt passes of cached layers are not pipelined, against that base, same machine and cells, two rounds; `drafted` adds a drafter file of the model's MTP blocks.

| Cell | base prompt | change prompt | base decode | change decode |
|---|---|---|---|---|
| `--cpu-moe` with a profile | 686.6, 685.4 | 685.7, 685.8 | 36.95, 36.77 | 43.18, 43.17 |
| `--cpu-moe` with a profile, drafted | 706.4, 705.4 | 705.6, 705.8 | 58.30, 58.24 | 60.40, 59.86 |
| `--n-cpu-moe 2` with a profile | 1402.8, 1401.5 | 1347.3, 1368.7 | 44.03, 43.79 | 43.94, 43.68 |
| `--n-cpu-moe 2` | 1219.2 | 1201.9 | 44.95 | 44.86 |

Greedy ids, kept drafts, picked experts found in slots and experts pulled are equal in every pair.
The first cell found 6091 steps in slots and gave 5 back, the drafted one 950 and 10, as its steps of several rows keep the cache's step, and the third took no lookup.
The third cell's prompt is 2.4 to 3.9% lower with no change to a prompt pass's work, and the fourth, which runs no cache code, 1.4% lower, so both are read as code layout and not separated further.

## Not chosen: generated tokens of low-cover layers on the CPU

For a layer the bound refuses, a generated token's step could take the layer's CPU path, which decodes at 44.9 tok/s in the second cell against the cache's 43.3, and keep the cache for prompt passes.
The CPU's expert kernel does not give the device's bits, so a token's result would depend on whether it was read as a prompt row or generated: a reply continued from kept rows and the same text read again as a prompt would differ, and an expert's products would no longer always come from one kernel (Planned: fixed homes and the host tier, above).
It can be exact only with the CPU twin of that section, the kernel that rounds and sums as the device does, which does not exist, so it is not built; with the twin it becomes a choice of the faster kernel for each phase with one result.
The exact choice today is the user's: no profile gives the CPU's decode with the CPU's prompt rate, a profile the cache's.

## The host gate as built on perf/moe-host-gate, not landed (2026-12-12, record)

A layer whose feed-forward block runs on the CPU crosses to it inside its stage, and the device's queue holds a gate for the rows' return (`Backend::host_gate`, `Model::host_layer` in `model/passes.hpp`).
- Out: the device copies the rows into its host-visible buffer and writes the gate's first word; the host reads that word instead of waiting for a submission.
- Back: the device's queue waits at a hold of the gate and then copies the rows out of the same buffer; the host puts them there and opens the gate.
- Look-ahead: the hold and the copies back are recorded before the host computes, and so is the next layer's mixer, behind them. The CPU layer runs on the recording thread after that mixer's submission, so the device starts the mixer the moment the gate opens instead of after the host has recorded it.
The look-ahead is one mixer deep: the host records it while the device still runs the mixer before the crossing, and a deeper one would delay the CPU layer, which the device waits for.
Nothing waits for a submission of the device while a hold is closed: a HIP event's wait returned only once the stream had drained, so a wait for the submission ahead of the hold hung.
The operations on each backend and their order are those of the crossing through the host (`Model::cross`), so greedy ids are those of the path it replaces; a backend without a gate, a tensor group, a streamed layer's split and a cached layer keep that crossing.

## Host hand-off measured on two MI50s (2026-12-12, record)

Qwen4-35B-A3B Q8_0 (40 layers of 256 experts, 8 picked a token and a shared one, width 2048, 4 hyper-connection streams), two gfx906 cards in a layer split, int8, a timing lane of 4 logical CPUs (2 cores of an EPYC 7262), 128 greedy tokens after a 269-token prompt, timers in a diagnostic build of main eaef5ee04 (cba4ef0cb, not landed), host load 19 to 32 from other streams' jobs.
A CPU layer cost 1.91 to 2.27 ms a token more than the same layer on the card (9.07 ms a token with none, 13.63 with 2 and 16.72 with 4, best runs).

| Part of a CPU layer, a token | us, range of the means over 4 runs |
|---|---|
| CPU layer (`arch->ffn`) | 1464 to 1772 |
| of it `moe_step`: router and shared gate and up | 153 to 179 |
| of it `moe_step`: the 8 experts' gate and up rows | 656 to 785 |
| of it `moe_step`: the down rows | 365 to 492 |
| of it the hyper-connection mix, the inject and the rest | 275 to 363 |
| Wait for the device's submission (the mixer before the crossing runs in it) | 245 to 376 |
| Crossing out: the copy recorded and the submission | 81 to 140, and 2208 in one run under load |
| Write into the CPU's residual | 2.4 to 2.6 |
| Crossing back: CPU copy, submission and the staged upload | 6.5 to 7.9 |

The CPU layer itself is three quarters of the cost on this lane: the three dispatches run 2.6, 16.8 and 9.4 million multiply-adds at 16 to 26 thousand million a second over 2 cores, cached weights and cold ones alike, so the kernel's arithmetic bounds it, not memory and not the pool's wake.
The hand-off's own part is what is left of a layer's 2.14 ms (1.91 beside the 0.23 the layer costs on the card) after the CPU layer and the mixer the device has to run anyway: 0.3 to 0.5 ms, in the host's recording of the next mixer while the device idles, the submission and the wait's return.
The look-ahead above removes the first of these; a second host thread was not built, since the lane's two cores both compute the layer and the recording thread is idle only while it waits for the device.

## Host gate measured on two MI50s: slower, and it hung once (2026-12-12, record)

The gate and look-ahead above, branch perf/moe-host-gate at 0e3f2e4eeb4f, against main eaef5ee04 and a layout control (the same tree with `Model::gated` false, 0435afe6a747), all three built the same way.
Qwen4-35B-A3B Q8_0, two MI50s in a layer split, int8, `--n-cpu-moe 2`, a timing lane of 4 logical CPUs and 4 threads, rounds rotated; `gen` is 256 greedy tokens after a 269-token prompt and `d16k` 64 tokens after a 17,858-token prompt.
Greedy ids were equal across the three arms in every cell, and at `--n-cpu-moe 4` on 128 tokens.

| Cell, tok/s | main r1, r2, r3 | control r1, r2, r3 | gate r1, r2, r3 | gate against main, same round |
|---|---|---|---|---|
| gen decode | 70.37, 78.41, 78.07 | 70.22, 78.73, 77.03 | 68.09, 74.81, 74.13 | -3.2%, -4.6%, -5.0% |
| gen prompt | 474.9, 488.5, 490.9 | 382.5, 479.4, 496.1 | 327.3, 413.5, 412.7 | -31.1%, -15.4%, -15.9% |
| d16k prompt | 588.3, 599.7, 597.4 | 593.2, 591.5, 598.8 | 508.5, 497.6, 512.9 | -13.6%, -17.0%, -14.1% |
| d16k decode | 73.31, 76.51, 75.44 | 71.49, 76.81, 76.55 | 61.01, 71.36, 71.40 | -16.8%, -6.7%, -5.4% |

Why, measured outside the lane on 16 CPUs (128 tokens, one pair each, host load about 20): with 16 threads the gate decoded at 70.68 tok/s against main's 78.49 and at `--n-cpu-moe 4` at 64.01 against 71.45, and with 8 threads at 88.77 against 86.78.
While a hold is closed a thread of the HIP runtime runs at 100% beside the pool (seen in the hung process), so a pool that fills the CPUs loses a core for the length of the CPU layer, and the loss grows with the layer's time, a prompt's most.
One run of the gate, the second with 8 threads, hung after the load with two threads at 100% for 8 minutes and was killed; its cause was not found.
The first build waited for the submission ahead of the hold (`Backend::wait`) and hung every time: the HIP event's wait did not return while the stream waited at the hold behind it.

So the gate as built is not landed: it costs a core where the lane has none to spare, and it is not safe.
What it leaves: the look-ahead needs no wait on the device's queue. The host can record the copies back and the next mixer into the backend's held operations without issuing them, compute the layer, write the rows into the host-visible buffer and then issue everything at once, with the submission's wait as today; that removes the host's recording from the device's idle time and holds nothing on the stream.

## Expert homes measured on two MI50s (2026-12-12, record)

Branch perf/moe-expert-homes, binary `0.3.0+g5c69f1c2fece` (the code of a7fc8a2cd), against main eaef5ee04 (`0.3.0+geaef5ee0428d`) and a layout control, the change's binary without a profile, which takes the path main takes.
Qwen4-35B-A3B Q8_0, two MI50s in a layer split (renderD128 and renderD129), int8, `--n-cpu-moe 2`, a timing lane of 4 logical CPUs, 3 rounds rotated; `gen` is 256 greedy tokens after a 269-token prompt and `d16k` 64 tokens after a 17,858-token prompt.
The profile counts 29,536 tokens of the wikitext test set that the prompts do not hold; with it the two layers' 512 experts all have homes, 100.0% of the profile's picks, and no cell pulled an expert.

| Cell, tok/s | main r1, r2, r3 | control r1, r2, r3 | homes r1, r2, r3 | homes against main, median | main `--n-cpu-moe 0` |
|---|---|---|---|---|---|
| gen decode | 79.36, 76.63, 76.87 | 75.74, 78.72, 76.73 | 110.30, 105.77, 107.32 | 107.32 against 76.87, +39.6% | 109.65 |
| gen prompt | 487.3, 485.7, 485.5 | 488.9, 488.0, 494.0 | 1437.7, 1436.7, 1437.3 | 1437.3 against 485.7, +196.0% | 1807.5 |
| d16k decode | 73.54, 72.73, 75.38 | 73.53, 71.85, 75.16 | 98.85, 99.14, 98.39 | 98.85 against 73.54, +34.4% | 100.13 |
| d16k prompt | 602.0, 607.2, 599.0 | 589.9, 603.6, 601.7 | 1971.3, 1970.7, 1970.9 | 1970.9 against 602.0, +227.4% | 3295.3 |

One round on 16 CPUs (renderD130 and renderD131, no lane, host load 26 to 32) gave main, control and homes 85.29, 85.95 and 108.21 tok/s gen decode, 843, 819 and 1427 tok/s gen prompt, 80.35, 80.04 and 98.89 tok/s d16k decode and 1116, 1089 and 1964 tok/s d16k prompt, against 108.58, 1815, 98.86 and 3269 with no CPU layer.

Greedy ids, as the MD5 of the `ids:` line, in every round of both runs:

| Cell | homes | main `--n-cpu-moe 0` | control | main `--n-cpu-moe 2` |
|---|---|---|---|---|
| gen | 2a7d0b60 | 2a7d0b60 | c5d099ef | c5d099ef |
| d16k | 1e917379 | 1e917379 | 17f82cf2 | 17f82cf2 |

So with a profile `--n-cpu-moe 2` gives the tokens of no CPU layer, not main's `--n-cpu-moe 2` tokens: an intended change, as the two layers' experts now run the cards' kernels, and without a profile the tokens stay main's.
Decode with homes is 1.3 to 2.1% below no CPU layer; a prompt is further below, 20% at 269 tokens and 40% at 17,858, where it reads 1971 tok/s against 3295 with nothing pulled, so the cache's own step in a prompt pass, rounds of 2048 rows and its handshake, is the cost left, which the fixed homes (Planned: fixed homes and the host tier, above) remove.

## Whole layers first measured on three and four MI50s (2026-12-13, record)

Qwen3.8-Flash-Next Q8_0 at int8, a layer split, `--cpu-moe`, a 17141-token prompt and 128 generated tokens from a cold start, MI50s at 135 W, the same ids in every row.
The placements were made with profiles that carry no knowledge of the text, on a build from before `expert_homes` made whole layers; two rounds on four cards and one elsewhere.

| Cards, share of the experts in slots | Layers missing experts a card, share each goes without | Prompt / decode tok/s |
|---|---|---|
| 4, 96% | 1, 51% | 2394 / 44.5, 2387 / 43.4 |
| 4, 96% | 2, 25% | 2458 / 44.2, 2468 / 44.5 |
| 4, 96% | 4, 13% | 2455 / 42.4, 2460 / 42.8 |
| 4, 96% | 12 (all), 4% | 2148 / 34.7 |
| 3, 70% | 7, 67% | 1191 / 21.6 |
| 3, 70% | 10, 47% | 1350 / 23.9 |
| 3, 70% | 13, 36% | 1423 / 25.0 |
| 3, 70% | 16 (all), 30% | 1400 / 25.1 |
| 4, 50% | all, evenly; as many whole as fit, the others nearly empty | 1151 / 16.5; 395 / 8.7 |
| 4, 25% | all, evenly; as many whole as fit, the others nearly empty | 755 / 9.8; 215 / 4.8 |

With the slots empty at the start the prompt read at 553 tok/s on three cards, 469 at 50% and 360 at 25%, decode level with the evenly filled slots.
The old rule, the most picked experts over all layers, gave 2171 / 33.6 on four cards with a profile of 60k tokens, and 1454 / 25.5 on three.
A layer that goes without more than about a third of its experts pulls again what the last chunk evicted, which is where `kPartialLoss` is set.

## One stage with a profile keeps the spread (2026-12-13, record)

Whole layers first on one MI50 with Qwen4-35B-A3B Q8_0 at int8 and a routing profile left three layers a third short, and decoded at 91 to 101 tok/s against 104 to 107 with the most picked experts of every layer, the placement main had.
On one device no other device waits for a layer short of experts, so the launches of a partly homed layer cost less than the pulls the most picked experts save; on a split the stage that waits holds up every device after it.
Qwen3.8-Flash-Next Q8_0 at int8 on one MI50 at 135 W, `--cpu-moe`, a 2143-token prompt and 128 generated tokens, two rounds, prompt / decode tok/s, the same ids in every row:

| Rule | With a profile | `--expert-cache 130G` |
|---|---|---|
| the most picked of every layer | 238 / 15.7, 251 / 14.4 | 222 / 14.6, 222 / 14.4 |
| whole layers first | 239 / 15.3, 237 / 15.5 | 245 / 15.3, 234 / 15.4 |
| whole layers first, one stage with a profile keeping the spread | 255 / 14.3, 239 / 15.4 | 245 / 14.5, 250 / 14.5 |

On this model and prompt the three are level within the rounds' spread; the rule keeps main's one-device placement with a profile, which the one-card measurements above were taken on.

## KV pool by need measured on eight MI50s (2026-12-19, record)

DeepSeek-V4.1-Flash-1214 MXFP4, `--cpu-moe --expert-cache --expert-profile`, `--dtype int8`, eight MI50s in a layer split, `serve` with one request at a time, on main 40879be86 before this rule: the automatic pool against `--kv-tokens 18432`, one binary, in the order automatic, 18432, 18432, automatic.

| | automatic pool | `--kv-tokens 18432` |
|---|---|---|
| KV pool | 702720 tokens | 18432 tokens |
| activations and scratch a card | 9.2 GiB | 3.0 GiB |
| expert homes | 9620, 99.1% of the profile's picks | 11400, 99.7% (8 layers whole) |
| pulls a decoded token | 12.5 | 6.5 |
| decode, 570 / 626 / 782 / 17002-token prompts, tok/s (two runs) | 4.12, 4.89 / 6.68, 7.43 / 6.65, 6.86 / 6.45, 6.42 | 8.50, 8.05 / 11.94, 9.49 / 10.20, 7.99 / 8.83, 8.93 |
| prompt, same prompts, tok/s | 18.2, 28.3 / 12.4, 20.3 / 29.6, 31.6 / 45.7, 72.3 | 88.5, 66.4 / 30.4, 18.3 / 54.1, 34.5 / 119.2, 129.9 |

Every cell gave the same ids in all four runs, and the pulls repeat exactly within a pool size.
The host's load was level between the two sizes (load average 22 to 25), and in each decode cell the slower run at 18432 beat the faster automatic one.
The profile said its 9620 homes hold 99.1% of its picks, while the run found 80.9% of its picks, prompts included, in the slots.

## KV pool by need against main (2026-12-20, record)

The rule above against main 6d8944113, each arm built the same way from its own commit, in the order main, by need, by need, main.

DeepSeek-V4.1-Flash-1214 MXFP4 as in the record above, `serve` with no `--kv-tokens` in either arm:

| | main | by need |
|---|---|---|
| KV pool | 702720 tokens | 90880 tokens |
| activations and scratch a card | 9.2 GiB | 4.5 GiB |
| expert homes | 9620, 99.1% of the profile's picks | 11400, 99.7% (8328 slots, 8 layers whole) |
| pulls a decoded token | 12.5 | 6.5 |
| decode, 570 / 690 / 846 / 17066-token requests, tok/s (two runs) | 0.55, 4.56 / 7.48, 7.53 / 6.80, 6.89 / 6.43, 5.04 | 8.43, 8.69 / 11.85, 9.92 / 10.41, 10.40 / 8.81, 8.82 |
| time to first token, same requests, s | 75.8, 19.1 / 67.7, 29.5 / 53.8, 24.1 / 304.6, 260.5 | 6.5, 5.8 / 19.2, 18.9 / 14.1, 13.9 / 124.0, 122.2 |

Every cell gave the same ids in all four runs.
In each cell the slower run by need beat the faster run of main: past the cold first request it decoded 32 to 51% faster, and the 17066-token prompt read at 137 to 139 tok/s against 56 to 65.

Qwen3.8-Flash-Next Q8_0 at int8 over four MI50s in a layer split, `--cpu-moe --expert-profile`, `serve` with up to 4 requests, in a container capped at 92 GiB.
Main's automatic pool did not load there: both of its runs were killed for memory at 82% of the load, as at a 64 GiB cap, while by need loaded with a pool of 36864 tokens, 51.00 GiB of host memory and 23544 homes, 100% of the profile's picks.
Given that pool by `--kv-tokens 36864`, main loaded with the same 51.00 GiB and 23520 homes, so its automatic pool was what overran the cap.
Aggregate tok/s against that main in two rotations, main, by need, by need, main and then by need, main, main, by need:

| cell | main `--kv-tokens 36864` | by need |
|---|---|---|
| warm | 46.59, 47.00, 46.21, 46.87 | 46.49, 46.62, 17.72, 46.56 |
| one short request | 47.84, 48.01, 47.22, 46.67 | 40.69, 48.24, 25.27, 47.85 |
| four short requests | 120.42, 129.03, 111.08, 119.67 | 62.71, 131.68, 77.96, 97.55 |
| one long request | 44.12, 45.07, 43.15, 44.55 | 43.35, 43.46, 44.38, 42.72 |

Every cell gave the same ids in all eight runs, and the placement lines of every run by need were the same.
The slow runs were the machine's: two more rotations with the zpool's reads logged every 2 s (2026-12-20, one with by need given `--kv-tokens 36864` as a third arm) slowed main as much, each time another job read a model from the same disks at 1.1 to 2.0 GB/s while ours read the experts its tier had not yet kept.
Main ran 16.2 tok/s on one short request and 19.9 on the long one under such a read, and by need 46.8 on four short requests; the memory cgroup reclaimed nothing until a host-wide OOM at 11:47 UTC, and the pool given by `--kv-tokens` behaved as the automatic one.
In the 8-run rotation (by need, main, main, by need, main, by need, by need, main), the cells with the disks below 450 MiB/s, by need's runs 4, 6, 7 against main's 3, 5, 8:

| cell | main `--kv-tokens 36864` | by need |
|---|---|---|
| warm | 44.02, 44.92, 46.36 | 45.97, 44.77, 45.58 |
| one short request | 45.56, 45.69, 47.77 | 47.59, 39.80, 46.21 |
| four short requests | 124.96, 129.81, 108.18 | 124.57, 122.87, 128.20 |
| one long request | 46.14, 40.72, 44.90 | 43.54, 42.14, 42.61 |

Every cell gave the same ids in all fourteen runs, and the long prompt's first token came at 10.20 s by need against 10.22 s at the median.
The long request decodes 2.8% slower by need at the median of every quiet run of the four rotations (43.46 against 44.70 tok/s, 9 runs against 8), inside main's own spread of 40.72 to 46.14.

## The disk link measured on the rig's pool (2026-12-20, record)

Direct reads of the DeepSeek-V4.1-Flash expert files from the rig's ZFS pool, measured outside llmx with the other readers locked out, set the read queue's constants ([read_queue](src/format-read_queue.md)).

| Reads | In flight | GB/s | An 18.8 MB expert, ms |
|---|---|---|---|
| direct, 4 MiB | 4 / 16 | 2.09-2.13 / 2.10-2.18 | 8.6-9.0 |
| direct, 1 MiB | 16 / 64 | 2.08 / 2.10 | 9.0 |
| direct, 16 MiB | 1 | 1.66-1.71 | 11.0-11.3 |

- The pool gives 2.0 to 2.2 GB/s once 4 MiB or more are in flight, and depth past 16 MiB adds under 10% and only queues: one expert takes 10.9 ms with 4 MiB in flight and 46 ms with 64.
- A 4 KiB lookup row read beside 32 to 64 MiB of expert reads in flight takes 31 to 80 ms at p99; with about 8 MiB in flight the expert reads lose under 10% of their rate.
- Buffered reads spend a quarter to half a core per 1 to 1.5 GB/s copying out of the file cache; direct 4 MiB reads with 4 in flight spend 9% of a core for 2.1 GB/s.
- A shallow reader beside a deep one got 0.08 GB/s, so a pass's reads go first in one queue rather than beside it.

## Planned: the rest of the host hand-off

- The look-ahead without a wait on the queue: the copies back and the next mixer recorded but not issued until the rows are in the buffer (a backend call that keeps held operations from being issued, and one that writes a host-visible buffer in place).
- The CPU layer's arithmetic, the largest part where the host has few cores: step 6 below, and the pool's workers kept spinning from the crossing out to the rows' arrival.
- The exchange's doorbell (Planned: misses computed on the CPU beside the card's hits, above) takes the gate as its owner.

**Falsifiable microbenchmarks.**
- The round trip alone, a one-row residual out and back with no CPU work, costs at most 45 us at the median on gfx906 against the 37 us floor.
- A `--n-cpu-moe` layer costs its CPU arithmetic plus at most 100 us a token, from the difference in ms a token between N and N - 2 CPU layers, greedy ids equal to main's.

## Order of work

Each step lands on its own with its test, its figures and the checks of its scope (AGENTS.md, Merge gates).
1. **The hand-off of whole CPU layers**: the gate with a one-mixer look-ahead was built and measured slower (Host gate measured on two MI50s, above); next is the look-ahead with the operations held on the host and no wait on the queue, then the pool's wake.
2. **The profile**: built, `route-profile`, the file, its reader and its load checks (The routing profile, above).
3. **Homes at load**: built on the cache's slots, `expert_homes` and the fill at load (Expert homes, above); left are the slot map in the fused step without the cache's handshake, the split's footprint term and homes from room alone without `--n-cpu-moe`.
4. **Misses beside hits**: the exchange, the card's hit decision and the doorbell; host entries computed by the pool while the card computes its own.
5. **The cache on the card**: the warm start is built with the homes and the lookup for steps of generated rows (The lookup, above); left are no word on a hit and the grouped steps of several rows.
6. **The CPU twin** for Q8_0 under int8 activations, then adaptation as an opt-in.

## Open questions

- Whether the card's final sum can wait in the kernel on the exchange's word for a step with host entries, or the stream's word wait must be recorded for every partly resident layer; the second costs a host answer a layer even on a full hit, about 15 us measured for upload and consume, and decides how much of step 4's gain a step with no miss keeps.
- Where the host's server thread runs when the server has several passes in flight: one a device, as the ring's reader is, or one for the placement.
- Whether a profile made at one precision ranks the experts of another well enough; the check of the profile section answers it per file.
- How homes are reported: `info`'s placement lines, and the record of paths that ran (`matrix-paths`), which must count host entries with their reason.
