# The server (ROADMAP #7)

Design for the multi-user front-end: what it needs, how it drives the model
layer that [EXECUTION](EXECUTION.md) built for it, what it gates on, and
the order the pieces land in. It follows the same rules as everything else
here: no external libraries, a knob is a flag, nothing is claimed until it
is measured against the single-sequence path and the reference.

## What it needs

- **One model, many requests.** Weights are loaded once and shared read-only;
  every request owns a `Sequence`, its own history in the KV pool, and no
  request's reset or cancel touches another's blocks
  ([ARCHITECTURE](ARCHITECTURE.md), "KV state and concurrent execution").
- **Continuous batching.** A device saturates through batch size, so the
  scheduler forms passes carrying a share of ready decoding requests
  plus slices of prompts or histories being recomputed. On a pipelined
  split several passes can be in flight. The model's pass API
  (`Model::begin_pass`, [EXECUTION](EXECUTION.md)) takes that batch: a
  prefill microbatch is one entry with many tokens, a decode step is many
  entries with one token each, and the two mix in one pass.
- **One submitter per device.** A `Backend` is driven by one thread at a
  time. The scheduler is that thread, but for a stage that passes share
  while several are in flight (a tensor group's, or past the first a
  device's on a pipelined split, whether its hand-over goes through the
  host or behind a device-side wait, and the first too where passes hold
  their rows, `server::stage_threaded`), which a
  thread of that stage records (The round, below); connection threads only queue
  requests and drain token streams. This is a contract, not a lock.
- **Streaming.** Tokens leave as they are sampled, over a plain HTTP/1.1
  response with chunked transfer or server-sent events, so a browser, curl
  or a client library reads them without a client of its own.
- **Prefix reuse without sharing mutable state.** A request whose prompt
  repeats the tokens of a finished request's history shares its full KV
  blocks read-only through `Model::fork` at the length of those blocks,
  which copies nothing, and prefills only what follows.
  Finished requests stay a while as donors; the donor with the longest
  run of matching full blocks is found by comparing tokens, not hashes,
  since a server holds at most `max_seqs` donors for one model
  ([KV-CACHE](KV-CACHE.md), "Prefix sharing"). A run is counted in the
  largest block of the model's storages (a device and the CPU in one
  placement can differ), which is whole in every storage because a model
  refuses block sizes that do not nest. A live request's growing history
  is never shared.
  Only rows computed in the classes the request computes them in are shared (`Model::row_class`, [SPECULATIVE](SPECULATIVE.md), section 1): at a first admission its prompt at the prompt's extent, so a follow-up turn shares the previous turn's prompt blocks where both prompts are of one class and computes the previous reply, which decode computed, as rows of its own prompt, and every reply equals the CLI's for the same prompt.
  The CPU's prompt rows are one class, but a GPU's class follows the extent until every longer prompt takes the same tiles, about 512 tokens (`Backend::row_class`, `Scheduler::steady_from_`), so there a follow-up shorter than that shares none of the previous turn's rows and computes its whole prompt, as the idle re-prefill does not run below it ([SPECULATIVE](SPECULATIVE.md), section 2).
- **A memory budget that admits, not crashes.** The KV pool holds `--kv-tokens` tokens in total, by default every whole block the devices' free memory holds beside everything else (the model's context on the CPU, or where a device's free memory is the host's or unknown; on Windows no more than the system can commit once its page file was asked to grow, since device memory counts against that, but at least the model's context), or the most whole blocks the devices hold beside the weights, a pass's activations and the recurrent states where they cannot hold a given one; a request holds at most the smallest of `--ctx-size`, the model's context and the pool, the positions the model covers (`Scheduler::request_limit`, `Model::positions`), fitted and backed whole as the server loads (`fitted_kv`), so no pass grows the cache and an admitted request never meets a device out of memory; a model that leaves no room for one block is refused before the server serves.
  A capped request is admitted when the pool can hold its prompt and its `max_tokens`, an uncapped one (a compatible route without `max_tokens`, or any request whose `max_tokens` is past the room its prompt leaves) when it can hold its prompt and a growth step, reserving more as it generates; otherwise it waits in the queue, and past `--max-queue` queued requests a new one is refused with 503, paused requests not counted.
  A request's donor is chosen before room is made for it, and the other donors are evicted, oldest first, when it needs their blocks.
  If the pool is still short, its donor is consumed: the request forks it and the donor goes, so the blocks they share are reserved once rather than for each, and a follow-up turn keeps the history it repeats however many donors fill the pool.
  A request that shares every full block of its donor, a follow-up turn or a resume, consumes that donor before any other is evicted, since all the donor holds beyond what the request keeps is a partial last block; the other donors go only if that does not make room.
  A donor is consumed only when the pool is short, so while there is room it stays for other requests sharing its prefix.
  Nothing is evicted for a request that would still not fit: it waits with every donor in place.
- **Room by first admission.** One function, `make_room`, decides who gives up blocks for whom, and a request's place is its first admission, never renumbered. Room is counted once, from the model's own block references: what is free is each pool's free blocks less what the running requests promised and have not taken, and what victims free is asked of the model for the set together, so a fork beside the donor it shares needs only its own blocks and two forks of one prefix free it only together; only its place among the paused changes, when it gives the pool's edge up (Turns at the pool's edge, below).
  A request takes donors first, oldest first; only a request that grows then pauses uncapped requests admitted after it, the latest first, each giving up its reservation and, if that is still short, the donor its history became.
  A capped request is never paused, and a request is never paused for its own growth: one that cannot grow sits out the pass with its cache as it is (a stall) and asks again before the next; what it lacks is held by capped requests or requests admitted before it, and the stall ends when one of them ends or is paused, or by an uncapped request admitted after it that a pass in flight holds, and the stall ends once that pass has retired.
  Blocks can also be held by no request at all: by a read from disk straight into the devices, or by an evicted donor whose copy to host memory still runs beside the passes. They come back in a later round with no pass, once the copies have retired.
  A stall stops such a read, a job's at any stall and a waiting request's where no plan gives the step's room, not even one that waits for a pass in flight; read on, it would leave a donor the step evicts at once. The waiting request looks at the disk again once there is room, and no such read starts while a request is stalled.
  With nothing else in flight the stalled request waits for those blocks (`Scheduler::await_room`), the round looking again each millisecond, at most the bound of a wait for a restore. Past it, or where no blocks are on their way back, that request alone ends with an error that says so; paused and queued requests go on.
  Paused requests wait apart from the queue, in order of first admission: they do not count against `--max-queue`, a client that leaves ends its paused request at the next round, its donor going with it when it holds less than a block, which no fork can share, and they hold nothing but an evictable donor.
  Each round with a free slot gives the growth steps that fall due their room before anything resumes or is admitted, so a newer request never takes the room an older request's step needs in the same pass.
  While a request is stalled nothing resumes or is admitted; everything that waits stands in one line (`admit_waiting`): the requests paused for another's growth first, oldest first, then those that gave the pool's edge up (below) and the queued ones merged by the number each took when it began to wait, a yielder at its yield and a queued request at its submission; admission walks it and stops at the first that does not fit. So without turns the order is what it was, the paused and then the queue, and with them a queued request is behind only what waited before it.
  `/v1/health` counts the requests paused now, the passes requests sat out and those whose room waited on a request in flight, the tokens resumes recomputed and the resumes that took their donor back.
- **Turns at the pool's edge.** Uncapped requests that cannot all hold their room do not wait for one another's end: they take the room in turn (`Growth::turn`, `Growth::yields`, `Scheduler::yields`).
  When a running uncapped request's growth step falls due while an uncapped request is paused, and it has held the edge for a turn, it is paused in that one's place: its history is kept whole, it goes to the back of the line of the paused, and the one paused longest resumes, holds the edge for a turn of its own and yields the same way.
  A turn is counted in growth steps, not passes, because a step falls due on a whole block, where a model that keeps a state can have its history kept whole; a pause inside a block is recomputed.
  Its length comes from two times the scheduler measures: a change of turn copies one history to host memory and the other back, timed from the yield to the first pass retired that carries the request the turn went to, and a turn is the steps that make the last change `kTurnShare`, a tenth, of the turn (a constant: at histories of 14k tokens together 5 percent makes a turn 14 to 20 s, 10 percent 8 to 10 s and 20 percent 8 s, one step, so more buys nothing), by the time the running request took for its last step; never under one step, and one step until a change has been timed. The change's time is the smaller of the last two timed (`Growth::change`), so one slow change, the first one among them, which allocates the tier's slabs, does not lengthen the next turn, and two in a row do.
  On Qwen3.8-27B Q8_0 over a tensor group of two MI50s a change of turn between histories of 14k tokens together is 0.7 to 1.0 s and a step of 256 tokens is 8 s, so a turn is one or two steps, and a waiting stream moves again after 8 to 16 s where it waited 87 s for the other's end; at 200k tokens a change is about 10 s by the bytes and a turn about 100 s.
  The request that used to run undisturbed pays for it: there its longest wait for a token went from 2.1 s to 9.5 s and it ended 73 s later, 227 s against 154 s.
  A request yields only where its history can be kept whole meanwhile: the copy it would leave is one the host tier keeps now, by the rule that makes the copy (`host_room`: the tier's room it may give and the host's memory for the slabs it takes anew), and, on a model that keeps a state, a free checkpoint slot, and only where the one waiting then fits; otherwise it keeps the edge as before, so a server without a host tier (`--host-cache-bytes 0`) behaves as it did. A server where turns were possible or asked for and will not happen says so in one line as it starts (`no_turns` in `src/server/api.hpp`): one whose host memory, given or by default, does not hold the longest history a request may have, with both sizes and, where it holds some, the history length up to which a request still yields (longer ones keep the edge, shorter ones take turns), or whose model keeps a state with no checkpoint slot. A server given a tier that holds a history takes turns wherever its caches are and says nothing, and so does one with its caches on the CPU at its default, where there is nothing to size.
  Each copy a request leaves in host memory at a pause supersedes the one its pause before left, a prefix nothing forks while the longer one exists, so two requests taking turns hold two copies there and no kept conversation of another user gives its place to their old ones.
  A request that arrives while two take turns stands in the same line as they do, behind the one then paused and ahead of the next to yield, so it is admitted at the next change of turn if it fits beside the request that takes the edge, and no stream of arrivals passes a paused request, each arrival standing behind it; what it reserves comes out of the room the two rotate in, and where that leaves the waiting one no room the holder keeps the edge until the capped request ends; a queued request with a smaller number than the turn's receiver is admitted first, and where it did not fit beside the holder and fits once the holder has yielded it takes the freed room and both edge requests wait until it ends, which a capped request's limit bounds; an uncapped request admitted ahead of the turn's receiver takes its turn in the rotation.
  Capped requests are never paused, a request alone at the edge is untouched, and each request still ends at the limit with the text it gives alone. `/v1/health` counts the turns given up (`pressure.since_start.turns`) and those kept because the host had no memory for the copy (`.turns_without_memory`), whose run the log says as it starts and as it ends; a turn given up while the copy could not be made would lose the history it leaves, so every change of turn would compute the other request's history again (production, 2026-10-17: a reply paused 20 times, nothing taken back, 67456 tokens recomputed).
- **An exact resume.** A request keeps its prompt and what it generated, never rewritten, and a record of how each stretch of its history was computed, its row classes: the extent each stretch took (`BatchEntry`), which chooses a device's kernels and, with experts streamed, whether a routed layer runs on the device.
  At its first admission that is the forked prefix as its donor recorded it, the rest of the prompt at the prompt's extent, and the generated tokens at extent 1; a donor keeps the classes of the history it holds.
  A resumed request whose own donor, the one its pause left, is still there because nothing evicted it takes that donor back whole, its partial last block included, and recomputes nothing: the rows it continues from are the ones it computed itself. Its history goes to that donor even when it holds less than a full block, which only it can take.
  Evicted, a paused request's own donor on a model that keeps a state is copied to host memory up to its checkpoint even inside a block, its partial last block included; that copy is the request's alone, promoted and taken back whole when it resumes, so it recomputes nothing either, and nothing else forks it or writes it to disk.
  Otherwise it forks only rows computed the way its own were, from a donor sharing part of its history, an identical request's or one holding a prefix it forked at its first admission, and recomputes what its cache lacks in the classes that first computed it, its generated tokens as entries of extent 1, which take the decode kernels however many rows they carry.
  So a paused request gives the logits, bit for bit, that it gives when never paused, on the CPU, on a device and on a layer split, and a request that never pauses runs exactly as before.
  The price of a recompute is time: recomputed generated tokens cost what decode rows cost, at most 64 a request a pass (`kReplayRows`), each counting as 1 / 64 of what the pass has for prompts, at least one token, so 8 of a 512-token slice, where a re-prefill as prompt rows cost less and changed the values.
- **Dependency-free transport.** HTTP/1.1 over BSD sockets and Winsock,
  request parsing, chunked responses, JSON in and out through
  `core/json.hpp`. No TLS: the server sits behind a reverse proxy when it
  faces a network, which is what every runtime's built-in server assumes.

## Structure

```
server/
  http.hpp       listen, accept, parse one request, write a response or a
                 chunked stream; non-blocking sockets, one thread per connection
  scheduler.hpp  the request queue, admission, batch assembly, the rounds
                 over the model's pass API, sampling, token channels
  scheduler_*.hpp
                 the scheduler's member bodies by concern: rounds, drafts,
                 stages, recovery and room
  cache.hpp      the cache behind one owner the scheduler calls: device
                 donors, message boundaries, host entries, the disk
                 tier's side, the restores, parking and the jobs
  policy.hpp     the policy core: the pools' blocks, the growth rule,
                 make_room, the round's stages, the decode share and the
                 logits rows, as free functions
  api.hpp        the routes and their JSON: /v1/generate, /v1/chat,
                 /v1/tokenize, /v1/detokenize, /v1/health, /v1/models,
                 /v1/chat/completions, /v1/completions
cli/main.cpp     `llmx serve <model.gguf> [--host H] [--port N] [--device D]
                 [--max-seqs N] [--max-queue N] [--ctx-size N] [--kv-tokens N] [--ubatch N]
                 [--cache-type-k T] [--cache-type-v T] [--threads N]
                 [--layer-shares A,B] [--n-cpu-moe N] [--cpu-moe]
                 [--moe-stream-from N] [--load-mode M] [--passes N] [--timing]`
```

`server/` sits above `inference/` in the layering: it uses the model, the tokenizer, the sampler and the chat template renderer, and adds scheduling and transport.
It does not drive `infer::generate`, which runs one sequence to its end: the scheduler advances requests through shared passes and has its own per-token end check (end of text, which a request's `ignore_eos` keeps out of the draw, any of its stop texts, its token limit), over the shared sampler (`infer::sample`, with the defaults and ranges of `infer::Sampling`) and `Tokenizer::is_eos`.
The directory is created with its first working route, not before.

### Threads

```
accept thread ---> connection thread (one per socket)
                     parse request, validate, tokenize, render the chat
                     template, enqueue a Request, then wait on the
                     request's token channel and write chunks until done,
                     looking at the socket every 100 ms meanwhile
scheduler thread   the only thread that calls the model, pushes to the
                   channels and counts the room
stage threads      one for each tensor group's stage while several passes
                   are in flight: each records the one stage of the one
                   pass the round hands it, and decides nothing
sampling threads   up to four, the scheduler's own: they draw a retiring
                   pass's rows beside the scheduler thread and touch
                   nothing else
log thread         writes the lines the others queue to stderr
```

A `Request` carries the prompt ids, the sampling parameters, a `Sequence`, the stop conditions and a channel: a mutex, a condition variable and a deque of sampled tokens that the connection thread drains, each an id with, for a request that asks for log-probabilities, the logits row they come from or the values themselves (`Request::Token`, Log-probabilities below).
Cancellation is a flag the connection thread sets once its client has gone, which it learns in one of two ways: a write to the client fails, or a look at the socket finds the connection closed.
The thread waits on the channel for at most 100 ms at a time and looks at the socket whenever 100 ms have passed since its last look, token or not, so a departed client is noticed within about 100 ms wherever its request is: waiting in the queue, prefilling, building a whole reply or streaming.
The look takes no byte and never blocks: an end of stream or a reset from the client is gone, and nothing to read, data waiting or only urgent (out-of-band) data is present.
So a client that shuts only its sending side after the request is taken as gone, since that arrives as the same end of stream, and one that has sent bytes past its request is taken as present until a write to it fails.
A client taken as gone gets no answer, not even an error: its request is cancelled and the connection closes, so a client that shut only its sending side and still reads sees the end of the connection.
The scheduler sees the flag at its next round: a queued or paused request ends wherever it waits, and an active one not in flight ends there, its history kept as a donor as a finished request's is.
One in flight completes its pass and is not sampled, since no one reads its token, and ends once that pass has retired, its cache consistent, so its history is kept as a donor too; a reset returns its blocks only once the last pass that read them has retired.

### The log

Every line the server writes while it serves goes through `core::note` ([notes](src/core-notes.md)), which queues it for the log thread, so a stderr that takes nothing (a full pipe, a held terminal, a stalled disk behind a redirected log) holds no pass, no reply and no connection.
The lines come out in the order they were queued, a request's line before those of anything that follows its reply, though a reader of the log may see it a moment after the reply.
The queue holds 1 MiB beside the piece being written; past that lines are dropped, and one line in their place says how many.
The end of `serve`, an error included, and `std::terminate` wait until everything queued is written, however long stderr takes; after a first signal a second one ends that wait too, also where llmx is process 1, as in the release images.
A process ended from outside (SIGKILL, the second signal) or by a fault (SIGSEGV, an abort inside a driver) loses the lines still queued, which are none a moment after the last one while stderr takes them.

### The round

The scheduler thread repeats a round over the model's pass API (`reserve_passes`, `begin_pass`, `run_pass_stage`, `pass_logits`, `end_pass`, `abort_pass`, [EXECUTION](EXECUTION.md)) in one context reserved at start for its passes in flight, each in a slot with its own handoff buffers, sized for at most one row per decoding request plus a ubatch of prompt or replay rows. Each new pass takes the ready decoders selected by `decode_share`, and each request wants one logits row at most.
On a pipelined layer split it reserves a pass slot per stage and one more and keeps one pass in flight per stage, so every stage works on some pass while the host samples one and forms the next; the one more is used only while prompt rows and replies overlap, a prompt's last chunks in flight included, so a prompt's next chunk continues while a pass of replies and its chunk before are in flight (`passes_in_flight`, The service rule, below); elsewhere it keeps one.
One device whose expert cache misses experts and whose prompts are held (`Model::lets_in`) keeps two, the second for the replies' pass between the waves of a prompt's, so a prompt there is read beside replies as on a split.
It also keeps one on a pipelined split whose device expert cache misses experts and whose busiest device holds more than two thirds of the layers (`Model::default_passes`): passes in flight evict each other's experts, which an even split's overlap wins back and a split such as 2 and 38 layers does not ([expert homes](MOE-OFFLOAD.md#expert-homes)). More slots (`--passes`) add no chunk passes: while both wait the round keeps the replies' passes and one chunk pass a stage in flight, so a reply's step meets one chunk at every stage, as the chunk budget plans; at `--passes` equal to the stages one chunk pass is left, and a stage idles half a step, since a prompt in flight continues only in passes holding it alone.
`--passes N` sets another number, which a placement that is not pipelined refuses above one, or above two where one device lets the replies in, and passes whose handoff buffers do not fit the memory are dropped at start, one at a time, with a line on stderr, never silently.
The policy the round follows is in `server/policy.hpp`, free functions over plain data that the `server-passes` CTest runs the round over with a simulated executor: `Pools` for what positions take in the pools' blocks, `Growth` for what a request reserves at admission and as it grows, `make_room` for room, `round_steps` for which stages a round records and which passes it retires, `decode_share` for how many decode entries a pass takes, `prompt_slice` for how many rows a prompt slice takes, and `logit_rows`, `take_rows` and `give_rows` for the logits rows a context reserves and where a pass's rows go.

```
round:
  collect: take the stages the stage threads finished: a recorded one
           counts, a failed one fails its pass alone
  drop:    end the queued and paused requests whose client left,
           wherever they wait, and look again as admission reaches each
  advance: from the last stage down to stage 1, each stage records the
           oldest replies' pass waiting for it, else the oldest pass
           waiting (run_pass_stage), chunk passes in formation order, and a
           pass advances a stage at most a round; a stage on the host, which computes as it is
           recorded, waits for the end of the round
           a stage with a thread of its own (stage_threaded) is handed
           to it; while some request replies it records a chunk's stage
           in layer groups, kQueuedGroups queued ahead, and takes a
           replies' pass posted urgent to it between two groups, so a
           reply waits at a stage at most the queued groups of the chunk
           there; a lone pass records whole, but a held pass
           (Placement::held_rows) is recorded in groups at every stage,
           since a short prompt may join it before the stage ends
  retire:  every pass whose last stage an earlier round recorded, oldest
           first: pass_logits waits on that pass's own ticket, the
           sampling threads and the scheduler thread draw its wanting
           rows in place, each with its request's own sampler state, and
           the ids go to their channels in entry order, each, when the
           request asked for logprobs, with a copy of its logits row, or
           with the values themselves once its reader has fallen behind;
           end_pass releases the sequences from flight; return the pass's
           logits rows; stages already submitted and committed their
           histories; a request cancelled in flight is not
           sampled; finish on EOS, a stop string or max_tokens, and keep
           the history as a donor when it holds a full block, else release
  cancel:  the active requests whose client left and that no pass in
           flight holds end, kept as donors as a finished request is
  -- the rest waits for a free slot, and a request in flight is never
     paused, parked or given room
  grow:    an uncapped decoding request not in flight whose next token
           passes its reservation reserves another step, the earliest
           admitted first, with what make_room gives it: donors, then
           pausing uncapped requests admitted after it, latest first; if
           that is not enough, or it would pause a request in flight, it
           sits out this pass (a stall); with nothing else to run it waits
           for blocks a stopped read or a donor's copy still holds
  admit:   unless a request sat out the pass, and while active <
           max_seqs: what waits in its one line, the paused for another's
           growth, then yielders and the queue by number; for each, take a resumed
           request's own donor if it is still there, else find the donor
           sharing the longest run of full blocks (for a resumed request,
           of rows computed as its own were); if make_room finds room for
           the history plus max_tokens, or an uncapped request's history
           plus a growth step (the other donors, oldest first, then
           consuming that donor; its own donor, or a donor whose full
           blocks the request all shares, is consumed first), take it,
           take its own donor back whole, fork the donor at the shared
           blocks or make a fresh sequence; else stop, evicting nothing;
           the cache's length is all the progress there is
  form:    while a slot is free and a request has rows to add, by the
           service rule (below): with only replies or only prompt work,
           one entry per decoding request that is neither in flight nor
           stalled, whose cache lacks only its last sampled id, up to the
           decode share, those that left flight earliest first, then a
           slice of the next stretch each prompt's cache lacks, at that
           stretch's extent, in the share rule's order, until the pass
           holds ubatch tokens (on a split each prompt in equal slices
           whose count minimises the pipeline's time after the passes in
           flight by the stages' price lines, among those whose next
           slice adds at most kMaxStepGapMs to when the last stage is
           through them while someone waits behind it, slice_capped;
           before they are priced a lone prompt about a
           2S-th of it, or the fewest equal slices of a ubatch where
           the model streams experts, and any other a ubatch;
           next_slice), the
           generated tokens a resume recomputes
           at most 64 a request, each counting budget / 64, at least 1;
           while both wait, on a split a pass of the replies packed by
           the decode columns or a chunk of one prompt, on one pass in
           flight the replies and one prompt's chunk; a prompt in flight
           continues only in a pass of its own; the entry that ends a
           request's history wants logits, the others do not; the pass
           takes its slot's logits rows (take_rows), begin_pass puts its
           sequences in flight, and its first stage is recorded, on the
           host at the end of the round; no pass forms behind one waiting
           for the first stage's thread or recorded there
           (first_stage_held), but a replies' pass forms beside a chunk
           that thread records in layer groups and goes in as its urgent
           post (first_stage_paced), and so does a short prompt's pass
           beside a held one (joins)
  host:    the stages on the host the round advanced, last stage first,
           then the new passes' first stages
  repeat while a pass is in flight or any request is active or paused;
  otherwise block on the queue
```

The decode share is the decoding requests, those in flight included, over the passes, rounded up, once the passes fill the stages; with fewer passes than stages every ready decoder goes.
So however the requests arrived, the passes in flight carry about as many decode rows each: four users on a two-stage split make two passes of two, where taking every ready decoder would leave them in whatever passes their prompts landed in.
A decoder the share holds back waits only while every slot is taken, and once the passes fill the stages a pass retires about every round, so it takes the next pass, ahead of the decoders that left flight after it.

A failed pass is abandoned in the model (`abort_pass`, which drains every device and returns each of its histories to where the pass found it), and its requests end with the error and give their blocks back; a long prompt's other slices in flight, before and after the failed one, are abandoned with it, and the other passes go on, since their rows sit in their own storages, handoff buffers and logits rows.
A request whose admission fails ends with the error alone; an image the model refuses costs nothing else, and any other failure there drops every kept history as well, since one may be left half moved, so the next turns read their prompts again.
Any other throw of a round ends every active request with the error, after every pass in flight is abandoned; outside the forming of a pass, or where a job gives its checkpoint slot to a prompt's state in it, it also drops every kept history.
A logic error there, a throw while the stages' reports are taken, a second failing round in a row or a failure of that clean-up ends the server: every request ends with the error, open connections get 503 and `/v1/health` the status `failed` with the reason, nothing more is written to the disk cache, whose earlier entries `--disk-cache-keep` leaves for the next server, and the process ends with status 1, so a supervisor restarts it.
A pass that fails as it is formed ends requests the round's plan still names, so the round is planned again before its next pass (`form_round`).
A round the scheduler's own rules cannot go on with, a pass that came out empty with nothing in flight or a pass that found no logits rows, abandons every pass in flight and ends every active request with the error, rather than leave the loop to spin; the oldest request sits a pass out only while a capped request holds room, so with nothing in flight some active request always has rows to add.
Stopping abandons every pass in flight first and then ends everything, so every pool is left with nothing taken or promised.
With one pass in flight a round that records a stage before the last one only relays, and the pass's logits are read the round after its last stage, which is the order `Model::forward` runs a pass in.
A pass that wants no logits, a prompt's before its last, retires once its last stage is recorded, and its retire waits until the pass before it has left that stage's device.
So a prompt alone keeps the pass that runs and one whole pass behind it on the device, never all of its passes, and an arrival rides the pass formed next, at most two passes after it came; the device is never left without work, since the wait ends with a whole pass queued.
With several passes in flight the same wait holds while no request replies, so a prompt alone on a layer split has at most its slots in flight and one retired pass on the last device; while some request replies, the pacing and the service rule bound the chunks and nothing waits there, since the wait would hold up the replies' passes.

Prefill of a long prompt is chunked at `ubatch`, so a 16k prompt does not
stall the decoding requests for a whole pass: they advance one token a
pass while the prompt goes through in slices. That is the reason the
prompt slice comes after the decode entries and is bounded by what is left
of `ubatch`.
What `--ubatch` trades when serving, by placement, is measured in `docs/CLI.md` (Physical batch): a decoder's token waits for the pass its row rides, so fewer prompt rows a pass shorten the longest gap and cost output; the scheduler has no rule of its own for it, a cap on the prompt rows of a pass that carries decoders having measured as a trade on tensor groups and a loss on a layer split.

Layer split phase 3's step 0 (`docs/STATUS-2026-09.md`) timed the host time between a pass's logits and the next pass on Qwen3-8B-Q8_0 on one MI50: 0.26 to 0.71 ms a row greedy and at the defaults at 1 to 32 sequences, nearly all of it sampling and about half of a greedy row the copy out of the mapped logits, which is 7 to 14 percent of a greedy pass at 8 to 32 sequences; the 25 microseconds an earlier timing build recorded did not hold.
For the same requests a second pass in flight would not hide that time, because the next pass's tokens come from this one, so one device keeps one pass in flight but beside a held prompt; on a split the passes in flight carry different requests, and one is sampled while the stages run the others.
Layer split phase 3's step 4 takes the copy out and shares the rest: each row is read in place from the pass's mapped logits, copied only for a request that asks for log-probabilities, and a pass's rows are drawn on the sampling threads beside the scheduler thread (Sampling, below).
The host also spends the recording of each pass, 0.7 milliseconds at one sequence and 1.7 at eight on Qwen3-0.6B-Q8_0 and 2.6 to 5.2 at one to 32 on the 8B, which no second pass of the same requests hides; only a recorded pass replayed with new inputs would, and that is a backend change noted in STATUS, not a scheduler one.

`serve --timing` times the rounds for `/v1/health` over devices made to time their work, each dispatch between two timestamps (Protocol below): the round's period and the thread's time in it, recording, relaying (the uploads that carry a residual into its next stage), sampling, forming passes, the drafters' chains as completed work (`drafting_ms`) and the verifies' retracts (`settling_ms`), apart from where it was held, on the source's ticket in `receive`, on staging, on a free command slot and on the logits; each stage's idle share; and the device-bound rate, the rows the passes carried over the busiest stage's device time.
A stage's device time is its kernels' timestamps on Vulkan and its submissions' busy time (`Backend::device_ms`) on ROCm and CUDA, read every 32 rounds on the stage's thread after its queue drains.
A stage on a device is timed by its timestamps, read every 32 rounds, which waits for the device's queue, and a stage on the host by the thread's own time in it.
The timestamps and those readings slow serving, so throughput is read from a server without `--timing`, and the timed figures from one with it on the same load.

### The price table

Every pass's every stage is timed as its devices ran it, at no cost to the round (`ServiceRecord` in `server/service_record.hpp`).
The stage that records it posts the submission that ends it (`Model::stage_sent`) with when its recording began, and a thread of the record's own asks that submission whether it has retired, every millisecond while one waits and not at all otherwise (`Backend::done`).
A stage's time is the time its device was held by the stage's own submissions (`Backend::busy_ms` from the device's last ticket before the stage, `Backend::last_ticket`, so a draft chain or an upload between stages is not counted, and over a stage recorded in groups the groups' own, so a replies' pass recorded between two of them is not counted either), or if longer its recording past its start, the latest of its recording's start, the end of the stage's previous pass and the end of the pass's previous stage: the time a pass behind it waits for it.
Where the device keeps no times, or no longer keeps one of the stage's groups', it is the poll's end from that start; idle device time inside the stage, a host-bound tail, is left out, which pricing does not need, since a ticket can read as retired well after its work ended (on Qwen3.8-Flash-Next 2x2, stage 0's only after the last stage, docs/STATUS.md, Draft price outliers); a pass's stage is measured only after its stage before, whose end it starts from.
A replies' pass that retires inside a chunk's stage moves that start past the groups before it, so the device time is taken whole and not from the start: measured from the start it priced a 512-row chunk on Qwen3.8-Flash-Next 2x2 at 50 to 65 ms against its 270 ms alone, and a 16-row chunk on layer-4 at 8 to 13 ms against 20 (2026-11-11).
On a stage on the host, which computes as it records, that is its recording.
A stage without a device time that let such a pass in is reported from its recording's start to the poll's end, that pass in it, and priced by nothing: neither what is left after that pass nor the whole is its own time, and no prediction is held against it.
Prompt slicing on a pipelined split uses the model's one `SlicePeriods` record (`Model::slice_cut`, `Model::slice_lines`, `Model::observe_slice`, `Model::calibrate_slices`, `docs/src/model-slicing.md`) for `Model::prefill` and `server::Scheduler` alike: each stage is priced by its devices' busy time a slice (`Backend::busy_ms`), from its first operation after its waits on other devices to its last, so a stage's line holds its own cost and the cut follows the stages' differences; `ServiceRecord` feeds every completed pure-prompt prefill's per-stage busy times into that record.
The time is split into the host's recording of the stage, of it the waits for a lookup table's rows (`WeightRows::finish`) and in a tensor group's sums, which the model keeps for the pass's last stage recorded (`Model::stage_host_waits`), and the devices' time after the recording ended.
A stage is priced at its time less those waits, never below its devices' own time, since a read from a file or a slow peer stretches them by far more than the width does (`ServiceRecord::measure`); the time reported and the predictions' error keep them.
Without a device time only as much of them comes off as must lie inside the stage's time, what they exceed the recording's time before its start by, so a wait beside the pass before never makes the price too short.
On a split that is not pipelined a stage is measured and priced to its devices' end (`ServiceRecord::to_end`): there a stage's device works after its host did and the pass waits for both, so neither the recording nor the device time alone is the stage's time.

Each stage keeps a table of measured prices (`PriceTable` in `server/policy.hpp`), keyed by what a pass holds (`PassWork`): rows of extent 1 (decode entries, verifies and a resume's recomputed tokens) by their count and the depth band of the deepest, and prompt slices by their row class (`Model::row_class` of the prompt's extent, which picks the tiles and their split), depth band and rows in steps of 16.
A depth band is a doubling of the history from 4096 tokens (`depth_band`): band 0 below 4096, band 6 from 128k to 256k.
A decode cell also keeps its band's count of decode passes at its last measure, and is fresh while it was measured within `kPriceHorizon` of the band's newest measure, the passes `spec::kForget` weighs a pass over (1 / (1 - kForget), 100 passes); an aged cell's mean starts again at the lesser of its next two measures, so prices of an old stall or of another load do not outlive it; a decode measure past `spec::kOutlier` (twice) its cell's mean moves the mean as twice the mean would, its last measure keeping the stall.
A pass of decode rows alone prices its decode cell and a pass of one slice its slice's cell, each cell keeping a forgetting mean and its last measure, a decode cell's mean starting at the lesser of its second and third measures, since its first pays its width's one-time costs such as kernel builds made on first use, and one stalled measure taken alone would price its width out, which is then not measured again until it ages, and a slice cell's mean being the least of its first `kSliceTries` (3) measures until it has more, which the prediction and the waits read as the layout does: on Qwen3.8-Flash-Next over four MI50s one stalled verify kept drafting off for about 100 passes at a time (docs/STATUS-2026-12.md, Flash-Next serve price lockout). So `/v1/health` shows a decode cell measured once or twice with its last measure and a mean (`ms`) of 0 until its third measure, which is no free pass; beside decode rows a slice takes what remains of the pass once their price is taken off, in a cell of its own (`PriceTable::rides`), and other passes of several parts price nothing and only measure the prediction.
The depth rule reads a pass of each width from these cells (`PriceTable::decode_curve`, `ServiceRecord::decode_curve`): each stage's fresh cells, an aged or unmeasured width between two fresh ones on the line through them, one past the widest fresh cell on the slope of the two widest, the band's own cost of a row, and no width above the cheapest fresh wider cell, which does no less work; within a band a wide cell measured shallow can be cheaper than a narrow one measured deep for real, band 6 spanning 128k to 256k tokens, which the ageing bounds to a horizon of passes.
The slope past the widest fresh cell is the two widest's where it rises and otherwise the narrowest to widest fresh cell's, and a band whose slope does not rise, or that has fewer than two fresh cells, leaves the widths past its widest to the line (`spec::PassTimes`), so inverted cells never price wider drafts flat.
The stages combine into the pass's price as the larger of the slowest stage and the stages' sum over the replies' passes in rotation (`ServiceRecord::combine`, from the plan's share of the decoders): a pass alone waits for each stage in turn and passes filling the stages retire at the slowest, with no step between them; the layout below prices each stage by itself.
A slice that rides the replies' pass is far cheaper than the same rows read alone, since the pass's fixed cost is the replies', so the two are never mixed: the quick rule and the chunk that rides on one pass in flight read the rides, and the slices alone while none rode, and a split's layout, whose chunks go in passes of their own, reads the slices alone and never a ride.
A size that did not ride yet, where one other size did, is priced by that ride and the difference of the two sizes on the cost line of the slices alone (`PriceTable::ride_by`), so a chunk past the step gap is not read beside a reply only to learn its price; without such a line it is tried.
On several passes in flight only the quick rule lets a prompt ride, and a ride it refuses is not measured, so a price that refuses a prompt that fits a pass is read once more without the rides of its class and band that are older than `kPriceHorizon` of the replies' passes (`quick_price`, `PriceTable::take_aged_rides`).
Only where the prompt then rides are those dropped: one too dear either way, whose slices read alone pass the cap, leaves them to the shorter prompts that ride by them.
The prompt is then priced as before its class rode, so a slow spell or a slow first ride keeps short prompts from riding for that many passes and not for the server's life, and a ride that truly passes the cap is tried at most once in them.
A pass is predicted as its parts' prices added, each measured as a pass of its own, so a pass of several parts is predicted high by their fixed costs; rows not measured take the nearest measured rows of their class and band, a slice the next above it or the largest below scaled by its rows.
Decode rows in a band not yet measured take the nearest band below, so a reply crossing into a deeper band, as one does every doubling of its history, is still priced and no whole-ubatch chunk passes beside it.

The service rule sizes its chunks by the table's prices (The service rule, below), and `/v1/health` shows them under `service` beside each stage's measures (docs/CLI.md, `/v1/health` and `/v1/live`).
The record also counts the rows passes carried by kind and the prompt rows by depth band, and each request's wait for admission, its time from reading to its first token and the gaps between its tokens, a step's gap spread over the tokens it published; the health gives their percentiles over the last 1024 of each, and each live request its own.

### The service rule

One rule forms the passes on every placement (`Scheduler::form_round` over `Scheduler::plan`), replacing the pacing modes, the pieces, the passes apart and the short prompts it grew from (docs/STATUS.md, the serving rework).
While only replies wait, or only prompts, passes are formed as the round above says, the decode share over the passes in flight and the prompts' slices in the share rule's order up to the ubatch.
On a pipelined split a lone uncapped prompt with only its own slices in flight follows `Model::slice_cut` (the exact cut `Model::prefill` takes); otherwise each slice is cut by `next_slice` (`docs/src/model-slicing.md`) over `Model::slice_lines`, or, on a split that is not pipelined, over each stage's line of the prompt's row class (`ServiceRecord::chunk_line`): the first slice of the fastest cut `prompt_cut` finds for what the prompt lacks after the passes in flight, an equal cut or one whose slices grow or shrink by a fixed ratio, chosen again each round, its own by its price lines and the others at their formation prices, whose next slice adds at most `kMaxStepGapMs` to when the last stage is through them while someone would wait behind it, so a request arriving waits at most that past what is already in flight.
Who waits is one predicate (`slice_capped`): an arrival that would be admitted at once (a sequence free and nothing queued or paused), or another admitted prompt that has not read a slice yet and has fewer rows left than the slice it would wait behind, min(left, ubatch), least remaining first.
On a split that is not pipelined, as with experts on the CPU beside several cards, every slice pays the host stage's fixed cost again, so a prompt alone in its pass with no other prompt waiting has twice the gap (`kArrivalGapMs`, 1000 ms); background work and a slice beside another prompt's rows keep `kMaxStepGapMs`.
A reply is not among them: while a reply and a prompt both wait the slice is the service rule's chunk below (`service_layout`), which owns the reply's bound.
With every sequence held by prompts and the rest queued, and every newcomer at least as long as the slice, nobody waits, and the queued prompts' bound is the share rule's `kPromptWaitMs`: the slice is the prompt's own cut alone, and a ubatch beside other ready prompts, admitted prompts with rows left, whose slices fill the stages the prompt's own drain would leave idle, so a smaller cut would only pay a pass's fixed cost more often.
Each slice is cut again, so once the others' rows are read the prompt's own cut returns for what it has left.
While a prompt also waits, on a split the replies go in the passes of the round's layout (`pipeline_layout`, below), and until the replies' pass is priced in as few passes as the decode kernels' columns hold them, never every slot (`packed_passes`), each reply in one of them (`packed_share`), and each other free slot takes a chunk pass of one prompt, which continues in its own pass once its chunk before has run the first stage, up to one chunk pass a stage (`passes_in_flight`); a slot no prompt can use goes to the replies.
Once the last chunk is formed and no prompt waits, the replies keep one place in flight beside the clients' chunks until those have left the last stage, so a replies' pass need not wait for the chunk ahead to free a slot; each takes an even share of the replies again (`decode_share`).
A prompt read with no reply running gets no such place: it keeps a pass a stage.
On Qwen3.8-27B Q8_0 over four MI50s, two stages of tensor width 2, one reply's longest wait there beside a 2048-token question fell from 0.126 to 0.058 s, and the question's first word came 0.04 s (0.9%) later (docs/STATUS.md, issue 3339).
A job's passes count for no place, and a held pass has its own.
On one pass in flight, one device or one tensor group, the chunk rides the replies' pass as a second class.
Prompt work is the clients' prompts, and with none waiting the read-again jobs', which so take only what no prompt wants.
A request at an image without rows spends its prompt turn on a piece of that image's encode (docs/VISION.md, section 10), and beside replies a replies' pass meets as many pieces as the chunk budget holds at a piece's measured time, one at least (`encode_pieces`); a piece's time is what a replies' pass that waited behind pieces took beyond its predicted time, or the scheduler's own time running them where the first stage records on its thread, whichever is longer, shared among them.

While prompt work waits, the rule aims to keep every reply at `kReplyTokensPerSecond`, 8 tokens a second, a product objective and not a guaranteed rate: about twice a reader's silent reading speed, the same on any model and placement, where only the stages' measured prices differ and the stage count is a parameter.
The objective's gap between a reply's steps (`step_gap`) is the largest that holds it: 1000 ms over 8 times the fewest tokens a step among the replies, each reply's tokens a step the mean of its last 8 steps (`StepTokens`), a verify's kept drafts and its pick, and 1 until it has 8, so one lucky verify does not widen the gap.
The gap is at most `kMaxStepGapMs`, 500 ms, however many tokens a step brings, so a reply whose drafts keep many tokens a step is still delivered without long pauses; it is a reader's property too, not the hardware's.
The replies also keep a share of the time, `kReplyShare`, a half: a reply's step beside a question may last the objective's gap or twice the replies' own shortest lap, whichever is longer (`share_gap`, `service_layout`), so a question is read however long the replies' passes take, on one device and on a split alike, in every round where a slice keeps that gap and else as often as keeps it on average.
The lap is the replies' without a chunk (`replies_lap`): a pass's way through the stages, or the slowest stage's work for all their passes where that is longer, from the measured prices.
Where twice the lap is longer than the objective's gap, as for a lap above 62.5 ms at one token a step, the two rules meet: the layout that keeps the objective stands while it costs the waiting prompts less than `kFirstWordMs`, 1000 ms, over all their rows, since a reply's speed outranks a wait below a second, and else the share's does.
The share once chosen holds for the question (`ShareHold`): prices move from round to round, and a choice made anew each time would turn back and forth, so the objective's layout may give way to the share's once and not come back.
Another prompt that joins, one that is read to its end or cancelled, and a reply that starts or ends open the choice again, for all the prompts waiting then.
The sum counts a prompt's rows already read, so a long question near its end and a short one that joins it may read under the share though little is left.
The price of the half is the first token where prompt rows are slow: calculated from the rule, 2048 rows at 33 ms a row beside one reply at 100 ms a pass on one device take 138 s to the first token with the reply at 5.1 tokens a second, against 80 s and 1.6 before this rule, and 68 s alone.
Before this rule (2026-12-22) replies on a split whose lap was longer than the objective's gap left a question unread but for one small chunk each 10 s, and minutes could pass before its first token.
Under the share's gap the replies' passes are priced by that lap and a chunk is met once a chunk pass.
Under either gap a packing whose replies' passes keep a stage busy by themselves is out (`leaves_turns`), since the replies go first at every stage and a chunk would never have a turn: on two equal stages two replies go in one pass beside a prompt.
A slot no prompt can use goes to the replies past the packing, but not while a chunk is in flight that their passes would then keep from its turn at a stage: the same rule, by the measured prices of the replies' pass, and before a stage has one the stages count as equal.
The last chunk of the last prompt keeps its turns the same way after the round has no prompt left to read.
A prompt read whole lets the replies' passes in between its waves at the stage that records it, so there it holds back none of the planned ones, and only while its pass waits for a stage do the replies, planned passes included, leave it that turn.
On one pass in flight the chunk rides the replies' pass and no stage works beside another, so both are priced by their stages' times added (`Scheduler::pass_price`) and the chunk takes what the replies' pass leaves of the whole gap: with experts on the CPU beside several cards one stage takes nearly all of a pass, and the stages times that stage would count the gap several times over.
On one pass in flight a chunk may last to the step gap's cap, less the replies' pass, or as long as that pass where it is longer than half the cap, and after each pass it rides the replies go alone until they have had half of the cycle (`ReplyDebt`, `Layout::owes`); where the objective's layout stands instead, the chunk takes what the replies' pass leaves of the objective's gap and nothing is owed.
The debt is time: a chunk owes by the price of the rows it read, so a short prompt is followed by a pass or two and the next one waiting is read soon, and every replies' pass pays its own price, so a verify of 125 ms pays for the plain passes it is as long as.
With the objective's gap alone a chunk filled almost all of it, so three replies beside a 2048-token prompt on Qwen3.8-Flash-Next Q8_0 over a tensor group of two MI50s decoded at 51 tokens a second together where the share gives 138; the prompt's first token comes about 0.4 s later, 1.80 s against 1.37 s (docs/STATUS.md, serve-reply-share).
On a split a layout whose smallest slice still stretches a step past the gap owes the replies time too: a lap of theirs leaves the gap less the lap for chunks, so each ms of a chunk is followed by lap / (gap - lap) ms of the replies' passes alone, at the share's gap as long as the chunk and never longer (`Layout::owes`).
The replies' passes formed after the chunk pay that by their part of the lap, and the next chunk forms once it is paid, beside the last of them, so no stage waits for it.
A quick prompt rides them too, but while its price is not known only where its learning step and the replies' pass fit within the step gap's cap at the most that step can cost, the largest slice measured below scaled to its rows (`QuickPrice::most`); one not known to fit rides none of them, and beside other prompts it takes a chunk's turn as well, since each of their chunks owes the replies anew and could keep it out.
A chunk's turn reads the layout's slice, which teaches the quick rule no price, so beside other prompts one with rows in flight whose next rows fit such a ride, or have no price yet, waits for its own to land rather than taking another turn, unless that turn's slice finishes it (`QuickPrice::lands`): the slice then goes in a pass of its own once the rows in flight have left the first stage, behind a replies' pass that carried them too.
That holds for any prompt whose rest fits one pass, a long prompt's last rows as much as a newcomer's, while the rows before them are in flight.
Another prompt goes ahead where it has waited the wait bound, where the turn comes in the round that formed the pass in flight or once the rows have landed and the short prompt waits for its ride, where a request could not grow, or where the short prompt's pass in flight keeps a message boundary or a proof's position and must land first.
With no other prompt waiting one that a ride carries waits for it, as beside others.
A stage on the processor runs a chunk whole, with no replies' pass between its layer groups (`stage_threaded`), so the plan prices a reply's wait there as the chunk's whole stage and gives a chunk that fits one wait of it (0 in `pipeline_layout`'s layers).
Chunks formed before the first of their class is measured have no price and owe nothing.
A pass formed under the share's gap where that is longer than the objective's counts as unmet in the health.
The plan prices the whole lap a reply takes (`pipeline_layout`, `Scheduler::layout`), on one pass in flight with the chunk riding as above.
The chunk is priced by the rows of the prompt it goes to (`next_prompt`), whose class may be measured where the first in line's is not.
On a split each stage records a replies' pass waiting for it before a chunk pass waiting (`round_steps`), chunk passes in formation order among themselves, and a replies' pass posted to a stage recording a chunk goes in between two of the chunk's layer groups, or between two feed-forward steps of a layer where the chunk is a held pass run in steps (`Recorder::urgent`, `Model::record_pass_stage`): while some request replies a chunk's stage is recorded a layer group at a time with at least `kQueuedGroups` groups queued ahead on its devices (`Model::pace_pass_stage`), and more where a group is shorter than the host's own recording of a replies' stage there, so the devices keep work while the host records that reply between two groups (`infer::queued_groups`: the recording over a group's measured device time, plus one), but never more device time than the reply's wait at the stage that the round's layout priced (`Layout::wait_ms`, `infer::stage_wait_ms`); the recording is the median of the stage's last eight, each without its waits for the residual, lookup rows and tensor-group sums (`Model::reply_host_ms`), so one recording held by a wait moves no queue; on a single device and a tensor group alike a reply waits at a stage at most those groups, about its own recording and one group, and never the chunk's whole stage; the replies' pass runs in a scratch set of its own (`ExecContext::replies`, `Pass::scratch`), so it shares no arena row or lookup slot with the chunk it goes between.
Prompt work forms its pass before the replies form their next once more than a lap of theirs went since its last (`prompt_due`), so on one device, where the replies' next pass would take the stage each time it is free, a prompt does not wait until they end.
Replies that a chunk left owed time under the reply share (`ReplyDebt`) form theirs first even then; each of their passes pays that time down, so the prompt's turn comes.
Beside a prompt read whole the replies keep the passes and the share of that round (`Scheduler::held_layout`) until its last slice has left the last stage, not only while it has rows left for the first.
At the first stage the same holds from formation: no pass forms while another waits for the first stage's thread or is recorded there, but a replies' pass carrying no prompt forms while every pass at the first stage is a chunk recorded in groups with no urgent post yet (`first_stage_paced`), so a reply waits there for a group and not for the chunk's whole first stage.
A held pass, a long prompt's under a partial expert cache (docs/MOE-OFFLOAD.md), stays at a stage for as long as its layers' experts take to come from host memory or disk, so a short prompt may join it: it forms passes of the replies' scratch set (`Placement::join_rows`), with the ready replies' rows in them, and each stage takes one between two groups or steps of the held pass, as it takes a replies' pass (`Scheduler::joins`, `Recorder::takes_urgent`).
Whether it joins, waits for the first stage and takes a pass of its own, which reads each layer's experts once, or has the held pass end is one choice (below, Prompts behind a held pass).
A slice of a long prompt forms only once the held pass before it has left the first stage's device, so a reply or a short prompt never waits there behind a slice that cannot start (`Model::first_stage_kept`).
Beside replies a slice of any length, a prompt's tail too, is the one it is alone and never a chunk (`Scheduler::holds_beside`), as its layers' experts cost the time and not its rows; a short one is whole in a pass that holds no replies, or joins a held one.
Other prompts that wait then share that pass up to its rows, least remaining first, as without replies, so prompts sent in one moment load each expert once where they fit in one pass; those left for the next slice load it again.
The replies' passes go between its steps and, within a step, between two waves of experts or two rounds of them (`Model::Between`): while a reply runs or a short prompt waits, the stage's thread keeps the waves of its last two submissions queued ahead of the device, so a reply waits there for those and not for the step, and the device has work while the thread waits.
  A prompt that nobody is beside is recorded without such a wait, as without the server.
While replies' passes wait without a break, a held prompt's steps run until they have had what the replies' share leaves of the device by its own busy times, between two layers as between two waves (`Model::share_met`), so many replies cannot stop a prompt; an ordinary chunk's stage takes a waiting replies' pass between any two groups.
  That share gives the replies `kReplyShare` of their own rate (`rate_share`): their pass is slower beside a held one, whose rows and experts take slots of the cache, so they get `kReplyShare` of the device times their pass's price there over its price alone.
  Both prices are the record's own measures at the replies' number and depth, and while one is missing, as when the prompt came first, the replies get `kReplyShare` of the device, as do replies whose passes verify drafts, whose rows change from pass to pass; the prompt keeps at least `kPromptShare`, a quarter, however many the replies are or slow their passes.
  The price table keeps the passes let in beside a held one in bands of their own (`kBesideBands`), so they do not move the price of the replies alone.
  Requests sent together reach an idle server moments apart, so its first pass waits for those its connections had read before the first was submitted (`Scheduler::Coming`), at most as long again as the oldest of them has been underway, and loads each expert once for all of them.
  A prompt that comes in the round that leaves the server idle is admitted by the next one, after the same wait, unless a paused request waits, which that round resumes.
  It waits for no request with an image, whose pass holds no rows, nor where its own prompt has one or no sequence is free.
  A held pass whose prompts were all sent before each reply's own last prompt pass formed (`Request::read_at_`), each of at most `kTogetherPrompts` (2) times that reply's rows, is read as if with it: the replies let in keep the objective's gap (`gap_share`) and not the share.
  A prompt sent after that keeps the replies at their share, however shortly after it came.
  So does an idle job's pass, whenever the job was sent, since nobody waits for it.
- **A job's pass ends for a request that waits.** Before a round forms passes, a held pass of read-ahead jobs alone is asked to end, whatever stage it is at, where a request has rows to read or waits for a seat or room.
  Its recording ends before its next layer, or at once between two stages, the pass is undone, the request is read, and the job starts again once nothing waits.
  It goes on where another request's pass is in flight, since the undo drains every device, and where the undo would lose rows read before it (`Model::undoes_whole`); a job whose slices follow each other in flight gives a seat or room back in any case.
  `job_stops` and `job_stop_rows` count these passes and their rows, which are read again.
- **Prompts behind a held pass wait, join it or have it end.** On a model whose experts are pulled, a pass costs a fixed time F for its pulls whatever its rows, so prompts read one pass after another each wait for an F they could have shared, and a short one that joins costs the others an F of its own.
  Each round `server::enter` takes, for all the prompts that wait behind the held pass formed last (`Scheduler::enters`), the choice that costs all requests the least time in sum, on a tie to wait, then to join, then to stop.
  With m prompts that wait for the pass, those that end in it and those it reads a slice of, R their rows, W the time it still takes alone by the layers it has not recorded, k prompts that wait, r their rows, c the cost a row, P = F + c x r the pass of their own, and J the time of the passes that join, the first tokens cost:
  - to wait, m x s0 x W + k x (s0 x W + s x P);
  - to join, m x (s0 x W + J), without the J while replies run, since those lose it, and for each prompt that joins the lesser of J over the share of the device such passes get and s0 x W + s x J; the others cost what waiting costs them, and J later where no reply runs;
  - to stop, (m + k) x s0 x (F + c x (R + r)).

  s0 and s1 are how much longer a pass takes beside the replies running now, and beside those and the m's own: 1 / (1 - share), the share the replies' passes take of a held one (`beside_share`), and 1 where none reply.
  How long a reply will be is not known, so the sums of two ends are added: replies that end at once, where s is s0 and nothing else is lost, and replies that outlast the prompts, where s is s1 and each reply loses the device's time in their passes.
  There n replies running and t of the m that end in the pass and reply add (n + t) x P to waiting and n x J to joining, besides (n + t) times the pass of those that still wait, and n x (d / s0 + c x r) to stopping, d being the time the pass has run plus the most any of its prompts lost to stops before.
  A joined pass pulls its experts anew, so its J is F and the rows of a full one by the share of a layer's experts its own rows pick; prompts that join share their passes, and are taken fewest rows first while each lowers the sum.
  Only a prompt of at most `kJoinPasses` (2) such passes joins, and only where the held pass has more rows to go than that takes at its share.
  A pass ends, before its next layer, only where a prompt ends in it, as the one pass in flight, at its first stage, while one pass holds the rows of all and d is under `kStopLoss` (1) times F: d stays with the prompt, so stops hold one back for at most F and a layer, and stops alone never make its first token later than that after the time all of them take when sent at once.
  Prompts that join come on top: each pass that joins holds the prompts of the pass back by its J, and prompts that come one after another can each add one.
  Calculated with F at 800 ms and 0.7 ms a row, four prompts of 100 rows that join a pass of 8000 rows one by one give its first token after 10974 ms, where all sent at once take 6680 ms, 7480 with F.
  Every stop puts at least one more prompt into the pass, so n prompts end it n - 1 times at most.
  A later look only finds less to gain, as W falls and d grows, so a prompt found waiting is not joined or read by a stop unless others come.
  F and c are the line through this server's own measured passes of prompt rows alone (`PriceTable::prompts_line`), a stage each; before one size measured is twice another the sums count rows, F as 0 and c as 1, and no pass ends.
  Nor does one end, or is one joined, while a request reads rows again that an expert which never came had spoilt, since those passes hold that request alone.
  The next pass takes one ubatch beside replies that need every expert slot, and none ends for a prompt whose image is yet to be encoded, which that pass could not read.
  No pass is held for a tensor group, a pass with an image or a model whole on the cards, where nothing is asked.
  The server's log gives each new choice with its three sums.
  `prompt_stops` and `prompt_stop_rows` count the passes ended and their rows, and the server's log names each.
  Beside running replies the prompt's pass is also no longer than the expert slots the replies do not need can hold (`Model::pass_rows`), and one ubatch where they need every slot.
  The service rule therefore lays no chunks out there (`Scheduler::held_layout`): its round has the prompt's slice whole and the replies in the passes whose lap is shortest by the measured prices, a pass taking `kReplyShare` of the stage the prompt is in (`held_passes`), the fewest passes among laps within a tenth of the shortest (`kEqualLaps`), as prices move by that much from pass to pass, and a reply that is ready waits for their pass in flight rather than form one more, for at most that pass's lap and once, as the passes merge; its gap is the longer of the objective's and the reply share's, and a prompt's rows carry no price in it.
The held pass is recorded in groups at every stage whoever replies, its first stage has a thread, and it takes none of its joiners' places in flight; a pass with prompt rows goes only between a held pass's groups and never between an ordinary chunk's, whose stage is short.
A tensor group holds no pass that can be joined; one device alone does, with a second pass in flight (`Model::lets_in`).
A chunk pass's stage time is mostly fixed (on Qwen3.8-Flash-Next 2x2 about 33 ms and 0.44 ms a row), so prompt rows a second while replies wait grow with the rows a chunk carries, and the reply's step bounds them: its replies' passes at every stage and, at each, the queued groups of the chunk recording there.
For each count of replies' passes R up to the slots less one, the decoders an even share of them and C = min(stages, slots - R) chunk passes beside, a chunk's stage is bounded by what the gap leaves a reply's wait at each stage past the R replies' passes, W = (gap - R * own) / S (`infer::stage_wait_ms`), less the host's recording of a replies' stage there, L_s * (W - h_s) / k, so the queue that covers that recording and one group more fits W; the reply's step is R times the replies' pass and at each stage the groups `infer::queued_groups` keeps queued, the same rule and the same W the paced stage keeps them by, and the lap S / C of the chunk's stage stretched by the reply steps that cut in; a replies' pass whose stages add up past the gap is out, and so is a chunk that no priced slice fits, a slice not yet priced fitting so it is measured; a chunk riding the replies' pass takes the smallest slice wherever that pass leaves a budget, and the pass counts as met, though a slice priced past the budget still stretches the gap.
Every slice within that bound by the table's prices (`PriceTable::layout_ms`, a slice's own cell or its class's cost line) is a candidate, the largest first and each next a step of `kPieceStep` smaller, and the layout scoring the most chunk rows a millisecond of the lap for each millisecond of the reply's step is the round's, the shorter lap among equals, each width priced by its decode cell or the nearest measured width, so a wider pass is tried at a narrower width's price and measured once; a slice not yet priced, up to twice the largest within, is tried instead so its first pass measures it, and where no slice is within the smallest is the candidate at its price.
A slice in that reach whose own cell is past the bound is read again until it has `kSliceTries` (3) measures, the largest first, and the least of the three is its price then: a size's first pass may pay for experts pulled cold, and one slow pass would refuse the size for good.
The score is what the prompts get times what a reply gets, so a wider slice is taken only while it buys the prompts more than it costs the replies in proportion: a chunk's fixed stage cost is what a wider slice amortizes, and a slice without one is the smallest; the chunks formed under the layout are its slice (`Plan::rows`), and its budget, that slice's stage time, is what an image's pieces beside replies take (`encode_pieces`).
The candidates and the chunk once came from a search of the table by last measures at the chosen slice's mean price, and the round trip did not come back: a slice measured once below its cost won the score and its price as a target gave the smallest slice, which then measured every chunk, so one server read 16-row chunks for its whole life and the next, whose first measures fell otherwise, 64-row ones (2026-11-11).
The bound alone starved layer-4 (2026-11-10): the group cap L_s * d_s / k the rule had before was about the fixed cost of a chunk's stage on Qwen3.8-Flash-Next over four MI50s, so every chunk was the smallest slice, and without it the gap's bound read 150 ms chunks and every reply stepped at the gap, 94 ms against main's 71 on ROCm.
Where no slice fits the gap the smallest is read at its price and the pass counts as unmet.
A reply that could not grow sits the pass out (a stall) and is not among the replies, so a prompt beside it reads as though no reply waited.
Where no slice fits the gap, the shortest prompt whose remaining rows fit one pass and whose whole remaining cost and the replies' pass fit within the step gap's cap by the measured prices is quick (`quick_prompt`): it runs whole in a pass shared with the replies, every other replies' pass at most, so a newcomer's short prompt never waits for the bound and every second replies' pass stays the replies' alone; while its price is not yet known it rides as the 16-row learning step, and prices come from `PriceTable::slice_ms`, a line through the measured slices rather than a scaling that inflates a slice's fixed cost.
It does not ride to learn a price where the largest slice measured below its rows already takes the replies' pass past the cap (`QuickPrice::rides`), since more rows do not cost less.
One reading a round prices every prompt of the same row class, depth band and rows left (`quick_prices`), so of two equal prompts the newer is never quick where the older is not.
Until the replies' pass has a measured price, a chunk is one small step (`kPieceStep` rows), and on one pass in flight the replies' pass goes alone first, so it is measured before a chunk rides it; a class's first slice in a new band starts small (The price table, above).
`/v1/health` shows the objective, the step gap's maximum, the last gap chosen and the passes formed with it met, unmet and capped by that maximum under `service.objective`.
`service.reply_share` shows the replies' share of the device at the stages of held passes beside them: the last, and since the start the stages posted, those whose share came from prices, and of these the ones where the prompt's quarter bound it.

The disk's work takes only what nothing waits on (`Scheduler::write_turn`): a turn-end write beyond the host tier goes whole while nothing runs or waits, a piece's time at a time beside prompts alone, and beside replies only for a donor a request waits for; a donor whose write starved so is lost when it goes, as the health's moves count.

### Prompt shares

A share rule divides prompt time among the ready prompts by what each has left at the table's prices, how long it has waited without rows and the time it has had (`ReadyPrompt`).
The server's rule, `next_prompt`, reads the least priced work left first, and any prompt without rows for `kPromptWaitMs` (10 s) first of all, the earliest admitted of equals, which one reading of each price a round makes equal (`remaining_work`), the rule the replays below chose (docs/STATUS.md, the serving rework).
A prompt whose row class and depth band have no price yet counts its rows at the dearest price of those waiting, so a short newcomer does not go behind a long prompt for want of a price (`remaining_work`).
The other rules are candidates of the replay alone, kept in `tests/server_passes.cpp` (`Share`), whose least remaining without aging runs the server's `next_prompt`.
An ordering rule takes the first by its order: today's order (a prompt of at most a quarter of a ubatch left first, else the oldest), the oldest first, the least priced work left first with any prompt idle for a bound first and waiting weighed against work, or the least time had first.
A dividing rule gives each prompt a part of the time (the oldest a fixed part and the next in arrival order the rest, equal parts, or the oldest a floor and the least remaining of the others the rest) as credit over the chunks given (`charge_share`), the next chunk going to the largest credit among the prompts given a part.

The rule is chosen by replaying production's requests and synthetic loads through the scheduler's own policy (`llmx-server-passes-test --replay FILE` or `--load NAME`, `tests/server_passes.cpp`).
The replay runs the simulated round of `server-passes` with each stage's time at a price model (`Prices`: a replies' pass, a chunk pass's fixed time, a prompt row by its depth and a further row class), the passes formed by the service rule with each candidate share, the prices it decides by measured from its own stages into a `PriceTable` per stage, and the ledger checked at every event.
Its loads are the trace (one JSON object a line with the arrival, the prompt, reused and generated tokens and the finish, a request following the one it reuses at least half of or arrives within 3 s of the end of), the owner's case, short turns behind a long prompt, two long prompts, bursts beside four replies, a stream at 70 and 90 percent load beside a long prompt, a long prompt into a stream, and users in a closed loop.
For each load and rule it prints the time to first token and the slowdown against the same prompt alone by the rows read (under 1k, 1k to 8k, 8k to 32k, from 32k), the worst wait of a ready prompt for rows, the longest prompt's first token against alone, the gaps between tokens and the chunk passes a thousand prompt rows took; the score is the mean p95 slowdown over the classes present.
`--rules` names the candidates (A0 today's order, A1 the oldest first, A2 and A3 the oldest keeping three quarters and a half, A4 equal parts, A5 least remaining with aging, A6 least remaining with the oldest's floor, A7 least attained), `--rate` (the replies' objective in tokens a second), `--columns`, `--stages`, `--passes`, `--max-seqs`, `--ubatch`, `--pool` and `--hours` set the rule and the bench, and `--row-scale`, `--fixed-scale` and `--class-ms` move the prices, so a choice that holds at one price only shows.
The replay's round takes the service rule's layout, and on a split the replies' passes alone after a chunk, but not those on one pass in flight, so its replies have less than their share there.
Every CTest run replays the owner's case at a smaller scale under three rules (`replay_smoke`).

### Sampling

Sampling is per request, on the host, from the logits row the pass returns for that entry: the existing `inference/sampler.hpp` with the request's own temperature, top-k, top-p, penalty and seeded RNG, so a request with `seed` set is reproducible regardless of what it was batched with.
The sampler ranks tokens by score with a tie going to the lower id and takes no sum in an order its selection leaves, so a seeded request gives the tokens `generate` gives with the same settings and seed.
It reads the row in place in the pass's mapped logits, or only the row's argmax id where the pass kept its rows on the device (Device argmax, below), and the scheduler copies a row only for a request that asks for log-probabilities (below).
A retiring pass's rows are drawn on the scheduler's sampling threads (`core/job_threads.hpp`): four, or one fewer than the CPUs the process may use where that is fewer, beside the scheduler thread, which waits for the pass's logits, hands them the rows and waits for every draw before the pass ends and its logits rows come back.
Each draw touches only its request's generator and row copy, and a request wants one row a pass, so no draw depends on another, on the thread that takes it or on the order they run in; the scheduler thread then pushes the tokens in entry order, and it alone pushes to the channels, keeps the ledger and calls the backends.
A pass of one row is drawn on the scheduler thread without waking another.
A `top_k` of 0, which is what the compatible routes' -1 becomes, ranks only the best tokens, 64 at first and more as the nucleus `top_p` keeps needs them, and with `top_p` 1 ranks none.
The additive penalties `presence_penalty` and `frequency_penalty` (OpenAI's definitions, -2 to 2) are subtracted from a generated token's score once and once for each time it was generated, after the multiplicative `penalty` and before the temperature; the draw sees the penalized scores, the log-probabilities the model's own.
`min_p` (0 to 1) cuts the tokens kept by top-k and then top-p to those whose weight at the temperature is at least `min_p` times the likeliest token's, the order other runtimes use (top-k, top-p, min-p): the nucleus is measured on the top-k set as without `min_p`, and `min_p` removes the ranking's tail from it.
At their neutral values (0, 0, 0) the three change nothing, no bit of the draw or the generator's state.
A field the request leaves out takes the default of `infer::Sampling`, the one the CLI's flag starts from, except `max_tokens` on the compatible routes, where leaving it out means no cap; a value outside the range `infer::Sampling` gives the field is refused, as the CLI refuses it, but for the `top_k` of -1 that the compatible routes take as 0.
Greedy requests give the text the CLI gives for the same prompt, which is the first correctness gate below.
A request's `ignore_eos`, the CLI's `--ignore-eos`, is one rule of the sampler (`infer::Sampling::ignore_eos`): the id that ends a reply (`Tokenizer::is_eos`) is passed over by every sampling step, greedy included, and a draw leaves it out before top-k, top-p and the softmax, so the reply runs to its token limit, the context's for an uncapped request, while a stop text still ends it.
The masked token does not exist for the draw, so the repetition penalty cannot bring it back and top-k and top-p count only the other tokens.
The mask changes the draw, not the logits row: whatever reads the row reads the model's own distribution, the end token's share included.

### Device argmax

A request whose draw is its row's argmax alone (`infer::plain_argmax`: greedy and no penalty, with or without `ignore_eos`) and that asks no log-probabilities marks its entry `BatchEntry::argmax`, and a pass all of whose wanting entries are marked keeps their logits rows on the output device, which finds each row's argmax id; only the ids cross to the host (`Model::argmax_pass`, `Model::pass_argmax_id`).
Under `ignore_eos` the entry names the end token as the id its argmax passes over (`BatchEntry::skip`, `Backend::argmax_rows`), so the device's id is the masked draw's and a fed pass behind it embeds that id; no row is read back for it.
The id is the draw wherever the draw can take it (`infer::argmax_drawn`); where it is the device's sentinel for a row whose largest logit is not finite or that holds a NaN, the scheduler reads that row back (`Model::pass_logits`) and the sampler refuses it by name, so every pick is the host draw's.
A refused row ends its request with the sampler's error after the tokens before it (`Scheduler::draw`), and nothing keeps that request's history; the pass's other requests go on.
A pass with any other entry, a tensor group's head, a CPU head and a scheduler with an observer of the rows (`Scheduler::on_retire`) keep the rows on the host.
`serve` places the model with room on the output device for every logits row its passes keep (`ModelOptions::argmax_rows`), and `/v1/health` counts the rows drawn as plain argmax, those drawn from the device's id and those read back (`passes.since_start.argmax_rows`, `.argmax_ids`, `.argmax_reads`).

### Fed decode

On one stage whose model feeds (`Model::feeds`: one device or one tensor group whose members each hold the whole embedding, no recurrent state but rings a rollback by length undoes, and no drafter that carries a row or state slot), a scheduler started without `--passes` keeps a second slot and `serve` keeps logits rows for two passes, with or without a drafter.
A quiet round, in which every active request decodes by device argmax in the one pass in flight, nothing is queued, paused, stalled or chained, no cache work is due, and no loaded proposer's drafts hold the next round (below), forms that pass's next decode pass at once through `Model::fed_pass` (`Scheduler::form_fed`): each entry reads its id from the earlier pass's argmax on the device (`BatchEntry::fed_slot`), so the device has the next pass queued while the host waits for and draws the earlier one.
The fed pass retires a round after the pass that feeds it (`round_steps`); a request whose draw there kept another id than the device's, took none or ended has a void row in the fed pass, which is not drawn and leaves its history (`Model::retract`), so the request's next pass is formed on the host as before and every reply is the one an unfed pass gives.
A request admitted, queued or with prompt rows ends the chain within a round, and so does cache work due, since a read-ahead job enters only while its source sequence is idle (`Cache::enter`), and `/v1/health` counts the fed passes (`passes.since_start.fed`).

A draft needs the id of the pass in flight, so a round that drafts cannot be fed, and every request of its pass waits for the host with it.
The price rule therefore decides a pass ahead, once for each pass in flight (`Scheduler::holds`): the requests that may draft in the next round, those not resting whose proposer or own history can give a draft there (`DraftPolicy::plain_next`), are asked as a pass asks them, and the next pass is held only where `DraftPolicy::plan` takes a draft, weighed against the fed pass of all the pass's requests.
A pass none of whose rows pays to draft stays fed whichever requests are live, and requests that rest leave the others at the fed step.
A held pass in which a request it was held for verifies no draft, as a lookup whose short tail occurs earlier with no match after it, counts that request a miss (`Acceptance::missed`), a verify that kept nothing, so a source that holds passes and gives nothing rests like one whose drafts are rejected.
A pass formed after the last one retired is timed from that retirement, the host's time before it formed included, and a plain pass that was held, or was unfed for another reason within 64 passes of a fed one, is not a plain price: what it took past the fed pass is added to the next verify's time (`DraftPolicy::unfed`), so the price of drafting holds what it cost every row.
A request that verifies drafts in every pass, as a copy does, keeps its pass unfed, since a verify's row feeds nothing; its drafts pay for that through the same price.

### Drafts

With `--drafter lookup`, `--drafter embedded`, `--drafter lookup,embedded` or a file of MTP blocks beside the model (`--drafter PATH` or `--drafter lookup,PATH`, which draft as `embedded` does) a decoding request drafts the tokens after its last pick and verifies them in the same pass as the other requests' rows (docs/SPECULATIVE.md, section 3), and every reply is the one it gives without drafts.
The pass being formed asks each decoding request it takes for drafts (`Scheduler::propose`): `spec::draft_length` gives the count from the request's acceptance, the tokens it may still generate, the positions its reservation holds and the rows the pass has left for drafts (`Scheduler::draft_columns`), `spec::kVerifyRows` (64) less a row for each decoding request in the pass on every backend, since the measured price of a row and not the width of a decode kernel says whether a draft pays, and the most drafts one chain of the proposer gives (`Proposer::block`), at most the draft rows a pass reserves, 64 or a request's drafts a pass verifies where that is less (`Scheduler::draft_rows`), and none while every seat is taken and a request is queued for one.
A pass verifies at most 63 drafts of a request, or its mark's rows less one; a longer draft, which `--draft-max` up to 1023 allows as in `generate`, is asked for only from a proposer on the host and only where the pass has the rows of a whole pass for it, and a later pass takes its rest only where the one before kept every draft and its last pick is the rest's first (`spec::LongDraft`), the passes of one draft counting as one verify in the request's record and the tally. A request paused or queued for room takes no draft away: it waits for the running requests to end or grow, which their drafts bring sooner.
A request with drafts marks its history (`Model::mark`) and takes one entry, its last pick then the drafts, extent 1, every row's logits; one whose mark is refused, or whose proposer has nothing, takes a decode entry.
Within those, a pass drafts only what pays: the scheduler measures its passes of generated tokens, a base and a row in milliseconds, each by the time the server gave it, from its formation through its retract or, with passes in flight, since the pass before it retired, the drafter's chains apart, and those chains a step, a chain counted once for each pass in flight beside the one being formed, since they all wait behind it (`spec::PassTimes`), and a request drafts where the drafts it is expected to keep, its own share kept at each position weighed with the server's, pay for what their rows add to the pass at the rate the pass gives without drafts, at the depth whose tokens a millisecond are most (`spec::draft_depths`); a pass of a width is priced by the price table (The price table, below), its stages' fresh cells of those decode rows at the deepest decoder's band combined over the replies' passes in rotation, or between two fresh cells the line through them, brought to the server's time by the line through the decode passes' times against the prices each was formed with, which scales a table whose stages overlap (on Qwen3.8-Flash-Next 2x2 each stage cell reads about the whole pass, docs/STATUS.md, Draft price outliers), or by their mean difference where the prices do not spread, past the band's widest fresh width that width's price continued on the slope of its two widest fresh widths, or on the row's where it has one, and before its first that width's price continued on the row's slope, and by the base and row only where the band has no cell, so a step in the cost is priced as measured and a draft past the measured widths never looks cheaper than the widest measured pass; the rows and the free marks are then shared among the drafts the price kept (`server::share_drafts`), each row to the draft likeliest kept and equal ones evenly, and marks short of the requests first to those whose first draft is kept at least half the time, then to the one that has waited longest, so a request admitted earlier neither takes rows from a better draft nor drafts alone beside requests like it, and a pass formed while others are in flight takes the part of its requests among all that want drafts (`server::pass_part`); until passes of different widths have been measured every request drafts what the rows allow, so the price is learned, and a server long at one width measures it again.
A pass that verifies drafts costs what no plain pass of as many rows does: its marks, its retracts and its longer recording come on top of its rows, about 15 to 25 ms beside an 8 ms plain pass on Qwen4-35B-A3B over two MI50s.
So verifies and plain passes are priced apart: the price table keeps a verifying pass in bands of its own (`kVerifyBands`), the server's time is reconciled with the stages' for each kind, and a width without a price of its own takes the plain pass of as many decoders plus what verifies took past theirs, a cost each and one a draft, measured over verifies of any width (`spec::PassTimes::verify`).
A request's drafts therefore pay only where the tokens they are expected to keep are more than every decoding request would have had in the same time.
A request seated whose prompt is not yet read counts there as a decoder without rows, since every millisecond a verify adds delays its first token as it does a decoder's next: while eight requests' prompts are read one a pass, the first ones' verifies would push the last one's start back by over a second on Qwen3.8-27B over two MI50s, which its plain decode at eight then never wins back.
A request that rests because its drafts did not pay is priced at the requests of that pass, decoding or waiting for their prompt, and its rest ends without probes in a pass of fewer, so the last requests of a batch draft again as the others end rather than decode plain for up to 512 tokens.
Beside other requests that rest is long enough that its probes and their chain take at most half a percent of the time, a quarter of a lone request's share, since a probe delays every request of its pass: on Qwen3.8-27B Q8_0 with DFlash2 over two MI50s at tensor width 2, eight requests whose drafts never paid spent 1.1 to 1.4 percent of their time on probes at the earlier 2 percent, with a chain's cost a chain left out, and decoded 1 to 2 percent below plain.
No request drafts before the plain pass of as many decoders is measured, and both kinds of pass age a plain price, so where every pass verifies it is measured again from time to time: a pass of several requests drafts nothing where that price is 32 passes old (`spec::PassTimes::plain_aged`), and a plain pass below the price is taken at once.
On Flash-Next Q8_0 with MTP and four requests a plain price learned from the first slow passes, 39 ms where a pass cost 34.5, kept drafts going that made the four slower than plain.
A width the rule left aged is priced on the line through the fresh widths beside it, so the rule takes it again where it pays and measures it; the plain width is the one the drafts are weighed against, so a pass of decode rows alone drafts nothing where the band's plain width has aged (`ServiceRecord::decode_aged`), two plain passes in a horizon of the band's passes, counted in passes and not in time.
On Qwen3.6-27B Q8_0 on one MI50 a pass costs about 10 ms a row past a few rows, so the columns alone made four or more users drafting slower than without drafts (docs/STATUS-2026-09.md).
The drafts stay inside the room its reservation already holds, so they never grow it, pause, stall or evict anything.
The pass asks for every request's drafts at once (`spec::Proposer::draft_all`): the embedded drafter's chains run as one batch on the head's device (`Model::draft` over the requests' sequences), each step reading the drafter's weights and the head once for all of them, lookup's on the host.
Where the head's stage is one of several and records on a thread of its own the batch is queued there and the scheduler thread goes on: its requests sit out the pass being formed and verify their drafts in the first pass formed after the chain has run, so a sampled reply waits one chain between its verifies and no pass waits for the scheduler, and the price counts the pass they sit out (`spec::kSitsOut`).
On one stage a partial chain runs where the pass is formed so its requests do not sit out the other decoders' pass (`Scheduler::queues_chains`), while a pure decode pass whose requests all chain queues on the stage thread without holding it.
Where `lookup` is listed ahead of a drafter that runs a model (`--drafter lookup,embedded`), a request whose own history convinces drafts from it and is left out of that batch (`spec::lookup_first`, docs/SPECULATIVE.md, section 8), its acceptance kept apart from the drafter's (`spec::Record`) and its drafts priced without a chain; a pass whose requests all draft so runs no chain.
The rows are drawn in order on the sampling pool as `infer::accept` takes them, each with the request's own settings, history and generator, stopping at the first pick that ends the request or differs from its draft, so the draws are those of the run without drafts; with log-probabilities each token's row is copied for the channel while the reader keeps up and its values computed once it has fallen behind (`Request::kRowsWaiting`), as for one row.
Right after the pass ends, before anything parks, pauses or forks the request, its history goes back to the last pick and the drafts its picks kept (`Model::retract`, which on a model that keeps a state reruns the kept rows from the mark), and a request cancelled in flight keeps its last pick alone.
Jobs, replays and resumes never draft; a resumed request drafts once it decodes again.
Where prompts are held (`Model::holds_rows`) a pass that verifies drafts stays within a ubatch, so the drafts of one pass are cut to the ubatch where that is below 64 rows (`Scheduler::verify_rows_`).
The model holds marks for up to as many requests as can draft in one pass (`server::draft_marks`, half the 64 rows a pass verifies, at most `--max-seqs`, at least one): on a model that keeps a state, each mark is a state slot and saved rows for a verify of `--draft-max` + 1 rows. The fit treats the pool differently depending on how its budget is set. When `--kv-tokens` is omitted and device memory can size an automatic pool, the fit includes the embedded drafter and its first mark before choosing the pool. With an explicit `--kv-tokens` limit, the no-drafter fit chooses the pool first; the drafter and first mark must fit beside that pool without lowering it. Where a device refuses memory its reading had promised, the pool is cut after all, with or without a drafter, and the log gives both sizes. In either case, automatic checkpoint slots can be reduced to make room; a `--state-checkpoints` count given by number is held, and the server refuses with the budget and checkpoint count if the drafter still does not fit. Lower `--kv-tokens` or use fewer `--state-checkpoints` to leave room. `--ctx-size` limits one request and does not set the shared pool. The model's own context of `--draft-max` + 1 rows, which a verify's state rerun and the drafter's chains take beside the passes, and the chains' ids and logits for every mark are taken as the server starts and counted in the fit, so its figures in `/v1/health` include them. The other marks take what is left and, of an automatic pool, up to an eighth of its blocks (`PlacementRequest::fit_marks`), since a request without a mark drafts nothing however many copy at once; an explicit `--kv-tokens` is never lowered for them, and the startup line says how many requests can draft at once. The requests drafting at once are at most the marks verifies in flight leave free (`Model::mark_slots`); on Qwen3.6-27B Q8_0 on one MI50 the drafter with eight marks counted before the budget had left 1536 of 8192 KV tokens and no checkpoint; the host tier copies an embedded drafter's carried row with the checkpoint slot it sits beside.
`/v1/health` counts by draft position the drafts verifies fed and those they kept.

### A prompt larger than the context

A prompt that leaves no token of what one request may hold (`Scheduler::token_limit`) for a reply is refused with 413; under `--context-overflow shift` one that does not fit beside its reply is cut by the route before the scheduler sees it (`Api::fit` in `src/server/api.hpp`, over `src/server/context_cut.hpp`); the scheduler only ever takes a prompt that fits.

- **The room.** What fits is one rule with one owner, `Scheduler::prompt_room`, which reads the server's overflow policy. Under `refuse` a prompt may take all but one row of the limit: the reply may use what is left and ends there with `length`, and a `max_tokens` past that room is treated as no cap (`make`), so its blocks are reserved as the reply grows and not for a reach it cannot have. Such a request asks for a whole growth step beside its prompt as it is admitted, up to the whole pool, so one whose prompt leaves only a few tokens may wait for blocks its reply does not use. Under `shift` the rows a prompt may take are the limit less the tokens the request asks for, or, where it names none, less an eighth of the limit (`kReplyRoom`), since a cut has to know the room to make. A route cuts to it and `submit` refuses past it (`TooLong`, with the numbers `too_long` gives), so a caller that reaches `submit` without a route is held to it too. The eighth is a fraction so that it means the same at any context: with cuts of half the limit an uncapped chat is cut when it passes seven eighths, keeps about three eighths, and is cut again half the limit of new rows later. It has no floor in tokens: at a small context no count is right, and a client that wants another room sends `max_tokens`. Under `shift` a capped request's room is its own cap, never lowered for it.

- **The index.** A cut point is a row offset after which a prompt may begin again, the row after a turn's end, found by one scan of the prompt's ids for the tokens the tokenizer's metadata marks as ends (`cut_points`); it is a row offset and not a text offset, so a part that is not text changes nothing in it. A rendered conversation has one a message, besides those a template writes before its messages, such as the system block of reasoning instructions the Qwen 3.8 templates add where a conversation has no system message, which one render of the leading system message and one user message counts (`Api::message_ends`); the scan then places every message's end. Where it finds another number, as when a run of tool results shares one end token, a template ends turns otherwise or a user typed the token's text, the chat routes place only the ends the cut asks about, each by rendering the conversation up to that message as text and counting the prompt's ids whose text lies within it (`MessageEnds`); the ends grow with the messages, so `first_kept` finds its two candidates by halving and asks for at most about twice the binary logarithm of the message count, four more besides, where rendering every part grew with the square of the conversation, 37 to 39 s a turn on a chat of 158 messages. A part the template refuses to render alone, such as the system message under a template that asks for a user message, as the Qwen 3.5 templates and the official 3.6 and 3.8 templates do, ends at the last end token before the next part's end, or with that part where the prompt has none, so such a conversation is cut as any other and not answered 500. The cut's line says how many renders placed the ends.
- **The cut.** The leading block stays, the system message or a text prompt's rows up to its first cut point, and rows after it go up to the first cut point a whole number of steps past it, the fewest steps after which the prompt fits (`first_kept`, `cut_rows`). A step is half the limit (`kCutTo`). Where no whole step serves, none having a cut point past the leading block (a system message of three eighths of the limit or more beside an uncapped chat) or none leaving a window that fits before the prompt's end, the cut is the first cut point after the leading block that leaves at most the room, a user start on the chat routes; on the chat routes a kept window starts at a user message, so an assistant's tool calls stay with their results, and the kept messages are rendered again; a text prompt without a cut point that serves keeps its first `kCutLead` rows, 64 or half a step, and loses whole steps of rows.
- **An agent's turn.** Where the leading block and the newest turn alone do not fit, as an agent's turn of many tool calls and results can, the earlier turns go and so do the newest turn's oldest exchanges, each an assistant message with every result after it, so parallel calls and all their results go or stay together and no result is kept without its call (`cut_inside`, the reviewers, 2026-10-20). The system message and the turn's user message stay, and the same steps pick the exchange the window starts at, counted from the user message, so successive calls of one agent cut at the same exchange while the turn grows within a step. A prompt is refused under `shift` only where the leading block and the newest user message alone do not fit, or the newest exchange beside them does not; no message is cut inside.
- **Why steps from the start.** Counted from the prompt's start, the cut falls at the same message while a conversation grows within a step, so the kept window is read again once a step and reused on the turns between. Counted from its end, it would move every turn and every turn would read the window again.
- **What a cut costs.** The turn that cuts reads everything past the leading block again, about three eighths of the limit for an uncapped chat, 98000 tokens at 262144. No saved state serves it: a recurrent state at any row holds every row before it, and on a model without one the kept rows' positions and what they attend to both change; a message boundary's state is the state after the dropped messages. Only the leading block is forked, as any shared prefix is. The turn says what it pays as it is admitted (`server: cache: a cut turn reads R rows again beside S reused`, with the seconds at the measured prompt rate once a pass has measured it), and the conversation's uncut history ranks first to go (docs/CACHE-PLAN.md, section 4).
- **What the client sees.** A `context` object in the reply (`tokens`, `limit`, and after a cut `dropped_messages`, `dropped_tokens`, `at_marker`), a line on the server, and the cuts counted in `/v1/health` (`requests.since_start.shifts`, `shifted_tokens`).

### A reply that reaches the context

Under `--context-overflow shift` a reply goes on past what one request may hold and ends only at the end of text, a stop text, its `max_tokens` or a cancel.
Only a reply without a cap reaches the limit while it is written: a capped request's prompt is cut to leave its whole `max_tokens` (`prompt_room`), and an uncapped one's `max_tokens` is the room its prompt leaves, so its `length` always means the limit.

- **The owner.** The route that cut the prompt (`Api::fit`): when an uncapped request ends with `length` under `shift`, `generate` cuts the history it held, its prompt and the reply so far, by the same rule, and submits what is kept as the reply's next part (`Scheduler::carry_on`). The scheduler sees a request like any other: the part that ended leaves through the usual end, its marks, checkpoint and donor with it, and the next part is admitted, forks and drafts as any request does.
- **The cut.** The room and the steps are a prompt's: at most seven eighths of the limit kept, dropping in steps of half of it from the start, so a shift buys at least an eighth of the limit and usually half before the next. A chat route takes the reply as the newest turn's tail, drops the oldest messages after the system message as `first_kept` and `cut_inside` choose, renders the kept messages again with the generation prompt and appends the reply's ids. Where no message cut leaves room for the reply, the system message and the newest user message stay, every message after it goes, and the reply drops its oldest rows in whole steps counted from its start, the fewest after which it fits, so its newest rows stay; a text route cuts the prompt and the reply as one text (`cut_rows`). A history that no cut fits ends the reply with `length` and a line on the server.
- **One reply.** The stream and the whole reply go on with the same id, reasoning split, tool calls, stop trimming and log-probabilities; `usage` counts every token of the reply against the first part's prompt, and `timings` counts the parts after the first as generation and their passes in its pass counts. Each part is the reply a client gets for the kept history, with the request's own settings and seed: the penalties read the tokens written since the last shift, and a seeded generator starts again from its seed. A stop text is found across a shift, since the next part's stop window starts with the last part's final bytes.
- **Its place.** The next part takes the place in line the part that ended held and is never refused for a full queue, so a reply is not answered 503 partway. It reads the kept history again, about three eighths of the limit, as a cut turn does; the history that ended is superseded through the first row the cut dropped and goes first. The conversation's next turn is cut again, so no job reads it ahead (docs/SPECULATIVE.md, section 2).
- **What the client sees.** The `context` object gives `tokens`, the rows the last part held, the drops of every cut summed, `at_marker` false where any cut was not at a turn's end, and `reply_shifts`, the shifts while the reply was written; `/v1/health` counts each shift in `shifts` and `shifted_tokens`.
- **Under refuse.** Nothing changes: the reply ends with `length` at the limit.

### A turn that reuses little

A first admission of a prompt of 4096 tokens or more (`kMissTokens`) that forks under half of it says why, once, with numbers and no text: `server: cache: a turn of M tokens reused N; the closest held history agrees for P tokens (message K of L, its role), limited by LIMIT at A` (`Cache::note_miss`, over `reuse_miss` in `src/server/policy.hpp`).
- **P.** Every history the cache holds in memory, device donors, host entries and message boundaries, is compared with the prompt token by token, each compare stopping at its first difference, row classes left out; the closest is the one P names. Files on disk are not read.
- **The limit.** `tokens`: the closest history differs at P, in its first block where P is under a block. `classes`: its rows were computed in other row classes from A. `state`: on a model that keeps a recurrent state, a history is forked only at a state it keeps, its checkpoint, a host entry's end or a boundary of the same tokens, and the furthest within the agreement is at A. `room`: the history held A rows the turn could have forked but did not, given up for room or out of the source's reach.
- **K.** On the chat routes the message the difference falls in, from the end tokens' positions alone (`Api::message_spans`, no render); where a conversation has fewer end tokens than messages, as where tool results share one, and on `/v1/completions`, none.
- **Health.** `reuse.misses`: `since_start`, the count, and `last`, the last one's `prompt`, `reused`, `agreed`, `limit`, `at`, `message` (counted from 1), `messages` and `role`, or null before the first.
  `reuse.scans.since_start` counts the holders the reuse question compared token by token (`Stats::reuse_scans`); the others it compares by their blocks' hashes or by the length two holders were found to share, so it grows by about two a round while a request waits for room.

### Log-probabilities

A request may ask for the log-probability of each token it is sent and for the most likely tokens at each position, at most 20.
Each value is the log-softmax of the logits row the sampler reads for that token: the model's own distribution, before the repetition penalty, the temperature, top-k and top-p, which is what the compatible APIs report.
So a token's value does not depend on how it was sampled, and a greedy token's is the largest at its position unless a repetition penalty moved it.
For a request that asks, the scheduler sends that row with the id on the request's token channel (`Request::Token`), and `Request::next` computes the values in the thread that reads the channel, with `inference/logprobs.hpp`, the functions perplexity scores with, in double and rounded once to float.
A row costs a pass of `exp` over the vocabulary, about a millisecond for Qwen3's 151936 tokens, so no pass of the batch waits for it, and the native tests read the values from the channel where the routes do.
Once 8 tokens wait on a channel with their rows (`Request::kRowsWaiting`), as when a client stops reading its stream, the pass's draws compute the next tokens' values from the rows in place, on the sampling threads or the scheduler thread, and the scheduler thread sends them in the row's place: the same values, and a request then holds at most ten rows however far its reader falls behind.
A row the reader has finished with goes back to the request for a later pass to fill, and a cancelled request's rows are dropped unread.
Every value is written as the shortest decimal that reads back as that float.
In the native shape a value JSON has no number for, minus infinity for a token given no probability, is `null`; the compatible shapes type the field as a number, so they write -9999 for any value below it, minus infinity included, and for a NaN.
A request that asks gets the ids and text it gets without them, and a request that does not gets no byte of them.

- `/v1/generate` and `/v1/chat` take `"logprobs": true` and `"top_logprobs": k`.
  A whole reply adds `"logprobs": [v, ...]` beside `ids` and, with `k` above 0, `"top_logprobs": [[{"id", "logprob"}, ...], ...]`, one list per token, most likely first.
  A streamed token's event adds `"logprob"` and, with `k` above 0, `"top_logprobs"`.
- `/v1/chat/completions` takes the same two fields.
  The choice's `logprobs` is `{"content": [{"token", "logprob", "bytes", "top_logprobs": [{"token", "logprob", "bytes"}, ...]}, ...], "refusal": null}`, and a streamed chunk carries its token's entry, a chunk without a token `null`.
- `/v1/completions` takes `"logprobs": k`, the count of most likely tokens to list.
  The choice's `logprobs` is `{"tokens", "token_logprobs", "top_logprobs", "text_offset"}`: `top_logprobs` maps each listed token's text to its value and holds the sampled token too, and `text_offset` is the characters of the reply's text before the character a token starts in.
- A token's text is its own when its bytes are whole UTF-8, and otherwise `bytes:` followed by each byte as `\xNN`, as the compatible APIs spell a token that splits a character; `bytes` carries them exactly.
- A `top_logprobs` or completions `logprobs` above 20, a `top_logprobs` above 0 without `logprobs` true, and a `logprobs` of another type are refused with 400; a null field is taken as absent.

They are what shows a difference in logits before a greedy token flips, which ids alone show only when a token changes.

### Protocol

The fields, replies and errors of each route are in [API](API.md); this section says why they are shaped as they are.

```
POST /v1/generate    {"prompt": "...", "max_tokens": 64, "temperature": 0.8,
                      "top_k": 40, "top_p": 0.95, "seed": 0, "stop": ["..."],
                      "ignore_eos": false, "stream": true,
                      "logprobs": false, "top_logprobs": 0}
POST /v1/chat        {"messages": [{"role": "user", "content": "..."}], ...}
                     the model's chat template renders the prompt; an assistant message may carry "reasoning_content"
POST /v1/tokenize    {"text": "..."} or {"messages": [...]}
                     -> {"tokens": [ids], "count": n}
POST /v1/detokenize  {"tokens": [ids]} -> {"text": "..."}
GET  /v1/health      {"status": "ok", "server": {...}, "precision": {...}, "rope": {...},
                      "requests": {...}, "work": {...}, "reuse": {...}, "pressure": {...},
                      "held_queues": {...}, "reread": {...}, "drafting": {...}, "passes": {...}}
                     each group has "now" (true at this moment) and
                      "since_start" (counters), units in the names;
                      with --timing also "timing": {"rounds", "round_ms",
                      "recording_ms", "relaying_ms", "sampling_ms",
                      "assembly_ms", "drafting_ms", "settling_ms",
                      "receive_wait_ms", "staging_wait_ms",
                      "open_wait_ms", "logits_wait_ms", "stage_idle_share": [..],
                      "device_bound_rows_per_s"}, each time a mean a round
GET  /v1/live        {"status": "ok"}, answered without the scheduler
GET  /v1/models      {"object": "list", "data": [{"id": "...", "object": "model", ...}]}
POST /v1/chat/completions   the OpenAI clients' shape over the same scheduler
POST /v1/completions        request: one parse, one request, one drain loop
```

The compatible routes exist so existing tools connect without a client of their own: they list `/v1/models`, send its `id` back as the model, and stream `/v1/chat/completions` as chunks with the role in the first delta, `finish_reason` in the last and `data: [DONE]` after.
The list's `context_length` is what one request may hold on this server, prompt and reply (`Scheduler::token_limit`, `server.request_tokens` in `/v1/health`), since clients size a conversation by it; the model file's own context is `server.context_tokens`.
They are a JSON mapping in the routes file over the scheduler the native routes use, with llmx's own knobs (`top_k`, `penalty`, `seed`, `ignore_eos`) accepted as extra fields and the synonyms the clients send (`max_completion_tokens`, `repetition_penalty`) beside them, validated before anything reaches the model, and they cost a request exactly what a native one costs.
What the shape cannot carry, token ids and the `eos` finish, stays on the native routes; the compatible replies carry the reused-prefix count as `timings.cache_n` and `usage.prompt_tokens_details.cached_tokens`.
A field a request sends that llmx cannot honour is refused with a 400 naming it, not ignored (`Api::refuse_unsupported`): `tools` and a `tool_choice` other than `"none"` on `/v1/completions`, which renders no chat template, what the chat routes cannot honour of their tools (Tool calls, below), `response_format` other than text, `logit_bias`, `best_of` above 1, `echo`, `suffix`, `reasoning_effort` on `/v1/completions`, `n` above 1 and a prompt array of several entries; `user`, `metadata`, `store`, `service_tier`, `model` and the `stream_options` other than `include_usage` are accepted and ignored.
The role `developer` renders as `system`, and an assistant message with `tool_calls` may leave its content null.
Where a request leaves a sampling field out, llmx's defaults apply (temperature 0.8, `top_k` 40, `top_p` 0.95) and not the OpenAI API's (temperature 1, `top_p` 1), which CLI.md states beside the fields.
On these routes the stop text is left out of the reply (`StopTrim`): the end of the text so far that could still grow into a stop text is held back, whole and streamed, and released when the reply ends without one; the scheduler's own end check and the native routes keep the stop text in the reply.
The text leaves the stop text out but the tokens do not: the stop text's tokens stay in `usage.completion_tokens`, in the log-probabilities and in the completions route's `text_offset`.
`stop` takes at most 16 texts of at most 256 bytes each (`infer::Sampling::stop_texts` and `stop_bytes`, which bound `StopTrim`'s scan of every stop at every length per token), where the compatible API allows 4; a request past either bound is refused with 400 naming the field and the bound, and the CLI's `--stop` takes the same length.
A sampling field takes the range the CLI's flag for it takes, both read from beside the sampler's parameters, so the CLI and the server refuse the same values, with the compatible routes also accepting `top_k: -1` as no top-k, `seed: -1` as no explicit seed, and an omitted or -1 token limit as uncapped.

A streaming response is `text/event-stream`: one `data:` line per token with the id and the decoded text, and a final `data: [DONE]`.
The server holds a character split across tokens until its bytes complete, and replaces each byte that starts no valid UTF-8 character with U+FFFD, since JSON carries only characters.
The CLI writes each token's bytes as they come.
The topology object in /v1/health reports the runtime's realized placement. Its mode is single, layer, tensor or staged_tensor; mixed_roles independently marks roles placed on different backend groups, as with CPU expert offload. Devices gives backend-vector indices, canonical device labels, whether the model uses them and their tensor-group member number. Stages are the ordered mixer-layer runs with half-open layer ranges and the backend indices of each stage's tensor-group members. embedding_members and head_members identify the endpoint groups. Each layers entry reports its mixer and feed-forward groups, whether it is routed, and an expert_stream target when the runtime admitted streaming for that layer. The target is eligible for prompts from min_prompt_tokens; it does not describe the path currently running. Backend names are labels from the resolved device list, not guesses about physical GPU numbering.

The `experts` object in `/v1/health` says where a mixture-of-experts model's experts are and what was done with them, and is null for a model without routed layers.
`Model::experts` gives it from counters the host keeps as it records passes and reads experts, so a health read waits for no pass and no device for it, and the cache's line on stderr takes its pulls, bytes and times from the same counters.

```json
"experts": {"mode": "homes", "routed_layers": 48, "experts_per_layer": 128, "picks_per_token": 8,
            "host_layers": 48, "host_bytes": 0, "profile": {"file": "model.gguf.routes", "picks_covered": 0.972},
            "devices": [{"device": "rocm:0", "experts": 6144, "resident": 0, "slots": 5244, "slots_bytes": 9126805504}],
            "since_start": {"prompt": {"picks": 384000, "on_device": 384000, "on_cpu": 0, "pulled": 310},
                            "decode": {"picks": 98304, "on_device": 98304, "on_cpu": 0, "pulled": 1204},
                            "read_bytes": 2635071488, "read_ms": 412, "cpu_ms": 0,
                            "links": {"disk_busy_ms": 388, "disk_reads": 4542, "disk_peak": 7,
                                      "devices": [{"device": "rocm:0",
                                                   "prompt": {"waves": 44, "idle_ms": 310, "fill_ms": 96, "copy_ms": 31, "disk_ms": 88, "mixed": 12, "held_ms": 40},
                                                   "decode": {"waves": 180, "idle_ms": 2100, "fill_ms": 316, "copy_ms": 120, "disk_ms": 300, "mixed": 61, "held_ms": 150}}]}}}
```

- `mode`: `device`, every expert on its layer's device; `host`, whole layers computed on the CPU (`--n-cpu-moe`, `--cpu-moe`); `cache`, those layers' experts read through device slots the load fills without a routing profile (`--expert-cache`); `homes`, slots it fills with a profile's most picked experts.
- `host_layers` counts the layers whose experts the host keeps, those read through slots included, and `host_bytes` those experts' bytes in host memory, 0 where they are read from the model's file.
- `profile` gives the routing profile's file name and the share of its picks whose experts have a slot, and is null in the other modes.
- A device's `experts` are those of its own routed layers, `resident` those of layers whole on it, `slots` its expert slots and `slots_bytes` the memory they take, so (`resident` + `slots`) / `experts` is the share that fits. A tensor group's members each hold a shard of every expert, so each lists the group's.
- `picks` are the rows run times `picks_per_token` times the routed layers, `on_device` + `on_cpu` of them. Rows dispatched as generated tokens or verifies of drafts (`BatchEntry::reply`) are `decode` and all others `prompt`, a one-token prompt and a resume's recomputed tokens among them; a drafter's own routed layers are not counted.
- `pulled` counts the experts copied to a device, one copy serving a pass's every pick of it, and a pass holding any prompt row counts its copies under `prompt`. With one request decoding, 1 - `pulled` / `picks` is the share of picks found in slots. A layer with a slot for every expert holds them all from the load, so it copies none.
- `read_bytes` are the bytes of those copies. `read_ms` is the host's time reading them for slots, which a decode step waits for and a prompt partly overlaps, and is left out in the modes without slots, which do not measure it. `cpu_ms` is the CPU's time on the feed-forward parts of host layers.
- `links`, in the modes with slots, is each link's busy time ([backends-expert_ring](src/backends-expert_ring.md), `Copy`). `disk_busy_ms` is the time at least one expert was being read from a file, in `disk_reads` reads of which at most `disk_peak` ran at once. Each device with slots gives, for prompt and decode passes, its `waves`, the reader's `idle_ms` waiting for the device to reach them and `fill_ms` filling them, of which `copy_ms` copying and `disk_ms` reading files for them, and the `mixed` waves that did both, whose copies from memory waited `held_ms` for the reads of their own wave. A tensor group's waves count on its first member.
The `rope` object in `/v1/health` is the rope the model runs, from the file and `--yarn` (`docs/CLI.md`, Rope scaling), which `Api::rope_json` writes from `Model::rope_policy`.
The `precision` object in `/v1/health` is the placement record passed at startup: `requested`, `declared`, `effective` and `devices`, each with `device`, `effective`, `how` and `paths`. A device may report F32 fallback while another implements the requested dtype. An entirely F32 run reports F32 as the overall effective dtype. The API serializes it without resolving precision or treating the listed paths as execution witnesses.

The model's name in `/v1/health`, `/v1/models` and every compatible reply is its file name, which on Linux can hold bytes that are not UTF-8, and an error message can carry text from outside the request, such as a chat template's from the model file or a backend's failure.
Both get the same U+FFFD repair as generated text, so every reply is UTF-8.
A non-streaming request gets one JSON object with the text, the ids and the counts.
Errors are JSON with an HTTP status: 400 for a bad request (a text the tokenizer cannot encode and a token id outside the vocabulary included), 413 for a prompt that leaves no token of what one request may hold, unless `--context-overflow shift` cuts it as A prompt larger than the context, above, has it (the model context or the KV pool, whichever is smaller) or a body past 64 MiB, 408 for a head that has not arrived whole within 15 s or a body within 30 s and 4 s a MiB (`http::Limits`), 503 when the queue is full or the connections whose request the scheduler does not hold yet are past the seats, the queue places and a reserve of 16 for the other routes (`server::connection_limit`), the last answered before the request is read.
A connection whose request the scheduler does not hold keeps its place until its reply has been sent and gives it back before the end of the stream, so at the limit a client that reads to that end can connect again at once, while one that stops at the reply's `Content-Length` can still be refused.
A 500 is the server's own failure, a pass that failed or an exception a route did not expect: its body is the fixed message `the server failed to answer the request` in the route's shape, and the failure's text goes to stderr as a `server:` line (`failure_json`), so a client learns nothing of the server's internals; a stream whose pass fails ends with that message as its last event.
A client whose reads do not take a response, or one chunk of its stream, within 30 s is dropped as one that left, so it holds no seat.
After every reply the connection shuts its sending side, so the client reads the end at once, and then drops what the client still sends until the client closes, pauses for 2 s, has taken the time a body has (30 s and 4 s for each MiB that came) or has sent 64 MiB, since a close with bytes unread resets the connection and can take the reply with it.
So a client that sends a stray line end, a second request or a body longer than its `Content-Length` after a request gets that request's whole reply, however the bytes arrive, and one refused before its request is read in full, with a 401, 408, 413, 415, 431 or 503, gets the status; what follows the request is never answered.
A `Content-Length` is digits only, and one that is not, or two that differ, is refused with 400; a request without one has an empty body.
One thread closes every connection this way (`http::Lingering`), reading from each as its bytes come; it keeps at most as many as the server takes connections, the oldest closed for one more, beside those handed over within its last round of about 20 ms, at most as many again, so a client that stays after its reply holds neither a place nor a thread.

### Authentication

Every route but `/v1/live` needs a key: `Authorization: Bearer KEY`, with one of the keys in the file `--api-key-file PATH` names (`server::Auth`, `src/server/auth.hpp`), or the server runs with `--no-auth` and admits every client.
A key is never given on the command line, which `ps` and shell histories show, so there is no `--api-key`.
`serve` does not start without one of the two flags, so a server is never open by omission; development passes `--no-auth`, and the suite's servers do (`common.start_server`).
A `--no-auth` server prints a warning as it starts, whatever address it binds, and takes a request body only as `Content-Type: application/json`, answering 415 otherwise, so a browser page cannot drive it with a form or a text body, which browsers send across origins without asking.
A key has at least 16 printable ASCII characters without spaces, so it travels in a header as it is and a guessable key is refused rather than taken; a key file holds one a line, blank lines and `#` comments skipped, and on POSIX one other users can read gets a warning.
`Front` reads each request's head and checks it before the body is read and before any route sees it, during the start too, so a client without a key is answered as soon as its head arrives and its body never crosses: a request without a bearer token, or with one that matches no key, gets 401 with `WWW-Authenticate: Bearer realm="llmx"`, `error="invalid_token"` added where a token was given, and a body in the route's error shape, the compatible routes' with the `authentication_error` type and the `invalid_api_key` code their clients read.
A given token is compared by its SHA-256 digest against every stored digest with no early exit, so neither a key's length nor a matching prefix shows in the time; keys never reach the log, and `/v1/health` counts the refusals as `requests.since_start.unauthorized`.
`/v1/live` stays open so a liveness probe holds no secret; `/v1/health` carries the model's name, the version and the request counts, so it needs the key, and so does the health dashboard that polls it.
With a key, a browser page cannot drive the server, since the header forces a preflight the server never grants; under `--no-auth` the JSON content type forces the same preflight, while a page at a name that resolves to the server's address (DNS rebinding) could still read replies, so a server that stays up takes a key.
A conversation the chat template raises on is a bad request, answered 400 with the template's message; a template the renderer refuses stops `serve` before it serves, since no chat request could be answered.
A model whose layers keep a recurrent state, a `qwen35` file, holds one state, that of the last row it has read, so its prefix reuse goes through checkpoints, states kept at a position in slots of their own ([SPECULATIVE](SPECULATIVE.md), section 2): each request keeps one where its prompt's last whole block ends within what a follow-up turn would begin with, the conversation rendered without the generation prompt for a chat route and the whole prompt for a text; the slice that reaches it keeps the state on its way, or ends there where a pass keeps no state inside it (`Model::keeps_inside`).
A finished request's donor is its history back to that checkpoint, which a follow-up turn forks, reading the state in place; a paused request keeps its whole history as its checkpoint where a slot is free, taking it back on resuming, and its prompt's checkpoint otherwise.
A checkpoint takes a free slot, else the oldest donor holding one goes (`make_room`), else it is left out; nothing is paused for one.
On a mixture whose experts do not all fit on the cards, with a routing profile or an end net ([MOE-OFFLOAD](MOE-OFFLOAD.md)), a chat's next message starts from a quarter of the expert picks of the request it goes on from, so the experts this chat used are likely still on the cards or in host memory ([expert_tier](src/backends-expert_tier.md), One need).
The server finds that request by the rows and images both begin with, also while it still writes, whether or not its history can be reused, and keeps the picks of the newest 63 requests; chats that share only a system prompt do not share picks.
`--state-checkpoints N` sets the slots, by default the fewer of `--max-seqs` and the most that take at most a quarter of the KV budget's room, and 0 keeps no checkpoint, so a follow-up turn recomputes its history and a paused request resumes from its start; each admitted request also holds one of the `--max-seqs` state slots the load reserves.
A donor the devices evict, to admit a request, to make a growth step's room or for a checkpoint slot, is first copied to host memory, its whole blocks up to its checkpoint on a model that keeps one ([SPECULATIVE](SPECULATIVE.md), section 2, Host tier), within the prefixes' share of `--host-cache-bytes`, what a lookup table's hot rows leave of it ([CLI](CLI.md), Bounded lookup tables), by default what `--max-seqs` histories take at the most one request may hold, within half of the host's free memory once the model is loaded less those rows, and none where every cache is on the CPU, and leaving the host a reserve fixed at the start, a twentieth of what it then had free, below which idle slabs are given back, the room going by the ranking stated once in [DISK-TIER](design/DISK-TIER.md) (What the host tier does now).
A donor whose conversation did not come back, its request having forked nothing the tiers kept, takes only the room that ranking gives it: users taking turns over more conversations than the tier holds would otherwise evict, each time, the one needed next.
A paused request's own donor counts as one whose conversation came back, whatever its request forked: the request resumes, and a copy the tier refused would be recomputed at that resume.
A request matching a copy in host memory better than any donor on the devices promotes it, taking its blocks and checkpoint slot as a first admission takes room and writing it back before its first pass, then forks it, so more conversations than the devices hold resume rather than recompute; the copies keep the bytes the storages held, so the reply is the one a fresh server gives.
The copies are enqueued on the devices' own streams between passes, into host memory the model keeps in 64 MiB slabs once it has first allocated them, and the scheduler thread does not wait for them: an enqueue takes about a millisecond, a slab's first allocation about 30 ms while the tier fills, made ahead while the server is idle outside the lock requests are submitted under, the growth pausing for 30 s after the scheduler's thread spent over 250 ms for each four slabs on a step, and dropping a copy from host memory waits for its copies to retire, which they long have by then, while a device spends the copy's own time on its queue.
On a model that keeps a state, a conversation's message boundaries are kept in host memory too ([SPECULATIVE](SPECULATIVE.md), section 2, Host tier): as a chat reply's job completes, its state alone, at the start of the next user message, about 150 MiB on a 27B model, in the room the copies leave, by the same ranking, each conversation keeping four, its first and its newest among them, or with a disk tier every one, the older going to disk as the host tier's room takes them; a request that edits or regenerates an earlier turn forks the boundary before that turn's message with the blocks of a later history of the same conversation, on the devices or promoted from host memory, and reads only from there, and one that finds no boundary there keeps one where that message starts as it reads its prompt, so the next edit of the message forks it; where that start is no further than what the request forked, as for one long message holding a text and its question, it keeps the boundary 1024 tokens before its prompt's end instead (`kTailTokens`), only in room no entry holds and first to go until a request forks it, so a follow-up that changes the question forks it. That covers every request whose last user message's start is unknown or at its prompt's start, the raw routes `/v1/generate` and `/v1/completions`, a first chat turn of one user message and a turn after a tool's result among them, so on a model that keeps a state each such prompt longer than about 1.1k tokens ends a slice there and, once its first token is out, copies a state to host memory; until then the state stays in its checkpoint slot where another slot is free for the request's own.
The slabs alive, idle or holding a copy, stay within `--host-cache-bytes`: before a copy allocates a slab, idle slabs on other devices are freed, and a copy they cannot make room for is not kept.
Under the host tier a disk tier keeps what host memory lets go ([DISK-TIER](design/DISK-TIER.md)), off unless `--disk-cache-bytes` gives it room: once the copies and boundaries not yet on disk fill three quarters of the host tier, or of either of its rooms where states have one of their own (the states' only while the copies' room could not take a state), the one the host tier would drop next is written to the server's own directory under `--disk-cache-dir` while it stays in host memory, bit for bit and only what its history lacks there, its new blocks as segments and its state, each file named by digests of its tokens and row classes, so room the host tier needs later releases entries already on disk at once and no request waits for a write.
A donor the host tier cannot hold at all is written from its turn's end on, while requests run and with or without `--disk-cache-keep`, a segment at a time while a request runs or waits: the blocks a piece's time (`kPieceMs`) copies at the measured cost a block, the copy's wait included, one block before any is measured, each segment a file of its own, so no copy off the devices is one long hold. Beside replies a segment goes only at background work's turn, after `kBackgroundGaps` reply-only gaps, as a read-ahead job's piece does; beside prompts alone a segment a round; with no request it goes whole, and the donor a request waits for goes first and whole. A finished donor trimmed to its next turn's prefix stops a write of it in flight past that prefix, which is written again.
A request whose room would take such a donor before its files are whole waits for them, its write then going in whole segments, and a request whose restore from host memory finds no room waits for the room, never longer than computing the rows again takes: for room at most 15 s (`kWaitBound`), and for a write as long as the disk gets on, a dead disk ending the wait after 5 s or a tenth of that cost (step 8 of [CACHE-PLAN](CACHE-PLAN.md)); it then goes on and the rows lost are said; `/v1/health` counts the waits under `reuse.disk.since_start.room_waits`.
A donor the disk has no room for is not waited for, and one whose files left the disk since they were whole is written again while the request waits.
A conversation that came back and left the devices for room is read back by a job, from host memory or from disk, once room is spare again, so its next turn computes only its new rows.
A job promotes a host copy only in a round where no request runs, since the promotion's copies run on the stream the requests' passes run on and a decode pass queued behind them waits for them. The waiting job is passed over and its conversation's next turn promotes the copy for itself, so the wait delays no request and ends at the first round with no request running.
A waiting request that a history on disk shares more with than anything in memory has its files read back within the read bounds of [DISK-TIER](design/DISK-TIER.md) (Restore: disk to host to devices). A history that fits the host tier is read there, then promoted and forked; a history with blocks larger than the whole host tier streams directly into its device storage without a whole host copy. The request keeps its place while later requests that fit go ahead; a read that fails its checksums deletes the entry and the request computes its history.
Until the model file's digest is known and the store's directory and write probe are done, which takes about twenty seconds for a 27 GB file not hashed before, the server serves without the disk tier, and `/v1/health` says so (`reuse.disk.now.ready`).
The disk keeps its room by deleting files from a history's end down, its earlier states and then conversations that did not come back first, deletes entries unused past `--disk-cache-max-age`, keeps `--disk-cache-floor` free on the file system, stops writing after a failed write until that room is back, and leaves nothing behind at a clean exit unless `--disk-cache-keep` has it write what memory holds for the next server of the same model and numerics fingerprint, which adopts it.
A reply's rows are decode rows, which a follow-up turn's prompt rows do not share, so a chat reply is read again as prompt rows for the next turn ([SPECULATIVE](SPECULATIVE.md), section 2, Idle re-prefill): the chat routes give the scheduler the ids the next turn begins with (`Scheduler::follow`), the conversation with the reply as a client of the route sends it back (`reply_sent_back`: on `/v1/chat/completions` the content, with the reasoning unless the conversation's assistant turns all came back without one (`chat::reasoning_sent_back`), and only for a template that reads `reasoning_content`, as clients that keep the reasoning, the chat companion among them, send it back as `reasoning_content` and others leave it out; the whole text on `/v1/chat`), rendered as a following turn renders it (`chat::stable_prefix`), every 32 tokens as far as two continuations of the reply agree and, once it has ended, in full before the reply's last chunk goes out, so the scheduler has them before a client can answer.
A template that renders an earlier turn's reasoning, as the Qwen 3.8 template does unless the request sets `preserve_thinking` false, makes the two shapes differ from the assistant's header on: a first turn is read with its reasoning, which costs a client that leaves it out the reply's content on its second turn only, where reading the content alone cost a client that keeps it the reasoning and the content on every turn (production 2026-11-22, a 29000-token follow-up reusing nothing).
The scheduler reads them in a job, an internal request whose prompt is those ids to their last whole block: it forks the history sharing most with them, the request itself while it runs and its donor once it has ended, reads the rest as prompt rows of the class every longer prompt takes, in slices ending on whole blocks, and becomes a donor beside the one it forked, so the follow-up turn forks past the reply while a regenerated reply, the prompt sent again, still forks the earlier one.
The job's donor supersedes the conversation's other donors, the one it forked, the request's and every one whose tokens its own begin with, such as the previous turn's job's: they go first when room is needed, the donor count included, before any donor of another conversation, and the devices evict them without copying them to host memory, so a conversation holds one full copy in each tier and the earlier ones stay, for a regenerated reply, only while room allows.
On a model that keeps a state the job's donor holds the rows of the turn it read on from but not the state at that turn's prompt end, so when that turn's donor is evicted its state goes to host memory as a message boundary does, where states have a room of their own (`Donor::parts`): alone once the job has completed, beside the donor's whole copy before.
A next turn that parts from the job's ids, such as one whose reply was cut at its token limit inside its reasoning, then forks that state instead of reading the whole conversation again; without a host tier nothing keeps it.

With more state slots than sequences the host tier has two rooms that take nothing from each other: the states', one state for each slot past one a sequence within what the tier holds above one whole history a sequence (`host_state_share`), and the copies', the rest, which reads from disk use too.
The default of `--host-cache-bytes` has the states' room on top of the histories', and the start line gives its size beside the tier's, as `(126 MiB of it for states)`.
A size given by hand has the states' room inside it, so its copies have that much less.
In the states' room a state goes first whose rows no donor, copy or running request holds, then one of the least recently used conversation, of its states the one that costs the fewest rows to read again.
What goes, and a state the room refuses, takes free room of the copies where there is some and goes before any conversation's only copy, after what loses nothing and in the same order; one its conversation uses again goes back to the states' room.
With no more slots than sequences there is one room and one ranking for both.
On a model that keeps a state a job keeps its state at each whole block it reaches, and a running job is a source like a donor, so a follow-up that comes before the job completes forks what it has read.
A job's rows are the lowest-priority prompt rows (promise P6 in [CACHE-PLAN](CACHE-PLAN.md)): a job forms rows only in a round where no reply decodes and no client prompt is read, never rides a replies' pass, and a job chunk already in flight finishes but continues into no further pass while a reply decodes (`Scheduler::replying`); with nothing else to do it takes a pass's whole budget. A job has no one waiting for it, so the trade the service rule makes for a waiting prompt's first token buys nothing that would justify slowing a reply; the job reads between turns, while the user reads the reply. On production a job taking two 16-row chunk passes of about 65 ms beside every decode pass had held a reply at 156k tokens of context to about 6 tokens a second.
Once a finished chat request's next turn is given whole, its donor keeps only the whole blocks that next turn's ids share with it (`Cache::trim`), so a reply's reasoning the next render leaves out holds no room and is neither copied nor written; a model that keeps a state keeps the donor whole on the devices, ending at its checkpoint, and copies and writes it only to that prefix; paused donors, jobs' donors and a request whose next turn is never given, a raw continuation, are kept whole.
A job starts only into spare room, giving up no donor but the one it forks (question 2 of [CACHE-PLAN](CACHE-PLAN.md)), and gives its seat and room back at the next pass boundary when a waiting request cannot be admitted beside it by admission's own test or a request cannot grow; whether it gives way, outgrows its room as its ids grow or stops because its ids changed, its rows become a donor (`park_job`), and it starts again from that donor once nothing waits. Waiting jobs start oldest first, but one still reading its history from disk, or refused room while requests run, holds back no younger job that needs neither.
A job never holds room a request needs: where the request first in line lacks room, a read from disk straight into the devices that only jobs wait for stops, with or without a pass in flight, and its blocks come back once its copies have retired, before its reader ends its chunk; a request short of a seat alone stops none, and no read starts that would leave the request first in line short of room, but that request's own (`Cache::yield_reads`, `Cache::takes_room`).
Where that request's history begins with all of the read's rows, the read goes on, and the request forks it once read.
A job that gave way looks at the disk again once nothing waits; where it finds no room with no request running it goes, as one that never ran does (docs/CACHE-PLAN.md, question 2).
Where it gave way to a turn of a kept conversation, one forking every whole block a donor or host copy holds and not only a common start, it records the blocks that turn took beyond its fork, and starts again only where the free blocks hold its own room and that one beside it, or the whole pool where the two exceed it, since the conversation's next turn will take that room again; the record goes once no donor, host copy or running request holds that conversation's fork, or the turn leaves before its admission (`Cache::job_spare`).
A waiting job goes once a newer job's ids, or a request admitted, begin with all of its own, or a newer job reads for the same request; conversations that only share a start, as under one system prompt, keep their jobs; and a waiting job asks the restore question a queued request asks, so one starting again reads its history from disk rather than from its first row.
Jobs run only where rows are one class from some extent up to the token limit (`Model::row_class`), on a model that keeps a state only with checkpoint slots, and only for next turns at least that long.
A prompt whose slice reaches a state of its own to keep, a message boundary or its checkpoint, takes a checkpoint slot from a job where its pass finds none, free or a donor's: one job for each slot missing, the one with the fewest rows read first (`Cache::state_room`).
The pass asks as it is formed, so a job goes only where the state would otherwise not be kept, and none for a slot that opens before then or for a prompt that leaves before it.
A request that takes a kept history back, a copy in host memory or a message boundary, takes the slot of that state from a job in the same way where a seat is free and its admission finds none (`Cache::asks_slot`): the job gives way out of the lock and the request is admitted again in the same round, so it does not read rows a copy holds.
A request whose history on disk is larger than the host tier takes it the same way before its read starts, as the read goes straight into the devices (`start_stream`), and then waits for that read.
While a request has a state to come after that, no job starts, since it would take the slot again before it read a row.
A slice that reaches a boundary and the checkpoint behind it asks the jobs for the first state's slot alone; without a second it ends at the boundary, and the pass that reads on asks again, since the boundary's state holds its slot until that pass has kept the checkpoint.
The state a proof compares (`Request::prove_state_`) is the exception: it takes a free slot or a donor's, never a job's.
A job in a pass keeps its slot, so a state whose pass is formed beside it with no other slot to take is not kept.
The job that gave its slot starts again from the rows it had read only where host memory or the disk holds a copy of them; without a copy its history goes with the slot, and it reads again from the longest start another history still holds, or from its first row.
A message that carries `reasoning_content` as a string is taken as sent, its content and its reasoning unchanged.
For templates without segment markers, an assistant message without this field, or with it null, is kept as `chat` keeps its own replies (`chat::ChatFormat::assistant`): split by `chat::assistant_turn`, the text after its last `</think>` the content and the reasoning before it `reasoning_content`, only when the template reads `reasoning_content` and does not split a turn at `</think>` itself, as the Qwen 3.8 templates do not, and rendered whole, as sent, under every other template.
So the server renders a conversation as `chat` does, and each model sees earlier reasoning in the form its template was written for, whichever way a client sends it back ([inference-chat](src/inference-chat.md) states the rule).
A reply goes the other way through `chat::ReplySplit`: on `/v1/chat/completions` the text inside the `<think>` the rendered prompt left open (`chat::opens_reasoning`) or the reply opened itself, up to the first `</think>`, is `reasoning_content` and the rest `content`, split as the tokens stream so every delta carries its part, and a reply without `<think>` is `content` byte for byte; the native `/v1/chat` keeps the text whole.
Under a template that writes `[THINK]` and `[/THINK]` or bracket calls, as Mistral 5's does, the text between those two tokens is `reasoning_content` and the rest `content`, both whole; `reasoning_effort` `low`, `high` or `max` sets its length, and the template has no value that switches it off.
On `/v1/chat`, whose client sends back text without its tokens, every tag the text spells is read as the tag.
From a reply's first call on, a `[THINK]` or `[/THINK]` token is dropped, so one inside a call's arguments does not cut them.
Every Mistral 5 file reads control-token text spelled in a chat request's messages as plain text, whatever template it renders with, so under a `--chat-template-file` whose template splits a message at `[/THINK]` a request whose text holds `[/THINK]` is refused with 400.
Under a template whose model writes its reply as segments, as Inkling-2-Mini's does after a prompt with no generation prompt (`chat::Segments`), the bodies of its reasoning segments are `reasoning_content` and those of its text segments `content`, and its call segments go on to the tool calls when tools are enabled. With tools disabled, a call segment stays literal in the reply and in the following request. The compatible chat and tokenization routes read segment history from the separate content, reasoning and tool fields. Native chat accepts its own raw segment reply in the content field.
A request's `chat_template_kwargs` reach the template as variables (`chat::TemplateVar`), so a client sets `enable_thinking` as the templates read it.
A top-level `reasoning_effort` string on a chat route or `/v1/tokenize` is the template variable of that name, as if given in `chat_template_kwargs` (`Api::add_effort`), so a client's thinking level reaches the Qwen 3.8 templates, which take `xhigh`, `medium` and `low`.
The Qwen4 template takes `xhigh`, `high`, `low` and `off`, and refuses `medium` with its own error.
It is refused with 400 where the model's template reads no `reasoning_effort` (`chat::ChatFormat::reasoning_effort`), so it is never ignored, and where `chat_template_kwargs` gives it another value; a value the template refuses comes back as the template's own error.
Their numbers are read as transformers reads them, a number written whole an int and any other a float (`chat::template_value`), so a value written `1.0` reaches the template as the float 1.0 where it reached it as the integer 1 before 2026-10-15, and a whole number of 2^53 or more is refused with 400.
An assistant message's `tool_calls`, and a message's `tool_call_id` and `name`, reach the template as the client sends them, but for one rule: arguments given as JSON text that holds an object are that object, which the newer Qwen templates need to render a call at all ([inference-chat](src/inference-chat.md)); a null or absent content beside calls is empty.
A stream whose pass fails has already sent its 200 head, so it ends with one `data:` event holding the error in the route's error shape, without `data: [DONE]`.

`/v1/tokenize` and `/v1/detokenize` expose the model's tokenizer on the connection thread, without the scheduler, and give the ids and text `llmx tokenize` and `llmx detokenize` give.
A `text` is tokenized as it is, with no chat template, and the text of a special token such as `<|im_start|>` reads as that token, as it does in a prompt; `messages` in its place are rendered first as `/v1/chat` renders them, an assistant message's `reasoning_content` and the template's refusal of a conversation included, so the ids are the ones a chat request with those messages reads.
No start or end token is added, since no route adds one to a prompt, so `add_special`, which clients of other servers send true to count one, is not read, and the count is always what a generating route reads.
Neither route passes through the scheduler, so both answer while the queue is full, and a text past the context is counted rather than refused.
Detokenized text gets the U+FFFD repair of generated text, so the ids of a whole reply give back its text.

### Tool calls

A chat request's `tools`, function tools as the compatible API declares them, reach the template as its `tools` variable (`Api::tools_of`, through `Api::template_vars`), where `tool_choice` is `"auto"`, its default, so the template's own tool block is rendered as transformers renders it; `"none"` is the request without tools, its prompt and reply byte for byte those of the same request with no `tools`.
On `/v1/chat/completions` the reply's tool calls are then taken out of its content (`chat::ToolCallSplit`, after `chat::ReplySplit` has taken the reasoning off, so a `<tool_call>` inside the reasoning stays reasoning), in the format the template writes, read once from its text (`chat::ChatFormat::tool_format`): a JSON object in `<tool_call>`, `{"name": ..., "arguments": ...}`, as the Qwen2.5 and Qwen3 templates write it, or a function and its parameters in `<tool_call>`, `<function=NAME>` and `<parameter=KEY>`, as the Qwen3-Coder and every Qwen 3.5, 3.6 and 3.8 template write it, or a call segment, `<|message_model|>NAME<|content_invoke_tool_json|>{"name": ..., "args": ...}<|end_message|>`, as the Inkling-2-Mini template writes it, or DeepSeek's DSML calls block, one block of invokes, `<DSML calls>`, `<DSML invoke name="NAME">` and `<DSML parameter name="KEY" string="true|false">VALUE</DSML parameter>`, DSML here standing for the marker U+FF5C DSML U+FF5C and a space, as the DeepSeek-V4.1-Flash-1214 template and DeepSeek's encoder write it; the renderer fixture records each pinned template's format from Jinja's own parse, and `chat-template` holds the reading to it.
Mistral 5's template writes a call as `[TOOL_CALLS]NAME[ARGS]{...}`, one after another, its tags tokens of their own (`chat::Brackets`): only those tokens open a call (`chat::ChatFormat::tag`), so text that merely spells them, a user's repeated by the model or a string in the arguments, stays text.
Its arguments are the model's text up to the brace that closes their object, or the next call; whitespace before a call stays in the content, and a template that writes `[CALL_ID]` between name and arguments is not read.
A block becomes a call once its opening parses, `{"name": "...", "arguments": `, `<function=...>`, the call tag and `{"name": "...", "args": ` or a DSML block's first invoke, so a stream can name the call at once: in the JSON format its arguments are the model's text up to the object's closing brace, valid JSON or not, as the compatible API documents that a client must check; in the function format they are built from its parameters, each value written by the JSON types its schema admits (`chat::tool_params`), read through `type`, `enum`, `const`, `anyOf`, `oneOf`, `allOf`, a `$ref` into the parameters' `$defs` or `definitions`, `properties` and `items`, with parameters that are themselves such a `$ref` read through it: as a string where it admits only strings (and null); as JSON where it admits no string and the text is JSON; and where it admits a string and another type, names no type, or the request does not declare the parameter or its tool, as a client that lists large tools by name and gives their schemas on request leaves them out, as JSON where the text is a JSON object or array and as a string otherwise.
A DSML block is a call per invoke, each with its index, so the parallel calls of one reply stream one after another; its arguments are built from its parameters as DeepSeek's decoder reads them, a value marked `string="true"` a string and any other JSON, and the name is the model's, the namespace and the tool's name joined by two colons where the template qualified a tool's name, which the template reads back the same way.
A value whose text is not JSON is a string under every schema.
A block whose opening never parses stays in the content as the model wrote it, and a reply cut by its length inside a call ends with the arguments it has.
The whitespace that joins the text to a call is not content, and a suffix that may still open or close a call is held back until the next token shows which, as the reasoning's closing tag is.
The reply gives `tool_calls` (`{"id", "type": "function", "function": {"name", "arguments"}}`, the id `call_` with the server's start, the reply's number and the call's index) with a null `content` where it has no text, and `finish_reason` `tool_calls` unless it was cut by its length; a stream gives a call's first piece with its `index`, `id`, `type` and name and its later pieces with their `index` and the next part of `arguments`.
`/v1/chat` renders the tools the same way and keeps its reply's text whole, as it keeps the reasoning whole, so its clients send the text back and the template renders it as the model wrote it.
The loop's next request sends the calls back with the tools' results: an assistant message's `tool_calls`, and a tool result's `tool_call_id` and `name`, reach the template as sent, arguments given as JSON text that holds an object as that object (step 1, in `chat::context`).
The reply read again for the next turn (`reply_sent_back`, `chat::reply_message`) is the content, the reasoning as the client sends it back, and the calls with their arguments as the reply gave them, so the next request forks past the reply; after a reply of calls the next turn is probed with a tool's result rather than a user message (`chat::stable_prefix`), and no ids are given while a call is still being written.
`parallel_tool_calls` false asks for one call a reply: on either chat route the request is cancelled as its first call closes (`chat::ToolCallSplit` with one call, read on the tokens as they come), the tokens it draws after are left out of the reply and its usage, and the compatible reply holds that call with `finish_reason` `tool_calls`, while `/v1/chat`'s text ends with the token that closes the call and its `finish` is `stop`; the request's line says it was cancelled, and its history is kept as a cancelled request's is.
Refused with 400, each naming its field and why: `tool_choice` `"required"` or naming a function, which a prompt cannot honour and constrained decoding would; any other `tool_choice` but `"auto"` and `"none"`; a `parallel_tool_calls` that is not a boolean; `tools` that are not function tools with a name, and `function.strict` true; and tools for a template that writes none of these formats.

### Scope limits

- Grammars, logit bias and embeddings endpoints are not implemented.
- TLS and rate limiting: the reverse proxy's job; authentication is the server's own (Authentication, above).

Speculative decoding is available through `--drafter` ([SPECULATIVE](SPECULATIVE.md)). Prefix reuse and the host and persistent disk tiers are implemented through the shared cache owner ([CACHE-PLAN](CACHE-PLAN.md)); they are no longer first-version exclusions.

### Open gaps

None: forks across row classes, the last, closed with `Model::row_class` ([SPECULATIVE](SPECULATIVE.md), step 1), so a first admission forks only rows computed as it computes them.

## Serving flags in depth

### The pass width while serving

When serving, `--ubatch` is also how long a decoding request waits while a prompt is read: its row rides a pass, and its token comes when that pass has left the last stage.
On Qwen3-32B Q8_0 over four MI50s at `--dtype int8`, a pass of 512 prompt rows takes about 1.0 s on two stages of tensor groups of two and 1.6 s on a layer split of four, and one of 128 rows 0.27 and 0.42 s.
So a smaller value shortens the longest gap between a request's tokens and costs output, since smaller passes read a prompt slower (8 percent at 128 rows, 16 to 24 at 64).
Measured there: on tensor groups `--ubatch 128` cut the inter-token p99 at 32 and 64 users two to three times (946 to 335 ms at 32 users on 128-token prompts) for 1 to 4 percent of the output on short prompts and 8 to 11 on long ones, and raised it at 16 users (56 to 396 ms), where requests start decoding sooner and then ride more, shorter prompt passes; on a layer split it helped the closed loads the same way and, with long prompts arriving beside decoding users, made the p99 worse (94 to 546 ms) for a fifth of the output.
The default of 512 is the setting for output and for a layer split; 128 is the setting for the steadiest tokens on tensor groups at 32 users and more; 64 was worse than 128 on every count.
`docs/STATUS.md` has the tables.


### Placement and passes in flight

A server places a layer split in one stage a device at any `--max-seqs` and `--passes`, since its passes fill the stages themselves; stage rounds serve one sequence with no passes in flight, as bench, generate and perplexity run (`docs/MULTI-DEVICE.md`, Placement and balance).
`--passes` is how many passes the server keeps in flight: on a layer split whose every device runs its layers whole, a pass per stage and one more by default, of which the server keeps one a stage in flight and the one more only while a prompt is read beside replies, so every device works on some pass while the host samples another and a prompt's next chunk continues beside a pass of replies; one elsewhere, where a number above 1 is refused as the server starts.
A split whose expert cache misses experts also keeps one by default where one device holds more than two thirds of the layers, since passes in flight then pull each other's experts again; there `--passes` still takes a higher number.
The server prints the number it keeps, and passes whose buffers the memory cannot hold are dropped at start with a line on stderr.
A request already generating keeps being served while a prompt is read, by one rule on every placement with no setting (docs/SERVER.md, The service rule).
While both wait, the replies are served at least every few times the step they take alone, and the prompt is read in chunks sized by the measured price of a stage's work to fit between their steps; on a split the replies' passes and the prompt's chunks go in passes of their own, and on one device or one tensor group the chunk rides the replies' pass.
A prompt alone or replies alone run as before; several prompts read the least work left first, and none goes without rows for more than ten seconds.
`--timing` times the rounds and each device's work for `/v1/health`, its dispatches between timestamps, which slows serving: throughput is read from a server without it.
A model whose layers keep a recurrent state, a `qwen35` file such as Qwen3.5 or Qwen3.6-27B, holds a state for each of the `--max-seqs` requests it runs at once, and keeps a request's state where its prompt's last whole block ends within what a follow-up turn begins with, so a chat's next turn forks that state and reads only the rest (docs/SERVER.md).


### The host cache

`--host-cache-bytes SIZE` is how much host memory the server keeps a lookup table's hot rows and the prefixes the devices evict in; the rows take first, at most half of it ([Bounded lookup tables](CLI.md#bounded-lookup-tables---lookup-storage)), and the start line gives both shares.
The prefixes' share is by default what `--max-seqs` histories take at the most one request may hold (the model context or the KV pool, whichever is smaller), within half of the memory the host has free once the model and its caches are loaded, less the rows, and none where every cache sits on the CPU, whose copies would only move host memory into more of it (an explicit value is still taken), 0 keeping none; a copy whose new memory would leave the host less free than the tier's reserve, a twentieth of what the host had free at the start and fixed then, is not kept: a donor the devices evict is copied there, and a request that matches it is given it back, so more conversations than the devices hold resume rather than read their history again; eviction follows the conversation policy described in [SERVER](SERVER.md).
The server takes that memory while it has nothing to do, four slabs of 64 MiB a step from its start on, or as many as the shortest conversation's copy needs where that is more, so its resident memory reaches the tier's size within seconds of a start whether or not a conversation has yet been evicted, as far as the host's memory allows: the size is a cap, every slab must leave the host a reserve, a twentieth of what it had free at the start and fixed then, and the slabs taken ahead must leave twice that; a copy made later then waits for no allocation.
Once a second the server looks at the host's free memory, and where that is below the reserve it gives idle slabs back, never one that holds a conversation, and takes none ahead again until the host has twice the reserve free; a copy or a read that would leave less than the reserve is refused, and its request reads its prompt instead.
This guards against the server's own growth; it reads a figure that another process can change the next moment and is no guarantee that the host does not run out.


### Reuse of pictures

A picture that a message holds twice, that several requests hold at once, or that a later request holds again is encoded once while its rows are at hand.
A follow-up that forks its chat's history needs no rows of the pictures in it, so this serves what shares no history: another chat about the same picture, or a short chat's follow-up, whose rows are of another class.
The server keeps the rows of each picture it encodes in host memory, 4 bytes a value, by the picture's digest ([VISION](VISION.md), section 5).
They count in `--host-cache-bytes` and in `host.now.bytes` of `/v1/health`, and stand in the one ranking of what the host tier keeps: a picture not used again goes before a conversation that came back, the least recently used first.
So a new picture takes room as a new chat does: from pictures and chats that did not come back and were used longer ago, never from a conversation that came back, and where those would not make the room nothing goes and the picture is not kept.
A host short of memory keeps no new ones.
Rows are given to equal pictures and kept only when they are known to be whole: an encode under way as device work is lost starts again, and one of whose own submissions failed ends its request.
With `--host-cache-bytes 0` nothing is kept past a request, and only equal pictures of requests that run together are encoded once.
The log says `an image of N rows takes them from host memory` where kept rows are used, and `an image of N rows encoded in ...` for each encode.

### Stopping

SIGTERM or SIGINT, or on Windows Ctrl-C, Ctrl-Break or closing its console, stops the server cleanly: it takes no new request, ends the ones it runs as cancelled and, under `--disk-cache-keep`, writes memory to disk, then exits with status 0; a second one ends it at once.
On POSIX that end is the signal's own, with a write held or a full stderr too: a shell shows 128 plus its number, and systemd counts it as a clean stop.
Linux gives process 1 of a container no such end, so there llmx exits with 128 plus the number, the status Docker shows either way.


### Drafting and sampling threads

`--drafter` (`lookup`, `embedded`, `PATH`, or `lookup,embedded` and `lookup,PATH`) and `--draft-max N` draft as `generate` does (CLI.md, `llmx generate`), each decoding request in the scheduler's passes beside the others, and every reply is the one it gives without drafts, greedy or seeded, alone or among others (docs/SERVER.md, Drafts).
A drafter file must hold MTP blocks; the server refuses a draft model by name, since it drafts on its own history.
A request drafts where its pass has decode columns to spare, the rows the device's decode kernels read each weight once for less a row for each request decoding in that pass, or alone, and where the server's measured cost of its passes finds a gain in the drafts it expects the request to keep, so drafting goes off as more requests decode; not while every seat is taken and a request waits for one; a request that waits for room does not stop it, since it waits for the drafting request to end; its drafts stay inside the room its reservation holds, so they never pause, stall or evict anything.
A request drafting holds a mark of its history for the verify: on a model whose layers keep a recurrent state, each mark is a state slot with saved rows for the requests' verify passes.
If `--kv-tokens` is omitted and device memory can size an automatic pool, the fit includes the embedded drafter and its first mark before choosing that pool.
With an explicit `--kv-tokens` limit, the no-drafter fit chooses the pool first; the drafter and first mark must fit beside that pool without lowering it. Where a device refuses memory its reading had promised, the pool is cut after all, with or without a drafter, and the log gives both sizes.
Automatic state checkpoints can be reduced to make room; a `--state-checkpoints` count given by number is held, and if the drafter still does not fit the server refuses with the budget and checkpoint count.
Lower `--kv-tokens` or use fewer `--state-checkpoints` to leave room.
`--ctx-size` limits each request; it does not set the shared KV pool.
More marks, up to half the devices' decode columns and `--max-seqs`, take only what is then left; the requests that draft at once are at most the marks.
The server draws a pass's tokens on its scheduler thread and up to four sampling threads beside it, one fewer sampling thread than the CPUs the process may use where that is fewer, whatever `--threads` says, which counts the CPU backend's workers; it prints the number of sampling threads as it starts.


### Admission and donors

A request is admitted when the KV pool can hold its prompt plus `max_tokens`, otherwise it waits in the queue; a `max_tokens` past the room the prompt leaves of the smaller of the model context and the pool is cut to that room, and a prompt that leaves none is refused with 413 before it waits.
A greedy request gives the ids `generate --temp 0` gives for the same prompt, alone or beside other requests, and a seeded request gives the ids `generate` gives with the same settings and `--seed`, whatever it is batched with.
A finished request's cache stays a while as a donor: a new prompt that repeats its tokens shares those KV blocks read-only and prefills only what follows, `reused_tokens` in the reply, whole blocks only and never the last prompt token.
Donors give their blocks up, oldest first, when a request needs them, except that the donor a request forks is kept and, if the pool is still short, consumed by it: the blocks it shares pass to the request and the rest are freed.
A follow-up turn or a resumed request, which shares every full block of its donor, consumes that donor before any other gives its blocks up.
Only rows computed as the new prompt computes them are shared: a follow-up turn shares the previous turn's prompt and computes the previous reply again as rows of its own prompt, so every reply equals `generate`'s for the same prompt.

### Context overflow (`--context-overflow`)

`--context-overflow HOW` says what happens when a conversation reaches what one request may hold, the smaller of `--ctx-size`, the model's context and the KV budget.
`refuse`, the default, serves every prompt that leaves at least one token of it, on every route.
The reply may use all the room left and ends at the limit with `length`, whether the request names no `max_tokens` or one past that room.
A prompt that fills the limit or passes it is answered 413 with its tokens, the limit and this flag's name.
Under `shift` the prompt must leave its reply room: as many tokens as an explicit `max_tokens` asks for, or on the compatible routes without one an eighth of the limit; the reply can use all the remaining room.
`shift` cuts the prompt on every route and serves it: use it for chat front ends that do not manage their own context.
A chat route drops the oldest messages after the system message, whole messages only, the kept window starting at a user message so a tool call stays with its results; where the newest turn alone does not fit, as an agent's turn of many tool calls can, it drops that turn's oldest tool exchanges too, each an assistant message with all its results, keeping the system message and the newest user message, and refuses only where those and the newest exchange do not fit; a text route keeps its leading block, up to the first end token, and drops whole turns after it, or rows where the prompt has no end token.
A cut drops in steps of half the limit, counted from the prompt's start, so a conversation that goes on is cut at the same message turn after turn: the turn that cuts reads its kept window again, once, since no saved state or cache row of the longer prompt serves the shorter one on any model, and the turns after it reuse it until the next step.
So with the eighth a chat without `max_tokens` is cut when it passes seven eighths of the limit, the kept window is then about three eighths, and the next cut is half the limit of new rows away; the turn that cuts reads those three eighths again, about 98000 tokens at a limit of 262144.
A reply says what was cut in its `context` object, beside `usage` on the compatible routes: `tokens`, the rows the request holds, `limit`, and after a cut `dropped_messages` (chat routes), `dropped_tokens` and `at_marker`, false where a text prompt had no turn end to cut at.
A reply without `max_tokens` that reaches the limit while it is written goes on under `shift`: the history it holds, its prompt and the reply so far, is cut by the same rule, the reply the newest turn's tail, and the reply continues on what is kept, one reply to the client, ending only at the end of text, a stop text or a cancel (A reply that reaches the context, above).
Where no message cut leaves the reply room, the system message and the newest user message stay and the reply's oldest rows go in whole steps, so its newest rows stay.
Each part is the reply a client gets for the kept history with the same settings and seed, the penalties reading the tokens written since the shift; `context` then also gives `reply_shifts`, and its drops are every cut's.
Under `refuse` such a reply ends with `length` at the limit.

## Startup

`serve` listens before it loads its model, so a monitor sees how the start goes (`server::Startup`, `server::Front`).
On a terminal it shows what sets the shared KV pool budget and ends the startup summary with `Ready for requests`, after publishing the inference routes.
While it starts, `GET /v1/health` answers 503, so a readiness check on 200 keeps its meaning, with `"status": "starting"`, the `server` and `requests` objects in their shapes and a `startup` object; `GET /v1/live` answers 200, the process and its listener being up, and every other route answers 503 in its clients' shape.
`startup` gives `started_unix`, `elapsed_s` (the start's seconds so far, fixed once it is ready or has failed), the `phase` it is in and `phases`, each phase reached so far in order with its `state` (`running`, `done` or `failed`) and its `seconds`; a phase that reads also gives `bytes_done` of `bytes_total`, `bytes_per_s` over the phase so far, and `files`, each file read with its `bytes_done` of `bytes_total`.
The phases are `devices` (the backends made), `metadata` (the files' headers, the tokenizer and the chat format), `fit` (the KV budget and the split), `allocate` (the model built, every weight's storage allocated), `weights` (the weights read and uploaded; a mapped load warms them before `allocate`, and before `fit` too for a model without lookup tables, which are fitted first), `vision` with `--mmproj`, `warm` (the scheduler and its disk tier made, and its passes warmed, Warm-up below) and `ready` (the routes published); the loader reports its phases through its one progress callback (`infer::LoadStep`), and the server only renders them.
Once it serves, the routes answer as ever, `/v1/health` keeps `startup` with every phase `done` and `phase` `ready`, and the disk tier's digest of the model's files and its adoption of a kept directory, which run after the server listens, are under `reuse.disk.now.digest` and `reuse.disk.now.adopt` ([DISK-TIER](design/DISK-TIER.md), Surface).
A ROCm device's runtime is opened after the port is bound and before the listening line and the first answer ([ROCM](ROCM.md), First call); its time is in the `devices` phase, and a runtime that cannot be opened ends the process with its error on stderr and no health answer.
A model path with nothing there is refused before the server listens; a SIGTERM while it starts ends the process at once, as process 1 of a container too, which closes the listener; a load that fails exits nonzero with its error, and its health says `failed` with the error until then.

### Warm-up

Before it publishes its routes, the scheduler runs two requests of its own through the passes a reply takes (`Scheduler::warm`): a 16-token prompt of token 0 and three generated tokens each, one greedy and one sampled at temperature 0.8, side by side.
Where a stage's backend builds its kernels on first use (`Backend::builds_on_first_use`, Vulkan), the warm-up is `--max-seqs` requests, greedy and sampled in turn: the first prompt is a whole ubatch, the others 16 tokens, and request i generates 3 + i tokens, so its passes take a ubatch's prompt kernels and decode at every width from `--max-seqs` down to one.
They hold at most half of the smallest KV pool, so the warm-up never waits for room; a request that would pass that is shortened or left out.
What those passes make on first use is then paid by the start and not by the first client: a Vulkan device builds each kernel's pipeline on its first dispatch, which the driver compiles unless its own shader cache already holds it.
On Qwen3-0.6B Q8_0 on one MI50 under RADV with an empty shader cache, as in a fresh container, the first request's eleven pipelines took about 360 ms, against a first token in about 70 ms once they are built, as docs/STATUS.md records.
The warm-up is no request: it takes no id, keeps no prefix and writes no request line.
Once its passes retire, the scheduler thread forgets what they counted (`Scheduler::forget_warm_up`): the service record forgets its passes, prices and request times (`ServiceRecord::forget`), the model its expert, pacing and lookup counts (`Model::forget_counts`), and the scheduler its own counts and live list, so every `since_start` count of `/v1/health` but `held_queues` starts at the first request served.
`held_queues.since_start` is the driver's own count, which nothing sets back: it holds the stops of the load and the warm-up too (Queues the driver stops, below).
A device's expert cache takes back what the load gave it (`Model::restore_homes`): a slot the warm-up gave another expert takes its home's bytes again, and the slots' state the load's, so the first request finds the slots a fresh load gives.
The `serving` line, or `Ready for requests` on a terminal, follows the forget, so a client that waits for that line is served at once.
A warm-up that fails ends the start with its error.
One in which a tensor group's sum gave up, as beside another program on the same devices, runs once more, said on stderr, with the group joined anew (`Model::settle_rows`), so its sums stay fast; where one gives up again in that second run, the group takes the slow path.
A sum that gives up while requests are served ends no request: each goes back to its rows known to be whole and reads the rest again, so its reply is the one it gives alone, only later, and no kept history holds rows behind the sum.
The tokens a client already has came from whole rows, so none is taken back.
The group then joins anew, said on stderr, so its later sums are fast; a second loss within an hour of the last leaves it on the slow path, where a sum waits and does not give up, until an hour has passed (`Scheduler::joins_anew`).
The hour is 120 times the 30 seconds a sum waits before it gives up (`kSumTimeoutMs`), so losses hold a group under 1% of the time, and a change of that timeout is to change the hour with it.
No idle moment is needed for that join: no new pass forms until those in flight have retired, the group joins, and the requests go on with every row they have (`Scheduler::rejoins`).
A running reply waits for those passes and the join: no pass is held for a tensor group (`Model::held_rows`), so each of them reads a ubatch at most and never a whole long prompt.
A group that cannot join, as where a device has no memory for it, keeps the slow path, said on stderr, and is tried again an hour later; it ends neither the start nor a request.
An expert that could not be read, or came too late, ends with an error only the requests with rows not yet known to be whole; the others go on, and no kept history holds such rows.
A request cancelled or paused inside its prompt has had no row read, and its last slice may still be queued: its history is kept at once but stays unchecked until that slice is done, and no pass waits for it.
A request may continue an unchecked history, since a sum lost in it sends that request back to its whole rows too; none of it goes to disk, and a lost sum drops it from the devices and from host memory.
A hybrid model's state copied to host memory at a message boundary is kept unchecked the same way.
RADV keeps the pipelines it compiles in its shader cache under the user's `~/.cache`, so a container that mounts a volume there, `-v llmx-cache:/root/.cache` for the release images, builds them once rather than at every start.
A prompt longer than a ubatch, and a prompt pass of a row count the warm-up did not take, may still build kernels on first use.

## A device that does not answer

A device whose queue stops without an error leaves the pass that waits on it waiting, with every request beside it.
Once a wait on a device has lasted 120 s, llmx writes a line with the device, the submission and the seconds waited, again each time the wait has doubled, and one with the whole time if the wait ends.
From then until the wait ends `GET /v1/health` answers 503 with `"status": "waiting"` and, under `waiting`, the `device` and the seconds waited so far (`waited_s`), without the counters' groups.
It asks the devices before it takes the scheduler's lock and again while it waits for it, so it answers whatever the stopped round holds, a poll that came before the limit included.
A poll that waits for the lock ends without a reply once its client has left or has shut its sending side; one whose client stays waits for the round or the limit, so a monitor polls with a timeout of its own, and a round that is only slow does not turn the health red.
A request for a reply that arrives while the stopped round holds that lock keeps its connection until the round goes on, so enough of them reach the connection limit, and every route but `/v1/live` then answers 503 "too many connections".
`GET /v1/live` goes on answering 200 there too, and the server neither ends nor refuses requests: whether such a wait can come back is not known, so what runs the server decides (issue 3106).
On an AMD card one known cause is a reset of another card in the same machine, which `journalctl -k` shows as `GPU reset begin`.
The limit and what it rests on are in [long_waits](src/backends-long_waits.md).

## Queues the driver stops

On Linux AMD's kernel driver stops all of a process's queues for a moment when the system moves or takes away host memory its cards use, and then lets them go on.
That happens mostly while another program fills memory and the kernel makes room for large pages, also with much memory still available; every reply then stands still, on all cards at once, and no error follows.
`GET /v1/health` gives the ms each ROCm card's queues were stopped since the server started under `held_queues.since_start`; a device whose driver does not say is left out, so the list is empty on other backends.
The count is read once a second and covers stops that have ended.
The first time it reaches 100 ms on a card, one line in the log gives the card, the time of all its stops together and the cause the driver names for the last one.
In a container the driver gives the process no count until its first stop after the card was opened, so the count stands at 0 until then.
What can be read where, and why 100 ms, are in [held_queues](src/backends-held_queues.md).

## Gates

- **Correctness.** A greedy request through the server gives the same
  token ids as `llmx generate --temp 0` for the same prompt on the same
  backend, alone and while three other requests decode beside it; the
  kv-cache test already holds a two-entry `forward` to the entries run
  alone. A forked prefix continues exactly as a fresh sequence fed the
  same history, since a fork takes only rows of the request's own classes.
  A cancelled request returns its blocks and the others
  finish unchanged. All on the CPU and on the device.
  With log-probabilities, a request's values repeat from run to run, and a request run alone gets the values it gets while three others run beside it.
  A request paused and resumed gets the ids and every value it gets alone, where it never pauses (`server-resume`, the `server` component's uncapped checks, `tools/server_mix_check.py --uncapped`).
- **Serving performance.** The figures a serving runtime is judged by, measured by `tools/server_load.py` through streaming requests at 1, 4, 8, 16 and more concurrent requests of the same shape: time to first token and inter-token latency at the median and the 99th percentile, decoded tokens per second and requests per second.
  The tool also runs a sweep of Poisson request rates, prompts of an exact token length and replies of a fixed one, and reports time per output token, end-to-end latency and total tokens per second, the load and figures a reference serving benchmark reports.
  Against the reference runtime's server under the same load, same model, same card, both in the same minutes.
  The bar is not parity: the reference's server is the weaker of the serving runtimes at concurrency and the one that can run on this hardware, so llmx must beat it by a wide margin on every figure, and the margin is what is reported.
  A batch of one must not cost more than the CLI's decode.
- **Long prompts under load.** A 16k prompt admitted while eight requests
  decode: the decoders' per-token latency during its prefill is recorded,
  since chunked prefill is what bounds it.

## Order of work

| # | Step | Test |
|---|---|---|
| 1 | `server/http.hpp`: listen, accept, parse a request, write a response and a chunked stream, on Windows and Linux (**done**) | The `http` CTest starts the server on a port, sends requests with the runtime's own client code and checks the responses, including a split chunk boundary |
| 2 | `server/scheduler.hpp`: queue, admission by pool budget, batch assembly with chunked prefill, sampling per request, channels, cancellation; `llmx serve` with `/v1/generate` and `/v1/health` (**done**; the throughput gate is open) | Greedy equality with the CLI alone and beside three decoders, cancellation, refusals (the `server` Python component, synthetic and real, CPU and device); the throughput gate at 1, 4, 8, 16 measured with `tools/server_load.py`: 119, 89, 81 and 103 percent of the reference's server on the device, the shortfall at 4 and 8 being the per-view dispatches of the device's batched attention path |
| 3 | `/v1/chat` through the template renderer; `/v1/models` (**done**) | A chat turn through the server in the `server` component |
| 3a | One dispatch per layer for `kv_write`, `attention` and `norm_rope_kv` over every view of a batch (**done**: a view table per dispatch, `shaders/views.glsl`) | The backend-vulkan checks over two views and the device HF gate; the throughput gate again: 118, 112, 109 and 125 percent of the reference's server at 1, 4, 8 and 16: above it at every concurrency, short of the wide margin the serving gate above asks for |
| 4 | Prefix reuse: finished requests kept as donors, the longest shared run of full blocks forked on admission (**done**) | The `server` component: a prompt repeating a 247-token excerpt with a different ending reuses the first request's blocks and its greedy text equals the CLI's; a 1995-token prefix on Qwen3-0.6B-Q8_0 costs 1.53 s the first time and 0.16 s with a donor on the device (8B: 8.74 s to 0.72 s; CPU 0.6B: 6.95 s to 0.95 s) |
| 5 | The second execution context, if measured to help (**measured, not added**) | The host gap between passes is 0.26 to 0.71 ms a row on the 8B, 7 to 14 percent of a greedy pass at 8 to 32 sequences on one MI50 (layer split phase 3's step 0), and the next pass's tokens come from this one; see the round above |
| 6 | The compatible routes: `/v1/chat/completions`, `/v1/completions`, `/v1/models` in the OpenAI clients' shape (**done**) | The `server` component: greedy equality with the CLI through `/v1/completions` whole and streamed, usage counts, the role in the first chat chunk and the finish reason in the last, text content parts, the refusals' shape; CPU and device |
| 7 | `/v1/tokenize` and `/v1/detokenize`, and `messages` rendered by the chat template in place of a text (**done**) | The `server` component against `llmx tokenize` and `llmx detokenize` on the synthetic model and the Q8_0 fixture: text beyond ASCII, special tokens, an empty text, ids ending inside a character, a reply's ids giving back its text, the chat fixture's goldens under the file's template and a chat request reading the same count, the refusals |
| 8 | Log-probabilities on every generating route, in the compatible shapes and a native one (**done**) | The `logprobs` CTest: the log-softmax against a double-precision reference and the scheduler's channel against a second model's logits, read at once or left to fall behind; the `server` component: each route's shape whole and streamed, the ids unchanged, the values repeating byte for byte and equal alone and four at a time, greedy's token the most likely, and a reply that does not ask byte-identical to one that never names them |
| 9 | An exact resume: each request's row classes, a resume taking its own donor back whole when it survived, or forking only rows of its own classes and recomputing the rest in them (**done**) | `server-resume`: uncapped requests paused beside others give every id and value they give alone, on the CPU, a two-CPU split and a device, a follow-up turn's forked reply rows and a prefix of another extent included; a donor taken back recomputing nothing, a follow-up turn's among them, part of a history kept after its donor went, and a paused request cancelled; the `server` component's uncapped checks by value; `tools/server_mix_check.py --uncapped` checks the same by value, run before the merge on one MI50, a split over three MI50s and the Radeon VII (`docs/STATUS.md`) |
| 10 | Room by first admission: `make_room` as the one owner of who gives up blocks for whom, growth that stalls rather than pausing itself, paused requests apart from the queue (**done**) | A property test of `make_room`, now part of `server-passes`: random admissions, growth, pauses, cancellations and ends over two pools whose blocks are 4 and 8 or 8 and 16 tokens, the ledger adding up, the oldest request never refused room younger requests or donors hold, no empty pass while requests are active, every request ending; `server-resume` unchanged in its values, with its stall, waiting and fork-by-class cases on the scheduler itself |
| 11 | The rounds over the model's pass API with one pass in flight, and the policy core as free functions: the pools' blocks, the growth rule, `make_room`, the round's stages and the logits rows (layer split phase 3, step 2; **merged**) | `server-passes`: the policy core by hand, then the scheduler's round over it in random schedules of a simulated executor over 1 to 4 stages and 1 to 2S pass slots, with arrivals, growth, pauses, cancellations, failures and stops (`docs/STATUS-2026-09.md`, layer split phase 3); `server-resume`: a request cancelled and a stop from inside a pass's stage on one to three CPU stages; every reply byte-identical to the step before, alone, together and against the CLI (`server`, `server-resume`, `tools/server_mix_check.py`) |
| 12 | A pass in flight per stage on a pipelined split (`--passes`), the decode share, the host's stages after the devices', a cancelled request in flight not sampled and kept, a failure ending its own pass alone, `--timing` and the health fields, and a 16-slot command ring (layer split phase 3, step 3; **merged**) | `server-passes` over the new round; `server-passes-cpu`: the scheduler on one to three CPUs at P = 1, S, S + 1 and 2S, every reply its reply alone, pauses and a plan waiting on a request in flight, a cancel, a failure and a stop from inside a stage, and the passes replayed through `Model::forward`; `llmx-split-check`'s passes in flight; `tools/server_mix_check.py --passes --logprobs` (`docs/STATUS-2026-09.md`, layer split phase 3) |
| 13 | A retiring pass's rows read in place from its mapped logits, a row copied only for log-probabilities (layer split phase 3, step 4) | `server-passes-cpu`: the steady load without log-probabilities, drawn in place, gives every id it gives alone; every reply byte-identical to the step before, greedy and seeded, alone, together and against the CLI (`server`, `server-resume`, `logprobs`, `tools/server_mix_check.py --ids`, with `--sampled` for the seeded replies; `docs/STATUS-2026-09.md`, layer split phase 3) |
| 15 | A first admission forks only rows of the classes it computes them in (`Model::row_class`; [SPECULATIVE](SPECULATIVE.md), step 1) | `server-resume`: a follow-up turn, on the CPU and on a device, and a prompt sharing a block of a prompt of another tile split, each equal to the same prompt on a fresh model; `backend-group` and `backend-vulkan`: rows of every pair of extents of one class give the same bits |
| 14 | A retiring pass's rows drawn on the scheduler's sampling threads beside the scheduler thread (layer split phase 3, step 4) | `sampling-pool`: each index once, the threads side by side, an exception rethrown once every call has returned; TSan over the pool; every reply byte-identical to the step before, as for step 13 (`docs/STATUS-2026-09.md`, layer split phase 3) |

## The cache's moves

A conversation's cache lives on the device (an active request's or a job's sequence, a donor), in host memory (a copy, or a message boundary's state alone) and on disk, and every move between those places is said and counted in one function, `Cache::moved` (`src/server/cache.hpp`), by kind (`server::Move`).
`/v1/health` gives the counts since start under `reuse.moves.since_start`, one field a kind, and `reread.since_start.rows_released`, the rows jobs had read and released as they left the active set, only the rows `park` cannot keep: a job keeps what it read as a donor.
A kind whose move the request's own line already says, or that loses nothing, is counted without a line.

| Kind | The move | Its line |
|---|---|---|
| `parked` | a request's or a job's history is kept as a donor (one too short to keep is not counted) | none |
| `forked` | a request takes rows from a holder | none; the request's line gives the tokens reused |
| `consumed` | a donor is dropped by the request or job that forked it, the two not fitting together | `server: cache: a donor of N tokens consumed by the job that forked M of it` |
| `consumed_lost` | rows past the fork point that only that donor held | `server: cache: rows A to B of a history left memory with the donor a fork consumed` |
| `job_started`, `job_done` | a reply's read-ahead job begins and completes | `server: cache: a job started, rows A to B to read`; none |
| `job_gave_way` | a job gives its seat and reservation back for a waiting request, or stops as its ids outgrow its room or change, its rows kept as a donor (`park_job`), or released where no donor can be kept | `server: cache: a job gave way, its N rows kept as a donor, its state kept at K` (or `outgrew its room as its ids grew`, `stopped, its ids changed`), or `server: cache: a job gave way, N rows released, its state kept at K, M of them held elsewhere` |
| `job_not_handed` | at that give-way, why no waiting request took the job over | `server: cache: a job of N rows was not handed over (why)` |
| `job_lost` | rows the job alone held, released where no donor could be kept | `server: cache: rows A to B of a history left memory with the job that alone held them` |
| `job_handed` | a job's rows taken over by the request it read for | `server: cache: a job was handed to the request it read for, its N rows kept as a donor, its state kept at K` |
| `to_host`, `not_to_host` | a donor leaving the device is copied to host memory, or is not | `server: a donor of N tokens kept in host memory, ...`; `... was not kept in host memory (why)`, or `a history of N tokens left the devices with no copy: ...` |
| `promoted`, `promote_failed` | a host copy goes back to the device, or cannot | `server: a donor of N tokens promoted from host memory, ...`; `... was not promoted from host memory (why)` |
| `host_dropped`, `host_lost` | a host copy released with its files whole or superseded, or with no file; without a disk tier one with nothing superseding it is a loss too, given to the test's hook | none; `server: cache: a copy of N tokens left host memory with no file` |
| `boundary_kept`, `boundary_not_kept` | a state kept at a message's end, or not: the host tier without room, no checkpoint slot for the one a request asked for, or no state found once its pass retired | `server: a message boundary at N tokens kept in host memory, ...`; `... was not kept in host memory (why)`; `server: cache: the message boundary asked at N tokens was not kept (no checkpoint slot for it)`; `server: cache: the message boundary a request asked for was not kept (why, at N)` |
| `checkpoint_not_kept` | a prompt read on without its checkpoint, every slot held by running requests or by jobs in a pass, so its next turn reads those rows again | `server: cache: a prompt's checkpoint at N tokens was not kept (no checkpoint slot for it)` |
| `boundary_dropped`, `boundary_lost` | a state released with its file whole or by the ranking, or beside a disk tier with no file; one whose file is whole is counted and is no loss | none; `server: cache: the state at N tokens left host memory with no file` |
| `read_started`, `read_done`, `read_refused`, `read_failed` | a history read from disk for a waiting request: one outcome a read, whatever its files | none; `server: a history of N tokens read from disk, ...`; `... was not read back (why); its request reads its prompt`, or `... (a running request grows into its room); its request looks at the disk again`; `server: cache: the read of N tokens from disk failed; its request reads its prompt` |
| `write_started` | a write to disk begun, a turn-end segment, a host copy's file, a state or a flush's file | none |
| `write_whole`, `write_failed` | a file published in the disk tier's index, the moment it becomes a holder, or a write that failed; one the server stopped itself is neither | none; `server: cache: N writes to disk failed` |
| `disk_removed` | a file leaving the index, with the tier's reason: a file of this build covering it, an unclaimed write, the cap, its age, its build's failed proof, no whole path reaching it, its read failing | `server: cache: N files left the disk (why)` |

`reuse.disk.since_start.lost_before_written` stays what it was, the restore points released while no file held them beside a disk tier; `job_lost`, `consumed_lost` and a `not_to_host` that keeps nothing count rows that left the device with their only holder, with or without a disk tier, and name them to `Cache::on_move` with their history.
The disk tier's outcomes are taken where the scheduler takes in the tier's completions (`Cache::sync_disk` from `DiskTier::figures`), never on an I/O thread.


## The request line

`Scheduler::finish` queues the request summary for stderr before the reply ends (The log, above).
On a terminal, each summary starts with a request ID and the reason it ended.
The next lines give the token counts, queue and first-token times, decode rate
when measured, preparation time, steps and mean time per pass. Additional lines
show drafting, missed passes, pauses, late reads and restores when they occur.

Redirect stderr to keep one line per request. A typical record looks like this.

```
request: 297844 prompt tokens (297600 reused), 812 generated, 3 ms preparing, 0 ms queued, 1840 ms to first token, 64.8 tok/s, 120 steps, 210 verifies, 830 drafted, 482 kept, 38.03 ms a pass, length, sat out 3 passes
```

- `tok/s` is the tokens after the first over the time after it (`Request::Timings`).
- `steps` are its passes that drew a token without drafts, a pass that drew the end of text among them, and `verifies` those that verified drafts, which fed `drafted` drafts and kept `kept` (`Request::Passes`); a reply that ends by its length has steps + verifies + kept tokens.
- `ms a pass` is the time after the first token over the passes after the first, so the rate is the tokens a pass over it: a reply slow at one depth and fast at another either kept fewer drafts a verify or waited longer between its passes.
- The time between passes holds what the request did not run in: the passes it sat out short of room (`sat out N passes`), and its pauses with what their resumes took back or recomputed (`paused N times, M taken back, R tokens recomputed`), each said only where it happened, then a late read and the restores (What a restore cost, below).
- The counts are the scheduler's own as it publishes the tokens, so they need no wait on a device; `/v1/health`'s live item for a running request gives its passes as `steps` (every pass, verifies included), `verifies`, `drafted` and `kept`.
- The compatible routes' `timings` carry the same passes as `steps`, `verifies`, `drafted`, `kept` and `pass_ms` (docs/CLI.md).

## What a restore cost

A request that waits for a read from disk, or takes a copy back from host memory (`promote`), keeps what that cost on itself (`Request::Restore`, filled where each part happens, in `server/cache.hpp`) and reports the cost at the end of the redirected line. On a terminal the same
breakdown appears under the request, with the queue, prompt and overlapping
work on separate lines. The times overlap and should not be added together.

- Its completed restores, with the tokens and bytes they gave it and the last one's kind, `host` or `disk` (a host copy read back from disk).
- Its waits for reads, with those that reached their bound (`timeouts`) and those whose read failed. A wait that reaches its bound or a read that fails completes no restore: no tokens, no bytes, no promotion.
- A request that waits or restores more than once sums its parts.

The parts sit in two spans of the request.
- In `queued_ms`: `wait_ms`, its wait for the read, from its start to its end (`end_wait`); `hold_ms`, which is 0 now that a promotion's copies are queued on the stages' threads rather than made under a hold of every recorder; and `enqueue_ms`, the copies' enqueue (`Model::restore_host`).
- In `prompt_ms`: `first_pass_ms`, the request's next pass after a promotion, which waits for the copies on the device and does its own work beside other requests; it is first-pass latency, never copy time.
- A part that ends after the request's first token, as a resume's promotion and its next pass do, belongs to neither span: it is `after_first_ms`, said on its own.
- The line gives each span as those parts and its remainder, so a restored turn adds up to its time to first token; a remainder below 0 is printed as it is, and would be a fault of the record.

Beside the spans, overlapping them and so not addends:
- `read_ms`, the read-ready latency from the store's call to `finish_read`, the store's queue and the scheduler's observation included; it overlaps the wait.
- `slabs_ms`, the read's slabs taken and zero-filled (`alloc_host`) before that call.
- `copies_ms`, from the enqueue to the first round boundary at which every ticket of the promotion has retired, asked once a round through `Backend::done` (`copies_retired`, `Model::copies_retired`) while such copies are outstanding; a device backend answers without waiting, as `stage_ready` relies on, and the CPU's copies have retired at submission; it overlaps the first pass.

A read that several requests wait on is shared: each request's record carries its latency, and the server counts it once.
A history streamed from disk straight to the devices (`start_stream`, docs/design/DISK-TIER.md) is a read with no slabs and no promotion: its `read_ms` runs from its start until its last copy has retired (`stream_round`), on each request waiting for it and once in the server's totals, and it completes a restore from disk for each of those requests; `hold_ms`, `enqueue_ms` and `copies_ms` stay with promotions, and its first pass is timed as a promotion's.
`/v1/health`'s `reuse.restore.since_start` counts each physical read and promotion once: `reads`, `promotions`, `copies` (promotions whose copies were seen retired), `from_host` and `from_disk` (restores requests completed), `timeouts`, and each part's sum and largest (`read_ms`, `slabs_ms`, `hold_ms`, `enqueue_ms`, `copies_ms` and their `_largest_ms`).
A message boundary's state forked with a request (`Model::fork` with a state) is not timed here; its copies are a state's, small beside a history's.

## Live work counters

Each live request ID combines an API-instance random nonce with its admitted
scheduler number, in the opaque namespace `cmpl-<nonce>-<number>`. Health rows
and the `id` of both compatible completion routes use exactly that same key.
There is no second completion counter or correlation extension. Treat the full
value as opaque; do not parse its parts. Streaming `/v1/chat/completions` sends
an opening assistant-role chunk after admission and before the token wait, so
the key is available during prefill and queueing. This is one extra early write
per call, not a scheduler wait or per-token change. The role is not repeated
with the first token. Rejection before admission has no key; admitted requests
may still fail or be cancelled later. A new API instance creates a new random
nonce to separate its requests from earlier instances.

`work.since_start.prefilled_tokens` counts client prompt positions in successfully retired passes, including prompt rows recomputed after a pause. A cached prefix contributes no rows; background read-again jobs, generated history replay, drafter calls and speculative verification rows contribute none. `work.since_start.generated_tokens` counts output tokens successfully pushed to clients' request channels, including the first output token and accepted speculative tokens, each once. EOS and rejected drafts contribute none; output already published before a later error stays counted. Both counters start at zero with each scheduler and are available without `--timing`.

The scheduler owns both: `retire` intersects each non-decoding client entry's rows with its prompt positions after `Model::end_pass`, and `step` increments its counter after each successful `Request::push`, so a later exception preserves the count of tokens already published. `Scheduler::Stats` reads their atomics and `Api::health` serializes them. The request counters under `requests.since_start` retain their separate meaning: admitted requests that ended, with their whole prompt including reused tokens.

Counter differences divided by the actual time between health samples give live aggregate throughput over that wall-clock interval, including concurrency and idle time. This is not a per-request or per-kernel PP/TG speed. A long pass reveals its prompt work only when it retires; zero means no counted work crossed these boundaries during the interval, even if a pass is still running. Restarted, decreasing or missing counters and missing samples must break a derived rate rather than imply zero work.

`requests.live` gives a cached per-request snapshot collected on demand at a scheduler round boundary: at most 64 records, active requests first, then paused and queued requests, with `total` and `omitted` preserving how many are not shown. Each record has an opaque server-local string ID, its phase, prompt and reused-token counts, retired prompt work, published-token count and elapsed milliseconds since receipt. A request encoding an image is in phase `encode` and adds `image`: `index` (from 1) and `count` among its images, the image's `rows`, `pieces_done` of `pieces_total` and `elapsed_ms` since the image's encode began, wall time with any passes between its pieces, 0 of 0 in 0 ms while another request's image holds the encoder; a pending poll ends a request's run of encoder pieces, so its sample is as fresh during an encode as between passes. No text or token IDs are exposed, and completed requests leave the snapshot. For one ID, pp/s and tg/s are the respective counter changes times 1000 divided by the change in `sample_elapsed_ms`, the monotonic snapshot time since scheduler creation. A new ID or a repeated timestamp supplies no rate observation; recovery prefill counts work again and pauses contribute elapsed time. Each health poll requests a refresh and returns the previous sample; concurrent polls coalesce, and polling never wakes the scheduler. A busy or waiting scheduler can therefore return stale samples, and the first poll may return an empty cache. Emptying the client request set clears cached records before the scheduler waits, while idle polls preserve the sample time. These are observed request work rates, with long passes visible on retirement, rather than kernel timings.

`requests.live.work` contains cumulative `prefilled_tokens` and `generated_tokens` with the same meaning as `work.since_start`, sampled at that request snapshot's `sample_elapsed_ms`. Differences between these totals divided by the snapshot time difference give aggregate rates over the same interval as the request rows. The totals include completed requests and requests omitted by the record cap; summing visible rows cannot recover them. Top-level `work.since_start` remains available at health-read time, which can describe a different interval. A requested boundary updates completed work even when no request row was ever sampled; once idle work is unchanged, its counters and timestamp stay fixed. If no natural scheduler boundary follows a poll, the older cached sample can persist until work resumes, so a repeated timestamp still supplies no new rate observation.

## Health dashboard

The separate [health dashboard](../tools/health_dashboard/README.md) collects
`/v1/health` and serves charts on its own port. It uses the Python standard
library, keeps bounded history in memory and sends no inference requests.
When the API exposes `requests.live.work`, sampled changes show live aggregate
client prompt retirement and output publication using totals captured beside
the per-request snapshot. Rates use actual snapshot times over a rolling window;
a long pass is unobserved until retirement, and zero does not establish idle
hardware. Older live APIs with `work.since_start` use collector-time samples;
the oldest APIs show a completed-work fallback whose prompt totals include
cached tokens and advance at request completion. Missing live fields remain
unavailable. Neither mode measures per-request or per-kernel speed.
Runtime-reported topology describes backend assignments when available; neither
placement nor cache reservations are physical GPU memory telemetry.


## The grouped `/v1/health` and help pages (2026-10-07)

`/v1/health` is one flat object of about 45 fields in the order they were added, and the `serve` help page is two long groups.
This plan regroups both for a person reading them, keeps every value, renames no flag and changes no default.
`docs/CLI.md` (`/v1/health` and `/v1/live`) lists the fields as the server prints them; this section is the design, and the mapping from the flat names for anyone who read them.

### The shape

Every group that holds numbers splits them the same way: `now` for what describes the server at this moment, `since_start` for counters that only rise.
A name carries its unit where it has one: `_bytes`, `_tokens`, `_ms`, `_s`.

```json
{
  "status": "ok",
  "server": {"version": "0.9.0+abc1234", "numerics": "0123456789abcdef", "uptime_s": 8123,
             "model": "Qwen3-8B-Q8_0.gguf", "context_tokens": 40960, "devices": ["vulkan:0", "vulkan:1"]},
  "precision": {"requested": "auto", "declared": "f16", "effective": "f16", "devices": [{"device": "vulkan:0", "how": "...", "paths": "...", "effective": "f16"}]},
  "requests": {
    "now": {"active": 3, "queued": 0, "paused": 0},
    "limits": {"active": 16, "queued": 64},
    "since_start": {"finished": 912, "prompt_tokens": 481203, "generated_tokens": 90112}
  },
  "reuse": {
    "since_start": {"forks": 311, "tokens": 205112},
    "device": {"now": {"entries": 4, "state_checkpoints": 0}},
    "host": {"now": {"entries": 12, "bytes": 913047552, "limit_bytes": 17179869184, "allocated_bytes": 17179869184},
             "since_start": {"promotions": 40, "yielded_bytes": 0, "bytes_moved": 4093640704}},
    "disk": {"now": {"entries": 90, "bytes": 8011472896, "limit_bytes": 214748364800, "in_flight": 0, "ready": true, "writing": true},
             "since_start": {"hits": 7, "bytes_read": 612368384, "bytes_written": 9100574720, "waits": 7, "wait_ms": 412,
                             "errors": 0, "refused": 0, "dropped_for_cap": 0, "lost_before_written": 0}},
    "boundaries": {"now": {"entries": 14}, "since_start": {"hits": 21}},
    "misses": {"since_start": 1, "last": {"prompt": 222191, "reused": 0, "agreed": 221984, "limit": "state", "at": 0, "message": 71, "messages": 72, "role": "assistant"}},
    "scans": {"since_start": 5120}
  },
  "pressure": {"since_start": {"pauses": 0, "stalls": 0, "waits": 0, "recomputed_tokens": 0, "resumes_taking_history_back": 0}},
  "held_queues": {"since_start": [{"device": "rocm:0", "ms": 354}]},
  "reread": {"since_start": {"jobs": 55, "rows": 31040, "cancelled": 3, "handed": 2}},
  "drafting": {"sources": ["lookup", "embedded"], "since_start": {"drafted": 4096, "kept": 2780,
               "by_position": [{"position": 1, "drafted": 1024, "kept": 901}],
               "own_history": {"drafted": 512, "kept": 480},
               "by_source": [{"source": "proposer", "by_position": [[512, 421, 512]]}, {"source": "history 8-15", "by_position": [[120, 101, 120]]},
                             {"source": "history 16-31", "by_position": []}, {"source": "history 32-127", "by_position": []},
                             {"source": "history 128+", "by_position": [[392, 379, 392]]}]}},
  "passes": {"limit": 2, "in_flight": 1, "sampling_threads": 3}
}
```

`timing` appears beside `passes` only under `--timing`, with the keys it has now and `stage_idle` renamed `stage_idle_share` (a fraction per stage).
`drafting.sources` lists the `--drafter` sources in the order tried, as the flag spells them, and is empty with no drafter.
`drafting.since_start.by_position` counts drafts from all sources and is empty with drafting off.
`own_history` counts the subset supplied by a request's history ahead of a model drafter.
`by_source` separates the proposer from each range of history match lengths.
Each position lists drafts fed, kept and reached.
A verify reaches a position if it fed that draft and kept every earlier draft.
A longer history match can borrow a shorter match's estimate without adding any drafts to the counts ([Speculative decoding](SPECULATIVE.md), section 8).

### Where each old field goes

| Old | New | Source |
|---|---|---|
| `status` | `status` | constant |
| `model` | `server.model` | `Config::model_name` |
| `dtype` | `precision` | unchanged object, `Config::dtype` |
| `active`, `queued`, `paused` | `requests.now.active`, `.queued`, `.paused` | `Stats` |
| `donors` | `reuse.device.now.entries` | `Stats::donors` |
| `checkpoints` | `reuse.device.now.state_checkpoints` | `Stats::checkpoints` |
| `prefix_hits`, `prefix_tokens` | `reuse.since_start.forks`, `.tokens` | `Stats`; every admission that forked a shared history, whatever tier it came from, so they sit above the tiers |
| `host_donors`, `host_bytes` | `reuse.host.now.entries`, `.bytes` | `Stats` |
| `host_allocated`, `host_yielded` | `reuse.host.now.allocated_bytes`, `.since_start.yielded_bytes` | `Stats` |
| `host_hits`, `host_bytes_moved` | `reuse.host.since_start.promotions`, `.bytes_moved` | `Stats` |
| `boundaries`, `boundary_hits` | `reuse.boundaries.now.entries`, `.since_start.hits` | `Stats` |
| `disk_entries`, `disk_bytes` | `reuse.disk.now.entries`, `.bytes` | `Stats` |
| `disk_ready`, `disk_writing` | `reuse.disk.now.ready`, `.writing` | `Stats` |
| `disk_hits`, `disk_bytes_read`, `disk_bytes_written` | `reuse.disk.since_start.hits`, `.bytes_read`, `.bytes_written` | `Stats` |
| `disk_waits`, `disk_wait_ms`, `disk_errors` | `reuse.disk.since_start.waits`, `.wait_ms`, `.errors` | `Stats` |
| `disk_capped` | `reuse.disk.since_start.dropped_for_cap` | `Stats` |
| `disk_unproved` | `reuse.disk.now.unproved` | `Stats` |
| `disk_proved`, `disk_disproved` | `reuse.disk.since_start.proved`, `.disproved` | `Stats` |
| `lost_before_written` | `reuse.disk.since_start.lost_before_written` | `Stats` |
| `disk_refused` | `reuse.disk.since_start.refused` | `Stats` |
| `pauses`, `stalls`, `waits`, `recomputed`, `taken_back` | `pressure.since_start.pauses`, `.stalls`, `.waits`, `.recomputed_tokens`, `.resumes_taking_history_back` | `Stats` |
| `turns_without_memory` | `pressure.since_start.turns_without_memory` | `Stats` |
| `Backend::held_queues` | `held_queues.since_start[]`, the devices whose driver says | `Model` |
| `reprefills`, `reprefill_rows`, `reprefill_cancels` | `reread.since_start.jobs`, `.rows`, `.cancelled` | `Stats` |
| `reprefill_handed` | `reread.since_start.handed` | `Stats` |
| `drafted`, `kept` | `drafting.since_start.by_position[]` and their sums | `Stats` |
| `own_drafted`, `own_kept` | `drafting.since_start.own_history` | `Stats` |
| (new) | `drafting.since_start.by_source` | `Stats::by_source` |
| `passes`, `in_flight` | `passes.limit`, `passes.in_flight` | `Stats` |
| `timing` | `timing` | `Stats::timing` |

New, with where each comes from:

| New | Source |
|---|---|
| `server.version`, `server.numerics` | `build_id::version()` and the first 16 characters of `build_id::numerics()`, as `--version` prints them |
| `server.uptime_s` | seconds since the `Api` was made (`started_` is already kept) |
| `server.context_tokens` | `Model::context_length()`, the model file's context; `/v1/models` gives what a request may hold (`Scheduler::token_limit`) |
| `server.devices` | the names in `Config::dtype.devices` |
| `requests.limits.*` | `Config::max_seqs`, `Config::max_queue` |
| `requests.since_start.*` | three atomic counters in the scheduler, added where a client's request that was admitted ends: requests finished, prompt tokens, generated tokens; a re-read job (`reread`) is not counted |
| `reuse.host.now.limit_bytes` | the scheduler's `host_cap_` |
| `reuse.disk.now.limit_bytes` | the disk tier's `cap()` |
| `passes.sampling_threads` | `Stats::samplers`, already kept and not printed |
| `reuse.disk.now.in_flight` | `Stats::disk_in_flight`, already kept and not printed |

The new counters are plain reads and atomic increments; nothing in the scheduler's logic changes.

### Liveness

Chosen: a second route, `GET /v1/live`, answered from the HTTP layer without touching the scheduler, for a load balancer that polls often.
It returns `{"status": "ok"}` and nothing else; `active`, `paused` and `in_flight`, which the scheduler keeps in atomics (`active_count_`, `paused_count_`, `in_flight_`) that need no lock, could be added if a balancer wants more than a constant.
The ground for a route of its own is that a probe that must not wait on the scheduler should not share a path with one that does.
`/v1/health` takes the scheduler's lock, which the scheduler holds in admission and eviction, where it waits for the recorders to be quiet, and in the disk flush, so a health answer can wait up to a stage's time and a poll with a short timeout can fail on a healthy loaded server (`docs/src/server.md`).
`/v1/live` says the process and its listener are up and cannot tell a wedged scheduler; a monitor that must tell that polls `/v1/health` with a timeout longer than a stage.
The alternative is `GET /v1/health?brief`, one route and no new name, which returns only `status` before taking the lock; the HTTP layer already splits the query off the target, so it costs a comparison, but it shares a path with the call that waits.

### The help pages

The `serve` page is regrouped into Server, Limits, Prefix cache (the host and disk flags together), Speculative decoding and Execution, each flag one or two short lines with its default last, and three examples: one GPU, two GPUs with the disk cache kept, and drafting.
Internal words get a plain rendering that is still true: "passes in flight" becomes "batches the devices work on at once", "states a recurrent model keeps" becomes "saved conversation states for models with recurrent layers, so a follow-up turn skips re-reading its prompt", "routed layers" becomes "mixture-of-experts layers".
The `generate`, `chat` and `bench` pages keep their groups and gain the same shape where a group runs past about ten lines (Generation, Sampling, Drafting, Execution).
No flag is renamed, added or removed and no default changes; `tests/cli.py` reads every flag of every page, so a flag lost from a page fails it.

### What breaks

The flat names go in one change with their readers: `tools/server_load.py`, `tools/server_mix_check.py`, `tests/server.py`, `tests/qwen35.py`, `tests/drafters.py`, `tests/server_mix_tool.py`, `tests/common.py` (it reads only `status`) and the fields named in `docs/CLI.md`, `docs/design/DISK-TIER.md`, `docs/SPECULATIVE.md` and this file.
There is no copy of the old flat fields beside the new ones: two shapes would be two things to keep true, and the readers are all in this tree.
Recorded benchmark scripts under `docs/benchmarks/` read the old shape and are history.
A person or script outside the tree reading the old names must move, among them the operator's own readiness polls (`disk_ready` and `disk_writing` tell a restart that the disk tier is ready), which move in the same change; the release notes say so.
`tests/server_resume.cpp` reads the `Stats` struct and not the JSON, so it is unaffected while the struct keeps its fields.
