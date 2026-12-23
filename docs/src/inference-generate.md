# `src/inference/generate.hpp` - high-level inference drivers

High-level drivers built on the model + tokenizer. Namespace `infer`.

- `generate(model, tok, gp, rng, logits, emit = {}, drafting = nullptr) -> vector<uint32_t>`: sample
  autoregressively over `gp` (`infer::Sampling`) until the reply ends, which one `infer::Reply` ([reply](inference-reply.md)) decides from eos, the stop texts `gp.stop` and `gp.max_tokens`, as the server's scheduler does, `gp.max_tokens` cut to the rows the prompt leaves of `Model::positions`, and to the one token its logits hold where it leaves none; a model
  without an EOS id has no stop token, rather than stopping on token zero.
  With `gp.ignore_eos` the sampler never draws the EOS id (`infer::sample` over `Sampling`), so the reply runs to `gp.max_tokens` or a stop match.
  Returns generated ids
  (excluding eos, including a matched stop token). The optional synchronous callback receives decoded byte
  chunks before the next model step; a chunk may split a UTF-8 character.
  Callback consumers must copy retained text and incrementally decode bytes
  when they need complete Unicode characters. No callback means no text output.
  CLI callers own stdout, flushing and the final newline.
  Each token's text is delivered before the next step. A callback exception propagates
  without executing the next step; it does not define session recovery.
  A plain argmax decode (`plain_argmax`) on a model that feeds (`Model::feeds`) runs a pass ahead, with a drafter only through rounds known to be plain (`plain_next`: the proposer rests or a timed plain step is due, and no lookup can draft), the step before a round that may draft ending the chain (`step_ahead` without `more`): `Model::step_ahead` returns each id with the pass after it already recorded and fed that id on the device, so a token's text is delivered while the next step runs; no pass is recorded after the last id `gp.max_tokens` allows, and the reply's end abandons a pass ahead (`end_ahead`), as does a callback exception.
  Every token is fed but the one the reply ends on: an eos, the token that completes a stop text, or the last one `gp.max_tokens` allows, so the history the model holds afterwards is the same however the tokens came, and the same as the scheduler's.
  With `drafting` ([spec](inference-spec.md)) each round asks `spec::lookup_first` for the history's own continuation where the proposer stands behind lookup, else `spec::draft_length` how many drafts to take and the proposer for them, marks the history (`Model::mark`), feeds the last pick and the drafts in one pass of generated tokens (`Model::step(ids, n, argmax)`, asking for the rows' argmax alone where `infer::plain_argmax` holds), samples its rows through `infer::accept_ids` and retracts the history to what the run without drafts holds (`Model::retract`), the token the reply ends on retracted even where the verify fed it as a draft; where it drafts nothing or no mark is free it takes a single step. Where the proposer feeds the verify (`Proposer::feeds_verify`) the draft, the mark and the verify are one `Model::draft_verify`, which queues the verify behind the chain and reads the drafts after it, and the rows are accepted over the drafts inside the vocabulary. Each verify reports the drafts it fed and kept to the drafting's `spec::Record`, under the source that drafted them. The tokens, the draws and the history are those of the run without drafts, and text is delivered as each row is sampled, after the verify's pass.
  It delegates plain warmup/refresh, round timing (`observe`), rest/backoff and depth selection (`plan_one`) to `spec::DraftPolicy`, the same owner the server calls (docs/SPECULATIVE.md, section 3).

