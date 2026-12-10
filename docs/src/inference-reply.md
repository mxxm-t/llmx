# `src/inference/reply.hpp` - where a reply ends

One owner of a reply's end, read by `infer::generate` ([generate](inference-generate.md)) and by the server's scheduler (`Scheduler::draw`, [server](server.md)), so the CLI and the server end a reply on the same token for the same settings.
Namespace `infer`.

- `Reply(tok, sampling, tail = {})`: a reply under `sampling` (`infer::Sampling`, [sampler](inference-sampler.md)), reading its stop texts `stop` and its limit `max_tokens`.
  `tail` seeds the decoded window with the one a reply this one continues left (`tail()`), so the scheduler's continuation after a context shift (`Scheduler::carry_on`) reads a stop text on across the two parts.
- `take(id, count, emit = {}) -> End`: how the token `id`, drawn after `count` tokens of the reply, ends it.
  The checks run in the order eos, stop text, limit, so a stop text the last allowed token completes reports `stop`.
  `End::eos` is the end token, which the caller does not keep; with any other result the caller keeps `id`.
  `count` comes from the caller, since the scheduler's pauses and take-backs change the tokens a request holds.
  `emit` gets the token's text; no text is decoded where neither `emit` nor a stop text needs it.
- The stop texts are searched in a window of the decoded text, trimmed after each search to the longest stop text less one byte, since a stop that lies whole in the window would have ended the reply already; an empty stop text is never met.

The token a reply ends on, whatever ends it, is never fed on any path: `generate` neither steps on it nor keeps a pass ahead or a verify row that fed it, and the scheduler finishes the request after the pass that drew it.
So the history a reply leaves holds the prompt and every generated token but the last, and the `reply-end` test holds generate on the host, generate a pass ahead and the scheduler to that row by row.
