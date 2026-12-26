# llmx health dashboard

A standalone, read-only view of an llmx server's `/v1/health` endpoint.
The Python standard library collects one shared sample every two seconds and
keeps up to one hour in memory. Browsers receive updates over a one-way
EventSource stream; opening another tab does not add another upstream sampler.
No inference request is sent. Browser updates are coalesced to at most once per
second, while the collector keeps its existing two-second default interval.
The [chat workspace](../chat_ui/README.md) embeds this same renderer and collector
behind its owner session. Both applications load `theme.css`; include that file
alongside `index.html`, `request_rates.js` and `server.py` when deploying the standalone dashboard.
The shared `request_rates.js` module owns counter-interval and request-rate
calculation for Monitor and Chat. It preserves gaps, resets and missing values.
Fresh visits default to a five-minute chart range; a saved range remains in
effect. The chart timeline advances continuously using elapsed browser time and
targets one configured collection interval of buffering. Actual lag varies
with initial history and sample delivery, so each chart uses a stable
"Delayed view" caption rather than claiming an exact delay. Samples retain
their measured timestamps. A known next point
is clipped beyond the chart edge until the timeline reaches its timestamp, so
the existing measured segment enters progressively without adding sample
values or changing rates. Hover and keyboard inspection cannot select a point
until it reaches the displayed timeline. Missing data and reset boundaries
remain gaps. A large timestamp gap or collector reset re-anchors the delayed
cursor near the latest observation instead of animating through a long stale
interval. Vertical scale changes ease over 250ms; this changes presentation only,
not sample values or timestamps, and respects reduced-motion preferences.
Pinned inspection stays tied to its selected sample as the timeline moves.
Motion stops while pausing, in hidden tabs, and when reduced motion is
requested; collector resets re-anchor to the new collector's timestamp.
Headline and per-request rates keep a reserved numeric width and two decimal
places to avoid shifting neighboring labels as values change.

## Run

From the repository root, with Python 3.12 or later:

```sh
python tools/health_dashboard/server.py --upstream http://127.0.0.1:8090/v1/health --host 127.0.0.1 --port 8182
```

Open `http://127.0.0.1:8182`. Use `--host` to select a trusted LAN address.
This separate tool has no browser authentication and exposes the same aggregate
operational data as the configured health endpoint. It does not expose prompts
or responses, modify llmx, or start a model.

For an authenticated upstream, add `--api-key-file /run/secrets/dashboard-key`.
The file holds one raw bearer key, not the server's key database. Restrict its
permissions to the account running the dashboard. It is read once before the
dashboard starts listening; restart the dashboard after replacing the key.
The file may contain at most 4096 bytes. Surrounding ASCII whitespace is removed;
the key must be nonempty printable ASCII without spaces or embedded newlines.
Invalid or unreadable files stop startup without printing their contents.

The collector sends the key only in the configured upstream request header.
It does not include it in browser data or follow redirects. Use HTTPS when the
upstream crosses an untrusted network. Supplying a key does not restrict access
to the dashboard itself; use the owner-authenticated chat companion or a
separately protected endpoint when those metrics must be private.

`--interval` selects 1 to 60 seconds between polls; `--history` selects at most
3,600 seconds of retained data. Data is lost when the dashboard restarts.
The stream sends the latest state on connect and resumes sample history from
the browser's last event cursor after a reconnect. The browser marks the view
stale while disconnected and retains its displayed history until the collector
reconnects. Each client waits on the shared collector notification; a slow
client cannot hold up collection, and there is no per-client polling loop.
Clients that advertise gzip receive the SSE stream as one incrementally flushed
gzip response; clients without gzip support keep the plain event stream.
One-second upstream polling remains an operator choice through `--interval 1`.
The local mock tests do not measure its load on a live inference server, so the
default remains two seconds and no zero-overhead claim is made.
The collector requests only the configured URL, refuses redirects, and uses
normal certificate validation for HTTPS. Runtime configuration uses flags.

## Runtime configuration

The Runtime configuration card shows the effective RoPE policy, factor, original context, attention scale, configured context and declared policy reported by the server. A forced configuration has a visible text label. Configured context is separate from request capacity and does not report available KV capacity. Older servers without RoPE metadata and incomplete payloads are shown as unavailable.

## Reading the charts

- With `requests.live.work`, prompt and output panels use its
  `prefilled_tokens` and `generated_tokens` counters for aggregate runtime rates.
  Prompt work excludes cache hits, background jobs and speculative work, but
  includes recovery re-prefill. Output counts tokens published to request
  channels, including the first and accepted speculative tokens. Older live
  APIs with `work.since_start` use the explicitly labeled collector-time
  aggregate fallback. The oldest APIs use completed-request counters, which
  advance at request completion and include cached prompt tokens. Missing live
  metrics remain unavailable. Lifetime totals beneath each rate panel follow
  that panel's counter; the selected-window summary continues to label
  completed-request counters separately.
- Both rate panels have independent scales. With `requests.live.work`, aggregate
  PP/TG and per-request PP/TG use cumulative counters from the same consecutive
  distinct runtime snapshots. Each rate is the counter change divided by the
  snapshots' actual elapsed time; per-request rates use those exact same
  endpoints and remain unavailable if either is missing or the request is
  absent in either endpoint. The dashboard does not interpolate or poll more
  often. A successful sample with zero active requests and valid work counters
  shows zero PP/TG throughput immediately, including when the runtime snapshot
  stops advancing. With healthy collection, the charts label this zero
  No active requests. While requests remain active, repeated snapshots briefly
  retain the last measured interval as stale in the headline and request cards,
  then become unavailable. Missing counters, resets and collector gaps remain
  unavailable, and stale or disconnected chart tails are shaded unavailable.
  Request capacity labels retained counts as the last sample when health goes stale and marks a frozen view as paused.
  A new per-request rate becomes available after two distinct
  snapshots. Old APIs retain the collector-time aggregate fallback, which can
  differ from per-request runtime rates. Long passes reveal prompt work only at
  retirement; zero output throughput does not establish that the device is
  idle. Collection remains shared, every two seconds by default, without
  per-token polling.
- When `requests.live` is present, the live-request cards show the capped
  request IDs, phase, elapsed time and prominent PP/TG rates. Expand a card's
  token-counter details for prompt/reused/prefilled/published counts.
  The count includes active, queued and paused requests. When it differs from the detailed snapshot,
  the panel identifies the displayed rows as coming from that snapshot.
  Rates use counter changes across consecutive distinct runtime samples and
  their `sample_elapsed_ms` timestamps, not browser poll timing. A new or reset
  request has unavailable rates until two distinct snapshots are available;
  unchanged counters across a fresh interval produce a real zero rate. A repeated
  runtime snapshot is shown as stale. The `prefill` phase means no output has
  been generated yet; it does not prove the scheduler is currently executing
  that request. The card list shows how many live requests the API omitted.
  Requests that start and finish between polls may not appear because the
  endpoint exposes current live rows, not completed request history. It contains
  no prompt text or token IDs.
- During image encoding, a live item may include `phase: "encode"` and an
  optional `image` object with one-based `index`, `count`, `rows`,
  `pieces_done` and `pieces_total`. The card shows the image number, row count
  and piece progress. A zero `pieces_total` is shown as "Waiting for encoder"
  without a percentage. Older servers and non-encoding phases need no image
  fields; text progress remains in `prefilled_tokens`.
- Rate values keep the same type and spacing as snapshots become stale or
  rates become unavailable. A separate status line labels the last measured
  value; unavailable values use `--`. Known zero rates stay at zero on the
  charts, including isolated observations. Missing counters, expired runtime
  snapshots, resets and collection gaps remain shaded gaps, with the reason
  beside the chart readout and in timeline inspection. Shading remains visible
  in history after collection recovers. An expired runtime snapshot with no
  active requests is labeled as such; an instantaneous active count does not
  establish a measured zero rate for the window.
- Active and reusable device KV tokens are separate reservations reported by
  llmx. They are not measured GPU memory usage; the endpoint has no GPU
  utilization, physical VRAM use or per-request latency distribution.
- Host payload, allocated storage and capacity are different quantities.
  Disk occupancy and transfer counters describe the cache tier.
- Draft acceptance, the service rule's pass counters and each stage's time split describe work since server start.
  Draft acceptance shows the kept / drafted lifetime counts even when no request
  is currently active. Zero observations show `No data`, missing counters show
  `Unavailable`, and zero kept tokens with a positive drafted count show `0%`.
  A selected chart range does not turn lifetime counters into interval totals.
- Draft-position acceptance uses kept / reached when the server reports source
  counters. A position is reached only when the earlier drafts were kept.
  The source selector shows the MTP head and lookup match-length groups, or
  their combined counts. A star and dimmed percentage mark fewer than 20 reached
  drafts, without changing the denominator. Zero reached drafts show `--`. The compact grid wraps positions into rows,
  with labels at row boundaries and every fifth position. Long grids scroll.
  Older servers without source counters show explicitly labeled kept / drafted.
  Blue bars show relative draft counts on a logarithmic scale. Select a position
  to pin its counts across updates. Escape dismisses it. Focus and chart scroll
  position survive refreshes, and changing source clears the pinned position.
- Missing metrics remain unavailable. Upstream failure keeps the last good
  snapshot with a stale indication. Server resets and counter decreases break
  derived rates instead of creating negative spikes.
- An HTTP 503 health body with `status: waiting` means the server is up and a
  device does not answer ([SERVER](../../docs/SERVER.md), A device that does not
  answer). The page names the device and the seconds waited, keeps the last good
  snapshot as stale and records the start and the end of the wait as events.
- A valid HTTP 503 health body with `status: starting` or `status: failed` is
  shown separately from operational telemetry. Startup records do not enter
  inference samples; the first ready sample after startup breaks rate windows.
  Model placement, lookup storage and RoPE show a waiting or failed-startup message until a ready response supplies their details.
  Phase progress appears only when byte totals are reported, and `bytes_per_s`
  is labeled as the phase average. A failed payload is current only while the
  health endpoint continues to return it; if the endpoint becomes unreachable,
  the dashboard returns to the last successful snapshot and marks it stale.

The dashboard groups requests, cache tiers, drafting, scheduling and recovery.
The searchable metrics explorer exposes the complete latest health document,
including fields introduced by newer server versions.

When `/v1/health` reports `experts` in `cache` or `homes` mode, the MoE expert
cache panel shows prompt copy avoidance and a decode hit estimate over recent
poll intervals beside the existing PP/TG rates, device expert coverage, host
read time, CPU time and expert bytes read per second. Decode `1 - pulled / picks`
is exact for one decoding request. With grouped decodes, one copied expert can
serve multiple picks. Prompt ratios describe copies avoided per pick rather than
a hit rate. A decode estimate below the display threshold of 90% raises a warning
to review `--kv-tokens` and expert slot allocation. Reset counters, missing
fields, poll gaps and intervals with no picks remain unavailable or idle rather
than creating negative rates or a false 100% hit rate. The card is hidden when
routed experts are absent or all experts are assigned to devices.

Run the focused rate-window regression with
`python -m unittest tools.health_dashboard.test_ui_rates`. When Chrome or Edge
is installed, it uses a local headless browser to execute the dashboard's rate
helpers with a 90-second bound per browser invocation; a timeout fails the test
and is not retried or skipped. Without Chrome or Edge, the browser check is
skipped. This adds no runtime dependency. The same check renders the full page
at desktop and narrow widths and compares live-card and chart geometry across
busy, zero, stale, expired, reset, missing-counter, recovery, startup, failure
and readiness states.

The model placement panel shows realized topology when `/v1/health` includes
`topology`: split mode, tensor width, layer stages and backend names. Expand
per-layer details for mixer/feed-forward placement and routed-expert streaming
eligibility; eligibility does not mean that streaming is active for the current
request. These are backend assignments, not inferred physical GPU numbers or
VRAM telemetry. Older runtimes without `topology` show placement as unavailable.
The dashboard does not infer placement from device count.

The Lookup storage card puts each table's storage location and Logical size first,
with its layer, format and row details below. The size is logical table bytes,
not measured host, device or file residency. It reads `topology.lookups`, when the server exposes it,
for each bounded table's layer, row count, packed row and logical table bytes
(row count times packed row size, not replicated allocation), storage
type, storage choice and layer-group members. `device` means the table is
resident in backend allocations, including host memory when a listed backend is
the CPU; it is not a VRAM measurement. `host` means the whole table is held in plain host memory and staged to the listed backends. `file` means rows are read from the
model-file source and staged to the listed backends. File mapping and successful
load do not show whether OS pages are resident or warm, so the card labels
residency unknown. Older health responses without lookup metadata show an
unavailable state; models with no bounded lookup tables say so explicitly.
These are static placement facts, not live lookup hit rates or I/O counters.

Hover a chart to inspect the same timestamp across all four charts. Click to
hold it, use the arrow keys to move it, or return to the latest sample. The
selected-window summary shows observed counter changes beside lifetime totals;
missing history, resets and recorded disconnects leave these changes unavailable.
Sample boundaries approximate the selected duration without extrapolation; the
tooltip gives their actual times and duration. Recorded collector events appear
as timeline markers.

The y-axis expands and contracts over 250 ms, with tick labels following the
same scale as the plotted samples. A new high may briefly extend beyond the
plot edge during expansion. This changes only chart mapping; rate values are
not interpolated.

Detailed cache, drafting and scheduling counters expand separately. The browser
remembers the range, panel choices and compact spacing when local storage is
available; storage restrictions do not prevent telemetry from working.
The drafting summary names the source types, with full paths in Draft source
details. Device precision details group devices with identical reported paths.
Stage timings show per-pass recording and completion times separately, with
lookup and reduction waits labeled as parts of recording time. These technical
details are collapsed initially and remain open across live updates when expanded.

## Verify

```sh
python -m unittest discover -s tools/health_dashboard -v
```

These local mock-endpoint tests do not need a model or contact production.
Collector checks cover optional key-file startup, malformed and oversized files,
bearer headers on ready and startup responses, rejected keys, redirect refusal
and absence of credentials from browser snapshots.
Browser checks cover desktop/mobile rendering, range selection, pause/resume,
metrics search, stale data and recovery. They are recorded at the feature
checkpoint; focused lookup-storage cases also cover empty, older-API and
incomplete metadata states. Expert cache fixtures check counter deltas, resets,
idle intervals, the single-request decode estimate, prompt copy avoidance,
per-card resident-plus-slot coverage and the low-estimate warning on desktop
and mobile.

The Python collector owns upstream polling, health-response validation, the shared
bounded sample/event history, and the small browser-facing history endpoint. It
also serves this static page; the browser draws charts and reads the snapshot.
A lean future option is to let the C++ server serve the same static page and
provide its health data directly. Static hosting alone would not replace the
collector's shared polling, bounded history and event tracking. Preserving that
behavior requires either a native shared collector in llmx, or browser-local
polling and history, which is per-tab and lost on reload. This is a design
option, not a current capability or planned rewrite.

## Identity

Chat and Monitor share the lowercase llmx wordmark in `tools/health_dashboard/`.
`logo.svg` contains outlined lettering, with no font dependency or gradients.
Both interfaces use it as a CSS mask with an accessible label, so the letters
follow the selected theme. `favicon.svg` uses the wordmark's x, from mxxm, on a flat
charcoal tile for the browser tab. In-page headers use the wordmark alone. `icon-192.png` and `icon-512.png` export the standalone icon at app sizes.
Both servers expose these fixed asset paths.
