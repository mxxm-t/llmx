"""Focused, dependency-free checks for dashboard throughput windows."""

import html
import json
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


HTML_FILE = Path(__file__).resolve().with_name("index.html")
RATES_FILE = Path(__file__).resolve().with_name("request_rates.js")


def without_stream_start(source):
    marker = "connectStream();"
    if source.count(marker) != 1:
        raise AssertionError("expected exactly one dashboard stream startup")
    source = source.replace(marker, "")
    external = '<script src="/request_rates.js"></script>'
    if source.count(external) != 1:
        raise AssertionError("expected exactly one shared request rates script")
    return source.replace(external, "<script>" + RATES_FILE.read_text(encoding="utf-8") + "</script>")


CHROME_PATHS = (
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
)
CHROME_COMMANDS = ("google-chrome", "chromium", "chromium-browser", "chrome", "msedge")
FUNCTIONS = ("sampleIntervalRate", "sampleIntervalMeasurement", "workRateMeasurement", "runtimeSampleAge",
             "resetLiveRequestSample", "updateLiveRequests")
PRELUDE = ("const state = {interval: 2, liveRequests: {available: null, items: []}}; "
           "let fakePerformanceNow = 0; const performance = {now: () => fakePerformanceNow}; "
           "let liveRequestSample = null, liveRequestHistory = [], liveRequestUptime = null; "
           "function number(v) { return typeof v === 'number' && Number.isFinite(v); } "
           "const {consecutiveCounterRate, requestWindowRate} = globalThis.LLMXRates; "
           "function get(o, path) { return path.split('.').reduce((a,k)=>a&&typeof a==='object'?a[k]:undefined,o); }\n")
CASES = r"""
const outcomes = [];
function check(name, ok) { outcomes.push({name, ok: !!ok}); }
function sample(t, pp, tg, reset = false) {
  return {t, reset, metrics: {
    'requests.live.sample_elapsed_ms': t * 1000,
    'requests.live.work.prefilled_tokens': pp,
    'requests.live.work.generated_tokens': tg
  }};
}
const aggregate = [sample(10, 0, 0), sample(15, 512, 0), sample(20, 512, 512)];
check('burst PP uses the latest adjacent sample interval',
  Math.abs(sampleIntervalRate(aggregate, 2, 'requests.live.work.prefilled_tokens', 'requests.live.sample_elapsed_ms') - 0) < 0.001);
check('burst TG uses the latest adjacent sample interval',
  Math.abs(sampleIntervalRate(aggregate, 2, 'requests.live.work.generated_tokens', 'requests.live.sample_elapsed_ms') - 102.4) < 0.001);
const repeated = [...aggregate, {...sample(22, 512, 512), metrics: aggregate[2].metrics}];
check('duplicate snapshot preserves only a recent measured value',
  Math.abs(sampleIntervalRate(repeated, 3, 'requests.live.work.generated_tokens', 'requests.live.sample_elapsed_ms') - 102.4) < 0.001 &&
  runtimeSampleAge(repeated, 'requests.live.sample_elapsed_ms') === 2);
const oldSnapshot = sample(10, 0, 0);
const freshSnapshot = sample(32, 20, 20);
const gapBetweenOldPolls = [oldSnapshot, {...sample(30, 0, 0), metrics: oldSnapshot.metrics}, freshSnapshot];
check('a real collection gap within the prior snapshot interval invalidates the rate',
  sampleIntervalRate(gapBetweenOldPolls, 2, 'requests.live.work.generated_tokens', 'requests.live.sample_elapsed_ms') === null);
const continuousOldPolls = [oldSnapshot];
for (let t = 12; t <= 30; t += 2) continuousOldPolls.push({...sample(t, 0, 0), metrics: oldSnapshot.metrics});
continuousOldPolls.push(freshSnapshot);
check('continuous duplicate polls still recover on the next runtime snapshot',
  Math.abs(sampleIntervalRate(continuousOldPolls, continuousOldPolls.length - 1,
    'requests.live.work.generated_tokens', 'requests.live.sample_elapsed_ms') - 20 / 22) < 0.001);
check('old duplicate snapshot is unavailable',
  sampleIntervalRate([aggregate[2], {...aggregate[2], t: 40}], 1,
    'requests.live.work.generated_tokens', 'requests.live.sample_elapsed_ms') === null);
const idleBoot = {...sample(0, 0, 0), metrics: {...sample(0, 0, 0).metrics, 'requests.now.active': 0}};
check('idle startup with healthy counters is zero',
  workRateMeasurement([idleBoot], 0, 'requests.live.work.generated_tokens', 'requests.live.sample_elapsed_ms')?.rate === 0);
const activeSnapshot = {...sample(10, 100, 100), metrics: {...sample(10, 100, 100).metrics, 'requests.now.active': 1}};
const idleSnapshot = {...sample(12, 100, 100), metrics: {...activeSnapshot.metrics, 'requests.now.active': 0}};
const activeThenIdle = [activeSnapshot, idleSnapshot];
check('active to idle drops a held interval rate to zero immediately',
  workRateMeasurement(activeThenIdle, 1, 'requests.live.work.generated_tokens', 'requests.live.sample_elapsed_ms')?.rate === 0);
const finalRuntimeWork = [sample(10, 100, 100), {...sample(12, 150, 150), metrics: {...sample(12, 150, 150).metrics, 'requests.now.active': 0}}];
check('idle boundary keeps its just-measured runtime work interval',
  workRateMeasurement(finalRuntimeWork, 1, 'requests.live.work.generated_tokens', 'requests.live.sample_elapsed_ms')?.rate === 25);
const completedWork = (t, value, active) => ({t, reset: false, metrics: {
  'requests.since_start.generated_tokens': value, 'requests.now.active': active
}});
check('active-to-completed boundary preserves completed counter delta',
  workRateMeasurement([completedWork(10, 100, 1), completedWork(12, 150, 0)], 1,
    'requests.since_start.generated_tokens', null, false)?.rate === 25);
const idleMissingCounter = {...idleBoot, metrics: {...idleBoot.metrics, 'requests.live.work.generated_tokens': undefined}};
check('idle with a missing work counter stays unavailable',
  workRateMeasurement([idleMissingCounter], 0, 'requests.live.work.generated_tokens', 'requests.live.sample_elapsed_ms') === null);
const busyFrozen = [sample(10, 0, 0), sample(12, 100, 100), {...sample(14, 100, 100), metrics: {...sample(12, 100, 100).metrics, 'requests.now.active': 1}}];
check('active request keeps a recent frozen interval stale',
  workRateMeasurement(busyFrozen, 2, 'requests.live.work.generated_tokens', 'requests.live.sample_elapsed_ms')?.rate === 50);
const busyExpired = {...busyFrozen[2], t: 30};
check('active request rate expires after a frozen snapshot ages out',
  workRateMeasurement([...busyFrozen, busyExpired], 3, 'requests.live.work.generated_tokens', 'requests.live.sample_elapsed_ms') === null);
check('unchanged distinct samples are a real zero',
  sampleIntervalRate([aggregate[2], sample(30, 512, 512)], 1,
    'requests.live.work.generated_tokens', 'requests.live.sample_elapsed_ms') === 0);
check('collector gaps do not bridge aggregate windows',
  sampleIntervalRate([aggregate[0], {...aggregate[2], t: 40}], 1,
    'requests.live.work.generated_tokens', 'requests.live.sample_elapsed_ms') === null);
check('counter decreases invalidate an aggregate window',
  sampleIntervalRate([sample(10, 0, 0), sample(15, 600, 600), sample(20, 512, 512)], 2,
    'requests.live.work.generated_tokens', 'requests.live.sample_elapsed_ms') === null);
check('server resets invalidate an aggregate window',
  sampleIntervalRate([sample(10, 0, 0), sample(15, 0, 0, true), sample(20, 1, 1)], 2,
    'requests.live.work.generated_tokens', 'requests.live.sample_elapsed_ms') === null);
const request = (timestamp, pp, tg, observedAt, present = true) => ({timestamp, observedAt,
  items: new Map(present ? [['r-1', {prefilled_tokens: pp, published_tokens: tg}]] : [])});
const requestHistory = [request(10000, 0, 0, 10), request(15000, 512, 0, 15), request(20000, 512, 512, 20)];
check('first request sample is unavailable', requestWindowRate(requestHistory.slice(0, 1), 'r-1', 'prefilled_tokens', 2) === null);
check('request PP shares aggregate sample interval',
  Math.abs(requestWindowRate(requestHistory, 'r-1', 'prefilled_tokens', 2) - 0) < 0.001);
check('request TG shares aggregate sample interval',
  Math.abs(requestWindowRate(requestHistory, 'r-1', 'published_tokens', 2) - 102.4) < 0.001);
const boundarySamples = [sample(0, 0, 0), sample(2, 0, 0), sample(4, 100, 100), sample(6, 100, 100),
  sample(8, 100, 100), sample(10, 100, 100), sample(12, 200, 200)];
const boundaryWindow = sampleIntervalMeasurement(boundarySamples, 6,
  'requests.live.work.prefilled_tokens', 'requests.live.sample_elapsed_ms');
const sparseRequests = [request(0, 0, 0, 0), request(4000, 100, 100, 4), request(6000, 100, 100, 6),
  request(8000, 100, 100, 8), request(12000, 200, 200, 12)];
check('request without the exact previous aggregate endpoint is unavailable',
  requestWindowRate(sparseRequests, 'r-1', 'prefilled_tokens', 2, boundaryWindow) === null);
const alignedRequests = [request(0, 0, 0, 0), request(2000, 0, 0, 2), request(4000, 100, 100, 4),
  request(6000, 100, 100, 6), request(8000, 100, 100, 8), request(10000, 100, 100, 10),
  request(12000, 200, 200, 12)];
check('request and aggregate use identical selected endpoints',
  Math.abs(requestWindowRate(alignedRequests, 'r-1', 'prefilled_tokens', 2, boundaryWindow) - boundaryWindow.rate) < 0.001);
const shortAggregateWindow = sampleIntervalMeasurement([sample(0, 0, 0), sample(2, 10, 10)], 1,
  'requests.live.work.prefilled_tokens', 'requests.live.sample_elapsed_ms');
check('aligned request uses the consecutive interval without a warmup window',
  requestWindowRate([request(0, 0, 0, 0), request(2000, 10, 10, 2)], 'r-1', 'prefilled_tokens', 2,
    shortAggregateWindow) === shortAggregateWindow.rate);
resetLiveRequestSample();
updateLiveRequests(liveHealth(10000, 0, 0), null, true);
updateLiveRequests(liveHealth(15000, 512, 0), null, true);
updateLiveRequests(liveHealth(20000, 512, 512), null, true);
check('aligned mode stays unavailable when aggregate endpoints are unavailable',
  state.liveRequests.items[0].pp === null && state.liveRequests.items[0].tg === null);
resetLiveRequestSample();
for (const [seconds, value] of [[0, 0], [2, 0], [4, 100], [6, 100], [8, 100], [10, 100], [12, 200]]) {
  updateLiveRequests(liveHealth(seconds * 1000, value, value),
    {prefilled_tokens: boundaryWindow, generated_tokens: boundaryWindow}, true)
}
check('live request cards use exact aggregate window endpoints',
  Math.abs(state.liveRequests.items[0].pp - boundaryWindow.rate) < 0.001 &&
  Math.abs(state.liveRequests.items[0].tg - boundaryWindow.rate) < 0.001);
resetLiveRequestSample();
fakePerformanceNow = 0;
updateLiveRequests(liveHealth(10000, 0, 0));
for (let seconds = 2; seconds <= 20; seconds += 2) {
  fakePerformanceNow = seconds * 1000;
  updateLiveRequests(liveHealth(10000, 0, 0));
}
check('continuous duplicate polls remain in bounded request history', liveRequestHistory.length === 11);
fakePerformanceNow = 22000;
updateLiveRequests(liveHealth(30000, 100, 100), {
  prefilled_tokens: {startClock: 10000, endClock: 30000},
  generated_tokens: {startClock: 10000, endClock: 30000}
}, true);
check('request rates recover after a long unchanged runtime snapshot',
  state.liveRequests.items[0].pp === 5 && state.liveRequests.items[0].tg === 5);
resetLiveRequestSample();
fakePerformanceNow = 0;
updateLiveRequests(liveHealth(10000, 0, 0));
fakePerformanceNow = 2000;
updateLiveRequests(liveHealth(10000, 0, 0));
fakePerformanceNow = 20000;
updateLiveRequests(liveHealth(10000, 0, 0));
check('a real polling gap clears duplicate snapshot history', liveRequestHistory.length === 0);
fakePerformanceNow = 22000;
updateLiveRequests(liveHealth(30000, 100, 100), {
  prefilled_tokens: {startClock: 10000, endClock: 30000},
  generated_tokens: {startClock: 10000, endClock: 30000}
}, true);
check('rates do not bridge a real polling gap', state.liveRequests.items[0].pp === null && state.liveRequests.items[0].tg === null);
check('new request waits for a second distinct sample',
  requestWindowRate(requestHistory.slice(2), 'r-1', 'prefilled_tokens', 2) === null);
check('vanished request cannot bridge a missing row',
  requestWindowRate([request(10000, 0, 0, 10), request(15000, 0, 0, 15, false), request(20000, 10, 10, 20)],
    'r-1', 'prefilled_tokens', 2) === null);
check('request observation gaps invalidate the window',
  requestWindowRate([request(10000, 0, 0, 1), request(15000, 100, 100, 30)],
    'r-1', 'prefilled_tokens', 2) === null);
check('distinct unchanged request counters remain zero',
  requestWindowRate([request(10000, 0, 0, 1), request(15000, 0, 0, 2), request(20000, 0, 0, 3)],
    'r-1', 'published_tokens', 2) === 0);
function liveHealth(timestamp, pp, tg, id = 'r-1') {
  return {requests: {live: {sample_elapsed_ms: timestamp, limit: 64, total: id ? 1 : 0, omitted: 0,
    items: id ? [{id, phase: 'prefill', prompt_tokens: 500, reused_tokens: 0,
      prefilled_tokens: pp, published_tokens: tg, elapsed_ms: timestamp}] : []}}};
}
resetLiveRequestSample();
updateLiveRequests(liveHealth(10000, 0, 0));
check('live request UI waits for a second distinct sample', state.liveRequests.items[0].pp === null);
updateLiveRequests(liveHealth(15000, 512, 0));
updateLiveRequests(liveHealth(20000, 512, 512));
check('live request UI uses the same sample interval',
  state.liveRequests.items[0].pp === 0 && Math.abs(state.liveRequests.items[0].tg - 102.4) < 0.001);
updateLiveRequests(liveHealth(20000, 512, 512));
check('live request UI keeps last value with stale marker', state.liveRequests.stale && state.liveRequests.items[0].pp === 0);
liveRequestSample.observedAt -= 20;
updateLiveRequests(liveHealth(20000, 512, 512));
check('live request UI expires stale values', state.liveRequests.items[0].pp === null);
resetLiveRequestSample();
updateLiveRequests(liveHealth(1000, 0, 0));
liveRequestSample.observedAt -= 30;
updateLiveRequests(liveHealth(3000, 100, 100));
check('live request UI breaks rates across collector gaps', state.liveRequests.items[0].pp === null);
resetLiveRequestSample();
updateLiveRequests(liveHealth(1000, 0, 0));
updateLiveRequests(liveHealth(2000, 0, 0, null));
updateLiveRequests(liveHealth(3000, 100, 100));
check('live request UI breaks rates when an ID disappears', state.liveRequests.items[0].pp === null);
const legacy = [
  {t: 10, metrics: {'work.since_start.generated_tokens': 0}},
  {t: 15, metrics: {'work.since_start.generated_tokens': 0}},
  {t: 20, metrics: {'work.since_start.generated_tokens': 100}}
];
check('legacy live aggregate uses adjacent collector samples',
  Math.abs(sampleIntervalRate(legacy, 2, 'work.since_start.generated_tokens', null) - 20) < 0.001);
const legacyLong = [
  {t: 100, metrics: {'work.since_start.generated_tokens': 0}},
  {t: 110, metrics: {'work.since_start.generated_tokens': 100}},
  {t: 120, metrics: {'work.since_start.generated_tokens': 110}}
];
check('legacy rate uses consecutive collector samples',
  Math.abs(sampleIntervalRate(legacyLong, 2, 'work.since_start.generated_tokens', null) - 1) < 0.001);
globalThis.rateTestResults = outcomes;
"""

RENDER_CASES = r"""
const outcomes = [];
function check(name, ok) { outcomes.push({name, ok: !!ok}); }
const now = Math.floor(Date.now() / 1000);
const metric = 'requests.live.work.generated_tokens';
const clockField = 'requests.live.sample_elapsed_ms';
const sample = (t, value, reset = false) => ({t: now + t, reset, metrics: {
  [metric]: value, 'requests.live.work.prefilled_tokens': value, [clockField]: (100 + t) * 1000, 'requests.now.active': 1
}});
state.latest = {requests: {live: {sample_elapsed_ms: 110000, work: {prefilled_tokens: 100, generated_tokens: 100}}}};
state.lastSuccess = now;
state.ok = true;
state.received = true;
const item = {id: 'r-1', phase: 'generate', elapsed: 12345, pp: 10, tg: 10, prompt: 100, reused: 0, prefilled: 100, published: 100};
const measures = [];
for (const [name, samples, value, stale] of [
  ['busy', [sample(-10, 0), sample(0, 100)], 10, false],
  ['zero', [sample(-10, 0), sample(0, 0)], 0, false],
  ['stale', [sample(-12, 0), sample(-2, 100), {...sample(0, 100), metrics: sample(-2, 100).metrics}], 10, true],
  ['stale-zero', [sample(-12, 0), sample(-2, 0), {...sample(0, 0), metrics: sample(-2, 0).metrics}], 0, true],
  ['expired', [sample(-30, 0), sample(-20, 100), {...sample(0, 100), metrics: sample(-20, 100).metrics}], null, true],
  ['reset', [sample(-10, 100), sample(0, 0, true)], null, false],
  ['missing', [sample(-10, 0), sample(0, null)], null, false],
  ['recovery', [sample(-10, 100), sample(0, 200)], 10, false]
]) {
  state.samples = samples;
  state.liveRequests = {available: true, items: [{...item, pp: value, tg: value}], total: 1, omitted: 0, stale, sampleAgeMs: stale ? 2000 : 0};
  render();
  const row = document.querySelector('.live-request-row');
  const strong = row.querySelector('.live-request-rate strong');
  measures.push({name, boxes: [row, $('prompt-chart'), $('throughput-chart'), $('live-requests-card'), $('token-rate-note')].map(node => {
    const r = node.getBoundingClientRect(); return [r.x, r.y, r.width, r.height];
  }), font: getComputedStyle(strong).fontSize, color: getComputedStyle(strong).color});
  if (name === 'zero') check('zero readout has fixed precision', $('throughput-value').textContent === '0.00' && strong.textContent === '0.00');
  if (name === 'stale' || name === 'stale-zero') check(name + ' active repeated sample keeps its stale readout', $('throughput-at').textContent.startsWith('Stale / snapshot unchanged'));
  if (name === 'expired') check('expired gap reason is visible', $('throughput-at').textContent.includes('unchanged'));
  if (name === 'reset') check('reset gap reason is visible', $('throughput-at').textContent.includes('reset'));
  if (name === 'missing') check('missing counter reason is visible', $('throughput-at').textContent.includes('missing'));
}
check('live card and chart geometry stays fixed through rate states', measures.every(m => JSON.stringify(m.boxes) === JSON.stringify(measures[0].boxes)));
check('live rate type stays fixed through rate states', measures.every(m => m.font === measures[0].font));
check('stale rate retains measured color', measures[2].color === measures[0].color);
check('dashboard fits the viewport without horizontal overflow', document.documentElement.scrollWidth <= innerWidth);
const config = chartConfigurations.find(c => c.id === 'throughput');
renderChart([sample(-10, 0), sample(0, 0), sample(2, null)], now + 2, config, []);
check('isolated known zero has a visible chart marker', !!$('throughput-chart').querySelector('circle[data-sample-value="0"]'));
check('missing point is not drawn as zero', $('throughput-chart').querySelectorAll('circle[data-sample-value]').length === 1);
renderChart([sample(-12, 0), sample(-2, 0), sample(0, null), sample(2, 0), sample(12, 0)], now + 12, config, []);
const d = $('throughput-chart').querySelector('path').getAttribute('d');
check('missing data splits the path between known zeros', (d.match(/M/g) || []).length === 2);
check('recovered historical gap remains visibly shaded', !!$('throughput-chart').querySelector('rect[data-rate-gap]') && $('throughput-chart').textContent.includes('Shaded = unavailable'));
const idleStart = sample(-20, 100);
const idleLatest = {...idleStart, t: now, metrics: {...idleStart.metrics, 'requests.now.active': 0}};
renderChart([sample(-30, 0), idleStart, idleLatest], now, config, []);
check('idle frozen snapshot plots zero immediately', $('throughput-value').textContent === '0.00' && !!$('throughput-chart').querySelector('circle[data-sample-value="0"]'));
check('idle frozen snapshot explains its zero readout', $('throughput-at').textContent === 'No active requests');
chartViews.throughput.show(now);
check('inspecting an idle sample still labels its selected interval', $('throughput-at').textContent.startsWith('Selected interval ending'));
const missingIdle = {...idleLatest, metrics: {...idleLatest.metrics, [metric]: undefined}};
renderChart([idleStart, missingIdle], now, config, []);
check('idle sample with a missing counter remains a gap', $('throughput-value').textContent === '--' && $('throughput-at').textContent.includes('missing'));
const idleHealth = (t, seq) => ({seq, t, reset: false, metrics: {
  'requests.now.active': 0, 'requests.live.work.generated_tokens': 0,
  'requests.live.work.prefilled_tokens': 0, 'requests.live.sample_elapsed_ms': 100000
}});
state.latest = {requests: {now: {active: 0}, live: {sample_elapsed_ms: 100000, work: {generated_tokens: 0, prefilled_tokens: 0}}}};
state.samples = [idleHealth(now, 1)]; state.lastSuccess = now; state.ok = true; state.error = null; state.received = true;
state.startup = null; state.startupObservedAt = null; state.events = [];
render();
check('healthy idle startup headline is zero', $('token-rate').textContent === '0.00');
state.ok = false; state.error = 'Live stream disconnected'; render();
check('disconnect does not turn stale idle telemetry into zero', $('token-rate').textContent === '--');
state.ok = true; state.error = null; state.lastSuccess = now + 2; state.samples = [idleHealth(now, 1), idleHealth(now + 2, 2)]; render();
check('reconnect restores zero from a fresh idle sample', $('token-rate').textContent === '0.00');
check('both throughput charts label fresh idle on reconnect', ['prompt', 'throughput'].every(id => $(id + '-at').textContent === 'No active requests'));
renderChart([idleHealth(now, 1)], now, config, [], {end: now + 10, animate: false}, false);
const disconnectGap = $('throughput-chart').querySelector('rect[data-rate-gap]');
check('disconnected chart tail is shaded unavailable', !!disconnectGap && disconnectGap.querySelector('title').textContent === 'Telemetry stale or disconnected' && $('throughput-at').textContent === 'Telemetry stale or disconnected');
renderChart([idleHealth(now, 1)], now, config, [], {end: now + 10, animate: false}, true);
check('healthy idle chart has no unavailable tail', !$('throughput-chart').querySelector('rect[data-rate-gap]'));
renderLookupStorage({topology: {devices: [{index: 0, name: 'CPU'}], lookups: [
  {layer: 2, rows: 10, row_bytes: 128, bytes: 1280, type: 'Q4_K', storage: 'device', members: [0]}
]}});
check('resident lookup names backend allocation without calling it VRAM', $('lookup-storage-view').textContent.includes('Stored in backend allocation(s): CPU'));
check('lookup table bytes are labeled as logical size', $('lookup-storage-view').querySelector('.lookup-size').firstChild.textContent === '1.3 KiB' && $('lookup-storage-view').querySelector('.lookup-size').textContent.includes('Logical size') && $('lookup-storage-view').textContent.includes('Layer 3 / Q4_K'));
renderLookupStorage({topology: {devices: [{index: 0, name: 'CPU'}], lookups: [
  {layer: 2, rows: 10, row_bytes: 128, bytes: 1280, type: 'Q4_K', storage: 'file', members: [0]}
]}});
check('file lookup reports unknown physical page residency and upload target', $('lookup-storage-view').querySelector('.lookup-item-head strong').textContent === 'File-backed' && document.querySelector('.lookup-note').textContent.includes('File page residency is unknown.') && $('lookup-storage-view').textContent.includes('Row upload backends: CPU'));
renderLookupStorage({topology: {devices: [{index: 0, name: 'CPU'}], lookups: [
  {layer: 2, rows: 10, row_bytes: 128, bytes: 1280, type: 'Q4_K', storage: 'host', members: [0]}
]}});
check('host lookup labels host memory and upload target', $('lookup-storage-view').querySelector('.lookup-item-head strong').textContent === 'Host memory' && $('lookup-storage-view').textContent.includes('Held in host memory; row upload backends: CPU'));
renderLookupStorage({topology: {devices: [{index: 0, name: 'CPU'}], lookups: []}});
check('model without bounded lookups has an explicit empty state', $('lookup-storage-view').textContent.includes('No bounded lookup tables'));
renderLookupStorage({topology: {devices: [{index: 0, name: 'CPU'}]}});
check('older health topology without lookup metadata is unavailable', $('lookup-storage-view').textContent.includes('unavailable from this server version'));
renderLookupStorage({topology: {devices: [{index: 0, name: 'CPU'}], lookups: [
  {layer: 2, type: '', storage: 'file', members: [0]}
]}});
check('incomplete lookup fields stay unavailable without invented rates', $('lookup-storage-view').textContent.includes('Unavailable') && !$('lookup-storage-view').textContent.includes('0%') && !$('lookup-storage-view').textContent.includes('???'));
globalThis.rateTestResults = outcomes;
globalThis.layoutMeasurements = measures;
"""


def function_source(source, name):
    match = re.search(r"\bfunction\s+" + re.escape(name) + r"\s*\([^)]*\)\s*\{", source)
    if not match:
        raise AssertionError("missing JavaScript helper: " + name)
    start = match.start()
    depth = 0
    quote = None
    escaped = False
    for index in range(match.end() - 1, len(source)):
        char = source[index]
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
            continue
        if char in "'\"`":
            quote = char
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return source[start:index + 1]
    raise AssertionError("unterminated JavaScript helper: " + name)


class DashboardRateWindowTests(unittest.TestCase):
    def test_drafting_lifetime_and_empty_states(self):
        source = without_stream_start(HTML_FILE.read_text(encoding="utf-8"))
        cases = r"""
const outcomes = [];
function check(name, ok) { outcomes.push({name, ok: !!ok}); }
state.lastSuccess = Math.floor(Date.now() / 1000);
state.ok = true;
state.received = true;
$('draft-details').open = true;
const boxes = [];
for (const [name, drafted, kept, expected] of [
  ['idle lifetime', 6, 2, '33.3'], ['no observations', 0, 0, 'No data'],
  ['missing counters', undefined, undefined, 'Unavailable'], ['measured zero', 6, 0, '0'],
  ['recovery', 6, 2, '33.3']
]) {
  state.latest = {requests: {now: {active: 0}}, drafting: {since_start: {
    drafted, kept, by_position: [{position: 1, drafted, kept}], own_history: {drafted, kept}
  }}};
  state.samples = [];
  render();
  check(name + ' readout', $('acceptance').textContent === expected);
  check(name + ' percent unit', !!$('acceptance-unit') && $('acceptance-unit').hidden === !(drafted > 0));
  check(name + ' lifetime basis', !!$('acceptance-basis') && $('acceptance-basis').textContent ===
    (drafted > 0 ? kept + ' kept / ' + drafted + ' drafted since start' : 'Lifetime acceptance since start'));
  check(name + ' position state', drafted > 0 ?
    $('positions').querySelector('.position-pct').textContent === (kept === 0 ? '0%' : '33%') :
    $('positions').textContent.includes('No position data available'));
  check(name + ' own-history state', drafted > 0 ?
    $('own-history-chart').textContent.includes(kept === 0 ? '0%' : '33.3%') :
    $('own-history-chart').textContent.includes('No own-history data available'));
  const r = $('acceptance').closest('.acceptance').getBoundingClientRect();
  boxes.push([r.x, r.y, r.width, r.height]);
}
check('drafting geometry stable', boxes.every(b => JSON.stringify(b) === JSON.stringify(boxes[0])));
check('actual viewport', innerWidth === TEST_WIDTH);
check('responsive overflow', document.documentElement.scrollWidth <= innerWidth);
globalThis.rateTestResults = outcomes;
document.querySelector('#rate-test-results').textContent = JSON.stringify(outcomes);
"""
        for width in (1440, 390):
            with self.subTest(width=width):
                script = cases.replace("TEST_WIDTH", str(width))
                document = source.replace("</body>", "<div hidden><pre id='rate-test-results'></pre></div><script>" + script + "</script></body>")
                wrapper = ("<!doctype html><html><body style='margin:0'><iframe style='border:0;width:" + str(width) +
                           "px;height:1100px' srcdoc=\"" + html.escape(document, quote=True) +
                           "\" onload=\"document.querySelector('pre').textContent=this.contentDocument.querySelector('pre').textContent\"></iframe>"
                           "<div hidden><pre id='rate-test-results'></pre></div></body></html>")
                self.assertEqual(len(self.run_browser(wrapper)), 28)

    def test_draft_position_inspection_survives_refresh(self):
        source = without_stream_start(HTML_FILE.read_text(encoding="utf-8"))
        cases = r"""
const outcomes = [];
function check(name, ok) { outcomes.push({name, ok: !!ok}); }
try {
  const raw = {drafting: {since_start: {by_source: [
    {source: 'proposer', by_position: [[100, 40, 50], [50, 2, 4], [20, 0, 0]]},
    {source: 'history 8-15', by_position: [[100, 10, 20]]}
  ]}}};
  $('draft-details').open = true;
  positionSource = 'proposer';
  drawPositions(raw);
  const cells = () => [...$('positions').querySelectorAll('.position')];
  check('ordinary denominator is reached', cells()[0].getAttribute('aria-label').includes('40 of 50 reached'));
  check('small sample keeps reached denominator', cells()[1].getAttribute('aria-label').includes('2 of 4 reached'));
  check('unreached is unavailable', cells()[2].textContent.includes('--'));
  check('low sample has visible marker', cells()[1].textContent.includes('*'));
  cells()[1].focus();
  cells()[1].click();
  raw.drafting.since_start.by_source[0].by_position[1] = [55, 3, 5];
  drawPositions(raw);
  check('focused position survives refresh', document.activeElement === cells()[1]);
  check('pinned tooltip survives refresh', $('positions').querySelector('.tooltip').style.display === 'block');
  check('pinned tooltip gets fresh counters', $('positions').querySelector('.tooltip').textContent.includes('60%'));
  cells()[1].dispatchEvent(new KeyboardEvent('keydown', {key:'Escape', bubbles:true}));
  check('escape dismisses inspection', $('positions').querySelector('.tooltip').style.display === 'none');
  drawPositions(raw);
  check('escape stays dismissed on refresh', $('positions').querySelector('.tooltip').style.display !== 'block');
  const switcher = $('position-sources').querySelector('[data-source="all"]');
  check('source target height', switcher.getBoundingClientRect().height >= 18);
  check('position label readable', parseFloat(getComputedStyle(cells()[0].querySelector('.position-label')).fontSize) >= 9);
  positionSource = 'all';
  drawPositions(raw);
  check('all source uses summed reached', cells()[0].getAttribute('aria-label').includes('50 of 70 reached'));
  drawPositions({drafting:{since_start:{by_position:[{position:1,drafted:10,kept:2}]}}});
  check('legacy basis is explicit', $('positions').textContent.includes('kept / drafted'));
  check('no horizontal overflow', document.documentElement.scrollWidth <= innerWidth);
} catch (error) { check('unexpected JavaScript error: ' + error.message, false); }
document.querySelector('#rate-test-results').textContent = JSON.stringify(outcomes);
"""
        for width in (1440, 390):
            with self.subTest(width=width):
                document = source.replace("</body>", "<pre hidden id='rate-test-results'></pre><script>" + cases + "</script></body>")
                self.assertEqual(len(self.run_browser(document, width)), 14)

    def run_browser(self, document, width=1440):
        browser = next((str(path) for path in CHROME_PATHS if path.is_file()), None)
        if browser is None:
            browser = next((shutil.which(command) for command in CHROME_COMMANDS if shutil.which(command)), None)
        if browser is None:
            self.skipTest("Chrome/Edge is required for the focused JavaScript check")
        with tempfile.TemporaryDirectory(prefix="llmx-dashboard-rates-") as temp:
            page = Path(temp) / "rates.html"
            profile = Path(temp) / "profile"
            page.write_text(document, encoding="utf-8", newline="")
            result = subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-first-run",
                                     "--disable-background-networking", "--no-sandbox", "--window-size=" + str(width) + ",1200",
                                     "--user-data-dir=" + str(profile), "--dump-dom", page.as_uri()],
                                    capture_output=True, text=True, timeout=90, check=True)
        match = re.search(r"<pre\b[^>]*\bid=[\"']rate-test-results[\"'][^>]*>(.*?)</pre>", result.stdout, re.S)
        self.assertIsNotNone(match, "browser did not return JavaScript results")
        outcomes = json.loads(html.unescape(match.group(1)))
        failed = [item["name"] for item in outcomes if not item["ok"]]
        self.assertEqual(failed, [], "failed browser assertions: " + ", ".join(failed))
        return outcomes

    def test_rendered_rate_geometry_and_zero_gaps(self):
        source = HTML_FILE.read_text(encoding="utf-8")
        source = without_stream_start(source)
        results = ("<pre id='rate-test-results'></pre><script>" + RENDER_CASES +
                   "\ndocument.querySelector('#rate-test-results').textContent = JSON.stringify(globalThis.rateTestResults);</script>")
        document = source.replace("</body>", results + "</body>")
        for width in (1440, 390):
            with self.subTest(width=width):
                self.assertEqual(len(self.run_browser(document, width)), 31)

    def test_rope_configuration_display(self):
        source = without_stream_start(HTML_FILE.read_text(encoding="utf-8"))
        cases = r"""
const outcomes = [];
function check(name, ok) { outcomes.push({name, ok: !!ok}); }
const fields = () => $('rope-fields').textContent;
renderMetadata({server: {model: 'tiny-model', context_tokens: 4096}});
check('legacy server reports unavailable RoPE details', $('rope-summary').textContent.includes('unavailable from this server version'));
check('legacy metadata remains visible', $('metadata').textContent.includes('tiny-model'));
check('legacy view has no stale forced note', !$('rope-forced-note'));
renderMetadata({rope: {type: 'none', context: 4096, forced: false, declared: {type: 'yarn', factor: 4, original: 2048}}});
check('effective none is shown as unscaled', $('rope-summary').textContent === 'Unscaled');
check('declared YaRN is kept separate from effective policy', fields().includes('Unscaled') && fields().includes('YaRN, factor 4, original context 2,048'));
check('none state omits unavailable scale and original context', !fields().includes('Attention scale') && !fields().includes('Original context'));
check('configured context label is concise', fields().includes('Configured context'));
check('declared YaRN state fits the viewport', document.documentElement.scrollWidth <= innerWidth);
renderMetadata({rope: {type: 'yarn', factor: 4, original: 262144, attention_factor: 1.1386294,
  context: 1048576, forced: true, declared: {type: 'none'}, requested: {factor: 99}}});
check('effective YaRN values are shown', $('rope-summary').textContent.includes('YaRN, factor 4') &&
  fields().includes('Factor4') && fields().includes('262,144 tokens') && fields().includes('1.138629'));
check('forced status is visible and explained', $('rope-summary').textContent.includes('Forced') &&
  $('rope-forced-note').textContent.includes('forced RoPE configuration'));
check('configured context is labeled without claiming KV capacity', fields().includes('1,048,576 tokens') &&
  $('rope-capacity-note').textContent.includes('Available request capacity can be lower.'));
check('forced YaRN display fits the viewport', document.documentElement.scrollWidth <= innerWidth);
check('requested policy is not shown as effective', !fields().includes('99'));
check('declared unscaled policy is shown', fields().includes('Unscaled'));
renderMetadata({rope: {type: 'yarn', factor: NaN, original: Infinity, attention_factor: 1,
  context: 1024, forced: false, declared: {type: 'yarn', factor: 4, original: 2048}}});
check('malformed effective numbers have a clear unavailable state', $('rope-summary').textContent.includes('incomplete or malformed'));
check('malformed numbers never leak into rendered text', !$('rope-details').textContent.includes('NaN') && !$('rope-details').textContent.includes('Infinity'));
renderMetadata({rope: {type: 'yarn', factor: 4, original: 2048, context: 4096, forced: false, declared: {type: 'none'}}});
check('missing attention scale does not fabricate a YaRN display', $('rope-summary').textContent.includes('incomplete or malformed'));
renderMetadata({rope: {type: 'yarn', factor: 4, original: 2048.5, attention_factor: 1, context: 4096,
  forced: false, declared: {type: 'none'}}});
check('fractional original context is rejected', $('rope-summary').textContent.includes('incomplete or malformed'));
renderMetadata({rope: {type: 'yarn', factor: 4, original: 2048, attention_factor: 1, context: 4096.5,
  forced: false, declared: {type: 'none'}}});
check('fractional configured context stays unavailable', fields().includes('Configured contextUnavailable') && $('rope-capacity-note').hidden);
renderMetadata({rope: []});
check('malformed object has an explicit unavailable state', $('rope-summary').textContent.includes('configuration is malformed'));
renderMetadata({server: {model: 'tiny-model'}});
check('reset from forced YaRN to legacy removes badge and note', !$('rope-summary').textContent.includes('Forced') &&
  !$('rope-forced-note') && $('rope-capacity-note').hidden);
check('viewport width ' + innerWidth + ' expected ' + TEST_WIDTH, innerWidth === TEST_WIDTH);
const cardRect = $('rope-details').closest('.card.pad').getBoundingClientRect();
check('card fits document client width ' + document.documentElement.clientWidth,
  cardRect.left >= 0 && cardRect.right <= document.documentElement.clientWidth);
check('responsive layout has no horizontal overflow', document.documentElement.scrollWidth <= innerWidth);
globalThis.rateTestResults = outcomes;
document.querySelector('#rate-test-results').textContent = JSON.stringify(outcomes);
"""
        for width in (1440, 390):
            with self.subTest(width=width):
                script = cases.replace("TEST_WIDTH", str(width))
                inner = source.replace("</body>", "<pre hidden id='rate-test-results'></pre><script>" + script + "</script></body>")
                document = ("<!doctype html><html><body style='margin:0'><iframe style='border:0;width:" +
                            str(width) + "px;height:1200px' srcdoc=\"" + html.escape(inner, quote=True) +
                            "\" onload=\"document.getElementById('rate-test-results').textContent="
                            "this.contentDocument.getElementById('rate-test-results').textContent\"></iframe>"
                            "<pre hidden id='rate-test-results'></pre></body></html>")
                browser_width = max(800, width + 100)
                self.assertEqual(len(self.run_browser(document, browser_width)), 24)

    def test_live_chart_cursor_stays_continuous_across_samples(self):
        source = without_stream_start(HTML_FILE.read_text(encoding="utf-8"))
        cases = r"""
const outcomes = [];
function check(name, ok) { outcomes.push({name, ok: !!ok}); }
function close(a, b) { return Math.abs(a - b) < 0.001; }
const originalMatchMedia = window.matchMedia;
const originalHidden = Object.getOwnPropertyDescriptor(document, 'hidden');
window.matchMedia = () => ({matches: false});
Object.defineProperty(document, 'hidden', {configurable: true, value: false});
check('no-preference chart window is five minutes', state.range === 300);
for (const [range, width] of [[300, 424], [60, 324]]) {
  const left = 49, right = 14, plotWidth = width - left - right;
  const previousEnd = 100;
  const nextFrameEnd = chartCursorEnd(previousEnd, 0, 2000);
  const oldPointAtPreviousEnd = chartX(99, previousEnd, range, width, left, right);
  const oldPointAtNextEnd = chartX(99, nextFrameEnd, range, width, left, right);
  check(range + 's chart moves by exact elapsed-time pixels',
    close(oldPointAtNextEnd, oldPointAtPreviousEnd - 2 * plotWidth / range));
  const reanchoredPoint = chartX(99, nextFrameEnd, range, width, left, right);
  check(range + 's full redraw preserves existing sample position', close(oldPointAtNextEnd, reanchoredPoint));
  const delayedClock = chartCursorEnd(previousEnd, 0, 2050);
  check(range + 's delayed collector sample never moves cursor backwards', delayedClock >= nextFrameEnd);
  check(range + 's jittered sample timestamps do not reanchor display cursor',
    close(chartX(99, delayedClock, range, width, left, right),
      chartX(99, chartCursorEnd(previousEnd, 0, 2050), range, width, left, right)));
}
state.collector = 'drift-test';
state.seq = 0;
chartTimeline = {collector: state.collector, end: 100, startedAt: 0, seq: 0};
chartVisualEnd = 100;
for (let i = 1; i <= 1000; i++) {
  chartMotionFor({lastSuccess: 100 + i / 1000, samples: [], events: []}, i * 17);
}
check('1,000 render-time cursor refreshes preserve the original monotonic anchor',
  close(chartVisualEnd, 117) && chartTimeline.startedAt === 0 && close(chartTimeline.end, 100));
state.seq = 1;
let jumped = chartMotionFor({lastSuccess: 120, samples: [], events: []}, 2000);
check('large forward timestamp jumps snap to the delayed cursor without long catch-up', close(jumped.end, 118));
stopChartMotion();
state.collector = 'cursor-test';
state.seq = 1;
state.paused = false;
state.chartPausedEnd = null;
chartTimeline = {collector: 'cursor-test', end: 100, startedAt: 0, seq: 0};
chartVisualEnd = 100;
let motion = chartMotionFor({lastSuccess: 102, samples: [], events: []}, 2000);
check('visible fresh sample animates on the elapsed clock', motion.animate && close(motion.end, 102));
const sameSequence = chartMotionFor({lastSuccess: 102, samples: [], events: []}, 2100);
check('same-sequence redraw carries motion without reanchoring', sameSequence.animate &&
  close(sameSequence.end, 102.1) && chartTimeline.startedAt === 0);
state.seq = 2;
inspection.time = 100;
motion = chartMotionFor({lastSuccess: 104, samples: [], events: []}, 4000);
check('timeline inspection leaves motion on the measured clock', motion.animate && close(motion.end, 104));
inspection.time = null;
state.paused = true;
state.chartPausedEnd = motion.end;
motion = chartMotionFor({lastSuccess: 106, samples: [], events: []}, 5000);
check('paused inspection freezes the display cursor', !motion.animate && close(motion.end, 104));
state.paused = false;
state.chartPausedEnd = null;
window.matchMedia = () => ({matches: true});
motion = chartMotionFor({lastSuccess: 107, samples: [], events: []}, 6000);
check('reduced motion disables frame scrolling', !motion.animate);
window.matchMedia = () => ({matches: false});
state.collector = 'restarted-collector';
motion = chartMotionFor({lastSuccess: 50, samples: [], events: []}, 7000);
check('collector restart resets to its own delayed timeline', close(motion.end, 48) && motion.animate);
Object.defineProperty(document, 'hidden', {configurable: true, value: true});
motion = chartMotionFor({lastSuccess: 51, samples: [], events: []}, 8000);
check('hidden tab disables frame scrolling', !motion.animate);
if (originalHidden) Object.defineProperty(document, 'hidden', originalHidden);
else delete document.hidden;
window.matchMedia = originalMatchMedia;
state.samples = [2, 12, 22, 32, 33].map((t, i) => ({t, reset: false, metrics: {
  'requests.since_start.generated_tokens': i * 10
}}));
state.interval = 2;
const config = chartConfigurations.find(c => c.id === 'throughput');
config.fields = ['requests.since_start.generated_tokens'];
config.clockField = null;
config.mode = 'completed';
renderChart(state.samples, 32, config, [], {end: 32, animate: false});
const plotMotion = [...$('throughput-chart').querySelectorAll('[data-chart-motion]')][1];
const futurePath = plotMotion.querySelector('path').getAttribute('d');
const vertices = (futurePath.match(/[ML]/g) || []).length;
const lastX = Number(futurePath.match(/[ML]([0-9.]+),/g).at(-1).match(/[ML]([0-9.]+),/)[1]);
check('known future timestamp stays clipped until it naturally enters the window', vertices === 4 && lastX > 386);
check('actual sample history is retained without synthetic points', state.samples.length === 5);
globalThis.rateTestResults = outcomes;
document.querySelector('#rate-test-results').textContent = JSON.stringify(outcomes);
"""
        document = source.replace("</body>", "<pre id='rate-test-results'></pre><script>" + cases + "</script></body>")
        for width in (1440, 390):
            with self.subTest(width=width):
                self.assertEqual(len(self.run_browser(document, width)), 20)

    def test_chart_scale_contracts_smoothly_without_changing_samples(self):
        source = without_stream_start(HTML_FILE.read_text(encoding="utf-8"))
        cases = r"""
const outcomes = [];
function check(name, ok) { outcomes.push({name, ok: !!ok}); }
function close(a, b, epsilon = 0.02) { return Math.abs(a - b) < epsilon; }
const result = document.createElement('pre');
result.id = 'rate-test-results';
document.body.prepend(result);
try {
const originalMatchMedia = window.matchMedia;
const originalHidden = Object.getOwnPropertyDescriptor(document, 'hidden');
window.matchMedia = () => ({matches: false});
Object.defineProperty(document, 'hidden', {configurable: true, value: false});
state.paused = false;
state.collector = 'scale-test';
state.range = 60;
state.interval = 2;
const scaleHost = document.createElement('div');
scaleHost.id = 'scale-test-chart';
scaleHost.style.cssText = 'width:min(420px,100%);height:215px';
document.body.append(scaleHost);
for (const suffix of ['summary','value','at']) {
  const node = document.createElement('div');
  node.id = 'scale-test-' + suffix;
  document.body.append(node);
}
const config = {id:'scale-test', labels:['rate','isolated'], colors:['#7ed6cf','#f1c777'], unit:'tok/s', format:fmt,
  values:(samples, i) => [samples[i].value, i === 0 ? 17 : null], note:'scale test'};
const sample = (t, value) => ({t, value, reset:false, metrics:{}});
renderChart([sample(-59,100), sample(-30,50), sample(-1,40)], 0, config, [], {end:0,animate:false});
renderChart([sample(-30,50), sample(-1,40)], 2, config, [], {end:2,animate:true});
const host = $('scale-test-chart');
let group = host.querySelector('[data-chart-y-scale]');
let entry = [...chartScaleNodes].find(item => item.group === group);
const pair = index => [...entry.group.querySelectorAll('path')].at(-1).getAttribute('d')
  .match(/[ML]([0-9.]+),([0-9.]+)/g)[index].match(/[ML]([0-9.]+),([0-9.]+)/).slice(1).map(Number);
const yAt = (index, now) => {
  updateChartScaleNode(entry, now);
  const [x, y] = pair(index);
  const ratio = Number(group.getAttribute('transform').match(/scale\(1 ([^)]+)\)/)?.[1] || 1);
  return {x, y:entry.bottom + (y - entry.bottom) * ratio, cap:chartScaleValue(entry.scale, now)};
};
const labelsMatch = now => {
  updateChartScaleNode(entry, now);
  return entry.labels.every((label, i) => label.textContent === fmt(chartScaleValue(entry.scale, now) * (1 - i / 3)) &&
    close(Number(label.getAttribute('y')) - 3, entry.top + i * entry.height / 3));
};
const start = entry.scale.startedAt;
const atStart = yAt(0, start);
const atMiddle = yAt(0, start + 125);
const carriedCap = chartScaleValue(entry.scale, start + 125);
const contractionY = [];
for (let t = 0; t <= 250; t += 16) contractionY.push(yAt(0, start + Math.min(t, 250)).y);
contractionY.push(yAt(0, start + 250).y);
const contractionFrameMaxPx = Math.max(...contractionY.slice(1).map((value, i) => Math.abs(value - contractionY[i])));
const contractionImmediatePx = Math.abs(yAt(0, start + 250).y - atStart.y);
const carriedStart = entry.scale.startedAt;
const originalNow = performance.now;
Object.defineProperty(performance, 'now', {configurable:true, value:() => start + 125});
chartScaleNodes.clear();
renderChart([sample(-30,50), sample(-1,40)], 2, config, [], {end:2,animate:true});
entry = [...chartScaleNodes].find(item => item.group === $('scale-test-chart').querySelector('[data-chart-y-scale]'));
group = entry.group;
const afterRedraw = yAt(0, start + 125);
Object.defineProperty(performance, 'now', {configurable:true, value:originalNow});
check('same-target telemetry redraw preserves the in-flight scale and point position',
  entry.scale.startedAt === carriedStart && close(chartScaleValue(entry.scale, start + 125), carriedCap) &&
  close(afterRedraw.y, atMiddle.y));
const atEnd = yAt(0, start + 250);
check('historical point moves continuously up as a departing peak leaves', atStart.y > atMiddle.y && atMiddle.y > atEnd.y);
check('the contraction reaches the recomputed cap in 250ms', close(atEnd.cap, 57) && close(atEnd.y, entry.top + (1 - 50 / 57) * entry.height));
check('tick labels map to the same interpolated cap at start, middle and end', labelsMatch(start) && labelsMatch(start + 125) && labelsMatch(start + 250));
check('time coordinates stay fixed during the y-axis transition', close(atStart.x, atMiddle.x) && close(atMiddle.x, atEnd.x));
const isolated = host.querySelector('circle[data-sample-value="17"]');
check('sample values remain exact while isolated point position follows the scale', !!isolated && isolated.dataset.sampleValue === '17' &&
  close(Number(isolated.getAttribute('cy')), entry.top + (1 - 17 / 57) * entry.height));
const highSamples = [sample(-30,50), sample(-1,40), sample(2,200)];
state.samples = highSamples;
renderChart(highSamples, 2, config, [], {end:2,animate:true});
const expanded = $('scale-test-chart').querySelector('[data-chart-y-scale]');
const highPath = [...expanded.querySelectorAll('path')].at(-1);
const expandedEntry = [...chartScaleNodes].find(item => item.group === expanded);
const expandedPoints = [...highPath.getAttribute('d').matchAll(/[ML]([0-9.]+),([0-9.]+)/g)].map(match => match.slice(1).map(Number));
const expandedPointY = (index, now) => {
  updateChartScaleNode(expandedEntry, now);
  const ratio = Number(expanded.getAttribute('transform').match(/scale\(1 ([^)]+)\)/)?.[1] || 1);
  return expandedEntry.bottom + (expandedPoints[index][1] - expandedEntry.bottom) * ratio;
};
const expandStart = expandedEntry.scale.startedAt;
const expandingFrom = chartScaleValue(expandedEntry.scale, expandStart);
const expandY0 = expandedPointY(0, expandStart);
const expandYmid = expandedPointY(0, expandStart + 125);
const expandYend = expandedPointY(0, expandStart + 250);
const highYend = expandedPointY(2, expandStart + 250);
const expansionY = [];
for (let t = 0; t <= 250; t += 16) expansionY.push(expandedPointY(0, expandStart + Math.min(t, 250)));
expansionY.push(expandedPointY(0, expandStart + 250));
const expansionFrameMaxPx = Math.max(...expansionY.slice(1).map((value, i) => Math.abs(value - expansionY[i])));
const expansionImmediatePx = Math.abs(expandYend - expandY0);
check('new maximum expands the cap continuously from its current value',
  expandingFrom < 228 && expandY0 < expandYmid && expandYmid < expandYend &&
  close(chartScaleValue(expandedEntry.scale, expandStart + 250), 228));
check('new maximum is fully inside the plot after the 250ms zoom-out',
  highYend >= expandedEntry.top && highYend <= expandedEntry.bottom && state.samples[2].value === 200);
outcomes.push({name:'motion-pixel-diagnostics', ok:true, metrics:{viewport:innerWidth, chartWidth:scaleHost.clientWidth,
  contractionImmediatePx:+contractionImmediatePx.toFixed(3), contractionMax16msPx:+contractionFrameMaxPx.toFixed(3),
  expansionImmediatePx:+expansionImmediatePx.toFixed(3), expansionMax16msPx:+expansionFrameMaxPx.toFixed(3),
  expansionStartCap:+expandingFrom.toFixed(3), expansionEndCap:+chartScaleValue(expandedEntry.scale, expandStart + 250).toFixed(3)}});
if (originalHidden) Object.defineProperty(document, 'hidden', originalHidden); else delete document.hidden;
window.matchMedia = originalMatchMedia;
} catch (error) { check('unexpected browser exception: ' + error.message, false); }
globalThis.rateTestResults = outcomes;
result.textContent = JSON.stringify(outcomes);
"""
        document = source.replace("</body>", "<script>" + cases + "</script></body>")
        for width in (1440, 390):
            with self.subTest(width=width):
                wrapper = ("<!doctype html><html><body style='margin:0'><iframe style='border:0;width:" + str(width) +
                           "px;height:1100px' srcdoc=\"" + html.escape(document, quote=True) +
                           "\" onload=\"document.querySelector('pre').textContent=this.contentDocument.querySelector('pre').textContent\"></iframe>"
                           "<pre id='rate-test-results'></pre></body></html>")
                outcomes = self.run_browser(wrapper)
                diagnostics = next(item['metrics'] for item in outcomes if item['name'] == 'motion-pixel-diagnostics')
                print('dashboard axis pixels ' + json.dumps(diagnostics, sort_keys=True))
                self.assertEqual(len(outcomes), 9)

    def test_delayed_chart_cursor_reveals_measured_samples_continuously(self):
        source = without_stream_start(HTML_FILE.read_text(encoding="utf-8"))
        cases = r"""
const outcomes = [];
function check(name, ok) { outcomes.push({name, ok: !!ok}); }
function sample(seq, t, value, reset = false) { return {seq, t, value, reset, metrics:{}}; }
const result = document.createElement('pre');
result.id = 'rate-test-results';
document.body.prepend(result);
const originalMatchMedia = window.matchMedia;
const originalHidden = Object.getOwnPropertyDescriptor(document, 'hidden');
const originalRaf = window.requestAnimationFrame;
const originalCancelRaf = window.cancelAnimationFrame;
const originalNow = performance.now;
let fakeNow = 1000;
Object.defineProperty(performance, 'now', {configurable:true, value:() => fakeNow});
window.requestAnimationFrame = () => 0;
window.cancelAnimationFrame = () => {};
window.matchMedia = () => ({matches:false});
Object.defineProperty(document, 'hidden', {configurable:true, value:false});
state.paused = false;
state.collector = 'arrival-test';
state.range = 60;
state.interval = 3;
state.seq = 3;
state.samples = [sample(1,94,10), sample(2,97,10), sample(3,100,12)];
chartTimeline = {collector:null, end:null, startedAt:0, seq:0};
chartVisualEnd = null;
const host = document.createElement('div');
host.id = 'arrival-test-chart';
host.style.cssText = 'width:min(720px,calc(100vw - 40px));height:215px';
document.body.append(host);
for (const suffix of ['summary','value','at']) {
  const node = document.createElement('div');
  node.id = 'arrival-test-' + suffix;
  document.body.append(node);
}
const config = {id:'arrival-test', title:'Arrival test', labels:['rate'], colors:['#7ed6cf'], unit:'tok/s', format:fmt,
  values:(samples, i) => [samples[i].value], note:'Arrival test'};
const view = () => ({lastSuccess:state.samples.at(-1).t, samples:state.samples, events:[]});
let motion = chartMotionFor(view(), fakeNow);
let renderedEnd = motion.end;
renderChart(state.samples, renderedEnd, config, [], motion);
const width = Number(host.querySelector('svg').getAttribute('viewBox').split(/\s+/)[2]);
const right = width - 14;
const edge = () => {
  const svg = host.querySelector('svg');
  const plot = host.querySelectorAll('[data-chart-motion]')[1];
  const dx = Number((plot.getAttribute('transform') || '').match(/translate\((-?[0-9.]+)/)?.[1] || 0);
  const targetX = right - dx;
  const series = host.querySelector('[data-chart-y-scale]');
  const path = series.querySelector('path').getAttribute('d');
  const coords = [...path.matchAll(/[ML]([0-9.]+),([0-9.]+)/g)].map(match => match.slice(1).map(Number));
  const bottom = Number(svg.getAttribute('viewBox').split(/\s+/)[3]) - 30;
  const ratio = Number((series.getAttribute('transform') || '').match(/scale\(1 ([^)]+)\)/)?.[1] || 1);
  for (let i = 1; i < coords.length; i++) {
    const [x0,y0] = coords[i - 1], [x1,y1] = coords[i];
    if (targetX < Math.min(x0,x1) - 0.02 || targetX > Math.max(x0,x1) + 0.02) continue;
    const fraction = x1 === x0 ? 0 : Math.max(0,Math.min(1,(targetX-x0)/(x1-x0)));
    const rawY = y0 + (y1-y0) * fraction;
    return {x:right, y:bottom + (rawY-bottom)*ratio, time:renderedEnd +
      ((targetX - 49) / (width - 63) * state.range) - state.range};
  }
  return null;
};
const close = (a,b,tolerance=.03) => Number.isFinite(a) && Number.isFinite(b) && Math.abs(a-b) <= tolerance;
const beforeProgress = edge();
check('chart starts one target collection interval behind with a stable caption',
  motion.end === 97 && chartDisplayLag() === 3 && host.querySelector('[data-chart-delay]')?.textContent === 'Delayed view');
check('next measured point is retained but clipped beyond the visible cursor',
  state.samples.length === 3 && beforeProgress && close(beforeProgress.x,right) && !chartViews['arrival-test'].show(100));
host.onkeydown({key:'End', preventDefault(){}});
check('keyboard End cannot select a future clipped sample', inspection.time === 97);
clearInspection();
fakeNow += 1500;
updateChartMotion(fakeNow);
const firstHalf = edge();
fakeNow += 1500;
updateChartMotion(fakeNow);
const firstEnd = edge();
check('visible endpoint advances through the known segment at the real timeline rate', !!firstHalf && !!firstEnd &&
  firstHalf.y < beforeProgress.y && firstEnd.y < firstHalf.y &&
  close(firstHalf.y,(beforeProgress.y+firstEnd.y)/2) && close(firstEnd.time,100) &&
  close(firstHalf.x,right) && close(firstEnd.x,right));
check('no synthetic samples or opacity fade are added', state.samples.length === 3 &&
  !host.querySelector('[data-fresh-segment],[data-fresh-sample-marker]') &&
  !host.querySelector('[data-chart-y-scale] path').hasAttribute('opacity'));

state.samples.push(sample(4,103,10));
state.seq = 4;
motion = chartMotionFor(view(), fakeNow);
const preArrival = firstEnd;
renderedEnd = motion.end;
renderChart(state.samples, renderedEnd, config, [], motion);
const atArrival = edge();
check('a three-second sample arrival keeps the crossing endpoint continuous',
  close(motion.end,100) && !!atArrival && close(preArrival.y,atArrival.y));
check('the next known point is not selectable until the delayed cursor reaches it',
  !chartViews['arrival-test'].show(103) && state.samples.length === 4);
host.onkeydown({key:'End', preventDefault(){}});
check('keyboard End advances only to the latest timestamp already on screen', inspection.time === 100);
clearInspection();
fakeNow += 1500;
updateChartMotion(fakeNow);
const secondHalf = edge();
fakeNow += 1500;
updateChartMotion(fakeNow);
const secondEnd = edge();
check('the next three-second segment enters continuously without altering its endpoints', !!secondHalf && !!secondEnd &&
  secondHalf.y > atArrival.y && secondEnd.y > secondHalf.y &&
  close(secondHalf.y,(atArrival.y+secondEnd.y)/2) && close(secondEnd.time,103) &&
  close(secondHalf.x,right) && close(secondEnd.x,right));

state.samples.push(sample(5,106,12));
state.seq = 5;
motion = chartMotionFor(view(), fakeNow);
renderedEnd = motion.end;
renderChart(state.samples, renderedEnd, config, [], motion);
const nextArrival = edge();
check('second sample boundary also has no endpoint jump', !!nextArrival && close(nextArrival.y,secondEnd.y));
check('the latest numeric value remains the exact measured value', $('arrival-test-value').textContent === fmt(12) &&
  state.samples.at(-1).value === 12);
const bounds = host.getBoundingClientRect();
const delayLabel = host.querySelector('[data-chart-delay]')?.textContent;
check('stable delayed-view caption does not alter the compact chart box', delayLabel === 'Delayed view' &&
  bounds.width > 0 && bounds.height === 215);

if (originalHidden) Object.defineProperty(document, 'hidden', originalHidden); else delete document.hidden;
window.matchMedia = originalMatchMedia;
window.requestAnimationFrame = originalRaf;
window.cancelAnimationFrame = originalCancelRaf;
Object.defineProperty(performance, 'now', {configurable:true, value:originalNow});
chartMotionNodes.clear();
chartScaleNodes.clear();
chartMotionFrame = null;
outcomes.push({name:'delayed-cursor-pixel-diagnostics', ok:true, metrics:{viewport:innerWidth, chartWidth:host.clientWidth,
  delay_seconds:3, initial_edge_y:+beforeProgress.y.toFixed(3), first_mid_y:+firstHalf.y.toFixed(3),
  first_end_y:+firstEnd.y.toFixed(3), second_mid_y:+secondHalf.y.toFixed(3), second_end_y:+secondEnd.y.toFixed(3),
  first_boundary_delta_px:+(atArrival.y-preArrival.y).toFixed(4),
  second_boundary_delta_px:+(nextArrival.y-secondEnd.y).toFixed(4),
  rates:[10,12], sample_times:[94,97,100,103,106]}});
  result.textContent = JSON.stringify(outcomes);
"""
        document = source.replace("</body>", "<script>" + cases + "</script></body>")
        for width in (1440, 390):
            with self.subTest(width=width):
                wrapper = ("<!doctype html><html><body style='margin:0'><iframe style='border:0;width:" + str(width) +
                           "px;height:1100px' srcdoc=\"" + html.escape(document, quote=True) +
                           "\" onload=\"document.querySelector('pre').textContent=this.contentDocument.querySelector('pre').textContent\"></iframe>"
                           "<pre id='rate-test-results'></pre></body></html>")
                outcomes = self.run_browser(wrapper)
                diagnostics = next(item['metrics'] for item in outcomes if item['name'] == 'delayed-cursor-pixel-diagnostics')
                print('dashboard delayed cursor ' + json.dumps(diagnostics, sort_keys=True))
                self.assertEqual(len(outcomes), 13)

    def test_time_tick_keeps_its_position_for_the_same_timestamp_on_redraw(self):
        source = without_stream_start(HTML_FILE.read_text(encoding="utf-8"))
        cases = r"""
const outcomes = [];
function check(name, ok) { outcomes.push({name, ok: !!ok}); }
const originalMatchMedia = window.matchMedia;
const originalHidden = Object.getOwnPropertyDescriptor(document, 'hidden');
const originalRaf = window.requestAnimationFrame;
const originalCancelRaf = window.cancelAnimationFrame;
const originalNow = performance.now;
window.matchMedia = () => ({matches:false});
Object.defineProperty(document, 'hidden', {configurable:true, value:false});
let fakeNow = 1000;
Object.defineProperty(performance, 'now', {configurable:true, value:() => fakeNow});
window.requestAnimationFrame = () => 0;
window.cancelAnimationFrame = () => {};
state.paused = false;
state.collector = 'tick-flow-test';
state.interval = 2;
state.range = 300;
state.seq = 1;
state.samples = [
  {t:99600, reset:false, metrics:{}}, {t:99700, reset:false, metrics:{}},
  {t:99800, reset:false, metrics:{}}, {t:99902, reset:false, metrics:{}}
];
chartTimeline = {collector:'tick-flow-test', end:99900, startedAt:fakeNow, seq:1};
chartVisualEnd = 99900;
const host = document.createElement('div');
host.id = 'tick-flow-chart';
host.style.cssText = 'width:min(720px,calc(100vw - 40px));height:215px';
document.body.append(host);
for (const suffix of ['summary','value','at']) { const n=document.createElement('div');n.id='tick-flow-'+suffix;document.body.append(n); }
const config = {id:'tick-flow',title:'Tick flow',labels:['rate'],colors:['#7ed6cf'],unit:'tok/s',format:fmt,
  values:(samples,i)=>[i*2],note:'Tick flow'};
const view = () => ({lastSuccess:state.samples.at(-1).t,samples:state.samples,events:[]});
let motion=chartMotionFor(view(),fakeNow);
renderChart(state.samples,motion.end,config,[],motion);
const intervals=Number(host.clientWidth < 420 ? 3 : 4);
const targetTime=99900-state.range/intervals*Math.floor(intervals/2);
const firstGroup=host.querySelector('[data-chart-motion]');
const firstTicks=[...firstGroup.querySelectorAll('text')];
const firstTick=firstTicks.find(node=>Number(node.getAttribute('data-time-tick'))===targetTime) ||
  firstTicks.find((node,i)=>i===Math.floor(intervals/2));
const firstX=Number(firstTick?.getAttribute('x'));
const captionBefore=host.querySelector('[data-chart-delay]')?.textContent;
fakeNow+=2000;
updateChartMotion(fakeNow);
const movedGroup=host.querySelector('[data-chart-motion]');
const dx=Number((movedGroup.getAttribute('transform')||'').match(/translate\((-?[0-9.]+)/)?.[1]||0);
const beforeX=firstX+dx;
state.samples.push({t:99904,reset:false,metrics:{}});
state.seq=2;
motion=chartMotionFor(view(),fakeNow);
renderChart(state.samples,motion.end,config,[],motion);
const afterGroup=host.querySelector('[data-chart-motion]');
const afterTick=[...afterGroup.querySelectorAll('text')].find(node=>Number(node.getAttribute('data-time-tick'))===targetTime);
const afterX=Number(afterTick?.getAttribute('x'))+Number((afterGroup.getAttribute('transform')||'').match(/translate\((-?[0-9.]+)/)?.[1]||0);
const captionAfter=host.querySelector('[data-chart-delay]')?.textContent;
check('fixture advances exactly one measured two-second sample', motion.end===99902 && state.samples.at(-1).t===99904);
check('the same absolute time tick survives the redraw', !!afterTick && Number(firstTick?.getAttribute('data-time-tick'))===targetTime);
check('the same time tick has no horizontal redraw jump ('+(afterX-beforeX).toFixed(3)+'px)',
  Number.isFinite(beforeX) && Number.isFinite(afterX) && Math.abs(afterX-beforeX)<0.03);
check('time ticks stay ordered and chart dimensions stay compact',
  [...afterGroup.querySelectorAll('text')].every((n,i,a)=>!i||Number(a[i-1].getAttribute('data-time-tick'))<Number(n.getAttribute('data-time-tick')))&&
  host.getBoundingClientRect().height===215);
check('caption stays stable across the sample redraw',captionBefore==='Delayed view'&&captionAfter==='Delayed view');
fakeNow+=2000;
updateChartMotion(fakeNow);
check('caption stays stable while the delayed cursor moves',host.querySelector('[data-chart-delay]')?.textContent==='Delayed view');
if(originalHidden)Object.defineProperty(document,'hidden',originalHidden);else delete document.hidden;
window.matchMedia=originalMatchMedia;window.requestAnimationFrame=originalRaf;window.cancelAnimationFrame=originalCancelRaf;
Object.defineProperty(performance,'now',{configurable:true,value:originalNow});
chartMotionNodes.clear();chartScaleNodes.clear();chartMotionFrame=null;
outcomes.push({name:'time-tick-pixel-diagnostic',ok:true,metrics:{viewport:innerWidth,chartWidth:host.clientWidth,
  tick_time:targetTime,before_x:+beforeX.toFixed(4),after_x:+afterX.toFixed(4),
  redraw_delta_px:+(afterX-beforeX).toFixed(4)}});
document.querySelector('#rate-test-results').textContent=JSON.stringify(outcomes);
"""
        document = source.replace("</body>", "<pre id='rate-test-results'></pre><script>" + cases + "</script></body>")
        for width in (1440, 390):
            with self.subTest(width=width):
                wrapper = ("<!doctype html><html><body style='margin:0'><iframe style='border:0;width:" + str(width) +
                           "px;height:1100px' srcdoc=\"" + html.escape(document, quote=True) +
                           "\" onload=\"document.querySelector('pre').textContent=this.contentDocument.querySelector('pre').textContent\"></iframe>"
                           "<pre id='rate-test-results'></pre></body></html>")
                outcomes = self.run_browser(wrapper)
                diagnostics = next(item['metrics'] for item in outcomes if item['name'] == 'time-tick-pixel-diagnostic')
                print('dashboard stable ticks ' + json.dumps(diagnostics, sort_keys=True))
                self.assertEqual(len(outcomes), 7)

    def test_startup_panel_transitions_and_rate_suppression(self):
        source = without_stream_start(HTML_FILE.read_text(encoding="utf-8"))
        cases = r"""
const outcomes = [];
function check(name, ok) { outcomes.push({name, ok: !!ok}); }
const now = Math.floor(Date.now() / 1000);
function startup(status, record) { return {status, server: {uptime_s: 0}, requests: {now: {active: 0, queued: 0, paused: 0, kv_tokens: 0}}, startup: record}; }
const detailPanels = ['topology-view', 'lookup-storage-view', 'rope-summary'];
function allDetailsSay(message) { return detailPanels.every(id => $(id).textContent.includes(message)); }
render();
check('model details wait for first health response', allDetailsSay('Waiting for server health.'));
state.interval = 2;
state.error = null;
state.received = true;
state.ok = false;
state.lastSuccess = now - 1;
state.latest = {server: {uptime_s: 25}, requests: {
  now: {active: 2, queued: 0, paused: 0}, limits: {active: 8},
  since_start: {finished: 10, prompt_tokens: 50, generated_tokens: 100},
  live: {sample_elapsed_ms: 25000, total: 1, omitted: 0, limit: 64,
    work: {prefilled_tokens: 50, generated_tokens: 100}, items: [{id: 'r-1', phase: 'generate', prompt_tokens: 50,
      reused_tokens: 0, prefilled_tokens: 50, published_tokens: 100, elapsed_ms: 5000}]}
}, work: {since_start: {prefilled_tokens: 50, generated_tokens: 100}}};
state.samples = [
  {seq: 1, t: now - 4, reset: false, metrics: {'requests.live.work.generated_tokens': 0,
    'requests.live.work.prefilled_tokens': 0, 'requests.live.sample_elapsed_ms': 21000,
    'requests.since_start.finished': 0}},
  {seq: 2, t: now - 2, reset: false, metrics: {'requests.live.work.generated_tokens': 100,
    'requests.live.work.prefilled_tokens': 50, 'requests.live.sample_elapsed_ms': 23000,
    'requests.since_start.finished': 2}}
];
state.liveRequests = {available: true, items: [{id: 'r-old', phase: 'generate', prompt: 1, reused: 0,
  prefilled: 1, published: 1, elapsed: 1000, pp: 20, tg: 30}], total: 1, omitted: 0};
state.startup = startup('starting', {started_unix: now, elapsed_s: 3.25, phase: 'metadata', phases: [
  {name: 'metadata', state: 'running', seconds: 3.25}
]});
state.startupObservedAt = now;
render();
check('model details wait for startup', allDetailsSay('Waiting for model startup to finish.'));
check('starting phase is shown', $('startup-title').textContent === 'Server starting' && $('startup-summary').textContent.includes('metadata'));
check('timestamp names the startup response', $('timestamp').textContent.includes('Startup response observed'));
check('missing byte totals do not invent progress', !$('startup-phases').querySelector('.startup-progress') && !$('startup-phases').textContent.includes('%'));
check('startup current fields come from 503 envelope', document.querySelector('[data-m="requests.now.active"]').textContent === '0' &&
  [...document.querySelectorAll('[data-m="requests.since_start.finished"]')].every(el => el.textContent === '--'));
check('prior ready samples are retained but absent from startup view', state.samples.length === 2 && snapshot().samples.length === 0);
check('startup hides old live request rates', !$('live-requests-rows').querySelector('.live-request-row') && $('live-requests-summary').textContent.includes('paused'));
check('startup suppresses old inference and request throughput', $('token-rate').textContent === '--' && $('request-rate').textContent === '--');
check('PP and TG chart headline rates do not reuse ready samples', $('prompt-value').textContent === '--' && $('throughput-value').textContent === '--');
state.startup = startup('starting', {started_unix: now, elapsed_s: 6, phase: 'weights', phases: [
  {name: '<img src=x onerror=alert(1)>', state: 'running', seconds: 5,
   bytes_done: 50, bytes_total: 100, bytes_per_s: 10,
   files: [{name: '<b>weights.gguf</b>', bytes_done: 50, bytes_total: 100}]}
]});
render();
check('byte progress labels phase average and file counts', $('startup-phases').textContent.includes('phase average') && $('startup-phases').textContent.includes('weights.gguf'));
check('untrusted phase and file labels are text only', !$('startup-phases').querySelector('img,b'));
state.startup = startup('failed', {started_unix: now, elapsed_s: 7, phase: 'failed', error: '<svg onload=alert(1)>bad weights', phases: [
  {name: 'weights', state: 'failed', seconds: 7}
]});
state.startupObservedAt = now;
render();
check('model details identify failed startup', allDetailsSay('Model startup failed.'));
check('current failure is explicit and safely rendered', $('startup-title').textContent === 'Startup failed' &&
  $('startup-error').textContent.includes('<svg') && !$('startup-error').querySelector('svg') && $('connection-text').textContent === 'Startup failed');
state.startupObservedAt = now - 40;
state.error = 'collector unavailable';
renderStatus();
check('unreachable old startup observation is labeled stale', $('startup-title').textContent === 'Last startup response (stale)' && $('connection-text').textContent === 'Telemetry stale');
state.error = null;
state.startup = null;
state.startupObservedAt = null;
state.ok = true;
state.latest.startup = {started_unix: now - 10, elapsed_s: 7, phase: 'ready', phases: [{name: 'weights', state: 'done', seconds: 7}]};
state.lastSuccess = now;
state.samples.push({seq: 3, t: now, reset: true, metrics: {'requests.live.work.generated_tokens': 0,
  'requests.live.work.prefilled_tokens': 0, 'requests.live.sample_elapsed_ms': 1000, 'requests.since_start.finished': 0}});
resetLiveRequestSample();
updateLiveRequests(state.latest);
render();
check('ready collapses startup panel and clears request rate baseline', $('startup-panel').hidden && state.liveRequests.items[0].pp === null && state.liveRequests.items[0].tg === null);
check('first ready sample reset prevents reuse of pre-startup rates', $('prompt-value').textContent === '--' && $('throughput-value').textContent === '--');
check('ready response missing model details uses the compatibility message', allDetailsSay('unavailable from this server version'));
const capacity = () => $('capacity-status').textContent;
state.latest.requests.now.queued = 2;
render();
check('fresh queue is shown', capacity() === 'QUEUED WORK');
state.ok = false;
renderStatus();
check('offline queue keeps its count and identifies the last sample',
  capacity() === 'LAST SAMPLE' && $('queued-capacity').textContent.startsWith('2 /'));
state.waiting = {device: '<b>rocm:0</b>', waited_s: 130};
renderStatus();
check('a waiting device is named beside the last sample', $('connection-text').textContent === 'Device not answering' &&
  $('notice').textContent.includes('<b>rocm:0</b> has not answered for 2m 10s') && !$('notice').querySelector('b') && capacity() === 'LAST SAMPLE');
state.error = 'collector unavailable';
renderStatus();
check('an unreachable source hides the waiting device', $('connection-text').textContent === 'Telemetry stale' && !$('notice').textContent.includes('rocm:0'));
state.error = null;
state.waiting = null;
state.ok = true;
state.lastSuccess = now - 30;
renderStatus();
check('an expired health sample loses its live label between responses', capacity() === 'LAST SAMPLE');
state.lastSuccess = now;
state.paused = true;
state.view = snapshot();
renderStatus();
check('paused view labels the displayed capacity', capacity() === 'VIEW PAUSED');
state.paused = false;
state.view = null;
state.latest.requests.now.paused = 1;
render();
check('resumed view shows paused scheduler work', capacity() === 'PAUSED WORK');
state.latest.requests.live = {sample_elapsed_ms: 30000, total: 0, omitted: 0, limit: 64, items: []};
state.latest.requests.now = {active: 0, queued: 1, paused: 0};
updateLiveRequests(state.latest);
render();
const rowCount = () => $('live-requests-count').textContent;
check('queued request awaits its first detail snapshot', rowCount() === '1 request' &&
  $('live-requests-summary').textContent.includes('next scheduler snapshot') && $('live-requests-table-wrap').hidden);
state.paused = true;
state.view = snapshot();
state.latest = {...state.latest, requests: {...state.latest.requests, now: {active: 0, queued: 0, paused: 0}}};
render();
check('paused request count comes from the saved view', rowCount() === '1 request');
state.paused = false;
state.view = null;
render();
check('empty queue and empty detail snapshot report idle', rowCount() === '0 live');
state.latest.requests.now = {active: 1, queued: 0, paused: 0};
state.latest.requests.live = {sample_elapsed_ms: 31000, limit: 64, total: 2, omitted: 0,
  items: ['one', 'two'].map(id => ({id, phase: 'generate', prefilled_tokens: 8, published_tokens: 4}))};
updateLiveRequests(state.latest);
render();
check('completed request rows are identified as sampled', rowCount() === '1 request' &&
  $('live-requests-summary').textContent.includes('2 rows from the last scheduler snapshot') &&
  $('live-requests-rows').children.length === 2);
state.latest.requests.now.active = 2;
render();
check('matching counts return to the live summary', rowCount() === '2 live' &&
  $('live-requests-summary').textContent.includes('2 of 2 live requests'));

check('startup panel fits viewport without overflow', document.documentElement.scrollWidth <= innerWidth);
globalThis.rateTestResults = outcomes;
document.querySelector('#rate-test-results').textContent = JSON.stringify(outcomes);
"""
        self.assertIn("fresh.some(sample => sample.reset)", source)
        for width in (1440, 390):
            with self.subTest(width=width):
                script = cases.replace("TEST_WIDTH", str(width))
                document = source.replace("</body>", "<pre id='rate-test-results'></pre><script>" + script + "</script></body>")
                self.assertEqual(len(self.run_browser(document, width)), 31)

    def test_image_encode_progress_rendering(self):
        source = without_stream_start(HTML_FILE.read_text(encoding="utf-8"))
        cases = r"""
const outcomes = [];
function check(name, ok) { outcomes.push({name, ok: !!ok}); }
let healthTimestamp = 120000;
function health(items) {
  healthTimestamp += 1000;
  return {requests: {live: {sample_elapsed_ms: healthTimestamp, limit: 64, total: items.length, omitted: 0, items}}};
}
const base = {prefilled_tokens: 0, published_tokens: 0, elapsed_ms: 12000};
updateLiveRequests(health([{...base, id: 'image-a', phase: 'encode', image: {
  index: 1, count: 2, rows: 11844, pieces_done: 540, pieces_total: 1082
}}]));
drawLiveRequests(state.liveRequests);
let row = document.querySelector('.live-request-row');
let progress = row.querySelector('.live-image-progress');
check('encode phase and image rows render', row.querySelector('.live-phase').textContent === 'encode' &&
  progress.textContent.includes('Image 1/2 / 11,844 rows'));
check('piece progress shows measured percentage and counts', progress.textContent.includes('49.9%') &&
  progress.textContent.includes('540/1,082 pieces') && row.querySelector('[role=progressbar]').getAttribute('aria-valuenow') === '49.90757855822551');
check('image progress labels fit the card width', [...progress.querySelectorAll('.live-image-labels span')].every(label =>
  label.scrollWidth <= label.clientWidth + 1));
const stable = [row.getBoundingClientRect().height, progress.getBoundingClientRect().height];
updateLiveRequests(health([{...base, id: 'image-a', phase: 'encode', image: {
  index: 1, count: 2, rows: 11844, pieces_done: 0, pieces_total: 0
}}]));
drawLiveRequests(state.liveRequests);
row = document.querySelector('.live-request-row');
progress = row.querySelector('.live-image-progress');
check('zero total says waiting without a percentage', progress.textContent.includes('Waiting for encoder') &&
  !progress.textContent.includes('%') && !row.querySelector('[role=progressbar]').hasAttribute('aria-valuenow'));
check('waiting state keeps card geometry stable', JSON.stringify(stable) === JSON.stringify([
  row.getBoundingClientRect().height, progress.getBoundingClientRect().height]));
updateLiveRequests(health([
  {...base, id: 'image-a', phase: 'encode', image: {index: 1, count: 2, rows: 100, pieces_done: 1, pieces_total: 2}},
  {...base, id: 'image-b', phase: 'encode', image: {index: 2, count: 2, rows: 200, pieces_done: 2, pieces_total: 4}}
]));
drawLiveRequests(state.liveRequests);
check('multiple live images keep their own index and totals', document.querySelectorAll('.live-image-progress').length === 2 &&
  document.querySelectorAll('.live-image-progress')[1].textContent.includes('Image 2/2 / 200 rows'));
updateLiveRequests(health([{...base, id: 'image-a', phase: 'generate'}]));
drawLiveRequests(state.liveRequests);
check('transition to generation removes image progress', !document.querySelector('.live-image-progress') &&
  document.querySelector('.live-phase').textContent === 'generate');
updateLiveRequests(health([{...base, id: 'old-api', phase: 'prefill'}]));
drawLiveRequests(state.liveRequests);
check('older request rows render without image metadata', !document.querySelector('.live-image-progress') &&
  document.querySelector('.live-request-row'));
updateLiveRequests({requests: {}});
drawLiveRequests(state.liveRequests);
check('older server without live rows stays unavailable', $('live-requests-summary').textContent.includes('unavailable'));
check('responsive layout has no horizontal overflow', document.documentElement.scrollWidth <= innerWidth);
globalThis.rateTestResults = outcomes;
"""
        results = ("<pre id='rate-test-results'></pre><script>" + cases +
                   "document.querySelector('#rate-test-results').textContent = JSON.stringify(globalThis.rateTestResults);</script>")
        document = source.replace("</body>", results + "</body>")
        for width in (1440, 390):
            with self.subTest(width=width):
                self.assertEqual(len(self.run_browser(document, width)), 10)

    def test_event_stream_updates_are_shared_and_coalesced(self):
        source = without_stream_start(HTML_FILE.read_text(encoding="utf-8"))
        self.assertNotIn("fetch('/api/history", source)
        cases = r"""
const outcomes = [];
function check(name, ok) { outcomes.push({name, ok: !!ok}); }
let sources = [];
class FakeEventSource {
  constructor(url) { this.url = url; this.listeners = {}; sources.push(this); }
  addEventListener(name, callback) { this.listeners[name] = callback; }
  close() {}
}
window.EventSource = FakeEventSource;
window.fetch = () => { throw new Error('dashboard must not keep a polling loop'); };
let renders = 0;
window.render = () => { renders++; };
let timers = [];
window.setTimeout = callback => { timers.push(callback); return timers.length; };
connectStream();
check('one EventSource uses the shared collector stream', sources.length === 1 && sources[0].url === '/api/stream');
function payload(seq, count) { return {collector_id:'test', revision:seq, ok:true, error:null,
 interval_s:2, retention_s:3600, last_success:Date.now()/1000, startup:null, startup_observed_at:null,
 latest:{status:'ok',server:{uptime_s:seq,model:'test'},requests:{now:{active:count},since_start:{finished:0}}},
 samples:[{seq,t:Date.now()/1000,reset:false,metrics:{'requests.now.active':count}}],events:[]}; }
sources[0].listeners.history({data:JSON.stringify(payload(1,1))});
sources[0].listeners.history({data:JSON.stringify(payload(2,2))});
check('reconnect replay keeps ordered samples and latest cursor', state.seq === 2 && state.samples.length === 2 && state.samples[0].seq === 1 && state.samples[1].seq === 2);
sources[0].onerror();
check('disconnect marks stale without clearing observed history', !state.ok && state.samples.length === 2 && state.seq === 2);
sources[0].listeners.history({data:JSON.stringify(payload(3,3))});
check('reconnected stream continues the cursor', state.ok && state.seq === 3 && state.samples.length === 3);
check('updates coalesce to one scheduled render', renderTimer !== null && renders === 0 && timers.length === 1);
timers[0]();
check('one render publishes the latest snapshot', renders === 1 && state.latest.requests.now.active === 3);
document.querySelector('#rate-test-results').textContent = JSON.stringify(outcomes);
"""
        document = source.replace("</body>", "<pre hidden id='rate-test-results'></pre><script>" + cases + "</script></body>")
        self.assertEqual(len(self.run_browser(document)), 6)

    def test_shared_runtime_and_request_windows(self):
        source = HTML_FILE.read_text(encoding="utf-8")
        helpers = "\n".join(function_source(source, name) for name in FUNCTIONS)
        rates = RATES_FILE.read_text(encoding="utf-8")
        document = ("<!doctype html><html><body><script>" + rates + "\n" + PRELUDE + helpers + "\n" + CASES +
                    "</script><pre id='rate-test-results'></pre><script>document.querySelector('#rate-test-results').textContent = "
                    "JSON.stringify(globalThis.rateTestResults)</script></body></html>")
        outcomes = self.run_browser(document)
        self.assertEqual(len(outcomes), 41)

    def test_health_contract_and_labels_are_source_backed(self):
        source = HTML_FILE.read_text(encoding="utf-8")
        self.assertIn("requests.live.work.", source)
        self.assertIn("requests.live.sample_elapsed_ms", source)
        self.assertIn("Consecutive collector samples", source)
        self.assertIn("config.fields.map(path => workRateMeasurement(samples, i, path, config.clockField, config.mode !== 'completed')?.rate ?? null)", source)
        self.assertIn("workMode !== 'completed' && latestMeasured?.rate === 0", source)
        self.assertIn("zero active requests and valid counters shows zero throughput", source)
        self.assertIn("LLMXRates.requestWindowRate(liveRequestHistory", source)
        self.assertIn('src="/request_rates.js"', source)
        self.assertIn("showing last measured sample interval as stale", source)
        self.assertIn("Runtime snapshot unchanged for", source)
        self.assertIn("Repeated snapshots while requests remain active show the last measured rate as stale", source)
        self.assertIn("same consecutive distinct runtime snapshots", source)

    def test_expert_cache_intervals_capacity_and_warnings(self):
        source = without_stream_start(HTML_FILE.read_text(encoding="utf-8"))
        cases = r"""
const outcomes = [];
function check(name, ok) { outcomes.push({name, ok: !!ok}); }
function sample(t, values, reset = false) {
  const metrics = {};
  function flatten(value, path) {
    if (value && typeof value === 'object') for (const [key, child] of Object.entries(value)) flatten(child, path + '.' + key);
    else metrics['experts.since_start.' + path] = value;
  }
  for (const [key, value] of Object.entries(values)) flatten(value, key);
  return {t, reset, metrics};
}
const first = sample(10, {prompt:{picks:0,pulled:0,on_device:0,on_cpu:0},decode:{picks:0,pulled:0,on_device:0,on_cpu:0},read_bytes:0,read_ms:0,cpu_ms:0});
const second = sample(12, {prompt:{picks:80,pulled:8,on_device:60,on_cpu:20},decode:{picks:80,pulled:75,on_device:80,on_cpu:0},read_bytes:2048,read_ms:40,cpu_ms:20});
const experts = {mode:'cache',routed_layers:4,experts_per_layer:16,picks_per_token:2,host_layers:0,host_bytes:0,
 profile:null,devices:[{device:'rocm:0',experts:64,resident:16,slots:32,slots_bytes:4096}]};
txt('throughput-value', '42');
txt('prompt-value', '10');
renderExperts({experts}, [first, second], true);
check('cache mode shows interval decode estimate', !$('expert-cache-card').hidden && $('expert-hit-metrics').textContent.includes('6.3%'));
check('decode estimate is paired with live TG throughput', $('expert-hit-metrics').textContent.includes('TG 42 tok/s'));
check('prompt is copy avoidance and separate', $('expert-hit-metrics').textContent.includes('Prompt copy avoidance') && $('expert-cache-context').textContent.includes('90%'));
check('decode low-rate warning names KV budget', $('expert-low-hit-warning').classList.contains('show') && $('expert-low-hit-warning').textContent.includes('--kv-tokens'));
check('per-card coverage includes resident experts and slots', $('expert-device-list').textContent.includes('16 resident + 32 slots / 64 experts') && $('expert-device-list').querySelector('.bar>span').style.width === '75%');
check('slot bytes show total device storage', $('expert-device-list').textContent.includes('4 KiB total slot storage'));
check('activity rates use sample elapsed time', $('expert-read-time-rate').textContent.includes('20 ms/s') && $('expert-cpu-rate').textContent.includes('10 ms/s') && $('expert-read-rate').textContent.includes('1 KiB/s'));
check('single interval history points remain visible', $('expert-hit-metrics').querySelectorAll('svg circle').length === 2);
const missing = sample(second.t + 2, {prompt:{picks:100,pulled:10,on_device:75,on_cpu:25},decode:{picks:100,on_device:100,on_cpu:0},read_bytes:4096,read_ms:80,cpu_ms:40});
const resumed = sample(second.t + 4, {prompt:{picks:120,pulled:12,on_device:90,on_cpu:30},decode:{picks:120,pulled:90,on_device:120,on_cpu:0},read_bytes:6144,read_ms:120,cpu_ms:60});
const gapValues = expertHistory([first, second, missing, resumed], 'cache', 'decode');
check('missing counter intervals remain sparkline gaps', gapValues.length === 3 && gapValues[0] !== null && gapValues[1] === null && gapValues[2] === null);
const isolated = document.createElement('div');
renderExpertSparkline(isolated, [0.5, null, 0, null, 1], 'Intermittent picks');
check('isolated intervals remain visible without connecting idle gaps', isolated.querySelectorAll('circle').length === 3 && !isolated.querySelector('path')?.getAttribute('d')?.includes('L'));
const longHistory = Array.from({length:80}, (_, i) => sample(100 + i * 2, {prompt:{picks:i*10,pulled:i,on_device:i*9,on_cpu:i},decode:{picks:i*10,pulled:i,on_device:i*10,on_cpu:0},read_bytes:i*100,read_ms:i*10,cpu_ms:i*5}));
check('sparkline history stays bounded', expertHistory(longHistory, 'cache', 'decode').length === 60);
renderExperts({experts}, longHistory, true);
const lines = $('expert-hit-metrics').querySelectorAll('svg path:not(.expert-spark-empty)');
check('both histories join consecutive active intervals', lines.length === 2 && Array.from(lines).every(path => path.getAttribute('d').split('L').length === 60));
const idle = sample(14, {prompt:{picks:80,pulled:8,on_device:60,on_cpu:20},decode:{picks:80,pulled:75,on_device:80,on_cpu:0},read_bytes:2048,read_ms:40,cpu_ms:20});
renderExperts({experts}, [second, idle], true);
check('zero picks stay idle and clear the warning', $('expert-hit-metrics').textContent.includes('No picks') && !$('expert-low-hit-warning').classList.contains('show'));
renderExperts({experts}, [first, {...second, reset:true}], true);
check('counter reset does not produce a negative estimate', $('expert-hit-metrics').textContent.includes('--') && !$('expert-low-hit-warning').classList.contains('show'));
renderExperts({experts:{...experts,mode:'device'}}, [first, second], true);
check('device placement hides the panel', $('expert-cache-card').hidden);
renderExperts({experts:null}, [first, second], true);
check('no routed experts hides the panel', $('expert-cache-card').hidden);
renderExperts({experts:{...experts,mode:'homes'}}, [first, second], true);
check('homes mode remains visible', !$('expert-cache-card').hidden && $('expert-cache-mode').textContent === 'HOMES');
first.metrics['requests.live.sample_elapsed_ms'] = 1000;
first.metrics['requests.live.work.prefilled_tokens'] = 0;
first.metrics['requests.live.work.generated_tokens'] = 0;
first.metrics['requests.now.active'] = 1;
second.metrics['requests.live.sample_elapsed_ms'] = 3000;
second.metrics['requests.live.work.prefilled_tokens'] = 200;
second.metrics['requests.live.work.generated_tokens'] = 8;
second.metrics['requests.now.active'] = 1;
first.t = Date.now() / 1000 - 2;
second.t = Date.now() / 1000;
state.samples = [first, second];
state.latest = {experts, requests:{now:{active:1},live:{sample_elapsed_ms:3000,work:{prefilled_tokens:200,generated_tokens:8}}}};
state.lastSuccess = Date.now() / 1000;
state.ok = true;
state.received = true;
state.collector = 'expert-fixture';
state.seq = 2;
state.events = [];
state.startup = null;
check('full-render fixture has expected direct TG rate', workRateMeasurement(state.samples, 1, 'requests.live.work.generated_tokens', 'requests.live.sample_elapsed_ms')?.rate === 4);
render();
check('full render pairs the cache estimate with the just-updated TG rate', $('expert-hit-metrics').textContent.includes('TG 4.00 tok/s'));
document.querySelector('#rate-test-results').textContent = JSON.stringify(outcomes);
"""
        document = source.replace("</body>", "<pre hidden id='rate-test-results'></pre><script>" + cases + "</script></body>")
        for width in (1440, 390):
            with self.subTest(width=width):
                outcomes = self.run_browser(document, width)
                self.assertEqual(len(outcomes), 19)


if __name__ == "__main__":
    unittest.main()
