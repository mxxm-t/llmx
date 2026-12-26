import os
import queue
import random
import signal
import subprocess
import sys
import tempfile
import threading
import time
import argparse
import re
import traceback

# llmx test runner: each test generates its own fixtures and cleans up.
# Exit code 0 = no component failed; one that compared nothing reports SKIP.

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import dead_code
import docs_check
import arch_boundary
import roundtrip
import raw_blocks
import perf
import tokenizer
import perplexity
import f32
import bench_parity
import safetensors_dir
import int8
import half_weights
import bf16_tile
import moe
import mxfp4
import k_tile
import q5_0
import q2_k
import q3_k
import q5_1
import iq4_nl
import iq4_xs
import iq3_s
import iq2_s
import iq3_xxs
import iq2_small
import iq1
import low_bits
import tq
import nvfp4
import qwen35
import deepseek4
import minimax
import sensenova_loop
import nemochonk
import inkling2
import split
import tensor_split
import decode_probe
import drafters
import shards
import server
import server_load_tool
import chat
import threads
import version
import cli
import code_compare_tool
import flags
import reference_generator
import reference_consumer
import device_reference
import baseline
import vision
import image
import skips
import common
import convert_nemochonk


# The components that read the tree alone; docs is not one, since it holds the docs to the help pages the executable prints.
TREE_ONLY = {"dead-code", "arch-boundary", "code-compare"}


class Stopped(KeyboardInterrupt):
    """A signal that ends the run, such as a cap's SIGTERM; a component's `except Exception` and unittest's own catch leave it alone."""


def stop(signum, frame):
    raise Stopped(signum)


def verdict(ok):
    return "SKIP" if ok == common.SKIPPED else "PASS" if ok else "FAIL"


# The flags a run keeps to itself under --jobs, since they choose, split or judge the components rather than configure one.
OWN_FLAGS = ("exe", "only", "skip", "shard", "jobs", "gate", "machine", "machine_skips", "annotate", "require_baseline")


def component_flags(args):
    """The flags of `args` that a run of one component gets."""
    flags = []
    for key, value in vars(args).items():
        if key not in OWN_FLAGS and value is not None and value is not False:
            flags.append("--" + key.replace("_", "-") + ("" if value is True else "=%s" % value))
    return flags


def read_run(name, status, out):
    """The result of a run of the component `name`, and what the component printed; a run without exactly its own verdict, or whose exit status is another's, failed."""
    found = list(re.finditer(r"^component (\S+): (PASS|FAIL|SKIP) \(.*\n?", out, re.M))
    if len(found) == 1 and found[0].group(1) == name and (found[0].group(2) == "FAIL") == (status != 0):
        return {"PASS": True, "FAIL": False, "SKIP": common.SKIPPED}[found[0].group(2)], out[:found[0].start()].partition("component %s: START\n" % name)[2]
    print("  error: the run of %s ended with exit status %s and %s" % (name, status, "the verdicts " + ", ".join(" ".join(f.groups()) for f in found) if found else "no verdict"))
    return False, out


def job_cpus(jobs):
    """The CPUs each of `jobs` runs at once keeps to, a set a run, or none where the affinity cannot be set or a run's share is all llmx would take: threads of several runs on the same CPUs spin against each other."""
    share = max(2, threads.expected_automatic() // jobs)
    if not hasattr(os, "sched_setaffinity") or share >= threads.expected_automatic():
        return [None] * jobs
    allowed = sorted(os.sched_getaffinity(0))
    # Runs of the suite in several containers of one machine should not all start at its first CPU.
    first = random.randrange(len(allowed))
    return [{allowed[(first + job * share + i) % len(allowed)] for i in range(share)} for job in range(jobs)]


def start_on(cpus, command, **options):
    """A process that keeps to `cpus`, which it inherits from the thread that starts it."""
    if cpus is None:
        return subprocess.Popen(command, **options)
    before = os.sched_getaffinity(0)
    os.sched_setaffinity(0, cpus)
    try:
        return subprocess.Popen(command, **options)
    finally:
        os.sched_setaffinity(0, before)


def run_jobs(names, command, jobs, alone, started):
    """Runs command(name) for each of `names`, `jobs` at once in that order, and gives (name, result, text) as each ends; those of `alone` run first, with nothing beside them.
    Each run has a temporary directory and a share of the CPUs of its own, `started` takes the names begun, and what still runs when the caller leaves is stopped."""
    waiting, running, ended = sorted(names, key=lambda n: n not in alone), {}, queue.SimpleQueue()
    shares = job_cpus(jobs)

    def watch(name, process, folder):
        out, err = process.communicate()
        folder.cleanup()
        ended.put((name, process.returncode, out, err))

    def show(out, err):
        sys.stdout.write(out)
        sys.stdout.flush()
        sys.stderr.write(err)
        sys.stderr.flush()

    try:
        while waiting or running:
            while waiting and (not running or len(running) < jobs and not alone & {waiting[0], *running}):
                name = waiting.pop(0)
                folder = tempfile.TemporaryDirectory(prefix="llmx_job_", ignore_cleanup_errors=True)
                cpus = None if name in alone else shares.pop()
                process = start_on(cpus, command(name), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
                                   env=dict(os.environ, TMPDIR=folder.name, TEMP=folder.name, TMP=folder.name))
                watcher = threading.Thread(target=watch, args=(name, process, folder), daemon=True)
                running[name] = (process, watcher, cpus)
                started.add(name)
                watcher.start()
            name, status, out, err = ended.get()
            cpus = running.pop(name)[2]
            if name not in alone:
                shares.append(cpus)
            # The run's own summary, after its verdict, repeats it.
            show(re.sub(r"(?ms)^(component %s: (?:PASS|FAIL|SKIP) \([^\n]*\n).*" % re.escape(name), r"\1", out), err)
            yield (name,) + read_run(name, status, out)
    finally:
        for process, _, _ in running.values():
            process.terminate()
        for process, watcher, _ in running.values():
            watcher.join(60)
            process.kill()
            watcher.join(60)
        while not ended.empty():
            show(*ended.get()[2:])


def main():
    # A message can hold characters the console's code page cannot encode, as a non-ASCII path does on Windows, and printing it must not stop the run, so they print as escapes.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description="Run llmx tests against the selected binary.")
    parser.add_argument("--exe", default=common.EXE, help="path to the built llmx executable")
    parser.add_argument("--annotate", action="store_true", help="print the failed components as one GitHub workflow error annotation after the summary")
    parser.add_argument("--no-perf-floor", action="store_true", help="report timings without workstation-specific floors")
    parser.add_argument("--require-baseline", action="store_true", help="fail if any gate model pinned in tests/data/fixtures.json is absent")
    parser.add_argument("--require-tools", action="store_true",
                        help="fail, rather than skip, when a tool a component runs is not beside --exe, or numpy, which raw-blocks checks the spec decoders' numpy form with, or jinja2, which reference-consumer renders a chat prompt with, is not installed")
    parser.add_argument("--require-device-types", default=None, metavar="NAMES",
                        help="fail instead of skipping unsupported weight types named here, comma separated, e.g. Q8_0,Q4_K; does not require a component to exercise them")
    parser.add_argument("--device", default=None, help="run every command that takes --device on this backend, e.g. vulkan:0")
    parser.add_argument("--dtype", choices=["auto", "f32", "f16", "bf16", "int8"], help="request this activation dtype on every model command")
    parser.add_argument("--layer-shares", default=None,
                        help="with several devices in --device, their proportions of the layers, e.g. 1,1")
    parser.add_argument("--tensor-width", default=None,
                        help="with several devices in --device, split every layer across this many of them, e.g. 2 (docs/TENSOR-SPLIT.md)")
    parser.add_argument("--cache-type", default=None, choices=["f32", "f16"],
                        help="store both KV cache sides as this type in every command that takes --cache-type-k/-v")
    parser.add_argument("--load-mode", default=None, choices=["auto", "mapped", "direct"],
                        help="read every model's weights this way in every command that takes --load-mode")
    parser.add_argument("--machine", default=None, metavar="CLASS", help="the class of the machine a --gate run is on, whose `may` lines of --machine-skips apply")
    parser.add_argument("--machine-skips", default=None, metavar="FILE", help="the file of one site's `may` lines (docs/TESTS.md, The skip rule)")
    parser.add_argument("--gate", default=None, choices=list(skips.SUITE_GATES),
                        help="hold the run to a landing gate (tests/skips.py): its configuration, every component, --require-tools, and no skip that tests/data/expected_skips.txt does not list for it")
    parser.add_argument("--only", default=None, metavar="NAMES",
                        help="run only these components, comma separated, e.g. baseline or split,server")
    parser.add_argument("--skip", default=None, metavar="NAMES",
                        help="leave these components out, comma separated, e.g. docs,dead-code where another job reads the same tree")
    parser.add_argument("--shard", default=None, metavar="K/N",
                        help="run the K-th of N parts of the components, split by tests/data/component_times.txt so the parts take about as long, e.g. 2/4")
    parser.add_argument("--jobs", type=int, default=1, metavar="N",
                        help="run N components at once, longest first, each in a process with a temporary directory and a share of the CPUs of its own; perf with its floors runs alone")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs is 1 or more")
    if args.jobs > 1 and (args.tensor_width or "1") != "1":
        parser.error("--jobs above 1 does not go with --tensor-width: tensor groups that start on the same devices at once wait on each other")
    shard = re.fullmatch(r"([1-9]\d*)/([1-9]\d*)", args.shard or "")
    if args.shard is not None and (not shard or int(shard.group(1)) > int(shard.group(2))):
        parser.error("--shard is K/N with 1 <= K <= N, not %r" % args.shard)
    common.REQUIRED_DEVICE_TYPES = {}
    if args.gate and args.skip is not None:
        parser.error("gate %s runs every component; leave --skip out, or run without --gate" % args.gate)
    if args.require_device_types is not None:
        from spec_decode import TYPES
        names = {spec[0]: type_id for type_id, spec in TYPES.items()}
        required = args.require_device_types.split(",")
        unknown = [name for name in required if name not in names]
        if unknown:
            parser.error("unknown required device type %s; the types are %s"
                         % (", ".join(repr(name) for name in unknown), ", ".join(names)))
        common.REQUIRED_DEVICE_TYPES = {names[name]: name for name in required}
    expected = None
    if (args.machine or args.machine_skips) and not args.gate:
        parser.error("--machine and --machine-skips need --gate")
    if args.gate:
        fault = skips.configuration_fault(args.gate, args.device, args.tensor_width, args.dtype, args.only, os.environ.get("LLMX_BASELINE_GGUF"))
        if fault:
            parser.error(fault)
        try:
            expected = skips.read_expected(args.gate, args.machine, args.machine_skips)
        except (ValueError, OSError) as e:
            parser.error(str(e))
        args.require_tools = True
    common.EXE = os.path.abspath(args.exe)
    if args.device:
        os.environ["LLMX_DEVICE"] = args.device
    if args.dtype:
        os.environ["LLMX_DTYPE"] = args.dtype
    if args.cache_type:
        os.environ["LLMX_CACHE_TYPE"] = args.cache_type
    if args.layer_shares:
        os.environ["LLMX_LAYER_SHARES"] = args.layer_shares
    if args.tensor_width:
        os.environ["LLMX_TENSOR_WIDTH"] = args.tensor_width
    if args.load_mode:
        os.environ["LLMX_LOAD_MODE"] = args.load_mode
    if args.require_baseline:
        missing = baseline.missing_gate_models()
        if missing:
            parser.error("missing required HF fixtures: " + ", ".join(missing))
    components = [("dead-code", dead_code.run),
                  ("docs", docs_check.run),
                  ("arch-boundary", arch_boundary.run),
                  ("version", version.run),
                  ("cli", lambda: cli.run(require=args.require_tools)),
                  ("flags", flags.run),
                  ("reference-generator", lambda: reference_generator.run(require=args.require_tools)),
                  ("reference-consumer", lambda: reference_consumer.run(require=args.require_tools)),
                  ("device-reference", lambda: device_reference.run(require=args.require_tools)),
                  ("skips", skips.run),
                  ("code-compare", code_compare_tool.run),
                  ("roundtrip", roundtrip.run),
                  ("raw-blocks", lambda: raw_blocks.run(require=args.require_tools)),
                  ("perf", lambda: perf.run(enforce_floor=not args.no_perf_floor)),
                  ("tokenizer", tokenizer.run),
                  ("perplexity", perplexity.run),
                  ("f32", f32.run),
                  ("bench-parity", bench_parity.run),
                  ("safetensors", safetensors_dir.run),
                  ("half-weights", lambda: half_weights.run(require=args.require_tools)),
                  ("bf16-tile", bf16_tile.run),
                  ("moe", moe.run),
                  ("int8", int8.run),
                  ("mxfp4", lambda: mxfp4.run(require=args.require_tools)),
                  ("k-tile", k_tile.run),
                  ("q5-0", q5_0.run),
                  ("q2-k", q2_k.run),
                  ("q3-k", q3_k.run),
                  ("q5-1", q5_1.run),
                  ("iq4-nl", iq4_nl.run),
                  ("iq4-xs", iq4_xs.run),
                  ("iq3-s", iq3_s.run),
                  ("iq2-s", iq2_s.run),
                  ("iq2-xxs", iq2_small.run_xxs),
                  ("iq2-xs", iq2_small.run_xs),
                  ("iq3-xxs", iq3_xxs.run),
                  ("iq1", iq1.run),
                  ("low-bits", low_bits.run),
                  ("tq1-0", tq.run_tq1),
                  ("tq2-0", tq.run_tq2),
                  ("nvfp4", nvfp4.run),
                  ("qwen35", lambda: qwen35.run(require=args.require_tools)),
                  ("deepseek4", lambda: deepseek4.run(require=args.require_tools)),
                  ("minimax", lambda: minimax.run(require=args.require_tools)),
                  ("sensenova-loop", sensenova_loop.run),
                  ("nemochonk", lambda: nemochonk.run(require=args.require_tools)),
                  ("nemochonk-convert", lambda: convert_nemochonk.run(require=args.require_tools)),
                  ("inkling2", lambda: inkling2.run(require=args.require_tools)),
                  ("vision", lambda: vision.run(require=args.require_tools)),
                  ("image", image.run),
                  ("split", lambda: split.run(require=args.require_tools)),
                  ("tensor-split", lambda: tensor_split.run(require=args.require_tools)),
                  ("decode-probe", lambda: decode_probe.run(require=args.require_tools)),
                  ("drafters", lambda: drafters.run(require=args.require_tools)),
                  ("shards", shards.run),
                  ("server", lambda: server.run(require=args.require_tools)),
                  ("server-load", server_load_tool.run),
                  ("chat", chat.run),
                  ("threads", threads.run),
                  ("baseline", baseline.run)]
    suite = list(components)
    # An empty name, from --only "" or a stray comma, is refused like any other name the suite does not have.
    only, left_out = (None if names is None else names.split(",") for names in (args.only, args.skip))
    unknown = [name for name in (only or []) + (left_out or []) if name not in dict(components)]
    if unknown:
        parser.error("unknown component %s; the components are %s"
                     % (", ".join(repr(name) for name in unknown), ", ".join(name for name, _ in components)))
    components = [(name, fn) for name, fn in components if (only is None or name in only) and name not in (left_out or [])]
    if not components:
        parser.error("--skip leaves no component to run")
    if args.gate and "only" in skips.SUITE_GATES[args.gate]:
        components = [(name, fn) for name, fn in components if name in skips.SUITE_GATES[args.gate]["only"]]
    if shard or args.jobs > 1:
        try:
            times = skips.read_times(args.gate)
        except (ValueError, OSError) as e:
            parser.error(str(e))
        unknown = sorted(name for name in times if name not in {n for n, _ in suite})
        if unknown:
            parser.error("%s times components the suite does not have: %s" % (skips.TIMES, ", ".join(unknown)))
    if shard:
        part = skips.shard([name for name, _ in components], times, int(shard.group(1)), int(shard.group(2)))
        if not part:
            parser.error("shard %s has no components" % args.shard)
        components = [(name, fn) for name, fn in components if name in part]
        print("shard %s: %s" % (args.shard, ", ".join(part)), flush=True)
    if any(name not in TREE_ONLY for name, _ in components):
        common.exe_path()
    results = []
    outcomes = []
    started, stopped, stdout = set(), False, sys.stdout

    def finish(name, ok, text):
        outcomes.append((name, ok, text))
        history = skips.history_fault(common.ROOT) if args.gate and name == "docs" else None
        if history:
            print("docs: " + history)
            outcomes.append((name, True, "docs: " + history))
        results.append((name, ok))

    previous = signal.signal(signal.SIGTERM, stop)
    try:
        if args.jobs > 1:
            command = [sys.executable, "-X", "utf8", os.path.abspath(__file__), "--exe", common.EXE] + component_flags(args)
            order = sorted((name for name, _ in components), key=lambda name: -times.get(name, skips.UNTIMED))
            for outcome in run_jobs(order, lambda name: command + ["--only", name], args.jobs, set() if args.no_perf_floor else {"perf"}, started):
                finish(*outcome)
        for name, fn in components if args.jobs == 1 else []:
            started.add(name)
            print("component %s: START" % name, flush=True)
            began = time.time()
            tee = skips.Tee(stdout)
            try:
                sys.stdout = tee
                ok = fn()
            # A component that exits has not finished either, and must not end the run with a status of its own.
            except (Exception, SystemExit) as e:
                ok = False
                print("  error:", e)
                traceback.print_exc(file=sys.stdout)
            finally:
                sys.stdout = stdout
            finish(name, ok, tee.text())
            print("component %s: %s (%.1f s)" % (name, verdict(ok), time.time() - began), flush=True)
    except Stopped:
        stopped = True
    finally:
        sys.stdout = stdout
        signal.signal(signal.SIGTERM, previous)

    print()
    place = [name for name, _ in components]
    results.sort(key=lambda result: place.index(result[0]))
    failed = [n for n, ok in results if not ok]
    for n, ok in results:
        print("  %-10s %s" % (n, verdict(ok)))
    # A run stopped before its end fails: the component it stopped in, then those that never started.
    if stopped:
        done = {n for n, _ in results}
        for n in (n for n, _ in components if n not in done):
            print("  %-10s %s" % (n, "STOPPED" if n in started else "NOT RUN"))
        failed += ["stopped"]
    if args.annotate and failed:
        print("::error title=Suite components failed::%s" % ", ".join(failed))
    held = True
    if args.gate:
        faults = skips.suite_faults(expected, outcomes, [n for n, _ in components], sharded=bool(shard))
        held = skips.report(args.gate, faults + (["the run was stopped before its end"] if stopped else []))
    sys.stdout.flush()
    return 1 if failed or not held else 0


if __name__ == "__main__":
    sys.exit(main())
