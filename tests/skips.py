"""The skip rule of the landing gates (docs/TESTS.md, The skip rule): under a gate a skip tests/data/expected_skips.txt does not list, a pass that printed nothing and a test that did not run are failures.

run_tests.py --gate NAME holds the suite to it; a CTest run is held to it by

    python -X utf8 tests/skips.py ctest --gate NAME --build DIR
"""

import argparse
import contextlib
import hashlib
import io
import os
import re
import signal
import subprocess
import sys
import tempfile
import unittest
import unittest.mock as mock
import xml.etree.ElementTree as ElementTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common

LIST = os.path.join(common.ROOT, "tests", "data", "expected_skips.txt")
# Each suite component's recorded seconds in a gate, `gate component seconds` a line, by which --shard balances its shards and --jobs orders its runs.
TIMES = os.path.join(common.ROOT, "tests", "data", "component_times.txt")
# The seconds --shard and --jobs count for a component that no gate has a time for.
UNTIMED = 60.0

# The suite's gates: the devices' backend and count, the tensor width and dtype each must be run with, and the components it runs where that is not all of them.
SUITE_GATES = {
    "cpu": {"backend": "cpu", "devices": 1, "width": "1", "dtype": None},
    "rocm": {"backend": "rocm", "devices": 1, "width": "1", "dtype": None},
    "rocm-int8": {"backend": "rocm", "devices": 1, "width": "1", "dtype": "int8"},
    "rocm-pair": {"backend": "rocm", "devices": 2, "width": "1", "dtype": None, "only": ["qwen35", "deepseek4", "inkling2"]},
    "rocm-width2": {"backend": "rocm", "devices": 2, "width": "2", "dtype": None},
    "vulkan-server": {"backend": "vulkan", "devices": 1, "width": "1", "dtype": None, "only": ["server"]},
}
# The gates a machine file's line may not name for these components, None being all: no machine may excuse their absent files or history.
HELD = {"baseline": None, "docs": None, "dead-code": None, "skips": None, "vision": ("rocm", "rocm-int8", "rocm-width2")}
# The only tests a machine file's line may name, and what a machine pattern may not match: a skip line of any wording, a whole skip or missing history.
MACHINE_MAY = {"reference-generator", "deepseek4", "vision", "json", "backend-vulkan", "q2-k-vulkan", "q3-k-vulkan", "vulkan-lifetime", "vulkan-quantization", "vulkan-sum"}
CANARIES = ("SKIP", "skipped", "not checked", "not compared", "[skip]", "unavailable", "x: SKIP - y", "CTest skipped it: x", "docs: history missing: x is a shallow clone", "docs: history missing: x is no checkout git reads")
# The file every suite gate that runs the baseline component checks, which LLMX_BASELINE_GGUF names.
BASELINE = "Qwen3-0.6B-Q8_0.gguf"
# CTest's gates, with the regular expression of the tests a gate runs where that is not all of them.
CTEST_GATES = {"ctest-cpu": None, "ctest-rocm": None, "ctest-vulkan": None, "ctest-cuda": "^(cuda-sass|gpu-core|gpu-core-copies|gpu-port|cuda-driver)$"}

# Tests a gate's build must register, so a build without the gate's backend does not pass on the tests it has.
CTEST_REQUIRED = {"ctest-cpu": [], "ctest-rocm": ["backend-rocm", "rocm-runtime", "rocm-isa"], "ctest-vulkan": ["backend-vulkan", "vulkan-buffer", "vulkan-sum"],
                  "ctest-cuda": ["cuda-sass", "gpu-core", "gpu-core-copies", "gpu-port", "cuda-driver"]}

# What a suite component prints where it leaves a check out; unittest's own totals only count what the runner prints by name.
SUITE_SKIP = re.compile(r"\bSKIP\b|\bskipped\b|\bnot (?:checked|compared)\b|\bhistory missing\b|\[skip\]")
UNITTEST_TOTAL = re.compile(r"(?:OK|FAILED) \(")
# C++ tests word theirs more freely, so CTest's pattern is wider and the list names the hits that are no skip.
CTEST_SKIP = re.compile(r"\bskip(?:s|ped)?\b|\bnot (?:checked|compared)\b|\bhistory missing\b|\bunavailable\b|\bno second device\b|\bnot built\b|\brefuses\b", re.I)


class Expected:
    """The tree's lines for one gate and those a machine file has for the run's machine class, which counts the occurrences of each."""

    def __init__(self, gate, text, machine=None, machine_text=""):
        self.lines = []
        self.seen = set()
        self.classes = set()
        self.machine = machine
        for source, content in (("expected_skips.txt", text), ("machine file", machine_text)):
            for number, line in enumerate(content.splitlines(), 1):
                if line.strip() and not line.startswith("#"):
                    self.add(gate, source, number, line)

    def add(self, gate, source, number, line):
        fields = [f.strip() for f in line.split(" | ")]
        kind = "always" if source == "expected_skips.txt" else "may@[a-z0-9-]+"
        if len(fields) != 5 or not all(fields) or not re.fullmatch(kind, fields[1]):
            raise ValueError("%s:%d: not `gates | %s | test | pattern | reason`" % (source, number, "always" if kind == "always" else "may@CLASS"))
        gates = fields[0].split(",")
        unknown = [g for g in gates if g not in SUITE_GATES and g not in CTEST_GATES]
        if unknown:
            raise ValueError("%s:%d: unknown gate %s" % (source, number, ", ".join(unknown)))
        pattern = re.compile(fields[3])
        if pattern.search("") or pattern.search("history missing"):
            raise ValueError("%s:%d: the pattern matches any line, or missing history" % (source, number))
        if source == "machine file":
            if fields[2] not in MACHINE_MAY:
                raise ValueError("%s:%d: a machine may excuse only %s, not %s" % (source, number, ", ".join(sorted(MACHINE_MAY)), fields[2]))
            if any(pattern.search(c) for c in CANARIES):
                raise ValueError("%s:%d: the pattern matches a bare skip, a whole skip or missing history" % (source, number))
            if fields[2] in HELD and (HELD[fields[2]] is None or set(gates) & set(HELD[fields[2]])):
                raise ValueError("%s:%d: no machine may excuse %s in these gates" % (source, number, fields[2]))
            self.classes.add(fields[1])
        if gate in gates and fields[1] in ("always", "may@%s" % self.machine):
            self.lines.append(((source, number), fields[1], fields[2], pattern))

    def allows(self, test, text, whole=False):
        """Whether a line lists this skip, a machine's lines not counting for a whole component; every line that does is counted, so one covered by two leaves neither stale."""
        hits = [n for n, when, name, pattern in self.lines if name == test and pattern.search(text) and not (whole and when != "always")]
        self.seen.update(hits)
        return bool(hits)

    def stale(self, within=None):
        """The `always` lines that did not occur, of the components `within` where a shard ran only those."""
        return ["line %d of expected_skips.txt (%s) did not occur: the skip is gone, so its line goes too" % (at[1], name)
                for at, when, name, _ in self.lines if when == "always" and at not in self.seen and (within is None or name in within)]


def read_expected(gate, machine=None, machine_skips=None):
    """The gate's lines; a machine class and the file that has its lines come together, and the file must have that class."""
    if (machine is None) != (machine_skips is None):
        raise ValueError("--machine and --machine-skips go together")
    with open(LIST, encoding="utf-8") as f:
        text = f.read()
    if machine_skips is None:
        return Expected(gate, text)
    with open(machine_skips, "rb") as f:
        data = f.read()
    expected = Expected(gate, text, machine, data.decode("utf-8"))
    if "may@%s" % machine not in expected.classes:
        raise ValueError("%s has no line for machine class %s" % (machine_skips, machine))
    print("gate %s: machine class %s, %d lines of %s sha256 %s" % (gate, machine, sum(w != "always" for _, w, _, _ in expected.lines), machine_skips, hashlib.sha256(data).hexdigest()))
    return expected


class Tee:
    """Standard output that also keeps what is written to it."""

    def __init__(self, stream):
        self.stream, self.parts = stream, []

    def write(self, text):
        self.parts.append(text)
        return self.stream.write(text)

    def __getattr__(self, name):
        return getattr(self.stream, name)

    def text(self):
        return "".join(self.parts)


def configuration_fault(gate, device, width, dtype, only, baseline):
    """Why a suite run's flags, or the file LLMX_BASELINE_GGUF names, are not its gate's, or None."""
    want = SUITE_GATES[gate]
    devices = (device or "cpu").split(",")
    if {d.split(":")[0] for d in devices} != {want["backend"]} or len(set(devices)) != want["devices"] or len(devices) != want["devices"]:
        return "gate %s runs on %d %s device(s), not on %s" % (gate, want["devices"], want["backend"], device or "cpu")
    if (width or "1") != want["width"]:
        return "gate %s runs at tensor width %s" % (gate, want["width"])
    if dtype != want["dtype"]:
        return "gate %s runs at dtype %s" % (gate, want["dtype"] or "auto, without --dtype")
    if only is not None:
        return "gate %s runs its own components; leave --only out, or run without --gate" % gate
    if "only" not in want and (os.path.basename(baseline or "") != BASELINE or not os.path.exists(baseline)):
        return "gate %s needs LLMX_BASELINE_GGUF to name a %s that exists, not %s" % (gate, BASELINE, baseline)
    return None


def history_fault(root):
    """Why git's history of a tree cannot be compared with, or None: a check that finds none may say nothing, and in a shallow clone every file's last commit is the oldest one fetched."""
    def git(*args):
        try:
            p = subprocess.run(["git", "-C", root] + list(args), capture_output=True, text=True, encoding="utf-8", errors="replace")
        except FileNotFoundError:
            return "git was not found"
        return p.stdout.strip() if p.returncode == 0 else "failed"
    top = git("rev-parse", "--show-prefix")
    if top or git("rev-parse", "HEAD") == "failed":
        return "history missing: %s is no checkout git reads" % root
    if git("rev-parse", "--is-shallow-repository") != "false":
        return "history missing: %s is a shallow clone" % root
    return None


def suite_faults(expected, outcomes, names=(), sharded=False):
    """The faults of a suite run of the components `names`, whose outcomes are (component, result, printed text); a shard's run holds only its own components' lines."""
    faults = []
    for name, result, text in outcomes:
        lines = [l.strip() for l in text.splitlines() if SUITE_SKIP.search(l) and not UNITTEST_TOTAL.match(l)]
        for line in lines:
            if not expected.allows(name, line, result == common.SKIPPED):
                faults.append("%s: unexpected skip: %s" % (name, line))
        if result == common.SKIPPED and not lines:
            faults.append("%s: skipped without saying why" % name)
        if result != common.SKIPPED and result and not text.strip():
            faults.append("%s: passed and printed nothing" % name)
    unfinished = [n for n in names if n not in {name for name, _, _ in outcomes}]
    faults += ["%s: did not run to its end" % n for n in unfinished]
    failed = {name for name, result, _ in outcomes if not result} | set(unfinished)
    # A component that failed or was cut stopped before its later skips.
    return faults + [s for s in expected.stale(set(names) if sharded else None) if not any("(%s)" % name in s for name in failed)]


def read_times(gate, path=TIMES):
    """Each component's recorded seconds in the gate, or where the gate has none, its longest in any gate."""
    own, longest = {}, {}
    with open(path, encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            fields = line.split()
            if not fields or line.startswith("#"):
                continue
            if len(fields) != 3 or fields[0] not in SUITE_GATES or not re.fullmatch(r"\d+(?:\.\d+)?", fields[2]):
                raise ValueError("%s:%d: not `gate component seconds` of a suite gate" % (path, number))
            if fields[0] == gate:
                own[fields[1]] = float(fields[2])
            longest[fields[1]] = max(float(fields[2]), longest.get(fields[1], 0.0))
    return {**longest, **own}


def shard(names, times, k, n):
    """The components of shard k of n, in the suite's order: longest first, each goes to the shard with the least time so far, the lowest on a tie."""
    load, owner = [0.0] * n, {}
    for name in sorted(names, key=lambda c: (-times.get(c, UNTIMED), names.index(c))):
        owner[name] = min(range(n), key=lambda s: (load[s], s))
        load[owner[name]] += times.get(name, UNTIMED)
    return [c for c in names if owner[c] == k - 1]


def ctest_faults(expected, names, report):
    """The faults of a CTest run of `names`, from its JUnit report's text."""
    faults, ran = [], set()
    for case in ElementTree.fromstring(report).iter("testcase"):
        name, status = case.get("name"), case.get("status")
        text = case.findtext("system-out") or ""
        lines = [l.strip() for l in text.splitlines() if CTEST_SKIP.search(l)]
        ran.add(name)
        if status == "run":
            faults += ["%s: unexpected skip in a pass: %s" % (name, l[:300]) for l in lines if not expected.allows(name, l)]
            if not text.strip():
                faults.append("%s: passed and printed nothing" % name)
        elif status == "notrun":
            why = text.strip() or "no output"
            if not expected.allows(name, "CTest skipped it: " + why):
                faults.append("%s: unexpected skip: %s" % (name, why[:300]))
        else:
            faults.append("%s: %s" % (name, status))
    faults += ["%s: did not run" % n for n in sorted(set(names) - ran)]
    if not ran:
        faults.append("no test ran")
    return faults + expected.stale()


def report(gate, faults):
    for fault in faults:
        print("gate %s: %s" % (gate, fault))
    print("gate %s: %s" % (gate, "%d fault(s)" % len(faults) if faults else "every skip is listed"))
    return not faults


def ctest(gate, build, timeout, machine=None, machine_skips=None):
    select = ["-R", CTEST_GATES[gate]] if CTEST_GATES[gate] else []
    build = os.path.abspath(build)
    listed = subprocess.run(["ctest", "-N"] + select, cwd=build, capture_output=True, text=True)
    names = re.findall(r"^ *Test +#\d+: (\S+)", listed.stdout, re.M)
    if listed.returncode or not names:
        print("gate %s: %s registers no test\n%s" % (gate, build, listed.stdout + listed.stderr))
        return False
    absent = [n for n in CTEST_REQUIRED[gate] if n not in names]
    if absent:
        print("gate %s: the build does not register %s" % (gate, ", ".join(absent)))
        return False
    expected = read_expected(gate, machine, machine_skips)
    with tempfile.TemporaryDirectory(prefix="llmx_gate_") as directory:
        path = os.path.join(directory, "report.xml")
        limit = str(1 << 26)
        rc = subprocess.run(["ctest", "-C", "Release", "--output-on-failure", "--timeout", str(timeout), "--output-junit", path,
                             "--test-output-size-passed", limit, "--test-output-size-failed", limit] + select, cwd=build).returncode
        if not os.path.exists(path):
            print("gate %s: CTest wrote no report (exit %d)" % (gate, rc))
            return False
        with open(path, encoding="utf-8", errors="replace") as f:
            faults = ctest_faults(expected, names, f.read())
    print("gate %s: ctest exit %d, %d tests" % (gate, rc, len(names)))
    return report(gate, faults) and rc == 0


class SkipRule(unittest.TestCase):
    def expected(self, *lines):
        return Expected("rocm", "\n".join(lines))

    def test_a_new_skip_fails_and_a_listed_one_does_not(self):
        outcome = [("vision", True, "vision: checked\nvision: SKIP - not on disk\n")]
        self.assertEqual(suite_faults(self.expected(), outcome), ["vision: unexpected skip: vision: SKIP - not on disk"])
        self.assertEqual(suite_faults(self.expected("rocm | always | vision | not on disk | r"), outcome), [])
        for other in ("cpu | always | vision | not on disk | r", "rocm | always | chat | not on disk | r", "rocm | always | vision | refused | r"):
            self.assertIn("vision: unexpected skip: vision: SKIP - not on disk", suite_faults(self.expected(other), outcome))

    def test_the_wordings_components_use(self):
        for line in ("flags: skipped, each flag", "x: scratch not checked - no tool", "x: the list not compared - no tool", "roundtrip: unavailable [skip]", "x: SKIP the cut pass", "docs: history missing: a shallow clone"):
            self.assertEqual(len(suite_faults(self.expected(), [("x", True, line)])), 1, line)
        for line in ("OK (skipped=3)", "the Engram skip moves top-1", "so nothing was compared"):
            self.assertEqual(suite_faults(self.expected(), [("x", True, line)]), [], line)

    def test_a_tree_without_its_history_is_a_fault(self):
        def git(at, *args):
            subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", "-C", at] + list(args), check=True, capture_output=True)
        with tempfile.TemporaryDirectory(prefix="llmx_gate_") as directory:
            full, shallow = os.path.join(directory, "full"), os.path.join(directory, "shallow")
            os.mkdir(full)
            self.assertIn("no checkout", history_fault(full))
            git(full, "init", "-q")
            self.assertIn("no checkout", history_fault(full))
            for message in ("a", "b", "c"):
                git(full, "commit", "-q", "--allow-empty", "-m", message)
            self.assertIsNone(history_fault(full))
            os.mkdir(os.path.join(full, "inside"))
            self.assertIn("no checkout", history_fault(os.path.join(full, "inside")))
            git(directory, "clone", "-q", "--depth", "2", "file://" + full.replace(os.sep, "/"), shallow)
            self.assertIn("shallow", history_fault(shallow))
        self.assertEqual(suite_faults(self.expected(), [("docs", True, "docs: history missing: x is a shallow clone")]), ["docs: unexpected skip: docs: history missing: x is a shallow clone"])

    def test_a_component_that_skips_or_passes_in_silence_fails(self):
        self.assertEqual(suite_faults(self.expected(), [("x", common.SKIPPED, "")]), ["x: skipped without saying why"])
        self.assertEqual(suite_faults(self.expected(), [("x", True, "\n")]), ["x: passed and printed nothing"])

    def test_a_line_that_no_longer_occurs_fails_unless_it_may(self):
        outcome = [("deepseek4", True, "x: all checked")]
        self.assertEqual(len(suite_faults(self.expected("rocm | always | deepseek4 | gone | r"), outcome)), 1)
        self.assertEqual(suite_faults(Expected("rocm", "", "gpu-host", "rocm | may@gpu-host | deepseek4 | gone | r"), outcome), [])
        self.assertEqual(suite_faults(self.expected("rocm | always | deepseek4 | gone | r"), [("deepseek4", False, "failed")]), [])

    def test_a_component_without_an_outcome_fails(self):
        line, outcome = "rocm | always | b | gone | r", [("a", True, "a: checked")]
        self.assertEqual(suite_faults(self.expected(line), outcome, ["a", "b"]), ["b: did not run to its end"])
        self.assertEqual(suite_faults(self.expected(), outcome, ["a"]), [])

    def test_a_shard_holds_only_its_own_lines(self):
        lines, outcome = ("rocm | always | a | gone | r", "rocm | always | b | gone | r"), [("a", True, "a: checked")]
        self.assertEqual(len(suite_faults(self.expected(*lines), outcome, ["a"])), 2)
        faults = suite_faults(self.expected(*lines), outcome, ["a"], sharded=True)
        self.assertEqual(len(faults), 1)
        self.assertIn("(a)", faults[0])

    def test_shards_split_every_component_once_by_time(self):
        names, times = ["a", "b", "c", "d", "e", "f"], {"a": 1, "b": 9, "c": 5, "d": 4, "e": 3, "f": 0}
        parts = [shard(names, times, k, 3) for k in (1, 2, 3)]
        self.assertEqual(parts, [["b"], ["a", "c", "f"], ["d", "e"]])
        self.assertEqual(sorted(sum(parts, [])), names)
        self.assertEqual(shard(names, times, 1, 1), names)
        self.assertEqual(shard(["x", "y"], {}, 2, 2), ["y"])
        with tempfile.TemporaryDirectory(prefix="llmx_gate_") as directory:
            path = os.path.join(directory, "times.txt")
            with open(path, "w", encoding="utf-8") as f:
                f.write("# c\nrocm a 5\nrocm-width2 a 9\nrocm-width2 b 2.5\n")
            self.assertEqual(read_times("rocm", path), {"a": 5.0, "b": 2.5})
            self.assertEqual(read_times("cpu", path), {"a": 9.0, "b": 2.5})
            for bad in ("rocm a", "rocm a x", "nogate a 1", "rocm a 1 2"):
                with open(path, "w", encoding="utf-8") as f:
                    f.write(bad + "\n")
                with self.assertRaises(ValueError, msg=bad):
                    read_times("rocm", path)
        self.assertTrue(read_times("rocm"))

    def run_jobs(self, scripts, jobs, alone=(), take=None):
        """The results run_tests.run_jobs gives for components whose runs are these Python scripts in one folder, the first `take` alone where given, and what it printed."""
        import run_tests
        text, started, results = io.StringIO(), set(), []
        with tempfile.TemporaryDirectory(prefix="llmx_gate_") as directory, contextlib.redirect_stdout(text), contextlib.redirect_stderr(text):
            lead = "import os, sys, tempfile, time\nat = %r\ndef until(name):\n    end = time.time() + 60\n    while not os.path.exists(os.path.join(at, name)):\n" \
                   "        assert time.time() < end, name\n        time.sleep(0.01)\ndef mark(name):\n    open(os.path.join(at, name), 'w').close()\n" % directory
            runs = run_tests.run_jobs(list(scripts), lambda name: [sys.executable, "-c", lead + scripts[name]], jobs, set(alone), started)
            for result in runs:
                results.append(result)
                if len(results) == take:
                    runs.close()
        return results, text.getvalue(), started

    def test_jobs_run_at_once_and_each_gives_its_own_verdict(self):
        say = "print('component %s: START\\n%s: checked\\ncomponent %s: %s (0.1 s)\\n\\n  %s own summary'); sys.exit(%d)\n"
        full = lambda name, word="PASS", status=0: say % (name, name, name, word, name, status)
        # a and b each wait for the other, so they end only side by side.
        results, text, started = self.run_jobs({"a": "mark('a'); until('b')\n" + full("a"), "b": "mark('b'); until('a')\n" + full("b", "SKIP"), "c": full("c", "FAIL", 1),
                                                "gone": "print('component gone: START')\n", "status": full("status", "PASS", 3), "quiet": full("quiet", "FAIL", 0),
                                                "other": full("b"), "twice": full("twice").replace("; sys.exit(0)", "") + full("twice")}, 2)
        self.assertEqual({name: ok for name, ok, _ in results}, {"a": True, "b": common.SKIPPED, **dict.fromkeys(("c", "gone", "status", "quiet", "other", "twice"), False)}, text)
        self.assertEqual((len(results), started), (8, {name for name, _, _ in results}))
        self.assertEqual({name: out for name, _, out in results}["a"], "a: checked\n")
        self.assertNotIn("a own summary", text)
        self.assertIn("the run of gone ended with exit status 0 and no verdict", text)

    def test_a_job_that_runs_alone_and_the_jobs_own_folders(self):
        beside = "mark('on-%s'); print(tempfile.gettempdir()); assert os.listdir(tempfile.gettempdir()) == []; open(os.path.join(tempfile.gettempdir(), 'left'), 'w').close()\n"
        scripts = {name: beside % name + "print('component %s: PASS (0.1 s)')\n" % name for name in ("a", "b")}
        scripts["perf"] = "time.sleep(0.5); assert not [n for n in os.listdir(at) if n.startswith('on-')]\nprint('component perf: PASS (0.1 s)')\n"
        results, text, _ = self.run_jobs(scripts, 3, {"perf"})
        self.assertEqual((results[0][0], [ok for _, ok, _ in results]), ("perf", [True] * 3), text)
        folders = [line for line in text.splitlines() if "llmx_job_" in line]
        self.assertEqual((len(set(folders)), [f for f in folders if os.path.exists(f)]), (2, []), text)

    def test_jobs_keep_to_their_own_cpus(self):
        import run_tests
        with mock.patch.object(run_tests.threads, "expected_automatic", lambda: 8), mock.patch.object(os, "sched_getaffinity", lambda pid: set(range(10, 30)), create=True), \
                mock.patch.object(os, "sched_setaffinity", lambda pid, cpus: None, create=True):
            shares = run_tests.job_cpus(4)
            self.assertEqual(([len(s) for s in shares], len(set().union(*shares))), ([2] * 4, 8), shares)
            self.assertEqual(run_tests.job_cpus(1), [None])
        if hasattr(os, "sched_setaffinity") and len(os.sched_getaffinity(0)) > 1:
            before = os.sched_getaffinity(0)
            process = run_tests.start_on({min(before)}, [sys.executable, "-c", "import os; print(os.sched_getaffinity(0))"], stdout=subprocess.PIPE, text=True)
            self.assertEqual((process.communicate()[0], os.sched_getaffinity(0)), ("{%d}\n" % min(before), before))

    def test_jobs_left_early_are_stopped(self):
        results, _, started = self.run_jobs({"a": "print('component a: PASS (0.1 s)')\n", "long": "time.sleep(600)\n", "never": ""}, 2, take=1)
        self.assertEqual(([name for name, _, _ in results], started), (["a"], {"a", "long"}))

    def test_the_suite_in_jobs(self):
        import run_tests
        runner = [sys.executable, "-X", "utf8", os.path.join(common.ROOT, "tests", "run_tests.py"), "--exe", sys.executable, "--no-perf-floor"]
        p = subprocess.run(runner + ["--jobs", "2", "--only", "version,arch-boundary"], capture_output=True, text=True, encoding="utf-8", errors="replace")
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertRegex(p.stdout.rsplit("\n\n", 1)[1], r"^  arch-boundary +PASS\n  version +FAIL\n$")
        for flags, text in ((["--jobs", "0"], "--jobs is 1 or more"), (["--jobs", "2", "--tensor-width", "2"], "--jobs above 1 does not go with --tensor-width")):
            p = subprocess.run(runner + flags, capture_output=True, text=True, encoding="utf-8", errors="replace")
            self.assertEqual((p.returncode, text in p.stderr), (2, True), p.stderr)
        args = argparse.Namespace(exe="x", only="a", jobs=4, gate="cpu", no_perf_floor=True, require_tools=False, device="rocm:0,rocm:1", dtype=None)
        self.assertEqual(run_tests.component_flags(args), ["--no-perf-floor", "--device=rocm:0,rocm:1"])

    def test_the_executable_is_asked_for_where_a_component_runs_it(self):
        with tempfile.TemporaryDirectory(prefix="llmx_gate_") as directory:
            for only, found in (("arch-boundary", True), ("version", False), ("arch-boundary,version", False), ("docs", False)):
                p = subprocess.run([sys.executable, "-X", "utf8", os.path.join(common.ROOT, "tests", "run_tests.py"), "--exe", os.path.join(directory, "none"), "--only", only],
                                   capture_output=True, text=True, encoding="utf-8", errors="replace")
                self.assertEqual((p.returncode == 0, "Executable not found" in p.stderr, "START" in p.stdout), (found, not found, found), p.stdout + p.stderr)

    def run_pair_gate(self, stop):
        """The exit status and output of a rocm-pair gate whose second component is `stop`."""
        import deepseek4, inkling2, qwen35, run_tests
        text, args = io.StringIO(), ["run_tests.py", "--exe", sys.executable, "--device", "rocm:0,rocm:1", "--gate", "rocm-pair"]
        say = lambda *a, **k: print("checked") or True
        with mock.patch.object(sys, "argv", args), mock.patch.object(common, "EXE", sys.executable), mock.patch.dict(os.environ), \
                mock.patch.object(run_tests.skips, "LIST", os.devnull), \
                mock.patch.object(qwen35, "run", say), mock.patch.object(deepseek4, "run", lambda *a, **k: stop()), mock.patch.object(inkling2, "run", say), \
                contextlib.redirect_stdout(text):
            status = run_tests.main()
            self.assertIs(sys.stdout, text)
        return status, text.getvalue()

    def test_a_stopped_gate_is_never_held(self):
        handler = signal.getsignal(signal.SIGTERM)
        status, out = self.run_pair_gate(lambda: print("checked") or True)
        self.assertEqual((status, "every skip is listed" in out), (0, True), out)

        def leave():
            print("x: SKIP - cut")
            sys.exit(0)
        for stop, faults in ((lambda: signal.raise_signal(signal.SIGTERM), ("deepseek4: did not run to its end", "inkling2: did not run to its end", "the run was stopped before its end")),
                             (leave, ("deepseek4: unexpected skip: x: SKIP - cut",))):
            status, out = self.run_pair_gate(stop)
            self.assertEqual(status, 1, out)
            self.assertNotIn("every skip is listed", out)
            for fault in faults:
                self.assertIn("gate rocm-pair: " + fault, out)
        self.assertEqual(signal.getsignal(signal.SIGTERM), handler)

    def test_a_may_line_applies_on_its_machine_alone(self):
        outcome, line = [("deepseek4", True, "x: SKIP - no file")], "rocm | may@gpu-host | deepseek4 | no file | r"
        for machine, count in (("gpu-host", 0), ("cpu-host", 1), (None, 1)):
            self.assertEqual(len(suite_faults(Expected("rocm", "", machine, line), outcome)), count, machine)

    def test_a_machine_file_goes_with_its_class(self):
        with tempfile.TemporaryDirectory(prefix="llmx_gate_") as directory:
            path = os.path.join(directory, "site.txt")
            with open(path, "w", encoding="utf-8") as f:
                f.write("rocm | may@gpu-host | deepseek4 | no file | r\n")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertTrue(read_expected("rocm", "gpu-host", path).allows("deepseek4", "x: no file"))
            for machine, file in (("gpu-host", None), (None, path), ("cpu-host", path)):
                with self.assertRaises(ValueError, msg=machine):
                    read_expected("rocm", machine, file)

    def test_a_machine_file_cannot_hide_a_failure(self):
        line = "rocm | may@gpu-host | %s | %s | r"
        for test, pattern in (("server", "no file"), ("deepseek4", "SKIP"), ("deepseek4", "(?i)skip|not checked"), ("deepseek4", "unavailable"), ("deepseek4", "history missing"), ("json", "CTest skipped it")):
            with self.assertRaises(ValueError, msg=(test, pattern)):
                Expected("rocm", "", "gpu-host", line % (test, pattern))
        whole = [("deepseek4", common.SKIPPED, "deepseek4: SKIP - no file")]
        self.assertEqual(len(suite_faults(Expected("rocm", "", "gpu-host", line % ("deepseek4", "no file")), whole)), 1)
        self.assertEqual(suite_faults(self.expected("rocm | always | deepseek4 | no file | r"), whole), [])

    def test_an_absent_gate_file_fails(self):
        for gate in (g for g, want in SUITE_GATES.items() if "only" not in want):
            expected = read_expected(gate)
            for line in ("baseline-ppl[%s]: SKIP - fixture model not on disk" % BASELINE, "baseline-logits: SKIP - no fixture model on disk"):
                self.assertFalse(expected.allows("baseline", line), (gate, line))
            for repo in ("unsloth/Qwen3.5-0.8B-GGUF", "unsloth/Inkling-2-Mini-GGUF"):
                self.assertFalse(expected.allows("vision", "vision: file-exact %s mmproj-BF16.gguf SKIP - not on disk" % repo), gate)
        Expected("cpu", "", "cpu-host", "cpu | may@cpu-host | vision | not on disk | r")
        for line in ("cpu | may@cpu-host | baseline | not on disk | r", "cpu,rocm | may@gpu-host | vision | not on disk | r", "rocm-int8 | may@gpu-host | vision | not on disk | r", "cpu | may@cpu-host | docs | shallow | r"):
            with self.assertRaises(ValueError, msg=line):
                Expected("cpu", "", "cpu-host", line)

    def test_malformed_lines_are_refused(self):
        for line in ("rocm | always | x | p", "rocm | often | x | p | r", "rcom | always | x | p | r", "rocm | always | x | .* | r", "rocm | always | x | history | r", "rocm | may@gpu-host | x | p | r"):
            with self.assertRaises(ValueError, msg=line):
                self.expected(line)
        for line in ("rocm | always | x | p | r", "rocm | may | x | p | r", "rocm | may@ | x | p | r", "rocm | may@gpu-host | x | p |"):
            with self.assertRaises(ValueError, msg=line):
                Expected("rocm", "", "gpu-host", line)

    def test_a_gate_runs_in_its_own_configuration(self):
        with tempfile.TemporaryDirectory(prefix="llmx_gate_") as directory:
            path = os.path.join(directory, BASELINE)
            self.assertIsNotNone(configuration_fault("cpu", None, None, None, None, path))
            open(path, "wb").close()
            self.gate_configurations(path)

    def gate_configurations(self, path):
        self.assertIsNone(configuration_fault("rocm-width2", "rocm:0,rocm:1", "2", None, None, path))
        self.assertIsNone(configuration_fault("cpu", None, None, None, None, path))
        self.assertIsNone(configuration_fault("rocm-pair", "rocm:0,rocm:1", None, None, None, None))
        for other in (None, __file__):
            self.assertIsNotNone(configuration_fault("cpu", None, None, None, None, other))
        for args in (("rocm", "vulkan:0", None, None, None), ("rocm", None, None, None, None), ("rocm-width2", "rocm:0,rocm:1", None, None, None), ("rocm-width2", "rocm:0,rocm:0", "2", None, None),
                     ("rocm-int8", "rocm:0", None, None, None), ("rocm", "rocm:0", None, "int8", None), ("rocm", "rocm:0", None, None, "server")):
            self.assertIsNotNone(configuration_fault(*args, path), args)

    def junit(self, *cases):
        return "<testsuite>%s</testsuite>" % "".join('<testcase name="%s" status="%s"><system-out>%s</system-out></testcase>' % c for c in cases)

    def test_ctest(self):
        def faults(*cases, names=("a",), lines=()):
            return ctest_faults(self.expected(*lines), names, self.junit(*cases))
        self.assertEqual(faults(("a", "run", "a: 3 checks pass")), [])
        self.assertEqual(faults(("a", "run", "a: no device, device cases skipped")), ["a: unexpected skip in a pass: a: no device, device cases skipped"])
        self.assertEqual(faults(("a", "run", " ")), ["a: passed and printed nothing"])
        self.assertEqual(faults(("a", "notrun", "no device")), ["a: unexpected skip: no device"])
        self.assertEqual(faults(("a", "notrun", "no device"), lines=["rocm | always | a | ^CTest skipped it: no device | r"]), [])
        self.assertEqual(faults(("a", "fail", "boom")), ["a: fail"])
        self.assertEqual(faults(("a", "run", "done"), names=("a", "b")), ["b: did not run"])
        self.assertIn("no test ran", faults(names=()))

    def test_the_cuda_driver_pass_is_no_skip(self):
        message = "a driver that does not initialise is unavailable once every call resolved: cuda: the driver did not initialise"
        line = "ctest-cuda | always | cuda-driver | ^PASS %s$ | r" % message
        def faults(name, text):
            return ctest_faults(Expected("ctest-cuda", line), (name,), self.junit((name, "run", text)))
        self.assertEqual(faults("cuda-driver", "PASS " + message), [])
        for text in ("SKIP " + message, "PASS a driver that does not initialise is unavailable: cuda: no driver", "PASS " + message + " twice"):
            self.assertTrue(any("unexpected skip in a pass" in f for f in faults("cuda-driver", text)), text)
        self.assertTrue(any("unexpected skip in a pass" in f for f in faults("other", "PASS " + message)))

    def test_the_tree_s_list_is_well_formed(self):
        for gate in list(SUITE_GATES) + list(CTEST_GATES):
            read_expected(gate)

    def test_the_cache_type_skips_are_the_documented_list(self):
        self.assertEqual(documented_cache_skips(), cache_skipping_components())


def cache_skipping_components():
    """The suite components whose module calls the cache-type skip of `common`, itself or through `block_fixture.run_family`."""
    tests = os.path.join(common.ROOT, "tests")
    with open(os.path.join(tests, "run_tests.py"), encoding="utf-8") as f:
        table = re.findall(r'\("([a-z0-9-]+)", (?:lambda: )?(\w+)\.\w+', f.read())
    found = set()
    for name, module in table:
        with open(os.path.join(tests, module + ".py"), encoding="utf-8") as f:
            text = f.read()
        if "common.f32_cache" + "_skip(" in text or re.search(r"^from block_fixture import .*\brun_family\b", text, re.M):
            found.add(name)
    return found


def documented_cache_skips():
    """The components docs/TESTS.md (The skip rule) lists as skipping under another cache type."""
    with open(os.path.join(common.ROOT, "docs", "TESTS.md"), encoding="utf-8") as f:
        line = next(l for l in f if l.startswith("Under `--cache-type` with a type other than f32"))
    return set(re.findall(r"`([a-z0-9-]+)`", line.split(":", 1)[1].split(";", 1)[0]))


def run():
    sys.path.insert(0, os.path.join(common.ROOT, "tools"))
    import landing_gate
    return common.run_unittests("skips", unittest.defaultTestLoader.loadTestsFromTestCase(SkipRule)) and landing_gate.self_test()


def main():
    parser = argparse.ArgumentParser(description="Hold a CTest run to the skip rule of a landing gate.")
    kinds = parser.add_subparsers(dest="kind", required=True)
    held = kinds.add_parser("ctest", help="run a build's CTest and fail on a skip the gate does not list")
    held.add_argument("--gate", required=True, choices=list(CTEST_GATES))
    held.add_argument("--build", required=True, help="the CMake build directory")
    held.add_argument("--timeout", type=int, default=2400, help="seconds for one test that sets no limit of its own")
    held.add_argument("--machine", metavar="CLASS", help="the class of the machine it runs on, whose `may` lines of --machine-skips apply")
    held.add_argument("--machine-skips", metavar="FILE", help="the file of one site's `may` lines")
    args = parser.parse_args()
    try:
        return 0 if ctest(args.gate, args.build, args.timeout, args.machine, args.machine_skips) else 1
    except (ValueError, OSError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    sys.exit(main())
