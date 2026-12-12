"""The device and host gates of a landing, run on a built tree (docs/CI.md, Landing gates).

It runs where it is started, so containers, cards, locks and queues belong to whatever starts it; one start takes the steps one machine, image and set of cards can run.

    python -X utf8 tools/landing_gate.py --build build --revision 0123abcde --out OUT ctest:ctest-rocm repeat:llmx-backend-rocm-test
    python -X utf8 tools/landing_gate.py --build build --revision 0123abcde --out OUT --device rocm:0 suite:rocm suite:rocm-int8
    python -X utf8 tools/landing_gate.py --build build --revision 0123abcde --out OUT --device rocm:0 --shards 4 suite:rocm
    python -X utf8 tools/landing_gate.py --build build --revision 0123abcde --out OUT --device vulkan:0 suite:vulkan-server
    python -X utf8 tools/landing_gate.py --build build --revision 0123abcde --out OUT --main MAIN/llmx --main-revision 4567cdef0 --cell "model.gguf rocm:0,rocm:1 int8 kinds=logits,generate --tensor-width 2" ids

A step's output goes to OUT/STEP.txt and its verdict to OUT/summary.txt; the exit status is 1 unless every step passed.
Off unless named, and named when a landing touches prompt, cache or attention code: `--long-prompts 2048,16384` adds identity cells with prompts of that many tokens, and the step `long-context` runs tools/long_context_check.py, which holds a device to itself and to llmx's CPU, not to HF.
"""

import argparse
import hashlib
import os
import re
import shlex
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import skips

SUFFIX = ".exe" if os.name == "nt" else ""
# What the suite's components run beside llmx, which --require-tools also asks for one by one.
TOOLS = ["llmx-model-logits", "llmx-decode-probe", "llmx-drafter-pack", "llmx-encode-image", "llmx-split-check", "llmx-route-probe", "llmx-cpu-f32-check",
         "llmx-arch-deepseek4-test", "llmx-server-spec-test", "llmx-arch-qwen4exp-test", "llmx-qwen4exp-model-test"]
PROMPT = "The capital of France is Paris, and the river that runs through it is"
LOOKUP = "one two three four one two three four one two three four one two three four, and again: one two three four"
# What a cell compares by default: shortN is the logits after the prompt's first N words, idlN and idpN those after the ids of --ids-dir's file idsN, in batches and one by one, for files whose tokenizer reads no text.
KINDS = ("logits", "per-token", "generate", "lookup", "short2", "short5", "short8", "short9")
KIND = re.compile(r"logits|per-token|generate|lookup|short[1-9]\d*|id[lp]\d+")
# Flags a kind sets itself, which a cell's own would change for both arms unseen.
OWN_FLAGS = ("--device", "--dtype", "--top", "--last", "--per-token", "--ubatch", "--then-ids", "-n", "--temp", "--ignore-eos", "--verbose", "--file", "--drafter", "--draft-max")
# Output lines that hold a time or a rate, which no two runs share.
TIMED = re.compile(rb"(?:pp|tg|load|prompt|eval|total|draft)[ :]")
TEXT = os.path.join(ROOT, "tests", "data", "wiki.test.raw")
# The lines of a suite run's end that a sharded step's log gathers: each component's verdict and the gate's report.
VERDICT = re.compile(r"  \S+ +(?:PASS|FAIL|SKIP|STOPPED|NOT RUN)$|gate \S+: |shard \d+/\d+: ")


def version_of(exe):
    p = subprocess.run([exe, "--version"], capture_output=True, text=True)
    if p.returncode:
        raise SystemExit("landing_gate: %s --version failed: %s" % (exe, p.stderr))
    return p.stdout.splitlines()[0]


def names_revision(version, revision):
    """Whether a version line is of a clean build of that revision."""
    return re.fullmatch("[0-9a-f]{7,40}", revision) is not None and "+g" + revision[:12] in version and ".dirty" not in version


def held_version(exe, revision):
    """The binary's version line, which must name the revision it is said to be, and its hash."""
    version = version_of(exe)
    if not names_revision(version, revision):
        raise SystemExit("landing_gate: %s is %s, not revision %s" % (exe, version, revision))
    with open(exe, "rb") as f:
        return "%s %s sha256 %s" % (exe, version, hashlib.sha256(f.read()).hexdigest())


class Cell:
    """One `MODEL DEVICE[,DEVICE...] DTYPE [kinds=KIND,...] [--flag ...]`, whose flags go to every run of it; a backslash is a character, so Windows paths pass."""

    def __init__(self, text, kinds):
        split = shlex.shlex(text, posix=True, punctuation_chars=False)
        split.whitespace_split, split.escape, split.commenters = True, "", ""
        words = list(split)
        if len(words) < 3 or any(w.startswith("-") for w in words[:3]):
            raise SystemExit("landing_gate: a --cell is MODEL DEVICE[,DEVICE...] DTYPE [kinds=KIND,...] [--flag ...], not %r" % text)
        self.model, self.device, self.dtype = words[:3]
        self.flags = words[3:]
        self.kinds = list(kinds)
        if self.flags and self.flags[0].startswith("kinds="):
            self.kinds = self.flags.pop(0)[len("kinds="):].split(",")
        wrong = [k for k in self.kinds if not KIND.fullmatch(k)] + [f for f in self.flags if f.split("=")[0] in OWN_FLAGS]
        if self.flags and not self.flags[0].startswith("-"):
            wrong.append(self.flags[0])
        if wrong or len(set(self.kinds)) != len(self.kinds):
            raise SystemExit("landing_gate: --cell %r cannot take %s" % (text, ", ".join(wrong) or "a kind twice"))


def ids_file(directory, kind):
    return os.path.join(directory or "", "ids" + kind[3:])


def command_text(exe, cell, kind, ids_dir=None, prompt_file=None):
    where = ["--device", cell.device, "--dtype", cell.dtype] + cell.flags
    generate, logits = ["-n", "64", "--temp", "0", "--ignore-eos", "--verbose"], ["--top", "20"]
    if prompt_file:
        return [exe, "generate", cell.model, "--file", prompt_file] + generate + where
    if kind == "generate":
        return [exe, "generate", cell.model, PROMPT] + generate + where
    if kind == "lookup":
        return [exe, "generate", cell.model, LOOKUP] + generate + where + ["--drafter", "lookup", "--draft-max", "7"]
    if kind.startswith("id"):
        return [exe, "logits", cell.model, "", "--then-ids", ids_file(ids_dir, kind)] + (["--ubatch", "64"] if kind[2] == "l" else ["--per-token", "--last", "6"]) + logits + where
    text = " ".join(PROMPT.split(" ")[:int(kind[len("short"):])]) if kind.startswith("short") else PROMPT
    return [exe, "logits", cell.model, text] + (["--per-token", "--last", "6"] if kind == "per-token" else []) + logits + where


def generates(kind):
    return kind in ("generate", "lookup")


def compared(kind, out):
    """The output lines two arms are compared by, none where a part of them is missing: a generation's whole text, between its pp: and tg: lines, and its ids, or every untimed line of a logits listing."""
    lines = out.split(b"\n")
    if not generates(kind):
        kept = [l for l in lines if not TIMED.match(l)]
        return kept if any(l.strip() for l in kept) else []
    first = next((i for i, l in enumerate(lines) if re.match(rb"pp: \d+ tok", l)), None)
    last = next((i for i in range(len(lines) - 1, -1, -1) if re.match(rb"tg: \d+ tok", lines[i])), None)
    ids = [l for l in lines if re.match(rb"ids: \d", l)]
    if first is None or last is None or last <= first or not ids:
        return []
    text = lines[first + 1:last]
    return text + ids if any(l.strip() for l in text) else []


def verdict(kind, runs):
    """SAME or why not, of the two arms' (exit status, output)."""
    if any(rc for rc, _ in runs):
        return "DIFF exit %s" % "/".join(str(rc) for rc, _ in runs)
    main, candidate = (compared(kind, out) for _, out in runs)
    if not main or not candidate:
        return "DIFF nothing to compare"
    return "SAME" if main == candidate else "DIFF"


def timed_run(command, timeout):
    """(exit status, output); a run past its time or one that did not start gives a status of its own and no output to compare."""
    try:
        p = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=timeout)
        return p.returncode, p.stdout
    except subprocess.TimeoutExpired:
        return 124, b""


def token_count(exe, model, text):
    p = subprocess.run([exe, "tokenize", model, text], capture_output=True, timeout=600)
    if p.returncode:
        raise SystemExit("landing_gate: tokenize failed on %s" % model)
    return len(re.findall(rb"\d+", p.stdout))


def long_prompt(exe, model, tokens, path):
    """Writes the start of the wikitext set that the model reads as about `tokens` tokens, at least that many and under an eighth more, and returns the count."""
    with open(TEXT, encoding="utf-8") as f:
        text = f.read()
    size = tokens * 4
    for _ in range(12):
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(text[:size])
        count = token_count(exe, model, text[:size])
        if tokens <= count < tokens + tokens // 8:
            return count
        size = int(size * (tokens + tokens // 16) / max(count, 1))
    raise SystemExit("landing_gate: no prompt of about %d tokens for %s" % (tokens, model))


def ids(args, exe, log):
    if not args.main or not args.cell:
        raise SystemExit("landing_gate: ids needs --main and at least one --cell")
    cells = [Cell(text, args.kinds) for text in args.cell]
    absent = sorted({ids_file(args.ids_dir, k) for c in cells for k in c.kinds if k.startswith("id") and not os.path.exists(ids_file(args.ids_dir, k))})
    if absent:
        raise SystemExit("landing_gate: --ids-dir has no %s" % ", ".join(absent))
    ok = True
    for number, cell in enumerate(cells):
        work = [(kind, None, "") for kind in cell.kinds]
        for tokens in args.long_prompts:
            path = os.path.join(args.out, "prompt-%d-%d.txt" % (number, tokens))
            work.append(("generate", path, " prompt %d tokens" % long_prompt(exe, cell.model, tokens, path)))
        for kind, path, note in work:
            runs = [timed_run(command_text(arm, cell, kind, args.ids_dir, path), args.timeout) for arm in (args.main, exe)]
            result = verdict(kind, runs)
            if result != "SAME":
                ok = False
                for arm, (_, out) in zip(("main", "candidate"), runs):
                    with open(os.path.join(args.out, "diff-%d-%s%s.%s" % (number, kind, note.replace(" ", "-"), arm)), "wb") as f:
                        f.write(out)
            if kind.startswith("id"):
                with open(ids_file(args.ids_dir, kind), "rb") as f:
                    note = " sha256 " + hashlib.sha256(f.read()).hexdigest()
            counts = [len(compared(kind, out)) for _, out in runs]
            where = " ".join([os.path.basename(cell.model), cell.device, cell.dtype] + cell.flags)
            log.write("%d %s %s%s lines %d/%d %s\n" % (number, where, kind, note, counts[0], counts[1], result))
            log.flush()
    return ok


def command_steps(args, exe):
    """Each step's command, or None for the one this program runs itself."""
    py = [sys.executable, "-X", "utf8"]
    suite = py + [os.path.join(ROOT, "tests", "run_tests.py"), "--exe", exe, "--no-perf-floor"]
    machine = (["--machine", args.machine] if args.machine else []) + (["--machine-skips", os.path.abspath(args.machine_skips)] if args.machine_skips else [])
    steps = []
    for name in args.steps:
        kind, _, what = name.partition(":")
        if kind == "ctest":
            steps.append((name, [py + [os.path.join(ROOT, "tests", "skips.py"), "ctest", "--gate", what, "--build", args.build] + machine]))
        elif kind == "suite":
            flags = ["--gate", what] + (["--device", args.device] if args.device else []) + machine
            flags += ["--tensor-width", "2"] if what.endswith("-width2") else []
            flags += ["--dtype", "int8"] if what.endswith("-int8") else []
            if args.shards > 1 and what.endswith("-width2"):
                sys.exit("--shards applies to width-1 suites: %s runs as one part, since its tensor groups of one card pair wait on each other when several start at once" % name)
            shards = [["--shard", "%d/%d" % (k, args.shards)] for k in range(1, args.shards + 1)] if args.shards > 1 else [[]]
            steps.append((name, [suite + flags + s for s in shards]))
        elif kind == "docs":
            steps.append((name, [suite + ["--only", "dead-code,docs"]]))
        elif kind == "repeat":
            steps.append((name, [[os.path.join(os.path.abspath(args.build), what + SUFFIX)]] * args.repeat))
        elif kind == "long-context":
            if not args.model or not args.device:
                raise SystemExit("landing_gate: long-context needs --model and --device")
            steps.append((name, [py + [os.path.join(ROOT, "tools", "long_context_check.py"), "--exe", exe, "--model", args.model, "--device", args.device, "--dtype", args.dtype]
                                 + (["--cli"] if args.cli else [])]))
        elif name == "ids":
            steps.append((name, None))
        else:
            raise SystemExit("landing_gate: unknown step %r" % name)
    return steps


CUDA_TARGETS = ("86", "120")


def cuda_targets_missing(cache):
    """The targets of CUDA_TARGETS that a CMakeCache.txt's CUDA build leaves out: cuda-sass reads only the targets built, and a kernel may spill on one of them alone."""
    found = re.search(r"^LLMX_CUDA_ARCHS:[A-Z]+=(.*)$", cache, re.M)
    built = found.group(1).strip().split(";") if found else []
    return [t for t in CUDA_TARGETS if t not in built]


def run_together(commands, logs, timeout):
    """The exit statuses of commands run at once, each into its own log; one still running at `timeout` is stopped and gives 124."""
    processes = [subprocess.Popen(c, stdout=log, stderr=subprocess.STDOUT) for c, log in zip(commands, logs)]
    end, statuses = time.time() + timeout, []
    for p, log in zip(processes, logs):
        try:
            statuses.append(p.wait(timeout=max(0.0, end - time.time())))
        except subprocess.TimeoutExpired:
            p.terminate()
            try:
                p.wait(timeout=60)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
            log.write("landing_gate: ended at %g s\n" % timeout)
            statuses.append(124)
    return statuses


def merged(texts, statuses):
    """A sharded step's summary: each shard's exit status, its components and verdicts, and its gate's report."""
    lines = []
    for k, (text, status) in enumerate(zip(texts, statuses), 1):
        lines.append("shard %d/%d exit %d" % (k, len(texts), status))
        lines += [l.rstrip() for l in text.splitlines() if VERDICT.match(l)]
    return "\n".join(lines) + "\n"


def self_test():
    """The identity verdicts: equal text and ids pass, and other ones, none, a failed arm or other logits do not; and the cells, their flags and the kinds' commands."""
    def run(text=b" the Seine.", ids=b"ids: 1,2", rc=0, pp=b"pp: 2 tok, 9 ms", tg=b"tg: 2 tok, 8 ms"):
        return rc, b"\n".join([b"prompt tokens: 2", pp, text, tg, b"kv: allocated 1 bytes", ids, b""])
    same = run()
    cases = [("generate", [same, run(pp=b"pp: 2 tok, 7 ms", tg=b"tg: 2 tok, 5 ms")], "SAME"), ("generate", [same, run(ids=b"ids: 1,3")], "DIFF"),
             ("generate", [same, run(text=b" the Rhine.")], "DIFF"), ("generate", [same, run(text=b" the Seine.\ntotal: 5")], "DIFF"),
             ("generate", [same, run(text=b" the Seine.\r")], "DIFF"), ("lookup", [same, run(text=b" the Seine.\n\n")], "DIFF"), ("generate", [run(text=b" ")] * 2, "DIFF nothing to compare"),
             ("generate", [run(tg=b"")] * 2, "DIFF nothing to compare"), ("generate", [run(pp=b"")] * 2, "DIFF nothing to compare"),
             ("generate", [run(ids=b"ids:")] * 2, "DIFF nothing to compare"), ("generate", [(0, b"")] * 2, "DIFF nothing to compare"),
             ("generate", [same, run(rc=1)], "DIFF exit 0/1"), ("logits", [(0, b"pp: 1\n5 2.0\n"), (0, b"pp: 2\n5 2.0\n")], "SAME"),
             ("logits", [(0, b"5 2.0\n"), (0, b"5 2.1\n")], "DIFF"), ("short5", [(0, b"5 2.0\n"), (0, b"5 2.1\n")], "DIFF"),
             ("idl1", [(0, b"5 2.0\n"), (0, b"5 2.1\n")], "DIFF"), ("idp1", [(0, b"tokens: 4\n")] * 2, "SAME"), ("logits", [(0, b"pp: 1\n\n")] * 2, "DIFF nothing to compare")]
    for kind, runs, want in cases:
        got = verdict(kind, runs)
        assert got == want, (kind, runs, got)
    assert [names_revision(v, "abc1234") for v in ("llmx 0.2.1+gabc1234 numerics 1", "llmx 0.2.1+gabc1234.dirty numerics 1", "llmx 0.2.1+gdef1234 numerics abc1234")] == [True, False, False]
    assert names_revision("llmx 0.2.1+g0123456789ab numerics 1", "0123456789abcdef") and not names_revision("llmx 0.2.1+gabc1234 numerics 1", "a") and not names_revision("llmx unknown", "")
    cell = Cell("'C:\\a b\\m.gguf' rocm:0,rocm:1 int8 kinds=short2,idl3,idp3,lookup --tensor-width 2 --layer-shares 1,2", KINDS)
    commands = [command_text("llmx", cell, kind, "D") for kind in cell.kinds]
    assert (cell.model, cell.device, cell.flags) == ("C:\\a b\\m.gguf", "rocm:0,rocm:1", ["--tensor-width", "2", "--layer-shares", "1,2"]), vars(cell)
    assert all(c[-4:] == cell.flags for c in commands[:3]) and "--tensor-width" in commands[3] and commands[0][3] == "The capital", commands
    assert commands[1][3:8] == ["", "--then-ids", os.path.join("D", "ids3"), "--ubatch", "64"] and "--per-token" in commands[2], commands
    assert Cell("m cpu auto", KINDS).kinds == list(KINDS) and all(KIND.fullmatch(k) for k in KINDS)
    for text in ("m cpu", "m,cpu,auto", "m cpu --kv-tokens 4k", "m cpu auto kinds=ids", "m cpu auto kinds=short0", "m cpu auto kinds=idl", "m cpu auto kinds=logits,logits",
                 "m cpu auto w2", "m cpu auto --top 5", "m cpu auto --dtype=f32", "m cpu auto --then-ids x"):
        try:
            Cell(text, KINDS)
        except SystemExit:
            continue
        raise AssertionError("a cell taken as it is: " + text)
    shards = argparse.Namespace(steps=["suite:rocm", "docs"], shards=3, device="rocm:0", machine=None, machine_skips=None, build="b")
    (_, suites), (_, docs) = command_steps(shards, "llmx")
    assert [c[-2:] for c in suites] == [["--shard", "%d/3" % k] for k in (1, 2, 3)] and all(c[:-2] == suites[0][:-2] for c in suites) and len(docs) == 1, suites
    try:
        command_steps(argparse.Namespace(steps=["suite:rocm-width2"], shards=2, device="rocm:0,rocm:1", machine=None, machine_skips=None, build="b"), "llmx")
    except SystemExit:
        pass
    else:
        raise AssertionError("a width-2 suite taken as shards")
    assert len(command_steps(argparse.Namespace(steps=["suite:rocm-width2"], shards=1, device="rocm:0,rocm:1", machine=None, machine_skips=None, build="b"), "llmx")[0][1]) == 1
    text = "shard 1/2: a, b\ncomponent a: START\nnoise PASS\n\n  a          PASS\n  b          FAIL\ngate rocm: 1 fault(s)\n"
    assert merged([text, "  c          STOPPED\n"], [0, 1]) == "shard 1/2 exit 0\nshard 1/2: a, b\n  a          PASS\n  b          FAIL\ngate rocm: 1 fault(s)\nshard 2/2 exit 1\n  c          STOPPED\n"
    cache = "LLMX_CUDA_ARCHS:STRING=%s\nLLMX_CUDA_JOBS:STRING=4\n"
    assert [cuda_targets_missing(c) for c in (cache % "86;120", cache % "80;86;90;120", cache % "86", "")] == [[], [], ["120"], ["86", "120"]]
    print("landing-gate: %d identity verdicts" % len(cases))
    return True


def main():
    ap = argparse.ArgumentParser(description="Run a landing's gates on a built tree.")
    ap.add_argument("--build", help="the CMake build directory, with llmx and every tool in it")
    ap.add_argument("--exe", help="the llmx binary, by default the one in --build")
    ap.add_argument("--revision", help="the revision the binary must report")
    ap.add_argument("--out", help="the directory for the logs and the summary")
    ap.add_argument("--device", help="the device or device list of the suite and long-context steps")
    ap.add_argument("--main", help="main's llmx, the other arm of ids")
    ap.add_argument("--main-revision", help="the revision main's binary must report")
    ap.add_argument("--cell", action="append", default=[], help="an identity cell, `MODEL DEVICE[,DEVICE...] DTYPE [kinds=KIND,...] [--flag ...]`, whose flags both arms take; given once for each")
    ap.add_argument("--kinds", type=lambda s: s.split(","), default=list(KINDS), help="the outputs a cell without kinds= compares: logits, per-token, generate, lookup, shortN, idlN, idpN")
    ap.add_argument("--ids-dir", help="the directory of the idsN files that the kinds idlN and idpN read")
    ap.add_argument("--machine", help="the class of the machine it runs on, whose `may` lines of --machine-skips the ctest and suite steps take")
    ap.add_argument("--machine-skips", help="the file of one site's `may` lines (docs/TESTS.md, The skip rule)")
    ap.add_argument("--long-prompts", type=lambda s: [int(n) for n in s.split(",")], default=[], help="also compare generations from prompts of these many tokens, e.g. 2048,16384")
    ap.add_argument("--timeout", type=float, default=1800, help="seconds for one run of ids")
    ap.add_argument("--step-timeout", type=float, default=14400, help="seconds for one command of a step other than ids")
    ap.add_argument("--repeat", type=int, default=2, help="how often a repeat step runs its binary")
    ap.add_argument("--shards", type=int, default=1, help="run each suite step as this many run_tests.py --shard parts at once, on the same devices")
    ap.add_argument("--model", help="the long-context step's model")
    ap.add_argument("--dtype", default="auto", help="the long-context step's dtype")
    ap.add_argument("--cli", action="store_true", help="the long-context step runs generate rather than serve")
    ap.add_argument("steps", nargs="*", metavar="STEP", help="ctest:GATE, suite:GATE, repeat:BINARY, docs, ids, long-context, or self-test")
    args = ap.parse_args()
    if args.shards < 1:
        ap.error("--shards is 1 or more")
    if bool(args.machine) != bool(args.machine_skips):
        ap.error("--machine and --machine-skips go together")
    if args.machine and not any(n.startswith(("ctest:", "suite:")) for n in args.steps):
        ap.error("--machine applies to ctest and suite steps, and none is named")
    if args.steps == ["self-test"]:
        return 0 if self_test() else 1
    for flag in ("build", "revision", "out"):
        if not getattr(args, flag):
            ap.error("--%s is required" % flag)
    if not args.steps or len(set(args.steps)) != len(args.steps):
        ap.error("name each step once")
    exe = os.path.abspath(args.exe or os.path.join(args.build, "llmx" + SUFFIX))
    if args.main and not args.main_revision:
        ap.error("--main needs --main-revision")
    if args.main and held_version(args.main, args.main_revision).rsplit(" ", 1)[1] == held_version(exe, args.revision).rsplit(" ", 1)[1]:
        ap.error("--main and the candidate are the same binary")
    steps = command_steps(args, exe)
    if "ctest:ctest-cuda" in args.steps:
        with open(os.path.join(args.build, "CMakeCache.txt"), encoding="utf-8", errors="replace") as f:
            missing = cuda_targets_missing(f.read())
        if missing:
            ap.error("ctest:ctest-cuda needs a build whose LLMX_CUDA_ARCHS names %s too" % ";".join(missing))
    os.makedirs(args.out, exist_ok=True)
    failed = []
    with open(os.path.join(args.out, "summary.txt"), "w", encoding="utf-8") as summary:
        def say(line):
            print(line, flush=True)
            summary.write(line + "\n")
            summary.flush()
        say("candidate " + held_version(exe, args.revision))
        if args.machine:
            with open(args.machine_skips, "rb") as f:
                say("machine %s lines %s sha256 %s" % (args.machine, os.path.abspath(args.machine_skips), hashlib.sha256(f.read()).hexdigest()))
        if args.main:
            say("main " + held_version(args.main, args.main_revision))
        if any(n.startswith("suite:") for n, _ in steps):
            missing = [t for t in TOOLS if not os.path.exists(os.path.join(os.path.dirname(exe), t + SUFFIX))]
            if missing:
                say("FAIL tools missing beside %s: %s" % (exe, ", ".join(missing)))
                return 1
        for name, commands in steps:
            with open(os.path.join(args.out, name.replace(":", "-") + ".txt"), "w", encoding="utf-8") as log:
                if commands is None:
                    ok = ids(args, exe, log)
                elif len(commands) > 1 and name.startswith("suite:"):
                    paths = [os.path.join(args.out, "%s.%d.txt" % (name.replace(":", "-"), k)) for k in range(1, len(commands) + 1)]
                    parts = [open(path, "w", encoding="utf-8") for path in paths]
                    try:
                        statuses = run_together(commands, parts, args.step_timeout)
                    finally:
                        for part in parts:
                            part.close()
                    texts = []
                    for path in paths:
                        with open(path, encoding="utf-8", errors="replace") as f:
                            texts.append(f.read())
                    log.write(merged(texts, statuses))
                    ok = not any(statuses)
                else:
                    statuses = []
                    for command in commands:
                        try:
                            statuses.append(subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=args.step_timeout).returncode)
                        except subprocess.TimeoutExpired:
                            log.write("landing_gate: ended at %g s\n" % args.step_timeout)
                            statuses.append(124)
                    ok = bool(statuses) and not any(statuses)
                    history = skips.history_fault(ROOT) if name == "docs" else None
                    if history:
                        log.write("docs: %s\n" % history)
                        ok = False
            say("%s %s" % ("PASS" if ok else "FAIL", name))
            if not ok:
                failed.append(name)
        say("landing_gate: %d of %d steps pass" % (len(steps) - len(failed), len(steps)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
