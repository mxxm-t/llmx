import json
import heapq
import itertools
import math
import os
import re
import socket
import subprocess
import sys
import struct
import tempfile
import time
import unittest
import urllib.request

# Shared helpers for synthetic tests, the optional real-model HF baseline and the tools in tools/ that run the CLI or a server.

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(ROOT, "llmx.exe" if os.name == "nt" else "llmx")

CPU_DTYPE_PATHS = {
    "f32": "f32",
    "bf16": "bf16 (matrix inputs), f32 (routers)",
    "f16": "block-int16 (Q4/Q5/Q6/MXFP4 decode, wide K-quant and routed Q4/Q5/Q6 prompts), f16 (F8_E4M3), f32 (other products, routers)",
}


# What a component returns when it compared nothing, which tests/run_tests.py reports as SKIP, neither a pass nor a failure.
SKIPPED = "skipped"


def run_unittests(component, suite):
    """Run a component's unittest suite and print each test it skipped with its reason, which the runner only counts."""
    result = unittest.TextTestRunner(stream=sys.stdout).run(suite)
    for test, reason in result.skipped:
        print("%s: SKIP %s - %s" % (component, test.id(), reason))
    return result.wasSuccessful()
REQUIRED_DEVICE_TYPES = {}


def exe_path():
    if not os.path.exists(EXE):
        raise SystemExit("Executable not found: %s. Build first and pass --exe to tests/run_tests.py." % EXE)
    return EXE


# Commands that take --device.
# LLMX_DEVICE is test configuration, like LLMX_BASELINE_GGUF: it never reaches the binary except as this flag.
DEVICE_COMMANDS = {"generate", "chat", "logits", "perplexity", "route-profile", "bench", "serve"}


def device_args(args, cache=None):
    args = list(args)
    if not args or args[0] not in DEVICE_COMMANDS:
        return args
    # The synthetic bench, `bench` without --model, times one device's kernels on a model of its own, so it takes only --device and --threads: it gets neither layer shares nor cache types.
    synthetic = args[0] == "bench" and "--model" not in args
    # A command that names its own device keeps it, and the configured layer shares, which belong to the configured devices, stay off it too.
    if "--device" not in args:
        device = os.environ.get("LLMX_DEVICE")
        if device:
            args += ["--device", device]
        # LLMX_LAYER_SHARES, set by run_tests.py --layer-shares, fixes each listed device's proportion of the layers, so a split the fit would not choose on this machine is tested anyway.
        # They count the suite's own groups, so a command that names its own --tensor-width keeps them off.
        shares = os.environ.get("LLMX_LAYER_SHARES")
        if shares and "--layer-shares" not in args and "--tensor-width" not in args and not synthetic:
            args += ["--layer-shares", shares]
        # LLMX_TENSOR_WIDTH, set by run_tests.py --tensor-width, splits every layer across that many of the configured devices (docs/TENSOR-SPLIT.md).
        width = os.environ.get("LLMX_TENSOR_WIDTH")
        if width and "--tensor-width" not in args and not synthetic:
            args += ["--tensor-width", width]
    # LLMX_CACHE_TYPE, set by run_tests.py --cache-type, runs the same commands with both cache sides stored as that type; test configuration like LLMX_DEVICE, reaching the binary only as flags.
    # `cache` is a component asking for a type because its fixtures need it, which an explicit LLMX_CACHE_TYPE overrides.
    dtype = os.environ.get("LLMX_DTYPE")
    if dtype and "--dtype" not in args and not synthetic:
        args += ["--dtype", dtype]
    want = os.environ.get("LLMX_CACHE_TYPE") or cache
    if want and "--cache-type-k" not in args and not synthetic:
        args += ["--cache-type-k", want, "--cache-type-v", want]
    # LLMX_LOAD_MODE, set by run_tests.py --load-mode, reads every model's weights that way; test configuration again, reaching the binary only as the flag.
    mode = os.environ.get("LLMX_LOAD_MODE")
    if mode and "--load-mode" not in args and not synthetic:
        args += ["--load-mode", mode]
    return args


# How far from the reference's 5th logit two tokens may sit and still trade places at the top-5 boundary: near ties there reorder with the rounding of any backend that sums in another order.
# It also bounds llmx's own gap between the reference's 5th and 6th tokens when those two trade places.
TOP5_TIE_MARGIN = 0.1

# Independent HF depth only; short-model rankings and the CPU/device checks keep their own rules.
HF_DEPTH_TOP1_MARGIN = 0.1


def hf_depth_top1(token, ref_ids, ref_logits):
    """Classify one fixed-history depth row as exact, accepted-tie or miss, returning its HF top-two gap too."""
    require(type(token) is int and token >= 0, "invalid depth token")
    require(len(ref_ids) == len(ref_logits) == 2, "depth comparison needs the HF top two")
    require(all(type(i) is int and i >= 0 for i in ref_ids) and ref_ids[0] != ref_ids[1], "invalid HF depth token IDs")
    require(all(math.isfinite(v) for v in ref_logits) and ref_logits[0] >= ref_logits[1], "invalid HF depth logits")
    gap = ref_logits[0] - ref_logits[1]
    require(math.isfinite(gap), "nonfinite HF depth gap")
    if token == ref_ids[0]:
        return "exact", gap
    return ("accepted-tie" if token == ref_ids[1] and gap <= HF_DEPTH_TOP1_MARGIN else "miss"), gap


def top5_overlap(ids, ref_ids, ref_logits, logits=(), margin=TOP5_TIE_MARGIN):
    """The reference's top-5 tokens found in `ids[:5]`, a boundary swap counting as agreement.

    A reference top-5 token missing from `ids[:5]` is forgiven only when the reference puts it within `margin` of its own 5th logit, and only against a token `ids[:5]` holds instead that the reference puts within `margin` below that logit; a strong token that vanishes, or one pulled in from further down, still counts as a miss.
    A swap of the reference's 5th and 6th tokens is also forgiven when `logits`, llmx's values for `ids`, puts the two within `margin`.
    Quantized weights can bring two tokens the reference keeps apart that close, and then any change of arithmetic reorders them.
    """
    top, fifth = set(ref_ids[:5]), ref_logits[4]
    ref = dict(zip(ref_ids, ref_logits))
    got = set(ids[:5])
    missing = [t for t in top - got if ref[t] - fifth <= margin]
    extra = [t for t in got - top if t in ref and fifth - ref[t] <= margin]
    forgiven = min(len(missing), len(extra))
    own = dict(zip(ids, logits))
    out, into = ref_ids[4], ref_ids[5]
    if (out not in got and into in got and not (out in missing and into in extra)
            and out in own and abs(own[into] - own[out]) <= margin):
        forgiven = min(len(top - got), forgiven + 1)
    return len(got & top) + forgiven



def _ranked_device_logits(row):
    require(len(row) >= 6 and all(math.isfinite(v) for v in row), "device comparison needs finite full-vocabulary rows with at least six tokens")
    return heapq.nlargest(10, range(len(row)), key=lambda i: (row[i], -i))


def check_device_rows(cpu_rows, device_rows, token_ids, max_logit_gap=None, *, calibration=False):
    """The quantization plan's CPU/device criterion over every position of one token sequence, in either execution path.
    Calibration retains the existing-type control's errors without applying candidate acceptance; the candidate uses that measured maximum as its limit.
    This supplements independent HF correctness and does not define a new HF bound."""
    require(len(token_ids) >= 2, "device comparison needs at least two token IDs")
    require(max_logit_gap is None or (math.isfinite(max_logit_gap) and max_logit_gap >= 0), "invalid calibrated logit gap")
    require(not calibration or max_logit_gap is None, "calibration measures its limit rather than accepting one")
    nll = [[], []]
    top1_failures, top5_failures = [], []
    rows, vocab, worst, checked, overlap = 0, None, 0.0, 0, 5
    for pos, (cpu, device) in enumerate(itertools.zip_longest(cpu_rows, device_rows)):
        require(cpu is not None and device is not None and pos < len(token_ids), "missing or extra logit row")
        top, got = _ranked_device_logits(cpu), _ranked_device_logits(device)
        if vocab is None:
            vocab = len(cpu)
            require(all(type(i) is int and 0 <= i < vocab for i in token_ids), "invalid token ID")
        require(len(cpu) == len(device) == vocab, "logit row width changed")
        if cpu[top[0]] - cpu[top[1]] > TOP5_TIE_MARGIN:
            if got[0] != top[0]:
                top1_failures.append(pos)
                require(calibration, "device top-1 differs outside the CPU tie margin at position %d" % pos)
            checked += 1
        current = top5_overlap(got, top, [cpu[i] for i in top], [device[i] for i in got])
        overlap = min(overlap, current)
        if current != 5:
            top5_failures.append(pos)
            require(calibration, "device top-5 differs outside the tie margin at position %d" % pos)
        worst = max(worst, max(abs(a - b) for a, b in zip(cpu, device)))
        if pos + 1 < len(token_ids):
            for result, row, best in zip(nll, (cpu, device), (top[0], got[0])):
                peak = row[best]
                result.append(peak - row[token_ids[pos + 1]] + math.log(math.fsum(math.exp(x - peak) for x in row)))
        rows += 1
    require(rows == len(token_ids), "missing logit rows")
    means = [math.fsum(values) / len(values) for values in nll]
    delta = abs(means[0] - means[1])
    require(all(math.isfinite(v) for v in means), "nonfinite device comparison NLL")
    require(calibration or delta <= 0.01, "device mean NLL differs from CPU by %.9g, bound 0.01" % delta)
    require(math.isfinite(worst) and (max_logit_gap is None or worst <= max_logit_gap),
            "device logit gap %.9g exceeds calibrated bound %s" % (worst, max_logit_gap))
    return dict(rows=rows, scored=rows - 1, top1_checked=checked, min_top5_overlap=overlap,
                max_logit_gap=worst, cpu_nll=means[0], device_nll=means[1], nll_delta=delta,
                top1_fail_positions=top1_failures, top5_fail_positions=top5_failures,
                criteria_passed=not top1_failures and not top5_failures and delta <= 0.01)


def check_device_greedy(cpu_rows, device_rows, cpu_ids, device_ids, *, calibration=False):
    """Both captures contain 64 finite argmax steps; their IDs must agree before the first CPU top-2 gap within TOP5_TIE_MARGIN.
    After that tie their histories may differ, so their subsequent logits are not compared.
    Calibration reports any earlier disagreement without applying candidate acceptance."""
    require(len(cpu_ids) == len(device_ids) == 64, "greedy comparison needs exactly 64 IDs per backend")
    first_tie, first_divergence, rows, vocab = None, None, 0, None
    for pos, (cpu, device) in enumerate(itertools.zip_longest(cpu_rows, device_rows)):
        require(cpu is not None and device is not None and pos < 64, "missing or extra greedy row")
        top, got = _ranked_device_logits(cpu), _ranked_device_logits(device)
        if vocab is None:
            vocab = len(cpu)
            require(all(type(i) is int and 0 <= i < vocab for i in cpu_ids + device_ids), "invalid greedy token ID")
        require(len(cpu) == len(device) == vocab, "greedy row width changed")
        require(cpu_ids[pos] == top[0] and device_ids[pos] == got[0], "greedy ID is not its row's argmax")
        if first_tie is None and cpu[top[0]] - cpu[top[1]] <= TOP5_TIE_MARGIN:
            first_tie = pos
        if cpu_ids[pos] != device_ids[pos]:
            if first_divergence is None:
                first_divergence = pos
            require(calibration or first_tie is not None, "greedy tokens differ before a CPU near-tie at step %d" % pos)
        rows += 1
    require(rows == 64, "missing greedy rows")
    return dict(matched_prefix=64 if first_divergence is None else first_divergence,
                checked_steps=64 if first_tie is None else first_tie,
                first_near_tie=first_tie, first_divergence=first_divergence,
                agrees_until_tie=first_divergence is None or (first_tie is not None and first_divergence >= first_tie))


def gguf_context(path):
    """The context length a GGUF file's metadata gives (`<arch>.context_length`), or None where it gives none."""
    import spec_decode
    want = lambda k, t: k.endswith(".context_length") and t in (4, 5, 10, 11)
    try:
        gguf = spec_decode.GGUF(path, lazy=True, stop=want)
    except ValueError:
        return None
    for key, (vtype, value) in gguf.metadata.items():
        if want(key, vtype):
            return value
    return None


def pool_args(model):
    """`--kv-tokens` at the model's context, so a server a check starts takes the pool it took before the automatic default and backs no whole card (docs/CLI.md, serve)."""
    context = gguf_context(model)
    return ["--kv-tokens", str(context)] if context else []


# The loading progress ends in no newline, so a note during the load stands behind its percent sign.
_DEVICE_NOTE = re.compile(r"(?:^|(?<=[0-9]%))(?:"
                          r"(?:\S+ )?\S+ is (?:shared with (?:another process|\d+ other processes)(?: \([^\n]*\))?: (?:grid barriers end at a \d+ s deadline|they share its speed [^\n]*)|no longer shared: grid barriers wait without a deadline)"
                          r"|[a-z]+:\d+: the driver has kept this process's queues stopped for \d+ ms in all so far, the last time "
                          r"(?:because host memory its devices use was moved or taken away|because the driver moved buffers of its own, as it does where memory runs short|for a cause it does not give)"
                          r"; replies stand still meanwhile \(docs/SERVER\.md, Queues the driver stops\)"
                          r")\r?\n", re.M)


def strip_device_notes(err):
    """A device says on stderr that another process also uses it (a sharded suite's parts on one card), or that the driver stopped its queues, at moments no check controls; the checks read stderr without those lines (docs/TESTS.md, --shard)."""
    if isinstance(err, bytes):
        return re.sub(_DEVICE_NOTE.pattern.encode(), b"", err, flags=re.M)
    return _DEVICE_NOTE.sub("", err)


def run_program(command, timeout=None, **options):
    """Run a program to its end and return it with its output captured; one still running after `timeout` seconds is ended and fails with its last output lines, which tell a slow program from a stuck one."""
    try:
        return subprocess.run(command, capture_output=True, timeout=timeout, **options)
    except subprocess.TimeoutExpired as late:
        # POSIX hands the captured part over as bytes even where the run asked for text.
        text = [part.decode("utf-8", "replace") if isinstance(part, bytes) else part or "" for part in (late.stdout, late.stderr)]
        last = ["%s: %s" % (name, line) for name, part in zip(("stdout", "stderr"), text) for line in part.splitlines()[-20:]]
        raise AssertionError("%s still ran after %g s; its last lines:\n%s" % (" ".join(map(str, command)), timeout, "\n".join(last) or "(none)")) from None


# The servers start_server started that still run.
_SERVERS = set()


def alone_on_group(command):
    """Under LLMX_TENSOR_WIDTH fails a command that takes the width while a server of the component runs, since a tensor group is refused beside another process on its cards (docs/CLI.md, Devices another process uses)."""
    assert tensor_width() == 1 or "--tensor-width" not in command or not _SERVERS, "a tensor group would start beside a running server: %s" % " ".join(map(str, command))
    return command


def run_process(args, input=None, cache=None, text=False, timeout=None):
    """Run the llmx CLI from the repository root with the configured device flags and `input` on stdin, returning the finished process; its output is bytes unless `text`."""
    p = run_program(alone_on_group([exe_path()] + device_args(args, cache)), timeout, input=input, encoding="utf-8" if text else None, cwd=ROOT)
    p.stderr = strip_device_notes(p.stderr)
    return p


def cases_tool():
    """The path of llmx-cli-cases beside the executable, or None where it is not."""
    tool = os.path.join(os.path.dirname(os.path.abspath(exe_path())), "llmx-cli-cases")
    return tool if os.path.exists(tool) else None


def run_cases(commands, cache=None):
    """Each of `commands` as run_process(..., text=True) finishes it, all in one process where the build has llmx-cli-cases beside the executable (docs/TESTS.md, Several commands in one process).
    A command that ends that process gets its exit status, and the ones after it a process of their own; a check of the start itself uses run_process."""
    tool = cases_tool()
    if not tool:
        return [run_process(args, cache=cache, text=True) for args in commands]
    left, done = [alone_on_group(device_args(args, cache)) for args in commands], []
    while left:
        with tempfile.TemporaryDirectory(prefix="llmx_cases_") as directory:
            def said(name):
                path = os.path.join(directory, name)
                if not os.path.exists(path):
                    return ""
                with open(path, encoding="utf-8") as f:
                    return f.read()
            fed = b"".join(b"%d\n" % len(args) + b"".join(os.fsencode(a) + b"\0" for a in args) for args in left)
            p = subprocess.run([tool, directory], input=fed, capture_output=True, cwd=ROOT)
            for k, args in enumerate(left):
                rc = said("%d.rc" % k)
                assert rc or p.returncode, "llmx-cli-cases ended without running " + " ".join(args)
                done.append(subprocess.CompletedProcess(args, int(rc) if rc else p.returncode, said("%d.out" % k),
                                                        strip_device_notes(said("%d.err" % k)) + ("" if rc else p.stderr.decode(errors="replace"))))
                if not rc:
                    break
            # Every command has its status, so what ended the process otherwise is a crash as it ends, which a process a command would show too.
            assert not rc or p.returncode == 0, "llmx-cli-cases ended with %d after its last command, %s: %s" % (p.returncode, " ".join(args), (done[-1].stderr + p.stderr.decode(errors="replace"))[-2000:])
            left = left[k + 1:]
    return done


def other_names(path):
    """Names for the file at `path`: its own, one through its parent folder, a hard link, one through a linked folder and, off Windows, a symbolic link; the links are made beside the file's folder."""
    folder, name = os.path.split(path)
    beside = tempfile.mkdtemp(prefix="names-", dir=os.path.dirname(folder))
    hard, soft, linked = (os.path.join(beside, n) for n in ("hard-" + name, "soft-" + name, "folder"))
    os.link(path, hard)
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(folder, linked)
    else:
        os.symlink(folder, linked)
        os.symlink(path, soft)
    names = [path, os.path.join(folder, "..", os.path.basename(folder), name), hard, os.path.join(linked, name)]
    return names if os.name == "nt" else names + [soft]


def check_spares_inputs(what, folder, runs):
    """Each of `runs`, a command and the output in it that names one of the files in `folder` it reads, is refused in one line that says so, and the folder keeps every file and byte."""
    def held():
        return {name: open(os.path.join(folder, name), "rb").read() for name in os.listdir(folder)}
    before = held()
    for args, out in runs:
        p = run_process(args, cache="f32", text=True)
        assert held() == before, "%s: the output %s changed the files it reads" % (what, out)
        # A symbolic link is refused as no regular file, whatever it names.
        why = ["which the output is made from"] + ["not a regular file"] * os.path.islink(out)
        said = [line for line in p.stderr.splitlines() if any(w in line for w in why)]
        assert p.returncode != 0 and len(said) == 1, "%s: the output %s was not refused as an input: %s" % (what, out, p.stderr)
    print("%s: %d outputs that name an input are refused, and its bytes stay  [ok]" % (what, len(runs)))


def run(args, cache=None):
    """Run the llmx CLI, returning (returncode, stdout_text)."""
    p = run_process(args, cache=cache, text=True)
    # A failure's diagnostic is on stderr; hand it back with the output so a caller can tell a missing device kernel from a wrong answer.
    return p.returncode, p.stdout if p.returncode == 0 else p.stdout + p.stderr


def cli_stdout(raw):
    """The bytes the CLI wrote to stdout, from the raw bytes its pipe carried.
    Windows text-mode stdout writes every line feed as CR LF, generated ones included, so there each pair is read back as the line feed it was; elsewhere the bytes arrive as written."""
    return raw.replace(b"\r\n", b"\n") if os.name == "nt" else raw


def generate_text(stdout):
    """The bytes `llmx generate` wrote between its `pp:` and `tg:` lines, from its raw stdout, without the line feed that ends the text.
    The lines `--verbose` adds, the prompt token count before them and the cache, lookup storage, lookup reads, group sums and ahead lines, the generated ids and with a drafter the drafts kept and the verifies fed on the device after, may frame them; any other output raises ValueError."""
    out = cli_stdout(stdout)
    frame = re.fullmatch(rb"(?:prompt tokens: \d+\n)?pp: [^\n]*\n(.*)\ntg: [^\n]*\n(?:kv: [^\n]*\n(?:lookup storage:[^\n]*\n)?(?:lookup reads:[^\n]*\n)?(?:group sums:[^\n]*\n)*(?:ahead:[^\n]*\n)?ids:[^\n]*\n(?:drafts kept:[^\n]*\n(?:own drafts kept:[^\n]*\n)?(?:verifies fed on the device:[^\n]*\n)?)?)?", out, re.S)
    if not frame:
        raise ValueError("generate output outside the pp and tg frame: %r" % out)
    return frame[1]


def stage_shares(devices, width=1):
    """One equal layer share a stage of a comma-separated device list in groups of `width`, since the fit puts every layer of a tiny model on the first stage; none for one stage."""
    stages = (devices.count(",") + 1) // width
    return [1] * stages if stages > 1 else []


def check_stages(name, text, stages):
    """Holds a load's placement text, a line a device or tensor group (LayerSplit::describe), to `stages` stages that each hold layers, since one that holds none leaves nothing to hand over; a load on one stage may print none."""
    if stages < 2:
        return
    lines = re.findall(r"^\S+: (?:no layers|layers \d).*$", text, re.M)
    assert len(lines) == stages and not any(line.endswith(": no layers") for line in lines), "%s: not %d stages that each hold layers: %s" % (name, stages, "; ".join(lines) or text[-800:])


def check_drafts(name, model, prompt="ababab", n=9, chat=False, drafter="lookup", device_fed=False, flags=(), chained=False):
    """Speculative decoding leaves output as it was (docs/SPECULATIVE.md, section 3): generate, greedy and seeded, with `--drafter lookup`, or the `drafter` given, at `--draft-max` 1, 4, 8 and 16 prints the bytes and the ids generate prints with drafts off, and feeds drafts with any drafter but lookup, and with `chat` so does a chat of two turns; `n` tokens after `prompt` fit the model's context.
    With `device_fed`, an embedded drafter on one device, some verify takes its drafts on the device (docs/SPECULATIVE.md, section 7); `flags`, such as a component's own devices, go to every generate.
    No run abandons a pass ahead, its reply ending fed; with `chained`, a drafter whose rows are KV alone, a greedy run with drafts records passes ahead through its timed plain steps wherever the run without records any (docs/SPECULATIVE.md, section 3)."""
    one_device = "," not in os.environ.get("LLMX_DEVICE", "")
    for sampling in (["--temp", "0"], ["--temp", "0.8", "--seed", "3"]):
        base = ["generate", model, prompt, "-n", str(n), "--ignore-eos", "--verbose"] + sampling + list(flags)
        off = run_process(base + ["--drafter", "off"])
        assert off.returncode == 0, "%s generate failed: %s" % (name, off.stderr.decode("utf-8", "replace"))
        want = (generate_text(off.stdout), re.search(rb"^ids:.*$", cli_stdout(off.stdout), re.M)[0])
        ahead = lambda p: [int(v) for v in re.search(rb"^ahead: (\d+) passes recorded ahead, (\d+) abandoned$", cli_stdout(p.stdout), re.M).groups()]
        for k in ("1", "4", "8", "16"):
            on = run_process(base + ["--drafter", drafter, "--draft-max", k])
            assert on.returncode == 0, "%s generate with drafts failed: %s" % (name, on.stderr.decode("utf-8", "replace"))
            got = (generate_text(on.stdout), re.search(rb"^ids:.*$", cli_stdout(on.stdout), re.M)[0])
            fed = re.search(rb"^drafts kept:((?: \d+/\d+)*)$", cli_stdout(on.stdout), re.M)
            assert drafter == "lookup" or fed and sum(int(c.split(b"/")[1]) for c in fed[1].split()) > 0, "%s: generate with the drafter %s fed no draft" % (name, drafter)
            on_device = re.search(rb"^verifies fed on the device: (\d+)$", cli_stdout(on.stdout), re.M)
            assert not (device_fed and one_device) or on_device and int(on_device[1]) > 0, "%s: no verify with the drafter %s took its drafts on the device" % (name, drafter)
            assert got == want, "%s: generate %s with --draft-max %s gave %r, without drafts %r" % (name, sampling, k, got, want)
            recorded, abandoned = ahead(on)
            assert abandoned == 0, "%s: generate with --draft-max %s abandoned %d passes ahead of a reply that ends fed" % (name, k, abandoned)
            assert not (chained and sampling[1] == "0" and ahead(off)[0]) or recorded >= 4, "%s: generate with --draft-max %s recorded %d passes ahead, not its plain steps" % (name, k, recorded)
    if not chat:
        return
    turns = (prompt + "\n" + prompt[::-1] + "\n").encode("utf-8")
    chats = [run_process(["chat", model, "-n", str(n), "--temp", "0"] + flags, input=turns)
             for flags in (["--drafter", "off"], ["--drafter", drafter, "--draft-max", "8"])]
    assert all(c.returncode == 0 for c in chats), "%s chat failed: %s" % (name, chats[-1].stderr.decode("utf-8", "replace"))
    assert chats[0].stdout == chats[1].stdout, "%s: chat with drafts printed other text than without" % name


def announced_port(text):
    """The port a server on --port 0 names in its log `text`, or None before it does: as it listens where it runs without a key, and as it serves in any case, while stderr is no terminal."""
    named = re.search(r"^(?:server: no authentication: every client that reaches |serving .* on http://)127\.0\.0\.1:([0-9]+) ", text, re.M)
    return int(named.group(1)) if named else None


def server_key(command):
    """The key a serve command's flags give, which the readiness poll of a keyed server sends: the first key of --api-key-file, or None without one."""
    command = list(command)
    if "--api-key-file" in command:
        with open(command[command.index("--api-key-file") + 1], encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    return line
    return None


def start_server(command, wait=120, stderr=subprocess.STDOUT, said=None):
    """Start `command`, an `llmx serve` command line, on a loopback port the system gives it and return (process, port, log) once /v1/health answers ok.
    The port is the one the server names, never one chosen here, which another program could take before the server binds it (issue 3795).
    The server logs a line per request, so its output goes to a temporary file: a pipe nobody reads would fill. A check of that very pipe gives it as `stderr`, and as `said` a call that returns the bytes read from it so far."""
    alone_on_group(command)
    # The log names the model by its file name, which on Linux can hold bytes that are not UTF-8, so reading it back replaces them rather than raising in place of the real error.
    log = tempfile.NamedTemporaryFile(mode="w+", encoding="utf-8", errors="replace")
    # Auth is on unless a command names its keys or asks for none, so a server of the suite serves its checks without a key.
    auth = [] if any(flag in command for flag in ("--api-key-file", "--no-auth")) else ["--no-auth"]
    key = server_key(command)
    # The server writes through an opening of its own, so a check that seeks to read the log does not move where a line written meanwhile lands; Windows opens such a file twice only with O_TEMPORARY.
    with open(log.name, "wb", opener=lambda path, flags: os.open(path, flags | getattr(os, "O_TEMPORARY", 0))) as output:
        proc = subprocess.Popen(list(command) + ["--host", "127.0.0.1", "--port", "0"] + auth,
                                stdout=output, stderr=stderr)
    _SERVERS.add(proc)

    def written():
        if said is not None:
            return said().decode("utf-8", "replace")
        log.seek(0)
        return log.read()

    # Anything that ends the wait without a healthy server, a health reply that is not UTF-8 or not JSON included, stops the server before it goes up to the caller.
    try:
        deadline = time.time() + wait
        port = None
        while time.time() < deadline:
            if proc.poll() is not None:
                raise RuntimeError("server exited early: " + written())
            if port is None:
                port = announced_port(written())
            if port is None:
                time.sleep(0.1)
                continue
            try:
                request = urllib.request.Request("http://127.0.0.1:%d/v1/health" % port, headers={"Authorization": "Bearer " + key} if key else {})
                with urllib.request.urlopen(request, timeout=30) as r:
                    if json.load(r).get("status") == "ok":
                        return proc, port, log
            except OSError:
                pass  # 503 while it starts
            time.sleep(0.1)
        raise RuntimeError("server did not come up (%s): %s" % ("it named no port" if port is None else "port %d" % port, written()))
    except BaseException:
        stop_server(proc, log)
        raise


def stop_server(proc, log):
    """Stop a server start_server started and close its log.
    It is killed: the clean exit SIGTERM gives, which the disk tier's checks in tests/server.py wait for, only adds time here."""
    proc.kill()
    proc.wait()
    _SERVERS.discard(proc)
    log.close()


def leave_mid_stream(port, body, after_bytes):
    """A client that leaves mid-stream: `body` goes to /v1/generate as a stream, and the socket closes once `after_bytes` of the reply have arrived, or the server has closed it first."""
    data = json.dumps(dict(body, stream=True)).encode()
    s = socket.create_connection(("127.0.0.1", port), timeout=600)
    s.sendall(b"POST /v1/generate HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n"
              % len(data) + data)
    got = 0
    while got < after_bytes:
        chunk = s.recv(4096)
        if not chunk:
            break
        got += len(chunk)
    s.close()


# The refusal of a device whose backend lacks an op a model needs.
DEVICE_REFUSAL = "which the backend of its device does not implement"


def device_lacks_kernel(rc, out):
    """True for a selected device's unsupported type, unless the runner requires that type, in which case the component fails."""
    if rc == 0 or not os.environ.get("LLMX_DEVICE"):
        return False
    match = re.search(r"inference: (?:embedding|head|layer [0-9]+'s (?:mixer|feed-forward part)) needs tensor [^\r\n]+ of type (?:[A-Z][A-Z0-9_]* \(([0-9]+)\)|([0-9]+)), "
                      r"which the backend of (?:device [0-9]+|[a-z]+(?::[0-9]+)?) does not support", out)
    if not match:
        match = re.search(r"unsupported (?:matrix|embedding) type ([0-9]+)\b", out)
    if not match:
        return False
    type_id = int(next(value for value in match.groups() if value is not None))
    if type_id in REQUIRED_DEVICE_TYPES:
        raise RuntimeError("required device type %s (%d) refused: %s"
                           % (REQUIRED_DEVICE_TYPES[type_id], type_id, out.strip()))
    return True


def device_lacks_expert_cache(model):
    """True where the one listed Vulkan device refuses --expert-cache at load, its running shaders seeing no host write; ROCm and CUDA devices always keep the cache, and no request may fail after a load that took it."""
    devices = os.environ.get("LLMX_DEVICE", "cpu").split(",")
    if not all(d.startswith("vulkan") for d in devices):
        return False
    p = run_process(["logits", model, "ab", "--cpu-moe", "--expert-cache", "1gb"], cache="f32")
    return p.returncode != 0 and b"--expert-cache: the device has no expert cache" in p.stderr


def encoder_refusal(rc, out):
    """The vision encoder's refusal on a device that lacks one of its ops (model/encoder.hpp), which an image component reports as SKIP, or None."""
    match = re.search(r"inference: the vision encoder needs [a-z0-9_]+, which its device does not implement", out)
    return match.group(0) if rc != 0 and match else None


def write_bin(path, floats):
    """Write a list of floats as little-endian f32."""
    with open(path, "wb") as f:
        for x in floats:
            f.write(struct.pack("<f", x))


def read_bin_floats(path):
    with open(path, "rb") as f:
        data = f.read()
    return struct.unpack("<%df" % (len(data) // 4), data)


def max_err(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


# The components that check exact f32 arithmetic against independently generated fixtures run the CLI through this, which asks for f32 on both cache sides where the runtime would store f16.
def run_f32_cache(args):
    return run(args, cache="f32")


def f32_cache_skip(component):
    """True, after reporting the skip, when LLMX_CACHE_TYPE asks for a cache other than f32.
    The exact comparisons need f32 caches; an f16 cache rounds keys and values and is checked by the real-model gate."""
    cache = os.environ.get("LLMX_CACHE_TYPE", "f32")
    if cache == "f32":
        return False
    print("%s: SKIP - its exact comparisons are made with f32 caches (LLMX_CACHE_TYPE=%s)" % (component, cache))
    return True


def arch_file_check(name, program, path, require):
    """An architecture's test program on its fixture file, on the CPU: the calls its layers send against the plan's lists, and what else the program holds on a file."""
    if os.environ.get("LLMX_DEVICE") or tensor_width() > 1:
        return
    tool = os.path.join(os.path.dirname(exe_path()), program + (".exe" if os.name == "nt" else ""))
    if not os.path.exists(tool):
        assert not require, "%s: %s is not beside the executable, and --require-tools asks for it" % (name, program)
        print("%s: SKIP the architecture's file checks - %s is not beside the executable" % (name, program))
        return
    p = subprocess.run([tool, path], capture_output=True, encoding="utf-8", errors="replace", timeout=600)
    assert p.returncode == 0, "%s: %s failed: %s" % (name, program, p.stderr[-800:])


def tensor_width():
    """The tensor width LLMX_TENSOR_WIDTH asks for, 1 without it."""
    return int(os.environ.get("LLMX_TENSOR_WIDTH", "1"))


def tensor_width_skip(component):
    """True, after reporting the skip, when LLMX_TENSOR_WIDTH splits every layer across devices.
    The component's synthetic fixtures have widths a tensor group refuses (an odd feed-forward width, one head, rows of part of a block); tensor-split's fixtures split whole at widths 2 and 4, and the real-model gate runs on groups."""
    width = os.environ.get("LLMX_TENSOR_WIDTH", "1")
    if width == "1":
        return False
    print("%s: SKIP - its synthetic fixtures do not split whole at tensor width %s (LLMX_TENSOR_WIDTH)" % (component, width))
    return True


def parse_logits(out):
    """The `id logit` rows `llmx logits` prints, as a list of ids and a list of logits in its order."""
    ids, values = [], []
    for line in out.splitlines():
        p = line.split()
        if len(p) == 2 and p[0].isdigit():
            ids.append(int(p[0]))
            values.append(float(p[1]))
    return ids, values


def parse_last_rows(out):
    """The rows `llmx logits --last` prints, each its position and its `(id, logit)` pairs in order."""
    rows = []
    for line in out.splitlines():
        parts = line.split()
        if len(parts) < 3 or not parts[0].isdigit():
            continue
        rows.append((int(parts[0]), [(int(parts[i]), float(parts[i + 1])) for i in range(1, len(parts) - 1, 2)]))
    return rows


def perplexity_fields(out):
    """The `name: value` lines `llmx perplexity` prints; a line without a colon or a repeated name raises ValueError."""
    fields = {}
    for line in out.strip().splitlines():
        if ":" not in line:
            raise ValueError("malformed PPL line")
        key, value = line.split(":", 1)
        if key in fields:
            raise ValueError("duplicate PPL field: " + key)
        fields[key] = value.strip()
    return fields


F32_HF_LOGIT_BOUND = 2e-5
F32_HF_NLL_BOUND = 1e-5
F32_SIDES = ["--cache-type-k", "f32", "--cache-type-v", "f32"]


def sequence_rows(component, path, directory, ids, vocab, flags=(), cache=F32_SIDES):
    """The logits rows `logits` prints for `ids`, read through --then-ids after an empty text, every position with `vocab` ids, as a list of id-to-logit maps."""
    text = os.path.join(directory, "empty.txt")
    open(text, "w").close()
    tail = os.path.join(directory, "sequence.ids")
    with open(tail, "w") as f:
        f.write(" ".join(str(i) for i in ids))
    p = run_process(["logits", path, "--file", text, "--then-ids", tail, "--last", str(len(ids)), "--top", str(vocab)] + list(cache) + list(flags), text=True)
    assert p.returncode == 0, "%s: logits %s gave exit %d, stderr %r" % (component, " ".join(flags), p.returncode, p.stderr[-400:])
    lines = p.stdout.splitlines()
    assert lines[0] == "tokens: %d" % len(ids), lines[0]
    result = []
    for position, line in enumerate(lines[1:]):
        fields = line.split()
        assert int(fields[0]) == position and len(fields) == 1 + 2 * vocab, "%s: row %d of %s: %r" % (component, position, flags, line[:80])
        result.append({int(i): float(v) for i, v in zip(fields[1::2], fields[2::2])})
    assert len(result) == len(ids), (flags, len(result))
    return result


def nll(row, target):
    """The negative log-likelihood of `target` under an id-to-logit row."""
    peak = max(row.values())
    return peak + math.log(sum(math.exp(v - peak) for v in row.values())) - row[target]


def held_to_golden(component, name, got, golden, reference="HF's"):
    """The largest logit and NLL errors of `got`, rows from position 0, against the golden, each asserted within the f32 HF bounds."""
    sequence, logits = golden["sequence"], golden["logits"]
    logit_error = max(abs(row[i] - logits[t][i]) for t, row in enumerate(got) for i in range(len(logits[t])))
    nll_error = max([abs(nll(got[t], sequence[t + 1]) - golden["nll"][t]) for t in range(len(got) - 1)] or [0.0])
    assert logit_error <= F32_HF_LOGIT_BOUND, "%s: %s logits differ from %s by %.3g (bound %g)" % (component, name, reference, logit_error, F32_HF_LOGIT_BOUND)
    assert nll_error <= F32_HF_NLL_BOUND, "%s: %s NLL differs from %s by %.3g (bound %g)" % (component, name, reference, nll_error, F32_HF_NLL_BOUND)
    return logit_error, nll_error


def hf_bounds(dtype, devices, family=None, fixture=None):
    """Tiny-fixture bounds from the matrix paths the completed measurement dispatched, one list per device; a capability record is not a witness."""
    assert dtype in ("f32", "f16", "bf16", "int8"), "unknown execution dtype"
    assert isinstance(devices, list) and devices, "missing matrix-path witness"
    paths = set()
    for device in devices:
        assert isinstance(device, list) and all(isinstance(p, str) for p in device), "malformed matrix-path witness"
        assert len(device) == len(set(device)), "duplicate matrix-path witness"
        paths.update(device)
    assert paths and paths <= {"f32", "f16", "f16-mma", "bf16", "bf16-mma", "block-int16", "block-int8"}, "missing, unknown or unqualified matrix path"
    allowed = {"f32": {"f32"}, "f16": {"f32", "f16", "f16-mma", "block-int16"}, "bf16": {"f32", "bf16", "bf16-mma"}, "int8": {"f32", "f16-mma", "block-int16", "block-int8"}}
    assert paths <= allowed[dtype], "matrix paths disagree with the execution dtype"
    if paths == {"f32"}:
        bound = F32_HF_LOGIT_BOUND
        if fixture is not None:
            with open(os.path.join(ROOT, "tests", "data", "dtype_budget.json"), encoding="utf-8") as f:
                allowances = json.load(f).get("f32_reference_allowances", [])
            for allowance in allowances:
                keys = ("name", "config", "weights_sha256", "packed_sha256")
                if allowance["family"] == family and all(fixture.get(k) == allowance[k] for k in keys):
                    spread = allowance["max_reference_logit_error"]
                    assert math.isfinite(spread) and spread > 0, "invalid frozen reference allowance"
                    bound += spread
                    break
        return {"logit": bound, "nll": 1e-5}
    # int8 runs as f16 where no product had an 8-bit build, BF16 weights' TF32 tile among them, and is held to f16's budget there.
    if dtype == "int8" and "block-int8" not in paths:
        dtype = "f16"
    with open(os.path.join(ROOT, "tests", "data", "dtype_budget.json"), encoding="utf-8") as f:
        doc = json.load(f)
    # The TF32 tile's sums take the F16 budget only once its own calibration record shows it within that budget (tools/calibrate_dtype.py, f16-mma).
    assert "f16-mma" not in paths or "f16-mma" in doc["dtypes"], "f16-mma has no frozen calibration record"
    # A superblock family's matrix tile needs the record of its own sums (f16-mma-q4k, f16-mma-q6k).
    assert "f16-mma" not in paths or family not in ("q4-k", "q6-k") or "f16-mma-" + family.replace("-", "") in doc["dtypes"], "the superblock tile has no frozen calibration record"
    # The BF16 tile's sums likewise take the BF16 budget only once its record shows it within that budget (tools/calibrate_dtype.py, bf16-mma).
    assert "bf16-mma" not in paths or "bf16-mma" in doc["dtypes"], "bf16-mma has no frozen calibration record"
    if family == "q3-k" and dtype != "bf16":
        family = None
    if family is not None:
        assert family in doc.get("families", {}), "missing frozen fixture-family budget"
        doc = doc["families"][family]
    budget = doc["dtypes"][dtype]
    bounds = {"logit": budget["logit_budget"], "nll": budget["nll_budget"]}
    assert all(math.isfinite(v) and v > 0 for v in bounds.values()), "invalid frozen dtype budget"
    return bounds


def hf_logit_error(name, got, expected, precision="f32", paths=None, bound=None):
    """The largest full-vocabulary logit error against a tiny HF fixture, at its approved precision's bound."""
    if bound is None:
        bound = hf_bounds(precision, paths)["logit"] if paths is not None else {"f32": F32_HF_LOGIT_BOUND}[precision]
    assert set(got) == set(range(len(expected))), "missing %s logits" % name
    assert all(math.isfinite(v) for v in got.values()), "non-finite %s logits" % name
    error = max(abs(got[i] - value) for i, value in enumerate(expected))
    assert error < bound, "%s/HF logit error: %.8f" % (name, error)
    return error


def check_logprob_row(entries, logits):
    """Server values must equal the witnessed CLI row's log-softmax, within decimal output and F32 rounding alone."""
    ids = [entry["id"] for entry in entries]
    assert ids and len(set(ids)) == len(ids) and all(i in logits for i in ids), "invalid server logprob ids"
    shift = max(logits.values())
    normalizer = math.log(math.fsum(math.exp(x - shift) for x in logits.values()))
    worst = 0.0
    for entry in entries:
        want = logits[entry["id"]] - shift - normalizer
        error = abs(entry["logprob"] - want)
        # CLI logits have six decimal places: their error changes log-softmax by at most 1e-6, plus the server's one F32 rounding.
        limit = 1e-6 + abs(want) * 2**-23
        assert error <= limit, "server/CLI logprob mismatch: %.9g > %.9g" % (error, limit)
        worst = max(worst, error)
    return worst


def parse_ids(out):
    """The token IDs `llmx tokenize` prints."""
    return [int(t) for t in out.replace(",", " ").split()]


def tokenize_failures(model, cases, ids=None):
    """The tokenizer golden's cases whose text `llmx tokenize` on `model` does not turn into their `ids`, each as (text escaped to ASCII, the ids wanted, what the CLI gave).
    `ids`, when given, maps each position of a model that holds only part of a vocabulary to the id it stands for."""
    failures = []
    for case in cases:
        rc, out = run(["tokenize", model, case["text"]])
        if rc != 0:
            got = "exit %d: %s" % (rc, out.strip())
        else:
            got = [ids[p] for p in parse_ids(out)] if ids else parse_ids(out)
        if got != case["ids"]:
            # The Windows console is not UTF-8, so the text is escaped rather than crashing the report on the cases most likely to fail.
            failures.append((case["text"].encode("unicode_escape").decode("ascii"), case["ids"], got))
    return failures


# The real-model HF gates, tests/baseline.py and tests/baseline_8b.py, check their outputs with these validators, each at its own model's vocabulary, context and bounds.
# A validator raises ValueError on the first rule an output breaks and returns what it measured otherwise.

def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_ids(output, expected):
    ids = parse_ids(output)
    require(ids == expected, "token IDs differ from HF")
    return {"tokens": len(ids)}


def check_logits(output, case, vocab, bounds, require_top1=True):
    """`llmx logits --top 10` for a reference case: the prompt's exact token count, then ten unique IDs below `vocab` with finite logits sorted from the top, none beyond `bounds["max_abs_logit"]`.
    HF's top-1 must lead unless the caller counts the top-1 matches over its cases, and the top-5 overlap as top5_overlap counts it must reach `bounds["top5_overlap"]`."""
    lines = output.strip().splitlines()
    require(len(lines) == 11 and lines[0] == "tokens: " + str(case["n_tokens"]),
            "wrong logit count or prompt token count")
    pairs = [line.split() for line in lines[1:]]
    require(all(len(pair) == 2 for pair in pairs), "malformed logits")
    ids = [int(pair[0]) for pair in pairs]
    values = [float(pair[1]) for pair in pairs]
    require(len(set(ids)) == 10 and all(0 <= token < vocab for token in ids),
            "duplicate or invalid logit token IDs")
    require(all(math.isfinite(value) and abs(value) <= bounds["max_abs_logit"] for value in values),
            "non-finite or implausible logits")
    require(all(a >= b for a, b in zip(values, values[1:])), "logits not sorted")
    if require_top1:
        require(ids[0] == case["top_ids"][0], "top-1 %d, HF %d" % (ids[0], case["top_ids"][0]))
    overlap = top5_overlap(ids, case["top_ids"], case["top_logits"], values)
    require(overlap >= bounds["top5_overlap"],
            "top-5 overlap %d/5 below bound %d" % (overlap, bounds["top5_overlap"]))
    return {"top1": ids[0], "top5_overlap": overlap, "top_ids": ids, "top_logits": values}


def check_top1(matched, total, needed):
    """A file whose bounds name the top-1 matches it keeps: `matched` of the `total` rankings must be HF's, at least `needed`."""
    require(matched >= needed, "top-1 matches HF on %d of %d rankings, below the %d this file keeps" % (matched, total, needed))
    return {"top1_matches": matched, "rankings": total}


def first_id(output):
    """The top token id of `llmx logits` output, None where it has none."""
    lines = output.strip().splitlines()
    try:
        return int(lines[1].split()[0])
    except (IndexError, ValueError):
        return None


def check_ppl(output, case, total_tokens, context, bounds):
    """`llmx perplexity` for a reference case of a `total_tokens` text: exactly its fields, every count exact (the context size is `context` for the continuous case), and a finite mean NLL within `bounds["continuous_nll"]` of HF's, or `bounds["window_nll"]` in windows."""
    fields = perplexity_fields(output)
    counts = {"tokens": total_tokens, "used tokens": case["used_tokens"],
              "scored tokens": case["n_scored"], "chunks": case["chunks"],
              "context size": case["context_size"] or context}
    require(set(fields) == set(counts) | {"mean NLL", "perplexity"}, "missing or unexpected PPL fields")
    for key, expected in counts.items():
        require(int(fields[key]) == expected, "PPL %s %s, expected %d" % (key, fields[key], expected))
    nll, ppl = float(fields["mean NLL"]), float(fields["perplexity"])
    require(math.isfinite(nll) and math.isfinite(ppl) and nll >= 0 and ppl >= 1,
            "invalid NLL/PPL")
    bound = bounds["window_nll"] if case["context_size"] else bounds["continuous_nll"]
    delta = abs(nll - case["mean_nll"])
    require(delta <= bound, "mean NLL %.6f vs HF %.6f: difference %.9g exceeds bound %.9g"
            % (nll, case["mean_nll"], delta, bound))
    # The CLI prints six significant digits.
    require(math.isclose(ppl, math.exp(nll), rel_tol=2e-5), "inconsistent NLL/PPL")
    return dict(counts, mean_nll=nll, perplexity=ppl, hf_mean_nll=case["mean_nll"],
                absolute_nll_delta=delta, bound=bound)


# Every perplexity case is scored both ways: in batched passes, the prompt path, and one token at a time, the decode path.
# On a device they are different kernels, so scoring only one way would leave one set of them without an HF check.
PPL_MODES = ("batched", "per-token")


def ppl_cases(doc):
    """A perplexity fixture's cases: the whole text in one window, then its windowed cases."""
    return [dict(doc, context_size=0, max_chunks=0, chunks=1, used_tokens=doc["n_tokens"])] + doc["chunk_cases"]


def ppl_command(model, path, case, mode, ubatch=None):
    """The `llmx perplexity` command scoring `case` of the text in the file `path` in `mode`, one of PPL_MODES."""
    args = ["perplexity", model, "--file", path, "--threads", "6"]
    if ubatch:
        args += ["--ubatch", str(ubatch)]
    if mode == "per-token":
        args.append("--per-token")
    if case["context_size"]:
        args += ["--ctx-size", str(case["context_size"])]
    if case["max_chunks"]:
        args += ["--chunks", str(case["max_chunks"])]
    return args


def matrix_paths(stderr):
    """Exactly one completed CLI diagnostic witness, its effective dtype and each device's dispatched matrix paths, and the types of K and V and each device's kernel plan record where the line carries them (an earlier binary's has neither)."""
    records = [line[len("matrix-paths: "):] for line in stderr.splitlines() if line.startswith("matrix-paths: ")]
    assert len(records) == 1, "missing or repeated matrix-path witness"
    record = json.loads(records[0])
    assert isinstance(record, dict) and set(record) - {"cache", "kernels"} == {"dtype", "devices"}, "malformed matrix-path record"
    if "cache" in record:
        cache = record["cache"]
        assert isinstance(cache, dict) and set(cache) == {"k", "v"} and all(t in ("f16", "f32", "native") for t in cache.values()), "malformed cache types in the matrix-path record"
    return record


def hf_execution(stderr, family=None, fixture=None):
    """The frozen bounds of the paths the one completed CLI diagnostic witness names; only actual paths choose the bound."""
    record = matrix_paths(stderr)
    return hf_bounds(record["dtype"], record["devices"], family, fixture)


def hf_result(p, family=None, fixture=None):
    """A finished diagnostic command's stdout and witnessed logit/NLL bounds; it must have succeeded."""
    assert p.returncode == 0, "HF diagnostic failed: " + p.stdout + p.stderr
    return p.stdout, hf_execution(p.stderr, family, fixture)


def run_hf(args, family=None, fixture=None):
    """A successful diagnostic command with f32 caches, its stdout and witnessed logit/NLL bounds."""
    return hf_result(run_process(args, cache="f32", text=True), family, fixture)


def check_hf_fixture(name, model, cases, perplexity, text, ubatches, placements=((),), *, family=None, fixture=None, flags=()):
    """A tiny model against its HF fixture at 1 and 4 threads, with f32 caches, `flags` added to every command.
    Every case's full vocabulary and windowed NLL must stay within the bounds of the actual execution paths (a placement other than the empty one runs at 4 threads only).
    Returns the largest logit error and the number of logit comparisons."""
    worst, worst_nll, count = 0.0, 0.0, 0
    logit_bounds, nll_bounds = set(), set()
    runs = []
    for threads in (1, 4):
        for ubatch in ubatches:
            for case, placement in ((c, p) for c in cases for p in placements if threads == 4 or not p):
                runs.append((case, ["logits", model, case["text"], "--top", str(len(case["logits"])),
                                    "--threads", str(threads), "--ubatch", str(ubatch)] + list(placement) + list(flags)))
        for case in perplexity:
            runs.append((case, ["perplexity", model, text, "--threads", str(threads), "-c", str(case["context"])] + list(flags)))
    for (case, args), p in zip(runs, run_cases([args for _, args in runs], cache="f32")):
        out, bounds = hf_result(p, family, fixture)
        if args[0] == "logits":
            worst = max(worst, hf_logit_error(name, dict(zip(*parse_logits(out))), case["logits"], bound=bounds["logit"]))
            logit_bounds.add(bounds["logit"])
            count += 1
        else:
            error = abs(float(perplexity_fields(out)["mean NLL"]) - case["mean_nll"])
            assert math.isfinite(error) and error < bounds["nll"], "%s/HF NLL error: %.8f (bound %.8f)" % (name, error, bounds["nll"])
            worst_nll = max(worst_nll, error)
            nll_bounds.add(bounds["nll"])
    print("%s HF: max logit error %.8f, bounds %s; max NLL error %.8f, bounds %s" %
          (name, worst, sorted(logit_bounds), worst_nll, sorted(nll_bounds)))
    return worst, count


# The directories the dead-code and docs checks read, beside the files at the root; build trees and other untracked output at the root are left out.
TREE_DIRS = ("src", "tests", "tools", "docs", "cmake", "docker", ".github")
# Files read as text; any other file is only known to exist.
TEXT_SUFFIXES = (".hpp", ".cpp", ".h", ".gpu", ".comp", ".glsl", ".py", ".md", ".txt", ".yml", ".yaml", ".cmake", ".in", ".bat")


def cmake_programs(cmake):
    """The build's executables, {target: source}, and its CTests, {name: the program each runs}, read from the text of the CMake files."""
    targets = dict(re.findall(r"(?:add_executable|llmx_program)\(([\w-]+)\s+([\w/.]+)", cmake))
    ctests = dict(re.findall(r"add_test\(NAME ([\w-]+) COMMAND (?:\$\{Python3_EXECUTABLE\} \S*/)?([\w.-]+)", cmake))
    for name, source in re.findall(r"llmx_test\(([\w-]+)\s+([\w/.]+)", cmake):
        ctests[name] = "llmx-%s-test" % name
        targets[ctests[name]] = source
    return targets, ctests


def tree_files():
    """The paths from the root, with '/' separators, of the files a commit of this tree would hold: git's tracked files still on disk and the new ones it does not ignore.
    A copy without .git, such as an export, is walked instead, build output and caches left out."""
    if os.path.exists(os.path.join(ROOT, ".git")):
        r = subprocess.run(["git", "-C", ROOT, "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                           capture_output=True)
        if r.returncode:
            raise RuntimeError("git ls-files failed in %s: %s" % (ROOT, r.stderr.decode(errors="replace").strip()))
        names = sorted(set(r.stdout.decode("utf-8").split("\0")) - {""})
        return [n for n in names if os.path.isfile(os.path.join(ROOT, n))]
    names = [n for n in os.listdir(ROOT) if os.path.isfile(os.path.join(ROOT, n))]
    for top in TREE_DIRS:
        for directory, dirs, files in os.walk(os.path.join(ROOT, top)):
            dirs[:] = sorted(d for d in dirs if d != "__pycache__")
            rel = os.path.relpath(directory, ROOT).replace(os.sep, "/")
            names += [rel + "/" + f for f in files if not f.endswith(".pyc")]
    return names


def read_tree():
    """(texts, paths): every text file of the tree by its path from the root, and the set of every file path, the files at the root and under TREE_DIRS only.
    The evidence under docs/benchmarks/ and the test data are dated or generated, so their files are paths only; line endings are read as line feeds, so a checkout with CR LF reads the same."""
    texts, paths = {}, set()
    for path in tree_files():
        if "/" in path and not path.startswith(tuple(d + "/" for d in TREE_DIRS)):
            continue
        paths.add(path)
        if path.endswith(TEXT_SUFFIXES) and not path.startswith(("docs/benchmarks/", "tests/data/")):
            with open(os.path.join(ROOT, path), encoding="utf-8", errors="replace") as f:
                texts[path] = f.read()
    return texts, paths


CPP_BLANKS = re.compile(r"""//[^\n]*|/\*.*?\*/|(?:u8|u|U|L)?R"([^(\s]*)\(.*?\)\1"|(?:u8|u|U|L)?"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])+'""", re.S)


def cpp_code(text, keep_strings=False):
    """C++ or GLSL `text` with its comments blanked and, unless `keep_strings`, its string and character literals emptied, every line feed kept so that line numbers hold."""
    def blank(m):
        s = m.group(0)
        keep = "\n" * s.count("\n")
        if s.startswith("/"):
            return " " + keep
        return s if keep_strings else ('""' + keep if not s.startswith("'") else "' '" + keep)
    return CPP_BLANKS.sub(blank, text)


# The findings the dead-code and docs checks still report, each with how often it occurs and why it is still there (AGENTS.md, Dead code and stale docs).
KNOWN_FINDINGS = os.path.join(ROOT, "tests", "data", "known_findings.txt")


def known_findings(text, checks):
    """The entries of the known-findings list `text`: (check, file, name) -> (times it occurs, reason).
    A line is `check | file | name | times | reason`; `#` starts a comment line.
    An entry whose check is not one of `checks`, every check of both components, is refused, as are one without a reason or a count, and one listed twice."""
    entries = {}
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = [f.strip() for f in line.split(" | ")]
        if len(fields) != 5 or not all(fields) or not re.fullmatch(r"[1-9]\d*", fields[3]):
            raise ValueError("known findings line %d: expected 'check | file | name | times | reason': %s" % (n, line))
        if fields[0] not in checks:
            raise ValueError("known findings line %d names no check the components have: %s" % (n, fields[0]))
        key = tuple(fields[:3])
        if key in entries:
            raise ValueError("known findings line %d lists %s again" % (n, " | ".join(key)))
        entries[key] = (int(fields[3]), fields[4])
    return entries


def load_known_findings():
    """The known-findings list, each line's check held to the checks of both components, so a mistyped one fails every job rather than staying unsettled."""
    import dead_code
    import docs_check
    with open(KNOWN_FINDINGS, encoding="utf-8") as f:
        return known_findings(f.read(), dead_code.SOURCE_CHECKS + dead_code.LINKED_CHECKS + docs_check.CHECKS)


def settle_findings(found, checks, listed, say=print):
    """Hold `found`, (check, file, name) -> [where each occurrence was seen], to the entries of `listed` whose check is one of `checks`.
    Says each finding the list lacks, each that occurs another number of times than listed, and each entry of those checks that no longer occurs, and returns True when there are none."""
    mine = {k: v for k, v in listed.items() if k[0] in checks}
    new = sorted(k for k in found if k not in mine)
    recount = sorted(k for k in found if k in mine and len(found[k]) != mine[k][0])
    gone = sorted(k for k in mine if k not in found)
    for k in new:
        say("  new finding: %s | %s | %s  (%s)" % (k + ("; ".join(found[k]),)))
    for k in recount:
        say("  occurs %d times, listed %d: %s | %s | %s  (%s)" % ((len(found[k]), mine[k][0]) + k + ("; ".join(found[k]),)))
    for k in gone:
        say("  listed but no longer found, so its line in tests/data/known_findings.txt goes: %s | %s | %s" % k)
    return not new and not recount and not gone


def arch_fixtures(directory):
    """One small GGUF for each architecture of src/model/arch/registry.hpp, written into `directory` by the suite's own generators, as {name: (path, architecture, tags)}.
    The tags say what a fixture holds: routed (expert layers), recurrent (layers that keep a state), lookup (lookup tables), mtp (an embedded drafter), native (a native cache format), f32native (one that is the F32 widths), norope (no rope, so --yarn is refused) and stateffn (feed-forward parts that read their layers' state slots, so --cpu-moe is refused)."""
    import f32
    import fixture_deepseek4
    import fixture_inkling2
    import fixture_minimax
    import fixture_nemochonk
    import fixture_sensenova_loop
    import moe
    import qwen35
    import tensor_split as ts

    def subdirectory(name):
        path = os.path.join(directory, name)
        os.makedirs(path, exist_ok=True)
        return path

    data = os.path.join(ROOT, "tests", "data")
    out = {"qwen3": (f32.write_model(os.path.join(directory, "qwen3.gguf"), f32.tensors(False, config=ts.CONFIG, vocab=ts.VOCAB),
                                     config=dict(ts.CONFIG, context_length=128), tokens=ts.TOKENS), "qwen3", set()),
           "qwen3moe": (f32.write_model(os.path.join(directory, "qwen3moe.gguf"), moe.tensors(ts.MOE_SEED, ts.MOE_CONFIG, ts.VOCAB),
                                        config=dict(ts.MOE_CONFIG, context_length=128), arch="qwen3moe", tokens=ts.TOKENS), "qwen3moe", {"routed"})}
    for name, spec, tags in (("qwen35", ts.QWEN35, {"recurrent"}), ("qwen35moe", ts.QWEN35MOE, {"recurrent", "routed"})):
        out[name] = (qwen35.write_fixture(subdirectory(name), dict(spec, config=dict(spec["config"], context_length=128)), tokens=ts.TOKENS), name, tags)
    mtp = next(f for f in qwen35.FIXTURES if f["name"] == "hv3-mtp")
    out["qwen35 mtp"] = (qwen35.write_fixture(subdirectory("mtp"), dict(mtp, config=dict(mtp.get("config", {}), context_length=128))), "qwen35", {"recurrent", "mtp"})
    with open(os.path.join(data, "minimax_m3_reference.json"), encoding="utf-8") as f:
        small = json.load(f)["fixtures"]["small"]
    out["minimax-m3"] = (str(fixture_minimax.write_minimax(os.path.join(directory, "minimax.gguf"), small["config"], fixture_minimax.make_state(small["config"], small["seed"]))),
                         "minimax-m3", {"routed"})
    with open(os.path.join(data, "deepseek41_reference.json"), encoding="utf-8") as f:
        args, state, engram = fixture_deepseek4.fixture_from_document(json.load(f))
    out["deepseek41"] = (str(fixture_deepseek4.write_deepseek41(os.path.join(directory, "deepseek41.gguf"), dict(args, max_seq_len=1024), state, engram, "fork")),
                         "deepseek41", {"routed", "recurrent", "lookup", "native"})
    with open(os.path.join(data, "inkling2_reference.json"), encoding="utf-8") as f:
        ink = json.load(f)["fixture"]
    out["inkling2_loop"] = (str(fixture_inkling2.write_inkling2(os.path.join(directory, "inkling2.gguf"), ink["config"], fixture_inkling2.make_state(ink["config"], ink["seed"]))),
                            "inkling2_loop", {"routed", "recurrent", "native", "f32native", "norope", "stateffn"})
    with open(os.path.join(data, "sensenova_loop_reference.json"), encoding="utf-8") as f:
        seed = json.load(f)["fixture"]["seed"]
    out["sensenova_loop"] = (fixture_sensenova_loop.write_sensenova_loop(os.path.join(directory, "sensenova_loop.gguf"), fixture_sensenova_loop.make_state(seed)), "sensenova_loop", {"recurrent"})
    with open(os.path.join(data, "nemochonk_reference.json"), encoding="utf-8") as f:
        seed = json.load(f)["fixtures"]["nano"]["seed"]
    nano = dict(fixture_nemochonk.config_of("nano"), context_length=128)
    out["nemochonk"] = (os.path.join(directory, "nemochonk.gguf"), "nemochonk", {"routed", "recurrent", "mtp", "norope"})
    fixture_nemochonk.write_nemochonk(out["nemochonk"][0], nano, fixture_nemochonk.make_state(nano, seed), seed)
    # The Flash-Next fixture is the checked-in text model of the image component, which tools/vision_reference.py writes with tests/image.py's write_qwen4exp_fixture.
    out["qwen4exp"] = (os.path.join(data, "vision", "tiny-qwen4exp-image.gguf"), "qwen4exp", {"routed", "recurrent", "lookup"})
    return out
