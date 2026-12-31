import concurrent.futures
import errno
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import time

import common
import f32
import moe


# The command-line surface the numerical components do not reach: device refusals, experts on the CPU, the file listing, usage errors and the help pages against the flags each command reads.
# It needs no device, so it runs in every job.


# How a Vulkan or ROCm device that cannot be made is refused: a build without the backend names the backend, and a build with it names what it lacks.
NO_VULKAN = ("error: --device vulkan: this build has no Vulkan backend", "error: vulkan: ")
NO_ROCM = ("error: --device rocm: this build has no ROCm backend", "error: rocm: ")


def whole_layers():
    """The flags that keep every layer whole where LLMX_TENSOR_WIDTH asks for a group, which refuses the tiny model's 19 feed-forward rows."""
    return ["--tensor-width", "1"] if common.tensor_width() > 1 else []


def check_device(model):
    """A build without the Vulkan or ROCm backend refuses that backend's device, and a build with it refuses a device it cannot open; none runs on the CPU instead.
    The model commands and the synthetic bench each reach the device through their own call."""
    for name, refused, missing in (("vulkan", NO_VULKAN, "error: vulkan: no device at index 999999"),
                                   ("rocm", NO_ROCM, "error: rocm: no device 999999")):
        for args in (["logits", model, "a"], ["bench", "--size", "32", "--iters", "1", "--p", "1", "--n", "1"]):
            p = common.run_process(args + ["--device", name + ":0"], text=True, timeout=120)
            messages = refused
            if p.returncode == 0:
                # Only a build with the backend and a device 0 gets here, so an index no machine has stands in for the missing device.
                p = common.run_process(args + ["--device", name + ":999999"], text=True, timeout=120)
                messages = (missing,)
            assert p.returncode == 1 and not p.stdout and any(m in p.stderr for m in messages), (name, args, p.returncode, p.stdout, p.stderr)


def check_expert_flags(model):
    """A model without routed layers refuses experts on the CPU on the CPU as on a device, with status 1 and the name of the flag given, from every command that takes the flags.
    The CPU is always tried, and the configured device as well when it is one device other than the CPU; a stream point beside the flag changes nothing in the refusal."""
    configured = os.environ.get("LLMX_DEVICE", "cpu")
    devices = ["cpu"] + ([configured] if configured != "cpu" and "," not in configured else [])
    commands = (["generate", model, "a", "-n", "1"], ["chat", model], ["logits", model, "a"], ["perplexity", model, "a b c d"],
                ["bench", "--model", model, "--p", "1", "--n", "1", "--r", "1"], ["serve", model, "--port", "0", "--no-auth"])
    for device in devices:
        for command in commands:
            for flags in (["--n-cpu-moe", "1"], ["--cpu-moe"],
                          ["--n-cpu-moe", "1", "--moe-stream-from", "2"], ["--cpu-moe", "--moe-stream-from", "2"]):
                p = common.run_process(command + flags + ["--device", device], input="", text=True, timeout=120)
                expected = "error: %s: the model has no expert layers\n" % flags[0]
                assert p.returncode == 1 and p.stderr.endswith(expected), (command, flags, device, p.returncode, p.stdout, p.stderr)
    return len(devices)


THREADS_NOTE = "note: --threads and --threads-batch set the CPU's workers, and this placement runs nothing on the CPU, so they change nothing"


def check_threads_note(directory, model):
    """A positive --threads or --threads-batch on a placement that runs nothing on the CPU is noted once, from a model command and the synthetic bench (docs/CLI.md).
    The CPU, experts kept on the CPU beside a device, and counts left automatic run without the note; the note is reached only where the configured device is not the CPU."""
    configured = os.environ.get("LLMX_DEVICE", "cpu")
    gpu_only = "cpu" not in configured.split(",")
    for flags, noted in ((["--threads", "2"], gpu_only), (["-tb", "2"], gpu_only), (["--threads", "0"], False), ([], False)):
        for command in (["generate", model, "a", "-n", "1"], ["bench", "--size", "32", "--iters", "1", "--p", "1", "--n", "1"]):
            if command[0] == "bench" and flags[:1] == ["-tb"]:
                continue
            # The note does not depend on how a device list is split.
            layer_split = whole_layers() if command[0] == "generate" else []
            p = common.run_process(command + flags + layer_split, text=True, timeout=120)
            assert p.returncode == 0 and (THREADS_NOTE in p.stderr) == noted, (command, flags, configured, p.returncode, p.stderr)
            assert p.stderr.count(THREADS_NOTE) <= 1, (command, flags, p.stderr)
    p = common.run_process(["generate", model, "a", "-n", "1", "--device", "cpu", "--threads", "2"], text=True, timeout=120)
    assert p.returncode == 0 and THREADS_NOTE not in p.stderr, (p.returncode, p.stderr)
    if gpu_only and "," not in configured:
        weights = moe.tensors()
        experts = f32.write_model(os.path.join(directory, "threads-moe.gguf"), weights, config=moe.CONFIG, arch="qwen3moe")
        p = common.run_process(["generate", experts, "a", "-n", "1", "--cpu-moe", "--expert-cache", "0", "--threads", "2"], text=True, timeout=120)
        assert p.returncode == 0 and THREADS_NOTE not in p.stderr, (p.returncode, p.stderr)
    return gpu_only


def check_vulkan_notes(model):
    """On a Vulkan device, a --numerics relaxed its device has no relaxed path for changes nothing and is noted once rather than accepted silently, and --kernels generic, which turns the plan's rows off, writes no note (docs/VULKAN.md).
    A device whose f16 path names the matrix unit has the relaxed tiles and takes --numerics relaxed without a note; the notes are reached only where the configured device is one Vulkan device."""
    configured = os.environ.get("LLMX_DEVICE", "cpu")
    if not configured.startswith("vulkan:") or "," in configured:
        return False
    base = ["generate", model, "a", "-n", "1", "--dtype", "f16"]
    p = common.run_process(base, text=True, timeout=120)
    assert p.returncode == 0 and "note: --kernels" not in p.stderr and "note: --numerics" not in p.stderr, (p.returncode, p.stderr)
    has_relaxed = "f16-mma" in p.stderr
    for flags, note, noted in ((["--kernels", "generic"], "note: --", False),
                               (["--numerics", "relaxed"], "note: --numerics relaxed changes nothing on Vulkan device ", not has_relaxed),
                               (["--kernels", "default", "--numerics", "exact"], "note: --", False)):
        p = common.run_process(base + flags, text=True, timeout=120)
        assert p.returncode == 0 and p.stderr.count(note) == (1 if noted else 0), (flags, p.returncode, p.stderr)
    return True


def check_info(directory):
    """`info` names the architecture and the layer count, and lists every tensor written with its type, shape and size."""
    weights = moe.tensors()
    model = f32.write_model(os.path.join(directory, "tiny-moe.gguf"), weights, config=moe.CONFIG, arch="qwen3moe")
    rc, out = common.run(["info", model])
    assert rc == 0, out
    lines = out.splitlines()
    assert '  general.architecture = "qwen3moe"' in lines, out
    assert "  qwen3moe.block_count = %d" % moe.CONFIG["block_count"] in lines, out
    # write_model adds one Q8_0 block ahead of the weights.
    expected = [("Q8_0", "unused.weight", [32], 34)]
    expected += [("F32", name, shape, 4 * math.prod(shape)) for name, _, shape, _ in weights]
    assert "Tensors: %d" % len(expected) in lines, out
    listed = [(kind, name, [int(n) for n in shape.split(", ")], int(size)) for kind, name, shape, size in
              re.findall(r"^  (\S+) (\S+) shape=\[([\d, ]+)\] elements=\d+ bytes=(\d+)$", out, re.M)]
    assert listed == expected, listed
    # native is the model's declared cache format, so a model declaring none refuses it by the flag of the side that names it, as it loads.
    for flag, side in (("--cache-type-k", "--cache-type-v"), ("--cache-type-v", "--cache-type-k")):
        p = common.run_process(["generate", model, "a", "-n", "1", flag, "native", side, "f32"], text=True)
        assert p.returncode == 1 and flag + ": this model declares no native cache format" in p.stderr, "cli: %s native gave exit %d, stderr %r" % (flag, p.returncode, p.stderr[-300:])


def check_known_storage(directory):
    """Known layouts open for metadata and tokenization while execution and conversion still refuse unsupported weights."""
    config = dict(f32.CONFIG, embedding_length=256, block_count=1)
    weights = f32.tensors(False, config=config)
    for used in (True, False):
        name = "token_embd.weight" if used else "unused.q8_1"
        shape = [256, f32.VOCAB] if used else [256]
        # Q8_1 is a registered 32-value, 36-byte layout, but has no runtime dequantizer.
        raw = bytes(36 * (math.prod(shape) // 32))
        path = os.path.join(directory, "known-storage-%s.gguf" % used)
        model = f32.write_model(path, [w for w in weights if w[0] != name], config=config,
                                quantized=[(name, shape, 9, raw)])
        p = common.run_process(["info", model], text=True)
        line = "  Q8_1 %s shape=[%s] elements=%d bytes=%d" % (name, ", ".join(map(str, shape)), math.prod(shape), len(raw))
        assert p.returncode == 0 and line in p.stdout.splitlines(), (p.returncode, p.stdout, p.stderr)
        p = common.run_process(["tokenize", model, "hello"], text=True)
        assert p.returncode == 0 and p.stdout == "104, 101, 108, 108, 111\n", (p.returncode, p.stdout, p.stderr)
        p = common.run_process(["detokenize", model, "104,101,108,108,111"], text=True)
        assert p.returncode == 0 and p.stdout == "hello\n", (p.returncode, p.stdout, p.stderr)
        p = common.run_process(["generate", model, "a", "-n", "1", "--device", "cpu", "--threads", "1"], text=True)
        refusal = ("embedding needs tensor %s of type Q8_1 (9), which the backend of cpu does not support" % name if used else
                   "unused tensor %s of type Q8_1 (9) is not supported by any model backend" % name)
        assert p.returncode == 1 and not p.stdout and ("error: inference: " + refusal) in p.stderr, (p.returncode, p.stdout, p.stderr)
        outputs = [os.path.join(directory, "unsupported." + ext) for ext in ("json", "bin")]
        for output in outputs:
            with open(output, "wb") as f:
                f.write(b"existing output")
        p = common.run_process(["dequantize", model] + outputs, text=True)
        assert p.returncode == 1 and not p.stdout and ("unsupported tensor type in dequantize: " + name) in p.stderr, (p.returncode, p.stdout, p.stderr)
        for output in outputs:
            with open(output, "rb") as f:
                assert f.read() == b"existing output", output


def usage_error(args, page, reason=""):
    """`args` must be refused as a usage error: status 2, nothing on stdout, and `page`'s help on stderr followed by the reason, which starts with `reason`.
    The line is run as written, without the configured device flags, so a check of missing arguments stays one."""
    p = subprocess.run([common.exe_path()] + args, capture_output=True, timeout=10)
    err = p.stderr.decode("utf-8", "replace")
    assert p.returncode == 2 and not p.stdout, (args, p.returncode, p.stdout, err)
    assert err.startswith("llmx ") and ("Usage: llmx " + page) in err and "\nerror: " + reason in err, (args, err)


def check_usage_errors():
    """Every command line a command cannot take exits with status 2 and the command's page, before any model file is opened."""
    # An unknown command is named and refused with status 2, with or without help after it.
    for args in (["frobnicate"], ["frobnicate", "--help"]):
        p = subprocess.run([common.exe_path()] + args, capture_output=True, timeout=10)
        assert p.returncode == 2 and not p.stdout and b"unknown command: frobnicate" in p.stderr, (args, p)
    # Every refusal below happens while the command line is read, before the model file is opened, so a path that does not exist is enough.
    model = "missing.gguf"
    for args, page in ((["--help", "chat"], "<command>"), (["serve"], "serve"), (["pull"], "pull"),
                       (["pull", "a/b:q8_0", "--parallel", "0"], "pull"), (["pull", "a/b:q8_0", "--parallel", "17"], "pull"),
                       (["pull", "a/b:q8_0", "--mirror", "x"], "pull"), (["pull", "a/b:q8_0", "--revision"], "pull"),
                       (["generate"], "generate"), (["generate", model], "generate"),
                       (["info"], "info"), (["tokenize", model], "tokenize"), (["detokenize", model, "1", "2"], "detokenize"),
                       (["dequantize", model, "a.json"], "dequantize"), (["quantize", "a.json", "a.bin", "a.gguf", "q2_k"], "quantize"),
                       (["logits", model], "logits"), (["perplexity", model, "--file"], "perplexity")):
        usage_error(args, page)
    # Flags and arguments a command would ignore or overwrite are refused rather than dropped, and so is a stream of experts with none on the CPU.
    for args, page in ((["chat", model, "hello"], "chat"), (["generate", model, "a", "b"], "generate"),
                       (["generate", model, "a", "--system", "x"], "generate"),
                       (["logits", model, "text", "--file"], "logits"), (["logits", model, "-f", "a.txt", "--file", "b.txt"], "logits"),
                       (["generate", model, "text", "-f", "a.txt"], "generate"), (["generate", model, "-f", "a.txt", "b"], "generate"),
                       (["generate", model, "--file"], "generate"),
                       (["perplexity", model, "text", "-f", "a.txt"], "perplexity"),
                       (["bench", "--threads", "2", "--r", "2"], "bench"), (["bench", "--cpu-moe"], "bench"),
                       (["bench", "--model", model, "--size", "64"], "bench"), (["bench", "--model", model, "--iters", "2"], "bench"),
                       (["bench", "--model", model, "--profile", "--device", "cpu"], "bench"),
                       (["bench", "--model", model, "--profile", "--device", "vulkan:0,cpu"], "bench"),
                       (["bench", "--model", model, "--depth", "4", "--seqs", "2", "--device", "cpu"], "bench"),
                       (["logits", model, "a", "--moe-stream-from", "4"], "logits"),
                       (["serve", model, "--moe-stream-from", "1", "--n-cpu-moe", "0"], "serve")):
        usage_error(args, page)
    # Each line is checked by its reason, so a usage error for another cause does not pass for it.
    # --per-token scores on --threads, a window of one token scores nothing, an empty value would read as the flag not given, a second value would overwrite the first, and --cpu-moe is --n-cpu-moe for every routed layer.
    for args, page, reason in ((["--version", "extra"], "<command>", "--version takes nothing after it"),
                               (["-V", "extra"], "<command>", "-V takes nothing after it"),
                               (["generate", model, "a", "-tw", "-1"], "generate", "-tw: '-1' is not a whole number"),
                               (["bench", "-n", "1", "--n", "2"], "bench", "-n and --n set the same thing"),
                               (["bench", "-tw", "1"], "bench", "-tw takes --model"),
                               (["bench", "-r", "1"], "bench", "-r takes --model"),
                               (["bench", "-m", model, "-sz", "32"], "bench", "-sz is for the synthetic bench"),
                               (["perplexity", model, "a", "--per-token", "-tb", "2"], "perplexity", "-tb sets the workers of batched passes"),
                               (["perplexity", model, "a", "--threads-batch", "0", "--per-token"], "perplexity", "--threads-batch sets the workers of batched passes"),
                               (["perplexity", model, "a", "-c", "1"], "perplexity", "-c: '1' is not a whole number of at least 2"),
                               (["perplexity", model, "a", "--ctx-size", "1"], "perplexity", "--ctx-size: '1' is not a whole number of at least 2"),
                               (["pull", "a/b:q8_0", "--file", ""], "pull", "--file needs a file name"),
                               (["pull", "a/b:q8_0", "--cache-dir", ""], "pull", "--cache-dir needs a path"),
                               (["generate", model, "a", "--stop", ""], "generate", "--stop needs a text"),
                               (["generate", model, "a", "--stop", "x" * 257], "generate", "--stop takes a text of at most 256 bytes"),
                               (["generate", model, "a"] + ["--stop", "x"] * 17, "generate", "--stop is given at most 16 times"),
                               (["logits", model, "a", "--then-ids", ""], "logits", "--then-ids needs a path"),
                               (["generate", model, "a", "--layer-shares", ""], "generate", "--layer-shares needs a share for each device"),
                               (["bench", "--model", "", "--size", "32", "--iters", "1", "--p", "1", "--n", "1"], "bench", "--model needs a path"),
                               (["generate", model, "a", "--temp", "0", "--temp", "1"], "generate", "--temp is given twice"),
                               (["generate", model, "a", "-n", "4", "--max-tokens", "8"], "generate", "-n and --max-tokens set the same thing"),
                               (["pull", "a/b:q8_0", "--revision", "a", "--revision", "b"], "pull", "--revision is given twice"),
                               (["generate", model, "a", "--cpu-moe", "--n-cpu-moe", "2"], "generate", "--cpu-moe and --n-cpu-moe set the same thing"),
                               (["serve", model, "--n-cpu-moe", "1", "--cpu-moe"], "serve", "--n-cpu-moe and --cpu-moe set the same thing"),
                               (["generate", model, "a", "--expert-cache", "1gb"], "generate", "--expert-cache caches the experts on the CPU; give --n-cpu-moe or --cpu-moe"),
                               (["generate", model, "a", "--device", "vulkan:0,vulkan:1,vulkan:2", "--tensor-width", "2"], "generate",
                                "--tensor-width 2 needs a device list of whole groups: 3 devices listed"),
                               (["logits", model, "a", "--device", ",".join("vulkan:%d" % d for d in range(17)), "--tensor-width", "17"], "logits",
                                "--tensor-width 17: at most 16 devices a group; list more devices to form stages"),
                               (["serve", model, "--device", "vulkan:0,vulkan:1,vulkan:2,vulkan:3", "--tensor-width", "2", "--layer-shares", "1,1,1,1"], "serve",
                                "--layer-shares gives one share a group: 2 groups, 4 shares"),
                               (["generate", model, "a", "--device", "vulkan:0,cpu", "--tensor-width", "2"], "generate", "--tensor-width 2: vulkan:0 and cpu cannot form a group")):
        usage_error(args, page, reason)
    for command in (["generate", model, "a"], ["chat", model], ["logits", model, "a"], ["perplexity", model, "a"],
                    ["bench", "--model", model], ["serve", model]):
        usage_error(command + ["--dtype", "bad"], command[0], "--dtype: expected auto, f16, bf16, f32 or int8")
        usage_error(command + ["--dtype"], command[0])
        usage_error(command + ["--dtype", "auto", "--dtype", "f32"], command[0], "--dtype is given twice")
    # --ignore-eos is a switch, so a value written after it is refused rather than read as true or false: generate reads it as a second prompt and chat as a message.
    # The reasons are checked, since a parser without the switch would refuse these lines as an unknown flag.
    for args, page, reason in ((["generate", model, "a", "--ignore-eos", "true"], "generate", "a second prompt, 'true'"),
                               (["generate", model, "a", "--ignore-eos", "0"], "generate", "a second prompt, '0'"),
                               (["chat", model, "--ignore-eos", "false"], "chat", "chat reads its messages from standard input, not 'false'")):
        usage_error(args, page, reason)
    # Numbers are decimal, whole where the flag counts, and within the flag's range; a flag at the end of the line has no value.
    numbers = [("-n", ["0", "-1", "x", ""]), ("--threads", ["-1", "-0", "x", "4x", "+4", "0x4", "1.5", "2147483648", ""]),
               ("-tb", ["-1"]), ("--ubatch", ["0", "-5"]), ("--topk", ["-1"]), ("--seed", ["-1", "0x10", "18446744073709551616"]),
               ("--temp", ["-0.5", "x", "nan", "inf", "1e39", "0x1p1", "1,5"]), ("--topp", ["1.5", "-0.1"]), ("--penalty", ["0.5"]),
               ("--n-cpu-moe", ["-2"]), ("--tensor-width", ["0", "-1", "x"]), ("--moe-stream-from", ["-1"]), ("--layer-shares", ["1,x", "-1", "1000000"]),
               ("--cache-type-k", ["q8_0", "F16", ""]), ("-ctv", ["bf16"]), ("--load-mode", ["x", "Auto", "mmap", ""]), ("--dtype", ["x", "F16", "half", ""]),
               ("--yarn", ["0.5", "-4", "x", "nan", "inf"]), ("--yarn-original-ctx", ["0", "-1", "1.5", "32q"])]
    for flag, values in numbers:
        for value in values:
            usage_error(["generate", model, "a", flag, value], "generate")
        usage_error(["generate", model, "a", flag], "generate")
    # Sizes and durations of serve, and counts of tokens with a k or m suffix, are refused by their reasons.
    size_bad = ["", "-1", "4x", "4 g", "1.5", "0.1g", "gb", "4gbb", "0x10", "18446744073709551616", "17179869184g"]
    for flag in ("--host-cache-bytes", "--disk-cache-bytes", "--disk-cache-floor"):
        for value in size_bad:
            too_large = value in ("18446744073709551616", "17179869184g")
            usage_error(["serve", model, flag, value], "serve", flag + ": '" + value + "' is too large" if too_large else flag + ": '" + value + "' is not a size" if value else "")
        usage_error(["serve", model, flag], "serve")
    for value in ("1w", "1H", "-1h", "1.5h", "213503982334602d"):
        usage_error(["serve", model, "--disk-cache-max-age", value], "serve")
    for args, page in ((["serve", model, "--ctx-size", "0k"], "serve"), (["serve", model, "-c", "1kb"], "serve"), (["serve", model, "--kv-tokens", "1g"], "serve"),
                       (["serve", model, "--kv-tokens", "0.1k"], "serve"), (["generate", model, "a", "-n", "1.5"], "generate"),
                       (["generate", model, "a", "--ubatch", "1KiB"], "generate"), (["logits", model, "a", "--last", "1b"], "logits"),
                       (["bench", "--depth", "1gb"], "bench"), (["bench", "--p", "2097152k"], "bench")):
        usage_error(args, page)
    # --kv-tokens is an execution flag of every model command, read by one rule, so generate and chat refuse a bad count by the flag's own reason.
    for args in (["generate", model, "a", "--kv-tokens", "0.1k"], ["chat", model, "--kv-tokens", "0.1k"]):
        usage_error(args, args[0], "--kv-tokens: '0.1k' is not a whole number")
    for args, page in ((["serve", model, "--port", "65536"], "serve"), (["serve", model, "--port", "-1"], "serve"),
                       (["serve", model, "--max-seqs", "0"], "serve"), (["serve", model, "--max-queue", "0"], "serve"),
                       (["serve", model, "--passes", "0"], "serve"),
                       (["serve", model, "--disk-cache-adopt", "always"], "serve"), (["serve", model, "--disk-cache-adopt", "Proved"], "serve"),
                       (["serve", model, "-c", "0"], "serve"), (["logits", model, "a", "--top", "0"], "logits"),
                       (["logits", model, "a", "--last", "0"], "logits"), (["perplexity", model, "a", "--chunks", "-1"], "perplexity"),
                       (["bench", "--size", "48"], "bench"), (["bench", "--p", "0"], "bench"), (["bench", "--depth", "-1"], "bench"),
                       (["bench", "--load-mode", "auto"], "bench")):
        usage_error(args, page)
    # generate, chat and serve take one bound, verifying a draft longer than a pass checks over several.
    for command in (["generate", model, "a"], ["chat", model], ["serve", model]):
        usage_error(command + ["--draft-max", "1024"], command[0], "--draft-max: '1024' is not a whole number from 1 to 1023")
    # --draft-max sizes a drafter's drafts, so a line that names no drafter, or only off, is refused rather than ignored.
    for command in (["generate", model, "a"], ["chat", model], ["serve", model, "--no-auth"], ["bench", "--model", model]):
        for drafter in ([], ["--drafter", "off"]):
            usage_error(command + drafter + ["--draft-max", "4"], command[0], "--draft-max is the most drafts a drafter makes; give --drafter")
    # A flag is honoured or refused: entries are adopted only under keep, so the proved policy without it is refused by name.
    usage_error(["serve", model, "--disk-cache-adopt", "proved"], "serve", "--disk-cache-adopt proved adopts")
    # --drafter is a list of sources tried in order, and every rule of the list is decided by its words, so each refusal comes while the line is read, on every command that takes the flag.
    rules = [("lookup,", "--drafter: an empty entry in 'lookup,'"), (",embedded", "--drafter: an empty entry in ',embedded'"),
             ("lookup,lookup", "--drafter: lookup is listed twice"), ("embedded,embedded", "--drafter: embedded is listed twice"),
             ("off,lookup", "--drafter: off stands alone"), ("lookup,off", "--drafter: off stands alone"), ("off,embedded", "--drafter: off stands alone"),
             ("embedded,x.gguf", "--drafter: embedded and x.gguf both run a model"), ("x.gguf,y.gguf", "--drafter: x.gguf and y.gguf both run a model"),
             ("lookup,x.gguf,embedded", "--drafter: x.gguf and embedded both run a model"),
             ("embedded,lookup", "--drafter: lookup comes before a drafter that runs a model; give lookup first, as lookup,embedded"),
             ("x.gguf,lookup", "--drafter: lookup comes before a drafter that runs a model; give lookup first, as lookup,x.gguf")]
    for value, reason in rules:
        for command in (["generate", model, "a"], ["chat", model], ["serve", model], ["bench", "--model", model]):
            usage_error(command + ["--drafter", value], command[0], reason)
    usage_error(["bench", "--model", model, "--drafter", "off,off"], "bench", "--drafter: off is listed twice")
    # The rope flags, each refusal by its reason on every model command: a factor of 1 scales nothing, and the trained length belongs to a factor.
    for command in (["generate", model, "a"], ["chat", model], ["logits", model, "a"], ["perplexity", model, "a"], ["bench", "--model", model], ["serve", model]):
        usage_error(command + ["--yarn", "1"], command[0], "--yarn: a factor above 1")
        usage_error(command + ["--yarn-original-ctx", "32k"], command[0], "--yarn-original-ctx is the length --yarn scales from; give --yarn")
    usage_error(["bench", "--yarn", "4"], "bench", "--yarn takes --model")
    # The image flags go together and with --chat, each refusal by its reason, on both commands that take them; --image lists its files.
    for command in (["generate", model, "a"], ["logits", model, "a"]):
        for args, reason in ((["--image", "a.png", "--chat"], "--image needs the vision encoder --mmproj names"),
                             (["--mmproj", "m.gguf", "--chat"], "--mmproj encodes the images --image gives"),
                             (["--image-max-tokens", "4k", "--chat"], "--image-max-tokens sizes the images --image gives"),
                             (["--mmproj", "m.gguf", "--image", "a.png"], "--image places its images in the one user message --chat sends"),
                             (["--mmproj", "m.gguf", "--image", "a.png,", "--chat"], "--image: an empty entry in 'a.png,'"),
                             (["--mmproj", "m.gguf", "--image", "a.png", "--image", "b.png", "--chat"], "--image is given twice"),
                             (["--mmproj", "m.gguf", "--image", "a.png", "--chat", "--image-max-tokens", "0"], "--image-max-tokens"),
                             (["--mmproj", "m.gguf", "--image", "a.png", "--chat", "--image-max-tokens", "4q"], "--image-max-tokens"),
                             (["--mmproj", "m.gguf", "--image", "a.png", "--chat", "--image-max-pixels", "1024"], "unknown flag: --image-max-pixels")):
            usage_error(command + args, command[0], reason)
        usage_error(command + ["--chat-template-file", "t.jinja"], command[0], "--chat-template-file renders the one user message --chat sends")


def help_page(command, directory):
    """`command`'s page, or the overview for None, as `--help` and `-h` print it: status 0, the page on stdout and nothing on stderr, in a directory with no model in it."""
    pages = []
    for spelling in ("--help", "-h"):
        p = subprocess.run([common.exe_path()] + ([command] if command else []) + [spelling], capture_output=True, cwd=directory, timeout=10)
        assert p.returncode == 0 and not p.stderr and p.stdout.startswith(b"llmx "), (command, spelling, p)
        pages.append(p.stdout.decode("utf-8"))
    assert pages[0] == pages[1], command
    return pages[0]


def flag_lines(page):
    """Read each option's aligned help row as its canonical, short and legacy spellings, and its shared placeholder."""
    lines = []
    columns = set()
    for line in page.splitlines():
        m = re.match(r"  (-\S.*?)  +(\S)", line)
        if m:
            spellings = m.group(1).split(", ")
            assert len(spellings) in (2, 3), line
            short, canonical, *legacy = spellings
            flag, _, value = canonical.partition(" ")
            assert re.fullmatch(r"-[A-Za-z]+", short) and flag.startswith("--"), line
            assert not legacy or re.fullmatch(r"--[\w-]+", legacy[0]), line
            columns.add(m.start(2))
            lines.append(([flag, short] + legacy, value or None))
    assert len(columns) <= 1, page
    return lines


def check_option_inventory(options):
    expected = {command: set() for command in options}

    def add(commands, flags):
        for command in commands.split():
            expected[command].update("--" + flag for flag in flags.split())

    add("generate chat serve logits perplexity route-profile bench",
        "device dtype yarn yarn-original-ctx layer-shares tensor-width threads ubatch kv-tokens cache-type-k cache-type-v "
        "n-cpu-moe cpu-moe moe-stream-from expert-cache expert-profile route-head expert-host lookup-storage load-mode kernels numerics")
    add("generate chat perplexity route-profile", "threads-batch")
    add("generate chat", "max-tokens stop ignore-eos temp top-k top-p penalty presence-penalty frequency-penalty min-p seed")
    add("chat", "system")
    add("generate logits", "chat image")
    add("generate logits serve", "mmproj image-max-tokens")
    add("generate chat logits serve", "chat-template-file")
    add("generate logits perplexity route-profile pull bench", "file")
    add("generate chat logits perplexity route-profile bench", "verbose")
    add("generate chat serve bench", "drafter draft-max")
    add("perplexity route-profile serve", "ctx-size")
    add("perplexity logits", "per-token")
    add("perplexity", "chunks")
    add("logits", "top then-ids last")
    add("route-profile", "out")
    add("pull", "revision cache-dir parallel")
    add("serve", "host port api-key-file no-auth timing max-seqs max-queue passes host-cache-bytes disk-cache-bytes disk-cache-dir "
        "disk-cache-floor disk-cache-keep disk-cache-max-age disk-cache-adopt context-overflow state-checkpoints")
    add("bench", "prompt-tokens decode-tokens size iters model repeats seqs depth phases profile")
    names = {"--tensor-width": ["-tw"], "--n-cpu-moe": ["-ncm"], "--max-tokens": ["-n"], "--ctx-size": ["-c"],
             "--threads-batch": ["-tb"], "--cache-type-k": ["-ctk"], "--cache-type-v": ["-ctv"], "--file": ["-f"],
             "--top-k": ["-tk", "--topk"], "--top-p": ["-tp", "--topp"], "--prompt-tokens": ["-p", "--p"],
             "--decode-tokens": ["-n", "--n"], "--repeats": ["-r", "--r"], "--presence-penalty": ["-pres"]}
    for command, groups in options.items():
        actual = {flags[0] for flags, _ in groups}
        assert actual == expected[command], (command, expected[command] - actual, actual - expected[command])
        for flags, _ in groups:
            flag, *aliases = flags
            assert aliases == names.setdefault(flag, aliases), (command, flag, aliases)


def check_bench_phases(one, batched):
    """bench --phases runs the phases it names and no other: the rate lines, the launched runs of each timed repetition and the line naming the phases; without a drafter the names of its phases are refused."""
    rate = re.compile(r"^bench: (?:x2 )?(pp|tg-forced|tg)(?:-synthetic|-batched)?\d+(?: @ d\d+)?\s+\S+ \+- \S+ tok/s", re.M)
    for args in (one, batched):
        for phases in ("pp", "tg", "tg-forced", "tg-forced,pp", "pp,tg,tg-forced"):
            run = subprocess.run([common.exe_path()] + args + ["--phases", phases, "--verbose"], capture_output=True, text=True, timeout=30)
            named = [p for p in ("pp", "tg", "tg-forced") if p in phases.split(",")]
            assert run.returncode == 0 and rate.findall(run.stdout) == named, (args, phases, run)
            assert "bench: phases %s\n" % phases in run.stdout and run.stdout.count("runs launched/built") == len(named), (args, phases, run)
            assert "skipped" not in run.stdout and (run.stdout + run.stderr).count("matrix-paths:") == 1, (args, phases, run)
    for value, what in (("", "not ''"), ("pp,", "not ''"), ("prompt", "not 'prompt'"), ("tg,tg", "tg is listed twice"), ("rollback", "give --drafter"), ("pp,draft-phase", "give --drafter")):
        run = subprocess.run([common.exe_path()] + one + ["--phases", value], capture_output=True, text=True, timeout=30)
        assert run.returncode != 0 and what in run.stderr and "bench: " not in run.stdout, (value, run)


def check_bench_record(directory):
    """The one record of bench --phases pp,tg-forced names what the prompt and the fixed decode each ran: on a tiny MoE model the CPU takes a row for a decoded token's routed step that no prompt takes."""
    model = f32.write_model(os.path.join(directory, "phases-moe.gguf"), moe.tensors(), config=moe.CONFIG, arch="qwen3moe")

    def rows(phases):
        run = subprocess.run([common.exe_path(), "bench", "--model", model, "--threads", "1", "--p", "4", "--n", "2", "--r", "1", "--phases", phases, "--verbose"], capture_output=True, text=True, timeout=30)
        assert run.returncode == 0, (phases, run)
        return {(kind, name) for device in common.matrix_paths(run.stderr)["kernels"] for kind in ("took", "launches") for name in device[kind]}

    prompt, decode, both = rows("pp"), rows("tg-forced"), rows("pp,tg-forced")
    assert decode - prompt, ("the fixed decode takes no row of its own, so the record is not tested", prompt, decode)
    assert both >= prompt | decode, ("bench --phases pp,tg-forced records the paths without", sorted((prompt | decode) - both))


# What each placeholder stands for in a line that takes the flag, a value every command listing that flag accepts.
PLACEHOLDERS = {"N": "1", "LIST": "tg-forced", "F": "1", "X": "0.5", "D": "cpu", "T": "f16", "TIME": "24h", "SIZE": "4gb", "M": "auto", "HOW": "refuse", "WHICH": "exact", "A,B": "1", "TEXT": "x", "PATH": "missing.txt", "NAME": "x", "REF": "main", "H": "127.0.0.1", "S": "auto", "K": "default"}

# The last line a taken line prints: a missing input file's error, which a command may prefix with its name, or pull's on its empty quant.
UNREACHED = re.compile(r"error: ([\w-]+: )?cannot open (file: )?missing\.|error: pull: quant is required$")
# The flags each of which adds a value rather than setting one, so a second value is taken.
REPEATED = ("--stop",)


def check_help():
    """Every page needs no model, every flag a command's page lists is accepted by that command, and a flag its page does not list is refused.
    A second value is refused in one spelling and in each pair of spellings, except for repeatable options. A repeated switch is accepted in the same spelling.
    A flag is tried on a line that the command reads in full and then fails on as it opens an input file that does not exist, the model or a file a flag names, so no file or network is reached; pull fails on an empty quant the same way.
    The devices are made before the model is opened, so the one line naming a Vulkan device, --profile's, ends at that device's refusal on a build or a machine without it."""
    model = "missing.gguf"
    bases = {"chat": ["chat", model], "generate": ["generate", model, "a"], "serve": ["serve", model, "--no-auth"],
             "logits": ["logits", model, "a"], "perplexity": ["perplexity", model, "a"], "bench": ["bench", "--model", model],
             "pull": ["pull", "owner/repo:"], "info": ["info", model], "tokenize": ["tokenize", model, "a"],
             "detokenize": ["detokenize", model, "1"], "dequantize": ["dequantize", model, "out.json", "out.bin"],
             "quantize": ["quantize", "missing.json", "missing.bin", "out.gguf"], "route-profile": ["route-profile", model, "a"]}
    # bench's --size and --iters are the synthetic bench's, which runs in full on a short line giving the other of the two once; --profile times one Vulkan device, and --moe-stream-from and --expert-cache take the experts on the CPU.
    synthetic = ["bench", "--p", "1", "--n", "1"]
    # The image flags are taken together and with --chat, but serve's, which take an encoder alone and size its images with it; --draft-max is taken with a drafter.
    serve_company = {"--mmproj": [], "--image-max-tokens": ["--mmproj", "missing.gguf"]}
    company = {"--profile": ["--device", "vulkan:0"], "--moe-stream-from": ["--cpu-moe"], "--expert-cache": ["--cpu-moe"], "--expert-host": ["--cpu-moe", "--expert-cache", "1gb"], "--image": ["--chat", "--mmproj", "missing.gguf"],
               "--mmproj": ["--chat", "--image", "missing.png"], "--image-max-tokens": ["--chat", "--mmproj", "missing.gguf", "--image", "missing.png"],
               "--yarn-original-ctx": ["--yarn", "4"], "--draft-max": ["--drafter", "embedded"]}
    # The disk cache's other flags set the tier --disk-cache-bytes sizes, which they are refused without.
    serve_company.update({flag: ["--disk-cache-bytes", "4gb"] for flag in ("--disk-cache-dir", "--disk-cache-floor", "--disk-cache-keep", "--disk-cache-max-age", "--disk-cache-adopt")})
    serve_company["--draft-max"] = ["--drafter", "lookup"]
    # Values a placeholder's would not give: --size is a multiple of 32, a perplexity window holds two tokens at least, --drafter names a drafter and --yarn scales by more than 1.
    values = {"--size": "32", "--ctx-size": "2", "--drafter": "off", "--yarn": "4"}

    def given(spelling, value, flag):
        return [spelling] + ([values.get(flag, PLACEHOLDERS[value])] if value else [])

    def line(command, spelling, value, flag):
        args = given(spelling, value, flag)
        # serve needs --api-key-file or --no-auth to start, so its base carries --no-auth, which the two flags themselves are tried without.
        if command == "serve" and flag in ("--api-key-file", "--no-auth"):
            return bases[command][:2] + args
        if command == "bench" and flag in ("--size", "--iters"):
            other = "--iters" if flag == "--size" else "--size"
            return synthetic + given(other, "N", other) + args
        # bench's base line names the model with --model, so the flag's own line is the command and the flag alone.
        if command == "bench" and flag == "--model":
            return ["bench"] + args
        # A text file stands in place of the text, right after the model.
        if command in ("generate", "logits", "perplexity", "route-profile") and flag == "--file":
            return bases[command][:2] + args
        # generate and logits render a template only with --chat.
        if command in ("generate", "logits") and flag == "--chat-template-file":
            return bases[command] + args + ["--chat"]
        return bases[command] + args + (serve_company if command == "serve" and flag in serve_company else company).get(flag, [])

    def accepted(args, directory):
        """The line is read in full: the synthetic bench runs, and any other line ends with status 1 and no page on a missing input file's error, pull's on its empty quant, or --profile's on its device's refusal."""
        p = subprocess.run([common.exe_path()] + args, capture_output=True, cwd=directory, timeout=120)
        err = p.stderr.decode("utf-8", "replace")
        last = (err.splitlines() or [""])[-1]
        ended = UNREACHED.match(last) or ("vulkan:0" in args and last.startswith(NO_VULKAN))
        ran = p.returncode == 0 if args[:len(synthetic)] == synthetic else p.returncode == 1 and bool(ended)
        assert ran and "Usage: llmx" not in err, (args, p.returncode, err)

    with tempfile.TemporaryDirectory(prefix="llmx_help_") as directory:
        overview = help_page(None, directory)
        rows = list(re.finditer(r"^  ([a-z-]+)(?: [^\n]*?)?  +(\S)", overview, re.M))
        commands = [row.group(1) for row in rows]
        assert sorted(commands) == sorted(bases), commands
        assert len({row.start(2) - row.start() for row in rows}) == 1, overview
        pages = {c: help_page(c, directory) for c in commands}
        assert all("Usage: llmx " + c in pages[c] for c in commands), commands
        version = [subprocess.run([common.exe_path(), spelling], capture_output=True, cwd=directory, timeout=10) for spelling in ("--version", "-V")]
        assert all(p.returncode == 0 and not p.stderr and p.stdout.startswith(b"llmx ") for p in version), version
        assert version[0].stdout == version[1].stdout, version
        options = {c: flag_lines(pages[c]) for c in commands}
        check_option_inventory(options)
        for command in ("generate", "chat"):
            usage_error([*bases[command], "-pp", "0.5"], command)
        listed = {c: {spelling: value for flags, value in options[c] for spelling in flags} for c in commands}
        assert all(len(listed[c]) == sum(len(flags) for flags, _ in options[c]) for c in commands), options
        every = {"--frobnicate": None}
        for flags in listed.values():
            every.update(flags)
        take = [bases[c] for c in commands] + [line(c, spelling, value, flags[0]) for c in commands for flags, value in options[c] for spelling in flags]
        refuse = [bases[c] + [f] + ([PLACEHOLDERS[v]] if v else []) for c in commands for f, v in every.items() if f not in listed[c]]
        again = [(flags[0], left, right, value, line(c, left, value, flags[0]) + given(right, value, flags[0]))
                 for c in commands for flags, value in options[c] for left in flags for right in flags]
        switches = [args for _, left, right, value, args in again if not value and left == right]
        added = [args for flag, _, _, _, args in again if flag in REPEATED]
        twice = [args for flag, left, right, value, args in again if flag not in REPEATED and (value or left != right)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            jobs = [pool.submit(accepted, args, directory) for args in take + switches + added]
            jobs += [pool.submit(usage_error, args, args[0]) for args in refuse + twice]
            for job in jobs:
                job.result()
    return len(take) + len(switches) + len(added), len(switches), len(refuse), len(twice)


def check_alias_values(directory, model):
    """The logits command reads a flag-shaped prompt and a file named like a flag as literal text and path respectively."""
    with open(os.path.join(directory, "-tw"), "wb") as f:
        f.write(b"-t")
    args = [common.exe_path(), "logits", model]
    long_flags = ["--threads", "1", "--tensor-width", "1", "--top", "2"]
    short_flags = ["-t", "1", "-tw", "1", "-top", "2"]
    runs = [subprocess.run(args + text + flags, capture_output=True, cwd=directory, timeout=30)
            for text, flags in ((["-t"], long_flags), (["-f", "-tw"], short_flags), (["--threads"], long_flags))]
    assert all(p.returncode == 0 for p in runs), runs
    assert runs[0].stdout == runs[1].stdout and runs[0].stdout.splitlines()[0] == b"tokens: 2", runs
    assert runs[2].stdout.splitlines()[0] == b"tokens: 9", runs


def check_dtype(model):
    """Every model command accepts each dtype and writes exactly one request record, even when the policy falls back."""
    commands = (["generate", model, "a", "-n", "1"], ["chat", model], ["logits", model, "a"],
                ["perplexity", model, "abcd"], ["bench", "--model", model, "--p", "2", "--n", "1", "--r", "1"])
    for requested, effective, how in (("f16", "f16", "native"), ("f32", "f32", "native"),
                                     ("bf16", "bf16", "emulated"), ("auto", "f16", "native"), ("int8", "f16", "fallback to f16")):
        for command in commands:
            p = common.run_process(command + ["--device", "cpu", "--threads", "1", "--dtype", requested], input="", text=True, timeout=120)
            records = [line for line in p.stderr.splitlines() if line.startswith("dtype:")]
            expected = "dtype: %s -> %s (model declares bf16); cpu %s: %s" % (requested, effective, how, common.CPU_DTYPE_PATHS[effective])
            if how != "native":
                expected += " (warning: emulated or wider fallback)"
            assert p.returncode == 0 and records == [expected], (command, requested, p.returncode, p.stderr)
            if command[0] == "bench":
                common.hf_execution(p.stderr)


def check_generate_budget(directory):
    """generate budgets its prompt and -n tokens in whole blocks rather than the model's context: on a context of eight CPU blocks of 128, one block for a reply of 1 and two for 200."""
    model = f32.write_model(os.path.join(directory, "context-1024.gguf"), f32.tensors(False), config=dict(f32.CONFIG, context_length=1024))
    allocated = []
    for n in ("1", "200"):
        # The reply of random weights is bytes that need not be UTF-8, so the output is read as bytes.
        p = common.run_process(["generate", model, "a", "-n", n, "--ignore-eos", "--verbose", "--device", "cpu", "--threads", "1"])
        found = re.search(rb"^kv: allocated (\d+) bytes", p.stdout, re.M)
        assert p.returncode == 0 and found, (p.returncode, p.stdout, p.stderr)
        allocated.append(int(found.group(1)))
    assert allocated[0] > 0 and allocated[1] == 2 * allocated[0], ("generate's KV budget is not its prompt and reply in whole blocks", allocated)
    return allocated


def check_cut_context(directory):
    """A chat without --kv-tokens says how much of the model's context it holds where the host's memory holds only a part, one with a budget the memory does not hold says how much of that it holds, and nothing is said where all of it fits.
    The long context passes any host's memory at 16 KiB a token; its cache is only reserved, since a chat without a line of input writes none of it, and Windows, which commits what it reserves, leaves that case out."""
    config = dict(f32.CONFIG, block_count=1, embedding_length=8, feed_forward_length=8, **{"attention.head_count": 512, "attention.head_count_kv": 512, "attention.key_length": 8, "attention.value_length": 8})
    weights = f32.tensors(False, config=config)
    long = 1 << 30
    cases = [(512, [], False), (512, ["--kv-tokens", "128"], False), (long, ["--kv-tokens", "128"], False)]
    if os.name != "nt":
        cases += [(long, [], "model's %d tokens" % long), (long, ["--kv-tokens", str(long // 2)], "%d tokens --kv-tokens asks for" % (long // 2))]
    for context, flags, cut in cases:
        model = f32.write_model(os.path.join(directory, "context-%d.gguf" % context), weights, config=dict(config, context_length=context),
                                chat_template="{% for m in messages %}{{ m['content'] }}{% endfor %}")
        p = common.run_process(["chat", model, "--device", "cpu", "--threads", "1", "--cache-type-k", "f16", "--cache-type-v", "f16"] + flags, input="", text=True, timeout=120)
        lines = [line for line in p.stderr.splitlines() if line.startswith("KV cache: ")]
        assert p.returncode == 0 and len(lines) == int(bool(cut)), (context, flags, p.returncode, p.stderr)
        if cut:
            found = re.fullmatch(r"KV cache: (\d+) of the %s, as many as fit on the devices beside what else the load keeps there( \(--kv-tokens\))?" % re.escape(cut), lines[0])
            assert found and 0 < int(found.group(1)) < (int(flags[1]) if flags else context), lines
    return len(cases)


def check_console(model):
    if os.name == "nt":
        print("cli console: POSIX pseudo-terminal unavailable [skip]")
        return
    import fcntl
    import pty
    import select
    import struct
    import termios
    import urllib.request

    def terminal(args, width, status=False, ready=False, conversation=False):
        read, write = pty.openpty()
        try:
            fcntl.ioctl(write, termios.TIOCSWINSZ, struct.pack("4H", 24, width, 0, 0))
            with subprocess.Popen([common.exe_path()] + args, stdin=write if conversation else subprocess.DEVNULL,
                                  stdout=subprocess.PIPE if status and not conversation else write,
                                  stderr=write if status else subprocess.PIPE) as p:
                data = bytearray()
                deadline = time.monotonic() + 30
                try:
                    while True:
                        # macOS drops what is unread 0.6 s after the last close of the write end, so it stays open here until the child has ended and the terminal is empty.
                        ended = p.poll() is not None
                        if not select.select([read], [], [], 0 if ended else 0.05)[0]:
                            assert time.monotonic() < deadline, (args, data)
                            if ended and write is not None:
                                os.close(write)
                                write = None
                            continue
                        try:
                            chunk = os.read(read, 4096)
                        except OSError as err:
                            if err.errno != errno.EIO:
                                raise
                            break
                        if not chunk:
                            break
                        data.extend(chunk)
                        if conversation and b"You> " in data:
                            os.write(read, b"abc\n\x04")
                            conversation = False
                        if ready and b"Ready for requests" in data:
                            ready = re.search(rb"Listening +(http://127\.0\.0\.1:[0-9]+)", data).group(1).decode()
                            with urllib.request.urlopen(ready + "/v1/health", timeout=5) as response:
                                assert response.status == 200 and b'"status":"ok"' in response.read()
                            request = urllib.request.Request(ready + "/v1/generate", data=b'{"prompt":"abc","max_tokens":2,"temperature":0}',
                                                             headers={"Content-Type": "application/json"})
                            with urllib.request.urlopen(request, timeout=5) as response:
                                assert response.status == 200
                                response.read()
                            p.terminate()
                            ready = False
                    piped, err = p.communicate(timeout=10)
                    assert p.returncode == 0, (args, data, piped, err)
                    return bytes(data).replace(b"\r\n", b"\n"), piped or err or b""
                finally:
                    if p.poll() is None:
                        p.kill()
        finally:
            if write is not None:
                os.close(write)
            os.close(read)

    args = ["generate", model, "abc", "--temp", "0", "-n", "2", "--threads", "1"]
    piped = subprocess.run([common.exe_path()] + args, capture_output=True, timeout=30)
    assert piped.returncode == 0, piped.stderr
    text = common.generate_text(piped.stdout)
    wide, err = terminal(args, 80)
    assert wide.startswith(text + b"\n\nTiming\n") and b"Rate (tok/s)" in wide and b"Generation" in wide, wide
    assert b"llmx generate" not in err and b"dtype:" in err, err
    narrow, _ = terminal(args, 30)
    assert narrow.startswith(text + b"\n\nTiming\n  Prompt\n") and b"\n  Generation\n" in narrow, narrow
    load, redirected = terminal(args, 80, status=True)
    assert all(fragment in load for fragment in (b"llmx generate", b"model metadata", b"100%", b"Preparing model", b"streaming reply")), load
    assert load.index(b"model metadata") < load.index(b"100%") < load.index(b"Preparing model"), load
    # Each live update starts with CR. Only the completed transfer stays on screen.
    live = next(line for line in load.split(b"\n") if b"model metadata" in line)
    assert b"100%" in live and b"Preparing model" in live and re.search(rb"Weights ready +\d+ B in \d+\.\d+ s", live), load
    assert b"Prompt rate" in load and load.index(b"Prompt rate") < load.index(b"streaming reply"), load
    assert common.generate_text(redirected) == text, redirected

    verbose_args = args + ["--verbose", "--device", "cpu", "--dtype", "f16"]
    verbose, _ = terminal(verbose_args, 40, status=True)
    kernels = re.search(rb"^  Kernels[^\n]*\n(?:    [^\n]*\n)*", verbose, re.M)
    expected = b"cpu: " + common.CPU_DTYPE_PATHS["f16"].encode()
    assert kernels and b" ".join(kernels[0].split())[len(b"Kernels "):] == expected, verbose
    plain = subprocess.run([common.exe_path()] + verbose_args, capture_output=True, check=True, timeout=30)
    assert b"Reading model metadata...\n\rLoading tensor data: " in plain.stderr, plain.stderr
    assert b"%\nPreparing model...\ndtype: f16 -> f16" in plain.stderr and b"Kernels" not in plain.stderr, plain.stderr

    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8") as template:
        # Keep the rendered message within the tiny fixture's 16-token context.
        template.write("{{ messages[-1]['content'] }}")
        template.flush()
        args = ["chat", model, "--chat-template-file", template.name, "--temp", "0", "-n", "2", "--threads", "1"]
        exchange, _ = terminal(args, 80, status=True, conversation=True)
    assert exchange.index(b"You>") < exchange.index(b"Processing") < exchange.index(b"Assistant>"), exchange
    assert b"new prompt tokens" in exchange and b"streaming reply" not in exchange, exchange

    info, _ = terminal(["info", model], 80)
    full = subprocess.run([common.exe_path(), "info", model], capture_output=True, check=True, timeout=30).stdout
    assert re.search(rb"tokenizer.ggml.tokens = \[\d+ items\]", info), info
    assert b'tokenizer.ggml.tokens = ["' in full, full[:256]

    args = ["bench", "--model", model, "--threads", "1", "--p", "4", "--n", "2", "--r", "2"]
    wide, _ = terminal(args, 80)
    assert all(fragment in wide for fragment in (b"Throughput", b"Mean (tok/s)", b"Prompt (fixed IDs)", b"Decode (fixed IDs)")), wide
    assert b"kernel throughput" in wide, wide
    assert b"bench:" not in wide and max(map(len, wide.splitlines())) < 80, wide
    piped = subprocess.run([common.exe_path()] + args, capture_output=True, timeout=30)
    assert piped.returncode == 0 and b"bench: pp-synthetic4" in piped.stdout and b"bench: tg-forced2" in piped.stdout, piped

    batched = args + ["--seqs", "2"]
    load, records = terminal(batched, 96, status=True)
    assert all(field in load for field in (b"Device", b"CPU workers", b"Load mode")), load
    assert b"request: " not in load and b"bench: x2 tg2" in records, (load, records)
    verbose, _ = terminal(batched + ["--verbose"], 96, status=True)
    assert b"request: " in verbose, verbose
    wide, log = terminal(batched, 96)
    assert b"request: " in log, log
    assert b"Batched generation" in wide and b"Batched decode (fixed IDs)" in wide and b"Tokens per sequence" in wide, wide
    piped = subprocess.run([common.exe_path()] + batched, capture_output=True, timeout=30, check=True)
    assert b"bench: x2 tg2" in piped.stdout and b"bench: x2 tg-forced-batched2" in piped.stdout, piped
    assert b"bench: phases" not in piped.stdout, piped
    check_bench_phases(args, batched)

    args = ["logits", model, "abc", "--top", "3", "--threads", "1"]
    load, values = terminal(args, 80, status=True)
    piped = subprocess.run([common.exe_path()] + args, capture_output=True, timeout=30, check=True)
    assert b"llmx logits" in load and b"Precision" in load and b"matrix-paths:" not in load, load
    assert values == piped.stdout and b"matrix-paths:" in piped.stderr, piped

    def serve_console(pool):
        args = ["serve", model, "--device", "cpu", "--threads", "1", "--host", "127.0.0.1", "--port", "0", "--no-auth"] + pool
        startup, stdout = terminal(args, 80, status=True, ready=True)
        return startup, stdout

    startup, stdout = serve_console([])
    assert not stdout and b"No authentication" in startup, startup
    assert startup.index(b"Listening") < startup.index(b"Loading") < startup.index(b"Pass limit") < startup.index(b"Sampling"), startup
    assert startup.count(b"Ready for requests") == 1, startup
    assert startup.split(b"\nRequest #", 1)[0].strip().endswith(b"\nReady for requests"), startup
    assert b"tokens per request" in startup and b"f16/f16" in startup, startup
    assert re.search(rb"^  KV sizing +Model context default$", startup, re.M), startup
    explicit, _ = serve_console(common.pool_args(model))
    assert re.search(rb"^  KV sizing +Requested with --kv-tokens$", explicit, re.M), explicit
    assert re.search(rb"Request #\d+ \(\w+\)\n  \d+ prompt, \d+ reused, \d+ generated\n  \d+ ms queued, ", startup), startup
    assert b"ms preparing" in startup and b" step" in startup and b"ms per pass" in startup, startup
    assert b"drafted" not in startup and b"restored" not in startup, startup
    assert b"request:" not in startup, startup
    print("cli console: wide and narrow terminals, redirected records and server readiness [ok]")


def check_kernel_record(model):
    """generate's matrix-paths line carries each device's kernel plan record (docs/CLI.md, Precision): the devices, the CPU's included, name live rows by default and no row under --kernels generic.
    Returns the live rows the default run named."""
    layer_split = whole_layers()
    live = 0
    for generic in (False, True):
        args = ["generate", model, "a", "-n", "2", "--temp", "0", "--verbose"] + layer_split + (["--kernels", "generic"] if generic else [])
        p = common.run_process(args)
        stderr = p.stderr.decode("utf-8", "replace")
        assert p.returncode == 0, (args, p.returncode, stderr)
        record = common.matrix_paths(stderr)
        kernels = record.get("kernels")
        assert isinstance(kernels, list) and len(kernels) == len(record["devices"]), ("the matrix-paths line has no kernel record a device", args, record)
        for device in kernels:
            assert isinstance(device, dict) and set(device) == {"live", "took", "launches", "fallbacks", "pulls", "lands", "unplanned"} and not device["pulls"] and not device["lands"], ("malformed kernel record", args, device)
            if generic:
                assert not device["live"] and not device["took"] and not device["launches"], ("a kernel record names a row under --kernels generic", args, device)
        named = sum(len(device["live"]) for device in kernels)
        assert generic or named > 0, ("no device's kernel record names a live row by default", args, kernels)
        if not generic:
            live = named
    return live


def check_cache_record(model):
    """The matrix-paths line names the types K and V are kept in, each side by itself, whether a flag or the default chose them (docs/CLI.md, Precision)."""
    kept = os.environ.get("LLMX_CACHE_TYPE") or "f16"
    for flags, k, v in (([], kept, kept), (["--cache-type-k", "f32", "--cache-type-v", "f16"], "f32", "f16"), (["--cache-type-k", "f16", "--cache-type-v", "f32"], "f16", "f32")):
        args = ["logits", model, "a", "--top", "1"] + whole_layers() + flags
        p = common.run_process(args, text=True)
        assert p.returncode == 0, (args, p.returncode, p.stderr)
        record = common.matrix_paths(p.stderr)
        assert record.get("cache") == {"k": k, "v": v}, ("the matrix-paths line does not name the cache types the run kept", args, record.get("cache"), k, v)


def check_lost_output(model):
    """A command whose output cannot be written ends with status 1 and one error line, except behind a reader that left, which SIGPIPE answers with no line where it stands and status 1 alone on Windows.
    Returns the number of command lines and of ways to lose their output."""
    cpu = ["--device", "cpu", "--tensor-width", "1", "--threads", "1"]
    commands = [["--version"], ["info", model], ["logits", model, "abc", "--top", "3"] + cpu, ["perplexity", model, "abcabc"] + cpu,
                ["generate", model, "abc", "--temp", "0", "-n", "2"] + cpu]
    with open(model, "rb") as f:
        ways = {"a file opened for reading": dict(stdout=f)}
        if os.name != "nt":
            ways["a closed descriptor"] = dict(preexec_fn=lambda: os.close(1))
        if os.path.exists("/dev/full"):
            full = open("/dev/full", "wb")
            ways["a full disk"] = dict(stdout=full)
        for args in commands:
            for way, how in ways.items():
                p = subprocess.run([common.exe_path()] + args, stdin=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=60, **how)
                lines = [line for line in p.stderr.decode("utf-8", "replace").splitlines() if "error" in line]
                assert p.returncode == 1 and len(lines) == 1 and lines[0].startswith("error: cannot write the output"), (args, way, p.returncode, p.stderr)
                assert way != "a full disk" or args[0] != "info" or lines[0].endswith(": " + os.strerror(errno.ENOSPC)), (args, way, p.stderr)
        if "a full disk" in ways:
            full.close()
    for args in commands:
        for signalled in (True, False) if os.name != "nt" else (False,):
            read, write = os.pipe()
            os.close(read)
            try:
                p = subprocess.run([common.exe_path()] + args, stdin=subprocess.DEVNULL, stdout=write, stderr=subprocess.PIPE, timeout=60, restore_signals=signalled)
            finally:
                os.close(write)
            told = b"error" in p.stderr
            assert p.returncode == (-signal.SIGPIPE if signalled else 1) and told == (os.name != "nt" and not signalled), (args, "a reader that left", signalled, p.returncode, p.stderr)
    if os.path.exists("/proc/self/fd"):
        # The number of a closed standard output goes to no file the run opens, or its text would land there.
        with subprocess.Popen([common.exe_path(), "chat", model] + cpu, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL, preexec_fn=lambda: os.close(1)) as p:
            taken, deadline = None, time.monotonic() + 30
            while taken != "/dev/null" and time.monotonic() < deadline and p.poll() is None:
                try:
                    taken = os.readlink("/proc/%d/fd/1" % p.pid)
                except FileNotFoundError:
                    time.sleep(0.01)
            p.kill()
        assert taken == "/dev/null", ("a closed standard output's number was left to", taken)
    return len(commands), len(ways) + 1


def check_run_cases_crash():
    """A command that crashes the shared process gets its own signal and output so far, and every command after it still runs; a crash after the last command fails the call.
    A stand-in for llmx-cli-cases crashes on the word crash, and as it ends after the word late."""
    if os.name == "nt":
        return
    with tempfile.TemporaryDirectory(prefix="llmx_crash_") as d:
        tool = os.path.join(d, "llmx-cli-cases")
        with open(tool, "w", encoding="utf-8") as f:
            f.write("#!%s\n" % sys.executable + """import os, signal, sys
at = lambda k, end: open("%s/%d.%s" % (sys.argv[1], k, end), "w")
for k, line in enumerate(iter(sys.stdin.buffer.readline, b"")):
    words = [bytes(iter(lambda: sys.stdin.buffer.read(1)[0], 0)).decode() for _ in range(int(line))]
    with at(k, "out") as out:
        out.write("ran " + words[0])
    if words[0] == "crash":
        os.kill(os.getpid(), signal.SIGKILL)
    with at(k, "err") as err:
        err.write("said " + words[0])
    with at(k, "rc") as rc:
        rc.write("3")
if words[0] == "late":
    os.kill(os.getpid(), signal.SIGKILL)
""")
        os.chmod(tool, 0o755)
        real, common.exe_path = common.exe_path, lambda: os.path.join(d, "llmx")
        try:
            got = [(p.returncode, p.stdout) for p in common.run_cases([[w] for w in ("a", "crash", "b", "crash", "crash", "c")])]
            try:
                late = "passed: %s" % common.run_cases([["a"], ["late"]])
            except AssertionError as e:
                late = str(e)
        finally:
            common.exe_path = real
    want = [(3, "ran a"), (-9, "ran crash"), (3, "ran b"), (-9, "ran crash"), (-9, "ran crash"), (3, "ran c")]
    assert got == want, "commands beside crashing ones gave %s, not %s" % (got, want)
    assert "ended with -9 after its last command, late: said late" in late, "a crash as the shared process ends " + late
    print("cli: a command that crashes the shared process hides none after it, and a crash as that process ends is seen  [ok]")


def untimed(stderr):
    """What two starts of one command say alike: the text with its digits blanked and without the times and the choice of a Vulkan `queue:` line, which each start measures, and the devices those lines name."""
    cell = r"family \d+ (?:full|matched) one [\d.]+ mixed (?:[\d.]+|untimed); "
    text = re.sub(r"(?m)^(queue: \S+) (?:%s)+chose family \d+ (?:full|matched), probe [\d.]+ ms$" % cell, r"\1 measured", stderr)
    return re.sub(r"[0-9.]+", "#", text), re.findall(r"(?m)^queue: (\S+)", stderr)


def check_untimed():
    """`untimed` takes two starts' `queue:` lines as equal whatever each measured and chose, and still tells a missing line, another device and another text apart."""
    cells = "family 1 full one 1.000 mixed 1.000; family 1 matched one 0.955 mixed 1.029; family 0 full one 1.213 mixed %s; family 0 matched one 0.891 mixed 0.827; "
    line = "queue: vulkan:0 " + cells
    first, rest = "backend: vulkan\n", "\npp: 2 tok, 4 ms, 512.10 tok/s\n"
    full = first + line % "untimed" + "chose family 1 full, probe 46.4 ms" + rest
    matched = first + line % "1.204" + "chose family 0 matched, probe 35.5 ms" + rest
    assert untimed(full) == untimed(matched), "two starts that chose differently differ: %r, %r" % (untimed(full), untimed(matched))
    failed = first + "queue: vulkan:0 probe failed (vkQueueSubmit), today's pair kept; chose family 1 full, probe 46.4 ms" + rest
    for other in (first + rest[1:], full.replace("vulkan:0", "vulkan:1"), full.replace("backend: vulkan", "backend: cpu"), full.replace("chose family 1 full, ", ""), failed):
        assert untimed(full) != untimed(other), "a different text passes as the same: %r" % other
    print("cli: two starts' queue lines compare without what each measured  [ok]")


def check_run_cases(model, require):
    """common.run_cases gives each command the status and output a process of its own gives it, after a refused command and after --verbose too."""
    if not common.cases_tool():
        assert not (require and sys.platform == "linux"), "cli: llmx-cli-cases is not beside the executable, and --require-tools asks for it"
        print("cli: several commands in one process skipped (llmx-cli-cases is not beside the executable)" if sys.platform == "linux" else "cli: run_cases starts a process a command on this system  [ok]")
        return
    logits = ["logits", model, "ab", "--top", "3"] + whole_layers()
    commands = [logits, logits + ["--verbose"], ["logits", "missing.gguf", "ab"], ["logits", model, "ab", "--no-such-flag"], logits, ["tokenize", model, ""], ["perplexity", model, "abababab", "-c", "4"] + whole_layers()]
    alone = [common.run_process(args, text=True) for args in commands]
    assert [p.returncode for p in alone] == [0, 0, 1, 2, 0, alone[5].returncode, 0], [p.returncode for p in alone]
    for args, a, b in zip(commands, alone, common.run_cases(commands)):
        assert (a.returncode, a.stdout) == (b.returncode, b.stdout), "%s in one process gave %s, alone %s" % (args, b, a)
        assert untimed(a.stderr) == untimed(b.stderr), "%s in one process said %s, alone %s" % (args, b.stderr, a.stderr)
    print("cli: %d commands in one process give the status and output each gives alone  [ok]" % len(commands))


def check_verbose_frame():
    """`common.generate_text` finds a reply between every line `generate --verbose` can print after it, in the order the CLI prints them, and the lines named here are those its source prints."""
    lines = ["kv: allocated 8 bytes, peak 8 bytes, used 8 bytes, recurrent state 4 bytes f32", "lookup storage: layer 0=host", "lookup reads: kept 9, restarted 0, late 0",
             "group sums: tagged 36, fenced 0, no gate", "group sums: tagged 36, fenced 0", "ahead: 0 passes recorded ahead, 0 abandoned", "ids: 22,17", "drafts kept: 1/2", "own drafts kept: 1/1",
             "verifies fed on the device: 1"]
    folder = os.path.join(common.ROOT, "src", "cli")
    source = ""
    for file in sorted(os.listdir(folder)):
        with open(os.path.join(folder, file), encoding="utf-8") as f:
            source += f.read() + "\n"
    printed = set()
    for name in ("void show_lookup_storage(", "void show_reply("):
        assert source.count(name) == 1, ("the functions that print the lines after a reply are each defined once in src/cli", name, source.count(name))
        body = source[source.index(name):]
        printed |= set(re.findall(r'"(?:%s)?([a-z][a-z ]*):', body[:body.index("\n}\n")]))
    assert printed == {line.split(":")[0] for line in lines}, sorted(printed)
    text = b"two\nlines"
    framed = b"prompt tokens: 6\npp: 6 tok, 79 ms, 76.39 tok/s\n" + text + b"\ntg: 2 tok, 17 ms, 537.68 tok/s\n"
    drafts = lines.index("ids: 22,17") + 1
    for kept in (lines, lines[:drafts], [lines[0]] + lines[5:drafts], lines[:drafts + 1]):
        assert common.generate_text(framed + "".join(line + "\n" for line in kept).encode()) == text, kept


def run(require=False):
    check_verbose_frame()
    with tempfile.TemporaryDirectory(prefix="llmx_cli_") as directory:
        model = f32.write_model(os.path.join(directory, "tiny-f32.gguf"), f32.tensors(False))
        check_untimed()
        check_run_cases_crash()
        check_run_cases(model, require)
        check_device(model)
        check_dtype(model)
        devices = check_expert_flags(model)
        noted = check_threads_note(directory, model)
        vulkan_noted = check_vulkan_notes(model)
        check_info(directory)
        check_known_storage(directory)
        check_alias_values(directory, model)
        budget = check_generate_budget(directory)
        contexts = check_cut_context(directory)
        check_console(model)
        check_bench_record(directory)
        live = check_kernel_record(model)
        check_cache_record(model)
        lost = check_lost_output(model)
    check_usage_errors()
    taken, switches, refused, twice = check_help()
    print("cli: the lines generate --verbose prints after a reply told from it, a Vulkan and a ROCm device refused without the backend or without the device, experts on the CPU refused on a model without routed layers "
          "on %d device(s) by the flag's name, CPU thread counts %s on a placement without the CPU, Vulkan's kernel and numerics flags %s, info's architecture, layers and tensors, known unsupported storage metadata and execution refusals, "
          "generate's KV budget of its prompt and reply (%d and %d bytes for -n 1 and 200), "
          "the part of the context a chat holds without --kv-tokens printed only where it is cut (%d cases%s), "
          "the kernel plan's record in matrix-paths (%d live rows by default, none under --kernels generic) and the types of K and V by default and with one side at f32, "
          "output that cannot be written ending %d commands with a failure in %d ways, "
          "usage errors exiting 2 with the command's page, and every help page shown without a model, "
          "with %d lines of the flags it lists taken, %d of them giving a switch twice, %d of the flags it does not list refused and %d repeated settings refused  [ok]"
          % (devices, "noted" if noted else "not reached", "noted" if vulkan_noted else "not reached", budget[0], budget[1], contexts, ", the cut ones left out on Windows" if os.name == "nt" else "", live, lost[0], lost[1], taken, switches, refused, twice))
    return True


if __name__ == "__main__":
    run()
