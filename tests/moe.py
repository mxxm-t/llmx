import hashlib
import json
import math
import os
import re
import struct
import tempfile

import common
from f32 import TEXTS, hf_name, weight_hash, write_model
from spec_decode import Q8_0


# A tiny qwen3moe model with deterministic weights against HF Qwen3MoeForCausalLM (tools/gen_baseline.py moe): all 257 logits and windowed NLL, through batch widths that route one row and many rows to an expert.
# Layers 0 and 2 are routed and layer 1 is dense, so a file mixing the two loads and computes.
CONFIG = {"block_count": 3, "embedding_length": 37, "feed_forward_length": 19,
          "attention.head_count": 2, "attention.head_count_kv": 1,
          "attention.key_length": 42, "context_length": 16,
          "expert_count": 8, "expert_used_count": 3, "expert_feed_forward_length": 11}
DENSE_LAYERS = (1,)
# The router's weights are scaled up so the probabilities spread and no token sits near a tie between its k-th and next expert.
ROUTER_SCALE = 16.0


def tensors(seed=67890, config=None, vocab=257):
    """The model's tensors as (GGUF name, HF name or names, shape, values), of CONFIG's shapes or `config`'s over `vocab` tokens."""
    c = config or CONFIG
    state = seed
    result = []
    width, dense_ff, hd = c["embedding_length"], c["feed_forward_length"], c["attention.key_length"]
    q, kv = c["attention.head_count"] * hd, c["attention.head_count_kv"] * hd
    n_expert, ff = c["expert_count"], c["expert_feed_forward_length"]

    # A tensor takes its HF name from tests/f32.py's map, except the router and the experts, whose names only a MoE model has.
    def add(name, shape, norm=False, scale=1.0, hf=None):
        nonlocal state
        values = []
        for _ in range(math.prod(shape)):
            state = (1664525 * state + 1013904223) & 0xffffffff
            value = (((state >> 16) & 1023) - 512) / 8192
            values.append(1.0 + value if norm else value * scale)
        result.append((name, hf or hf_name(name), shape, values))

    add("token_embd.weight", [width, vocab])
    add("output_norm.weight", [width], True)
    for layer in range(c["block_count"]):
        name, hf = "blk.%d." % layer, "model.layers.%d." % layer
        for norm, size in (("attn_norm", width), ("ffn_norm", width), ("attn_q_norm", hd), ("attn_k_norm", hd)):
            add(name + norm + ".weight", [size], True)
        for tensor, shape in (("attn_q", [width, q]), ("attn_k", [width, kv]), ("attn_v", [width, kv]), ("attn_output", [q, width])):
            add(name + tensor + ".weight", shape)
        if layer in DENSE_LAYERS:
            for tensor, shape in (("ffn_gate", [width, dense_ff]), ("ffn_up", [width, dense_ff]), ("ffn_down", [dense_ff, width])):
                add(name + tensor + ".weight", shape)
            continue
        add(name + "ffn_gate_inp.weight", [width, n_expert], scale=ROUTER_SCALE, hf=hf + "mlp.gate.weight")
        # A stacked tensor is expert-major, so expert e's matrix is the e-th of n_expert equal parts.
        for tensor, mapped, shape in (("ffn_gate_exps", "gate_proj", [width, ff, n_expert]),
                                      ("ffn_up_exps", "up_proj", [width, ff, n_expert]),
                                      ("ffn_down_exps", "down_proj", [ff, width, n_expert])):
            add(name + tensor + ".weight", shape, hf=[hf + "mlp.experts.%d.%s.weight" % (e, mapped) for e in range(n_expert)])
    add("output.weight", [width, vocab])
    return result


# The tiny Q8_0 model: every row width, the experts' included, a multiple of 64, so each row holds an even count of 32-value blocks, which a device's Q8_0 decode kernel reads in the order it keeps for such rows (docs/VULKAN.md).
# Its goldens are HF holding the file's own weights as tests/spec_decode.py decodes them (tools/gen_baseline.py moe-q8), from each prompt's last position through Q8_STEPS forced ids, HF's own greedy continuation.
Q8_CONFIG = {"block_count": 3, "embedding_length": 128, "feed_forward_length": 128,
             "attention.head_count": 2, "attention.head_count_kv": 1,
             "attention.key_length": 64, "context_length": 64,
             "expert_count": 8, "expert_used_count": 3, "expert_feed_forward_length": 64}
# The gated variant's router is scaled up so no routing lies within Q8_MIN_ROUTING_GAP router logits of a tie between a token's k-th and next expert; the near-tie variant's is scaled down, and is reported but never held to the bound.
Q8_VARIANTS = (("gated", 16.0), ("near-tie", 1 / 16))
Q8_MIN_ROUTING_GAP = 0.1
Q8_SEED = 24792
# Each prompt and its forced ids stay under the MI50's 32-row tile crossover in one pass, so a batched pass reads them through the decode kernel's wide builds.
Q8_PROMPTS = ("a", "abcdefg", "abcdefghijklm")
Q8_STEPS = 16
# How each case is read: batched in one pass and three rows a pass, the prompt path, and every token through a decode step.
Q8_MODES = (("batched", []), ("batched by 3", ["--ubatch", "3"]), ("decode", ["--per-token"]))
Q8_FILES = {"gated": "d547bb5bf6f06f156998e459eb93ceb688390584f33b0ae24c0aabe1874fc751",
            "near-tie": "93491ced5b64b1948540f8b3e1ce9d71f48a378213353e075e22fdc955589285"}


def q8_tensors(router_scale, seed=Q8_SEED, config=Q8_CONFIG, dense=DENSE_LAYERS, tied=False, vocab=257):
    """The Q8_0 model's tensors as (name, shape, GGUF type, bytes), in the F32 model's order: each matrix's blocks a scale of 2^-11 times 1 to 1.875 and 32 codes from -127 to 127, and the norms and router F32 as the F32 model's values.
    `config`, `dense` (the layers without experts), `tied` and `vocab` give another model of the same draws, as tests/int8.py's fixtures are; a model whose every layer is dense has no router or experts."""
    state = seed
    result = []
    hd = config["attention.key_length"]
    width, ff = config["embedding_length"], config["feed_forward_length"]
    n_expert, eff = config.get("expert_count", 0), config.get("expert_feed_forward_length", 0)

    def draw():
        nonlocal state
        state = (1664525 * state + 1013904223) & 0xffffffff
        return (state >> 16) & 1023

    def f32(name, shape, norm=False, scale=1.0):
        values = [1.0 + (draw() - 512) / 8192 if norm else (draw() - 512) / 8192 * scale for _ in range(math.prod(shape))]
        result.append((name, shape, 0, struct.pack("<%df" % len(values), *values)))

    def q8(name, shape):
        data = bytearray()
        for _ in range(math.prod(shape) // 32):
            data += struct.pack("<e", 2.0 ** -11 * (1 + draw() % 8 / 8))
            data += struct.pack("<32b", *(draw() % 255 - 127 for _ in range(32)))
        result.append((name, shape, Q8_0, bytes(data)))

    q8("token_embd.weight", [width, vocab])
    f32("output_norm.weight", [width], True)
    q, kv = config["attention.head_count"] * hd, config["attention.head_count_kv"] * hd
    for layer in range(config["block_count"]):
        name = "blk.%d." % layer
        for norm, size in (("attn_norm", width), ("ffn_norm", width), ("attn_q_norm", hd), ("attn_k_norm", hd)):
            f32(name + norm + ".weight", [size], True)
        for tensor, shape in (("attn_q", [width, q]), ("attn_k", [width, kv]), ("attn_v", [width, kv]), ("attn_output", [q, width])):
            q8(name + tensor + ".weight", shape)
        if layer in dense:
            for tensor, shape in (("ffn_gate", [width, ff]), ("ffn_up", [width, ff]), ("ffn_down", [ff, width])):
                q8(name + tensor + ".weight", shape)
            continue
        f32(name + "ffn_gate_inp.weight", [width, n_expert], scale=router_scale)
        for tensor, shape in (("ffn_gate_exps", [width, eff, n_expert]), ("ffn_up_exps", [width, eff, n_expert]),
                              ("ffn_down_exps", [eff, width, n_expert])):
            q8(name + tensor + ".weight", shape)
    if not tied:
        q8("output.weight", [width, vocab])
    return result


def write_q8_model(path, router_scale):
    """Writes the Q8_0 model of one variant to `path` and returns the file's SHA-256."""
    write_model(path, [], config=Q8_CONFIG, arch="qwen3moe", quantized=q8_tensors(router_scale))
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def q8_errors(directory, golden, variant):
    """One variant of the Q8_0 model against its goldens, every case read in every one of Q8_MODES.
    Returns, per mode, one entry per prompt: its largest logit error and the row it lies in, each row's (HF top-two gap, whether llmx's greedy id is HF's), and the mean NLL of its forced ids, llmx's and HF's."""
    doc = next(v for v in golden["variants"] if v["name"] == variant)
    model = os.path.join(directory, "tiny-moe-q8-%s.gguf" % variant)
    assert write_q8_model(model, doc["router_scale"]) == doc["file_sha256"] == Q8_FILES[variant], "Q8_0 MoE fixture %s changed" % variant
    report = {}
    for mode, args in Q8_MODES:
        report[mode] = []
        for case in doc["cases"]:
            path = os.path.join(directory, "forced.ids")
            with open(path, "w") as f:
                f.write(" ".join(map(str, case["forced_ids"])))
            out, bounds = common.run_hf(["logits", model, case["prompt"], "--then-ids", path, "--last", str(Q8_STEPS + 1),
                                         "--top", "257", "--threads", "4"] + args)
            lines = out.splitlines()
            first = len(case["prompt"]) - 1
            assert lines[0] == "tokens: %d" % (first + 1 + Q8_STEPS) and len(lines) == Q8_STEPS + 2, out
            worst, row, ids, nll, hf_nll = 0.0, 0, [], [], []
            for r, (line, expected) in enumerate(zip(lines[1:], case["rows"])):
                fields = line.split()
                assert int(fields[0]) == first + r, line
                got = {int(i): float(v) for i, v in zip(fields[1::2], fields[2::2])}
                assert set(got) == set(range(257)) and all(math.isfinite(v) for v in got.values()), line
                error = max(abs(got[i] - v) for i, v in enumerate(expected))
                if error > worst:
                    worst, row = error, r
                ids.append((case["gaps"][r], int(fields[1]) == case["top_ids"][r]))
                if r < Q8_STEPS:
                    target = case["forced_ids"][r]
                    nll.append(math.log(sum(math.exp(v) for v in got.values())) - got[target])
                    hf_nll.append(math.log(sum(math.exp(v) for v in expected)) - expected[target])
            report[mode].append({"prompt": case["prompt"], "worst": worst, "row": row, "ids": ids,
                                 "nll": sum(nll) / len(nll), "hf_nll": sum(hf_nll) / len(hf_nll), "bounds": bounds})
    return report


def check_q8(directory, golden):
    """The gated variant on every path: logits and each prompt's forced NLL within the actual execution dtype's frozen bounds, and HF's greedy id wherever its top two part by more than twice that logit bound.
    The near-tie variant is printed and held to nothing."""
    assert golden["config"] == Q8_CONFIG and golden["dense_layers"] == list(DENSE_LAYERS), "Q8_0 MoE fixture config changed"
    assert golden["seed"] == Q8_SEED and golden["steps"] == Q8_STEPS, "Q8_0 MoE fixture seed or steps changed"
    assert [(v["name"], v["router_scale"], [c["prompt"] for c in v["cases"]]) for v in golden["variants"]] == [(n, s, list(Q8_PROMPTS)) for n, s in Q8_VARIANTS]
    for variant, _ in Q8_VARIANTS:
        for mode, prompts in q8_errors(directory, golden, variant).items():
            gated = variant == "gated"
            parts = []
            for p in prompts:
                bound = p["bounds"]
                held = [same for gap, same in p["ids"] if gap > 2 * bound["logit"]]
                parts.append("%r max %.6f (row %d), NLL error %+.6f, HF's id %d of %d rows, %d of %d beyond 2E" % (
                    p["prompt"], p["worst"], p["row"], p["nll"] - p["hf_nll"], sum(s for _, s in p["ids"]), len(p["ids"]), sum(held), len(held)))
                if gated:
                    assert p["worst"] <= bound["logit"] and abs(p["nll"] - p["hf_nll"]) <= bound["nll"] and held and all(held), \
                        "Q8_0 %s, %s: %s (bounds %s)" % (variant, mode, parts[-1], bound)
            aggregate = sum(p["nll"] - p["hf_nll"] for p in prompts) / len(prompts)
            print("moe: Q8_0 %s, %s: %s; aggregate NLL error %+.6f%s" % (
                variant, mode, "; ".join(parts), aggregate, "  [ok]" if gated else "  [sensitivity, no bound]"))


# A shape whose expert matrices are whole 16-byte rows, which the device expert cache copies in: 64 wide, 16 rows an expert, 8 experts, 3 a token, with room for a chat of two turns.
CACHE_CONFIG = dict(CONFIG, embedding_length=64, expert_feed_forward_length=16, context_length=64)


# The expert cache's line where both routed layers have a slot for every expert.
WHOLE_LAYERS = "expert cache: 2 layers whole in slots ran as layers on their device"
TIER = re.compile(r"expert tier: (\d+) experts \(\d+ also on a card\) in [\d.]+ GiB of host memory, a budget of [\d.]+ GiB, (\d+) filled at the load, (\d+) pulls served from it, \d+ met their frame still filling, (\d+) kept as read, (\d+) read past it, (\d+) let go for another, \d+ of \d+ that left a card kept, \d+ needed less than every frame's, \d+ of no need, \d+ whose frames waves held, \d+ let go by the prompt rule, \d+ with no registered frame, \d+ copies back lost, \d+ host waits for copies back, \d+ that threw, (\d+) frames given back, (\d+) frames pinned for devices to read in place, (\d+) refused, (\d+) steps of a device of another kind refused, (\d+) steps whose registrar did not start, [\d.]+ ms registering them and [\d.]+ ms giving frames back, [\d.]+ GiB of the frames in large pages$")
# The reads ahead begun, those a pull used, those it joined while they were read, and those cancelled and begun again.
AHEAD = re.compile(r"expert reads ahead: (\d+) begun, [\d.]+ GiB landed, (\d+) used by a pull, (\d+) of these joined while read, \d+ cancelled and (\d+) of them begun again, ")
# The cache line's pulls, of them those the tier served, and the pulls by the path the device read them on.
CACHE_PULLS = re.compile(r"expert cache: .*, (\d+) pulled, hit rate .*, (\d+) pulled from the experts the host keeps, (\d+) read in place from a frame, (\d+) with no frame, (\d+) from a frame not pinned yet, "
                         r"(\d+) from a frame the device refused, (\d+) from a frame on a device that reads none in place, (\d+) copied from a frame beside the device's work, (\d+) stacks before their wave's last read; read in place instead: (\d+) for want of a copy engine, (\d+) whose rows no copy engine takes, (\d+) whose slots products still read, (\d+) beside copies back, (\d+) refused$")


def cache_totals(said):
    """The expert cache's lines over all layers in a run's stderr: one, whatever notes on its steps and copies follow it."""
    return [line for line in said if line == WHOLE_LAYERS or re.match(r"expert cache: \d+ slots, ", line)]


def tier_counts(said):
    """The host tier's line of a verbose run: experts held, filled at the load, pulls served, kept as read, read past it, let go, frames given back, frames pinned and refused, steps of another device kind refused; None without one."""
    found = [TIER.match(line) for line in said if line.startswith("expert tier: ")]
    assert len(found) <= 1 and all(found), "expert tier: a line not of the tier's form (%s)" % [line for line in said if line.startswith("expert tier: ")]
    return tuple(int(x) for x in found[0].groups()) if found else None


def check_expert_cache(directory, devices):
    """On `devices` GPU devices, one or a layer split, --cpu-moe --expert-cache gives every logit and generated token of the experts all on the devices, bit for bit; False where the device keeps no cache.
    Three slots a layer of eight experts, filled from the load, run a prompt in rounds and a generated token misses, hits and evicts, and a chat's second turn takes experts from the slots its first turn left.
    Eight slots, with a routing profile or without, hold each layer whole from the load: it runs as a layer on the device and nothing goes through the cache.
    Three slots read the others from the file through the host's tier, which gives the same logits holding none of them (--expert-host 0), five, or all from the load."""
    model = write_model(os.path.join(directory, "cache-moe.gguf"), tensors(config=CACHE_CONFIG), config=CACHE_CONFIG, arch="qwen3moe",
                        chat_template="{% for m in messages %}{{ m['content'] }}{% endfor %}")
    if common.device_lacks_expert_cache(model):
        print("moe: SKIPPED the expert cache and expert homes, which the device does not keep")
        return False
    expert = 3 * 64 * 16 * 4
    for slots in (3, 8):
        cached = ["--cpu-moe", "--expert-cache", str(2 * slots * expert)]  # the slots in each of the two routed layers
        for args, given in ((["logits", model, TEXTS[-1], "--top", "257"], None), (["generate", model, TEXTS[0], "-n", "12", "--temp", "0"], None),
                            (["chat", model, "-n", "3", "--temp", "0", "--ignore-eos"], b"ab\ncdef\n")):
            # A tiny model's tokens are any bytes, so the outputs are compared as bytes, without generate's timing lines.
            plain = common.run_process(args, input=given, cache="f32")
            cache = common.run_process(args + cached + (["--verbose"] if args[0] == "logits" else []), input=given, cache="f32")
            errors = (plain.stderr + cache.stderr).decode("utf-8", "replace")
            assert plain.returncode == 0 and cache.returncode == 0, "expert cache: " + errors
            untimed = [[line for line in p.stdout.split(b"\n") if not line.startswith((b"pp:", b"tg:"))] for p in (plain, cache)]
            assert untimed[0] == untimed[1], "expert cache: %s with %d slots differs from the experts all on the device" % (args[0], slots)
            said = cache.stderr.decode("utf-8", "replace").splitlines()
            counts = cache_totals(said)
            assert len(counts) == 1, "expert cache: %d lines of experts in slots and pulled, not one" % len(counts)
            if args[0] == "logits":
                homes = "expert homes: %d experts of 2 of those layers in device slots from the load" % (2 * slots)
                assert homes in said, "expert cache: the load did not fill the slots (%s)" % [line for line in said if line.startswith("expert homes: ")]
            if slots == 8:
                assert counts[0] == WHOLE_LAYERS, "expert cache: layers with a slot for every expert ran through the cache (%s)" % counts[0]
                print("moe: --expert-cache %s with a slot for every expert identical to the experts on the device; %s  [ok]" % (args[0], counts[0]))
                continue
            hits, pulled = (int(counts[0].split(", ")[i].split()[0]) for i in (1, 2))
            assert pulled, "expert cache: nothing pulled (%s)" % counts[0]
            if args[0] == "generate":
                assert hits and pulled > 2 * 3, "expert cache: generated tokens neither hit nor evicted (%s)" % counts[0]
            if args[0] == "chat":
                assert hits, "expert cache: the second turn took no expert from a slot (%s)" % counts[0]
            print("moe: --expert-cache %s with %d slots identical to the experts on the device; %s  [ok]" % (args[0], slots, counts[0]))
            if args[0] == "logits" and os.environ.get("LLMX_LOAD_MODE") != "direct":
                check_expert_tier(args + cached + ["--verbose"], untimed[0], tier_frame(model))
    return True


def tier_frame(model, n_expert=8):
    """The host tier's frame for `model`, laid out as backends/expert_shape.hpp gives it: each layer's gate, up and down stack one after another, each whose experts are whole pages as far into a page as they lie in the file, the widest layer's end in whole pages."""
    import mmap
    import spec_decode
    page, by = mmap.PAGESIZE, {t.name: t for t in spec_decode.GGUF(model, lazy=True).tensors}
    widest = 0
    for name in by:
        if not name.endswith(".ffn_gate_exps.weight"):
            continue
        end = 0
        for stack in ("gate", "up", "down"):
            t = by[name.replace("_gate_", "_%s_" % stack)]
            stride = spec_decode.payload_bytes(t.type, math.prod(t.shape)) // n_expert
            at = end + ((t.offset % page - end % page) % page if stride % page == 0 else 0)
            end = (at + stride + 15) // 16 * 16
        widest = max(widest, end)
    return (widest + page - 1) // page * page


def check_expert_tier(args, expected, frame):
    """Three slots a layer of eight read the other ten experts of the two layers through the host's tier, whose room changes where a pull's bytes come from and never the logits.
    With none it serves nothing and reads every pull past it; with five frames it keeps five of those it reads, for a pull or ahead of one as either comes first; with room for all the load fills the ten and then the six homes, and the prompt reads none from the file."""
    for host, label in ((0, "no room"), (5 * frame, "five frames"), (None, "room for all")):
        run = common.run_process(args + ([] if host is None else ["--expert-host", str(host)]), cache="f32")
        assert run.returncode == 0, "expert tier: " + run.stderr.decode("utf-8", "replace")
        assert [line for line in run.stdout.split(b"\n") if not line.startswith((b"pp:", b"tg:"))] == expected, "expert tier: logits with %s differ from the experts on the device" % label
        said = run.stderr.decode("utf-8", "replace").splitlines()
        held, warmed, served, fills, passed, evicted = tier_counts(said)[:6]
        # With every expert in a slot or a frame from the load, each read once, the load leaves none to be read from the file as it is routed to.
        left = [line for line in said if "experts on the CPU read from their files" in line]
        assert bool(left) == (host is not None), "expert tier: with %s the load says %s of experts left in their files" % (label, left or "nothing")
        found = [CACHE_PULLS.match(line) for line in cache_totals(said)]
        assert len(found) == 1 and found[0], "expert cache: a line not of the cache's form (%s)" % [line for line in said if line.startswith("expert cache: ")]
        pulled, served_cache, in_frame, no_frame, late, unpinned, no_place, landed, early, no_engine, runs, order, leavers, refused = (int(x) for x in found[0].groups())
        # A ROCm device on Linux reads every frame in place once the tier's thread has registered it, and copies its pulls until then; Vulkan and a Windows ROCm module read each through the ring.
        in_place = os.environ.get("LLMX_DEVICE", "").startswith("rocm") and os.name != "nt"
        assert in_frame + no_frame + late + unpinned + no_place + landed == pulled and unpinned == 0 and (no_place == 0 if in_place else in_frame + late + landed == 0), \
            "expert tier: with %s the pulls by path do not add up to those pulled or took another path (%s)" % (label, (pulled, in_frame, no_frame, late, unpinned, no_place, landed))
        # A frame the copy engine did not take has its reason counted: no engine to take it or its runs, products that still read the slot, or a slot copied back.
        assert in_frame == no_engine + runs + order + leavers and refused == 0, "expert tier: with %s a pull read its frame in place with no reason counted (%s)" % (label, (in_frame, no_engine, runs, order, leavers, refused))
        assert host != 0 or no_frame == pulled, "expert tier: a tier with no room gave a pull a frame (%s)" % ((pulled, no_frame),)
        assert tier_counts(said)[-2:] == (0, 0), "expert tier: one device's steps were refused as another kind's, or its registrar did not start (%s)" % (tier_counts(said),)
        # A pull reads its expert only where no frame holds it or has it on the way, and the file is read for nothing but those pulls and the reads ahead, a read a stack.
        ahead = [AHEAD.match(line) for line in said if line.startswith("expert reads ahead: ")]
        assert len(ahead) <= 1 and all(ahead), "expert tier: a line not of the reads ahead's form (%s)" % [line for line in said if line.startswith("expert reads ahead: ")]
        begun, used, joined, again = (int(x) for x in ahead[0].groups()) if ahead else (0, 0, 0, 0)
        met = int(re.search(r", (\d+) met their frame still filling, ", [line for line in said if line.startswith("expert tier: ")][0])[1])
        assert served + joined + met + fills + passed == pulled, "expert tier: with %s the pulls served, joined, met filling, kept and read past are not those pulled (%s)" % (label, (served, joined, met, fills, passed, pulled))
        reads = int(re.search(r" ms in (\d+) reads, ", [line for line in said if line.startswith("expert links: disk busy")][0])[1])
        assert 3 * (met + fills + passed + used) <= reads <= 3 * (met + fills + passed + begun + again), \
            "expert tier: with %s the file was read %d times, not a stack for each pull that found no frame and each read ahead (%s)" % (label, reads, (met, fills, passed, begun, used, again))
        # The host's memory holds this model's experts many times over, so the pulls read past the tier come through the file cache.
        disk = [line for line in said if line.startswith("expert links: disk busy")][0]
        assert host is None or (passed > 0 and disk.split("; ")[1].startswith("0.0 MiB read around the file cache")), "expert tier: experts the file cache can hold were read around it (%s)" % disk
        if host == 0:
            assert held == 0 and served == 0 and fills == 0 and passed > 0, "expert tier: a tier with no room served or kept a pull (%s)" % ((held, served, fills, passed),)
        elif host:
            # The step's waves and its forecast of the next token want the same free frames, so how many experts either reads into them goes by which comes first.
            assert held == 5 and warmed == 0 and passed > 0, "expert tier: five frames did not keep five experts, or no pull was read past them (%s)" % ((held, warmed, passed, evicted),)
        else:
            assert held == warmed == 16 and fills == 0 and passed == 0 and served > 0, "expert tier: the load did not fill every expert, the homes after the others (%s)" % ((held, warmed, fills, passed, served),)
        assert served_cache == served, "expert tier: the cache counts %d pulls from host memory and the tier %d" % (served_cache, served)
        print("moe: --expert-cache logits through the host tier with %s identical to the experts on the device; %d held, %d served  [ok]" % (label, held, served))


# A tensor group of two splits every row count of this fixture whole: the dense layer's feed-forward rows are even.
GROUP_CONFIG = dict(CACHE_CONFIG, feed_forward_length=20)


def check_group_expert_cache(directory):
    """On two GPU devices as a tensor group, --cpu-moe --expert-cache gives every logit and generated token of the group holding every expert, bit for bit.
    Three slots a layer of eight experts on each member, each its shard of every slotted expert, run a prompt in rounds and generated tokens miss, hit and evict; --cpu-moe alone gives every expert a slot."""
    model = write_model(os.path.join(directory, "group-moe.gguf"), tensors(config=GROUP_CONFIG), config=GROUP_CONFIG, arch="qwen3moe",
                        chat_template="{% for m in messages %}{{ m['content'] }}{% endfor %}")
    expert = 3 * 64 * 16 * 4
    group = ["--tensor-width", "2"]
    cached = group + ["--cpu-moe", "--expert-cache", str(2 * 3 * expert)]
    for args, given in ((["logits", model, TEXTS[-1], "--top", "257"], None), (["generate", model, TEXTS[0], "-n", "12", "--temp", "0"], None),
                        (["chat", model, "-n", "3", "--temp", "0", "--ignore-eos"], b"ab\ncdef\n")):
        plain = common.run_process(args + group, input=given, cache="f32")
        cache = common.run_process(args + cached, input=given, cache="f32")
        errors = (plain.stderr + cache.stderr).decode("utf-8", "replace")
        assert plain.returncode == 0 and cache.returncode == 0, "group expert cache: " + errors
        untimed = [[line for line in p.stdout.split(b"\n") if not line.startswith((b"pp:", b"tg:"))] for p in (plain, cache)]
        assert untimed[0] == untimed[1], "group expert cache: %s with 3 slots differs from the group holding every expert" % args[0]
        counts = cache_totals(cache.stderr.decode("utf-8", "replace").splitlines())
        assert len(counts) == 1, "group expert cache: %d lines of experts in slots and pulled, not one" % len(counts)
        pulled = int(counts[0].split(", ")[2].split()[0])
        assert pulled, "group expert cache: nothing pulled (%s)" % counts[0]
        print("moe: --tensor-width 2 --expert-cache %s with 3 slots identical to the group holding every expert; %s  [ok]" % (args[0], counts[0]))
    # A prompt of more rows than the ubatch runs as one held pass on the group, whose partial rows are the residual's (no LayerPlan::partial), with the logits of the group holding every expert.
    text = " ".join(TEXTS)
    args = ["logits", model, text, "--top", "257", "--ubatch", "8", "-v"]
    plain = common.run_process(args + group, cache="f32")
    cache = common.run_process(args + cached, cache="f32")
    assert plain.returncode == 0 and cache.returncode == 0, "group held pass: " + (plain.stderr + cache.stderr).decode("utf-8", "replace")
    said = [line for line in cache.stderr.decode("utf-8", "replace").splitlines() if line.startswith("held rows: a prompt slice holds up to ")]
    held = int(said[0].split("holds up to ")[1].split()[0]) if said else 0
    assert held >= len(text.encode("utf-8")), "group held pass: the placement holds %d rows, fewer than the prompt's %d bytes (%s)" % (held, len(text.encode("utf-8")), said)
    untimed = [[line for line in p.stdout.split(b"\n") if not line.startswith((b"pp:", b"tg:"))] for p in (plain, cache)]
    assert untimed[0] == untimed[1], "group held pass: a prompt held whole over 3 slots differs from the group holding every expert"
    print("moe: --tensor-width 2 --expert-cache --ubatch 8 a %d-byte prompt held whole (up to %d rows) identical to the group holding every expert  [ok]" % (len(text.encode("utf-8")), held))
    # Without --expert-cache the slots take every expert, and each layer runs whole on the group.
    args = ["logits", model, TEXTS[-1], "--top", "257"]
    plain = common.run_process(args + group, cache="f32")
    whole = common.run_process(args + group + ["--cpu-moe"], cache="f32")
    assert plain.returncode == 0 and whole.returncode == 0, "group expert cache: " + (plain.stderr + whole.stderr).decode("utf-8", "replace")
    assert plain.stdout == whole.stdout, "group expert cache: logits with a slot for every expert differ from the group holding every expert"
    counts = [line for line in whole.stderr.decode("utf-8", "replace").splitlines() if line.startswith("expert cache: ")]
    assert counts == ["expert cache: 2 layers whole in slots ran as layers on their device"], "group expert cache: %s" % counts
    print("moe: --tensor-width 2 --cpu-moe logits with a slot for every expert identical to the group holding every expert; %s  [ok]" % counts[0])
    # Outside a direct load the members read the other experts through one tier: a missed expert is read once whole and each member copies its spans of it (issue 1666).
    expected = [line for line in plain.stdout.split(b"\n") if not line.startswith((b"pp:", b"tg:"))]
    for host, label in ((5 * 16384, "five frames"), (10 * 16384, "ten frames"), (None, "room for all")):
        run = common.run_process(args + cached + ([] if host is None else ["--expert-host", str(host)]), cache="f32")
        assert run.returncode == 0, "group expert tier: " + run.stderr.decode("utf-8", "replace")
        assert [line for line in run.stdout.split(b"\n") if not line.startswith((b"pp:", b"tg:"))] == expected, "group expert tier: logits with %s differ from the group holding every expert" % label
        said = run.stderr.decode("utf-8", "replace")
        held, warmed, served, fills, passed, evicted = tier_counts(said.splitlines())[:6]
        if label == "ten frames":
            # An eighth of them is set aside, which a pull past the nine experts the load filled goes through.
            assert warmed == 9 and passed > 0 and "tensor groups: 1 of 16 host frames set aside" in said, "group expert tier: ten frames did not keep nine experts and set one aside for the pulls past them (%s)" % ((held, warmed, fills, passed, served),)
        elif host:
            assert held == 5, "group expert tier: five frames did not serve the members (%s)" % ((held, fills, served),)
        else:
            assert warmed == 16 and fills == 0 and passed == 0 and served > 0, "group expert tier: the load did not fill every expert for the group (%s)" % ((warmed, fills, passed, served),)
        print("moe: --tensor-width 2 --expert-cache logits through the host tier with %s identical to the group holding every expert; %d held, %d filled, %d served  [ok]" % (label, held, fills, served))


def read_profile(path):
    """A routing profile's header, its counts a routed layer and the texts that picked each expert, read from the format's description: one line of JSON, then both as little-endian u32."""
    with open(path, "rb") as f:
        head, _, raw = f.read().partition(b"\n")
    head = json.loads(head)
    assert len(raw) == 8 * head["layers"] * head["experts"], "route profile: the counts are not layers times experts, twice"
    flat = struct.unpack("<%dI" % (len(raw) // 4), raw)
    layers = [flat[at:at + head["experts"]] for at in range(0, len(flat), head["experts"])]
    return head, layers[:head["layers"]], layers[head["layers"]:]


def write_profile(path, head, *blocks):
    with open(path, "wb") as f:
        f.write(json.dumps(head).encode() + b"\n" + b"".join(struct.pack("<%dI" % len(layer), *layer) for block in blocks for layer in block))


def check_route_profile(directory):
    """route-profile counts each expert's picks over a text into the model's .routes file: every routed layer's counts sum to the tokens times the picks a token, whatever the window, and the same run gives the same file.
    Beside them stand the texts that picked each expert, a window of at most the model's context being one at the most: no expert has more than there are windows, and with a window a token each has as many as its picks.
    The routers' hash follows the router tensors, so another model's differs, and --expert-profile without experts on the CPU is refused by name."""
    model = write_model(os.path.join(directory, "profile-moe.gguf"), tensors(config=CACHE_CONFIG), config=CACHE_CONFIG, arch="qwen3moe")
    other = write_model(os.path.join(directory, "profile-other.gguf"), tensors(seed=13579, config=CACHE_CONFIG), config=CACHE_CONFIG, arch="qwen3moe")
    text = os.path.join(directory, "profile.txt")
    with open(text, "w", encoding="utf-8") as f:
        f.write(" ".join(TEXTS) * 3)
    profiles = []
    for name, args in ((model + ".routes", []), (os.path.join(directory, "again.routes"), ["--out", os.path.join(directory, "again.routes")]),
                       (os.path.join(directory, "windows.routes"), ["--out", os.path.join(directory, "windows.routes"), "--ctx-size", "7"]),
                       (os.path.join(directory, "tokens.routes"), ["--out", os.path.join(directory, "tokens.routes"), "--ctx-size", "1"]),
                       (other + ".routes", [])):
        made = common.run_process(["route-profile", other if name.startswith(other) else model, "--file", text] + args, cache="f32")
        assert made.returncode == 0, "route profile: " + (made.stdout + made.stderr).decode("utf-8", "replace")
        head, counts, seen = read_profile(name)
        assert head["version"] == 2 and head["layers"] == 2 and head["experts"] == CACHE_CONFIG["expert_count"] and head["picks"] == CACHE_CONFIG["expert_used_count"], head
        assert head["tokens"] > 64 and len(head["routers"]) == 64 and head["text"] == hashlib.sha256(open(text, "rb").read()).hexdigest(), head
        assert all(sum(layer) == head["tokens"] * head["picks"] for layer in counts), "route profile: a layer's counts are not its tokens times its picks"
        window = min(int(args[-1]) if "--ctx-size" in args else head["tokens"], CACHE_CONFIG["context_length"])
        assert head["texts"] == -(-head["tokens"] // window), "route profile: %d texts of %d tokens in windows of %d" % (head["texts"], head["tokens"], window)
        for picks, texts in zip(counts, seen):
            assert all(bool(n) == bool(t) and t <= min(n, head["texts"]) for n, t in zip(picks, texts)), "route profile: an expert has other texts than its picks allow"
            assert window != 1 or picks == texts, "route profile: a text a token gives other counts than the picks"
            assert all(t >= -(-n // window) for n, t in zip(picks, texts)), "route profile: an expert picked more often than its texts have tokens"
        profiles.append((head, counts, open(name, "rb").read()))
    assert profiles[0][2] == profiles[1][2], "route profile: the same run wrote another file"
    assert profiles[2][0]["tokens"] == profiles[0][0]["tokens"] and profiles[2][0]["routers"] == profiles[0][0]["routers"], "route profile: the window changed the tokens or the routers"
    assert profiles[3][0]["tokens"] == profiles[0][0]["tokens"] and profiles[4][0]["routers"] != profiles[0][0]["routers"], "route profile: another model's routers hash alike"
    refused = common.run_process(["logits", model, TEXTS[0], "--expert-profile", model + ".routes"], cache="f32")
    assert refused.returncode != 0 and b"--expert-profile" in refused.stderr, "route profile: --expert-profile without experts on the CPU was taken"
    os.remove(model + ".routes")
    os.remove(other + ".routes")
    print("moe: route-profile counts %d tokens of %d picks over 2 routed layers, alike over windows and runs  [ok]" % (profiles[0][0]["tokens"], profiles[0][0]["picks"]))


def check_route_profile_spares(directory):
    """route-profile refuses an output that is the model, a shard of it, one of metadata alone included, or its text file, by any name."""
    folder = os.path.join(directory, "spared", "in")
    os.makedirs(folder)
    weights = tensors(config=CACHE_CONFIG)
    model = write_model(os.path.join(folder, "one.gguf"), weights, config=CACHE_CONFIG, arch="qwen3moe")
    first = write_model(os.path.join(folder, "set.gguf"), weights, config=CACHE_CONFIG, arch="qwen3moe", shards=3)
    text = os.path.join(folder, "text.txt")
    with open(text, "w", encoding="utf-8") as f:
        f.write(TEXTS[-1])
    named = [(model, model), (model, text)] + [(first, first.replace("-00001-", "-%05d-" % (k + 1))) for k in range(3)]
    common.check_spares_inputs("moe route-profile", folder, [(["route-profile", source, "--file", text, "--out", out], out) for source, path in named for out in common.other_names(path)])


def check_profile_versions(directory, model, head, counts, seen, devices):
    """A profile of version 1, without texts, places the experts by their picks as one of version 2 does whose texts say no more; one whose texts name another expert first gives that one a slot.
    One of a later version, without texts, with too few counts, or with texts an expert's picks do not allow is refused by name.
    A prompt read in two passes and its reply rank the host's experts as one request."""
    path, n = os.path.join(directory, "version.routes"), head["experts"]
    args = ["generate", model, TEXTS[0], "-n", "4", "--temp", "0", "--ubatch", "8", "--cpu-moe", "--verbose", "--expert-cache", str(2 * 3 * 3 * 64 * 16 * 4), "--expert-profile", path]
    old = {k: v for k, v in head.items() if k != "texts"}
    noted, says = [], [False]

    def share(*profile):
        write_profile(path, *profile)
        run = common.run_process(args, cache="f32")
        err = run.stderr.decode("utf-8", "replace")
        assert run.returncode == 0, "profile versions: " + err
        says[0] = "how many texts picked each expert" in err
        ranked = [line for line in err.splitlines() if line.startswith("expert requests: ")]
        assert os.environ.get("LLMX_LOAD_MODE") == "direct" or ranked == ["expert requests: 1 ranked the host's experts, 0 of them without a row of picks of their own and 0 from their conversation's last ones"], "profile versions: a prompt in two passes and its reply are not one request (%s)" % ranked
        return next(line for line in err.splitlines() if line.startswith("expert homes: "))

    first = share(dict(old, version=1), counts)
    noted.append(says[0])
    same = share(head, counts, seen)
    assert noted == [True] and not says[0], "profile versions: the load does not say that a profile lacks its texts, or says it of one with them"
    assert first == same, "profile versions: version 1 places other experts than version 2 with one text (%s; %s)" % (first, same)
    if devices == 1:
        # Of two texts both pick each layer's least picked expert and one each other, so that one has the layer's first slot.
        last = [min((e for e in range(n) if layer[e] > 1), key=lambda e: (layer[e], -e)) for layer in counts]
        both = [[2 if e == l else min(c, 1) for e, c in enumerate(layer)] for l, layer in zip(last, counts)]
        ranked = sorted(((both[l][e], c, -e, -l) for l, layer in enumerate(counts) for e, c in enumerate(layer)), reverse=True)
        want = "%.1f%% of the routing profile's picks" % (100 * sum(x[1] for x in ranked[:6]) / sum(sum(layer) for layer in counts))
        line = share(dict(head, texts=2), counts, both)
        assert line.endswith(want) and line != first, "profile versions: the experts most texts pick have no slots first (%s, not %s)" % (line, want)
    over = [[min(c, 1) + 1 if c else 0 for c in layer] for layer in counts]
    none = [[0] * n for _ in counts]
    for what, profile, said in (("a later version", (dict(head, version=3), counts, seen), "version 3"), ("no texts", (dict(head, texts=0), counts, seen), "names no texts"),
                                ("a missing block", (head, counts), "version.routes"), ("other expert counts", (dict(head, experts=n - 1), [c[1:] for c in counts], [c[1:] for c in seen]), "experts"),
                                ("more texts than there are", (head, counts, over), "texts for"), ("picks of no text", (head, counts, none), "texts for")):
        write_profile(path, *profile)
        run = common.run_process(args, cache="f32")
        assert run.returncode != 0 and said in run.stderr.decode("utf-8", "replace"), "profile versions: %s was taken (%s)" % (what, run.stderr.decode("utf-8", "replace")[-300:])
    print("moe: routing profiles of versions 1 and 2 place their experts, by texts first, six wrong ones are refused, and a prompt in two passes is one request  [ok]")


def check_expert_homes(directory, devices):
    """With a routing profile the cached layers' slots hold their most picked experts from the load: a layer with every expert in a slot runs as a layer on the device and not through the cache, and three slots a layer start with the profile's first.
    Each gives the logits and tokens of the experts all on the devices bit for bit; the model's own .routes is taken without a flag, another model's is passed over with a line beside it and refused by name."""
    model = write_model(os.path.join(directory, "homes-moe.gguf"), tensors(config=CACHE_CONFIG), config=CACHE_CONFIG, arch="qwen3moe")
    other = write_model(os.path.join(directory, "homes-other.gguf"), tensors(seed=13579, config=CACHE_CONFIG), config=CACHE_CONFIG, arch="qwen3moe")
    profile, wrong = os.path.join(directory, "homes.routes"), os.path.join(directory, "wrong.routes")
    for m, out in ((model, profile), (other, wrong)):
        made = common.run_process(["route-profile", m, TEXTS[-1], "--out", out], cache="f32")
        assert made.returncode == 0, "expert homes: " + made.stderr.decode("utf-8", "replace")
    head, counts, seen = read_profile(profile)
    expert, n = 3 * 64 * 16 * 4, CACHE_CONFIG["expert_count"]

    def lines(p, start):
        return [line for line in p.stderr.decode("utf-8", "replace").splitlines() if line.startswith(start)]

    for args in (["logits", model, TEXTS[-1], "--top", "257"], ["generate", model, TEXTS[0], "-n", "12", "--temp", "0"]):
        # Both runs are verbose, so generate's ids line is compared too; the timing, KV size and passes-ahead lines are not.
        plain = common.run_process(args + ["--verbose"], cache="f32")
        assert plain.returncode == 0, "expert homes: " + plain.stderr.decode("utf-8", "replace")
        untimed = [line for line in plain.stdout.split(b"\n") if not line.startswith((b"pp:", b"tg:", b"kv:", b"ahead:"))]
        for slots, extra in ((n, []), (3, ["--expert-cache", str(2 * 3 * expert)])):
            homed = common.run_process(args + ["--cpu-moe", "--expert-profile", profile, "--verbose"] + extra, cache="f32")
            assert homed.returncode == 0, "expert homes: " + homed.stderr.decode("utf-8", "replace")
            assert [line for line in homed.stdout.split(b"\n") if not line.startswith((b"pp:", b"tg:", b"kv:", b"ahead:"))] == untimed, \
                "expert homes: %s with %d slots a layer differs from the experts all on the device" % (args[0], slots)
            # Over a layer split a device ranks its own layers' experts, so its slots may sit unevenly over them; every slot holds a home either way.
            placed = lines(homed, "expert homes: ")
            assert len(placed) == 1 and placed[0].startswith("expert homes: %d experts of 2 of those layers" % (2 * slots)), "expert homes: no line of %d homes (%s)" % (2 * slots, placed)
            total = cache_totals(homed.stderr.decode("utf-8", "replace").splitlines())
            if slots == n:
                assert placed[0].endswith("100.0% of the routing profile's picks") and total == [WHOLE_LAYERS], "expert homes: every expert has a home, yet the layers ran through the cache (%s)" % total
            else:
                assert int(total[0].split(", ")[1].split()[0]), "expert homes: no pick found its expert in a slot (%s)" % total[0]
                # The host's tier keeps every expert from the load where it has the room, the homes after the others, so a pull copies its expert from memory.
                # A direct load has every expert in memory already.
                tier = tier_counts(homed.stderr.decode("utf-8", "replace").splitlines())
                assert os.environ.get("LLMX_LOAD_MODE") == "direct" or tier and tier[1] == 2 * n and int(CACHE_PULLS.match(total[0]).group(2)), "expert homes: no pull of an expert the host keeps (%s; %s)" % (tier, total[0])
                if args[0] == "logits" and os.environ.get("LLMX_LOAD_MODE") != "direct":
                    # With five frames (tier_frame) for the ten experts without a home, the load fills five, the profile's most picked of them.
                    five = common.run_process(args + ["--cpu-moe", "--expert-profile", profile, "--verbose", "--expert-host", str(5 * tier_frame(model))] + extra, cache="f32")
                    assert five.returncode == 0, "expert homes: " + five.stderr.decode("utf-8", "replace")
                    assert [line for line in five.stdout.split(b"\n") if not line.startswith((b"pp:", b"tg:", b"kv:", b"ahead:"))] == untimed, "expert homes: logits with five frames warmed differ from the experts all on the device"
                    part = tier_counts(five.stderr.decode("utf-8", "replace").splitlines())
                    assert part and part[0] == 5 and part[1] == 5, "expert homes: room for five experts did not warm five from the profile (%s)" % (part,)
                if args[0] == "logits":
                    # The prompt picks every expert, and those in slots run first without a wave, so a layer's waves, of up to eight experts, bring only the others, a round of its slots at a time.
                    # A prompt's last step at a layer takes a round more only where that round has something left to bring, which a wave of eight leaves none of here (ExpertRing::plan).
                    held = [int(line.split(": ")[1].split()[0]) for line in lines(homed, "expert cache layer ")]
                    waves = int(next(part for part in total[0].split(", ") if part.endswith(" waves")).split()[0])
                    assert len(held) == 2 and waves == sum(-(-(n - s) // s) for s in held), "expert homes: %d waves for %s slots of %d experts a layer" % (waves, held, n)
                if devices == 1:
                    # One device ranks both layers' experts together: each layer's first, then the most picked of the rest, a tie to the earlier layer and expert.
                    ranked = sorted(((c, l, e) for l, layer in enumerate(counts) for e, c in enumerate(layer)), key=lambda x: -x[0])
                    first = [next(x for x in ranked if x[1] == l) for l in range(2)]
                    held = first + [x for x in ranked if x not in first][:2 * 3 - 2]
                    share = sum(x[0] for x in held) / sum(sum(layer) for layer in counts)
                    assert placed[0].endswith("%.1f%% of the routing profile's picks" % (100 * share)), "expert homes: three slots a layer hold other than the most picked (%s)" % placed[0]
            print("moe: expert homes %s with %d slots a layer identical to the experts on the device; %s  [ok]" % (args[0], slots, placed[0]))
    check_profile_versions(directory, model, head, counts, seen, devices)
    args = ["logits", model, TEXTS[-1], "--top", "257", "--cpu-moe"]
    with open(profile, "rb") as src, open(model + ".routes", "wb") as dst:
        dst.write(src.read())
    own = common.run_process(args + ["--verbose"], cache="f32")
    assert own.returncode == 0 and lines(own, "expert homes: "), "expert homes: the model's own .routes was not taken"
    with open(wrong, "rb") as src, open(model + ".routes", "wb") as dst:
        dst.write(src.read())
    passed, whole = common.run_process(args + ["--verbose"], cache="f32"), None
    os.remove(model + ".routes")
    whole = common.run_process(args, cache="f32")
    assert passed.returncode == 0 and whole.returncode == 0 and passed.stdout == whole.stdout, "expert homes: another model's .routes changed the result"
    assert not any("routing profile's picks" in line for line in lines(passed, "expert homes: ")) and any("other routers" in line and "placed without it" in line for line in lines(passed, "route profile ")), \
        "expert homes: another model's .routes was not passed over with its line"
    refused = common.run_process(args + ["--expert-profile", wrong], cache="f32")
    assert refused.returncode != 0 and b"other routers" in refused.stderr, "expert homes: --expert-profile took another model's profile"
    refused = common.run_process(args + ["--route-head", model], cache="f32")
    assert refused.returncode != 0 and b"route head" in refused.stderr and b"expert tier" not in refused.stderr, "route head: refused for want of slots, which the experts on the CPU take by default: " + refused.stderr.decode("utf-8", "replace")
    print("moe: the model's own .routes taken, another model's passed over beside it and refused by name  [ok]")


# Routing every token to all 64 experts makes each of 17 routed layers fill its one cache slot 64 times in the same prompt pass.
WRAP_CONFIG = dict(CACHE_CONFIG, block_count=18, expert_count=64, expert_used_count=64)


def check_expert_cache_wrap(directory, device):
    """A prompt whose cached waves outnumber the tickets in flight gives the logits of the experts all on the device: the ring's reader waits on tickets whose event slots the recording thread reuses."""
    model = write_model(os.path.join(directory, "wrap-moe.gguf"), tensors(config=WRAP_CONFIG), config=WRAP_CONFIG, arch="qwen3moe")
    args = ["logits", model, "ab", "--top", "257", "--device", device]
    plain = common.run_process(args, cache="f32", timeout=300)
    cache = common.run_process(args + ["--cpu-moe", "--expert-cache", str(17 * 3 * 64 * 16 * 4)], cache="f32", timeout=300)
    assert plain.returncode == 0 and cache.returncode == 0, "expert cache wrap: " + (plain.stderr + cache.stderr).decode("utf-8", "replace")
    assert plain.stdout == cache.stdout, "expert cache wrap: the logits differ from the experts all on the device"
    counts = cache_totals(cache.stderr.decode("utf-8", "replace").splitlines())
    waves = int(counts[0].split(" waves")[0].rsplit(", ", 1)[1]) if counts else 0
    assert waves > 1024, "expert cache wrap: %d waves, not past the tickets in flight (%s)" % (waves, counts)
    print("moe: --expert-cache logits with %d waves in a pass identical to the experts on the device  [ok]" % waves)


def run():
    if common.f32_cache_skip("moe") or common.tensor_width_skip("moe"):
        return common.SKIPPED
    with open(os.path.join(os.path.dirname(__file__), "data", "baseline_moe.json"), encoding="utf-8") as f:
        golden = json.load(f)
    assert golden["config"] == CONFIG and golden["dense_layers"] == list(DENSE_LAYERS), "MoE fixture config changed"
    weights = tensors()
    assert weight_hash(weights) == golden["weights_sha256"], "MoE fixture weights changed"
    # On a device the experts also run on the CPU beside it, the first routed layer's alone and all of them; with several devices listed the split places whole layers instead.
    # Streamed, the host's layers run on the device with their experts copied there, for every prompt of two tokens or more (from 1, which streams what 2 does) and from 4 only the longer ones.
    device = os.environ.get("LLMX_DEVICE", "cpu")
    placements = [[]] + ([["--n-cpu-moe", "1", "--moe-stream-from", "0"], ["--cpu-moe", "--moe-stream-from", "0"],
                          ["--cpu-moe", "--moe-stream-from", "1"], ["--n-cpu-moe", "1", "--moe-stream-from", "4"]]
                         if device != "cpu" and "," not in device else [])
    with tempfile.TemporaryDirectory(prefix="llmx_moe_") as directory:
        model = write_model(os.path.join(directory, "tiny-moe.gguf"), weights, config=CONFIG, arch="qwen3moe")
        worst, _ = common.check_hf_fixture("MoE", model, golden["cases"], golden["perplexity"], TEXTS[-1],
                                           (1, 2, 3, 5, 16), placements)
        common.check_drafts("MoE", model)
        check_route_profile(directory)
        check_route_profile_spares(directory)
        if all(d.startswith(("vulkan", "rocm", "cuda")) for d in device.split(",")):
            if check_expert_cache(directory, len(device.split(","))):
                check_expert_homes(directory, len(device.split(",")))
                check_expert_cache_wrap(directory, device.split(",")[0])
                if len(device.split(",")) == 2:
                    check_group_expert_cache(directory)
    print("moe: all 257 logits vs HF over routed and dense layers, batch widths, threads, expert placement and PPL; max error %.8f  [ok]" % worst)
    with open(os.path.join(os.path.dirname(__file__), "data", "baseline_moe_q8.json"), encoding="utf-8") as f:
        golden = json.load(f)
    with tempfile.TemporaryDirectory(prefix="llmx_moe_q8_") as directory:
        check_q8(directory, golden)
    return True


if __name__ == "__main__":
    run()
