import contextlib
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
import unittest.mock
from unittest.mock import patch

import baseline
import baseline_mxfp4
import baseline_8b as consumer
import baseline_qwen35
import threads
import baseline_layered as layered
import common


class LongContextConsumer(unittest.TestCase):
    def test_hf_depth_top1_boundary_and_membership(self):
        for gap, second in ((0.0, "accepted-tie"), (math.nextafter(0.1, 0.0), "accepted-tie"),
                            (0.1, "accepted-tie"), (math.nextafter(0.1, math.inf), "miss"),
                            (0.0041847229, "accepted-tie"), (0.6943979263, "miss")):
            with self.subTest(gap=gap):
                self.assertEqual(common.hf_depth_top1(7, [7, 8], [gap, 0.0]), ("exact", gap))
                self.assertEqual(common.hf_depth_top1(8, [7, 8], [gap, 0.0]), (second, gap))
                self.assertEqual(common.hf_depth_top1(9, [7, 8], [gap, 0.0]), ("miss", gap))
        # The depth allowance neither borrows the top-five margin nor changes the short-fixture bounds.
        with patch.object(common, "TOP5_TIE_MARGIN", 1.0):
            self.assertEqual(common.hf_depth_top1(8, [7, 8], [0.2, 0.0]), ("miss", 0.2))
        self.assertEqual(common.hf_bounds("f32", [["f32"]]), {"logit": 2e-5, "nll": 1e-5})

    def test_hf_depth_top1_refuses_malformed_rows(self):
        cases = [(True, [7, 8], [1.0, 0.0]), (-1, [7, 8], [1.0, 0.0]),
                 (7, [7], [1.0]), (7, [7, 7], [1.0, 0.0]), (7, [7, 8], [1.0]),
                 (7, [7, False], [1.0, 0.0]), (7, [7, -1], [1.0, 0.0]),
                 (7, [7, 8], [0.0, 1.0]), (7, [7, 8], [math.nan, 0.0]),
                 (7, [7, 8], [math.inf, 0.0]), (7, [7, 8], [1e308, -1e308])]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(ValueError):
                common.hf_depth_top1(*args)

    def test_dtype_reaches_generation_and_both_scoring_passes(self):
        spec = importlib.util.spec_from_file_location("llmx_long_context", Path(common.ROOT) / "tools/long_context_check.py")
        tool = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tool)
        result = dict(ids=[7], prompt_tokens=16384, tokens=1, finish="length", wall_s=0, sha256="0" * 64)
        for cli in (False, True):
            for dtype in (None, "auto", "f16", "bf16", "f32"):
                with self.subTest(cli=cli, dtype=dtype), contextlib.ExitStack() as stack:
                    argv = ["long_context_check.py", "--exe", "llmx", "--model", "model.gguf",
                            "--device", "vulkan:0", "--threads", "3"]
                    if cli:
                        argv.append("--cli")
                    if dtype:
                        argv += ["--dtype", dtype]
                    stack.enter_context(patch.object(sys, "argv", argv))
                    stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                    start = stack.enter_context(patch.object(tool, "serve", return_value=(None, 1234, None)))
                    stop = stack.enter_context(patch.object(common, "stop_server"))
                    stack.enter_context(patch.object(tool, "build_prompt", return_value=(16384, "prompt")))
                    sizing = stack.enter_context(patch.object(tool, "build_prompt_cli", return_value=(16384, "prompt")))
                    generate = stack.enter_context(patch.object(tool, "generate_cli", return_value=result))
                    stack.enter_context(patch.object(tool, "run_once", return_value=result))
                    scoring = stack.enter_context(patch.object(tool, "baseline_logits", return_value=[(16383, [(7, 2.0), (8, 1.0)])]))
                    self.assertEqual(tool.main(), 0)
                    expected = ["--dtype", dtype or "auto", "--threads", "3"]
                    active = generate if cli else start
                    self.assertEqual(active.call_count, 2)
                    for call in active.call_args_list:
                        self.assertEqual(call.args[-1], expected)
                    self.assertEqual(scoring.call_count, 2)
                    self.assertEqual([call.args[2] for call in scoring.call_args_list], ["vulkan:0", "cpu"])
                    for call in scoring.call_args_list:
                        self.assertEqual(call.args[-1], expected)
                    if cli:
                        self.assertEqual(sizing.call_args.args[-1], expected)
                        start.assert_not_called()
                    else:
                        self.assertEqual(stop.call_count, 2)
                        generate.assert_not_called()


class ChatDepthConsumer(unittest.TestCase):
    """The two steps that make a 16k chat input: tools/chat_depth_input.py's prompt and the rule by which tools/chat_depth_reply.py takes a reply."""
    require_jinja2 = False

    def setUp(self):
        with patch.object(sys, "path", [str(Path(common.ROOT) / "tools"), *sys.path]):
            import chat_depth_input
            import chat_depth_reply
        self.input, self.reply = chat_depth_input, chat_depth_reply

    def test_prompt_ends_at_the_last_assistant_header(self):
        class Words:
            def text(self, messages):
                return " ".join("[%s] %s" % (m["role"], m["content"]) for m in messages) + " </s>"

            def ids(self, text):
                return [sum(map(ord, word)) for word in text.split()]

        def thread(i, words):
            return "t%d" % i, [{"role": "user", "content": "q%d" % i}, {"role": "assistant", "content": " ".join("w%d_%d" % (i, k) for k in range(words))}]

        found = [thread(i, 1000 if i == 3 else 300) for i in range(80)]
        ids, trees = self.input.build(Words(), found, 0)
        self.assertEqual(ids[-1], Words().ids("[assistant]")[0])
        self.assertEqual(trees[-1], "t3")
        self.assertTrue(self.input.TOKENS - 1000 <= len(ids) <= self.input.TOKENS - self.input.SCORED - self.input.LEAD)

    def need_jinja2(self):
        """Skips a check that renders a template where jinja2 is not installed, or fails it under --require-tools."""
        if not importlib.util.find_spec("jinja2"):
            (self.fail if self.require_jinja2 else self.skipTest)("jinja2, which renders the prompt, is not installed")

    def test_missing_jinja2_is_a_skip_only_where_it_is_not_required(self):
        with patch.object(importlib.util, "find_spec", return_value=None):
            for required, outcome in ((False, unittest.SkipTest), (True, AssertionError)):
                with patch.object(ChatDepthConsumer, "require_jinja2", required), self.assertRaisesRegex(outcome, "jinja2"):
                    self.need_jinja2()

    def test_prompt_renders_the_generation_tag(self):
        """Qwen4's template marks the assistant's text with it; the expected text is what Transformers 5.26.0.dev0 renders."""
        self.need_jinja2()
        template = ("{{ bos_token }}{% for m in messages %}{% set mark = 'out' %}[{{ m.role }}]"
                    "{% if m.role == 'assistant' %} {%- generation %}\n{% set mark = 'in' %} {{ m.content }}{{ eos_token }}{{ mark }}{%- endgeneration %}\n{% else %}{{ m.content }}{% endif %}<{{ mark }}>{% endfor %}")
        metadata = {"tokenizer.chat_template": (8, template), "tokenizer.ggml.tokens": (9, (8, ["<s>", "</s>"])),
                    "tokenizer.ggml.bos_token_id": (4, 0), "tokenizer.ggml.eos_token_id": (4, 1)}
        with patch.object(self.input.spec_decode, "GGUF", return_value=unittest.mock.Mock(metadata=metadata)):
            text = self.input.Renderer("model.gguf", "llmx").text([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "a < b"}])
        self.assertEqual(text, "<s>[user]hi<out>[assistant] a < b</s>in<out>")

    def test_unfit_replies(self):
        prompt, whole = list(range(1000, 1400)), list(range(2000, 2648))
        unfit = lambda reply: self.reply.unfit(prompt + reply, len(prompt), {7}, len(prompt) + len(whole))
        self.assertIsNone(unfit(whole))
        self.assertIn("ended early, after 647", unfit(whole[:-1]))
        self.assertIn("control token 7", unfit(whole[:-1] + [7]))
        self.assertIn("scored ids are repeated", unfit(whole[:300] + [5] * 348))
        self.assertIn("scored ids are repeated", unfit(whole[:248] + prompt))
        # A run of n equal ids repeats n - 8 times, and 96 of 128 are still allowed.
        self.assertIsNone(unfit(whole[:200] + [5] * 104 + whole[304:]))
        self.assertIn("97 of 128", unfit(whole[:200] + [5] * 105 + whole[305:]))
        self.assertIn("of 128", unfit([5] * 110 + whole[110:]))

    def test_first_fit_seed_is_taken(self):
        import random
        prompt, tokens, stop = [1, 2, 3], 203, 0

        def run(known=lambda seed: None):
            kept, started = [], []

            def drawer(seed):
                started.append(seed)
                source = random.Random(seed)
                return lambda row: stop if seed == 0 and row == 40 else 5 if seed == 1 else source.randrange(10, 10**6)

            def stepper():
                count = [0]

                def step(token):
                    count[0] += 1
                    return count[0]
                return step
            seed, ids = self.reply.first_fit(prompt, 0, stepper, drawer, stop, set(), known, lambda *a: kept.append(a), tokens)
            return seed, ids, kept, started

        with patch.object(self.reply, "SCORED", 100):
            seed, ids, kept, started = run()
            self.assertEqual((seed, len(ids), started), (2, tokens, [0, 1, 2]))
            self.assertEqual([why and why.split(",")[0] for _, _, why in kept], ["ended early", "100 of the 100 scored ids are repeated", None])
            self.assertEqual(len(kept[0][1]), 43)
            self.assertEqual(run()[1], ids)
            again = run(lambda seed: kept[seed][1] if seed < 2 else None)
            self.assertEqual((again[1], again[3]), (ids, [2]))
            self.assertEqual(run(lambda seed: prompt)[:2], (None, None))


class DepthGateConsumer(unittest.TestCase):
    """tools/depth_gate.py on the committed 16k records, whose limits it derives again, and on a tiny record of four rows over a vocabulary of three."""

    RECORDS = ("qwen4-35b-a3b-16k-depth-20261211", "qwen4-35b-a3b-16k-chat-depth-20261225")

    def setUp(self):
        with patch.object(sys, "path", [str(Path(common.ROOT) / "tools"), *sys.path]):
            import depth_gate
        self.tool = depth_gate
        self.directory = tempfile.TemporaryDirectory(prefix="llmx_depth_")
        self.addCleanup(self.directory.cleanup)

    def test_committed_limits_follow_their_arms(self):
        for name in self.RECORDS:
            base = Path(common.ROOT) / "docs/benchmarks" / name
            record = json.loads((base / "record.json").read_text(encoding="utf-8"))
            for entry in record["inputs"].values():
                ids = [int(i) for i in (base / entry["file"]).read_text(encoding="utf-8").split()]
                self.assertEqual((hashlib.sha256(json.dumps(ids).encode()).hexdigest(), len(ids)), (entry["sha256"], entry["tokens"]))
            first = next(iter(record["inputs"]))
            for file, entry in record["files"].items():
                arms = json.loads((base / entry["arms"]).read_text(encoding="utf-8"))
                reference = arms["canonical"]
                self.assertEqual(reference["first_row"] + len(reference["top_ids"]), len(ids))
                for path in entry["paths"].values():
                    derived = self.tool.limits([(reference, arms[a]) for a in path["arms"]])
                    self.assertEqual(derived, {**path["limits"], **path.get("superseded", {}), **path.get("not_judged", {})})
                    if "mean" not in path:
                        continue
                    # The mean over every target is never judged above the limit it replaces, which only the first input has.
                    self.assertEqual(list(path["mean"]), list(record["inputs"]))
                    means = json.loads((base / path.get("mean_arms", record.get("mean_arms"))).read_text(encoding="utf-8"))
                    for name, held in path["mean"].items():
                        derived = self.tool.mean_limit(means[file][name], record["inputs"][name]["tokens"] - 1)["limit"]
                        cap = path.get("superseded", {}).get("abs_mean_e", derived) if name == first else derived
                        self.assertEqual(min(derived, cap), held["limit"])

    def test_tile_path_has_limits_of_its_own(self):
        base = Path(common.ROOT) / "docs/benchmarks" / self.RECORDS[0]
        record = json.loads((base / "record.json").read_text(encoding="utf-8"))
        for name, entry in record["files"].items():
            paths = entry["paths"]
            witness = lambda *devices: "matrix-paths: " + json.dumps({"dtype": "f16", "devices": [list(d) for d in devices], "cache": {"k": "f16", "v": "f16"}}) + "\n"
            tile = ("f32", "f16-mma")
            for devices in ((tile,), (tile, tile)):
                self.assertEqual(self.tool.choose(record, name, witness(*devices)), ("f16-mma", paths["f16-mma"]))
            self.assertEqual(self.tool.choose(record, name, witness(("f32", "block-int16")))[0], "default")
            # A device without the tile and one with a further path are held by no limit of the tile's.
            for devices in ((tile, ("f32",)), (tile + ("block-int16",),)):
                with self.assertRaisesRegex(SystemExit, "no limits hold"):
                    self.tool.choose(record, name, witness(*devices))

    def test_limits_hold_runs_of_their_dtype_and_cache_alone(self):
        """A run at f16 whose products all took float32, or one that keeps either of K and V in another type or names neither, has none of the float32 path's limits."""
        benchmarks = Path(common.ROOT) / "docs/benchmarks"
        records = [benchmarks / name / "record.json" for name in self.RECORDS] + sorted((benchmarks / "nemochonk-nano-16k-depth-20261224").glob("record-*.json"))
        for path in records:
            record = json.loads(path.read_text(encoding="utf-8"))
            for name, entry in record["files"].items():
                for limits in entry["paths"].values():
                    self.assertIn(limits.get("dtype"), ("f32", "f16"))
                    self.assertIn(limits.get("cache"), ("f32", "f16"))
                if "f32" not in entry["paths"]:
                    continue
                line = lambda dtype, *cache: "matrix-paths: " + json.dumps({"dtype": dtype, "devices": [["f32"], ["f32"]], **({"cache": dict(zip("kv", cache))} if cache else {})}) + "\n"
                self.assertEqual(self.tool.choose(record, name, line("f32", "f32", "f32"))[0], "f32")
                for other in (("f16", "f32", "f32"), ("f32", "f16", "f16"), ("f32", "f16", "f32"), ("f32", "f32", "f16"), ("f32",)):
                    with self.assertRaisesRegex(SystemExit, "no limits hold"):
                        self.tool.choose(record, name, line(*other))

    def test_committed_image_limits_follow_their_arms(self):
        base = Path(common.ROOT) / "docs/benchmarks/qwen4-35b-a3b-image-f16-budget-20261218"
        record = json.loads((base / "record.json").read_text(encoding="utf-8"))
        self.assertTrue(record["rows_per_input"])
        arms = json.loads((base / record["files"]["q8_0"]["arms"]).read_text(encoding="utf-8"))
        self.assertEqual(list(arms["canonical"]), list(record["inputs"]))
        for name, entry in record["inputs"].items():
            ids = [int(i) for i in (base / entry["file"]).read_text(encoding="utf-8").split()]
            rest = [int(i) for i in (base / entry["rest"]).read_text(encoding="utf-8").split()]
            self.assertEqual((hashlib.sha256(json.dumps(ids).encode()).hexdigest(), len(ids)), (entry["sha256"], entry["tokens"]))
            self.assertEqual(hashlib.sha256((base / entry["image"]).read_bytes()).hexdigest(), entry["image_sha256"])
            # The run reads the first turn through --chat and the rest through --then-ids; the scored rows start after the image's last row.
            self.assertEqual(ids[-len(rest):], rest)
            self.assertEqual(arms["canonical"][name]["first_row"] + len(arms["canonical"][name]["top_ids"]), len(ids))
        path = record["files"]["q8_0"]["paths"]["default"]
        self.assertEqual(self.tool.limits([(arms["canonical"][n], arms["rounded"][n]) for n in record["inputs"]]), path["limits"])

    def test_committed_nano_limits_follow_their_arms(self):
        base = Path(common.ROOT) / "docs/benchmarks/nemochonk-nano-16k-depth-20261224"
        records = {path.name: json.loads(path.read_text(encoding="utf-8")) for path in base.glob("record-*.json")}
        self.assertEqual(set(records), {"record-raw16k.json", "record-chatS0.json"})
        for record in records.values():
            (name, entry), = record["inputs"].items()
            ids = [int(i) for i in (base / entry["file"]).read_text(encoding="utf-8").split()]
            self.assertEqual((hashlib.sha256(json.dumps(ids).encode()).hexdigest(), len(ids)), (entry["sha256"], entry["tokens"]))
            held = record["files"]["mxfp4"]
            arms = json.loads((base / held["arms"]).read_text(encoding="utf-8"))
            reference = arms["canonical"][name]
            self.assertEqual(reference["first_row"] + len(reference["top_ids"]), len(ids))
            # Each path has three arms of its own, and its limits are twice the largest of them.
            self.assertEqual({path: len(set(limits["arms"])) for path, limits in held["paths"].items()}, {"f32": 3, "f16": 3, "f16-kv": 3})
            for limits in held["paths"].values():
                self.assertEqual(self.tool.limits([(reference, arms["arms"][a]) for a in limits["arms"]]), limits["limits"])
            # Vulkan reads the BF16 file's prompt in float32 products alone and keeps K and V in binary16, and that line gets the limits of its own arms.
            line = "matrix-paths: " + json.dumps({"dtype": "f16", "cache": {"k": "f16", "v": "f16"}, "devices": [["f32"], ["f32"]]}) + "\n"
            self.assertEqual(self.tool.choose(record, "mxfp4", line)[0], "f16-kv")

    def test_committed_nano_q8_limits_follow_their_arms(self):
        base = Path(common.ROOT) / "docs/benchmarks/nemochonk-nano-q8-16k-depth-20261229"
        records = {path.name: json.loads(path.read_text(encoding="utf-8")) for path in base.glob("record-*.json")}
        self.assertEqual(set(records), {"record-raw16k.json", "record-q8S0.json"})
        for record in records.values():
            (name, entry), = record["inputs"].items()
            ids = [int(i) for i in (base / entry["file"]).read_text(encoding="utf-8").split()]
            self.assertEqual((hashlib.sha256(json.dumps(ids).encode()).hexdigest(), len(ids)), (entry["sha256"], entry["tokens"]))
            held = record["files"]["q8_0"]
            arms = json.loads((base / held["arms"]).read_text(encoding="utf-8"))
            reference = arms["canonical"][name]
            self.assertEqual(reference["first_row"] + len(reference["top_ids"]), len(ids))
            self.assertEqual({path: len(set(limits["arms"])) for path, limits in held["paths"].items()}, {"f32": 3, "f16": 3, "f16-mma": 3})
            for limits in held["paths"].values():
                self.assertEqual(self.tool.limits([(reference, arms["arms"][a]) for a in limits["arms"]]), limits["limits"])

    def test_committed_nano_int8_limits_follow_their_arms(self):
        base = Path(common.ROOT) / "docs/benchmarks/nemochonk-nano-16k-depth-20261224"
        arms = json.loads((base / "arms-int8.json").read_text(encoding="utf-8"))["inputs"]
        held = json.loads((base / "limits-int8.json").read_text(encoding="utf-8"))
        self.assertEqual({name: entry["fit"] for name, entry in held.items()}, {"raw16k": True, "chatS0": True, "chat1": False})
        self.assertEqual(set(arms), {"raw16k", "chatS0"})
        for name, rounded in arms.items():
            self.assertEqual(set(rounded), {"8g32", "8h32", "8r32"})
            whole = held[name]["reference"]
            old = json.loads((base / f"arms-{name}.json").read_text(encoding="utf-8"))["canonical"][name]
            reference = {"top_ids": [x[:2] for x in whole["top_ids"]], "top_logits": [x[:2] for x in whole["top_logits"]], "nll": whole["nll"]}
            self.assertEqual(reference, {key: old[key] for key in reference})
            gaps = [a - b for a, b in reference["top_logits"]]
            scores, rates, far = [], [], []
            for arm in rounded.values():
                moved = [x for x in arm["moved"] if x is not None]
                self.assertGreaterEqual(len(moved), 500)
                scores.append(self.tool.spread(reference, arm["top1"], arm["nll"]))
                rates.append(sum(sum(x >= gap for x in moved) / len(moved) / 2 for gap in gaps if gap > 0.1))
                far.append(max(moved))
            # The count is the larger of twice the largest arm and the smallest m with P(Poisson(r) > m) of at most 1%.
            m, term = 0, math.exp(-max(rates))
            total = term
            while 1 - total > 0.01:
                m += 1
                term *= max(rates) / m
                total += term
            limits = {"misses": max(2 * max(s["misses"] for s in scores), m), "rms_e": 2 * max(s["rms_e"] for s in scores),
                      "abs_mean_e": max(2 * max(s["abs_mean_e"] for s in scores), 2.58 * max(s["standard_error"] for s in scores))}
            self.assertEqual(set(limits), set(held[name]["limits"]))
            for metric, value in limits.items():
                self.assertAlmostEqual(value, held[name]["limits"][metric], places=9)
            self.assertAlmostEqual(max(far), held[name]["moved_max"], places=9)

    def test_committed_nano_runs_pass_their_limits(self):
        base = Path(common.ROOT) / "docs/benchmarks/nemochonk-nano-16k-depth-20261224"
        for name in ("raw16k", "chatS0"):
            paths = json.loads((base / f"record-{name}.json").read_text(encoding="utf-8"))["files"]["mxfp4"]["paths"]
            reference = json.loads((base / f"arms-{name}.json").read_text(encoding="utf-8"))["canonical"][name]
            runs = json.loads((base / f"runs-{name}.json").read_text(encoding="utf-8"))["runs"]
            self.assertEqual(sorted((run["tensor_width"], run["path"]) for run in runs.values()), [(1, "f16"), (1, "f32"), (4, "f16"), (4, "f32")])
            for label, run in runs.items():
                with self.subTest(input=name, run=label):
                    held = paths[run["path"]]
                    self.assertEqual(run["witness"], [held["witness"]] * 4)
                    self.assertEqual(run["fallbacks"], [{}] * 4)
                    scores = self.tool.spread(reference, run["top1"], run["nll"])
                    self.assertEqual(set(scores), set(run["scores"]))
                    for metric, value in scores.items():
                        self.assertAlmostEqual(value, run["scores"][metric], places=12)
                    for metric in self.tool.METRICS:
                        self.assertLessEqual(scores[metric], held["limits"][metric])

    def test_committed_nano_r9700_runs_pass_their_limits(self):
        for folder, file, inputs, labels in (("nemochonk-nano-16k-depth-20261224", "mxfp4", ("raw16k", "chatS0"), {"vk1", "vk2"}), ("nemochonk-nano-q8-16k-depth-20261229", "q8_0", ("raw16k", "q8S0"), {"vk1", "vk2", "roc1"})):
            base = Path(common.ROOT) / "docs/benchmarks" / folder
            for name in inputs:
                paths = json.loads((base / f"record-{name}.json").read_text(encoding="utf-8"))["files"][file]["paths"]
                reference = json.loads((base / f"arms-{name}.json").read_text(encoding="utf-8"))["canonical"][name]
                runs = json.loads((base / f"runs-r9700-{name}.json").read_text(encoding="utf-8"))["runs"]
                self.assertEqual(set(runs), labels)
                for label, run in runs.items():
                    with self.subTest(file=file, input=name, run=label):
                        held = paths[run["path"]]
                        self.assertEqual(run["witness"], [held["witness"]] * 2)
                        self.assertEqual(run["cache"], {"k": held["cache"], "v": held["cache"]})
                        scores = self.tool.spread(reference, run["top1"], run["nll"])
                        self.assertEqual(set(scores), set(run["scores"]))
                        for metric, value in scores.items():
                            self.assertAlmostEqual(value, run["scores"][metric], places=12)
                        for metric in self.tool.METRICS:
                            self.assertLessEqual(scores[metric], held["limits"][metric])

    def test_record_rows_per_input(self):
        ids = [0, 1, 2, 0, 1, 2, 0, 1]
        canonical = {"first_row": 4, "vocab": 3, "top_ids": [[0, 1]] * 4, "top_logits": [[2.0, 1.0]] * 4, "nll": [1.0986122886681098] * 4}
        other = {**canonical, "top_ids": [[1, 0]] * 4}
        self.write("ids.txt", " ".join(map(str, ids)))
        self.write("arms.json", {"canonical": {"a": canonical, "b": other}})
        entry = {"file": "ids.txt", "sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(), "tokens": 8}
        paths = {"default": {"dtype": "f16", "cache": "f16", "witness": ["f32", "block-int16"], "limits": {"misses": 1, "rms_e": 0.5, "abs_mean_e": 0.25}}}
        rows = self.write("rows.txt", "tokens: 8\n" + "".join("%d 0 0.0 1 0.0 2 0.0\n" % p for p in range(3, 8)))
        log = self.write("run.err", 'matrix-paths: {"dtype":"f16","devices":[["f32","block-int16"]],"cache":{"k":"f16","v":"f16"}}\n')

        def gate(name, each=True):
            record = self.write("record.json", {"rows_per_input": each, "inputs": {"a": entry, "b": entry}, "files": {"tiny": {"arms": "arms.json", "paths": paths}}})
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                status = self.tool.main(["--record", record, "--file", "tiny", "--rows", rows, "--log", log, "--input", name])
            return status, json.loads(out.getvalue())

        # Each input is held against its own canonical arm: a tie to id 0 matches a, and on b every row's first choice is missed.
        self.assertEqual(gate("a")[0], 0)
        status, report = gate("b")
        self.assertEqual((status, report["input"], report["run"]["misses"], report["over"]), (1, "b", 4, ["misses"]))
        with self.assertRaisesRegex(SystemExit, "--rows holds for a, b"):
            gate("c")
        with self.assertRaisesRegex(SystemExit, "--rows holds for a and"):
            gate("b", each=False)

    def write(self, name, value):
        path = Path(self.directory.name) / name
        path.write_text(value if isinstance(value, str) else json.dumps(value), encoding="utf-8")
        return str(path)

    def gate(self, logits, devices=(("f32", "block-int16"),), positions=range(3, 8)):
        """The tool's status and report for one run over ids 0 to 2 whose prediction rows 3 to 7 hold `logits` per position."""
        ids = [0, 1, 2, 0, 1, 2, 0, 1]
        canonical = {"first_row": 4, "vocab": 3, "top_ids": [[0, 1]] * 4, "top_logits": [[2.0, 1.95], [2.0, 1.0], [2.0, 1.0], [2.0, 1.0]],
                     "nll": [1.0986122886681098] * 4}
        limits = {"misses": 1, "rms_e": 0.5, "abs_mean_e": 0.25}
        self.write("ids.txt", " ".join(map(str, ids)))
        self.write("arms.json", {"canonical": canonical})
        record = self.write("record.json", {"inputs": {"ids": {"file": "ids.txt", "sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(), "tokens": 8}},
                                            "files": {"tiny": {"arms": "arms.json", "paths": {"default": {"dtype": "f16", "cache": "f16", "witness": ["f32", "block-int16"], "limits": limits}}}}})
        rows = "tokens: 8\n" + "".join("%d %s\n" % (p, " ".join("%d %.6f" % pair for pair in logits.get(p, [(0, 0.0), (1, 0.0), (2, 0.0)]))) for p in positions)
        log = 'matrix-paths: {"dtype":"f16","devices":%s,"cache":{"k":"f16","v":"f16"}}\n' % json.dumps([list(d) for d in devices])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            status = self.tool.main(["--record", record, "--file", "tiny", "--rows", self.write("rows.txt", rows), "--log", self.write("run.err", log)])
        return status, json.loads(out.getvalue())

    def test_run_is_held_to_every_metric(self):
        status, report = self.gate({})
        self.assertEqual((status, report["over"], report["path"], report["run"]["misses"]), (0, [], "default", 0))
        self.assertAlmostEqual(report["run"]["rms_e"], 0.0)
        # Row 4's second choice is an accepted tie, row 5's a miss, and two misses pass the limit of one.
        second = [(1, 0.0), (0, 0.0), (2, 0.0)]
        status, report = self.gate({4: second, 5: second})
        self.assertEqual((status, report["run"]["accepted_ties"], report["run"]["misses"]), (0, 1, 1))
        status, report = self.gate({5: second, 6: second})
        self.assertEqual((status, report["over"]), (1, ["misses"]))
        # The target after row 3 is id 1: every target less likely by the same amount moves the mean and leaves the top-1.
        status, report = self.gate({3: [(0, 2.0), (2, 2.0), (1, 0.0)], 4: [(0, 2.0), (1, 2.0), (2, 0.0)]})
        self.assertEqual((status, report["over"]), (1, ["rms_e", "abs_mean_e"]))
        self.assertGreater(report["run"]["mean_e"], 0.25)

    def test_mean_limit_is_the_arm_and_three_standard_errors(self):
        # Two whole blocks of mean 0.5 and 1.5 and a half block: the half counts in the mean and not in the standard error, which is 0.5.
        found = self.tool.mean_limit([64.0, 192.0, 64.0], 320)
        self.assertEqual(found, {"mean_e": 1.0, "standard_error": 0.5, "limit": 2.5})
        with self.assertRaisesRegex(ValueError, "do not cover"):
            self.tool.mean_limit([64.0, 192.0], 320)

    def test_mean_run_is_held_to_its_input(self):
        held = {"a": {"canonical_mean_nll": 2.0, "limit": 0.25}, "b": {"canonical_mean_nll": 3.0, "limit": 0.5}}
        record = self.write("record.json", {"inputs": {"a": {"tokens": 8}, "b": {"tokens": 8}}, "files": {"tiny": {"paths": {
            "default": {"dtype": "f16", "cache": "f16", "witness": ["f32", "block-int16"], "mean": held}, "f32": {"dtype": "f32", "cache": "f32", "witness": ["f32"]}}}}})

        def gate(mean, name=None, devices='[["f32","block-int16"]]', scored=7, dtype="f16"):
            nll = self.write("nll.txt", "tokens: 8\nused tokens: 8\nscored tokens: %d\nchunks: 1\nmean NLL: %.9f\nperplexity: 1\n" % (scored, mean))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                status = self.tool.main(["--record", record, "--file", "tiny", "--nll", nll, "--log", self.write("run.err", 'matrix-paths: {"dtype":"%s","devices":%s,"cache":{"k":"%s","v":"%s"}}\n' % (dtype, devices, dtype, dtype)),
                                         *(["--input", name] if name else [])])
            return status, json.loads(out.getvalue())["over"]

        self.assertEqual(gate(2.25), (0, []))
        self.assertEqual(gate(1.7), (1, ["abs_mean_e"]))
        self.assertEqual(gate(2.5, "b"), (0, []))
        self.assertEqual(gate(2.25, "b"), (1, ["abs_mean_e"]))
        with self.assertRaisesRegex(ValueError, "one window of 7 targets"):
            gate(2.0, scored=6)
        with self.assertRaisesRegex(SystemExit, "no limit on the mean"):
            gate(2.0, devices='[["f32"]]', dtype="f32")
        with self.assertRaisesRegex(SystemExit, "--nll for a, b"):
            gate(2.0, "c")

    def test_refuses_other_paths_and_rows(self):
        for devices in ((("f32",),), (("f32", "block-int16"), ("f32",)), ()):
            with self.assertRaisesRegex(SystemExit, "no limits hold"):
                self.gate({}, devices)
        with self.assertRaisesRegex(ValueError, "prediction rows 3 to 7"):
            self.gate({}, positions=range(4, 8))
        with self.assertRaisesRegex(ValueError, "whole vocabulary"):
            self.gate({6: [(0, 0.0), (1, 0.0)]})


class IndexerProbeConsumer(unittest.TestCase):
    """tools/indexer_probe.py on a tiny record: one indexer cut within the floor at position 12 of layer 3, rows 10 to 19 scored."""

    def setUp(self):
        spec = importlib.util.spec_from_file_location("llmx_indexer_probe", Path(common.ROOT) / "tools/indexer_probe.py")
        self.tool = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.tool)
        self.directory = tempfile.TemporaryDirectory(prefix="llmx_probe_")
        self.addCleanup(self.directory.cleanup)

    def record(self, cuts=([3, 12, 1e-6, 4, 5],), top1=None, nll=None):
        ids = [100 + p for p in range(20)]
        top1 = top1 or {}
        return {"indexer_tie_check": "record", "input_ids": ids, "positions": list(range(10, 20)),
                "indexer_cuts": {"margin_floor": 2e-5, "tie_clear": not cuts, "cuts_within_floor": len(cuts), "within_floor": [list(c) for c in cuts]},
                "top_ids": [[top1.get(p, ids[p + 1] if p < 19 else 7), 9] for p in range(10, 20)],
                "top_logits": [[2.0, 1.0] for _ in range(10, 20)],
                "nll_target_positions": list(range(11, 20)), "nll": [(nll or {}).get(p, 0.25) for p in range(10, 19)]}

    def write(self, name, value):
        path = Path(self.directory.name) / name
        path.write_text(value if isinstance(value, str) else json.dumps(value), encoding="utf-8")
        return str(path)

    def probe(self, reference, *candidate, ok=False):
        out = Path(self.directory.name) / "report.json"
        if out.exists():
            out.unlink()
        argv = ["--reference", self.write("ref.json", reference), *candidate, "--output", str(out)]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(self.tool.main(argv), 0 if ok else 1)
        return json.loads(out.read_text(encoding="utf-8"))

    def test_llmx_misses_before_and_after_the_cut(self):
        reference = self.record()
        lines = ["tokens: 20"]
        for p in range(10, 20):
            top = reference["top_ids"][p - 10][0]
            lines.append("%d %d 3.0 %d 1.0" % ((p, 55, top) if p in (11, 15) else (p, top, 9)))
        report = self.probe(reference, "--llmx", self.write("llmx.txt", "\n".join(lines) + "\n"))
        rows = {row["position"]: row for row in report["rows"]}
        self.assertEqual(sorted(rows), [11, 15])
        self.assertEqual(report["unexplained"], [11])
        self.assertFalse(rows[11]["explained"])
        self.assertIsNone(rows[11]["cut"])
        self.assertTrue(rows[15]["explained"])
        self.assertEqual(rows[15]["reasons"], ["miss"])
        self.assertEqual(rows[15]["cut"], {"layer": 3, "position": 12, "gap": 1e-6, "status": "open", "arms": ["reference"]})
        self.assertEqual(report["cuts"]["open"], 1)
        # The cut's own row is at or before it.
        lines[3] = "12 55 3.0 %d 1.0" % reference["top_ids"][2][0]
        lines[2] = "11 %d 3.0 9 1.0" % reference["top_ids"][1][0]
        self.assertEqual(self.probe(reference, "--llmx", self.write("llmx.txt", "\n".join(lines) + "\n"), ok=True)["unexplained"], [])

    def test_hf_arm_parted_same_and_over_limit(self):
        reference = self.record()
        same = self.record(top1={15: 55}, nll={13: 1.5})
        report = self.probe(reference, "--hf-arm", self.write("arm.json", same), "--nll-limit", "0.5")
        rows = {row["position"]: row for row in report["rows"]}
        self.assertEqual(sorted(rows), [13, 15])
        self.assertEqual(rows[13]["reasons"], ["nll"])
        self.assertAlmostEqual(rows[13]["nll_diff"], 1.25)
        # Both arms kept block 4 and dropped block 5 at the cut, so it did not part them.
        self.assertEqual(report["cuts"]["same"], 1)
        self.assertEqual(report["unexplained"], [13, 15])
        parted = self.record(cuts=([3, 12, 3e-6, 5, 4],), top1={15: 55}, nll={13: 1.5})
        report = self.probe(reference, "--hf-arm", self.write("arm.json", parted), "--nll-limit", "0.5", ok=True)
        self.assertEqual(report["unexplained"], [])
        self.assertEqual({row["cut"]["status"] for row in report["rows"]}, {"parted"})
        # A cut only the second arm lists is open, since the reference's pick there is not recorded.
        other = self.record(cuts=([7, 14, 1e-5, 2, 3],), top1={15: 55})
        report = self.probe(reference, "--hf-arm", self.write("arm.json", other), ok=True)
        self.assertEqual(report["unexplained"], [])
        self.assertEqual(report["rows"][0]["cut"], {"layer": 7, "position": 14, "gap": 1e-5, "status": "open", "arms": ["candidate"]})
        self.assertEqual(report["first_parting"], {"layer": 3, "position": 12, "gap": 1e-6, "status": "open", "arms": ["reference"]})

    def test_refusals(self):
        reference = self.record()
        good = self.write("arm.json", self.record())
        cases = [(dict(reference, indexer_tie_check="refuse"), "--indexer-ties record"),
                 (self.record(cuts=([3, 0, 0, 1e-6],)), "query position"),
                 (dict(reference, indexer_cuts=None), "--indexer-ties record")]
        for document, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(SystemExit, message):
                self.probe(document, "--hf-arm", good)
        with self.assertRaisesRegex(SystemExit, "input ids"):
            self.probe(reference, "--hf-arm", self.write("arm.json", dict(self.record(), input_ids=[1] * 20)))
        with self.assertRaisesRegex(SystemExit, "no row at position 19"):
            self.probe(reference, "--llmx", self.write("llmx.txt", "tokens: 20\n" + "".join("%d 1 2.0 2 1.0\n" % p for p in range(10, 19))))
        with self.assertRaisesRegex(SystemExit, "target"):
            self.probe(reference, "--llmx", self.write("llmx.txt", "".join("%d 1 2.0 2 1.0\n" % p for p in range(10, 20))), "--nll-limit", "1")


def logits_text(case):
    return "tokens: %d\n" % case["n_tokens"] + "".join(
        "%d %.6f\n" % pair for pair in zip(case["top_ids"], case["top_logits"]))


def ppl_text(case, nll=None, tokens=247, context=consumer.MODEL_CONTEXT):
    nll = case["mean_nll"] if nll is None else nll
    return ("tokens: %d\nused tokens: %d\nscored tokens: %d\nchunks: %d\n"
            "context size: %d\nmean NLL: %.6g\nperplexity: %.6g\n") % (
        tokens, case["used_tokens"], case["n_scored"], case["chunks"],
        case["context_size"] or context, nll, math.exp(nll))


# llmx's two refusals of a qwen35 file that a consumer skips on (qwen35.REFUSALS): of the architecture, and on a device whose backend lacks its ops.
ARCHITECTURE_REFUSAL = "error: inference: unsupported metadata general.architecture\n"
DEVICE_REFUSAL = "error: inference: layer 0's mixer needs causal_conv_silu, which the backend of its device does not implement\n"


def simulated_llmx(docs, tokens, context, refuse=None):
    """A stand-in for subprocess.run that answers every command of a consumer's run from the goldens `docs`, as a passing llmx would.
    With `refuse`, every `logits` and `perplexity` command fails with that error instead."""
    ids = {case["text"]: case["ids"] for case in docs["baseline_tokenizer.json"]["cases"]}
    ids.update((case["text"], case["token_ids"]) for case in docs["baseline_logits.json"]["cases"])
    doc = docs["baseline_perplexity.json"]
    ids[doc["text"]] = doc["token_ids"]
    logits = {case["text"]: logits_text(case) for case in docs["baseline_logits.json"]["cases"]}

    def flag(command, name):
        return int(command[command.index(name) + 1]) if name in command else 0

    def llmx(command, **kwargs):
        if refuse and command[1] in ("logits", "perplexity"):
            return subprocess.CompletedProcess(command, 1, b"", refuse.encode("utf-8"))
        if command[1] == "tokenize":
            out = " ".join(map(str, ids[command[3]]))
        elif command[1] == "logits":
            out = logits[command[3]]
        elif command[1] == "perplexity":
            window = (flag(command, "--ctx-size"), flag(command, "--chunks"))
            out = ppl_text(next(case for case in common.ppl_cases(doc)
                                if (case["context_size"], case["max_chunks"]) == window), tokens=tokens, context=context)
        else:
            out = "llmx 0\n"
        return subprocess.CompletedProcess(command, 0, out.encode("utf-8"), b"")
    return llmx


class ReferenceConsumer(unittest.TestCase):
    def _file_exact_context(self, metadata, printed_context):
        import spec_decode as sd
        with tempfile.TemporaryDirectory(prefix="llmx_file_exact_context_") as directory:
            root = Path(directory)
            model = root / "unregistered.gguf"
            sd.write_gguf(model, metadata, [])
            digest = consumer.file_sha256(model)
            docs = {}
            for filename, original in (("baseline_logits.json", baseline.GOLDEN_LOGITS),
                                       ("baseline_perplexity.json", baseline.GOLDEN_PPL)):
                doc = json.loads(Path(original).read_text(encoding="utf-8"))
                doc["weights"] = {"sha256": digest, "file": model.name}
                (root / filename).write_text(json.dumps(doc))
                docs[filename] = doc
            ppl = docs["baseline_perplexity.json"]
            def answer(args):
                if args[0] == "tokenize":
                    return 0, " ".join(map(str, ppl["token_ids"]))
                self.assertEqual(args[0], "perplexity")
                context = int(args[args.index("--ctx-size") + 1]) if "--ctx-size" in args else 0
                chunks = int(args[args.index("--chunks") + 1]) if "--chunks" in args else 0
                case = next(case for case in common.ppl_cases(ppl)
                            if (case["context_size"], case["max_chunks"]) == (context, chunks))
                return 0, ppl_text(case, tokens=ppl["n_tokens"], context=printed_context)
            with patch.object(baseline, "cli", side_effect=answer) as invoked, \
                    patch.object(baseline, "check_model_logits", return_value=True) as logits, \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertTrue(baseline.run_file_exact(str(root), str(model)))
            self.assertEqual(invoked.call_count, 1 + len(common.ppl_cases(ppl)) * len(common.PPL_MODES))
            self.assertEqual(logits.call_args.args[2], dict(baseline.FILE_EXACT_BOUNDS, file=model.name))
            self.assertEqual(baseline.MODEL_CONTEXT, 40960)

    def test_file_exact_ppl_uses_gguf_context(self):
        for architecture in ("qwen3", "qwen3moe"):
            for context in (None, 32768):
                with self.subTest(architecture=architecture, context=context):
                    metadata = {"general.architecture": (8, architecture)}
                    if context is not None:
                        metadata[architecture + ".context_length"] = (4, context)
                    self._file_exact_context(metadata, context or 4096)

    def test_file_exact_ppl_refuses_wrong_or_invalid_context(self):
        for kind, value in ((4, 0), (5, -1), (7, True), (6, 32768.0), (8, "32768")):
            with self.subTest(value=value), self.assertRaisesRegex(AssertionError, "positive integer context_length"):
                self._file_exact_context({"general.architecture": (8, "qwen3"), "qwen3.context_length": (kind, value)}, 32768)
        with self.assertRaisesRegex(AssertionError, "positive integer context_length"):
            self._file_exact_context({"general.architecture": (8, "qwen35")}, 262144)
        with self.assertRaisesRegex(AssertionError, "context size 32769, expected 32768"):
            self._file_exact_context({"general.architecture": (8, "qwen3"), "qwen3.context_length": (4, 32768)}, 32769)


    def setUp(self):
        policy = patch.object(common, "REQUIRED_DEVICE_TYPES", {}, create=True)
        policy.start()
        self.addCleanup(policy.stop)

    def test_mxfp4_device_refusal_policy(self):
        import mxfp4
        refusal = "error: inference: embedding needs tensor token_embd.weight of type MXFP4 (39), which the backend of vulkan:0 does not support"
        with patch.dict(os.environ, {"LLMX_DEVICE": ""}), patch.object(common, "run_f32_cache") as run:
            self.assertFalse(mxfp4.device_skip("unused.gguf"))
            run.assert_not_called()
        with patch.dict(os.environ, {"LLMX_DEVICE": "vulkan:0"}), patch.object(common, "run_f32_cache", return_value=(1, refusal)):
            self.assertTrue(mxfp4.device_skip("fixture.gguf"))
            with patch.object(common, "REQUIRED_DEVICE_TYPES", {39: "MXFP4"}):
                with self.assertRaisesRegex(RuntimeError, "required device type MXFP4"):
                    mxfp4.device_skip("fixture.gguf")
        with patch.dict(os.environ, {"LLMX_DEVICE": "vulkan:0"}), patch.object(common, "run_f32_cache", return_value=(1, "upload failed")):
            self.assertFalse(mxfp4.device_skip("fixture.gguf"))

    def test_required_type_refusal_cannot_be_skipped(self):
        early = "error: inference: embedding needs tensor token_embd.weight of type MXFP4 (39), which the backend of device 0 does not support"
        messages = [early, early.replace("MXFP4 (39)", "39"),
                    "error: vulkan: unsupported matrix type 39 (device lacks its float modes)",
                    "error: vulkan: unsupported embedding type 39 (device lacks its float modes)"]
        with patch.dict(os.environ, {"LLMX_DEVICE": "vulkan:0"}), patch.object(common, "REQUIRED_DEVICE_TYPES", {39: "MXFP4"}):
            for text in messages:
                with self.subTest(text=text), self.assertRaisesRegex(RuntimeError, "required device type MXFP4"):
                    common.device_lacks_kernel(1, text)
                self.assertFalse(common.device_lacks_kernel(0, text))
            self.assertTrue(common.device_lacks_kernel(1, early.replace("MXFP4 (39)", "Q8_0 (8)")))
            self.assertFalse(common.device_lacks_kernel(1, "error: inference: failed during upload"))
            self.assertFalse(common.device_lacks_kernel(1, "error: vulkan: unsupported matrix type unknown"))
            with patch.dict(os.environ, {"LLMX_DEVICE": ""}):
                self.assertFalse(common.device_lacks_kernel(1, early))

    def test_required_type_runner_fails_a_skipped_component(self):
        import run_tests
        refusal = "error: inference: head needs tensor output.weight of type Q8_0 (8), which the backend of device 0 does not support"

        def refused():
            return common.SKIPPED if common.device_lacks_kernel(1, refusal) else False

        for required, want in (([], 0), (["--require-device-types", "Q8_0"], 1),
                               (["--require-device-types", "MXFP4"], 0),
                               (["--require-device-types", "MXFP4,Q8_0"], 1), ([], 0)):
            text = io.StringIO()
            args = ["run_tests.py", "--exe", sys.executable, "--only", "baseline", "--device", "vulkan:0"] + required
            with patch.object(sys, "argv", args), patch.object(common, "EXE", sys.executable), patch.dict(os.environ), patch.object(baseline, "run", refused), contextlib.redirect_stdout(text):
                self.assertEqual(run_tests.main(), want)
            if want:
                self.assertIn("required device type Q8_0", text.getvalue())
                self.assertRegex(text.getvalue(), r"baseline\s+FAIL")
            else:
                self.assertRegex(text.getvalue(), r"baseline\s+SKIP")

    def test_a_stopped_run_names_every_component(self):
        import signal
        import f32, moe, perplexity, run_tests, version

        def failing():
            raise AssertionError("planted")

        def stopped_inside_unittest():
            case = unittest.FunctionTestCase(lambda: signal.raise_signal(signal.SIGTERM))
            return case.run(unittest.TestResult()).wasSuccessful()

        # The signal arrives inside a unittest case of f32: the verdicts before it stand, f32 is STOPPED, and moe, never started, is NOT RUN.
        started, text = [], io.StringIO()
        args = ["run_tests.py", "--exe", sys.executable, "--only", "version,perplexity,f32,moe"]
        with patch.object(sys, "argv", args), patch.object(common, "EXE", sys.executable), patch.dict(os.environ), \
                patch.object(version, "run", lambda: True), patch.object(perplexity, "run", failing), \
                patch.object(f32, "run", lambda: stopped_inside_unittest()), patch.object(moe, "run", lambda: started.append("moe")), \
                contextlib.redirect_stdout(text):
            self.assertEqual(run_tests.main(), 1)
        out = text.getvalue()
        self.assertEqual(started, [])
        self.assertIn("component version: PASS", out)
        self.assertLess(out.index("component perplexity: FAIL"), out.index("component f32: START"))
        for line in (r"  version +PASS", r"  perplexity +FAIL", r"  f32 +STOPPED", r"  moe +NOT RUN"):
            self.assertRegex(out, line)

    def test_tensor_group_starts_beside_no_server(self):
        """Under a tensor width neither the CLI nor a second server starts while a server runs; the tokenizer, which opens no device, does."""
        done = subprocess.CompletedProcess([], 0, "", "")
        with patch.dict(os.environ, LLMX_DEVICE="rocm:0,rocm:1", LLMX_TENSOR_WIDTH="2"), patch.object(common, "exe_path", return_value="llmx"), \
                patch.object(common, "cases_tool", return_value="llmx-cli-cases"), \
                patch.object(common, "run_program", return_value=done) as ran, patch.object(common, "_SERVERS", set()) as servers:
            common.run_process(["generate", "model", "a"], text=True)
            servers.add(object())
            common.run_process(["tokenize", "model", "a"], text=True)
            self.assertEqual(ran.call_count, 2)
            for start in (lambda: common.run_process(["generate", "model", "a"], text=True), lambda: common.run_cases([["generate", "model", "a"]]),
                          lambda: common.start_server(["llmx"] + common.device_args(["serve", "model"]))):
                with self.assertRaisesRegex(AssertionError, "beside a running server"):
                    start()
            self.assertEqual(ran.call_count, 2)
            with patch.dict(os.environ, LLMX_TENSOR_WIDTH="1"):
                common.run_process(["generate", "model", "a"], text=True)
            self.assertEqual(ran.call_count, 3)

    def test_server_checks_side_by_side_fail_with_the_first_that_fails(self):
        import server
        together, ran, killed = threading.Barrier(2, timeout=30), [], threading.Event()
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            # Each of the first two waits for the other, so both run at once or the barrier breaks.
            server.side_by_side([(lambda: together.wait() * 0 + 1, lambda r: "a %d" % r), (lambda: together.wait() * 0 + 2, lambda r: "b %d" % r), (lambda: 3, lambda r: "c %d" % r)], 2)
        self.assertEqual(sorted(output.getvalue().splitlines()), ["server: a 1", "server: b 2", "server: c 3"])

        class Running:
            class proc:
                kill = killed.set

        def fails():
            together.wait()
            raise AssertionError("planted")

        # The check beside the failing one ends only when its server is killed, and the third never starts.
        with patch.object(server.Server, "live", {Running}), contextlib.redirect_stdout(output):
            with self.assertRaisesRegex(AssertionError, "planted"):
                server.side_by_side([(fails, str), (lambda: (together.wait(), self.assertTrue(killed.wait(30))), str), (lambda: ran.append("third"), str)], 2)
        self.assertTrue(killed.is_set())
        self.assertEqual(ran, [])
        # Four at once needs the CPUs of four commands, and a device takes its checks one by one.
        for cpus, automatic, device, count in ((44, 4, "cpu", 4), (16, 4, "cpu", 4), (15, 4, "cpu", 1), (4, 4, "cpu", 1), (44, 44, "cpu", 1), (44, 4, "vulkan:0", 1)):
            with patch.object(os, "cpu_count", lambda: cpus), patch.object(server.threads, "expected_automatic", lambda: automatic), patch.dict(os.environ, {"LLMX_DEVICE": device}):
                self.assertEqual(server.lanes(), count, (cpus, automatic, device))

    def test_runner_reports_component_exception_location(self):
        import run_tests

        def read_followup():
            raise TimeoutError("timed out")

        args = ["run_tests.py", "--exe", sys.executable, "--only", "version,baseline", "--annotate"]
        output = io.StringIO()
        with patch.object(sys, "argv", args), patch.object(common, "EXE"), patch.object(common, "REQUIRED_DEVICE_TYPES"), \
                patch.object(run_tests.version, "run", read_followup), patch.object(baseline, "run", return_value=True), contextlib.redirect_stdout(output):
            self.assertEqual(run_tests.main(), 1)
        log = output.getvalue()
        self.assertRegex(log, r'reference_consumer\.py", line \d+, in read_followup')
        self.assertIn("TimeoutError: timed out", log)
        self.assertRegex(log, r"version\s+FAIL")
        self.assertRegex(log, r"baseline\s+PASS")
        self.assertIn("::error title=Suite components failed::version", log)

    def test_a_component_that_compared_nothing_is_a_skip(self):
        # A component that ran none of its comparisons returns common.SKIPPED, which the runner prints as SKIP, not PASS.
        import decode_probe, f32, moe, server, shards, split
        with contextlib.redirect_stdout(io.StringIO()):
            with patch.dict(os.environ, {"LLMX_CACHE_TYPE": "f16"}):
                for component in (f32, moe, server, shards):
                    self.assertEqual(component.run(), common.SKIPPED, component.__name__)
            # No tool sits beside the Python interpreter.
            with patch.object(common, "EXE", sys.executable):
                for component in (split, decode_probe):
                    self.assertEqual(component.run(), common.SKIPPED, component.__name__)
            with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ),                  patch.object(baseline, "snapshot_path", side_effect=lambda repo, revision, file: Path(directory) / file):
                os.environ.pop("LLMX_BASELINE_GGUF", None)
                self.assertEqual(baseline.run(), common.SKIPPED)

    def test_an_encoder_refusal_skips_and_another_failure_fails(self):
        # A device lacking one of the vision encoder's ops makes image, vision and cli's check skip or pass on that refusal alone.
        import vision
        refusal = "error: inference: the vision encoder needs layer_norm, which its device does not implement\n"
        self.assertEqual(common.encoder_refusal(1, refusal), refusal.strip()[len("error: "):])
        self.assertIsNone(common.encoder_refusal(0, refusal))
        self.assertIsNone(common.encoder_refusal(1, "error: inference: layer 0's mixer needs causal_conv_silu, which the backend of its device does not implement"))
        for stderr, want in ((refusal, common.SKIPPED), ("error: inference: failed during upload\n", AssertionError)):
            done = subprocess.CompletedProcess([], 1, "", stderr)
            with self.subTest(stderr=stderr), patch.object(vision, "tool_path", return_value=sys.executable), \
                    patch.object(vision.subprocess, "run", return_value=done), contextlib.redirect_stdout(io.StringIO()):
                if want is common.SKIPPED:
                    self.assertEqual(vision.run(), common.SKIPPED)
                else:
                    with self.assertRaisesRegex(AssertionError, "failed during upload"):
                        vision.run()

    def test_required_type_runner_refuses_invalid_selection(self):
        import run_tests
        for required in ("", "Q8_0,", "NO_SUCH_TYPE", "39"):
            args = ["run_tests.py", "--exe", sys.executable, "--only", "baseline", "--device", "vulkan:0", "--require-device-types", required]
            text = io.StringIO()
            with patch.object(sys, "argv", args), patch.object(baseline, "run") as component, contextlib.redirect_stderr(text), self.assertRaises(SystemExit) as error:
                run_tests.main()
            self.assertEqual(error.exception.code, 2)
            self.assertIn("unknown required device type", text.getvalue())
            component.assert_not_called()

    def test_runner_leaves_out_the_components_skip_names(self):
        import run_tests, f32, perplexity, version

        def outcome(*flags):
            ran, errors = [], io.StringIO()
            with patch.object(sys, "argv", ["run_tests.py", "--exe", sys.executable] + list(flags)), patch.object(common, "EXE", sys.executable), patch.dict(os.environ), \
                    patch.object(version, "run", lambda: ran.append("version") or True), patch.object(perplexity, "run", lambda: ran.append("perplexity") or True), \
                    patch.object(f32, "run", lambda: ran.append("f32") or True), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(errors):
                try:
                    return run_tests.main(), ran, errors.getvalue()
                except SystemExit as e:
                    return e.code, ran, errors.getvalue()
        only = ("--only", "version,perplexity,f32")
        self.assertEqual(outcome(*only), (0, ["version", "perplexity", "f32"], ""))
        self.assertEqual(outcome(*only, "--skip", "perplexity"), (0, ["version", "f32"], ""))
        for flags, reason in ((("--skip", "perplexty"), "unknown component 'perplexty'"), (("--skip", ""), "unknown component ''"),
                              (only + ("--skip", only[1]), "--skip leaves no component to run"), (("--gate", "cpu", "--skip", "docs"), "gate cpu runs every component")):
            code, ran, errors = outcome(*flags)
            self.assertEqual((code, ran), (2, []), flags)
            self.assertIn(reason, errors)

    def test_device_type_refusal_is_a_skip_only_for_a_selected_device(self):
        message = "error: inference: layer 3's feed-forward part needs tensor blk.3.ffn_up_exps.weight of type 39, which the backend of device 0 does not support"
        for text in (message, message.replace("device 0", "vulkan:0"), message.replace("type 39", "type MXFP4 (39)"), message.replace("type 39", "type Q8_0 (8)")):
            for device in ("", "vulkan:0"):
                with patch.dict(os.environ, {"LLMX_DEVICE": device}):
                    self.assertEqual(common.device_lacks_kernel(1, text), bool(device))
                    self.assertFalse(common.device_lacks_kernel(0, text))
                    self.assertFalse(common.device_lacks_kernel(1, "error: inference: incompatible tensor layout blk.3.ffn_up_exps.weight"))
                    self.assertFalse(common.device_lacks_kernel(1, text.replace("does not support", "failed during upload")))

    @classmethod
    def setUpClass(cls):
        cls.docs = consumer.load_goldens()

    def test_token_ids_and_fixture_tampering(self):
        for case in self.docs["baseline_tokenizer.json"]["cases"]:
            output = " ".join(map(str, case["ids"]))
            consumer.check_ids(output, case["ids"])
            with self.assertRaises(ValueError):
                consumer.check_ids(output + " 42", case["ids"])
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            for name in consumer.FIXTURE_SHA256:
                (data / name).write_bytes((consumer.DATA / name).read_bytes())
            name = "baseline_logits.json"
            (data / name).write_text((data / name).read_text(encoding="utf-8") + " ", encoding="utf-8")
            with patch.object(consumer, "DATA", data), self.assertRaisesRegex(ValueError, "fixture changed"):
                consumer.load_goldens()

    def test_logit_damage_is_rejected(self):
        for case in self.docs["baseline_logits.json"]["cases"]:
            consumer.check_logits(logits_text(case), case)
        case = self.docs["baseline_logits.json"]["cases"][0]
        good = logits_text(case)
        lines = good.splitlines()
        invalid = ["\n".join(lines[:-1]), good + lines[-1] + "\n",
                   good.replace("tokens: 5", "tokens: 6")]
        for row in ["%d nan" % case["top_ids"][8], "%d inf" % case["top_ids"][8],
                    "%d 101" % case["top_ids"][8], "151936 17.8", "-1 17.8",
                    "%d 17.8" % case["top_ids"][0]]:
            changed = lines.copy()
            changed[-2] = row
            invalid.append("\n".join(changed))
        for indices in [(1, 2), (5, 6)]:
            changed = lines.copy()
            a, b = indices
            ids = [changed[i].split()[0] for i in indices]
            changed[a] = ids[1] + " " + changed[a].split()[1]
            changed[b] = ids[0] + " " + changed[b].split()[1]
            invalid.append("\n".join(changed))
        changed = lines.copy()
        changed[-1] = changed[-1].split()[0] + " 25.0"
        invalid.append("\n".join(changed))
        for output in invalid:
            with self.subTest(output=output), self.assertRaises(ValueError):
                consumer.check_logits(output, case)

    def test_top5_boundary_swaps(self):
        # llmx's logits from the 4th place down sit `step` apart, so a step of 0.01 makes any two of them an llmx tie.
        def output(case, order, step):
            values = case["top_logits"][:3] + [case["top_logits"][4] - step * i for i in range(7)]
            return "tokens: %d\n" % case["n_tokens"] + "".join(
                "%d %.6f\n" % (case["top_ids"][rank], value) for rank, value in zip(order, values))

        # The first case's reference puts its 6th token 0.125 below its 5th and its 4th 0.369 above; the second puts its 6th 0.023 below.
        apart, near = self.docs["baseline_logits.json"]["cases"][:2]
        swap = [0, 1, 2, 3, 5, 4, 6, 7, 8, 9]
        # The 5th and 6th trading places is forgiven once, whether llmx or the reference puts them within 0.1.
        for case in (apart, near):
            self.assertEqual(consumer.check_logits(output(case, swap, 0.01), case)["top5_overlap"], 5)
        # An llmx gap of 0.15, a strong 4th place dropping out, or the 7th place coming in, alone or beside a forgiven swap, is a miss.
        for order, step in [(swap, 0.15), ([0, 1, 2, 5, 4, 3, 6, 7, 8, 9], 0.01),
                            ([0, 1, 2, 3, 6, 4, 5, 7, 8, 9], 0.01), ([0, 1, 2, 5, 6, 4, 3, 7, 8, 9], 0.01)]:
            with self.subTest(order=order, step=step), self.assertRaisesRegex(ValueError, "top-5 overlap 4/5"):
                consumer.check_logits(output(apart, order, step), apart)

    def test_ppl_counters_and_bounds(self):
        doc = self.docs["baseline_perplexity.json"]
        for case in common.ppl_cases(doc):
            good = ppl_text(case)
            consumer.check_ppl(good, case, 247)
            invalid = [good + "chunks: 1\n", good.replace("tokens: 247", "tokens: 246"),
                       good.replace("mean NLL:", "wrong field:"),
                       ppl_text(case, case["mean_nll"] + 0.03)]
            for key in ["mean NLL", "perplexity"]:
                for value in ["nan", "inf", "-1"]:
                    invalid.append("\n".join(key + ": " + value if line.startswith(key + ":") else line
                                             for line in good.splitlines()))
            for key in ["used tokens", "scored tokens", "chunks", "context size"]:
                invalid.append("\n".join(key + ": 0" if line.startswith(key + ":") else line
                                         for line in good.splitlines()))
            for output in invalid:
                with self.subTest(output=output), self.assertRaises(ValueError):
                    consumer.check_ppl(output, case, 247)

    def test_passing_run_scores_each_nll_case_both_ways(self):
        sha256 = consumer.file_sha256
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = ["--exe", str(root / "llmx"), "--model", str(root / "model"), "--output-dir", str(root / "result")]
            with patch.object(consumer, "file_sha256",
                              side_effect=lambda path: sha256(path) if path.name == "excerpt.txt" else consumer.MODEL_SHA256), \
                 patch.object(consumer.subprocess, "run", side_effect=simulated_llmx(self.docs, 247, consumer.MODEL_CONTEXT)), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(consumer.main(args), 0)
            report = json.loads((root / "result/report.json").read_text())
        self.assertEqual(report["status"], "pass")
        self.assertEqual(len(report["checks"]), 41)
        scored = [(record["label"], "--per-token" in record["command"]) for record in report["commands"]
                  if record["label"].startswith("ppl-0")]
        self.assertEqual(scored, [("ppl-%02d" % index + ("-per-token" if per_token else ""), per_token)
                                  for index in range(4) for per_token in (False, True)])

    def test_failed_launches_leave_failure_report(self):
        for scenario in ["wrong-model", "timeout", "nonzero", "launch-error"]:
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                args = ["--exe", str(root / "llmx"), "--model", str(root / "model"),
                        "--output-dir", str(root / "result")]
                digest = consumer.MODEL_SHA256 if scenario != "wrong-model" else "0" * 64
                with patch.object(consumer, "file_sha256", return_value=digest), \
                     patch.object(consumer.subprocess, "run") as run, \
                     contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    if scenario == "timeout":
                        run.side_effect = subprocess.TimeoutExpired("llmx", 900, output=b"partial", stderr=b"detail")
                    elif scenario == "launch-error":
                        run.side_effect = OSError("cannot launch executable")
                    else:
                        run.return_value = subprocess.CompletedProcess("llmx", 1, b"", b"failed")
                    self.assertEqual(consumer.main(args), 1)
                    if scenario == "wrong-model":
                        run.assert_not_called()
                report = json.loads((root / "result/report.json").read_text())
                self.assertEqual(report["status"], "fail")
                if scenario == "timeout":
                    self.assertEqual((root / "result/version.stdout").read_bytes(), b"partial")
                    self.assertEqual(report["commands"][0]["status"], "timeout")
                elif scenario == "launch-error":
                    self.assertEqual(report["commands"][0]["status"], "launch-failed")

    def test_program_past_its_limit_shows_its_last_lines(self):
        code = "import sys, time; print('first case'); print('case 41 passed', flush=True); print('waits for \\xff', file=sys.stderr, flush=True); time.sleep(60)"
        for options in ({}, {"encoding": "utf-8", "errors": "replace"}):
            with self.subTest(options=options), self.assertRaises(AssertionError) as raised:
                common.run_program([sys.executable, "-c", code], timeout=3, **options)
            for part in ("after 3 s", "case 41 passed", "waits for"):
                self.assertIn(part, str(raised.exception))
        p = common.run_program([sys.executable, "-c", "print('done')"], timeout=60, encoding="utf-8")
        self.assertEqual((p.returncode, p.stdout.strip()), (0, "done"))

    def test_live_timing_request_completion(self):
        import server

        client = unittest.mock.Mock()
        item = dict(published_tokens=3, queued_ms=0, first_token_ms=1, elapsed_ms=5, inter_token_ms=2)
        client.get.return_value = {"requests": {"live": {"items": [item]}}}
        client.post.return_value = 400, {"error": "rejected probe"}
        with self.assertRaisesRegex(AssertionError, "rejected probe"):
            server.check_live_request_times(client, 8)

        failure = TimeoutError("live request read timed out")
        client.post.side_effect = failure
        with self.assertRaises(TimeoutError) as raised:
            server.check_live_request_times(client, 8)
        self.assertIs(raised.exception, failure)

        client.post.side_effect = None
        client.post.return_value = 200, {"ids": [1] * 8}
        client.get.return_value["requests"]["live"]["items"] = []
        self.assertFalse(server.check_live_request_times(client, 8))


class Qwen35Consumer(unittest.TestCase):
    """tests/baseline_qwen35.py over simulated llmx outputs on the pinned 0.8B Q8_0 file and its model's committed goldens."""

    FILE = "Qwen3.5-0.8B-Q8_0.gguf"

    @classmethod
    def setUpClass(cls):
        cls.docs = baseline_qwen35.goldens_for(cls.FILE)[1]
        cls.tokenizer = baseline_qwen35.load_golden(baseline_qwen35.TOKENIZER_GOLDEN)
        templates = json.loads((baseline_qwen35.DATA / "baseline_chat_template.json").read_text(encoding="utf-8"))["templates"]
        cls.template = next(t["template"] for t in templates if t["sha256"] == cls.docs["baseline_chat.json"]["template_sha256"])
        cls.spec = baseline.pinned_fixture(cls.FILE)

    def test_file_exact_chat_keeps_the_files_own_tie(self):
        # The file's quantization brings chat-00's 5th and 6th tokens within the tie margin, so a ranking that swaps them keeps a top-5 overlap of 5 against its file-exact goldens and 4 against its model's.
        exact = baseline_qwen35.file_exact_goldens(self.spec)
        self.assertIn("baseline_chat.json", exact)
        bounds = dict(baseline_qwen35.BOUNDS[baseline_qwen35.FILE_EXACT_BOUNDS], max_abs_logit=baseline_qwen35.MAX_PLAUSIBLE_LOGIT)
        case = exact["baseline_chat.json"]["cases"][0]
        ids, values = list(case["top_ids"]), list(case["top_logits"])
        self.assertEqual(ids[4:6], [332, 9175])
        ids[4:6], values[4:6] = [9175, 332], [17.853, 17.586]
        swapped = logits_text(dict(case, top_ids=ids, top_logits=values))
        self.assertEqual(common.check_logits(swapped, case, baseline_qwen35.VOCAB_SIZE, bounds)["top5_overlap"], 5)
        with self.assertRaisesRegex(ValueError, "top-5 overlap 4/5"):
            common.check_logits(swapped, self.docs["baseline_chat.json"]["cases"][0], baseline_qwen35.VOCAB_SIZE, bounds)

    def double(self, refuse=None):
        """llmx simulated on the pinned file, given a command with the executable first: every text tokenized as the goldens say, and logits and perplexity as HF's, unless `refuse`, one of the refusals, refuses the model."""
        ids = {case["text"]: case["ids"] for case in self.tokenizer["cases"]}
        cases = self.docs["baseline_logits.json"]["cases"] + self.docs["baseline_chat.json"]["cases"]
        ids.update((case["text"], case["token_ids"]) for case in cases)
        by_text = {case["text"]: case for case in cases}
        doc = self.docs[baseline_qwen35.PPL_GOLDENS[512]]

        def flag(command, name):
            return command[command.index(name) + 1] if name in command else None

        def llmx(command, **kwargs):
            rc, out, err = 0, "", ""
            if command[1] == "tokenize":
                out = " ".join(map(str, ids.get(command[3], [0] * doc["n_tokens"])))
            elif command[1] == "logits" and refuse:
                rc, err = 1, refuse
            elif command[1] == "logits":
                text = Path(flag(command, "--file")).read_text(encoding="utf-8") if "--file" in command else command[3]
                out = logits_text(by_text[text])
            elif command[1] == "perplexity":
                window = (int(flag(command, "--ctx-size") or 0), int(flag(command, "--chunks") or 0))
                case = next(case for case in common.ppl_cases(doc) if (case["context_size"], case["max_chunks"]) == window)
                out = ppl_text(case, context=baseline_qwen35.MODEL_CONTEXT, tokens=doc["n_tokens"])
            else:
                out = "llmx 0\n"
            return subprocess.CompletedProcess(command, rc, out.encode("utf-8"), err.encode("utf-8"))

        return llmx

    def simulate(self, root, refuse=None, digest=None, bounds=None, template=None):
        """main() on the pinned file under `root` with llmx simulated by double()."""
        llmx = self.double(refuse)
        doc = self.docs[baseline_qwen35.PPL_GOLDENS[512]]
        gguf = unittest.mock.MagicMock()
        gguf.return_value.value.return_value = self.template if template is None else template
        args = ["--exe", str(root / "llmx"), "--model", str(root / self.FILE), "--output-dir", str(root / "result")]
        # The excerpt's ids are held to a digest the simulation cannot invert, so that one check passes here and is tested on its own.
        with patch.object(baseline_qwen35, "file_sha256", return_value=digest or self.spec["sha256"]), \
             patch.object(baseline_qwen35, "check_ids_digest", return_value={"tokens": doc["n_tokens"]}), \
             patch.object(baseline_qwen35.spec_decode, "GGUF", gguf), patch.object(baseline_qwen35, "BOUNDS", bounds or {}), \
             patch.object(baseline_qwen35, "FILE_EXACT", {}), patch.object(baseline_qwen35.subprocess, "run", side_effect=llmx), \
             contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = baseline_qwen35.main(args)
        return code, json.loads((root / "result/report.json").read_text())

    def test_goldens_are_pinned_and_found_by_file(self):
        self.assertEqual(baseline_qwen35.goldens_for("Qwen3.5-0.8B-Q4_K_M.gguf")[0], "qwen35-0.8b")
        self.assertEqual(baseline_qwen35.goldens_for("Qwen3.5-4B-Q4_K_M.gguf")[0], "qwen35-4b")
        with self.assertRaisesRegex(ValueError, "no qwen35 goldens"):
            baseline_qwen35.goldens_for("Qwen3-0.6B-Q8_0.gguf")
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            for name in baseline_qwen35.GOLDEN_SHA256:
                (data / name).parent.mkdir(exist_ok=True)
                (data / name).write_bytes((baseline_qwen35.DATA / name).read_bytes())
            name = "qwen35-0.8b/baseline_chat.json"
            (data / name).write_text((data / name).read_text(encoding="utf-8") + " ", encoding="utf-8")
            with patch.object(baseline_qwen35, "DATA", data), self.assertRaisesRegex(ValueError, "golden changed"):
                baseline_qwen35.goldens_for(self.FILE)

    def test_ids_digest(self):
        ids = [11751, 279, 7172]
        self.assertEqual(baseline_qwen35.check_ids_digest("11751, 279, 7172", 3, baseline_qwen35.ids_sha256(ids)), {"tokens": 3})
        for output in ("11751, 279", "11751, 279, 7171", "279, 11751, 7172"):
            with self.subTest(output=output), self.assertRaisesRegex(ValueError, "differ from HF"):
                baseline_qwen35.check_ids_digest(output, 3, baseline_qwen35.ids_sha256(ids))

    def test_refused_architecture_is_one_skip(self):
        for refusal in (ARCHITECTURE_REFUSAL, DEVICE_REFUSAL):
            with self.subTest(refusal=refusal), tempfile.TemporaryDirectory() as directory:
                code, report = self.simulate(Path(directory), refuse=refusal)
                # The 37 tokenizer cases, the file's chat template, and the ids of both chat renders, of the six prompts and of the perplexity excerpt.
                self.assertEqual((code, report["status"], len(report["checks"])), (0, "skip", 52))
                self.assertTrue(all(check["status"] == "pass" for check in report["checks"]))
                self.assertEqual([record["label"] for record in report["commands"] if "logits" in record["command"]], ["logits-00"])

    def test_measured_run_needs_bounds(self):
        with tempfile.TemporaryDirectory() as directory:
            code, report = self.simulate(Path(directory))
        # Beyond the 52, the six prompts and both chat renders ranked, and the whole excerpt and its windows of 512 scored both ways.
        self.assertEqual((code, report["status"], len(report["checks"])), (1, "unbounded", 64))
        self.assertTrue(all(check["status"] == "pass" for check in report["checks"]))
        bounds = {self.FILE: {"top5_overlap": 5, "continuous_nll": 0.01, "window_nll": 0.02}}
        with tempfile.TemporaryDirectory() as directory:
            code, report = self.simulate(Path(directory), bounds=bounds)
        self.assertEqual((code, report["status"], report["bounds"]), (0, "pass", bounds[self.FILE]))

    def test_wrong_file_or_template_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            code, report = self.simulate(Path(directory), digest="0" * 64)
        self.assertEqual((code, report["status"]), (1, "fail"))
        self.assertIn("pinned SHA-256", report["error"])
        with tempfile.TemporaryDirectory() as directory:
            code, report = self.simulate(Path(directory), refuse=ARCHITECTURE_REFUSAL, template=self.template + " ")
        self.assertEqual((code, report["status"]), (1, "fail"))
        self.assertEqual([check["label"] for check in report["checks"] if check["status"] == "fail"], ["chat-template"])

    def test_file_exact_goldens_of_another_file_are_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            for name in ("baseline_logits.json", "baseline_perplexity.json"):
                Path(directory, name).write_text(json.dumps({"weights": {"sha256": "0" * 64}}), encoding="utf-8")
            with patch.object(baseline_qwen35, "file_sha256", return_value=self.spec["sha256"]), self.assertRaisesRegex(ValueError, "not made from"):
                baseline_qwen35.model_goldens(str(Path(directory) / self.FILE), directory)

    def hosted(self, root, refuse=None, bounds=None, present=True):
        """run_hosted, the suite's form, with the pinned file the one qwen35 fixture, on disk under `root` when `present`, and llmx simulated by double(): its result and what it printed."""
        llmx = self.double(refuse)

        def run(arguments):
            process = llmx(["llmx"] + arguments)
            return process.returncode, (process.stdout + (process.stderr if process.returncode else b"")).decode("utf-8")

        path = root / self.FILE
        if present:
            path.write_bytes(b"")
        gguf = unittest.mock.MagicMock()
        gguf.return_value.value.return_value = self.template
        printed = io.StringIO()
        with patch.dict(os.environ), patch.object(baseline, "PINNED", [self.spec]), patch.object(baseline, "snapshot_path", return_value=path), \
             patch.object(baseline_qwen35, "file_sha256", return_value=self.spec["sha256"]), \
             patch.object(baseline_qwen35, "check_ids_digest", return_value={"tokens": self.docs[baseline_qwen35.PPL_GOLDENS[512]]["n_tokens"]}), \
             patch.object(baseline_qwen35.spec_decode, "GGUF", gguf), patch.object(baseline_qwen35, "BOUNDS", bounds or {}), \
             patch.object(baseline_qwen35, "FILE_EXACT", {}), patch.object(baseline_qwen35.common, "run", side_effect=run), contextlib.redirect_stdout(printed):
            os.environ.pop("LLMX_BASELINE_GGUF", None)
            ok = baseline_qwen35.run_hosted()
        return ok, printed.getvalue()

    def test_suite_form_skips_only_what_it_cannot_run(self):
        name = "baseline-qwen35[%s]: " % self.FILE
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(self.hosted(Path(directory), present=False), (common.SKIPPED, name + "SKIP - fixture model not on disk\n"))
        for refusal in (ARCHITECTURE_REFUSAL, DEVICE_REFUSAL):
            with tempfile.TemporaryDirectory() as directory:
                self.assertEqual(self.hosted(Path(directory), refuse=refusal),
                                 (True, name + "SKIP - llmx does not run the qwen35 architecture here (52 tokenizer and chat id checks pass)\n"))
        # Once llmx runs the model, a file without bounds fails the suite, and one with bounds passes all 64 checks.
        with tempfile.TemporaryDirectory() as directory:
            ok, printed = self.hosted(Path(directory))
        self.assertFalse(ok)
        self.assertTrue(printed.startswith(name + "FAIL - no bounds"), printed)
        bounds = {self.FILE: {"top5_overlap": 5, "continuous_nll": 0.01, "window_nll": 0.02}}
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(self.hosted(Path(directory), bounds=bounds), (True, name + "64 checks  [ok]\n"))

    def test_required_baseline_counts_qwen35_gate_models(self):
        # A qwen35 file that joins the gate is required as a Qwen3 one is, though the Qwen3 gate's list leaves it out.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / self.FILE
            with patch.object(baseline, "PINNED", [dict(self.spec, gate=True)]), patch.object(baseline, "BASELINE_MODELS", []), \
                 patch.object(baseline, "snapshot_path", return_value=path):
                self.assertEqual(baseline.missing_gate_models(), [self.FILE])
                path.write_bytes(b"")
                self.assertEqual(baseline.missing_gate_models(), [])


class Qwen35QualityConsumer(unittest.TestCase):
    """tests/baseline_qwen35.py on the Qwen3.5-0.8B Q4_K_M, held first to its committed file-exact goldens and then to its own quality bounds against its model's."""

    FILE = "Qwen3.5-0.8B-Q4_K_M.gguf"

    @classmethod
    def setUpClass(cls):
        cls.spec = baseline.pinned_fixture(cls.FILE)
        cls.docs = baseline_qwen35.goldens_for(cls.FILE)[1]
        cls.exact = baseline_qwen35.file_exact_goldens(cls.spec)
        cls.tokenizer = baseline_qwen35.load_golden(baseline_qwen35.TOKENIZER_GOLDEN)
        templates = json.loads((baseline_qwen35.DATA / "baseline_chat_template.json").read_text(encoding="utf-8"))["templates"]
        cls.template = next(t["template"] for t in templates if t["sha256"] == cls.docs["baseline_chat.json"]["template_sha256"])

    def double(self, exact_swaps, model_swaps, calls):
        """llmx on the file: the file-exact run's six rankings and its perplexity first, then the model goldens' eight rankings and perplexity, each as HF's but with the top two ids swapped on its first `*_swaps` rankings; each command is recorded in `calls`."""
        ids = {case["text"]: case["ids"] for case in self.tokenizer["cases"]}
        for docs in (self.docs, self.exact):
            ids.update((case["text"], case["token_ids"]) for case in docs["baseline_logits.json"]["cases"])
        ids.update((case["text"], case["token_ids"]) for case in self.docs["baseline_chat.json"]["cases"])
        exact_ppl = len(common.ppl_cases(self.exact[baseline_qwen35.PPL_GOLDENS[512]])) * len(common.PPL_MODES)

        def ranked(cases, text, swaps):
            index, case = next((i, c) for i, c in enumerate(cases) if c["text"] == text)
            ids = list(case["top_ids"])
            if index < swaps:
                ids[:2] = reversed(ids[:2])
            return logits_text(dict(case, top_ids=ids))

        def llmx(command, **kwargs):
            calls.append(command[1])
            logits, ppls = calls.count("logits"), calls.count("perplexity")
            exact = logits <= 6 and ppls <= exact_ppl
            docs = self.exact if exact else self.docs
            doc = docs[baseline_qwen35.PPL_GOLDENS[512]]
            out = "llmx 0\n"
            if command[1] == "tokenize":
                out = " ".join(map(str, ids.get(command[3], [0] * doc["n_tokens"])))
            elif command[1] == "logits":
                text = Path(command[command.index("--file") + 1]).read_text(encoding="utf-8") if "--file" in command else command[3]
                cases = docs["baseline_logits.json"]["cases"] + (self.docs["baseline_chat.json"]["cases"] if not exact else [])
                out = ranked(cases, text, exact_swaps if exact else model_swaps)
            elif command[1] == "perplexity":
                window = (int(command[command.index("--ctx-size") + 1]) if "--ctx-size" in command else 0,
                          int(command[command.index("--chunks") + 1]) if "--chunks" in command else 0)
                case = next(case for case in common.ppl_cases(doc) if (case["context_size"], case["max_chunks"]) == window)
                out = ppl_text(case, context=baseline_qwen35.MODEL_CONTEXT, tokens=doc["n_tokens"])
            return subprocess.CompletedProcess(command, 0, out.encode("utf-8"), b"")

        return llmx

    def simulate(self, root, exact_swaps=0, model_swaps=0, digest=None):
        """main() on the file under `root`: its exit code, its report and the commands it ran."""
        calls = []
        gguf = unittest.mock.MagicMock()
        gguf.return_value.value.return_value = self.template
        args = ["--exe", str(root / "llmx"), "--model", str(root / self.FILE), "--output-dir", str(root / "result")]
        with patch.object(baseline_qwen35, "file_sha256", return_value=digest or self.spec["sha256"]), \
             patch.object(baseline_qwen35, "check_ids_digest", side_effect=lambda output, n, digest: {"tokens": n}), \
             patch.object(baseline_qwen35.spec_decode, "GGUF", gguf), \
             patch.object(baseline_qwen35.subprocess, "run", side_effect=self.double(exact_swaps, model_swaps, calls)), \
             contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = baseline_qwen35.main(args)
        return code, json.loads((root / "result/report.json").read_text()), calls

    def test_goldens_are_the_files_own(self):
        for doc in self.exact.values():
            self.assertEqual(doc["weights"]["sha256"], self.spec["sha256"])
        self.assertEqual(baseline_qwen35.goldens_for(self.FILE)[0], "qwen35-0.8b")
        self.assertIsNone(baseline_qwen35.file_exact_goldens(dict(self.spec, sha256="0" * 64)))

    def test_quality_bounds_are_this_files_alone(self):
        self.assertEqual(baseline_qwen35.bounds_for(self.spec), baseline_qwen35.QWEN35_08B_Q4_K_M_QUALITY)
        self.assertIsNone(baseline_qwen35.bounds_for(dict(self.spec, sha256="0" * 64)))
        self.assertNotIn("top1_matches", baseline_qwen35.bounds_for(baseline.pinned_fixture("Qwen3.5-0.8B-Q8_0.gguf")))
        self.assertTrue(all("top1_matches" not in bounds for bounds in baseline_qwen35.BOUNDS.values()))

    def test_two_top1_swaps_pass_and_three_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            code, report, _ = self.simulate(Path(directory), model_swaps=2)
        # 59 checks against the file-exact goldens, then the 64 against the model's and the count of top-1 matches.
        self.assertEqual((code, report["status"], len(report["checks"])), (0, "pass", 124))
        self.assertEqual(sum(check["label"].startswith("file-exact-") for check in report["checks"]), 59)
        self.assertEqual(report["checks"][-5]["label"], "top1")
        with tempfile.TemporaryDirectory() as directory:
            code, report, _ = self.simulate(Path(directory), model_swaps=3)
        self.assertEqual((code, report["status"]), (1, "fail"))
        self.assertEqual([check["label"] for check in report["checks"] if check["status"] == "fail"], ["top1"])

    def test_file_exact_failure_cannot_pass_on_quality_bounds(self):
        with tempfile.TemporaryDirectory() as directory:
            code, report, calls = self.simulate(Path(directory), exact_swaps=1)
        self.assertEqual((code, report["status"]), (1, "fail"))
        self.assertEqual([check["label"] for check in report["checks"] if check["status"] == "fail"], ["file-exact-logits-00"])
        # The model's rankings never ran: six logits commands, the file-exact run's.
        self.assertEqual(calls.count("logits"), 6)
        self.assertFalse(any(not check["label"].startswith("file-exact-") for check in report["checks"]))

    def test_every_top1_stays_required_elsewhere(self):
        case = self.docs["baseline_logits.json"]["cases"][0]
        swapped = logits_text(dict(case, top_ids=[case["top_ids"][1], case["top_ids"][0]] + case["top_ids"][2:]))
        bounds = dict(baseline_qwen35.BOUNDS["Qwen3.5-0.8B-Q8_0.gguf"], max_abs_logit=100.0)
        with self.assertRaisesRegex(ValueError, "top-1"):
            common.check_logits(swapped, case, baseline_qwen35.VOCAB_SIZE, bounds)
        self.assertEqual(common.check_logits(swapped, case, baseline_qwen35.VOCAB_SIZE, bounds, False)["top1"], case["top_ids"][1])

    def test_nll_bounds_hold_at_their_edges(self):
        doc = self.docs[baseline_qwen35.PPL_GOLDENS[512]]
        bounds = dict(baseline_qwen35.QWEN35_08B_Q4_K_M_QUALITY, max_abs_logit=100.0)
        for case in common.ppl_cases(doc):
            bound = 0.025 if case["context_size"] else 0.021
            for error, accepted in ((bound - 0.0005, True), (bound + 0.0005, False)):
                output = ppl_text(case, case["mean_nll"] + error, doc["n_tokens"], baseline_qwen35.MODEL_CONTEXT)
                if accepted:
                    common.check_ppl(output, case, doc["n_tokens"], baseline_qwen35.MODEL_CONTEXT, bounds)
                else:
                    with self.assertRaises(ValueError):
                        common.check_ppl(output, case, doc["n_tokens"], baseline_qwen35.MODEL_CONTEXT, bounds)


class LayeredConsumer(unittest.TestCase):
    """tests/baseline_layered.py: the layered HF reference's goldens, chosen by the model's SHA-256 and checked by the 8B consumer's run."""

    def consume(self, digest, llmx):
        """baseline_layered.main on a model with SHA-256 `digest`, with `llmx` answering its commands: the exit code, the report and what it printed."""
        sha256 = consumer.file_sha256
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = ["--exe", str(root / "llmx"), "--model", str(root / "model"), "--output-dir", str(root / "result")]
            printed = io.StringIO()
            with patch.object(consumer, "file_sha256", side_effect=lambda path: sha256(path) if path.name == "excerpt.txt" else digest), \
                 patch.object(consumer.subprocess, "run", side_effect=llmx) as run, \
                 contextlib.redirect_stdout(printed), contextlib.redirect_stderr(printed):
                code = layered.main(args)
            return code, json.loads((root / "result/report.json").read_text()), printed.getvalue(), run.call_count

    def test_goldens_record_the_gguf_they_are_chosen_for(self):
        for digest, golden in layered.GOLDENS.items():
            with self.subTest(golden=golden["name"]):
                docs = consumer.load_goldens(golden["data"], golden["fixture_sha256"])
                self.assertEqual({doc["gguf_sha256"] for doc in docs.values()}, {digest})
                self.assertEqual(len({doc["gguf_file"] for doc in docs.values()}), 1)
                # One checkpoint gives all three: the tokenizer's repository and commit are the model's.
                ran = {(doc["reference_repo"], doc["reference_revision"]) for name, doc in docs.items() if name != "baseline_tokenizer.json"}
                self.assertEqual(ran, {(docs["baseline_tokenizer.json"]["tokenizer_repo"], docs["baseline_tokenizer.json"]["tokenizer_revision"])})
                # The GGUF was converted from these weights: every F32 tensor equals the checkpoint's but for ssm_a values one float32 step from the exp here, which the consumer's provenance line counts.
                record = docs["baseline_logits.json"]["layered"]["gguf_provenance"]
                self.assertEqual(docs["baseline_perplexity.json"]["layered"]["gguf_provenance"], record)
                self.assertEqual(record["f32_tensors_compared"], record["equal"] + len(record["differ"]))
                if "f32_not_compared" in record:
                    self.assertIn("F32 norms are not compared", golden["provenance_limit"])
                    self.assertTrue(all(name.startswith("blk.56.") for name in record["f32_not_compared"]))
                else:
                    self.assertNotIn("F32 norms are not compared", golden["provenance_limit"])
                for item in record["differ"]:
                    self.assertRegex(item["tensor"], r"^blk\.\d+\.ssm_a$")
                    self.assertTrue(0 < item["values"] <= item["of"] and item["max_float32_steps"] == 1)
                counts = "%d F32 tensors equal" % record["equal"] if not record["differ"] else "%d of its %d %sF32 tensors equal" % (record["equal"], record["f32_tensors_compared"], "compared " if "f32_not_compared" in record else "")
                self.assertIn(counts, golden["provenance_limit"])
                if record["differ"]:
                    self.assertIn("%d ssm_a tensors differ in %d values" % (len(record["differ"]), sum(item["values"] for item in record["differ"])), golden["provenance_limit"])

    def test_passing_run_for_each_model(self):
        for digest, golden in layered.GOLDENS.items():
            if "file_exact" in golden:
                continue
            with self.subTest(golden=golden["name"]):
                docs = consumer.load_goldens(golden["data"], golden["fixture_sha256"])
                code, report, printed, _ = self.consume(digest, simulated_llmx(docs, docs["baseline_perplexity.json"]["n_tokens"], golden.get("context", layered.MODEL_CONTEXT)))
                self.assertEqual((code, report["status"], report["golden"]), (0, "pass", golden["name"]))
                self.assertEqual(len(report["checks"]), 46)
                self.assertIn(golden["name"] + " HF check PASS", printed)

    def test_file_exact_goldens_run_first(self):
        # A file with file-exact goldens is held to them at the file-exact bounds first, and to its model's goldens only if they pass.
        for digest, golden in ((d, g) for d, g in layered.GOLDENS.items() if "file_exact" in g):
            with self.subTest(golden=golden["name"]):
                docs = consumer.load_goldens(golden["data"], golden["fixture_sha256"])
                exact = consumer.load_goldens(golden["file_exact"]["data"], golden["file_exact"]["fixture_sha256"])
                self.assertEqual({doc["weights"]["sha256"] for doc in exact.values()}, {digest})
                self.assertEqual(golden["file_exact"]["bounds"], dict(top5_overlap=5, continuous_nll=0.02, window_nll=0.02, max_abs_logit=100.0))
                tokens = docs["baseline_perplexity.json"]["n_tokens"]
                # An llmx giving HF's answers on the file's own weights passes the 21 file-exact checks, and then the model's goldens, where the file's quantization turns one top-1 over and its quality bound keeps five of six.
                self.assertEqual(golden["bounds"], dict(layered.BOUNDS, top1_matches=5))
                code, report, printed, _ = self.consume(digest, simulated_llmx(dict(docs, **exact), tokens, layered.MODEL_CONTEXT))
                exact_checks = [item for item in report["checks"] if item["label"].startswith("file-exact-")]
                self.assertEqual((len(exact_checks), len(report["checks"])), (21, 68))
                self.assertEqual((code, report["status"], report["file_exact_bounds"]), (0, "pass", golden["file_exact"]["bounds"]))
                self.assertTrue(all(item["status"] == "pass" for item in report["checks"]))
                self.assertEqual(next(item for item in report["checks"] if item["label"] == "top1")["top1_matches"], 5)
                self.assertIn(golden["name"] + " HF check PASS", printed)
                # Where one more of the model's top-1 differs from those answers, four of six fall short of the bound.
                load = consumer.load_goldens

                def moved(data, sha):
                    loaded = load(data, sha)
                    if data == golden["data"]:
                        case = dict(loaded["baseline_logits.json"]["cases"][0])
                        case["top_ids"] = case["top_ids"][1::-1] + case["top_ids"][2:]
                        loaded["baseline_logits.json"] = dict(loaded["baseline_logits.json"], cases=[case] + loaded["baseline_logits.json"]["cases"][1:])
                    return loaded

                with patch.object(consumer, "load_goldens", side_effect=moved):
                    code, report, _, _ = self.consume(digest, simulated_llmx(dict(docs, **exact), tokens, layered.MODEL_CONTEXT))
                self.assertEqual((code, report["status"], [item["label"] for item in report["checks"] if item["status"] == "fail"]), (1, "fail", ["top1"]))
                self.assertIn("top-1 matches HF on 4 of 6 rankings, below the 5 this file keeps", next(item for item in report["checks"] if item["label"] == "top1")["error"])
                # An llmx giving the model's answers fails the file-exact goldens, and the model's rankings never run.
                code, report, _, _ = self.consume(digest, simulated_llmx(docs, tokens, layered.MODEL_CONTEXT))
                self.assertEqual((code, report["status"], len(report["checks"])), (1, "fail", 46))
                self.assertIn("failed file-exact checks: file-exact-logits-03", report["error"])
                # File-exact goldens made from another file are refused before they are run.
                other = lambda data, sha: {name: dict(doc, weights={"sha256": "0" * 64}) if "weights" in doc else doc for name, doc in load(data, sha).items()}
                with patch.object(consumer, "load_goldens", side_effect=other):
                    code, report, _, _ = self.consume(digest, simulated_llmx(dict(docs, **exact), tokens, layered.MODEL_CONTEXT))
                self.assertEqual((code, report["status"], len(report["checks"])), (1, "fail", 25))
                self.assertIn("were not made from this file", report["error"])

    def test_the_quality_bound_is_one_files_alone(self):
        # Only the Qwen3.6-35B-A3B Q4_K_M keeps fewer than every top-1; every other file fails on one ranking turned over.
        kept = {digest for digest, golden in layered.GOLDENS.items() if "top1_matches" in golden["bounds"]}
        self.assertEqual(kept, {"a8adba03e892f519579290e30f21abb1a9dbb5bfd092afecccd12a4ee670f0de"})
        for digest, golden in ((d, g) for d, g in layered.GOLDENS.items() if d not in kept):
            with self.subTest(golden=golden["name"]):
                docs = consumer.load_goldens(golden["data"], golden["fixture_sha256"])
                case = dict(docs["baseline_logits.json"]["cases"][0])
                case["top_ids"] = case["top_ids"][1::-1] + case["top_ids"][2:]
                turned = dict(docs, **{"baseline_logits.json": dict(docs["baseline_logits.json"], cases=[case] + docs["baseline_logits.json"]["cases"][1:])})
                code, report, _, _ = self.consume(digest, simulated_llmx(turned, docs["baseline_perplexity.json"]["n_tokens"], golden.get("context", layered.MODEL_CONTEXT)))
                self.assertEqual((code, report["status"], [item["label"] for item in report["checks"] if item["status"] == "fail"]), (1, "fail", ["logits-00"]))

    def test_refusal_of_the_architecture_is_one_skip_line(self):
        refusal = ARCHITECTURE_REFUSAL
        digest, golden = next(iter(layered.GOLDENS.items()))
        docs = consumer.load_goldens(golden["data"], golden["fixture_sha256"])
        for skipped in (ARCHITECTURE_REFUSAL, DEVICE_REFUSAL):
            with self.subTest(refusal=skipped):
                code, report, printed, _ = self.consume(digest, simulated_llmx(docs, docs["baseline_perplexity.json"]["n_tokens"], layered.MODEL_CONTEXT, refuse=skipped))
                self.assertEqual((code, report["status"]), (0, "skip"))
                self.assertEqual([line for line in printed.splitlines() if "HF check" in line],
                                 [golden["name"] + " HF check SKIP: llmx does not run this model yet (" + skipped.strip() + ")"])
                # The tokenizer cases ran before the first logits command was refused, and passed.
                self.assertEqual(len(report["checks"]), 26)
                self.assertTrue(all(item["status"] == "pass" for item in report["checks"]))
        # A check that failed before the refusal fails the run, and any other error is a failure, not a skip.
        answer = simulated_llmx(docs, docs["baseline_perplexity.json"]["n_tokens"], layered.MODEL_CONTEXT, refuse=refusal)
        first = docs["baseline_tokenizer.json"]["cases"][0]["text"]
        wrong = lambda command, **kwargs: (subprocess.CompletedProcess(command, 0, b"1 2 3", b"")
                                           if command[1] == "tokenize" and command[3] == first else answer(command, **kwargs))
        for llmx in (wrong, simulated_llmx(docs, 0, 0, refuse="error: vulkan: this model's mixer has no kernel\n")):
            code, report, _, _ = self.consume(digest, llmx)
            self.assertEqual((code, report["status"]), (1, "fail"))

    def test_a_model_without_goldens_fails_before_running(self):
        code, report, printed, calls = self.consume("0" * 64, lambda command, **kwargs: None)
        self.assertEqual((code, report["status"], calls), (1, "fail", 0))
        self.assertIn("no goldens here", report["error"])


class MXFP4Consumer(unittest.TestCase):
    def test_raw_capture_uses_the_same_exact_fixture_allowance(self):
        import tensor_split
        fixture = {"name": "controlled", "config": {}, "weights_sha256": "weights", "packed_sha256": "packed",
                   "cases": [{"text": "a", "logits": [0.00005] + [0.0] * 259}],
                   "perplexity": [{"context": 16, "mean_nll": math.log(260)}]}
        allowance = {k: fixture[k] for k in ("name", "config", "weights_sha256", "packed_sha256")}
        allowance.update(family="test", max_reference_logit_error=0.00004)
        data = json.dumps({"f32_reference_allowances": [allowance]})
        rows = {phase: [[0.0] * 260 for _ in range(13)] for phase in ("batched", "decode")}
        meta = {"dtype": "f32", "matrix_paths": {phase: [["f32"]] for phase in rows}}
        with patch("builtins.open", unittest.mock.mock_open(read_data=data)):
            self.assertEqual(tensor_split.held_to_hf("controlled", meta, rows, fixture, family="test"), (0.00005, 0.0))
            with self.assertRaises(AssertionError):
                tensor_split.held_to_hf("strict", meta, rows, fixture)
            changed = dict(fixture, packed_sha256="different")
            with self.assertRaises(AssertionError):
                tensor_split.held_to_hf("different weights", meta, rows, changed, family="test")

    def test_low_bits_reference_allowances_are_exact_and_f32_only(self):
        directory = Path(common.ROOT) / "tests/data"
        tight = {"logit": 2e-5, "nll": 1e-5}
        approved = {("q1-0", False, "dense-untied"): 5.647804260253906e-5,
                    ("q1-0", False, "dense-tied"): 5.647804260253906e-5,
                    ("q2-0", True, "dense-untied"): 9.82012939453125e-5,
                    ("q1-0", True, "dense-untied"): 0.0001020159912109375,
                    ("q1-0", True, "dense-tied"): 0.0001020159912109375,
                    ("q1-0", True, "moe"): 0.0001020159912109375,
                    ("q2-0", True, "dense-tied"): 9.82012939453125e-5,
                    ("q2-0", True, "moe"): 9.82012939453125e-5}
        for family in ("q1-0", "q2-0"):
            for split in (False, True):
                path = directory / ("baseline_" + family.replace("-", "_") + ("_split" if split else "") + ".json")
                for golden in json.loads(path.read_text())["fixtures"]:
                    expected = {"logit": approved.get((family, split, golden["name"]), 2e-5), "nll": 1e-5}
                    for dtype in ("f32", "f16", "bf16", "int8"):
                        self.assertEqual(common.hf_bounds(dtype, [["f32"], ["f32"]], family, golden), expected)
                    for key in ("name", "config", "weights_sha256", "packed_sha256"):
                        changed = dict(golden, **{key: "changed"})
                        self.assertEqual(common.hf_bounds("f32", [["f32"]], family, changed), tight)
                    for name, fixture in ((None, golden), ("other", golden), (family, None)):
                        self.assertEqual(common.hf_bounds("f32", [["f32"]], name, fixture), tight)
                    witness = 'matrix-paths: {"dtype":"f32","devices":[["f32"]]}\n'
                    self.assertEqual(common.hf_execution(witness, family, golden), expected)
                    with self.assertRaises(AssertionError):
                        common.hf_logit_error("low bits", {0: expected["logit"] * 1.01}, [0.0], bound=expected["logit"])
                    budget = json.loads((directory / "dtype_budget.json").read_text())
                    budget.setdefault("families", {})[family] = {"dtypes": {"bf16": {"logit_budget": 0.1, "nll_budget": 0.01}}}
                    with patch("builtins.open", unittest.mock.mock_open(read_data=json.dumps(budget))):
                        self.assertEqual(common.hf_bounds("bf16", [["bf16"]], family, golden), {"logit": 0.1, "nll": 0.01})
                    with self.assertRaises(AssertionError):
                        common.hf_bounds("f32", [[]], family, golden)
        import low_bits
        with patch.object(low_bits, "run_family", return_value=True) as run:
            self.assertTrue(low_bits.run())
        self.assertEqual(run.call_args_list, [unittest.mock.call("q1-0", "Q1_0", low_bits.fixture_q1, family="q1-0"),
                                             unittest.mock.call("q2-0", "Q2_0", low_bits.fixture_q2, family="q2-0")])

    def test_q3_family_changes_only_witnessed_bf16(self):
        doc = json.loads((Path(common.ROOT) / "tests/data/dtype_budget.json").read_text())
        family = doc["families"]["q3-k"]
        self.assertEqual(set(family["dtypes"]), {"bf16"})
        expected = {"logit": 0.2348918914794922, "nll": 0.020625951050400104}
        for paths in ([["bf16"]], [["f32"], ["bf16"]]):
            self.assertEqual(common.hf_bounds("bf16", paths, "q3-k"), expected)
        for dtype in ("f32", "f16", "bf16", "int8"):
            self.assertEqual(common.hf_bounds(dtype, [["f32"]], "q3-k"), {"logit": 2e-5, "nll": 1e-5})
        for dtype, paths in (("f16", [["f16"]]), ("f16", [["block-int16"]]),
                             ("int8", [["block-int16"]]), ("int8", [["block-int8"]])):
            self.assertEqual(common.hf_bounds(dtype, paths, "q3-k"), common.hf_bounds(dtype, paths))
        for dtype, paths in (("f32", [["bf16"]]), ("bf16", [["f16"]]), ("bf16", [[]]), ("unknown", [["bf16"]])):
            with self.subTest(dtype=dtype, paths=paths), self.assertRaises(AssertionError):
                common.hf_bounds(dtype, paths, "q3-k")
        import q3_k
        with patch.object(q3_k, "run_family", return_value=True) as run:
            self.assertTrue(q3_k.run())
        run.assert_called_once_with("q3-k", "Q3_K", q3_k.fixture, family="q3-k")

    def test_q3_family_does_not_hide_missing_calibration(self):
        doc = json.loads((Path(common.ROOT) / "tests/data/dtype_budget.json").read_text())
        del doc["families"]["q3-k"]
        with patch("builtins.open", unittest.mock.mock_open(read_data=json.dumps(doc))):
            with self.assertRaisesRegex(AssertionError, "missing frozen fixture-family"):
                common.hf_bounds("bf16", [["bf16"]], "q3-k")
        doc["families"]["q3-k"] = {"dtypes": {}}
        doc["families"]["other"] = {"dtypes": {}}
        with patch("builtins.open", unittest.mock.mock_open(read_data=json.dumps(doc))):
            for family, dtype, path in (("q3-k", "bf16", "bf16"), ("other", "f16", "block-int16")):
                with self.subTest(family=family), self.assertRaises(KeyError):
                    common.hf_bounds(dtype, [[path]], family)

    def test_xs_reference_allowance_is_fixture_and_path_scoped(self):
        directory = Path(common.ROOT) / "tests" / "data"
        ordinary = json.loads((directory / "baseline_iq4_xs.json").read_text())["fixtures"]
        split = json.loads((directory / "baseline_iq4_xs_split.json").read_text())["fixtures"]
        tight = {"logit": 2e-5, "nll": 1e-5}
        expected = {"logit": 2e-5 + 6.875395774841309e-5, "nll": 1e-5}
        for fixture in ordinary + split[:2]:
            self.assertEqual(common.hf_bounds("f32", [["f32"]], "iq4-xs", fixture), tight)
        golden = split[2]
        self.assertEqual(common.hf_bounds("f32", [["f32"], ["f32"]], "iq4-xs", golden), expected)
        for family, fixture in ((None, golden), ("iq4-nl", golden), ("iq4-xs", None)):
            self.assertEqual(common.hf_bounds("f32", [["f32"]], family, fixture), tight)
        for key in ("name", "config", "weights_sha256", "packed_sha256"):
            changed = dict(golden, **{key: "changed"})
            self.assertEqual(common.hf_bounds("f32", [["f32"]], "iq4-xs", changed), tight)
        for dtype, paths in (("f16", [["block-int16"]]), ("bf16", [["bf16"]]), ("int8", [["block-int8"]])):
            self.assertEqual(common.hf_bounds(dtype, paths, "iq4-xs", golden), common.hf_bounds(dtype, paths, "iq4-xs"))
        witness = 'matrix-paths: {"dtype":"f32","devices":[["f32"]]}\n'
        self.assertEqual(common.hf_execution(witness, "iq4-xs", golden), expected)
        with self.assertRaises(AssertionError):
            common.hf_logit_error("XS split MoE", {0: expected["logit"] * 1.01}, [0.0], bound=expected["logit"])
        def result(args):
            out = "tokens: 1\n0 0.00005\n" if args[0] == "logits" else "mean NLL: 1.000005\n"
            return subprocess.CompletedProcess(args, 0, out, witness)
        with patch.object(common, "run_cases", side_effect=lambda commands, **kwargs: [result(args) for args in commands]), contextlib.redirect_stdout(io.StringIO()):
            args = ("XS split MoE", "model", [{"text": "a", "logits": [0.0]}], [{"context": 4, "mean_nll": 1.0}], "a", (1,))
            self.assertEqual(common.check_hf_fixture(*args, family="iq4-xs", fixture=golden), (5e-5, 2))
            with self.assertRaises(AssertionError):
                common.check_hf_fixture(*args, family="iq4-xs", fixture=ordinary[2])

    def test_fixture_family_bounds_do_not_change_existing_families(self):
        original = common.hf_bounds("int8", [["block-int8"]])
        doc = {"dtypes": {"int8": {"logit_budget": original["logit"], "nll_budget": original["nll"]}},
               "families": {"q5-1": {"dtypes": {
                   "int8": {"logit_budget": 0.2, "nll_budget": 0.03},
                   "f16": {"logit_budget": 0.003, "nll_budget": 0.0003}}}}}
        with patch("builtins.open", unittest.mock.mock_open(read_data=json.dumps(doc))):
            self.assertEqual(common.hf_bounds("int8", [["block-int8"]]), original)
            self.assertEqual(common.hf_bounds("int8", [["block-int8"]], "q5-1"), {"logit": 0.2, "nll": 0.03})
            self.assertEqual(common.hf_bounds("int8", [["block-int16"]], "q5-1"), {"logit": 0.003, "nll": 0.0003})
            self.assertEqual(common.hf_bounds("f16", [["f32"]], "q5-1"), {"logit": 2e-5, "nll": 1e-5})
            with self.assertRaisesRegex(AssertionError, "missing frozen"):
                common.hf_bounds("int8", [["block-int8"]], "unmeasured")

    def test_bounds_require_executed_paths(self):
        tight = {"logit": 2e-5, "nll": 1e-5}
        for dtype in ("f32", "f16", "bf16"):
            self.assertEqual(common.hf_bounds(dtype, [["f32"]]), tight)
        for dtype, paths in (("f16", [["f32", "block-int16"], []]), ("f16", [["f16"]]), ("bf16", [["f32"], ["bf16"]])):
            bound = common.hf_bounds(dtype, paths)
            self.assertGreater(bound["logit"], tight["logit"])
            self.assertGreater(bound["nll"], tight["nll"])
            with self.assertRaises(AssertionError):
                common.hf_logit_error("over budget", {0: bound["logit"] * 1.01}, [0.0], dtype, paths)
        for dtype, paths in (("f32", [["block-int16"]]), ("bf16", [["f16"]]), ("f16", [["bf16"]]),
                             ("f16", [["block-int8"]]), ("f16", [["unknown"]]), ("f16", []), ("f16", [[]]),
                             ("f16", {"paths": "block-int16"}), ("f16", [["f32", "f32"]])):
            with self.subTest(dtype=dtype, paths=paths), self.assertRaises(AssertionError):
                common.hf_bounds(dtype, paths)

    def test_tiny_precision_bounds_keep_f32_strict(self):
        with self.assertRaises(AssertionError):
            common.hf_logit_error("F32", {0: 0.0001}, [0.0])
        for precision in ("mxfp4", "f16", "bf16", "unknown"):
            with self.subTest(precision=precision), self.assertRaises(KeyError):
                common.hf_logit_error("unwitnessed", {0: 0.0}, [0.0], precision)
        for got in ({0: float("nan")}, {1: 0.0}):
            with self.assertRaises(AssertionError):
                common.hf_logit_error("F32", got, [0.0])

    def test_server_requires_cli_logprob_equivalence(self):
        logits = {0: 0.0, 1: 0.0}
        want = -math.log(2)
        entries = [{"id": 0, "logprob": want}, {"id": 1, "logprob": want + 0.0000005}]
        self.assertLess(common.check_logprob_row(entries, logits), 0.000001)
        # An error inside the BF16 budget still cannot pass the server/CLI equivalence check.
        for error in (0.00001, 0.002, float("nan"), float("inf")):
            with self.subTest(error=error), self.assertRaises(AssertionError):
                common.check_logprob_row([{"id": 0, "logprob": want + error}], logits)
        for malformed in ([{"id": 2, "logprob": want}], entries + entries[:1], []):
            with self.assertRaises(AssertionError):
                common.check_logprob_row(malformed, logits)

    def test_cli_witness_controls_fixture_bounds(self):
        def run(dtype, paths, logit, nll, vocab=1):
            record = "matrix-paths: " + json.dumps({"dtype": dtype, "devices": paths}) + "\n"
            def command(args):
                if args[0] == "logits":
                    self.assertEqual(args[args.index("--top") + 1], str(vocab))
                out = "".join("%d %.9f\n" % (i, logit) for i in range(vocab)) if args[0] == "logits" else "mean NLL: %.9f\n" % nll
                return subprocess.CompletedProcess(args, 0, out, record)
            with patch.object(common, "run_cases", side_effect=lambda commands, **kwargs: [command(args) for args in commands]):
                return common.check_hf_fixture("fixture", "model", [{"text": "a", "logits": [0.0] * vocab}],
                                               [{"context": 16, "mean_nll": 0.0}], "text", [1])
        for dtype in ("f32", "f16", "bf16"):
            with self.subTest(dtype=dtype), self.assertRaisesRegex(AssertionError, "logit error"):
                run(dtype, [["f32"]], 0.0001, 0)
            with self.subTest(dtype=dtype), self.assertRaisesRegex(AssertionError, "NLL error"):
                run(dtype, [["f32"]], 0, 0.00002)
        self.assertEqual(run("bf16", [["bf16"]], 0.0001, 0.00002)[0], 0.0001)
        self.assertEqual(run("bf16", [["bf16"]], 0.0001, 0.00002, 260)[0], 0.0001)
        bounds = common.hf_bounds("bf16", [["bf16"]])
        with self.assertRaisesRegex(AssertionError, "logit error"):
            run("bf16", [["bf16"]], bounds["logit"] * 1.01, 0)
        with self.assertRaisesRegex(AssertionError, "NLL error"):
            run("bf16", [["bf16"]], 0, bounds["nll"] * 1.01)

    def test_cli_witness_is_required_and_fail_closed(self):
        good = 'matrix-paths: {"dtype":"bf16","devices":[["f32"]]}\n'
        self.assertEqual(common.hf_execution(good), {"logit": 2e-5, "nll": 1e-5})
        for text in ("", 'dtype: bf16 -> bf16; cpu emulated: bf16\n', good + good, 'matrix-paths: {}\n',
                     'matrix-paths: {"dtype":"f16","devices":[["block-int8"]]}\n',
                     'matrix-paths: {"dtype":"f32","devices":[["bf16"]]}\n',
                     'matrix-paths: {"dtype":"bf16","devices":[[]]}\n', 'matrix-paths: not json\n'):
            with self.subTest(text=text), self.assertRaises((AssertionError, ValueError)):
                common.hf_execution(text)

    def test_cli_witness_names_cache_types(self):
        line = lambda extra: 'matrix-paths: {"dtype":"f32","devices":[["f32"]]%s}\n' % extra
        record = common.matrix_paths(line(',"cache":{"k":"f32","v":"f16"},"kernels":[]'))
        self.assertEqual(record["cache"], {"k": "f32", "v": "f16"})
        self.assertEqual(common.hf_execution(line(',"cache":{"k":"native","v":"native"}')), {"logit": 2e-5, "nll": 1e-5})
        # A binary before the key printed none, and its kept logs still read.
        self.assertNotIn("cache", common.matrix_paths(line("")))
        for cache in ('null', '"f16"', '{}', '{"k":"f16"}', '{"k":"f16","v":"f16","x":"f16"}', '{"k":"f16","v":"q8_0"}', '{"k":"f16","v":null}', '{"k":"f16","v":["f16"]}'):
            with self.subTest(cache=cache), self.assertRaises(AssertionError):
                common.matrix_paths(line(',"cache":' + cache))

    def test_thread_nll_uses_executed_precision(self):
        fixture = next(case for case in threads.f32.golden("baseline_f32.json")["fixtures"] if not case["tied"])
        nll = fixture["perplexity"][0]["mean_nll"]

        def check(dtype, paths, error, passes):
            def invoke(args, data=None):
                def count(flag, default):
                    return int(args[args.index(flag) + 1]) or default if flag in args else default
                selected = count("--threads", 8)
                phase = "decode" if "--per-token" in args else "prefill"
                if phase == "prefill":
                    selected = count("--threads-batch", count("-tb", selected))
                record = "" if paths is None else "matrix-paths: " + json.dumps({"dtype": dtype, "devices": paths}) + "\n"
                return ("mean NLL: %.12f\n" % (nll + error)).encode(), ("threads: %s %d\n" % (phase, selected) + record).encode()
            with patch.object(threads, "invoke", side_effect=invoke), contextlib.redirect_stdout(io.StringIO()):
                if passes:
                    threads.check_perplexity_threads("fixture", 8, fixture["weights_sha256"])
                else:
                    with self.assertRaises(AssertionError):
                        threads.check_perplexity_threads("fixture", 8, fixture["weights_sha256"])

        for dtype, paths, error, passes in (
                ("bf16", [["bf16"]], 0.000160928, True),
                ("f16", [["block-int16"]], 0.00002, True),
                ("f32", [["f32"]], 0.000001, True),
                ("f32", [["f32"]], 0.00002, False),
                ("bf16", [["f32"]], 0.000160928, False),
                ("bf16", [["bf16"]], 0.008, False),
                ("bf16", [["bf16"]], float("nan"), False),
                ("bf16", [["bf16"]], float("inf"), False),
                ("f32", None, 0.0, False),
                ("f16", [["block-int8"]], 0.0, False)):
            with self.subTest(dtype=dtype, paths=paths, error=error):
                check(dtype, paths, error, passes)

    def test_dtype_test_configuration_preserves_explicit_requests(self):
        with patch.dict(os.environ, {"LLMX_DTYPE": "bf16"}):
            self.assertIn("--dtype", common.device_args(["logits", "model", "text"]))
            explicit = common.device_args(["logits", "model", "text", "--dtype", "f32"])
            self.assertEqual(explicit[explicit.index("--dtype") + 1], "f32")
            self.assertEqual(explicit.count("--dtype"), 1)
            self.assertNotIn("--dtype", common.device_args(["bench"]))
            self.assertNotIn("--dtype", common.device_args(["info", "model"]))

    def test_configured_shares_stay_off_a_command_with_its_own_width(self):
        # The shares count the suite's own groups, so a command that names another width would be refused with them.
        for width in ("1", "2"):
            with self.subTest(width=width), patch.dict(os.environ, LLMX_DEVICE="a,b", LLMX_LAYER_SHARES="1,1", LLMX_TENSOR_WIDTH=width):
                for named in ("1", "2"):
                    args = common.device_args(["logits", "model", "text", "--tensor-width", named])
                    self.assertNotIn("--layer-shares", args)
                    self.assertEqual(args[args.index("--device") + 1], "a,b")
                    self.assertEqual(args.count("--tensor-width"), 1)
                args = common.device_args(["logits", "model", "text"])
                self.assertEqual(args[args.index("--layer-shares") + 1], "1,1")
                self.assertEqual(args[args.index("--tensor-width") + 1], width)

    def test_top1_allowance_is_aggregate_and_opt_in(self):
        with open(baseline.GOLDEN_LOGITS, encoding="utf-8") as f:
            doc = json.load(f)
        self.assertEqual(len(doc["cases"]), 6)
        for changed, spec, accepted in ((1, baseline_mxfp4.BOUNDS, True), (2, baseline_mxfp4.BOUNDS, False),
                                        (1, dict(baseline.FILE_EXACT_BOUNDS, file="file.gguf"), False)):
            outputs = []
            for i, case in enumerate(doc["cases"]):
                altered = dict(case, top_ids=list(case["top_ids"]))
                if i < changed:
                    altered["top_ids"][:2] = reversed(altered["top_ids"][:2])
                outputs.append((0, logits_text(altered)))
            with patch.object(baseline, "cli", side_effect=outputs), contextlib.redirect_stdout(io.StringIO()):
                self.assertIs(baseline.check_model_logits(doc, "model", spec), accepted)

    def test_quality_bounds_reject_worse_overlap_and_nll(self):
        with open(baseline.GOLDEN_LOGITS, encoding="utf-8") as f:
            case = json.load(f)["cases"][0]
        altered = dict(case, top_ids=[case["top_ids"][0]] + list(range(100, 109)))
        bounds = dict(baseline_mxfp4.BOUNDS, max_abs_logit=baseline.MAX_PLAUSIBLE_LOGIT)
        with self.assertRaises(ValueError):
            common.check_logits(logits_text(altered), case, baseline.VOCAB_SIZE, bounds, require_top1=False)
        with open(baseline.GOLDEN_PPL, encoding="utf-8") as f:
            doc = json.load(f)
        for case in common.ppl_cases(doc):
            bound = 0.35 if case["context_size"] else 0.21
            for error, accepted in ((bound - 0.001, True), (bound + 0.001, False)):
                output = ppl_text(case, case["mean_nll"] + error, doc["n_tokens"], baseline.MODEL_CONTEXT)
                if accepted:
                    common.check_ppl(output, case, doc["n_tokens"], baseline.MODEL_CONTEXT, bounds)
                else:
                    with self.assertRaises(ValueError):
                        common.check_ppl(output, case, doc["n_tokens"], baseline.MODEL_CONTEXT, bounds)

    def test_file_identity_is_required_before_execution(self):
        for name in ("baseline_logits.json", "baseline_perplexity.json"):
            with open(baseline_mxfp4.FILE_EXACT / name, encoding="utf-8") as f:
                self.assertEqual(json.load(f)["weights"]["sha256"], baseline_mxfp4.MODEL_SHA256)
        with patch.object(baseline, "file_sha256", return_value="0" * 64), patch.object(baseline, "run_file_exact") as exact:
            with self.assertRaisesRegex(AssertionError, "pinned writer"):
                baseline_mxfp4.run("other.gguf")
            exact.assert_not_called()

    def test_file_exact_failure_cannot_pass_on_quality_bounds(self):
        with patch.object(baseline, "file_sha256", return_value=baseline_mxfp4.MODEL_SHA256), \
                patch.object(baseline, "run_file_exact", return_value=False) as exact, \
                patch.object(baseline, "check_model_logits") as quality:
            self.assertFalse(baseline_mxfp4.run("model.gguf"))
            exact.assert_called_once_with(str(baseline_mxfp4.FILE_EXACT), "model.gguf")
            quality.assert_not_called()


def run(require=False):
    import qwen4exp_fixture
    qwen4exp_fixture.Qwen4ExpFixtureTests.require_native = require
    ChatDepthConsumer.require_jinja2 = require
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(qwen4exp_fixture))
    return common.run_unittests("reference-consumer", suite)


if __name__ == "__main__":
    sys.exit(0 if run() else 1)
