"""Independent sharded storage checks and optional pinned-HF proof of bounded Qwen4Exp adapters."""

import contextlib
import hashlib
import importlib
import io
import itertools
import json
import math
from pathlib import Path
import random
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import spec_decode
import qwen4exp
import qwen4exp_reference
import qwen4exp_file_reference as file_reference


class ShardStorage(unittest.TestCase):
    def test_cli_refuses_invalid_inputs_before_model_loading(self):
        with patch.object(file_reference, "environment") as environment:
            with self.assertRaisesRegex(ValueError, "attention"):
                file_reference.FileReference([], {}, attention="unsupported")
            with self.assertRaisesRegex(ValueError, "indexer tie check"):
                file_reference.FileReference([], {}, indexer_ties="ignore")
            environment.assert_not_called()
        with tempfile.TemporaryDirectory(prefix="qwen4exp_file_cli_") as directory:
            root = Path(directory)
            config, output, ids_file = root / "config.json", root / "out.json", root / "ids.json"
            config.write_text(json.dumps({"vocab_size": 32}), encoding="utf-8")
            ids_file.write_text("[1,2]", encoding="utf-8")
            base = ["--config", str(config), "--gguf", str(root / "missing.gguf"), "--output", str(output)]
            invalid = [["--input-ids", value] for value in ("[]", "[true]", "[1.5]", "[-1]", "[32]", "invalid")]
            invalid += [["--input-ids", "[1]", flag, value] for flag, value in
                        (("--last", "-1"), ("--top", "-1"), ("--top", "33"), ("--attention", "other"), ("--threads", "0"), ("--indexer-ties", "ignore"))]
            invalid += [["--input-ids", "[1,2]", "--max-tokens", "1"],
                        ["--input-ids", "[1]", "--input-ids-file", str(ids_file)],
                        ["--input-ids-file", str(root / "missing.json")], []]
            with patch.object(file_reference, "FileReference") as constructor, contextlib.redirect_stderr(io.StringIO()):
                for arguments in invalid:
                    with self.subTest(arguments=arguments), self.assertRaises(SystemExit):
                        file_reference.main(base + arguments)
                output.write_text("preserve", encoding="utf-8")
                with self.assertRaises(SystemExit):
                    file_reference.main(base + ["--input-ids-file", str(ids_file)])
                self.assertEqual(output.read_text(encoding="utf-8"), "preserve")
                constructor.assert_not_called()

    def test_softmax_follower_takes_ties_and_weighs_picks_by_their_sum(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch required by the route follower")
        from array import array
        # Three experts, k 1, as a Qwen4-MoE router scores them; row 0 ties experts 0 and 1 exactly, row 1 orders them far beyond the margin.
        logits = torch.tensor([[0.5, 0.5, -3.0], [2.0, 0.0, -3.0]])
        routes = {3: (array("I", [1, 1]), array("f", logits.flatten().tolist()), 1, 3)}
        follower = file_reference.RouteFollower(torch, routes, 4, activation="softmax")
        for r in range(2):
            out = follower.follow(3, 1, 0.0, (logits[r:r + 1], torch.ones(1, 1), torch.tensor([[0]])))
            self.assertEqual(out[2].tolist(), [[1]] if r == 0 else [[0]])
            self.assertEqual(out[1].tolist(), [[1.0]])
        summary = follower.summary()
        self.assertEqual((summary["followed"], summary["exact_ties"], summary["beyond"], summary["first_differing_position"]), (1, 1, 1, 0))
        self.assertEqual((summary["weights_deviation"], summary["max_score_deviation"]), (0.0, 0.0))
        with self.assertRaisesRegex(ValueError, "sigmoid or softmax"):
            file_reference.RouteFollower(torch, routes, 4, activation="relu")

    def test_shard_headers_bounds_and_contradictions(self):
        with tempfile.TemporaryDirectory(prefix="qwen4exp_file_shards_") as directory:
            root = Path(directory)
            first, second = root / "first.gguf", root / "second.gguf"
            metadata = {"general.architecture": (spec_decode.STRING, "qwen4exp"),
                        "split.no": (4, 0), "split.count": (4, 2), "split.tensors.count": (10, 2)}
            tensor = ("a", [2, 2], spec_decode.F32, struct.pack("<4f", 1, 2, 3, 4))
            spec_decode.write_gguf(first, metadata, [tensor])
            tail = {"split.no": (4, 1), "split.count": (4, 2), "split.tensors.count": (10, 2)}
            spec_decode.write_gguf(second, tail, [("b", *tensor[1:])])
            source = file_reference.Shards([second, first], 16)
            self.assertEqual(source.value("general.architecture"), "qwen4exp")
            self.assertEqual(len(source.tensors), 2)
            if spec_decode.np is not None:
                raw = spec_decode.GGUF.raw
                def bounded(file, tensor, first=0, count=None):
                    self.assertIsNotNone(count)
                    return raw(file, tensor, first, count)
                with patch.object(spec_decode.GGUF, "raw", bounded):
                    self.assertEqual(source.read("b", 2, 2).tolist(), [3, 4])
                with self.assertRaisesRegex(ValueError, "memory limit"):
                    file_reference.Shards([first, second], 4).read("a")
            with self.assertRaisesRegex(ValueError, "incomplete"):
                file_reference.Shards([first], 16)
            merged = root / "merged.gguf"
            spec_decode.write_gguf(merged, dict(metadata, **{"split.count": (4, 0)}), [tensor, ("b", *tensor[1:])])
            self.assertEqual(len(file_reference.Shards([merged], 16).tensors), 2)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                file_reference.Shards([merged, second], 16)
            bad = dict(tail, **{"general.architecture": (spec_decode.STRING, "qwen3")})
            spec_decode.write_gguf(second, bad, [("b", *tensor[1:])])
            with self.assertRaisesRegex(ValueError, "metadata differs"):
                file_reference.Shards([first, second], 16)
            spec_decode.write_gguf(second, tail, [tensor])
            with self.assertRaisesRegex(ValueError, "duplicate"):
                file_reference.Shards([first, second], 16)

    def test_production_file_types_read_through_the_spec_decoders(self):
        # The served Flash-Next file stores experts as Q4_K, Q5_K and Q5_1 and its per-layer table as IQ4_NL; each is read through the spec decoders, which hold every type the reader opens.
        import random
        rng = random.Random(7)
        kinds = (spec_decode.Q8_0, spec_decode.Q4_K, spec_decode.Q5_K, spec_decode.Q5_1, spec_decode.IQ4_NL)
        with tempfile.TemporaryDirectory(prefix="qwen4exp_file_types_") as directory:
            path = Path(directory) / "types.gguf"
            tensors, payloads = [], {}
            for kind in kinds:
                _, values, size = spec_decode.TYPES[kind]
                data = bytearray(rng.randrange(256) for _ in range(512 // values * size))
                for start in range(0, len(data), size):
                    # Each block's leading f16 scale, and min where the type has one, kept finite.
                    data[start + 1] &= 0x3B
                    data[start + 3] &= 0x3B
                payloads["t%d" % kind] = bytes(data)
                tensors.append(("t%d" % kind, [512], kind, bytes(data)))
            spec_decode.write_gguf(path, {"general.architecture": (spec_decode.STRING, "qwen4exp")}, tensors)
            runner = file_reference.FileReference.__new__(file_reference.FileReference)
            runner.source = file_reference.Shards([path], 1 << 20)
            for kind in kinds:
                runner._shape("t%d" % kind, [512])
                if spec_decode.np is not None:
                    self.assertEqual(runner.source.read("t%d" % kind, 256, 256).tolist(), spec_decode.decode(kind, payloads["t%d" % kind], 512)[256:])


# Runs the 16k record's arm as its command line does, noting under it each product's weight, by its sorted values since the reference reorders heads, and whether its input holds binary16 values alone, and the same of K and V.
ARM_PROBE = """
import atexit, hashlib, json, runpy, sys
out, script = sys.argv[1], sys.argv[2]
sys.path.insert(0, sys.argv[3])
import torch, qwen4exp_file_reference as tool
seen, kv = {}, []
half = lambda x: bool(torch.equal(x, x.to(torch.float16).to(x.dtype)))
plain, first = torch.nn.functional.linear, tool.FileReference.__init__
def linear(x, weight, bias=None):
    key = hashlib.sha256((weight.flatten() + 0.0).sort().values.numpy().tobytes()).hexdigest()
    seen.setdefault(key, [list(weight.shape), []])[1].append(half(x))
    return plain(x, weight, bias)
def init(self, *args, **kwargs):
    first(self, *args, **kwargs)
    repeat = self.modeling.repeat_kv
    self.modeling.repeat_kv = lambda x, n: (kv.append(half(x)), repeat(x, n))[1]
torch.nn.functional.linear, tool.FileReference.__init__ = linear, init
atexit.register(lambda: json.dump({"products": seen, "kv": kv}, open(out, "w")))
sys.argv = [script] + sys.argv[4:]
runpy.run_path(script, run_name="__main__")
"""


def arm_blocks(kind, count, rng):
    """`count` blocks of random codes under a small scale, of a type whose layout is written out here."""
    scale = struct.pack("<e", 0.001 if kind == spec_decode.Q8_0 else 0.0001)
    body = {spec_decode.Q8_0: 32, spec_decode.Q4_K: 140, spec_decode.Q6_K: 208}[kind]
    lead = {spec_decode.Q8_0: scale, spec_decode.Q4_K: scale * 2, spec_decode.Q6_K: b""}[kind]
    return b"".join(lead + rng.randbytes(body) + (b"" if lead else scale) for _ in range(count))


def check_image_rows(test, kind):
    """A Qwen4 image fixture through the file reference: HF's full forward of the tiny image model, rows and positions its own, every logit row of each case of tests/data/baseline_image_KIND.json."""
    import image
    import vision_reference
    from transformers.image_utils import load_image
    torch = test.torch
    data = Path(__file__).resolve().parent / "data"
    golden = json.loads((data / ("baseline_image_%s.json" % kind)).read_text(encoding="utf-8"))
    config = {"text_config": golden["text"], "vision_config": golden["vision"], "image_token_id": image.IMAGE_PAD,
              "vision_start_token_id": image.VISION_START, "vision_end_token_id": image.VISION_END, "tie_word_embeddings": False}
    model, mmproj = image.qwen4_files(kind)
    adapted = file_reference.FileReference([Path(model)], config, max_tokens=256, max_decoded_bytes=1 << 20, mmproj=Path(mmproj))
    with test.assertRaisesRegex(ValueError, "needs an image"):
        adapted.forward(torch.tensor([golden["cases"][0]["ids"]], dtype=torch.long))
    maximum = 0.0
    for case in golden["cases"]:
        images = [load_image(str(data / "images" / name)) for name in case["images"]]
        feat = vision_reference.processor(vision_reference.MIN_PIXELS, case["max_pixels"] or vision_reference.MAX_PIXELS)(images=images, return_tensors="pt")
        ids = torch.tensor([case["ids"]], dtype=torch.long)
        with torch.inference_mode():
            got = adapted.forward(ids, pixel_values=feat["pixel_values"].to(torch.float32), image_grid_thw=feat["image_grid_thw"]).logits[0]
        maximum = max(maximum, (got - torch.tensor(case["logits"], dtype=torch.float32)).abs().max().item())
        with test.assertRaisesRegex(ValueError, "image token count"):
            adapted.forward(ids[:, :-1], pixel_values=feat["pixel_values"].to(torch.float32), image_grid_thw=feat["image_grid_thw"][:1] * 2)
    test.assertLessEqual(maximum, 2e-5)
    test.assertTrue(all(parameter.is_meta for parameter in adapted.model.parameters()))
    print("%s image path: %d cases through HF's tower on the mmproj's weights, max logit error %g against HF's full forward" % (kind, len(golden["cases"]), maximum))


class PinnedHFAdapters(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.torch, _ = file_reference.environment()
        cls.torch.set_num_threads(1)

    def test_sdpa_source_pin_refused_before_model_allocation(self):
        with patch.object(file_reference, "environment", return_value=(self.torch, None)), \
             patch.object(file_reference.reference, "_sha256_file", return_value="0" * 64) as digest, \
             patch.object(file_reference, "Shards") as shards, \
             patch("transformers.models.qwen4_exp.modeling_qwen4_exp.Qwen4ExpForCausalLM") as model:
            with self.assertRaisesRegex(ValueError, "SDPA integration source hash"):
                file_reference.FileReference([], qwen4exp_reference.TINY_CONFIG, attention="sdpa")
            self.assertEqual(digest.call_args.args[0].name, "sdpa_attention.py")
            shards.assert_not_called()
            model.assert_not_called()
        self.assertEqual(len(qwen4exp_reference.SOURCE_SHA256), 3)

    def test_original_hf_sdpa_selection_routes_and_head_geometry(self):
        from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
        from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM
        torch = self.torch
        for production_heads, length in ((False, 2057), (True, 129)):
            config = dict(qwen4exp_reference.TINY_CONFIG, num_hidden_layers=4,
                          layer_types=["linear_attention", "qwen_sparse_attention"] * 2,
                          max_position_embeddings=4096, indexer_compress_ratio=4, indexer_budget=2048)
            if production_heads:
                config.update(num_attention_heads=24, num_key_value_heads=2, head_dim=256, indexer_head_dim=128,
                              rope_parameters=dict(rope_theta=10000000.0, rope_type="default", partial_rotary_factor=.25,
                                                   mrope_section=[11, 11, 10]))
            hf_config = Qwen4ExpTextConfig(**config)
            hf_config._attn_implementation = "sdpa"
            hf_config._experts_implementation = "eager"
            torch.manual_seed(qwen4exp_reference.SEED + 19)
            model = Qwen4ExpForCausalLM(hf_config).eval().requires_grad_(False)
            with torch.no_grad():
                for name, parameter in model.named_parameters():
                    if name.endswith("hc_norm.weight"):
                        parameter.copy_((torch.arange(parameter.numel()).reshape(parameter.shape) % 7 - 3) / 16)
                    elif name.endswith(".ple.conv1d.weight"):
                        parameter.normal_(0, .01)
            ids = ((torch.arange(length) * 7 + 2) % 30 + 1)[None, :]
            for position in (62, 127, 2047, 2052):
                if position < length:
                    ids[0, position] = config["eos_token_id"]
            selected, routes, handles = [], [], []
            for name, module in model.named_modules():
                if name.endswith(".indexer"):
                    def mask(module, args, output):
                        selected.append((output == 0 if output.is_floating_point() else output).clone())
                    handles.append(module.register_forward_hook(mask))
                elif name.endswith(".mlp.gate"):
                    handles.append(module.register_forward_hook(lambda module, args, output: routes.append(output[2].clone())))
            try:
                with torch.inference_mode():
                    model.set_attn_implementation("eager")
                    expected = model(ids, use_cache=False).logits
                    old_selected, old_routes = selected[:], routes[:]
                    selected.clear()
                    routes.clear()
                    model.set_attn_implementation("sdpa")
                    if production_heads:
                        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
                            actual = model(ids, use_cache=False).logits
                        self.assertIn("aten::_scaled_dot_product_flash_attention_for_cpu", {event.key for event in profile.key_averages()})
                    else:
                        actual = model(ids, use_cache=False).logits
                self.assertEqual(len(selected), 2)
                self.assertEqual(len(routes), 4)
                self.assertTrue(all(torch.equal(a, b) for a, b in zip(old_selected, selected)))
                self.assertTrue(all(torch.equal(a, b) for a, b in zip(old_routes, routes)))
                error = (actual - expected).abs().max().item()
                self.assertLessEqual(error, 2e-7)
                print("HF eager/SDPA: %d tokens, production heads %s, selected sets/router IDs identical, max logit error %.9g"
                      % (length, production_heads, error))
            finally:
                for handle in handles:
                    handle.remove()

    def test_nonselfinverse_value_head_order_and_nonzero_hyper_norms(self):
        from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
        from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM
        torch = self.torch
        config = dict(qwen4exp_reference.TINY_CONFIG, linear_num_value_heads=6)
        hf_config = Qwen4ExpTextConfig(**config)
        hf_config._attn_implementation = hf_config._experts_implementation = "eager"
        torch.manual_seed(qwen4exp_reference.SEED + 2)
        full = Qwen4ExpForCausalLM(hf_config).eval().requires_grad_(False)
        with torch.no_grad():
            for name, parameter in full.named_parameters():
                if name.endswith("hc_norm.weight"):
                    parameter.copy_((torch.arange(parameter.numel()).reshape(parameter.shape) % 7 - 3) / 16)
        state = {name: (tuple(value.shape), value.reshape(-1).tolist()) for name, value in full.state_dict().items()}
        with tempfile.TemporaryDirectory(prefix="qwen4exp_nonselfinverse_") as directory:
            path = Path(directory) / "model.gguf"
            qwen4exp.write_qwen4exp(path, config, state)
            adapted = file_reference.FileReference([path], config)
            order = qwen4exp._v_order(2, 6)
            self.assertNotEqual(order, adapted.head_order)
            ids = torch.tensor([qwen4exp_reference.CASES[0]["input_ids"]], dtype=torch.long)
            with torch.inference_mode():
                error = (adapted.forward(ids).logits - full(ids, use_cache=False).logits).abs().max().item()
            self.assertLessEqual(error, 2e-7)
            print("Qwen4Exp Hv6/Hk2 nonselfinverse order with nonzero HC norms: max logit error %.9g; mapping roundtrip %s"
                  % (error, adapted.mapping_roundtrip))

    def test_wide_vocabulary_nll_uses_float64_scoring(self):
        torch = self.torch
        vocab = 248320
        logits = torch.full((3, vocab), -10.0, dtype=torch.float32)
        logits[0, 0] = 0.0
        logits[1, -1] = 0.0
        ids = torch.tensor([1, 0, vocab - 1], dtype=torch.long)
        original = logits.clone()
        expected = math.log(math.fsum([1.0] + [math.exp(-10.0)] * (vocab - 1)))
        got = file_reference.score_nll(torch, logits, ids)
        old = torch.nn.functional.cross_entropy(logits[:-1], ids[1:], reduction="none")
        self.assertEqual(got.dtype, torch.float64)
        self.assertTrue(torch.equal(logits, original))
        self.assertLessEqual(max(abs(value - expected) for value in got.tolist()), 2e-14)
        error = max(abs(value - expected) for value in old.tolist())
        self.assertGreater(error, 1e-6)
        self.assertEqual(file_reference.score_nll(torch, logits[:1], ids[:1]).numel(), 0)
        print("Wide-vocabulary NLL: float64 analytic error %.9g; former F32 cross-entropy error %.9g"
              % (max(abs(value - expected) for value in got.tolist()), error))

    def test_image_rows_through_hf_tower_on_mmproj_weights(self):
        check_image_rows(self, "qwen4exp")

    def test_original_hf_full_cached_and_failure_recovery(self):
        from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
        from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM
        torch = self.torch
        artifact = Path(__file__).resolve().parent / "data" / "qwen4exp_reference.json"
        document = json.loads(artifact.read_text(encoding="utf-8"))
        config = document["config"]
        state = qwen4exp.state_from_document(document)
        hf_config = Qwen4ExpTextConfig(**config)
        hf_config._attn_implementation = "eager"
        hf_config._experts_implementation = "eager"
        full = Qwen4ExpForCausalLM(hf_config).eval().requires_grad_(False)
        grouped_config = Qwen4ExpTextConfig(**config)
        grouped_config._attn_implementation = "eager"
        grouped = Qwen4ExpForCausalLM(grouped_config).eval().requires_grad_(False)
        original = {name: torch.tensor(values, dtype=torch.int64 if name.endswith(("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes")) else torch.float32).reshape(shape)
                    for name, (shape, values) in state.items()}
        full.load_state_dict(original, strict=True)
        grouped.load_state_dict(original, strict=True)
        self.assertEqual(full.config._experts_implementation, "eager")
        self.assertEqual(grouped.config._experts_implementation, "grouped_mm")
        metadata, tensors = qwen4exp.map_qwen4exp(config, state)
        with tempfile.TemporaryDirectory(prefix="qwen4exp_hf_file_") as directory:
            root = Path(directory)
            first, second = root / "first.gguf", root / "ple.gguf"
            metadata = dict(metadata, **{"split.no": (4, 0), "split.count": (4, 2), "split.tensors.count": (10, len(tensors))})
            ordinary = [tensor for tensor in tensors if tensor[0] != "per_layer_token_embd.weight"]
            table = [tensor for tensor in tensors if tensor[0] == "per_layer_token_embd.weight"]
            spec_decode.write_gguf(first, metadata, ordinary)
            spec_decode.write_gguf(second, {"split.no": (4, 1), "split.count": (4, 2), "split.tensors.count": (10, len(tensors))}, table)
            adapted = file_reference.FileReference([first, second], config, max_tokens=32, max_decoded_bytes=1 << 20)
            reads = []
            decode_span = spec_decode.GGUF.decode_span

            def observed(file, tensor, start, count, numpy=True, tensor_sources=None):
                reads.append((tensor.name, start, count, tensor.count))
                return decode_span(file, tensor, start, count, numpy, tensor_sources)

            maximum = 0.0
            grouped_difference = 0.0
            router_ids = {"eager": [], "grouped": [], "adapted": []}
            router_hooks = []
            for label, model in (("eager", full), ("grouped", grouped), ("adapted", adapted.model)):
                for layer in model.model.layers:
                    def capture(module, args, output, label=label):
                        router_ids[label].append(output[2].tolist())
                    router_hooks.append(layer.mlp.gate.register_forward_hook(capture))
            with patch.object(spec_decode.GGUF, "decode_span", observed), torch.inference_mode():
                for case in document["cases"]:
                    ids = torch.tensor([case["input_ids"]], dtype=torch.long)
                    for recorded in router_ids.values():
                        recorded.clear()
                    expected = full(ids, use_cache=False).logits
                    grouped_logits = grouped(ids, use_cache=False).logits
                    canonical = torch.tensor(case["full_logits"], dtype=torch.float32).unsqueeze(0)
                    self.assertLessEqual((grouped_logits - canonical).abs().max().item(), 2e-7)
                    grouped_difference = max(grouped_difference, (expected - grouped_logits).abs().max().item())
                    got = adapted.forward(ids).logits
                    self.assertEqual(router_ids["eager"], router_ids["grouped"])
                    self.assertEqual(router_ids["eager"], router_ids["adapted"])
                    error = (expected - got).abs().max().item()
                    maximum = max(maximum, error)
                    self.assertLessEqual(error, 2e-7)
                    if case is document["cases"][0]:
                        target_count = ids.shape[1] - 1
                        nondivisor = next((rows for rows in range(2, target_count)
                                           if target_count % rows), target_count + 1)
                        expected_nll = file_reference.score_nll(torch, expected[0], ids[0])
                        before_hooks = [(dict(module._forward_pre_hooks), dict(module._forward_hooks))
                                        for module in adapted.model.modules()]
                        for rows in (1, nondivisor, max(1, target_count - 1), target_count + 1):
                            with patch.object(adapted, "load", wraps=adapted.load) as load:
                                actual_nll = adapted.sequence_nll(ids, rows=rows)
                            self.assertEqual(actual_nll.numel(), target_count)
                            self.assertEqual(actual_nll.dtype, torch.float64)
                            self.assertLessEqual((actual_nll - expected_nll).abs().max().item(), 4e-7)
                            self.assertEqual(sum(call.args[1] == "lm_head." for call in load.call_args_list), 1)
                            self.assertTrue(all(parameter.is_meta for parameter in adapted.model.parameters()))
                            self.assertTrue(all(embedding.weight.numel() == 0 for embedding in adapted.ple_embeddings))
                            self.assertEqual([(dict(module._forward_pre_hooks), dict(module._forward_hooks))
                                              for module in adapted.model.modules()], before_hooks)
                    full_cache = adapted_cache = None
                    start = 0
                    for length in document["slice_lengths"]:
                        part = ids[:, start:start + length]
                        expected_step = full(part, past_key_values=full_cache, use_cache=True)
                        actual_step = adapted.forward(part, past_key_values=adapted_cache, use_cache=True)
                        full_cache, adapted_cache = expected_step.past_key_values, actual_step.past_key_values
                        error = (expected_step.logits - actual_step.logits).abs().max().item()
                        maximum = max(maximum, error)
                        self.assertLessEqual(error, 2e-7)
                        start += length
                    if case["decode_token"] is not None:
                        token = torch.tensor([[case["decode_token"]]], dtype=torch.long)
                        expected_step = full(token, past_key_values=full_cache, use_cache=True)
                        actual_step = adapted.forward(token, past_key_values=adapted_cache, use_cache=True)
                        self.assertLessEqual((expected_step.logits - actual_step.logits).abs().max().item(), 2e-7)
            for hook in router_hooks:
                hook.remove()
            a_error = 0.0
            norm_error = 0.0
            for name, shape in adapted.expected.items():
                if name.endswith(".A_log") or ("norm" in name and name.endswith(".weight")):
                    error = (torch.from_numpy(adapted._parts(name, shape)) - original[name]).abs().max().item()
                    if name.endswith(".A_log"):
                        a_error = max(a_error, error)
                    else:
                        norm_error = max(norm_error, error)
            for name, _, count, total in reads:
                if name.endswith(("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")) or name == "per_layer_token_embd.weight":
                    self.assertLess(count, total, name)
            self.assertFalse(any(not parameter.is_meta for parameter in adapted.model.parameters()))
            self.assertTrue(all(embedding.weight.numel() == 0 for embedding in adapted.ple_embeddings))
            self.assertFalse(any(module._forward_pre_hooks or module._forward_hooks for module in adapted.model.modules()))

            def fail(name, module):
                if name == "model.layers.1":
                    raise RuntimeError("injected reference failure")
            ids = torch.tensor([document["cases"][0]["input_ids"]], dtype=torch.long)
            with self.assertRaisesRegex(RuntimeError, "injected"):
                adapted.forward(ids, on_load=fail)
            self.assertTrue(all(parameter.is_meta for parameter in adapted.model.parameters()))
            self.assertFalse(any(module._forward_pre_hooks or module._forward_hooks for module in adapted.model.modules()))
            with torch.inference_mode():
                self.assertLessEqual((adapted.forward(ids).logits - full(ids, use_cache=False).logits).abs().max().item(), 2e-7)
            def fail_head(name, module):
                if name == "lm_head":
                    raise RuntimeError("injected head callback failure")
            with self.assertRaisesRegex(RuntimeError, "head callback"):
                adapted.sequence_nll(ids, rows=3, on_load=fail_head)
            self.assertTrue(all(parameter.is_meta for parameter in adapted.model.parameters()))
            self.assertTrue(all(embedding.weight.numel() == 0 for embedding in adapted.ple_embeddings))
            self.assertFalse(any(module._forward_pre_hooks or module._forward_hooks for module in adapted.model.modules()))
            expected_nll = file_reference.score_nll(torch, full(ids, use_cache=False).logits[0], ids[0])
            self.assertLessEqual((adapted.sequence_nll(ids, rows=3) - expected_nll).abs().max().item(), 4e-7)
            with patch.object(adapted.model.lm_head, "forward", side_effect=RuntimeError("injected head scoring failure")):
                with self.assertRaisesRegex(RuntimeError, "head scoring"):
                    adapted.sequence_nll(ids, rows=3)
            self.assertTrue(all(parameter.is_meta for parameter in adapted.model.parameters()))
            self.assertFalse(any(module._forward_pre_hooks or module._forward_hooks for module in adapted.model.modules()))
            with patch.object(adapted.model.lm_head, "forward", return_value=torch.full((3, config["vocab_size"]), float("nan"))):
                with self.assertRaisesRegex(ValueError, "nonfinite"):
                    adapted.sequence_nll(ids, rows=3)
            self.assertTrue(all(parameter.is_meta for parameter in adapted.model.parameters()))
            self.assertLessEqual((adapted.sequence_nll(ids, rows=3) - expected_nll).abs().max().item(), 4e-7)
            for rows in (0, -1, 1.5, True):
                with self.assertRaisesRegex(ValueError, "row count"):
                    adapted.sequence_nll(ids, rows=rows)
            with self.assertRaisesRegex(ValueError, "token limit"):
                adapted.sequence_nll(ids[:, :1])
            complete = adapted.forward(ids).logits[0]
            all_values = file_reference.output_values(torch, complete, ids[0])
            self.assertEqual(all_values["logits"], complete.tolist())
            self.assertEqual(all_values["nll"], file_reference.score_nll(torch, complete, ids[0]).tolist())
            self.assertEqual(all_values["output_coverage"], "all")
            self.assertEqual(all_values["scoring_scope"], "whole-sequence next-token targets")
            for keep in (1, ids.shape[1] + 1):
                selected = adapted.forward(ids, logits_to_keep=keep).logits[0]
                self.assertLessEqual((selected - complete[-keep:]).abs().max().item(), 2e-7)
                summary = file_reference.output_values(torch, selected, ids[0], top=5)
                self.assertEqual(summary["n_scored"], selected.shape[0] - 1)
            picks = torch.tensor([0, 3], dtype=torch.long)
            self.assertLessEqual((adapted.forward(ids, logits_to_keep=picks).logits[0] - complete[picks]).abs().max().item(), 2e-7)
            tail = adapted.forward(ids, logits_to_keep=4).logits[0]
            self.assertLessEqual((tail - complete[-4:]).abs().max().item(), 2e-7)
            values = file_reference.output_values(torch, tail, ids[0], top=5)
            self.assertNotIn("logits", values)
            self.assertEqual(values["positions"], list(range(ids.shape[1] - 4, ids.shape[1])))
            self.assertEqual(values["output_coverage"], "tail")
            self.assertEqual(values["n_scored"], 3)
            self.assertEqual(values["nll"], file_reference.score_nll(torch, tail, ids[0, -4:]).tolist())
            self.assertEqual(values["nll_target_positions"], list(range(ids.shape[1] - 3, ids.shape[1])))
            self.assertEqual(values["nll_target_ids"], ids[0, -3:].tolist())
            self.assertEqual(values["nll_target_logits"], tail[:-1].gather(1, ids[0, -3:, None]).squeeze(1).tolist())
            for row, ranking, logits in zip(tail, values["top_ids"], values["top_logits"]):
                expected_ids = sorted(range(row.numel()), key=lambda token: (-row[token].item(), token))[:5]
                self.assertEqual(ranking, expected_ids)
                self.assertEqual(logits, row[ranking].tolist())
            tied = file_reference.output_values(torch, torch.tensor([[1., 2., 2., 2., 0.]]), torch.tensor([1]), top=2)
            self.assertEqual(tied["top_ids"], [[1, 2]])
            self.assertEqual(tied["nll"], [])
            self.assertEqual(tied["nll_target_logits"], [])
            self.assertIsNone(tied["perplexity"])
            outside = file_reference.output_values(torch, torch.tensor([[4., 3., 2., 1., -5.], [5., 4., 3., -6., 2.], [1., 0., 0., 0., 0.]]),
                                                  torch.tensor([1, 2, 0, 4, 3]), top=2)
            self.assertEqual(outside["nll_target_positions"], [3, 4])
            self.assertEqual(outside["nll_target_ids"], [4, 3])
            self.assertEqual(outside["nll_target_logits"], [-5., -6.])
            self.assertTrue(all(target not in top for target, top in zip(outside["nll_target_ids"], outside["top_ids"])))
            sdpa = file_reference.FileReference([first, second], config, attention="sdpa")
            self.assertEqual(sdpa.attention_source_sha256, {"integrations/sdpa_attention.py": file_reference.SDPA_SOURCE_SHA256})
            self.assertEqual(adapted.attention_source_sha256, {})
            self.assertLessEqual((sdpa.forward(ids, logits_to_keep=4).logits[0] - tail).abs().max().item(), 2e-7)
            config_path, ids_path, output = root / "config.json", root / "ids.json", root / "output.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            ids_path.write_text(json.dumps(ids[0].tolist()), encoding="utf-8")
            default_output = root / "default.json"
            with patch.object(file_reference, "FileReference", return_value=adapted) as constructor:
                file_reference.main(["--config", str(config_path), "--gguf", str(first), str(second),
                                     "--input-ids", ids_path.read_text(encoding="utf-8"), "--output", str(default_output)])
                self.assertEqual(constructor.call_args.kwargs["attention"], "eager")
            default = json.loads(default_output.read_text(encoding="utf-8"))
            self.assertEqual(default["attention"], "eager")
            self.assertEqual(default["logits"], complete.tolist())
            self.assertEqual(default["nll"], all_values["nll"])
            self.assertEqual((default["last"], default["top"]), (0, 0))
            arguments = ["--config", str(config_path), "--gguf", str(first), str(second), "--input-ids-file", str(ids_path),
                         "--output", str(output), "--attention", "sdpa", "--last", "4", "--top", "5"]
            with patch.object(file_reference, "FileReference", return_value=sdpa) as constructor:
                file_reference.main(arguments)
                self.assertEqual(constructor.call_args.kwargs["attention"], "sdpa")
            written = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(written["attention"], "sdpa")
            self.assertEqual(written["attention_source_sha256"], sdpa.attention_source_sha256)
            self.assertEqual(written["transformers_source_sha256"], qwen4exp_reference.SOURCE_SHA256)
            self.assertEqual(written["positions"], values["positions"])
            self.assertEqual(written["top_ids"], values["top_ids"])
            self.assertEqual(written["scoring_scope"], "tail next-token targets")
            self.assertNotIn("logits", written)
            self.assertEqual(set(root.iterdir()), {first, second, config_path, ids_path, output, default_output})
            with self.assertRaisesRegex(ValueError, "token limit"):
                adapted.forward(torch.zeros((1, 33), dtype=torch.long))
            with self.assertRaisesRegex(ValueError, "outside vocabulary"):
                adapted.forward(torch.tensor([[config["vocab_size"]]], dtype=torch.long))
            print("Qwen4Exp file-exact adapters: three full prompts, cached slices, two decode steps, selected rows/experts and failure recovery; max logit error %.9g" % maximum)
            print("HF eager vs canonical grouped_mm max logit difference %.9g; all full-prompt router IDs identical; inverse A_log error %.9g, norm offset error %.9g"
                  % (grouped_difference, a_error, norm_error))


class PinnedHFQwen4(unittest.TestCase):
    """The qwen4 and qwen4moe file references against full HF under the reference's indexer tie rule, run by hand in the Qwen4 reference environment."""

    INTEGER = ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes")
    INDEXER = "indexer.index_qk_proj.weight"

    def family(self, variant, zero_indexer=False):
        """The variant's reference document, its state and full eager HF on that state, the indexer projections zeroed on request."""
        torch, _ = file_reference.environment(variant)
        torch.set_num_threads(1)
        family = qwen4exp_reference.FAMILIES[variant]
        document = json.loads((Path(__file__).resolve().parent / "data" / family["files"][0]).read_text(encoding="utf-8"))
        state = qwen4exp.state_from_document(document)
        if zero_indexer:
            state = {name: (shape, [0.0] * len(values) if name.endswith(self.INDEXER) else values) for name, (shape, values) in state.items()}
        module = family["module"]
        configuration = importlib.import_module("transformers.models.%s.configuration_%s" % (module, module))
        modeling = importlib.import_module("transformers.models.%s.modeling_%s" % (module, module))
        hf_config = getattr(configuration, family["config_class"])(**document["constructor_config"])
        hf_config._attn_implementation = "eager"
        hf_config._experts_implementation = "eager"
        full = getattr(modeling, family["model_class"])(hf_config).eval().requires_grad_(False)
        full.load_state_dict({name: torch.tensor(values, dtype=torch.int64 if name.endswith(self.INTEGER) else torch.float32).reshape(shape)
                              for name, (shape, values) in state.items()}, strict=True)
        return torch, document, state, full

    def check_case(self, torch, full, adapted, ids):
        """One case's adapted logits and indexer cuts against full HF's under the same tie rule; returns the cuts and the error."""
        ties = qwen4exp_reference._IndexerTies(full, torch)
        try:
            with torch.inference_mode(), ties.mode:
                expected = full(ids, use_cache=False).logits
            recorded = ties.record()
        finally:
            ties.close()
        got = adapted.forward(ids).logits
        self.assertEqual(adapted.indexer_cuts, recorded)
        error = (expected - got).abs().max().item()
        self.assertLessEqual(error, 2e-7)
        return recorded, error

    def compare(self, variant, directory, zero_indexer=False, merged=False):
        """Every case of the variant checked by check_case; returns the cuts and the largest error."""
        torch, document, state, full = self.family(variant, zero_indexer)
        path = Path(directory) / (variant + ".gguf")
        qwen4exp.write_qwen4exp(path, document["config"], state, merged=merged)
        adapted = file_reference.FileReference([path], document["config"], max_tokens=32, max_decoded_bytes=1 << 20)
        self.assertEqual(adapted.variant, variant)
        self.assertTrue(document["cases"])
        cuts, maximum = [], 0.0
        for case in document["cases"]:
            recorded, error = self.check_case(torch, full, adapted, torch.tensor([case["input_ids"]], dtype=torch.long))
            cuts.append(recorded)
            maximum = max(maximum, error)
        return cuts, maximum

    def test_families_match_full_hf_under_the_tie_rule(self):
        for variant in ("qwen4", "qwen4moe"):
            reads = []
            decode_span = spec_decode.GGUF.decode_span

            def observed(file, tensor, start, count, numpy=True, tensor_sources=None):
                reads.append(tensor.name)
                return decode_span(file, tensor, start, count, numpy, tensor_sources)

            with tempfile.TemporaryDirectory(prefix=variant + "_hf_file_") as directory, \
                 patch.object(spec_decode.GGUF, "decode_span", observed):
                cuts, maximum = self.compare(variant, directory)
            self.assertTrue(all(cut["other_cuts"] > 0 for cut in cuts))
            self.assertEqual(any("_exps" in name for name in reads), variant == "qwen4moe")
            self.assertTrue(variant != "qwen4" or any(name.endswith("ffn_up.weight") for name in reads))
            print("%s file-exact reference: %d cases, indexer cuts %s, max logit error %.9g" % (variant, len(cuts), cuts, maximum))

    def test_exact_ties_follow_the_rule_with_zeroed_indexer_projections(self):
        for variant in ("qwen4", "qwen4moe"):
            with tempfile.TemporaryDirectory(prefix=variant + "_ties_") as directory:
                cuts, maximum = self.compare(variant, directory, zero_indexer=True)
            self.assertTrue(all(cut["equal_score_cuts"] > 0 and cut["other_cuts"] == 0 for cut in cuts))
            print("%s exact-tie witness: indexer cuts %s, max logit error %.9g" % (variant, cuts, maximum))

    def test_merged_pairs_are_read_as_their_halves(self):
        """A file holding each pair of qwen4exp.MERGED_PAIRS as one tensor gives its split file's cuts and holds to full HF; a pair beside a half of its own or a row short is refused by name."""
        for variant in ("qwen4", "qwen4moe"):
            reads = set()
            decode_span = spec_decode.GGUF.decode_span

            def observed(file, tensor, start, count, numpy=True, tensor_sources=None):
                reads.add(tensor.name)
                return decode_span(file, tensor, start, count, numpy, tensor_sources)

            with tempfile.TemporaryDirectory(prefix=variant + "_merged_") as directory:
                split, _ = self.compare(variant, directory)
                with patch.object(spec_decode.GGUF, "decode_span", observed):
                    cuts, maximum = self.compare(variant, directory, merged=True)
            self.assertEqual(cuts, split)
            for first, second, joined in qwen4exp.MERGED_PAIRS:
                self.assertTrue(any(name.endswith("." + joined + ".weight") for name in reads), joined)
                self.assertFalse(any(name.endswith(("." + first + ".weight", "." + second + ".weight")) for name in reads), joined)
            print("%s merged pairs: indexer cuts %s, max logit error %.9g" % (variant, cuts, maximum))
        _, document, state, _ = self.family("qwen4moe")
        metadata, tensors = qwen4exp.map_qwen4exp(document["config"], state)
        merged = qwen4exp.merge_tensors(tensors)
        with tempfile.TemporaryDirectory(prefix="qwen4moe_merged_refusal_") as directory:
            path = Path(directory) / "qwen4moe.gguf"
            for first, second, joined in qwen4exp.MERGED_PAIRS:
                name, shape, kind, data = next(tensor for tensor in merged if tensor[0].endswith("." + joined + ".weight"))
                for half in (first, second):
                    beside = next(tensor for tensor in tensors if tensor[0] == name.replace(joined, half))
                    spec_decode.write_gguf(path, metadata, merged + [beside])
                    with self.assertRaisesRegex(ValueError, "holds both %s and %s" % (re.escape(name), re.escape(beside[0]))):
                        file_reference.FileReference([path], document["config"])
                short = (name, [shape[0], shape[1] - 1], kind, data[:len(data) // shape[1] * (shape[1] - 1)])
                spec_decode.write_gguf(path, metadata, [short if tensor[0] == name else tensor for tensor in merged])
                with self.assertRaisesRegex(ValueError, "unexpected GGUF tensor shape: " + re.escape(name)):
                    file_reference.FileReference([path], document["config"])

    def test_cut_within_the_margin_floor_is_refused_and_recovers(self):
        torch, document, state, full = self.family("qwen4")
        with tempfile.TemporaryDirectory(prefix="qwen4_floor_") as directory:
            path = Path(directory) / "qwen4.gguf"
            qwen4exp.write_qwen4exp(path, document["config"], state)
            adapted = file_reference.FileReference([path], document["config"], max_tokens=32, max_decoded_bytes=1 << 20)
            ids = torch.tensor([document["cases"][0]["input_ids"]], dtype=torch.long)
            with patch.object(qwen4exp_reference, "INDEXER_MARGIN_FLOOR", 1e9), \
                 self.assertRaisesRegex(RuntimeError, "within"):
                adapted.forward(ids)
            self.assertIsNone(adapted.indexer_cuts)
            self.check_case(torch, full, adapted, ids)

    def test_routes_are_followed_only_where_hf_cannot_order_the_experts(self):
        # Layer 1's router is zero, so its four experts tie at every position and HF's top 2 is any pair; layer 0's scores order its experts.
        from array import array
        torch, document, state, _ = self.family("qwen4moe")
        gate = "model.layers.1.mlp.gate.weight"
        state = dict(state)
        state[gate] = (state[gate][0], [0.0] * len(state[gate][1]))
        ids = torch.tensor([document["cases"][0]["input_ids"]], dtype=torch.long)
        n = ids.shape[1]
        with tempfile.TemporaryDirectory(prefix="qwen4moe_routes_") as directory:
            root = Path(directory)

            def reference_on(values, name):
                path = root / (name + ".gguf")
                qwen4exp.write_qwen4exp(path, document["config"], values)
                return file_reference.FileReference([path], document["config"], max_tokens=32, max_decoded_bytes=1 << 20)
            adapted = reference_on(state, "tied")
            # HF's own picks and router logits, which llmx-route-probe writes as llmx's, in records of 5 rows, then read back.
            seen = {}

            def keep(i):
                def hook(module, args, out):
                    seen[i] = (out[0].clone(), out[2].clone())
                return hook
            hooks = [adapted.model.model.layers[i].mlp.gate.register_forward_hook(keep(i)) for i in range(2)]
            own = adapted.forward(ids).logits
            for hook in hooks:
                hook.remove()
            self.assertIsNone(adapted.routes_followed)
            pair = sorted(seen[1][1][0].tolist())
            self.assertTrue(all(sorted(row) == pair for row in seen[1][1].tolist()))
            other = sorted(set(range(4)) - set(pair))

            def routes(picks):
                file = root / "routes"
                with open(file, "wb") as f:
                    for i, (logits, hf) in sorted(seen.items()):
                        chosen = picks(i, hf)
                        for begin in range(0, n, 5):
                            rows = min(5, n - begin)
                            f.write(struct.pack("<iiii", i, rows, 2, 4))
                            f.write(array("I", chosen[begin:begin + rows].flatten().tolist()).tobytes())
                            f.write(array("f", logits[begin:begin + rows].flatten().tolist()).tobytes())
                return file_reference.read_routes(file)
            # llmx's pair at the tie is HF's model with those two experts moved into the slots of HF's own pair.
            order = list(range(4))
            for a, b in zip(pair, other):
                order[a], order[b] = b, a
            swapped = dict(state)
            for name in ("model.layers.1.mlp.experts.gate_up_proj", "model.layers.1.mlp.experts.down_proj"):
                shape, values = state[name]
                swapped[name] = (shape, torch.tensor(values).reshape(shape)[order].flatten().tolist())
            expected = reference_on(swapped, "swapped").forward(ids).logits
            got = adapted.forward(ids, routes=routes(lambda i, hf: torch.tensor([other] * n) if i == 1 else hf)).logits
            self.assertLessEqual(float((got - expected).abs().max()), 1e-6)
            self.assertGreater(float((got - own).abs().max()), 1e-3)
            summary = adapted.routes_followed
            self.assertEqual((summary["followed"], summary["exact_ties"], summary["beyond"], summary["first_differing_position"]), (n, n, 0, 0))
            self.assertTrue(all(p["layer"] == 1 and p["llmx_only"] == other for p in summary["picks"]))

            # A second pick that layer 0's scores order is not HF's to give up: it stays HF's own and is counted beyond the margin.
            def beyond(i, hf):
                if i == 1:
                    return hf
                return torch.tensor([[row[0], min(set(range(4)) - set(row))] for row in hf.tolist()])
            got = adapted.forward(ids, routes=routes(beyond)).logits
            self.assertTrue(torch.equal(got, own))
            self.assertEqual((adapted.routes_followed["beyond"], adapted.routes_followed["followed"]), (n, 0))
            with self.assertRaisesRegex(ValueError, "name layers"):
                adapted.forward(ids, routes={0: routes(beyond)[0]})
        print("qwen4moe router tie: llmx's pair taken at %d positions, %d picks beyond the margin kept HF's" % (summary["followed"], n))

    def test_record_mode_keeps_hf_selections_and_lists_every_cut_within_the_floor(self):
        torch, document, state, full = self.family("qwen4")
        with tempfile.TemporaryDirectory(prefix="qwen4_record_") as directory:
            path = Path(directory) / "qwen4.gguf"
            qwen4exp.write_qwen4exp(path, document["config"], state)
            refused = file_reference.FileReference([path], document["config"], max_tokens=32, max_decoded_bytes=1 << 20)
            recorder = file_reference.FileReference([path], document["config"], max_tokens=32, max_decoded_bytes=1 << 20, indexer_ties="record")
            ids = torch.tensor([document["cases"][0]["input_ids"]], dtype=torch.long)
            expected, clean = refused.forward(ids).logits, recorder.forward(ids).logits
            self.assertTrue(torch.equal(expected, clean))
            self.assertEqual(recorder.indexer_cuts["cuts_within_floor"], 0)
            self.assertIs(recorder.indexer_cuts["tie_clear"], True)
            self.assertEqual({key: recorder.indexer_cuts[key] for key in refused.indexer_cuts}, refused.indexer_cuts)
            with patch.object(qwen4exp_reference, "INDEXER_MARGIN_FLOOR", 1e9):
                got = recorder.forward(ids).logits
            cuts = recorder.indexer_cuts
            self.assertTrue(torch.equal(got, expected))
            self.assertIs(cuts["tie_clear"], False)
            self.assertEqual(cuts["margin_floor"], 1e9)
            self.assertEqual(cuts["cuts_within_floor"], cuts["equal_score_cuts"] + cuts["other_cuts"])
            self.assertEqual(len(cuts["within_floor"]), cuts["cuts_within_floor"])
            self.assertEqual(sum(cuts["layers_within_floor"].values()), cuts["cuts_within_floor"])
            # Each cut names its query's position and the blocks on either side of it; HF scores one query per top-k, and a query with more complete blocks than the budget keeps has a cut.
            self.assertTrue(all(isinstance(layer, int) and 0 <= position < ids.shape[1] and kept != dropped
                                for layer, position, _, kept, dropped in cuts["within_floor"]))
            ratio, budget = document["config"]["indexer_compress_ratio"], document["config"]["indexer_budget"]
            cut = [q for q in range(ids.shape[1]) if (q + 1) // ratio > budget // ratio]
            for layer in {entry[0] for entry in cuts["within_floor"]}:
                self.assertEqual([entry[1] for entry in cuts["within_floor"] if entry[0] == layer], cut)
            self.assertEqual(min(entry[2] for entry in cuts["within_floor"]), min(cuts["minimum_cut_margin"], cuts["minimum_distance_from_equal_scores"] or math.inf))

    def test_image_rows_through_hf_tower_on_mmproj_weights(self):
        self.torch = file_reference.environment("qwen4moe")[0]
        check_image_rows(self, "qwen4moe")

    def test_tile_rounding_arm(self):
        """The 16k record's `tile` arm rounds to binary16 the inputs of the dense Q8_0 and Q4_K products, K and V, and nothing else: not the routed experts', nor another type's."""
        torch, _ = file_reference.environment("qwen4moe")
        family, rng, root = qwen4exp_reference.FAMILIES["qwen4moe"], random.Random(2505), Path(__file__).resolve().parents[1]
        document = json.loads((root / "tests" / "data" / family["files"][0]).read_text(encoding="utf-8"))
        wide = dict(hidden_size=256, head_dim=128, moe_intermediate_size=256, shared_expert_intermediate_size=256, hc_lowrank=32, num_hidden_layers=4,
                    layer_types=document["config"]["layer_types"] * 2, indexer_head_dim=64,
                    rope_parameters=dict(document["config"]["rope_parameters"], mrope_section=[11, 11, 10]))
        config = dict(document["config"], **wide)
        module = "transformers.models.%s." % family["module"]
        hf_config = getattr(importlib.import_module(module + "configuration_" + family["module"]), family["config_class"])(**dict(document["constructor_config"], **wide))
        torch.manual_seed(2505)
        model = getattr(importlib.import_module(module + "modeling_" + family["module"]), family["model_class"])(hf_config).eval().requires_grad_(False)
        metadata, tensors = qwen4exp.map_qwen4exp(config, {name: (tuple(value.shape), value.reshape(-1).tolist()) for name, value in model.state_dict().items()})
        products = re.compile(r"(blk\.\d+\.(attn_(qkv|gate|q|k|v|output)|ssm_out|hc_(attn|ffn)_(down|up)|ffn_(gate|up|down)(_exps|_shexp))|output|output_hc_(down|up))\.weight")
        cycles = {True: itertools.cycle((spec_decode.Q8_0, spec_decode.Q4_K, spec_decode.Q6_K, spec_decode.F32)), False: itertools.cycle((spec_decode.Q8_0, spec_decode.F32))}
        expected, stored = {}, []
        for name, shape, kind, data in tensors:
            if products.fullmatch(name) and shape[0] % 32 == 0:
                kind = next(cycles[shape[0] % 256 == 0])
                if kind != spec_decode.F32:
                    data = arm_blocks(kind, math.prod(shape) // (32 if kind == spec_decode.Q8_0 else 256), rng)
            stored.append((name, shape, kind, data))
        with tempfile.TemporaryDirectory(prefix="qwen4exp_tile_arm_") as directory:
            path, setup, got = (Path(directory) / name for name in ("arm.gguf", "config.json", "probe.json"))
            spec_decode.write_gguf(path, metadata, stored)
            setup.write_text(json.dumps(config), encoding="utf-8")
            source = file_reference.Shards([path], 1 << 30)
            digest = lambda *parts: hashlib.sha256(torch.cat([torch.from_numpy(part.copy()).float() for part in parts]).add(0.0).sort().values.numpy().tobytes()).hexdigest()
            for name, shape, kind, _ in stored:
                if not name.endswith(".weight") or "ffn_up_exps" in name or "indexer.k_proj" in name:
                    continue
                values = [source.read(name)]
                if "_exps." in name:
                    if "ffn_gate" in name:
                        values.append(source.read(name.replace("gate", "up")))
                    count = shape[0] * shape[1]
                    expected.update((digest(*(v[e * count:(e + 1) * count] for v in values)), (name, False)) for e in range(shape[2]))
                else:
                    if "indexer.q_proj" in name:
                        values.append(source.read(name.replace("q_proj", "k_proj")))
                    expected[digest(*values)] = (name, kind in (spec_decode.Q8_0, spec_decode.Q4_K))
            arm = root / "docs" / "benchmarks" / "qwen4-35b-a3b-16k-depth-20261211" / "cal16_round.py"
            for order in ("canon", "seq"):
                command = [sys.executable, "-c", ARM_PROBE, got, arm, root / "tools", order + ":tile", "8", "--config", setup, "--gguf", path, "--input-ids",
                           json.dumps([i * 7 % 32 for i in range(24)]), "--indexer-ties", "record", "--top", "4", "--output", Path(directory) / (order + ".json")]
                run = subprocess.run(list(map(str, command)), capture_output=True, text=True, timeout=600)
                self.assertEqual(run.returncode, 0, run.stderr[-3000:])
                probe, kinds = json.loads(got.read_text(encoding="utf-8")), {True: set(), False: set()}
                for key, (shape, halves) in probe["products"].items():
                    self.assertTrue(key in expected, "%s: a weight of shape %s is no tensor of the file" % (order, shape))
                    name, tiled = expected[key]
                    self.assertEqual(set(halves), {tiled}, "%s %s" % (order, name))
                    kinds[tiled].add(name)
                routed = sum("_exps." in name for name in kinds[False])
                self.assertTrue(probe["kv"] and all(probe["kv"]) and routed and len(kinds[True]) >= 8, (order, kinds))
                print("%s:tile rounds the inputs of %d weights and keeps %d, %d of them routed" % (order, len(kinds[True]), len(kinds[False]), routed))

    def test_refusals(self):
        qwen4 = json.loads((Path(__file__).resolve().parent / "data" / "qwen4_reference.json").read_text(encoding="utf-8"))
        with self.assertRaisesRegex(ValueError, "eager text attention only"):
            file_reference.FileReference([], qwen4["config"], attention="sdpa")
        with self.assertRaisesRegex(ValueError, "the qwen4 reference takes no image; qwen4exp and qwen4moe do"):
            file_reference.FileReference([], qwen4["config"], mmproj="image.gguf")
        with self.assertRaisesRegex(ValueError, "expected a Qwen4Exp, Qwen4 or Qwen4-MoE config"):
            file_reference.FileReference([], dict(qwen4["config"], model_type="qwen3_5_text"))
        _, document, state, _ = self.family("qwen4moe")
        with tempfile.TemporaryDirectory(prefix="qwen4_refusal_") as directory:
            path = Path(directory) / "qwen4moe.gguf"
            qwen4exp.write_qwen4exp(path, document["config"], state)
            with self.assertRaisesRegex(ValueError, "needs a qwen4 GGUF"):
                file_reference.FileReference([path], qwen4["config"])
            metadata, tensors = qwen4exp.map_qwen4exp(document["config"], state)
            self.assertEqual(metadata.pop("qwen4exp.ssm.output_gate_activation")[1], "silu")
            qwen4exp.write_gguf(path, metadata, tensors)
            with self.assertRaisesRegex(ValueError, "HF gate silu disagrees with the GGUF default gate"):
                file_reference.FileReference([path], document["config"])
            metadata["tokenizer.ggml.pre"] = (qwen4exp.STRING, "qwen4")
            qwen4exp.write_gguf(path, metadata, tensors)
            with self.assertRaisesRegex(ValueError, "HF gate silu disagrees with the GGUF default gate"):
                file_reference.FileReference([path], document["config"])
            sigmoid = json.loads((Path(__file__).resolve().parent / "data" / "qwen4moesigmoid_reference.json").read_text(encoding="utf-8"))
            self.assertEqual(file_reference.FileReference([path], sigmoid["config"], max_tokens=32, max_decoded_bytes=1 << 20).variant, "qwen4moe")


if __name__ == "__main__":
    unittest.main()
