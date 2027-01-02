import contextlib
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
import tempfile
import types
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch, call


SCRIPT = Path(__file__).resolve().parents[1] / "tools/gen_baseline.py"
SPEC = importlib.util.spec_from_file_location("llmx_gen_baseline", SCRIPT)
generator = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(generator)


def write_routed_layer(path):
    """A qwen35moe GGUF at `path` holding one routed layer, written as the converter writes one: HF's gate_up_proj of [E, 2I, H] as the gate and up stacks apart, and the shared expert's gate of [1, H] as a vector.
    Returns the HF parameters it holds, {name: (shape, values)}."""
    import spec_decode
    experts, rows, width, shared = 3, 2, 4, 5
    written, state = [], {}

    def add(gguf, hf, shape, values, stored=None):
        written.append((gguf, stored or list(reversed(shape)), spec_decode.F32, struct.pack("<%df" % len(values), *values)))
        state[hf] = (shape, values)

    layer = "model.layers.0.mlp."
    gate = [1000.0 + i for i in range(experts * rows * width)]
    up = [2000.0 + i for i in range(experts * rows * width)]
    size = rows * width
    written += [(name, [width, rows, experts], spec_decode.F32, struct.pack("<%df" % len(half), *half))
                for name, half in (("blk.0.ffn_gate_exps.weight", gate), ("blk.0.ffn_up_exps.weight", up))]
    state[layer + "experts.gate_up_proj"] = ([experts, 2 * rows, width], [v for e in range(experts) for half in (gate, up) for v in half[e * size:(e + 1) * size]])
    add("blk.0.ffn_down_exps.weight", layer + "experts.down_proj", [experts, width, rows], [3000.0 + i for i in range(experts * width * rows)])
    add("blk.0.ffn_gate_inp.weight", layer + "gate.weight", [experts, width], [4000.0 + i for i in range(experts * width)])
    add("blk.0.ffn_gate_shexp.weight", layer + "shared_expert.gate_proj.weight", [shared, width], [5000.0 + i for i in range(shared * width)])
    add("blk.0.ffn_up_shexp.weight", layer + "shared_expert.up_proj.weight", [shared, width], [6000.0 + i for i in range(shared * width)])
    add("blk.0.ffn_down_shexp.weight", layer + "shared_expert.down_proj.weight", [width, shared], [7000.0 + i for i in range(shared * width)])
    add("blk.0.ffn_gate_inp_shexp.weight", layer + "shared_expert_gate.weight", [1, width], [8000.0 + i for i in range(width)], [width])
    metadata = {"general.architecture": (8, "qwen35moe"), "qwen35moe.block_count": (4, 1), "qwen35moe.ssm.group_count": (4, 2),
                "qwen35moe.ssm.time_step_rank": (4, 2), "qwen35moe.ssm.state_size": (4, 2), "qwen35moe.ssm.inner_size": (4, 4)}
    spec_decode.write_gguf(path, metadata, written)
    return state



class NVFP4Companions(unittest.TestCase):
    @staticmethod
    def payload(blocks):
        return b"".join(bytes([56] * 4) + bytes(((j + b) % 16) | (((15 - j + b) % 16) << 4)
                                                for j in range(32)) for b in range(blocks))

    @staticmethod
    def expected(payload, scales, stride):
        import spec_decode as sd
        values = []
        for i in range(len(payload) // 36 * 64):
            block, lane = i // 64, i % 16
            packed = payload[block * 36 + 4 + ((i % 64) // 16) * 8 + lane % 8]
            code = (packed >> (4 * (lane // 8))) & 15
            exponent, mantissa = (code >> 1) & 3, code & 1
            magnitude = math.ldexp(2 + mantissa, exponent - 2) if exponent else mantissa * 0.5
            value = -magnitude if code & 8 and magnitude else magnitude
            values.append(sd.to_f32(value * scales[0 if len(scales) == 1 else i // stride]))
        return sd.pack_f32(values)

    def test_scalar_signed_zero_and_input_scale_is_unused(self):
        import spec_decode as sd
        payload = self.payload(2)
        with tempfile.TemporaryDirectory(prefix="nvfp4_reference_scales_") as directory:
            path = Path(directory) / "weights.gguf"
            for value in (0.0, -0.0, 0.0001, -0.0001, 2.0 ** -100, -(2.0 ** 60)):
                scale = struct.unpack("<f", struct.pack("<f", value))[0]
                tensors = [("token_embd.weight", [64, 2], sd.NVFP4, payload),
                           ("token_embd.scale", [1], sd.F32, struct.pack("<f", scale)),
                           ("token_embd.input_scale", [1], sd.F32, struct.pack("<f", 12345.0))]
                sd.write_gguf(path, {"general.architecture": (sd.STRING, "qwen3")}, tensors)
                model = sd.GGUF(path)
                self.assertEqual(len(model.tensors), 3)
                self.assertEqual(model.raw(model.tensors[0]), payload)
                self.assertEqual([t.name for t in model.weight_tensors()], ["token_embd.weight"])
                want = self.expected(payload, [scale], 128)
                self.assertEqual(sd.pack_f32(model.decode(model.tensors[0], numpy=False)), want)
                if sd.np is not None:
                    self.assertEqual(model.decode(model.tensors[0]).tobytes(), want)
                state, kinds = generator.gguf_state(path, numpy=False)
                self.assertEqual(sd.pack_f32(state["model.embed_tokens.weight"][1]), want)
                self.assertEqual(kinds, {"NVFP4": 1})
            self.assertEqual(sd.pack_f32(sd.decode(sd.NVFP4, payload, 128)), self.expected(payload, [1.0], 128))

    def test_expert_scales_and_partial_span_crossing_experts(self):
        import spec_decode as sd
        payload, scales = self.payload(6), [0.125, -0.25, -0.0]
        with tempfile.TemporaryDirectory(prefix="nvfp4_reference_experts_") as directory:
            path = Path(directory) / "experts.gguf"
            sd.write_gguf(path, {}, [("blk.0.ffn_down_exps.weight", [64, 2, 3], sd.NVFP4, payload),
                                      ("blk.0.ffn_down_exps.scale", [3], sd.F32, struct.pack("<3f", *scales))])
            model = sd.GGUF(path)
            expected = self.expected(payload, scales, 128)
            parameters = list(generator.qwen3moe_tensors(model, False))
            self.assertEqual(len(parameters), 3)
            for expert, (name, shape, values, kind) in enumerate(parameters):
                self.assertEqual(name, "model.layers.0.mlp.experts.%d.down_proj.weight" % expert)
                self.assertEqual((shape, kind), ([2, 64], "NVFP4"))
                self.assertEqual(sd.pack_f32(values), expected[expert * 512:(expert + 1) * 512])
            for first, count in ((0, 384), (64, 256), (128, 128), (320, 64), (384, 0)):
                want = expected[first * 4:(first + count) * 4]
                self.assertEqual(sd.pack_f32(model.decode_span(model.tensors[0], first, count, numpy=False)), want)
                if sd.np is not None:
                    self.assertEqual(model.decode_span(model.tensors[0], first, count).tobytes(), want)

    def test_companion_in_another_shard(self):
        import spec_decode as sd
        import qwen4exp_file_reference as reference
        if sd.np is None:
            self.skipTest("numpy required by the bounded shard reader")
        payload = self.payload(2)
        with tempfile.TemporaryDirectory(prefix="nvfp4_reference_shards_") as directory:
            first, second = Path(directory) / "first.gguf", Path(directory) / "second.gguf"
            metadata = {"general.architecture": (sd.STRING, "qwen4exp"), "split.no": (4, 0),
                        "split.count": (4, 2), "split.tensors.count": (10, 2)}
            sd.write_gguf(first, metadata, [("token_embd.weight", [64, 2], sd.NVFP4, payload)])
            sd.write_gguf(second, {"split.no": (4, 1), "split.count": (4, 2), "split.tensors.count": (10, 2)},
                          [("token_embd.scale", [1], sd.F32, struct.pack("<f", -0.25))])
            source = reference.Shards([second, first], 512)
            self.assertEqual(source.read("token_embd.weight").tobytes(), self.expected(payload, [-0.25], 128))

    def test_qwen35_expert_halves_are_scaled_before_assembly(self):
        import spec_decode as sd
        payload = self.payload(6)
        gains = ([0.125, -0.25, -0.0], [-0.5, 0.25, 0.0])
        tensors = []
        for part, scales in zip(("gate", "up"), gains):
            prefix = "blk.0.ffn_" + part + "_exps"
            tensors += [(prefix + ".weight", [64, 2, 3], sd.NVFP4, payload),
                        (prefix + ".scale", [3], sd.F32, struct.pack("<3f", *scales)),
                        (prefix + ".input_scale", [3], sd.F32, struct.pack("<3f", 11, 12, 13))]
        metadata = {"general.architecture": (sd.STRING, "qwen35moe"), "qwen35moe.block_count": (4, 1),
                    "qwen35moe.ssm.group_count": (4, 2), "qwen35moe.ssm.time_step_rank": (4, 2),
                    "qwen35moe.ssm.state_size": (4, 2), "qwen35moe.ssm.inner_size": (4, 4)}
        halves = [self.expected(payload, scale, 128) for scale in gains]
        want = b"".join(half[e * 512:(e + 1) * 512] for e in range(3) for half in halves)
        with tempfile.TemporaryDirectory(prefix="nvfp4_reference_halves_") as directory:
            path = Path(directory) / "halves.gguf"
            sd.write_gguf(path, metadata, tensors)
            for numpy in ((False, True) if sd.np is not None else (False,)):
                values, kinds = generator.gguf_state(path, numpy=numpy)
                shape, have = values["model.layers.0.mlp.experts.gate_up_proj"]
                self.assertEqual(shape, [3, 4, 64])
                self.assertEqual(sd.pack_f32(have), want)
                self.assertEqual(kinds, {"NVFP4": 1})

    @staticmethod
    def repack_fixture(tied, moe, split=False):
        import nvfp4
        import spec_decode as sd
        width, state = (128 if split else 64), nvfp4.NVFP4_SEED
        weights, packed = [], []
        def next_value():
            nonlocal state
            state = (1664525 * state + 1013904223) & 0xffffffff
            return state
        def matrix(name, shape):
            data = b"".join(nvfp4.raw_block(next_value, block) for block in range(math.prod(shape) // 64))
            packed.append((name, shape, sd.NVFP4, data))
            weights.append((name, "hf." + name, shape, sd.decode(sd.NVFP4, data, math.prod(shape))))
        matrix("token_embd.weight", [width, 257])
        matrix("blk.0.attn_q.weight", [width, 2])
        if moe:
            matrix("blk.0.ffn_down_exps.weight", [width, 2, 4])
        if not tied:
            matrix("output.weight", [width, 257])
        weights.append(("output_norm.weight", "model.norm.weight", [width], [1.0] * width))
        return {"embedding_length": width, "context_length": 16}, weights, packed

    def test_equivalent_repack_matches_effective_f32_bytes_with_and_without_numpy(self):
        import nvfp4
        import spec_decode as sd
        from block_fixture import VARIANTS, packed_hash, write_fixture
        from f32 import weight_hash
        with tempfile.TemporaryDirectory(prefix="nvfp4_equivalent_repack_") as directory:
            for split in (False, True):
                for name, tied, moe in VARIANTS:
                    config, weights, packed = self.repack_fixture(tied, moe, split)
                    original = packed_hash(packed), weight_hash(weights)
                    for numpy in ((sd.np, None) if sd.np is not None else (None,)):
                        with patch.object(sd, "np", numpy):
                            repacked = nvfp4.repack(weights, packed)
                        self.assertNotEqual(packed_hash(repacked), original[0])
                        self.assertEqual((packed_hash(packed), weight_hash(weights)), original)
                        path = Path(directory) / (name + ".gguf")
                        write_fixture(path, config, weights, repacked, moe)
                        model = sd.GGUF(path)
                        by_name = {tensor.name: tensor for tensor in model.tensors}
                        for tensor_name, _, shape, values in weights:
                            self.assertEqual(sd.pack_f32(model.decode(by_name[tensor_name], numpy=False)), sd.pack_f32(values))
                        companions = [tensor for tensor in model.tensors if tensor.name.endswith(".scale")]
                        self.assertTrue(any(tensor.count == 1 for tensor in companions))
                        self.assertEqual(any(tensor.count == 4 for tensor in companions), moe)
                    print("NVFP4 equivalent control %s split=%s original=%s repacked=%s effective=%s"
                          % (name, split, original[0], packed_hash(repacked), original[1]))

    def test_equivalent_repack_harness_preserves_original_golden_identity_checks(self):
        import block_fixture as bf
        import common
        import nvfp4
        import spec_decode as sd
        from f32 import weight_hash, TEXTS
        for split in (False, True):
            fixtures = {name: self.repack_fixture(tied, moe, split) for name, tied, moe in bf.VARIANTS}
            doc = {"transformers_version": "4.55.2", "fixtures": [
                {"name": name, "config": config, "weights_sha256": weight_hash(weights), "packed_sha256": bf.packed_hash(packed),
                 "cases": [{"text": text} for text in TEXTS], "perplexity": [{"context": context} for context in (4, 16)]}
                for name, (config, weights, packed) in fixtures.items()]}
            def fixture(tied, moe, split=False):
                name = "moe" if moe else "dense-tied" if tied else "dense-untied"
                return fixtures[name]
            def compare(label, path, *args, **kwargs):
                self.assertEqual(kwargs["family"], "nvfp4")
                _, weights, _ = fixtures[Path(path).stem]
                model = sd.GGUF(path)
                by_name = {tensor.name: tensor for tensor in model.tensors}
                actual = [(name, hf, shape, model.decode(by_name[name], numpy=False)) for name, hf, shape, _ in weights]
                self.assertEqual(weight_hash(actual), weight_hash(weights))
                return 0.0, 50
            with patch.object(common, "f32_cache_skip", return_value=False), patch.object(common, "tensor_width", return_value=2 if split else 1), \
                 patch.object(bf, "device_skip", return_value=False), patch.object(common, "check_hf_fixture", side_effect=compare) as checks:
                with patch.object(bf, "open", return_value=io.StringIO(json.dumps(doc)), create=True):
                    self.assertTrue(bf.run_family("nvfp4-scaled", "NVFP4", fixture, family="nvfp4", repack=nvfp4.repack))
                self.assertEqual(checks.call_count, 3)
                for field, bad in (("config", {}), ("weights_sha256", "wrong"), ("packed_sha256", "wrong")):
                    changed = json.loads(json.dumps(doc))
                    changed["fixtures"][0][field] = bad
                    with patch.object(bf, "open", return_value=io.StringIO(json.dumps(changed)), create=True), \
                         patch.object(nvfp4, "repack") as repack:
                        with self.assertRaises(AssertionError):
                            bf.run_family("nvfp4-scaled", "NVFP4", fixture, family="nvfp4", repack=repack)
                        repack.assert_not_called()

    def test_invalid_companions_and_unrelated_suffixes(self):
        import spec_decode as sd
        with tempfile.TemporaryDirectory(prefix="nvfp4_reference_invalid_") as directory:
            path = Path(directory) / "invalid.gguf"
            weight = ("w.weight", [64, 2], sd.NVFP4, self.payload(2))
            malformed = [(sd.F16, [1], struct.pack("<e", 1)),
                         (sd.F32, [2], struct.pack("<2f", 1, 2)),
                         (sd.F32, [0], b""), (sd.F32, [1] * 5, struct.pack("<f", 1))]
            for kind, shape, payload in malformed:
                for suffix in (".scale", ".input_scale"):
                    sd.write_gguf(path, {}, [weight, ("w" + suffix, shape, kind, payload)])
                    model = sd.GGUF(path)
                    with self.assertRaisesRegex(ValueError, "incompatible NVFP4"):
                        list(model.weight_tensors())
                    if suffix == ".scale":
                        with self.assertRaisesRegex(ValueError, "incompatible NVFP4"):
                            model.decode(model.tensors[0], numpy=False)
            unrelated = [("ordinary.weight", [64, 2], sd.F32, bytes(512)),
                         ("ordinary.scale", [1], sd.F32, struct.pack("<f", 2)),
                         ("orphan.input_scale", [1], sd.F32, struct.pack("<f", 3))]
            sd.write_gguf(path, {}, unrelated)
            model = sd.GGUF(path)
            self.assertEqual(list(model.weight_tensors()), model.tensors)


class ReferenceGenerator(unittest.TestCase):
    def test_small_k_uses_shared_raw_block_reference(self):
        import q2_k
        import q3_k
        import spec_decode as sd
        for family, module, kind, size, make in (("q2-k", q2_k, sd.Q2_K, 84, generator.gen_q2_k),
                                                ("q3-k", q3_k, sd.Q3_K, 110, generator.gen_q3_k)):
            with self.subTest(family=family):
                self.assertEqual(generator.parse_args([family]).output_dir, generator.OUT_DIR)
                with patch.object(generator, "gen_block_family") as generate:
                    make("output")
                generate.assert_called_once_with(family, family.upper().replace("-", "_"), module.fixture, "output")
                for _, tied, moe in module.VARIANTS:
                    config, weights, packed = module.fixture(tied, moe)
                    self.assertEqual(config["embedding_length"] % 256, 0)
                    self.assertTrue(packed)
                    decoded = {name: values for name, _, _, values in weights}
                    for name, shape, actual, data in packed:
                        self.assertEqual(actual, kind)
                        self.assertEqual(shape[0] % 256, 0)
                        self.assertEqual(len(data), math.prod(shape) // 256 * size)
                        self.assertEqual(list(decoded[name]), sd.decode(kind, data, math.prod(shape)))

    def test_q5_0_uses_shared_raw_block_reference(self):
        selected = generator.parse_args(["q5-0"])
        self.assertEqual(selected.output_dir, generator.OUT_DIR)
        import q5_0
        with patch.object(generator, "gen_block_family") as generate:
            generator.gen_q5_0("output")
        generate.assert_called_once_with("q5-0", "Q5_0", q5_0.fixture, "output")
        import spec_decode as sd
        for _, tied, moe in q5_0.VARIANTS:
            config, weights, packed = q5_0.fixture(tied, moe)
            self.assertTrue(packed)
            self.assertTrue(all(kind == sd.Q5_0 and len(data) == math.prod(shape) // 32 * 22
                                for _, shape, kind, data in packed))
            decoded = {name: values for name, _, _, values in weights}
            for name, shape, kind, data in packed:
                self.assertEqual(list(decoded[name]), sd.decode(kind, data, math.prod(shape)))

    def test_q1_generator_uses_only_q1_raw_blocks(self):
        import low_bits
        with patch.object(generator, "gen_block_family") as generate:
            generator.main(["q1-0"])
        generate.assert_called_once_with("q1-0", "Q1_0", low_bits.fixture_q1, generator.parse_args(["q1-0"]).output_dir)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            generator.parse_args(["q1-q2"])

    def test_q2_generator_uses_only_q2_raw_blocks(self):
        import low_bits
        with patch.object(generator, "gen_block_family") as generate:
            generator.main(["q2-0"])
        generate.assert_called_once_with("q2-0", "Q2_0", low_bits.fixture_q2, generator.parse_args(["q2-0"]).output_dir)

    def test_defaults_and_invalid_selection(self):
        default = generator.parse_args([])
        self.assertEqual(default.repo, "Qwen/Qwen3-0.6B")
        self.assertEqual(default.revision, "c1899de289a04d12100db370d81485cdf75e47ca")
        self.assertEqual(default.threads, 6)
        self.assertEqual(generator.parse_args(["tokenizer-qwen35"]).output_dir, generator.OUT_DIR)
        self.assertEqual(generator.parse_args(["qwen35-tiny"]).output_dir, generator.OUT_DIR)
        self.assertEqual(generator.parse_args(["qwen4exp-tiny"]).output_dir, generator.OUT_DIR)
        self.assertEqual(generator.parse_args(["q5-1"]).output_dir, generator.OUT_DIR)
        self.assertEqual(generator.parse_args(["iq4-nl"]).output_dir, generator.OUT_DIR)
        self.assertEqual(generator.parse_args(["iq4-xs"]).output_dir, generator.OUT_DIR)
        alternate = ["logits", "--repo", "Qwen/Qwen3-8B", "--revision", "a" * 40]
        invalid = [
            ["typo"], ["logits", "--revision", "main"],
            ["logits", "--repo", "Qwen/Qwen3-8B"], alternate,
            alternate + ["--output-dir", generator.OUT_DIR],
            ["logits", "--gguf-repo", "Qwen/Qwen3-8B-GGUF"],
            ["logits", "--threads", "0"], ["tokenizer", "--threads", "2"],
            ["f32", "--revision", "b" * 40], ["f32", "--threads", "2"],
            ["logits", "--repo", str(SCRIPT.parent)],
            ["tokenizer-qwen35", "--revision", "c" * 40], ["tokenizer-qwen35", "--threads", "2"],
            ["tokenizer-qwen35", "--repo", "Qwen/Qwen3.5-9B", "--revision", "c" * 40],
            ["tokenizer-qwen35", "--gguf-repo", "a/b", "--gguf-file", "c.gguf"],
            ["qwen35-tiny", "--threads", "2"], ["qwen35-tiny", "--revision", "c" * 40],
            ["qwen4exp-tiny", "--threads", "2"], ["qwen4exp-tiny", "--revision", "c" * 40],
            ["qwen4exp-tiny", "--repo", "Qwen/Qwen3.8-Flash-Next"],
            ["q5-0", "--threads", "2"], ["q5-0", "--revision", "b" * 40],
            ["q5-1", "--threads", "2"], ["q5-1", "--revision", "b" * 40],
            ["iq4-nl", "--threads", "2"], ["iq4-nl", "--revision", "c" * 40],
            ["iq4-xs", "--threads", "2"], ["iq4-xs", "--revision", "c" * 40],
            ["file-exact"],
            ["tokenizer-deepseek41"], ["tokenizer-deepseek41", "--checkpoint", str(SCRIPT.parent)],
            ["tokenizer-deepseek41", "--checkpoint", str(SCRIPT.parent), "--weights-gguf", str(SCRIPT), "--threads", "2"],
            ["tokenizer-inkling2"], ["tokenizer-inkling2", "--checkpoint", str(SCRIPT.parent)],
            ["tokenizer-inkling2", "--checkpoint", str(SCRIPT.parent), "--weights-gguf", str(SCRIPT), "--model", "m"],
            ["tokenizer-minimax"], ["tokenizer-minimax", "--checkpoint", str(SCRIPT.parent), "--weights-gguf", str(SCRIPT), "--threads", "2"],
            ["control-text-deepseek41"], ["control-text-deepseek41", "--checkpoint", str(SCRIPT.parent), "--weights-gguf", str(SCRIPT)],
        ]
        with contextlib.redirect_stderr(io.StringIO()):
            for argv in invalid:
                with self.subTest(argv=argv), self.assertRaises(SystemExit) as error:
                    generator.parse_args(argv)
                self.assertEqual(error.exception.code, 2)
        with tempfile.TemporaryDirectory(prefix="llmx_reference_args_") as directory:
            selected = generator.parse_args(alternate + ["--output-dir", directory,
                "--gguf-repo", "Qwen/Qwen3-8B-GGUF", "--gguf-file", "Qwen3-8B-Q8_0.gguf"])
            self.assertEqual(selected.repo, "Qwen/Qwen3-8B")
            self.assertTrue(Path(selected.output_dir).is_absolute())
            self.assertTrue(Path(selected.output_dir).samefile(directory))
            self.assertEqual(selected.gguf_file, "Qwen3-8B-Q8_0.gguf")

    def test_qwen4exp_uses_its_own_reference_writer(self):
        write = MagicMock()
        with tempfile.TemporaryDirectory(prefix="llmx_qwen4exp_args_") as directory:
            with patch.dict(sys.modules, qwen4exp_reference=SimpleNamespace(generate=write)):
                generator.main(["qwen4exp-tiny", "--output-dir", directory])
            write.assert_called_once()
            self.assertTrue(Path(write.call_args.args[0]).samefile(directory))
    def test_shared_block_fixtures_preserve_goldens(self):
        import mxfp4
        import q5_0
        import q5_1
        import iq4_nl

        for module, filename, context, split in ((mxfp4, "baseline_mxfp4.json", 16, False), (mxfp4, "baseline_mxfp4_prompt.json", 128, False),
                                                  (q5_0, "baseline_q5_0.json", 16, False), (q5_0, "baseline_q5_0_split.json", 16, True),
                                                  (q5_1, "baseline_q5_1.json", 16, False), (q5_1, "baseline_q5_1_split.json", 16, True),
                                                  (iq4_nl, "baseline_iq4_nl.json", 16, False), (iq4_nl, "baseline_iq4_nl_split.json", 16, True)):
            with open(Path(__file__).parent / "data" / filename, encoding="utf-8") as f:
                goldens = json.load(f)
            self.assertEqual([case["name"] for case in goldens["fixtures"]], [name for name, _, _ in module.VARIANTS])
            for (name, tied, moe), golden in zip(module.VARIANTS, goldens["fixtures"]):
                with self.subTest(format=module.__name__, name=name, context=context):
                    config, weights, packed = module.fixture(tied, moe, context=context, **({"split": True} if split else {}))
                    self.assertEqual(config, golden["config"])
                    self.assertEqual(module.weight_hash(weights), golden["weights_sha256"])
                    self.assertEqual(module.packed_hash(packed), golden["packed_sha256"])

    def test_iq3_s_generator_and_fixture_layout(self):
        import iq3_s
        import common

        with patch.object(generator, "gen_block_family") as generate:
            generator.main(["iq3-s"])
        generate.assert_called_once_with("iq3-s", "IQ3_S", iq3_s.fixture, generator.OUT_DIR)
        self.assertEqual(common.hf_bounds("f32", [["f32"]]), {"logit": 2e-5, "nll": 1e-5})
        config, _, packed = iq3_s.fixture(True, False)
        self.assertEqual(config["embedding_length"], 256)
        for _, shape, type_id, payload in packed:
            self.assertEqual(type_id, 21)
            self.assertEqual(shape[0] % 256, 0)
            self.assertEqual(len(payload), math.prod(shape) // 256 * 110)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            generator.parse_args(["iq3-s", "--threads", "2"])
        self.assertEqual(error.exception.code, 2)

    def test_iq4_xs_fixture_block_layout(self):
        import iq4_xs
        import spec_decode as sd

        config, weights, packed = iq4_xs.fixture(True, False)
        self.assertEqual((config["embedding_length"], config["feed_forward_length"], config["attention.key_length"]), (256, 768, 128))
        for _, shape, type_id, payload in packed:
            self.assertEqual(type_id, sd.IQ4_XS)
            self.assertEqual(shape[0] % 256, 0)
            self.assertEqual(len(payload), math.prod(shape) // 256 * 136)
        self.assertEqual(config["context_length"], 16)
        self.assertEqual(next(shape[1] for name, _, shape, _ in weights if name == "token_embd.weight"), 257)

    def test_iq2_s_generator_and_fixture_layout(self):
        import iq2_s
        import spec_decode as sd
        with patch.object(generator, "gen_block_family") as generate:
            generator.main(["iq2-s"])
        generate.assert_called_once_with("iq2-s", "IQ2_S", iq2_s.fixture, generator.OUT_DIR)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            generator.parse_args(["iq2-s", "--threads", "2"])
        with patch.object(iq2_s, "block_fixture", return_value="fixture") as build:
            self.assertEqual(iq2_s.fixture(False, True, 7, 32, split=True), "fixture")
        build.assert_called_once_with(False, True, sd.IQ2_S, iq2_s.raw_block, 7, 32, True)
        config, weights, packed = iq2_s.fixture(True, False)
        self.assertEqual((config["embedding_length"], config["feed_forward_length"], config["attention.key_length"]), (256, 768, 128))
        decoded = {name: values for name, _, _, values in weights}
        self.assertTrue(packed)
        for name, shape, kind, payload in packed:
            self.assertEqual(kind, sd.IQ2_S)
            self.assertEqual(len(payload), math.prod(shape) // 256 * 82)
            self.assertEqual(list(decoded[name]), sd.decode(sd.IQ2_S, payload, math.prod(shape)))
        self.assertNotIn("output.weight", decoded)

    def test_iq1_generator_and_required_reference(self):
        import iq1
        import spec_decode as sd
        with patch.object(generator, "gen_block_family") as generate:
            generator.main(["iq1"])
        self.assertEqual([c.args[:2] for c in generate.call_args_list], [("iq1", "IQ1_S"), ("iq1", "IQ1_M")])
        for call_args, kind in zip(generate.call_args_list, (sd.IQ1_S, sd.IQ1_M)):
            self.assertIs(call_args.args[2].func, iq1.fixture)
            self.assertEqual(call_args.args[2].args, (kind,))
            self.assertEqual(call_args.args[3], generator.OUT_DIR)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            generator.parse_args(["iq1", "--threads", "2"])
        with patch.object(iq1, "check_format"), patch("common.f32_cache_skip", return_value=False), \
                patch("builtins.open", side_effect=FileNotFoundError("missing IQ1 golden")):
            with self.assertRaisesRegex(FileNotFoundError, "missing IQ1 golden"):
                iq1.run()

    def test_iq3_xxs_generator_and_fixture_layout(self):
        import iq3_xxs
        import spec_decode as sd
        with patch.object(generator, "gen_block_family") as generate:
            generator.main(["iq3-xxs"])
        generate.assert_called_once_with("iq3-xxs", "IQ3_XXS", iq3_xxs.fixture, generator.OUT_DIR)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            generator.parse_args(["iq3-xxs", "--threads", "2"])
        with patch.object(iq3_xxs, "block_fixture", return_value="fixture") as build:
            self.assertEqual(iq3_xxs.fixture(False, True, 7, 32, split=True), "fixture")
        build.assert_called_once_with(False, True, sd.IQ3_XXS, iq3_xxs.raw_block, 7, 32, True)
        config, weights, packed = iq3_xxs.fixture(True, False)
        self.assertEqual((config["embedding_length"], config["feed_forward_length"], config["attention.key_length"]), (256, 768, 128))
        decoded = {name: values for name, _, _, values in weights}
        self.assertTrue(packed)
        for name, shape, kind, payload in packed:
            self.assertEqual(kind, sd.IQ3_XXS)
            self.assertEqual(len(payload), math.prod(shape) // 256 * 98)
            self.assertEqual(list(decoded[name]), sd.decode(sd.IQ3_XXS, payload, math.prod(shape)))
        self.assertNotIn("output.weight", decoded)

    def test_iq2_small_generator_fixtures(self):
        import iq2_small
        import spec_decode as sd
        for kind, label, fixture, block_type, block_size in (
                ("iq2-xxs", "IQ2_XXS", iq2_small.fixture_xxs, sd.IQ2_XXS, 66),
                ("iq2-xs", "IQ2_XS", iq2_small.fixture_xs, sd.IQ2_XS, 74)):
            with self.subTest(kind=kind), patch.object(generator, "gen_block_family") as generate:
                generator.main([kind])
                generate.assert_called_once_with(kind, label, fixture, generator.OUT_DIR)
                config, weights, packed = fixture(True, False, seed=7, split=True)
                self.assertEqual(config["context_length"], 16)
                self.assertTrue(packed)
                decoded = {name: values for name, _, _, values in weights}
                for name, shape, actual, data in packed:
                    self.assertEqual(actual, block_type)
                    self.assertEqual(len(data), math.prod(shape) // 256 * block_size)
                    self.assertEqual(list(decoded[name]), sd.decode(block_type, data, math.prod(shape)))
                self.assertNotIn("output.weight", decoded)

    def test_iq3_xxs_keeps_format_and_hf_scopes(self):
        import iq3_xxs
        import common
        for result in (True, common.SKIPPED):
            with patch.object(iq3_xxs, "check_format") as convert, patch.object(iq3_xxs, "run_family", return_value=result) as compare:
                self.assertEqual(iq3_xxs.run(), result)
                convert.assert_called_once_with()
                compare.assert_called_once_with("iq3-xxs", "IQ3_XXS", iq3_xxs.fixture, family="iq3-xxs")
        with patch.object(iq3_xxs, "check_format"), patch.object(common, "f32_cache_skip", return_value=False), \
                patch("builtins.open", side_effect=FileNotFoundError("missing IQ3_XXS golden")):
            with self.assertRaisesRegex(FileNotFoundError, "missing IQ3_XXS golden"):
                iq3_xxs.run()

    def test_iq2_s_keeps_format_and_hf_scopes(self):
        import iq2_s
        import common
        for result in (True, common.SKIPPED):
            with patch.object(iq2_s, "check_format") as convert, patch.object(iq2_s, "run_family", return_value=result) as compare:
                self.assertEqual(iq2_s.run(), result)
                convert.assert_called_once_with()
                compare.assert_called_once_with("iq2-s", "IQ2_S", iq2_s.fixture, family="iq2-s")
        with patch.object(iq2_s, "check_format"), patch.object(common, "f32_cache_skip", return_value=False), \
                patch("builtins.open", side_effect=FileNotFoundError("missing IQ2_S golden")):
            with self.assertRaisesRegex(FileNotFoundError, "missing IQ2_S golden"):
                iq2_s.run()

    def test_iq4_xs_uses_shared_generator_and_f32_bounds(self):
        import iq4_xs
        import common

        with patch.object(generator, "gen_block_family") as generate:
            generator.main(["iq4-xs"])
        generate.assert_called_once_with("iq4-xs", "IQ4_XS", iq4_xs.fixture, generator.OUT_DIR)
        self.assertEqual(common.hf_bounds("f32", [["f32"]], "iq4-xs"), {"logit": 2e-5, "nll": 1e-5})
        with open(Path(common.ROOT) / "tests/data/dtype_budget.json", encoding="utf-8") as f:
            budget = json.load(f)["families"]["iq4-xs"]["dtypes"]
        for dtype, path in (("f16", "block-int16"), ("bf16", "bf16"), ("int8", "block-int8")):
            self.assertEqual(common.hf_bounds(dtype, [[path]], "iq4-xs"),
                             {key: budget[dtype][key + "_budget"] for key in ("logit", "nll")})
        with self.assertRaisesRegex(AssertionError, "missing frozen fixture-family budget"):
            common.hf_bounds("f16", [["block-int16"]], "unfrozen-family")
        config, _, packed = iq4_xs.fixture(True, False, split=True)
        self.assertEqual((config["embedding_length"], config["feed_forward_length"], config["attention.key_length"]), (1024, 1024, 256))
        for name, shape, _, _ in packed:
            if name.endswith(("attn_output.weight", "ffn_down.weight")):
                self.assertEqual((shape[0] // 4) % 256, 0, name)

    def test_iq4_split_fixture_layout(self):
        import iq4_nl
        import q5_1

        for _, tied, moe in iq4_nl.VARIANTS:
            with self.subTest(tied=tied, moe=moe):
                config, weights, packed = iq4_nl.fixture(tied, moe, split=True)
                self.assertEqual(config, q5_1.fixture(tied, moe, split=True)[0])
                self.assertEqual(next(shape[1] for name, _, shape, _ in weights if name == "token_embd.weight"), 260)
                self.assertTrue(all(shape[0] % 32 == 0 for _, shape, _, _ in packed))
                if moe:
                    self.assertEqual(config["expert_used_count"], config["expert_count"])

    def _load_file_exact_weights(self, tensors, tied=True, reference_values=None, expose_head=True, reference_checkpoint=True):
        import numpy as np
        import spec_decode as sd

        class Parameter(np.ndarray):
            def copy_(self, values):
                self[...] = values
                return self

        initial = np.zeros((2, 32), dtype=np.float32) if reference_values is None else np.array(reference_values, dtype=np.float32).reshape(2, 32)
        embedding = initial.copy().view(Parameter)
        head = embedding if tied else initial.copy().view(Parameter)
        params = [("model.embed_tokens.weight", embedding)] + ([] if tied or not expose_head else [("lm_head.weight", head)])
        model = SimpleNamespace(named_parameters=lambda: iter(params), get_output_embeddings=lambda: SimpleNamespace(weight=head))
        torch = SimpleNamespace(no_grad=contextlib.nullcontext, from_numpy=lambda values: values,
                                equal=np.array_equal, int32=np.int32)
        with tempfile.TemporaryDirectory(prefix="llmx_file_exact_tied_") as directory:
            path = Path(directory) / "unregistered.gguf"
            sd.write_gguf(path, {"general.architecture": (8, "qwen3")}, tensors)
            args = SimpleNamespace(weights_gguf=str(path))
            generator.load_gguf_weights(args, torch, model, reference_checkpoint=reference_checkpoint)
            return args.weights, embedding.copy(), head.copy()

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy, which file-exact decodes with")
    def test_file_exact_accepts_verified_redundant_tied_head(self):
        import numpy as np
        import spec_decode as sd

        values = [i * 0.125 for i in range(16)] * 4
        q4 = struct.pack("<ee", 0.125, 0.0) + bytes(i | (i << 4) for i in range(16))
        embedding = ("token_embd.weight", [32, 2], sd.Q4_1, q4 * 2)
        for kind, raw in ((sd.Q4_1, q4 * 2), (sd.F32, struct.pack("<64f", *values))):
            head = ("output.weight", [32, 2], kind, raw)
            for first in (False, True):
                for reference in (None, values):
                    with self.subTest(storage=kind, head_first=first, equal_reference=reference is not None):
                        metadata, got, output = self._load_file_exact_weights([head, embedding] if first else [embedding, head], reference_values=reference)
                        self.assertTrue(np.array_equal(got, np.array(values, dtype=np.float32).reshape(2, 32)))
                        self.assertTrue(np.array_equal(got, output))
                        self.assertEqual(metadata["tensors"], 2)
                        self.assertEqual(sum(metadata["types"].values()), 2)
                        self.assertEqual(metadata["tensors_equal_to_reference"], 0 if reference is None else 2)
                        self.assertIs(metadata["tied_output_verified"], True)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy, which file-exact decodes with")
    def test_file_exact_refuses_nonidentical_tied_head(self):
        import spec_decode as sd

        values = [float(i) for i in range(64)]
        embedding = ("token_embd.weight", [32, 2], sd.F32, struct.pack("<64f", *values))
        altered = list(values)
        altered[1] += 0.25
        cases = [([32, 2], altered), ([2, 32], values), ([32, 2, 1], values), ([32, 2], [-0.0] + values[1:])]
        for shape, data in cases:
            head = ("output.weight", shape, sd.F32, struct.pack("<64f", *data))
            for first in (False, True):
                with self.subTest(shape=shape, head_first=first, zero_sign=data[0]), self.assertRaisesRegex(SystemExit, "lm_head.weight (is|differs)"):
                    self._load_file_exact_weights([head, embedding] if first else [embedding, head])
        head = ("output.weight", [32, 2], sd.F32, embedding[3])
        for tensors in ([head], [embedding, head, head]):
            with self.subTest(tensors=len(tensors)), self.assertRaises(SystemExit):
                self._load_file_exact_weights(tensors)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy, which file-exact decodes with")
    def test_file_exact_keeps_implicit_and_untied_heads(self):
        import numpy as np
        import spec_decode as sd

        embedding = ("token_embd.weight", [32, 2], sd.F32, struct.pack("<64f", *([1.0] * 64)))
        metadata, _, _ = self._load_file_exact_weights([embedding])
        self.assertEqual(metadata["tensors"], 1)
        self.assertNotIn("tied_output_verified", metadata)
        head = ("output.weight", [32, 2], sd.F32, struct.pack("<64f", *([2.0] * 64)))
        metadata, got, output = self._load_file_exact_weights([head, embedding], tied=False)
        self.assertTrue(np.all(got == 1.0) and np.all(output == 2.0))
        self.assertEqual(metadata["tensors"], 2)
        self.assertNotIn("tied_output_verified", metadata)
        with self.assertRaisesRegex(SystemExit, "lm_head.weight"):
            self._load_file_exact_weights([embedding, ("output.weight",) + embedding[1:]], tied=False, expose_head=False)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy, which file-exact decodes with")
    def test_load_reference_uses_explicit_gguf_output_topology(self):
        import numpy as np
        import spec_decode as sd

        class Parameter(np.ndarray):
            def copy_(self, values):
                self[...] = values
                return self

        def make_model(config, **kwargs):
            embedding = np.zeros((2, 32), dtype=np.float32).view(Parameter)
            tied = config.tie_word_embeddings
            head = embedding if tied else embedding.copy()
            parameters = [("model.embed_tokens.weight", embedding)]
            if not tied:
                parameters.append(("lm_head.weight", head))
            model = SimpleNamespace(config=SimpleNamespace(tie_word_embeddings=tied),
                                    named_parameters=lambda: iter(parameters),
                                    get_output_embeddings=lambda: SimpleNamespace(weight=head),
                                    embedding=embedding, head=head)
            model.cpu = lambda: model
            model.eval = lambda: model
            return model

        loader = MagicMock(side_effect=make_model)
        torch = SimpleNamespace(float32=object(), set_num_threads=MagicMock(),
                                no_grad=contextlib.nullcontext, from_numpy=lambda values: values,
                                equal=np.array_equal, int32=np.int32)
        def load_config(*_, **kwargs):
            config.tie_word_embeddings = kwargs.get("tie_word_embeddings", config.tie_word_embeddings)
            return config

        config_loader = MagicMock(side_effect=load_config)
        checkpoint_loader = MagicMock(side_effect=AssertionError("file-exact must not load checkpoint weights"))
        transformers = SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=MagicMock()),
                                       AutoConfig=SimpleNamespace(from_pretrained=config_loader),
                                       AutoModelForCausalLM=SimpleNamespace(from_config=loader, from_pretrained=checkpoint_loader))
        with tempfile.TemporaryDirectory(prefix="llmx_reference_head_topology_") as directory:
            for explicit, head_value, checkpoint_tied in ((True, 2.0, True), (True, 1.0, True),
                                                         (False, 1.0, True), (False, 1.0, False), (True, 2.0, False)):
                with self.subTest(explicit=explicit, head_value=head_value, checkpoint_tied=checkpoint_tied):
                    path = Path(directory) / "unregistered.gguf"
                    tensors = [("token_embd.weight", [32, 2], sd.F32, struct.pack("<64f", *([1.0] * 64)))]
                    if explicit:
                        tensors.insert(0, ("output.weight", [32, 2], sd.F32, struct.pack("<64f", *([head_value] * 64))))
                    sd.write_gguf(path, {"general.architecture": (8, "qwen3")}, tensors)
                    args = SimpleNamespace(family=None, weights_gguf=str(path), threads=1,
                                           repo="Qwen/Qwen3-0.6B", revision="c1899de289a04d12100db370d81485cdf75e47ca")
                    config = SimpleNamespace(tie_word_embeddings=checkpoint_tied)
                    loader.reset_mock()
                    config_loader.reset_mock()
                    transformers.AutoTokenizer.from_pretrained.reset_mock()
                    with patch.dict(sys.modules, torch=torch, transformers=transformers):
                        _, _, _, model = generator.load_reference(args)
                    self.assertEqual(model.config.tie_word_embeddings, not explicit)
                    self.assertEqual(model.head is model.embedding, not explicit)
                    self.assertTrue(np.all(model.embedding == 1.0))
                    self.assertTrue(np.all(model.head == head_value))
                    config_loader.assert_called_once_with(args.repo, revision=args.revision, tie_word_embeddings=not explicit)
                    transformers.AutoTokenizer.from_pretrained.assert_called_once_with(args.repo, revision=args.revision)
                    loader.assert_called_once_with(config, torch_dtype=torch.float32, attn_implementation="eager")
                    checkpoint_loader.assert_not_called()
                    torch.set_num_threads.assert_called_with(1)
                    self.assertEqual(args.weights["tensors"], len(tensors))
                    self.assertIsNone(args.weights["tensors_equal_to_reference"])

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy, which file-exact decodes with")
    def test_config_only_file_exact_keeps_replacement_guards_without_checkpoint_provenance(self):
        import spec_decode as sd

        values = [1.0] * 64
        embedding = ("token_embd.weight", [32, 2], sd.F32, struct.pack("<64f", *values))
        head = ("output.weight",) + embedding[1:]
        metadata, _, _ = self._load_file_exact_weights([embedding, head], reference_values=values, reference_checkpoint=False)
        self.assertIsNone(metadata["tensors_equal_to_reference"])
        self.assertTrue(metadata["tied_output_verified"])
        with self.assertRaisesRegex(SystemExit, "lacks lm_head.weight"):
            self._load_file_exact_weights([embedding], tied=False, reference_checkpoint=False)
        wrong_shape = ("output.weight", [2, 32], sd.F32, embedding[3])
        with self.assertRaisesRegex(SystemExit, "lm_head.weight is"):
            self._load_file_exact_weights([embedding, wrong_shape], tied=False, reference_checkpoint=False)

    def test_file_exact_moe_keeps_pinned_environment_and_config_identity(self):
        config, model = object(), MagicMock()
        model.cpu.return_value = model
        tokenizer = SimpleNamespace(from_pretrained=MagicMock())
        config_loader = SimpleNamespace(from_pretrained=MagicMock(return_value=config))
        causal = SimpleNamespace(from_config=MagicMock(return_value=model), from_pretrained=MagicMock())
        torch = SimpleNamespace(float32=object(), set_num_threads=MagicMock())
        transformers = SimpleNamespace(AutoTokenizer=tokenizer, AutoConfig=config_loader, AutoModelForCausalLM=causal)
        file = SimpleNamespace(value=lambda _: "qwen3moe", tensors=[])
        args = SimpleNamespace(family="qwen3", weights_gguf="model.gguf", threads=1, repo="pinned/model", revision="b" * 40)
        with patch.dict(sys.modules, torch=torch, transformers=transformers), \
                patch("spec_decode.GGUF", return_value=file), patch.object(generator, "qwen3moe_environment") as environment, \
                patch.object(generator, "load_gguf_weights") as replace:
            generator.load_reference(args)
        environment.assert_called_once_with()
        config_loader.from_pretrained.assert_called_once_with(args.repo, revision=args.revision, tie_word_embeddings=True)
        tokenizer.from_pretrained.assert_called_once_with(args.repo, revision=args.revision)
        causal.from_config.assert_called_once_with(config, torch_dtype=torch.float32, attn_implementation="eager")
        causal.from_pretrained.assert_not_called()
        replace.assert_called_once_with(args, torch, model, reference_checkpoint=False)

    def test_file_exact_selection(self):
        with tempfile.TemporaryDirectory(prefix="llmx_reference_file_exact_") as directory:
            pinned, local = (os.path.join(directory, name) for name in ("Qwen3-0.6B-IQ4_XS.gguf", "local.gguf"))
            for path in (pinned, local):
                Path(path).write_bytes(b"GGUF")
            out = os.path.join(directory, "goldens")
            invalid = [["file-exact", "--output-dir", out], ["logits", "--weights-gguf", pinned, "--output-dir", out],
                       ["file-exact", "--weights-gguf", pinned],
                       ["file-exact", "--weights-gguf", pinned, "--output-dir", generator.OUT_DIR],
                       ["file-exact", "--weights-gguf", pinned, "--output-dir", out, "--gguf-repo", "a/b", "--gguf-file", "b.gguf"],
                       ["file-exact", "--weights-gguf", pinned + ".missing", "--output-dir", out]]
            with contextlib.redirect_stderr(io.StringIO()):
                for argv in invalid:
                    with self.subTest(argv=argv), self.assertRaises(SystemExit) as error:
                        generator.parse_args(argv)
                    self.assertEqual(error.exception.code, 2)
            # A pinned file labels the goldens with its repository, and any other file with its name alone.
            args = generator.parse_args(["file-exact", "--weights-gguf", pinned, "--output-dir", out, "--threads", "2"])
            self.assertEqual((args.gguf_repo, args.gguf_file, args.threads), ("unsloth/Qwen3-0.6B-GGUF", "Qwen3-0.6B-IQ4_XS.gguf", 2))
            self.assertTrue(Path(args.weights_gguf).samefile(pinned))
            args = generator.parse_args(["file-exact", "--weights-gguf", local, "--output-dir", out])
            self.assertEqual((args.gguf_repo, args.gguf_file), (None, "local.gguf"))

    def test_file_exact_run_fails_when_the_device_checks_nothing(self):
        import baseline
        import spec_decode
        with tempfile.TemporaryDirectory(prefix="llmx_file_exact_run_") as directory:
            model = os.path.join(directory, "model.gguf")
            spec_decode.write_gguf(model, {"general.architecture": (8, "qwen3")}, [])
            weights = {"file": "model.gguf", "sha256": hashlib.sha256(Path(model).read_bytes()).hexdigest()}
            for name in ("baseline_logits.json", "baseline_perplexity.json"):
                Path(directory, name).write_text(json.dumps({"weights": weights, "chunk_cases": []}), encoding="utf-8")
            # A check returns None when the device has no kernel for the model, which fails a file-exact run.
            cases = (((None, True), False), ((True, None), False), ((False, True), False), ((True, True), True))
            with patch.dict(os.environ, {"LLMX_DEVICE": "vulkan:0"}), patch.object(baseline, "ppl_excerpt", return_value="excerpt.txt"):
                for (logits, ppl), passed in cases:
                    with self.subTest(logits=logits, ppl=ppl), contextlib.redirect_stdout(io.StringIO()):
                        with patch.object(baseline, "check_model_logits", return_value=logits), patch.object(baseline, "check_model_ppl", return_value=ppl):
                            self.assertIs(baseline.run_file_exact(directory, model), passed)

    def test_gguf_tensors_take_their_hf_parameters(self):
        import f32
        import spec_decode
        # One map names the tiny models' parameters and file-exact's; here it is spelled out once more for two block tensors, the embedding and the head.
        self.assertEqual([f32.hf_name(name) for name in ("blk.12.attn_q.weight", "blk.0.ffn_down.weight", "token_embd.weight", "output.weight")],
                         ["model.layers.12.self_attn.q_proj.weight", "model.layers.0.mlp.down_proj.weight", "model.embed_tokens.weight", "lm_head.weight"])
        for name in ("blk.0.ffn_gate_exps.weight", "rope_freqs.weight", "blk.x.attn_q.weight"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                f32.hf_name(name)
        weights = f32.tensors(False)
        # The tiny F32 model as a GGUF: every tensor reaches its HF parameter with its dimensions reversed and its values unchanged.
        with tempfile.TemporaryDirectory(prefix="llmx_reference_state_") as directory:
            path = os.path.join(directory, "tiny.gguf")
            spec_decode.write_gguf(path, {"general.architecture": (8, "qwen3")},
                                   [(name, shape, spec_decode.F32, struct.pack("<%df" % len(values), *values))
                                    for name, _, shape, values in weights])
            state, types = generator.gguf_state(path, numpy=False)
            self.assertEqual(types, {"F32": len(weights)})
            self.assertEqual(set(state), {hf for _, hf, _, _ in weights})
            for _, hf, shape, values in weights:
                self.assertEqual(state[hf], (list(reversed(shape)), values))
            spec_decode.write_gguf(path, {"general.architecture": (8, "llama")}, [])
            with self.assertRaises(SystemExit):
                generator.gguf_state(path, numpy=False)

    def test_qwen3moe_mixed_stacks_are_split_in_expert_order(self):
        import spec_decode
        experts, rows, width = 3, 2, 32
        # Each slot/row has different values; the F32 router is not an expert.
        gate = [float(i - 71) for i in range(experts * rows * width)]
        up = [float((i % 31) - 15) / 8 for i in range(len(gate))]
        down = [float((i % 255) - 127) / 16 for i in range(len(gate))]
        router = [float(i) / 8 for i in range(experts * width)]
        written = [
            ("blk.0.ffn_gate_exps.weight", [width, rows, experts], spec_decode.F32, struct.pack("<%df" % len(gate), *gate)),
            ("blk.0.ffn_up_exps.weight", [width, rows, experts], spec_decode.BF16,
             b"".join(struct.pack("<I", struct.unpack("<I", struct.pack("<f", v))[0])[2:] for v in up)),
            ("blk.0.ffn_down_exps.weight", [width, rows, experts], spec_decode.Q8_0,
             b"".join(struct.pack("<e32b", 1 / 16, *[int(v * 16) for v in down[i:i + 32]]) for i in range(0, len(down), 32))),
            ("blk.0.ffn_gate_inp.weight", [width, experts], spec_decode.F32, struct.pack("<%df" % len(router), *router)),
        ]
        with tempfile.TemporaryDirectory(prefix="llmx_qwen3moe_mapping_") as directory:
            path = os.path.join(directory, "mixed.gguf")
            spec_decode.write_gguf(path, {"general.architecture": (8, "qwen3moe")}, written)
            state, types = generator.gguf_state(path, numpy=False)
            self.assertEqual(types, {"F32": 4, "BF16": 3, "Q8_0": 3})
            self.assertEqual(len(state), 10)
            for projection, values in (("gate", gate), ("up", up), ("down", down)):
                for expert in range(experts):
                    key = "model.layers.0.mlp.experts.%d.%s_proj.weight" % (expert, projection)
                    self.assertEqual(state[key], ([rows, width], values[expert * rows * width:(expert + 1) * rows * width]))
            self.assertEqual(state["model.layers.0.mlp.gate.weight"], ([experts, width], router))
            if importlib.util.find_spec("numpy"):
                arrays, types_np = generator.gguf_state(path)
                self.assertEqual(types_np, types)
                self.assertEqual({k: (shape, list(values)) for k, (shape, values) in arrays.items()}, state)
            spec_decode.write_gguf(path, {"general.architecture": (8, "qwen3moe")},
                                   [(written[0][0], [width, rows * experts], written[0][2], written[0][3])])
            with self.assertRaisesRegex(SystemExit, "three dimensions"):
                generator.gguf_state(path, numpy=False)

    def test_fixtures_are_pinned_once(self):
        import baseline
        import baseline_qwen35
        pinned = baseline.PINNED
        self.assertEqual(len({(spec["repo"], spec["file"]) for spec in pinned}), len(pinned))
        for spec in pinned:
            with self.subTest(file=spec["file"]):
                self.assertEqual(set(spec), {"family", "repo", "file", "revision", "sha256", "size", "gate", "hosted"})
                self.assertIn(spec["family"], ("qwen3", "qwen35", "vision"))
                self.assertRegex(spec["revision"], r"^[0-9a-f]{40}$")
                self.assertRegex(spec["sha256"], r"^[0-9a-f]{64}$")
                self.assertTrue(type(spec["size"]) is int and spec["size"] > 0)
                self.assertTrue(type(spec["gate"]) is bool and type(spec["hosted"]) is bool)
                self.assertEqual(baseline.pinned_fixture(spec["file"], spec["repo"]), spec)
        # The gate is the models with bounds, in the file's order, each family's by its own: Qwen3's in tests/baseline.py, the qwen35 files' hosted ones in tests/baseline_qwen35.py.
        self.assertEqual([spec["file"] for spec in baseline.BASELINE_MODELS], [spec["file"] for spec in pinned if spec["gate"] and spec["family"] == "qwen3"])
        self.assertEqual([spec["file"] for spec in pinned if spec["gate"] and spec["family"] == "qwen35"],
                         [spec["file"] for spec in pinned if spec["family"] == "qwen35" and spec["hosted"] and baseline_qwen35.bounds_for(spec)])
        # UD-Q8_K_XL has joined the gate; IQ4_XS and Q2_K remain its planned hosted additions. The other three 0.6B files are checked by hand, and 8B BF16 is a manual fixture.
        mixed = baseline.pinned_fixture("Qwen3-0.6B-UD-Q8_K_XL.gguf")
        self.assertTrue(mixed["gate"] and mixed["hosted"])
        self.assertEqual(baseline.BOUNDS[mixed["file"]], baseline.BOUNDS["Qwen3-0.6B-Q8_0.gguf"])
        later = [spec for spec in pinned if not spec["gate"] and spec["family"] == "qwen3"]
        self.assertEqual(sorted(spec["file"] for spec in later if spec["hosted"]),
                         ["Qwen3-0.6B-IQ4_XS.gguf", "Qwen3-0.6B-Q2_K.gguf"])
        self.assertEqual(sorted(spec["file"] for spec in later if not spec["hosted"]),
                         ["Qwen3-0.6B-BF16.gguf", "Qwen3-0.6B-IQ4_NL.gguf", "Qwen3-0.6B-Q3_K_S.gguf", "Qwen3-8B-BF16.gguf"])
        # The qwen35 files: the two 0.8B files hosted and in the gate, the Q4_K_M with its committed file-exact goldens and its own quality bounds, the 4B by hand, and each a file of a checkpoint QWEN35_MODELS pins.
        self.assertEqual(sorted(spec["file"] for spec in pinned if spec["family"] == "qwen35" and spec["gate"]), ["Qwen3.5-0.8B-Q4_K_M.gguf", "Qwen3.5-0.8B-Q8_0.gguf"])
        qwen35 = [spec for spec in pinned if spec["family"] == "qwen35"]
        self.assertEqual(sorted(spec["file"] for spec in qwen35 if spec["hosted"]), ["Qwen3.5-0.8B-Q4_K_M.gguf", "Qwen3.5-0.8B-Q8_0.gguf"])
        self.assertEqual(sorted(spec["file"] for spec in qwen35 if not spec["hosted"]), ["Qwen3.5-4B-Q4_K_M.gguf"])
        self.assertEqual(sorted(spec["file"] for spec in qwen35),
                         sorted(file for model in generator.QWEN35_MODELS.values() for file in model["gguf_files"]))
        # The vision family: the 0.8B mmproj, hosted and in the gate, whose file-exact goldens tests/vision.py names, and the Inkling-2-Mini and Qwen4-35B-A3B mmproj files, checked by hand.
        vision = [spec for spec in pinned if spec["family"] == "vision"]
        self.assertEqual([(spec["repo"], spec["file"], spec["gate"], spec["hosted"]) for spec in vision],
                         [("unsloth/Qwen3.5-0.8B-GGUF", "mmproj-BF16.gguf", True, True), ("unsloth/Inkling-2-Mini-GGUF", "mmproj-BF16.gguf", False, False),
                          ("unsloth/Qwen4-35B-A3B-GGUF", "mmproj-BF16.gguf", False, False)])

    def test_qwen35_selection(self):
        args = generator.parse_args(["qwen35", "--model", "Qwen3.5-4B", "--threads", "3"])
        self.assertEqual((args.family, args.qwen35_model, args.repo, args.revision, args.threads),
                         ("qwen35", "Qwen3.5-4B", "Qwen/Qwen3.5-4B", generator.QWEN35_MODELS["Qwen3.5-4B"]["revision"], 3))
        self.assertEqual(Path(args.output_dir), Path(generator.OUT_DIR) / "qwen35-4b")
        self.assertEqual((args.gguf_repo, args.gguf_file), ("lmstudio-community/Qwen3.5-4B-GGUF", "Qwen3.5-4B-Q4_K_M.gguf"))
        with tempfile.TemporaryDirectory(prefix="llmx_reference_qwen35_out_") as directory:
            self.assertTrue(Path(generator.parse_args(["qwen35", "--model", "Qwen3.5-0.8B", "--output-dir", directory]).output_dir).samefile(directory))
        invalid = [["qwen35"], ["logits", "--model", "Qwen3.5-0.8B"], ["qwen35", "--model", "Qwen3.5-9B"],
                   ["qwen35", "--model", "Qwen3.5-0.8B", "--repo", "Qwen/Qwen3.5-4B", "--revision", "a" * 40],
                   ["qwen35", "--model", "Qwen3.5-0.8B", "--gguf-repo", "a/b", "--gguf-file", "c.gguf"],
                   ["qwen35", "--model", "Qwen3.5-0.8B", "--weights-gguf", str(SCRIPT)],
                   ["qwen35", "--model", "Qwen3.5-0.8B", "--threads", "0"],
                   # The Qwen3 goldens and another model's goldens are not this model's to write.
                   ["qwen35", "--model", "Qwen3.5-0.8B", "--output-dir", generator.OUT_DIR],
                   ["qwen35", "--model", "Qwen3.5-0.8B", "--output-dir", os.path.join(generator.OUT_DIR, "qwen35-4b")]]
        with contextlib.redirect_stderr(io.StringIO()):
            for argv in invalid:
                with self.subTest(argv=argv), self.assertRaises(SystemExit) as error:
                    generator.parse_args(argv)
                self.assertEqual(error.exception.code, 2)
        # A pinned qwen35 file's file-exact reference is the checkpoint whose goldens are for it, which --repo and --revision cannot replace, and its goldens never go over committed ones.
        with tempfile.TemporaryDirectory(prefix="llmx_reference_qwen35_file_exact_") as directory:
            path = os.path.join(directory, "Qwen3.5-0.8B-Q4_K_M.gguf")
            Path(path).write_bytes(b"GGUF")
            out = os.path.join(directory, "goldens")
            args = generator.parse_args(["file-exact", "--weights-gguf", path, "--output-dir", out])
            self.assertEqual((args.family, args.qwen35_model, args.repo, args.gguf_repo, args.gguf_file),
                             ("qwen35", "Qwen3.5-0.8B", "Qwen/Qwen3.5-0.8B", "unsloth/Qwen3.5-0.8B-GGUF", "Qwen3.5-0.8B-Q4_K_M.gguf"))
            for extra in (["--repo", "Qwen/Qwen3.5-4B", "--revision", "a" * 40], ["--revision", "a" * 40]):
                with self.subTest(extra=extra), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                    generator.parse_args(["file-exact", "--weights-gguf", path, "--output-dir", out] + extra)
                self.assertEqual(error.exception.code, 2)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                generator.parse_args(["file-exact", "--weights-gguf", path, "--output-dir", os.path.join(generator.OUT_DIR, "qwen35-0.8b")])
            self.assertEqual(error.exception.code, 2)
            # --round makes the HF-int8 control of file-exact and no other mode's goldens.
            self.assertEqual(generator.parse_args(["file-exact", "--weights-gguf", path, "--output-dir", out, "--round", "int8"]).round, "int8")
            for argv in (["qwen35", "--model", "Qwen3.5-0.8B", "--round", "int8"], ["logits", "--round", "int8"], ["file-exact", "--weights-gguf", path, "--output-dir", out, "--round", "f16"]):
                with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                    generator.parse_args(argv)
                self.assertEqual(error.exception.code, 2)

    def test_qwen35_tensors_undo_the_converter(self):
        import spec_decode
        # A qwen35 file written as the converter writes one, from HF-order tensors of a model with 3 V heads to each of 2 K heads, a linear layer, an attention layer and an MTP block.
        width, vocab, hk, hv, dk, dv = 4, 5, 2, 6, 2, 3
        conv = 2 * hk * dk + hv * dv
        # The converter stores HF's V head h * 3 + s as V head s * 2 + h.
        held = [(j % hk) * (hv // hk) + j // hk for j in range(hv)]

        def tiled(values, rows, block, cols=1, offset=0, columns=False):
            if columns:
                return [values[r * rows + offset + held[j // block] * block + j % block] for r in range(len(values) // rows) for j in range(rows)]
            head_rows = [offset + held[j // block] * block + j % block for j in range(rows - offset)]
            return values[:offset * cols] + [values[r * cols + c] for r in head_rows for c in range(cols)]

        state, written = {}, []

        def add(gguf, hf, shape, stored=None):
            count = 1
            for n in shape:
                count *= n
            values = [0.25 * (len(state) * 64 + i) for i in range(count)]
            state[hf] = (shape, values)
            data = stored(values) if stored else values
            written.append((gguf, list(reversed(shape)) if len(shape) < 3 else [shape[2], shape[0]], spec_decode.F32, struct.pack("<%df" % count, *data)))

        norm = lambda values: [v + 1 for v in values]
        add("token_embd.weight", "model.embed_tokens.weight", [vocab, width])
        add("output_norm.weight", "model.norm.weight", [width], norm)
        add("output.weight", "lm_head.weight", [vocab, width])
        linear = "model.layers.0.linear_attn."
        add("blk.0.attn_norm.weight", "model.layers.0.input_layernorm.weight", [width], norm)
        add("blk.0.post_attention_norm.weight", "model.layers.0.post_attention_layernorm.weight", [width], norm)
        add("blk.0.attn_qkv.weight", linear + "in_proj_qkv.weight", [conv, width], lambda v: tiled(v, conv, dv, width, 2 * hk * dk))
        add("blk.0.attn_gate.weight", linear + "in_proj_z.weight", [hv * dv, width], lambda v: tiled(v, hv * dv, dv, width))
        add("blk.0.ssm_alpha.weight", linear + "in_proj_a.weight", [hv, width], lambda v: tiled(v, hv, 1, width))
        add("blk.0.ssm_beta.weight", linear + "in_proj_b.weight", [hv, width], lambda v: tiled(v, hv, 1, width))
        add("blk.0.ssm_conv1d.weight", linear + "conv1d.weight", [conv, 1, 4], lambda v: tiled(v, conv, dv, 4, 2 * hk * dk))
        add("blk.0.ssm_a", linear + "A_log", [hv], lambda v: tiled([-math.exp(x / 64) for x in v], hv, 1))
        add("blk.0.ssm_dt.bias", linear + "dt_bias", [hv], lambda v: tiled(v, hv, 1))
        add("blk.0.ssm_norm.weight", linear + "norm.weight", [dv])
        add("blk.0.ssm_out.weight", linear + "out_proj.weight", [width, hv * dv], lambda v: tiled(v, hv * dv, dv, columns=True))
        attention = "model.layers.1.self_attn."
        for name, hf, shape in (("attn_q", "q_proj", [8, width]), ("attn_k", "k_proj", [2, width]), ("attn_v", "v_proj", [2, width]),
                                ("attn_output", "o_proj", [width, 4])):
            add("blk.1.%s.weight" % name, attention + hf + ".weight", shape)
        for name, hf in (("attn_q_norm", "q_norm"), ("attn_k_norm", "k_norm")):
            add("blk.1.%s.weight" % name, attention + hf + ".weight", [2], norm)
        add("blk.1.ffn_down.weight", "model.layers.1.mlp.down_proj.weight", [width, 3])
        add("blk.2.nextn.eh_proj.weight", "mtp.fc.weight", [width, 2 * width])
        del state["mtp.fc.weight"]
        # The A_log a file holds is -exp(A_log) rounded to f32, so its log comes back within that rounding.
        state[linear + "A_log"] = ([hv], [x / 64 for x in state[linear + "A_log"][1]])
        metadata = {"general.architecture": (8, "qwen35"), "qwen35.block_count": (4, 3), "qwen35.nextn_predict_layers": (4, 1),
                    "qwen35.ssm.group_count": (4, hk), "qwen35.ssm.time_step_rank": (4, hv), "qwen35.ssm.state_size": (4, dk),
                    "qwen35.ssm.inner_size": (4, hv * dv)}
        with tempfile.TemporaryDirectory(prefix="llmx_reference_qwen35_state_") as directory:
            path = os.path.join(directory, "tiny.gguf")
            spec_decode.write_gguf(path, metadata, written)
            got, types = generator.gguf_state(path, numpy=False)
            self.assertEqual(types, {"F32": len(state)})
            self.assertEqual(set(got), set(state))
            for key, (shape, values) in state.items():
                with self.subTest(key=key):
                    self.assertEqual(got[key][0], shape)
                    if key.endswith("A_log"):
                        self.assertTrue(all(abs(a - b) < 1e-6 for a, b in zip(got[key][1], values)))
                    else:
                        self.assertEqual(got[key][1], values)
            spec_decode.write_gguf(path, metadata, written + [("blk.0.ssm_extra", [hv], spec_decode.F32, struct.pack("<%df" % hv, *[0.0] * hv))])
            with self.assertRaisesRegex(SystemExit, "blk.0.ssm_extra"):
                generator.gguf_state(path, numpy=False)

    def test_qwen35moe_tensors_join_the_expert_halves(self):
        import spec_decode
        with tempfile.TemporaryDirectory(prefix="llmx_reference_qwen35moe_state_") as directory:
            path = os.path.join(directory, "tiny.gguf")
            state = write_routed_layer(path)
            layer = "model.layers.0.mlp."
            (experts, rows, width), joined = state[layer + "experts.gate_up_proj"]
            rows //= 2
            got, types = generator.gguf_state(path, numpy=False)
            self.assertEqual((got, types), (state, {"F32": len(state)}))
            model = spec_decode.GGUF(path)
            # The layered reference decodes one layer's tensors at a time; the up stack alone gives nothing, and the gate stack gives the whole gate_up_proj.
            by_name = {t.name: t for t in model.tensors}
            self.assertEqual(list(generator.qwen35_tensors(model, False, [by_name["blk.0.ffn_up_exps.weight"]])), [])
            self.assertEqual([(name, shape, values) for name, shape, values, _ in generator.qwen35_tensors(model, False, [by_name["blk.0.ffn_gate_exps.weight"]])],
                             [(layer + "experts.gate_up_proj", [experts, 2 * rows, width], joined)])
            if importlib.util.find_spec("numpy"):
                self.assertEqual({key: (shape, list(values)) for key, (shape, values) in generator.gguf_state(path)[0].items()}, state)

    def test_qwen35_reference_loads_as_pinned(self):
        # load_qwen35 against doubles: the versions, float32 and eager attention, transformers' torch forms, and the keys a load may leave out.
        dtype = object()

        def load(torch_version="2.5.1+cpu", transformers_version="5.17.0", tokenizers_version="0.23.2", installed=(), missing=(), mismatched=(), unexpected=()):
            model = MagicMock()
            model.cpu.return_value = model
            info = {"missing_keys": list(missing), "mismatched_keys": list(mismatched),
                    "unexpected_keys": ["mtp.fc.weight", "model.visual.blocks.0.attn.qkv.weight"] + list(unexpected)}
            causal = SimpleNamespace(from_pretrained=MagicMock(return_value=(model, info)))
            modeling = SimpleNamespace(torch_chunk_gated_delta_rule=MagicMock(return_value="chunked"), torch_recurrent_gated_delta_rule=MagicMock())
            torch = SimpleNamespace(__version__=torch_version, float32=dtype, set_num_threads=MagicMock())
            modules = {"torch": torch, "tokenizers": SimpleNamespace(__version__=tokenizers_version),
                       "transformers": SimpleNamespace(__version__=transformers_version, Qwen3_5ForCausalLM=causal),
                       "transformers.models": SimpleNamespace(), "transformers.models.qwen3_5": SimpleNamespace(modeling_qwen3_5=modeling),
                       "transformers.models.qwen3_5.modeling_qwen3_5": modeling,
                       "torchvision": SimpleNamespace(__version__=generator.QWEN35_ENV["torchvision"]), "PIL": SimpleNamespace(__version__=generator.QWEN35_ENV["pillow"])}
            args = generator.parse_args(["qwen35", "--model", "Qwen3.5-0.8B", "--threads", "2"])
            with patch.dict(sys.modules, modules), patch.object(generator, "qwen35_checkpoint", return_value="checkpoint"), \
                 patch.object(generator, "Qwen35Tokenizer"), patch.object(importlib.util, "find_spec", side_effect=lambda name: name in installed or None):
                result = generator.load_qwen35(args)
            return args, torch, causal, modeling, model, result

        args, torch, causal, modeling, model, result = load()
        causal.from_pretrained.assert_called_once_with("checkpoint", dtype=dtype, attn_implementation="eager", output_loading_info=True)
        torch.set_num_threads.assert_called_once_with(2)
        model.eval.assert_called_once_with()
        self.assertIs(result[3], model)
        self.assertEqual(args.qwen35["gguf_files"], generator.QWEN35_MODELS["Qwen3.5-0.8B"]["gguf_files"])
        # The goldens are HF's full forward: its chunked form is counted and its token-by-token recurrence refused.
        self.assertEqual(modeling.torch_chunk_gated_delta_rule(1), "chunked")
        self.assertEqual(args.chunked_calls, 1)
        with self.assertRaisesRegex(SystemExit, "recurrence"):
            modeling.torch_recurrent_gated_delta_rule(1)
        refusals = [({"torch_version": "2.6.0+cpu"}, "2.5.1"), ({"transformers_version": "5.16.0"}, "5.17.0"),
                    ({"tokenizers_version": "0.22.1"}, "0.23.2"), ({"installed": ("kernels",)}, "kernels"),
                    ({"installed": ("fla",)}, "fla"), ({"installed": ("causal_conv1d",)}, "causal_conv1d"),
                    ({"missing": ("model.norm.weight",)}, "model.norm.weight"),
                    ({"mismatched": ("model.layers.0.linear_attn.A_log",)}, "model.layers.0.linear_attn.A_log"),
                    ({"unexpected": ("model.language_model.extra",)}, "model.language_model.extra")]
        for change, message in refusals:
            with self.subTest(change=change), self.assertRaisesRegex(SystemExit, message):
                load(**change)

    def test_qwen35_checkpoint_files_are_held_to_their_digests(self):
        with tempfile.TemporaryDirectory(prefix="llmx_reference_qwen35_checkpoint_") as directory:
            files = {"config.json": b"{}", "model.safetensors": b"weights"}
            for name, raw in files.items():
                (Path(directory) / name).write_bytes(raw)
            spec = {"repo": "a/b", "revision": "c" * 40, "sha256": {name: hashlib.sha256(raw).hexdigest() for name, raw in files.items()}}
            hub = SimpleNamespace(hf_hub_download=MagicMock(side_effect=lambda repo, name, revision: str(Path(directory) / name)))
            with patch.dict(sys.modules, {"huggingface_hub": hub}):
                self.assertTrue(Path(generator.qwen35_checkpoint(spec)).samefile(directory))
                self.assertEqual(hub.hf_hub_download.call_args_list, [call("a/b", name, revision="c" * 40) for name in files])
                with self.assertRaisesRegex(SystemExit, "model.safetensors"):
                    generator.qwen35_checkpoint(dict(spec, sha256=dict(spec["sha256"], **{"model.safetensors": "0" * 64})))

    def test_committed_qwen35_goldens_are_the_generators(self):
        # Each model's goldens record the generator's checkpoint, files, prompts, conversations, template and excerpts, and the consumer pins every one of them.
        import baseline_qwen35
        pinned = set()
        for spec in generator.QWEN35_MODELS.values():
            directory = Path(generator.OUT_DIR) / spec["directory"]
            docs = {path.name: json.loads(path.read_text(encoding="utf-8")) for path in directory.glob("*.json")}
            self.assertEqual(sorted(docs), sorted(["baseline_logits.json", "baseline_chat.json"] + list(baseline_qwen35.PPL_GOLDENS.values())))
            pinned.update(spec["directory"] + "/" + name for name in docs)
            for name, doc in docs.items():
                with self.subTest(golden=spec["directory"] + "/" + name):
                    self.assertEqual((doc["reference_repo"], doc["reference_revision"], doc["gguf_files"]), (spec["repo"], spec["revision"], spec["gguf_files"]))
                    self.assertEqual((doc["reference_dtype"], doc["attention"], doc["transformers_version"]), ("float32", "eager", generator.QWEN35_ENV["transformers"]))
            self.assertEqual([case["text"] for case in docs["baseline_logits.json"]["cases"]], generator.LOGIT_PROMPTS)
            chat = docs["baseline_chat.json"]
            self.assertEqual(chat["template_sha256"], spec["template_sha256"])
            self.assertEqual([(case["name"], case["messages"]) for case in chat["cases"]], [(name, messages) for name, messages in generator.QWEN35_CHATS])
            for context, name in baseline_qwen35.PPL_GOLDENS.items():
                self.assertEqual((docs[name]["chars"], docs[name]["chunk_cases"][0]["context_size"]), (generator.QWEN35_PPL[context], context))
        # A file's committed file-exact goldens hold the generator's prompts and 512-token excerpt, run on the checkpoint its entry names with that very file's weights.
        import baseline
        for sha256, directory in baseline_qwen35.FILE_EXACT.items():
            spec = next(spec for spec in baseline.PINNED if spec["sha256"] == sha256)
            model = next(model for model in generator.QWEN35_MODELS.values() if spec["file"] in model["gguf_files"])
            docs = {path.name: json.loads(path.read_text(encoding="utf-8")) for path in (Path(generator.OUT_DIR) / directory).glob("*.json")}
            self.assertIn(sorted(docs), (["baseline_logits.json", baseline_qwen35.PPL_GOLDENS[512]], ["baseline_chat.json", "baseline_logits.json", baseline_qwen35.PPL_GOLDENS[512]]))
            if "baseline_chat.json" in docs:
                self.assertEqual([(case["name"], case["messages"]) for case in docs["baseline_chat.json"]["cases"]], [(name, messages) for name, messages in generator.QWEN35_CHATS])
            pinned.update(directory + "/" + name for name in docs)
            for name, doc in docs.items():
                with self.subTest(golden=directory + "/" + name):
                    self.assertEqual((doc["reference_repo"], doc["reference_revision"]), (model["repo"], model["revision"]))
                    self.assertEqual((doc["weights"]["file"], doc["weights"]["sha256"]), (spec["file"], sha256))
                    self.assertEqual((doc["reference_dtype"], doc["attention"], doc["transformers_version"]), ("float32", "eager", generator.QWEN35_ENV["transformers"]))
                    self.assertNotIn("activation_rounding", doc)
            self.assertEqual([case["text"] for case in docs["baseline_logits.json"]["cases"]], generator.LOGIT_PROMPTS)
            self.assertEqual(docs[baseline_qwen35.PPL_GOLDENS[512]]["chars"], generator.QWEN35_PPL[512])
        # A directory's goldens that the layered tool made from the directory itself, an FP8 one among them, hold its weight files' SHA-256 as DIRECTORIES pins them.
        for golden, weights in baseline_qwen35.DIRECTORIES.items():
            if any(spec["directory"] == golden for spec in generator.QWEN35_MODELS.values()):
                continue
            docs = {path.name: json.loads(path.read_text(encoding="utf-8")) for path in (Path(generator.OUT_DIR) / golden).glob("*.json")}
            self.assertEqual(sorted(docs), ["baseline_logits.json", baseline_qwen35.PPL_GOLDENS[512]])
            pinned.update(golden + "/" + name for name in docs)
            for name, doc in docs.items():
                with self.subTest(golden=golden + "/" + name):
                    self.assertEqual((doc["_comment"], doc["layered"]["safetensors_sha256"]), (layered.COMMENT, weights))
                    self.assertEqual((doc["reference_dtype"], doc["attention"], doc["transformers_version"]), ("float32", "eager", generator.QWEN35_ENV["transformers"]))
            self.assertEqual([case["text"] for case in docs["baseline_logits.json"]["cases"]], generator.LOGIT_PROMPTS)
        self.assertEqual(pinned | {baseline_qwen35.TOKENIZER_GOLDEN}, set(baseline_qwen35.GOLDEN_SHA256))

    @unittest.skipUnless(sys.platform == "win32", "Windows short-path aliases")
    def test_short_windows_output_directory(self):
        import ctypes
        short_path = ctypes.windll.kernel32.GetShortPathNameW
        short_path.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint]
        short_path.restype = ctypes.c_uint
        with tempfile.TemporaryDirectory(prefix="llmx_reference_short_path_") as directory:
            resolved = str(Path(directory).resolve())
            buffer = ctypes.create_unicode_buffer(32768)
            length = short_path(resolved, buffer, len(buffer))
            self.assertTrue(0 < length < len(buffer))
            if buffer.value == resolved:
                self.skipTest("Filesystem does not provide a short-path alias")
            with patch.object(tempfile, "tempdir", buffer.value):
                self.test_defaults_and_invalid_selection()

    def test_logits_passes_reference_identity_to_loaders(self):
        with tempfile.TemporaryDirectory(prefix="llmx_reference_logits_") as directory:
            args = generator.parse_args(["logits", "--output-dir", directory,
                                         "--revision", "b" * 40, "--threads", "2"])
            ids = MagicMock()
            ids.shape = (1, 2)
            ids.__getitem__.return_value.tolist.return_value = [11, 12]
            tokenizer = MagicMock(return_value=SimpleNamespace(input_ids=ids))
            model = MagicMock()
            model.cpu.return_value = model
            auto_tokenizer = SimpleNamespace(from_pretrained=MagicMock(return_value=tokenizer))
            auto_model = SimpleNamespace(from_pretrained=MagicMock(return_value=model))
            dtype = object()
            torch = SimpleNamespace(__version__="test-torch", float32=dtype,
                set_num_threads=MagicMock(), inference_mode=contextlib.nullcontext,
                topk=lambda logits, count: SimpleNamespace(
                    indices=SimpleNamespace(tolist=lambda: list(range(count))),
                    values=[float(i) for i in range(count)]))
            transformers = SimpleNamespace(__version__="test-transformers",
                AutoTokenizer=auto_tokenizer, AutoModelForCausalLM=auto_model)
            with patch.dict(sys.modules, torch=torch, transformers=transformers), contextlib.redirect_stdout(io.StringIO()):
                generator.gen_logits(args)
            auto_tokenizer.from_pretrained.assert_called_once_with(args.repo, revision="b" * 40)
            auto_model.from_pretrained.assert_called_once_with(args.repo, revision="b" * 40,
                torch_dtype=dtype, attn_implementation="eager")
            torch.set_num_threads.assert_called_once_with(2)
            model.cpu.assert_called_once_with()
            model.eval.assert_called_once_with()
            self.assertEqual(tokenizer.call_args_list, [call(text, add_special_tokens=False, return_tensors="pt")
                                                       for text in generator.LOGIT_PROMPTS])
            self.assertEqual(model.call_args_list, [call(ids, use_cache=False)] * len(generator.LOGIT_PROMPTS))
            doc = json.loads((Path(directory) / "baseline_logits.json").read_text())
            self.assertEqual(doc["reference_revision"], "b" * 40)
            self.assertEqual(doc["reference_dtype"], "float32")
            self.assertEqual(doc["attention"], "eager")
            self.assertEqual(doc["threads"], 2)
            self.assertEqual(doc["torch_version"], "test-torch")
            self.assertTrue(all(case["token_ids"] == [11, 12] for case in doc["cases"]))

    def test_qwen35_tokenizer_golden_keeps_reached_merges_and_the_files_token_types(self):
        # The byte map writes the space of "ab c" as U+0120; HF cuts the text before it, and the merge of "b" with it joins across that cut, so it must be kept for a pretokenizer that does not cut there.
        # The added tokens take the GGUF files' types, control for a special token or one written <|name|> and user-defined for the rest, and a token only the config adds is kept apart.
        space = "\u0120"
        alphabet = ["a", "b", "c", "x", "y", space]
        merges = ["a b", space + " c", "x y", "b " + space, "ab " + space + "c"]
        vocab = {t: i for i, t in enumerate(alphabet + ["ab", space + "c", "xy", "b" + space, "ab" + space + "c"])}
        added = [{"id": 20, "content": "<s>", "special": True}, {"id": 21, "content": "<t>", "special": False},
                 {"id": 22, "content": "<|x|>", "special": False}]
        spec = {"model": {"vocab": vocab, "merges": merges}, "added_tokens": added}
        config = {"added_tokens_decoder": {str(a["id"]): a for a in added + [{"id": 23, "content": "<u>", "special": True}]}}
        byte_level = MagicMock()
        byte_level.return_value.pre_tokenize_str = lambda text: [(text.replace(" ", space), (0, len(text)))]
        byte_level.alphabet.return_value = alphabet
        with tempfile.TemporaryDirectory(prefix="llmx_reference_qwen35_") as directory:
            files = {"tokenizer.json": json.dumps(spec).encode(), "tokenizer_config.json": json.dumps(config).encode()}
            for name, raw in files.items():
                (Path(directory) / name).write_bytes(raw)
            digests = {name: hashlib.sha256(raw).hexdigest() for name, raw in files.items()}
            hub = SimpleNamespace(hf_hub_download=MagicMock(side_effect=lambda repo, name, revision: str(Path(directory) / name)))
            encoded = SimpleNamespace(ids=[vocab["ab"], vocab[space + "c"]])
            tokenizers = SimpleNamespace(__version__="test-tokenizers",
                Tokenizer=SimpleNamespace(from_file=MagicMock(return_value=SimpleNamespace(encode=MagicMock(return_value=encoded)))),
                pre_tokenizers=SimpleNamespace(ByteLevel=byte_level))
            with patch.dict(sys.modules, {"tokenizers": tokenizers, "tokenizers.pre_tokenizers": tokenizers.pre_tokenizers,
                                          "huggingface_hub": hub}), \
                 patch.object(generator, "QWEN35_CASES", ["ab c"]), contextlib.redirect_stdout(io.StringIO()):
                # A file whose digest is not the pinned one is refused before anything is written.
                with patch.object(generator, "QWEN35_SHA256", dict(digests, **{"tokenizer_config.json": "0" * 64})), \
                     self.assertRaisesRegex(SystemExit, "tokenizer_config.json"):
                    generator.gen_tokenizer_qwen35(directory)
                self.assertFalse((Path(directory) / "baseline_tokenizer_qwen35.json").exists())
                hub.hf_hub_download.reset_mock()
                with patch.object(generator, "QWEN35_SHA256", digests):
                    generator.gen_tokenizer_qwen35(directory)
            self.assertEqual(hub.hf_hub_download.call_args_list,
                             [call(generator.QWEN35_REPO, name, revision=generator.QWEN35_REVISION) for name in ("tokenizer.json", "tokenizer_config.json")])
            doc = json.loads((Path(directory) / "baseline_tokenizer_qwen35.json").read_text(encoding="utf-8"))
        self.assertEqual(doc["merges"], ["a b", space + " c", "b " + space, "ab " + space + "c"])
        self.assertEqual(doc["tokens"], {str(i): t for t, i in vocab.items() if t != "xy"} | {"20": "<s>", "21": "<t>", "22": "<|x|>"})
        self.assertEqual(doc["config_tokens"], {"23": "<u>"})
        self.assertEqual(doc["token_types"], {"20": 3, "21": 4, "22": 3, "23": 3})
        self.assertEqual(doc["cases"], [{"text": "ab c", "ids": encoded.ids}])
        self.assertEqual(doc["tokenizers_version"], "test-tokenizers")
        self.assertEqual((doc["tokenizer_json_sha256"], doc["tokenizer_config_json_sha256"]), (digests["tokenizer.json"], digests["tokenizer_config.json"]))

    def test_committed_qwen35_tokenizer_golden_is_the_generators(self):
        # Changing the generator's texts, commit or pinned digests without regenerating the golden fails here.
        doc = json.loads((Path(generator.OUT_DIR) / "baseline_tokenizer_qwen35.json").read_text(encoding="utf-8"))
        self.assertEqual([case["text"] for case in doc["cases"]], generator.QWEN35_CASES)
        self.assertEqual((doc["tokenizer_repo"], doc["tokenizer_revision"]), (generator.QWEN35_REPO, generator.QWEN35_REVISION))
        self.assertEqual({"tokenizer.json": doc["tokenizer_json_sha256"], "tokenizer_config.json": doc["tokenizer_config_json_sha256"]},
                         generator.QWEN35_SHA256)

    def test_committed_file_tokenizer_goldens_are_the_generators(self):
        # Changing the generator's texts, revision or pinned digest without regenerating a golden fails here; the added tokens are the typed ones, in id order.
        # tests/tokenizer.py checks each golden through a file naming the generator's pretokenizer.
        spec = importlib.util.spec_from_file_location("llmx_tokenizer_test", Path(__file__).resolve().parent / "tokenizer.py")
        checker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(checker)
        self.assertEqual({family: pre for family, (_, pre) in checker.FILE_GOLDENS.items()},
                         {family: pin["pre"] for family, pin in generator.FILE_TOKENIZERS.items()})
        for family, pin in generator.FILE_TOKENIZERS.items():
            with self.subTest(family=family):
                doc = json.loads((Path(generator.OUT_DIR) / ("baseline_tokenizer_%s.json" % family)).read_text(encoding="utf-8"))
                added = [doc["tokens"][i] for i in sorted(doc["token_types"], key=int)]
                # A whole-piece golden's witnesses, each one piece whose merges alone give other ids, follow its fixed texts.
                witnesses = [case for case in doc["cases"] if "merges_only_ids" in case]
                self.assertEqual(len(witnesses), generator.WHOLE_PIECE_WITNESSES if family == "inkling2" else 0)
                self.assertTrue(all(len(case["pieces"]) == 1 and case["merges_only_ids"] != case["ids"] for case in witnesses))
                fixed = pin["cases"] + [case["text"] for case in witnesses]
                self.assertEqual([case["text"] for case in doc["cases"]], generator.file_tokenizer_cases(fixed, added))
                self.assertEqual((doc["tokenizer_repo"], doc["tokenizer_revision"], doc["tokenizer_json_sha256"]),
                                 (pin["repo"], pin["revision"], pin["sha256"]))

    def test_control_text_generator_runs_on_a_checkpoint(self):
        # The generator runs to its end on stand-ins for DeepSeek's two files and the tokenizer, and keeps the merges that the prompt and its normalized form reach.
        types = json.loads((Path(generator.OUT_DIR) / "baseline_tokenizer_deepseek41.json").read_text(encoding="utf-8"))["token_types"]
        vocab = {t: 10 ** 6 + i for i, t in enumerate(["a", "b", "c", "x", "y", "z", "ab", "xy", "yz"])}
        spec = {"model": {"vocab": vocab, "merges": ["a b", "x y", "y z"]}, "added_tokens": [{"id": int(i), "content": "<%s>" % i} for i in types]}
        encoding = "\n".join(('IMAGE_PLACEHOLDER, bos_token, eos_token, _GROUNDING_TOKENS = "<i>", "<s>", "</s>", ["<g>"]',
                              'def encode_messages(messages, thinking_mode): return "abc"', "def tokenize_prompt(prompt, tokenizer): return [%d]" % vocab["ab"]))
        tokenizer = SimpleNamespace(encode=lambda text, add_special_tokens: SimpleNamespace(ids=[vocab["c"]]),
                                    normalizer=SimpleNamespace(normalize_str=lambda text: text.replace("c", "xy")))
        byte_level = MagicMock()
        byte_level.return_value.pre_tokenize_str = lambda text: [(text, (0, len(text)))]
        byte_level.alphabet.return_value = ["a", "b", "c", "x", "y", "z"]
        tokenizers = SimpleNamespace(__version__="test-tokenizers", Tokenizer=SimpleNamespace(from_file=lambda path: tokenizer),
                                     pre_tokenizers=SimpleNamespace(ByteLevel=byte_level))
        jinja2 = MagicMock()
        jinja2.sandbox.ImmutableSandboxedEnvironment.return_value.from_string.return_value.render.return_value = "abc"
        with tempfile.TemporaryDirectory(prefix="llmx_reference_control_") as directory:
            (Path(directory) / "encoding").mkdir()
            files = {"DEEPSEEK41_TOKENIZER_SHA256": ("tokenizer.json", json.dumps(spec).encode()), "DEEPSEEK41_ENCODING_SHA256": ("encoding/encoding.py", encoding.encode())}
            for name, raw in files.values():
                (Path(directory) / name).write_bytes(raw)
            with patch.dict(sys.modules, {"tokenizers": tokenizers, "tokenizers.pre_tokenizers": tokenizers.pre_tokenizers, "jinja2": jinja2, "jinja2.sandbox": jinja2.sandbox}), \
                 patch.multiple(generator, **{pin: hashlib.sha256(raw).hexdigest() for pin, (_, raw) in files.items()}), contextlib.redirect_stdout(io.StringIO()):
                generator.gen_control_text_deepseek41(directory, directory)
            doc = json.loads((Path(directory) / "deepseek41_control_text.json").read_text(encoding="utf-8"))
        self.assertEqual(doc["merges"], ["a b", "x y"])
        self.assertEqual(doc["tokens"], {str(i): t for t, i in vocab.items() if t != "yz"} | {i: "<%s>" % i for i in types})
        self.assertEqual({(case["text"], tuple(case["ids"]), tuple(case["whole_string_ids"])) for case in doc["cases"]}, {("abc", (vocab["ab"],), (vocab["c"],))})

    def test_committed_control_text_golden_is_the_generators(self):
        # Changing the template, the pinned files or the deepseek41 golden's token types without regenerating the control-text golden fails here; tests/chat_template.cpp renders its cases.
        doc = json.loads((Path(generator.OUT_DIR) / "deepseek41_control_text.json").read_text(encoding="utf-8"))
        types = json.loads((Path(generator.OUT_DIR) / "baseline_tokenizer_deepseek41.json").read_text(encoding="utf-8"))["token_types"]
        self.assertEqual((doc["template"], doc["tokenizer_json_sha256"], doc["encoding_repo"], doc["encoding_revision"], doc["encoding_py_sha256"], doc["token_types"]),
                         (generator.CONTROL_TEXT_TEMPLATE, generator.DEEPSEEK41_TOKENIZER_SHA256, generator.DEEPSEEK41_ENCODING_REPO,
                          generator.DEEPSEEK41_ENCODING_REVISION, generator.DEEPSEEK41_ENCODING_SHA256, types))

    def test_qwen35_environment_is_offline_at_its_versions_without_replacements(self):
        # Every qwen35 reference comes from HF's own torch functions in one pinned environment, so another torch, transformers or tokenizers version, or a package HF's qwen3_5 code would run in their place, is refused.
        modeling = SimpleNamespace()
        self.assertEqual(generator.QWEN35_ENV["transformers"], generator.CHAT_REFERENCE["transformers"])

        def modules(**versions):
            found = dict(generator.QWEN35_ENV, **versions)
            return {"torch": SimpleNamespace(__version__=found["torch"]), "tokenizers": SimpleNamespace(__version__=found["tokenizers"]),
                    "transformers": SimpleNamespace(__version__=found["transformers"]), "transformers.models.qwen3_5.modeling_qwen3_5": modeling,
                    "torchvision": SimpleNamespace(__version__=found["torchvision"]), "PIL": SimpleNamespace(__version__=found["pillow"])}

        with patch.dict(os.environ), patch.dict(sys.modules, modules()), \
             patch.object(generator.importlib.util, "find_spec", return_value=None) as find:
            os.environ.pop("HF_HUB_OFFLINE", None)
            os.environ.pop("TRANSFORMERS_OFFLINE", None)
            self.assertIs(generator.qwen35_environment()[2], modeling)
            self.assertEqual((os.environ["HF_HUB_OFFLINE"], os.environ["TRANSFORMERS_OFFLINE"]), ("1", "1"))
            self.assertEqual(sorted(c.args[0] for c in find.call_args_list), ["causal_conv1d", "fla", "kernels"])
        for change in ({"torch": "2.6.0+cpu"}, {"transformers": "5.16.0"}, {"tokenizers": "0.22.1"}, {"torchvision": "0.21.0+cpu"}, {"pillow": "12.0.0"}):
            with self.subTest(change=change), patch.dict(os.environ), patch.dict(sys.modules, modules(**change)), \
                 patch.object(generator.importlib.util, "find_spec", return_value=None), self.assertRaisesRegex(SystemExit, re.escape(list(change.values())[0])):
                generator.qwen35_environment()
        for package in generator.QWEN35_REPLACEMENTS:
            with self.subTest(package=package), patch.dict(os.environ), patch.dict(sys.modules, modules()), \
                 patch.object(generator.importlib.util, "find_spec", side_effect=lambda name: object() if name == package else None), \
                 self.assertRaisesRegex(SystemExit, "the %s package" % package):
                generator.qwen35_environment()

    def test_committed_image_fixture_is_the_generators(self):
        # The image decoding fixture records the environment the generator holds itself to, and its processor and cases are the generator's, so neither changes without regenerating it.
        sys.path.insert(0, str(SCRIPT.parent))
        import image_reference
        doc = json.loads((Path(generator.OUT_DIR) / "image_decode.json").read_text(encoding="utf-8"))
        env = dict(doc["environment"])
        self.assertEqual({k: env.pop(k) for k in ("pillow_wheel", "libjpeg_turbo", "zlib")}, generator.QWEN35_IMAGE_CODECS)
        self.assertEqual({k: env[k] for k in ("torch", "transformers", "torchvision", "pillow")}, {k: generator.QWEN35_ENV[k] for k in ("torch", "transformers", "torchvision", "pillow")})
        self.assertEqual(doc["processor"], image_reference.PROCESSOR)
        self.assertEqual(doc["generator"], "tools/gen_baseline.py image-decode")
        self.assertEqual(len(doc["smart_resize"]), 20 * (len(image_reference.RESIZE_BOUNDS) + 2))
        root = Path(generator.OUT_DIR) / "images"
        for case in doc["decode"] + doc["refuse"]:
            self.assertEqual(hashlib.sha256((root / case["file"]).read_bytes()).hexdigest(), case["sha256"], case["file"])

    def test_image_environment_refuses_other_codecs(self):
        # The Pillow wheel and the codecs it reports are part of the reference, so another wheel, libjpeg-turbo or zlib is refused before any image is written.
        sys.path.insert(0, str(SCRIPT.parent))
        import image_reference
        wheel = "".join("Tag: %s\n" % t for t in generator.QWEN35_IMAGE_CODECS["pillow_wheel"])
        codecs = {"libjpeg_turbo": generator.QWEN35_IMAGE_CODECS["libjpeg_turbo"], "zlib": generator.QWEN35_IMAGE_CODECS["zlib"]}
        runtime = (SimpleNamespace(__version__=generator.QWEN35_ENV["torch"]), SimpleNamespace(__version__=generator.QWEN35_ENV["transformers"]))
        for change in ({}, {"libjpeg_turbo": "3.1.0"}, {"zlib": "1.3.0"}, {"wheel": "Tag: cp312-cp312-win_amd64\n"}):
            versions = dict(codecs, **{k: v for k, v in change.items() if k != "wheel"})
            features = SimpleNamespace(version=lambda name, v=versions: v[name])
            pil = SimpleNamespace(__version__=generator.QWEN35_ENV["pillow"], features=features)
            dist = SimpleNamespace(read_text=lambda name, w=change.get("wheel", wheel): w)
            modules = {"PIL": pil, "PIL.features": features, "numpy": SimpleNamespace(__version__="2.2.6"),
                       "torchvision": SimpleNamespace(__version__=generator.QWEN35_ENV["torchvision"])}
            with self.subTest(change=change), patch.dict(sys.modules, modules), patch.object(image_reference, "_env_runtime", return_value=runtime), \
                 patch("importlib.metadata.distribution", return_value=dist):
                if change:
                    with self.assertRaisesRegex(SystemExit, "image references are made with"):
                        image_reference.environment()
                else:
                    self.assertEqual(image_reference.environment()["libjpeg_turbo"], codecs["libjpeg_turbo"])

    def test_qwen35_loading_holds_float32_eager_attention_and_the_keys(self):
        # The model loads from local files in float32 with eager attention, may leave only mtp.* and model.visual.* keys unused, and may miss none.
        dtype = object()
        torch = SimpleNamespace(float32=dtype)
        keys = ["model.norm.weight", "mtp.fc.weight", "model.visual.blocks.0.attn.qkv.weight"]

        def load(keys=keys, attention="eager", param=dtype, **report):
            model = MagicMock()
            model.state_dict.return_value = dict.fromkeys(["model.norm.weight", "lm_head.weight"])
            model.config._attn_implementation = attention
            model.parameters.return_value = [SimpleNamespace(dtype=dtype), SimpleNamespace(dtype=param)]
            info = dict({"missing_keys": set(), "unexpected_keys": set(), "mismatched_keys": set(), "error_msgs": []}, **report)
            loader = MagicMock(return_value=(model, info))
            got, unused = generator.load_qwen35_tiny("checkpoint", keys, torch, SimpleNamespace(Qwen3_5ForCausalLM=SimpleNamespace(from_pretrained=loader)))
            loader.assert_called_once_with("checkpoint", dtype=dtype, attn_implementation="eager", local_files_only=True, output_loading_info=True)
            self.assertIs(got, model)
            model.eval.assert_called_once_with()
            return unused

        self.assertEqual(load(), ["model.visual.blocks.0.attn.qkv.weight", "mtp.fc.weight"])
        refused = [({"keys": keys + ["model.layers.0.mlp.bias"]}, "model.layers.0.mlp.bias"),
                   ({"unexpected_keys": {"model.layers.9.gate"}}, "model.layers.9.gate"),
                   ({"missing_keys": {"lm_head.weight"}}, "lm_head.weight"),
                   ({"mismatched_keys": {("model.norm.weight", (37,), (38,))}}, "model.norm.weight"),
                   ({"error_msgs": ["size mismatch"]}, "size mismatch"),
                   ({"attention": "sdpa"}, "eager attention"), ({"param": object()}, "float32")]
        for change, message in refused:
            with self.subTest(change=change), self.assertRaisesRegex(SystemExit, message):
                load(**change)

    def test_committed_tiny_qwen35_goldens_are_the_generators(self):
        # The goldens come from HF's recurrence at the pinned version in float32 with eager attention, the full forward, which runs the chunked form, lands elsewhere, and only the MTP block's keys go unused.
        import qwen35
        doc = qwen35.golden()
        self.assertEqual((doc["torch_version"], doc["transformers_version"], doc["dtype"], doc["attention"]),
                         (generator.QWEN35_ENV["torch"], generator.QWEN35_ENV["transformers"], "float32", "eager"))
        bases = [fixture["name"] for fixture in doc["fixtures"] if not fixture["mtp"]]
        for fixture in doc["fixtures"]:
            with self.subTest(fixture=fixture["name"]):
                self.assertGreater(fixture["recurrent_steps"], 0)
                if fixture["mtp"]:
                    self.assertTrue(fixture["unused_keys"] and all(key.startswith("mtp.") for key in fixture["unused_keys"]))
                    self.assertIn(fixture["base"], bases)
                else:
                    self.assertEqual(fixture["unused_keys"], [])
                    self.assertGreater(fixture["full_forward_distance"], 0)
                    self.assertGreaterEqual(fixture["greedy"]["min_gap"], generator.QWEN35_GREEDY_GAP)

    def test_tiled_v_head_order(self):
        # tests/qwen35.py owns the order for the tiny writer, the file-exact references and the layered reference's GGUF comparison.
        import qwen35
        self.assertEqual(qwen35.tiled_order(2, 6), [0, 3, 1, 4, 2, 5])
        self.assertEqual(qwen35.tiled_order(16, 16), list(range(16)))
        # GGUF V head j reads K head j mod Hk, and the HF head it holds reads K head floor(i / r), the same one.
        for k_heads, v_heads in ((16, 32), (16, 48)):
            order = qwen35.tiled_order(k_heads, v_heads)
            self.assertEqual(sorted(order), list(range(v_heads)))
            self.assertTrue(all(order[j] // (v_heads // k_heads) == j % k_heads for j in range(v_heads)))
        self.assertEqual(qwen35.tiled(list("abcdef"), 2, 6, 1), list("adbecf"))

    def test_the_writers_tiled_order_maps_hf_dt_bias_onto_a_4b_gguf(self):
        # HF's dt_bias of one Qwen3.5-4B layer, put in the tiny qwen35 writer's tiled order, is that layer's ssm_dt.bias in a 4B GGUF bit for bit, and in HF's own order it is not.
        # So a misreading of the order that the writer and the kernels share fails here.
        import qwen35
        doc = json.loads((Path(generator.OUT_DIR) / "qwen35_4b_dt_bias.json").read_text(encoding="utf-8"))
        hf, gguf = doc["hf"]["values"], doc["gguf"]["values"]
        k_heads, v_heads = doc["gguf"]["ssm.group_count"], doc["gguf"]["ssm.time_step_rank"]
        self.assertEqual((len(hf), len(gguf), v_heads % k_heads), (v_heads, v_heads, 0))
        self.assertGreater(v_heads, k_heads)
        # HF stores bf16, which widens to float32 exactly.
        self.assertTrue(all(struct.unpack("<I", struct.pack("<f", value))[0] & 0xffff == 0 for value in hf))

        def packed(values):
            return struct.pack("<%df" % len(values), *values)

        self.assertEqual(packed(qwen35.tiled(hf, k_heads, v_heads, 1)), packed(gguf))
        self.assertNotEqual(packed(hf), packed(gguf))


LAYERED_SCRIPT = SCRIPT.parent / "gen_layered_reference.py"
LAYERED_SPEC = importlib.util.spec_from_file_location("llmx_gen_layered_reference", LAYERED_SCRIPT)
layered = importlib.util.module_from_spec(LAYERED_SPEC)
LAYERED_SPEC.loader.exec_module(layered)


class LayeredReference(unittest.TestCase):
    """tools/gen_layered_reference.py, which needs torch to run, through what it does without it: its arguments, its environment, its inputs, and the records it committed."""

    def test_peak_memory_on_this_platform(self):
        peak = layered.peak_gib()
        self.assertTrue(math.isfinite(peak))
        self.assertGreater(peak, 0)

    def test_peak_memory_posix_units(self):
        for platform, units in (("linux", 2 ** 20), ("darwin", 2 ** 30)):
            resource = SimpleNamespace(RUSAGE_SELF=17, getrusage=MagicMock(return_value=SimpleNamespace(ru_maxrss=units * 1.25)))
            with self.subTest(platform=platform), patch.object(layered.sys, "platform", platform), \
                 patch.dict(sys.modules, {"resource": resource}):
                self.assertEqual(layered.peak_gib(), 1.25)
                resource.getrusage.assert_called_once_with(resource.RUSAGE_SELF)

    def test_snapshot_sets_offline_before_hub_import(self):
        import builtins
        original = builtins.__import__
        download = MagicMock(return_value=os.path.join("cache", "revision", "config.json"))
        seen = []

        def importing(name, *args, **kwargs):
            if name == "huggingface_hub":
                seen.append((os.environ.get("HF_HUB_OFFLINE"), os.environ.get("TRANSFORMERS_OFFLINE")))
                return SimpleNamespace(hf_hub_download=download)
            return original(name, *args, **kwargs)

        with patch.dict(os.environ), patch.object(builtins, "__import__", importing):
            os.environ.pop("HF_HUB_OFFLINE", None)
            os.environ.pop("TRANSFORMERS_OFFLINE", None)
            self.assertEqual(layered.snapshot("a/model", "b" * 40), os.path.join("cache", "revision"))
        self.assertEqual(seen, [("1", "1")])
        download.assert_called_once_with("a/model", "config.json", revision="b" * 40, local_files_only=True)

    def test_layered_tokenizer_loads_are_explicitly_offline(self):
        loader = MagicMock(side_effect=RuntimeError("stopped before reference setup"))
        transformers = SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=loader))
        with tempfile.TemporaryDirectory(prefix="llmx_layered_offline_") as directory:
            Path(directory, "config.json").write_text(json.dumps({"model_type": "qwen3_moe"}))
            gguf = Path(directory, "model.gguf")
            gguf.write_bytes(b"GGUF")
            args = SimpleNamespace(repo="a/model", revision="b" * 40, threads=1, file_exact=True, fp8_fixture=False, loop_fixture=False, attention_chunk=None,
                                   gguf=str(gguf), gguf_repo="a/gguf", gguf_revision="c" * 40)
            for entry in (layered.goldens, layered.equality):
                with self.subTest(entry=entry.__name__), patch.object(layered, "snapshot", return_value=directory), \
                     patch.object(layered, "runtime", return_value=(None, transformers)), \
                     patch.dict(sys.modules, {"transformers": transformers}), contextlib.redirect_stdout(io.StringIO()), \
                     self.assertRaisesRegex(RuntimeError, "stopped before reference setup"):
                    entry(args)
                loader.assert_called_with(args.repo, revision=args.revision, local_files_only=True)

    def test_tokenizer_writer_can_use_the_cached_file_without_hub(self):
        tok = SimpleNamespace(encode=lambda text, add_special_tokens: SimpleNamespace(ids=[len(text)]))
        tokenizers = SimpleNamespace(Tokenizer=SimpleNamespace(from_file=MagicMock(return_value=tok)))
        hub = SimpleNamespace(hf_hub_download=MagicMock(return_value="downloaded.json"))
        with tempfile.TemporaryDirectory(prefix="llmx_layered_tokenizer_") as directory, \
             patch.dict(sys.modules, {"tokenizers": tokenizers, "huggingface_hub": hub}), \
             contextlib.redirect_stdout(io.StringIO()):
            args = SimpleNamespace(repo="a/model", revision="b" * 40, gguf_repo="a/gguf", gguf_file="model.gguf", output_dir=directory)
            generator.gen_tokenizer(args, "cached.json")
            hub.hf_hub_download.assert_not_called()
            tokenizers.Tokenizer.from_file.assert_called_with("cached.json")
            offline = Path(directory, "baseline_tokenizer.json").read_bytes()
            generator.gen_tokenizer(args)
            hub.hf_hub_download.assert_called_once_with(args.repo, "tokenizer.json", revision=args.revision)
            tokenizers.Tokenizer.from_file.assert_called_with("downloaded.json")
            self.assertEqual(Path(directory, "baseline_tokenizer.json").read_bytes(), offline)

    def test_qwen3moe_runtime_keeps_its_existing_reference_versions(self):
        versions = {"torch": "2.5.1+cpu", "transformers": "4.55.2", "numpy": "2.2.6"}
        modules = {name: SimpleNamespace(__version__=version) for name, version in versions.items()}
        modules["torch"].set_num_threads = MagicMock()
        with tempfile.TemporaryDirectory(prefix="llmx_moe_environment_") as directory, \
             patch.dict(os.environ), patch.dict(sys.modules, modules):
            Path(directory, "config.json").write_text(json.dumps({"model_type": "qwen3_moe"}))
            self.assertEqual(layered.runtime(2, directory), (modules["torch"], modules["transformers"]))
            modules["torch"].set_num_threads.assert_called_once_with(2)
            self.assertEqual((os.environ["HF_HUB_OFFLINE"], os.environ["TRANSFORMERS_OFFLINE"]), ("1", "1"))
            for name, module in modules.items():
                with self.subTest(name=name), patch.object(module, "__version__", "unsupported"), self.assertRaisesRegex(SystemExit, name):
                    layered.runtime(2, directory)
    def test_arguments(self):
        with tempfile.TemporaryDirectory(prefix="llmx_layered_args_") as directory:
            gguf = os.path.join(directory, "model.gguf")
            Path(gguf).write_bytes(b"GGUF")
            out = os.path.join(directory, "goldens")
            good = ["goldens", "--repo", "Qwen/Qwen3.5-9B", "--revision", "a" * 40, "--gguf", gguf, "--output-dir", out]
            args = layered.parse_args(good + ["--gguf-repo", "a/b-GGUF", "--gguf-revision", "b" * 40])
            self.assertEqual((args.threads, args.gguf_repo, args.gguf_revision, args.file_exact), (6, "a/b-GGUF", "b" * 40, False))
            # A file-exact run's writers take the GGUF's weights and label the goldens with the record of them.
            exact = layered.parse_args(good + ["--file-exact"])
            self.assertTrue(exact.file_exact)
            self.assertEqual((lambda w: (w.weights_gguf, w.weights))(layered.writer_args(exact, {"file": "model.gguf"})), (gguf, {"file": "model.gguf"}))
            self.assertEqual((lambda w: (w.weights_gguf, w.weights))(layered.writer_args(exact)), (None, None))
            self.assertTrue(Path(args.output_dir).is_absolute())
            check = layered.parse_args(["equality", "--output", out, "--threads", "2"])
            self.assertEqual((check.threads, check.repo, check.revision, check.layers), (2, layered.EQUALITY_REPO, layered.EQUALITY_REVISION, None))
            cut = ["equality", "--output", out, "--repo", "Qwen/Qwen3.6-35B-A3B", "--revision", "c" * 40, "--layers", "4"]
            self.assertEqual((lambda a: (a.repo, a.revision, a.layers))(layered.parse_args(cut)), ("Qwen/Qwen3.6-35B-A3B", "c" * 40, 4))
            invalid = [["typo"], ["goldens"], ["equality"], good[:-2], good + ["--threads", "0"],
                       good[:4] + ["main"] + good[5:], good[:4] + ["A" * 40] + good[5:],
                       good[:2] + [directory] + good[3:], good[:6] + [gguf + ".missing"] + good[7:],
                       good + ["--gguf-revision", "b" * 40], good + ["--gguf-repo", "a/b", "--gguf-revision", "b" * 39],
                       good[:-1] + [generator.OUT_DIR], good + ["--layers", "4"],
                       cut[:-1] + ["0"], cut[:6] + ["main"] + cut[7:], cut[:4] + [directory] + cut[5:]]
            with contextlib.redirect_stderr(io.StringIO()):
                for argv in invalid:
                    with self.subTest(argv=argv), self.assertRaises(SystemExit) as error:
                        layered.parse_args(argv)
                    self.assertEqual(error.exception.code, 2)

    def test_writers_record_only_the_checkpoint_the_layered_run_names(self):
        # tools/gen_baseline.py's writers take the layered run's own arguments, which hold no pinned qwen35 checkpoint's loader record, so the goldens name only the checkpoint that ran.
        with tempfile.TemporaryDirectory(prefix="llmx_layered_writer_") as directory:
            gguf = os.path.join(directory, "model.gguf")
            Path(gguf).write_bytes(b"GGUF")
            args = layered.parse_args(["goldens", "--repo", "Qwen/Qwen3.5-9B", "--revision", "a" * 40, "--gguf", gguf, "--output-dir", os.path.join(directory, "goldens")])
        torch, transformers = (SimpleNamespace(__version__=generator.QWEN35_ENV[name]) for name in ("torch", "transformers"))
        self.assertEqual(generator.reference_metadata(layered.writer_args(args), torch, transformers),
                         {"reference_repo": "Qwen/Qwen3.5-9B", "reference_revision": "a" * 40, "reference_dtype": "float32", "attention": "eager", "device": "cpu",
                          "threads": 6, "torch_version": generator.QWEN35_ENV["torch"], "transformers_version": generator.QWEN35_ENV["transformers"]})

    def test_runtime_is_the_qwen35_environment_on_its_threads(self):
        # The layered reference runs offline in tools/gen_baseline.py's qwen35 environment, so it refuses what that refuses.
        torch = SimpleNamespace(__version__=generator.QWEN35_ENV["torch"], set_num_threads=MagicMock())
        transformers = SimpleNamespace(__version__=generator.QWEN35_ENV["transformers"])
        modules = {"torch": torch, "transformers": transformers, "tokenizers": SimpleNamespace(__version__=generator.QWEN35_ENV["tokenizers"]),
                   "transformers.models.qwen3_5.modeling_qwen3_5": SimpleNamespace(),
                   "torchvision": SimpleNamespace(__version__=generator.QWEN35_ENV["torchvision"]), "PIL": SimpleNamespace(__version__=generator.QWEN35_ENV["pillow"])}
        with patch.dict(os.environ), patch.dict(sys.modules, modules):
            for package in generator.QWEN35_REPLACEMENTS:
                with self.subTest(package=package), \
                     patch.object(importlib.util, "find_spec", side_effect=lambda name, package=package: object() if name == package else None), \
                     self.assertRaises(SystemExit) as error:
                    layered.runtime(2)
                self.assertIn("the %s package" % package, str(error.exception))
            with patch.object(importlib.util, "find_spec", return_value=None):
                self.assertEqual(layered.runtime(2), (torch, transformers))
                torch.set_num_threads.assert_called_once_with(2)
                self.assertEqual((os.environ["HF_HUB_OFFLINE"], os.environ["TRANSFORMERS_OFFLINE"]), ("1", "1"))
                for module, version in ((torch, "2.6.0+cpu"), (transformers, "5.18.0")):
                    with self.subTest(version=version), patch.object(module, "__version__", version), self.assertRaises(SystemExit):
                        layered.runtime(2)

    def test_qwen3_uses_the_existing_cpu_reference_environment(self):
        torch = SimpleNamespace(set_num_threads=MagicMock())
        transformers = SimpleNamespace()
        with tempfile.TemporaryDirectory(prefix="llmx_layered_qwen3_runtime_") as directory:
            Path(directory, "config.json").write_text(json.dumps({"model_type": "qwen3"}), encoding="utf-8")
            with patch.object(layered.generator, "qwen3moe_environment", return_value=(torch, transformers)) as environment, \
                 patch.dict(os.environ, clear=False):
                os.environ.pop("HF_HUB_OFFLINE", None)
                os.environ.pop("TRANSFORMERS_OFFLINE", None)
                self.assertEqual(layered.runtime(2, directory), (torch, transformers))
                environment.assert_called_once_with()
        torch.set_num_threads.assert_called_once_with(2)

    def test_checkpoint_plan_takes_only_keys_the_model_takes_or_ignores(self):
        # transformers' loading rules as the tool reads them: every renaming, then at most one converter, which also names the pattern it matched.
        class WeightRenaming:
            def __init__(self, source, target):
                self.source, self.target = source, target

        class WeightConverter:
            __init__ = WeightRenaming.__init__

        def rename_source_key(key, renamings, converters, prefix, meta):
            for renaming in renamings:
                key = key.replace(renaming.source, renaming.target)
            for converter in converters:
                if converter.source in key:
                    return key.replace(converter.source, converter.target), converter.source
            return key, None

        core = types.ModuleType("transformers.core_model_loading")
        core.WeightRenaming, core.WeightConverter, core.rename_source_key = WeightRenaming, WeightConverter, rename_source_key
        conversion = types.ModuleType("transformers.conversion_mapping")
        conversion.get_model_conversion_mapping = lambda model: [WeightRenaming("model.language_model.", "model."), WeightConverter("mlp_fused", "mlp")]
        safetensors = types.ModuleType("safetensors")
        safetensors.safe_open = MagicMock()
        names = ["model.embed_tokens.weight", "model.layers.0.mlp.weight", "model.norm.weight", "lm_head.weight"]

        def model(tied):
            return SimpleNamespace(state_dict=lambda: dict.fromkeys(names), base_model_prefix="model",
                                   config=SimpleNamespace(tie_word_embeddings=tied))

        stored = {"model.language_model.embed_tokens.weight": "a.safetensors", "model.language_model.layers.0.mlp.weight": "b.safetensors",
                  "model.language_model.norm.weight": "b.safetensors", "lm_head.weight": "b.safetensors",
                  "mtp.fc.weight": "b.safetensors", "model.visual.blocks.0.weight": "a.safetensors"}
        with tempfile.TemporaryDirectory(prefix="llmx_layered_plan_") as directory, \
             patch.dict(sys.modules, {"transformers": types.ModuleType("transformers"), "transformers.core_model_loading": core,
                                      "transformers.conversion_mapping": conversion, "safetensors": safetensors}):
            def plan(weight_map, tied=False, cut=None):
                with open(os.path.join(directory, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
                    json.dump({"weight_map": weight_map}, f)
                return layered.checkpoint_plan(directory, model(tied), cut)

            found, unexpected = plan(stored)
            self.assertEqual(found, {name: (stored[key], key) for name, key in (
                ("model.embed_tokens.weight", "model.language_model.embed_tokens.weight"),
                ("model.layers.0.mlp.weight", "model.language_model.layers.0.mlp.weight"),
                ("model.norm.weight", "model.language_model.norm.weight"), ("lm_head.weight", "lm_head.weight"))})
            self.assertEqual(unexpected, ["model.visual.blocks.0.weight", "mtp.fc.weight"])
            untied = {key: file for key, file in stored.items() if key != "lm_head.weight"}
            self.assertNotIn("lm_head.weight", plan(untied, tied=True)[0])
            # A model cut to its first layer leaves the later layers' keys unused, and only such a model does.
            deeper = dict(stored, **{"model.language_model.layers.1.mlp.weight": "b.safetensors"})
            self.assertEqual(plan(deeper, cut=1)[1], ["model.language_model.layers.1.mlp.weight", "model.visual.blocks.0.weight", "mtp.fc.weight"])
            self.assertEqual((layered.past_cut("model.layers.3.mlp.weight", 3), layered.past_cut("model.layers.2.mlp.weight", 3),
                              layered.past_cut("mtp.layers.3.mlp.weight", 3), layered.past_cut("model.layers.3.mlp.weight", None)), (True, False, False, False))
            converted = dict(untied, **{"model.language_model.layers.0.mlp_fused.weight": "b.safetensors"})
            del converted["model.language_model.layers.0.mlp.weight"]
            for weight_map, tied, error in ((untied, False, "no checkpoint key gives lm_head.weight"),
                                            (deeper, False, "neither takes nor ignores, such as model.language_model.layers.1.mlp.weight"),
                                            (dict(stored, **{"model.language_model.layers.0.extra": "a.safetensors"}), False, "neither takes nor ignores"),
                                            ({key: file for key, file in stored.items() if "norm" not in key}, False, "no checkpoint key gives model.norm.weight"),
                                            (converted, True, "converts model.language_model.layers.0.mlp_fused.weight on load"),
                                            (dict(stored, **{"model.norm.weight": "a.safetensors"}), False, "both give model.norm.weight")):
                with self.subTest(error=error), self.assertRaises(SystemExit) as refused:
                    plan(weight_map, tied)
                self.assertIn(error, str(refused.exception))

    def test_config_chooses_the_model_and_cuts_its_layers(self):
        def config_class(kind):
            def load(directory, local_files_only):
                self.assertTrue(local_files_only)
                return SimpleNamespace(kind=kind, num_hidden_layers=4, layer_types=["linear_attention"] * 3 + ["full_attention"])
            return SimpleNamespace(from_pretrained=load)
        transformers = SimpleNamespace(Qwen3_5TextConfig=config_class("dense"), Qwen3_5ForCausalLM="dense model",
                                       Qwen3_5MoeTextConfig=config_class("moe"), Qwen3_5MoeForCausalLM="moe model")
        transformers.Qwen3Config = config_class("qwen3")
        transformers.Qwen3ForCausalLM = "qwen3 model"
        with tempfile.TemporaryDirectory(prefix="llmx_layered_config_") as directory:
            def chosen(raw, layers=None):
                with open(os.path.join(directory, "config.json"), "w", encoding="utf-8") as f:
                    json.dump(raw, f)
                causal, config = layered.text_model(transformers, directory, layers)
                return causal, config.kind, config._attn_implementation, config.num_hidden_layers, config.layer_types

            moe = {"model_type": "qwen3_5_moe", "text_config": {"model_type": "qwen3_5_moe_text"}}
            self.assertEqual(chosen(moe), ("moe model", "moe", "eager", 4, ["linear_attention"] * 3 + ["full_attention"]))
            self.assertEqual(chosen(moe, 3), ("moe model", "moe", "eager", 3, ["linear_attention"] * 3))
            self.assertEqual(chosen({"model_type": "qwen3_5_text"})[:2], ("dense model", "dense"))
            self.assertEqual(chosen({"model_type": "qwen3"})[:2], ("qwen3 model", "qwen3"))
            for raw, layers, error in ((moe, 5, "has 4 decoder layers, not 5"), (moe, 0, "has 4 decoder layers, not 0"),
                                       ({"model_type": "qwen3_next"}, None, "holds a qwen3_next model")):
                with self.subTest(error=error), self.assertRaises(SystemExit) as refused:
                    chosen(raw, layers)
                self.assertIn(error, str(refused.exception))

    def test_qwen3_checkpoint_plan_uses_direct_hf_names(self):
        names = ["model.embed_tokens.weight", "model.layers.0.self_attn.q_proj.weight",
                 "model.norm.weight", "lm_head.weight"]
        model = SimpleNamespace(state_dict=lambda: dict.fromkeys(names), base_model_prefix="model",
                                config=SimpleNamespace(model_type="qwen3", tie_word_embeddings=False))
        safetensors = types.ModuleType("safetensors")
        safetensors.safe_open = MagicMock()
        stored = {name: "model.safetensors" for name in names}
        with tempfile.TemporaryDirectory(prefix="llmx_layered_qwen3_plan_") as directory, \
             patch.dict(sys.modules, {"safetensors": safetensors}):
            Path(directory, "model.safetensors.index.json").write_text(json.dumps({"weight_map": stored}), encoding="utf-8")
            plan, unexpected = layered.checkpoint_plan(directory, model)
        self.assertEqual(plan, {name: ("model.safetensors", name) for name in names})
        self.assertEqual(unexpected, [])

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy, which the file-exact reference decodes with")
    def test_file_weights_give_one_layer_of_the_file(self):
        # A file-exact run reads one module's parameters at a time from the GGUF, as HF names them.
        torch = SimpleNamespace(from_numpy=lambda values: values)
        with tempfile.TemporaryDirectory(prefix="llmx_layered_file_") as directory:
            path = os.path.join(directory, "tiny.gguf")
            state = write_routed_layer(path)
            weights = layered.FileWeights(path)
            got = weights.read(torch, sorted(state))
            self.assertEqual({name: (list(value.shape), value.reshape(-1).tolist()) for name, value in got.items()}, state)
            self.assertEqual(weights.types, {"F32": len(state)})
            for names in (sorted(state)[1:], sorted(state) + ["model.layers.0.mlp.extra.weight"]):
                with self.subTest(names=len(names)), self.assertRaisesRegex(SystemExit, "the GGUF gives"):
                    weights.read(torch, names)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy, which the file-exact reference decodes with")
    def test_qwen3_file_weights_use_the_existing_dense_mapping_one_layer_at_a_time(self):
        import q2_k
        import spec_decode
        from block_fixture import write_fixture
        config, fixture_weights, packed = q2_k.fixture(tied=False, moe=False)
        expected = {hf: (shape, list(values)) for _, hf, shape, values in fixture_weights}
        layer_names = sorted(hf for name, hf, _, _ in fixture_weights if name.startswith("blk.0."))
        torch = SimpleNamespace(from_numpy=lambda array: array)
        with tempfile.TemporaryDirectory(prefix="llmx_layered_qwen3_q2k_") as directory:
            path = os.path.join(directory, "tiny-qwen3-q2k.gguf")
            write_fixture(path, config, fixture_weights, packed, moe=False)
            weight_tensors = spec_decode.GGUF.weight_tensors
            def without_alignment_sentinel(model, selected=None, tensor_sources=None):
                return (tensor for tensor in weight_tensors(model, selected, tensor_sources) if tensor.name != "unused.weight")
            with patch.object(spec_decode.GGUF, "weight_tensors", without_alignment_sentinel):
                weights = layered.FileWeights(path)
                got = weights.read(torch, layer_names)
                self.assertEqual(set(got), set(layer_names))
                self.assertGreater(weights.types.get("Q2_K", 0), 0)
                for name, values in got.items():
                    self.assertEqual(list(values.shape), list(reversed(expected[name][0])))
                    self.assertEqual(values.reshape(-1).tolist(), expected[name][1])
                first_types = dict(weights.types)
                weights.read(torch, layer_names)
                self.assertEqual(weights.types, first_types)
                embedding = weights.read(torch, ["model.embed_tokens.weight"])["model.embed_tokens.weight"]
                self.assertEqual(embedding.reshape(-1).tolist(), expected["model.embed_tokens.weight"][1])

    def test_provenance_names_the_f32_tensors_it_had_nothing_to_compare_with(self):
        provenance = layered.Provenance.__new__(layered.Provenance)
        provenance.spec = SimpleNamespace(F32=0)
        provenance.gguf = SimpleNamespace(tensors=[SimpleNamespace(name=name, type=kind) for name, kind in (
            ("blk.0.attn_norm.weight", 0), ("blk.0.attn_qkv.weight", 12), ("blk.64.nextn.enorm.weight", 0))])
        provenance.equal, provenance.differ, provenance.linear_layers, provenance.grouped = 1, [], 0, 0
        provenance.k_heads = provenance.v_heads = 16
        provenance.loop = False
        provenance.compared = {"blk.0.attn_norm.weight"}
        self.assertEqual(provenance.record()["f32_not_compared"], ["blk.64.nextn.enorm.weight"])
        provenance.compared.add("blk.64.nextn.enorm.weight")
        self.assertNotIn("f32_not_compared", provenance.record())

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy, which the GGUF comparison reads tensors with")
    def test_float32_steps_count_across_zero(self):
        import numpy
        below_one = struct.unpack("<f", struct.pack("<I", 0x3F7FFFFF))[0]
        tiny = struct.unpack("<f", struct.pack("<I", 1))[0]
        a = numpy.array([1.0, 1.0, -1.0, 0.0, -0.0, tiny, -2.5], dtype=numpy.float32)
        b = numpy.array([1.0, below_one, -below_one, -0.0, tiny, -tiny, -2.5], dtype=numpy.float32)
        self.assertEqual(layered.float32_steps(a, b).tolist(), [0, 1, 1, 0, 1, 2, 0])

    def test_label_keeps_the_writers_fields_in_order(self):
        extra = {"gguf_repo": None, "gguf_file": "m.gguf", "gguf_sha256": "0" * 64}
        with tempfile.TemporaryDirectory(prefix="llmx_layered_label_") as directory:
            path = os.path.join(directory, "golden.json")
            # The logit and tokenizer writers name the GGUF, and the perplexity writer does not.
            for written, labelled in (({"_comment": "writer", "gguf_repo": None, "gguf_file": "m.gguf", "cases": []},
                                       [("_comment", layered.COMMENT), ("gguf_repo", None), ("gguf_file", "m.gguf"), ("gguf_sha256", "0" * 64), ("cases", [])]),
                                      ({"_comment": "writer", "transformers_version": "5.17.0", "text": "t"},
                                       [("_comment", layered.COMMENT), ("transformers_version", "5.17.0"), ("gguf_repo", None), ("gguf_file", "m.gguf"),
                                        ("gguf_sha256", "0" * 64), ("text", "t")])):
                generator._write(path, written)
                layered.label_golden(path, extra)
                with open(path, encoding="utf-8") as f:
                    self.assertEqual(list(json.load(f).items()), labelled)
            generator._write(path, {"_comment": "writer", "text": "t"})
            with self.assertRaises(SystemExit):
                layered.label_golden(path, extra)

    def test_one_window_rule_gives_every_perplexity_golden(self):
        import baseline_layered
        paths = [Path(generator.OUT_DIR) / "baseline_perplexity.json", Path(generator.OUT_DIR) / "qwen3-8b" / "baseline_perplexity.json"]
        paths += [golden["data"] / "baseline_perplexity.json" for golden in baseline_layered.GOLDENS.values()]
        for path in paths:
            with self.subTest(path=path.parent.name):
                doc = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(doc["text"], generator.ppl_text())
                self.assertEqual([(case["context_size"], case["max_chunks"]) for case in doc["chunk_cases"]], list(generator.PPL_WINDOWS))
                for case in doc["chunk_cases"]:
                    spans = generator.ppl_window_bounds(doc["n_tokens"], case["context_size"], case["max_chunks"])
                    self.assertEqual((len(spans), sum(end - start for start, end in spans), sum(end - start - 1 for start, end in spans)),
                                     (case["chunks"], case["used_tokens"], case["n_scored"]))

    def test_short_windows_run_at_every_small_micro_batch_and_name_the_plan_rows(self):
        import baseline
        self.assertEqual(generator.FILE_EXACT_WINDOWS[:len(generator.PPL_WINDOWS)], generator.PPL_WINDOWS)
        short = [context for context, limit in generator.FILE_EXACT_WINDOWS if context < baseline.SHORT_WINDOW]
        self.assertEqual(short, [24])
        doc = json.loads((Path(generator.OUT_DIR) / "baseline_perplexity.json").read_text(encoding="utf-8"))
        spans = generator.ppl_window_bounds(doc["n_tokens"], 24, 0)
        case = {"context_size": 24, "max_chunks": 0, "chunks": len(spans), "used_tokens": sum(end - start for start, end in spans),
                "n_scored": sum(end - start - 1 for start, end in spans), "mean_nll": 5.0, "perplexity": math.exp(5.0)}
        spec = {"file": "f", "window_nll": 0.02, "continuous_nll": 0.02}
        runs = []

        def run(nll, took, **launched):
            def process(args, **options):
                runs.append(args[args.index("--ubatch") + 1])
                out = "tokens: %d\nused tokens: %d\nscored tokens: %d\nchunks: %d\ncontext size: 24\nmean NLL: %.9f\nperplexity: %.9f\n" % (
                    doc["n_tokens"], case["used_tokens"], case["n_scored"], case["chunks"], nll, math.exp(nll))
                return SimpleNamespace(returncode=0, stdout=out, stderr="matrix-paths: " + json.dumps({"dtype": "f32", "devices": [["f32"]], "kernels": [dict(launched, took=took)]}) + "\n")
            return process

        said = io.StringIO()
        with patch.object(baseline.common, "run_process", run(5.01, {"row_exact:0": 7}, launches={"row_exact:0 matmul_row_chains_q8_2col": 7}, unplanned={"no_row matmul_row_float_x": 2, "no_row rope": 3})), contextlib.redirect_stdout(said):
            self.assertEqual(baseline.check_short_windows(dict(doc, chunk_cases=doc["chunk_cases"] + [case]), "t", "m", spec, 4096), 4)
        self.assertEqual(runs, ["1", "2", "3", "4"])
        self.assertEqual(said.getvalue().count("plan rows row_exact:0 x7, matmul kernels matmul_row_chains_q8_2col matmul_row_float_x  [ok]"), 4)
        with patch.object(baseline.common, "run_process", run(5.03, {})), self.assertRaisesRegex(AssertionError, "ubatch 1"):
            baseline.check_short_windows(dict(doc, chunk_cases=[case]), "t", "m", spec, 4096)
        self.assertEqual(baseline.check_short_windows(doc, "t", "m", spec, 4096), 0)

    def test_committed_equality_records_show_the_layered_forward_equal(self):
        import baseline_layered
        # The dense record runs Qwen3.5-0.8B whole, and the routed one the checkpoint of the Qwen3.6-35B-A3B goldens cut to its first four layers, three linear and one full attention.
        routed = next(json.loads((golden["data"] / "baseline_logits.json").read_text(encoding="utf-8"))
                      for golden in baseline_layered.GOLDENS.values() if golden["name"].startswith("Qwen3.6-35B-A3B"))
        # The chunked record runs the 0.8B's layered attention in chunks of 17 queries, and the FP8 one the safetensors component's tiny FP8 directory against its float32 twin; HF names their dense configs' experts implementation eager.
        fp8 = "tests/safetensors_dir.py QWEN35_FP8, block scales, against its float32 twin"
        records = {"layered_equality.json": (layered.EQUALITY_REPO, layered.EQUALITY_REVISION, None, None, None, None),
                   "layered_equality_qwen3.6-35b-a3b.json": (routed["reference_repo"], routed["reference_revision"],
                                                             "the first 4, of which 1 full attention", routed["layered"]["experts_implementation"], None, None),
                   "layered_equality_chunked.json": (layered.EQUALITY_REPO, layered.EQUALITY_REVISION, None, "eager", "eager in chunks of 17 queries", None),
                   "layered_equality_fp8.json": (fp8, None, None, "eager", None, 52)}
        for name, (repo, revision, layers, experts, chunked, fp8_weights) in records.items():
            with self.subTest(record=name):
                doc = json.loads((Path(generator.OUT_DIR) / name).read_text(encoding="utf-8"))
                self.assertEqual((doc["reference_repo"], doc["reference_revision"], doc.get("decoder_layers"), doc.get("experts_implementation")),
                                 (repo, revision, layers, experts))
                self.assertEqual((doc.get("layered_attention", "eager"), doc.get("fp8_weights")), (chunked or "eager", fp8_weights))
                if chunked:
                    self.assertGreater(doc["layered_chunked_attention_calls"], 0)
                self.assertEqual((doc["transformers_version"], doc["torch_version"], doc["reference_dtype"], doc["attention"]),
                                 (generator.QWEN35_ENV["transformers"], generator.QWEN35_ENV["torch"], "float32", "eager"))
                self.assertTrue(doc["parameters"] > 0 and doc["parameters_equal"] == doc["parameters"] and doc["inv_freq_equal"])
                # Every input the goldens take, each prompt and the text whole and in every window, with the full forward's logits bit for bit.
                tokens = next(case["tokens"] for case in doc["cases"] if case["label"] == "perplexity")
                self.assertEqual([case["label"] for case in doc["cases"]], layered.row_labels(len(generator.LOGIT_PROMPTS), tokens))
                for case in doc["cases"]:
                    with self.subTest(case=case["label"]):
                        self.assertRegex(case["full_sha256"], r"^[0-9a-f]{64}$")
                        self.assertEqual((case["layered_sha256"], case["max_abs_difference"]), (case["full_sha256"], 0.0))

    def test_committed_loop_equality_record_shows_the_layered_forward_equal(self):
        # The sensenova_loop record runs the tiny loop fixture layered, each visit reloading its layer, against HF's whole loop model in the loop reference's pinned environment.
        sys.path.insert(0, str(SCRIPT.parent))
        import sensenova_loop_reference as reference
        doc = json.loads((Path(generator.OUT_DIR) / "layered_equality_sensenova_loop.json").read_text(encoding="utf-8"))
        self.assertTrue(doc["reference_repo"].startswith("tests/fixture_sensenova_loop.py") and doc["reference_revision"] is None)
        self.assertEqual((doc["transformers_version"], doc["torch_version"], doc["reference_dtype"], doc["attention"], doc["layered_attention"]),
                         (reference.TRANSFORMERS_VERSION, reference.TORCH_VERSION, "float32", "eager", "eager"))
        self.assertTrue(doc["parameters"] > 0 and doc["parameters_equal"] == doc["parameters"] and doc["inv_freq_equal"])
        self.assertEqual([(case["label"], case["tokens"]) for case in doc["cases"]], [("sequence", reference.LENGTH), ("prompt", len(reference.PROMPT))])
        for case in doc["cases"]:
            self.assertRegex(case["full_sha256"], r"^[0-9a-f]{64}$")
            self.assertEqual((case["layered_sha256"], case["max_abs_difference"]), (case["full_sha256"], 0.0))

    def test_committed_layered_goldens_are_the_generators(self):
        import baseline_layered
        sys.path.insert(0, str(SCRIPT.parent))
        import sensenova_loop_reference as loop
        # The sensenova_loop goldens ran in the loop reference's pinned environment, on 12 threads.
        envs = {"SenseNova-Loop-9B BF16": (loop.TRANSFORMERS_VERSION, loop.TORCH_VERSION, 12, "eager")}
        for digest, golden in baseline_layered.GOLDENS.items():
            with self.subTest(golden=golden["name"]):
                docs = {name: json.loads((golden["data"] / name).read_text(encoding="utf-8")) for name in golden["fixture_sha256"]}
                self.assertEqual([case["text"] for case in docs["baseline_tokenizer.json"]["cases"]], generator.CASES)
                self.assertEqual([case["text"] for case in docs["baseline_logits.json"]["cases"]], generator.LOGIT_PROMPTS)
                self.assertTrue(all(doc["_comment"] == layered.COMMENT and doc["gguf_sha256"] == digest for doc in docs.values()))
                transformers, torch, threads, experts = envs.get(golden["name"], (generator.QWEN35_ENV["transformers"], generator.QWEN35_ENV["torch"], 6, None))
                for name in ("baseline_logits.json", "baseline_perplexity.json"):
                    doc = docs[name]
                    self.assertEqual((doc["transformers_version"], doc["torch_version"], doc["reference_dtype"], doc["attention"], doc["threads"]),
                                     (transformers, torch, "float32", "eager", threads))
                    self.assertRegex(doc["reference_revision"], r"^[0-9a-f]{40}$")
                    self.assertTrue(doc["layered"]["safetensors_sha256"])
                    # A routed model's goldens name the experts implementation HF's default ran.
                    self.assertEqual(doc["layered"].get("experts_implementation"), "grouped_mm" if golden["name"].startswith("Qwen3.6-35B-A3B") else experts)


class DtypeCalibration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("llmx_calibrate_dtype", SCRIPT.with_name("calibrate_dtype.py"))
        cls.calibration = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.calibration)

    def test_family_extension_preserves_existing_budgets(self):
        torch = SimpleNamespace(__version__="2.5.1+cpu", get_num_threads=lambda: 1)
        transformers = SimpleNamespace(__version__="4.55.2")
        identity = {"fixture": "dense", "split": False, "seed": 12345}
        original = {"dtypes": {"int8": {"logit_budget": 0.01}}, "families": {"prior": {"frozen": True}}}
        def measured(*args, routing):
            routing.update(stable=True, calls=0)
            return 0.25, 0.125
        def changed(*args, routing):
            routing.update(stable=True, calls=0)
            return 0.3, 0.125
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "budget.json"
            path.write_text(json.dumps(original))
            with patch.object(self.calibration, "BUDGET", str(path)), \
                    patch.object(self.calibration, "family_models", return_value=[(object(), identity)]), \
                    patch.object(self.calibration, "errors", side_effect=measured), \
                    contextlib.redirect_stdout(io.StringIO()):
                doc = self.calibration.family_budget("q5-1", torch, transformers)
                self.assertEqual(doc["dtypes"], original["dtypes"])
                self.assertEqual(doc["families"]["prior"], original["families"]["prior"])
                self.assertEqual(json.loads(path.read_text()), original)
                for dtype in self.calibration.DTYPES:
                    budget = doc["families"]["q5-1"]["dtypes"][dtype]
                    self.assertEqual((budget["logit_budget"], budget["nll_budget"]), (0.5, 0.25))
                path.write_text(json.dumps(doc))
                self.assertEqual(self.calibration.family_budget("q5-1", torch, transformers), doc)
                with patch.object(self.calibration, "errors", side_effect=changed):
                    with self.assertRaisesRegex(ValueError, "frozen family"):
                        self.calibration.family_budget("q5-1", torch, transformers)
                self.assertEqual(json.loads(path.read_text()), doc)

    def test_reference_turnover_is_retained_but_cannot_set_budget(self):
        accepted = {"status": "accepted", "logit_error": 0.02, "nll_error": 0.001,
                    "routing": {"stable": True, "calls": 2}}
        refused = {"status": "refused", "logit_error": 0.8, "nll_error": 0.02,
                   "routing": {"stable": False, "first_change": {"call": 1}}}
        result = self.calibration.budgets({"int8": [accepted, refused]})["int8"]
        self.assertEqual((result["logit_budget"], result["nll_budget"]), (0.04, 0.002))
        self.assertEqual(result["runs"], [accepted, refused])
        with self.assertRaisesRegex(ValueError, "no routing-stable"):
            self.calibration.budgets({"int8": [refused]})

    def test_family_requires_routing_witness(self):
        torch = SimpleNamespace(__version__="2.5.1+cpu", get_num_threads=lambda: 1)
        transformers = SimpleNamespace(__version__="4.55.2")
        with patch.object(self.calibration, "family_models", return_value=[(object(), {})]), \
                patch.object(self.calibration, "errors", return_value=(0.01, 0.001)):
            with self.assertRaisesRegex(ValueError, "missing reference routing witness"):
                self.calibration.family_budget("q5-1", torch, transformers)

    def test_routing_observer_uses_selected_sets(self):
        router, norm = MagicMock(), MagicMock()
        model = SimpleNamespace(config=SimpleNamespace(num_experts_per_tok=2),
                                named_modules=lambda: [("layer.mlp.gate", router), ("layer.norm", norm)])
        trace = []
        handles = self.calibration.routing_hooks(model, trace)
        self.assertEqual(handles, [router.register_forward_hook.return_value])
        norm.register_forward_hook.assert_not_called()
        hook = router.register_forward_hook.call_args.args[0]
        output = MagicMock()
        output.topk.return_value.indices.sort.return_value.values.tolist.return_value = [[0, 3]]
        hook(router, (), output)
        output.topk.assert_called_once_with(2, dim=-1)
        output.topk.return_value.indices.sort.assert_called_once_with(dim=-1)
        self.assertEqual(trace, [{"router": "layer.mlp.gate", "experts": [[0, 3]]}])
        model.named_modules = lambda: []
        with self.assertRaisesRegex(ValueError, "no observed router"):
            self.calibration.routing_hooks(model, [])

    def test_rounding_records_actual_router_turnover_and_cleans_hooks(self):
        for rounded in ([0, 1], [0, 3]):
            observed, observer, rounder = [], MagicMock(), MagicMock()
            def observe(model, trace):
                observed.append(trace)
                return [observer]
            def outputs(*args):
                choice = [0, 1] if reference.reference_outputs.call_count == 1 else rounded
                observed[0].append({"router": "layer.mlp.gate", "experts": [choice]})
                return [{"logits": [0.0]}], [{"mean_nll": 0.0}]
            reference = SimpleNamespace(reference_outputs=MagicMock(side_effect=outputs))
            routing = {}
            with patch.dict(sys.modules, {"gen_baseline": reference}), \
                    patch.object(self.calibration, "routing_hooks", side_effect=observe), \
                    patch.object(self.calibration, "rounding", return_value=[rounder]):
                self.assertEqual(self.calibration.errors(object(), object(), "int8", routing=routing), (0.0, 0.0))
            self.assertEqual(routing["stable"], rounded == [0, 1])
            self.assertEqual(routing["calls"], 1)
            if not routing["stable"]:
                self.assertEqual(routing["first_change"]["rounded"]["experts"], [[0, 3]])
            observer.remove.assert_called_once_with()
            rounder.remove.assert_called_once_with()

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch, which the TF32 group-sum emulation runs on")
    def test_mma_linear_group_sums_on_hand_built_vectors(self):
        # Each expected output is worked by hand from the sum model (docs/PRECISION.md), not from another implementation.
        import torch
        u = 2.0 ** -23
        cases = [
            # G bits kept below the largest product, then the final rounding of the cut sum to F32.
            ([1, 1], [1, 3 * 2 ** -25], None, {"0:rz:rne:norm": 1.0, "2:rz:rz:norm": 1.0, "2:rz:rne:norm": 1 + u, "3:floor:rne:norm": 1 + u}),
            # A small negative product truncates to zero, or floors to one unit below.
            ([1, 1], [1, -2 ** -30], None, {"0:rz:rne:norm": 1.0, "0:floor:rne:norm": 1 - u, "0:floor:rz:norm": 1 - u}),
            # The unit follows the largest product's exponent, or the sum of the inputs' exponents one below it.
            ([1.5, 1], [1.5, 3 * 2 ** -23], None, {"0:rz:rne:norm": 2.25 + 2 ** -22, "0:rz:rne:inputs": 2.25 + 2 ** -21}),
            # Groups of 8 are added to the F32 sum one at a time in k order, so two half units each round away; an all-zero group adds nothing.
            ([1] + [0] * 7 + [1] + [0] * 7 + [1] + [0] * 7 + [0] * 8, [1] + [0] * 7 + [2 ** -24] + [0] * 7 + [2 ** -24] + [0] * 7 + [0] * 8, None,
             {"3:rz:rne:norm": 1.0, "3:rz:rne:inputs": 1.0}),
            # Under k4 a group is two sums of 4: a first half cancelling to zero leaves the second half's small product uncut, which one sum of 8 cuts to zero.
            ([1, 1, 0, 0, 1, 0, 0, 0], [1, -1, 0, 0, 2 ** -30, 0, 0, 0], None, {"1:rz:rz:inputs:k4": 2 ** -30, "1:rz:rz:inputs": 0.0}),
            # The first half's sum is a term of the second, cut at the second half's unit, so the same small product in k 0 to 3 is lost.
            ([1, 0, 0, 0, 1, 1, 0, 0], [2 ** -30, 0, 0, 0, 1, -1, 0, 0], None, {"1:rz:rz:inputs:k4": 0.0, "1:rz:rz:inputs": 0.0}),
            # Inputs round to binary16 first (1 + 2^-11 ties to 1), a width short of 8 is padded with zero products, and the bias is added last.
            ([1 + 2 ** -11, 1, 1], [1, 1, 1], [0.5], {"0:rz:rne:norm": 3.5, "3:floor:rz:inputs": 3.5, "1:rz:rz:inputs:k4": 3.5}),
        ]
        for x, w, bias, expected in cases:
            for spec, value in expected.items():
                with self.subTest(x=x, w=w, spec=spec):
                    xs = torch.tensor([[x], [x]], dtype=torch.float32)
                    ws = torch.tensor([w], dtype=torch.float32)
                    b = torch.tensor(bias, dtype=torch.float32) if bias else None
                    out = self.calibration.mma_linear(xs, ws, b, torch, spec)
                    self.assertEqual(tuple(out.shape), (2, 1, 1))
                    self.assertEqual(out.dtype, torch.float32)
                    self.assertEqual(out.flatten().tolist(), [value, value])
        with self.assertRaisesRegex(AssertionError, "unknown final rounding"):
            self.calibration.mma_linear(torch.ones(1, 8), torch.ones(1, 8), None, torch, "0:rz:up:norm")

    def test_split_q5_moe_uses_every_expert(self):
        import q5_1
        ordinary = q5_1.fixture(False, True)[0]
        split = q5_1.fixture(False, True, split=True)[0]
        self.assertEqual(ordinary["expert_used_count"], 2)
        self.assertEqual(split["expert_used_count"], split["expert_count"])
        self.assertEqual(split["expert_count"], 4)

    def test_family_covers_shapes_variants_and_seeds(self):
        import q5_1
        import iq4_xs
        import iq2_s
        import iq3_xxs
        import iq1
        fixture = ({"context_length": 16}, [], [])
        expected = {(name, split, seed) for name in ("dense-untied", "dense-tied", "moe")
                    for split in (False, True) for seed in (12345, 0, 1, 2, 3)}
        import iq2_small
        for family, module, fixture_name in (("q5-1", q5_1, "fixture"), ("iq4-xs", iq4_xs, "fixture"),
                                             ("iq2-s", iq2_s, "fixture"), ("iq3-xxs", iq3_xxs, "fixture"),
                                             ("iq2-xxs", iq2_small, "fixture_xxs"), ("iq2-xs", iq2_small, "fixture_xs"),
                                             ("iq1-s", iq1, "fixture"), ("iq1-m", iq1, "fixture")):
            source = patch.object(module, fixture_name, return_value=fixture)
            with self.subTest(family=family), source as mocked_source, \
                    patch.dict(sys.modules, {"gen_baseline": SimpleNamespace(tiny_block_model=lambda *args: object())}):
                identities = [(identity["fixture"], identity["split"], identity["seed"])
                              for _, identity in self.calibration.family_models(family)]
                self.assertEqual(set(identities), expected)
                self.assertEqual(mocked_source.call_count, len(expected))
                if family in ("iq1-s", "iq1-m"):
                    self.assertEqual({c.args[0] for c in mocked_source.call_args_list}, {19 if family == "iq1-s" else 29})

    def test_iq3_xxs_family_selector(self):
        torch = SimpleNamespace(__version__="2.5.1+cpu", set_num_threads=MagicMock())
        transformers = SimpleNamespace(__version__="4.55.2")
        with tempfile.TemporaryDirectory() as directory, \
                patch.dict(sys.modules, {"torch": torch, "transformers": transformers}), \
                patch.object(self.calibration, "family_budget", return_value={"family": "fixture-only"}) as measure:
            target = Path(directory) / "calibration.json"
            self.calibration.main(["--family", "iq3-xxs", "--output", str(target)])
            measure.assert_called_once_with("iq3-xxs", torch, transformers)
            self.assertEqual(json.loads(target.read_text()), {"family": "fixture-only"})
        torch.set_num_threads.assert_called_once_with(1)

    def test_q5_0_family_covers_frozen_shapes_variants_and_seeds(self):
        self.assertEqual(self.calibration.SEEDS, (0, 1, 2, 3))
        self.assertEqual(self.calibration.MARGIN, 2.0)
        self.assertEqual(self.calibration.DTYPES, ("f16", "bf16", "int8"))
        import q5_0
        identities = []
        fixture = ({"context_length": 16}, [], [])
        with patch.object(q5_0, "fixture", return_value=fixture) as source, \
                patch.dict(sys.modules, {"gen_baseline": SimpleNamespace(tiny_block_model=lambda *args: object())}):
            for _, identity in self.calibration.family_models("q5-0"):
                identities.append((identity["fixture"], identity["split"], identity["seed"]))
        expected = {(name, split, seed) for name in ("dense-untied", "dense-tied", "moe")
                    for split in (False, True) for seed in (12345, 0, 1, 2, 3)}
        self.assertEqual(set(identities), expected)
        self.assertEqual(source.call_count, len(expected))

    def test_q1_q2_family_policies_and_their_canonical_seeds(self):
        import low_bits
        torch = SimpleNamespace(__version__="2.5.1+cpu", get_num_threads=lambda: 1)
        transformers = SimpleNamespace(__version__="4.55.2")
        fixture_stub = ({"context_length": 16}, [], [])
        for family, method, own_seed in (("q1-0", "fixture_q1", 12345),
                                         ("q2-0", "fixture_q2", 12346)):
            expected = {(name, split, seed) for name in ("dense-untied", "dense-tied", "moe")
                        for split in (False, True) for seed in (own_seed, 0, 1, 2, 3)}
            with self.subTest(family=family), \
                    patch.object(low_bits, method, return_value=fixture_stub) as fixture_source, \
                    patch.dict(sys.modules, {"gen_baseline": SimpleNamespace(tiny_block_model=lambda *args: object())}):
                models = list(self.calibration.family_models(family))
            identities = [identity for _, identity in models]
            self.assertEqual(len(identities), 30)
            self.assertEqual({(i["fixture"], i["split"], i["seed"]) for i in identities}, expected)
            self.assertEqual(fixture_source.call_count, 30)

            seen_dtypes = []
            def measured(model, torch, dtype, routing):
                seen_dtypes.append(dtype)
                routing.update(stable=True, calls=0)
                return 0.01, 0.001
            with patch.object(self.calibration, "family_models", return_value=models), \
                    patch.object(self.calibration, "errors", side_effect=measured), \
                    patch("builtins.open", unittest.mock.mock_open(read_data='{"families": {}}')):
                result = self.calibration.family_budget(family, torch, transformers)
            policies = ["f16", "bf16"]
            self.assertEqual(seen_dtypes, policies * 30)
            self.assertEqual(set(result["families"][family]["dtypes"]), set(policies))
            self.assertEqual(result["families"][family]["dtypes"]["bf16"]["logit_budget"], 0.02)

    def test_q1_q2_add_only_missing_f16_without_replacing_frozen_entries(self):
        torch = SimpleNamespace(__version__="2.5.1+cpu", get_num_threads=lambda: 1)
        transformers = SimpleNamespace(__version__="4.55.2")
        identity = {"fixture": "dense-tied", "split": True, "seed": 12346}
        original = {"dtypes": {"f32": {"frozen": True}}, "f32_reference_allowances": [{"frozen": True}],
                    "families": {"prior": {"frozen": True}}}
        def measured(model, torch, dtype, routing):
            routing.update(stable=True, calls=0)
            return (0.01, 0.001) if dtype == "f16" else (0.02, 0.002)
        for family in ("q1-0", "q2-0"):
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "budget.json"
                path.write_text(json.dumps(original))
                with patch.object(self.calibration, "BUDGET", str(path)), \
                        patch.object(self.calibration, "family_models", return_value=[(object(), identity)]), \
                        patch.object(self.calibration, "errors", side_effect=measured), \
                        contextlib.redirect_stdout(io.StringIO()):
                    complete = self.calibration.family_budget(family, torch, transformers)
                    frozen = json.loads(json.dumps(complete))
                    del frozen["families"][family]["dtypes"]["f16"]
                    path.write_text(json.dumps(frozen))
                    self.assertEqual(self.calibration.family_budget(family, torch, transformers), complete)
                    self.assertEqual(json.loads(path.read_text()), frozen)
                    self.assertEqual(complete["dtypes"], original["dtypes"])
                    self.assertEqual(complete["f32_reference_allowances"], original["f32_reference_allowances"])
                    self.assertEqual(complete["families"]["prior"], original["families"]["prior"])
                    for base, dtype in ((frozen, "bf16"), (complete, "f16"), (complete, "bf16")):
                        changed = json.loads(json.dumps(base))
                        changed["families"][family]["dtypes"][dtype]["logit_budget"] += 0.001
                        path.write_text(json.dumps(changed))
                        with self.subTest(dtype=dtype), self.assertRaisesRegex(ValueError, "frozen family"):
                            self.calibration.family_budget(family, torch, transformers)
                        self.assertEqual(json.loads(path.read_text()), changed)
                    frozen["families"][family]["threads"] = 2
                    path.write_text(json.dumps(frozen))
                    with self.assertRaisesRegex(ValueError, "frozen family"):
                        self.calibration.family_budget(family, torch, transformers)

    def test_q1_q2_family_cli_selectors(self):
        torch = SimpleNamespace(__version__="2.5.1+cpu", set_num_threads=MagicMock())
        transformers = SimpleNamespace(__version__="4.55.2")
        for family in ("q1-0", "q2-0"):
            with self.subTest(family=family), tempfile.TemporaryDirectory() as directory, \
                    patch.dict(sys.modules, {"torch": torch, "transformers": transformers}), \
                    patch.object(self.calibration, "family_budget", return_value={"family": family}) as measure:
                target = Path(directory) / "calibration.json"
                self.calibration.main(["--family", family, "--output", str(target)])
                measure.assert_called_once_with(family, torch, transformers)
                self.assertEqual(json.loads(target.read_text()), {"family": family})
        torch.set_num_threads.assert_has_calls([call(1), call(1)])

    def test_invalid_reference_cannot_freeze_a_budget(self):
        for value in (-1.0, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "invalid reference errors"):
                self.calibration.budgets({"int8": [{"logit_error": value, "nll_error": 0.0}]})
        with self.assertRaisesRegex(ValueError, "invalid reference errors"):
            self.calibration.budgets({"f16": []})

    def test_q3_k_reference_scope_and_existing_limits(self):
        import q3_k
        identities = []
        fixture = ({"context_length": 16}, [], [])
        with patch.object(q3_k, "fixture", return_value=fixture) as source, \
                patch.dict(sys.modules, {"gen_baseline": SimpleNamespace(tiny_block_model=lambda *args: object())}):
            for _, identity in self.calibration.family_models("q3-k"):
                identities.append((identity["fixture"], identity["split"], identity["seed"]))
        expected = {(name, split, seed) for name in ("dense-untied", "dense-tied", "moe")
                    for split in (False, True) for seed in (12345, 0, 1, 2, 3)}
        self.assertEqual(set(identities), expected)
        self.assertEqual(source.call_count, len(expected))
        original = {"dtypes": {"bf16": {"nll_budget": 0.007}}, "families": {"prior": {"frozen": True}}}
        torch = SimpleNamespace(__version__="2.5.1+cpu", get_num_threads=lambda: 1, set_num_threads=lambda n: None)
        transformers = SimpleNamespace(__version__="4.55.2")
        def measured(model, torch, dtype, routing):
            self.assertEqual(dtype, "bf16")
            routing.update(stable=True, calls=0)
            return 0.25, 0.125
        with tempfile.TemporaryDirectory() as directory:
            frozen, output = Path(directory) / "frozen.json", Path(directory) / "proposal.json"
            frozen.write_text(json.dumps(original))
            with patch.object(self.calibration, "BUDGET", str(frozen)), \
                    patch.object(self.calibration, "family_models", return_value=[(object(), {"fixture": "dense-untied", "split": False, "seed": 12345})]), \
                    patch.object(self.calibration, "errors", side_effect=measured) as errors, \
                    patch.dict(sys.modules, {"torch": torch, "transformers": transformers}), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.calibration.main(["--family", "q3-k", "--output", str(output)])
            result = json.loads(output.read_text())
            self.assertEqual(errors.call_count, 1)
            self.assertEqual(json.loads(frozen.read_text()), original)
            self.assertEqual(result["dtypes"], original["dtypes"])
            self.assertEqual(result["families"]["prior"], original["families"]["prior"])
            self.assertEqual(set(result["families"]["q3-k"]["dtypes"]), {"bf16"})
            self.assertEqual(result["families"]["q3-k"]["dtypes"]["bf16"]["nll_budget"], 0.25)

    def test_rounds_matrix_inputs_but_not_router_or_norm(self):
        class Linear:
            def __init__(self):
                self.register_forward_pre_hook = MagicMock()
        query, gate, router, expert, head = [Linear() for _ in range(5)]
        norm = SimpleNamespace(register_forward_pre_hook=MagicMock())
        model = SimpleNamespace(named_modules=lambda: [("layer.self_attn.q_proj", query), ("layer.mlp.gate_proj", gate),
            ("layer.mlp.gate", router), ("layer.mlp.experts.0.up_proj", expert), ("lm_head", head), ("layer.norm", norm)])
        torch = SimpleNamespace(nn=SimpleNamespace(Linear=Linear), float16="f16", bfloat16="bf16", float32="f32")
        for dtype in ("f16", "bf16"):
            handles = self.calibration.rounding(model, torch, dtype)
            self.assertEqual(len(handles), 4)
            for module in (query, gate, expert, head):
                hook = module.register_forward_pre_hook.call_args.args[0]
                value, extra = MagicMock(), object()
                result = hook(module, (value, extra))
                value.to.assert_called_once_with(dtype)
                value.to.return_value.to.assert_called_once_with("f32")
                self.assertIs(result[0], value.to.return_value.to.return_value)
                self.assertIs(result[1], extra)
        # The int8 class hooks the same modules through round_int8, the twin's rule at 127 levels.
        with patch.object(self.calibration, "round_int8", side_effect=lambda x, t: ("rounded", x)):
            handles = self.calibration.rounding(model, torch, "int8")
            self.assertEqual(len(handles), 4)
            for module in (query, gate, expert, head):
                hook = module.register_forward_pre_hook.call_args.args[0]
                value, extra = object(), object()
                self.assertEqual(hook(module, (value, extra)), (("rounded", value), extra))
        router.register_forward_pre_hook.assert_not_called()
        norm.register_forward_pre_hook.assert_not_called()

    def test_failed_reference_removes_rounding_hooks(self):
        handles = [MagicMock(), MagicMock()]
        reference = SimpleNamespace(reference_outputs=MagicMock(side_effect=[([], []), RuntimeError("reference failed")]))
        with patch.dict(sys.modules, {"gen_baseline": reference}), patch.object(self.calibration, "rounding", return_value=handles):
            with self.assertRaisesRegex(RuntimeError, "reference failed"):
                self.calibration.errors(object(), object(), "f16")
        for handle in handles:
            handle.remove.assert_called_once_with()

    def test_pinned_environment_and_frozen_output(self):
        torch = SimpleNamespace(__version__="2.5.1+cpu", set_num_threads=MagicMock(), get_num_threads=lambda: 1)
        transformers = SimpleNamespace(__version__="4.55.2")
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, {"torch": torch, "transformers": transformers}):
            path = Path(directory) / "budget.json"
            with patch.object(self.calibration, "models", return_value=[("test", 7, object(), [])]), patch.object(self.calibration, "int8_models", return_value=[("dense-untied", 7, object(), "0" * 64)]), patch.object(self.calibration, "errors", return_value=(0.25, 0.125)), contextlib.redirect_stdout(io.StringIO()):
                self.calibration.main(["--output", str(path)])
                torch.set_num_threads.assert_called_once_with(1)
                doc = json.loads(path.read_text())
                self.assertEqual(doc["threads"], 1)
                for dtype in ("f16", "bf16", "int8"):
                    self.assertEqual((doc["dtypes"][dtype]["logit_budget"], doc["dtypes"][dtype]["nll_budget"]), (0.5, 0.25))
                self.assertEqual(doc["dtypes"]["int8"]["runs"][0]["fixture"], "int8-dense-untied")
                original = path.read_bytes()
                with self.assertRaises(FileExistsError):
                    self.calibration.main(["--output", str(path)])
                self.assertEqual(path.read_bytes(), original)
            for module in (torch, transformers):
                with patch.object(module, "__version__", "wrong"), patch.object(self.calibration, "models") as models:
                    with self.assertRaisesRegex(SystemExit, "requires torch"):
                        self.calibration.main(["--output", str(path)])
                    models.assert_not_called()
                self.assertEqual(path.read_bytes(), original)


def run(require=False):
    import common
    import reference_deepseek4
    import reference_qwen4exp
    import reference_qwen4exp_file
    import reference_minimax_file
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(reference_qwen4exp))
    reference_deepseek4.REQUIRE["numpy"] = require
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(reference_deepseek4))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(reference_qwen4exp_file.ShardStorage))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(reference_minimax_file.Rows))
    return common.run_unittests("reference-generator", suite)


if __name__ == "__main__":
    sys.exit(0 if run() else 1)
