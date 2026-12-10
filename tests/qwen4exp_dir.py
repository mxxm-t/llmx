"""A tiny Qwen4 FP8 Hugging Face directory in the released checkpoint's layout, held to the F32 GGUF twin tests/qwen4exp.py writes from the same weights."""

import json
import os
import random
import struct

import common
import qwen4exp
import safetensors_dir
import spec_decode as sd

VOCAB = 257
EOS = VOCAB - 1
# The text model: 128 wide with 128-row experts, so each FP8 expert matrix is one 128 x 128 scale block, and a PLE table in 12 shards, so shard_10 sorts before shard_2 by text.
TEXT = {
    "model_type": "qwen4_moe_text",
    "hidden_size": 128,
    "vocab_size": VOCAB,
    "num_hidden_layers": 2,
    "layer_types": ["linear_attention", "indexed_attention"],
    "hc_count": 2,
    "hc_lowrank": 1,
    "output_gate_type": "sigmoid",
    "tie_word_embeddings": False,
    "max_position_embeddings": 64,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 32,
    "rms_norm_eps": 1e-6,
    "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25, "mrope_section": [2, 1, 1],
                        "mrope_interleaved": True},
    "num_experts": 12,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 128,
    "shared_expert_intermediate_size": 128,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_key_head_dim": 16,
    "linear_value_head_dim": 16,
    "linear_conv_kernel_dim": 4,
    "indexer_n_heads": 1,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 16,
    "indexer_budget": 4,
    "indexer_compress_ratio": 2,
    "ple_layer_ids": [1],
    "ngram_size": 3,
    "heads_per_ngram": 1,
    "ple_embed_dim": 256,
    "ple_conv_kernel_size": 4,
    "ngram_vocab_size_base": 60,
    "make_ngram_vocab_size_divisible_by": 48,
    "split_ngram_parts": 12,
    "eos_token_id": EOS,
    "bos_token_id": EOS,
    "pad_token_id": 0,
}
# Every other key of the released text_config, which the twin's text-only config leaves out: the MTP layer, the dtypes, the keys HF reads only to train or to make layer_types, and the release's name full_attention for an indexed layer.
RELEASE_KEYS = {"mtp": {"hybrid": True, "num_hidden_layers": 1, "layer_types": ["full_attention"], "mtp_use_hidden_state_from_layer": None, "rope_theta": 10000.0},
                "mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": False, "mamba_ssm_dtype": "float32", "dtype": "bfloat16",
                "attention_bias": False, "attention_dropout": 0.0, "hidden_act": "silu", "initializer_range": 0.02, "use_cache": True,
                "output_router_logits": False, "router_aux_loss_coef": 0.001, "full_attention_interval": 2, "partial_rotary_factor": 0.25,
                "layer_types": ["linear_attention", "full_attention"]}
# HF's default seed for the PLE multipliers (configuration_qwen4_moe.py), absent from the released text_config.
PLE_SEED = 1234
SEQUENCE = [72, 101, 108, 108, 111, 44, 32, 72, 101, 108, 108, 111, 33, 10]
M64 = (1 << 64) - 1
GAMMA = 0x9E3779B97F4A7C15


def splitmix64(v):
    v = (v + GAMMA) & M64
    v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & M64
    v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & M64
    return v ^ (v >> 31)


def ple_constants(config, ple_index=0, seed=PLE_SEED):
    """HF's PLE multipliers, head offsets, head sizes and padded table rows for the PLE layer at `ple_index` of ple_layer_ids, written from modeling_qwen4_moe.py's description."""
    half = max(1, (2 ** 63 - 1) // max(config["vocab_size"], 1) // 2)
    base = seed + 10007 * ple_index
    multipliers = [2 * (splitmix64((base + GAMMA * (i + 1)) & M64) % half) + 1 for i in range(config["ngram_size"])]
    heads = (config["ngram_size"] - 1) * config["heads_per_ngram"]
    primes, candidate = [], config["ngram_vocab_size_base"]
    while len(primes) < (ple_index + 1) * heads:
        if candidate > 1 and all(candidate % d for d in range(2, int(candidate ** 0.5) + 1)):
            primes.append(candidate)
        candidate += 1
    sizes = primes[ple_index * heads:]
    offsets = [sum(sizes[:h]) for h in range(heads)]
    divisor = config["make_ngram_vocab_size_divisible_by"]
    return multipliers, offsets, sizes, (sum(sizes) + divisor - 1) // divisor * divisor


def bf16_bytes(values):
    return b"".join(struct.pack("<f", v)[2:] for v in values)


def fixture(seed=41):
    """The directory's safetensors entries, (HF name, dtype, HF shape, bytes) each, and the twin's text-only state of the same values, (shape, values) by name.
    Every BF16 value has at most 8 significant bits and every FP8 weight is an E4M3 code times its scale, so the twin's F32 holds each exactly."""
    rng = random.Random(seed)
    small = [c for c in range(256) if c & 0x7F != 0x7F and abs(sd.e4m3(c)) <= 8]
    multipliers, offsets, sizes, rows = ple_constants(TEXT)
    hidden, ff, experts = TEXT["hidden_size"], TEXT["moe_intermediate_size"], TEXT["num_experts"]
    entries, state, keep = [], {}, ["lm_head", "model.visual", "mtp.fc_embedding", "mtp.fc_hidden"]

    def hf(name):
        return "model.language_model." + name[len("model."):] if name.startswith("model.") else name

    def fp8(name, shape, scale):
        codes = [rng.choice(small) for _ in range(shape[0] * shape[1])]
        entries.append((name, "F8_E4M3", list(shape), bytes(codes)))
        return [sd.e4m3(c) * scale for c in codes]

    for name, shape in qwen4exp._expected_state(TEXT).items():
        if name.endswith(("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes")):
            values = {"layer_multipliers": multipliers, "ngram_heads_offsets": offsets, "ngram_heads_vocab_sizes": sizes}[name.rsplit(".", 1)[1]]
            entries.append((hf(name), "I64", [len(values)], struct.pack("<%dq" % len(values), *values)))
            state[name] = ((len(values),), list(values))
        elif name.endswith("ngram_embedding.weight"):
            # One BF16 scale for the whole table, the shards' rows concatenated in numeric order.
            scale = rng.randint(1, 255) * 2.0 ** -13
            module = hf(name)[:-len(".weight")]
            entries.append((module + ".weight_scale", "BF16", [1], bf16_bytes([scale])))
            per = rows // TEXT["split_ngram_parts"]
            values = []
            for part in range(TEXT["split_ngram_parts"]):
                values += fp8("%s.shard_%d.weight" % (module, part), (per, shape[1]), scale)
            state[name] = ((rows, shape[1]), values)
        elif name.endswith(("experts.gate_up_proj", "experts.down_proj")):
            mlp = hf(name)[:-len("gate_up_proj" if name.endswith("gate_up_proj") else "down_proj")]
            values = []
            for e in range(experts):
                for proj, out, inp in ((("gate_proj", ff, hidden), ("up_proj", ff, hidden)) if name.endswith("gate_up_proj") else (("down_proj", hidden, ff),)):
                    scale = rng.choice((-1, 1)) * rng.randint(1, 255) * 2.0 ** -rng.randint(14, 17)
                    prefix = "%s%d.%s." % (mlp, e, proj)
                    values += fp8(prefix + "weight", (out, inp), scale)
                    entries.append((prefix + "weight_scale_inv", "F32", [(out + 127) // 128, (inp + 127) // 128], struct.pack("<f", scale)))
            state[name] = (shape, values)
        else:
            count = 1
            for n in shape:
                count *= n
            leaf = name.rsplit(".", 2)[-2] if name.endswith(".weight") else name.rsplit(".", 1)[1]
            if leaf.endswith(("norm", "layernorm")):
                values = [rng.randint(56, 72) / 64 for _ in range(count)]
            elif leaf in ("A_log", "dt_bias"):
                values = [rng.randint(-8, 8) / 16 for _ in range(count)]
            else:
                values = [rng.randint(-127, 127) * 2.0 ** (-7 if leaf == "embed_tokens" else -10) for _ in range(count)]
            entries.append((hf(name), "BF16", list(shape), bf16_bytes(values)))
            state[name] = (shape, values)
            if len(shape) == 2 and name != "model.embed_tokens.weight":
                keep.append(hf(name)[:-len(".weight")])
    # What the reader drops: the vision tower and the MTP layer, an FP8 expert with its grid among it.
    entries.append(("model.visual.patch_embed.proj.weight", "BF16", [4, 3, 2, 2, 2], bf16_bytes([0.0] * 96)))
    entries.append(("model.visual.blocks.0.norm1.weight", "BF16", [8], bf16_bytes([1.0] * 8)))
    entries.append(("mtp.pre_fc_norm_hidden.weight", "BF16", [hidden], bf16_bytes([1.0] * hidden)))
    entries.append(("mtp.fc_hidden.weight", "BF16", [hidden, hidden], bf16_bytes([0.0] * hidden * hidden)))
    fp8("mtp.layers.0.mlp.experts.0.gate_proj.weight", (ff, hidden), 2.0 ** -14)
    entries.append(("mtp.layers.0.mlp.experts.0.gate_proj.weight_scale_inv", "F32", [1, 1], struct.pack("<f", 2.0 ** -14)))
    return entries, state, keep


def write_directory(path):
    """The FP8 directory: config.json as the release writes it, its entries shuffled over three safetensors files under an index, and a byte-level tokenizer laid out as the release lays its tokenizer out."""
    entries, state, keep = fixture()
    os.makedirs(path)
    quantization = {"quant_method": "fp8", "weight_per_tensor": False, "act_per_tensor": False, "activation_scheme": "dynamic",
                    "weight_block_size": [128, 128], "modules_to_not_convert": keep, "modules_to_convert": ["ple.ple_embedding.ngram_embedding"]}
    top = {"architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe", "text_config": dict(TEXT, **RELEASE_KEYS),
           "vision_config": {"depth": 1}, "image_token_id": VOCAB, "video_token_id": VOCAB + 1, "vision_start_token_id": VOCAB + 2,
           "vision_end_token_id": VOCAB + 3, "language_model_only": False, "tie_word_embeddings": False, "transformers_version": "5.26.0.dev0",
           "quantization_config": quantization}
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(top, f)
    random.Random(7).shuffle(entries)
    weight_map = {}
    for index in range(3):
        name = "model-%05d-of-00003.safetensors" % (index + 1)
        # Wider types first, so each tensor starts at a multiple of its element size.
        part = sorted(entries[index * len(entries) // 3:(index + 1) * len(entries) // 3], key=lambda e: -{"I64": 8, "F32": 4, "BF16": 2}.get(e[1], 1))
        # write_entries takes GGUF shapes, the fastest dimension first.
        safetensors_dir.write_entries(os.path.join(path, name), [(n, t, list(reversed(s)), b) for n, t, s, b in part])
        weight_map.update((n, name) for n, _, _, _ in part)
    with open(os.path.join(path, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": sum(len(e[3]) for e in entries)}, "weight_map": weight_map}, f)
    write_release_tokenizer(path)
    return path, state


# The chat template's first line, which info must show the directory's template begins with.
TEMPLATE_MARK = "{#- tokenizer-compat template -#}"


def write_release_tokenizer(path):
    """The tokenizer as the release ships it: tiktoken.model and a tokenizer_config.json for its own class at the top, and the Hugging Face BPE form in tokenizer-compat/.
    The BPE form has no normalizer and sets ignore_merges, as the release's does, and its tokenizer_config.json carries model_input_names."""
    with open(os.path.join(path, "tiktoken.model"), "w") as f:
        f.write("IQ== 0\n")
    with open(os.path.join(path, "tokenizer_config.json"), "w") as f:
        json.dump({"tokenizer_class": "Qwen4Tokenizer", "auto_map": {"AutoTokenizer": ["tokenization_qwen4.Qwen4Tokenizer", None]},
                   "eos_token": "<|endoftext|>"}, f)
    compat = os.path.join(path, "tokenizer-compat")
    os.makedirs(compat)
    safetensors_dir.write_tokenizer(compat, safetensors_dir.QWEN35_PATTERN)
    with open(os.path.join(compat, "tokenizer.json")) as f:
        tokenizer = json.load(f)
    tokenizer["normalizer"] = None
    tokenizer["model"]["ignore_merges"] = True
    with open(os.path.join(compat, "tokenizer.json"), "w") as f:
        json.dump(tokenizer, f)
    with open(os.path.join(compat, "tokenizer_config.json"), "w") as f:
        json.dump({"eos_token": "<|endoftext|>", "model_input_names": ["input_ids", "attention_mask"], "tokenizer_class": "TokenizersBackend"}, f)
    with open(os.path.join(compat, "chat_template.jinja"), "w") as f:
        f.write(TEMPLATE_MARK + "\n{%- for m in messages %}{{ m.content }}{%- endfor %}")


def check_tokenizer(model):
    """The directory's tokenizer is tokenizer-compat's: pre qwen4 with its template, no NFC, so a decomposed e and accent stay three bytes, and a refusal naming both places without it."""
    rc, out = safetensors_dir.cli(["info", model])
    assert rc == 0, "info on the Qwen4 FP8 directory: " + out[-2000:]
    lines = out.splitlines()
    assert any("tokenizer.ggml.pre = " in line and "qwen4" in line for line in lines), "the Qwen4 FP8 directory's pretokenizer is not qwen4"
    assert any("tokenizer.chat_template = " in line and TEMPLATE_MARK in line for line in lines), "the Qwen4 FP8 directory's template is not tokenizer-compat's"
    rc, out = safetensors_dir.cli(["tokenize", model, "e\u0301"])
    assert rc == 0 and len(common.parse_ids(out)) == 3, "a decomposed accent in the Qwen4 FP8 directory is not three byte tokens: %r" % out[-2000:]
    compat, aside = os.path.join(model, "tokenizer-compat"), os.path.join(model, "compat-aside")
    os.rename(compat, aside)
    try:
        rc, out = safetensors_dir.cli(["tokenize", model, "hello"])
    finally:
        os.rename(aside, compat)
    assert rc != 0 and "tokenizer-compat" in out, "a Qwen4 directory without tokenizer.json was not refused naming tokenizer-compat: %r" % out[-2000:]


def check(directory):
    """The FP8 directory's logits at every position of SEQUENCE, fed by id, against its F32 twin's within the F32 bound, its experts and PLE table read as F8_E4M3.
    Returns the worst logit error, or None when the configured device has no F8_E4M3 kernel."""
    model, state = write_directory(os.path.join(directory, "qwen4-fp8"))
    twin = qwen4exp.write_qwen4exp(os.path.join(directory, "qwen4-fp8-twin.gguf"), TEXT, state)
    empty = os.path.join(directory, "qwen4-empty.txt")
    ids = os.path.join(directory, "qwen4-ids.txt")
    with open(empty, "w") as f:
        f.write("")
    with open(ids, "w") as f:
        f.write(" ".join(str(token) for token in SEQUENCE))
    rc, out = safetensors_dir.cli(["info", model])
    assert rc == 0, "info on the Qwen4 FP8 directory: " + out[-2000:]
    for tensor in ["blk.%d.ffn_%s_exps.weight" % (layer, part) for layer in range(2) for part in ("gate", "up", "down")] + ["per_layer_token_embd.weight"]:
        assert any(tensor in line and "F8_E4M3" in line for line in out.splitlines()), "info on the Qwen4 FP8 directory does not list %s as F8_E4M3" % tensor
    check_tokenizer(model)
    args = ["logits", "{}", "--file", empty, "--then-ids", ids, "--last", str(len(SEQUENCE)), "--top", str(VOCAB), "--dtype", "f32"]
    reference = common.run_process([a.replace("{}", str(twin)) for a in args], cache="f32")
    assert reference.returncode == 0, "logits on the Qwen4 FP8 twin: %s" % reference.stderr[-2000:]
    worst = 0.0
    # The table's 144 rows span 2 scale grid rows, so a pass that stages fewer rows than the table must carry their grid rows with them.
    for storage in ([], ["--lookup-storage", "file"], ["--lookup-storage", "host"]):
        got = common.run_process([a.replace("{}", model) for a in args] + storage, cache="f32")
        if common.device_lacks_kernel(got.returncode, got.stderr.decode(errors="replace")):
            return None
        assert got.returncode == 0, "logits on the Qwen4 FP8 directory %s: %s" % (storage, got.stderr[-2000:])
        worst = max(worst, compare(got.stdout.decode(), reference.stdout.decode(), storage))
    return worst


def compare(got, reference, storage):
    """The worst logit error of one run's rows against the twin's, held to the F32 bound."""
    def rows(out):
        # Each row after the `tokens:` line is its position, then id and logit pairs.
        result = []
        for line in out.splitlines()[1:]:
            fields = line.split()
            result.append({int(i): float(v) for i, v in zip(fields[1::2], fields[2::2])})
        return result
    a, b = rows(got), rows(reference)
    assert len(a) == len(b) == len(SEQUENCE) and all(len(x) == len(y) == VOCAB for x, y in zip(a, b)), "the Qwen4 FP8 directory's logit rows %s differ from its twin's" % storage
    worst = max(abs(x[k] - y[k]) for x, y in zip(a, b) for k in y)
    assert worst < common.F32_HF_LOGIT_BOUND, "the Qwen4 FP8 directory %s against its F32 twin: %.8f, bound %.8f" % (storage, worst, common.F32_HF_LOGIT_BOUND)
    return worst
