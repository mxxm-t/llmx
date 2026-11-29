"""The layered HF reference: HF's own Qwen3, Qwen3-MoE, Qwen3.5, Qwen3.5-MoE and SenseNova-Loop modules, one decoder layer's weights in memory at a time.

    python tools/gen_layered_reference.py goldens --repo Qwen/Qwen3.5-9B --revision SHA --gguf FILE.gguf --output-dir DIR [--gguf-repo REPO --gguf-revision SHA] [--file-exact]
    python tools/gen_layered_reference.py equality --output FILE [--repo REPO --revision SHA --layers N | --fp8-fixture | --loop-fixture --modeling FILE] [--attention-chunk N]
    python tools/gen_layered_reference.py depth --repo REPO --revision SHA --inputs DIR --output-dir DIR [--attention-chunk 512]
    python tools/gen_layered_reference.py taps --repo REPO --revision SHA --gguf FILE.gguf --inputs DIR --layers 2,17,32,47,62 --output-dir DIR

From the 9B up, a qwen35 model's float32 forward does not fit host memory whole.
This runs the calls of transformers' Qwen3_5TextModel.forward in its order: the embedding, the model's own rotary embedding and masks, each decoder layer, the final norm and the head.
Each module's weights are read from the checkpoint's safetensors just before it runs, widened from bf16 to float32 as from_pretrained does, and released once it has run every input, so a run holds one layer, the embedding or the head at a time.
Every input runs alone, a batch of one, as the full forward runs it, so every logit is the full forward's bit for bit.
The checkpoint's config.json chooses the model: Qwen3ForCausalLM, Qwen3MoeForCausalLM, Qwen3_5ForCausalLM or Qwen3_5MoeForCausalLM. Qwen3 and Qwen3-MoE file-exact runs use the existing tiny-MoE environment: torch 2.5.1+cpu, transformers 4.55.2 and numpy 2.2.6.
For Qwen3 and Qwen3-MoE file-exact runs, temporary hooks run HF's original causal forward while loading and releasing the GGUF's decoded modules around their calls.

goldens writes baseline_tokenizer.json, baseline_logits.json and baseline_perplexity.json into --output-dir with the writers of tools/gen_baseline.py, from the checkpoint's own weights, as the Qwen3-8B goldens are made.
The GGUF labels them: they record its SHA-256, and its F32 tensors are compared with the checkpoint's under the converter's conventions (docs/QWEN35.md), which shows the file was converted from these weights and which V-head order it stores.
With --file-exact the modules take the GGUF's own weights instead, each layer's decoded by tests/spec_decode.py just before it runs with the converter's changes undone, and it writes the logit and perplexity goldens tools/gen_baseline.py file-exact writes, labelled with the file, for a model too large to hold whole.
equality runs a checkpoint both ways, HF's full forward and the layered one, on every input the goldens take, and records the SHA-256 of each one's logits: by default Qwen/Qwen3.5-0.8B at the qwen35 tokenizer golden's commit, whole.
--layers N cuts both to the checkpoint's first N decoder layers, so a model whose full float32 forward does not fit memory is compared on the layers it has.
It exits nonzero unless every pair and every parameter is equal, and tests/reference_generator.py holds the committed records to that.
--fp8-fixture compares the safetensors component's tiny Qwen 3.6 FP8 directory, layered, with its float32 twin of the decoded values, whole, which equal it bit for bit since each E4M3 code times its BF16 scale is exact in float32.
A sensenova_loop checkpoint (config.json's model_type) runs HF's Qwen3_5ForCausalLM with the loop and routers its own modeling_sensenova_loop.py installs, in tools/sensenova_loop_reference.py's pinned environment, whole, each visit reloading its layer; its GGUF stores each physical layer under its first visit's block.
--loop-fixture compares the tiny fixture of tests/fixture_sensenova_loop.py, layered, with HF's full forward, and --modeling names the checkpoint's modeling file.
--attention-chunk N runs the layered forward's attention in chunks of N queries and the full forward's whole, so equality holds the chunked attention to eager's.
depth runs long sequences, such as the raw and chat-template 16k ones, on the checkpoint's weights with attention in chunks of 512 queries, since a 16k row's whole score matrix does not fit memory, and writes the logits at each continuation's positions.

Both run offline from the HF cache, which must already hold the checkpoint at the commit given.
They need the qwen35 reference venv that docs/ASSETS.md lists, and tools/gen_baseline.py's check of it refuses other versions and an installed kernels, fla or causal_conv1d package, which HF would run in place of its torch code for the linear-attention layers.

Temporary hooks load and release Qwen3 and Qwen3-MoE modules during HF's own full forward, retaining its masks and RoPE.
Each distinct token sequence rereads the layers; it does not hold the whole model or create a widened model file.
Only config/tokenizer files are needed from the pinned checkpoint for --file-exact.
It does not define a new acceptance bound.
"""

import argparse
from contextlib import contextmanager
import importlib.util
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_baseline as generator
from qwen35 import tiled_order

# The equality check's default model is the one whose tokenizer the qwen35 tokenizer golden pins.
EQUALITY_REPO = generator.QWEN35_REPO
EQUALITY_REVISION = generator.QWEN35_REVISION
# The text model type of a checkpoint's config.json, and the transformers config and model classes that run it.
MODELS = {"qwen3": ("Qwen3Config", "Qwen3ForCausalLM"),
          "qwen3_5_text": ("Qwen3_5TextConfig", "Qwen3_5ForCausalLM"),
          "qwen3_5_moe_text": ("Qwen3_5MoeTextConfig", "Qwen3_5MoeForCausalLM"),
          "qwen3_moe": ("Qwen3MoeConfig", "Qwen3MoeForCausalLM")}
# A decoder layer's key, as a checkpoint stores it or as the model names it, with the layer's index.
LAYER_KEY = re.compile(r"model\.(?:language_model\.)?layers\.(\d+)\.")
# The sensenova_loop checkpoint's loop gate, which its modeling file never builds and HF drops at load.
LOOP_UNUSED = re.compile(r"model\.language_model\.loop_gate\.")
COMMENT = ("Generated by tools/gen_layered_reference.py goldens from the full-precision reference: HF's own decoder layers run one at a time, "
           "on the checkpoint's weights widened to float32, equal to its full forward. Do not hand-edit.")
FILE_EXACT_COMMENT = ("Generated by tools/gen_layered_reference.py goldens --file-exact: HF's own decoder layers run one at a time, "
                      "on the GGUF file's own weights as tests/spec_decode.py decodes them. Do not hand-edit.")


def reference_rows(tok):
    """Every token row the golden writers of tools/gen_baseline.py run, labelled, as [1, N] tensors: each logit prompt, the perplexity text whole, then each window of its cases."""
    rows = [("logits %d" % i, tok(text, add_special_tokens=False, return_tensors="pt").input_ids)
            for i, text in enumerate(generator.LOGIT_PROMPTS)]
    ids = tok(generator.ppl_text(), add_special_tokens=False, return_tensors="pt").input_ids
    rows.append(("perplexity", ids))
    for context, limit in generator.PPL_WINDOWS:
        rows += [("perplexity %d/%d [%d, %d)" % (context, limit, start, end), ids[:, start:end])
                 for start, end in generator.ppl_window_bounds(ids.shape[1], context, limit)]
    return rows


def row_labels(prompts, text_tokens):
    """The labels reference_rows gives for `prompts` logit prompts and a perplexity text of `text_tokens` tokens."""
    labels = ["logits %d" % i for i in range(prompts)] + ["perplexity"]
    for context, limit in generator.PPL_WINDOWS:
        labels += ["perplexity %d/%d [%d, %d)" % (context, limit, start, end)
                   for start, end in generator.ppl_window_bounds(text_tokens, context, limit)]
    return labels


def loop_config(directory):
    """The config.json of a sensenova_loop checkpoint in `directory` as a dict, or None for another model."""
    with open(os.path.join(directory, "config.json"), encoding="utf-8") as f:
        raw = json.load(f)
    return raw if raw.get("model_type") == "sensenova_loop" else None


def loop_environment(directory):
    """torch, HF's qwen3_5 modules and the checkpoint's own modeling_sensenova_loop.py, as tools/sensenova_loop_reference.py pins them, with none of HF's kernel packages installed."""
    import sensenova_loop_reference
    for name in generator.QWEN35_REPLACEMENTS:
        if importlib.util.find_spec(name) is not None:
            raise SystemExit("sensenova_loop: the %s package is installed, and HF would run it in place of its torch functions" % name)
    return sensenova_loop_reference.pinned_environment(os.path.join(directory, "modeling_sensenova_loop.py"))


def runtime(threads, directory=None):
    """The model family's pinned HF environment, offline, on `threads` CPU threads."""
    kind = None
    if directory is not None:
        with open(os.path.join(directory, "config.json"), encoding="utf-8") as f:
            raw = json.load(f)
        kind = raw.get("model_type") if raw.get("model_type") == "sensenova_loop" else raw.get("text_config", raw).get("model_type")
    if kind in ("qwen3", "qwen3_moe"):
        torch, transformers = generator.qwen3moe_environment()
    elif kind == "sensenova_loop":
        torch = loop_environment(directory)[0]
        transformers = sys.modules["transformers"]
    else:
        torch, transformers, _ = generator.qwen35_environment()
    torch.set_num_threads(threads)
    return torch, transformers


def snapshot(repo, revision):
    """The HF cache's directory for the checkpoint at `revision`, which holds the files the cache has of it."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from huggingface_hub import hf_hub_download
    return os.path.dirname(hf_hub_download(repo, "config.json", revision=revision, local_files_only=True))


def past_cut(key, cut):
    """Whether `key` belongs to a decoder layer at or past `cut`, the layer count a model was cut to; None cuts nothing."""
    match = LAYER_KEY.match(key)
    return cut is not None and match is not None and int(match[1]) >= cut


def checkpoint_plan(directory, model, cut=None, loop=False):
    """Where each parameter of `model` is stored in the checkpoint in `directory`, {name: (file, key)}, with the checkpoint keys the model does not take.
    Keys are renamed by transformers' own loading rules for the model, and a rule that would reshape a tensor, a key the model does not take other than the ones a qwen35 load may leave unused (tools/gen_baseline.py, QWEN35_UNUSED) or the layers past `cut` of a model cut to its first layers, and a parameter no key gives other than a tied head are refused."""
    from safetensors import safe_open
    direct = getattr(model.config, "model_type", None) in ("qwen3", "qwen3_moe")
    if not direct:
        from transformers.conversion_mapping import get_model_conversion_mapping
        from transformers.core_model_loading import WeightConverter, WeightRenaming, rename_source_key

    index = os.path.join(directory, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index, encoding="utf-8") as f:
            stored = json.load(f)["weight_map"]
    else:
        with safe_open(os.path.join(directory, "model.safetensors"), framework="pt") as f:
            stored = {key: "model.safetensors" for key in f.keys()}
    if not direct:
        mapping = get_model_conversion_mapping(model)
        renamings = [t for t in mapping if isinstance(t, WeightRenaming)]
        converters = [t for t in mapping if isinstance(t, WeightConverter)]
    meta = model.state_dict()
    prefix = model.base_model_prefix
    plan, unexpected = {}, []
    # As transformers' loader renames them: every renaming, then at most one converter, then the base model's prefix.
    for key in sorted(stored):
        name, converter = (key, None) if direct else rename_source_key(key, renamings, converters, prefix, meta)
        if not direct and name not in meta and key in meta:
            name, converter = rename_source_key(key, [], [], prefix, meta)
        if name not in meta:
            unexpected.append(key)
            continue
        if converter is not None:
            raise SystemExit("%s: transformers converts %s on load, and the layered reference reads tensors as stored" % (directory, key))
        if name in plan:
            raise SystemExit("%s: %s and %s both give %s" % (directory, plan[name][1], key, name))
        plan[name] = (stored[key], key)
    # An FP8 weight's block scales are read with it (Layered.read).
    stray = [key for key in unexpected if not (not direct and generator.QWEN35_UNUSED.match(key)) and not past_cut(key, cut) and not (loop and LOOP_UNUSED.match(key))
             and not (key.endswith(".weight_scale_inv") and key[:-len("_scale_inv")] in stored)]
    if stray:
        raise SystemExit("%s: %d checkpoint keys the model neither takes nor ignores, such as %s" % (directory, len(stray), stray[0]))
    tied = {"lm_head.weight"} if model.config.tie_word_embeddings else set()
    missing = set(meta) - set(plan) - tied
    if missing:
        raise SystemExit("%s: no checkpoint key gives %s" % (directory, ", ".join(sorted(missing))))
    return plan, unexpected


def text_model(transformers, directory, layers=None):
    """The causal model class and text config of the checkpoint in `directory`, with eager attention, cut to its first `layers` decoder layers when given."""
    with open(os.path.join(directory, "config.json"), encoding="utf-8") as f:
        raw = json.load(f)
    kind = raw.get("text_config", raw).get("model_type")
    if kind not in MODELS:
        raise SystemExit("%s holds a %s model, and the layered reference runs %s" % (directory, kind, " and ".join(sorted(MODELS))))
    config_class, causal = (getattr(transformers, name) for name in MODELS[kind])
    config = config_class.from_pretrained(directory, local_files_only=True)
    config._attn_implementation = "eager"
    if layers is not None:
        if not 0 < layers <= config.num_hidden_layers:
            raise SystemExit("%s has %d decoder layers, not %d" % (directory, config.num_hidden_layers, layers))
        config.num_hidden_layers = layers
        if hasattr(config, "layer_types"):
            config.layer_types = config.layer_types[:layers]
    return causal, config


class FileWeights:
    """The GGUF's own HF parameters, one module at a time, through gen_baseline's architecture mapping and spec_decode's exact widening."""

    def __init__(self, path):
        import spec_decode
        self.gguf = spec_decode.GGUF(path)
        architecture = self.gguf.value("general.architecture")
        if architecture is None and self.gguf.value("qwen3.block_count") is not None:
            architecture = "qwen3"
        self.architecture = architecture
        self.qwen3 = architecture == "qwen3"
        self.moe = architecture == "qwen3moe"
        if self.qwen3 or self.moe:
            from f32 import hf_name
            self.outside = {hf_name(t.name): t.name for t in self.gguf.weight_tensors() if not t.name.startswith("blk.")}
        else:
            outside = generator.qwen35_names()[0]
            self.outside = {hf: gguf for gguf, (hf, _) in outside.items()}
        self.types = {}
        self.seen = set()

    def read(self, torch, names):
        """The parameters `names`, all of one decoder layer or all outside the layers, decoded from the file; a parameter the file lacks or a tensor of that layer the names lack is refused."""
        import numpy
        layer = {match[1] for match in map(LAYER_KEY.match, names) if match}
        if layer:
            from fixture_sensenova_loop import file_loop, stored_block
            loop = file_loop(self.gguf)
            prefix = "blk.%s." % (stored_block(int(layer.pop()), loop) if loop else layer.pop())
            tensors = [t for t in self.gguf.tensors if t.name.startswith(prefix)]
        else:
            wanted = {self.outside.get(name) for name in names}
            tensors = [t for t in self.gguf.tensors if t.name in wanted]
        got = {}
        if self.qwen3:
            from f32 import hf_name
            import spec_decode
            decoded = ((hf_name(t.name), list(reversed(t.shape)), self.gguf.decode(t, numpy=True), spec_decode.type_name(t.type))
                       for t in self.gguf.weight_tensors(tensors))
        else:
            decode = generator.qwen3moe_tensors if self.moe else generator.qwen35_tensors
            decoded = decode(self.gguf, True, tensors)
        for name, shape, values, type_name in decoded:
            if name in got:
                raise SystemExit("the GGUF gives parameter %s more than once" % name)
            got[name] = torch.from_numpy(numpy.ascontiguousarray(values, dtype=numpy.float32)).reshape(shape)
            if not (self.moe or self.qwen3) or name not in self.seen:
                self.types[type_name] = self.types.get(type_name, 0) + 1
                self.seen.add(name)
        if set(got) != set(names):
            raise SystemExit("the GGUF gives %s where the model takes %s" % (sorted(set(got) - set(names))[:3], sorted(set(names) - set(got))[:3]))
        return got


@contextmanager
def loaded_modules(modules, load, release, on_load=None):
    """Load weights around original HF module calls and release them on success or failure."""
    hooks = []
    try:
        for name, module in modules:
            def before(module, args, name=name):
                load(module, name + ".")
                if on_load:
                    on_load(name, module)
            hooks.append(module.register_forward_pre_hook(before))
            hooks.append(module.register_forward_hook(lambda module, args, output: release(module)))
        yield
    finally:
        for hook in hooks:
            hook.remove()
        for _, module in modules:
            release(module)


class Layered:
    """The checkpoint's HF causal model, cut to its first `layers` decoder layers when given, built on the meta device, whose modules hold weights only while they run.
    With `gguf`, the weights are that file's own (FileWeights) and the checkpoint gives the model's config and parameter names.
    run() computes the logits of a list of token rows; calling it as a model, model(ids, use_cache=False), returns the logits run() computed for those ids."""

    def __init__(self, torch, directory, layers=None, gguf=None, attention_chunk=None):
        import transformers
        self.torch = torch
        self.attention_chunk = attention_chunk
        self.directory = directory
        self.file = FileWeights(gguf) if gguf else None
        # A sensenova_loop checkpoint runs HF's Qwen3.5 text model with the loop and routers its own modeling file installs.
        raw = loop_config(directory)
        self.loop = raw is not None
        if self.loop:
            if layers is not None:
                raise SystemExit("a sensenova_loop model runs whole, since its loop visits layers again")
            import sensenova_loop_reference
            _, modeling, configuration, loop = loop_environment(directory)
            with torch.device("meta"):
                self.model = sensenova_loop_reference.loop_model(modeling, configuration, loop, raw)
            config = self.model.config
        else:
            causal, config = text_model(transformers, directory, layers)
            with torch.device("meta"):
                self.model = causal(config)
        self.model.eval().requires_grad_(False)
        if self.model.config._attn_implementation != "eager":
            raise SystemExit("the model runs %s attention, not eager" % self.model.config._attn_implementation)
        # The inverse frequencies are a buffer computed at construction, which the meta device leaves without values.
        self.rotary = type(self.model.model.rotary_emb)(config=self.model.model.config)
        self.moe = config.model_type == "qwen3_moe"
        self.qwen3 = config.model_type == "qwen3"
        if self.file and (self.moe or self.qwen3):
            expected_architecture = "qwen3moe" if self.moe else "qwen3"
            if self.file.architecture != expected_architecture:
                raise SystemExit("%s reference needs a %s GGUF" % (config.model_type, expected_architecture))
            for t in self.file.gguf.tensors:
                match = re.match(r"blk\.(\d+)\.", t.name)
                if match and int(match[1]) >= config.num_hidden_layers:
                    raise SystemExit("GGUF layer %s is past the reference model" % match[1])
            self.plan, self.unexpected = {}, []
        else:
            self.plan, self.unexpected = checkpoint_plan(directory, self.model, layers, self.loop)
        # The block scales of an FP8 checkpoint's weights, by the weight's key.
        self.scales = {key[:-len("_scale_inv")]: key for key in self.unexpected if key.endswith(".weight_scale_inv")}
        self.fp8 = 0
        self.chunked_calls = 0
        self.logits = {}

    def experts(self):
        """The experts implementation HF's default gives a routed model, which from_pretrained's model runs too, or None for a dense one."""
        return getattr(self.model.config, "_experts_implementation", None)

    def source(self, name):
        """The checkpoint parameter that gives the model's parameter `name`: a tied head reads the embedding."""
        return "model.embed_tokens.weight" if name == "lm_head.weight" and self.model.config.tie_word_embeddings else name

    def read(self, names):
        """The model's parameters `names` as the checkpoint stores them, widened to float32 as from_pretrained does, or as the GGUF file of a file-exact run holds them.
        Each file is mapped only while its tensors are copied out, so no page of it stays resident after."""
        if self.file is not None:
            tensors = self.file.read(self.torch, sorted({self.source(name) for name in names}))
            return {name: tensors[self.source(name)] for name in names}
        from safetensors import safe_open
        where = {name: self.plan[self.source(name)] for name in names}
        tensors = {}
        for file in sorted({file for file, _ in where.values()}):
            with safe_open(os.path.join(self.directory, file), framework="pt", device="cpu") as reader:
                for name, (source, key) in where.items():
                    if source == file:
                        tensor = reader.get_tensor(key)
                        tensors[name] = self.fp8_weight(reader, key, tensor) if key in self.scales else tensor.to(dtype=self.torch.float32, copy=True)
        return tensors

    def fp8_weight(self, reader, key, codes):
        """An FP8 weight [out, in] as tests/spec_decode.py decodes its E4M3 codes, each times the scale of its 128 x 128 block, in float32, where the product is exact."""
        import numpy
        import spec_decode
        if codes.dtype != self.torch.float8_e4m3fn:
            raise SystemExit("%s has block scales but holds %s, not E4M3 codes" % (key, codes.dtype))
        rows, cols = codes.shape
        raw = codes.contiguous().view(self.torch.uint8).numpy().tobytes()
        values = spec_decode.decode_numpy(spec_decode.F8_E4M3, raw, rows * cols).reshape(rows, cols)
        scale = reader.get_tensor(self.scales[key]).to(dtype=self.torch.float32).numpy()
        if scale.shape != ((rows + 127) // 128, cols // 128) or cols % 128:
            raise SystemExit("%s: block scales of shape %s do not cover %s" % (key, scale.shape, (rows, cols)))
        grid = numpy.repeat(numpy.repeat(scale, 128, axis=0)[:rows], 128, axis=1)
        self.fp8 += 1
        return self.torch.from_numpy(numpy.ascontiguousarray(values * grid, dtype=numpy.float32))

    def load(self, module, prefix):
        """Give `module`, named `prefix` in the model, its parameters from the checkpoint."""
        state = self.read([prefix + name for name, _ in module.named_parameters()])
        module.load_state_dict({name[len(prefix):]: value for name, value in state.items()}, strict=True, assign=True)
        if any(t.is_meta for t in list(module.parameters()) + list(module.buffers())):
            raise SystemExit("%s holds a tensor the checkpoint does not give" % prefix)

    def release(self, module):
        module.to("meta")

    @contextmanager
    def attention(self):
        """With `attention_chunk`, HF's eager attention runs its queries in chunks of that many rows: each chunk's scores, mask, float32 softmax and values as eager_attention_forward computes them for those rows, over every key.
        The whole score matrix of a 16k row (heads x N x N floats) does not fit memory, a chunk's does; the modeling module's eager_attention_forward is swapped while the forward runs and restored after."""
        if not self.attention_chunk:
            yield
            return
        torch, chunk = self.torch, self.attention_chunk
        modeling = sys.modules[type(self.model).__module__]
        eager = modeling.eager_attention_forward

        def chunked(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
            self.chunked_calls += 1
            key_states = modeling.repeat_kv(key, module.num_key_value_groups).transpose(2, 3)
            value_states = modeling.repeat_kv(value, module.num_key_value_groups)
            if attention_mask is not None and attention_mask.shape[2] != query.shape[2]:
                raise SystemExit("an attention mask of %d query rows for %d queries" % (attention_mask.shape[2], query.shape[2]))
            # torch multiplies 1 to 3 rows another way than more, with other float32 sums, so a tail under 4 rows joins the chunk before it.
            rows = query.shape[2]
            starts = list(range(0, rows, chunk))
            if len(starts) > 1 and rows - starts[-1] < 4:
                starts.pop()
            outputs = []
            for start, end in zip(starts, starts[1:] + [rows]):
                weights = torch.matmul(query[:, :, start:end], key_states) * scaling
                if attention_mask is not None:
                    weights = weights + attention_mask[:, :, start:end, :key_states.shape[-1]]
                weights = torch.nn.functional.softmax(weights, dim=-1, dtype=torch.float32).to(query.dtype)
                weights = torch.nn.functional.dropout(weights, p=dropout, training=module.training)
                outputs.append(torch.matmul(weights, value_states))
            return torch.cat(outputs, dim=2).transpose(1, 2).contiguous(), None
        modeling.eager_attention_forward = chunked
        try:
            yield
        finally:
            modeling.eager_attention_forward = eager

    def run(self, rows, on_layer=None, keep=0):
        """The logits of each [1, N] row in `rows` that has none yet, computed layer by layer, at its last `keep` positions as HF's logits_to_keep gives them, every position for 0; `on_layer(name, module)` sees each decoder layer and the final norm while their weights are loaded."""
        with self.attention():
            self.forward(rows, on_layer, keep)

    def forward(self, rows, on_layer, keep):
        if self.moe or self.qwen3 or self.loop:
            # HF owns its complete attention, mask, rotary and layer forward, and a loop model's visits: a layer visited again loads again.
            # Load and release its modules around those calls, without recreating that math.
            text = self.model.model
            text.rotary_emb = self.rotary
            modules = [("model.embed_tokens", text.embed_tokens)]
            modules += [("model.layers.%d" % i, layer) for i, layer in enumerate(text.layers)]
            modules += [("model.norm", text.norm), ("lm_head", self.model.lm_head)]
            def on_load(name, module):
                if on_layer and (self.loop or name.startswith("model.layers.") or name == "model.norm"):
                    on_layer(name, module)
            with loaded_modules(modules, self.load, self.release, on_load):
                with self.torch.inference_mode():
                    for ids in rows:
                        key = tuple(ids[0].tolist())
                        if key not in self.logits:
                            self.logits[key] = self.model(ids, use_cache=False, logits_to_keep=keep).logits
            return
        from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask
        torch = self.torch
        text, config = self.model.model, self.model.model.config
        todo = {}
        for ids in rows:
            todo.setdefault(tuple(ids[0].tolist()), ids)
        todo = [(key, ids) for key, ids in todo.items() if key not in self.logits]
        states = []
        with torch.inference_mode():
            # Qwen3_5TextModel.forward with no cache and no attention mask, from its embedding to its first layer; with no cache, no token has been seen before the row.
            self.load(text.embed_tokens, "model.embed_tokens.")
            for _, ids in todo:
                embeds = text.embed_tokens(ids)
                position_ids = torch.arange(embeds.shape[1], device=embeds.device) + 0
                position_ids = position_ids.view(1, 1, -1).expand(4, embeds.shape[0], -1)
                text_position_ids, position_ids = position_ids[0], position_ids[1:]
                mask_kwargs = {"config": config, "inputs_embeds": embeds, "attention_mask": None,
                               "past_key_values": None, "position_ids": text_position_ids}
                masks = {"full_attention": create_causal_mask(**mask_kwargs),
                         "linear_attention": create_recurrent_attention_mask(**mask_kwargs)}
                states.append({"hidden": embeds, "rope": self.rotary(embeds, position_ids),
                               "masks": masks, "positions": text_position_ids})
            self.release(text.embed_tokens)
            for index, layer in enumerate(text.layers[: config.num_hidden_layers]):
                self.load(layer, "model.layers.%d." % index)
                if on_layer:
                    on_layer("model.layers.%d" % index, layer)
                for state in states:
                    state["hidden"] = layer(state["hidden"], position_embeddings=state["rope"],
                                            attention_mask=state["masks"][config.layer_types[index]],
                                            position_ids=state["positions"], past_key_values=None, use_cache=False)
                self.release(layer)
            # The final norm, then Qwen3_5ForCausalLM's head over every position.
            self.load(text.norm, "model.norm.")
            self.load(self.model.lm_head, "lm_head.")
            if on_layer:
                on_layer("model.norm", text.norm)
            for (key, _), state in zip(todo, states):
                hidden = text.norm(state["hidden"])
                self.logits[key] = self.model.lm_head(hidden[:, slice(-keep, None), :])
            self.release(text.norm)
            self.release(self.model.lm_head)

    def __call__(self, ids, use_cache=False):
        key = tuple(ids[0].tolist())
        if key not in self.logits:
            raise KeyError("the layered reference did not run this row of %d tokens" % len(key))
        return SimpleNamespace(logits=self.logits[key])


def float32_steps(a, b):
    """How many float32 steps separate each pair of `a` and `b`, counted across zero, with -0 and +0 the same value."""
    import numpy

    def ordered(x):
        bits = numpy.ascontiguousarray(x, dtype=numpy.float32).view(numpy.int32).astype(numpy.int64)
        return numpy.where(bits < 0, -(bits & 0x7FFFFFFF), bits)
    return numpy.abs(ordered(a) - ordered(b))


class Provenance:
    """A GGUF file's F32 tensors against the checkpoint's parameters under the converter's conventions (docs/QWEN35.md, What the converter folds).
    Every norm but ssm_norm is stored as 1 + w summed in float32, ssm_a as -exp(A_log), ssm_conv1d without its middle axis, and the V side in tiled order; a routed layer's router and shared-expert gate are stored as they are.
    ssm_a is computed as torch computes exp in float32 here, and another machine's exp can round a value to the next float32, so a differing tensor records how many values differ and by how many float32 steps at most.
    ssm_dt.bias is also compared in HF's grouped order, which a file converted in tiled order with Hv above Hk must not match.
    The record names any F32 tensor of the file that the decoder layers give nothing to compare with, such as an MTP block's norms.
    A sensenova_loop file's routers are compared as stored, each module once however often the loop visits it, and its BF16 tensors bit for bit with the checkpoint's as tools/gen_baseline.py undoes the converter's layout."""

    def __init__(self, path, config):
        import numpy
        import spec_decode
        self.np, self.spec = numpy, spec_decode
        self.gguf = spec_decode.GGUF(path)
        self.by_name = {t.name: t for t in self.gguf.tensors}
        self.k_heads, self.v_heads = config.linear_num_key_heads, config.linear_num_value_heads
        self.key_width = config.linear_num_key_heads * config.linear_key_head_dim
        self.tiled = numpy.array(tiled_order(self.k_heads, self.v_heads))
        self.equal, self.differ, self.linear_layers, self.grouped = 0, [], 0, 0
        self.compared, self.modules = set(), set()
        self.loop = self.gguf.value("general.architecture") == "sensenova_loop"
        self.bf16 = {"equal": 0, "differ": []}

    def values(self, name):
        tensor = self.by_name[name]
        if tensor.type != self.spec.F32:
            raise SystemExit("%s is %s, not F32" % (name, self.spec.type_name(tensor.type)))
        return self.gguf.decode(tensor).reshape(list(reversed(tensor.shape)))

    def compare(self, name, expected):
        self.compared.add(name)
        got = self.values(name)
        if got.shape != expected.shape:
            self.differ.append({"tensor": name, "shape": list(got.shape), "expected_shape": list(expected.shape)})
        elif self.np.array_equal(got, expected):
            self.equal += 1
        else:
            steps = float32_steps(got, expected)
            self.differ.append({"tensor": name, "values": int((steps != 0).sum()), "of": int(steps.size), "max_float32_steps": int(steps.max())})

    def matrices(self, prefix, tensors, module):
        """Each BF16 tensor of `tensors` against `module`'s parameter, named `prefix` + its name, both as float32, which widens bf16 exactly."""
        params = {prefix + n: p for n, p in module.named_parameters()}
        stored = [t for t in tensors if t.type == self.spec.BF16]
        for hf, shape, values, _ in generator.qwen35_tensors(self.gguf, True, stored):
            want = params[hf].detach().numpy()
            if list(want.shape) == list(shape) and self.np.array_equal(values.reshape(shape), want):
                self.bf16["equal"] += 1
            else:
                self.bf16["differ"].append(hf)
        self.compared.update(t.name for t in stored)

    def __call__(self, name, module):
        np = self.np
        one = np.float32(1)

        def value(parameter):
            return parameter.detach().numpy()

        if name in self.modules:
            return
        self.modules.add(name)
        if self.loop and name in ("model.embed_tokens", "lm_head"):
            self.matrices(name + ".", [self.by_name["token_embd.weight" if name == "model.embed_tokens" else "output.weight"]], module)
            return
        if name == "model.norm":
            self.compare("output_norm.weight", one + value(module.weight))
            return
        layer = int(name.rsplit(".", 1)[1])
        if self.loop:
            from fixture_sensenova_loop import ROUTERS, file_loop, stored_block
            layer = stored_block(layer, file_loop(self.gguf))
        blk = "blk.%d." % layer
        if self.loop:
            self.matrices(name + ".", [t for t in self.gguf.tensors if t.name.startswith(blk)], module)
            for router, stored in ROUTERS.items():
                if hasattr(module, router):
                    self.compare(blk + stored + ".weight", value(getattr(module, router).weight))
                    self.compare(blk + stored + ".bias", value(getattr(module, router).bias))
        self.compare(blk + "attn_norm.weight", one + value(module.input_layernorm.weight))
        self.compare(blk + "post_attention_norm.weight", one + value(module.post_attention_layernorm.weight))
        if module.block_type == "linear_attention":
            mixer = module.linear_attn
            self.compare(blk + "ssm_dt.bias", value(mixer.dt_bias)[self.tiled])
            self.compare(blk + "ssm_a", (-mixer.A_log.exp()).numpy()[self.tiled])
            self.compare(blk + "ssm_norm.weight", value(mixer.norm.weight))
            conv = value(mixer.conv1d.weight)[:, 0, :]
            v = conv[2 * self.key_width:].reshape(self.v_heads, -1, conv.shape[1])[self.tiled].reshape(-1, conv.shape[1])
            self.compare(blk + "ssm_conv1d.weight", np.concatenate([conv[:2 * self.key_width], v]))
            self.grouped += int(np.array_equal(self.values(blk + "ssm_dt.bias"), value(mixer.dt_bias)))
            self.linear_layers += 1
        else:
            self.compare(blk + "attn_q_norm.weight", one + value(module.self_attn.q_norm.weight))
            self.compare(blk + "attn_k_norm.weight", one + value(module.self_attn.k_norm.weight))
        # A routed layer's router and shared-expert gate, the gate's [1, E] written as a vector, where the file keeps them in F32.
        if hasattr(module.mlp, "shared_expert_gate"):
            for name, parameter in ((blk + "ffn_gate_inp.weight", module.mlp.gate.weight),
                                    (blk + "ffn_gate_inp_shexp.weight", module.mlp.shared_expert_gate.weight[0])):
                if self.by_name[name].type == self.spec.F32:
                    self.compare(name, value(parameter))

    def record(self):
        record = {"f32_tensors_compared": self.equal + len(self.differ), "equal": self.equal, "differ": self.differ,
                  "v_heads": "%d V heads over %d K heads, compared in tiled order" % (self.v_heads, self.k_heads),
                  "dt_bias_equal_in_grouped_order": "%d of %d linear-attention layers" % (self.grouped, self.linear_layers)}
        if self.loop:
            record["bf16_tensors_equal"] = self.bf16["equal"]
            record["bf16_tensors_differ"] = self.bf16["differ"]
        uncompared = [t.name for t in self.gguf.tensors if t.type == self.spec.F32 and t.name not in self.compared]
        if uncompared:
            record["f32_not_compared"] = uncompared
        return record


def file_sha256(path):
    from baseline_8b import file_sha256 as digest
    return digest(Path(path))


def safetensors_sha256(directory):
    names = sorted(name for name in os.listdir(directory) if name.endswith(".safetensors"))
    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(zip(names, pool.map(lambda name: file_sha256(os.path.join(directory, name)), names)))


def check_tokenizer(tok, directory):
    """The ids the golden writers take from transformers' tokenizer must be those of the checkpoint's tokenizer.json, whose pretokenizer llmx follows."""
    from tokenizers import Tokenizer
    raw = Tokenizer.from_file(os.path.join(directory, "tokenizer.json"))
    for text in list(generator.LOGIT_PROMPTS) + [generator.ppl_text()]:
        ids = tok(text, add_special_tokens=False).input_ids
        if ids != raw.encode(text, add_special_tokens=False).ids:
            raise SystemExit("transformers' tokenizer and tokenizer.json give different ids for %r" % text[:40])


def peak_gib():
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                                    "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                                                    "PagefileUsage", "PeakPagefileUsage")]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return counters.PeakWorkingSetSize / 2 ** 30
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2 ** 30 if sys.platform == "darwin" else 2 ** 20)


def label_golden(path, extra, comment=COMMENT):
    """Put this reference's `comment` on a golden the writers of tools/gen_baseline.py wrote, and the fields of `extra` it lacks after its GGUF's file name, or after the reference's metadata in a golden that names no GGUF."""
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    after = "gguf_file" if "gguf_file" in doc else "transformers_version"
    labelled = {}
    for key, value in doc.items():
        labelled[key] = comment if key == "_comment" else value
        if key == after:
            labelled.update((k, v) for k, v in extra.items() if k not in doc)
    if not set(extra) <= set(labelled):
        raise SystemExit("%s has neither gguf_file nor transformers_version to label after" % path)
    generator._write(path, labelled)


def writer_args(args, weights=None):
    """The arguments tools/gen_baseline.py's golden writers read, for the checkpoint and GGUF of a goldens run, with the `weights` record of a file-exact one."""
    return SimpleNamespace(repo=args.repo, revision=args.revision, threads=args.threads, output_dir=args.output_dir,
                           gguf_repo=args.gguf_repo, gguf_file=os.path.basename(args.gguf) if args.gguf else None,
                           weights_gguf=args.gguf if weights else None, weights=weights)


def goldens(args):
    directory = snapshot(args.repo, args.revision)
    torch, transformers = runtime(args.threads, directory)
    from transformers import AutoTokenizer
    with open(os.path.join(directory, "config.json"), encoding="utf-8") as f:
        raw = json.load(f)
    kind = raw.get("text_config", raw).get("model_type")
    moe = kind == "qwen3_moe"
    if moe and not args.file_exact:
        raise SystemExit("qwen3_moe goldens require --file-exact")
    if kind == "qwen3" and not args.file_exact:
        raise SystemExit("qwen3 goldens require --file-exact")
    start = time.time()
    checkpoint = None if (moe or kind == "qwen3") and args.file_exact else safetensors_sha256(directory)
    gguf = {"gguf_repo": args.gguf_repo, "gguf_file": os.path.basename(args.gguf), "gguf_revision": args.gguf_revision,
            "gguf_sha256": file_sha256(args.gguf), "gguf_bytes": os.path.getsize(args.gguf)} if args.gguf else {}
    print("hashed the checkpoint and the GGUF in %.1f s" % (time.time() - start), flush=True)
    tok = AutoTokenizer.from_pretrained(args.repo, revision=args.revision, local_files_only=True)
    rows = reference_rows(tok)
    check_tokenizer(tok, directory)
    layered = Layered(torch, directory, gguf=args.gguf if args.file_exact else None)
    start = time.time()
    if args.file_exact:
        return file_exact(args, torch, transformers, tok, rows, layered, gguf, start)
    # A checkpoint llmx reads as a directory, such as an FP8 one, has no GGUF to label its goldens; the weight files' SHA-256 do.
    provenance = Provenance(args.gguf, layered.model.config) if args.gguf else None
    layered.run([ids for _, ids in rows], on_layer=provenance)
    print("layered forward: %d rows, %d distinct, %.1f s, peak RSS %.2f GiB"
          % (len(rows), len(layered.logits), time.time() - start, peak_gib()), flush=True)
    if provenance:
        print("GGUF provenance: %s" % json.dumps(provenance.record()), flush=True)
    writer = writer_args(args)
    os.makedirs(args.output_dir, exist_ok=True)
    generator.gen_tokenizer(writer, os.path.join(directory, "tokenizer.json"))
    generator.gen_logits(writer, (torch, transformers, tok, layered))
    generator.gen_perplexity(writer, (torch, transformers, tok, layered))
    weights = "the checkpoint's own bf16 safetensors widened to float32" + (", not the GGUF's" if args.gguf else "")
    if layered.fp8:
        weights += ", and its %d FP8 weights as tests/spec_decode.py decodes their E4M3 codes times their block scales" % layered.fp8
    reference = {"layered": {"weights": weights, "safetensors_sha256": checkpoint, "unexpected_keys_ignored": len(layered.unexpected)}}
    if provenance:
        reference["layered"]["gguf_provenance"] = provenance.record()
    if layered.experts():
        reference["layered"]["experts_implementation"] = layered.experts()
    label_golden(os.path.join(args.output_dir, "baseline_tokenizer.json"), gguf)
    for name in ("baseline_logits.json", "baseline_perplexity.json"):
        label_golden(os.path.join(args.output_dir, name), dict(gguf, **reference))
    print("peak RSS %.2f GiB" % peak_gib(), flush=True)


def file_exact(args, torch, transformers, tok, rows, layered, gguf, start):
    """The logit and perplexity goldens of HF on the GGUF's own weights, labelled with the file and the types it decoded; no tokenizer golden and no provenance, since the weights are the file's."""
    layered.run([ids for _, ids in rows])
    weights = {"file": gguf["gguf_file"], "sha256": gguf["gguf_sha256"], "bytes": gguf["gguf_bytes"],
               "repo": args.gguf_repo, "revision": args.gguf_revision, "types": dict(sorted(layered.file.types.items())),
               "decoder": "tests/spec_decode.py, numpy form", "tensors": sum(layered.file.types.values())}
    if layered.moe or layered.qwen3:
        import spec_decode
        source_types = {}
        for tensor in layered.file.gguf.tensors:
            kind = spec_decode.type_name(tensor.type)
            source_types[kind] = source_types.get(kind, 0) + 1
        weights["source_tensor_types"] = source_types
        weights["source_tensors"] = len(layered.file.gguf.tensors)
    print("layered forward on the file's weights: %d rows, %d distinct, %.1f s, peak RSS %.2f GiB, %s"
          % (len(rows), len(layered.logits), time.time() - start, peak_gib(), json.dumps(weights["types"])), flush=True)
    writer = writer_args(args, weights)
    os.makedirs(args.output_dir, exist_ok=True)
    generator.gen_logits(writer, (torch, transformers, tok, layered))
    generator.gen_perplexity(writer, (torch, transformers, tok, layered))
    weights = "the GGUF's own tensors as tests/spec_decode.py decodes them"
    if not (layered.moe or layered.qwen3):
        weights += ", the converter's changes undone"
    reference = {"layered": {"weights": weights}}
    if layered.experts():
        reference["layered"]["experts_implementation"] = layered.experts()
    for name in ("baseline_logits.json", "baseline_perplexity.json"):
        label_golden(os.path.join(args.output_dir, name), dict(gguf, **reference), FILE_EXACT_COMMENT)
    print("peak RSS %.2f GiB" % peak_gib(), flush=True)


def fp8_fixture(root):
    """The tiny Qwen 3.6 FP8 directory of the safetensors component, E4M3 codes under BF16 block scales, and its twin of the same weights in float32 without a quantization_config: (FP8 directory, twin directory)."""
    import safetensors_dir as writer
    spec = writer.QWEN35_FP8
    raw, values, _ = writer.qwen35_fp8(spec, "block")
    top = {"quantization_config": writer.qwen35_fp8_quantization(spec)}
    fp8 = writer.qwen35_directory(os.path.join(root, "fp8"), spec, {"dtype": "bfloat16"}, raw=raw, top_change=top)
    return fp8, writer.qwen35_directory(os.path.join(root, "twin"), spec, {"dtype": "float32"}, raw=values)


def loop_fixture(root, modeling):
    """The tiny sensenova_loop fixture of the golden's seed as a checkpoint directory: config.json, the checkpoint's modeling file, and model.safetensors under the checkpoint's names with a loop gate it drops.
    Returns the directory, the fixture's state by the model's names and the rows the golden scores, its sequence and its prompt's bytes."""
    import shutil
    import torch
    from safetensors.torch import save_file
    import sensenova_loop_reference as reference
    fixture = reference.fixture
    with open(os.path.join(generator.OUT_DIR, reference.OUTPUT_NAME), encoding="utf-8") as f:
        seed = json.load(f)["fixture"]["seed"]
    state = fixture.make_state(seed)
    tensors = {re.sub(r"^model\.", "model.language_model.", name): torch.tensor(values, dtype=torch.float32).reshape(shape)
               for name, (shape, values) in state.items()}
    tensors["model.language_model.loop_gate.logits"] = torch.zeros(len(fixture.LOOP["counts"]))
    os.makedirs(root, exist_ok=True)
    save_file(tensors, os.path.join(root, "model.safetensors"))
    with open(os.path.join(root, "config.json"), "w", encoding="utf-8") as f:
        json.dump(dict(fixture.hf_config(), model_type="sensenova_loop"), f)
    shutil.copyfile(modeling, os.path.join(root, "modeling_sensenova_loop.py"))
    rows = [("sequence", reference.sequence(reference.LENGTH)), ("prompt", list(reference.PROMPT.encode("ascii")))]
    return root, state, [(label, torch.tensor([ids])) for label, ids in rows]


def equality(args):
    if args.loop_fixture:
        import tempfile
        directory, loop_state, rows = loop_fixture(tempfile.mkdtemp(prefix="layered-loop-"), args.modeling)
        source, revision = None, None
    elif args.fp8_fixture:
        import tempfile
        directory, whole = fp8_fixture(tempfile.mkdtemp(prefix="layered-fp8-"))
        source, revision = {"pretrained_model_name_or_path": whole}, None
    else:
        directory = snapshot(args.repo, args.revision)
        source, revision = {"pretrained_model_name_or_path": args.repo, "revision": args.revision}, args.revision
    torch, transformers = runtime(args.threads, directory)
    if not args.loop_fixture:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(directory if args.fp8_fixture else args.repo, revision=revision, local_files_only=True)
        rows = reference_rows(tok)
        check_tokenizer(tok, directory)
    layered = Layered(torch, directory, args.layers, attention_chunk=args.attention_chunk)
    start = time.time()
    layered.run([ids for _, ids in rows])
    layered_seconds = time.time() - start
    if args.loop_fixture:
        # HF's whole model, as tools/sensenova_loop_reference.py builds it, holding the fixture's state by name, strictly.
        import sensenova_loop_reference
        _, modeling, configuration, loop = loop_environment(directory)
        full = sensenova_loop_reference.loop_model(modeling, configuration, loop, loop_config(directory))
        full.load_state_dict({name: torch.tensor(values, dtype=torch.float32).reshape(shape) for name, (shape, values) in loop_state.items()}, strict=True)
        info = {"missing_keys": [], "unexpected_keys": []}
    else:
        causal, config = text_model(transformers, directory, args.layers)
        precision = {"torch_dtype" if layered.moe or layered.qwen3 else "dtype": torch.float32}
        full, info = causal.from_pretrained(**source, config=config, **precision, attn_implementation="eager", output_loading_info=True, local_files_only=True)
    full.eval()
    if info["missing_keys"] or any(not (not layered.moe and generator.QWEN35_UNUSED.match(k)) and not past_cut(k, args.layers) for k in info["unexpected_keys"]):
        raise SystemExit("from_pretrained misses %s or takes unexpected %s" % (sorted(info["missing_keys"]), sorted(info["unexpected_keys"])[:4]))
    if getattr(full.config, "_experts_implementation", None) != layered.experts():
        raise SystemExit("from_pretrained's model runs the %s experts implementation, and the layered one %s"
                         % (getattr(full.config, "_experts_implementation", None), layered.experts()))
    state = full.state_dict()
    equal = 0
    for names in (list(state)[i:i + 64] for i in range(0, len(state), 64)):
        equal += sum(1 for name, value in layered.read(names).items() if torch.equal(state[name], value))
    cases, start = [], time.time()
    with torch.inference_mode():
        for label, ids in rows:
            logits = full(ids, use_cache=False).logits
            mine = layered(ids).logits
            same = logits.dtype == mine.dtype and logits.shape == mine.shape and torch.equal(logits, mine)
            cases.append({"label": label, "tokens": int(ids.shape[1]),
                          "full_sha256": hashlib.sha256(logits.contiguous().numpy().tobytes()).hexdigest(),
                          "layered_sha256": hashlib.sha256(mine.contiguous().numpy().tobytes()).hexdigest(),
                          "max_abs_difference": 0.0 if same else float((logits - mine).abs().max())})
            print("  %-34s %s" % (label, "equal" if same else "differs by %g" % cases[-1]["max_abs_difference"]), flush=True)
    full_seconds = time.time() - start
    record = {
        "_comment": "Written by tools/gen_layered_reference.py equality. Do not hand-edit.",
        "reference_repo": ("tests/fixture_sensenova_loop.py at the seed of tests/data/sensenova_loop_reference.json, against HF's whole loop model" if args.loop_fixture else
                           "tests/safetensors_dir.py QWEN35_FP8, block scales, against its float32 twin" if args.fp8_fixture else args.repo),
        "reference_revision": revision,
        "reference_dtype": "float32", "attention": "eager", "device": "cpu", "threads": args.threads,
        "layered_attention": "eager in chunks of %d queries" % args.attention_chunk if args.attention_chunk else "eager",
        "layered_chunked_attention_calls": layered.chunked_calls,
        "torch_version": torch.__version__, "transformers_version": transformers.__version__,
        "parameters": len(state), "parameters_equal": equal,
        "inv_freq_equal": bool(torch.equal(full.model.rotary_emb.inv_freq, layered.rotary.inv_freq)),
        "unexpected_keys_ignored": len(layered.unexpected),
    }
    if args.layers:
        full_attention = args.layers if layered.moe or layered.qwen3 else config.layer_types.count("full_attention")
        record["decoder_layers"] = "the first %d, of which %d full attention" % (args.layers, full_attention)
    if layered.experts():
        record["experts_implementation"] = layered.experts()
    if layered.fp8:
        record["fp8_weights"] = layered.fp8
    record["cases"] = cases
    generator._write(args.output, record)
    same = all(c["full_sha256"] == c["layered_sha256"] for c in cases) and equal == len(state) and record["inv_freq_equal"]
    same = same and (layered.fp8 > 0) == bool(args.fp8_fixture)
    print("wrote %s: %d of %d rows and %d of %d parameters equal; layered %.1f s, full forward %.1f s, peak RSS %.2f GiB"
          % (args.output, sum(c["full_sha256"] == c["layered_sha256"] for c in cases), len(cases), equal, len(state),
             layered_seconds, full_seconds, peak_gib()), flush=True)
    return 0 if same else 1


def read_ids(path):
    with open(path, encoding="utf-8") as f:
        return [int(x) for x in f.read().split()]


def depth(args):
    """The logits of each input sequence, its prompt then its continuation but the last token, at the continuation's positions: the long-context reference the 16k checks compare against (docs/PRECISION.md, Independent HF depth acceptance)."""
    import numpy
    directory = snapshot(args.repo, args.revision)
    torch, transformers = runtime(args.threads, directory)
    sequences, inputs = {}, {}
    for variant in sorted(os.listdir(args.inputs)):
        where = os.path.join(args.inputs, variant)
        if os.path.isdir(where):
            prompt, continuation = read_ids(os.path.join(where, "prompt.ids")), read_ids(os.path.join(where, "continuation.ids"))
            if not prompt or not continuation:
                raise SystemExit("%s has an empty prompt or continuation" % where)
            sequences[variant] = (prompt, continuation)
            inputs[variant] = {name: file_sha256(os.path.join(where, name)) for name in ("prompt.ids", "continuation.ids")}
    if not sequences:
        raise SystemExit("%s holds no input directories" % args.inputs)
    keep = {len(continuation) for _, continuation in sequences.values()}
    if len(keep) != 1:
        raise SystemExit("%s: continuations of %s tokens; one run keeps one count of positions" % (args.inputs, sorted(keep)))
    keep = keep.pop()
    checkpoint = safetensors_sha256(directory)
    layered = Layered(torch, directory, attention_chunk=args.attention_chunk)
    vocab = layered.model.config.vocab_size
    os.makedirs(args.output_dir, exist_ok=True)
    report = {"_comment": "Written by tools/gen_layered_reference.py depth. Do not hand-edit.",
              "reference_repo": args.repo, "reference_revision": args.revision, "safetensors_sha256": checkpoint,
              "reference_dtype": "float32", "attention": "eager in chunks of %d queries" % args.attention_chunk,
              "device": "cpu", "threads": args.threads, "torch_version": torch.__version__, "transformers_version": transformers.__version__,
              "producer_sha256": file_sha256(os.path.abspath(__file__)), "cells": []}
    # One layered pass runs every sequence, so each layer's weights are read once.
    start = time.time()
    layered.run([torch.tensor([prompt + continuation[:-1]]) for prompt, continuation in sequences.values()], keep=keep)
    seconds = time.time() - start
    for variant, (prompt, continuation) in sequences.items():
        values = layered.logits[tuple(prompt + continuation[:-1])][0].float().numpy()
        if values.shape != (len(continuation), vocab) or not numpy.isfinite(values).all():
            raise SystemExit("%s: logits of shape %s, or not all finite" % (variant, values.shape))
        logits = torch.from_numpy(values)
        top = logits.topk(args.top, dim=-1)
        wide = logits.double()
        nll = torch.logsumexp(wide, -1) - wide[torch.arange(len(continuation)), torch.tensor(continuation)]
        npy = os.path.join(args.output_dir, variant + ".npy")
        numpy.save(npy, values)
        cell = {"variant": variant, "inputs_sha256": inputs[variant], "prompt_tokens": len(prompt), "positions": list(range(len(prompt) - 1, len(prompt) + len(continuation) - 1)),
                "top_ids": top.indices.tolist(), "top_logits": top.values.tolist(), "target_nll": nll.tolist(), "mean_nll": float(nll.mean()),
                "logits_sha256": file_sha256(npy)}
        generator._write(os.path.join(args.output_dir, variant + ".json"), cell)
        report["cells"].append({k: cell[k] for k in ("variant", "inputs_sha256", "prompt_tokens", "mean_nll", "logits_sha256")})
        print("%s: %d + %d tokens, mean NLL %.6f" % (variant, len(prompt), len(continuation), cell["mean_nll"]), flush=True)
    full = layered.model.config.layer_types.count("full_attention") if hasattr(layered.model.config, "layer_types") else layered.model.config.num_hidden_layers
    if layered.chunked_calls != full * len(sequences):
        raise SystemExit("the chunked attention ran %d times, not once per full-attention layer and sequence (%d)" % (layered.chunked_calls, full * len(sequences)))
    report["chunked_attention_calls"], report["fp8_weights"] = layered.chunked_calls, layered.fp8
    report["seconds"], report["peak_rss_gib"] = seconds, peak_gib()
    print("layered forward %.1f s, peak RSS %.2f GiB" % (seconds, peak_gib()), flush=True)
    generator._write(os.path.join(args.output_dir, "report.json"), report)
    return 0


def taps(args):
    """The streams entering llmx blocks `--layers` (HF's output of the decoder layer before each) at every position of each input row, on the GGUF's own weights, with the last position's top logits: the reference a drafter's taps are checked against (docs/SPECULATIVE.md, section 11)."""
    import numpy
    directory = snapshot(args.repo, args.revision)
    torch, transformers = runtime(args.threads, directory)
    rows = {}
    for name in sorted(os.listdir(args.inputs)):
        if name.endswith(".ids"):
            ids = read_ids(os.path.join(args.inputs, name))
            if not ids:
                raise SystemExit("%s is empty" % name)
            rows[name[:-len(".ids")]] = ids
    if not rows:
        raise SystemExit("%s holds no .ids files" % args.inputs)
    if len({tuple(ids) for ids in rows.values()}) != len(rows):
        raise SystemExit("%s holds two rows of the same ids" % args.inputs)
    layered = Layered(torch, directory, gguf=args.gguf, attention_chunk=args.attention_chunk)
    text = layered.model.model
    if layered.moe or layered.qwen3 or args.layers[-1] > len(text.layers):
        raise SystemExit("taps runs a qwen35 model's layered forward, whose blocks end at %d" % len(text.layers))
    # The layered forward runs each layer over the rows in order, so a layer's n-th call is the n-th row's.
    seen = {n: [] for n in args.layers}
    hooks = [text.layers[n - 1].register_forward_hook(lambda module, inputs, output, n=n: seen[n].append(output[0].float().numpy().copy()))
             for n in args.layers]
    start = time.time()
    try:
        layered.run([torch.tensor([ids]) for ids in rows.values()], keep=1)
    finally:
        for hook in hooks:
            hook.remove()
    seconds = time.time() - start
    os.makedirs(args.output_dir, exist_ok=True)
    report = {"_comment": "Written by tools/gen_layered_reference.py taps. Do not hand-edit.", "reference_repo": args.repo, "reference_revision": args.revision,
              "gguf_file": os.path.basename(args.gguf), "gguf_sha256": file_sha256(args.gguf), "types": dict(sorted(layered.file.types.items())),
              "layers": args.layers, "plane": "the stream entering llmx block N, HF's output of model.layers.(N-1), float32",
              "attention": "eager" if args.attention_chunk is None else "eager in chunks of %d queries" % args.attention_chunk,
              "threads": args.threads, "torch_version": torch.__version__, "transformers_version": transformers.__version__,
              "producer_sha256": file_sha256(os.path.abspath(__file__)), "rows": []}
    for i, (name, ids) in enumerate(rows.items()):
        planes = numpy.stack([seen[n][i] for n in args.layers], axis=1)
        if planes.shape != (len(ids), len(args.layers), layered.model.config.hidden_size) or not numpy.isfinite(planes).all():
            raise SystemExit("%s: taps of shape %s, or not all finite" % (name, planes.shape))
        npy = os.path.join(args.output_dir, name + ".npy")
        numpy.save(npy, planes)
        logits = layered.logits[tuple(ids)][0, -1].float()
        top = logits.topk(args.top)
        report["rows"].append({"name": name, "tokens": len(ids), "ids_sha256": file_sha256(os.path.join(args.inputs, name + ".ids")),
                               "taps_sha256": file_sha256(npy), "top_ids": top.indices.tolist(), "top_logits": top.values.tolist()})
        print("%s: %d tokens, last top-1 %d" % (name, len(ids), int(top.indices[0])), flush=True)
    report["seconds"], report["peak_rss_gib"] = seconds, peak_gib()
    print("layered forward %.1f s, peak RSS %.2f GiB" % (seconds, peak_gib()), flush=True)
    generator._write(os.path.join(args.output_dir, "report.json"), report)
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="The layered HF reference of a qwen3, qwen3moe or qwen35 model, run offline on the CPU in float32.")
    kinds = parser.add_subparsers(dest="kind", required=True)
    make = kinds.add_parser("goldens", help="write the tokenizer, logit and perplexity goldens for a GGUF from its HF checkpoint")
    make.add_argument("--repo", required=True, help="HF repository of the checkpoint")
    make.add_argument("--revision", required=True, help="full 40-character commit SHA of the checkpoint")
    make.add_argument("--gguf", help="the GGUF the goldens are for, which they record and whose F32 tensors are compared with the checkpoint's; without it they are for the checkpoint read as a directory")
    make.add_argument("--gguf-repo", help="the Hub repository the GGUF comes from, when it is known")
    make.add_argument("--gguf-revision", help="that repository's full commit SHA")
    make.add_argument("--output-dir", required=True, help="directory for the three goldens, or with --file-exact the logit and perplexity goldens")
    make.add_argument("--file-exact", action="store_true", help="run HF on the GGUF's own weights as tests/spec_decode.py decodes them, not the checkpoint's")
    make.add_argument("--threads", type=int, default=6, help="CPU threads (default: 6)")
    check = kinds.add_parser("equality", help="check the layered forward against HF's full forward, by default on Qwen3.5-0.8B")
    check.add_argument("--output", required=True, help="file for the equality record")
    check.add_argument("--repo", default=EQUALITY_REPO, help="HF repository of the checkpoint (default: %s)" % EQUALITY_REPO)
    check.add_argument("--revision", default=EQUALITY_REVISION, help="full 40-character commit SHA of the checkpoint (default: %s)" % EQUALITY_REVISION)
    check.add_argument("--layers", type=int, help="cut both forwards to the checkpoint's first N decoder layers (default: all)")
    check.add_argument("--threads", type=int, default=6, help="CPU threads (default: 6)")
    check.add_argument("--attention-chunk", type=int, help="run the layered forward's attention in chunks of this many queries, the full forward's whole (default: whole)")
    check.add_argument("--fp8-fixture", action="store_true", help="compare the safetensors component's tiny FP8 directory, layered, with its float32 twin, whole, in place of a checkpoint")
    check.add_argument("--loop-fixture", action="store_true", help="compare the tiny sensenova_loop fixture, layered from a checkpoint directory, with HF's whole loop model, in place of a checkpoint")
    check.add_argument("--modeling", help="with --loop-fixture, the checkpoint's modeling_sensenova_loop.py, held to its pinned SHA-256")
    deep = kinds.add_parser("depth", help="write the logits of long input sequences at their continuations' positions")
    deep.add_argument("--repo", required=True, help="HF repository of the checkpoint")
    deep.add_argument("--revision", required=True, help="full 40-character commit SHA of the checkpoint")
    deep.add_argument("--inputs", required=True, help="directory of one directory per sequence, each with prompt.ids and continuation.ids, token ids separated by spaces")
    deep.add_argument("--output-dir", required=True, help="directory for each sequence's .npy and .json and report.json")
    deep.add_argument("--attention-chunk", type=int, default=512, help="queries an attention chunk takes (default: 512)")
    deep.add_argument("--top", type=int, default=8, help="top logits each position's .json keeps (default: 8)")
    deep.add_argument("--threads", type=int, default=6, help="CPU threads (default: 6)")
    tap = kinds.add_parser("taps", help="write the streams entering given blocks at every position of input rows, on a GGUF's own weights")
    tap.add_argument("--repo", required=True, help="HF repository whose config the model takes")
    tap.add_argument("--revision", required=True, help="full 40-character commit SHA of that repository")
    tap.add_argument("--gguf", required=True, help="the GGUF whose weights the model runs")
    tap.add_argument("--inputs", required=True, help="directory of NAME.ids files, token ids separated by spaces")
    tap.add_argument("--layers", required=True, help="llmx blocks whose entering streams are written, ascending, comma separated (a drafter's target_layers)")
    tap.add_argument("--output-dir", required=True, help="directory for each row's NAME.npy, [tokens, layers, hidden] float32, and report.json")
    tap.add_argument("--attention-chunk", type=int, help="queries an attention chunk takes (default: whole)")
    tap.add_argument("--top", type=int, default=8, help="top logits of each row's last position kept (default: 8)")
    tap.add_argument("--threads", type=int, default=6, help="CPU threads (default: 6)")
    args = parser.parse_args(argv)
    if args.kind == "taps":
        try:
            args.layers = [int(x) for x in args.layers.split(",")]
        except ValueError:
            parser.error("--layers must be whole numbers separated by commas")
        if args.layers[0] < 1 or any(a >= b for a, b in zip(args.layers, args.layers[1:])):
            parser.error("--layers must be ascending distinct blocks from 1")
        if not os.path.isfile(args.gguf):
            parser.error("--gguf %s is not a file" % args.gguf)
    if args.threads < 1:
        parser.error("--threads must be positive")
    if os.path.isdir(args.repo):
        parser.error("--repo must identify a Hub repository, not a local directory that bypasses revision pinning")
    for flag, value in (("--revision", args.revision), ("--gguf-revision", getattr(args, "gguf_revision", None))):
        if value is not None and not re.fullmatch(r"[0-9a-f]{40}", value):
            parser.error("%s must be a full 40-character lowercase commit SHA" % flag)
    if args.kind == "equality" and args.layers is not None and args.layers < 1:
        parser.error("--layers must be positive")
    if args.kind == "equality" and args.fp8_fixture and (args.layers or args.repo != EQUALITY_REPO or args.revision != EQUALITY_REVISION):
        parser.error("--fp8-fixture takes no --repo, --revision or --layers")
    if args.kind == "equality" and args.loop_fixture != bool(args.modeling):
        parser.error("--loop-fixture and --modeling go together")
    if args.kind == "equality" and args.loop_fixture and (args.fp8_fixture or args.layers or args.repo != EQUALITY_REPO or args.revision != EQUALITY_REVISION):
        parser.error("--loop-fixture takes no --fp8-fixture, --repo, --revision or --layers")
    if getattr(args, "attention_chunk", None) is not None and args.attention_chunk < 4:
        parser.error("--attention-chunk must be at least 4, since torch multiplies fewer rows another way")
    if args.kind == "goldens":
        if args.gguf_revision and not args.gguf_repo:
            parser.error("--gguf-revision needs --gguf-repo")
        if args.gguf is None and (args.file_exact or args.gguf_repo):
            parser.error("--file-exact and --gguf-repo need --gguf")
        if args.gguf is not None and not os.path.isfile(args.gguf):
            parser.error("--gguf %s is not a file" % args.gguf)
        args.output_dir = os.path.abspath(args.output_dir)
        if os.path.normcase(os.path.realpath(args.output_dir)) == os.path.normcase(os.path.realpath(generator.OUT_DIR)):
            parser.error("--output-dir cannot be the directory of the default fixtures")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.kind == "goldens":
        goldens(args)
        return 0
    if args.kind == "taps":
        return taps(args)
    return depth(args) if args.kind == "depth" else equality(args)


if __name__ == "__main__":
    sys.exit(main())
