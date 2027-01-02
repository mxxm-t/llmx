import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from baseline_8b import file_sha256
import baseline_qwen35
import vision
import common
from common import run as cli

# Correctness baseline: llmx against golden fixtures generated once from the HF reference (tools/gen_baseline.py); with f32.py it is the suite's external ground truth.
# It needs a real model, so it skips when none is present; point it at one with LLMX_BASELINE_GGUF, or let it find the fixture model in the HF cache.

HERE = os.path.dirname(os.path.abspath(__file__))
GOLDEN = os.path.join(HERE, "data", "baseline_tokenizer.json")


GOLDEN_LOGITS = os.path.join(HERE, "data", "baseline_logits.json")
GOLDEN_PPL = os.path.join(HERE, "data", "baseline_perplexity.json")

# The fixture models are pinned in tests/data/fixtures.json: family, repo, revision, file, SHA-256 and size, "gate" for the models the logit/PPL gates check, "hosted" for those the hosted HF job downloads.
# A family has its own goldens, vocabulary and context (qwen3 here, qwen35 in tests/baseline_qwen35.py), and tools/fetch_test_models.py downloads the gate's models (docs/CI.md, docs/ASSETS.md).
FIXTURES = os.path.join(HERE, "data", "fixtures.json")

# Each model's bounds against the full-precision reference: the top-5 overlap it reaches, measured per model since coarser quantization reorders more of the tail, and its NLL deltas (docs/ASSETS.md).
BOUNDS = {
    "Qwen3-0.6B-Q8_0.gguf": {"top5_overlap": 5, "continuous_nll": 0.01, "window_nll": 0.02},
    # F16 matrices beside Q8_0 keep the Q8_0 fixture's approved bounds.
    "Qwen3-0.6B-UD-Q8_K_XL.gguf": {"top5_overlap": 5, "continuous_nll": 0.01, "window_nll": 0.02},
    # Subnormal f16 scales: its token_embd is Q6_K with a subnormal super-block scale, which the Q8_0 fixture almost never has.
    "Qwen3-0.6B-Q4_0.gguf": {"top5_overlap": 4, "continuous_nll": 0.16, "window_nll": 0.20},
    # 168 Q5_K, 29 Q6_K and 113 F32 tensors: the K-quant path in every matmul and the Q6_K head, on both backends.
    "Qwen3-0.6B-Q5_K_M.gguf": {"top5_overlap": 4, "continuous_nll": 0.05, "window_nll": 0.16},
    # 168 Q4_K, 29 Q6_K and 113 F32 tensors: the most common download's type in every matmul, from the Q4_0 file's repo and revision.
    "Qwen3-0.6B-Q4_K_M.gguf": {"top5_overlap": 4, "continuous_nll": 0.13, "window_nll": 0.25},
}

with io.open(FIXTURES, encoding="utf-8") as f:
    PINNED = json.load(f)
# Each model is pinned once in a family with goldens, and every gate model needs bounds, and only those.
assert len({(spec["repo"], spec["file"]) for spec in PINNED}) == len(PINNED), "tests/data/fixtures.json pins a file twice"
assert all(spec["family"] in ("qwen3", "qwen35", "vision") for spec in PINNED), "tests/data/fixtures.json names a family without goldens"
# A vision encoder's gate file is checked by tests/vision.py against the file-exact goldens it names.
assert all((spec["repo"], spec["file"]) in vision.FILE_EXACT for spec in PINNED if spec["gate"] and spec["family"] == "vision"), "tests/data/fixtures.json gates a vision encoder without goldens in tests/vision.py"
GATE_FILES = sorted(spec["file"] for spec in PINNED if spec["gate"] and spec["family"] == "qwen3")
assert GATE_FILES == sorted(BOUNDS), "tests/data/fixtures.json gates %s, but tests/baseline.py bounds %s" % (GATE_FILES, sorted(BOUNDS))
assert all(baseline_qwen35.bounds_for(spec) for spec in PINNED if spec["gate"] and spec["family"] == "qwen35"), "tests/data/fixtures.json gates a qwen35 model without bounds in tests/baseline_qwen35.py"
# The hosted HF job downloads and requires every gate model, so a model it is to leave out joins the gate only with a change that lets the job leave it out.
assert all(spec["hosted"] for spec in PINNED if spec["gate"]), "tests/data/fixtures.json gates a model the hosted HF job does not download"
BASELINE_MODELS = [dict(spec, **BOUNDS[spec["file"]]) for spec in PINNED if spec["gate"] and spec["family"] == "qwen3"]

# A correct next-token logit for these models sits around 15-25.
# Gross corruption blows this up (the reintroduced f16 bug gave 582), so a magnitude bound catches whole classes of damage that a ranking check can miss.
MAX_PLAUSIBLE_LOGIT = 100.0
# The fixture models share the vocabulary and the trained context that the outputs are checked against.
VOCAB_SIZE = 151936
MODEL_CONTEXT = 40960


def run_logits():
    """Compare llmx's next-token ranking against a FULL-PRECISION reference, on each fixture model on disk (check_model_logits).

    llmx runs a quantized GGUF while the golden comes from the fp32 model, so logit VALUES differ by quantization error and comparing them directly is meaningless.
    What is stable is the ranking, plus a magnitude sanity bound:

      - top-1 must match, on every model.
      - top-5 SET overlap must reach the per-model bound above; a swap at the 5th place counts as agreement when the reference puts both tokens within 0.1 logits of its 5th value, or when the reference's 5th and 6th trade places and llmx's own logits for them are within 0.1 (common.top5_overlap).
      - exact top-5 ORDER is deliberately NOT required: it legitimately differs when two tokens sit within about 0.01 logits of each other, far below quantization noise.
        Requiring it would flag correct behaviour.

    The output must also be well formed, as common.check_logits defines it for this gate and the 8B one.
    """
    with io.open(GOLDEN_LOGITS, encoding="utf-8") as f:
        doc = json.load(f)

    ran = 0
    for spec in BASELINE_MODELS:
        model = find_fixture(spec)
        if not model:
            continue
        ran += 1
        if check_model_logits(doc, model, spec) is False:
            return False

    if ran == 0:
        print("baseline-logits: SKIP - no fixture model on disk")
        return common.SKIPPED
    return True


def check_model_logits(doc, model, spec, name="baseline-logits"):
    """`llmx logits` on `model` against the cases of the logit golden `doc` at the bounds in `spec`.
    Top-1 must agree on every case unless the file's spec names an approved aggregate count.
    True within those bounds, False after printing failures, and None when the configured device has no kernel for the model."""
    bounds = dict(spec, max_abs_logit=MAX_PLAUSIBLE_LOGIT)
    failures, ordered, top1, worst = [], 0, 0, 0.0
    required_top1 = spec.get("top1_matches", len(doc["cases"]))
    for case in doc["cases"]:
        rc, out = cli(["logits", model, case["text"], "--top", "10"])
        if common.device_lacks_kernel(rc, out):
            print("%s[%s]: SKIP - %s has no kernel for this model's matrices"
                  % (name, spec["file"], os.environ["LLMX_DEVICE"]))
            return None
        if rc != 0:
            failures.append((case["text"], "exit %d" % rc))
            continue
        try:
            ids = common.check_logits(out, case, VOCAB_SIZE, bounds,
                                      require_top1=required_top1 == len(doc["cases"]))["top_ids"]
        except ValueError as error:
            failures.append((case["text"], str(error)))
            continue
        top1 += ids[0] == case["top_ids"][0]
        # The largest logit difference on an id both top-10 lists hold, against the golden's 4 decimals.
        got = dict(zip(ids, common.parse_logits(out)[1]))
        worst = max([worst] + [abs(got[i] - v) for i, v in zip(case["top_ids"], case["top_logits"]) if i in got])
        if ids[:5] == case["top_ids"][:5]:
            ordered += 1

    n = len(doc["cases"])
    if top1 < required_top1 and not failures:
        print("%s[%s]: top-1 %d/%d below required %d/%d" % (name, spec["file"], top1, n, required_top1, n))
        return False
    if failures:
        print("%s[%s]: %d/%d prompts agree, %d differ:"
              % (name, spec["file"], n - len(failures), n, len(failures)))
        for text, why in failures:
            print("    %s" % text.encode("unicode_escape").decode("ascii")[:60])
            print("      %s" % why)
        return False
    print("%s[%s]: top-1 %d/%d, top-5 set >=%d %d/%d, exact order %d/%d, max top-10 logit error %.5f  [ok]"
          % (name, spec["file"], top1, n, spec["top5_overlap"], n, n, ordered, n, worst))
    return True


def ppl_excerpt(doc, directory):
    """The perplexity golden's text written to a file in `directory`, once the golden is checked to hold together."""
    raw = doc["text"].encode("utf-8")
    assert hashlib.sha256(raw).hexdigest() == doc["text_sha256"], "PPL fixture text changed"
    assert len(doc["token_ids"]) == doc["n_tokens"] == doc["n_scored"] + 1
    assert math.isfinite(doc["mean_nll"]) and math.isfinite(doc["perplexity"])
    assert math.isclose(math.exp(doc["mean_nll"]), doc["perplexity"], rel_tol=1e-12)
    path = os.path.join(directory, "excerpt.txt")
    with open(path, "wb") as f:
        f.write(raw)
    return path


def run_perplexity():
    with io.open(GOLDEN_PPL, encoding="utf-8") as f:
        doc = json.load(f)
    with tempfile.TemporaryDirectory(prefix="llmx_ppl_") as directory:
        path = ppl_excerpt(doc, directory)
        ran = 0
        for spec in BASELINE_MODELS:
            model = find_fixture(spec)
            if not model:
                print("baseline-ppl[%s]: SKIP - fixture model not on disk" % spec["file"])
                continue
            ran += 1
            check_model_ppl(doc, path, model, spec)
    return True if ran else common.SKIPPED


def check_model_ppl(doc, path, model, spec, name="baseline-ppl", model_context=MODEL_CONTEXT):
    """`llmx perplexity` on `model` over the text in the file `path` against every case of the perplexity golden `doc`, batched and per token, at the bounds in `spec`.
    The first case out of bounds raises AssertionError; None when the configured device has no kernel for the model."""
    rc, out = cli(["tokenize", model, doc["text"]])
    assert rc == 0 and common.parse_ids(out) == doc["token_ids"], "PPL token IDs differ from HF"
    for case, mode in ((case, mode) for case in common.ppl_cases(doc) for mode in common.PPL_MODES):
        rc, out = cli(common.ppl_command(model, path, case, mode))
        if common.device_lacks_kernel(rc, out):
            print("%s[%s]: SKIP - %s has no kernel for this model's matrices"
                  % (name, spec["file"], os.environ["LLMX_DEVICE"]))
            return None
        assert rc == 0, "perplexity failed (exit %d): %s" % (rc, out)
        try:
            result = common.check_ppl(out, case, doc["n_tokens"], model_context, spec)
        except ValueError as error:
            raise AssertionError("%s context %d %s: %s: %s"
                                 % (spec["file"], case["context_size"], mode, error, out)) from error
        print("%s[%s c=%d chunks=%d %s]: PPL %.4f vs HF %.4f, NLL delta %.6f <= %.3f  [ok]"
              % (name, spec["file"], case["context_size"], case["chunks"], mode, result["perplexity"],
                 case["perplexity"], result["absolute_nll_delta"], result["bound"]))
    return True


# On an MI50 under RADV a prompt below 32 tokens (Q8_0) or 40 (Q4_K, Q5_K, Q6_K) runs the row kernels for inputs narrower than 4096, at as many input rows a call as the micro-batch holds.
# For wider inputs or on another device the tile may take it, which each line's record shows.
SHORT_WINDOW = 32


def check_short_windows(doc, path, model, spec, model_context):
    """The cases of the file-exact perplexity golden `doc` whose windows are shorter than SHORT_WINDOW, at micro-batches of 1 to 4 tokens and the bounds in `spec`, each naming the kernel plan rows its run took and the matmul kernels it launched.
    Raises AssertionError out of bounds; returns the runs checked, 0 for goldens made without such windows."""
    ran = 0
    for case, ubatch in ((case, ubatch) for case in doc["chunk_cases"] if case["context_size"] < SHORT_WINDOW for ubatch in range(1, 5)):
        p = common.run_process(common.ppl_command(model, path, case, "batched", ubatch), text=True)
        where = "%s context %d ubatch %d" % (spec["file"], case["context_size"], ubatch)
        assert p.returncode == 0, "%s: perplexity failed (exit %d): %s" % (where, p.returncode, p.stdout + p.stderr)
        try:
            result = common.check_ppl(p.stdout, case, doc["n_tokens"], model_context, spec)
        except ValueError as error:
            raise AssertionError("%s: %s: %s" % (where, error, p.stdout)) from error
        record = common.matrix_paths(p.stderr)
        took = [" ".join("%s x%d" % item for item in sorted(device["took"].items())) or "none" for device in record.get("kernels", [])]
        ran_kernels = sorted({name.split()[-1] for device in record.get("kernels", []) for part in ("launches", "unplanned") for name in device.get(part, {}) if "matmul" in name})
        print("file-exact-ppl[%s c=%d ubatch=%d]: NLL delta %.6f <= %.3f, paths %s, plan rows %s, matmul kernels %s  [ok]"
              % (spec["file"], case["context_size"], ubatch, result["absolute_nll_delta"], result["bound"], json.dumps(record["devices"]), "; ".join(took) or "not recorded", " ".join(ran_kernels) or "not recorded"))
        ran += 1
    return ran


# A file against its file-exact goldens (tools/gen_baseline.py file-exact), HF run on that file's own weights as tests/spec_decode.py decodes them, is held to the Q8_0 fixture's bounds whatever its type.
# The format's loss is on both sides, so what is left to bound is llmx's arithmetic.
FILE_EXACT_BOUNDS = dict(BOUNDS["Qwen3-0.6B-Q8_0.gguf"])


# The pinned goldens were made from Qwen/Qwen3-0.6B at this revision in float32, so its directory is held to them as a file-exact file is; its one weight file's SHA-256 names it.
REFERENCE_DIRECTORY = {"repo": "Qwen/Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca",
                       "model.safetensors": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}


def run_directory(model):
    """The reference's Hugging Face directory `model` against the pinned logit and perplexity goldens, at the file-exact bounds."""
    docs = []
    for path in (GOLDEN_LOGITS, GOLDEN_PPL):
        with io.open(path, encoding="utf-8") as f:
            docs.append(json.load(f))
    assert docs[1]["reference_revision"] == REFERENCE_DIRECTORY["revision"], "the perplexity golden's revision is not the reference directory's"
    sha256 = file_sha256(Path(model) / "model.safetensors")
    assert sha256 == REFERENCE_DIRECTORY["model.safetensors"], ("%s is not %s at %s: model.safetensors has SHA-256 %s"
                                                                % (model, REFERENCE_DIRECTORY["repo"], REFERENCE_DIRECTORY["revision"], sha256))
    with io.open(os.path.join(model, "config.json"), encoding="utf-8") as f:
        model_context = json.load(f)["max_position_embeddings"]
    return check_exact(docs, model, os.path.basename(os.path.normpath(model)), model_context)


def run_file_exact(directory, model, checkpoint=None):
    """`model` against the logit and perplexity goldens in `directory`, which must have been made from this very file.
    With `checkpoint`, that directory runs in its place, its values being the file's exactly (an FP8 directory and its F32 twin)."""
    docs = []
    for name in ("baseline_logits.json", "baseline_perplexity.json"):
        with io.open(os.path.join(directory, name), encoding="utf-8") as f:
            docs.append(json.load(f))
    sha256 = file_sha256(Path(model))
    for doc in docs:
        assert "weights" in doc, "%s holds goldens that are not file-exact" % directory
        assert "activation_rounding" not in doc, "%s holds an HF control with rounded inputs, not goldens" % directory
        assert doc["weights"]["sha256"] == sha256, ("the goldens in %s were made from %s with SHA-256 %s, not from %s"
                                                    % (directory, doc["weights"]["file"], doc["weights"]["sha256"], model))
    import spec_decode
    file = spec_decode.GGUF(model)
    architecture = file.value("general.architecture")
    # Qwen3's reader defaults an omitted trained context to 4096; pinned baseline files use MODEL_CONTEXT.
    model_context = file.value(str(architecture) + ".context_length", 4096 if architecture in ("qwen3", "qwen3moe") else None)
    assert type(model_context) is int and model_context > 0, "file-exact GGUF needs a positive integer context_length"
    run = checkpoint or model
    return check_exact(docs, run, os.path.basename(os.path.normpath(run)), model_context)


def check_exact(docs, model, label, model_context):
    """`model` against the logit and perplexity goldens `docs` made from its own weights, at the file-exact bounds.
    A device with no kernel for the model fails the run rather than skipping it, since the run was asked for this one model there."""
    spec = dict(FILE_EXACT_BOUNDS, file=label)
    logits, ppl = docs
    checked = check_model_logits(logits, model, spec, "file-exact-logits")
    if checked:
        with tempfile.TemporaryDirectory(prefix="llmx_ppl_") as temporary:
            excerpt = ppl_excerpt(ppl, temporary)
            checked = check_model_ppl(ppl, excerpt, model, spec, "file-exact-ppl", model_context)
            if checked and not check_short_windows(ppl, excerpt, model, spec, model_context):
                print("file-exact-ppl[%s]: the goldens hold no window below %d tokens, so the row kernels of several input rows are not checked" % (label, SHORT_WINDOW))
    if checked is None:
        print("file-exact[%s]: FAIL - %s has no kernel for this model's matrices, which fails a file-exact run"
              % (spec["file"], os.environ["LLMX_DEVICE"]))
    return bool(checked)


def find_fixture(spec):
    override = os.environ.get("LLMX_BASELINE_GGUF")
    if override:
        name = os.path.basename(override)
        assert name in {s["file"] for s in BASELINE_MODELS}, (
            "LLMX_BASELINE_GGUF must retain the fixture filename to select its quantization bounds")
        if name != spec["file"]:
            return None
    return find_model(spec)


def snapshot_path(repo, revision, file):
    """Where the HF cache keeps `file` of `repo` at `revision`, which is where tools/fetch_test_models.py writes it."""
    return Path.home() / ".cache" / "huggingface" / "hub" / ("models--" + repo.replace("/", "--")) / "snapshots" / revision / file


def pinned_fixture(file, repo=None):
    """The entry of tests/data/fixtures.json that pins `file` of `repo`, or None; a name two repos share needs the repo."""
    found = [spec for spec in PINNED if spec["file"] == file and repo in (None, spec["repo"])]
    if len(found) > 1:
        raise ValueError("%s is pinned in %s; name the repo" % (file, ", ".join(spec["repo"] for spec in found)))
    return found[0] if found else None


def find_model(spec):
    """The model LLMX_BASELINE_GGUF names when it is set, otherwise the pinned snapshot of the BASELINE_MODELS entry `spec`; None when that file is absent."""
    env = os.environ.get("LLMX_BASELINE_GGUF")
    if env:
        return env if os.path.exists(env) else None
    path = snapshot_path(spec["repo"], spec["revision"], spec["file"])
    return str(path) if path.exists() else None


def missing_gate_models():
    """The gate models of every family that a run finds no file for, which a run that requires the baseline refuses."""
    others = [spec for spec in PINNED if spec["gate"] and spec["family"] in ("qwen35", "vision")]
    return ([spec["file"] for spec in BASELINE_MODELS if not find_fixture(spec)] +
            [spec["file"] for spec in others if not snapshot_path(spec["repo"], spec["revision"], spec["file"]).exists()])


def run():
    """Each part in turn, stopping at the first failure; SKIP when no part compared anything."""
    parts = []
    for part in (run_tokenizer, run_logits, run_perplexity, baseline_qwen35.run_hosted):
        ok = part()
        if not ok:
            return ok
        parts.append(ok)
    return common.SKIPPED if all(ok == common.SKIPPED for ok in parts) else True


def run_tokenizer():
    with io.open(GOLDEN, encoding="utf-8") as f:
        doc = json.load(f)

    # The golden names its model by repository and file, and the entry for that file in BASELINE_MODELS pins its revision.
    spec = next((s for s in BASELINE_MODELS if s["repo"] == doc["gguf_repo"] and s["file"] == doc["gguf_file"]), None)
    assert spec, "the tokenizer golden's model %s is not a pinned fixture" % doc["gguf_file"]
    model = find_model(spec)
    if not model:
        print("baseline: SKIP - no fixture model on disk (%s). "
              "Set LLMX_BASELINE_GGUF or `python tools/gen_baseline.py` deps."
              % doc["gguf_file"])
        return common.SKIPPED

    failures = common.tokenize_failures(model, doc["cases"])
    n = len(doc["cases"])
    if failures:
        print("baseline: %d/%d cases MATCH the HF reference, %d differ:"
              % (n - len(failures), n, len(failures)))
        for text, want, got in failures:
            print("    text : '%s'" % text)
            print("    want : %s" % want)
            print("    got  : %s" % got)
        return False

    print("baseline: tokenizer %d/%d cases match the HF reference (%s)  [ok]"
          % (n, n, doc["tokenizer_repo"]))
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description="The real-model HF checks on the pinned fixture models, one file against its file-exact goldens, or the reference's own directory against the pinned goldens.")
    parser.add_argument("--exe", default=common.EXE, help="path to the built llmx executable")
    parser.add_argument("--device", help="run the commands that take --device on this device, e.g. vulkan:0")
    parser.add_argument("--file-exact", metavar="DIR", help="the goldens tools/gen_baseline.py file-exact wrote for --model")
    parser.add_argument("--model", help="with --file-exact, the GGUF file those goldens were made from")
    parser.add_argument("--checkpoint", help="with --file-exact, a Hugging Face directory whose weights are --model's values exactly, run in its place")
    parser.add_argument("--directory", help="the Hugging Face directory of Qwen/Qwen3-0.6B at the goldens' revision, held to the pinned goldens")
    args = parser.parse_args(argv)
    if bool(args.file_exact) != bool(args.model):
        parser.error("--file-exact and --model go together")
    if args.checkpoint and not args.file_exact:
        parser.error("--checkpoint goes with --file-exact")
    if args.directory and args.file_exact:
        parser.error("--directory runs alone")
    common.EXE = os.path.abspath(args.exe)
    common.exe_path()
    if args.device:
        os.environ["LLMX_DEVICE"] = args.device
    if args.directory:
        return 0 if run_directory(args.directory) else 1
    return 0 if (run_file_exact(args.file_exact, args.model, args.checkpoint) if args.file_exact else run()) else 1


if __name__ == "__main__":
    sys.exit(main())
