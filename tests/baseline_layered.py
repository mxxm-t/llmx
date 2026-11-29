"""Optional check of llmx on the qwen35 and sensenova_loop files that the layered HF reference (tools/gen_layered_reference.py) made goldens for; no downloads.

    python -X utf8 tests/baseline_layered.py --exe build/llmx --model path/to/Qwen3.5-9B-Q4_K_M.gguf --output-dir hf-9b-review

The model's SHA-256 chooses its goldens, and the run is tests/baseline_8b.py's: 25 tokenizer cases, six rankings and four NLL cases, each scored batched and per token, with report.json and every command's output in the new directory.
A file with file-exact goldens, HF run on its own weights, is held to them first at FILE_EXACT_BOUNDS, and to its model's goldens only if they pass.
Where llmx does not run the qwen35 architecture, on a device whose backend lacks its ops, the run says so in one line and exits 0.
"""

from pathlib import Path
import sys

import baseline_8b
import baseline_qwen35
from qwen35 import REFUSALS

DATA = Path(__file__).resolve().parent / "data"
VOCAB_SIZE = 248320
MODEL_CONTEXT = 262144
# The Qwen3-0.6B Q4_K_M fixture's budget in tests/baseline.py, the same file type against its full-precision reference.
BOUNDS = {"top5_overlap": 4, "max_abs_logit": 100.0, "continuous_nll": 0.13, "window_nll": 0.25}
SCOPE = "25 tokenizer cases, six short prefill rankings and four NLL cases, each scored in batched passes and per token; not full-corpus or deep-context coverage"
UNCOMPARED = "; its quantized tensors are not compared."
# The Qwen3.6-35B-A3B Q4_K_M, whose own quantization turns over HF's top-1 of `The three primary colors are red,` (docs/ASSETS.md, The layered qwen35 reference).
# Once it has passed every check of its file-exact goldens, it is held against the checkpoint's to the top-1 of five rankings of six, every other bound unchanged, for this file's SHA-256 alone.
QWEN36_35B_A3B_Q4_K_M_QUALITY = dict(BOUNDS, top1_matches=5)
# A file against goldens made from its own weights (tools/gen_layered_reference.py goldens --file-exact) is held to the qwen35 family's file-exact bounds, since the format's loss is on both sides.
FILE_EXACT_BOUNDS = dict(baseline_qwen35.BOUNDS[baseline_qwen35.FILE_EXACT_BOUNDS], max_abs_logit=100.0)

# Each GGUF's goldens by the GGUF's SHA-256, with each golden's SHA-256 with LF line ends.
GOLDENS = {
    "cd76ec205963b3b33350093e6904d9de16c4e666fd104e1f632d25c7f15f2a13": {
        "name": "Qwen3.5-9B Q4_K_M", "data": DATA / "qwen3.5-9b",
        "fixture_sha256": {
            "baseline_tokenizer.json": "df9ab163b8e2ef0c69e6cd39ed692dd9941d7d4cc25a22c433304761596de12c",
            "baseline_logits.json": "02b8adba52a6fb354cd04a2e9c6b382c0d480922ced82243c1ffa15b3fc16903",
            "baseline_perplexity.json": "3f084ab54634182dfcdd441c42eed0ea7d3369e2c7a9747af168c1aa512a2f5f",
        },
        "bounds": BOUNDS, "vocab": VOCAB_SIZE, "context": MODEL_CONTEXT, "scope": SCOPE,
        "provenance_limit": "The GGUF's Hub repository and commit are in its goldens, and its 177 F32 tensors equal the checkpoint's under the converter's conventions" + UNCOMPARED,
    },
    "876d304664f4615db8924b421a9a88df51f29be9ce413f0bfd059e0480e8f7fe": {
        "name": "Qwen3.6-27B Q4_K_M", "data": DATA / "qwen3.6-27b",
        "fixture_sha256": {
            "baseline_tokenizer.json": "de050c21aa538331ee1b231a9ca3a893a0d74ea4e172a51e2a54e84c14473b24",
            "baseline_logits.json": "6715db5e42b2ae7386de25ec6a1b7c8fe3b9c658f6ea78afb464fdd060424ea7",
            "baseline_perplexity.json": "c014a20c804d68f3e68824df6d34ffff8e90ec66e3b62ff99fab4be59267aa36",
        },
        "bounds": BOUNDS, "vocab": VOCAB_SIZE, "context": MODEL_CONTEXT, "scope": SCOPE,
        "provenance_limit": ("The GGUF has no known Hub source; 331 of its 353 F32 tensors equal the checkpoint's under the converter's conventions, "
                             "and its other 22 ssm_a tensors differ in 28 values, each one float32 step from -exp(A_log) as torch computes it here" + UNCOMPARED),
    },
    "a8adba03e892f519579290e30f21abb1a9dbb5bfd092afecccd12a4ee670f0de": {
        "name": "Qwen3.6-35B-A3B Q4_K_M", "data": DATA / "qwen3.6-35b-a3b",
        "file_exact": {"data": DATA / "qwen3.6-35b-a3b-file-exact", "bounds": FILE_EXACT_BOUNDS, "fixture_sha256": {
            "baseline_logits.json": "6f8d22bdecba25f5fa1b5f98a68a6a8339f0ddcc7c1882bba1ccb5f126989a4a",
            "baseline_perplexity.json": "d1d7d354d86e165898a905c1e5a048c747edae3a064052083250aab0b9ce92e0",
        }},
        "fixture_sha256": {
            "baseline_tokenizer.json": "707a47df27f347923980bb34a67f4d61fcdefb885aac28458395a3d9e0ab2450",
            "baseline_logits.json": "6ad2c1e0a28e2581adb8d8fda403b55bcf70e4f44ac23f4379fa122ffac9dbdf",
            "baseline_perplexity.json": "8ae6351740ea5f9ff0f456c1484486891ac519c24647695c5fff28cb1d054d0d",
        },
        "bounds": QWEN36_35B_A3B_Q4_K_M_QUALITY, "vocab": VOCAB_SIZE, "context": MODEL_CONTEXT, "scope": SCOPE,
        "provenance_limit": ("The GGUF has no known Hub source; 289 of its 301 F32 tensors equal the checkpoint's under the converter's conventions, "
                             "every router and shared-expert gate among them, and its other 12 ssm_a tensors differ in 22 values, "
                             "each one float32 step from -exp(A_log) as torch computes it here" + UNCOMPARED),
    },
    # The BF16 file's goldens are its checkpoint's, whose BF16 tensors the file holds unchanged, so it is held to the file-exact bounds; they were frozen before llmx first ran on it.
    "489f1a439f9794a4cb3cf2eb27d82ebdce8ba3f5627f00c60dd2cca9cb6d81cd": {
        "name": "SenseNova-Loop-9B BF16", "data": DATA / "sensenova-loop-9b",
        "fixture_sha256": {
            "baseline_tokenizer.json": "a062dba19732417db571239f8c3e6aeb263133563dc58f26e27ed69828084b5e",
            "baseline_logits.json": "cfd0bba35c30e8cae52b5f2e7e372bd7670610b92e4ee9f012bd0c4d083d2d5f",
            "baseline_perplexity.json": "abc3f5d0aed1478ff074629a3845f0865aab9426d3db0756e25d792556b4b498",
        },
        # The file declares yarn factor 2 over 262144 positions, which llmx runs as a 524288-token context.
        "bounds": FILE_EXACT_BOUNDS, "vocab": VOCAB_SIZE, "context": 2 * MODEL_CONTEXT, "scope": SCOPE,
        "provenance_limit": ("The GGUF's Hub revision is not in its goldens; its 250 BF16 tensors equal the checkpoint's, 259 of its 273 compared F32 tensors equal the checkpoint's "
                             "under the converter's conventions, and its other 14 ssm_a tensors differ in 19 values, each one float32 step from -exp(A_log) as torch computes it here; "
                             "the MTP head's 7 F32 norms are not compared"),
    },
}


def main(argv=None):
    return baseline_8b.consume(argv, "Optional check of llmx on a qwen35 file against the layered HF reference's goldens; no downloads.",
                               GOLDENS.get, REFUSALS)


if __name__ == "__main__":
    sys.exit(main())
