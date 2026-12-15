"""The tiny sensenova_loop fixture held to HF's Qwen3_5ForCausalLM run through modeling_sensenova_loop.py's loop and routers (docs/SENSENOVA.md, 4. Correctness).

The fixture of tests/fixture_sensenova_loop.py is written from the committed golden's seed, its weights and file held to the reference's SHA-256.
`llmx logits` reads the golden's sequence through --then-ids, every position's logits within 2e-5 of HF's and each NLL within 1e-5, whole at four lengths, token by token, at ubatch 1, 3 and 16 and at one and three threads.
Greedy `generate` after the golden's prompt gives HF's ids, and no greedy pick of the golden sits within its margin floor of a tie.
"""
import hashlib
import json
import os
import re
import tempfile

import common
import fixture_sensenova_loop

GOLDEN = os.path.join(common.ROOT, "tests", "data", "sensenova_loop_reference.json")
F32 = common.F32_SIDES
LOGIT_BOUND = common.F32_HF_LOGIT_BOUND
NLL_BOUND = common.F32_HF_NLL_BOUND


def run():
    if common.tensor_width_skip("sensenova-loop") or common.f32_cache_skip("sensenova-loop"):
        return common.SKIPPED
    with open(GOLDEN, encoding="utf-8") as f:
        document = json.load(f)
    golden = document["fixture"]
    assert golden["hf_config"] == fixture_sensenova_loop.hf_config(), "sensenova_loop: the golden's config is not the fixture's"
    assert golden["greedy_margin"] >= document["margin_floor"], "sensenova_loop: a greedy pick sits %.3g from a tie" % golden["greedy_margin"]
    with tempfile.TemporaryDirectory(prefix="llmx_sensenova_loop_") as directory:
        state = fixture_sensenova_loop.make_state(golden["seed"])
        assert fixture_sensenova_loop.state_sha256(state) == golden["state_sha256"], "sensenova_loop: the weights are not the reference's"
        path = str(fixture_sensenova_loop.write_sensenova_loop(os.path.join(directory, "tiny-sensenova-loop.gguf"), state))
        with open(path, "rb") as f:
            assert hashlib.sha256(f.read()).hexdigest() == golden["file_sha256"], "sensenova_loop: the file is not the reference's"
        sequence = golden["sequence"]
        runs = [("whole %d" % n, sequence[:n], []) for n in sorted({1, 2, len(sequence) // 2, len(sequence)})]
        runs += [("decode", sequence, ["--per-token"]), ("ubatch 1", sequence, ["--ubatch", "1"]), ("ubatch 3", sequence, ["--ubatch", "3"]),
                 ("ubatch 16", sequence, ["--ubatch", "16"]), ("threads 1", sequence, ["--threads", "1"]), ("threads 3", sequence, ["--threads", "3"])]
        worst, whole = [0.0, 0.0], None
        for label, ids, flags in runs:
            got = common.sequence_rows("sensenova_loop", path, directory, ids, fixture_sensenova_loop.VOCAB, flags)
            if len(ids) == len(sequence) and not flags:
                whole = got
            worst = [max(a, b) for a, b in zip(worst, common.held_to_golden("sensenova_loop", label, got, golden))]
        mean = sum(common.nll(whole[t], sequence[t + 1]) for t in range(len(sequence) - 1)) / (len(sequence) - 1)
        assert abs(mean - golden["mean_nll"]) <= NLL_BOUND, "sensenova_loop: mean NLL %.9f against HF's %.9f" % (mean, golden["mean_nll"])
        p = common.run_process(["generate", path, golden["prompt"], "-n", str(len(golden["greedy"])), "--temp", "0", "--ignore-eos", "--verbose"] + F32)
        assert p.returncode == 0, "sensenova_loop: generate failed: %s" % p.stderr.decode("utf-8", "replace")
        line = re.search(rb"^ids:(.*)$", common.cli_stdout(p.stdout), re.M)
        ids = [int(i) for i in line[1].replace(b",", b" ").split()]
        assert ids == golden["greedy"], "sensenova_loop: greedy ids %s, HF's %s" % (ids, golden["greedy"])
    print("sensenova_loop: %d runs from 1 to %d tokens over %d visits, every logit within %.3g of HF's (bound %g), each target's NLL within %.3g (bound %g), "
          "mean NLL %.9f against %.9f, %d greedy ids HF's, no pick nearer a tie than %.3g"
          % (len(runs), len(sequence), len(fixture_sensenova_loop.visits()), worst[0], LOGIT_BOUND, worst[1], NLL_BOUND, mean, golden["mean_nll"], len(ids), golden["greedy_margin"]))
    return True
