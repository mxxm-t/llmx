"""Lets the file-exact HF reference write a sampled 512-token reply behind a 16k chat prompt (docs/PRECISION.md, The Vulkan matrix tiles at 16k).

It samples at temperature 1 with no cut-offs from HF's own cache, F32, under chunked_eager_ref.py's attention, seed by seed, and keeps the first reply that `unfit` passes.
No score of a reply is computed or printed: the choice rests on the ids alone.
Usage: python3 chat_reply.py CHUNK --config C --gguf G [G...] --prompt PROMPT.json --output-dir DIR --threads T
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import runpy
import sys
import time

import qwen4exp_file_reference as tool
import spec_decode

SCORED, SEEDS = 512, 8
GRAM, WINDOW, WINDOW_REPEATS = 8, 128, 96
INSIDE = ("<think>", "</think>")
CONTROL = 3


def repeats(ids):
    """For each id, whether the GRAM ids ending at it already stood together earlier."""
    seen, out = set(), []
    for i in range(len(ids)):
        gram = tuple(ids[max(0, i + 1 - GRAM):i + 1])
        out.append(len(gram) == GRAM and gram in seen)
        seen.add(gram)
    return out


def unfit(ids, start, tokens):
    """Why the reply from `start` on cannot be the input's scored text, or None; judged by its ids alone."""
    if len(ids) < tokens:
        return "ended early, after %d ids" % (len(ids) - start)
    marks = repeats(ids)
    if 2 * sum(marks[start:]) > tokens - start:
        return "%d of the %d scored ids are repeated" % (sum(marks[start:]), tokens - start)
    worst = max(sum(marks[i:i + WINDOW]) for i in range(start, max(start, tokens - WINDOW) + 1))
    return "%d of %d consecutive ids are repeated" % (worst, WINDOW) if worst > WINDOW_REPEATS else None


def digest(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def generate():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--gguf", required=True, nargs="+", type=Path)
    p.add_argument("--prompt", required=True, type=Path)
    p.add_argument("--prompt-limit", type=int, default=0, help="only the first ids of the prompt, for a short trial")
    p.add_argument("--reply", type=int, default=SCORED)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--threads", type=int, default=6)
    a = p.parse_args()
    prompt = json.loads(a.prompt.read_text())
    prompt = prompt[:a.prompt_limit or len(prompt)]
    tokens = len(prompt) + a.reply
    runner = tool.FileReference(a.gguf, json.loads(a.config.read_text()), tokens, 3 << 30, attention="eager", indexer_ties="record")
    torch = runner.torch
    torch.set_num_threads(a.threads)
    metadata = spec_decode.GGUF(a.gguf[0]).metadata
    value = lambda key: metadata["tokenizer.ggml." + key][1]
    names = value("tokens")[1]
    control = {i for i, kind in enumerate(value("token_type")[1]) if kind == CONTROL and names[i] not in INSIDE}
    if int(value("eos_token_id")) not in control:
        raise SystemExit("the end token is no control token")
    a.output_dir.mkdir(parents=True, exist_ok=True)

    def forward(ids, cache):
        out = runner.forward(torch.tensor([ids], dtype=torch.long), past_key_values=cache, use_cache=True, logits_to_keep=1)
        row = out.logits[0, -1].clone()
        if not torch.isfinite(row).all():
            raise SystemExit("nonfinite logits")
        return row, out.past_key_values

    begin = time.time()
    first, held = forward(prompt, None)
    print("prompt %d ids, sha256 %s, %.0f s, %d control tokens" % (len(prompt), digest(prompt), time.time() - begin, len(control)), flush=True)
    load = runner.load

    def load_once(module, prefix):
        if any(w.is_meta for w in [*module.parameters(), *module.buffers()]):
            load(module, prefix)
    runner.load, runner.release = load_once, lambda module: None
    for seed in range(SEEDS):
        generator, cache, row, ids = torch.Generator().manual_seed(seed), copy.deepcopy(held), first, list(prompt)
        while len(ids) < tokens:
            token = int(torch.multinomial(torch.softmax(row.double(), -1), 1, generator=generator))
            if token in control:
                break
            ids.append(token)
            if len(ids) < tokens:
                row, cache = forward([token], cache)
            if (len(ids) - len(prompt)) % 32 == 0:
                print("seed %d: %d ids, %.0f s, %.1f GiB" % (seed, len(ids) - len(prompt), time.time() - begin, tool.peak_gib()), flush=True)
        why = unfit(ids, len(prompt), tokens)
        (a.output_dir / ("seed%d.json" % seed)).write_text(json.dumps({"seed": seed, "prompt": len(prompt), "tokens": len(ids), "sha256": digest(ids), "unfit": why, "ids": ids}) + "\n")
        print("seed %d: %d reply ids, sha256 %s, %s" % (seed, len(ids) - len(prompt), digest(ids), why or "fit"), flush=True)
        if why is None:
            (a.output_dir / "chat.json").write_text(json.dumps(ids))
            return
    raise SystemExit("no fit reply in %d seeds" % SEEDS)


tool.main = generate
runpy.run_path(str(Path(__file__).with_name("chunked_eager_ref.py")), run_name="__main__")
