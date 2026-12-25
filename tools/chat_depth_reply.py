"""Lets the file-exact Nemochonk reference write the last reply of a 16k chat input (docs/PRECISION.md, The chat input of the 16k check).

It continues the prompt of tools/chat_depth_input.py at temperature 1 with no cut-offs, seed by seed, and takes the first reply that `unfit` passes.
No score of a reply is computed or printed: the choice rests on the ids alone.

    python tools/chat_depth_reply.py --gguf MODEL.gguf --prompt prompt.ids --output-dir reply --threads 22
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "tests"), str(Path(__file__).resolve().parent)]
import nemochonk_file_reference as file_reference
import nemochonk_reference as reference
import spec_decode

TOKENS, SCORED, SEEDS = 16384, 512, 8
GRAM, WINDOW, WINDOW_REPEATS = 8, 128, 96
INSIDE = ("[THINK]", "[/THINK]")  # control tokens the file's template writes inside a reply
CONTROL = 3
EXPERT_BYTES = 30 * 2**30


def repeats(ids):
    """For each id, whether the GRAM ids ending at it already stood together earlier."""
    seen, out = set(), []
    for i in range(len(ids)):
        gram = tuple(ids[max(0, i + 1 - GRAM):i + 1])
        out.append(len(gram) == GRAM and gram in seen)
        seen.add(gram)
    return out


def unfit(ids, start, control, tokens=TOKENS):
    """Why the reply from `start` on cannot be the input's scored text, or None; judged by its ids alone."""
    if len(ids) < tokens:
        return "ended early, after %d ids" % (len(ids) - start)
    outside = [i for i in ids[start:] if i in control]
    if outside:
        return "holds control token %d" % outside[0]
    marks = repeats(ids)
    if 2 * sum(marks[-SCORED:]) > SCORED:
        return "%d of the %d scored ids are repeated" % (sum(marks[-SCORED:]), SCORED)
    worst = max(sum(marks[i:i + WINDOW]) for i in range(start, max(start, tokens - WINDOW) + 1))
    if worst > WINDOW_REPEATS:
        return "%d of %d consecutive ids are repeated" % (worst, WINDOW)
    return None


def write_reply(draw, row, step, stop, room):
    """Up to `room` ids drawn from the logits `row` and then from `step(id)`; the stop token ends the reply and is not kept."""
    out = []
    while True:
        token = draw(row)
        if token == stop:
            return out
        out.append(token)
        if len(out) == room:
            return out
        row = step(token)


def first_fit(prompt, row, stepper, drawer, stop, control, known, keep, tokens=TOKENS):
    """The first fit seed and its ids, or (None, None); `stepper()` starts again behind the prompt and `drawer(seed)` a generator of its own."""
    for seed in range(SEEDS):
        ids = known(seed)
        if ids is None:
            ids = prompt + write_reply(drawer(seed), row, stepper(), stop, tokens - len(prompt))
        why = unfit(ids, len(prompt), control, tokens)
        keep(seed, ids, why)
        if why is None:
            return seed, ids
    return None, None


class Tensors(file_reference.FileTensors):
    """The file's tensors, whose oldest experts go once they pass EXPERT_BYTES."""
    size = 0

    def expert(self, name, e):
        new = (name, e) not in self.experts
        out = super().expert(name, e)
        if new:
            self.size += out.numel() * 2
            while self.size > EXPERT_BYTES:
                self.size -= self.experts.pop(next(iter(self.experts))).numel() * 2
        return out

    def release(self, keep=file_reference.ROOT):
        super().release(keep)
        self.size = 0


def digest(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def read_prompt(torch, model, prompt, state):
    """The caches and the last logits after the prompt, kept in `state` for the next run."""
    if not state.exists():
        caches, streams = model.cache(), model.embed(prompt)
        for b in range(model.mtp_block):
            streams = model.block(b, streams, caches[b], reference.Trace())
            model.w.release()
            print("prompt block %d of %d" % (b + 1, model.mtp_block), flush=True)
        part = state.with_suffix(".part")
        torch.save({"caches": [{k: v.clone() for k, v in c.items()} for c in caches], "logits": model.head(streams[:, -1:])[0][0].clone()}, part)
        os.replace(part, state)
    held = torch.load(state, weights_only=True)
    return held["caches"], held["logits"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gguf", required=True)
    parser.add_argument("--prompt", required=True, help="the ids tools/chat_depth_input.py wrote")
    parser.add_argument("--output-dir", required=True, help="seedN.json per reply tried, chat.ids for the one taken, and the prompt's caches, all used again by a second run")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args(argv)
    torch = reference.pinned_torch()
    torch.set_num_threads(args.threads)
    torch.set_grad_enabled(False)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    gguf = spec_decode.GGUF(args.gguf)
    value = lambda key: gguf.metadata["tokenizer.ggml." + key][1]
    names, stop = value("tokens")[1], int(value("eos_token_id"))
    control = {i for i, kind in enumerate(value("token_type")[1]) if kind == CONTROL and names[i] not in INSIDE}
    model = reference.Model(torch, file_reference.config_of_file(gguf), Tensors(torch, gguf))
    prompt = [int(i) for i in Path(args.prompt).read_text(encoding="ascii").split()]
    caches, row = read_prompt(torch, model, prompt, out / ("prompt-%s.pt" % digest(prompt)[:12]))
    print("prompt %d ids, sha256 %s, stop id %d" % (len(prompt), digest(prompt), stop), flush=True)

    def stepper():
        held, begin, count = [dict(c) for c in caches], time.time(), 0

        def step(token):
            nonlocal count
            count += 1
            if count % 50 == 0:
                print("%d ids, %.0f s" % (count, time.time() - begin), flush=True)
            return model.forward([token], held, reference.Trace())[0][0]
        return step

    def drawer(seed):
        generator = torch.Generator().manual_seed(seed)
        return lambda logits: int(torch.multinomial(torch.softmax(logits.double(), -1), 1, generator=generator))

    def known(seed):
        path = out / ("seed%d.json" % seed)
        ids = json.loads(path.read_text(encoding="ascii"))["ids"] if path.exists() else None
        if ids is not None and ids[:len(prompt)] != prompt:
            raise SystemExit("%s continues another prompt" % path)
        return ids

    def keep(seed, ids, why):
        record = {"seed": seed, "prompt": len(prompt), "tokens": len(ids), "sha256": digest(ids), "unfit": why, "ids": ids}
        (out / ("seed%d.json" % seed)).write_text(json.dumps(record) + "\n", encoding="ascii")
        print("seed %d: %d reply ids, sha256 %s, %s" % (seed, len(ids) - len(prompt), record["sha256"], why or "fit"), flush=True)

    seed, ids = first_fit(prompt, row, stepper, drawer, stop, control, known, keep)
    if seed is None:
        print("no fit reply in %d seeds" % SEEDS)
        return 1
    (out / "chat.ids").write_text(" ".join(map(str, ids)) + "\n", encoding="ascii")
    return 0


if __name__ == "__main__":
    sys.exit(main())
