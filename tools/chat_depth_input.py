"""Makes the prompt of the 16k depth check's chat input for any model with a chat template (docs/PRECISION.md, The chat input of the 16k check).

The text is English threads of OpenAssistant's oasst2, rendered as one conversation through the file's own chat template and cut at its last assistant header.
The reference writes the reply after it (tools/chat_depth_reply.py). Linux only: the whole text goes to the tokenizer as one argument, longer than Windows takes.

    python tools/chat_depth_input.py --trees 2023-11-05_oasst2_ready.trees.jsonl.gz --gguf MODEL.gguf --exe llmx --output prompt.ids
"""
import argparse
import gzip
import hashlib
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests"))
import spec_decode

TREES_SHA256 = "7a886a16ccfc1173c4f00a6897523e3c95b2785a86ee44a18a98f4f2807ee29b"
TOKENS, SCORED, LEAD = 16384, 513, 128
FINAL = 900  # the least length of the last thread's own reply, whose place the reference's reply takes
STRIDE = 1000  # the threads between two candidates' starts, so that they share no text


def thread(tree):
    """The path of best-ranked replies from the root to its last assistant reply, or None for a thread that is not whole English conversation."""
    out, node = [], tree["prompt"]
    while node:
        if node["lang"] != "en" or node.get("deleted") or node.get("synthetic") or not node["text"].strip():
            break
        out.append({"role": "user" if node["role"] == "prompter" else "assistant", "content": node["text"].strip()})
        replies = [r for r in node["replies"] if not r.get("deleted")]
        node = min(replies, key=lambda r: (r["rank"] if r.get("rank") is not None else 99, r["message_id"])) if replies else None
    if out and out[-1]["role"] == "user":
        out.pop()
    return out or None


def threads(path):
    """Every usable thread as (tree id, messages), in the order of the SHA-256 of its id."""
    with open(path, "rb") as f:
        if hashlib.sha256(f.read()).hexdigest() != TREES_SHA256:
            raise SystemExit("%s is not the pinned oasst2 file" % path)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        found = [(t["message_tree_id"], thread(t)) for t in map(json.loads, f) if t["tree_state"] == "ready_for_export"]
    return sorted(((i, m) for i, m in found if m), key=lambda x: hashlib.sha256(x[0].encode()).hexdigest())


class Renderer:
    """The file's chat template and llmx's tokenizer on the file; the ids are only an input, which llmx and the reference both read."""

    def __init__(self, gguf, exe):
        import jinja2
        import jinja2.ext
        import jinja2.sandbox

        class Generation(jinja2.ext.Extension):
            """`{% generation %}` marks the assistant's text for training masks and renders its body as it stands, in a scope of its own, as Transformers does."""
            tags = {"generation"}

            def parse(self, parser):
                line = next(parser.stream).lineno
                return jinja2.nodes.Scope(parser.parse_statements(["name:endgeneration"], drop_needle=True), lineno=line)
        meta = spec_decode.GGUF(gguf).metadata
        env = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[Generation, "jinja2.ext.loopcontrols"])
        env.filters["tojson"] = lambda x, **_: json.dumps(x, ensure_ascii=False)
        self.gguf, self.exe, self.template = gguf, exe, env.from_string(meta["tokenizer.chat_template"][1])
        token = lambda key: meta["tokenizer.ggml.tokens"][1][1][meta[key][1]] if key in meta else ""
        self.bos, self.eos = token("tokenizer.ggml.bos_token_id"), token("tokenizer.ggml.eos_token_id")

    def text(self, messages):
        return self.template.render(messages=messages, bos_token=self.bos, eos_token=self.eos, add_generation_prompt=False)

    def ids(self, text):
        run = subprocess.run([self.exe, "tokenize", self.gguf, text], capture_output=True, text=True, encoding="utf-8", check=True)
        return [int(i) for i in run.stdout.replace(",", " ").split()]


def build(render, found, candidate):
    """The ids up to the last assistant header and the threads taken."""
    order = found[candidate * STRIDE:]
    final = next(i for i, (_, m) in enumerate(order) if len(m[-1]["content"]) > 3 * FINAL and "```" not in m[-1]["content"] and len(render.ids(m[-1]["content"])) >= FINAL)
    last = order[final]
    size = len(render.ids(last[1][-1]["content"]))
    taken, messages = [], []

    def start(body):
        """Where the last reply starts behind these messages: the render's ids up to its text."""
        text = render.text(body + last[1])
        return len(render.ids(text[:text.rindex(last[1][-1]["content"])]))

    at = start([])
    for i, (tree, body) in enumerate(order):
        if at >= TOKENS - size:
            break
        guess = sum(len(m["content"]) for m in body) // 6
        if i == final or at + guess > TOKENS - SCORED - LEAD:
            continue
        there = start(messages + body)
        if there <= TOKENS - SCORED - LEAD:
            messages, at = messages + body, there
            taken.append(tree)
    ids = render.ids(render.text(messages + last[1]))[:TOKENS]
    if at < TOKENS - size or len(ids) != TOKENS or at > TOKENS - SCORED - LEAD:
        raise SystemExit("the threads do not fill %d ids" % TOKENS)
    return ids[:at], taken + [last[0]]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trees", required=True, help="oasst2's 2023-11-05_oasst2_ready.trees.jsonl.gz")
    parser.add_argument("--gguf", required=True, help="the model file, of which only the header is read")
    parser.add_argument("--exe", required=True, help="the llmx that tokenizes")
    parser.add_argument("--candidate", type=int, choices=(0, 1), default=0, help="the next text, for a model whose reference finds the first one unfit")
    parser.add_argument("--output", required=True, help="the ids as text; what they were made from goes to OUTPUT.json")
    args = parser.parse_args(argv)
    ids, trees = build(Renderer(args.gguf, args.exe), threads(args.trees), args.candidate)
    with open(args.output, "w", encoding="ascii", newline="\n") as f:
        f.write(" ".join(map(str, ids)) + "\n")
    record = {"tokens": len(ids), "sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(), "candidate": args.candidate, "trees_sha256": TREES_SHA256, "trees": trees}
    with open(args.output + ".json", "w", encoding="ascii", newline="\n") as f:
        json.dump(record, f, indent=1)
        f.write("\n")
    print(json.dumps({k: v for k, v in record.items() if k != "trees"}), len(trees), "threads")


if __name__ == "__main__":
    main()
