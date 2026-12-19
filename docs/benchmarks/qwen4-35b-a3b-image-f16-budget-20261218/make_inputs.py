"""Builds each image's input ids with HF's tokenizer, chat template and processor: one user turn of the image and its first question, then the three answers and the two later questions as a conversation, the image pad expanded to the processor's merged rows.
usage: make_inputs.py TOKENIZER_DIR IMAGE_DIR QA_JSON OUTDIR
For each image NAME it writes NAME.ids (every id), NAME.rest (the ids after the first turn's prompt, which `llmx logits --chat --then-ids` appends) and inputs.json (the first question, the prompt's length, the first scored row and hashes).
The first turn's prompt must be a prefix of the whole conversation's render, so llmx's `--chat` prompt and `--then-ids` give exactly these ids.
"""
import hashlib
import json
import os
import sys

sys.path.insert(0, "/w/tools")
sys.path.insert(0, "/w/tests")
import vision_reference
from transformers import AutoTokenizer
from transformers.image_utils import load_image

tok_dir, image_dir, qa_path, out = sys.argv[1:5]
tok = AutoTokenizer.from_pretrained(tok_dir)
pad = tok.convert_tokens_to_ids("<|image_pad|>")
qa = json.load(open(qa_path, encoding="utf-8"))
files = {os.path.splitext(f)[0]: f for f in os.listdir(image_dir)}


def ids_of(messages, generation):
    ids = tok.apply_chat_template(messages, add_generation_prompt=generation, tokenize=True)
    return list(ids["input_ids"] if hasattr(ids, "keys") else ids)


inputs = {}
for name in sorted(qa):
    turns = qa[name]
    image = os.path.join(image_dir, files[name])
    first = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": turns[0][0]}]}]
    whole = []
    for i, (q, a) in enumerate(turns):
        whole.append({"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}] if i == 0 else q})
        whole.append({"role": "assistant", "content": a})
    prompt, full = ids_of(first, True), ids_of(whole, False)
    if full[:len(prompt)] != prompt:
        raise SystemExit("%s: the first turn's prompt is not a prefix of the conversation:\n%r\n%r" % (
            name, tok.decode(prompt), tok.decode(full[:len(prompt) + 8])))
    feat = vision_reference.processor(vision_reference.MIN_PIXELS, vision_reference.MAX_PIXELS)(images=[load_image(image)], return_tensors="pt")
    t, h, w = [int(v) for v in feat["image_grid_thw"][0]]
    rows = t * h * w // 4
    assert full.count(pad) == 1, name
    at = full.index(pad)
    ids = full[:at] + [pad] * rows + full[at + 1:]
    rest = full[len(prompt):]
    with open(os.path.join(out, name + ".ids"), "w") as f:
        f.write(" ".join(map(str, ids)) + "\n")
    with open(os.path.join(out, name + ".rest"), "w") as f:
        f.write(" ".join(map(str, rest)) + "\n")
    inputs[name] = {"image": files[name], "image_sha256": hashlib.sha256(open(image, "rb").read()).hexdigest(), "grid_thw": [t, h, w],
                    "image_tokens": rows, "question": turns[0][0], "tokens": len(ids), "prompt_tokens": len(prompt) + rows - 1,
                    "first_row": at + rows - 1, "ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest()}
    if name == sorted(qa)[0]:
        print(tok.decode(full))
    print(name, json.dumps(inputs[name]))
json.dump(inputs, open(os.path.join(out, "inputs.json"), "w"), indent=1)
