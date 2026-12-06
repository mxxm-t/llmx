"""Build the 24 calibration inputs of 2048 ids from the released-file contract's two fresh 16,384-token id files: python3 make_inputs.py RAW_IDS CHAT_IDS OUTDIR.

raw-X is a raw window; chat-X is the 63-id chat prefix (system prompt, user instruction) then the same window inside the user turn (chat-a is the chat input's own first 2048 ids); chatn-X is a user turn asking for an article, an empty think block, then the window as the assistant's answer.
"""
import hashlib
import json
import sys

RAW_SHA256 = "5583a03811186ad1efaba01f32a6f929b351bbf742eef533d510e2434816fb6e"
CHAT_SHA256 = "7029be5df711c1b8e662cb965519455cf29e8020add7295aca9d4e8670d8bf04"
STARTS = {"a": 0, "b": 6144, "c": 12288, "d": 2048, "e": 4096, "f": 8192, "g": 10240, "h": 14336}
CHAT_PREFIX = 63
# <|im_start|>user\nWrite an encyclopedia article.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n
CHATN_PREFIX = [248045, 846, 198, 7734, 449, 79760, 4400, 13, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271]
N = 2048


def load(path, sha):
    data = open(path, "rb").read()
    if hashlib.sha256(data).hexdigest() != sha:
        raise SystemExit("%s does not hash to %s" % (path, sha))
    return json.loads(data)


raw, chat = load(sys.argv[1], RAW_SHA256), load(sys.argv[2], CHAT_SHA256)
assert chat[CHAT_PREFIX:CHAT_PREFIX + 64] == raw[:64]
out = {}
for k, s in STARTS.items():
    out["raw-" + k] = raw[s:s + N]
    out["chat-" + k] = chat[:N] if s == 0 else chat[:CHAT_PREFIX] + raw[s:s + N - CHAT_PREFIX]
    out["chatn-" + k] = CHATN_PREFIX + raw[s:s + N - len(CHATN_PREFIX)]
for name, ids in out.items():
    assert len(ids) == N
    with open("%s/cal-%s.json" % (sys.argv[3], name), "w") as f:
        json.dump(ids, f)
    print(name, hashlib.sha256(open("%s/cal-%s.json" % (sys.argv[3], name), "rb").read()).hexdigest())
